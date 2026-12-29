"""Shared offline checks and loopback-only inference for paired evaluations."""
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from cli import knurl_profiles as profiles


def completion_url(endpoint):
    url = urlsplit(endpoint)
    if (url.scheme not in {"http", "https"} or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username is not None or url.query or url.fragment):
        raise ValueError("Expected a local OpenAI endpoint")
    base = endpoint.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + ("" if base.endswith("/v1") else "/v1") + "/chat/completions"


def complete(client, url, model, prompt, registry, bit, limit, timeout, **options):
    lora = []
    if registry is not None and bit:
        if bit not in registry.ids:
            raise ValueError(f"Missing resident adapter: {bit}")
        registry.verify_adapter(bit)
        lora.append(dict(id=registry.ids[bit], scale=1.0))
    body = dict(model=model, messages=[dict(role="user", content=prompt)], seed=42,
                temperature=0, max_tokens=limit, lora=lora, **options)
    response = client.post(url, json=body, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    raw = data["choices"][0]["message"]["content"]
    if not isinstance(raw, str):
        raise ValueError("Expected text completion")
    usage = data.get("usage") or {}
    tokens = usage.get("total_tokens") or (len(prompt) + len(raw) + 3) // 4
    if type(tokens) is not int or tokens < 0:
        raise ValueError("Invalid token count")
    return raw, tokens


def offline_check(root, commands, remaining):
    """Run argv lists with a read-only tree and disposable build outputs."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory).resolve()
        path = profiles._PATH + os.pathsep + os.environ.get("PATH", "")
        env = dict(PATH=path, HOME=directory, TMPDIR=directory, LANG="C",
                   GOPROXY="off", GOTOOLCHAIN="local", GOCACHE=str(tmp / "go"),
                   CARGO_NET_OFFLINE="true", CARGO_TARGET_DIR=str(tmp / "target"),
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        for argv in commands:
            cmd = [arg.replace("{out}", str(tmp)) for arg in argv]
            if not shutil.which(cmd[0], path=path):
                raise OSError(f"Missing tool: {cmd[0]}")
            timeout = remaining()
            with tempfile.TemporaryFile() as log:
                proc = subprocess.Popen(profiles._sandbox(root, tmp, cmd, tmp), cwd=root,
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                        env=env, start_new_session=True)
                try:
                    proc.wait(timeout=timeout)
                finally:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                if proc.returncode:
                    log.seek(0)
                    if b"sandbox-exec:" in log.read(1024) or proc.returncode in (126, 127):
                        raise OSError(f"Verifier unavailable: {cmd[0]}")
                    return False
    return True
