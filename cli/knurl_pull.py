"""Verify adapters against manifest SHA-256 hashes. Base and draft hashes are
checked when supplied. Trust in the manifest itself comes from its source."""
from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import re
import shutil
import stat
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

from cli import knurl_init, knurl_releases, knurl_router as router
from cli.knurl_weights import fingerprint

TIERS: dict[str, dict] = knurl_releases.build_pull_tiers()


def _hf_url(repo: str, filename: str, revision: str = "main") -> str:
    base = os.getenv("KNURL_HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return f"{base}/{repo}/resolve/{revision}/{filename}"


_PARTIAL_RANGE_RE = re.compile(r"^\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$", re.IGNORECASE)
_UNSATISFIED_RANGE_RE = re.compile(r"^\s*bytes\s+\*/(\d+)\s*$", re.IGNORECASE)


def _parse_partial_range(header: str) -> tuple[int, int, int] | None:
    m = _PARTIAL_RANGE_RE.match(header or "")
    if not m:
        return None
    start, end, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if start > end or end >= total:
        return None
    return start, end, total


def _parse_unsatisfied_total(header: str) -> int | None:
    m = _UNSATISFIED_RANGE_RE.match(header or "")
    return int(m.group(1)) if m else None


@contextlib.contextmanager
def _dest_lock(dest: Path):
    lock_path = dest.with_name(dest.name + ".lock")
    if lock_path.is_symlink():
        raise ValueError(f"Refusing symlink {lock_path}")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o600)
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


_DEFAULT_URLOPEN = urllib.request.urlopen


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port
    if port is None:
        port = 443 if scheme == "https" else 80 if scheme == "http" else None
    return scheme, host, port


class _SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Drop Authorization whenever a redirect changes scheme, host, or port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and _origin(req.full_url) != _origin(newurl):
            for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                for key in [k for k in hdr_map if k.lower() == "authorization"]:
                    del hdr_map[key]
        return new_req


def _urlopen(req, *, timeout: int = 60):
    if urllib.request.urlopen is not _DEFAULT_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout)
    opener = urllib.request.build_opener(_SafeAuthRedirectHandler())
    return opener.open(req, timeout=timeout)


def check_disk_space(dest_dir: Path, required_bytes: int, *, headroom_bytes: int | None = None) -> None:
    """Verify free disk space on the destination filesystem before downloading."""
    if required_bytes <= 0:
        return
    probe = dest_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    if headroom_bytes is None:
        headroom_bytes = 256 * 1024 * 1024 if required_bytes >= 100 * 1024 * 1024 else 0
    needed = required_bytes + headroom_bytes
    if usage.free < needed:
        free_gib = usage.free / (1024 ** 3)
        need_gib = needed / (1024 ** 3)
        raise OSError(
            f"Insufficient free disk space in {probe}: {free_gib:.2f} GiB available, "
            f"need at least {need_gib:.2f} GiB."
        )


def _open_part_nofollow(part_path: Path, append: bool):
    # Never pass O_TRUNC before verifying regular-file and hard-link safety.
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(part_path, flags, 0o644)
    except OSError as exc:
        if part_path.is_symlink():
            raise ValueError(f"Refusing symlink {part_path}") from exc
        raise
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
        os.close(fd)
        raise ValueError(f"Refusing unsafe partial file {part_path}")
    if not append:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
    return os.fdopen(fd, "ab" if append else "wb")


def _download_verified(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    *,
    force: bool = False,
    expected_size: int | None = None,
) -> tuple[str, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        raise ValueError(f"Refusing symlink {dest}")
    part_path = dest.with_name(dest.name + ".part")
    if part_path.is_symlink():
        raise ValueError(f"Refusing symlink {part_path}")

    with _dest_lock(dest):
        if dest.is_symlink():
            raise ValueError(f"Refusing symlink {dest}")
        if part_path.is_symlink():
            raise ValueError(f"Refusing symlink {part_path}")
        if not force and dest.is_file() and expected_sha256:
            existing = fingerprint(dest)["sha256"]
            if existing == expected_sha256.lower():
                part_path.unlink(missing_ok=True)
                return existing, dest.stat().st_size

        # Only resume when an expected SHA-256 validates the combined bytes.
        # Unhashed downloads (manifests or base weights without pinned hashes) always fetch fresh.
        can_resume = bool(expected_sha256) and not force
        if not can_resume:
            part_path.unlink(missing_ok=True)

        if expected_size:
            existing_part = part_path.stat().st_size if (can_resume and part_path.is_file()) else 0
            check_disk_space(dest.parent, max(0, expected_size - existing_part))

        print(f"Downloading {dest.name}", file=sys.stderr)
        base_headers = {"User-Agent": "knurl-cli/1.0"}
        token = os.getenv("HF_TOKEN")
        hf_endpoint = os.getenv("KNURL_HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url_origin = _origin(url)
        if (token and url_origin == _origin(hf_endpoint)
                and (url_origin[0] == "https" or url_origin[1] in ("127.0.0.1", "localhost", "::1"))):
            base_headers["Authorization"] = f"Bearer {token}"

        for attempt in range(2):
            offset = part_path.stat().st_size if (can_resume and attempt == 0 and part_path.is_file()) else 0
            headers = dict(base_headers)
            if offset > 0:
                headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=headers)
            resumed_this_attempt = False
            try:
                resp = _urlopen(req, timeout=60)
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and offset > 0 and can_resume:
                    cr = getattr(exc, "headers", None) or {}
                    total_from_416 = _parse_unsatisfied_total(cr.get("Content-Range", ""))
                    if total_from_416 is not None and total_from_416 > 0 and offset == total_from_416:
                        got = fingerprint(part_path)["sha256"]
                        if got == expected_sha256.lower():
                            os.replace(part_path, dest)
                            return got, offset
                    # Stale, oversized, or mismatched .part: discard and retry once from byte 0.
                    part_path.unlink(missing_ok=True)
                    if attempt == 0:
                        continue
                raise

            with resp:
                resp_headers = getattr(resp, "headers", {}) or {}
                status = getattr(resp, "status", None)
                content_range = resp_headers.get("Content-Range", "")
                length = resp_headers.get("Content-Length", "")
                chunk_len = int(length) if isinstance(length, str) and length.isdigit() else None

                if status == 206:
                    parsed = _parse_partial_range(content_range) if offset > 0 else None
                    valid_206 = (
                        parsed is not None
                        and parsed[0] == offset
                        and (chunk_len is None or chunk_len == parsed[1] - parsed[0] + 1)
                    )
                    if not valid_206:
                        part_path.unlink(missing_ok=True)
                        if attempt == 0:
                            continue
                        raise ValueError(f"Invalid partial response for {dest.name}")
                    resumed_this_attempt = True
                    total_size = parsed[2]
                    written = offset
                    print(f"Resuming {dest.name} at {offset} bytes", file=sys.stderr)
                elif status in (None, 200):
                    total_size = chunk_len
                    written = 0
                else:
                    raise ValueError(f"Unexpected HTTP status {status} for {dest.name}")

                with _open_part_nofollow(part_path, append=resumed_this_attempt) as out:
                    next_update = written
                    try:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            written += len(chunk)
                            if total_size and (written >= next_update or written == total_size):
                                print(f"{dest.name} {min(100, written * 100 // total_size)}%", file=sys.stderr)
                                next_update = written + max(1, total_size // 20)
                    except http.client.IncompleteRead as exc:
                        if exc.partial:
                            out.write(exc.partial)
                            written += len(exc.partial)
                        raise ValueError(f"Incomplete download for {dest.name} ({written} bytes)") from exc

                actual_size = part_path.stat().st_size if part_path.is_file() else 0
                if total_size is not None and (written != total_size or actual_size != total_size):
                    raise ValueError(f"Incomplete download for {dest.name} ({actual_size} of {total_size} bytes)")

            total = part_path.stat().st_size if part_path.is_file() else 0
            if not total:
                part_path.unlink(missing_ok=True)
                raise ValueError(f"Empty download for {dest.name}")

            got = fingerprint(part_path)["sha256"]
            if expected_sha256 and got != expected_sha256.lower():
                part_path.unlink(missing_ok=True)
                if resumed_this_attempt and attempt == 0:
                    continue
                raise ValueError(f"SHA-256 mismatch for {dest.name}: got {got}, expected {expected_sha256}")
            os.replace(part_path, dest)
            return got, total
        raise ValueError(f"Failed to download {dest.name}")


def _validate_manifest(doc, spec):
    if not isinstance(doc, dict) or not isinstance(doc.get("adapters", []), list):
        raise ValueError("Expected a manifest with an adapters list")
    reserved = {spec[k].casefold() for k in ("base_file", "draft_file", "manifest") if k in spec}
    reserved.update((router.MANIFEST, "manifest.json"))
    bits = set()

    def check_hash(value):
        if not isinstance(value, str) or not re.fullmatch("[0-9a-fA-F]{64}", value):
            raise ValueError("Invalid SHA-256 in manifest")

    for key in ("base_sha256", "draft_sha256"):
        if key in doc:
            check_hash(doc[key])
    for entry in doc.get("adapters", []):
        if not isinstance(entry, dict):
            raise ValueError("Expected adapter object")
        bit = entry.get("bit_id")
        if not isinstance(bit, str) or bit not in router.PACKS or bit in bits:
            raise ValueError(f"Invalid or duplicate bit_id: {bit!r}")
        bits.add(bit)
        path = entry.get("baked_adapter", entry.get("path"))
        if (not isinstance(path, str) or not path.strip() or path.startswith("/")
                or any(part in ("", ".", "..") for part in path.split("/"))
                or any(c in path for c in "\x00\\?#")):
            raise ValueError(f"Invalid adapter path for {bit}")
        name = Path(path).name.casefold()
        if name in reserved:
            raise ValueError(f"Adapter filename collision: {name}")
        if not name.endswith(".gguf"):
            raise ValueError(f"Expected GGUF adapter path for {bit}")
        reserved.add(name)
        check_hash(entry.get("sha256"))
    routes = doc.get("base_routes", [])
    if not isinstance(routes, list) or any(bit not in router.PACKS for bit in routes):
        raise ValueError("Invalid base_routes")


def pull_tier(
    tier: str,
    dest: Path,
    *,
    packs: list[str] | None = None,
    include_base: bool = False,
    include_draft: bool | None = None,
    include_adapters: bool = True,
    force: bool = False,
    allow_missing_adapters: bool = False,
    repo_override: str | None = None,
    manifest_override: Path | None = None,
    dry_run: bool = False,
) -> dict:
    if tier not in TIERS:
        raise ValueError(f"Unknown tier {tier!r}; choose from {sorted(TIERS)}")
    spec = TIERS[tier]
    repo = repo_override or spec["hf_repo"]
    tier_dir = dest.expanduser().resolve() / tier
    if tier_dir.is_symlink():
        raise ValueError(f"Refusing symlinked tier directory {tier_dir}")
    selected = set(packs) if packs else None
    if selected and not selected <= set(router.PACKS):
        raise ValueError(f"Unknown packs: {sorted(selected - set(router.PACKS))}")

    if include_draft is None:
        include_draft = include_base and tier == "nano"

    official_source = (
        manifest_override is None
        and repo_override is None
        and repo == spec.get("official_hf_repo", spec["hf_repo"])
    )

    def model(kind: str, enabled: bool) -> dict | None:
        if not enabled or f"{kind}_repo" not in spec:
            return None
        filename = spec[f"{kind}_file"]
        revision = (
            spec.get(f"{kind}_revision", "main")
            if official_source
            else manifest_doc.get(f"{kind}_revision", "main")
        )
        url = _hf_url(spec[f"{kind}_repo"], filename, revision=revision)
        target = tier_dir / filename
        expected = manifest_doc.get(f"{kind}_sha256")
        if not expected and kind == "base" and isinstance(manifest_doc.get("files"), list):
            for entry in manifest_doc["files"]:
                if isinstance(entry, dict) and Path(str(entry.get("path", ""))).name.casefold() == filename.casefold():
                    expected = entry.get("sha256")
                    break
        if not expected and official_source:
            expected = spec.get(f"{kind}_sha256")
        expected_size = spec.get(f"{kind}_size_bytes") if official_source else manifest_doc.get(f"{kind}_size_bytes")
        if target.is_symlink():
            raise ValueError(f"Refusing symlink {target}")
        reuse = not force and target.is_file() and target.stat().st_size > 0
        if dry_run:
            return {"url": url, "dest": str(target), "action": "reuse" if reuse else "download",
                    **({"sha256": expected} if expected else {}),
                    **({"size_bytes": expected_size} if expected_size else {})}
        if reuse:
            return {"path": str(target), **fingerprint(target, expected)}
        if expected_size:
            part_path = target.with_name(target.name + ".part")
            existing_part = part_path.stat().st_size if (expected and not force and part_path.is_file()) else 0
            check_disk_space(tier_dir, max(0, int(expected_size) - existing_part))
        if expected:
            sha, size = _download_verified(url, target, expected, force=force)
        elif force:
            sha, size = _download_verified(url, target, force=force)
        else:
            sha, size = _download_verified(url, target)
        return {"path": str(target), "sha256": sha, "size_bytes": size}

    adapter_rev = spec.get("hf_revision", "main") if official_source else "main"
    remote_plan = dry_run and include_adapters and manifest_override is None
    manifest_doc = {}
    if manifest_override is not None:
        manifest_doc = json.loads(manifest_override.read_text(encoding="utf-8"))
    elif include_adapters and not remote_plan:
        manifest_url = _hf_url(repo, spec["manifest"], revision=adapter_rev)
        manifest_path = tier_dir / spec["manifest"]
        manifest_sha = spec.get("manifest_sha256") if official_source else None
        try:
            if manifest_sha:
                _download_verified(manifest_url, manifest_path, manifest_sha)
            else:
                _download_verified(manifest_url, manifest_path)
        except urllib.error.HTTPError as exc:
            if not allow_missing_adapters and exc.code in (401, 403, 404):
                exc.msg = f"{exc.msg}. Adapter manifest unavailable. Use --base-only to skip adapters."
            if not allow_missing_adapters or exc.code not in (401, 403, 404) or selected:
                raise
            print(f"WARNING: Adapter manifest unavailable; serving base weights only (HTTP {exc.code}).", file=sys.stderr)
        else:
            manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))

    _validate_manifest(manifest_doc, spec)
    adapters = manifest_doc.get("adapters", []) if include_adapters else []
    chosen = [a for a in adapters if selected is None or a["bit_id"] in selected]
    if selected and not remote_plan and len(chosen) != len(selected):
        missing = sorted(selected - {a["bit_id"] for a in chosen})
        raise ValueError(f"Requested packs not in {tier} manifest: {missing}")

    downloaded: list[dict] = []
    specs: list[router.AdapterSpec] = []
    if not dry_run:
        tier_dir.mkdir(parents=True, exist_ok=True)
    for entry in chosen:
        rel_path = entry.get("baked_adapter") or entry.get("path")
        filename = Path(rel_path).name
        target = tier_dir / filename
        url = _hf_url(repo, rel_path, revision=adapter_rev)
        if dry_run:
            downloaded.append({"bit_id": entry["bit_id"], "url": url, "dest": str(target), "sha256": entry.get("sha256")})
            continue
        sha, size_bytes = _download_verified(url, target, entry.get("sha256"))
        downloaded.append({"bit_id": entry["bit_id"], "path": str(target), "sha256": sha, "size_bytes": size_bytes})
        specs.append(router.AdapterSpec(
            entry["bit_id"], target, spec["base_size"], sha256=sha,
            default_scale=entry.get("scale", 1.0),
            baked=bool(entry.get("baked", bool(entry.get("baked_adapter")))),
        ))

    base_out = model("base", include_base)
    draft_out = model("draft", include_draft)

    manifest_out = None
    if not dry_run and specs:
        explicit_lock = router.tier_lock(spec["base_size"]) if os.getenv("KNURL_WEIGHT_MANIFEST") else (None, None)
        reg = router.AdapterRegistry(
            spec["base_size"],
            specs,
            weight_lock=explicit_lock,
            base_routes=manifest_doc.get("base_routes", ()),
        )
        manifest_out = tier_dir / router.MANIFEST
        reg.save(manifest_out)

    result = {
        "tier": tier,
        "base_size": spec["base_size"],
        "repo": repo,
        "dest": str(tier_dir),
        "adapters": downloaded,
        "base_model": base_out,
        "draft_model": draft_out,
        "knurl_adapters": str(manifest_out) if manifest_out else None,
        "dry_run": dry_run,
    }
    if remote_plan:
        result.update(manifest_url=_hf_url(repo, spec["manifest"], revision=adapter_rev),
                      base_url=base_out["url"] if base_out else None)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="knurl pull",
        description="Download SHA-256 verified Knurl Compiler Bits (and optional base GGUF).",
    )
    parser.add_argument("--tier", choices=("auto", *TIERS), default="auto",
                        help="Tier to pull (default: chosen from this machine's hardware)")
    parser.add_argument("--packs", nargs="+", help="Optional subset of Bit IDs (space or comma separated)")
    parser.add_argument("--dest", type=Path, default=Path.home() / ".knurl" / "models")
    parser.add_argument("--base", action="store_true", help="Also download the recommended quantized base GGUF")
    parser.add_argument("--base-only", action="store_true", help="Pull base weights without fetching adapters")
    parser.add_argument("--force", action="store_true", help="Re-download existing base and draft weights")
    parser.add_argument("--no-draft", action="store_true", help="Skip downloading the 508 MB speed drafter for Nano")
    parser.add_argument("--repo", default=None, help="Override Hugging Face repository ID")
    parser.add_argument("--manifest", type=Path, default=None, help="Use a local manifest JSON file")
    parser.add_argument("--dry-run", action="store_true", help="Print planned URLs and destination without downloading")
    args = parser.parse_args(argv)
    packs = [p.strip() for p in ",".join(args.packs).split(",") if p.strip()] if args.packs else None
    try:
        tier = args.tier
        if tier == "auto":
            tier = knurl_init.recommended_tier()
            print(f"Selected Knurl {tier.title()} for this machine", file=sys.stderr)
        result = pull_tier(
            tier,
            args.dest,
            packs=packs,
            include_base=args.base or args.base_only,
            include_adapters=not args.base_only,
            force=args.force,
            include_draft=False if args.no_draft else None,
            repo_override=args.repo,
            manifest_override=args.manifest,
            dry_run=args.dry_run,
        )
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, urllib.error.URLError) as exc:
        print(f"knurl pull: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
