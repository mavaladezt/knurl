"""Local adapter selection. A manifest describes one llama-server launch."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from cli.knurl_weights import _in_knurl_checkout, configured_lock, fingerprint

ROLES = ("agent", "hermes", "openclaw", "diff", "testgen", "planner", "reviewer")
SUPPORTED_BASE_SIZES = ("7b", "9b", "14b", "24b", "26b", "27b")
VRAM_PRESETS = {
    "8gb-nano": dict(ctx=8192, kv="q4_0", batch=512, ubatch=128, n_parallel=1,
                     cache_ram=0, ctx_checkpoints=4, spec_type="ngram-simple", ngram_n=12, ngram_m=48),
    "12gb": dict(ctx=16384, kv="q4_0", batch=1024, ubatch=256, n_parallel=1,
                 cache_ram=256, ctx_checkpoints=8, spec_type="ngram-simple", ngram_n=12, ngram_m=48),
    "16gb-nano": dict(ctx=16384, kv="q4_0", batch=1024, ubatch=256, n_parallel=1,
                      cache_ram=256, ctx_checkpoints=8, spec_type="ngram-simple", ngram_n=12, ngram_m=48),
    "16gb": dict(ctx=32768, kv="q4_0", batch=2048, ubatch=512, n_parallel=1,
                 cache_ram=512, ctx_checkpoints=16, spec_type="ngram-simple", ngram_n=12, ngram_m=48),
    "24gb": dict(ctx=65536, kv="q8_0", batch=2048, ubatch=512, n_parallel=2),
    "24gb-bolt": dict(ctx=65536, kv="q8_0", batch=2048, ubatch=512, n_parallel=2,
                      kv_unified=True, fit=True, spec_type="ngram-simple", ngram_n=12, ngram_m=48),
}
DRAFT_KV_TYPES = ("q4_0", "q8_0", "f16")
# llama-server 1.2.0 --spec-type choices
_SPEC_TYPES = {
    "none", "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash",
    "draft-dspark", "draft-dflash2", "draft-lilicorr", "ngram-simple",
    "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache",
}
_BAKED_RELEASE_RE = re.compile(r"^knurl-([a-z0-9]+)-v\d+$")
PACKS = ("rust", "ts", "py", "go", "cpp", "jvm", "zig", "sql", "rattle", *ROLES)
ALIASES = {"python": "py", "typescript": "ts", "javascript": "ts", "java": "jvm",
           "kotlin": "jvm", "c++": "cpp", "golang": "go"}
EXTENSIONS = {ext: pack for pack, extensions in {
    "rust": "rs", "ts": "ts tsx js jsx mts cts", "py": "py", "go": "go",
    "cpp": "cpp cc cxx h hpp hh hxx", "jvm": "java kt", "zig": "zig",
    "sql": "sql", "rattle": "rt",
}.items() for ext in extensions.split()}
MARKERS = {"Cargo.toml": "rust", "package.json": "ts", "tsconfig.json": "ts",
           "pyproject.toml": "py", "go.mod": "go", "CMakeLists.txt": "cpp",
           "pom.xml": "jvm", "build.gradle": "jvm", "build.gradle.kts": "jvm",
           "build.zig": "zig"}
MANIFEST = "knurl_adapters.json"


def detect_project_packs(project_dir, include_roles=("diff",), *, deadline=None, extensions=None):
    if not Path(project_dir).is_dir() or not set(include_roles).issubset(ROLES):
        raise ValueError("Invalid project directory or role")
    found = set(include_roles)
    for _, dirs, files in os.walk(project_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in
                   {"node_modules", "target", "vendor", "build", "dist", "venv", "__pycache__"}]
        for name in files:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Project discovery incomplete")
            ext = Path(name).suffix.lower()[1:]
            if extensions is not None and ext in EXTENSIONS:
                extensions.add(ext)
            found.add(MARKERS.get(name) or EXTENSIONS.get(ext))
    return [p for p in PACKS if p in found]


def model_size(path, declared=None):
    names = {Path(path).name, Path(path).resolve().name} if path else set()
    # Ignore active-param MoE suffixes such as "a4b" in "gemma-4-26b-a4b".
    sizes = {tag for name in names for tag in re.findall(r"(?<![a-z0-9])(\d+b)(?![a-z0-9])", name.lower())}
    if declared:
        sizes.add(declared.lower())
    if len(sizes) != 1 or not sizes <= set(SUPPORTED_BASE_SIZES):
        raise ValueError(f"Unknown or mismatched base size for {path}: {sorted(sizes)}")
    return sizes.pop()


def resolve_vram_preset(vram=None, **overrides):
    """Return serving knobs for a VRAM tier, applying any non-None explicit overrides."""
    base = dict(ctx=32768, kv="q4_0", batch=2048, ubatch=512, n_parallel=1)
    if vram is not None:
        key = str(vram).lower()
        if key not in VRAM_PRESETS:
            raise ValueError(f"Unknown VRAM preset {vram!r}; choose from {sorted(VRAM_PRESETS)}")
        base.update(VRAM_PRESETS[key])
    for k, v in overrides.items():
        if v is not None:
            base[k] = v
    return base


@dataclass(frozen=True)
class AdapterSpec:
    pack_name: str
    path: Path
    base_size: str
    sha256: str | None = None
    default_scale: float = 1.0
    baked: bool = False

    def __post_init__(self):
        path = Path(self.path)
        if self.pack_name not in PACKS or path.suffix.lower() != ".gguf":
            raise ValueError(f"Invalid adapter {self.pack_name}: {path}")
        if type(self.default_scale) not in (int, float) or not 0 < self.default_scale <= 1:
            raise ValueError(f"Invalid default_scale for {self.pack_name}: {self.default_scale}")
        size = model_size(path, self.base_size)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "base_size", size)
        object.__setattr__(self, "default_scale", float(self.default_scale))


@dataclass(frozen=True)
class RouteDecision:
    pack_name: str
    adapter_id: int | None
    lora_payload: list[dict]
    mode: str
    language: str | None
    reason: str


def tier_lock(size, *, checkout_root=None):
    """Load an explicit weight lock, or an in-checkout lock matching this tier."""
    explicit = os.getenv("KNURL_WEIGHT_MANIFEST")
    if explicit:
        path = Path(explicit)
        if path.is_file():
            data = json.loads(path.read_text())
            try:
                locked_size = model_size(data.get("base_model"), data.get("base_size"))
            except ValueError:
                pass
            else:
                if locked_size != size:
                    raise ValueError(f"KNURL_WEIGHT_MANIFEST locks {locked_size}, expected {size}")
        return configured_lock() if checkout_root is None else configured_lock(checkout_root)
    if not _in_knurl_checkout(checkout_root):
        return None, None
    path = Path("models/manifest.json")
    if path.is_file():
        data = json.loads(path.read_text())
        try:
            locked_size = model_size(data.get("base_model"), data.get("base_size"))
        except ValueError:
            pass  # Untagged names still require full lock verification.
        else:
            if locked_size != size:
                return None, None
    return configured_lock() if checkout_root is None else configured_lock(checkout_root)


class AdapterRegistry:
    def __init__(self, base_size, adapters, n_parallel=1, *, base_routes=(), weight_lock=None):
        self.base_size = model_size("", base_size)
        if type(n_parallel) is not int or n_parallel < 1:
            raise ValueError("Invalid slot count")
        self.n_parallel = n_parallel
        bad_base = set(base_routes) - set(PACKS)
        if bad_base:
            raise ValueError(f"Unknown base routes: {sorted(bad_base)}")
        self.base_routes = frozenset(base_routes)
        lock, doc = weight_lock or configured_lock()
        self.base_weight = (lock.parent / doc["base_model"], doc["files"][0]["sha256"]) if doc else None
        locked = {a["bit_id"]: a for a in doc["adapters"]} if doc else {}
        strict = os.getenv("KNURL_STRICT_WEIGHTS", "").lower() in {"1", "true", "yes"}
        verified = []
        for spec in adapters:
            if doc:
                entry = locked.get(spec.pack_name)
                if not entry or spec.path.resolve() != (lock.parent / entry["baked_adapter"]).resolve():
                    raise ValueError(f"Adapter absent from weight lock: {spec.path}")
                if spec.sha256 is not None and spec.sha256 != entry["sha256"]:
                    raise ValueError(f"SHA-256 mismatch with release for {spec.path}")
                # A declared scale below 1 belongs to an unbaked adapter. default_scale()
                # ignores it for baked weights, which already include their scale.
                spec = replace(spec, sha256=entry["sha256"],
                               baked=spec.baked or spec.default_scale == 1.0)
            if strict and not spec.sha256:
                raise ValueError(f"Missing SHA-256 for {spec.path}")
            if spec.sha256 is not None:
                fingerprint(spec.path, spec.sha256)
            verified.append(spec)
        self.adapters = tuple(sorted(verified, key=lambda a: PACKS.index(a.pack_name)))
        self.ids = {a.pack_name: i for i, a in enumerate(self.adapters)}
        if len(self.ids) != len(self.adapters):
            raise ValueError("Duplicate pack, select a single version per pack")
        if any(a.base_size != self.base_size for a in self.adapters):
            raise ValueError("Adapter/base size mismatch")

    @classmethod
    def discover(cls, directory, base_size, packs=None, n_parallel=1):
        """Discover size-tagged F16 exports and baked knurl-<pack>-vN.gguf release adapters."""
        selected = set(PACKS if packs is None else packs)
        if not selected <= set(PACKS):
            raise ValueError(f"Unknown packs: {selected - set(PACKS)}")
        base_size_norm = model_size("", base_size)
        specs = []
        for path in sorted(Path(directory).glob("*.gguf")):
            if not path.is_file():
                continue
            stem_lower = path.stem.lower()
            baked_match = _BAKED_RELEASE_RE.fullmatch(stem_lower)
            if baked_match:
                pack = ALIASES.get(baked_match.group(1), baked_match.group(1))
                if pack in selected:
                    specs.append(AdapterSpec(pack, path.resolve(), base_size_norm, baked=True))
                continue
            words = re.split("[^a-z0-9]+", stem_lower)
            names = {ALIASES.get(w, w) for w in words} & selected
            # train_specialist_lora exports *-lora.gguf as f16 and *-f16.gguf as merged weights.
            if not names or not {"fp16", "lora"}.intersection(words):
                continue
            if any(re.match(r"(?:i?q\d|bf16|f32|fp32)", word) for word in words):
                continue
            if len(names) != 1:
                raise ValueError(f"Ambiguous pack: {path}")
            size = model_size(path)
            if size == base_size_norm:
                specs.append(AdapterSpec(names.pop(), path.resolve(), size))
        if packs is not None and selected - {a.pack_name for a in specs}:
            missing = selected - {a.pack_name for a in specs}
            raise ValueError(f"Missing matching {base_size} adapters: {sorted(missing)}")
        if not specs:
            raise ValueError(f"No matching FP16 adapters for {base_size} in {directory}")
        return cls(base_size_norm, specs, n_parallel)

    def select(self, packs, n_parallel=1):
        return AdapterRegistry(
            self.base_size,
            [a for a in self.adapters if a.pack_name in packs],
            n_parallel,
            base_routes=self.base_routes,
        )

    def manifest(self):
        doc = dict(
            base_size=self.base_size,
            n_parallel=self.n_parallel,
            adapters=[
                dict(
                    id=i,
                    pack_name=a.pack_name,
                    path=str(a.path.resolve()),
                    **({"sha256": a.sha256} if a.sha256 else {}),
                    **({"scale": a.default_scale} if a.default_scale != 1.0 else {}),
                    **({"baked": True} if a.baked else {}),
                )
                for i, a in enumerate(self.adapters)
            ],
        )
        if self.base_routes:
            doc["base_routes"] = sorted(self.base_routes)
        return doc

    def save(self, path=MANIFEST):
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            pending.write_text(json.dumps(self.manifest(), indent=2) + "\n", encoding="utf-8")
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)

    @classmethod
    def load(cls, path=MANIFEST, base_size=None, *, weight_lock=None):
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        size = model_size("", data["base_size"])
        if base_size and size != base_size.lower():
            raise ValueError("Manifest/base size mismatch")
        if any("sha256" in a and not a["sha256"] for a in data["adapters"]):
            raise ValueError("Invalid SHA-256 in registry")
        specs = [
            AdapterSpec(
                a["pack_name"],
                path.parent / a["path"],
                size,
                a.get("sha256"),
                default_scale=a.get("scale", 1.0),
                baked=bool(a.get("baked", False)),
            )
            for a in data["adapters"]
        ]
        registry = cls(size, specs, data.get("n_parallel", 1), base_routes=data.get("base_routes", ()),
                       weight_lock=weight_lock)
        if any(a["id"] != registry.ids[a["pack_name"]] for a in data["adapters"]):
            raise ValueError("Manifest IDs disagree with launch order")
        return registry

    def default_scale(self, bit) -> float:
        """Release scale for a loaded adapter. Baked weights already include theirs."""
        spec = self.adapters[self.ids[bit]]
        return 1.0 if spec.baked else spec.default_scale

    def zero_lora_payload(self) -> list[dict]:
        """Explicitly zero every loaded LoRA adapter ID for clean BASE execution."""
        return [{"id": i, "scale": 0.0} for i in range(len(self.adapters))]

    def verify_adapter(self, bit):
        if self.base_weight:
            fingerprint(*self.base_weight)
        if bit == "base":
            return
        spec = self.adapters[self.ids[bit]]
        if spec.sha256 is not None:
            fingerprint(spec.path, spec.sha256)

    def route_request(self, file_path=None, language=None, role=None, line_count=0,
                      diff_line_threshold=100, *, blend_scale=None,
                      allow_base_fallback=False) -> RouteDecision:
        lang = (language or "").lower()
        lang = ALIASES.get(lang, lang) if lang else EXTENSIONS.get(Path(file_path or "").suffix.lower()[1:])
        if role is not None and role not in ROLES:
            raise ValueError(f"Unknown role: {role}")
        if lang in ROLES:
            raise ValueError("Expected language, received role")
        if role:
            pack, reason = role, "explicit role"
        elif line_count >= diff_line_threshold and "diff" in self.ids:
            pack, reason = "diff", "line threshold"
        else:
            pack, reason = lang, "language"
        if pack in self.base_routes or (pack not in self.ids and allow_base_fallback):
            if blend_scale is not None:
                raise ValueError("Blending cannot be used on a BASE route")
            self.verify_adapter("base")
            route_reason = "base_route" if pack in self.base_routes else "base_fallback"
            return RouteDecision("base", None, self.zero_lora_payload(), "whole_file", lang, route_reason)
        if pack not in self.ids:
            raise ValueError(f"Pack not loaded: {pack}")
        adapter_id = self.ids[pack]
        payload = [{"id": adapter_id, "scale": self.default_scale(pack)}]
        if blend_scale is not None:
            if (not role or lang not in self.ids or type(blend_scale) not in (float, int)
                    or not 0 < blend_scale <= 1):
                raise ValueError("Blending requires a loaded language, explicit role and scale in (0, 1]")
            payload = [{"id": self.ids[p], "scale": blend_scale} for p in (lang, role)]
        for item in payload:
            self.verify_adapter(self.adapters[item["id"]].pack_name)
        return RouteDecision(pack, adapter_id, payload, "diff" if pack == "diff" else "whole_file",
                             lang, reason)


def configured_registry() -> AdapterRegistry:
    return AdapterRegistry.load(os.getenv("KNURL_ADAPTER_MANIFEST", MANIFEST),
                                os.getenv("KNURL_BASE_SIZE"))


def route_request(file_path=None, language=None, role=None, line_count=0, diff_line_threshold=100,
                  *, registry=None, blend_scale=None) -> RouteDecision:
    """Use the configured launch manifest unless the caller has a resident registry."""
    if registry is None:
        registry = configured_registry()
    return registry.route_request(file_path, language, role, line_count, diff_line_threshold,
                                  blend_scale=blend_scale)


def draft_args(draft_model, *, draft_kv="q4_0", draft_n_max=None, draft_p_min=None):
    """Build draft flags, leaving server defaults alone without a model."""
    flags = []
    if draft_model is not None:
        if not isinstance(draft_model, (str, Path)) or not str(draft_model).strip():
            raise ValueError("draft_model must be a non-empty path")
        if draft_kv not in DRAFT_KV_TYPES:
            raise ValueError(f"draft_kv must be one of {DRAFT_KV_TYPES}")
        flags.extend(["-md", str(draft_model), "-ngld", "99", "-ctkd", draft_kv, "-ctvd", draft_kv])
        if draft_n_max is None:
            draft_n_max = 4
        if draft_p_min is None:
            draft_p_min = 0.75
    if draft_n_max is not None:
        if type(draft_n_max) is not int or not 1 <= draft_n_max <= 32:
            raise ValueError("draft_n_max must be an integer in 1..32")
        flags.extend(["--spec-draft-n-max", str(draft_n_max)])
    if draft_p_min is not None:
        if type(draft_p_min) not in (int, float) or not 0 <= draft_p_min <= 1:
            raise ValueError("draft_p_min must be a number in [0, 1]")
        flags.extend(["--spec-draft-p-min", str(draft_p_min)])
    return flags


def build_multi_lora_serve_cmd(base_model, adapters, *, host="127.0.0.1", port=8080,
                               ctx=32768, kv="q4_0", spec=True, n_parallel=1,
                               ubatch=512, batch=2048, base_size=None,
                               reasoning_off=False, kv_unified=False, fit=False,
                               spec_type="ngram-simple", spec_draft_n_max=None,
                               draft_model=None, draft_kv="q4_0", draft_n_max=None, draft_p_min=None,
                               ngram_n=None, ngram_m=None, cache_ram=None, ctx_checkpoints=None,
                               allow_base_only=False, weight_lock=None):
    lock, doc = weight_lock or configured_lock()
    if doc and Path(base_model).resolve() != (lock.parent / doc["base_model"]).resolve():
        raise ValueError("Base model disagrees with weight lock")
    size = model_size(base_model, base_size)
    registry = AdapterRegistry(size, adapters, n_parallel, weight_lock=weight_lock)
    if not registry.adapters and not allow_base_only:
        raise ValueError("No adapters selected")
    cmd = ["llama-server", "-m", str(base_model), "--host", host, "--port", str(port),
           "--ctx-size", str(ctx), "--flash-attn", "on", "--cache-type-k", kv,
           "--cache-type-v", kv, "-np", str(n_parallel), "-b", str(batch), "-ub", str(ubatch)]
    for name, value, limit in (("cache_ram", cache_ram, 65536), ("ctx_checkpoints", ctx_checkpoints, 1024)):
        if value is None:
            continue
        if type(value) is not int or not 0 <= value <= limit:
            raise ValueError(f"{name} must be an integer in 0..{limit}")
        cmd.extend(["--" + name.replace("_", "-"), str(value)])
    if kv_unified:
        cmd.append("--kv-unified")
    if fit:
        cmd.extend(["--fit", "on"])
    # llama.cpp v1.2.0 requires comma-separated --lora values (repeated --lora drops earlier adapters).
    paths = [str(adapter.path) for adapter in registry.adapters]
    if any("," in path for path in paths):
        raise ValueError("Adapter paths cannot contain commas")
    if paths:
        cmd.extend(["--lora-init-without-apply", "--lora", ",".join(paths)])
    modes = spec_type.split(",") if isinstance(spec_type, str) else []
    if not modes or not _SPEC_TYPES.issuperset(modes) or ("none" in modes and len(modes) > 1):
        raise ValueError(f"Invalid spec_type {spec_type!r}; use none alone or comma-separated server modes")
    enabled = spec and spec_type != "none"
    if draft_model is not None:
        if not enabled:
            raise ValueError("draft_model requires speculation to be enabled")
        if spec_type == "ngram-simple":
            spec_type = "ngram-simple,draft-simple"
    for name, value in (("draft_n_max", draft_n_max), ("draft_p_min", draft_p_min)):
        if value is not None and draft_model is None and (not enabled or "draft-simple" not in modes):
            raise ValueError(f"{name} requires speculation with draft-simple or a draft model")
    if enabled:
        cmd.extend(["--spec-type", spec_type])
    for suffix, value in (("n", ngram_n), ("m", ngram_m)):
        if value is None:
            continue
        if not enabled:
            raise ValueError(f"ngram_{suffix} requires speculation to be enabled")
        if type(value) is not int or not 1 <= value <= 1024:
            raise ValueError(f"ngram_{suffix} must be an integer in 1..1024")
        if "ngram-simple" in modes:
            cmd.extend([f"--spec-ngram-simple-size-{suffix}", str(value)])
    if spec_draft_n_max is not None and draft_n_max is not None:
        raise ValueError("Specify only one of draft_n_max and spec_draft_n_max")
    if draft_model is not None and spec_draft_n_max is not None:
        draft_n_max = spec_draft_n_max
    elif enabled and spec_draft_n_max is not None:
        cmd.extend(["--spec-draft-n-max", str(int(spec_draft_n_max))])
    cmd.extend(draft_args(draft_model, draft_kv=draft_kv, draft_n_max=draft_n_max,
                          draft_p_min=draft_p_min))
    if reasoning_off:
        cmd.extend(["--reasoning", "off"])
    return cmd


build_launch_command = build_multi_lora_serve_cmd


def enforce_handoff_budget(messages, max_tokens=4096):
    """Cap aggregate content at 3.5 chars/token. Never truncate a whole-file repair."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("Prompt budget must be a positive integer")
    result = [dict(m) for m in messages]
    limit = int(max_tokens * 3.5)

    def excess():
        return sum(len(m["content"]) for m in result) - limit

    if excess() <= 0:
        return result
    users = [m for m in result if m["role"] == "user"]
    if not users:
        raise ValueError("System prompt exceeds budget")
    first, latest = users[0], users[-1]
    body = first["content"]
    if body.startswith("### Read-only repository context"):
        for marker in ("### Cargo.toml\n", "### Repair task\n"):
            if marker in body:
                first["content"] = body[body.index(marker):]
                break
    if excess() > 0 and first["content"].startswith("### Cargo.toml\n"):
        _, sep, rest = first["content"].partition("### Failing Source File")
        if sep:
            first["content"] = sep + rest
    # Remove complete oldest assistant/feedback pairs, keeping the most recent retry.
    for user in users[1:-1]:
        if excess() <= 0:
            break
        index = next(i for i, m in enumerate(result) if m is user)
        del result[index]
        if index and result[index-1]["role"] == "assistant":
            del result[index-1]
    if excess() > 0:
        result = [m for m in result if m["role"] == "system" or m is first or m is latest]
    if excess() > 0 and first is not latest and "```" not in first["content"]:
        result = [m for m in result if m is not first]
        first = latest
    if excess() > 0:
        feedback = latest["content"] if latest is not first else ""
        first["content"] = _source_window(first["content"], feedback, excess())
    return result


def _source_window(body: str, feedback: str, overflow: int) -> str:
    if "### Failing Source File" in body:
        raise ValueError("Whole-file repair exceeds budget")
    # Diff prompts can show a window of exact lines around the diagnostic.
    match = re.search(r"(?ms)^```(?:python|typescript|rust|cpp|go)\n(.*)```", body)
    if not match:
        raise ValueError("Required prompt exceeds budget")
    lines = match[1].splitlines(keepends=True)
    diagnostics = body[:match.start()] + body[match.end():]
    diagnostics += "\n" + feedback
    locations = re.findall(r"(?:line\s+|\.[\w]+[:(])(\d+)", diagnostics)
    target = body[:match.start()].rstrip().split("\n")[-1]
    if target:
        specific = re.findall(re.escape(Path(target).name) + r"(?:[:,(]\s*(?:line )?)(\d+)", diagnostics)
        locations = specific or locations
    center = min(len(lines) - 1, max(0, int(locations[-1]) - 1)) if locations else 0
    room = len(match[1]) - overflow
    lo = hi = center
    if not lines or len(lines[center]) > room:
        raise ValueError("Required diagnostic and source line exceed budget")
    room -= len(lines[center])
    while lo or hi + 1 < len(lines):
        left = lo > 0 and (hi == len(lines) - 1 or center - lo <= hi - center)
        cost = len(lines[lo - 1 if left else hi + 1])
        if cost > room:
            break
        room -= cost
        if left:
            lo -= 1
        else:
            hi += 1
    return body[:match.start(1)] + "".join(lines[lo:hi + 1]) + body[match.end(1):]


def extract_timing_metrics(response_json, wall_s, verify_s):
    usage = response_json.get("usage") or {}
    t = response_json.get("timings") or {}
    return dict(prompt_tokens=usage.get("prompt_tokens", t.get("prompt_n", 0)),
                cached_tokens=t.get("cache_n", 0),
                predicted_tokens=usage.get("completion_tokens", t.get("predicted_n", 0)),
                prompt_ms=t.get("prompt_ms", 0), predicted_ms=t.get("predicted_ms", 0),
                decode_tok_s=t.get("predicted_per_second", 0), wall_s=wall_s, verify_s=verify_s)


@dataclass
class _Slot:
    slot_id: int
    key: tuple[Path, str, float] | None = None
    busy: bool = False
    last_used: int = 0
    warm: bool = False


@dataclass
class SlotLease:
    """Affinity hit and actual llama-server prefix reuse are separate metrics."""
    slot_id: int
    bit_id: str
    adapter_scale: float
    cache_hit: bool
    evicted_bit: str | None
    swap_ms: float
    _warm: bool
    _active: bool = True
    cached_tokens: int = 0
    prompt_ms: float = 0
    full_file_chars: int = 0
    mode: str = "default"
    policy_bit: str | None = None

    @property
    def warm(self):
        return self._warm


class BitSlotManager:
    """One manager per dedicated llama-server. Never expose workspace paths in status."""

    def __init__(self, n_parallel=4):
        if type(n_parallel) is not int or not 1 <= n_parallel <= 4:
            raise ValueError("Expected 1 to 4 slots")
        self._slots = [_Slot(i) for i in range(n_parallel)]
        self._available = threading.Condition()
        self._clock = 0

    @contextmanager
    def acquire(self, workspace_root, bit_id, adapter_scale=1.0, timeout=None, *,
                mode="default", policy_bit=None):
        if bit_id == "base":
            if type(adapter_scale) not in (int, float) or float(adapter_scale) != 0.0:
                raise ValueError("BASE route requires adapter_scale == 0.0")
        elif type(adapter_scale) not in (int, float) or not 0 < adapter_scale <= 1:
            raise ValueError("Expected adapter scale in (0, 1]")
        key = Path(workspace_root).resolve(), bit_id, float(adapter_scale)
        with self._available:
            if not self._available.wait_for(lambda: any(not s.busy for s in self._slots), timeout):
                raise TimeoutError("All slots busy")
            start = time.perf_counter()
            idle = [s for s in self._slots if not s.busy]
            # Parallel work can leave duplicate keys. Prefer the most recent hit.
            slot = min(idle, key=lambda s: (0, -s.last_used) if s.key == key else (1, s.last_used))
            hit = slot.key == key
            evicted = slot.key[1] if slot.key and not hit else None
            slot.key = key
            slot.busy = True
            lease = SlotLease(slot.slot_id, bit_id, key[2], hit, evicted,
                              (time.perf_counter() - start) * 1000, hit and slot.warm,
                              mode=mode, policy_bit=policy_bit)
        try:
            yield lease
        finally:
            with self._available:
                lease._active = False
                self._clock += 1
                slot.last_used = self._clock
                slot.warm = lease._warm
                slot.busy = False
                self._available.notify()

    def snapshot(self):
        with self._available:
            return [dict(slot_id=s.slot_id, bit_id=s.key[1] if s.key else None,
                         adapter_scale=s.key[2] if s.key else None, in_flight=s.busy, warm=s.warm)
                    for s in self._slots]


def gemma_tool_messages(messages):
    """Gemma 4 reads tool results as <tool_response> user turns, not a tool role."""
    if not any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
        return messages

    def parts(content):
        return content if isinstance(content, list) else [{"type": "text", "text": content or ""}]

    def render_body(body):
        if isinstance(body, list):
            texts = [p["text"] for p in body if isinstance(p, dict) and isinstance(p.get("text"), str)]
            if texts:
                return "\n".join(texts)
            return json.dumps(body, ensure_ascii=False)
        return "" if body is None else str(body)

    def merge_user(prev, nxt):
        old, new = prev.get("content") or "", nxt.get("content") or ""
        both = (f"{old}\n\n{new}" if isinstance(old, str) and isinstance(new, str)
                else [*parts(old), *parts(new)])
        return {**prev, "content": both}

    merged = []
    synthetic_last = False
    pending_calls = {}
    i = 0
    while i < len(messages):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "tool":
            run = []
            while i < len(messages) and isinstance(messages[i], dict) and messages[i].get("role") == "tool":
                run.append(messages[i])
                i += 1
            if len(run) > 1 and pending_calls:
                run = [item for _, item in sorted(
                    enumerate(run),
                    key=lambda pair: (
                        pending_calls.get(pair[1].get("tool_call_id"), (len(pending_calls) + pair[0], None))[0],
                        pair[0],
                    ),
                )]
            blocks = []
            for item in run:
                cid = item.get("tool_call_id")
                _, fn_name = pending_calls.get(cid, (None, None))
                if not fn_name and isinstance(item.get("name"), str) and item["name"]:
                    fn_name = item["name"]
                attrs = []
                if len(run) > 1:
                    if fn_name:
                        attrs.append(f'name="{fn_name}"')
                    if isinstance(cid, str) and cid:
                        attrs.append(f'id="{cid}"')
                tag = f"<tool_response {' '.join(attrs)}>" if attrs else "<tool_response>"
                blocks.append(f"{tag}\n{render_body(item.get('content'))}\n</tool_response>")
            syn = {"role": "user", "content": "\n\n".join(blocks)}
            if merged and isinstance(merged[-1], dict) and merged[-1].get("role") == "user":
                merged[-1] = merge_user(merged[-1], syn)
            else:
                merged.append(syn)
            synthetic_last = True
            pending_calls = {}
            continue

        if isinstance(m, dict) and m.get("role") == "assistant":
            calls = m.get("tool_calls") or []
            pending_calls = {}
            for idx, call in enumerate(calls):
                if isinstance(call, dict):
                    cid = call.get("id")
                    fn = call.get("function")
                    fn_name = fn.get("name") if isinstance(fn, dict) and isinstance(fn.get("name"), str) else None
                    if isinstance(cid, str) and cid:
                        pending_calls[cid] = (idx, fn_name)
        elif isinstance(m, dict) and m.get("role") == "user":
            pending_calls = {}
            if synthetic_last and merged and isinstance(merged[-1], dict) and merged[-1].get("role") == "user":
                merged[-1] = merge_user(merged[-1], m)
                synthetic_last = False
                i += 1
                continue

        merged.append(m)
        synthetic_last = False
        i += 1
    return merged


class LocalBackend:
    """Persistent, proxy-free connection pool for a dedicated loopback llama-server."""

    def __init__(self, registry: AdapterRegistry, port=8081, model="local", timeout=120, *, api_key=None):
        import httpx

        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid backend port")
        self.registry = registry
        self.model = model
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                                   headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
                                   timeout=timeout, follow_redirects=False)

    def close(self):
        self.client.close()

    def __call__(self, lease: SlotLease, messages, *, timeout=None):
        if not lease._active or not 0 <= lease.slot_id < self.registry.n_parallel:
            raise ValueError("Invalid or expired slot")
        is_base = lease.bit_id == "base"
        if not is_base and lease.bit_id not in self.registry.ids:
            raise ValueError("Bit not loaded")
        from cli.knurl_profiles import generation_policy

        self.registry.verify_adapter(lease.bit_id)
        policy = generation_policy(
            lease.policy_bit or lease.bit_id,
            full_file_chars=lease.full_file_chars,
            mode=lease.mode,
            base_size=self.registry.base_size,
        )
        sent_messages = gemma_tool_messages(messages) if self.registry.base_size == "26b" else messages
        retry = any(m["role"] == "assistant" for m in sent_messages)
        # Preserve full answer-token headroom whenever selective short reasoning is active.
        total_max_tokens = policy.max_tokens + (policy.reasoning_budget if policy.reasoning_enabled else 0)
        if is_base:
            lora_payload = self.registry.zero_lora_payload()
        else:
            spec = self.registry.adapters[self.registry.ids[lease.bit_id]]
            eff_scale = lease.adapter_scale if not spec.baked else min(1.0, lease.adapter_scale)
            lora_payload = [dict(id=self.registry.ids[lease.bit_id], scale=eff_scale)]
        payload = dict(model=self.model, messages=sent_messages, max_tokens=total_max_tokens,
                       temperature=policy.turn2_temperature if retry else policy.turn1_temperature,
                       id_slot=lease.slot_id, cache_prompt=lease._warm,
                       chat_template_kwargs=dict(enable_thinking=policy.reasoning_enabled),
                       lora=lora_payload)
        if policy.reasoning_enabled and policy.reasoning_budget > 0:
            payload["reasoning_budget_tokens"] = policy.reasoning_budget
        # Disable prefix reuse until this exact key has completed a call successfully.
        # This also covers a check-only lease, an interrupted request or a retry.
        lease._warm = False
        response = self.client.post("/v1/chat/completions", json=payload,
                                    **({"timeout": timeout} if timeout is not None else {}))
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"]
        metrics = extract_timing_metrics(data, 0, 0)
        lease.cached_tokens = int(metrics["cached_tokens"])
        lease.prompt_ms = float(metrics["prompt_ms"])
        # Newer servers report cache_n even with cache_prompt off. Reused tokens only
        # matter if another workspace or adapter held this slot before the lease.
        if (data.get("id_slot", lease.slot_id) != lease.slot_id
                or (not payload["cache_prompt"] and lease.evicted_bit is not None
                    and lease.cached_tokens > 0)):
            raise RuntimeError("Backend violated slot isolation")
        usage = data.get("usage") or {}
        total = usage.get("total_tokens") or (metrics["prompt_tokens"] + metrics["predicted_tokens"])
        lease._warm = True
        return text, int(total)
