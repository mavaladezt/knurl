"""Cache parsed reward policy by exact content without sharing mutable state."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=16)
def _parse(source: str) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(source)


def load_policy(path: Path | str) -> dict[str, Any]:
    return deepcopy(_parse(Path(path).read_text(encoding="utf-8")))
