"""Build the Go v2 or v2_1 bundle using the shared Astra dataset rules."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import build_go_v1_dataset as v1
from training.build_ts_v2_dataset import build, parse_ratios
from verifier.go_sandbox import extract_go_candidate


def go_prompt(task):
    if "broken_files" in task:
        return v1.build_go_mf_messages(v1.GoMultiFileTask.from_dict(task))
    support = {path: body for path, body in task.get("extra_files", {}).items()
               if not path.endswith("_test.go")}
    return v1.build_go_initial_messages(v1.GoTask.from_dict(dict(task, extra_files=support)))


def main():
    build("go", v1, go_prompt, extract_go_candidate, (50, 12, 25), 250,
          ("exercism", "v2"), **parse_ratios(__doc__, ("v2", "v2_1")))


if __name__ == "__main__":
    main()
