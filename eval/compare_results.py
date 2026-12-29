"""Print a markdown comparison table across all JSON reports in eval/results/."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    files = sorted(RESULTS_DIR.glob("*.json"))
    rows = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        model = data["model"]
        if model == "reference_dry_run":
            continue
        s = data["summary"]
        bc = s["by_category"]
        rows.append(
            {
                "model": model,
                "file": f.name,
                "fmt": s["format_valid@1"],
                "compile": s["compile@1"],
                "pass": s["pass@1"],
                "clippy": s["clippy_clean@1"],
                "cheat": s["anti_cheat_rate"],
                "reward": s["mean_reward"],
                "tok_s": s["median_tok_s"],
                "prefill": s.get("median_prompt_tok_s", 0.0),
                "p50": s["p50_latency_s"],
                "out_tok": s.get("median_completion_tokens", 0.0),
                "own": bc["ownership_borrow"]["pass@1"],
                "life": bc["lifetimes"]["pass@1"],
                "trait": bc["async_traits"]["pass@1"],
                "type": bc["type_ergonomics"]["pass@1"],
            }
        )

    rows.sort(key=lambda r: (r["pass"], r["tok_s"]), reverse=True)
    header = (
        f"{'Model':34s} | {'pass@1':6s} | {'comp@1':6s} | {'clippy':6s} | {'cheat':5s} | "
        f"{'rew':6s} | {'tok/s':6s} | {'p50s':5s} | {'out':5s} | "
        f"{'own':5s} {'life':5s} {'trt':5s} {'typ':5s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['model']:34s} | {r['pass']:5.1f}% | {r['compile']:5.1f}% | {r['clippy']:5.1f}% | {r['cheat']:4.1f}% | "
            f"{r['reward']:+6.3f} | {r['tok_s']:6.1f} | {r['p50']:5.2f} | {r['out_tok']:5.0f} | "
            f"{r['own']:5.1f} {r['life']:5.1f} {r['trait']:5.1f} {r['type']:5.1f}"
        )


if __name__ == "__main__":
    main()
