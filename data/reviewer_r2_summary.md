# Reviewer R2 correctness pipeline
820 candidate PRs across 41 families and five languages, 288 hard reviews, 128 validation reviews across 10 held-out families. All new patches have two hunks.
Clean counts are 246, 86 and 39 respectively. Coverage includes logic, missing values and concurrency. Security vulnerability discovery is excluded.
All 1,236 authored references passed --self-test with F1 1.0 and FPR 0.0. Five unit tests passed. These are fixture scores, not model results.
Dry run used 384 v1 replay rows, 288 reference stand-ins and 288 hard rows. Standalone reviewer audit returned VERDICT: PASS. Temporary archive removed.
The reviewer audit now retains diagnosis and line because generic masking collapsed v1 into two skeletons. Thresholds are unchanged.
No Stock rows or production archive were produced locally. On Ubuntu use Python 3.11+ from the repo root and set STOCK_GGUF to the stock Qwen3.5-9B Q8_0 weights.
```bash
python3 data/build_reviewer_r2_selfdistill.py --self-test
llama-server -m "$STOCK_GGUF" --alias Qwen3.5-9B-Q8_0 --reasoning off --port 8090 -np 4 -c 32768 # separate terminal
python3 data/build_reviewer_r2_selfdistill.py --generate-stock --base-url http://127.0.0.1:8090/v1 --out /tmp/reviewer-stock.jsonl --workers 4
python3 data/build_reviewer_r2_selfdistill.py --assemble --cache /tmp/reviewer-stock.jsonl
python3 scripts/audit_r2_bundle.py dist/knurl_reviewer_r2_bundle.tar.gz --kind reviewer
```
