# Zig R2 self-distillation
824 authored tasks across 72 families include 552 Stock prompts, 144 hard tasks and 128 validation tasks in 10 held-out families.
Six Python tests passed. Local --self-test skipped compilation because Zig 0.14.0 was unavailable.
Dry run used 384 replay, 432 reference substitutes and 144 hard rows, plus 128 validation rows.
External audit returned VERDICT: PASS with 461 skeletons, 0.9% largest and 9.4% top ten. Temporary archive deleted.
The 1.8% cap uses 960 train rows. The 46 clean v1 train skeletons support only 276 rows under a replay-only cap.
No Stock endpoint was available locally. Production generation, Zig verification and final audit remain pending.
Run on an isolated Ubuntu worker with Zig 0.14.0 and Stock Qwen3.5-9B Q8_0 served on port 8090.
```sh
p=data/build_zig_r2_selfdistill.py
python3 "$p" --self-test &&
python3 "$p" --generate-stock --base-url http://127.0.0.1:8090/v1 --out data/zig_r2_stock.jsonl --workers 4 &&
python3 "$p" --assemble --cache data/zig_r2_stock.jsonl &&
python3 scripts/audit_r2_bundle.py dist/knurl_zig_r2_bundle.tar.gz --kind zig
```
