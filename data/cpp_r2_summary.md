# Cpp-R2 verified self-distillation
All 1,000 references passed --self-test under Apple Clang 21, C++20, ASan and UBSan. Five regression tests passed.
The Stock pool has 680 tasks in 40 families. Validation reserves 128 tasks in 10 separate families.
Dry run used 640 replay, 448 reference substitutes and 192 hard rows. Replay peaked at 11 per skeleton and 12 per family.
External audit returned VERDICT: PASS for 1,280 train and 128 validation rows, with 496 skeletons, 0.9% largest and 8.3% top ten.
The temporary archive was deleted. The Stock endpoint was unavailable, so production generation and audit remain pending.
Run on an isolated Ubuntu worker with Clang, sanitizer runtimes and the Stock Q8_0 base served as Qwen3.5-9B-Q8_0.
```sh
p=data/build_cpp_r2_selfdistill.py
python3 "$p" --self-test &&
python3 "$p" --generate-stock --base-url http://127.0.0.1:8090/v1 --out data/cpp_r2_stock.jsonl --workers 4 &&
python3 "$p" --assemble --cache data/cpp_r2_stock.jsonl &&
python3 scripts/audit_r2_bundle.py dist/knurl_cpp_r2_bundle.tar.gz --kind cpp
```
