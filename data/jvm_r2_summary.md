# JVM R2 self-distillation
Authored 720 Stock prompts across 40 families, 192 hard tasks and 128 validation tasks across 10 separate families.
Replay uses 627 v1 train and 13 v1 validation rows to keep each skeleton at 11 or fewer per 640.
Nine pipeline tests passed. Self-test passed structural checks and skipped all 1,040 JVM runs because macOS lacked a JDK and kotlinc.
Dry run used 640 replay, 448 labeled reference substitutes and 192 hard rows. Train and validation each split evenly by language.
External JVM audit returned VERDICT: PASS with 336 skeletons, 0.9% largest and 8.6% top ten. Temporary archive deleted.
Stock was offline. Production verification, bundle creation and Kotlin performance evaluation remain pending.
On isolated Ubuntu with JDK 21, Kotlin 2.1, project dependencies and Stock served as Qwen3.5-9B-Q8_0, run
```sh
p=data/build_jvm_r2_selfdistill.py
python3 "$p" --self-test &&
python3 "$p" --generate-stock --base-url http://127.0.0.1:8090/v1 --out data/jvm_r2_stock.jsonl --workers 4 &&
python3 "$p" --assemble --cache data/jvm_r2_stock.jsonl &&
python3 scripts/audit_r2_bundle.py dist/knurl_jvm_r2_bundle.tar.gz --kind jvm
```
