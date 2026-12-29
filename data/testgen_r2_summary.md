# TestGen R2
640 Stock prompts across 40 families, 192 independent hard suites across 12 families and 128 validation suites across 10 held-out families. All new tasks request complete Python files.
Local verification passed 960/960 references and killed 2,880/2,880 mutants. All 23 pipeline and evaluator tests passed.
Dry run used 384 replay rows, 384 authored substitutes and 192 hard rows plus 128 validation rows. Replay maxima were 6 per skeleton and 17 per family.
External testgen audit returned **VERDICT: PASS** with 740 skeletons, 0.6% maximum and 6.2% top ten. Temporary archive deleted.
Stock endpoint unavailable. Zero Stock rows generated locally. Production archive pending.
On an isolated Ubuntu worker with Python 3.11+, pytest and llama.cpp, run from the repo root. Set STOCK_GGUF to the unmodified Qwen3.5-9B Q8_0 file.
```bash
python3 data/build_testgen_r2_selfdistill.py --self-test
llama-server -m "$STOCK_GGUF" --alias Qwen3.5-9B-Q8_0 --reasoning off --port 8090 -np 4 -c 32768 # separate terminal
python3 data/build_testgen_r2_selfdistill.py --generate-stock --base-url http://127.0.0.1:8090/v1 --out data/testgen_r2_stock.jsonl --workers 4
python3 data/build_testgen_r2_selfdistill.py --assemble --cache data/testgen_r2_stock.jsonl
python3 scripts/audit_r2_bundle.py dist/knurl_testgen_r2_bundle.tar.gz --kind testgen
```
