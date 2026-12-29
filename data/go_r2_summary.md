# Go R2 self-distillation
1,360 unique specs across 62 families with race harnesses. Stock pool 960 (40 families), hard 240 (12), held-out validation 160 (10).
Dry run only — 1,600 train (640 replay, 720 reference placeholders, 240 hard) and 160 validation. Replay maxima were 14 per family and 1 per skeleton.
External Go audit returned **VERDICT: PASS** on the dry run. Maximum chat was 11,112 characters. Temporary archive deleted.
Four Python tests passed. Local `--self-test` blocked before compilation (Go missing, download approval failed). 0/1,360 Go references verified locally.
Stock endpoint offline. 0 Stock rows generated and no production archive built.
On an isolated Ubuntu worker with Python 3.11+, Go 1.24+, GCC, CGO enabled and llama.cpp, run from the repository root. Set STOCK_GGUF to the unmodified Qwen3.5-9B Q8_0 file.
```bash
python3 data/build_go_r2_selfdistill.py --self-test
llama-server -m "$STOCK_GGUF" --alias Qwen3.5-9B-Q8_0 --reasoning off --port 8090 -np 4 -c 32768 # separate terminal
python3 data/build_go_r2_selfdistill.py --generate-stock --base-url http://127.0.0.1:8090/v1 --workers 4 --out data/go_r2_stock.jsonl
python3 data/build_go_r2_selfdistill.py --assemble --cache data/go_r2_stock.jsonl
python3 scripts/audit_r2_bundle.py dist/knurl_go_r2_bundle.tar.gz --kind go
```
