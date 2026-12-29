import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import build_go_r2_selfdistill as builder


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.task = next(builder.problems())
        self.answer = "```go\n" + self.task.answer + "```"
        self.exclusions = builder.Exclusions()

    def test_specs(self):
        tasks = list(builder.problems())
        self.assertEqual(
            Counter(p.group for p in tasks), {"stock": 960, "hard": 240, "val": 160}
        )
        self.assertEqual(len({p.prompt for p in tasks}), 1360)
        self.assertEqual(len({p.key for p in tasks}), 1360)
        held = {p.family for p in tasks if p.group == "val"}
        self.assertEqual(len(held), 10)
        self.assertTrue(held.isdisjoint(p.family for p in tasks if p.group != "val"))
        self.assertTrue(all("func TestPolicy" in p.tests for p in tasks))

    def test_filters(self):
        for text in ["ExErCiSm", "mbpp", "a" * 12289, "func ProduceInts(){}"]:
            self.assertFalse(self.exclusions.clean("test", [{"content": text}]))

    def test_repair_and_resume(self):
        calls = []

        def request(url, payload=None):
            if not payload:
                return {"data": [{"id": "Qwen3.5-9B-Q8_0"}]}
            calls.append(len(payload["messages"]))
            self.assertEqual((payload["temperature"], payload["top_p"]), (0.7, 0.95))
            return {"choices": [{"message": {"content": self.answer}}]}

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(builder, "request", request),
            patch.object(builder, "go_test", side_effect=["fail", ""]),
        ):
            args = SimpleNamespace(
                workers=1, base_url="local", out=Path(d) / "test", limit=1
            )
            builder.generate(args, [self.task], self.exclusions)
            rows = args.out.read_bytes().splitlines(keepends=True)
            self.assertEqual(calls, [2, 4])
            self.assertEqual(len(rows), 1)
            self.assertTrue(json.loads(rows[0])["repaired"])
            self.assertEqual(json.loads(rows[0])["answer"], self.answer)
            args.out.write_bytes(b"".join(rows) + b'{"tas')
            builder.generate(args, [self.task], self.exclusions)
            self.assertEqual(args.out.read_bytes(), b"".join(rows))

    def test_exhaustion(self):
        with (
            patch.object(
                builder,
                "request",
                return_value={"choices": [{"message": {"content": self.answer}}]},
            ),
            patch.object(builder, "go_test", return_value="fail") as test,
        ):
            rows = list(
                builder.sample(self.task, "local", "model", self.exclusions, [])
            )
            self.assertEqual(len(rows), 2)
            self.assertEqual(test.call_count, 3)
            self.assertFalse(any(row["passed"] for row in rows))

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "dist/knurl_go_v2_1_bundle.tar.gz").is_file(),
        "requires local training bundle dist/knurl_go_v2_1_bundle.tar.gz",
    )
    def test_legacy_counts_and_stock_floor(self):
        tasks = list(builder.problems())
        stock = [p for p in tasks if p.group == "stock"]
        refs = {p.key: p.answer for p in tasks}
        with tempfile.TemporaryDirectory() as d, patch.object(builder, "verify") as verify:
            args = SimpleNamespace(cache=Path(d) / "cache", out=Path(d) / "go.tar.gz",
                                   dry_run=False, workers=1)
            def populate(n):
                with args.cache.open("w") as f:
                    for i, p in enumerate(stock):
                        for attempt in range(i % 8 + 1 if i < 8 else 2):
                            row = dict(task_id=p.key, spec=builder.fingerprint(p),
                                       model="Qwen3.5-9B-Q8_0", attempt=attempt,
                                       passed=i < n, repaired=False,
                                       answer="```go\n" + p.answer.rstrip() + "\n```")
                            print(json.dumps(row), file=f)

            populate(249)
            with self.assertRaisesRegex(ValueError, "at least 250"):
                builder.assemble(args, tasks, refs, self.exclusions)
            populate(250)
            builder.assemble(args, tasks, refs, self.exclusions)
            train, val = builder.load_bundle(args.out)
            self.assertEqual((len(train), len(val)), (1600, 160))
            self.assertEqual(sum(r["provenance"] == "stock" for r in train), 250)
            fill = [r for r in train if r.get("source") == "authored_cleanroom_fallback"]
            self.assertEqual(len(fill), 470)
            self.assertTrue({r["task_id"] for r in fill} <= {p.key for p in stock[250:]})
            self.assertEqual(len(verify.call_args.args[0]), 1120)

    def test_balanced_early_stop(self):
        tasks = list(builder.problems())

        def sample(p, url, model, exclusions, previous):
            yield dict(task_id=p.key, spec=builder.fingerprint(p), model=model,
                       attempt=0, passed=True, repaired=False, answer=p.answer)

        models = {"data": [{"id": "Qwen3.5-9B-Q8_0"}]}
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(builder, "request", return_value=models),
            patch.object(builder, "sample", sample),
        ):
            args = SimpleNamespace(out=Path(d) / "cache", workers=4, early_stop=True,
                                   limit=None, base_url="local")
            builder.generate(args, tasks, self.exclusions)
            builder.generate(args, tasks, self.exclusions)
            records = builder.read_cache(args.out, tasks)
            counts = Counter(p.family for p in tasks if records.get(p.key))
            self.assertEqual(sum(counts.values()), 750)
            self.assertEqual(set(counts.values()), {18, 19})
