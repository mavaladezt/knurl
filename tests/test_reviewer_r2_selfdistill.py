import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from data import build_reviewer_r2_selfdistill as builder


class ReviewerPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools = builder.catalog()

    def test_location_and_false_positive(self):
        bug = next(t for t in self.pools["stock"] if t.bug_line_hint)
        clean = next(t for t in self.pools["stock"] if not t.bug_line_hint)
        answer = builder.reference(bug)
        near = answer.replace(f'"line": {bug.bug_line_hint}', f'"line": {bug.bug_line_hint+1}')
        self.assertTrue(builder.verify_reviewer_candidate(bug, near).passed)
        self.assertFalse(builder.passes(bug, near))
        self.assertFalse(builder.passes(clean, answer))
        self.assertFalse(builder.passes(bug, answer.replace(bug.expected_category, "clean")))
        self.assertFalse(builder.passes(bug, answer + " extra"))
        self.assertFalse(builder.passes(bug, answer.replace('"reason":', '"reason":"a","reason":')))

    def test_resume_and_retry(self):
        tasks = self.pools["stock"][:2]
        def response(raw):
            return io.BytesIO(json.dumps(dict(model=builder.MODEL, choices=[
                dict(message=dict(content=raw))])).encode())
        raws = ["invalid"] * 4 + [builder.reference(t) for t in tasks for _ in range(4)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                builder.urllib.request, "urlopen", side_effect=map(response, raws)) as post:
            args = Namespace(out=Path(tmp)/"cache.jsonl", limit=1, workers=1, base_url="http://localhost/v1")
            for count in (8, 12, 12):
                builder.generate_stock(tasks, args)
                self.assertEqual(post.call_count, count)
            cache = builder.cached(args.out, tasks)
            self.assertEqual([len(cache[t.task_id]) for t in tasks], [8, 4])
            with self.assertRaises(ValueError):
                builder.select(tasks, cache, False)
            args.out.write_text(args.out.read_text().replace(builder.MODEL, "other"))
            with self.assertRaises(ValueError):
                builder.cached(args.out, tasks)

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "dist/knurl_reviewer_v1_bundle.tar.gz").is_file(),
        "requires local training bundle dist/knurl_reviewer_v1_bundle.tar.gz",
    )
    def test_replay(self):
        replay = builder.replay()
        self.assertEqual(len(replay), 384)
        self.assertLessEqual(max(builder.Counter(map(builder.skeleton, replay)).values()), 6)
        self.assertLessEqual(max(builder.Counter(r["family"] for r in replay).values()), 17)

    def test_disjoint(self):
        train = self.pools["stock"] + self.pools["hard"]
        held = {t.family_id for t in self.pools["val"]}
        self.assertEqual(len(held), 10)
        self.assertTrue(held.isdisjoint(t.family_id for t in train))
        self.assertEqual(len({t.family_id for t in self.pools["stock"]}), 41)

    def test_local_python_behavior(self):
        # Execute only the locally authored fixtures. Model responses never enter here.
        from data.reviewer_r2_lib.rules import rule
        from data.reviewer_r2_lib.optional import optional
        from data.reviewer_r2_lib.windows import window, DOMAINS
        for fn, count in ((rule, 119), (optional, 119), (window, 128)):
            for i in range(count):
                name = DOMAINS[i % 10] if fn is window else "reading"
                for clean in (True, False):
                    before, after, line, _ = fn("python", name, i, clean)
                    def run(src):
                        scope = {}
                        exec(src, scope)
                        key = next(k for k in scope if k.startswith("total_")) if fn is rule else name
                        inputs = list(range(32 if fn is window else 101))
                        if fn is optional:
                            inputs.append(None)
                        return [scope[key](x) for x in inputs]
                    expected = run(before)
                    try:
                        actual = run(after)
                    except TypeError as error:
                        self.assertIs(fn, optional)
                        self.assertFalse(clean)
                        self.assertEqual(error.__traceback__.tb_next.tb_next.tb_lineno, line)
                    else:
                        self.assertEqual(expected == actual, clean)

    def test_cache_sample_counts_and_prompt(self):
        tasks = self.pools["stock"][:8]
        records = [dict(task_id=t.task_id, prompt=builder.fingerprint(t), model=builder.MODEL,
                        samples=["invalid"] * n) for n, t in enumerate(tasks, 1)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.jsonl"
            path.write_text("\n".join(map(json.dumps, records)))
            self.assertEqual(len(builder.cached(path, tasks)), 8)
            for change in (dict(samples=[]), dict(samples=["invalid"] * 9), dict(prompt="old")):
                path.write_text(json.dumps(records[0] | change))
                with self.assertRaises(ValueError):
                    builder.cached(path, tasks)

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "dist/knurl_reviewer_v1_bundle.tar.gz").is_file(),
        "requires local training bundle dist/knurl_reviewer_v1_bundle.tar.gz",
    )
    def test_stock_shortfall(self):
        tasks = self.pools["stock"]
        buggy = [t for t in tasks if t.expected_verdict == "reject"][:168]
        clean = next(t for t in tasks if t.expected_verdict == "approve")
        cache = {t.task_id: ["invalid"] for t in tasks}
        for t in buggy[:119]:
            cache[t.task_id] = [builder.reference(t)]
        with self.assertRaisesRegex(ValueError, "120"):
            builder.select(tasks, cache, False)
        for t in buggy[119:] + [clean]:
            cache[t.task_id] = [builder.reference(t)]
        wins = {t.task_id: cache[t.task_id] for t in buggy + [clean]}
        with self.assertRaisesRegex(ValueError, "86 clean"):
            builder.select(tasks, wins, False)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "reviewer.tar.gz"
            path = Path(tmp) / "stock.jsonl"
            with path.open("w") as stream:
                for t in tasks:
                    record = dict(task_id=t.task_id, prompt=builder.fingerprint(t), model=builder.MODEL,
                                  samples=cache[t.task_id] * (4 if t.task_id in wins else 8))
                    print(json.dumps(record), file=stream)
            builder.assemble(self.pools, dest, builder.cached(path, tasks), False)
            train, val = builder.load_bundle(dest)
        self.assertEqual((len(train), len(val)), (960, 128))
        verdicts = [json.loads(builder.strip_fences(r["messages"][-1]["content"]))["verdict"]
                    for r in train]
        self.assertEqual(verdicts.count("approve"), 288)
        self.assertLessEqual(max(builder.Counter(r["family"] for r in train).values()), 43)
        rows = [r for r in train if r["source"] in (builder.MODEL, "authored_cleanroom_fallback")]
        self.assertEqual(len(rows), 288)
        self.assertEqual(sum(r["category"] == "clean" for r in rows), 86)
        self.assertEqual({r["task_id"] for r in rows if r["source"] == builder.MODEL},
                         {t.task_id for t in buggy + [clean]})
        self.assertEqual(len({r["task_id"] for r in rows}), 288)
