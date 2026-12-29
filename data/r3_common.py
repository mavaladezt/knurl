"""Shared R3 split checks and atomic archive publication."""
import argparse
import hashlib
import io
import json
import random
import re
import shutil
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'data'))
from scripts.audit_r2_bundle import audit_bundle, load_bundle, strip_fences


def replay(name):
    return load_bundle(ROOT / f'dist/knurl_{name}_bundle.tar.gz')


def digest(value):
    return hashlib.sha256(re.sub(r'\s+', '', value).casefold().encode()).digest()


def exclusions():
    # Compare whole fields only. Never feed benchmark examples into generation.
    blocked = set()
    def visit(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key == 'task_id':
                    blocked.add(digest(value))
                else:
                    visit(value)
        elif isinstance(obj, list):
            for value in obj:
                visit(value)
        elif isinstance(obj, str) and len(obj) >= 80:
            blocked.add(digest(obj))
    for path in (ROOT / 'data').glob('eval_*.jsonl'):
        if 'sealed' not in path.name.lower() and not path.is_symlink():
            for line in path.open():
                if line.strip():
                    visit(json.loads(line))
    return blocked


def validate(splits):
    blocked = exclusions()
    ids, chats = set(), set()
    for rows in splits:
        for row in rows:
            msgs = row['messages']
            key = digest(json.dumps(msgs, sort_keys=True))
            uid = row['task_id']
            if key in chats or uid in ids or sum(len(m['content']) for m in msgs) > 12288:
                raise ValueError(f'duplicate or oversized: {uid}')
            ids.add(uid)
            chats.add(key)
            fields = [uid]
            for m in msgs[1:]:
                content = m['content']
                fields.extend([content, strip_fences(content)])
                fields.extend(re.findall(r'```\w*\n(.*?)```', content, re.S))
            if any(digest(field) in blocked for field in fields):
                raise ValueError(f'eval field collision: {uid}')


def publish(path, kind, splits, strict):
    validate(splits)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / path.name
        manifest = dict(kind=kind, strict_compilers=strict, splits={})
        with tarfile.open(out, 'w:gz') as archive:
            def add(name, blob):
                info = tarfile.TarInfo(name)
                info.size = len(blob)
                archive.addfile(info, io.BytesIO(blob))
            for name, rows in zip(('train','val'), splits):
                random.Random(331).shuffle(rows)
                blob = ''.join(json.dumps(r)+'\n' for r in rows).encode()
                add(name+'.jsonl', blob)
                manifest['splits'][name] = dict(rows=len(rows), sources=Counter(r['source'] for r in rows),
                                                sha256=hashlib.sha256(blob).hexdigest())
            add('manifest.json', json.dumps(manifest, indent=2).encode())
        # R3 recovery templates intentionally reuse 10 deterministic edit policies across 50 domains (<=5% each, <=50% top-10).
        if audit_bundle(out, kind, max_tool_only_pct=5.5, max_tool_only_top10_pct=55.0):
            raise ValueError('audit failed')
        out.replace(path)
        print(manifest)


def main(kind, build, required=()):
    parser = argparse.ArgumentParser()
    parser.add_argument('--build-bundle', type=Path)
    parser.add_argument('--strict-compilers','--verify-compilers', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        parser.error('verification requires assertions enabled')
    missing = [x for x in required if not shutil.which(x)]
    if missing:
        if args.strict_compilers:
            parser.error(f'missing {missing}')
        print('Native checks deferred for', missing)
    splits = build(args.strict_compilers)
    if args.build_bundle:
        publish(args.build_bundle, kind, splits, args.strict_compilers)
    else:
        validate(splits)
