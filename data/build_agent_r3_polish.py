"""Recover from a real failing run in the evaluator's Python-only workspace."""
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

if __package__:
    from . import r3_common as common
else:
    import r3_common as common
from verifier.agent_sandbox import AgentSandbox, AgentTask, SYSTEM, parse_tool_calls

# Extract declaration names from a restricted line-oriented source index.
FORMATS = ('go', 'rust', 'typescript', 'python', 'cli')
# corrected expression, defect, specification, independent fixture indices
POLICIES = [
    ('sorted(names)', 'names', 'sort ascending', [1, 3, 2, 0]),
    ('sorted(set(names))', 'sorted(names)', 'sort unique names', [1, 2, 0]),
    ('names[::-1]', 'names[1:]', 'reverse source order', [3, 2, 1, 0]),
    ('names[::2]', 'names[1::2]', 'retain even positions', [0, 2]),
    ('names[1::2]', 'names[::2]', 'retain odd positions', [1, 3]),
    ('names[:2]', 'names[:1]', 'take first two', [0, 1]),
    ('names[-2:]', 'names[-1:]', 'take last two', [2, 3]),
    ('names[1:]', 'names[:-1]', 'drop the first', [1, 2, 3]),
    ('names[:-1]', 'names[1:]', 'drop the last', [0, 1, 2]),
    ('sorted(names, reverse=True)', 'sorted(names)', 'sort descending', [0, 2, 1, 3]),
    ('names[1:] + names[:1]', 'names[1:]', 'rotate left', [1, 2, 3, 0]),
    ('names[-1:] + names[:-1]', 'names[:-1]', 'rotate right', [3, 0, 1, 2]),
]
DOMAINS = 'Cache Ledger Beam Valve Route Queue Parcel Gate Stamp Span Meter Frame Signal Batch Trace Bucket'.split()


def trajectory(params):
    lang, p, domain = params
    # Each fixture represents a different kind of declaration or CLI field.
    prefixes = {
        'go': [('func ', '('), ('type ', ' '), ('const ', ' '), ('var ', ' ')],
        'rust': [('pub fn ', '('), ('struct ', ' '), ('enum ', ' '), ('const ', ':')],
        'typescript': [('export class ', ' '), ('interface ', ' '), ('export function ', '('), ('type ', '=')],
        'python': [('def ', '('), ('async def ', '('), ('class ', ':'), ('import ', ' ')],
        'cli': [('--', '='), ('export ', '='), ('alias ', '='), ('command ', ' ')],
    }
    variant = DOMAINS.index(domain)
    prefix, sep = prefixes[lang][variant % 4]
    good, bad, intent, order = POLICIES[p]
    key = f'{lang}_{domain.lower()}'
    path = key + '.py'
    symbols = [x + domain for x in 'ZAMA']
    lines = ['  ' + prefix + x + sep + 'value' for x in symbols]
    lines.insert(1, 'comment ' + prefix + 'Extra' + sep)
    lines.append('comment ' + prefix + 'Trailer' + sep)
    expected = [symbols[i] for i in order]
    new = 'line.strip().startswith(prefix)'
    old = ['line.startswith(prefix)', 'line.strip().endswith(prefix)',
           'prefix in line', 'line.strip().startswith(prefix.upper())'][variant // 4]
    if old.endswith('upper())') and prefix.upper() == prefix:
        old = 'line.strip().startswith(prefix + prefix)'
    src = f'''def collect(lines):
    prefix = {prefix!r}
    names = []
    for line in lines:
        if {old}:
            names.append(line.strip()[len(prefix):].split({sep!r})[0])
    return {bad}
'''
    tests = f'''import unittest
from {key} import collect

class IndexTests(unittest.TestCase):
    def test_index(self):
        self.assertEqual(collect([]), [])
        self.assertEqual(collect({lines!r}), {expected!r})
'''
    prompt = (f'Repair {path} for the {domain} {lang} index. Match {prefix!r} at the start '
              f'after trimming indentation. Extract up to {sep!r}, then {intent} (zero-based). '
              'Keep tests locked. Inspect failures before retrying and report unresolved errors instead of looping.')
    task = AgentTask(f'{key}_{p}', prompt, {path: src, 'test_index.py': tests})
    msgs = [dict(role='system', content=SYSTEM), dict(role='user', content=prompt)]
    plan = [('read_file', dict(path=path)),
            ('edit_file', dict(path=path, old=old, new=new)),
            ('run_tests', {}),
            ('edit_file', dict(path=path, old='return '+bad, new='return '+good)),
            ('run_tests', {}), ('finish', {})]
    if variant % 3 == 0:
        plan.insert(3, ('read_file', dict(path='test_index.py')))
    with AgentSandbox(task) as box:
        runs = []
        assert not box.green
        for name, args in plan:
            raw = '<tool_call>'+json.dumps(dict(name=name, arguments=args))+'</tool_call>'
            assert parse_tool_calls(raw) == [(name,args)]
            out = box.dispatch(name,args)
            if name == 'run_tests':
                runs.append(out)
            msgs.extend([dict(role='assistant', content=raw), dict(role='tool', name=name, content=out)])
        assert 'Traceback' in runs[0] and 'AssertionError' in runs[0] and 'OK' in runs[1] and out == 'Finished', runs
    msgs.append(dict(role='assistant',content=f'{domain} now returns `{good}` for indented {lang} entries. Both tests pass.'))
    return dict(task_id=task.task_id, family=f'{lang}_{intent}', source='recovery', messages=msgs)


def build(strict=False):
    train, _ = common.replay('agent_v3_r2')
    prior = [dict(r, source='agent_v3_r2') for r in train if r['category']=='inspect_edit_verify'
             and 'OK' in r['messages'][-4]['content']][:200]
    assert len(prior)==200, len(prior)
    with ThreadPoolExecutor(6) as pool:
        fresh = list(pool.map(trajectory, product(FORMATS, range(10), DOMAINS)))
        val = list(pool.map(trajectory, product(FORMATS, range(10,12), DOMAINS)))[:128]
    return prior+fresh, val


if __name__ == '__main__':
    common.main('agent', build)
