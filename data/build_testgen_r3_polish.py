"""Generate witness suites by differential execution on concrete input streams."""
import random
import tempfile
from pathlib import Path
import shutil
import subprocess

if __package__:
    from . import r3_common as common
else:
    import r3_common as common
from data.generate_testgen_v1 import generate, render, suite
from verifier.testgen_sandbox import (EXT, Mutant, TestGenTask, initial_messages,
                                      valid_tests, verify_testgen_candidate)

# Stream predicate and plausible boundary or state mutation.
RULES = {
    'credit_limit': ('a + x <= K', 'a + x < K'),
    'drawdown': ('a - x >= K', 'a - x > K'),
    'diagonal': ('x - i == K', 'x + i == K'),
    'negative_marker': ('x == -K', 'x == K'),
    'outside_radius': ('x * x > K * K', 'x * x >= K * K'),
    'frame_tail': ('i % K == K - 1', 'i % K == 0'),
    'bounded_debit': ('x < 0 && x >= -K', 'x < 0 && x > -K'),
    'checksum': ('(x + i) % K == 0', 'x % K == 0'),
    'odd_packet': ('i % 2 == 1 && x >= K', 'i % 2 == 1 && x > K'),
    'escape': ('x == K || x == -K', 'x == K'),
    'underflow': ('x + i < -K', 'x + i <= -K'),
    'late_signal': ('i >= K && x != 0', 'i > K && x != 0'),
}
FOLDS = {
    'weighted': ('a + (i + 1) * x', 'a + i * x'),
    'last_slot': ('i + 1', 'i'),
    'alternating': ('x - a', 'a - x'),
    'distance': ('a + 1 + (x - K) * (x - K)', 'a + 1 + (x + K) * (x + K)'),
}


def function(code, name):
    scope = {}
    exec(code, scope)
    return scope[name]


def witnesses(functions, k, seed):
    ref, *mutants = functions
    rng = random.Random(seed)
    alphabet = [0, -1, 1, k, -k, k-1, -k-1, k+1, 2*k]
    pool = [[], [k], [-k], [0], [k, -k, k]]
    pool += [rng.choices(alphabet, k=rng.randint(2, 12)) for _ in range(500)]
    cases = [[], rng.choice(pool[5:])]
    for mutant in mutants:
        hits = [xs for xs in pool if ref(xs) != mutant(xs)]
        if not hits:
            raise ValueError(seed)
        if not any(ref(xs) != mutant(xs) for xs in cases):
            cases.append(rng.choice(sorted(hits,key=len)[:10]))
    return [(xs, ref(xs)) for xs in cases]


def task(lang, rule, fold, k):
    family = rule+'_'+fold
    name = family+'_'+str(k)
    if lang == 'go':
        name = name.title().replace('_','')
    c, b = RULES[rule]
    u, v = FOLDS[fold]
    exprs = [(x.replace('K',str(k)), y.replace('K',str(k))) for x,y in [(c,u),(b,u),(c,v)]]
    funcs = [function(render('python',name,e),name) for e in exprs]
    cases = witnesses(funcs,k,name+lang)
    codes = [render(lang,name,e) for e in exprs]
    stub, answer = suite(lang,name,cases)
    mutants = [Mutant('guard','selection boundary',codes[1]), Mutant('state','wrong state update',codes[2])]
    return TestGenTask(lang+'_'+name, family, lang,
        f'Test {name} on signed integer streams (up to 12 entries, -20 to 20). Exercise the selection rule and state update.',
        'solution.'+EXT[lang], codes[0], mutants, stub, answer, fold), cases


def check_python(t):
    src = common.strip_fences(t.reference_tests)
    for i, impl in enumerate([t.reference_code]+[m.code for m in t.mutants]):
        ns = {}
        exec(impl, ns)
        exec(src.split('\n',1)[1], ns)
        test, = [fn for key,fn in ns.items() if key.startswith('test_')]
        try:
            test()
        except AssertionError:
            if not i:
                raise
        else:
            if i:
                raise ValueError('survivor '+t.task_id)


def cargo_check(tasks):
    # Build once and require the exact per-test outcome for all three versions.
    modules = []
    expected = set()
    for t in tasks:
        for i, code in enumerate([t.reference_code]+[m.code for m in t.mutants]):
            name = f'{t.task_id}_v{i}'
            modules.append(f'mod {name} {{\n{code}\n{common.strip_fences(t.reference_tests)}\n}}')
            status = 'FAILED' if i else 'ok'
            expected.add(f'test {name}::test_{t.task_id.removeprefix("rust_")} ... {status}')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/'Cargo.toml').write_text('[package]\nname="streams"\nversion="0.1.0"\nedition="2021"\n[lib]\npath="lib.rs"\n')
        (root/'lib.rs').write_text('\n'.join(modules))
        cargo = shutil.which('cargo') or str(Path.home()/'.cargo/bin/cargo')
        result = subprocess.run([cargo,'test','--offline','--lib','--','--test-threads=1'],
                                cwd=tmp,text=True,capture_output=True,timeout=180)
        missing = expected - set(result.stdout.splitlines())
        if missing or result.returncode != 101:
            raise ValueError((sorted(missing)[:3],result.stderr[-1200:],result.stdout[:300]))
        print(f'Cargo verified {len(tasks)} suites and {2*len(tasks)} mutant kills')


def build(strict=False):
    rust_tasks = []
    node_checks = []
    native = dict(go='go',rust='rustc',typescript='tsc')
    def row(t, cases=None):
        assert valid_tests(t,common.strip_fences(t.reference_tests)), t.task_id
        if t.language == 'python':
            check_python(t)
        if t.language=='rust':
            rust_tasks.append(t)
        if strict or (t.language in ('go','typescript') and shutil.which(native[t.language])):
            result = verify_testgen_candidate(t,t.reference_tests,reject_load_errors=True)
            if not result.tests_pass:
                raise ValueError((t.task_id,result))
        elif t.language == 'typescript' and shutil.which('node'):
            for i, impl in enumerate([t.reference_code]+[m.code for m in t.mutants]):
                checks = ' && '.join(f'{t.task_id[11:]}({xs}) === {y}' for xs,y in cases)
                node_checks.append('{'+impl.replace('export ','').replace(': number[]','').replace(': number','')
                                   +f'if (({checks}) !== {str(i==0).lower()}) throw Error("{t.task_id}");'+'}')
        return dict(task_id=t.task_id, family=t.family_id, language=t.language,
                    source='new' if cases else 'testgen_v1',
                    messages=initial_messages(t)+[dict(role='assistant',content=t.reference_tests)])

    from scripts.audit_r2_bundle import normalize_skeleton
    from collections import Counter
    shapes = Counter()
    archived = {r['messages'][1]['content']:r for r in common.replay('testgen_v1')[0]}
    train, val = [], []
    for r in generate():
        if r['language']=='python' and r['reference_code'].startswith('def ') and len(r['messages'])==3:
            if archived.get(r['messages'][1]['content'],{}).get('messages') == r['messages']:
                shape = normalize_skeleton(r["reference_tests"],"testgen")
                if shapes[shape] >= 15:
                    continue
                shapes[shape] += 1
                train.append(row(TestGenTask.from_dict(r)))
                if len(train)==40:
                    break
    assert len(train)==40
    for j, rule in enumerate(RULES):
        for fold in FOLDS:
            for k in range(2,8 if j<10 else 6):
                for lang in EXT:
                    (train if j<10 else val).append(row(*task(lang,rule,fold,k)))
    if shutil.which('cargo') or (Path.home()/'.cargo/bin/cargo').is_file():
        cargo_check(rust_tasks)
    if node_checks:
        subprocess.run(['node'],input='\n'.join(node_checks),text=True,check=True)
    return train,val


if __name__ == '__main__':
    common.main('testgen', build, ('go','rustc','cargo','tsc','node'))
