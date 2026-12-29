"""Compose independent sequence algorithms with reducers and verify against slow oracles."""
import asyncio
import copy
import itertools
import math
import textwrap
from collections import Counter

if __package__:
    from . import r3_common as common
else:
    import r3_common as common
import generate_train_py_v1 as repairs
import generate_train_py_v3_r2 as prior


def reach(xs,k):
    seen = {0} if xs else set()
    for _ in xs:
        seen |= {i+d for i in seen for d in (xs[i], k) if 0<=i+d<len(xs)}
    return sorted(seen)


def independent(xs,k):
    return [max(sum(xs[i] for i in subset) for size in range(n+1)
                for subset in itertools.combinations(range(n),size)
                if all(b-a>=k for a,b in itertools.pairwise(subset))) for n in range(1,len(xs)+1)]


# (name, contract, solution body, independent small-input oracle)
STAGES = [
('jumps','sorted indices reachable from index 0 via i+xs[i] or i+K, ignoring out-of-range jumps', '''
from collections import deque
queue = deque([0]) if xs else deque()
seen = set(queue)
while queue:
    i = queue.popleft()
    for j in (i + xs[i], i + K):
        if 0 <= j < len(xs) and j not in seen:
            seen.add(j)
            queue.append(j)
v = sorted(seen)''', reach),
('spaced','for each nonempty prefix, maximum subset sum with selected indices at least K apart (empty subset allowed)', '''
dp = [0]
for i, x in enumerate(xs, 1):
    dp.append(max(dp[-1], x + dp[max(0, i-K)]))
v = dp[1:]''', independent),
('warmer','for each item, K times the distance to the next strictly larger item, or zero if absent', '''
v = [0] * len(xs)
stack = []
for j, x in enumerate(xs):
    while stack and xs[stack[-1]] < x:
        i = stack.pop()
        v[i] = K * (j-i)
    stack.append(j)''',lambda a,k:[next((k*(j-i) for j in range(i+1,len(a)) if a[j]>x),0) for i,x in enumerate(a)]),
('coverage','lengths from left to right of merged touching or overlapping intervals [x,x+K)', '''
v = []
end = None
for x in sorted(xs):
    if end is None or x > end:
        v.append(K)
    else:
        v[-1] += x + K - end
    end = x + K''',lambda a,k:[len(list(g)) for _,g in itertools.groupby(enumerate(sorted({x+i for x in a for i in range(k)})),lambda z:z[1]-z[0])]),
('runs','lengths of consecutive runs of equal residues modulo K', '''
from itertools import groupby
v = [sum(1 for _ in group) for _, group in groupby(xs, key=lambda x: x % K)]''',
lambda a,k:[j-i for i,j in itertools.pairwise([0]+[i for i in range(1,len(a)) if (a[i]-a[i-1])%k]+[len(a)]) if j>i]),
('digits','all signed decimal integers in the input text (optional minus, ASCII digits), multiplied by K', r'''
import re
v = [int(token)*K for token in re.findall(r'-?[0-9]+', xs)]''',None),
('calendar','ISO weekdays for each offset x*K days from Monday 2000-01-03, with offsets within 100000 days', '''
from datetime import date, timedelta
v = [(date(2000, 1, 3) + timedelta(days=x*K)).isoweekday() for x in xs]''',lambda a,k:[(x*k)%7+1 for x in a]),
('ranking','indices ordered by ascending absolute distance to K, breaking ties by earlier index', '''
from dataclasses import dataclass
@dataclass(order=True)
class Candidate:
    distance: int
    index: int
v = [c.index for c in sorted(Candidate(abs(x-K), i) for i, x in enumerate(xs))]''',
lambda a,k:sorted(range(len(a)),key=lambda i:abs(a[i]-k))),
('tasks','results of awaiting all input awaitables concurrently via asyncio.gather, adding K to each result in input order', '''
import asyncio
v = [x + K for x in await asyncio.gather(*xs)]''',lambda a,k:[x+k for x in a]),
('binomial','numbers of K-element subsets of populations of sizes abs(x), in order (sizes <= 1000)', '''
from math import comb
v = [comb(abs(x), K) for x in xs]''',lambda a,k:[math.prod(range(abs(x)-k+1,abs(x)+1))//math.factorial(k) for x in a]),
('frequent','distinct items occurring at least K times, in first appearance order', '''
from collections import Counter
v = [x for x, count in Counter(xs).items() if count >= K]''',lambda a,k:[x for i,x in enumerate(a) if a.count(x)>=k and x not in a[:i]]),
('rolling','sums of all complete sliding windows of length K, in order', '''
from itertools import accumulate
prefix = list(accumulate(xs, initial=0))
v = [b-a for a, b in zip(prefix, prefix[K:])]''',lambda a,k:[sum(a[i:i+k]) for i in range(len(a)-k+1)]),
('gcds','running greatest common divisors starting with seed K (omit seed)', '''
from itertools import accumulate
from math import gcd
v = list(accumulate(xs, gcd, initial=K))[1:]''',lambda a,k:[math.gcd(k,*a[:i+1]) for i in range(len(a))]),
('peaks','indices of values strictly greater than all other values within K positions on either side, clipping to bounds', '''
v = []
for i, x in enumerate(xs):
    neighbors = xs[max(0, i-K):i] + xs[i+1:i+K+1]
    if all(x > y for y in neighbors):
        v.append(i)''',lambda a,k:[i for i,x in enumerate(a) if not any(y>=x and 0<abs(i-j)<=k for j,y in enumerate(a))]),
('pairs','absolute differences for all pairs i<j with j-i<=K in lexicographic index order', '''
v = [abs(x-y) for i,x in enumerate(xs) for y in xs[i+1:i+1+K]]''',lambda a,k:[abs(a[i]-a[j]) for i,j in itertools.combinations(range(len(a)),2) if j-i<=k]),
('mirror','values whose reverse-position counterpart differs by at most K, in original order', '''
v = [x for x,y in zip(xs, reversed(xs)) if abs(x-y)<=K]''',lambda a,k:[x for i,x in enumerate(a) if abs(x-a[-i-1])<=k]),
]

REDUCERS = [
('spread','range (maximum minus minimum), zero if empty','max(v) - min(v) if v else 0',lambda v:max((x-y for x in v for y in v),default=0)),
('distinct','number of distinct entries','len(set(v))',lambda v:len(Counter(v))),
('energy','sum of squares','sum(x*x for x in v)',lambda v:sum(map(lambda x:x**2,v))),
('changes','number of adjacent unequal pairs','sum(x != y for x,y in zip(v,v[1:]))',lambda v:sum(a!=b for a,b in itertools.pairwise(v))),
('moment','sum weighted by one-based position','sum(i*x for i,x in enumerate(v,1))',lambda v:sum(v[i]*(i+1) for i in range(len(v)))),
('edges','first and last as a pair or None for empty','(v[0], v[-1]) if v else None',lambda v:None if not v else (v[0],v[-1])),
('odd','odd entries in reverse order','[x for x in reversed(v) if x % 2]',lambda v:list(filter(lambda x:x&1,v))[::-1]),
('middle','upper median or None for empty','sorted(v)[len(v)//2] if v else None',lambda v:sorted(v,reverse=True)[(len(v)-1)//2] if v else None),
('drift','alternating sum starting positive','sum(v[::2]) - sum(v[1::2])',lambda v:sum(x*(-1)**i for i,x in enumerate(v))),
]


def synthesis(stage, reducer, k):
    family, spec, body, oracle = stage
    key, goal, expr, expected = reducer
    name = f'{family}_{key}'
    async_task = family=='tasks'
    signature = ('async ' if async_task else '') + 'def '+name+'(xs)'
    kind = 'a string' if family=='digits' else 'a list of integer awaitables' if async_task else 'a list of integers'
    prompt = f'Implement {signature} for {kind}. Form the sequence of {spec}. Return its {goal}.'.replace('K',str(k))
    code = signature+':\n'+textwrap.indent(body.strip().replace('K',str(k))+'\nreturn '+expr,'    ')
    ns = {}
    exec(code,ns)
    async def run(values):
        return await ns[name]([asyncio.sleep(0,result=x) for x in values])
    for a in [[],[-1],[0,0],[1000,-999,1000], [2,-3,2,2,0,4,4], [k]*7, list(range(8))]:
        xs = a
        if oracle is None:
            xs = ' ; '.join(map(str,a))
        result = asyncio.run(run(a)) if async_task else ns[name](xs)
        assert result == expected(oracle(a,k) if oracle else [x*k for x in a]), (name,a)
    return dict(task_id=f'{name}_{k}',family=family,source='synthesis',messages=[
        dict(role='system',content='Return only the complete function in one Python code block.'),
        dict(role='user',content=prompt),dict(role='assistant',content=f'```python\n{code}\n```')])


def verified_replay():
    specs = {r['task_id']:r for r in repairs.build()+repairs.build(True)}
    debug = {}
    for split, families, count, offset in [('train',prior.dbg_mod.TRAIN_FAMILIES,20,300000),
                                           ('val',prior.dbg_mod.VAL_FAMILIES,12,600000)]:
        tasks = prior._instantiate_tasks(split,families,count,'semantic_debugging',prior.SYS_PROMPTS_DBG,offset)
        debug.update({t['task_id']:t for t in tasks})
    train, val = [], []
    for index, rows in enumerate(common.replay('py_v3_r2')):
        for row in rows:
            # Exclude whole families with shared diagnostic fixtures.
            if row['family_id'] in {'sleep_result','offload'}:
                continue
            uid = row['task_id']
            ns = {}
            answer = common.strip_fences(row['messages'][-1]['content'])
            if uid in debug:
                task = debug[uid]
                assert answer == task['solution_code'].strip()
                exec(answer, ns)
                for args, want in task['tests']:
                    assert ns[task['func_name']](*copy.deepcopy(args)) == want
            elif row['mode']=='reference':
                spec = specs[uid]
                if 'reference_files' in spec:
                    adapter, solution = spec['reference_files'].values()
                    assert answer.split('\n',1)[1].strip()==solution.strip()
                    exec(adapter,ns)
                    answer = solution.split('\n',1)[1]
                else:
                    assert answer==spec['reference_solution'].strip()
                exec(answer,ns)
                exec(spec['test_code'].split('\n',1)[1],ns)
                ns['test_'+uid.removeprefix('py_train_')]()
            else:
                continue
            held = row['family_id'] in {'dbg_mono_stack_strict_tie','dbg_heap_tiebreak_order','dbg_dijkstra_stale_or_relax','dbg_interval_merge_sort_order'}
            # Keep all former validation tasks out of training. Limit repeated
            # debug shapes by retaining only the first 18 variants of high-frequency shapes per family.
            if (uid in debug and not held and not index and
                    row['family_id'] in {'dbg_prefix_sum_zero_init',
                                         'dbg_sliding_window_shrink','dbg_bfs_visited_timing','dbg_empty_singleton_edge'}
                    and int(uid.rsplit('_',1)[1])>=18):
                continue
            # Leave two further floating-point debug cases out of replay.
            if row['family_id']=='dbg_float_precision_accumulation' and uid.endswith(('_18','_19')):
                continue
            (val if index or held else train).append(dict(row,source='py_v3_r2'))
    return train,val


def build(strict=False):
    train,val = verified_replay()
    for i,stage in enumerate(STAGES):
        for reducer in REDUCERS[:9 if i<15 else 6]:
            for k in range(2,7 if i<15 else 4):
                if i<12 and reducer==REDUCERS[-1] and k==6:
                    continue
                (train if i<15 else val).append(synthesis(stage,reducer,k))
    return train,val


if __name__=='__main__':
    common.main('python',build)
