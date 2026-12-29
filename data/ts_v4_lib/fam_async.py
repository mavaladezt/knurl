"""Async workflow families for TS-R2 (8 train families x 24 + 2 val families x 18 = 228 tasks).

Train families (8):
  1. async_promise_pool
  2. async_retry_backoff
  3. async_timeout_race
  4. async_abort_workflows
  5. async_iter_transforms
  6. async_rate_limiter
  7. async_inflight_dedup
  8. async_circuit_barrier

Val families (2, strictly held-out):
  9. val_async_dag_scheduler
 10. val_async_channel_queue
"""

from __future__ import annotations

from ts_v4_lib import TsSpec


def _spec(
    task_id: str,
    family: str,
    split: str,
    difficulty: str,
    description: str,
    api_signature: str,
    code: str,
    test_code: str,
    prompt_variant: int,
    exact_optional: bool = False,
) -> TsSpec:
    return TsSpec(
        task_id=task_id,
        family=family,
        category="async_workflows",
        split=split,
        mode="greenfield",
        difficulty=difficulty,
        description=description,
        api_signature=api_signature,
        reference_files={"src/solution.ts": code.strip() + "\n"},
        test_code=test_code.strip() + "\n",
        exact_optional=exact_optional,
        prompt_variant=prompt_variant,
    )


def _build_promise_pool() -> list[TsSpec]:
    fam = "async_promise_pool"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Ordered map pool with bounded concurrency (4 distinct domain variants)
    v1_cfgs = [
        ("PoolMapReport", "runOrderedPool", "Track peak active workers alongside ordered outputs.", True, False),
        ("BatchExecSummary", "mapBoundedBatch", "Return ordered items plus total completed count; reject if concurrency < 1.", False, True),
        ("WorkerPoolResult", "executePooledItems", "Return ordered outputs and peak concurrency; skip nullish results only if not requested (preserve exact T[]).", True, True),
        ("ConcurrentMapOutcome", "dispatchWorkerPool", "Execute async mapper with bounded concurrency and preserve input index order even when later tasks finish earlier.", False, False),
    ]
    for type_name, fn_name, extra_desc, track_peak, validate_conc in v1_cfgs:
        guard = 'if (!Number.isInteger(concurrency) || concurrency < 1) throw new RangeError("concurrency must be >= 1");' if validate_conc else "const limit = Math.max(1, Math.floor(concurrency));"
        lim_var = "concurrency" if validate_conc else "limit"
        if track_peak:
            api = f"export interface {type_name}<R> {{ values: R[]; peakActive: number; }}\nexport function {fn_name}<T, R>(items: readonly T[], concurrency: number, worker: (item: T, index: number) => Promise<R>): Promise<{type_name}<R>>;"
            code = f"""
export interface {type_name}<R> {{
  values: R[];
  peakActive: number;
}}

export async function {fn_name}<T, R>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<{type_name}<R>> {{
  {guard}
  const results = new Array<R>(items.length);
  let nextIdx = 0;
  let active = 0;
  let peakActive = 0;
  const runWorker = async (): Promise<void> => {{
    while (true) {{
      const cur = nextIdx++;
      if (cur >= items.length) return;
      const item = items[cur] as T;
      active++;
      if (active > peakActive) peakActive = active;
      try {{
        results[cur] = await worker(item, cur);
      }} finally {{
        active--;
      }}
    }}
  }};
  const workers = Array.from({{ length: Math.min({lim_var}, items.length) }}, () => runWorker());
  await Promise.all(workers);
  return {{ values: results, peakActive }};
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const res = await {fn_name}([30, 5, 15, 2, 8], 2, async (ms, i) => {{
    await new Promise((r) => setTimeout(r, ms));
    return `${{i}}:${{ms}}`;
  }});
  assertEq(res.values, ["0:30", "1:5", "2:15", "3:2", "4:8"]);
  assert(res.peakActive <= 2 && res.peakActive >= 1, "peak concurrency violated");
  const empty = await {fn_name}([], 3, async (x: number) => x);
  assertEq(empty, {{ values: [], peakActive: 0 }});
  {"await assertRejects(() => " + fn_name + "([1], 0, async (x) => x));" if validate_conc else ""}
}}
main();
"""
        else:
            api = f"export interface {type_name}<R> {{ items: R[]; completed: number; }}\nexport function {fn_name}<T, R>(inputs: readonly T[], concurrency: number, fn: (item: T, idx: number) => Promise<R>): Promise<{type_name}<R>>;"
            code = f"""
export interface {type_name}<R> {{
  items: R[];
  completed: number;
}}

export async function {fn_name}<T, R>(
  inputs: readonly T[],
  concurrency: number,
  fn: (item: T, idx: number) => Promise<R>,
): Promise<{type_name}<R>> {{
  {guard}
  const out = new Array<R>(inputs.length);
  let cursor = 0;
  let completed = 0;
  async function loop(): Promise<void> {{
    while (cursor < inputs.length) {{
      const i = cursor++;
      const val = inputs[i] as T;
      out[i] = await fn(val, i);
      completed++;
    }}
  }}
  const count = Math.min({lim_var}, inputs.length);
  await Promise.all(Array.from({{ length: count }}, () => loop()));
  return {{ items: out, completed }};
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let active = 0, peak = 0;
  const r = await {fn_name}([12, 3, 9, 1], 2, async (v, i) => {{
    active++; peak = Math.max(peak, active);
    await new Promise((res) => setTimeout(res, v));
    active--;
    return v * 10 + i;
  }});
  assertEq(r.items, [120, 31, 92, 13]);
  assertEq(r.completed, 4);
  assert(peak <= 2, "exceeded limit");
  {"await assertRejects(() => " + fn_name + "([1], 0, async (x) => x));" if validate_conc else ""}
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` with bounded async concurrency. {extra_desc}", api, code, test, idx))
        idx += 1

    # Archetype 2: Settled pool collecting fulfilled and rejected entries (4 variants)
    v2_cfgs = [
        ("SettledPoolItem", "runSettledPool", "settled", "Collect `{ ok: true, index, value } | { ok: false, index, reason }` in input order."),
        ("JobSettlement", "collectBoundedJobs", "job", "Never reject the outer promise; capture normalized error messages for failed jobs."),
        ("TaskOutcomeEntry", "settleTaskBatch", "task", "Execute tasks with max concurrency and partition nothing—return ordered tagged outcomes."),
        ("PoolAttemptRecord", "evaluatePooledTasks", "attempt", "Run async thunks with bounded parallelism and record both fulfilled values and failure strings."),
    ]
    for rec_t, fn_name, tag_lbl, desc in v2_cfgs:
        api = f"export type {rec_t}<T> = {{ readonly ok: true; readonly index: number; readonly value: T }} | {{ readonly ok: false; readonly index: number; readonly error: string }};\nexport function {fn_name}<T>(tasks: readonly (() => Promise<T>)[], concurrency: number): Promise<{rec_t}<T>[]>; "
        code = f"""
export type {rec_t}<T> =
  | {{ readonly ok: true; readonly index: number; readonly value: T }}
  | {{ readonly ok: false; readonly index: number; readonly error: string }};

export async function {fn_name}<T>(
  tasks: readonly (() => Promise<T>)[],
  concurrency: number,
): Promise<{rec_t}<T>[]> {{
  const maxW = Math.max(1, Math.floor(concurrency));
  const settled: ({rec_t}<T> | undefined)[] = new Array(tasks.length);
  let next = 0;
  const worker = async (): Promise<void> => {{
    while (true) {{
      const i = next++;
      if (i >= tasks.length) return;
      const fn = tasks[i];
      if (!fn) continue;
      try {{
        const value = await fn();
        settled[i] = {{ ok: true, index: i, value }};
      }} catch (err: unknown) {{
        const error = err instanceof Error ? err.message : String(err);
        settled[i] = {{ ok: false, index: i, error }};
      }}
    }}
  }};
  await Promise.all(Array.from({{ length: Math.min(maxW, tasks.length) }}, () => worker()));
  return settled.filter((x): x is {rec_t}<T> => x !== undefined);
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const res = await {fn_name}([
    async () => "a",
    async () => {{ throw new Error("boom-{tag_lbl}"); }},
    async () => "c",
  ], 2);
  assertEq(res, [
    {{ ok: true, index: 0, value: "a" }},
    {{ ok: false, index: 1, error: "boom-{tag_lbl}" }},
    {{ ok: true, index: 2, value: "c" }},
  ]);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 3: Fail-fast pool that stops launching new tasks after first error (4 variants)
    v3_cfgs = [
        ("FailFastReport", "runFailFastPool", "Stop starting queued tasks once any task rejects, and reject with the first error."),
        ("StrictPoolRunner", "execStrictPool", "Abort remaining queue launches immediately on first rejection while bounding active tasks."),
        ("GuardedPoolExec", "mapFailFastBounded", "Map items with concurrency cap; on first failure do not start remaining unstarted items."),
        ("ShortCircuitPool", "runShortCircuitPool", "Execute thunks with concurrency limit and short-circuit scheduling after first rejection."),
    ]
    for marker, fn_name, desc in v3_cfgs:
        api = f"export interface {marker} {{ readonly launched: number; }}\nexport function {fn_name}<T>(tasks: readonly (() => Promise<T>)[], concurrency: number): Promise<T[]>;"
        code = f"""
export interface {marker} {{
  readonly launched: number;
}}

export async function {fn_name}<T>(
  tasks: readonly (() => Promise<T>)[],
  concurrency: number,
): Promise<T[]> {{
  const limit = Math.max(1, Math.floor(concurrency));
  const out = new Array<T>(tasks.length);
  let next = 0;
  let failed = false;
  let firstError: unknown;
  let hasError = false;

  const runner = async (): Promise<void> => {{
    while (!failed) {{
      const i = next++;
      if (i >= tasks.length) return;
      const task = tasks[i];
      if (!task) return;
      try {{
        out[i] = await task();
      }} catch (err: unknown) {{
        if (!hasError) {{
          hasError = true;
          firstError = err;
        }}
        failed = true;
        return;
      }}
    }}
  }};

  await Promise.all(Array.from({{ length: Math.min(limit, tasks.length) }}, () => runner()));
  if (hasError) throw firstError;
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const ok = await {fn_name}([async () => 1, async () => 2, async () => 3], 2);
  assertEq(ok, [1, 2, 3]);
  let started = 0;
  await assertRejects(async () => {{
    await {fn_name}([
      async () => {{ started++; await new Promise((r) => setTimeout(r, 2)); throw new Error("halt"); }},
      async () => {{ started++; await new Promise((r) => setTimeout(r, 15)); return 2; }},
      async () => {{ started++; return 3; }},
      async () => {{ started++; return 4; }},
    ], 2);
  }}, "halt");
  assert(started <= 3, `expected short-circuit, started=${{started}}`);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 4: Priority-ordered async pool (4 variants)
    v4_cfgs = [
        ("PriorityJob", "runPriorityPool", "higher", "Higher numeric `priority` runs first; preserve tie order by `id` or insertion index."),
        ("WeightedWorkItem", "dispatchPriorityJobs", "lower", "Lower numeric `priority` (like Unix nice) runs first; return map of id -> output."),
        ("QueuedPriorityTask", "executeRankedPool", "higher", "Schedule tasks by descending priority under concurrency cap and record start order."),
        ("RankedPoolEntry", "processPriorityQueue", "lower", "Schedule tasks by ascending priority number under concurrency cap and return start order + results."),
    ]
    for job_t, fn_name, mode_dir, desc in v4_cfgs:
        cmp_expr = "b.job.priority - a.job.priority" if mode_dir == "higher" else "a.job.priority - b.job.priority"
        api = f"export interface {job_t}<T> {{ readonly id: string; readonly priority: number; readonly run: () => Promise<T>; }}\nexport interface {job_t}Summary<T> {{ readonly startedOrder: string[]; readonly results: Record<string, T>; }}\nexport function {fn_name}<T>(jobs: readonly {job_t}<T>[], concurrency: number): Promise<{job_t}Summary<T>>;"
        code = f"""
export interface {job_t}<T> {{
  readonly id: string;
  readonly priority: number;
  readonly run: () => Promise<T>;
}}

export interface {job_t}Summary<T> {{
  readonly startedOrder: string[];
  readonly results: Record<string, T>;
}}

export async function {fn_name}<T>(
  jobs: readonly {job_t}<T>[],
  concurrency: number,
): Promise<{job_t}Summary<T>> {{
  const ordered = jobs
    .map((job, idx) => ({{ job, idx }}))
    .sort((a, b) => ({cmp_expr}) || a.idx - b.idx)
    .map((x) => x.job);
  const startedOrder: string[] = [];
  const results: Record<string, T> = {{}};
  let cursor = 0;
  const limit = Math.max(1, Math.floor(concurrency));
  async function worker(): Promise<void> {{
    while (cursor < ordered.length) {{
      const job = ordered[cursor++];
      if (!job) return;
      startedOrder.push(job.id);
      results[job.id] = await job.run();
    }}
  }}
  await Promise.all(Array.from({{ length: Math.min(limit, ordered.length) }}, () => worker()));
  return {{ startedOrder, results }};
}}
"""
        exp_order = '["hi", "mid", "lo"]' if mode_dir == "higher" else '["lo", "mid", "hi"]'
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const res = await {fn_name}([
    {{ id: "mid", priority: 5, run: async () => 5 }},
    {{ id: "hi", priority: 10, run: async () => 10 }},
    {{ id: "lo", priority: 1, run: async () => 1 }},
  ], 1);
  assertEq(res.startedOrder, {exp_order});
  assertEq(res.results, {{ mid: 5, hi: 10, lo: 1 }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 5: Chunked wave pool (4 variants)
    v5_cfgs = [
        ("WaveChunkStats", "runChunkedWaves", "Run items in sequential waves of size `waveSize`, executing items within each wave concurrently."),
        ("StageBatchResult", "processBatchWaves", "Partition items into fixed-size waves and await each wave before starting the next."),
        ("WindowedPoolOutput", "mapInAsyncWaves", "Group inputs into chunks of `waveSize`, run each chunk with `Promise.all`, and flatten results."),
        ("TieredWaveReport", "executeWaveBatches", "Process inputs wave-by-wave (no overlap between wave k and wave k+1) and record wave count."),
    ]
    for stat_t, fn_name, desc in v5_cfgs:
        api = f"export interface {stat_t}<R> {{ readonly values: R[]; readonly waves: number; }}\nexport function {fn_name}<T, R>(items: readonly T[], waveSize: number, fn: (item: T) => Promise<R>): Promise<{stat_t}<R>>;"
        code = f"""
export interface {stat_t}<R> {{
  readonly values: R[];
  readonly waves: number;
}}

export async function {fn_name}<T, R>(
  items: readonly T[],
  waveSize: number,
  fn: (item: T) => Promise<R>,
): Promise<{stat_t}<R>> {{
  if (!Number.isInteger(waveSize) || waveSize < 1) {{
    throw new RangeError("waveSize must be a positive integer");
  }}
  const values: R[] = [];
  let waves = 0;
  for (let i = 0; i < items.length; i += waveSize) {{
    const slice = items.slice(i, i + waveSize);
    const waveValues = await Promise.all(slice.map((item) => fn(item)));
    values.push(...waveValues);
    waves++;
  }}
  return {{ values, waves }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const log: string[] = [];
  const res = await {fn_name}([1, 2, 3, 4, 5], 2, async (n) => {{
    log.push(`s${{n}}`);
    await new Promise((r) => setTimeout(r, 3));
    log.push(`e${{n}}`);
    return n * 2;
  }});
  assertEq(res, {{ values: [2, 4, 6, 8, 10], waves: 3 }});
  assert(log.indexOf("e1") < log.indexOf("s3") && log.indexOf("e2") < log.indexOf("s3"), "waves overlapped");
  await assertRejects(() => {fn_name}([1], 0, async (x) => x));
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 6: Abortable async pool (4 variants)
    v6_cfgs = [
        ("AbortPoolResult", "runAbortablePool", "Run items with bounded concurrency and stop scheduling new items if `signal` aborts; throw AbortError if aborted."),
        ("CancellableBatch", "mapCancellablePool", "Pass `AbortSignal` to each worker and abort scheduling immediately when triggered."),
        ("SignalBoundedPool", "dispatchAbortableJobs", "Respect `AbortSignal` before launch and between worker iterations; reject with an Error named 'AbortError'."),
        ("GuardedSignalPool", "executeSignalPool", "Execute async workers under concurrency limit with cooperative `AbortSignal` cancellation."),
    ]
    for res_t, fn_name, desc in v6_cfgs:
        api = f"export interface {res_t}<R> {{ readonly outputs: R[]; }}\nexport function {fn_name}<T, R>(items: readonly T[], concurrency: number, worker: (item: T, signal: AbortSignal) => Promise<R>, signal?: AbortSignal): Promise<{res_t}<R>>;"
        code = f"""
export interface {res_t}<R> {{
  readonly outputs: R[];
}}

function makeAbortError(): Error {{
  const err = new Error("Pool aborted");
  err.name = "AbortError";
  return err;
}}

export async function {fn_name}<T, R>(
  items: readonly T[],
  concurrency: number,
  worker: (item: T, signal: AbortSignal) => Promise<R>,
  signal?: AbortSignal,
): Promise<{res_t}<R>> {{
  if (signal?.aborted) throw makeAbortError();
  const inner = new AbortController();
  const onAbort = (): void => inner.abort();
  signal?.addEventListener("abort", onAbort, {{ once: true }});
  const limit = Math.max(1, Math.floor(concurrency));
  const outputs = new Array<R>(items.length);
  let next = 0;
  try {{
    const loop = async (): Promise<void> => {{
      while (true) {{
        if (inner.signal.aborted) throw makeAbortError();
        const cur = next++;
        if (cur >= items.length) return;
        const item = items[cur] as T;
        outputs[cur] = await worker(item, inner.signal);
      }}
    }};
    await Promise.all(Array.from({{ length: Math.min(limit, items.length) }}, () => loop()));
    if (inner.signal.aborted) throw makeAbortError();
    return {{ outputs }};
  }} finally {{
    signal?.removeEventListener("abort", onAbort);
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const ok = await {fn_name}([1, 2, 3], 2, async (x) => x + 10);
  assertEq(ok.outputs, [11, 12, 13]);
  const ac = new AbortController();
  ac.abort();
  await assertRejects(() => {fn_name}([1, 2], 1, async (x) => x, ac.signal), "aborted");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    return out


def _build_retry_backoff() -> list[TsSpec]:
    fam = "async_retry_backoff"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Exponential backoff with cap & attempt history (4 variants)
    v1 = [
        ("ExpRetryConfig", "retryExponential", 2, True),
        ("BackoffPolicy", "runWithExpBackoff", 2, False),
        ("RetryScheduleSpec", "executeWithBackoff", 3, True),
        ("EscalatingRetryOpts", "attemptWithBackoff", 2, True),
    ]
    for cfg_t, fn_name, factor, record_delays in v1:
        api = f"export interface {cfg_t} {{ readonly maxAttempts: number; readonly baseDelayMs: number; readonly maxDelayMs: number; }}\nexport interface {cfg_t}Outcome<T> {{ readonly value: T; readonly attempts: number; readonly delaysMs: number[]; }}\nexport function {fn_name}<T>(op: (attempt: number) => Promise<T>, cfg: {cfg_t}): Promise<{cfg_t}Outcome<T>>;"
        code = f"""
export interface {cfg_t} {{
  readonly maxAttempts: number;
  readonly baseDelayMs: number;
  readonly maxDelayMs: number;
}}

export interface {cfg_t}Outcome<T> {{
  readonly value: T;
  readonly attempts: number;
  readonly delaysMs: number[];
}}

export async function {fn_name}<T>(
  op: (attempt: number) => Promise<T>,
  cfg: {cfg_t},
): Promise<{cfg_t}Outcome<T>> {{
  const maxAttempts = Math.max(1, Math.floor(cfg.maxAttempts));
  const delaysMs: number[] = [];
  let lastErr: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {{
    try {{
      const value = await op(attempt);
      return {{ value, attempts: attempt, delaysMs }};
    }} catch (err: unknown) {{
      lastErr = err;
      if (attempt >= maxAttempts) break;
      const raw = cfg.baseDelayMs * Math.pow({factor}, attempt - 1);
      const wait = Math.min(cfg.maxDelayMs, Math.max(0, raw));
      delaysMs.push(wait);
      await new Promise<void>((r) => setTimeout(r, wait));
    }}
  }}
  throw lastErr;
}}
"""
        exp_delays = f"[2, {min(5, 2 * factor)}]"
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let tries = 0;
  const ok = await {fn_name}(async (a) => {{
    tries++;
    if (a < 3) throw new Error(`fail-${{a}}`);
    return "done";
  }}, {{ maxAttempts: 4, baseDelayMs: 2, maxDelayMs: 5 }});
  assertEq(ok, {{ value: "done", attempts: 3, delaysMs: {exp_delays} }});
  assertEq(tries, 3);
  await assertRejects(() => {fn_name}(async () => {{ throw new Error("perm"); }}, {{ maxAttempts: 2, baseDelayMs: 1, maxDelayMs: 5 }}), "perm");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` using factor-{factor} capped exponential backoff and recording delays applied between failed attempts.", api, code, test, idx))
        idx += 1

    # Archetype 2: Predicate-filtered retry (retry only transient errors) (4 variants)
    v2 = [
        ("TransientRetryOpts", "retryIfTransient", "Only retry when `shouldRetry(err, attempt)` returns true; rethrow non-retryable errors immediately."),
        ("ConditionalRetryCfg", "retryWhenEligible", "Evaluate `shouldRetry` before sleeping; stop immediately on fatal errors."),
        ("GuardedRetrySpec", "runFilteredRetry", "Retry failed async calls only if the error predicate accepts them, returning attempt count."),
        ("SelectiveRetryOpts", "retryMatchingErrors", "Support selective retry predicate and optional delayMs; fail fast on non-matching errors."),
    ]
    for cfg_t, fn_name, desc in v2:
        api = f"export interface {cfg_t} {{ readonly maxAttempts: number; readonly delayMs: number; readonly shouldRetry: (err: unknown, attempt: number) => boolean; }}\nexport function {fn_name}<T>(fn: () => Promise<T>, opts: {cfg_t}): Promise<{{ value: T; attempts: number }}>;"
        code = f"""
export interface {cfg_t} {{
  readonly maxAttempts: number;
  readonly delayMs: number;
  readonly shouldRetry: (err: unknown, attempt: number) => boolean;
}}

export async function {fn_name}<T>(
  fn: () => Promise<T>,
  opts: {cfg_t},
): Promise<{{ value: T; attempts: number }}> {{
  const limit = Math.max(1, Math.floor(opts.maxAttempts));
  for (let attempt = 1; attempt <= limit; attempt++) {{
    try {{
      const value = await fn();
      return {{ value, attempts: attempt }};
    }} catch (err: unknown) {{
      if (attempt >= limit || !opts.shouldRetry(err, attempt)) {{
        throw err;
      }}
      if (opts.delayMs > 0) {{
        await new Promise<void>((r) => setTimeout(r, opts.delayMs));
      }}
    }}
  }}
  throw new Error("unreachable");
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let n = 0;
  const r = await {fn_name}(async () => {{
    n++;
    if (n < 3) throw new Error("E_TEMP");
    return 99;
  }}, {{ maxAttempts: 5, delayMs: 1, shouldRetry: (e) => e instanceof Error && e.message === "E_TEMP" }});
  assertEq(r, {{ value: 99, attempts: 3 }});
  let fatalCount = 0;
  await assertRejects(() => {fn_name}(async () => {{
    fatalCount++;
    throw new Error("E_FATAL");
  }}, {{ maxAttempts: 5, delayMs: 1, shouldRetry: (e) => e instanceof Error && e.message === "E_TEMP" }}), "E_FATAL");
  assertEq(fatalCount, 1);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 3: Linear backoff retry with deterministic schedule (4 variants)
    v3 = [
        ("LinearBackoffOpts", "retryLinearBackoff", 1),
        ("SteppedRetrySpec", "runSteppedRetry", 2),
        ("FixedStepRetryCfg", "retryWithLinearStep", 3),
        ("IncrementalRetryOpt", "execLinearRetry", 2),
    ]
    for cfg_t, fn_name, step_mult in v3:
        api = f"export interface {cfg_t} {{ readonly maxAttempts: number; readonly initialMs: number; readonly stepMs: number; }}\nexport function {fn_name}<T>(fn: (attempt: number) => Promise<T>, cfg: {cfg_t}): Promise<{{ result: T; totalWaitMs: number }}>;"
        code = f"""
export interface {cfg_t} {{
  readonly maxAttempts: number;
  readonly initialMs: number;
  readonly stepMs: number;
}}

export async function {fn_name}<T>(
  fn: (attempt: number) => Promise<T>,
  cfg: {cfg_t},
): Promise<{{ result: T; totalWaitMs: number }}> {{
  const maxAttempts = Math.max(1, Math.floor(cfg.maxAttempts));
  let totalWaitMs = 0;
  let lastErr: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {{
    try {{
      const result = await fn(attempt);
      return {{ result, totalWaitMs }};
    }} catch (err: unknown) {{
      lastErr = err;
      if (attempt >= maxAttempts) break;
      const wait = Math.max(0, cfg.initialMs + (attempt - 1) * cfg.stepMs * {step_mult});
      totalWaitMs += wait;
      await new Promise<void>((r) => setTimeout(r, wait));
    }}
  }}
  throw lastErr;
}}
"""
        exp_total = 2 + (2 + 1 * step_mult)
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const res = await {fn_name}(async (a) => {{
    if (a < 3) throw new Error("again");
    return "ok";
  }}, {{ maxAttempts: 4, initialMs: 2, stepMs: 1 }});
  assertEq(res, {{ result: "ok", totalWaitMs: {exp_total} }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` with linear delay `initialMs + (attempt - 1) * stepMs * {step_mult}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: AbortSignal-aware retry that aborts during sleep (4 variants)
    v4 = [
        ("AbortRetryCfg", "retryAbortable", "Cancel immediately if `signal` aborts before attempt or during the backoff sleep."),
        ("SignalRetryOpts", "runCancellableRetry", "Respect `AbortSignal` across attempts and clean up timer listeners on abort."),
        ("CancelSafeRetry", "retryWithSignal", "Stop retrying and reject with AbortError as soon as `signal` fires, even mid-delay."),
        ("InterruptibleRetry", "attemptWithAbort", "Run an async operation with retries and cooperative `AbortSignal` cancellation during backoff."),
    ]
    for cfg_t, fn_name, desc in v4:
        api = f"export interface {cfg_t} {{ readonly maxAttempts: number; readonly delayMs: number; readonly signal?: AbortSignal; }}\nexport function {fn_name}<T>(fn: () => Promise<T>, cfg: {cfg_t}): Promise<T>;"
        code = f"""
export interface {cfg_t} {{
  readonly maxAttempts: number;
  readonly delayMs: number;
  readonly signal?: AbortSignal;
}}

function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {{
  return new Promise<void>((resolve, reject) => {{
    if (signal?.aborted) {{
      const e = new Error("Aborted");
      e.name = "AbortError";
      reject(e);
      return;
    }}
    const onAbort = (): void => {{
      clearTimeout(timer);
      const e = new Error("Aborted");
      e.name = "AbortError";
      reject(e);
    }};
    const timer = setTimeout(() => {{
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }}, ms);
    signal?.addEventListener("abort", onAbort, {{ once: true }});
  }});
}}

export async function {fn_name}<T>(fn: () => Promise<T>, cfg: {cfg_t}): Promise<T> {{
  const limit = Math.max(1, Math.floor(cfg.maxAttempts));
  let lastErr: unknown;
  for (let i = 1; i <= limit; i++) {{
    if (cfg.signal?.aborted) {{
      const e = new Error("Aborted");
      e.name = "AbortError";
      throw e;
    }}
    try {{
      return await fn();
    }} catch (err: unknown) {{
      lastErr = err;
      if (i >= limit) break;
      await sleepAbortable(cfg.delayMs, cfg.signal);
    }}
  }}
  throw lastErr;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let n = 0;
  const v = await {fn_name}(async () => {{ if (++n < 2) throw new Error("tmp"); return 7; }}, {{ maxAttempts: 3, delayMs: 2 }});
  assertEq(v, 7);
  const ac = new AbortController();
  setTimeout(() => ac.abort(), 5);
  await assertRejects(() => {fn_name}(async () => {{ throw new Error("wait"); }}, {{ maxAttempts: 5, delayMs: 40, signal: ac.signal }}), "Aborted");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 5: Retry returning Result union with all failure messages (4 variants)
    v5 = [
        ("RetryAuditResult", "retryWithAudit", "Return a discriminated union `{ ok: true, value, errors } | { ok: false, errors }` instead of throwing."),
        ("AttemptTraceOutcome", "captureRetryTrace", "Capture every intermediate error message in order and return a typed Ok/Fail union."),
        ("SafeRetryOutcome", "tryRetryCollected", "Never throw; collect error strings from all failed attempts and return tagged success or failure."),
        ("DiagnosticRetryRes", "runAuditedRetry", "Collect attempt failure messages and return `{ ok: true, value, errors }` on eventual success or `{ ok: false, errors }` on exhaustion."),
    ]
    for res_t, fn_name, desc in v5:
        api = f"export type {res_t}<T> = {{ readonly ok: true; readonly value: T; readonly errors: string[] }} | {{ readonly ok: false; readonly errors: string[] }};\nexport function {fn_name}<T>(op: (attempt: number) => Promise<T>, maxAttempts: number, delayMs: number): Promise<{res_t}<T>>;"
        code = f"""
export type {res_t}<T> =
  | {{ readonly ok: true; readonly value: T; readonly errors: string[] }}
  | {{ readonly ok: false; readonly errors: string[] }};

export async function {fn_name}<T>(
  op: (attempt: number) => Promise<T>,
  maxAttempts: number,
  delayMs: number,
): Promise<{res_t}<T>> {{
  const limit = Math.max(1, Math.floor(maxAttempts));
  const errors: string[] = [];
  for (let attempt = 1; attempt <= limit; attempt++) {{
    try {{
      const value = await op(attempt);
      return {{ ok: true, value, errors }};
    }} catch (err: unknown) {{
      errors.push(err instanceof Error ? err.message : String(err));
      if (attempt < limit && delayMs > 0) {{
        await new Promise<void>((r) => setTimeout(r, delayMs));
      }}
    }}
  }}
  return {{ ok: false, errors }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const ok = await {fn_name}(async (a) => {{ if (a < 3) throw new Error(`e${{a}}`); return "yes"; }}, 3, 1);
  assertEq(ok, {{ ok: true, value: "yes", errors: ["e1", "e2"] }});
  const fail = await {fn_name}(async (a) => {{ throw new Error(`x${{a}}`); }}, 2, 1);
  assertEq(fail, {{ ok: false, errors: ["x1", "x2"] }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 6: Custom schedule array retry (4 variants)
    v6 = [
        ("SchedulePlan", "retryWithSchedule", "Use an explicit `delaysMs: readonly number[]` retry schedule (total attempts = delaysMs.length + 1)."),
        ("DelayPlanRunner", "execScheduledRetry", "Sleep according to each delay in `scheduleMs` between failed attempts and support `onRetry` hook."),
        ("CustomBackoffPlan", "runRetrySchedule", "Accept a custom list of retry delays and invoke optional `onRetry(attempt, err, nextDelayMs)` before sleeping."),
        ("FixedPlanRetry", "retryByDelayTable", "Execute operation up to `scheduleMs.length + 1` times using the exact table of delays."),
    ]
    for plan_t, fn_name, desc in v6:
        api = f"export interface {plan_t} {{ readonly scheduleMs: readonly number[]; readonly onRetry?: (attempt: number, error: unknown, delayMs: number) => void; }}\nexport function {fn_name}<T>(op: () => Promise<T>, plan: {plan_t}): Promise<T>;"
        code = f"""
export interface {plan_t} {{
  readonly scheduleMs: readonly number[];
  readonly onRetry?: (attempt: number, error: unknown, delayMs: number) => void;
}}

export async function {fn_name}<T>(op: () => Promise<T>, plan: {plan_t}): Promise<T> {{
  const total = plan.scheduleMs.length + 1;
  let lastErr: unknown;
  for (let i = 0; i < total; i++) {{
    try {{
      return await op();
    }} catch (err: unknown) {{
      lastErr = err;
      const delay = plan.scheduleMs[i];
      if (delay === undefined) break;
      plan.onRetry?.(i + 1, err, delay);
      await new Promise<void>((r) => setTimeout(r, Math.max(0, delay)));
    }}
  }}
  throw lastErr;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const seen: number[] = [];
  let n = 0;
  const out = await {fn_name}(async () => {{ if (++n <= 2) throw new Error("no"); return 42; }}, {{
    scheduleMs: [1, 2, 3],
    onRetry: (a, _e, d) => seen.push(a * 10 + d),
  }});
  assertEq(out, 42);
  assertEq(seen, [11, 22]);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    return out


def _build_timeout_race() -> list[TsSpec]:
    fam = "async_timeout_race"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: withTimeout clearing timer on settle (4 variants)
    v1 = [
        ("TimeoutError", "withStrictTimeout", "Reject with a `TimeoutError` (subclass of Error) if `promise` does not settle within `timeoutMs`; always clear the timer."),
        ("DeadlineExceededError", "enforceTimeout", "Race a promise against a timer and clear the timeout handle in `finally` to prevent open handles."),
        ("OpTimeoutError", "boundAsyncTime", "Enforce a hard millisecond timeout on an async task, throwing a typed error with `timeoutMs` property."),
        ("TimerExpiredError", "awaitWithTimeout", "Wrap an async promise with a clean timeout that clears its timer whether fulfilled or rejected."),
    ]
    for err_cls, fn_name, desc in v1:
        api = f"export class {err_cls} extends Error {{ readonly timeoutMs: number; constructor(timeoutMs: number); }}\nexport function {fn_name}<T>(promise: Promise<T>, timeoutMs: number): Promise<T>;"
        code = f"""
export class {err_cls} extends Error {{
  readonly timeoutMs: number;
  constructor(timeoutMs: number) {{
    super(`Operation timed out after ${{timeoutMs}}ms`);
    this.name = "{err_cls}";
    this.timeoutMs = timeoutMs;
  }}
}}

export async function {fn_name}<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {{
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<never>((_resolve, reject) => {{
    timer = setTimeout(() => reject(new {err_cls}(timeoutMs)), Math.max(0, timeoutMs));
  }});
  try {{
    return await Promise.race([promise, timeoutPromise]);
  }} finally {{
    if (timer !== undefined) clearTimeout(timer);
  }}
}}
"""
        test = f"""
import {{ {err_cls}, {fn_name} }} from "./solution.js";
async function main() {{
  const fast = await {fn_name}(Promise.resolve("ok"), 50);
  assertEq(fast, "ok");
  let caught: unknown;
  try {{
    await {fn_name}(new Promise((r) => setTimeout(() => r("slow"), 60)), 8);
  }} catch (e) {{ caught = e; }}
  assert(caught instanceof {err_cls}, "expected custom timeout error");
  assertEq(caught.timeoutMs, 8);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{err_cls}` and `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 2: Timeout with fallback value & timedOut flag (4 variants)
    v2 = [
        ("FallbackOutcome", "resolveOrFallback", "Return `{ value, timedOut: false }` if completed in time, else `{ value: fallback, timedOut: true }`."),
        ("GuardedTimeResult", "awaitOrDefault", "Return a tagged union `{ status: 'ok', value } | { status: 'timeout', value: fallback }`."),
        ("TimedFetchOutcome", "settleWithinBudget", "Resolve before deadline or return fallback cleanly without unhandled rejections."),
        ("BoundedWaitResult", "runWithFallback", "Guard an async thunk with a timeout and return fallback value when expired."),
    ]
    for res_t, fn_name, desc in v2:
        api = f"export interface {res_t}<T> {{ readonly value: T; readonly timedOut: boolean; }}\nexport function {fn_name}<T>(op: () => Promise<T>, timeoutMs: number, fallback: T): Promise<{res_t}<T>>;"
        code = f"""
export interface {res_t}<T> {{
  readonly value: T;
  readonly timedOut: boolean;
}}

export function {fn_name}<T>(
  op: () => Promise<T>,
  timeoutMs: number,
  fallback: T,
): Promise<{res_t}<T>> {{
  return new Promise<{res_t}<T>>((resolve, reject) => {{
    let settled = false;
    const timer = setTimeout(() => {{
      if (settled) return;
      settled = true;
      resolve({{ value: fallback, timedOut: true }});
    }}, Math.max(0, timeoutMs));
    op().then(
      (value) => {{
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve({{ value, timedOut: false }});
      }},
      (err: unknown) => {{
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(err);
      }},
    );
  }});
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const a = await {fn_name}(async () => "hit", 40, "miss");
  assertEq(a, {{ value: "hit", timedOut: false }});
  const b = await {fn_name}(() => new Promise<string>((r) => setTimeout(() => r("late"), 50)), 6, "miss");
  assertEq(b, {{ value: "miss", timedOut: true }});
  await assertRejects(() => {fn_name}(async () => {{ throw new Error("boom"); }}, 40, "miss"), "boom");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 3: Shared deadline budget across sequential async steps (4 variants)
    v3 = [
        ("DeadlinePipelineOut", "runWithinDeadline", "Execute async steps sequentially under one shared total `budgetMs`; stop and throw if remaining time <= 0."),
        ("BudgetChainResult", "execBudgetedSteps", "Pass remaining milliseconds to each sequential step and enforce the shared deadline."),
        ("StepBudgetSummary", "runDeadlineChain", "Run a chain of async stages within a cumulative millisecond budget."),
        ("SharedBudgetReport", "executeStepsInBudget", "Thread remaining deadline budget across sequential async steps and fail if any step overruns."),
    ]
    for res_t, fn_name, desc in v3:
        api = f"export interface {res_t}<T> {{ readonly outputs: T[]; readonly remainingMs: number; }}\nexport function {fn_name}<T>(steps: readonly ((remainingMs: number) => Promise<T>)[], budgetMs: number): Promise<{res_t}<T>>;"
        code = f"""
export interface {res_t}<T> {{
  readonly outputs: T[];
  readonly remainingMs: number;
}}

export async function {fn_name}<T>(
  steps: readonly ((remainingMs: number) => Promise<T>)[],
  budgetMs: number,
): Promise<{res_t}<T>> {{
  const deadline = Date.now() + Math.max(0, budgetMs);
  const outputs: T[] = [];
  for (const step of steps) {{
    const rem = deadline - Date.now();
    if (rem <= 0) throw new Error("Deadline exceeded");
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {{
      const val = await Promise.race([
        step(rem),
        new Promise<never>((_r, rej) => {{
          timer = setTimeout(() => rej(new Error("Deadline exceeded")), rem);
        }}),
      ]);
      outputs.push(val);
    }} finally {{
      if (timer !== undefined) clearTimeout(timer);
    }}
  }}
  return {{ outputs, remainingMs: Math.max(0, deadline - Date.now()) }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const r = await {fn_name}([async () => 1, async () => 2], 80);
  assertEq(r.outputs, [1, 2]);
  await assertRejects(() => {fn_name}([
    async () => {{ await new Promise((r) => setTimeout(r, 30)); return 1; }},
    async () => 2,
  ], 10), "Deadline");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 4: First-fulfilled mirror race (ignores individual failures unless all fail) (4 variants)
    v4 = [
        ("MirrorWin", "raceMirrors", "Race multiple async providers and resolve with the first fulfilled value + its index; reject only if all fail."),
        ("FastestReplica", "firstHealthyMirror", "Return the first provider that resolves cleanly; collect all error strings if every provider fails."),
        ("ReplicaRaceWinner", "pickFastestSource", "Race async factories and abort losing AbortControllers once a winner resolves."),
        ("QuorumFirstHit", "raceAbortingLosers", "Start all async factories with per-task AbortSignals, return first fulfilled, and abort all others."),
    ]
    for win_t, fn_name, desc in v4:
        api = f"export interface {win_t}<T> {{ readonly index: number; readonly value: T; }}\nexport function {fn_name}<T>(providers: readonly ((signal: AbortSignal) => Promise<T>)[]): Promise<{win_t}<T>>;"
        code = f"""
export interface {win_t}<T> {{
  readonly index: number;
  readonly value: T;
}}

export function {fn_name}<T>(
  providers: readonly ((signal: AbortSignal) => Promise<T>)[],
): Promise<{win_t}<T>> {{
  if (providers.length === 0) {{
    return Promise.reject(new Error("No providers given"));
  }}
  const controllers = providers.map(() => new AbortController());
  const errors: string[] = new Array(providers.length).fill("");
  let remaining = providers.length;
  let won = false;

  return new Promise<{win_t}<T>>((resolve, reject) => {{
    providers.forEach((provider, i) => {{
      const ctrl = controllers[i];
      if (!ctrl) return;
      Promise.resolve()
        .then(() => provider(ctrl.signal))
        .then(
          (value) => {{
            if (won) return;
            won = true;
            controllers.forEach((c, j) => {{
              if (j !== i) c.abort();
            }});
            resolve({{ index: i, value }});
          }},
          (err: unknown) => {{
            if (won) return;
            errors[i] = err instanceof Error ? err.message : String(err);
            remaining--;
            if (remaining === 0) {{
              reject(new Error(`All providers failed: ${{errors.join("; ")}}`));
            }}
          }},
        );
    }});
  }});
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let loserAborted = false;
  const win = await {fn_name}([
    async () => {{ throw new Error("down"); }},
    async (sig) => {{
      sig.addEventListener("abort", () => {{ loserAborted = true; }});
      await new Promise((r) => setTimeout(r, 40));
      return "slow";
    }},
    async () => {{
      await new Promise((r) => setTimeout(r, 3));
      return "fast";
    }},
  ]);
  assertEq(win, {{ index: 2, value: "fast" }});
  assert(loserAborted, "losing provider should be aborted");
  await assertRejects(() => {fn_name}([async () => {{ throw new Error("e1"); }}, async () => {{ throw new Error("e2"); }}]), "e1");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 5: Hedged request (launch backup if primary exceeds hedgeDelayMs) (4 variants)
    v5 = [
        ("HedgedOutcome", "runHedgedRequest", "Start `primary`; if it hasn't settled within `hedgeDelayMs`, also launch `backup` and return whichever succeeds first."),
        ("BackupRaceResult", "executeHedgedCall", "Issue a hedged backup call after `hedgeDelayMs` and indicate whether `primary` or `backup` won."),
        ("HedgeWinner", "callWithHedge", "Minimize tail latency by firing `backup` after `hedgeDelayMs` only if `primary` is still pending."),
        ("TailHedgeReport", "dispatchHedgedOp", "Launch primary op, schedule backup op after `hedgeDelayMs`, cancel timer if primary finishes early."),
    ]
    for win_t, fn_name, desc in v5:
        api = f"export interface {win_t}<T> {{ readonly source: 'primary' | 'backup'; readonly value: T; }}\nexport function {fn_name}<T>(primary: () => Promise<T>, backup: () => Promise<T>, hedgeDelayMs: number): Promise<{win_t}<T>>;"
        code = f"""
export interface {win_t}<T> {{
  readonly source: "primary" | "backup";
  readonly value: T;
}}

export function {fn_name}<T>(
  primary: () => Promise<T>,
  backup: () => Promise<T>,
  hedgeDelayMs: number,
): Promise<{win_t}<T>> {{
  return new Promise<{win_t}<T>>((resolve, reject) => {{
    let settled = false;
    let backupStarted = false;
    let primaryErr: unknown;
    let primaryFailed = false;
    let backupFailed = false;
    let backupErr: unknown;

    const finishOk = (source: "primary" | "backup", value: T): void => {{
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({{ source, value }});
    }};

    const maybeFail = (): void => {{
      if (settled) return;
      if (primaryFailed && backupFailed) {{
        settled = true;
        clearTimeout(timer);
        reject(primaryErr ?? backupErr);
      }}
    }};

    const startBackup = (): void => {{
      if (settled || backupStarted) return;
      backupStarted = true;
      backup().then(
        (v) => finishOk("backup", v),
        (err: unknown) => {{
          backupFailed = true;
          backupErr = err;
          maybeFail();
        }},
      );
    }};

    const timer = setTimeout(startBackup, Math.max(0, hedgeDelayMs));
    primary().then(
      (v) => finishOk("primary", v),
      (err: unknown) => {{
        primaryFailed = true;
        primaryErr = err;
        clearTimeout(timer);
        if (!backupStarted) startBackup();
        else maybeFail();
      }},
    );
  }});
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let backupCalled = false;
  const r1 = await {fn_name}(async () => "p", async () => {{ backupCalled = true; return "b"; }}, 30);
  assertEq(r1, {{ source: "primary", value: "p" }});
  assert(!backupCalled, "backup should not start when primary is fast");
  const r2 = await {fn_name}(
    () => new Promise<string>((r) => setTimeout(() => r("slow-p"), 50)),
    async () => "fast-b",
    5,
  );
  assertEq(r2, {{ source: "backup", value: "fast-b" }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 6: Soft-timeout warning callback + hard timeout (4 variants)
    v6 = [
        ("SoftTimeoutOpts", "awaitWithSoftWarning", "Invoke `onSlow()` if still pending after `softMs`, and reject with Error if still pending after `hardMs`."),
        ("DualThresholdOpts", "guardWithThresholds", "Support both soft warning timer and hard cancellation timer, cleaning up both timers on settlement."),
        ("SlowOpWatchCfg", "watchAsyncThresholds", "Trigger `onSlow` once after `softMs` and reject after `hardMs`, clearing timers on early completion."),
        ("TwoStageTimeout", "runTwoStageTimeout", "Run an async promise with soft slow-op notification and hard timeout rejection."),
    ]
    for cfg_t, fn_name, desc in v6:
        api = f"export interface {cfg_t} {{ readonly softMs: number; readonly hardMs: number; readonly onSlow: () => void; }}\nexport function {fn_name}<T>(promise: Promise<T>, opts: {cfg_t}): Promise<T>;"
        code = f"""
export interface {cfg_t} {{
  readonly softMs: number;
  readonly hardMs: number;
  readonly onSlow: () => void;
}}

export async function {fn_name}<T>(promise: Promise<T>, opts: {cfg_t}): Promise<T> {{
  let softTimer: ReturnType<typeof setTimeout> | undefined;
  let hardTimer: ReturnType<typeof setTimeout> | undefined;
  const hardPromise = new Promise<never>((_res, rej) => {{
    softTimer = setTimeout(() => opts.onSlow(), Math.max(0, opts.softMs));
    hardTimer = setTimeout(() => rej(new Error(`Hard timeout after ${{opts.hardMs}}ms`)), Math.max(0, opts.hardMs));
  }});
  try {{
    return await Promise.race([promise, hardPromise]);
  }} finally {{
    if (softTimer !== undefined) clearTimeout(softTimer);
    if (hardTimer !== undefined) clearTimeout(hardTimer);
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let warned = 0;
  const v = await {fn_name}(new Promise<string>((r) => setTimeout(() => r("ok"), 15)), {{
    softMs: 4, hardMs: 60, onSlow: () => {{ warned++; }},
  }});
  assertEq(v, "ok");
  assertEq(warned, 1);
  await assertRejects(() => {fn_name}(new Promise<string>((r) => setTimeout(() => r("late"), 60)), {{
    softMs: 3, hardMs: 8, onSlow: () => {{}},
  }}), "Hard timeout");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    return out


def _build_abort_workflows() -> list[TsSpec]:
    fam = "async_abort_workflows"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Linked composite AbortSignal (4 variants)
    v1 = [
        ("LinkedSignalHandle", "combineAbortSignals", "Combine multiple AbortSignals into one child AbortController with a `dispose()` method that removes all listeners."),
        ("MergedAbortController", "linkAbortSignals", "Create a linked AbortSignal that aborts as soon as any input signal aborts, and cleans up on `dispose()`."),
        ("CompositeAbortScope", "mergeSignalsWithDispose", "Aggregate arbitrary AbortSignals into a single derived signal with zero listener leaks after `dispose()`."),
        ("AbortGroupHandle", "createCompositeSignal", "Link an array of AbortSignals into a unified AbortSignal + cleanup handle."),
    ]
    for h_t, fn_name, desc in v1:
        api = f"export interface {h_t} {{ readonly signal: AbortSignal; dispose(): void; }}\nexport function {fn_name}(signals: readonly AbortSignal[]): {h_t};"
        code = f"""
export interface {h_t} {{
  readonly signal: AbortSignal;
  dispose(): void;
}}

export function {fn_name}(signals: readonly AbortSignal[]): {h_t} {{
  const controller = new AbortController();
  const cleanups: (() => void)[] = [];
  const dispose = (): void => {{
    for (const fn of cleanups) fn();
    cleanups.length = 0;
  }};
  for (const sig of signals) {{
    if (sig.aborted) {{
      controller.abort(sig.reason);
      dispose();
      return {{ signal: controller.signal, dispose }};
    }}
    const onAbort = (): void => {{
      controller.abort(sig.reason);
      dispose();
    }};
    sig.addEventListener("abort", onAbort, {{ once: true }});
    cleanups.push(() => sig.removeEventListener("abort", onAbort));
  }}
  return {{ signal: controller.signal, dispose }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const a = new AbortController();
const b = new AbortController();
const linked = {fn_name}([a.signal, b.signal]);
assert(!linked.signal.aborted);
b.abort("stop-b");
assert(linked.signal.aborted);
const c = new AbortController();
const linked2 = {fn_name}([c.signal]);
linked2.dispose();
c.abort();
assert(!linked2.signal.aborted, "disposed link should not abort");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 2: Partial-progress collector on abort (4 variants)
    v2 = [
        ("PartialRunReport", "collectUntilAborted", "Process items sequentially; if `signal` aborts mid-way, stop and return `{ completed, aborted: true, nextIndex }`."),
        ("CheckpointRunResult", "runWithAbortCheckpoint", "Execute sequential async work and return partial outputs + checkpoint index if aborted."),
        ("ResumableBatchOut", "processResumableBatch", "Support graceful abort that returns already-completed results and the index to resume from."),
        ("GracefulStopResult", "mapUntilCancelled", "Map items sequentially and gracefully return partial results when `signal` aborts."),
    ]
    for res_t, fn_name, desc in v2:
        api = f"export interface {res_t}<R> {{ readonly completed: R[]; readonly aborted: boolean; readonly nextIndex: number; }}\nexport function {fn_name}<T, R>(items: readonly T[], fn: (item: T) => Promise<R>, signal: AbortSignal): Promise<{res_t}<R>>;"
        code = f"""
export interface {res_t}<R> {{
  readonly completed: R[];
  readonly aborted: boolean;
  readonly nextIndex: number;
}}

export async function {fn_name}<T, R>(
  items: readonly T[],
  fn: (item: T) => Promise<R>,
  signal: AbortSignal,
): Promise<{res_t}<R>> {{
  const completed: R[] = [];
  for (let i = 0; i < items.length; i++) {{
    if (signal.aborted) {{
      return {{ completed, aborted: true, nextIndex: i }};
    }}
    const item = items[i] as T;
    completed.push(await fn(item));
  }}
  return {{ completed, aborted: false, nextIndex: items.length }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const ac = new AbortController();
  const r = await {fn_name}([1, 2, 3, 4], async (n) => {{
    if (n === 2) ac.abort();
    return n * 10;
  }}, ac.signal);
  assertEq(r, {{ completed: [10, 20], aborted: true, nextIndex: 2 }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 3: Resource scope with guaranteed async cleanup on abort or error (4 variants)
    v3 = [
        ("ScopedResource", "withAbortableResource", "Acquire a resource, pass it to `use(res, signal)`, and always invoke `release(res)` even if `signal` aborts or `use` throws."),
        ("ManagedHandle", "useCancellableHandle", "Guarantee resource release on completion, exception, or abort; reject immediately if already aborted before acquire."),
        ("LeasedResource", "runWithScopedLease", "Run an async callback with an acquired lease and ensure release runs exactly once."),
        ("GuardedSession", "withManagedSession", "Acquire, run with AbortSignal check, and release resource safely in a single-call guarantee."),
    ]
    for r_t, fn_name, desc in v3:
        api = f"export interface {r_t}<R> {{ acquire(): Promise<R>; release(res: R): Promise<void>; }}\nexport function {fn_name}<R, T>(lifecycle: {r_t}<R>, signal: AbortSignal, use: (res: R, signal: AbortSignal) => Promise<T>): Promise<T>;"
        code = f"""
export interface {r_t}<R> {{
  acquire(): Promise<R>;
  release(res: R): Promise<void>;
}}

export async function {fn_name}<R, T>(
  lifecycle: {r_t}<R>,
  signal: AbortSignal,
  use: (res: R, signal: AbortSignal) => Promise<T>,
): Promise<T> {{
  if (signal.aborted) {{
    throw new Error("Aborted before acquire");
  }}
  const res = await lifecycle.acquire();
  let released = false;
  const releaseOnce = async (): Promise<void> => {{
    if (released) return;
    released = true;
    await lifecycle.release(res);
  }};
  try {{
    if (signal.aborted) throw new Error("Aborted after acquire");
    return await use(res, signal);
  }} finally {{
    await releaseOnce();
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let acquired = 0, released = 0;
  const lc = {{
    acquire: async () => {{ acquired++; return "conn"; }},
    release: async () => {{ released++; }},
  }};
  const ac = new AbortController();
  const v = await {fn_name}(lc, ac.signal, async (r) => r + ":ok");
  assertEq(v, "conn:ok");
  assertEq([acquired, released], [1, 1]);
  await assertRejects(() => {fn_name}(lc, ac.signal, async () => {{ throw new Error("fail"); }}), "fail");
  assertEq([acquired, released], [2, 2]);
  ac.abort();
  await assertRejects(() => {fn_name}(lc, ac.signal, async () => "x"), "Aborted");
  assertEq([acquired, released], [2, 2]);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 4: Cancellable polling loop until predicate succeeds (4 variants)
    v4 = [
        ("PollOptions", "pollUntilReady", "Poll an async probe every `intervalMs` until `predicate(val)` is true, maxAttempts reached, or `signal` aborts."),
        ("ReadinessSpec", "waitForCondition", "Repeatedly call async `probe` until `isReady(val)` passes, cancelling sleep immediately if `signal` fires."),
        ("StatusPollCfg", "pollWithAbort", "Poll with AbortSignal support and return `{ value, polls }` when predicate matches."),
        ("ProbeLoopOpts", "awaitProbeMatch", "Run a cancellable async polling loop returning the matching value and total poll count."),
    ]
    for cfg_t, fn_name, desc in v4:
        api = f"export interface {cfg_t}<T> {{ readonly intervalMs: number; readonly maxPolls: number; readonly predicate: (val: T) => boolean; readonly signal?: AbortSignal; }}\nexport function {fn_name}<T>(probe: () => Promise<T>, opts: {cfg_t}<T>): Promise<{{ value: T; polls: number }}>;"
        code = f"""
export interface {cfg_t}<T> {{
  readonly intervalMs: number;
  readonly maxPolls: number;
  readonly predicate: (val: T) => boolean;
  readonly signal?: AbortSignal;
}}

function waitStep(ms: number, signal?: AbortSignal): Promise<void> {{
  return new Promise<void>((resolve, reject) => {{
    if (signal?.aborted) {{ reject(new Error("Poll aborted")); return; }}
    const onAbort = (): void => {{ clearTimeout(t); reject(new Error("Poll aborted")); }};
    const t = setTimeout(() => {{ signal?.removeEventListener("abort", onAbort); resolve(); }}, Math.max(0, ms));
    signal?.addEventListener("abort", onAbort, {{ once: true }});
  }});
}}

export async function {fn_name}<T>(
  probe: () => Promise<T>,
  opts: {cfg_t}<T>,
): Promise<{{ value: T; polls: number }}> {{
  const limit = Math.max(1, Math.floor(opts.maxPolls));
  for (let polls = 1; polls <= limit; polls++) {{
    if (opts.signal?.aborted) throw new Error("Poll aborted");
    const value = await probe();
    if (opts.predicate(value)) return {{ value, polls }};
    if (polls < limit) await waitStep(opts.intervalMs, opts.signal);
  }}
  throw new Error("Poll limit reached without match");
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let cur = 0;
  const r = await {fn_name}(async () => ++cur, {{ intervalMs: 2, maxPolls: 5, predicate: (x) => x === 3 }});
  assertEq(r, {{ value: 3, polls: 3 }});
  const ac = new AbortController();
  setTimeout(() => ac.abort(), 5);
  await assertRejects(() => {fn_name}(async () => 0, {{ intervalMs: 40, maxPolls: 5, predicate: (x) => x === 1, signal: ac.signal }}), "aborted");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 5: Abortable delay queue / scheduled callback runner (4 variants)
    v5 = [
        ("ScheduledStep", "runScheduledTimeline", "Execute a sequence of `{ delayMs, action }` steps in order; cancel pending sleep immediately on `signal` abort."),
        ("TimedStageSpec", "executeTimedStages", "Run delayed async stages sequentially while honoring an AbortSignal."),
        ("DelayedTaskItem", "playDelayedSequence", "Sleep `delayMs` before each stage and collect results, aborting cleanly if cancelled."),
        ("CadenceStep", "runCadencePlan", "Execute timed async steps with abortable waits between stages."),
    ]
    for st_t, fn_name, desc in v5:
        api = f"export interface {st_t}<T> {{ readonly delayMs: number; readonly action: () => Promise<T>; }}\nexport function {fn_name}<T>(steps: readonly {st_t}<T>[], signal?: AbortSignal): Promise<T[]>;"
        code = f"""
export interface {st_t}<T> {{
  readonly delayMs: number;
  readonly action: () => Promise<T>;
}}

function delayOrAbort(ms: number, signal?: AbortSignal): Promise<void> {{
  return new Promise<void>((resolve, reject) => {{
    if (signal?.aborted) {{ reject(new Error("Timeline aborted")); return; }}
    if (ms <= 0) {{ resolve(); return; }}
    const onAbort = (): void => {{ clearTimeout(t); reject(new Error("Timeline aborted")); }};
    const t = setTimeout(() => {{ signal?.removeEventListener("abort", onAbort); resolve(); }}, ms);
    signal?.addEventListener("abort", onAbort, {{ once: true }});
  }});
}}

export async function {fn_name}<T>(
  steps: readonly {st_t}<T>[],
  signal?: AbortSignal,
): Promise<T[]> {{
  const out: T[] = [];
  for (const step of steps) {{
    await delayOrAbort(step.delayMs, signal);
    if (signal?.aborted) throw new Error("Timeline aborted");
    out.push(await step.action());
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const res = await {fn_name}([
    {{ delayMs: 2, action: async () => "a" }},
    {{ delayMs: 2, action: async () => "b" }},
  ]);
  assertEq(res, ["a", "b"]);
  const ac = new AbortController();
  setTimeout(() => ac.abort(), 5);
  await assertRejects(() => {fn_name}([{{ delayMs: 50, action: async () => "x" }}], ac.signal), "aborted");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 6: Abort-aware promise waiter with custom reason extraction (4 variants)
    v6 = [
        ("AbortWaitResult", "awaitWithAbortResult", "Await a promise alongside an AbortSignal and return `{ status: 'resolved', value } | { status: 'aborted', reason }`."),
        ("CancelRaceOutcome", "settleOrCancel", "Never reject on abort; return a discriminated union indicating resolved value vs abort reason string."),
        ("SignalWaitOutcome", "raceSignalCleanly", "Race a promise against `AbortSignal` and remove the abort listener when the promise finishes first."),
        ("GuardedAwaitUnion", "observeWithSignal", "Return `{ ok: true, value }` or `{ ok: false, aborted: true, reason }` cleanly without listener leaks."),
    ]
    for res_t, fn_name, desc in v6:
        api = f"export type {res_t}<T> = {{ readonly status: 'resolved'; readonly value: T }} | {{ readonly status: 'aborted'; readonly reason: string }};\nexport function {fn_name}<T>(promise: Promise<T>, signal: AbortSignal): Promise<{res_t}<T>>;"
        code = f"""
export type {res_t}<T> =
  | {{ readonly status: "resolved"; readonly value: T }}
  | {{ readonly status: "aborted"; readonly reason: string }};

function reasonToString(reason: unknown): string {{
  if (reason instanceof Error) return reason.message;
  if (reason === undefined) return "aborted";
  return String(reason);
}}

export function {fn_name}<T>(
  promise: Promise<T>,
  signal: AbortSignal,
): Promise<{res_t}<T>> {{
  if (signal.aborted) {{
    return Promise.resolve({{ status: "aborted", reason: reasonToString(signal.reason) }});
  }}
  return new Promise<{res_t}<T>>((resolve, reject) => {{
    let done = false;
    const onAbort = (): void => {{
      if (done) return;
      done = true;
      resolve({{ status: "aborted", reason: reasonToString(signal.reason) }});
    }};
    signal.addEventListener("abort", onAbort, {{ once: true }});
    promise.then(
      (value) => {{
        if (done) return;
        done = true;
        signal.removeEventListener("abort", onAbort);
        resolve({{ status: "resolved", value }});
      }},
      (err: unknown) => {{
        if (done) return;
        done = true;
        signal.removeEventListener("abort", onAbort);
        reject(err);
      }},
    );
  }});
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const ac1 = new AbortController();
  const ok = await {fn_name}(Promise.resolve(123), ac1.signal);
  assertEq(ok, {{ status: "resolved", value: 123 }});
  const ac2 = new AbortController();
  setTimeout(() => ac2.abort("user-stop"), 4);
  const ab = await {fn_name}(new Promise<number>((r) => setTimeout(() => r(1), 50)), ac2.signal);
  assertEq(ab, {{ status: "aborted", reason: "user-stop" }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    return out


def _build_iter_transforms() -> list[TsSpec]:
    fam = "async_iter_transforms"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Async batch chunker generator (4 variants)
    v1 = [
        ("BatchStreamOpts", "chunkAsyncStream", True, "Yield arrays of at most `size` elements, emitting any final partial batch."),
        ("WindowBatchCfg", "batchAsyncIterable", False, "Yield fixed-size chunks and drop any trailing partial batch when `dropPartial` is true."),
        ("PageChunkSpec", "groupAsyncPages", True, "Buffer items from an AsyncIterable into arrays of `size`, throwing RangeError if `size < 1`."),
        ("StreamSliceCfg", "sliceAsyncBatches", False, "Collect async stream elements into batches of `size` with optional `dropPartial` behavior."),
    ]
    for cfg_t, fn_name, always_emit, desc in v1:
        if always_emit:
            api = f"export interface {cfg_t} {{ readonly size: number; }}\nexport function {fn_name}<T>(source: AsyncIterable<T>, opts: {cfg_t}): AsyncGenerator<T[], void, undefined>;"
            code = f"""
export interface {cfg_t} {{
  readonly size: number;
}}

export async function* {fn_name}<T>(
  source: AsyncIterable<T>,
  opts: {cfg_t},
): AsyncGenerator<T[], void, undefined> {{
  if (!Number.isInteger(opts.size) || opts.size < 1) {{
    throw new RangeError("size must be a positive integer");
  }}
  let buf: T[] = [];
  for await (const item of source) {{
    buf.push(item);
    if (buf.length >= opts.size) {{
      yield buf;
      buf = [];
    }}
  }}
  if (buf.length > 0) yield buf;
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
async function* gen() {{ for (const x of [1, 2, 3, 4, 5]) yield x; }}
async function main() {{
  const out: number[][] = [];
  for await (const c of {fn_name}(gen(), {{ size: 2 }})) out.push(c);
  assertEq(out, [[1, 2], [3, 4], [5]]);
}}
main();
"""
        else:
            api = f"export interface {cfg_t} {{ readonly size: number; readonly dropPartial?: boolean; }}\nexport function {fn_name}<T>(source: AsyncIterable<T>, opts: {cfg_t}): AsyncGenerator<T[], void, undefined>;"
            code = f"""
export interface {cfg_t} {{
  readonly size: number;
  readonly dropPartial?: boolean;
}}

export async function* {fn_name}<T>(
  source: AsyncIterable<T>,
  opts: {cfg_t},
): AsyncGenerator<T[], void, undefined> {{
  if (!Number.isInteger(opts.size) || opts.size < 1) {{
    throw new RangeError("size must be a positive integer");
  }}
  let buf: T[] = [];
  for await (const item of source) {{
    buf.push(item);
    if (buf.length === opts.size) {{
      yield buf;
      buf = [];
    }}
  }}
  if (buf.length > 0 && !opts.dropPartial) yield buf;
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
async function* gen() {{ for (const x of [10, 20, 30, 40, 50]) yield x; }}
async function main() {{
  const kept: number[][] = [];
  for await (const c of {fn_name}(gen(), {{ size: 2 }})) kept.push(c);
  assertEq(kept, [[10, 20], [30, 40], [50]]);
  const dropped: number[][] = [];
  for await (const c of {fn_name}(gen(), {{ size: 2, dropPartial: true }})) dropped.push(c);
  assertEq(dropped, [[10, 20], [30, 40]]);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement async generator `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 2: Async filterMap / flatMap pipeline (4 variants)
    v2 = [
        ("FilterMapStep", "filterMapAsync", "Apply an async mapper returning `R | null | undefined` and yield only non-nullish values."),
        ("StreamProjector", "compactMapStream", "Transform items lazily with an async function and skip `undefined` results."),
        ("AsyncSelectMap", "selectNonNullAsync", "Lazily transform an AsyncIterable, filtering out null/undefined outputs without buffering all items."),
        ("LazyCompactPipe", "transformAndFilterAsync", "Yield mapped non-nullish results from an AsyncIterable in order."),
    ]
    for marker, fn_name, desc in v2:
        api = f"export type {marker}<T, R> = (item: T, index: number) => Promise<R | null | undefined> | R | null | undefined;\nexport function {fn_name}<T, R>(source: AsyncIterable<T>, fn: {marker}<T, R>): AsyncGenerator<R, void, undefined>;"
        code = f"""
export type {marker}<T, R> = (
  item: T,
  index: number,
) => Promise<R | null | undefined> | R | null | undefined;

export async function* {fn_name}<T, R>(
  source: AsyncIterable<T>,
  fn: {marker}<T, R>,
): AsyncGenerator<R, void, undefined> {{
  let idx = 0;
  for await (const item of source) {{
    const mapped = await fn(item, idx++);
    if (mapped !== null && mapped !== undefined) {{
      yield mapped;
    }}
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function* src() {{ yield "10"; yield "bad"; yield "25"; yield "0"; }}
async function main() {{
  const nums: number[] = [];
  for await (const n of {fn_name}(src(), async (s) => {{
    const parsed = Number(s);
    return Number.isNaN(parsed) ? null : parsed;
  }})) nums.push(n);
  assertEq(nums, [10, 25, 0]);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 3: takeWhile / skipWhile async combinator (4 variants)
    v3 = [
        ("TakeWhilePredicate", "takeWhileAsync", True, "Yield items while `pred(item)` returns true; stop immediately on first false without consuming further."),
        ("SkipWhilePredicate", "skipWhileAsync", False, "Skip leading items while `pred(item)` is true, then yield the first failing item and all remaining items."),
        ("GateKeepPred", "yieldWhileAsync", True, "Lazily yield elements from an AsyncIterable until predicate returns false."),
        ("DropPrefixPred", "dropWhileAsync", False, "Drop prefix elements matching predicate and yield all subsequent elements."),
    ]
    for pred_t, fn_name, is_take, desc in v3:
        api = f"export type {pred_t}<T> = (item: T) => boolean | Promise<boolean>;\nexport function {fn_name}<T>(source: AsyncIterable<T>, pred: {pred_t}<T>): AsyncGenerator<T, void, undefined>;"
        if is_take:
            code = f"""
export type {pred_t}<T> = (item: T) => boolean | Promise<boolean>;

export async function* {fn_name}<T>(
  source: AsyncIterable<T>,
  pred: {pred_t}<T>,
): AsyncGenerator<T, void, undefined> {{
  for await (const item of source) {{
    if (!(await pred(item))) return;
    yield item;
  }}
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
async function* nums() {{ for (const n of [2, 4, 6, 7, 8]) yield n; }}
async function main() {{
  const res: number[] = [];
  for await (const n of {fn_name}(nums(), (x) => x % 2 === 0)) res.push(n);
  assertEq(res, [2, 4, 6]);
}}
main();
"""
        else:
            code = f"""
export type {pred_t}<T> = (item: T) => boolean | Promise<boolean>;

export async function* {fn_name}<T>(
  source: AsyncIterable<T>,
  pred: {pred_t}<T>,
): AsyncGenerator<T, void, undefined> {{
  let skipping = true;
  for await (const item of source) {{
    if (skipping) {{
      if (await pred(item)) continue;
      skipping = false;
    }}
    yield item;
  }}
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
async function* nums() {{ for (const n of [2, 4, 5, 6, 8]) yield n; }}
async function main() {{
  const res: number[] = [];
  for await (const n of {fn_name}(nums(), (x) => x % 2 === 0)) res.push(n);
  assertEq(res, [5, 6, 8]);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 4: Stateful scan / running-accumulator async stream (4 variants)
    v4 = [
        ("ScanReducer", "scanAsyncStream", False, "Yield every intermediate accumulator state after folding each incoming item."),
        ("RunningFoldFn", "emitRunningFold", True, "Yield the initial seed first, then each updated accumulator state."),
        ("AsyncAccumStep", "streamScanValues", False, "Produce a stream of running folded values from an AsyncIterable."),
        ("PrefixFoldStep", "asyncPrefixReduce", True, "Emit seed followed by each running reduction step lazily."),
    ]
    for fn_t, fn_name, emit_seed, desc in v4:
        api = f"export type {fn_t}<T, A> = (acc: A, item: T) => A | Promise<A>;\nexport function {fn_name}<T, A>(source: AsyncIterable<T>, initial: A, reducer: {fn_t}<T, A>): AsyncGenerator<A, void, undefined>;"
        seed_line = "yield acc;\n" if emit_seed else ""
        code = f"""
export type {fn_t}<T, A> = (acc: A, item: T) => A | Promise<A>;

export async function* {fn_name}<T, A>(
  source: AsyncIterable<T>,
  initial: A,
  reducer: {fn_t}<T, A>,
): AsyncGenerator<A, void, undefined> {{
  let acc = initial;
  {seed_line}  for await (const item of source) {{
    acc = await reducer(acc, item);
    yield acc;
  }}
}}
"""
        exp = "[0, 1, 3, 6]" if emit_seed else "[1, 3, 6]"
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function* vals() {{ yield 1; yield 2; yield 3; }}
async function main() {{
  const out: number[] = [];
  for await (const v of {fn_name}(vals(), 0, (a, b) => a + b)) out.push(v);
  assertEq(out, {exp});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 5: Concurrent merge of multiple AsyncIterables (4 variants)
    v5 = [
        ("MergedTag", "mergeAsyncStreams", "Merge multiple AsyncIterables concurrently, yielding each value as soon as its source produces it."),
        ("FanInEvent", "fanInAsyncIterables", "Concurrently consume N AsyncIterables and yield `{ sourceIndex, value }` as items arrive."),
        ("StreamMultiplex", "interleaveAsyncSources", "Multiplex multiple async iterables in arrival order without blocking fast streams behind slow ones."),
        ("CombinedItem", "muxAsyncIterables", "Combine N AsyncIterables concurrently, finishing once all input streams complete."),
    ]
    for item_t, fn_name, desc in v5:
        api = f"export interface {item_t}<T> {{ readonly sourceIndex: number; readonly value: T; }}\nexport function {fn_name}<T>(sources: readonly AsyncIterable<T>[]): AsyncGenerator<{item_t}<T>, void, undefined>;"
        code = f"""
export interface {item_t}<T> {{
  readonly sourceIndex: number;
  readonly value: T;
}}

export async function* {fn_name}<T>(
  sources: readonly AsyncIterable<T>[],
): AsyncGenerator<{item_t}<T>, void, undefined> {{
  const iterators = sources.map((s) => s[Symbol.asyncIterator]());
  type Pending = Promise<{{ idx: number; res: IteratorResult<T> }}>;
  const pending = new Map<number, Pending>();

  const schedule = (idx: number): void => {{
    const it = iterators[idx];
    if (!it) return;
    pending.set(idx, it.next().then((res) => ({{ idx, res }})));
  }};

  for (let i = 0; i < iterators.length; i++) schedule(i);

  while (pending.size > 0) {{
    const {{ idx, res }} = await Promise.race(pending.values());
    pending.delete(idx);
    if (!res.done) {{
      yield {{ sourceIndex: idx, value: res.value }};
      schedule(idx);
    }}
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function* slow() {{ await new Promise((r) => setTimeout(r, 12)); yield "s1"; }}
async function* fast() {{ await new Promise((r) => setTimeout(r, 2)); yield "f1"; yield "f2"; }}
async function main() {{
  const got: Array<{{ sourceIndex: number; value: string }}> = [];
  for await (const item of {fn_name}([slow(), fast()])) got.push(item);
  assertEq(got.length, 3);
  assertEq(got[0]?.value, "f1");
  assertEq(got[2]?.value, "s1");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 6: Sliding window & deduplicate-consecutive async stream (4 variants)
    v6 = [
        ("SlidingFrame", "slidingWindowAsync", True, "Yield overlapping sliding windows of exact length `windowSize` (skip if stream shorter than `windowSize`)."),
        ("DedupStreamKey", "dedupeAdjacentAsync", False, "Yield items skipping consecutive duplicates according to `keyOf(item)`."),
        ("RollingTuple", "rollingWindowStream", True, "Emit each contiguous window of `windowSize` items as a fresh array copy."),
        ("DistinctRunKey", "collapseRunsAsync", False, "Collapse adjacent elements sharing the same key from `keyOf`, preserving non-adjacent repeats."),
    ]
    for marker, fn_name, is_win, desc in v6:
        if is_win:
            api = f"export type {marker}<T> = T[];\nexport function {fn_name}<T>(source: AsyncIterable<T>, windowSize: number): AsyncGenerator<{marker}<T>, void, undefined>;"
            code = f"""
export type {marker}<T> = T[];

export async function* {fn_name}<T>(
  source: AsyncIterable<T>,
  windowSize: number,
): AsyncGenerator<{marker}<T>, void, undefined> {{
  if (!Number.isInteger(windowSize) || windowSize < 1) {{
    throw new RangeError("windowSize must be >= 1");
  }}
  const win: T[] = [];
  for await (const item of source) {{
    win.push(item);
    if (win.length > windowSize) win.shift();
    if (win.length === windowSize) yield [...win];
  }}
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
async function* seq() {{ for (const x of [1, 2, 3, 4]) yield x; }}
async function main() {{
  const out: number[][] = [];
  for await (const w of {fn_name}(seq(), 3)) out.push(w);
  assertEq(out, [[1, 2, 3], [2, 3, 4]]);
}}
main();
"""
        else:
            api = f"export type {marker}<T, K> = (item: T) => K;\nexport function {fn_name}<T, K>(source: AsyncIterable<T>, keyOf: {marker}<T, K>): AsyncGenerator<T, void, undefined>;"
            code = f"""
export type {marker}<T, K> = (item: T) => K;

export async function* {fn_name}<T, K>(
  source: AsyncIterable<T>,
  keyOf: {marker}<T, K>,
): AsyncGenerator<T, void, undefined> {{
  let hasPrev = false;
  let prevKey: K | undefined;
  for await (const item of source) {{
    const k = keyOf(item);
    if (!hasPrev || !Object.is(k, prevKey)) {{
      hasPrev = true;
      prevKey = k;
      yield item;
    }}
  }}
}}
"""
            test = f"""
import {{ {fn_name} }} from "./solution.js";
async function* seq() {{ for (const x of ["a", "a", "b", "b", "a"]) yield x; }}
async function main() {{
  const out: string[] = [];
  for await (const v of {fn_name}(seq(), (s) => s)) out.push(v);
  assertEq(out, ["a", "b", "a"]);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}`. {desc}", api, code, test, idx))
        idx += 1

    return out


def _build_rate_limiter() -> list[TsSpec]:
    fam = "async_rate_limiter"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Token-bucket rate limiter with injectable clock (4 variants)
    v1 = [
        ("TokenBucketCfg", "TokenBucketLimiter", "Burst-capable token bucket using injectable `now()` clock (default `Date.now`). `tryTake(cost)` returns true/false without blocking."),
        ("BurstLimiterOpts", "BurstRateGate", "Refill tokens proportionally to elapsed ms up to `capacity`; reject cost > capacity with RangeError."),
        ("QuotaBucketSpec", "RefillTokenGate", "Track fractional tokens with injectable clock, supporting `tryTake(cost)` and `available()`."),
        ("ThrottleBucketCfg", "WeightedTokenBucket", "Implement a deterministic token bucket with `tryTake(cost)` and `msUntilAvailable(cost)`."),
    ]
    for cfg_t, cls_name, desc in v1:
        api = f"export interface {cfg_t} {{ readonly capacity: number; readonly refillPerMs: number; readonly now?: () => number; }}\nexport class {cls_name} {{ constructor(cfg: {cfg_t}); tryTake(cost?: number): boolean; msUntilAvailable(cost?: number): number; available(): number; }}"
        code = f"""
export interface {cfg_t} {{
  readonly capacity: number;
  readonly refillPerMs: number;
  readonly now?: () => number;
}}

export class {cls_name} {{
  private readonly capacity: number;
  private readonly refillPerMs: number;
  private readonly now: () => number;
  private tokens: number;
  private lastRefillMs: number;

  constructor(cfg: {cfg_t}) {{
    if (cfg.capacity <= 0 || cfg.refillPerMs <= 0) {{
      throw new RangeError("capacity and refillPerMs must be positive");
    }}
    this.capacity = cfg.capacity;
    this.refillPerMs = cfg.refillPerMs;
    this.now = cfg.now ?? (() => Date.now());
    this.tokens = cfg.capacity;
    this.lastRefillMs = this.now();
  }}

  private refill(): void {{
    const cur = this.now();
    const elapsed = Math.max(0, cur - this.lastRefillMs);
    if (elapsed > 0) {{
      this.tokens = Math.min(this.capacity, this.tokens + elapsed * this.refillPerMs);
      this.lastRefillMs = cur;
    }}
  }}

  available(): number {{
    this.refill();
    return this.tokens;
  }}

  tryTake(cost = 1): boolean {{
    if (cost <= 0 || cost > this.capacity) {{
      throw new RangeError("invalid token cost");
    }}
    this.refill();
    if (this.tokens + 1e-9 < cost) return false;
    this.tokens = Math.max(0, this.tokens - cost);
    return true;
  }}

  msUntilAvailable(cost = 1): number {{
    if (cost <= 0 || cost > this.capacity) {{
      throw new RangeError("invalid token cost");
    }}
    this.refill();
    if (this.tokens >= cost) return 0;
    return Math.ceil((cost - this.tokens) / this.refillPerMs);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
let clock = 1000;
const b = new {cls_name}({{ capacity: 5, refillPerMs: 0.1, now: () => clock }});
assert(b.tryTake(3));
assert(b.tryTake(2));
assert(!b.tryTake(1));
assertEq(b.msUntilAvailable(1), 10);
clock += 20;
assert(b.tryTake(2));
assert(!b.tryTake(1));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 2: Sliding-window log limiter per key (4 variants)
    v2 = [
        ("WindowQuotaCfg", "SlidingWindowLimiter", "Per-key sliding-window rate limiter allowing at most `maxHits` events in any `windowMs` span."),
        ("TenantWindowOpts", "KeyedWindowGate", "Track timestamps per tenant key, prune expired entries, and report remaining quota."),
        ("RollingRateSpec", "PerKeySlidingLimiter", "Allow up to `maxHits` requests per `windowMs` per key with injectable `now()` clock."),
        ("AccessWindowCfg", "TenantRateTracker", "Enforce per-key sliding-window quotas with `allow(key)` and `remaining(key)`."),
    ]
    for cfg_t, cls_name, desc in v2:
        api = f"export interface {cfg_t} {{ readonly maxHits: number; readonly windowMs: number; readonly now?: () => number; }}\nexport class {cls_name} {{ constructor(cfg: {cfg_t}); allow(key: string): boolean; remaining(key: string): number; }}"
        code = f"""
export interface {cfg_t} {{
  readonly maxHits: number;
  readonly windowMs: number;
  readonly now?: () => number;
}}

export class {cls_name} {{
  private readonly maxHits: number;
  private readonly windowMs: number;
  private readonly now: () => number;
  private readonly log = new Map<string, number[]>();

  constructor(cfg: {cfg_t}) {{
    this.maxHits = Math.max(1, Math.floor(cfg.maxHits));
    this.windowMs = Math.max(1, cfg.windowMs);
    this.now = cfg.now ?? (() => Date.now());
  }}

  private pruned(key: string, cur: number): number[] {{
    const cutoff = cur - this.windowMs;
    const arr = this.log.get(key) ?? [];
    const fresh = arr.filter((t) => t > cutoff);
    if (fresh.length === 0) this.log.delete(key);
    else this.log.set(key, fresh);
    return fresh;
  }}

  allow(key: string): boolean {{
    const cur = this.now();
    const fresh = this.pruned(key, cur);
    if (fresh.length >= this.maxHits) return false;
    fresh.push(cur);
    this.log.set(key, fresh);
    return true;
  }}

  remaining(key: string): number {{
    const fresh = this.pruned(key, this.now());
    return Math.max(0, this.maxHits - fresh.length);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
let t = 100;
const lim = new {cls_name}({{ maxHits: 2, windowMs: 50, now: () => t }});
assert(lim.allow("u1"));
assertEq(lim.remaining("u1"), 1);
t = 120;
assert(lim.allow("u1"));
assert(!lim.allow("u1"));
assert(lim.allow("u2"));
t = 151;
assert(lim.allow("u1"));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 3: Async counting semaphore with FIFO waiters (4 variants)
    v3 = [
        ("PermitGuard", "AsyncSemaphore", "FIFO counting semaphore with `acquire()` returning a release function (idempotent) and `withPermit(fn)`."),
        ("SlotLease", "ConcurrencyGate", "Limit concurrent async sections to `permits` with strict FIFO wakeup and idempotent release."),
        ("ResourcePermit", "CountingAsyncGate", "Provide `acquire(): Promise<() => void>` and `runExclusive<T>(fn)` ensuring release even on error."),
        ("BoundedPermit", "FifoSemaphore", "Counting semaphore enforcing max simultaneous permits and tracking `available` / `queued`."),
    ]
    for p_t, cls_name, desc in v3:
        api = f"export type {p_t} = () => void;\nexport class {cls_name} {{ constructor(permits: number); readonly available: number; readonly queued: number; acquire(): Promise<{p_t}>; withPermit<T>(fn: () => Promise<T>): Promise<T>; }}"
        code = f"""
export type {p_t} = () => void;

export class {cls_name} {{
  private free: number;
  private readonly waiters: Array<() => void> = [];

  constructor(permits: number) {{
    if (!Number.isInteger(permits) || permits < 1) {{
      throw new RangeError("permits must be a positive integer");
    }}
    this.free = permits;
  }}

  get available(): number {{
    return this.free;
  }}

  get queued(): number {{
    return this.waiters.length;
  }}

  private makeRelease(): {p_t} {{
    let released = false;
    return () => {{
      if (released) return;
      released = true;
      const next = this.waiters.shift();
      if (next) next();
      else this.free++;
    }};
  }}

  acquire(): Promise<{p_t}> {{
    if (this.free > 0) {{
      this.free--;
      return Promise.resolve(this.makeRelease());
    }}
    return new Promise<{p_t}>((resolve) => {{
      this.waiters.push(() => resolve(this.makeRelease()));
    }});
  }}

  async withPermit<T>(fn: () => Promise<T>): Promise<T> {{
    const release = await this.acquire();
    try {{
      return await fn();
    }} finally {{
      release();
    }}
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const sem = new {cls_name}(1);
  const order: number[] = [];
  const p1 = sem.withPermit(async () => {{
    order.push(1);
    await new Promise((r) => setTimeout(r, 10));
    order.push(2);
    return "a";
  }});
  const p2 = sem.withPermit(async () => {{
    order.push(3);
    return "b";
  }});
  assertEq(sem.queued, 1);
  assertEq(await Promise.all([p1, p2]), ["a", "b"]);
  assertEq(order, [1, 2, 3]);
  assertEq(sem.available, 1);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 4: Async paced scheduler (minimum spacing between task starts) (4 variants)
    v4 = [
        ("PacerStats", "AsyncPacer", "Enforce at least `minIntervalMs` between consecutive task starts while queuing calls in FIFO order."),
        ("SpacingGuard", "IntervalThrottleQueue", "Schedule async thunks so consecutive starts are spaced by at least `minIntervalMs`."),
        ("CadenceLimiter", "MinSpacingScheduler", "Serialize start timestamps with minimum `minIntervalMs` gap and execute tasks cleanly."),
        ("DripScheduler", "FixedIntervalLimiter", "Pace async operations at most once per `minIntervalMs` with FIFO ordering."),
    ]
    for marker, cls_name, desc in v4:
        api = f"export interface {marker} {{ readonly scheduled: number; }}\nexport class {cls_name} {{ constructor(minIntervalMs: number); schedule<T>(fn: () => Promise<T>): Promise<T>; stats(): {marker}; }}"
        code = f"""
export interface {marker} {{
  readonly scheduled: number;
}}

export class {cls_name} {{
  private readonly minIntervalMs: number;
  private nextSlotMs = 0;
  private chain: Promise<void> = Promise.resolve();
  private count = 0;

  constructor(minIntervalMs: number) {{
    this.minIntervalMs = Math.max(0, minIntervalMs);
  }}

  schedule<T>(fn: () => Promise<T>): Promise<T> {{
    this.count++;
    const waitTurn = this.chain.then(async () => {{
      const now = Date.now();
      const wait = Math.max(0, this.nextSlotMs - now);
      if (wait > 0) {{
        await new Promise<void>((r) => setTimeout(r, wait));
      }}
      this.nextSlotMs = Date.now() + this.minIntervalMs;
    }});
    this.chain = waitTurn.catch(() => {{}});
    return waitTurn.then(() => fn());
  }}

  stats(): {marker} {{
    return {{ scheduled: this.count }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const pacer = new {cls_name}(6);
  const times: number[] = [];
  const res = await Promise.all([
    pacer.schedule(async () => {{ times.push(Date.now()); return 1; }}),
    pacer.schedule(async () => {{ times.push(Date.now()); return 2; }}),
    pacer.schedule(async () => {{ times.push(Date.now()); return 3; }}),
  ]);
  assertEq(res, [1, 2, 3]);
  assertEq(pacer.stats(), {{ scheduled: 3 }});
  assert((times[2] ?? 0) - (times[0] ?? 0) >= 8, "pacer did not space executions");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 5: Async weighted semaphore (tasks acquire N units of capacity) (4 variants)
    v5 = [
        ("WeightedTicket", "WeightedAsyncLimiter", "Acquire `weight` units from total `capacity`; block FIFO when insufficient capacity is free."),
        ("MemoryBudgetGate", "CapacityAsyncGate", "Gate async jobs by memory/cost weight, rejecting requests exceeding total capacity."),
        ("CostPermit", "WeightedSemaphore", "Allow concurrent execution only when sum of active weights <= capacity."),
        ("QuotaUnitLease", "AsyncWeightPool", "Manage weighted capacity permits with FIFO fairness and guaranteed release."),
    ]
    for t_name, cls_name, desc in v5:
        api = f"export type {t_name} = () => void;\nexport class {cls_name} {{ constructor(capacity: number); run<T>(weight: number, fn: () => Promise<T>): Promise<T>; readonly inUse: number; }}"
        code = f"""
export type {t_name} = () => void;

interface Waiter {{
  readonly weight: number;
  readonly grant: () => void;
}}

export class {cls_name} {{
  private readonly capacity: number;
  private used = 0;
  private readonly queue: Waiter[] = [];

  constructor(capacity: number) {{
    if (!Number.isInteger(capacity) || capacity < 1) {{
      throw new RangeError("capacity must be >= 1");
    }}
    this.capacity = capacity;
  }}

  get inUse(): number {{
    return this.used;
  }}

  private drain(): void {{
    while (this.queue.length > 0) {{
      const head = this.queue[0];
      if (!head || this.used + head.weight > this.capacity) break;
      this.queue.shift();
      this.used += head.weight;
      head.grant();
    }}
  }}

  private acquire(weight: number): Promise<{t_name}> {{
    if (!Number.isInteger(weight) || weight < 1 || weight > this.capacity) {{
      return Promise.reject(new RangeError("invalid weight"));
    }}
    const release = (): void => {{
      let done = false;
      return (() => {{
        if (done) return;
        done = true;
        this.used -= weight;
        this.drain();
      }})();
    }};
    const makeRel = (): {t_name} => {{
      let done = false;
      return () => {{
        if (done) return;
        done = true;
        this.used -= weight;
        this.drain();
      }};
    }};
    void release;
    if (this.queue.length === 0 && this.used + weight <= this.capacity) {{
      this.used += weight;
      return Promise.resolve(makeRel());
    }}
    return new Promise<{t_name}>((resolve) => {{
      this.queue.push({{ weight, grant: () => resolve(makeRel()) }});
    }});
  }}

  async run<T>(weight: number, fn: () => Promise<T>): Promise<T> {{
    const rel = await this.acquire(weight);
    try {{
      return await fn();
    }} finally {{
      rel();
    }}
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const gate = new {cls_name}(4);
  let peak = 0;
  const res = await Promise.all([
    gate.run(3, async () => {{ peak = Math.max(peak, gate.inUse); await new Promise((r) => setTimeout(r, 8)); return "a"; }}),
    gate.run(3, async () => {{ peak = Math.max(peak, gate.inUse); return "b"; }}),
    gate.run(1, async () => {{ peak = Math.max(peak, gate.inUse); return "c"; }}),
  ]);
  assertEq(res, ["a", "b", "c"]);
  assert(peak <= 4, `peak=${{peak}}`);
  assertEq(gate.inUse, 0);
  await assertRejects(() => gate.run(5, async () => 1));
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 6: Fixed-window counter limiter with reset time (4 variants)
    v6 = [
        ("QuotaDecision", "FixedWindowQuota", "Fixed-window counter returning `{ allowed, remaining, resetAtMs }` with injectable clock."),
        ("RateVerdict", "EpochWindowLimiter", "Bucket requests into fixed `windowMs` epochs and return structured allow/deny verdicts."),
        ("WindowPermitInfo", "BucketEpochLimiter", "Enforce fixed-epoch limits per key and report exact `resetAtMs` boundary."),
        ("LimitCheckReply", "FixedEpochGate", "Track per-key hits per fixed window and expose remaining count + next reset timestamp."),
    ]
    for dec_t, cls_name, desc in v6:
        api = f"export interface {dec_t} {{ readonly allowed: boolean; readonly remaining: number; readonly resetAtMs: number; }}\nexport class {cls_name} {{ constructor(limit: number, windowMs: number, now?: () => number); check(key: string): {dec_t}; }}"
        code = f"""
export interface {dec_t} {{
  readonly allowed: boolean;
  readonly remaining: number;
  readonly resetAtMs: number;
}}

export class {cls_name} {{
  private readonly limit: number;
  private readonly windowMs: number;
  private readonly now: () => number;
  private readonly buckets = new Map<string, {{ epoch: number; count: number }}>();

  constructor(limit: number, windowMs: number, now?: () => number) {{
    this.limit = Math.max(1, Math.floor(limit));
    this.windowMs = Math.max(1, windowMs);
    this.now = now ?? (() => Date.now());
  }}

  check(key: string): {dec_t} {{
    const cur = this.now();
    const epoch = Math.floor(cur / this.windowMs);
    const resetAtMs = (epoch + 1) * this.windowMs;
    const prev = this.buckets.get(key);
    const count = prev && prev.epoch === epoch ? prev.count : 0;
    if (count >= this.limit) {{
      return {{ allowed: false, remaining: 0, resetAtMs }};
    }}
    const next = count + 1;
    this.buckets.set(key, {{ epoch, count: next }});
    return {{ allowed: true, remaining: this.limit - next, resetAtMs }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
let t = 105;
const g = new {cls_name}(2, 100, () => t);
assertEq(g.check("k"), {{ allowed: true, remaining: 1, resetAtMs: 200 }});
assertEq(g.check("k"), {{ allowed: true, remaining: 0, resetAtMs: 200 }});
assertEq(g.check("k"), {{ allowed: false, remaining: 0, resetAtMs: 200 }});
t = 200;
assertEq(g.check("k"), {{ allowed: true, remaining: 1, resetAtMs: 300 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    return out


def _build_inflight_dedup() -> list[TsSpec]:
    fam = "async_inflight_dedup"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Singleflight keyed deduplicator (4 variants)
    v1 = [
        ("DedupStats", "SingleFlightGroup", "Coalesce concurrent calls for the same key into one inflight promise; remove key after settle so subsequent calls re-run."),
        ("CoalesceMetrics", "InflightDeduplicator", "Share inflight async work per key, counting total calls vs underlying loader invocations."),
        ("FlightSummary", "RequestCoalescer", "Deduplicate concurrent async loads by string key and clear entry in `finally` on both resolve and reject."),
        ("JoinCallStats", "AsyncKeyCoalescer", "Ensure only one loader runs per key while inflight, and propagate errors to all waiting callers."),
    ]
    for st_t, cls_name, desc in v1:
        api = f"export interface {st_t} {{ readonly calls: number; readonly executions: number; readonly inflight: number; }}\nexport class {cls_name}<T> {{ run(key: string, loader: () => Promise<T>): Promise<T>; stats(): {st_t}; }}"
        code = f"""
export interface {st_t} {{
  readonly calls: number;
  readonly executions: number;
  readonly inflight: number;
}}

export class {cls_name}<T> {{
  private readonly active = new Map<string, Promise<T>>();
  private calls = 0;
  private executions = 0;

  run(key: string, loader: () => Promise<T>): Promise<T> {{
    this.calls++;
    const existing = this.active.get(key);
    if (existing) return existing;
    this.executions++;
    const promise = Promise.resolve()
      .then(() => loader())
      .finally(() => {{
        if (this.active.get(key) === promise) {{
          this.active.delete(key);
        }}
      }});
    this.active.set(key, promise);
    return promise;
  }}

  stats(): {st_t} {{
    return {{ calls: this.calls, executions: this.executions, inflight: this.active.size }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const g = new {cls_name}<string>();
  let runs = 0;
  const load = async () => {{ runs++; await new Promise((r) => setTimeout(r, 8)); return `v${{runs}}`; }};
  const [a, b, c] = await Promise.all([g.run("k", load), g.run("k", load), g.run("k", load)]);
  assertEq([a, b, c], ["v1", "v1", "v1"]);
  assertEq(g.stats(), {{ calls: 3, executions: 1, inflight: 0 }});
  const d = await g.run("k", load);
  assertEq(d, "v2");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 2: TTL-cached singleflight loader (4 variants)
    v2 = [
        ("TtlCacheOpts", "TtlSingleFlightCache", "Combine inflight deduplication with TTL caching; never cache rejections."),
        ("TimedLoaderCfg", "AsyncTtlMemoizer", "Return cached value if within `ttlMs`, else coalesce concurrent loads; injectable `now()`."),
        ("FreshCacheSpec", "CoalescingTtlStore", "Cache resolved values for `ttlMs`, deduplicate concurrent misses, and allow `invalidate(key)`."),
        ("MemoTtlConfig", "DedupTtlLoader", "Async key-value loader with TTL expiration, inflight dedup, and rejection non-caching."),
    ]
    for cfg_t, cls_name, desc in v2:
        api = f"export interface {cfg_t} {{ readonly ttlMs: number; readonly now?: () => number; }}\nexport class {cls_name}<T> {{ constructor(cfg: {cfg_t}); getOrLoad(key: string, loader: () => Promise<T>): Promise<T>; invalidate(key: string): void; }}"
        code = f"""
export interface {cfg_t} {{
  readonly ttlMs: number;
  readonly now?: () => number;
}}

export class {cls_name}<T> {{
  private readonly ttlMs: number;
  private readonly now: () => number;
  private readonly cache = new Map<string, {{ value: T; expiresAt: number }}>();
  private readonly inflight = new Map<string, Promise<T>>();

  constructor(cfg: {cfg_t}) {{
    this.ttlMs = Math.max(0, cfg.ttlMs);
    this.now = cfg.now ?? (() => Date.now());
  }}

  invalidate(key: string): void {{
    this.cache.delete(key);
  }}

  getOrLoad(key: string, loader: () => Promise<T>): Promise<T> {{
    const cur = this.now();
    const hit = this.cache.get(key);
    if (hit && hit.expiresAt > cur) {{
      return Promise.resolve(hit.value);
    }}
    const pending = this.inflight.get(key);
    if (pending) return pending;

    const p = Promise.resolve()
      .then(() => loader())
      .then((value) => {{
        this.cache.set(key, {{ value, expiresAt: this.now() + this.ttlMs }});
        return value;
      }})
      .finally(() => {{
        if (this.inflight.get(key) === p) this.inflight.delete(key);
      }});
    this.inflight.set(key, p);
    return p;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  let t = 100, loads = 0;
  const c = new {cls_name}<number>({{ ttlMs: 50, now: () => t }});
  const fn = async () => {{ loads++; await new Promise((r) => setTimeout(r, 4)); return loads * 10; }};
  assertEq(await Promise.all([c.getOrLoad("a", fn), c.getOrLoad("a", fn)]), [10, 10]);
  assertEq(await c.getOrLoad("a", fn), 10);
  assertEq(loads, 1);
  t = 160;
  assertEq(await c.getOrLoad("a", fn), 20);
  c.invalidate("a");
  assertEq(await c.getOrLoad("a", fn), 30);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 3: Batched key coalescer (DataLoader pattern) (4 variants)
    v3 = [
        ("BatchLoadStats", "MicrotaskBatchLoader", "Coalesce keys requested in the same microtask tick into a single `batchFn(keys)` call, deduplicating duplicate keys."),
        ("TickCoalesceInfo", "KeyBatcher", "Batch concurrent `load(key)` calls per microtask into one deduped `batchFn` invocation returning Map<K, V>."),
        ("LoaderMetrics", "AsyncDataBatcher", "Group same-tick `load(k)` requests into a single batch fetch and reject missing keys cleanly."),
        ("BatchDispatchLog", "CoalescedBatchFetcher", "Deduplicate keys across same-tick `load()` calls and resolve each caller from the batch result Map."),
    ]
    for st_t, cls_name, desc in v3:
        api = f"export interface {st_t} {{ readonly batches: number; readonly uniqueKeysLoaded: number; }}\nexport class {cls_name}<K, V> {{ constructor(batchFn: (keys: readonly K[]) => Promise<Map<K, V>>); load(key: K): Promise<V>; stats(): {st_t}; }}"
        code = f"""
export interface {st_t} {{
  readonly batches: number;
  readonly uniqueKeysLoaded: number;
}}

export class {cls_name}<K, V> {{
  private readonly batchFn: (keys: readonly K[]) => Promise<Map<K, V>>;
  private pending = new Map<K, Array<{{ resolve: (v: V) => void; reject: (e: unknown) => void }}>>();
  private scheduled = false;
  private batches = 0;
  private uniqueKeysLoaded = 0;

  constructor(batchFn: (keys: readonly K[]) => Promise<Map<K, V>>) {{
    this.batchFn = batchFn;
  }}

  load(key: K): Promise<V> {{
    return new Promise<V>((resolve, reject) => {{
      const list = this.pending.get(key) ?? [];
      list.push({{ resolve, reject }});
      this.pending.set(key, list);
      if (!this.scheduled) {{
        this.scheduled = true;
        queueMicrotask(() => {{
          void this.flush();
        }});
      }}
    }});
  }}

  private async flush(): Promise<void> {{
    const current = this.pending;
    this.pending = new Map();
    this.scheduled = false;
    const keys = [...current.keys()];
    if (keys.length === 0) return;
    this.batches++;
    this.uniqueKeysLoaded += keys.length;
    try {{
      const results = await this.batchFn(keys);
      for (const [k, waiters] of current.entries()) {{
        if (results.has(k)) {{
          const val = results.get(k) as V;
          for (const w of waiters) w.resolve(val);
        }} else {{
          const err = new Error(`Missing batch key: ${{String(k)}}`);
          for (const w of waiters) w.reject(err);
        }}
      }}
    }} catch (err: unknown) {{
      for (const waiters of current.values()) {{
        for (const w of waiters) w.reject(err);
      }}
    }}
  }}

  stats(): {st_t} {{
    return {{ batches: this.batches, uniqueKeysLoaded: this.uniqueKeysLoaded }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const loader = new {cls_name}<string, number>(async (keys) => {{
    const m = new Map<string, number>();
    for (const k of keys) if (k !== "missing") m.set(k, k.length);
    return m;
  }});
  const [a, b, c] = await Promise.all([loader.load("hi"), loader.load("hi"), loader.load("world")]);
  assertEq([a, b, c], [2, 2, 5]);
  assertEq(loader.stats(), {{ batches: 1, uniqueKeysLoaded: 2 }});
  await assertRejects(() => loader.load("missing"), "Missing");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 4: Stale-while-revalidate async cache (4 variants)
    v4 = [
        ("SwrPolicy", "StaleWhileRevalidate", "Serve fresh values immediately; if stale (between `freshMs` and `staleMs`), return stale value immediately while triggering one background refresh."),
        ("SwrCacheCfg", "SwrAsyncStore", "Implement stale-while-revalidate semantics with injectable `now()` clock and deduplicated background refresh."),
        ("RevalidateSpec", "AsyncSwrCache", "Return stale data instantly during the stale window while coalescing background revalidation; block on cold or expired misses."),
        ("SoftExpiryOpts", "SwrValueLoader", "Support fresh, stale-revalidating, and expired states cleanly with `waitForRevalidations()`."),
    ]
    for cfg_t, cls_name, desc in v4:
        api = f"export interface {cfg_t} {{ readonly freshMs: number; readonly staleMs: number; readonly now?: () => number; }}\nexport class {cls_name}<T> {{ constructor(cfg: {cfg_t}); get(key: string, fetcher: () => Promise<T>): Promise<T>; flushBackground(): Promise<void>; }}"
        code = f"""
export interface {cfg_t} {{
  readonly freshMs: number;
  readonly staleMs: number;
  readonly now?: () => number;
}}

export class {cls_name}<T> {{
  private readonly freshMs: number;
  private readonly staleMs: number;
  private readonly now: () => number;
  private readonly entries = new Map<string, {{ value: T; storedAt: number }}>();
  private readonly inflight = new Map<string, Promise<T>>();

  constructor(cfg: {cfg_t}) {{
    this.freshMs = Math.max(0, cfg.freshMs);
    this.staleMs = Math.max(this.freshMs, cfg.staleMs);
    this.now = cfg.now ?? (() => Date.now());
  }}

  private startLoad(key: string, fetcher: () => Promise<T>): Promise<T> {{
    const existing = this.inflight.get(key);
    if (existing) return existing;
    const p = Promise.resolve()
      .then(() => fetcher())
      .then((value) => {{
        this.entries.set(key, {{ value, storedAt: this.now() }});
        return value;
      }})
      .finally(() => {{
        if (this.inflight.get(key) === p) this.inflight.delete(key);
      }});
    this.inflight.set(key, p);
    return p;
  }}

  get(key: string, fetcher: () => Promise<T>): Promise<T> {{
    const cur = this.now();
    const hit = this.entries.get(key);
    if (hit) {{
      const age = cur - hit.storedAt;
      if (age < this.freshMs) return Promise.resolve(hit.value);
      if (age < this.staleMs) {{
        void this.startLoad(key, fetcher).catch(() => {{}});
        return Promise.resolve(hit.value);
      }}
    }}
    return this.startLoad(key, fetcher);
  }}

  async flushBackground(): Promise<void> {{
    await Promise.allSettled([...this.inflight.values()]);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  let t = 0, n = 0;
  const cache = new {cls_name}<string>({{ freshMs: 10, staleMs: 50, now: () => t }});
  const fetchVal = async () => {{ n++; return `v${{n}}`; }};
  assertEq(await cache.get("k", fetchVal), "v1");
  t = 5;
  assertEq(await cache.get("k", fetchVal), "v1");
  assertEq(n, 1);
  t = 25;
  assertEq(await cache.get("k", fetchVal), "v1");
  await cache.flushBackground();
  assertEq(n, 2);
  t = 26;
  assertEq(await cache.get("k", fetchVal), "v2");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 5: Capacity-bounded async LRU memoizer with inflight dedup (4 variants)
    v5 = [
        ("MemoStats", "BoundedAsyncMemo", "Memoize async results by key up to `maxEntries` (LRU eviction) while coalescing concurrent misses."),
        ("AsyncCacheInfo", "LruInflightCache", "Combine LRU capacity cap with singleflight deduplication; do not retain failed loads."),
        ("MemoPoolMetrics", "CappedAsyncCache", "Maintain most-recently-used ordering on hits and deduplicate concurrent loads for the same key."),
        ("BoundedMemoStat", "AsyncLruLoader", "LRU-evicting async cache with inflight deduplication and size tracking."),
    ]
    for st_t, cls_name, desc in v5:
        api = f"export interface {st_t} {{ readonly size: number; readonly loads: number; }}\nexport class {cls_name}<T> {{ constructor(maxEntries: number); load(key: string, fn: () => Promise<T>): Promise<T>; stats(): {st_t}; }}"
        code = f"""
export interface {st_t} {{
  readonly size: number;
  readonly loads: number;
}}

export class {cls_name}<T> {{
  private readonly maxEntries: number;
  private readonly cache = new Map<string, T>();
  private readonly inflight = new Map<string, Promise<T>>();
  private loads = 0;

  constructor(maxEntries: number) {{
    if (!Number.isInteger(maxEntries) || maxEntries < 1) {{
      throw new RangeError("maxEntries must be >= 1");
    }}
    this.maxEntries = maxEntries;
  }}

  load(key: string, fn: () => Promise<T>): Promise<T> {{
    if (this.cache.has(key)) {{
      const val = this.cache.get(key) as T;
      this.cache.delete(key);
      this.cache.set(key, val);
      return Promise.resolve(val);
    }}
    const pending = this.inflight.get(key);
    if (pending) return pending;
    this.loads++;
    const p = Promise.resolve()
      .then(() => fn())
      .then((val) => {{
        this.cache.delete(key);
        this.cache.set(key, val);
        while (this.cache.size > this.maxEntries) {{
          const oldest = this.cache.keys().next().value;
          if (oldest === undefined) break;
          this.cache.delete(oldest);
        }}
        return val;
      }})
      .finally(() => {{
        if (this.inflight.get(key) === p) this.inflight.delete(key);
      }});
    this.inflight.set(key, p);
    return p;
  }}

  stats(): {st_t} {{
    return {{ size: this.cache.size, loads: this.loads }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const c = new {cls_name}<number>(2);
  let n = 0;
  const f = (k: string) => c.load(k, async () => ++n);
  assertEq(await Promise.all([f("a"), f("a")]), [1, 1]);
  assertEq(await f("b"), 2);
  assertEq(await f("a"), 1); // touch "a"
  assertEq(await f("c"), 3); // evicts "b"
  assertEq(c.stats(), {{ size: 2, loads: 3 }});
  assertEq(await f("b"), 4);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 6: Latest-wins async request guard (stale response suppression) (4 variants)
    v6 = [
        ("LatestResult", "LatestWinsRunner", "When overlapping requests run, mark earlier superseded responses as `{ stale: true }` and only the latest as `{ stale: false, value }`."),
        ("EpochCallResult", "SupersedingAsyncRunner", "Assign monotonically increasing generation IDs so out-of-order stale resolutions are tagged `{ current: false }`."),
        ("GenerationOutcome", "LatestGenerationGate", "Guard async searches/fetches so stale completions cannot overwrite newer requests."),
        ("MonotonicReply", "StaleAwareDispatcher", "Track request sequence numbers and tag superseded responses distinctly from current ones."),
    ]
    for res_t, cls_name, desc in v6:
        api = f"export type {res_t}<T> = {{ readonly stale: false; readonly value: T }} | {{ readonly stale: true }};\nexport class {cls_name}<T> {{ run(op: () => Promise<T>): Promise<{res_t}<T>>; }}"
        code = f"""
export type {res_t}<T> =
  | {{ readonly stale: false; readonly value: T }}
  | {{ readonly stale: true }};

export class {cls_name}<T> {{
  private gen = 0;

  async run(op: () => Promise<T>): Promise<{res_t}<T>> {{
    const myGen = ++this.gen;
    const value = await op();
    if (myGen !== this.gen) {{
      return {{ stale: true }};
    }}
    return {{ stale: false, value }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const g = new {cls_name}<string>();
  const p1 = g.run(() => new Promise<string>((r) => setTimeout(() => r("old"), 20)));
  const p2 = g.run(() => new Promise<string>((r) => setTimeout(() => r("new"), 3)));
  const [r1, r2] = await Promise.all([p1, p2]);
  assertEq(r1, {{ stale: true }});
  assertEq(r2, {{ stale: false, value: "new" }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    return out


def _build_circuit_barrier() -> list[TsSpec]:
    fam = "async_circuit_barrier"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: 3-state async CircuitBreaker (closed / open / half_open) (4 variants)
    v1 = [
        ("BreakerOpts", "AsyncCircuitBreaker", "3-state circuit breaker (closed -> open after `failureThreshold`, open -> half_open after `cooldownMs`, half_open -> closed on success or open on failure)."),
        ("CircuitPolicy", "ServiceCircuitBreaker", "Protect async calls with failure threshold and cooldown window using injectable `now()` clock."),
        ("FuseConfig", "ThreeStateBreaker", "Track consecutive failures, fast-fail while open, probe once in half_open, and reset on success."),
        ("FaultBreakerSpec", "ResilientCircuit", "Implement closed/open/half_open async circuit breaker with state inspection."),
    ]
    for cfg_t, cls_name, desc in v1:
        api = f"export type BreakerState = 'closed' | 'open' | 'half_open';\nexport interface {cfg_t} {{ readonly failureThreshold: number; readonly cooldownMs: number; readonly now?: () => number; }}\nexport class {cls_name} {{ constructor(cfg: {cfg_t}); state(): BreakerState; exec<T>(op: () => Promise<T>): Promise<T>; }}"
        code = f"""
export type BreakerState = "closed" | "open" | "half_open";

export interface {cfg_t} {{
  readonly failureThreshold: number;
  readonly cooldownMs: number;
  readonly now?: () => number;
}}

export class {cls_name} {{
  private readonly threshold: number;
  private readonly cooldownMs: number;
  private readonly now: () => number;
  private curState: BreakerState = "closed";
  private failures = 0;
  private openedAt = 0;

  constructor(cfg: {cfg_t}) {{
    this.threshold = Math.max(1, Math.floor(cfg.failureThreshold));
    this.cooldownMs = Math.max(1, cfg.cooldownMs);
    this.now = cfg.now ?? (() => Date.now());
  }}

  state(): BreakerState {{
    if (this.curState === "open" && this.now() - this.openedAt >= this.cooldownMs) {{
      return "half_open";
    }}
    return this.curState;
  }}

  async exec<T>(op: () => Promise<T>): Promise<T> {{
    const st = this.state();
    if (st === "open") {{
      throw new Error("Circuit is open");
    }}
    this.curState = st;
    try {{
      const val = await op();
      this.failures = 0;
      this.curState = "closed";
      return val;
    }} catch (err: unknown) {{
      this.failures++;
      if (this.curState === "half_open" || this.failures >= this.threshold) {{
        this.curState = "open";
        this.openedAt = this.now();
      }}
      throw err;
    }}
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  let t = 0;
  const cb = new {cls_name}({{ failureThreshold: 2, cooldownMs: 50, now: () => t }});
  assertEq(cb.state(), "closed");
  await assertRejects(() => cb.exec(async () => {{ throw new Error("f1"); }}));
  assertEq(cb.state(), "closed");
  await assertRejects(() => cb.exec(async () => {{ throw new Error("f2"); }}));
  assertEq(cb.state(), "open");
  await assertRejects(() => cb.exec(async () => "nope"), "open");
  t = 60;
  assertEq(cb.state(), "half_open");
  assertEq(await cb.exec(async () => "recovered"), "recovered");
  assertEq(cb.state(), "closed");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 2: Keyed sequential async mutex / mailbox (4 variants)
    v2 = [
        ("KeyLockStats", "KeyedAsyncMutex", "Serialize async operations sharing the same key while allowing different keys to run concurrently."),
        ("LaneQueueStats", "KeyedSerialQueue", "Ensure strict per-key FIFO mutual exclusion and independent concurrency across distinct keys."),
        ("PartitionLockInfo", "PartitionedMutex", "Run critical sections serially per key and clean up idle key chains after completion."),
        ("MailboxStats", "KeyedActorQueue", "Guarantee per-key sequential execution without blocking unrelated keys or leaking Map entries."),
    ]
    for st_t, cls_name, desc in v2:
        api = f"export interface {st_t} {{ readonly activeKeys: number; }}\nexport class {cls_name} {{ run<T>(key: string, fn: () => Promise<T>): Promise<T>; stats(): {st_t}; }}"
        code = f"""
export interface {st_t} {{
  readonly activeKeys: number;
}}

export class {cls_name} {{
  private readonly tails = new Map<string, Promise<void>>();

  async run<T>(key: string, fn: () => Promise<T>): Promise<T> {{
    const prev = this.tails.get(key) ?? Promise.resolve();
    let release!: () => void;
    const gate = new Promise<void>((r) => {{ release = r; }});
    const tail = prev.then(() => gate);
    this.tails.set(key, tail);
    await prev;
    try {{
      return await fn();
    }} finally {{
      release();
      if (this.tails.get(key) === tail) {{
        this.tails.delete(key);
      }}
    }}
  }}

  stats(): {st_t} {{
    return {{ activeKeys: this.tails.size }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const m = new {cls_name}();
  const log: string[] = [];
  await Promise.all([
    m.run("a", async () => {{ log.push("a1-s"); await new Promise((r) => setTimeout(r, 10)); log.push("a1-e"); }}),
    m.run("a", async () => {{ log.push("a2-s"); log.push("a2-e"); }}),
    m.run("b", async () => {{ log.push("b1"); }}),
  ]);
  assert(log.indexOf("a1-e") < log.indexOf("a2-s"), "key 'a' overlapped");
  assertEq(m.stats(), {{ activeKeys: 0 }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 3: Async CountdownLatch / Cyclic Barrier (4 variants)
    v3 = [
        ("LatchStatus", "AsyncCountdownLatch", "Resolve all `wait()` callers once `countDown()` has been called `count` times; ignore extra `countDown()` calls."),
        ("BarrierState", "CountdownGate", "Wait until N tasks call `countDown()`, resolving immediately if count starts at 0."),
        ("SyncLatchInfo", "AsyncLatch", "Coordinate async tasks with `countDown()`, `wait()`, and `remaining` getter."),
        ("GateCounter", "CompletionLatch", "Async countdown latch supporting multiple concurrent waiters and safe zero-flooring."),
    ]
    for st_t, cls_name, desc in v3:
        api = f"export interface {st_t} {{ readonly remaining: number; readonly done: boolean; }}\nexport class {cls_name} {{ constructor(count: number); countDown(): void; wait(): Promise<void>; status(): {st_t}; }}"
        code = f"""
export interface {st_t} {{
  readonly remaining: number;
  readonly done: boolean;
}}

export class {cls_name} {{
  private rem: number;
  private resolveFn: (() => void) | undefined;
  private readonly promise: Promise<void>;

  constructor(count: number) {{
    this.rem = Math.max(0, Math.floor(count));
    if (this.rem === 0) {{
      this.promise = Promise.resolve();
    }} else {{
      this.promise = new Promise<void>((r) => {{
        this.resolveFn = r;
      }});
    }}
  }}

  countDown(): void {{
    if (this.rem <= 0) return;
    this.rem--;
    if (this.rem === 0 && this.resolveFn) {{
      this.resolveFn();
      this.resolveFn = undefined;
    }}
  }}

  wait(): Promise<void> {{
    return this.promise;
  }}

  status(): {st_t} {{
    return {{ remaining: this.rem, done: this.rem === 0 }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const l = new {cls_name}(2);
  let woke = 0;
  const w1 = l.wait().then(() => {{ woke++; }});
  const w2 = l.wait().then(() => {{ woke++; }});
  l.countDown();
  assertEq(l.status(), {{ remaining: 1, done: false }});
  l.countDown();
  l.countDown();
  await Promise.all([w1, w2]);
  assertEq(woke, 2);
  assertEq(l.status(), {{ remaining: 0, done: true }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 4: Async Read-Write Lock (multiple readers OR single exclusive writer) (4 variants)
    v4 = [
        ("RwLockSnapshot", "AsyncRwLock", "Allow concurrent readers, but writers get exclusive access; prevent writer starvation by queuing new readers behind a waiting writer."),
        ("SharedExclStats", "ReadWriteAsyncLock", "Provide `read(fn)` and `write(fn)` with writer-priority fairness."),
        ("LockUsageInfo", "FairAsyncRwLock", "Coordinate shared reads and exclusive writes cleanly with guaranteed unlock in `finally`."),
        ("AccessLockState", "AsyncReaderWriterLock", "Multiple readers may overlap; a writer waits for active readers and blocks subsequent readers until done."),
    ]
    for st_t, cls_name, desc in v4:
        api = f"export interface {st_t} {{ readonly readers: number; readonly writing: boolean; }}\nexport class {cls_name} {{ read<T>(fn: () => Promise<T>): Promise<T>; write<T>(fn: () => Promise<T>): Promise<T>; snapshot(): {st_t}; }}"
        code = f"""
export interface {st_t} {{
  readonly readers: number;
  readonly writing: boolean;
}}

export class {cls_name} {{
  private activeReaders = 0;
  private writerActive = false;
  private readonly readerQueue: Array<() => void> = [];
  private readonly writerQueue: Array<() => void> = [];

  private dispatch(): void {{
    if (this.writerActive) return;
    if (this.writerQueue.length > 0) {{
      if (this.activeReaders === 0) {{
        const nextW = this.writerQueue.shift();
        if (nextW) {{
          this.writerActive = true;
          nextW();
        }}
      }}
      return;
    }}
    while (this.readerQueue.length > 0) {{
      const nextR = this.readerQueue.shift();
      if (nextR) {{
        this.activeReaders++;
        nextR();
      }}
    }}
  }}

  async read<T>(fn: () => Promise<T>): Promise<T> {{
    if (this.writerActive || this.writerQueue.length > 0) {{
      await new Promise<void>((r) => this.readerQueue.push(r));
    }} else {{
      this.activeReaders++;
    }}
    try {{
      return await fn();
    }} finally {{
      this.activeReaders--;
      this.dispatch();
    }}
  }}

  async write<T>(fn: () => Promise<T>): Promise<T> {{
    if (this.writerActive || this.activeReaders > 0) {{
      await new Promise<void>((r) => this.writerQueue.push(r));
    }} else {{
      this.writerActive = true;
    }}
    try {{
      return await fn();
    }} finally {{
      this.writerActive = false;
      this.dispatch();
    }}
  }}

  snapshot(): {st_t} {{
    return {{ readers: this.activeReaders, writing: this.writerActive }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const rw = new {cls_name}();
  let maxR = 0;
  const events: string[] = [];
  await Promise.all([
    rw.read(async () => {{ maxR = Math.max(maxR, rw.snapshot().readers); await new Promise((r) => setTimeout(r, 8)); events.push("r1"); }}),
    rw.read(async () => {{ maxR = Math.max(maxR, rw.snapshot().readers); await new Promise((r) => setTimeout(r, 8)); events.push("r2"); }}),
    rw.write(async () => {{ assertEq(rw.snapshot().readers, 0); events.push("w"); }}),
  ]);
  assertEq(maxR, 2);
  assertEq(events[2], "w");
  assertEq(rw.snapshot(), {{ readers: 0, writing: false }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 5: Bulkhead isolator (max concurrent + max queued overflow rejection) (4 variants)
    v5 = [
        ("BulkheadCfg", "AsyncBulkhead", "Allow up to `maxConcurrent` running and `maxQueue` waiting; reject excess calls immediately with 'Bulkhead full'."),
        ("IsolationPolicy", "BulkheadGuard", "Enforce strict active + queue bounds for async tasks and expose live `active` / `queued` counts."),
        ("CapacityShield", "BoundedBulkhead", "Protect downstream resources by capping active executions and queue depth."),
        ("SlotIsolatorCfg", "TaskBulkhead", "Reject new async tasks when both active slots and waiting queue are full."),
    ]
    for cfg_t, cls_name, desc in v5:
        api = f"export interface {cfg_t} {{ readonly maxConcurrent: number; readonly maxQueue: number; }}\nexport class {cls_name} {{ constructor(cfg: {cfg_t}); execute<T>(fn: () => Promise<T>): Promise<T>; readonly active: number; readonly queued: number; }}"
        code = f"""
export interface {cfg_t} {{
  readonly maxConcurrent: number;
  readonly maxQueue: number;
}}

export class {cls_name} {{
  private readonly maxConcurrent: number;
  private readonly maxQueue: number;
  private running = 0;
  private readonly waiting: Array<() => void> = [];

  constructor(cfg: {cfg_t}) {{
    this.maxConcurrent = Math.max(1, Math.floor(cfg.maxConcurrent));
    this.maxQueue = Math.max(0, Math.floor(cfg.maxQueue));
  }}

  get active(): number {{
    return this.running;
  }}

  get queued(): number {{
    return this.waiting.length;
  }}

  async execute<T>(fn: () => Promise<T>): Promise<T> {{
    if (this.running >= this.maxConcurrent) {{
      if (this.waiting.length >= this.maxQueue) {{
        throw new Error("Bulkhead full");
      }}
      await new Promise<void>((r) => this.waiting.push(r));
    }} else {{
      this.running++;
    }}
    try {{
      return await fn();
    }} finally {{
      const next = this.waiting.shift();
      if (next) {{
        next();
      }} else {{
        this.running--;
      }}
    }}
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const bh = new {cls_name}({{ maxConcurrent: 1, maxQueue: 1 }});
  const p1 = bh.execute(async () => {{ await new Promise((r) => setTimeout(r, 12)); return 1; }});
  const p2 = bh.execute(async () => 2);
  await assertRejects(() => bh.execute(async () => 3), "Bulkhead full");
  assertEq(await Promise.all([p1, p2]), [1, 2]);
  assertEq([bh.active, bh.queued], [0, 0]);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    # Archetype 6: Debounced async batch flusher (4 variants)
    v6 = [
        ("FlushBatchInfo", "DebouncedBatchFlusher", "Buffer pushed items and flush either when `maxBatch` is reached or after `delayMs` idle time."),
        ("WriteCoalesceCfg", "AsyncBatchBuffer", "Accumulate items and call `onFlush(batch)` on size threshold, idle debounce timer, or explicit `flush()`."),
        ("BufferedSinkOpts", "TimedBatchFlusher", "Coalesce writes into bounded batches with timer-based and size-based flushing."),
        ("CoalesceFlushCfg", "BatchFlushQueue", "Buffer incoming items, flushing automatically on `maxBatch` or `delayMs`, plus manual `flush()`."),
    ]
    for cfg_t, cls_name, desc in v6:
        api = f"export interface {cfg_t}<T> {{ readonly maxBatch: number; readonly delayMs: number; readonly onFlush: (batch: T[]) => Promise<void>; }}\nexport class {cls_name}<T> {{ constructor(cfg: {cfg_t}<T>); push(item: T): void; flush(): Promise<void>; }}"
        code = f"""
export interface {cfg_t}<T> {{
  readonly maxBatch: number;
  readonly delayMs: number;
  readonly onFlush: (batch: T[]) => Promise<void>;
}}

export class {cls_name}<T> {{
  private readonly maxBatch: number;
  private readonly delayMs: number;
  private readonly onFlush: (batch: T[]) => Promise<void>;
  private buf: T[] = [];
  private timer: ReturnType<typeof setTimeout> | undefined;
  private inflight: Promise<void> = Promise.resolve();

  constructor(cfg: {cfg_t}<T>) {{
    this.maxBatch = Math.max(1, Math.floor(cfg.maxBatch));
    this.delayMs = Math.max(1, cfg.delayMs);
    this.onFlush = cfg.onFlush;
  }}

  push(item: T): void {{
    this.buf.push(item);
    if (this.buf.length >= this.maxBatch) {{
      void this.flush();
      return;
    }}
    if (this.timer === undefined) {{
      this.timer = setTimeout(() => {{
        this.timer = undefined;
        void this.flush();
      }}, this.delayMs);
    }}
  }}

  flush(): Promise<void> {{
    if (this.timer !== undefined) {{
      clearTimeout(this.timer);
      this.timer = undefined;
    }}
    if (this.buf.length === 0) return this.inflight;
    const batch = this.buf;
    this.buf = [];
    this.inflight = this.inflight.then(() => this.onFlush(batch));
    return this.inflight;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const flushed: number[][] = [];
  const q = new {cls_name}<number>({{ maxBatch: 2, delayMs: 8, onFlush: async (b) => {{ flushed.push(b); }} }});
  q.push(1);
  q.push(2);
  q.push(3);
  await new Promise((r) => setTimeout(r, 20));
  await q.flush();
  assertEq(flushed, [[1, 2], [3]]);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{cls_name}`. {desc}", api, code, test, idx))
        idx += 1

    return out


# ---------------------------------------------------------------------------
# Held-out VAL Async Families (2 families x 18 tasks = 36 val tasks)
# ---------------------------------------------------------------------------

def _build_val_dag_scheduler() -> list[TsSpec]:
    fam = "val_async_dag_scheduler"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out val tasks
    # Archetype 1: Topological wave DAG executor
    for cls_t, fn_name in [("DagTaskNode", "runDagWorkflow"), ("GraphJobSpec", "executeAsyncDag"), ("WorkflowStep", "scheduleTaskDag")]:
        api = f"export interface {cls_t}<T> {{ readonly id: string; readonly deps: readonly string[]; readonly run: (depResults: Readonly<Record<string, T>>) => Promise<T>; }}\nexport function {fn_name}<T>(nodes: readonly {cls_t}<T>[]): Promise<Record<string, T>>;"
        code = f"""
export interface {cls_t}<T> {{
  readonly id: string;
  readonly deps: readonly string[];
  readonly run: (depResults: Readonly<Record<string, T>>) => Promise<T>;
}}

export async function {fn_name}<T>(
  nodes: readonly {cls_t}<T>[],
): Promise<Record<string, T>> {{
  const byId = new Map<string, {cls_t}<T>>();
  for (const n of nodes) {{
    if (byId.has(n.id)) throw new Error(`Duplicate node: ${{n.id}}`);
    byId.set(n.id, n);
  }}
  for (const n of nodes) {{
    for (const d of n.deps) {{
      if (!byId.has(d)) throw new Error(`Missing dependency: ${{d}}`);
    }}
  }}
  const results: Record<string, T> = {{}};
  const done = new Set<string>();
  while (done.size < nodes.length) {{
    const ready = nodes.filter((n) => !done.has(n.id) && n.deps.every((d) => done.has(d)));
    if (ready.length === 0) throw new Error("Cycle detected in DAG");
    await Promise.all(
      ready.map(async (node) => {{
        const depMap: Record<string, T> = {{}};
        for (const d of node.deps) depMap[d] = results[d] as T;
        results[node.id] = await node.run(depMap);
        done.add(node.id);
      }}),
    );
  }}
  return results;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const out = await {fn_name}([
    {{ id: "c", deps: ["a", "b"], run: async (d) => (d["a"] ?? 0) + (d["b"] ?? 0) }},
    {{ id: "a", deps: [], run: async () => 10 }},
    {{ id: "b", deps: ["a"], run: async (d) => (d["a"] ?? 0) * 2 }},
  ]);
  assertEq(out, {{ a: 10, b: 20, c: 30 }});
  await assertRejects(() => {fn_name}([
    {{ id: "x", deps: ["y"], run: async () => 1 }},
    {{ id: "y", deps: ["x"], run: async () => 2 }},
  ]), "Cycle");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement `{fn_name}` to execute async DAG tasks respecting dependencies, running independent ready tasks in parallel, and throwing on missing deps or cycles.", api, code, test, idx))
        idx += 1

    # Archetype 2: Concurrency-capped DAG runner
    for cls_t, fn_name in [("CappedDagNode", "runBoundedDag"), ("LimitedGraphTask", "execCappedDag"), ("ParallelDagJob", "dispatchBoundedDag")]:
        api = f"export interface {cls_t}<T> {{ readonly id: string; readonly deps: readonly string[]; readonly run: () => Promise<T>; }}\nexport function {fn_name}<T>(nodes: readonly {cls_t}<T>[], concurrency: number): Promise<Map<string, T>>;"
        code = f"""
export interface {cls_t}<T> {{
  readonly id: string;
  readonly deps: readonly string[];
  readonly run: () => Promise<T>;
}}

export async function {fn_name}<T>(
  nodes: readonly {cls_t}<T>[],
  concurrency: number,
): Promise<Map<string, T>> {{
  const limit = Math.max(1, Math.floor(concurrency));
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const indeg = new Map<string, number>();
  const children = new Map<string, string[]>();
  for (const n of nodes) {{
    indeg.set(n.id, n.deps.length);
    for (const d of n.deps) {{
      if (!byId.has(d)) throw new Error(`Unknown dep ${{d}}`);
      const list = children.get(d) ?? [];
      list.push(n.id);
      children.set(d, list);
    }}
  }}
  const ready: string[] = [];
  for (const [id, deg] of indeg.entries()) if (deg === 0) ready.push(id);

  const results = new Map<string, T>();
  let running = 0;
  let completed = 0;

  return new Promise<Map<string, T>>((resolve, reject) => {{
    let failed = false;
    const pump = (): void => {{
      if (failed) return;
      if (completed === nodes.length) {{
        resolve(results);
        return;
      }}
      if (ready.length === 0 && running === 0) {{
        failed = true;
        reject(new Error("Cycle in DAG"));
        return;
      }}
      while (running < limit && ready.length > 0 && !failed) {{
        const id = ready.shift();
        if (id === undefined) break;
        const node = byId.get(id);
        if (!node) continue;
        running++;
        node.run().then(
          (val) => {{
            running--;
            completed++;
            results.set(id, val);
            for (const ch of children.get(id) ?? []) {{
              const next = (indeg.get(ch) ?? 1) - 1;
              indeg.set(ch, next);
              if (next === 0) ready.push(ch);
            }}
            pump();
          }},
          (err: unknown) => {{
            if (!failed) {{
              failed = true;
              reject(err);
            }}
          }},
        );
      }}
    }};
    pump();
  }});
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  let active = 0, peak = 0;
  const mk = (v: number) => async () => {{
    active++; peak = Math.max(peak, active);
    await new Promise((r) => setTimeout(r, 5));
    active--;
    return v;
  }};
  const res = await {fn_name}([
    {{ id: "a", deps: [], run: mk(1) }},
    {{ id: "b", deps: [], run: mk(2) }},
    {{ id: "c", deps: [], run: mk(3) }},
    {{ id: "d", deps: ["a", "b", "c"], run: mk(4) }},
  ], 2);
  assert(peak <= 2, `peak=${{peak}}`);
  assertEq(res.get("d"), 4);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement `{fn_name}` executing a DAG with a strict maximum concurrency cap and cycle detection.", api, code, test, idx))
        idx += 1

    # Archetype 3: Fail-skip-downstream DAG executor
    for res_t, fn_name in [("DagNodeStatus", "runResilientDag"), ("StepOutcomeMap", "execFaultTolerantDag"), ("PartialDagStatus", "settleDagSkipFailed")]:
        api = f"export type {res_t}<T> = {{ readonly state: 'ok'; readonly value: T }} | {{ readonly state: 'failed'; readonly error: string }} | {{ readonly state: 'skipped'; readonly blockedBy: string }};\nexport interface {res_t}Task<T> {{ readonly id: string; readonly deps: readonly string[]; readonly run: () => Promise<T>; }}\nexport function {fn_name}<T>(tasks: readonly {res_t}Task<T>[]): Promise<Record<string, {res_t}<T>>>;"
        code = f"""
export type {res_t}<T> =
  | {{ readonly state: "ok"; readonly value: T }}
  | {{ readonly state: "failed"; readonly error: string }}
  | {{ readonly state: "skipped"; readonly blockedBy: string }};

export interface {res_t}Task<T> {{
  readonly id: string;
  readonly deps: readonly string[];
  readonly run: () => Promise<T>;
}}

export async function {fn_name}<T>(
  tasks: readonly {res_t}Task<T>[],
): Promise<Record<string, {res_t}<T>>> {{
  const outcomes: Record<string, {res_t}<T>> = {{}};
  const remaining = new Map(tasks.map((t) => [t.id, t]));
  while (remaining.size > 0) {{
    const ready: {res_t}Task<T>[] = [];
    for (const task of remaining.values()) {{
      if (task.deps.every((d) => d in outcomes)) ready.push(task);
    }}
    if (ready.length === 0) throw new Error("Cycle or missing dep");
    await Promise.all(
      ready.map(async (task) => {{
        remaining.delete(task.id);
        const badDep = task.deps.find((d) => outcomes[d]?.state !== "ok");
        if (badDep !== undefined) {{
          outcomes[task.id] = {{ state: "skipped", blockedBy: badDep }};
          return;
        }}
        try {{
          const value = await task.run();
          outcomes[task.id] = {{ state: "ok", value }};
        }} catch (err: unknown) {{
          outcomes[task.id] = {{ state: "failed", error: err instanceof Error ? err.message : String(err) }};
        }}
      }}),
    );
  }}
  return outcomes;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const res = await {fn_name}([
    {{ id: "a", deps: [], run: async () => 1 }},
    {{ id: "b", deps: [], run: async () => {{ throw new Error("bad"); }} }},
    {{ id: "c", deps: ["a", "b"], run: async () => 3 }},
    {{ id: "d", deps: ["a"], run: async () => 4 }},
  ]);
  assertEq(res["a"], {{ state: "ok", value: 1 }});
  assertEq(res["b"], {{ state: "failed", error: "bad" }});
  assertEq(res["c"], {{ state: "skipped", blockedBy: "b" }});
  assertEq(res["d"], {{ state: "ok", value: 4 }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement `{fn_name}` which runs healthy branches while marking dependents of failed or skipped nodes as `skipped`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Wave-layer planner + async runner returning waves
    for w_t, fn_name in [("WaveExecutionLog", "runDagByWaves"), ("LayerRunReport", "executeLayeredDag"), ("StagePlanOutput", "runStagedDag")]:
        api = f"export interface {w_t}<T> {{ readonly waves: string[][]; readonly values: Record<string, T>; }}\nexport interface {w_t}Node<T> {{ readonly id: string; readonly deps: readonly string[]; readonly run: () => Promise<T>; }}\nexport function {fn_name}<T>(nodes: readonly {w_t}Node<T>[]): Promise<{w_t}<T>>;"
        code = f"""
export interface {w_t}<T> {{
  readonly waves: string[][];
  readonly values: Record<string, T>;
}}

export interface {w_t}Node<T> {{
  readonly id: string;
  readonly deps: readonly string[];
  readonly run: () => Promise<T>;
}}

export async function {fn_name}<T>(
  nodes: readonly {w_t}Node<T>[],
): Promise<{w_t}<T>> {{
  const done = new Set<string>();
  const waves: string[][] = [];
  const values: Record<string, T> = {{}};
  while (done.size < nodes.length) {{
    const layer = nodes
      .filter((n) => !done.has(n.id) && n.deps.every((d) => done.has(d)))
      .sort((a, b) => a.id.localeCompare(b.id));
    if (layer.length === 0) throw new Error("Unresolvable DAG");
    waves.push(layer.map((n) => n.id));
    await Promise.all(
      layer.map(async (n) => {{
        values[n.id] = await n.run();
        done.add(n.id);
      }}),
    );
  }}
  return {{ waves, values }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const r = await {fn_name}([
    {{ id: "b", deps: [], run: async () => 2 }},
    {{ id: "a", deps: [], run: async () => 1 }},
    {{ id: "c", deps: ["a", "b"], run: async () => 3 }},
  ]);
  assertEq(r.waves, [["a", "b"], ["c"]]);
  assertEq(r.values, {{ a: 1, b: 2, c: 3 }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `{fn_name}` returning deterministically sorted wave layers and computed values.", api, code, test, idx))
        idx += 1

    # Archetype 5: Async memoized dependency resolver (pull-based lazy DAG)
    for res_t, cls_name in [("LazyDagNode", "LazyAsyncDagResolver"), ("PullGraphDef", "MemoizedDagRunner"), ("OnDemandDepNode", "PullDagExecutor")]:
        api = f"export interface {res_t}<T> {{ readonly deps: readonly string[]; readonly compute: (deps: Readonly<Record<string, T>>) => Promise<T>; }}\nexport class {cls_name}<T> {{ constructor(defs: Readonly<Record<string, {res_t}<T>>>); resolve(id: string): Promise<T>; }}"
        code = f"""
export interface {res_t}<T> {{
  readonly deps: readonly string[];
  readonly compute: (deps: Readonly<Record<string, T>>) => Promise<T>;
}}

export class {cls_name}<T> {{
  private readonly defs: Readonly<Record<string, {res_t}<T>>>;
  private readonly cache = new Map<string, Promise<T>>();

  constructor(defs: Readonly<Record<string, {res_t}<T>>>) {{
    this.defs = defs;
  }}

  resolve(id: string): Promise<T> {{
    return this.resolveInternal(id, new Set<string>());
  }}

  private resolveInternal(id: string, visiting: Set<string>): Promise<T> {{
    if (visiting.has(id)) return Promise.reject(new Error(`Cycle at ${{id}}`));
    const cached = this.cache.get(id);
    if (cached) return cached;
    const def = this.defs[id];
    if (!def) return Promise.reject(new Error(`Unknown node: ${{id}}`));
    const nextVisiting = new Set(visiting);
    nextVisiting.add(id);
    const p = (async (): Promise<T> => {{
      const depEntries = await Promise.all(
        def.deps.map(async (d) => [d, await this.resolveInternal(d, nextVisiting)] as const),
      );
      const depObj: Record<string, T> = {{}};
      for (const [k, v] of depEntries) depObj[k] = v;
      return def.compute(depObj);
    }})();
    this.cache.set(id, p);
    return p;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  let aRuns = 0;
  const r = new {cls_name}<number>({{
    a: {{ deps: [], compute: async () => ++aRuns * 10 }},
    b: {{ deps: ["a"], compute: async (d) => (d["a"] ?? 0) + 1 }},
    c: {{ deps: ["a", "b"], compute: async (d) => (d["a"] ?? 0) + (d["b"] ?? 0) }},
    unused: {{ deps: [], compute: async () => 999 }},
  }});
  assertEq(await r.resolve("c"), 21);
  assertEq(aRuns, 1);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement `{cls_name}` to lazily resolve only transitive dependencies of `id`, memoizing shared diamonds and detecting cycles.", api, code, test, idx))
        idx += 1

    # Archetype 6: Abortable DAG runner
    for st_t, fn_name in [("AbortDagTask", "runAbortableDag"), ("SignalGraphJob", "executeCancellableDag"), ("CancelDagNode", "dispatchSignalDag")]:
        api = f"export interface {st_t}<T> {{ readonly id: string; readonly deps: readonly string[]; readonly run: (signal: AbortSignal) => Promise<T>; }}\nexport function {fn_name}<T>(tasks: readonly {st_t}<T>[], signal: AbortSignal): Promise<Record<string, T>>;"
        code = f"""
export interface {st_t}<T> {{
  readonly id: string;
  readonly deps: readonly string[];
  readonly run: (signal: AbortSignal) => Promise<T>;
}}

export async function {fn_name}<T>(
  tasks: readonly {st_t}<T>[],
  signal: AbortSignal,
): Promise<Record<string, T>> {{
  const results: Record<string, T> = {{}};
  const done = new Set<string>();
  while (done.size < tasks.length) {{
    if (signal.aborted) throw new Error("DAG aborted");
    const ready = tasks.filter((t) => !done.has(t.id) && t.deps.every((d) => done.has(d)));
    if (ready.length === 0) throw new Error("Cycle in DAG");
    await Promise.all(
      ready.map(async (t) => {{
        if (signal.aborted) throw new Error("DAG aborted");
        results[t.id] = await t.run(signal);
        done.add(t.id);
      }}),
    );
  }}
  return results;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
async function main() {{
  const ac = new AbortController();
  const ok = await {fn_name}([
    {{ id: "a", deps: [], run: async () => "x" }},
    {{ id: "b", deps: ["a"], run: async () => "y" }},
  ], ac.signal);
  assertEq(ok, {{ a: "x", b: "y" }});
  ac.abort();
  await assertRejects(() => {fn_name}([{{ id: "a", deps: [], run: async () => "x" }}], ac.signal), "aborted");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement `{fn_name}` honoring an `AbortSignal` before each DAG wave and task launch.", api, code, test, idx))
        idx += 1

    return out


def _build_val_channel_queue() -> list[TsSpec]:
    fam = "val_async_channel_queue"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out val tasks
    # Archetype 1: Bounded backpressure async channel with close + AsyncIterable
    for ch_t, cls_name in [("ChannelRecv", "BoundedAsyncChannel"), ("ChanPopResult", "BackpressureChannel"), ("QueueTakeRes", "BoundedStreamChannel")]:
        api = f"export type {ch_t}<T> = {{ readonly closed: false; readonly value: T }} | {{ readonly closed: true }};\nexport class {cls_name}<T> {{ constructor(capacity: number); send(value: T): Promise<void>; recv(): Promise<{ch_t}<T>>; close(): void; }}"
        code = f"""
export type {ch_t}<T> =
  | {{ readonly closed: false; readonly value: T }}
  | {{ readonly closed: true }};

export class {cls_name}<T> {{
  private readonly capacity: number;
  private readonly buf: T[] = [];
  private readonly senders: Array<{{ value: T; resolve: () => void; reject: (e: Error) => void }}> = [];
  private readonly receivers: Array<(res: {ch_t}<T>) => void> = [];
  private isClosed = false;

  constructor(capacity: number) {{
    if (!Number.isInteger(capacity) || capacity < 1) throw new RangeError("capacity >= 1");
    this.capacity = capacity;
  }}

  send(value: T): Promise<void> {{
    if (this.isClosed) return Promise.reject(new Error("Channel closed"));
    const waiter = this.receivers.shift();
    if (waiter) {{
      waiter({{ closed: false, value }});
      return Promise.resolve();
    }}
    if (this.buf.length < this.capacity) {{
      this.buf.push(value);
      return Promise.resolve();
    }}
    return new Promise<void>((resolve, reject) => {{
      this.senders.push({{ value, resolve, reject }});
    }});
  }}

  recv(): Promise<{ch_t}<T>> {{
    if (this.buf.length > 0) {{
      const value = this.buf.shift() as T;
      const nextSender = this.senders.shift();
      if (nextSender) {{
        this.buf.push(nextSender.value);
        nextSender.resolve();
      }}
      return Promise.resolve({{ closed: false, value }});
    }}
    if (this.isClosed) return Promise.resolve({{ closed: true }});
    return new Promise<{ch_t}<T>>((resolve) => {{
      this.receivers.push(resolve);
    }});
  }}

  close(): void {{
    if (this.isClosed) return;
    this.isClosed = true;
    while (this.receivers.length > 0) {{
      const r = this.receivers.shift();
      if (r) r({{ closed: true }});
    }}
    while (this.senders.length > 0) {{
      const s = this.senders.shift();
      if (s) s.reject(new Error("Channel closed"));
    }}
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const ch = new {cls_name}<number>(1);
  await ch.send(1);
  let sent2 = false;
  const p2 = ch.send(2).then(() => {{ sent2 = true; }});
  await Promise.resolve();
  assert(!sent2, "sender should block when buffer full");
  assertEq(await ch.recv(), {{ closed: false, value: 1 }});
  await p2;
  assert(sent2);
  ch.close();
  assertEq(await ch.recv(), {{ closed: false, value: 2 }});
  assertEq(await ch.recv(), {{ closed: true }});
  await assertRejects(() => ch.send(3), "closed");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement `{cls_name}`: a bounded async channel with sender backpressure, buffered draining after `close()`, and closed-channel error handling.", api, code, test, idx))
        idx += 1

    # Archetype 2: Unbounded AsyncIterable push-queue
    for m_t, cls_name in [("QueueStatus", "AsyncPushQueue"), ("StreamBufInfo", "AsyncEventQueue"), ("PipeQueueStat", "IterableAsyncQueue")]:
        api = f"export interface {m_t} {{ readonly buffered: number; readonly closed: boolean; }}\nexport class {cls_name}<T> implements AsyncIterable<T> {{ push(item: T): void; close(): void; status(): {m_t}; [Symbol.asyncIterator](): AsyncIterator<T>; }}"
        code = f"""
export interface {m_t} {{
  readonly buffered: number;
  readonly closed: boolean;
}}

export class {cls_name}<T> implements AsyncIterable<T> {{
  private readonly items: T[] = [];
  private readonly waiters: Array<(r: IteratorResult<T>) => void> = [];
  private closed = false;

  push(item: T): void {{
    if (this.closed) throw new Error("Queue is closed");
    const w = this.waiters.shift();
    if (w) {{
      w({{ value: item, done: false }});
    }} else {{
      this.items.push(item);
    }}
  }}

  close(): void {{
    if (this.closed) return;
    this.closed = true;
    while (this.waiters.length > 0) {{
      const w = this.waiters.shift();
      if (w) w({{ value: undefined, done: true }});
    }}
  }}

  status(): {m_t} {{
    return {{ buffered: this.items.length, closed: this.closed }};
  }}

  [Symbol.asyncIterator](): AsyncIterator<T> {{
    return {{
      next: (): Promise<IteratorResult<T>> => {{
        if (this.items.length > 0) {{
          return Promise.resolve({{ value: this.items.shift() as T, done: false }});
        }}
        if (this.closed) {{
          return Promise.resolve({{ value: undefined, done: true }});
        }}
        return new Promise<IteratorResult<T>>((resolve) => this.waiters.push(resolve));
      }},
    }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const q = new {cls_name}<string>();
  q.push("a");
  setTimeout(() => {{ q.push("b"); q.close(); }}, 5);
  const out: string[] = [];
  for await (const v of q) out.push(v);
  assertEq(out, ["a", "b"]);
  assertEq(q.status(), {{ buffered: 0, closed: true }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `{cls_name}` implementing `AsyncIterable<T>` with `push`, `close`, and proper FIFO draining.", api, code, test, idx))
        idx += 1

    # Archetype 3: Broadcast fan-out async channel (multiple independent subscribers)
    for s_t, cls_name in [("BroadcastSub", "AsyncBroadcastHub"), ("TopicReceiver", "FanoutAsyncChannel"), ("SubscriberPipe", "MultiReaderChannel")]:
        api = f"export interface {s_t}<T> {{ recv(): Promise<{{ closed: false; value: T }} | {{ closed: true }}>; unsubscribe(): void; }}\nexport class {cls_name}<T> {{ subscribe(): {s_t}<T>; publish(value: T): number; close(): void; }}"
        code = f"""
export interface {s_t}<T> {{
  recv(): Promise<{{ closed: false; value: T }} | {{ closed: true }}>;
  unsubscribe(): void;
}}

interface SubState<T> {{
  readonly queue: T[];
  readonly waiters: Array<(r: {{ closed: false; value: T }} | {{ closed: true }}) => void>;
  closed: boolean;
}}

export class {cls_name}<T> {{
  private readonly subs = new Set<SubState<T>>();
  private closed = false;

  subscribe(): {s_t}<T> {{
    const st: SubState<T> = {{ queue: [], waiters: [], closed: this.closed }};
    if (!this.closed) this.subs.add(st);
    return {{
      recv: () => {{
        if (st.queue.length > 0) {{
          return Promise.resolve({{ closed: false, value: st.queue.shift() as T }});
        }}
        if (st.closed) return Promise.resolve({{ closed: true }});
        return new Promise((resolve) => st.waiters.push(resolve));
      }},
      unsubscribe: () => {{
        st.closed = true;
        this.subs.delete(st);
        while (st.waiters.length > 0) {{
          const w = st.waiters.shift();
          if (w) w({{ closed: true }});
        }}
      }},
    }};
  }}

  publish(value: T): number {{
    if (this.closed) return 0;
    let count = 0;
    for (const st of this.subs) {{
      count++;
      const w = st.waiters.shift();
      if (w) w({{ closed: false, value }});
      else st.queue.push(value);
    }}
    return count;
  }}

  close(): void {{
    if (this.closed) return;
    this.closed = true;
    for (const st of this.subs) {{
      st.closed = true;
      while (st.waiters.length > 0) {{
        const w = st.waiters.shift();
        if (w) w({{ closed: true }});
      }}
    }}
    this.subs.clear();
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const hub = new {cls_name}<number>();
  const s1 = hub.subscribe();
  const s2 = hub.subscribe();
  assertEq(hub.publish(42), 2);
  s2.unsubscribe();
  assertEq(hub.publish(99), 1);
  assertEq(await s1.recv(), {{ closed: false, value: 42 }});
  assertEq(await s1.recv(), {{ closed: false, value: 99 }});
  assertEq(await s2.recv(), {{ closed: false, value: 42 }});
  assertEq(await s2.recv(), {{ closed: true }});
  hub.close();
  assertEq(await s1.recv(), {{ closed: true }});
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement `{cls_name}` delivering each published message to every active subscriber independently.", api, code, test, idx))
        idx += 1

    # Archetype 4: Priority async queue (highest priority dequeued first)
    for e_t, cls_name in [("PrioritizedMsg", "AsyncPriorityChannel"), ("RankedItem", "PriorityAsyncQueue"), ("UrgentEntry", "OrderedAsyncMailbox")]:
        api = f"export interface {e_t}<T> {{ readonly priority: number; readonly value: T; }}\nexport class {cls_name}<T> {{ enqueue(value: T, priority: number): void; dequeue(): Promise<{e_t}<T>>; readonly size: number; }}"
        code = f"""
export interface {e_t}<T> {{
  readonly priority: number;
  readonly value: T;
}}

export class {cls_name}<T> {{
  private readonly items: Array<{{ priority: number; seq: number; value: T }}> = [];
  private readonly waiters: Array<(item: {e_t}<T>) => void> = [];
  private seq = 0;

  get size(): number {{
    return this.items.length;
  }}

  enqueue(value: T, priority: number): void {{
    const w = this.waiters.shift();
    if (w) {{
      w({{ priority, value }});
      return;
    }}
    this.items.push({{ priority, seq: this.seq++, value }});
    this.items.sort((a, b) => b.priority - a.priority || a.seq - b.seq);
  }}

  dequeue(): Promise<{e_t}<T>> {{
    const head = this.items.shift();
    if (head) {{
      return Promise.resolve({{ priority: head.priority, value: head.value }});
    }}
    return new Promise<{e_t}<T>>((resolve) => this.waiters.push(resolve));
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const q = new {cls_name}<string>();
  q.enqueue("low", 1);
  q.enqueue("high1", 10);
  q.enqueue("high2", 10);
  assertEq(q.size, 3);
  assertEq((await q.dequeue()).value, "high1");
  assertEq((await q.dequeue()).value, "high2");
  assertEq((await q.dequeue()).value, "low");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `{cls_name}` dequeuing highest priority first with FIFO tie-breaking and async waiter support.", api, code, test, idx))
        idx += 1

    # Archetype 5: Ring-buffer dropping channel (drops oldest on overflow)
    for st_t, cls_name in [("RingChannelStats", "DroppingAsyncChannel"), ("OverflowChanInfo", "RingBufferChannel"), ("LatestChanStats", "LossyAsyncQueue")]:
        api = f"export interface {st_t} {{ readonly buffered: number; readonly dropped: number; }}\nexport class {cls_name}<T> {{ constructor(capacity: number); offer(value: T): void; take(): Promise<T>; stats(): {st_t}; }}"
        code = f"""
export interface {st_t} {{
  readonly buffered: number;
  readonly dropped: number;
}}

export class {cls_name}<T> {{
  private readonly capacity: number;
  private readonly buf: T[] = [];
  private readonly waiters: Array<(v: T) => void> = [];
  private dropped = 0;

  constructor(capacity: number) {{
    if (!Number.isInteger(capacity) || capacity < 1) throw new RangeError("capacity >= 1");
    this.capacity = capacity;
  }}

  offer(value: T): void {{
    const w = this.waiters.shift();
    if (w) {{
      w(value);
      return;
    }}
    if (this.buf.length >= this.capacity) {{
      this.buf.shift();
      this.dropped++;
    }}
    this.buf.push(value);
  }}

  take(): Promise<T> {{
    if (this.buf.length > 0) {{
      return Promise.resolve(this.buf.shift() as T);
    }}
    return new Promise<T>((resolve) => this.waiters.push(resolve));
  }}

  stats(): {st_t} {{
    return {{ buffered: this.buf.length, dropped: this.dropped }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const ch = new {cls_name}<number>(2);
  ch.offer(1); ch.offer(2); ch.offer(3);
  assertEq(ch.stats(), {{ buffered: 2, dropped: 1 }});
  assertEq(await ch.take(), 2);
  assertEq(await ch.take(), 3);
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `{cls_name}` with fixed ring-buffer capacity that drops the oldest buffered item on overflow and counts drops.", api, code, test, idx))
        idx += 1

    # Archetype 6: Timed recv channel (returns null on timeout)
    for t_t, cls_name in [("TimedQueueOpt", "TimedAsyncMailbox"), ("WaitableQueue", "TimeoutAsyncChannel"), ("PollChannel", "TimedRecvQueue")]:
        api = f"export interface {t_t}<T> {{ readonly value: T; }}\nexport class {cls_name}<T> {{ push(value: T): void; recvWithin(timeoutMs: number): Promise<T | null>; }}"
        code = f"""
export interface {t_t}<T> {{
  readonly value: T;
}}

export class {cls_name}<T> {{
  private readonly buf: T[] = [];
  private readonly waiters: Array<(v: T) => void> = [];

  push(value: T): void {{
    const w = this.waiters.shift();
    if (w) w(value);
    else this.buf.push(value);
  }}

  recvWithin(timeoutMs: number): Promise<T | null> {{
    if (this.buf.length > 0) {{
      return Promise.resolve(this.buf.shift() as T);
    }}
    return new Promise<T | null>((resolve) => {{
      const onItem = (v: T): void => {{
        clearTimeout(timer);
        resolve(v);
      }};
      const timer = setTimeout(() => {{
        const idx = this.waiters.indexOf(onItem);
        if (idx >= 0) this.waiters.splice(idx, 1);
        resolve(null);
      }}, Math.max(0, timeoutMs));
      this.waiters.push(onItem);
    }});
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
async function main() {{
  const q = new {cls_name}<string>();
  assertEq(await q.recvWithin(5), null);
  setTimeout(() => q.push("hello"), 4);
  assertEq(await q.recvWithin(40), "hello");
}}
main();
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement `{cls_name}` supporting non-leaking `recvWithin(timeoutMs)` that removes timed-out waiters cleanly.", api, code, test, idx))
        idx += 1

    return out


def build_async_specs() -> list[TsSpec]:
    specs: list[TsSpec] = []
    specs.extend(_build_promise_pool())
    specs.extend(_build_retry_backoff())
    specs.extend(_build_timeout_race())
    specs.extend(_build_abort_workflows())
    specs.extend(_build_iter_transforms())
    specs.extend(_build_rate_limiter())
    specs.extend(_build_inflight_dedup())
    specs.extend(_build_circuit_barrier())
    specs.extend(_build_val_dag_scheduler())
    specs.extend(_build_val_channel_queue())
    return specs
