"""Generate the Go v2.1 repair supplement. --skip-verify writes unverified previews."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))

from data import generate_train_go_v1 as old
from data import generate_train_go_v2 as base
from training import build_go_v1_dataset as go
from training import build_ts_v2_dataset as astra


def extra_family(*args, **kwargs):
    for row in base.family(*args, **kwargs):
        for key in ("task_id", "family_id"):
            row[key] = row[key].replace("go_v2_", "go_v2_extra_")
        row["source"] += "_extra"
        yield row


def build_single_candidates():
    rows = []

    def add(name, description, code, test, **kwargs):
        rows.extend(extra_family(category, name, description, code, test, **kwargs))

    category = "concurrency_race"
    parallel = """var wg sync.WaitGroup
for range 16 { wg.Add(1); go func(){ defer wg.Done(); ACTION }() }
wg.Wait()
"""
    add("bucket_read", "Protect concurrent @ bucket reads and additions with a read/write lock.",
        """type @Buckets struct { mu sync.RWMutex; totals map[string]^ }
func (b *@Buckets) Credit(k string, v ^) {
 b.mu.Lock(); defer b.mu.Unlock()
 if b.totals==nil { b.totals=make(map[string]^) }; b.totals[k]+=v
}
func (b *@Buckets) Total(k string) ^ {
 «b.mu.RLock(); defer b.mu.RUnlock()|»
 return b.totals[k]
}""",
        "var b @Buckets\n" + parallel.replace("ACTION", 'b.Credit("x",#); b.Total("x")') +
        'if b.Total("x")!=16*# || b.Total("y")!=0 {t.Fatal("bucket")}', kind="DATA_RACE")
    add("append_log", "Serialize appends to the @ log and return detached snapshots.",
        """type @Journal struct { mu sync.Mutex; entries []^ }
func (j *@Journal) Record(v ^){ «j.mu.Lock(); defer j.mu.Unlock()|»; j.entries=append(j.entries,v) }
func (j *@Journal) Snapshot() []^ {j.mu.Lock(); defer j.mu.Unlock(); return slices.Clone(j.entries)}""",
        "var j @Journal\n" + parallel.replace("ACTION", "j.Record(#)") +
        """a:=j.Snapshot(); if len(a)!=16 {t.Fatal(len(a))}
a[0]=0; if j.Snapshot()[0]!=# {t.Fatal("alias")}""", kind="DATA_RACE")
    add("atomic_deposit", "Accumulate concurrent @ deposits with an atomic counter and read the balance safely.",
        """type @Deposits struct { sum «atomic.Int64|int64» }
func (d *@Deposits) Put(x ^){ «d.sum.Add(int64(x))|d.sum+=int64(x)» }
func (d *@Deposits) Balance() int64 {return «d.sum.Load()|d.sum»}""",
        "var d @Deposits\n" + parallel.replace("ACTION", "d.Put(#); d.Balance()") +
        'if d.Balance()!=16*# {t.Fatal("balance")}', kind="DATA_RACE")
    add("sticky_alarm", "Latch the @ alarm atomically on any reading at least #. Lower readings never clear it.",
        """type @Alarm struct { tripped «atomic.Bool|bool» }
func (a *@Alarm) Inspect(v ^) bool {
 if v>=# { «a.tripped.Store(true)|a.tripped=true» }; return «a.tripped.Load()|a.tripped»
}""",
        'var a @Alarm; if a.Inspect(0){t.Fatal("early")}\n' + parallel.replace("ACTION", "a.Inspect(#)") +
        'if !a.Inspect(0){t.Fatal("lost")}', kind="DATA_RACE")
    add("enroll_batch", "Register @ workers before launch, release the start barrier and return the completed count after waiting for all callbacks.",
        """func LaunchBatch@(count int, work func()) int {
 var wg sync.WaitGroup
 start:=make(chan struct{})
 var done atomic.Int64
 for range count {
  «wg.Add(1)|»
  go func(){ <-start; «|wg.Add(1);» defer wg.Done(); work(); done.Add(1) }()
 }
 «close(start); wg.Wait()|wg.Wait(); defer close(start)»
 return int(done.Load())
}""",
        """var count atomic.Int64
n:=LaunchBatch@(#,func(){count.Add(1)})
if n!=# || count.Load()!=# {t.Fatal("unfinished")}""")
    add("stream_eof", "Produce each @ reading plus # in order. Close the output once, including empty streams.",
        """func Stream@(in []^) <-chan ^ {
 out:=make(chan ^,len(in))
 «defer close(out)|»
 for _,v:=range in {out<-v+#; «|close(out)»}
 return out
}""",
        """out:=Stream@([]^{0,2})
if <-out!=# || <-out!=#+2 {t.Fatal("order")}
if _,ok:=<-out; ok {t.Fatal("open")}
if _,ok:=<-Stream@(nil); ok {t.Fatal("empty")}""")
    add("bind_jobs", "Bind each delayed @ callback to its own input value plus #.",
        """func BindJobs@(xs []^) []func()^ {
 var jobs []func()^
 var current ^
 for _,current=range xs { «saved:=current;|» jobs=append(jobs,func()^ {return «saved|current»+#}) }
 return jobs
}""",
        """jobs:=BindJobs@([]^{2,0,5})
if len(jobs)!=3 || jobs[2]() != 5+# || jobs[0]() != 2+# || jobs[1]() != # {t.Fatal("capture")}""")

    category = "errors_wrapping"
    add("dispatch_cause", "Annotate non-nil @ dispatch errors with '@ dispatch: ' while retaining the cause.",
        """func Dispatch@(run func() error) error {
 if err:=run(); err!=nil {return fmt.Errorf("@ dispatch: «%w|%v»",err)}; return nil
}""",
        """cause:=errors.New("busy")
err:=Dispatch@(func()error{return cause})
if !errors.Is(err,cause) || err.Error()!="@ dispatch: busy" || Dispatch@(func()error{return nil})!=nil {t.Fatal(err)}""")
    add("classify_pause", "Return # for a wrapped or direct @ pause, zero on success and one otherwise.",
        """var Err@Paused=errors.New("@ paused")
func Classify@(err error) int {
 if err==nil {return 0}; if «errors.Is(err,Err@Paused)|err==Err@Paused» {return #}; return 1
}""",
        """if Classify@(fmt.Errorf("outer: %w",Err@Paused))!=# || Classify@(errors.New("@ paused"))!=1 || Classify@(nil)!=0 {t.Fatal("classification")}""")
    add("fault_index", "Find the offset of an @ fault through wrapping, returning -1 for unrelated errors.",
        """type @OffsetFault struct { Offset int }
func (e *@OffsetFault) Error() string {return fmt.Sprint(e.Offset)}
func Locate@(err error) int {
 «var f *@OffsetFault; if errors.As(err,&f)|if f,ok:=err.(*@OffsetFault); ok» {return f.Offset}; return -1
}""",
        """err:=fmt.Errorf("read: %w",&@OffsetFault{Offset:#})
if Locate@(err)!=# || Locate@(nil)!=-1 {t.Fatal("offset")}""")

    category = "interfaces_receivers"
    add("mutable_feed", "Return the original @ accumulator through its mutation interface. Keep updates visible.",
        """type @Feed interface { Push(^) }
type @Accumulator struct { Sum ^ }
func (a *@Accumulator) Push(v ^){a.Sum+=v}
func Feed@(a *@Accumulator) @Feed {return «a|*a»}""",
        """a:=&@Accumulator{Sum:1}; Feed@(a).Push(#)
if a.Sum!=#+1 {t.Fatal("copy")}""", kind="COMPILE")
    add("scalar_reader", "Let an @ scalar value satisfy the reader interface without allocating a pointer.",
        """type @Scalar ^
type @UnitReading interface { Units() ^ }
func (s «|*»@Scalar) Units() ^ {return ^(«s|*s»)+#}
func ReadScalar@(s @Scalar) @UnitReading {return s}""",
        """var r @UnitReading=@Scalar(2)
if r.Units()!=#+2 || ReadScalar@(0).Units()!=# {t.Fatal("units")}""", kind="COMPILE")
    add("nil_report", "Return a nil error interface for @ readings below #, otherwise report the rejected value.",
        """type @Rejection struct { Value ^ }
func (r *@Rejection) Error() string {return fmt.Sprint(r.Value)}
func Reject@(v ^) error {
 var issue *@Rejection
 if v>=# { issue=&@Rejection{Value:v} }
 «if issue==nil {return nil}|»
 return issue
}""",
        """if Reject@(0)!=nil {t.Fatal("typed nil")}
var r *@Rejection
if !errors.As(Reject@(#),&r) || r==nil || r.Value!=# {t.Fatal("rejection")}""")
    return rows


def build_multifile_candidates():
    rows = []

    def add(name, description, core, client, test, shared=None, kind="COMPILE"):
        for i, row in enumerate(extra_family(category, name, description, client, test, core=core, kind=kind)):
            if shared:
                for key, broken in (("broken_files", True), ("reference_files", False)):
                    row[key]["shared/api.go"] = base.source("shared", shared, i, broken)
            rows.append(row)

    category = "cross_pkg_cycles"
    add("port_cycle", "Move the @ reader interface to shared/api.go to remove the core/client cycle. Add # to its reading.",
        """«import "knurltask/shared"|»
func Adjust@(r «shared|client».@Port) ^ {return r.Read()+#}""",
        """«|type @Port interface { Read() ^ }»
type @Probe struct { Raw ^ }
func (p @Probe) Read() ^ {return p.Raw}
func Measure@(v ^) ^ {return core.Adjust@(@Probe{Raw:v})}""",
        """if client.Measure@(2)!=#+2 {t.Fatal("probe")}""",
        """const @Version=1
«type @Port interface { Read() ^ }|»""")
    add("record_cycle", "Move the @ record into shared/api.go, retaining the client alias and removing cyclic imports. Scale by #.",
        """«import "knurltask/shared"|»
func Scale@(v «shared|client».@Packet) ^ {return #*v.Size}""",
        """«import "knurltask/shared"|»
type @Packet «= shared.@Packet|struct {Size ^}»
func Send@(p @Packet) ^ {return core.Scale@(p)}""",
        """if client.Send@(client.@Packet{Size:3})!=3*# {t.Fatal("packet")}""",
        """const @WireTag="@"
«type @Packet struct {Size ^}|»""")
    category = "cross_pkg_visibility"
    add("export_pair", "Export the @ span endpoints Start and End and compute the distance in client.",
        """type @Interval struct { «Start, End|start, end» ^ }
func Span@(x ^) @Interval {return @Interval{x,x+#}}""",
        """func Width@(x ^) ^ {p:=core.Span@(x); return p.«End-p.Start|end-p.start»}""",
        """p:=core.Span@(2)
if p.Start!=2 || p.End!=#+2 || client.Width@(3)!=# {t.Fatal("endpoints")}""")
    add("private_seed", "Expose New@GrowthSeed in core while keeping the seed field private. Constructor adds # before doubling.",
        """type @GrowthSeed struct { raw ^ }
func «New|new»@GrowthSeed(x ^) *@GrowthSeed {return &@GrowthSeed{raw:x+#}}
func (s *@GrowthSeed) Twice() ^ {return 2*s.raw}""",
        """func Grow@(x ^) ^ {return core.«New|new»@GrowthSeed(x).Twice()}""",
        """if client.Grow@(2)!=2*(#+2) || core.New@GrowthSeed(1).Twice()!=2*(#+1) {t.Fatal("seed")}""")
    category = "cross_pkg_errors"
    add("route_sentinel", "Wrap core's @ offline sentinel with 'route: ' on zero input. Preserve successful routes.",
        """var Err@Offline=errors.New("@ offline")
func Route@(n ^) error {if n==0 {return Err@Offline}; return nil}""",
        """func Forward@(n ^) error {
 if err:=core.Route@(n); err!=nil {return fmt.Errorf("route: «%w|%v»",err)}
 return nil
}""",
        """err:=client.Forward@(0)
if !errors.Is(err,core.Err@Offline) || err.Error()!="route: @ offline" || client.Forward@(#)!=nil {t.Fatal(err)}""",
        kind="TEST")
    add("limit_chain", "Recognize the wrapped core @ quota sentinel in client without matching unrelated errors with identical text.",
        """var Err@Quota=errors.New("@ quota")
func Check@(v ^) error {if v># {return fmt.Errorf("limit #: %w",Err@Quota)}; return nil}""",
        """func Limited@(err error) bool {return «errors.Is(err,core.Err@Quota)|err==core.Err@Quota»}""",
        """if !client.Limited@(core.Check@(#+1)) || client.Limited@(core.Check@(#)) || client.Limited@(errors.New("@ quota")) {t.Fatal("limit")}""",
        kind="TEST")
    return rows


def candidates():
    return build_single_candidates(), build_multifile_candidates()


def audit(single, multi):
    suites = [(DATA / f"eval_go_{suffix}.jsonl", n)
              for suffix, n in (("v1", 50), ("multifile_v1", 12), ("exercism_v1", 25))]
    locked = astra.Audit(go, suites)
    prior = []
    for generator in (old, base):
        prior.extend(generator.build_single_candidates())
        prior.extend(generator.build_multifile_candidates())
    for path in sorted(DATA.glob("train_go_*.jsonl")):
        if path.name not in ("train_go_v2_extra_single.jsonl", "train_go_v2_extra_multifile.jsonl"):
            prior.extend(astra.load(path))
    # Also compare token shapes independent of gofmt and names.
    shapes, exact, symbols = set(), set(), set()
    for path, _ in suites:
        prior.extend(astra.load(path))
    for row in prior:
        locked.ids.add(row["task_id"])
        locked.families.add(row.get("family_id"))
        for kind, body in astra.units(row):
            exact.add("".join(body.split()))
            if kind != "test":
                shapes.add(base.fingerprints(body)[1])
                symbols.update(base.PUBLIC.findall(body))
    seen, ids = set(), set()
    for row in single + multi:
        tid = row["task_id"]
        if tid in ids:
            raise ValueError(f"Duplicate ID {tid}")
        ids.add(tid)
        locked.check(row, astra.units(row))
        for code in base.programs(row):
            key = "".join(code.split())
            if key in seen:
                raise ValueError(f"Repeated program {tid}")
            seen.add(key)
        for kind, body in astra.units(row):
            if "".join(body.split()) in exact or (kind != "test" and (
                    base.fingerprints(body)[1] in shapes or symbols.intersection(base.PUBLIC.findall(body)))):
                raise ValueError(f"Prior Go overlap {tid} {kind}: {body[:180]}")
    return locked.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected positive worker count")
    single, multi = candidates()
    print(audit(single, multi))
    if not args.skip_verify:
        from verifier.go_sandbox import _build_go_env, load_go_rewards_config
        env, config = _build_go_env(), load_go_rewards_config()
        rows = single + multi
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda row: base.format_row(row, env), rows))
            audit(single, multi)
            base.verify(rows[0], config)
            list(pool.map(lambda row: base.verify(row, config), rows[1:]))
    else:
        print("WARNING: previews only. Rerun without --skip-verify before bundling.")
    for suffix, rows in (("single", single), ("multifile", multi)):
        path = DATA / f"train_go_v2_extra_{suffix}.jsonl"
        path.write_text("".join(json.dumps(dict(row, verified=not args.skip_verify)) + "\n"
                                for row in rows), encoding="utf-8")
        print(f"Wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
