"""Go 1.24 curriculum. --skip-verify audits in memory without publishing files.

Templates use «reference|broken», @ for domain, # for boundary and ^ for
storage type. Imports are inferred separately for each generated file.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))
DOMAINS = """Altitude Budget Cadence Depth Energy Freight Gain Humidity Invoice
Jitter Kernel Latency Mileage Noise Output Pressure Quota Radius Speed Torque""".split()
QUOTAS = dict(slices_maps_nil=200, errors_wrapping=180, concurrency_race=180,
              interfaces_methods=140, generics_constraints=120, io_streams=100,
              stdlib_edges=80)
IMPORTS = """bufio bytes cmp context encoding/json errors fmt io slices strings
sync sync/atomic time testing strconv encoding/binary
net/url knurltask/core knurltask/client""".split()


def expand(text, i):
    return (text.replace("@", DOMAINS[i]).replace("#", str(3 + i * 2))
            .replace("^", ["int", "int32", "int64", "uint", "uint32"][i % 5]))


def source(package, template, i, broken=False):
    body = re.sub("«(.*?)\\|(.*?)»", lambda m: m[2 if broken else 1],
                  expand(template, i), flags=re.S).strip()
    imports = [f'import "{p}"' for p in IMPORTS
               if re.search(r"\b" + p.split("/")[-1] + r"\.", body)]
    return "\n".join([f"package {package}", "", *imports, "", body, ""])


def family(category, name, description, code, test, *, core=None, helpers="", kind="TEST"):
    multi = core is not None
    fid = ("go_v2_mf_" if multi else "go_v2_sf_") + name
    for i in range(len(DOMAINS)):
        body = helpers + "\nfunc Test@" + "".join(x.title() for x in name.split("_"))
        body += "(t *testing.T) {\n" + test + "\n}"
        row = dict(task_id=f"{fid}_t{i:02d}", family_id=fid, category=category,
                   error_code=kind, description=expand(description, i),
                   test_code=source("client_test" if multi else "knurltask", body, i),
                   source="parametric_train_go_multifile_v2" if multi else "parametric_train_go_v2",
                   license="Apache-2.0")
        if multi:
            for field, broken in [("broken_files", True), ("reference_files", False)]:
                row[field] = {"core/model.go": source("core", core, i, broken),
                              "client/use.go": source("client", code, i, broken)}
            row["test_path"] = "client/use_test.go"
        else:
            row.update(broken_code=source("knurltask", code, i, True),
                       reference_solution=source("knurltask", code, i), turn1_mistake="")
        yield row


def build_single_candidates():
    rows = []

    def add(*args, **kwargs):
        rows.extend(family(category, *args, **kwargs))

    category = "slices_maps_nil"
    add("bucket", "Record @ samples by site and day in a zero-value archive.",
        """type @Archive map[string]map[int][]^
func (a *@Archive) Record(site string, day int, v ^) {
 if *a==nil { *a=make(@Archive) }
 «if (*a)[site]==nil { (*a)[site]=make(map[int][]^) }|»
 (*a)[site][day]=append((*a)[site][day],v)
}""",
        """var a @Archive
a.Record("x",#,1); a.Record("x",#,2); a.Record("y",#,3)
if len(a["x"][#])!=2 || a["y"][#][0]!=3 { t.Fatal(a) }""")
    add("nil_patch", "Treat nil @ updates as absent and empty updates as an explicit reset.",
        """func Patch@(old, update []^) []^ {
 if «update==nil|len(update)==0» { return old }; return slices.Clone(update)
}""",
        """a:=[]^{#}
if Patch@(a,nil)[0]!=# { t.Fatal("lost original") }
if b:=Patch@(a,[]^{}); b==nil || len(b)!=0 { t.Fatal("reset",b) }
b:=Patch@(nil,a); b[0]=0; if a[0]!=# { t.Fatal("shared") }""")
    add("matrix", "Detach every row of the @ grid while preserving nil rows.",
        """func Fork@(grid [][]^) [][]^ {
 out:=slices.Clone(grid)
 «for i,row:=range out { out[i]=slices.Clone(row) }|»
 return out
}""",
        """a:=[][]^{{#},nil,{}}
b:=Fork@(a); b[0][0]=0
if a[0][0]!=# || b[1]!=nil || b[2]==nil { t.Fatal(a,b) }""")
    add("partition", "Partition @ values around # without the outputs overwriting each other.",
        """func Split@(in []^) ([]^,[]^) {
 low:=make([]^,0,len(in)); high:=«make([]^,0,len(in))|low»
 for _,v:=range in { if v<# { low=append(low,v) } else { high=append(high,v) } }
 return low,high
}""",
        """a,b:=Split@([]^{1,#,2})
if !slices.Equal(a,[]^{1,2}) || !slices.Equal(b,[]^{#}) { t.Fatal(a,b) }""")
    add("splice", "Insert an overlapping @ block at a valid offset even with spare capacity.",
        """func Splice@(a []^, at int, block []^) []^ {
 «block=slices.Clone(block)|»
 n:=len(a); a=append(a,make([]^,len(block))...)
 copy(a[at+len(block):],a[at:n]); copy(a[at:],block)
 return a
}""",
        """a:=make([]^,3,6); a[0]=1; a[1]=2; a[2]=#
if b:=Splice@(a,0,a[1:]); !slices.Equal(b,[]^{2,#,1,2,#}) { t.Fatal(b) }""")
    add("scratch", "Retain independent @ batches for positive widths when reusing scratch space.",
        """func Batch@(in []^, width int) [][]^ {
 var out [][]^; buf:=make([]^,0,width)
 for len(in)>0 {
  n:=min(width,len(in)); buf=append(buf[:0],in[:n]...)
  out=append(out,«slices.Clone(buf)|buf»); in=in[n:]
 }
 return out
}""",
        """b:=Batch@([]^{1,2,#},2)
if len(b)!=2 || b[0][0]!=1 || b[1][0]!=# { t.Fatal(b) }""")
    add("vacate", "Remove the first @ pointer in place and release the obsolete backing slot.",
        """func Shift@(q []*^) []*^ {
 if len(q)==0 { return q }
 copy(q,q[1:]); «q[len(q)-1]=nil|»
 return q[:len(q)-1]
}""",
        """v:=^(#); q:=[]*^ {nil,&v}; b:=Shift@(q)
if len(b)!=1 || b[0]!=&v || q[1]!=nil || Shift@(nil)!=nil { t.Fatal(q) }""")
    add("presence", "Apply the @ fallback of # only when the key is missing.",
        """func Resolve@(m map[string]^, key string) ^ {
 «v,ok:=m[key]; if !ok|v:=m[key]; if v==0» { return # }; return v
}""",
        """if Resolve@(nil,"a")!=# || Resolve@(map[string]^{"a":0},"a")!=0 { t.Fatal("presence") }""")
    add("overlay", "Merge @ overrides into a fresh writable map even with no base.",
        """func Overlay@(base, patch map[string]^) map[string]^ {
 out:=«make(map[string]^,len(base)); for k,v:=range base { out[k]=v }|base»
 for k,v:=range patch { out[k]=v }; return out
}""",
        """a:=map[string]^{"a":1}; b:=Overlay@(a,map[string]^{"a":#})
if a["a"]!=1 || b["a"]!=# { t.Fatal(a,b) }
Overlay@(nil,nil)["x"]=1""")
    add("reserve", "Return a writable @ buffer of length #, preserving the existing prefix.",
        """func Reserve@(buf []^) []^ {
 if cap(buf)<# { next:=make([]^,#); copy(next,buf); return next }
 return «buf[:#]|buf»
}""",
        """a:=make([]^,1,#); a[0]=2
if b:=Reserve@(a); len(b)!=# || b[0]!=2 || len(Reserve@(nil))!=# { t.Fatal(b) }""")

    category = "errors_wrapping"
    add("retry", "Retry @ work once on a wrapped deadline error only.",
        """func Retry@(run func() error) error {
 err:=run(); if «errors.Is(err,context.DeadlineExceeded)|err==context.DeadlineExceeded» { return run() }; return err
}""",
        """n:=0; err:=Retry@(func() error { n++; if n==1 {return fmt.Errorf("@ #: %w",context.DeadlineExceeded)}; return nil })
if err!=nil || n!=2 { t.Fatal(n,err) }
if Retry@(func() error { n++; return io.EOF })!=io.EOF || n!=3 { t.Fatal(n) }""")
    add("equivalence", "Match @ faults by code through errors.Is, ignoring detail.",
        """type @Fault struct { Code ^; Detail string }
func (f @Fault) Error() string { return f.Detail }
func (f @Fault) Is(target error) bool {
 other,ok:=target.(@Fault); return ok && «other.Code==f.Code|other.Detail==f.Detail»
}""",
        """e:=fmt.Errorf("log: %w",@Fault{#,"x"})
if !errors.Is(e,@Fault{#,"y"}) || errors.Is(e,@Fault{1,"x"}) { t.Fatal(e) }""")
    add("capability", "Recover the first @ retry delay from any wrapped error exposing Backoff.",
        """type @Delay interface { Backoff() ^ }
func Delay@(err error) ^ {
 «var d @Delay; if errors.As(err,&d)|if d,ok:=err.(@Delay); ok» { return d.Backoff() }; return 0
}""",
        """if Delay@(errors.Join(io.EOF,slow(#),slow(1)))!=# || Delay@(io.EOF)!=0 { t.Fatal("delay") }""",
        helpers="""type slow ^
func (slow) Error() string {return "slow"}
func (s slow) Backoff() ^ {return ^(s)}""")
    add("dual", "Keep both causes discoverable in the labeled @ rollback report.",
        """func Rollback@(work,undo error) error {
 if work==nil {return undo}; if undo==nil {return work}
 return fmt.Errorf("@ work: %w, undo: «%w|%v»",work,undo)
}""",
        """a:=errors.New("#"); e:=Rollback@(a,io.EOF)
if !errors.Is(e,a) || !errors.Is(e,io.EOF) || !strings.Contains(e.Error(),"@ work") || Rollback@(nil,nil)!=nil { t.Fatal(e) }""")
    add("optional", "Exclude absent *@Notice entries before joining the @ audit trail.",
        """type @Notice struct { ID ^ }
func (n *@Notice) Error() string {return fmt.Sprint(n.ID)}
func Audit@(notes ...*@Notice) error {
 var es []error
 for _,n:=range notes { «if n==nil {continue}|»; es=append(es,n) }
 return errors.Join(es...)
}""",
        """a:=&@Notice{#}; b:=&@Notice{1}
if Audit@(nil,nil)!=nil { t.Fatal("phantom notice") }
e:=Audit@(a,nil,b); if !errors.Is(e,a) || !errors.Is(e,b) {t.Fatal("lost notice")}""")
    add("projection", "Expose legacy @ status as a standard *strconv.NumError through errors.As.",
        """type @Status string
func (s @Status) Error() string { return string(s) }
func (s @Status) As(target any) bool {
 p,ok:=target.(**strconv.NumError); if !ok {return false}
 «*p=&strconv.NumError{Func:"@",Num:string(s),Err:strconv.ErrSyntax}|*p=nil»
 return true
}""",
        """var n *strconv.NumError
if !errors.As(fmt.Errorf("bad: %w",@Status("#")),&n) || n==nil || n.Num!="#" || n.Func!="@" || n.Err!=strconv.ErrSyntax { t.Fatal(n) }""")
    add("cause", "Propagate the custom cancellation reason for @ work, including through wrapping.",
        """func Stop@(ctx context.Context) error {
 if ctx.Err()==nil {return nil}
 return fmt.Errorf("@ stopped: %w",«context.Cause(ctx)|ctx.Err()»)
}""",
        """ctx,cancel:=context.WithCancelCause(context.Background()); defer cancel(nil)
if Stop@(ctx)!=nil {t.Fatal("active")}
e:=errors.New("#"); cancel(e); if !errors.Is(Stop@(ctx),e) {t.Fatal("lost cause")}""")
    add("leaves", "Count all @ leaf errors through both unary and branching wrappers.",
        """func Count@(e error) int {
 if e==nil {return 0}
 «if group,ok:=e.(interface{Unwrap() []error}); ok {
 n:=0; for _,child:=range group.Unwrap() {n+=Count@(child)}; return n
 }|»
 if child:=errors.Unwrap(e); child!=nil {return Count@(child)}; return 1
}""",
        """e:=fmt.Errorf("#: %w",errors.Join(io.EOF,errors.Join(io.ErrClosedPipe,io.EOF)))
if Count@(e)!=3 || Count@(nil)!=0 {t.Fatal(Count@(e))}""")
    add("deferred", "Preserve @ operation and finalization failures when a deferred callback runs.",
        """func Commit@(work,finish func() error) (err error) {
 defer func(){ if e:=finish(); e!=nil { «err=errors.Join(err,e)|err=e» } }()
 return work()
}""",
        """a:=errors.New("#"); e:=Commit@(func()error{return a},func()error{return io.EOF})
if !errors.Is(e,a) || !errors.Is(e,io.EOF) {t.Fatal(e)}""")

    category = "concurrency_race"
    add("subscription", "Close the @ signal when its context ends, including cancellation after startup.",
        """func Watch@(ctx context.Context) <-chan ^ {
 done:=make(chan ^)
 go func(){ «<-ctx.Done(); close(done)|<-ctx.Done()» }()
 return done
}""",
        """ctx,cancel:=context.WithCancel(context.Background()); defer cancel()
done:=Watch@(ctx); select { case <-done:t.Fatal("early"); default: }
cancel(); select { case _,ok:=<-done: if ok {t.Fatal("value")}; case <-time.After(2*time.Second):t.Fatal("open") }""")
    add("drain", "Drain a closed @ queue including zero values, stopping on closure.",
        """func Drain@(q <-chan ^) []^ {
 var out []^
 for { v,ok:=<-q; if «!ok|!ok || v==0» {break}; out=append(out,v) }
 return out
}""",
        """q:=make(chan ^,3); q<-1; q<-0; q<-#; close(q)
if a:=Drain@(q); !slices.Equal(a,[]^{1,0,#}) {t.Fatal(a)}""")
    add("ownership", "Forward one @ value without closing the caller's shared buffered channel.",
        """func Publish@(dst chan<- ^, v ^) {
 «|defer close(dst)»
 dst<-v
}""",
        """q:=make(chan ^,2); Publish@(q,#); Publish@(q,1)
if <-q!=# || <-q!=1 {t.Fatal("order") }""")
    add("ordered", "Apply @ callbacks concurrently and return results in input order.",
        """func Run@(in []^, f func(^)^) []^ {
 out:=make([]^,len(in)); var wg sync.WaitGroup
 for i,v:=range in { wg.Add(1); go func(){ defer wg.Done(); out[«i|len(in)-1-i»]=f(v) }() }
 wg.Wait(); return out
}""",
        """a:=Run@([]^{1,#},func(v ^)^ {return v+1})
if !slices.Equal(a,[]^{2,#+1}) {t.Fatal(a)}""")
    add("admission", "Allow exactly one concurrent @ claimant using an atomic transition.",
        """type @Gate struct { occupied atomic.Bool }
func (g *@Gate) Claim() bool { return «g.occupied.CompareAndSwap(false,true)|!g.occupied.Load()» }""",
        """var g @Gate; q:=make(chan bool,#)
for range # {go func(){q<-g.Claim()}()}
wins:=0; for range # {if <-q {wins++}}
if wins!=1 {t.Fatal(wins)}""")
    add("bitset", "Record every @ event bit concurrently without data races or lost bits.",
        """type @Mask struct { word «atomic.Uint64|uint64» }
func (m *@Mask) Mark(i uint) { «m.word.Or(1<<i)|m.word |= 1<<i» }
func (m *@Mask) Bits() uint64 { return «m.word.Load()|m.word» }""",
        """var m @Mask; var wg sync.WaitGroup
for i:=range # {wg.Add(1); go func(){defer wg.Done(); m.Mark(uint(i))}()}
wg.Wait(); m.Mark(0)
if m.Bits()!=(1<<#)-1 {t.Fatal(m.Bits())}""", kind="DATA_RACE")
    add("lease", "Atomically take and clear an @ lease so concurrent borrowers cannot reuse it.",
        """type @Lease struct { mu sync.Mutex; value *^ }
func (l *@Lease) Take() *^ {
 «l.mu.Lock(); defer l.mu.Unlock()|»
 v:=l.value; l.value=nil; return v
}""",
        """v:=^(#); l:=&@Lease{value:&v}; q:=make(chan *^,#)
for range # {go func(){ q<-l.Take() }()}
n:=0; for range # {if <-q==&v {n++}}
if n!=1 {t.Fatal(n)}""", kind="DATA_RACE")
    add("timeout", "Keep the derived @ context alive during the callback and cancel on return.",
        """func With@(parent context.Context, f func(context.Context)) {
 ctx,cancel:=context.WithCancel(parent); «defer cancel()|cancel()»; f(ctx)
}""",
        """var saved context.Context
With@(context.Background(),func(c context.Context){ saved=c; if c.Err()!=nil {t.Error("early #")} })
if saved.Err()!=context.Canceled {t.Fatal("still active")}""")
    add("backpressure", "Return promptly on cancellation when the @ send is blocked, and report success on delivery.",
        """func Offer@(ctx context.Context, dst chan<- ^, v ^) error {
 select {case dst<-v: return nil; case <-ctx.Done(): return «ctx.Err()|nil»}
}""",
        """ctx,cancel:=context.WithCancel(context.Background()); defer cancel()
done:=make(chan error,1); go func(){ done<-Offer@(ctx,nil,#) }(); cancel()
if <-done!=context.Canceled {t.Fatal("canceled")}
q:=make(chan ^,1); if Offer@(context.Background(),q,#)!=nil || <-q!=# {t.Fatal("delivery")}""")

    category = "interfaces_methods"
    add("expression", "Return an unbound @ method expression accepting the receiver explicitly.",
        """type @Scale ^
func (s @Scale) Apply(v ^) ^ {return ^(s)*v}
func Bind@() func(@Scale,^)^ {return «@Scale.Apply|@Scale(1).Apply»}""",
        """if Bind@()(2,#)!=2*# {t.Fatal("scale")}""", kind="COMPILE")
    add("capture", "Freeze the current @ reading when a method value is captured.",
        """type @Reading struct { N ^ }
func (r «|*»@Reading) Sample() ^ {return r.N}
func Freeze@(r *@Reading) func()^ { return r.Sample }""",
        """r:=&@Reading{#}; read:=Freeze@(r); r.N=0
if read()!=# {t.Fatal(read())}""")
    add("promotion", "Let a value wrapper promote the original @ dial's pointer methods.",
        """type @Dial struct { N ^ }
func (d *@Dial) Turn(){ d.N++ }
type @Panel struct { «*|»@Dial }
func Panel@(d *@Dial) interface{Turn()} {return @Panel{«d|*d»}}""",
        """d:=&@Dial{#}; Panel@(d).Turn(); if d.N!=#+1 {t.Fatal(d)}""", kind="COMPILE")
    add("nil_receiver", "Support a missing @ limit behind the threshold interface using default #.",
        """type @Limit struct { N ^ }
func (l *@Limit) Threshold() ^ { «if l==nil {return #}|»; return l.N }
func Bound@(l interface{Threshold() ^}) ^ {return l.Threshold()}""",
        """if Bound@((*@Limit)(nil))!=# || Bound@(&@Limit{1})!=1 {t.Fatal("threshold")}""")
    add("shadow", "Delegate the @ override to its embedded base before adding #.",
        """type @Base ^
func (b @Base) Cost() ^ {return ^(b)}
type @Premium struct { @Base }
func (p @Premium) Cost() ^ {return «p.@Base.Cost()+#|p.@Base.Cost()»}""",
        """var x interface{Cost() ^}=@Premium{2}; if x.Cost()!=#+2 {t.Fatal(x)}""")
    add("optional_reset", "Use the optional Reset capability of an @ source when available.",
        """type @Source interface { Next() ^ }
func Restart@(s @Source) ^ {
 if r,ok:=s.(interface{Reset«()|(int)»}); ok {r.Reset(«|0»)}
 return s.Next()
}""",
        """v:=meter(#); if Restart@(&v)!=0 || v!=0 {t.Fatal(v)}""",
        helpers="""type meter ^
func (m *meter) Next() ^ {return ^(*m)}
func (m *meter) Reset(){*m=0}""")
    add("named_return", "Satisfy the @ factory's exact named return type.",
        """type @Unit ^
type @Factory interface { Build() @Unit }
type @Seed struct { N ^ }
func (s @Seed) Build() «@Unit|^» {return «@Unit(s.N)|s.N»}
func New@Factory(n ^) @Factory {return @Seed{n}}""",
        """if New@Factory(#).Build()!=# {t.Fatal("seed")}""", kind="COMPILE")

    category = "generics_constraints"
    add("pair", "Compare generic @ endpoints in either orientation.",
        """type @Edge[T «comparable|any»] struct { A,B T }
func (a @Edge[T]) Same(b @Edge[T]) bool {
 return a.A==b.A && a.B==b.B || a.A==b.B && a.B==b.A
}""",
        """e:=@Edge[^]{1,#}; if !e.Same(@Edge[^]{#,1}) || e.Same(@Edge[^]{1,1}) {t.Fatal(e)}""", kind="COMPILE")
    add("keyed", "Join two @ indexes on shared comparable keys while allowing unrelated value types.",
        """func Match@[K «comparable|any», A,B any](a map[K]A,b map[K]B, f func(A,B)) {
 for k,v:=range a {if w,ok:=b[k]; ok {f(v,w)}}
}""",
        """n:=0; Match@(map[^]int{#:2,1:3},map[^]string{#:"x"},func(i int,s string){n+=i*len(s)})
if n!=2 {t.Fatal(n)}""", kind="COMPILE")
    add("text", "Preserve named @ strings and byte slices when removing a prefix by byte count.",
        """func Cut@[T «~|»string | «~|»[]byte](s T,n int) T {return s[min(n,len(s)):]}""",
        """type label string; type blob []byte
var a label=Cut@(label("x@"),1); var b blob=Cut@(blob("#"),#)
if a!="@" || len(b)!=0 {t.Fatal(a,b)}""", kind="COMPILE")
    add("lower", "Locate the first @ value at least as large as the target in sorted input.",
        """func Lower@[T «cmp.Ordered|comparable»](a []T,x T) int {
 lo,hi:=0,len(a); for lo<hi { mid:=(lo+hi)/2; if a[mid]<x {lo=mid+1} else {hi=mid} }; return lo
}""",
        """if Lower@([]^{1,#,#},#)!=1 || Lower@([]string{"a"},"z")!=1 {t.Fatal("bound")}""", kind="COMPILE")
    add("infer", "Infer the @ decoder's output from the conversion callback.",
        """func Decode@[T any](s string,f func(string)(T,error)) (T,error) {return f(s)}
func Parse@(s string) (^,error) {
 return Decode@«|[string]»(s,func(raw string)(^,error){n,e:=strconv.Atoi(raw); return ^(n),e})
}""",
        """v,e:=Parse@("#"); if e!=nil || v!=# {t.Fatal(v,e)}
if _,e=Parse@("x"); e==nil {t.Fatal("invalid")}""", kind="COMPILE")
    add("allocate", "Instantiate the generic @ allocator when only the result mentions the type.",
        """func Buffer@[T any](n int) []*T {return make([]*T,n)}
type @Slot struct { Value ^ }
func Slots@() []*@Slot {return Buffer@«[@Slot]|»(#)}""",
        """s:=Slots@(); if len(s)!=# || s[0]!=nil {t.Fatal(s)}""", kind="COMPILE")

    category = "io_streams"
    add("final_read", "Count @ bytes including data returned with EOF and propagate other errors.",
        """func Size@(r io.Reader) (int,error) {
 buf:=make([]byte,64); total:=0
 for {n,e:=r.Read(buf); «total+=n|»
 if e==io.EOF {return total,nil}; «|total+=n»; if e!=nil {return total,e} }
}""",
        """n,e:=Size@(tail{io.EOF}); if n!=# || e!=nil {t.Fatal(n,e)}
n,e=Size@(tail{io.ErrClosedPipe}); if n!=# || e!=io.ErrClosedPipe {t.Fatal(n,e)}""",
        helpers="""type tail struct { err error }
func (r tail) Read(p []byte)(int,error){return copy(p,strings.Repeat("a",#)),r.err}""")
    add("short_write", "Report incomplete @ writes without masking writer errors.",
        """func Emit@(w io.Writer,p []byte) error {
 n,e:=w.Write(p); if e==nil && n<len(p) {return «io.ErrShortWrite|nil»}; return e
}""",
        """p:=make([]byte,#); var b bytes.Buffer
if Emit@(sink{},p)!=io.ErrShortWrite || Emit@(sink{io.ErrClosedPipe},p)!=io.ErrClosedPipe || Emit@(&b,p)!=nil || b.Len()!=# {t.Fatal("write")}""",
        helpers="""type sink struct{ err error }
func (s sink) Write(p []byte)(int,error){return len(p)-1,s.err}""")
    add("flush", "Flush buffered @ output and surface delayed errors.",
        r"""func Line@(w io.Writer,s string) error {
 b:=bufio.NewWriter(w); if _,e:=b.WriteString(s+"\n"); e!=nil {return e}
 return «b.Flush()|nil»
}""",
        r"""var b bytes.Buffer; if e:=Line@(&b,"#"); e!=nil || b.String()!="#\n" {t.Fatal(b.String(),e)}
if Line@(reject{},"x")!=io.ErrClosedPipe {t.Fatal("flush")}""",
        helpers="""type reject struct{}
func (reject) Write([]byte)(int,error){return 0,io.ErrClosedPipe}""")
    add("scan", "Return completed @ lines together with any scanner error.",
        """func Lines@(r io.Reader)([]string,error) {
 s:=bufio.NewScanner(r); var lines []string
 for s.Scan(){lines=append(lines,s.Text())}; return lines,«s.Err()|nil»
}""",
        r"""a,e:=Lines@(io.MultiReader(strings.NewReader("#\n"),bad{}))
if len(a)!=1 || a[0]!="#" || e!=io.ErrUnexpectedEOF {t.Fatal(a,e)}""",
        helpers="""type bad struct{}
func (bad) Read([]byte)(int,error){return 0,io.ErrUnexpectedEOF}""")
    add("lifetime", "Read # bytes per @ input and close each acquired resource before opening another.",
        """func Load@(open func() io.ReadCloser,n int) error {
 for range n {r:=open(); «|defer r.Close()»
 _,e:=io.CopyN(io.Discard,r,#); «r.Close()|»; if e!=nil {return e} }
 return nil
}""",
        """active:=0; open:=func()io.ReadCloser{if active!=0 {t.Error("overlap")}; active++; return resource{strings.NewReader(strings.Repeat("x",#)),&active}}
if Load@(open,2)!=nil || active!=0 {t.Fatal(active)}""",
        helpers="""type resource struct{io.Reader; n *int}
func (r resource) Close() error {(*r.n)--; return nil}""")

    category = "stdlib_edges"
    add("omit", "Omit missing @ JSON fields while retaining explicit zero.",
        """type @Wire struct { Value *^ `json:"@«,omitempty|»"` }
func Encode@(v *^) ([]byte,error){return json.Marshal(@Wire{v})}""",
        r"""b,e:=Encode@(nil); if e!=nil || string(b)!="{}" {t.Fatal(string(b))}
v:=^(0); b,e=Encode@(&v); if e!=nil || string(b)!="{\"@\":0}" {t.Fatal(string(b))}""")
    add("precision", "Decode @ JSON numeric identifiers without losing integer precision.",
        """func ID@(r io.Reader)(string,error){
 d:=json.NewDecoder(r); «d.UseNumber()|»
 var m map[string]any; if e:=d.Decode(&m); e!=nil {return "",e}; return fmt.Sprint(m["@"]),nil
}""",
        r"""s,e:=ID@(strings.NewReader("{\"@\":9007199254740993#}"))
if e!=nil || s!="9007199254740993#" {t.Fatal(s,e)}""")
    add("instant", "Recognize the same @ expiration instant across zones after # milliseconds.",
        """func Expires@(start,end time.Time) bool {
 target:=start.Add(#*time.Millisecond); return «target.Equal(end)|target==end»
}""",
        """x:=time.Unix(0,0).UTC(); y:=x.Add(#*time.Millisecond).In(time.FixedZone("@",3600))
if !Expires@(x,y) || Expires@(x,y.Add(1)) {t.Fatal(y)}""")
    add("runes", "Truncate valid @ text to at most # Unicode code points.",
        """func Caption@(s string) string {
 a:=«[]rune(s)|[]byte(s)»; return string(a[:min(len(a),#)])
}""",
        """s:=strings.Repeat("界",#); if Caption@(s+"x")!=s || Caption@("a")!="a" {t.Fatal("runes")}""")
    return rows



def build_multifile_candidates():
    rows = []

    def add(name, description, core, client, test, **kwargs):
        rows.extend(family(category, name, description, client, test, core=core, **kwargs))

    category = "cross_pkg_interfaces"
    add("sealed", "Construct the sealed @ variant through the defining package.",
        """type @Token interface{ seal(); Number() ^ }
type token ^
func (token) seal(){}
func (v token) Number() ^ {return ^(v)}
func Issue@(v ^) @Token {return token(v)}""",
        """type local ^
func (local) seal(){}
func (v local) Number() ^ {return ^(v)}
func Ticket@(n ^) core.@Token {return «core.Issue@(n)|local(n)»}""",
        """if client.Ticket@(#).Number()!=# {t.Fatal("ticket")}""", kind="COMPILE")
    add("option", "Apply @ construction options in caller order over the default #.",
        """type @Config struct { Limit ^ }
type Option func(*@Config)
func Limit(n ^) Option {return func(c *@Config){c.Limit=n}}""",
        """func Configure@(opts ...core.Option) core.@Config {
 c:=core.@Config{Limit:#}; for _,f:=range opts { f(«&c|&core.@Config{}») }; return c
}""",
        """if client.Configure@().Limit!=# || client.Configure@(core.Limit(2),core.Limit(1)).Limit!=1 {t.Fatal("limit")}""")
    add("local_type", "Define the @ display method locally and preserve the numeric representation.",
        """type @Code ^
const Default @Code = #""",
        """type @Label «|= »core.@Code
func (v @Label) Text() string {return fmt.Sprintf("@-%d",v)}
func Default@() string {return @Label(core.Default).Text()}""",
        """if client.Default@()!="@-#" || client.@Label(1).Text()!="@-1" {t.Fatal("label")}""", kind="COMPILE")
    add("context_key", "Retrieve the @ identity using the producer's private context key.",
        """type key struct{}
func Tag@(ctx context.Context,v ^) context.Context {return context.WithValue(ctx,key{},v)}
func Lookup(ctx context.Context)(^,bool){v,ok:=ctx.Value(key{}).(^);return v,ok}""",
        """type key struct{}
func Actor@(ctx context.Context) ^ {
 «v,_:=core.Lookup(ctx)|v,_:=ctx.Value(key{}).(^)»; return v
}
func Session@(n ^) context.Context {return core.Tag@(context.Background(),n)}""",
        """if client.Actor@(client.Session@(#))!=# || client.Actor@(context.Background())!=0 {t.Fatal("identity")}""")
    add("visitor", "Route each @ node to the visitor method for its variant.",
        """type @Visitor interface { Item(^); Gap(^) }
type Node struct { Missing bool; N ^ }
func (n Node) Visit(v @Visitor) {if n.Missing {v.«Gap|Item»(n.N)} else {v.Item(n.N)}}""",
        """type summary struct { sum ^ }
func (s *summary) Item(v ^){s.sum+=v}
func (*summary) Gap(^){}
func Total@(nodes []core.Node) ^ {var s summary; for _,n:=range nodes {n.Visit(&s)}; return s.sum}""",
        """a:=[]core.Node{{N:#},{Missing:true,N:1}}; if client.Total@(a)!=# {t.Fatal(a)}""")

    category = "cross_pkg_generics"
    add("channel_type", "Preserve the named @ channel type in the generic queue factory.",
        """func Queue@[C «~chan E|chan E», E any](n int) C {return make(C,n)}""",
        """type @Inbox chan ^
func New@() @Inbox {return core.Queue@[@Inbox](#)}""",
        """q:=client.New@(); if cap(q)!=# {t.Fatal(cap(q))}; q<-1; if <-q!=1 {t.Fatal("value")}""", kind="COMPILE")
    add("iterator", "Honor early stop from the @ range consumer after # values.",
        """func Walk@[T any](in []T) func(func(T)bool) {
 return func(yield func(T)bool){for _,x:=range in { «if !yield(x){return}|yield(x)» }}
}""",
        """func First@(a []^) []^ {
 var b []^; for v:=range core.Walk@(a) {b=append(b,v); if len(b)==# {break}}; return b
}""",
        """a:=make([]^,#+1); a[0]=2
if b:=client.First@(a); len(b)!=# || b[0]!=2 {t.Fatal(b)}""")
    add("fold", "Support a distinct accumulator type when folding @ samples into text.",
        """func Fold@[T,A any](in []T, seed A, f func(A,«T|A»)A) A {
 for _,v:=range in {seed=f(seed,v)}; return seed
}""",
        """func Report@(a []^) string {
 return core.Fold@(a,"@",func(s string,v ^)string{return fmt.Sprintf("%s/%d",s,v)})
}""",
        """if client.Report@([]^{1,#})!="@/1/#" {t.Fatal("report")}""", kind="COMPILE")

    category = "cross_pkg_io"
    add("endian", "Decode @ frames according to the protocol's network byte order.",
        """type @Frame [4]byte
func Pack(v uint32) @Frame {var f @Frame; binary.BigEndian.PutUint32(f[:],v); return f}""",
        """func Parse@(f core.@Frame) uint32 {return binary.«BigEndian|LittleEndian».Uint32(f[:])}""",
        """if client.Parse@(core.Pack(#))!=# || client.Parse@(core.@Frame{0,0,1,0})!=256 {t.Fatal("order")}""")
    add("escaping", "Encode each @ route identifier as one URL path segment.",
        """type @Route string
func (r @Route) Segment() string {return url.PathEscape(string(r))}""",
        """func Link@(r core.@Route) string {return "/@/"+«r.Segment()|string(r)»}""",
        """if client.Link@("a/#")!="/@/a%2F#" || client.Link@("x y")!="/@/x%20y" {t.Fatal("link")}""")
    add("schema", "Decode the protocol's quoted @ quantity into the named field.",
        """type @Message struct { Amount ^ `json:"@«,string|»"` }""",
        """func Read@(b []byte)(^,error){var m core.@Message; e:=json.Unmarshal(b,&m); return m.Amount,e}""",
        r"""v,e:=client.Read@([]byte("{\"@\":\"#\"}")); if v!=# || e!=nil {t.Fatal(v,e)}
if _,e=client.Read@([]byte("{\"@\":\"bad\"}")); e==nil {t.Fatal("bad number")}""")
    add("bounds", "Limit @ payload reads to the announced frame size and detect truncation.",
        """type @Header struct { Size int64 }
func (h @Header) Body(r io.Reader) io.Reader {return «io.LimitReader(r,h.Size)|r»}""",
        """func Frame@(h core.@Header,r io.Reader)([]byte,error){
 b,e:=io.ReadAll(h.Body(r)); if e==nil && int64(len(b))<h.Size {e=io.ErrUnexpectedEOF}; return b,e
}""",
        """h:=core.@Header{Size:#}; r:=strings.NewReader(strings.Repeat("x",#)+"z")
b,e:=client.Frame@(h,r); if len(b)!=# || r.Len()!=1 || e!=nil {t.Fatal(len(b),e)}
if _,e=client.Frame@(h,r); e!=io.ErrUnexpectedEOF {t.Fatal(e)}""")

    category = "cross_pkg_concurrency"
    add("shutdown", "Make simultaneous @ shutdown requests idempotent for all observers.",
        """type @Stop struct { once sync.Once; done chan struct{} }
func New@Stop() *@Stop {return &@Stop{done:make(chan struct{})}}
func (s *@Stop) Done() <-chan struct{} {return s.done}
func (s *@Stop) Stop(){ «s.once.Do(func(){close(s.done)})|close(s.done)» }""",
        """func Shutdown@(s *core.@Stop,n int) {
 var wg sync.WaitGroup; for range n {wg.Add(1); go func(){defer wg.Done(); s.Stop()}()}; wg.Wait()
}""",
        """s:=core.New@Stop(); client.Shutdown@(s,#)
select {case <-s.Done(): default:t.Fatal("still open")}""")
    add("permit", "Return the @ permit on both success and callback failure.",
        """type @Pool chan struct{}
func New@Pool(n int) @Pool {return make(@Pool,n)}
func (p @Pool) Acquire(){p<-struct{}{}}
func (p @Pool) Release(){<-p}""",
        """func Use@(p core.@Pool,f func() error) error {
 p.Acquire(); «defer p.Release()|»; if e:=f(); e!=nil {return e}; «|p.Release()»; return nil
}""",
        """p:=core.New@Pool(#); e:=client.Use@(p,func()error{return io.EOF})
if e!=io.EOF || len(p)!=0 {t.Fatal(e,len(p))}""")
    add("detach", "Detach @ background work from request cancellation while retaining request metadata.",
        """type tag struct{}
func Request@(ctx context.Context,v ^) context.Context {return context.WithValue(ctx,tag{},v)}
func Value(ctx context.Context) ^ {v,_:=ctx.Value(tag{}).(^); return v}""",
        """func Background@(ctx context.Context) <-chan ^ {
 result:=make(chan ^,1); child:=«context.WithoutCancel(ctx)|context.Background()»
 go func(){defer close(result); if child.Err()==nil {result<-core.Value(child)}}()
 return result
}""",
        """ctx,cancel:=context.WithCancel(context.Background()); cancel()
q:=client.Background@(core.Request@(ctx,#)); if <-q!=# {t.Fatal("metadata")}; if _,ok:=<-q; ok {t.Fatal("open")}""")
    return rows



def programs(row):
    if "broken_code" in row:
        return row["broken_code"], row["reference_solution"]
    return tuple("\n".join(files[k] for k in sorted(files))
                 for files in (row["broken_files"], row["reference_files"]))


# Compare without whitespace even around operators. This also catches matches
# obscured by gofmt. Preserve control flow, builtins and primitive types.
KEYWORDS = set("""break default func interface select case defer go map struct chan
else goto package switch const fallthrough if range type continue for import
return var any comparable string int int32 int64 float64 bool byte error nil true
false make len cap append copy close""".split())
TOKEN = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\x60[^\x60]*\x60|'(?:\\.|[^'\\])*'|\w+|[^\s]""", re.S)
PUBLIC = re.compile(r"(?m)^(?:type|var|const|func)\s+([A-Z]\w*)")


def fingerprints(code):
    tokens = TOKEN.findall(code)
    skeleton = tuple(t if t in KEYWORDS or not t[0].isalnum() and t[0] != "_" else "ID"
                     for t in tokens if not t.startswith(("//", "/*", '"', "'", chr(96))))
    return " ".join(code.split()), skeleton


def units(row):
    yield from programs(row)
    for key in ("broken_files", "reference_files"):
        yield from row.get(key, {}).values()


def audit(single, multi):
    if Counter(r["category"] for r in single) != QUOTAS:
        raise ValueError("Wrong curriculum distribution")
    if len({r["task_id"] for r in single + multi}) != len(single) + len(multi):
        raise ValueError("Duplicate task ID")
    for rows, expected in ((single, 50), (multi, 15)):
        counts = Counter(r["family_id"] for r in rows)
        if len(counts) != expected or set(counts.values()) != {20}:
            raise ValueError(counts)
        print(f"{len(rows)} rows, {len(counts)} families x 20", dict(Counter(
            r["category"] for r in rows)))

    exact, skeletons, api = set(), set(), set()
    for filename, n in (("eval_go_v1.jsonl", 50), ("eval_go_multifile_v1.jsonl", 12)):
        locked = [json.loads(line) for line in (DATA / filename).read_text().splitlines()]
        if len(locked) != n:
            raise ValueError(f"Expected {n} rows in {filename}")
        for row in locked:
            for code in units(row):
                key, shape = fingerprints(code)
                exact.add(key)
                skeletons.add(shape)
                api.update(PUBLIC.findall(code))

    changed = set()
    for row in multi:
        for path, code in row["reference_files"].items():
            if code != row["broken_files"][path]:
                if code in changed:
                    raise ValueError(f"Repeated repair in {row['task_id']}")
                changed.add(code)

    seen = set()
    for row in single + multi:
        for code in programs(row):
            normalized = " ".join(code.split())
            if normalized in seen:
                raise ValueError(f"Repeated program in {row['task_id']}")
            seen.add(normalized)
        for code in units(row):
            key, shape = fingerprints(code)
            if key in exact or shape in skeletons:
                raise ValueError(f"Eval overlap in {row['task_id']}")
            # Common method names on unrelated receivers are not API matches.
            symbols = PUBLIC.findall(code)
            if api.intersection(symbols):
                raise ValueError((row["task_id"], api.intersection(symbols)))
    print("Eval overlap: 0 exact, 0 skeleton, 0 exported package-level API name collisions", flush=True)


def format_row(row, env):
    def gofmt(code):
        result = subprocess.run(["gofmt"], input=code, env=env, text=True,
                                capture_output=True, timeout=20)
        if result.returncode:
            raise ValueError(f"{row['task_id']} gofmt: {result.stderr}")
        return result.stdout

    for key in ("test_code", "broken_code", "reference_solution"):
        if key in row:
            row[key] = gofmt(row[key])
    for key in ("broken_files", "reference_files"):
        if key in row:
            row[key] = {p: gofmt(code) for p, code in row[key].items()}


def verify(row, config):
    from verifier.go_sandbox import GoTask, verify_go_candidate
    from verifier.go_multifile_sandbox import GoMultiFileTask, verify_go_multifile_candidate

    def run(reference):
        if "broken_code" in row:
            return verify_go_candidate(
                GoTask.from_dict(row), row["reference_solution" if reference else "broken_code"],
                rewards_config=config, is_raw_code=True, run_vet=reference)
        return verify_go_multifile_candidate(
            GoMultiFileTask.from_dict(row), "", rewards_config=config,
            is_raw_files=True, raw_files=row["reference_files" if reference else "broken_files"],
            run_vet=reference)

    ref = run(True)
    if ref.anti_cheat_triggered or not (ref.compile_pass and ref.tests_pass and ref.vet_clean):
        raise ValueError(f"{row['task_id']} reference failed {ref.anti_cheat_violations} "
                         f"{ref.check_stderr} {ref.test_output} {ref.vet_stderr}")
    bad = run(False)
    diagnostic = bad.test_output if bad.compile_pass else bad.check_stderr
    if (bad.anti_cheat_triggered or bad.tests_pass or not diagnostic.strip()
            or diagnostic.startswith(("TIMEOUT", "ERROR:"))
            or (bad.compile_pass and not re.search(r"--- FAIL:|panic:|fatal error: concurrent map|WARNING: DATA RACE|import cycle not allowed", diagnostic))
            or (not bad.compile_pass and not re.search(r"\.go:\d+:|import cycle not allowed", diagnostic))):
        raise ValueError(f"{row['task_id']} invalid broken result: {diagnostic}")
    row.update(broken_compile_pass=bad.compile_pass, compiler_error=diagnostic[:2400])
    if not bad.compile_pass:
        row["error_code"] = "COMPILE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-verify", action="store_true", help="audit only, no output files")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    single = build_single_candidates()
    multi = build_multifile_candidates()
    audit(single, multi)
    if args.skip_verify:
        return

    from verifier.go_sandbox import _build_go_env, load_go_rewards_config
    config = load_go_rewards_config()
    env = _build_go_env()
    rows = single + multi
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda row: format_row(row, env), rows))
        audit(single, multi)
        # Warm the Go build and race caches before parallel compiles.
        verify(rows[0], config)
        for n, _ in enumerate(pool.map(lambda row: verify(row, config), rows[1:]), 2):
            if n % 50 == 0:
                print(f"Verified {n}/{len(rows)}", flush=True)

    for suffix, batch in (("single", single), ("multifile", multi)):
        path = DATA / f"train_go_v2_{suffix}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in batch), encoding="utf-8")
        print(f"Wrote {len(batch)} rows to {path}")


if __name__ == "__main__":
    main()
