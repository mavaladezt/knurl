"""Cross-file Go packages with executable contract tests."""
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

if __package__:
    from . import r3_common as common
else:
    import r3_common as common
from data.go_r2_lib.problems import problems

SYSTEM = (
    "You are an expert Go engineer specializing in multi-file and multi-package Go modules. "
    "Fix all cross-file compiler, interface, generics, and concurrency/race issues while preserving public exports. "
    "Do NOT use `unsafe`, `//go:linkname`, `//go:noescape`, `//nolint`, or `os.Exit`. "
    "Output ONLY the modified files using exact `<<<FILE: path.go>>>` headers followed by the full file contents."
)

# API, implementation, single failing substitution, contract exercised by tests.
PACKAGES = [
('decoder','type Decoder interface { Decode(Unit) Unit }','''type wire struct{}
func (wire) Decode(x Unit) Unit { return project(x) }
func New() Decoder { return wire{} }''','Decode(x Unit)','Decode(x int)','New().Decode(x)'),
('receiver','type Sink interface { Push(Unit); Read() Unit }','''type slot struct{ value Unit }
func (s *slot) Push(x Unit) { s.value = project(x) }
func (s *slot) Read() Unit { return s.value }
func New() Sink { return &slot{} }''','return &slot{}','return slot{}','func() Unit { s:=New(); s.Push(x); return s.Read() }()'),
('locked','import "sync"\ntype Gauge struct{ mu sync.Mutex; last Unit }','''func (g *Gauge) Set(x Unit) Unit {
 g.mu.Lock()
 defer g.mu.Unlock()
 g.last = project(x)
 return g.last
}''','g.mu.Lock()\n defer g.mu.Unlock()','// missing synchronization','shared.Set(x)'),
('pipeline','type Stream <-chan Unit','''func Pipe(in Stream) Stream {
 out:=make(chan Unit)
 go func(){ defer close(out); for x:=range in { out<-project(x) } }()
 return out
}''','make(chan Unit)','make(<-chan Unit)','func() Unit { c:=make(chan Unit,1); c<-x; close(c); return <-Pipe(c) }()'),
('expiry','type Entry struct { Value Unit; Until int64 }','''func (e Entry) At(t int64) Unit {
 if t >= e.Until { return 0 }
 return project(e.Value)
}''','t >= e.Until','t > e.Until','(Entry{x,2}).At(1)'),
('sentinel','import "errors"\nvar ErrClosed = errors.New("closed")','''import "fmt"
func Load(x Unit, open bool) (Unit,error) {
 if !open { return 0, fmt.Errorf("load: %w", ErrClosed) }
 return project(x),nil
}''','%w','%v','func() Unit { v,_:=Load(x,true); return v }()'),
('config','type Config struct { Rate Unit }','''import "strconv"
func Parse(raw string) (Config,error) {
 n,err:=strconv.ParseInt(raw,10,32)
 return Config{project(Unit(n))},err
}''','Unit(n)','n','func() Unit { c,_:=Parse(fmt.Sprint(x)); return c.Rate }()'),
('stack','type Stack[T any] []T','''func Pop(s *Stack[Unit]) Unit {
 n:=len(*s)-1
 x:=(*s)[n]
 *s=(*s)[:n]
 return project(x)
}''','(*s)[n]','(*s)[0]','Pop(&Stack[Unit]{x+1,x})'),
('dictionary','type Index[K comparable] map[K]Unit','''func Lookup[K comparable](m Index[K], k K) Unit {
 return project(m[k])
}''','K comparable','K any','Lookup(Index[string]{"k":x},"k")'),
('machine','type Phase uint8\nconst (Idle Phase=iota; Active; End)','''func Advance(p Phase,x Unit) (Phase,Unit) {
 if p==Idle { return Active,project(x) }
 return End,0
}''','p==Idle','p==End','func() Unit { _,v:=Advance(Idle,x); return v }()'),
('router','type Route struct { Input Unit }','''import ("net/http"; "fmt")
func (r Route) ServeHTTP(w http.ResponseWriter, req *http.Request) {
 if req.URL.Path!="/read" { http.NotFound(w,req); return }
 fmt.Fprint(w,project(r.Input))
}''','"/read"','"/write"','request(Route{x})'),
('middleware','import "net/http"\ntype Layer func(http.Handler) http.Handler','''import ("net/http"; "fmt")
func Inject(x Unit) Layer {
 return func(next http.Handler) http.Handler {
  return http.HandlerFunc(func(w http.ResponseWriter,r *http.Request){
   r.Header.Set("Value",fmt.Sprint(project(x)))
   next.ServeHTTP(w,r)
  })
 }
}''','r.Header.Set','w.Header().Set','request(Inject(x)(echo))'),
('once','import "sync"\ntype First struct { init sync.Once; n Unit }','''func (f *First) Get(x Unit) Unit {
 f.init.Do(func(){ f.n=project(x) })
 return f.n
}''','f.init.Do(func(){ f.n=project(x) })','f.n=project(x)','func() Unit { f:=First{}; f.Get(x); return f.Get(x+1) }()'),
('queue','type Queue struct { pending []Unit }','''func (q *Queue) Take() Unit {
 x:=q.pending[0]
 q.pending=q.pending[1:]
 return project(x)
}''','q.pending[0]','q.pending[1]','(&Queue{[]Unit{x,x+1}}).Take()'),
('context','type contextKey struct{}','''import "context"
func From(ctx context.Context) Unit {
 x,_:=ctx.Value(contextKey{}).(Unit)
 return project(x)
}''','.(Unit)','.(int)','From(context.WithValue(context.Background(),contextKey{},x))'),
('atomic','import "sync/atomic"\ntype Register struct { last atomic.Int64 }','''func (r *Register) Swap(x Unit) Unit {
 return Unit(r.last.Swap(int64(project(x))))
}''','int64(project(x))','project(x)','func() Unit { r:=Register{}; r.Swap(x); return r.Swap(0) }()'),
('binary','type Frame [4]byte','''import "encoding/binary"
func Unpack(b Frame) Unit {
 return project(Unit(binary.BigEndian.Uint32(b[:])))
}''','BigEndian','LittleEndian','Unpack(Frame{0,0,0,byte(x)})'),
('callback','type Transform func(Unit) Unit','''func Chain(f Transform) Transform {
 return func(x Unit) Unit { return project(f(x)) }
}''','project(f(x))','project(x)','Chain(func(n Unit) Unit {return n-1})(x+1)'),
('json','type Packet struct { N Unit `json:"amount"` }','''import "encoding/json"
func Decode(b []byte) (Unit,error) {
 var p Packet
 err:=json.Unmarshal(b,&p)
 return project(p.N),err
}''','b,&p','b,p','func() Unit { n,_:=Decode([]byte(fmt.Sprintf(`{"amount":%d}`,x))); return n }()'),
('heap','type Heap []Unit','''func (h Heap) Root() Unit {
 best:=h[0]
 for _,x:=range h[1:] { if x<best { best=x } }
 return project(best)
}''','x<best','x>best','(Heap{x+1,x}).Root()'),
('adapter','type Source interface{ Next() (Unit,bool) }','''func Read(s Source) Unit {
 x,ok:=s.Next()
 if !ok { return 0 }
 return project(x)
}''','!ok','ok','Read(fake{x})'),
('batch','type Batch[T any] struct { Items []T }','''func Map(b Batch[Unit]) Batch[Unit] {
 out:=make([]Unit,len(b.Items))
 for i,x:=range b.Items { out[i]=project(x) }
 return Batch[Unit]{out}
}''','[]Unit','[]int','Map(Batch[Unit]{[]Unit{x}}).Items[0]'),
('signal','type Result struct{ N Unit }','''func Deliver(x Unit) <-chan Result {
 ch:=make(chan Result,1)
 ch<-Result{project(x)}
 close(ch)
 return ch
}''','<-chan Result','chan<- Result','(<-Deliver(x)).N'),
('options','type Options struct{ Seed Unit }\ntype Option func(*Options)','''func Resolve(set Option) Unit {
 var o Options
 set(&o)
 return project(o.Seed)
}''','set(&o)','set(o)','Resolve(func(o *Options){o.Seed=x})'),
('lazy','type Provider func() Unit','''func Bind(x Unit) Provider {
 return func() Unit { return project(x) }
}''','func() Unit','func() int','Bind(x)()'),
('ring','type Ring struct { data [2]Unit; cursor int }','''func (r Ring) Current() Unit {
 return project(r.data[r.cursor%len(r.data)])
}''','r.cursor%len(r.data)','0','(Ring{[2]Unit{x+1,x},3}).Current()'),
('tagged','type Fault struct{ Code Unit }','''func (f Fault) Error() string { return "fault" }
func Recover(err error) Unit {
 f,ok:=err.(Fault)
 if !ok { return 0 }
 return project(f.Code)
}''','err.(Fault)','err.(*Fault)','Recover(Fault{x})'),
('fold','type Reducer func(Unit,Unit) Unit','''func Reduce(xs []Unit,f Reducer) Unit {
 var n Unit
 for _, x:=range xs { n=f(n,x) }
 return project(n)
}''','n=f(n,x)','n=f(0,x)','Reduce([]Unit{x,0},func(a,b Unit) Unit{return a+b})'),
]

HTTP = '''func request(h http.Handler) Unit {
 w:=httptest.NewRecorder()
 h.ServeHTTP(w,httptest.NewRequest("GET","/read",nil))
 var n Unit
 fmt.Sscan(w.Body.String(),&n)
 return n
}
'''
EXTRAS = {
 'router':HTTP,
 'middleware':HTTP+'''var echo=http.HandlerFunc(func(w http.ResponseWriter,r *http.Request){
 fmt.Fprint(w,r.Header.Get("Value"))
})
''',
 'adapter':'type fake struct{ x Unit }\nfunc(f fake) Next()(Unit,bool){return f.x,true}\n',
 'locked':'var shared Gauge\n',
}
CHECKS = {
 'expiry':'if (Entry{x,2}).At(2)!=0 { t.Fatal("expired entry still visible at deadline") }',
 'sentinel':'if _,err:=Load(x,false); !errors.Is(err,ErrClosed){t.Fatal("lost ErrClosed cause")}',
 'locked':'''done:=make(chan bool)
 for i:=0;i<8;i++ { go func(){shared.Set(x);done<-true}() }
 for i:=0;i<8;i++ { <-done }''',
}
OPS = ['x + 3','x * 2','x*x','x % 11','x ^ 5','x + x/2']


def package(spec, variant):
    name, api, impl, old, bad, call = spec
    base = ['int16','int32','int64'][variant%3]
    expr = OPS[variant//3]
    prefix = 'package station\n\n'
    files = {'api.go':prefix+api+f'\n\ntype Unit {base}\n',
             name+'.go':prefix+impl+f'\n\nfunc project(x Unit) Unit {{ return {expr} }}\n'}
    assert impl.count(old)==1,name
    if variant % 3 == 2:
        # A second cross-file defect: preserve the intended storage width.
        files['api.go'] = files['api.go'].replace('type Unit', '// Unit uses signed 64-bit storage.\ntype Unit')
    broken = dict(files)
    if variant % 3 == 2:
        broken['api.go'] = files['api.go'].replace('type Unit int64','type Unit int32')
        tests_width = 'var _ Unit = 1 << 40\n'
    else:
        tests_width = ''
    broken[name+'.go']=files[name+'.go'].replace(old,bad)
    body = EXTRAS.get(name,'')+'''func TestContract(t *testing.T){
 for _,x:=range []Unit{2,5,11} {
  if got:=CALL; got!=project(x) { t.Fatalf("input %d: got %d want %d",x,got,project(x)) }
  CHECK
 }
}
'''.replace('CALL',call).replace('CHECK',CHECKS.get(name,''))
    libs = ['testing']+[lib for lib in ['net/http','net/http/httptest','fmt','context','errors']
                        if lib.split('/')[-1]+'.' in body]
    tests = prefix+'import ('+'; '.join('"'+x+'"' for x in libs)+')\n'+tests_width+body
    return files,broken,tests


def verify(files,tests,broken=False):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'go.mod').write_text('module example.org/telemetry\n\ngo 1.24\n')
        for path,src in {**files,'contract_test.go':tests}.items():
            (root/path).write_text(src)
        env=dict(os.environ,GOPROXY='off',GOWORK='off',GORACE='atexit_sleep_ms=0')
        result=subprocess.run(['go','test','-race','-count=1','./...'],cwd=tmp,env=env,
                              capture_output=True,text=True,timeout=180)
        if bool(result.returncode)!=broken:
            raise ValueError((files,result.stdout,result.stderr))
        if not broken:
            subprocess.run(['go','vet','./...'],cwd=tmp,env=env,timeout=120,check=True)


def multifile(spec,variant,native):
    files,broken,tests=package(spec,variant)
    name,_,_,old,bad,_=spec
    path=name+'.go'
    if native:
        verify(broken,tests,True)
        verify(files,tests)
    for src in [*files.values(),*broken.values(),tests]:
        assert src.startswith('package station') and all(src.count(a)==src.count(b) for a,b in ['{}','()','[]'])
    blob='\n\n'.join(f'<<<FILE: {p}>>>\n```go\n{s.strip()}\n```' for p,s in sorted(broken.items()))
    diag=f'{path}: contract check failed near {bad!r}. Expected {spec[-1]} to return project(x).'
    if name in CHECKS:
        diag={'locked':'WARNING: DATA RACE on Gauge.last during concurrent Set calls',
              'sentinel':'TestContract: lost ErrClosed cause','expiry':'TestContract: expired entry still visible at deadline'}[name]
    if broken['api.go'] != files['api.go']:
        diag += '\ncontract_test.go: constant 1099511627776 overflows Unit'
    answer='\n'.join(f'<<<FILE: {p}>>>\n{s}' for p,s in files.items() if broken[p]!=s)
    prompt=('Fix the Go compilation and/or race-detector errors across this multi-file Go module.\n\n'
            +blob+f'\n\n### Go compiler / race-detector output\n```\n{diag}\n```\n\n'
            'Return each modified file in full using `<<<FILE: path.go>>>` headers (no extra prose).')
    return dict(task_id=f'station_{name}_{variant}',family=name+'_station',source='multifile',messages=[
        dict(role='system',content=SYSTEM),dict(role='user',content=prompt),
        dict(role='assistant',content=answer)])


def build(strict=False):
    native=strict or bool(shutil.which('go'))
    catalog={p.key:p for p in problems() if not p.support}
    splits=[]
    for i,rows in enumerate(common.replay('go_r2')):
        eligible=[r for r in rows if r['task_id'] in catalog]
        random.Random(13).shuffle(eligible)
        result=[]
        for r in eligible[:77 if i else 660]:
            code=common.strip_fences(r['messages'][-1]['content'])
            if native:
                verify({'solution.go':code},catalog[r['task_id']].tests)
            result.append(dict(r,source='go_r2'))
        for spec in (PACKAGES[25:] if i else PACKAGES[:25]):
            for variant in range(18 if i or PACKAGES.index(spec)<15 else 17):
                if i and len(result)>=128:
                    break
                result.append(multifile(spec,variant,native))
        splits.append(result)
    return splits


if __name__=='__main__':
    common.main('go',build,('go',))
