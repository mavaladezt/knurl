"""Compositional Go problems. Expected samples come from Python, never the Go answer."""

from __future__ import annotations

import itertools
import json
import subprocess
from dataclasses import dataclass
from functools import reduce

SYSTEM = (
    "You are a Go specialist. Return only solution.go in one ```go block. "
    "Use Go 1.24, package telemetry, standard library only. Preserve the API. "
    "Do not include tests, unsafe code, directives or process control."
)


@dataclass(frozen=True)
class Problem:
    family: str
    group: str
    index: int
    prompt: str
    answer: str
    tests: str
    support: str = ""

    @property
    def key(self):
        return f"go_r2_{self.family}_{self.index:02}"

    def messages(self):
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": self.prompt},
        ]


def source(imports, code):
    header = "package telemetry\n"
    if imports:
        header += "import (\n" + "".join(f'"{s}"\n' for s in imports.split()) + ")\n"
    return header + code + "\n"


# (English contract, Go expression, independent oracle)
FILTERS = [
    ("nonnegative", "x>=0", lambda x: x >= 0),
    ("odd", "x%2!=0", lambda x: x % 2),
    ("outside [-2,2]", "x < -2 || x>2", lambda x: abs(x) > 2),
    ("divisible by three", "x%3==0", lambda x: x % 3 == 0),
    ("below 5", "x<5", lambda x: x < 5),
]
MAPS = [
    ("square", "x*x", lambda x: x * x),
    ("negate", "-x", lambda x: -x),
    ("clamp to [-3,4]", "max(-3,min(x,4))", lambda x: min(4, max(-3, x))),
    ("double then add one", "2*x+1", lambda x: 2 * x + 1),
    ("take the absolute value", "max(x,-x)", abs),
    ("replace with the sign (-1,0,1)", "min(1,max(-1,x))", lambda x: (x > 0) - (x < 0)),
]
SAMPLES = [
    [],
    [0],
    [-7, 3, 3, 0, -2, 8, 1, -9, 6, 4, 5, -1],
    [9, -5, 6, 6, 3, 7, -3, 0, 12, -12, 9, 3, -3, 5, 8, 0],
    list(range(-12, 13)),
    [3, 3, 9, 3, 3, 6, 9, 9, 3],
]


def literal(xs):
    return "[]int{" + ",".join(map(str, xs)) + "}"


def pairs(xs):
    return itertools.pairwise(xs)


def runs(xs):
    return [len(list(g)) for _, g in itertools.groupby(xs)]


# Post-processing families. v holds the projected values, out starts empty.
OPS = [
    (
        "first_seen",
        "retain only first occurrences",
        "",
        "seen:=map[int]bool{};for _,x:=range v{if !seen[x]{out=append(out,x);seen[x]=true}}",
        lambda v: list(dict.fromkeys(v)),
    ),
    (
        "histogram",
        "emit counts in order of first appearance",
        "",
        "m:=map[int]int{};for _,x:=range v{m[x]++};for _,x:=range v{if m[x]>0{out=append(out,m[x]);delete(m,x)}}",
        lambda v: [v.count(x) for x in dict.fromkeys(v)],
    ),
    (
        "prefix_sum",
        "emit running sums",
        "",
        "s:=0;for _,x:=range v{s+=x;out=append(out,s)}",
        lambda v: list(itertools.accumulate(v)),
    ),
    (
        "adjacent_delta",
        "return successive differences (later minus earlier)",
        "",
        "for i:=1;i<len(v);i++{out=append(out,v[i]-v[i-1])}",
        lambda v: [b - a for a, b in pairs(v)],
    ),
    (
        "stable_parity",
        "stably move even results before odd ones",
        "",
        "for _,even:=range []bool{true,false}{for _,x:=range v{if (x%2==0)==even{out=append(out,x)}}}",
        lambda v: sorted(v, key=lambda x: x % 2),
    ),
    (
        "top_three",
        "return up to three largest in descending order including ties as separate entries",
        "slices",
        "slices.Sort(v);slices.Reverse(v);out=v[:min(3,len(v))]",
        lambda v: sorted(v, reverse=True)[:3],
    ),
    (
        "run_lengths",
        "return lengths of consecutive equal runs",
        "",
        "for i,x:=range v{if i==0||x!=v[i-1]{out=append(out,1)}else{out[len(out)-1]++}}",
        runs,
    ),
    (
        "zigzag_merge",
        "alternate taking the leftmost and rightmost remaining result, starting left",
        "",
        "for len(v)>0{out=append(out,v[0]);v=v[1:];if len(v)>0{out=append(out,v[len(v)-1]);v=v[:len(v)-1]}}",
        lambda v: [v[i // 2 if i % 2 == 0 else -1 - i // 2] for i in range(len(v))],
    ),
    (
        "suffix_max",
        "replace each with the largest from its position through the end",
        "",
        "for i:=len(v)-2;i>=0;i--{v[i]=max(v[i],v[i+1])};out=v",
        lambda v: [max(v[i:]) for i in range(len(v))],
    ),
    (
        "record_lows",
        "retain the first value and each new strict minimum",
        "",
        "for _,x:=range v{if len(out)==0||x<out[len(out)-1]{out=append(out,x)}}",
        lambda v: [x for i, x in enumerate(v) if not i or x < min(v[:i])],
    ),
    (
        "dense_rank",
        "return zero-based ascending dense ranks in original order",
        "slices",
        "u:=slices.Clone(v);slices.Sort(u);u=slices.Compact(u);for _,x:=range v{i,_:=slices.BinarySearch(u,x);out=append(out,i)}",
        lambda v: [sorted(set(v)).index(x) for x in v],
    ),
    (
        "batch_total",
        "sum consecutive nonoverlapping triples, including any short tail",
        "",
        "for i,x:=range v{if i%3==0{out=append(out,0)};out[i/3]+=x}",
        lambda v: [sum(v[i : i + 3]) for i in range(0, len(v), 3)],
    ),
    (
        "unique_only",
        "keep values occurring exactly once",
        "",
        "counts:=map[int]int{};for _,x:=range v{counts[x]++};for _,x:=range v{if counts[x]==1{out=append(out,x)}}",
        lambda v: [x for x in v if v.count(x) == 1],
    ),
    (
        "rotate_half",
        "rotate left by floor(length/2)",
        "",
        "n:=len(v)/2;out=append(out,v[n:]...);out=append(out,v[:n]...)",
        lambda v: v[len(v) // 2 :] + v[: len(v) // 2],
    ),
    (
        "index_groups",
        "emit original positions within the projected slice in stable ascending value order",
        "slices cmp",
        "for i:=range v{out=append(out,i)};slices.SortStableFunc(out,func(i,j int)int{return cmp.Compare(v[i],v[j])})",
        lambda v: sorted(range(len(v)), key=v.__getitem__),
    ),
    (
        "peak_indices",
        "return indices of strict interior local maxima in the projected slice",
        "",
        "for i:=1;i+1<len(v);i++{if v[i]>v[i-1]&&v[i]>v[i+1]{out=append(out,i)}}",
        lambda v: [i for i in range(1, len(v) - 1) if v[i - 1] < v[i] > v[i + 1]],
    ),
    (
        "prefix_xor",
        "emit cumulative bitwise XORs",
        "",
        "s:=0;for _,x:=range v{s^=x;out=append(out,s)}",
        lambda v: list(itertools.accumulate(v, int.__xor__)),
    ),
    (
        "cancel_pairs",
        "repeatedly cancel adjacent equal pairs using a stack",
        "",
        "for _,x:=range v{n:=len(out);if n>0&&out[n-1]==x{out=out[:n-1]}else{out=append(out,x)}}",
        lambda v: reduce(lambda a, x: a[:-1] if a and a[-1] == x else a + [x], v, []),
    ),
    (
        "previous_gap",
        "emit distance since previous equal result, zero for first appearance",
        "",
        "last:=map[int]int{};for i,x:=range v{j,ok:=last[x];if !ok{j=i};out=append(out,i-j);last[x]=i}",
        lambda v: [
            0 if x not in v[:i] else 1 + v[:i][::-1].index(x) for i, x in enumerate(v)
        ],
    ),
    (
        "mirror_sum",
        "add each result to its mirror, keeping full length",
        "",
        "for i,x:=range v{out=append(out,x+v[len(v)-1-i])}",
        lambda v: [a + b for a, b in zip(v, reversed(v))],
    ),
]

HARD = [
    (
        "sliding_median",
        "lower median",
        "w:=slices.Clone(q);slices.Sort(w);z=w[(len(w)-1)/2]",
        lambda q: sorted(q)[(len(q) - 1) // 2],
    ),
    (
        "window_mode",
        "most frequent value, smallest on ties",
        "m:=map[int]int{};best:=0;for _,x:=range q{m[x]++;if m[x]>best||m[x]==best&&x<z{best=m[x];z=x}}",
        lambda q: min(q, key=lambda x: (-q.count(x), x)),
    ),
    (
        "max_subarray",
        "maximum nonempty contiguous sum",
        "z=q[0];s:=0;for _,x:=range q{s=max(s,0)+x;z=max(z,s)}",
        lambda q: max(
            sum(q[i:j]) for i in range(len(q)) for j in range(i + 1, len(q) + 1)
        ),
    ),
    (
        "inversions",
        "number of strict inversions",
        "for i,x:=range q{for _,y:=range q[:i]{if y>x{z++}}}",
        lambda q: sum(a > b for a, b in itertools.combinations(q, 2)),
    ),
    (
        "distinct_span",
        "longest contiguous length without repeats",
        "start:=0;last:=map[int]int{};for i,x:=range q{start=max(start,last[x]);z=max(z,i-start+1);last[x]=i+1}",
        lambda q: max(
            j - i
            for i in range(len(q))
            for j in range(i + 1, len(q) + 1)
            if len(set(q[i:j])) == j - i
        ),
    ),
    (
        "pair_distance",
        "sum of absolute differences over unordered index pairs",
        "for i,x:=range q{for _,y:=range q[:i]{z+=max(x-y,y-x)}}",
        lambda q: sum(abs(x - y) for x, y in itertools.combinations(q, 2)),
    ),
    (
        "increasing_chain",
        "length of longest strictly increasing subsequence",
        "d:=[]int{};for _,x:=range q{i,_:=slices.BinarySearch(d,x);if i==len(d){d=append(d,x)}else{d[i]=x}};z=len(d)",
        lambda q: max(
            len(s)
            for k in range(1, len(q) + 1)
            for s in itertools.combinations(q, k)
            if list(s) == sorted(set(s))
        ),
    ),
    (
        "water",
        "water trapped between bars of those heights, allowing negative baselines",
        "for i,x:=range q{z+=min(slices.Max(q[:i+1]),slices.Max(q[i:]))-x}",
        lambda q: sum(min(max(q[: i + 1]), max(q[i:])) - x for i, x in enumerate(q)),
    ),
    (
        "zero_intervals",
        "count of nonempty contiguous intervals summing to zero",
        "m:=map[int]int{0:1};s:=0;for _,x:=range q{s+=x;z+=m[s];m[s]++}",
        lambda q: sum(
            sum(q[i:j]) == 0 for i in range(len(q)) for j in range(i + 1, len(q) + 1)
        ),
    ),
    (
        "circular_jump",
        "largest absolute jump between neighbors including wraparound",
        "for i,x:=range q{d:=x-q[(i+1)%len(q)];z=max(z,d,-d)}",
        lambda q: max(abs(x - q[i - 1]) for i, x in enumerate(q)),
    ),
    (
        "independent_sum",
        "greatest sum of nonadjacent entries, empty selection allowed",
        "prev:=0;for _,x:=range q{prev,z=z,max(z,prev+x)}",
        lambda q: reduce(lambda p, x: (p[1], max(p[1], p[0] + x)), q, (0, 0))[1],
    ),
    (
        "palindrome",
        "longest contiguous palindrome length",
        "for i:=range q{for j:=i+1;j<=len(q);j++{a:=slices.Clone(q[i:j]);slices.Reverse(a);if slices.Equal(a,q[i:j]){z=max(z,j-i)}}}",
        lambda q: max(
            j - i
            for i in range(len(q))
            for j in range(i + 1, len(q) + 1)
            if q[i:j] == q[i:j][::-1]
        ),
    ),
]


# name, API contract, imports, implementation, test imports, exercise, companion file
def adapters():
    yield (
        "channel_drain",
        "Drain(in <-chan int) []int consumes until close.",
        "",
        "func Drain(in <-chan int) []int {var v []int;for x:=range in{PROJECT};return v}",
        "",
        "c:=make(chan int,len(xs));for _,x:=range xs{c<-x};close(c);check(Drain(c))",
        "",
    )
    yield (
        "channel_emit",
        "Emit(xs []int) <-chan int returns immediately and closes its output after sending.",
        "",
        "func Emit(xs []int)<-chan int{c:=make(chan int,len(xs));for _,x:=range xs{if y,ok:=convert(x);ok{c<-y}};close(c);return c}",
        "",
        "var got []int;for y:=range Emit(xs){got=append(got,y)};check(got)",
        "",
    )
    yield (
        "cancel_receive",
        "Collect(ctx context.Context, in <-chan int) ([]int,error) reads until closed or canceled. On cancellation return ctx.Err() and discard partial results.",
        "context",
        "func Collect(ctx context.Context,in <-chan int)([]int,error){var v []int;for{select{case <-ctx.Done():return nil,ctx.Err();case x,ok:=<-in:if !ok{return v,nil};PROJECT}}}",
        "context errors",
        """c:=make(chan int,len(xs));for _,x:=range xs{c<-x};close(c)
a,e:=Collect(context.Background(),c);must(e);check(a)
ctx,stop:=context.WithCancel(context.Background());stop()
if b,e:=Collect(ctx,make(chan int));len(b)!=0||!errors.Is(e,context.Canceled){t.Fatal("cancel")}""",
        "",
    )
    yield (
        "deadline_send",
        "Forward(ctx context.Context, xs []int, dst chan<- int) error sends to dst without closing it. Abort blocked sends on timeout and return ctx.Err().",
        "context",
        "func Forward(ctx context.Context,xs []int,dst chan<- int)error{for _,x:=range xs{if y,ok:=convert(x);ok{select{case dst<-y:case <-ctx.Done():return ctx.Err()}}};return nil}",
        "context time errors",
        """c:=make(chan int,len(xs));must(Forward(context.Background(),xs,c));close(c);var got []int;for x:=range c{got=append(got,x)};check(got)
ctx,stop:=context.WithTimeout(context.Background(),time.Millisecond);defer stop()
if len(want)>0&&!errors.Is(Forward(ctx,xs,make(chan int)),context.DeadlineExceeded){t.Fatal("timeout")}""",
        "",
    )
    yield (
        "locked_log",
        "Zero-value Log with Add(x int) and Values() []int. Concurrent calls must be safe and snapshots detached.",
        "sync slices",
        "type Log struct{mu sync.Mutex;v []int};func(l *Log)Add(x int){l.mu.Lock();defer l.mu.Unlock();if y,ok:=convert(x);ok{l.v=append(l.v,y)}};func(l *Log)Values()[]int{l.mu.Lock();defer l.mu.Unlock();return slices.Clone(l.v)}",
        "sync",
        """var l Log;var wg sync.WaitGroup;wg.Add(1);go func(){defer wg.Done();for range 100{l.Values()}}()
for _,x:=range xs{l.Add(x)};wg.Wait();a:=l.Values();check(a);if len(a)>0{a[0]++};check(l.Values())""",
        "",
    )
    yield (
        "generic_slice",
        "Transform[T ~int | ~int64](xs []T) []T must preserve named types.",
        "",
        "func Transform[T ~int|~int64](xs []T)[]T{var v []T;for _,x:=range xs{if y,ok:=convert(int(x));ok{v=append(v,T(y))}};return v}",
        "",
        "type Reading int64;var a []Reading;for _,x:=range xs{a=append(a,Reading(x))};var b []Reading=Transform(a);var v []int;for _,x:=range b{v=append(v,int(x))};check(v);check(Transform(xs))",
        "",
    )
    yield (
        "iterator",
        "Stream(src iter.Seq[int]) iter.Seq[int] must be lazy and honor early stop.",
        "iter",
        "func Stream(src iter.Seq[int])iter.Seq[int]{return func(yield func(int)bool){for x:=range src{if y,ok:=convert(x);ok&&!yield(y){return}}}}",
        "",
        "n:=0;seq:=Stream(func(y func(int)bool){for _,x:=range xs{n++;if !y(x){return}}});if n!=0{t.Fatal(n)};check(slices.Collect(seq));for range seq{break}",
        "",
    )
    yield (
        "sink_interface",
        "Define Sink interface with Put(int) error. PushReadings(s Sink,xs []int) error stops on first error and wraps it with the original input index.",
        "fmt",
        'type Sink interface{Put(int)error};func PushReadings(s Sink,xs []int)error{for i,x:=range xs{if y,ok:=convert(x);ok{if e:=s.Put(y);e!=nil{return fmt.Errorf("at %d: %w",i,e)}}};return nil}',
        "errors",
        """var got []int;must(PushReadings(probe(func(x int)error{got=append(got,x);return nil}),xs));check(got)
bad:=errors.New("broken");n:=0;if len(want)>0{e:=PushReadings(probe(func(int)error{n++;return bad}),xs);if n!=1||!errors.Is(e,bad)||e==bad{t.Fatal(e)}}""",
        "type probe func(int)error;func(p probe)Put(x int)error{return p(x)}",
    )
    yield (
        "typed_failure",
        "Parse(xs []string) ([]int,error) parses decimal before filtering. On first invalid input return nil and *FieldError with Index int and Unwrap revealing *strconv.NumError via errors.As.",
        "strconv fmt",
        "type FieldError struct{Index int;Err error};func(f *FieldError)Error()string{return fmt.Sprint(f.Index,f.Err)};func(f *FieldError)Unwrap()error{return f.Err};func Parse(xs []string)([]int,error){var v []int;for i,s:=range xs{x,e:=strconv.Atoi(s);if e!=nil{return nil,&FieldError{i,e}};PROJECT};return v,nil}",
        "strconv errors",
        """var a []string;for _,x:=range xs{a=append(a,strconv.Itoa(x))};b,e:=Parse(a);must(e);check(b)
b,e=Parse(append(a,"!"));var f *FieldError;var n *strconv.NumError;if b!=nil||!errors.As(e,&f)||f.Index!=len(a)||!errors.As(e,&n){t.Fatal(e)}""",
        "",
    )
    yield (
        "reader_lines",
        "Read(r io.Reader) ([]int,error) scans decimal lines (last newline optional), returning errors for malformed input or read failure.",
        "bufio io strconv",
        "func Read(r io.Reader)([]int,error){s:=bufio.NewScanner(r);var v []int;for s.Scan(){x,e:=strconv.Atoi(s.Text());if e!=nil{return nil,e};PROJECT};return v,s.Err()}",
        "strings fmt testing/iotest errors",
        """var a []string;for _,x:=range xs{a=append(a,fmt.Sprint(x))};v,e:=Read(iotest.OneByteReader(strings.NewReader(strings.Join(a,"\\n"))));must(e);check(v)
if _,e:=Read(strings.NewReader("bad"));e==nil{t.Fatal("syntax")};if _,e:=Read(iotest.ErrReader(errors.New("io")));e==nil{t.Fatal("read")}""",
        "",
    )
    yield (
        "writer_lines",
        "WriteReadings(w io.Writer,xs []int) error streams one decimal result per line with LF. Propagate write errors.",
        "io fmt",
        "func WriteReadings(w io.Writer,xs []int)error{for _,x:=range xs{if y,ok:=convert(x);ok{if _,e:=fmt.Fprintln(w,y);e!=nil{return e}}};return nil}",
        "bytes fmt io",
        'var a,b bytes.Buffer;must(WriteReadings(&a,xs));for _,y:=range want{fmt.Fprintln(&b,y)};if a.String()!=b.String(){t.Fatal(a.String())};if len(want)>0&&WriteReadings(io.MultiWriter(failing{}),xs)==nil{t.Fatal("write")}',
        "type failing struct{};func(failing)Write([]byte)(int,error){return 0,io.ErrClosedPipe}",
    )
    yield (
        "http_middleware",
        "Wrap(next http.Handler) http.Handler parses repeated decimal n query parameters. Set response header X-Values to comma-separated results before delegating. Invalid integer means 400 without delegation.",
        "net/http strconv strings",
        'func Wrap(next http.Handler)http.Handler{return http.HandlerFunc(func(w http.ResponseWriter,r *http.Request){var a []string;for _,s:=range r.URL.Query()["n"]{x,e:=strconv.Atoi(s);if e!=nil{w.WriteHeader(400);return};if y,ok:=convert(x);ok{a=append(a,strconv.Itoa(y))}};w.Header().Set("X-Values",strings.Join(a,","));next.ServeHTTP(w,r)})}',
        "net/http net/http/httptest strings strconv net/url",
        """q:=url.Values{};for _,x:=range xs{q.Add("n",strconv.Itoa(x))};var a []string;for _,y:=range want{a=append(a,strconv.Itoa(y))}
calls:=0;h:=Wrap(http.HandlerFunc(func(w http.ResponseWriter,r *http.Request){calls++;w.WriteHeader(202)}))
w:=httptest.NewRecorder();h.ServeHTTP(w,httptest.NewRequest("GET","/?"+q.Encode(),nil));if w.Code!=202||w.Result().Header.Get("X-Values")!=strings.Join(a,","){t.Fatal(w)}
w=httptest.NewRecorder();h.ServeHTTP(w,httptest.NewRequest("GET","/?n=x",nil));if calls!=1||w.Code!=400{t.Fatal(w)}""",
        "",
    )
    yield (
        "json_array",
        "DecodeReadings(data []byte) ([]int,error) accepts JSON arrays of integers. Reject malformed or trailing data.",
        "encoding/json",
        "func DecodeReadings(data []byte)([]int,error){var xs,v []int;if e:=json.Unmarshal(data,&xs);e!=nil{return nil,e};for _,x:=range xs{PROJECT};return v,nil}",
        "encoding/json",
        'b,e:=json.Marshal(xs);must(e);v,e:=DecodeReadings(b);must(e);check(v);if _,e:=DecodeReadings(append(b,49));e==nil{t.Fatal("trailing")}',
        "",
    )
    yield (
        "csv_column",
        "Column(r io.Reader) ([]int,error) parses two-column CSV without header, taking decimal second fields. Reject wrong widths, bad numbers and CSV errors.",
        "io encoding/csv strconv",
        "func Column(r io.Reader)([]int,error){c:=csv.NewReader(r);c.FieldsPerRecord=2;var v []int;for{row,e:=c.Read();if e==io.EOF{return v,nil};if e!=nil{return nil,e};x,e:=strconv.Atoi(row[1]);if e!=nil{return nil,e};PROJECT}}",
        "strings fmt",
        r"""var b strings.Builder;for _,x:=range xs{fmt.Fprintf(&b,"\"a,b\",%d\n",x)};v,e:=Column(strings.NewReader(b.String()));must(e);check(v);for _,s:=range []string{"a","a,b","a,1,2"}{if _,e:=Column(strings.NewReader(s));e==nil{t.Fatal(s)}}""",
        "",
    )
    yield (
        "binary_frames",
        "Unpack(data []byte) ([]int,error) reads packed signed little-endian int16 values. Reject truncated frames.",
        "encoding/binary errors",
        'func Unpack(data []byte)([]int,error){if len(data)%2!=0{return nil,errors.New("short")};var v []int;for len(data)>0{x:=int(int16(binary.LittleEndian.Uint16(data)));data=data[2:];PROJECT};return v,nil}',
        "encoding/binary",
        'var b []byte;for _,x:=range xs{b=binary.LittleEndian.AppendUint16(b,uint16(x))};v,e:=Unpack(b);must(e);check(v);if _,e:=Unpack(append(b,0));e==nil{t.Fatal("short")}',
        "",
    )
    yield (
        "linked_queue",
        "Queue(xs []int) *list.List stores results front to back as int values using container/list.",
        "container/list",
        "func Queue(xs []int)*list.List{l:=list.New();for _,x:=range xs{if y,ok:=convert(x);ok{l.PushBack(y)}};return l}",
        "",
        "var a []int;for p:=Queue(xs).Front();p!=nil;p=p.Next(){a=append(a,p.Value.(int))};check(a)",
        "",
    )
    yield (
        "pointer_option",
        "Present(xs []*int) []int skips nil pointers before applying the policy.",
        "",
        "func Present(xs []*int)[]int{var v []int;for _,p:=range xs{if p!=nil{x:=*p;PROJECT}};return v}",
        "",
        "var a []*int;for i:=range xs{a=append(a,nil,&xs[i])};check(Present(a))",
        "",
    )
    yield (
        "sparse_keys",
        "Ordered(m map[int]int) []int processes values by ascending key.",
        "maps slices",
        "func Ordered(m map[int]int)[]int{var v []int;for _,k:=range slices.Sorted(maps.Keys(m)){x:=m[k];PROJECT};return v}",
        "",
        "m:=map[int]int{};for i,x:=range xs{m[3*i-10]=x};check(Ordered(m))",
        "",
    )
    yield (
        "repair_receiver",
        "Repair solution.go to satisfy Decoder. A zero-value Batch stores results across Feed calls. Return only the replacement solution.go. Broken file:\npackage telemetry\ntype Batch struct{}\nfunc(Batch) Feed(int){}\nfunc(Batch) Results() []int{return nil}",
        "",
        "type Batch struct{v []int};func(b *Batch)Feed(x int){if y,ok:=convert(x);ok{b.v=append(b.v,y)}};func(b *Batch)Results()[]int{return b.v}",
        "",
        "var b Batch;for _,x:=range xs{b.Feed(x)};check(b.Results())",
        "type Decoder interface{Feed(int);Results()[]int};var _ Decoder=(*Batch)(nil)",
    )
    yield (
        "repair_bridge",
        "Fix the cross-file type mismatch and implement the policy. Return only the replacement solution.go. Broken file:\npackage telemetry\nfunc ApplyBatch(xs []int) []int{return xs}",
        "",
        "func ApplyBatch(xs []Sample)[]int{var v []int;for _,s:=range xs{x:=int(s);PROJECT};return v}",
        "",
        "var a []Sample;for _,x:=range xs{a=append(a,Sample(x))};check(RunBatch(a))",
        "type Sample int;func RunBatch(xs []Sample)[]int{return ApplyBatch(xs)}",
    )


# Held-out wire formats use text inputs, independent of the integer task generator.
def held_out():
    import base64
    import hashlib
    import urllib.parse
    import zlib

    formats = [
        (
            "base32",
            "RFC4648 base32 with padding",
            "encoding/base32",
            "base32.StdEncoding.EncodeToString([]byte(s))",
            lambda b: base64.b32encode(b).decode(),
        ),
        (
            "base64url",
            "unpadded URL-safe base64",
            "encoding/base64",
            "base64.RawURLEncoding.EncodeToString([]byte(s))",
            lambda b: base64.urlsafe_b64encode(b).decode().rstrip("="),
        ),
        (
            "hex_dump",
            "lowercase hexadecimal",
            "encoding/hex",
            "hex.EncodeToString([]byte(s))",
            bytes.hex,
        ),
        (
            "query_escape",
            "URL query escaping (space becomes +)",
            "net/url",
            "url.QueryEscape(s)",
            urllib.parse.quote_plus,
        ),
        (
            "crc32",
            "IEEE CRC32 as unsigned decimal",
            "hash/crc32 fmt",
            "fmt.Sprint(crc32.ChecksumIEEE([]byte(s)))",
            lambda b: str(zlib.crc32(b)),
        ),
        (
            "adler",
            "Adler32 as eight lowercase hex digits",
            "hash/adler32 fmt",
            'fmt.Sprintf("%08x",adler32.Checksum([]byte(s)))',
            lambda b: f"{zlib.adler32(b):08x}",
        ),
        (
            "sha_digest",
            "SHA256 as lowercase hexadecimal",
            "crypto/sha256 fmt",
            'fmt.Sprintf("%x",sha256.Sum256([]byte(s)))',
            lambda b: hashlib.sha256(b).hexdigest(),
        ),
        (
            "unicode_count",
            "decimal Unicode code point count",
            "unicode/utf8 strconv",
            "strconv.Itoa(utf8.RuneCountInString(s))",
            lambda b: str(len(b.decode())),
        ),
        (
            "json_string",
            "JSON string literal with HTML escaping disabled (no newline)",
            "encoding/json strings",
            "quote(s)",
            lambda b: json.dumps(b.decode(), ensure_ascii=False),
        ),
        (
            "html_escape",
            "HTML escaping per html.EscapeString",
            "html",
            "html.EscapeString(s)",
            lambda b: (
                b.decode()
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace('"', "&#34;")
                .replace("'", "&#39;")
            ),
        ),
    ]
    policies = [
        ("trim surrounding whitespace", "strings.TrimSpace(s)", str.strip),
        (
            "replace each slash with a space",
            'strings.ReplaceAll(s,"/"," ")',
            lambda s: s.replace("/", " "),
        ),
        (
            "remove all ASCII digits",
            "strings.Map(func(r rune)rune{if r>=48&&r<=57{return -1};return r},s)",
            lambda s: "".join(c for c in s if c not in "0123456789"),
        ),
        (
            "collapse whitespace runs to single spaces, trimming ends",
            'strings.Join(strings.Fields(s)," ")',
            lambda s: " ".join(s.split()),
        ),
    ]
    layouts = [
        ("join with LF", 'strings.Join(a,"\\n")', lambda a: "\n".join(a)),
        (
            "concatenate in reverse item order",
            "reverse(a)",
            lambda a: "".join(reversed(a)),
        ),
        (
            "sort lexicographically and join with commas",
            "ordered(a)",
            lambda a: ",".join(sorted(a)),
        ),
        (
            "keep first occurrences only and join with pipes",
            "unique(a)",
            lambda a: "|".join(dict.fromkeys(a)),
        ),
    ]
    for name, desc, imports, expr, oracle in formats:
        for i, ((rule, step, clean), (layout, end, join)) in enumerate(
            itertools.product(policies, layouts)
        ):
            prompt = (
                f"Implement Render(items []string) string. For each valid UTF-8 item, {rule}. "
                f"Then {layout}. Encode the resulting string's UTF-8 bytes using {desc}. "
                "Keep the input unchanged. An empty list produces the encoding of empty text."
            )
            extra = ""
            if expr == "quote(s)":
                extra += 'func quote(s string)string{var b strings.Builder;e:=json.NewEncoder(&b);e.SetEscapeHTML(false);e.Encode(s);return strings.TrimSuffix(b.String(),"\\n")}\n'
            libs = set(imports.split()) | {"strings"}
            if end == "reverse(a)":
                libs.add("slices")
                extra += 'func reverse(a []string)string{slices.Reverse(a);return strings.Join(a,"")}\n'
            if end == "ordered(a)":
                libs.add("slices")
                extra += 'func ordered(a []string)string{slices.Sort(a);return strings.Join(a,",")}\n'
            if end == "unique(a)":
                extra += 'func unique(a []string)string{seen:=map[string]bool{};var u []string;for _,x:=range a{if !seen[x]{seen[x]=true;u=append(u,x)}};return strings.Join(u,"|")}\n'
            code = (
                extra
                + f"func Render(items []string)string{{var a []string;for _,s:=range items{{a=append(a,{step})}};s:={end};return {expr}}}"
            )
            cases = []
            for items in [
                [],
                [""],
                [" b  1/", "a", " b  1/", "é😀", "<>&'\"", "\t"],
                ["/", "09", "/", "Z\n A", ""],
            ]:
                expected = oracle(join([clean(s) for s in items]).encode())
                values = ",".join(json.dumps(x, ensure_ascii=False) for x in items)
                cases.append(
                    "{a:=[]string{"
                    + values
                    + "};before:=slices.Clone(a);if got:=Render(a);got!="
                    + json.dumps(expected, ensure_ascii=False)
                    + "||!slices.Equal(a,before){t.Fatal(got)}}"
                )
            yield Problem(
                name,
                "val",
                i,
                prompt,
                source(" ".join(sorted(libs)), code),
                source(
                    "testing slices",
                    "func TestPolicy(t *testing.T){\n" + "\n".join(cases) + "\n}",
                ),
            )


def build(
    group,
    family,
    i,
    policy,
    contract,
    libs,
    code,
    testlibs,
    exercise,
    oracle,
    companion="",
):
    (restriction, cond, keep), (action, expr, project) = policy
    prompt = (
        f"Process integer readings in arrival order. Keep only inputs that are {restriction}. "
        f"For each retained reading, {action}. Inputs lie in [-100,100]. "
        "Do not mutate input data. Nil and empty slices are equivalent.\n" + contract
    )
    support = ""
    fixtures = ""
    if family.startswith("repair_"):
        support = source("", companion)
        prompt += "\nUnchanged api.go:\n" + support
    else:
        fixtures = companion
    helper = f"func convert(x int)(int,bool){{if !({cond}){{return 0,false}};return {expr},true}}"
    code = code.replace("PROJECT", "if y,ok:=convert(x);ok{v=append(v,y)}")
    cases = []
    for xs in SAMPLES:
        want = oracle([project(x) for x in xs if keep(x)])
        cases.append("{" + literal(xs) + "," + literal(want) + "},")
    test = (
        fixtures
        + """
func TestPolicy(t *testing.T){
must:=func(e error){t.Helper();if e!=nil{t.Fatal(e)}};_ = must
for _,tc:=range []struct{input,expected []int}{
"""
        + "\n".join(cases)
        + """
}{
xs,want:=tc.input,tc.expected
before:=slices.Clone(xs)
check:=func(got []int){t.Helper();if !slices.Equal(got,want){t.Fatalf("input %v: got %v want %v",xs,got,want)}};_ = check
"""
        + exercise
        + """
if !slices.Equal(xs,before){t.Fatal("input changed")}
}
}"""
    )
    return Problem(
        family,
        group,
        i,
        prompt,
        source(libs, helper + "\n" + code),
        source("testing slices " + testlibs, test),
        support,
    )


def problems():
    for i, policy in enumerate(itertools.product(FILTERS[:4], MAPS)):
        for family, rule, libs, body, oracle in OPS:
            yield build(
                "stock",
                family,
                i,
                policy,
                "Implement Analyze(xs []int) []int. After projection, " + rule + ".",
                libs,
                "func Analyze(xs []int)[]int{var v,out []int;for _,x:=range xs{PROJECT};"
                + body
                + ";return out}",
                "",
                "check(Analyze(xs))",
                oracle,
            )
        for args in adapters():
            yield build("stock", args[0], i, policy, *args[1:-1], lambda v: v, args[-1])
    for family, metric, body, oracle in HARD:
        for i, policy in enumerate(itertools.product(FILTERS, MAPS[1:5])):
            size = 3 + i % 5
            contract = (
                f"Implement a zero-value, concurrency-safe Monitor with Feed(xs []int) and Readout() []int. "
                f"Append a statistic for every retained reading using the last {size} projected readings "
                f"(or all available), including across calls. Compute the {metric}. "
                "Feed batches atomically. Readout returns detached complete history."
            )
            code = """func statistic(q []int)int{z:=0;BODY;return z}
type Monitor struct{mu sync.RWMutex;window,history []int}
func(m *Monitor)Readout()[]int{m.mu.RLock();defer m.mu.RUnlock();return slices.Clone(m.history)}
func(m *Monitor)Feed(xs []int){m.mu.Lock();defer m.mu.Unlock()
for _,raw:=range xs{y,ok:=convert(raw);if !ok{continue}
m.window=append(m.window,y);if len(m.window)>SIZE{m.window=m.window[1:]}
m.history=append(m.history,statistic(m.window))}}""".replace("SIZE", str(size)).replace(
                "BODY", body
            )
            exercise = """var m Monitor;var wg sync.WaitGroup
n:=len(xs)/2;m.Feed(xs[:n]);initial:=len(m.Readout())
wg.Add(1);go func(){defer wg.Done();for range 100{a:=m.Readout();if len(a)!=initial&&len(a)!=len(want){t.Error("partial batch")}}}()
m.Feed(xs[n:]);wg.Wait();a:=m.Readout();check(a);if len(a)>0{a[0]++};check(m.Readout())"""
            yield build(
                "hard",
                family,
                i,
                policy,
                contract,
                "sync slices",
                code,
                "sync",
                exercise,
                lambda v, oracle=oracle, size=size: [
                    oracle(v[max(0, j - size) : j]) for j in range(1, len(v) + 1)
                ],
            )
    yield from held_out()


def format_references(tasks):
    """One gofmt process with file boundaries. Never applied to model output."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        paths = [Path(d) / (p.key + ".go") for p in tasks]
        for p, path in zip(tasks, paths):
            path.write_text(p.answer)
        for i in range(0, len(paths), 100):
            subprocess.run(["gofmt", "-w", *paths[i : i + 100]], check=True)
        return {p.key: path.read_text() for p, path in zip(tasks, paths)}
