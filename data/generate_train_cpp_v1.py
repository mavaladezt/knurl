"""Generate and verify the disjoint C++20 training sets."""

from __future__ import annotations

import re
from collections import Counter

if __package__:
    from . import generate_eval_cpp_v1 as suite
else:
    import generate_eval_cpp_v1 as suite

OWN, MEM, TPL, STL, SYNC = suite.CATEGORIES
TRAIN = ("train_cpp_v1_single.jsonl", "train_cpp_v1_multifile.jsonl")


def build():
    single, multi = [], []

    def add(category, name, description, code, test, header=""):
        # $ selects the payload type, @ a contract parameter, NEXT its successor.
        for i in range(20):
            typ = ("int", "long", "long long", "unsigned")[i % 4]

            def expand(s):
                return s.replace("$", typ).replace("@", str(i+3)).replace("NEXT", str(i+4))

            row = suite.task(category, name, expand(description), expand(code),
                             expand(test), header=expand(header), variant=i+1)
            (multi if header else single).append(row)

    add(OWN, "refund", "Refund @ credits on scope exit.",
        "struct Refund { $& credits; ~Refund() { credits «+=¦-=» @; } };",
        "$ c=30; { Refund r{c}; } assert(c==30+@);")
    add(OWN, "dispose", "Invoke the custom deleter with a charge of @.",
        """struct Dispose {
    $& cost;
    void operator()($* p) const { cost += «@¦NEXT»; delete p; }
};""", "$ n=0; { std::unique_ptr<$,Dispose> p(new $(2), Dispose{n}); } assert(n==@);")
    add(OWN, "pool", "Keep @ distinct owned blocks initialized to their slot numbers.",
        """auto pool() {
    std::vector<std::unique_ptr<$>> blocks;
    for (unsigned i=0; i«<¦<=»@; ++i) blocks.push_back(std::make_unique<$>(i));
    return blocks;
}""", "auto v=pool(); assert(v.size()==@ && *v.back()==@-1 && v[0]!=v[1]);")
    add(OWN, "cancel", "Cancel the pending scope charge of @ when dismissed.",
        """struct Charge {
    $& bill;
    bool pending=true;
    void dismiss() { pending=«false¦true»; }
    ~Charge() { if (pending) bill+=@; }
};""", "$ b=0; { Charge a{b}, c{b}; a.dismiss(); } assert(b==@);")
    add(OWN, "pin", "Keep the supplied object alive when its value reaches @.",
        """auto pin(std::shared_ptr<$> p) {
    return *p «>=¦>» @ ? p : std::shared_ptr<$>{};
}""", "auto p=std::make_shared<$>(@); auto q=pin(p); assert(q==p && p.use_count()==2); assert(!pin(std::make_shared<$>(1)));")
    add(OWN, "rotate_owner", "Swap both owners if the left payload is below @.",
        """void rotate_owner(std::unique_ptr<$>& a,std::unique_ptr<$>& b) {
    if (*a < @) «a.swap(b)¦a=std::move(b)»;
}""", "auto a=std::make_unique<$>(1), b=std::make_unique<$>(@); rotate_owner(a,b); assert(a && b && *a==@ && *b==1);")
    add(OWN, "rollback", "Temporarily set the value to @ and restore it on destruction.",
        """struct Rollback {
    $& slot;
    $ saved;
    explicit Rollback($& s):slot(s),saved(«s¦@») { slot=@; }
    ~Rollback() { slot=saved; }
};""", "$ x=1; { Rollback r(x); assert(x==@); } assert(x==1);")
    add(OWN, "evict", "Release the owner's allocation when its payload exceeds @.",
        "void evict(std::unique_ptr<$>& p) { if (*p «>¦<» @) p.reset(); }",
        "auto p=std::make_unique<$>(NEXT); evict(p); assert(!p);")
    add(OWN, "clone_list", "Clone @ values into independently owned storage.",
        """auto clone_list(const std::shared_ptr<std::vector<$>>& p) {
    auto q=«std::make_shared<std::vector<$>>(*p)¦p»;
    q->resize(@);
    return q;
}""", "auto p=std::make_shared<std::vector<$>>(@,2); auto q=clone_list(p); q->front()=5; assert(q->size()==@ && p->front()==2);")
    add(OWN, "renew", "Create a fresh @ payload only for an expired observer.",
        """auto renew(std::weak_ptr<$> w) {
    auto p=w.lock();
    return «p¦!p» ? p : std::make_shared<$>(@);
}""", "auto p=renew({}); assert(p && *p==@ && renew(p)==p);")

    add(MEM, "stride", "Read every @th element starting at zero without crossing the span.",
        """$ stride(std::span<const $> s) {
    $ sum=0;
    for (std::size_t i=0; i«<¦<=»s.size(); i+=@) sum+=s[i];
    return sum;
}""", "auto a=std::make_unique<$[]>(@); a[0]=7; assert(stride({a.get(),@})==7);")
    add(MEM, "ring", "Wrap writes into a ring of @ slots.",
        "void ring(std::array<$,@>& a,std::size_t i,$ x) { a[«i % @¦i»]=x; }",
        "std::array<$,@> a{}; ring(a,NEXT,7); assert(a[1]==7);")
    add(MEM, "clip_write", "Reject writes outside a fixed @ element span.",
        """bool clip_write(std::span<$,@> s,std::size_t i) {
    if (i «>=¦>» @) return false;
    s[i]=1;
    return true;
}""", "$ a[@]{}; assert(clip_write(a,1) && !clip_write(a,@));")
    add(MEM, "pad", "Ensure @ writable elements before filling.",
        """void pad(std::vector<$>& v) {
    v.«resize¦reserve»(@);
    for ($& x:v) x=7;
}""", "std::vector<$> v; pad(v); assert(v.size()==@ && v.back()==7);")
    add(MEM, "cstring", "Copy @ characters and terminate the buffer.",
        """auto copy_text(std::string_view s) {
    auto p=std::make_unique<char[]>(@«+1¦»);
    s.copy(p.get(),@);
    p[@]=0;
    return p;
}""", "std::string s(@,'x'); auto p=copy_text(s); assert(s==p.get());")
    add(MEM, "reverse_read", "Index @ elements from the right with zero-based offsets.",
        "$ reverse_read(const std::array<$,@>& a,std::size_t i) { return a[@-i«-1¦»]; }",
        "std::array<$,@> a{}; a.back()=4; assert(reverse_read(a,0)==4);")
    add(MEM, "widen", "Compute @ times a signed 32-bit input in 64 bits.",
        "long long widen(int x) { const «long long¦int» multiplier=@; return multiplier*x; }",
        "assert(widen(1500000000)==1500000000LL*@);")
    add(MEM, "scan_limit", "Scan at most @ entries, stopping at a zero or the end.",
        """std::size_t scan_limit(std::span<const $> a) {
    std::size_t i=0;
    while (i<@ && «i<a.size() && ¦»a[i]!=0) ++i;
    return i;
}""", "assert(scan_limit({})==0); $ a[]{1,0}; assert(scan_limit(a)==1);")
    add(MEM, "init_bytes", "Zero-initialize all @ elements before incrementing the first.",
        """auto init_bytes() {
    std::array<$,@> a{};
    a.fill(«0¦1»);
    ++a.front();
    return a;
}""", "auto a=init_bytes(); assert(a.front()==1 && a.back()==0);")
    add(MEM, "row_copy", "Copy @ entries to the right by one, preserving overlapping data.",
        """void row_copy(std::array<$,NEXT>& a) {
    std::«copy_backward(a.begin(),a.end()-1,a.end())¦copy(a.begin(),a.end()-1,a.begin())»;
}""", "std::array<$,NEXT> a{}; a[0]=7; row_copy(a); assert(a[1]==7);")

    add(TPL, "extent", "Accept arrays with at least @ elements.",
        "template<class T,std::size_t N> requires (N «>=¦>» @) constexpr T extent(const std::array<T,N>& a) { return a[@-1]; }",
        "std::array<$,@> a{}; a.back()=9; assert(extent(a)==9);")
    add(TPL, "factor", "Default the multiplier template parameter to @.",
        "template<int N=«@¦@+1»,class T> constexpr T factor(T x) { return x*N; }",
        "constexpr $ x=2; static_assert(factor(x)==2*@ && factor<3>(x)==6);")
    add(TPL, "capacity", "Require a static capacity of exactly @.",
        "template<class T> concept Capacity = requires { requires T::capacity «==¦!=» @; };",
        "struct A { enum { capacity=@ }; }; struct B { enum { capacity=1 }; }; static_assert(Capacity<A> && !Capacity<B>);")
    add(TPL, "arity", "Allow packs of up to @ arguments, including empty packs.",
        "template<class... T> requires (sizeof...(T) «<=¦>=» @) constexpr auto arity(T...) { return sizeof...(T); }",
        "static_assert(arity()==0 && arity(1,2)==2);")
    add(TPL, "storage", "Specialize the @ slot storage for $.",
        """template<class T> struct Storage { T values[1]; };
template<> struct Storage<«$¦double»> { $ values[@]; };""",
        "static_assert(sizeof(Storage<$>)==@*sizeof($));")
    add(TPL, "ratio", "Compute the compile-time fraction of @ in floating point.",
        "template<int N> constexpr double ratio = «1.0*¦»N/@;",
        "static_assert(ratio<1> == 1.0/@ && ratio<@> == 1.0);")
    add(TPL, "invoke", "Call the dependent member template with @ as its argument.",
        "struct Slots { template<int N> constexpr int slot_value() const { return N; } };\ntemplate<class F> auto invoke_slot(F f) { return f.«template ¦»slot_value<@>(); }",
        "assert(invoke_slot(Slots{})==@);")
    add(TPL, "product", "Multiply the pack with initial factor @.",
        "template<class... T> constexpr auto product(T... x) { return static_cast<long long>((@ «* ... *¦+ ... +» x)); }",
        "static_assert(product()==@ && product(2,3)==6*@);")
    add(TPL, "tag_type", "Select the nested type for tag @.",
        """template<int N> struct Tag { using type=double; };
template<> struct Tag<@> { using type=$; };
template<int N> using Tagged=typename Tag<«N¦0»>::type;""",
        "static_assert(std::is_same_v<Tagged<@>,$> && std::is_same_v<Tagged<0>,double>);")
    add(TPL, "limit", "Require the compile-time limit to be strictly below @.",
        "template<int N> concept Within = (N «<¦<=» @);",
        "static_assert(Within<1> && !Within<@>);")

    add(STL, "running", "Compute inclusive prefix sums with initial offset @.",
        """auto running(std::vector<$> v) {
    if (!v.empty()) v.front()+=@;
    std::«partial_sum¦adjacent_difference»(v.begin(),v.end(),v.begin());
    return v;
}""", "auto v=running({1,2,3}); assert(v[0]==@+1 && v[2]==@+6);")
    add(STL, "pivot", "Rotate a vector of at least @ entries left by @.",
        "void pivot(std::vector<$>& v) { std::rotate(v.begin(),v.begin()+@«¦-1»,v.end()); }",
        "std::vector<$> v(NEXT); v.back()=9; pivot(v); assert(v.front()==9);")
    add(STL, "below", "Count elements strictly below @.",
        "auto below(std::span<const $> v) { return std::ranges::count_if(v,[]($ x){ return x «<¦<=» @; }); }",
        "$ a[]{1,@,NEXT}; assert(below(a)==1);")
    add(STL, "offsets", "Provide a lazy view adding @ to each element.",
        "auto offsets(std::span<$> s) { return s | std::views::transform([]($ x){ return x «+¦*» @; }); }",
        "$ a[]{1,2}; auto v=offsets(a); a[0]=3; assert(v[0]==3+@ && v[1]==2+@);")
    add(STL, "sequence", "Generate integers from @ through twice @ inclusive.",
        "auto sequence() { return std::views::iota(@,2*@«+1¦»); }",
        "auto r=sequence(); assert(r.size()==NEXT && r.back()==2*@);")
    add(STL, "bracket", "Clamp each value into [1,@].",
        "void bracket(std::vector<$>& v) { for (auto& x:v) x=std::clamp<$>(x,1,«@¦NEXT»); }",
        "std::vector<$> v{0,2,NEXT}; bracket(v); assert(v.front()==1 && v.back()==@);")
    add(STL, "dot", "Return the dot product of two @-element arrays.",
        "using Samples=std::array<$,@>;\nauto dot(const Samples& a,const Samples& b) { return std::inner_product(a.begin(),a.end()«¦-1»,b.begin(),0LL); }",
        "Samples a{}, b{}; a.fill(2); b.fill(3); assert(dot(a,b)==6*@);")
    add(STL, "universal", "Require all entries to be at least @, including vacuous truth.",
        "bool universal(std::span<const $> v) { return std::ranges::«all_of¦any_of»(v,[]($ x){ return x>=@; }); }",
        "$ a[]{1,@}; assert(!universal(a) && universal({}));")
    add(STL, "cutoff", "Take the leading run strictly below @.",
        "auto cutoff(std::span<$> s) { return s | std::views::«take_while¦drop_while»([]($ x){ return x<@; }); }",
        "$ a[]{1,@,2}; auto v=cutoff(a); assert(std::ranges::distance(v)==1 && *v.begin()==1);")
    add(STL, "reverse_window", "Reverse only the first @ elements of a longer vector.",
        "void reverse_window(std::vector<$>& v) { std::reverse(v.begin(),v.begin()+«@¦@-1»); }",
        "std::vector<$> v(NEXT); v.front()=7; reverse_window(v); assert(v[@-1]==7 && v.back()==0);")

    add(SYNC, "toggle", "Toggle exactly the bits in mask @.",
        "void toggle(std::atomic<$>& f) { f.fetch_«xor¦or»(@); }",
        "std::atomic<$> f{@}; toggle(f); assert(f==0); toggle(f); assert(f==@);")
    add(SYNC, "retain", "Retain only the bits selected by mask @.",
        "$ retain(std::atomic<$>& f) { constexpr $ bits=@; return f.fetch_«and¦or»(bits); }",
        "std::atomic<$> f{63}; assert(retain(f)==63 && f==@);")
    add(SYNC, "atomic_slot", "Update the original aligned slot by @ using atomic_ref.",
        "void atomic_slot($«&¦» x) { std::atomic_ref<$> ref(x); ref.fetch_add(@); }",
        "alignas(std::atomic_ref<$>::required_alignment) $ x=1; atomic_slot(x); assert(x==NEXT);")
    add(SYNC, "reserve_units", "Reserve @ units if sufficient stock remains.",
        """bool reserve_units(std::atomic<$>& stock) {
    auto old=stock.load();
    while (old «>=¦>» @) {
        if (stock.compare_exchange_weak(old,old-@)) return true;
    }
    return false;
}""", "std::atomic<$> s{@}; assert(reserve_units(s) && s==0 && !reserve_units(s));")
    add(SYNC, "ceiling", "Raise an atomic floor to @ without decreasing larger values.",
        """void raise_floor(std::atomic<$>& x) {
    auto n=x.load();
    while (n «<¦>» @ && !x.compare_exchange_weak(n,@)) {}
}""", "std::atomic<$> x{1}; raise_floor(x); assert(x==@); x=NEXT; raise_floor(x); assert(x==NEXT);")
    add(SYNC, "workers", "Both workers must perform @ increments each.",
        """$ workers() {
    std::atomic<$> n{};
    auto work=[&n]{ for (int i=0;i«<¦<=»@;++i) ++n; };
    std::thread a(work), b(work);
    a.join();
    b.join();
    return n.load();
}""", "assert(workers()==2*@);")
    add(SYNC, "local_state", "Start each thread with an independent counter at @.",
        "$ local_state() { static «thread_local ¦»$ x=@; return x++; }",
        "assert(local_state()==@); $ y=0; std::thread t([&y]{ y=local_state(); }); t.join(); assert(y==@ && local_state()==NEXT);")
    add(SYNC, "once", "Charge @ once per flag, even on repeated calls.",
        "void once(std::once_flag& f,$& n) { std::call_once(f,[«&¦»n]() mutable { n+=@; }); }",
        "std::once_flag f; $ n=0; once(f,n); once(f,n); assert(n==@);")
    add(SYNC, "pair_lock", "Transfer @ under both mutexes without changing the total.",
        """struct Account { std::mutex m; $ amount{}; };
void transfer(Account& a,Account& b) {
    std::scoped_lock lock(a.m,b.m);
    a.amount-=@;
    b.amount«+=¦=»@;
}""", "Account a,b; a.amount=NEXT; b.amount=1; transfer(a,b); assert(a.amount==1 && b.amount==NEXT);")
    add(SYNC, "cas_result", "Report the observed old value when trying to replace @ with zero.",
        """$ observed(std::atomic<$>& n) {
    $ expected=@;
    n.compare_exchange_strong(expected,0);
    return «expected¦n.load()»;
}""", "std::atomic<$> n{@}; assert(observed(n)==@ && n==0); assert(observed(n)==0);")

    def project(category, name, description, header, code, test):
        add(category, name, description, code, test, header)

    project(OWN, "arena", "Allocate @ zeroed cells and expose the last one by reference.",
            "class Arena { std::unique_ptr<$[]> cells; public: Arena(); $& last(); };",
            """Arena::Arena():cells(std::make_unique<$[]>(@)) {}
$& Arena::last() { return cells[«@-1¦@»]; }""",
            "Arena a; assert(a.last()==0); a.last()=7; assert(a.last()==7);")
    project(OWN, "subscription", "Unsubscribe on destruction by reducing the count by @.",
            """struct Subscription {
    std::shared_ptr<$> count;
    explicit Subscription(std::shared_ptr<$>);
    Subscription(const Subscription&)=delete;
    Subscription& operator=(const Subscription&)=delete;
    ~Subscription();
};""",
            """Subscription::Subscription(std::shared_ptr<$> p):count(std::move(p)) { *count+=@; }
Subscription::~Subscription() { «*count-=@¦count.reset()»; }""",
            "auto p=std::make_shared<$>(1); { Subscription s(p); assert(*p==NEXT); } assert(*p==1);")
    project(OWN, "registry", "Retain a weak registration only for payloads at least @.",
            "class Registry { std::weak_ptr<$> entry; public: void bind(std::shared_ptr<$>); bool active() const; };",
            """void Registry::bind(std::shared_ptr<$> p) { if (*p «>=¦>» @) entry=p; else entry.reset(); }
bool Registry::active() const { return !entry.expired(); }""",
            "Registry r; { auto p=std::make_shared<$>(@); r.bind(p); assert(r.active()); } assert(!r.active());")
    project(MEM, "packet", "Copy at most @ available elements into a zero-padded packet.",
            "struct Packet { std::array<$,@> bytes{}; explicit Packet(std::span<const $>); };",
            """Packet::Packet(std::span<const $> s) {
    for (std::size_t i=0;i<std::«min¦max»(bytes.size(),s.size());++i) bytes[i]=s[i];
}""", "$ a[]{1,2}; Packet p(a); assert(p.bytes[1]==2 && p.bytes.back()==0);")
    project(MEM, "bucket", "Return an empty optional for indices outside [0,@).",
            "struct Bucket { $ data[@]{}; std::optional<$> probe(int) const; };",
            """std::optional<$> Bucket::probe(int i) const {
    if («i<0 || ¦»i>=@) return std::nullopt;
    return data[i];
}""", "Bucket b{}; assert(!b.probe(-1) && !b.probe(@) && b.probe(0)==0);")
    project(MEM, "bitmap", "Set the bit @ places above bit 32 using a 64-bit operand.",
            "struct Bitmap { unsigned long long bits{}; void mark(); bool marked() const; };",
            """void Bitmap::mark() { bits |= «1ULL¦1U» << (32+@); }
bool Bitmap::marked() const { return (bits >> (32+@))!=0; }""",
            "Bitmap b; assert(!b.marked()); b.mark(); assert(b.marked());")
    project(TPL, "polynomial", "Evaluate x squared plus @ via a template defined in the implementation.",
            "template<class T,int Bias> T polynomial(T);\n$ evaluate($);",
            """template<class T,int Bias> T polynomial(T x) { return x*x+Bias; }
$ evaluate($ x) { return polynomial<$,«@¦NEXT»>(x); }""",
            "assert(evaluate(2)==4+@ && evaluate(0)==@);")
    project(TPL, "policy", "Use the @-element policy specialization for $.",
            """template<class T> struct Policy { static constexpr int width=1; };
template<> struct Policy<«$¦float»> { static constexpr int width=@; };
int width_for_payload();""",
            "int width_for_payload() { return Policy<$>::width; }",
            "assert(width_for_payload()==@); static_assert(Policy<double>::width==1);")
    project(TPL, "adapter", "Adapt integral payloads by adding @.",
            """template<std::«integral¦floating_point» T> struct Adapter {
    static T apply(T x) { return x+@; }
};
$ adapt($);""",
            "$ adapt($ x) { return Adapter<$>::apply(x); }", "assert(adapt(1)==NEXT);")
    project(STL, "catalog", "Find the smallest sorted catalog entry strictly above @.",
            "struct Catalog { std::vector<$> entries; std::optional<$> next() const; };",
            """std::optional<$> Catalog::next() const {
    auto i=std::«upper_bound¦lower_bound»(entries.begin(),entries.end(),@);
    if (i==entries.end()) return std::nullopt;
    return *i;
}""", "Catalog c{{1,@,NEXT}}; assert(c.next()==NEXT); c.entries.clear(); assert(!c.next());")
    project(STL, "histogram", "Count occurrences of values no greater than @.",
            "using Histogram=std::map<$,int>;\nHistogram histogram(std::span<const $>);",
            """Histogram histogram(std::span<const $> s) {
    Histogram h;
    for (auto x:s) if (x<=@) «++h[x]¦h[x]=1»;
    return h;
}""", "$ a[]{@,@,NEXT}; auto h=histogram(a); assert(h.size()==1 && h.at(@)==2);")
    project(STL, "pipeline", "Skip @ inputs and double the remaining values.",
            "using Series=std::vector<$>;\nSeries pipeline(const Series&);",
            """Series pipeline(const Series& v) {
    Series out;
    for (auto x:v | std::views::«drop¦take»(@)) out.push_back(x*2);
    return out;
}""", "Series v(NEXT,3); auto r=pipeline(v); assert(r.size()==1 && r.front()==6);")
    project(SYNC, "batch", "Publish a batch of @ items and mark it ready using release/acquire.",
            "struct Batch { $ items{}; std::atomic<bool> ready{}; void produce(); $ poll() const; };",
            """void Batch::produce() { items=@; ready.store(«true¦false»,std::memory_order_release); }
$ Batch::poll() const { return ready.load(std::memory_order_acquire) ? items : 0; }""",
            "Batch b; assert(b.poll()==0); std::thread t([&b]{ b.produce(); }); t.join(); assert(b.poll()==@);")
    project(SYNC, "quota", "Allow exactly @ admissions under the mutex.",
            "class Quota { std::mutex guard; $ left=@; public: bool admit(); };",
            """bool Quota::admit() {
    std::lock_guard lock(guard);
    if (left==0) return false;
    «--¦++»left;
    return true;
}""", "Quota q; for (int i=0;i<@;++i) assert(q.admit()); assert(!q.admit());")
    project(SYNC, "latch", "Return true exactly on the final arrival of @ callers.",
            "struct Countdown { std::atomic<$> remaining{@}; bool arrive(); };",
            "bool Countdown::arrive() { return remaining.fetch_sub(1)==«1¦0»; }",
            "Countdown c; for (int i=1;i<@;++i) assert(!c.arrive()); assert(c.arrive());")
    return single, multi


def sources(row, reference):
    if "broken_files" in row:
        return tuple(row["reference_files" if reference else "broken_files"].values())
    return (row["reference_solution" if reference else "broken_code"],)


def fingerprints(src):
    # Compare translation units without include paths, formatting or literal values.
    body = re.sub(r"^#.*", "", src, flags=re.M)
    tokens = re.findall(r'\w+|::|->|&&|\|\||==|!=|<=|>=|\+\+|--|\S', body)
    keywords = set("auto bool char class concept const constexpr double else explicit false for if int long namespace new noexcept nullptr operator public requires return signed static struct template true typename unsigned using virtual void while".split())
    shape = tuple("_" if re.fullmatch(r"\w+", t) and t not in keywords else t
                  for t in tokens)
    # Declarations in these templates start at namespace or class scope.
    names = set(re.findall(r"\b(?:struct|class|concept|using)\s+(\w+)(?=\s*[={:;])", body))
    body = body.replace("decltype(auto)", "auto")
    names.update(re.findall(r"(?:^|[;{}:]|\btemplate<[^\n]+>)\s*(?:[\w:<>*& ,]+\s+|~)(\w+)\s*\(", body))
    return tuple(tokens), shape, names - keywords


def audit(single, multi):
    exact, shapes, names = set(), set(), set()
    for row in suite.build_single_candidates() + suite.build_multi_candidates():
        for reference in (False, True):
            for src in sources(row, reference):
                key, shape, api = fingerprints(src)
                exact.add(key)
                shapes.add(shape)
                names.update(api)
    seen = set()
    for rows, count in ((single, 50), (multi, 15)):
        families = Counter(r["family_id"] for r in rows)
        if len(families) != count or set(families.values()) != {20}:
            raise ValueError(families)
        if Counter(r["category"] for r in rows) != dict.fromkeys(suite.CATEGORIES, count*4):
            raise ValueError("Unbalanced categories")
        for row in rows:
            for reference in (False, True):
                project = []
                for src in sources(row, reference):
                    key, shape, api = fingerprints(src)
                    if key in exact or shape in shapes or names & api:
                        raise ValueError(f"Eval overlap {row['task_id']} {names & api}: {src}")
                    project.append(key)
                identity = tuple(project)
                if identity in seen:
                    raise ValueError(f"Duplicate source: {row['task_id']}")
                seen.add(identity)
        print(f"{len(rows)} tasks, {count} families x 20")
    print("Eval overlap: 0 exact, 0 skeleton, 0 API names")


if __name__ == "__main__":
    single, multi = build()
    audit(single, multi)
    suite.generate(single, multi, TRAIN)
