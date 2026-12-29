"""Generate locked C++20 repair suites. Run full verification on isolated Linux."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))
EVAL = ("eval_cpp_v1.jsonl", "eval_cpp_multifile_v1.jsonl")
OWN, MEM, TPL, STL, SYNC = CATEGORIES = (
    "raii_ownership", "ub_memory_safety", "templates_concepts",
    "ranges_views_stl", "concurrency_atomics",
)

# Each marked region holds the reference text followed by the fault.
EDIT = re.compile(r"«(.*?)¦(.*?)»", re.S)
HEADERS = {
    "memory": "unique_ptr shared_ptr weak_ptr make_unique make_shared",
    "utility": "move forward exchange pair swap as_const",
    "vector": "vector", "span": "span", "array": "array", "string": "string stoi",
    "string_view": "string_view", "optional": "optional nullopt make_optional",
    "variant": "variant visit get get_if holds_alternative",
    "algorithm": "stable_sort copy_backward copy partition_point all_of any_of none_of binary_search min_element max_element fill_n sort reverse count count_if find find_if min max clamp copy_if unique rotate lower_bound upper_bound equal_range transform remove_if equal",
    "numeric": "partial_sum adjacent_difference accumulate reduce iota inner_product",
    "concepts": "integral floating_point signed_integral unsigned_integral same_as convertible_to copy_constructible",
    "type_traits": "enable_if_t is_integral_v is_signed_v is_same_v remove_cvref_t is_pointer_v is_floating_point_v",
    "mutex": "once_flag call_once mutex scoped_lock lock_guard unique_lock", "atomic": "atomic atomic_flag atomic_ref",
    "thread": "thread jthread", "limits": "numeric_limits", "cstddef": "size_t",
    "ranges": "views ranges", "map": "map", "set": "set", "tuple": "tuple", "bit": "popcount", "functional": "plus multiplies",
}


def includes(code):
    names = set(re.findall(r"std::(?:ranges::)?(\w+)", code)) | set(re.findall(r"std::(\w+)", code))
    return "".join(f"#include <{h}>\n" for h, words in HEADERS.items()
                   if names.intersection(words.split()))


def task(category, name, description, code, test, *, header="", variant=None):
    train = variant is not None
    multi = bool(header)
    family = f"cpp_v1_{'mf' if multi else 'sf'}_{name}"
    stem = name if not train else f"{name}_{variant:02d}"
    path = stem + ".hpp" if multi else "solution.hpp"
    row = dict(task_id=family + (f"_t{variant:02d}" if train else ""),
               category=category, description=description, error_code="TEST",
               source=("parametric_train" if train else "curated_eval") +
                      ("_cpp_multifile_v1" if multi else "_cpp_v1"),
               compiler_error="", license="Apache-2.0",
               test_code=f'#include "{path}"\n#include <cassert>\n' + includes(test) +
                         "\nint main() {\n    " + test + "\n}\n")
    if train:
        row["family_id"] = family
    for broken in (False, True):
        def render(body):
            return EDIT.sub(lambda m: m[2 if broken else 1], body).strip() + "\n"

        body = render(code)
        prefix = "#pragma once\n" + includes(render(header) + render(code)) + "\n"
        if multi:
            row["test_path"] = "eval_tests.cpp"
            row["broken_files" if broken else "reference_files"] = {
                path: prefix + render(header),
                stem + ".cpp": f'#include "{path}"\n\n' + body,
            }
        else:
            row["broken_code" if broken else "reference_solution"] = prefix + body
    return row


def build_single_candidates():
    rows = []

    def add(name, description, code, test):
        rows.append(task(category, name, description, code, test))

    category = OWN
    add("handoff", "Pass exclusive ownership into the consumer.",
        """int consume(std::unique_ptr<int> p) { return *p; }
int handoff(int n) {
    auto p = std::make_unique<int>(n);
    return consume(«std::move(p)¦p»);
}""", "assert(handoff(17) == 17);")
    add("alias", "Share the original control block when exposing the second element.",
        """std::shared_ptr<int> second(std::shared_ptr<std::pair<int,int>> p) {
    return std::shared_ptr<int>(«p, ¦»&p->second);
}""", """auto p = std::make_shared<std::pair<int,int>>(3, 7);
    auto q = second(p);
    assert(p.use_count() == 2 && *q == 7);""")
    add("observer", "An observer must not extend the lifetime of its target.",
        """struct Observer {
    std::«weak_ptr¦shared_ptr»<int> target;
};""", "auto p = std::make_shared<int>(5); Observer o{p}; assert(o.target.lock() == p); assert(p.use_count() == 1);")
    add("parcel", "Implement independent deep copies and preserve move operations.",
        """struct Parcel {
    int* p;
    explicit Parcel(int n) : p(new int(n)) {}
    ~Parcel() { delete p; }
    Parcel(const Parcel& x) : p(«new int(*x.p)¦x.p») {}
    Parcel(Parcel&& x) noexcept : p(std::exchange(x.p, nullptr)) {}
    Parcel& operator=(const Parcel& x) { Parcel tmp(x); std::swap(tmp.p,p); return *this; }
    Parcel& operator=(Parcel&& x) noexcept { std::swap(p,x.p); return *this; }
};""", "Parcel a(4), b(a); *b.p = 9; assert(*a.p == 4); b = a; assert(b.p != a.p);")
    add("ticket", "Leave a moved ticket empty.",
        """struct Ticket {
    int id;
    explicit Ticket(int n) : id(n) {}
    Ticket(Ticket&& t) noexcept : id(«std::exchange(t.id, -1)¦t.id») {}
};""", "Ticket t(8), u(std::move(t)); assert(t.id == -1 && u.id == 8);")
    add("array_owner", "Match array allocation with array destruction.",
        "auto buffer(int n) { return std::unique_ptr<int«[]¦»>(new int[static_cast<std::size_t>(n)]{}); }",
        "auto b = buffer(6); assert(b[5] == 0);")
    add("polymorphic", "Destroy derived resources through the base pointer.",
        """struct Base { «virtual ¦»~Base() = default; };
struct Child : Base {
    int& count;
    explicit Child(int& n) : count(n) {}
    ~Child() «override¦» { ++count; }
};""", "int n = 0; { std::unique_ptr<Base> p = std::make_unique<Child>(n); } assert(n == 1);")
    add("recycle", "Release the previous shared value when replacing it.",
        "void recycle(std::shared_ptr<int>«&¦» p) { p = std::make_shared<int>(0); }",
        "auto p = std::make_shared<int>(8); auto q = p; recycle(p); assert(*p == 0 && *q == 8);")
    add("rescue", "Acquire a strong handle from a possibly expired weak handle.",
        "auto rescue(std::weak_ptr<int> w) { return «w.lock()¦std::shared_ptr<int>(w)»; }",
        "assert(!rescue({})); auto p = std::make_shared<int>(1); assert(rescue(p) == p);")
    add("drain", "Transfer the last owned item and shrink the queue.",
        """auto drain(std::vector<std::unique_ptr<int>>& v) {
    auto p = «std::move(v.back())¦v.back()»;
    v.pop_back();
    return p;
}""", "std::vector<std::unique_ptr<int>> v; v.push_back(std::make_unique<int>(9)); assert(*drain(v) == 9 && v.empty());")

    category = MEM
    add("tail", "Read the last element of a nonempty vector.",
        "int tail(std::vector<int> v) { return v[v.size()« - 1¦»]; }", "assert(tail({1,2,7}) == 7);")
    add("square", "Square an int without intermediate overflow.",
        "long long square(int n) { return «1LL * ¦»n * n; }", "assert(square(70000) == 4900000000LL);")
    add("duplicate", "Append a copy and return the original first value even after reallocation.",
        """int duplicate(std::vector<int>& v) {
    int«¦&» first = v.front();
    v.reserve(v.capacity()+1);
    v.push_back(first);
    return first;
}""", "std::vector<int> v{6}; assert(duplicate(v) == 6 && v.back() == 6);")
    add("snapshot", "Return a value that survives destruction of the input copy.",
        "int«¦&» snapshot(std::vector<int> v) { return v.front(); }",
        "static_assert(std::is_same_v<decltype(snapshot({1})), int>); assert(snapshot({7}) == 7);")
    add("purge", "Erase consecutive negative elements safely.",
        """void purge(std::vector<int>& v) {
    for (auto it=v.begin(); it!=v.end();) {
        if (*it < 0) «it = v.erase(it)¦v.erase(it++)»;
        else ++it;
    }
}""", "std::vector<int> v{-1,-2,3,4}; purge(v); assert(v.size() == 2 && v.front() == 3);")
    add("magnitude", "Support the most negative int.",
        "long long magnitude(int x) { return x < 0 ? -«static_cast<long long>(x)¦x» : x; }",
        "assert(magnitude(std::numeric_limits<int>::min()) == 2147483648LL);")
    add("sentinel", "Allocate space for a terminating zero.",
        """int terminate_block(int n) {
    auto a = std::make_unique<int[]>(static_cast<std::size_t>(n)« + 1¦»);
    volatile int* data = a.get(); data[n] = 0;
    return data[n];
}""", "assert(terminate_block(5) == 0);")
    add("detach", "Read the payload before disposing of its storage.",
        """int detach(int x) {
    auto p = std::make_unique<int>(x);
    int«¦&» y = *p;
    p.reset();
    return y;
}""", "assert(detach(23) == 23);")
    add("bit_mask", "Construct a 64-bit bitmask for positions below 64.",
        "unsigned long long mask(unsigned n) { return «1ULL¦1U» << n; }", "assert(mask(40) == 1099511627776ULL);")
    add("divide", "Return zero for a zero divisor and otherwise truncate.",
        "int divide(int n, int d) { return d == 0 ? «0¦1» : n / d; }", "assert(divide(7,2) == 3 && divide(3,0) == 0);")

    category = TPL
    add("signed_only", "Restrict negate to signed integers.",
        "template<std::«signed_integral¦integral» T> T negate_value(T x) { return -x; }",
        "template_dummy")
    rows[-1]["test_code"] = rows[-1]["test_code"].replace("int main()", """template<class T> concept Negatable = requires(T x) { negate_value(x); };
static_assert(!Negatable<unsigned>);
int main()""").replace("template_dummy", "assert(negate_value(8) == -8);")
    add("probe", "Require size on a const object.",
        "template<class T> concept Sized = requires(«const ¦»T& t) { t.size(); };",
        "struct X { int size(); }; static_assert(!Sized<X> && Sized<std::string>);")
    add("sfinae", "Enable the increment overload for integral types.",
        "template<class T> std::enable_if_t<«¦!»std::is_integral_v<T>,T> bump(T n) { return ++n; }",
        "assert(bump(2) == 3);")
    add("readable", "Allow access via const wrappers.",
        "template<class T> struct Cell { T x; const T& read() «const¦» { return x; } };",
        "const Cell<int> c{7}; assert(c.read() == 7);")
    add("forward", "Preserve the value category of a forwarded argument.",
        "template<class T> decltype(auto) relay(T&& x) { return «std::forward<T>(x)¦(x)»; }",
        "int n = 2; static_assert(std::is_same_v<decltype(relay(3)),int&&>); relay(n) = 4; assert(n == 4);")
    add("same", "Require addition to produce exactly T.",
        "template<class T> concept ClosedSum = requires(T x) { {x+x} -> std::«same_as¦convertible_to»<T>; };",
        "static_assert(ClosedSum<int> && !ClosedSum<char>);")
    add("dependent", "Construct an empty container element using its dependent type.",
        "template<class C> auto blank() { return «typename ¦»C::value_type{}; }",
        "assert(blank<std::vector<int>>() == 0);")
    add("fold", "Define a sum including the empty pack.",
        "template<class... T> constexpr auto total(T... x) { return («0 + ¦»... + x); }",
        "static_assert(total() == 0 && total(1,2,3) == 6);")
    add("branch", "Only instantiate the dereference branch for pointers.",
        "template<class T> int unwrap(T x) { if «constexpr¦» (std::is_pointer_v<T>) return *x; else return x; }",
        "int x = 3; assert(unwrap(x) == unwrap(&x));")
    add("constraint", "Accept integral arguments through forwarding references.",
        "template<class T> requires std::integral<«std::remove_cvref_t<T>¦T»> auto twice(T&& x) { return x+x; }",
        "const int n = 3; assert(twice(n) == 6);")

    category = STL
    add("prefix", "Return a view of the first n entries.",
        "auto prefix(std::span<int> s, std::size_t n) { return s.«first¦last»(n); }",
        "int a[]{1,2,3}; prefix(a,2)[1] = 8; assert(a[1] == 8);")
    add("suffix", "Extract text following the first colon.",
        "auto suffix(std::string_view s) { return s.substr(s.find(':')« + 1¦»); }",
        'assert(suffix("key:value") == "value");')
    add("lookup", "Distinguish a missing key from a stored zero.",
        """std::optional<int> lookup(const std::map<int,int>& m, int k) {
    if (auto i=m.find(k); i!=m.end()) return i->second;
    return «std::nullopt¦0»;
}""", "assert(!lookup({},2) && lookup({{2,0}},2) == 0);")
    add("tagged", "Extract an integer alternative or return -1.",
        """int tagged(std::variant<int,std::string> v) {
    if (auto p=std::get_if<«int¦std::string»>(&v)) return *p;
    return -1;
}""", 'assert(tagged(8) == 8 && tagged("a") == -1);')
    add("compact", "Remove adjacent duplicates and shrink the container.",
        "void compact(std::vector<int>& v) { auto e=std::unique(v.begin(),v.end()); «v.erase(e,v.end());¦(void)e;» }",
        "std::vector<int> v{1,1,2,2}; compact(v); assert(v.size() == 2 && v.back() == 2);")
    add("order", "Sort by absolute distance from zero.",
        "void order(std::vector<int>& v) { std::ranges::sort(v«,{ },[](int x){ return magnitude_key(x); }¦»); }".replace("magnitude_key(x)", "1LL*x*x"),
        "std::vector<int> v{-8,3,1}; order(v); assert(v.front() == 1 && v.back() == -8);")
    add("average", "Preserve fractions while accumulating a nonempty series.",
        "double mean(std::vector<double> v) { return std::accumulate(v.begin(),v.end(),«0.0¦0»)/static_cast<double>(v.size()); }",
        "assert(mean({0.5,1.5}) == 1.0);")
    add("evens", "Sum even values with a lazy view.",
        """int evens(std::span<const int> s) {
    int n=0;
    for (int x : s | std::views::filter([](int v){ return v%2 «==¦!=» 0; })) n+=x;
    return n;
}""", "int a[]{1,2,4}; assert(evens(a) == 6);")
    add("bound", "Find the first position greater than or equal to the key.",
        "auto position(std::span<int> s,int x) { return std::«lower_bound¦upper_bound»(s.begin(),s.end(),x)-s.begin(); }",
        "int a[]{1,3,3,4}; assert(position(a,3) == 1);")
    add("slice", "Interpret the last index as an exclusive endpoint.",
        "auto slice(std::string_view s,std::size_t a,std::size_t b) { return s.substr(a,b«-a¦»); }",
        'assert(slice("abcdef",2,4) == "cd");')

    category = SYNC
    add("claim", "Only the first caller succeeds.",
        "bool claim(std::atomic_flag& f) { return «!¦»f.test_and_set(); }",
        "std::atomic_flag f{}; assert(claim(f) && !claim(f));")
    add("serial", "Allocate consecutive serials starting at the initial value.",
        "int serial(std::atomic<int>& n) { return «n++¦++n»; }",
        "std::atomic<int> n{7}; assert(serial(n)==7 && serial(n)==8);")
    add("reset", "Return and clear the accumulated count atomically.",
        "int collect(std::atomic<int>& n) { return n.«exchange(0)¦load()»; }",
        "std::atomic<int> n{8}; assert(collect(n)==8 && n==0);")
    add("publish", "Replace only an empty slot (zero).",
        "bool publish(std::atomic<int>& n,int x) { int expected=«0¦x»; return n.compare_exchange_strong(expected,x); }",
        "std::atomic<int> n{}; assert(publish(n,3) && !publish(n,4) && n==3);")
    add("lock", "Return an owning lock.",
        "auto acquire(std::mutex& m) { return std::unique_lock(m«¦,std::defer_lock»); }",
        "std::mutex m; auto l=acquire(m); assert(l.owns_lock());")
    add("join", "Join the worker before leaving scope.",
        "void launch(int& x) { std::thread t([&x]{ ++x; }); «t.join();¦» }",
        "int x=0; launch(x); assert(x==1);")
    add("flags", "Set the requested bits without clearing existing ones.",
        "void enable(std::atomic<unsigned>& f,unsigned bits) { f.«fetch_or¦store»(bits); }",
        "std::atomic<unsigned> f{4}; enable(f,2); assert(f==6);")
    add("capture", "Write into the caller's atomic result.",
        "void dispatch(std::atomic<int>& out) { std::thread t([«&¦»out]{ out.store(5); }); t.join(); }",
        "std::atomic<int> x{}; dispatch(x); assert(x==5);")
    add("balance", "Debit a shared account.",
        "void debit(std::atomic<int>& n,int x) { n.fetch_«sub¦add»(x); }",
        "std::atomic<int> n{10}; debit(n,3); assert(n==7);")
    add("unlock", "Unlock the caller's guard without losing its association.",
        "void pause_guard(std::unique_lock<std::mutex>& g) { g.«unlock¦release»(); }",
        "std::mutex m; std::unique_lock g(m); pause_guard(g); assert(!g.owns_lock() && g.mutex()==&m);")
    return rows


def build_multi_candidates():
    rows = []

    def add(cat, name, desc, header, code, test):
        rows.append(task(cat, name, desc, code, test, header=header))

    add(OWN, "vault", "Move the stored object out of the vault.",
        "struct Vault { std::unique_ptr<int> item; std::unique_ptr<int> take(); };",
        "std::unique_ptr<int> Vault::take() { return «std::move(item)¦item»; }",
        "Vault v{std::make_unique<int>(3)}; assert(*v.take()==3 && !v.item);")
    add(OWN, "lease", "Track live leases through scope exit.",
        "struct Lease { int& live; explicit Lease(int&); ~Lease(); };",
        "Lease::Lease(int& n):live(n) { ++live; }\nLease::~Lease() { «--¦++»live; }",
        "int n=0; { Lease l(n); assert(n==1); } assert(n==0);")
    add(OWN, "cache", "Reuse the cached allocation on subsequent requests.",
        "struct Cache { std::shared_ptr<int> ptr; std::shared_ptr<int> fetch(int); };",
        "std::shared_ptr<int> Cache::fetch(int x) { «if (!ptr) ¦»ptr=std::make_shared<int>(x); return ptr; }",
        "Cache c{}; auto a=c.fetch(2); assert(c.fetch(4)==a && *a==2);")
    add(MEM, "grid", "Use row-major indexing for a three-column grid.",
        "struct Grid { int cells[6]; int at(unsigned,unsigned) const; };",
        "int Grid::at(unsigned r,unsigned c) const { return cells[r*«3¦2»+c]; }",
        "Grid g{{1,2,3,4,5,6}}; assert(g.at(1,1)==5);")
    add(MEM, "reader", "Return -1 on end of input.",
        "int read_byte(std::span<const int>);",
        "int read_byte(std::span<const int> s) { return «s.empty() ? -1 : ¦»s[0]; }",
        "int a[]{8}; assert(read_byte(a)==8 && read_byte({})==-1);")
    add(MEM, "distance", "Compute signed differences across the full int range.",
        "long long delta(int,int);",
        "long long delta(int a,int b) { return «1LL*¦»a-b; }",
        "assert(delta(2000000000,-2000000000)==4000000000LL);")
    add(TPL, "scale", "Instantiate the declared scaling template for double.",
        "template<class T> T scale(T);",
        "template<class T> T scale(T x) { return x*2; }\ntemplate «double scale(double)¦int scale(int)»;",
        "assert(scale(1.25)==2.5);")
    add(TPL, "box", "Support const access to the wrapped payload.",
        "template<class T> struct Box { T value; T get() «const¦» { return value; } };\nint inspect(const Box<int>&);",
        "int inspect(const Box<int>& b) { return b.get(); }", "assert(inspect({4})==4);")
    add(STL, "ranking", "Keep ties in input order while ranking by descending score.",
        "using Rank = std::pair<int,int>;\nvoid rank_scores(std::vector<Rank>&);",
        "void rank_scores(std::vector<Rank>& v) { std::stable_sort(v.begin(),v.end(),[](Rank a,Rank b){ return a.first «>¦<» b.first; }); }",
        "std::vector<Rank> v{{1,2},{3,4},{3,1}}; rank_scores(v); assert(v[0].second==4 && v[1].second==1);")
    add(STL, "window", "Drop the first two entries and return the rest.",
        "std::span<int> window(std::span<int>);",
        "std::span<int> window(std::span<int> s) { return s.subspan(«2¦1»); }",
        "int a[]{1,2,3}; assert(window(a).front()==3);")
    add(SYNC, "meter", "Add readings to the running meter.",
        "struct Meter { std::atomic<int> sum{}; void record(int); };",
        "void Meter::record(int x) { sum.«fetch_add¦store»(x); }",
        "Meter m; m.record(5); m.record(2); assert(m.sum==7);")
    add(SYNC, "gate", "Clear the busy flag on exit.",
        "struct Gate { std::atomic_flag busy{}; void leave(); };",
        "void Gate::leave() { busy.«clear¦test_and_set»(); }",
        "Gate g; g.busy.test_and_set(); g.leave(); assert(!g.busy.test());")
    return rows


def verify(row):
    from verifier.cpp_sandbox import CppTask, verify_cpp_candidate
    from verifier.cpp_multifile_sandbox import CppMultiFileTask, verify_cpp_multifile_candidate

    def run(reference):
        if "broken_files" in row:
            files = row["reference_files" if reference else "broken_files"]
            return verify_cpp_multifile_candidate(
                CppMultiFileTask.from_dict(row), "", is_raw_files=True,
                raw_files=files, run_strict=reference)
        return verify_cpp_candidate(
            CppTask.from_dict(row), row["reference_solution" if reference else "broken_code"],
            is_raw_code=True, run_strict=reference)

    for reference in (True, False):
        result = run(reference)
        log = "\n".join(filter(None, (result.infra_error, result.extract_error,
                        result.check_stderr, result.test_output, result.strict_stderr)))
        valid = (result.format_valid and not result.infra_error and
                 not result.anti_cheat_triggered and "TIMEOUT after" not in log)
        if reference:
            valid &= result.compile_pass and result.tests_pass and result.strict_clean
        else:
            valid &= not (result.compile_pass and result.tests_pass)
        if not valid:
            raise RuntimeError(f"{row['task_id']} {reference=}: {log[:2400]}")
    row["error_code"] = "TEST" if result.compile_pass else "COMPILE"
    row["compiler_error"] = (result.test_output or result.check_stderr)[:2400]


def generate(single, multi, filenames=EVAL):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DATA)
    args = parser.parse_args()
    rows = single + multi
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate task IDs")
    if not args.skip_verify:
        with ThreadPoolExecutor(args.workers) as pool:
            for i, _ in enumerate(pool.map(verify, rows), 1):
                if i % 25 == 0:
                    print(f"Verified {i}/{len(rows)}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for batch, filename in zip((single, multi), filenames):
        path = args.output_dir / filename
        path.write_text("".join(json.dumps(r) + "\n" for r in batch), encoding="utf-8")
        print(path, len(batch), Counter(r["category"] for r in batch))


if __name__ == "__main__":
    single, multi = build_single_candidates(), build_multi_candidates()
    if Counter(r["category"] for r in single) != dict.fromkeys(CATEGORIES, 10) or len(multi) != 12:
        raise ValueError("Incomplete evaluation suite")
    generate(single, multi)
