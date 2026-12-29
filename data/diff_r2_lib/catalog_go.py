"""Clean-room Go Diff-R2 codebases (6 train + 2 held-out val families)."""

from __future__ import annotations

from .types import CodebaseSpec, EditDelta

GO_SPECS: tuple[CodebaseSpec, ...] = (
    # =========================================================================
    # 1. go_ring_buffer — Fixed-capacity circular buffer with drain & peek
    # =========================================================================
    CodebaseSpec(
        family="go_ring_buffer",
        language="go",
        split="train",
        file_path="ring_buffer.go",
        all_symbols=(
            "RingBuffer",
            "NewRingBuffer",
            "Push",
            "Pop",
            "Peek",
            "Drain",
            "Utilization",
        ),
        base_code='''package ringbuf

type RingBuffer struct {
	data      []int
	head      int
	count     int
	overwrite bool
	dropped   int
}

func NewRingBuffer(capacity int, overwrite bool) *RingBuffer {
	if capacity < 1 {
		capacity = 1
	}
	return &RingBuffer{
		data:      make([]int, capacity),
		overwrite: overwrite,
	}
}

func (r *RingBuffer) Len() int {
	return r.count
}

func (r *RingBuffer) Cap() int {
	return len(r.data)
}

func (r *RingBuffer) Dropped() int {
	return r.dropped
}

func (r *RingBuffer) Push(v int) bool {
	if r.count == len(r.data) {
		if !r.overwrite {
			r.dropped++
			return false
		}
		r.data[r.head] = v
		r.head = (r.head + 1) % len(r.data)
		r.dropped++
		return true
	}
	tail := (r.head + r.count) % len(r.data)
	r.data[tail] = v
	r.count++
	return true
}

func (r *RingBuffer) Pop() (int, bool) {
	if r.count == 0 {
		return 0, false
	}
	v := r.data[r.head]
	r.head = (r.head + 1) % len(r.data)
	r.count--
	return v, true
}

func (r *RingBuffer) Peek(offset int) (int, bool) {
	if offset < 0 || offset >= r.count {
		return 0, false
	}
	idx := (r.head + offset) % len(r.data)
	return r.data[idx], true
}

func (r *RingBuffer) Drain(limit int) []int {
	if limit <= 0 || r.count == 0 {
		return nil
	}
	if limit > r.count {
		limit = r.count
	}
	out := make([]int, 0, limit)
	for i := 0; i < limit; i++ {
		v, _ := r.Pop()
		out = append(out, v)
	}
	return out
}

func (r *RingBuffer) Utilization() float64 {
	if len(r.data) == 0 {
		return 0
	}
	return float64(r.count) / float64(len(r.data))
}
''',
        test_header='package ringbuf\n\nimport "testing"\n\nfunc TestRingBuffer(t *testing.T) {\n',
        base_tests='''	rb := NewRingBuffer(3, false)
	if !rb.Push(10) || !rb.Push(20) || !rb.Push(30) {
		t.Fatal("push failed")
	}
	if rb.Push(40) {
		t.Fatal("expected full reject")
	}
	if v, ok := rb.Pop(); !ok || v != 10 {
		t.Fatalf("got %d %v", v, ok)
	}
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="push_overwrite_no_drop_increment",
                instruction="In `RingBuffer.Push`, do not increment `r.dropped` when `overwrite` is `true` and the buffer is full (only count rejected pushes when `!r.overwrite`).",
                old_block='''		r.data[r.head] = v
		r.head = (r.head + 1) % len(r.data)
		r.dropped++
		return true''',
                new_block='''		r.data[r.head] = v
		r.head = (r.head + 1) % len(r.data)
		return true''',
                touched_symbols=("Push",),
                test_body='''	rbO := NewRingBuffer(2, true)
	rbO.Push(1)
	rbO.Push(2)
	rbO.Push(3)
	if rbO.Dropped() != 0 {
		t.Fatalf("expected 0 dropped in overwrite mode, got %d", rbO.Dropped())
	}
''',
                base_behavior_test='''	rbO := NewRingBuffer(2, true)
	rbO.Push(1)
	rbO.Push(2)
	rbO.Push(3)
	if rbO.Dropped() != 1 {
		t.Fatalf("expected 1 dropped, got %d", rbO.Dropped())
	}
''',
            ),
            EditDelta(
                delta_id="pop_zeroes_slot",
                instruction="Update `RingBuffer.Pop` to zero out `r.data[r.head]` before advancing `r.head` so popped slots do not retain stale values.",
                old_block='''	v := r.data[r.head]
	r.head = (r.head + 1) % len(r.data)
	r.count--
	return v, true''',
                new_block='''	v := r.data[r.head]
	r.data[r.head] = 0
	r.head = (r.head + 1) % len(r.data)
	r.count--
	return v, true''',
                touched_symbols=("Pop",),
                test_body='''	rbZ := NewRingBuffer(2, false)
	rbZ.Push(77)
	rbZ.Pop()
	if rbZ.data[0] != 0 {
		t.Fatalf("expected zeroed slot, got %d", rbZ.data[0])
	}
''',
                base_behavior_test='''	rbZ := NewRingBuffer(2, false)
	rbZ.Push(77)
	rbZ.Pop()
	if rbZ.data[0] != 77 {
		t.Fatalf("expected stale 77, got %d", rbZ.data[0])
	}
''',
            ),
            EditDelta(
                delta_id="peek_negative_from_tail",
                instruction="Update `RingBuffer.Peek` to support negative offsets indexing from the newest element (`offset == -1` returns the most recently pushed element, `offset == -r.count` returns the oldest).",
                old_block='''func (r *RingBuffer) Peek(offset int) (int, bool) {
	if offset < 0 || offset >= r.count {
		return 0, false
	}
	idx := (r.head + offset) % len(r.data)
	return r.data[idx], true
}''',
                new_block='''func (r *RingBuffer) Peek(offset int) (int, bool) {
	if offset < 0 {
		offset = r.count + offset
	}
	if offset < 0 || offset >= r.count {
		return 0, false
	}
	idx := (r.head + offset) % len(r.data)
	return r.data[idx], true
}''',
                touched_symbols=("Peek",),
                test_body='''	rbP := NewRingBuffer(3, false)
	rbP.Push(5)
	rbP.Push(9)
	if v, ok := rbP.Peek(-1); !ok || v != 9 {
		t.Fatalf("expected 9, got %d %v", v, ok)
	}
''',
                base_behavior_test='''	rbP := NewRingBuffer(3, false)
	rbP.Push(5)
	if _, ok := rbP.Peek(-1); ok {
		t.Fatal("expected false for negative peek")
	}
''',
            ),
            EditDelta(
                delta_id="drain_non_nil_empty_slice",
                instruction="Update `RingBuffer.Drain` so when `limit < 0` it drains ALL currently buffered elements, and when nothing is drained it returns an empty non-nil slice `[]int{}` instead of `nil`.",
                old_block='''func (r *RingBuffer) Drain(limit int) []int {
	if limit <= 0 || r.count == 0 {
		return nil
	}
	if limit > r.count {
		limit = r.count
	}''',
                new_block='''func (r *RingBuffer) Drain(limit int) []int {
	if limit == 0 || r.count == 0 {
		return []int{}
	}
	if limit < 0 || limit > r.count {
		limit = r.count
	}''',
                touched_symbols=("Drain",),
                test_body='''	rbD := NewRingBuffer(3, false)
	rbD.Push(1)
	rbD.Push(2)
	got := rbD.Drain(-1)
	if len(got) != 2 || got[0] != 1 || got[1] != 2 {
		t.Fatalf("unexpected drain: %v", got)
	}
	if empty := rbD.Drain(5); empty == nil {
		t.Fatal("expected non-nil empty slice")
	}
''',
                base_behavior_test='''	rbD := NewRingBuffer(3, false)
	if rbD.Drain(0) != nil {
		t.Fatal("expected nil")
	}
''',
            ),
            EditDelta(
                delta_id="utilization_percent_scale",
                instruction="Change `RingBuffer.Utilization` to return percentage in `[0.0, 100.0]` (`100.0 * float64(r.count) / float64(len(r.data))`).",
                old_block='''func (r *RingBuffer) Utilization() float64 {
	if len(r.data) == 0 {
		return 0
	}
	return float64(r.count) / float64(len(r.data))
}''',
                new_block='''func (r *RingBuffer) Utilization() float64 {
	if len(r.data) == 0 {
		return 0
	}
	return 100.0 * float64(r.count) / float64(len(r.data))
}''',
                touched_symbols=("Utilization",),
                test_body='''	rbU := NewRingBuffer(4, false)
	rbU.Push(1)
	rbU.Push(2)
	if rbU.Utilization() != 50.0 {
		t.Fatalf("expected 50.0, got %v", rbU.Utilization())
	}
''',
                base_behavior_test='''	rbU := NewRingBuffer(4, false)
	rbU.Push(1)
	rbU.Push(2)
	if rbU.Utilization() != 0.5 {
		t.Fatalf("expected 0.5, got %v", rbU.Utilization())
	}
''',
            ),
        ),
    ),
    # =========================================================================
    # 2. go_dns_cache — TTL-aware DNS record cache with round-robin rotation
    # =========================================================================
    CodebaseSpec(
        family="go_dns_cache",
        language="go",
        split="train",
        file_path="dns_cache.go",
        all_symbols=(
            "RecordSet",
            "DNSCache",
            "NewDNSCache",
            "Put",
            "Lookup",
            "PurgeExpired",
            "PurgeSuffix",
        ),
        base_code='''package dnscache

import "strings"

type RecordSet struct {
	Addresses []string
	ExpiresAt int64
	Negative  bool
	cursor    int
}

type DNSCache struct {
	entries map[string]*RecordSet
	maxTTL  int64
}

func NewDNSCache(maxTTL int64) *DNSCache {
	if maxTTL <= 0 {
		maxTTL = 300
	}
	return &DNSCache{
		entries: make(map[string]*RecordSet),
		maxTTL:  maxTTL,
	}
}

func normalizeDomain(name string) string {
	n := strings.TrimSpace(strings.ToLower(name))
	return strings.TrimSuffix(n, ".")
}

func (c *DNSCache) Put(domain string, addrs []string, now int64, ttl int64) {
	key := normalizeDomain(domain)
	if ttl > c.maxTTL {
		ttl = c.maxTTL
	}
	if ttl < 0 {
		ttl = 0
	}
	cp := make([]string, len(addrs))
	copy(cp, addrs)
	c.entries[key] = &RecordSet{
		Addresses: cp,
		ExpiresAt: now + ttl,
		Negative:  len(cp) == 0,
	}
}

func (c *DNSCache) Lookup(domain string, now int64) (string, bool) {
	key := normalizeDomain(domain)
	rec, ok := c.entries[key]
	if !ok {
		return "", false
	}
	if now >= rec.ExpiresAt {
		delete(c.entries, key)
		return "", false
	}
	if rec.Negative || len(rec.Addresses) == 0 {
		return "", false
	}
	addr := rec.Addresses[rec.cursor%len(rec.Addresses)]
	rec.cursor++
	return addr, true
}

func (c *DNSCache) PurgeExpired(now int64) int {
	removed := 0
	for k, rec := range c.entries {
		if now >= rec.ExpiresAt {
			delete(c.entries, k)
			removed++
		}
	}
	return removed
}

func (c *DNSCache) PurgeSuffix(suffix string) int {
	suf := normalizeDomain(suffix)
	removed := 0
	for k := range c.entries {
		if k == suf || strings.HasSuffix(k, "."+suf) {
			delete(c.entries, k)
			removed++
		}
	}
	return removed
}

func (c *DNSCache) Size() int {
	return len(c.entries)
}
''',
        test_header='package dnscache\n\nimport "testing"\n\nfunc TestDNSCache(t *testing.T) {\n',
        base_tests='''	c := NewDNSCache(60)
	c.Put("Example.COM.", []string{"1.1.1.1", "2.2.2.2"}, 100, 30)
	a1, ok1 := c.Lookup("example.com", 110)
	a2, ok2 := c.Lookup("example.com", 110)
	if !ok1 || !ok2 || a1 != "1.1.1.1" || a2 != "2.2.2.2" {
		t.Fatalf("rr mismatch: %s %s", a1, a2)
	}
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="put_zero_ttl_deletes",
                instruction="In `DNSCache.Put`, if `ttl <= 0`, delete any existing entry for `key` and return immediately without inserting an already-expired record.",
                old_block='''	if ttl < 0 {
		ttl = 0
	}
	cp := make([]string, len(addrs))''',
                new_block='''	if ttl <= 0 {
		delete(c.entries, key)
		return
	}
	cp := make([]string, len(addrs))''',
                touched_symbols=("Put",),
                test_body='''	c0 := NewDNSCache(60)
	c0.Put("a.test", []string{"1.2.3.4"}, 10, 20)
	c0.Put("a.test", []string{"5.6.7.8"}, 15, 0)
	if c0.Size() != 0 {
		t.Fatalf("expected 0 entries, got %d", c0.Size())
	}
''',
                base_behavior_test='''	c0 := NewDNSCache(60)
	c0.Put("a.test", []string{"5.6.7.8"}, 15, 0)
	if c0.Size() != 1 {
		t.Fatalf("expected 1 entry, got %d", c0.Size())
	}
''',
            ),
            EditDelta(
                delta_id="normalize_strip_multiple_dots",
                instruction="Fix `normalizeDomain` to trim ALL trailing dots (e.g., `api.test..` -> `api.test`) using `strings.TrimRight(n, \".\")`.",
                old_block='''func normalizeDomain(name string) string {
	n := strings.TrimSpace(strings.ToLower(name))
	return strings.TrimSuffix(n, ".")
}''',
                new_block='''func normalizeDomain(name string) string {
	n := strings.TrimSpace(strings.ToLower(name))
	return strings.TrimRight(n, ".")
}''',
                touched_symbols=("normalizeDomain",),
                test_body='''	if normalizeDomain("api.test..") != "api.test" {
		t.Fatalf("got %q", normalizeDomain("api.test.."))
	}
''',
                base_behavior_test='''	if normalizeDomain("api.test..") != "api.test." {
		t.Fatalf("got %q", normalizeDomain("api.test.."))
	}
''',
            ),
            EditDelta(
                delta_id="lookup_preserve_negative_until_expiry",
                instruction="Fix `DNSCache.Lookup` so when a record is negative (`rec.Negative`), it returns `(\"NXDOMAIN\", false)` instead of `(\"\", false)` so callers can distinguish a cached negative response from a cache miss.",
                old_block='''	if rec.Negative || len(rec.Addresses) == 0 {
		return "", false
	}''',
                new_block='''	if rec.Negative || len(rec.Addresses) == 0 {
		return "NXDOMAIN", false
	}''',
                touched_symbols=("Lookup",),
                test_body='''	cn := NewDNSCache(60)
	cn.Put("missing.test", nil, 10, 30)
	if msg, ok := cn.Lookup("missing.test", 20); ok || msg != "NXDOMAIN" {
		t.Fatalf("expected NXDOMAIN/false, got %q %v", msg, ok)
	}
''',
                base_behavior_test='''	cn := NewDNSCache(60)
	cn.Put("missing.test", nil, 10, 30)
	if msg, ok := cn.Lookup("missing.test", 20); ok || msg != "" {
		t.Fatalf("expected empty/false, got %q %v", msg, ok)
	}
''',
            ),
            EditDelta(
                delta_id="purge_suffix_empty_guard",
                instruction="Fix `DNSCache.PurgeSuffix` so an empty suffix (`suf == \"\"`) returns `0` without removing any entries.",
                old_block='''func (c *DNSCache) PurgeSuffix(suffix string) int {
	suf := normalizeDomain(suffix)
	removed := 0''',
                new_block='''func (c *DNSCache) PurgeSuffix(suffix string) int {
	suf := normalizeDomain(suffix)
	if suf == "" {
		return 0
	}
	removed := 0''',
                touched_symbols=("PurgeSuffix",),
                test_body='''	cs := NewDNSCache(60)
	cs.Put("a.com", []string{"1.1.1.1"}, 0, 50)
	cs.Put(".", []string{"2.2.2.2"}, 0, 50)
	if cs.PurgeSuffix("   ") != 0 || cs.Size() != 2 {
		t.Fatal("empty suffix should not purge")
	}
''',
                base_behavior_test='''	cs := NewDNSCache(60)
	cs.Put("a.com", []string{"1.1.1.1"}, 0, 50)
	if cs.PurgeSuffix("com") != 1 {
		t.Fatal("expected 1 purged")
	}
''',
            ),
            EditDelta(
                delta_id="purge_expired_strict_gt",
                instruction="Update `DNSCache.PurgeExpired` so entries remain valid at exact `now == rec.ExpiresAt` and are only purged when `now > rec.ExpiresAt`.",
                old_block='''func (c *DNSCache) PurgeExpired(now int64) int {
	removed := 0
	for k, rec := range c.entries {
		if now >= rec.ExpiresAt {
			delete(c.entries, k)
			removed++
		}
	}
	return removed
}''',
                new_block='''func (c *DNSCache) PurgeExpired(now int64) int {
	removed := 0
	for k, rec := range c.entries {
		if now > rec.ExpiresAt {
			delete(c.entries, k)
			removed++
		}
	}
	return removed
}''',
                touched_symbols=("PurgeExpired",),
                test_body='''	ce := NewDNSCache(60)
	ce.Put("x.test", []string{"9.9.9.9"}, 10, 20)
	if ce.PurgeExpired(30) != 0 || ce.PurgeExpired(31) != 1 {
		t.Fatal("boundary expiry mismatch")
	}
''',
                base_behavior_test='''	ce := NewDNSCache(60)
	ce.Put("x.test", []string{"9.9.9.9"}, 10, 20)
	if ce.PurgeExpired(30) != 1 {
		t.Fatal("expected expiry at 30")
	}
''',
            ),
        ),
    ),
    # =========================================================================
    # 3. go_http_headers — Cache-Control parser, ETag matcher & Vary key builder
    # =========================================================================
    CodebaseSpec(
        family="go_http_headers",
        language="go",
        split="train",
        file_path="http_headers.go",
        all_symbols=(
            "ParseCacheControl",
            "MaxAgeSeconds",
            "ETagMatches",
            "BuildVaryKey",
            "NormalizeHeaderName",
        ),
        base_code=r'''package headers

import (
	"sort"
	"strconv"
	"strings"
)

func NormalizeHeaderName(name string) string {
	parts := strings.Split(strings.TrimSpace(name), "-")
	for i, p := range parts {
		if len(p) == 0 {
			continue
		}
		parts[i] = strings.ToUpper(p[:1]) + strings.ToLower(p[1:])
	}
	return strings.Join(parts, "-")
}

func ParseCacheControl(header string) map[string]string {
	res := make(map[string]string)
	for _, token := range strings.Split(header, ",") {
		part := strings.TrimSpace(token)
		if part == "" {
			continue
		}
		if idx := strings.IndexByte(part, '='); idx != -1 {
			k := strings.ToLower(strings.TrimSpace(part[:idx]))
			v := strings.TrimSpace(part[idx+1:])
			v = strings.Trim(v, "\"")
			if k != "" {
				res[k] = v
			}
		} else {
			res[strings.ToLower(part)] = ""
		}
	}
	return res
}

func MaxAgeSeconds(directives map[string]string) (int, bool) {
	if _, noStore := directives["no-store"]; noStore {
		return 0, false
	}
	raw, ok := directives["max-age"]
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		return 0, false
	}
	return n, true
}

func stripWeakPrefix(etag string) (string, bool) {
	t := strings.TrimSpace(etag)
	if strings.HasPrefix(t, "W/") {
		return t[2:], true
	}
	return t, false
}

func ETagMatches(a, b string, weak bool) bool {
	ta, wa := stripWeakPrefix(a)
	tb, wb := stripWeakPrefix(b)
	if ta == "" || tb == "" {
		return false
	}
	if !weak && (wa || wb) {
		return false
	}
	return ta == tb
}

func BuildVaryKey(varyHeader string, reqHeaders map[string]string) string {
	if strings.TrimSpace(varyHeader) == "" {
		return ""
	}
	names := make([]string, 0)
	for _, raw := range strings.Split(varyHeader, ",") {
		n := strings.ToLower(strings.TrimSpace(raw))
		if n != "" {
			names = append(names, n)
		}
	}
	sort.Strings(names)
	lowerReq := make(map[string]string, len(reqHeaders))
	for k, v := range reqHeaders {
		lowerReq[strings.ToLower(k)] = strings.TrimSpace(v)
	}
	parts := make([]string, 0, len(names))
	for _, n := range names {
		parts = append(parts, n+"="+lowerReq[n])
	}
	return strings.Join(parts, "|")
}
''',
        test_header='package headers\n\nimport "testing"\n\nfunc TestHTTPHeaders(t *testing.T) {\n',
        base_tests='''	if NormalizeHeaderName("content-type") != "Content-Type" {
		t.Fatal("bad header norm")
	}
	cc := ParseCacheControl("public, max-age=120")
	if v, ok := MaxAgeSeconds(cc); !ok || v != 120 {
		t.Fatalf("got %d %v", v, ok)
	}
	if !ETagMatches(`W/"abc"`, `"abc"`, true) || ETagMatches(`W/"abc"`, `"abc"`, false) {
		t.Fatal("etag mismatch")
	}
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="max_age_prefer_s_maxage",
                instruction="Update `MaxAgeSeconds` to prefer `s-maxage` over `max-age` when `s-maxage` is present and valid (still returning `0, false` if `no-store` or `no-cache` is present).",
                old_block='''func MaxAgeSeconds(directives map[string]string) (int, bool) {
	if _, noStore := directives["no-store"]; noStore {
		return 0, false
	}
	raw, ok := directives["max-age"]
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 {
		return 0, false
	}
	return n, true
}''',
                new_block='''func MaxAgeSeconds(directives map[string]string) (int, bool) {
	if _, noStore := directives["no-store"]; noStore {
		return 0, false
	}
	if _, noCache := directives["no-cache"]; noCache {
		return 0, false
	}
	for _, key := range []string{"s-maxage", "max-age"} {
		if raw, ok := directives[key]; ok {
			if n, err := strconv.Atoi(raw); err == nil && n >= 0 {
				return n, true
			}
		}
	}
	return 0, false
}''',
                touched_symbols=("MaxAgeSeconds",),
                test_body='''	cc2 := ParseCacheControl("max-age=60, s-maxage=300")
	if v, ok := MaxAgeSeconds(cc2); !ok || v != 300 {
		t.Fatalf("expected 300, got %d %v", v, ok)
	}
	if _, ok := MaxAgeSeconds(ParseCacheControl("no-cache, max-age=60")); ok {
		t.Fatal("no-cache should return false")
	}
''',
                base_behavior_test='''	cc2 := ParseCacheControl("max-age=60, s-maxage=300")
	if v, ok := MaxAgeSeconds(cc2); !ok || v != 60 {
		t.Fatalf("expected 60, got %d %v", v, ok)
	}
''',
            ),
            EditDelta(
                delta_id="etag_wildcard_star",
                instruction="Update `ETagMatches` so if either `a` or `b` (trimmed) is `*` and the other is non-empty, it returns `true`.",
                old_block='''func ETagMatches(a, b string, weak bool) bool {
	ta, wa := stripWeakPrefix(a)
	tb, wb := stripWeakPrefix(b)
	if ta == "" || tb == "" {
		return false
	}''',
                new_block='''func ETagMatches(a, b string, weak bool) bool {
	ta, wa := stripWeakPrefix(a)
	tb, wb := stripWeakPrefix(b)
	if ta == "" || tb == "" {
		return false
	}
	if ta == "*" || tb == "*" {
		return true
	}''',
                touched_symbols=("ETagMatches",),
                test_body='''	if !ETagMatches("*", `"v1"`, false) {
		t.Fatal("expected wildcard match")
	}
''',
                base_behavior_test='''	if ETagMatches("*", `"v1"`, false) {
		t.Fatal("unexpected wildcard match")
	}
''',
            ),
            EditDelta(
                delta_id="vary_dedupe_and_star",
                instruction="Update `BuildVaryKey` to return `\"*\"` immediately if any Vary field is `*`, and deduplicate repeated header names before building the key.",
                old_block='''	names := make([]string, 0)
	for _, raw := range strings.Split(varyHeader, ",") {
		n := strings.ToLower(strings.TrimSpace(raw))
		if n != "" {
			names = append(names, n)
		}
	}
	sort.Strings(names)''',
                new_block='''	seen := make(map[string]bool)
	names := make([]string, 0)
	for _, raw := range strings.Split(varyHeader, ",") {
		n := strings.ToLower(strings.TrimSpace(raw))
		if n == "*" {
			return "*"
		}
		if n != "" && !seen[n] {
			seen[n] = true
			names = append(names, n)
		}
	}
	sort.Strings(names)''',
                touched_symbols=("BuildVaryKey",),
                test_body='''	if BuildVaryKey("Accept, accept", map[string]string{"Accept": "json"}) != "accept=json" {
		t.Fatal("expected deduped vary")
	}
	if BuildVaryKey("Accept, *", map[string]string{"Accept": "json"}) != "*" {
		t.Fatal("expected star vary")
	}
''',
                base_behavior_test='''	if BuildVaryKey("Accept, accept", map[string]string{"Accept": "json"}) != "accept=json|accept=json" {
		t.Fatal("expected duplicate vary")
	}
''',
            ),
            EditDelta(
                delta_id="normalize_collapse_empty_hyphens",
                instruction="Update `NormalizeHeaderName` to drop empty segments caused by consecutive or leading/trailing hyphens (e.g., `--x--api-key-` -> `X-Api-Key`).",
                old_block='''func NormalizeHeaderName(name string) string {
	parts := strings.Split(strings.TrimSpace(name), "-")
	for i, p := range parts {
		if len(p) == 0 {
			continue
		}
		parts[i] = strings.ToUpper(p[:1]) + strings.ToLower(p[1:])
	}
	return strings.Join(parts, "-")
}''',
                new_block='''func NormalizeHeaderName(name string) string {
	parts := strings.Split(strings.TrimSpace(name), "-")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if len(p) == 0 {
			continue
		}
		out = append(out, strings.ToUpper(p[:1])+strings.ToLower(p[1:]))
	}
	return strings.Join(out, "-")
}''',
                touched_symbols=("NormalizeHeaderName",),
                test_body='''	if NormalizeHeaderName("--x--api-key-") != "X-Api-Key" {
		t.Fatalf("got %q", NormalizeHeaderName("--x--api-key-"))
	}
''',
                base_behavior_test='''	if NormalizeHeaderName("x-api-key") != "X-Api-Key" {
		t.Fatal("bad norm")
	}
''',
            ),
            EditDelta(
                delta_id="strip_weak_lowercase_w",
                instruction="In `ParseCacheControl`, store flag directives without `=` (e.g., `public`, `immutable`) with value `\"true\"` instead of an empty string `\"\"`.",
                old_block='''		} else {
			res[strings.ToLower(part)] = ""
		}''',
                new_block='''		} else {
			res[strings.ToLower(part)] = "true"
		}''',
                touched_symbols=("ParseCacheControl",),
                test_body='''	ccF := ParseCacheControl("public, immutable")
	if ccF["public"] != "true" || ccF["immutable"] != "true" {
		t.Fatalf("expected true, got %q", ccF["public"])
	}
''',
                base_behavior_test='''	ccF := ParseCacheControl("public")
	if ccF["public"] != "" {
		t.Fatalf("expected empty, got %q", ccF["public"])
	}
''',
            ),
        ),
    ),
    # =========================================================================
    # 4. go_kv_wal — In-memory KV store with append-only WAL & compaction
    # =========================================================================
    CodebaseSpec(
        family="go_kv_wal",
        language="go",
        split="train",
        file_path="kv_wal.go",
        all_symbols=(
            "WALRecord",
            "KVStore",
            "NewKVStore",
            "Set",
            "Delete",
            "PrefixScan",
            "CompactWAL",
            "ReplayWAL",
        ),
        base_code='''package kvwal

import (
	"sort"
	"strings"
)

type WALRecord struct {
	Op    string // "SET" or "DEL"
	Key   string
	Value string
}

type KVStore struct {
	data map[string]string
	wal  []WALRecord
}

func NewKVStore() *KVStore {
	return &KVStore{
		data: make(map[string]string),
	}
}

func (s *KVStore) Set(key, val string) {
	s.data[key] = val
	s.wal = append(s.wal, WALRecord{Op: "SET", Key: key, Value: val})
}

func (s *KVStore) Get(key string) (string, bool) {
	v, ok := s.data[key]
	return v, ok
}

func (s *KVStore) Delete(key string) bool {
	if _, ok := s.data[key]; !ok {
		return false
	}
	delete(s.data, key)
	s.wal = append(s.wal, WALRecord{Op: "DEL", Key: key})
	return true
}

func (s *KVStore) PrefixScan(prefix string) []string {
	keys := make([]string, 0)
	for k := range s.data {
		if strings.HasPrefix(k, prefix) {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	return keys
}

func (s *KVStore) CompactWAL() int {
	before := len(s.wal)
	keys := make([]string, 0, len(s.data))
	for k := range s.data {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	compacted := make([]WALRecord, 0, len(keys))
	for _, k := range keys {
		compacted = append(compacted, WALRecord{Op: "SET", Key: k, Value: s.data[k]})
	}
	s.wal = compacted
	return before - len(s.wal)
}

func (s *KVStore) WALLen() int {
	return len(s.wal)
}

func ReplayWAL(records []WALRecord) *KVStore {
	st := NewKVStore()
	for _, r := range records {
		if r.Op == "SET" {
			st.Set(r.Key, r.Value)
		} else if r.Op == "DEL" {
			st.Delete(r.Key)
		}
	}
	return st
}
''',
        test_header='package kvwal\n\nimport "testing"\n\nfunc TestKVWAL(t *testing.T) {\n',
        base_tests='''	st := NewKVStore()
	st.Set("user:1", "ada")
	st.Set("user:2", "grace")
	st.Set("user:1", "lovelace")
	if v, ok := st.Get("user:1"); !ok || v != "lovelace" {
		t.Fatal("bad get")
	}
	if removed := st.CompactWAL(); removed != 1 {
		t.Fatalf("expected 1 removed, got %d", removed)
	}
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="set_noop_skip_wal",
                instruction="Optimize `KVStore.Set` so if `key` already exists with the exact same `val`, it skips appending a redundant `WALRecord`.",
                old_block='''func (s *KVStore) Set(key, val string) {
	s.data[key] = val
	s.wal = append(s.wal, WALRecord{Op: "SET", Key: key, Value: val})
}''',
                new_block='''func (s *KVStore) Set(key, val string) {
	if cur, ok := s.data[key]; ok && cur == val {
		return
	}
	s.data[key] = val
	s.wal = append(s.wal, WALRecord{Op: "SET", Key: key, Value: val})
}''',
                touched_symbols=("Set",),
                test_body='''	s1 := NewKVStore()
	s1.Set("k", "v")
	s1.Set("k", "v")
	if s1.WALLen() != 1 {
		t.Fatalf("expected wal len 1, got %d", s1.WALLen())
	}
''',
                base_behavior_test='''	s1 := NewKVStore()
	s1.Set("k", "v")
	s1.Set("k", "v")
	if s1.WALLen() != 2 {
		t.Fatalf("expected wal len 2, got %d", s1.WALLen())
	}
''',
            ),
            EditDelta(
                delta_id="delete_always_log_tombstone",
                instruction="Update `KVStore.Delete` to ignore empty keys (`key == \"\"`, returning `false` without logging) and for non-empty keys always append a `DEL` tombstone to `s.wal` even if the key did not previously exist, while still returning whether the key existed.",
                old_block='''func (s *KVStore) Delete(key string) bool {
	if _, ok := s.data[key]; !ok {
		return false
	}
	delete(s.data, key)
	s.wal = append(s.wal, WALRecord{Op: "DEL", Key: key})
	return true
}''',
                new_block='''func (s *KVStore) Delete(key string) bool {
	if key == "" {
		return false
	}
	_, existed := s.data[key]
	delete(s.data, key)
	s.wal = append(s.wal, WALRecord{Op: "DEL", Key: key})
	return existed
}''',
                touched_symbols=("Delete",),
                test_body='''	sd := NewKVStore()
	if sd.Delete("ghost") {
		t.Fatal("expected false")
	}
	if sd.WALLen() != 1 {
		t.Fatalf("expected tombstone logged, got %d", sd.WALLen())
	}
''',
                base_behavior_test='''	sd := NewKVStore()
	if sd.Delete("ghost") || sd.WALLen() != 0 {
		t.Fatal("expected no wal entry for missing delete")
	}
''',
            ),
            EditDelta(
                delta_id="prefix_scan_ignore_empty_values",
                instruction="Update `KVStore.PrefixScan` to skip keys whose stored value is the empty string `\"\"`.",
                old_block='''	for k := range s.data {
		if strings.HasPrefix(k, prefix) {
			keys = append(keys, k)
		}
	}''',
                new_block='''	for k, v := range s.data {
		if v != "" && strings.HasPrefix(k, prefix) {
			keys = append(keys, k)
		}
	}''',
                touched_symbols=("PrefixScan",),
                test_body='''	sp := NewKVStore()
	sp.Set("a:1", "ok")
	sp.Set("a:2", "")
	ks := sp.PrefixScan("a:")
	if len(ks) != 1 || ks[0] != "a:1" {
		t.Fatalf("unexpected keys: %v", ks)
	}
''',
                base_behavior_test='''	sp := NewKVStore()
	sp.Set("a:1", "ok")
	sp.Set("a:2", "")
	if len(sp.PrefixScan("a:")) != 2 {
		t.Fatal("expected 2 keys")
	}
''',
            ),
            EditDelta(
                delta_id="compact_clamp_negative_reduction",
                instruction="In `KVStore.CompactWAL`, ensure the returned reduction count is never negative (`if saved < 0 { return 0 }`).",
                old_block='''	s.wal = compacted
	return before - len(s.wal)
}''',
                new_block='''	s.wal = compacted
	if saved := before - len(s.wal); saved > 0 {
		return saved
	}
	return 0
}''',
                touched_symbols=("CompactWAL",),
                test_body='''	sc := NewKVStore()
	sc.data["injected"] = "1"
	if sc.CompactWAL() != 0 {
		t.Fatal("expected 0 not negative")
	}
''',
                base_behavior_test='''	sc := NewKVStore()
	sc.data["injected"] = "1"
	if sc.CompactWAL() != -1 {
		t.Fatal("expected -1")
	}
''',
            ),
            EditDelta(
                delta_id="replay_wal_case_insensitive_op",
                instruction="Update `ReplayWAL` to normalize `r.Op` with `strings.ToUpper(strings.TrimSpace(r.Op))` so lowercase `'set'`/`'del'` records replay cleanly.",
                old_block='''func ReplayWAL(records []WALRecord) *KVStore {
	st := NewKVStore()
	for _, r := range records {
		if r.Op == "SET" {
			st.Set(r.Key, r.Value)
		} else if r.Op == "DEL" {
			st.Delete(r.Key)
		}
	}
	return st
}''',
                new_block='''func ReplayWAL(records []WALRecord) *KVStore {
	st := NewKVStore()
	for _, r := range records {
		switch strings.ToUpper(strings.TrimSpace(r.Op)) {
		case "SET":
			st.Set(r.Key, r.Value)
		case "DEL":
			st.Delete(r.Key)
		}
	}
	return st
}''',
                touched_symbols=("ReplayWAL",),
                test_body='''	sr := ReplayWAL([]WALRecord{
		{Op: " set ", Key: "y", Value: "2"},
		{Op: "SET", Key: "x", Value: "1"},
		{Op: " del ", Key: "x"},
	})
	if v, ok := sr.Get("y"); !ok || v != "2" {
		t.Fatal("expected y set")
	}
	if _, ok := sr.Get("x"); ok {
		t.Fatal("expected x deleted")
	}
''',
                base_behavior_test='''	sr := ReplayWAL([]WALRecord{{Op: "set", Key: "x", Value: "1"}})
	if _, ok := sr.Get("x"); ok {
		t.Fatal("expected lowercase set ignored")
	}
''',
            ),
        ),
    ),
    # =========================================================================
    # 5. go_worker_pool — Weighted round-robin balancer & batch partitioner
    # =========================================================================
    CodebaseSpec(
        family="go_worker_pool",
        language="go",
        split="train",
        file_path="worker_pool.go",
        all_symbols=(
            "Backend",
            "Balancer",
            "NewBalancer",
            "NextBackend",
            "SetHealthy",
            "PartitionJobs",
            "LoadSkew",
        ),
        base_code='''package pool

type Backend struct {
	ID      string
	Weight  int
	Healthy bool
	current int
}

type Balancer struct {
	backends []*Backend
}

func NewBalancer(backends []Backend) *Balancer {
	list := make([]*Backend, 0, len(backends))
	for _, b := range backends {
		cp := b
		if cp.Weight < 1 {
			cp.Weight = 1
		}
		list = append(list, &cp)
	}
	return &Balancer{backends: list}
}

func (bl *Balancer) NextBackend() (string, bool) {
	totalWeight := 0
	var best *Backend
	for _, b := range bl.backends {
		if !b.Healthy {
			continue
		}
		b.current += b.Weight
		totalWeight += b.Weight
		if best == nil || b.current > best.current {
			best = b
		}
	}
	if best == nil {
		return "", false
	}
	best.current -= totalWeight
	return best.ID, true
}

func (bl *Balancer) SetHealthy(id string, healthy bool) bool {
	for _, b := range bl.backends {
		if b.ID == id {
			b.Healthy = healthy
			return true
		}
	}
	return false
}

func (bl *Balancer) HealthyCount() int {
	n := 0
	for _, b := range bl.backends {
		if b.Healthy {
			n++
		}
	}
	return n
}

func PartitionJobs(jobs []string, workers int) [][]string {
	if workers <= 0 {
		return nil
	}
	buckets := make([][]string, workers)
	for i, job := range jobs {
		idx := i % workers
		buckets[idx] = append(buckets[idx], job)
	}
	return buckets
}

func LoadSkew(counts []int) int {
	if len(counts) == 0 {
		return 0
	}
	lo, hi := counts[0], counts[0]
	for _, c := range counts[1:] {
		if c < lo {
			lo = c
		}
		if c > hi {
			hi = c
		}
	}
	return hi - lo
}
''',
        test_header='package pool\n\nimport "testing"\n\nfunc TestWorkerPool(t *testing.T) {\n',
        base_tests='''	bl := NewBalancer([]Backend{{ID: "a", Weight: 2, Healthy: true}, {ID: "b", Weight: 1, Healthy: true}})
	counts := map[string]int{}
	for i := 0; i < 6; i++ {
		id, ok := bl.NextBackend()
		if !ok {
			t.Fatal("no backend")
		}
		counts[id]++
	}
	if counts["a"] != 4 || counts["b"] != 2 {
		t.Fatalf("unexpected counts: %v", counts)
	}
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="set_healthy_resets_current",
                instruction="In `Balancer.SetHealthy`, reset `b.current = 0` whenever a backend's health status changes so recovered backends start with neutral smooth-WRR weight.",
                old_block='''func (bl *Balancer) SetHealthy(id string, healthy bool) bool {
	for _, b := range bl.backends {
		if b.ID == id {
			b.Healthy = healthy
			return true
		}
	}
	return false
}''',
                new_block='''func (bl *Balancer) SetHealthy(id string, healthy bool) bool {
	for _, b := range bl.backends {
		if b.ID == id {
			if b.Healthy != healthy {
				b.Healthy = healthy
				b.current = 0
			}
			return true
		}
	}
	return false
}''',
                touched_symbols=("SetHealthy",),
                test_body='''	b2 := NewBalancer([]Backend{{ID: "a", Weight: 2, Healthy: true}, {ID: "b", Weight: 1, Healthy: true}})
	b2.NextBackend()
	b2.SetHealthy("a", false)
	if b2.backends[0].current != 0 {
		t.Fatalf("expected reset current=0, got %d", b2.backends[0].current)
	}
''',
                base_behavior_test='''	b2 := NewBalancer([]Backend{{ID: "a", Weight: 2, Healthy: true}, {ID: "b", Weight: 1, Healthy: true}})
	b2.NextBackend()
	b2.SetHealthy("a", false)
	if b2.backends[0].current == 0 {
		t.Fatal("expected non-zero current")
	}
''',
            ),
            EditDelta(
                delta_id="partition_cap_workers_to_jobs",
                instruction="Update `PartitionJobs` so if `workers > len(jobs)` (and `len(jobs) > 0`), it caps the number of returned buckets to `len(jobs)` instead of creating empty trailing buckets, and returns `[][]string{}` when `len(jobs) == 0`.",
                old_block='''func PartitionJobs(jobs []string, workers int) [][]string {
	if workers <= 0 {
		return nil
	}
	buckets := make([][]string, workers)''',
                new_block='''func PartitionJobs(jobs []string, workers int) [][]string {
	if workers <= 0 {
		return nil
	}
	if len(jobs) == 0 {
		return [][]string{}
	}
	if workers > len(jobs) {
		workers = len(jobs)
	}
	buckets := make([][]string, workers)''',
                touched_symbols=("PartitionJobs",),
                test_body='''	ps := PartitionJobs([]string{"j1", "j2"}, 5)
	if len(ps) != 2 {
		t.Fatalf("expected 2 buckets, got %d", len(ps))
	}
''',
                base_behavior_test='''	ps := PartitionJobs([]string{"j1", "j2"}, 5)
	if len(ps) != 5 {
		t.Fatalf("expected 5 buckets, got %d", len(ps))
	}
''',
            ),
            EditDelta(
                delta_id="next_backend_deterministic_tiebreak",
                instruction="Update `Balancer.NextBackend` to break `b.current == best.current` ties deterministically in favor of the lexicographically smaller `b.ID`.",
                old_block='''		if best == nil || b.current > best.current {
			best = b
		}''',
                new_block='''		if best == nil || b.current > best.current || (b.current == best.current && b.ID < best.ID) {
			best = b
		}''',
                touched_symbols=("NextBackend",),
                test_body='''	bt := NewBalancer([]Backend{{ID: "z", Weight: 1, Healthy: true}, {ID: "a", Weight: 1, Healthy: true}})
	if id, _ := bt.NextBackend(); id != "a" {
		t.Fatalf("expected a on tie, got %s", id)
	}
''',
                base_behavior_test='''	bt := NewBalancer([]Backend{{ID: "z", Weight: 1, Healthy: true}, {ID: "a", Weight: 1, Healthy: true}})
	if id, _ := bt.NextBackend(); id != "z" {
		t.Fatalf("expected z first, got %s", id)
	}
''',
            ),
            EditDelta(
                delta_id="load_skew_ignore_negative",
                instruction="Update `LoadSkew` to clamp any negative count in `counts` to `0` before computing `hi - lo`.",
                old_block='''func LoadSkew(counts []int) int {
	if len(counts) == 0 {
		return 0
	}
	lo, hi := counts[0], counts[0]
	for _, c := range counts[1:] {
		if c < lo {
			lo = c
		}
		if c > hi {
			hi = c
		}
	}
	return hi - lo
}''',
                new_block='''func LoadSkew(counts []int) int {
	if len(counts) == 0 {
		return 0
	}
	first := counts[0]
	if first < 0 {
		first = 0
	}
	lo, hi := first, first
	for _, c := range counts[1:] {
		if c < 0 {
			c = 0
		}
		if c < lo {
			lo = c
		}
		if c > hi {
			hi = c
		}
	}
	return hi - lo
}''',
                touched_symbols=("LoadSkew",),
                test_body='''	if s := LoadSkew([]int{-3, 5, 2}); s != 5 {
		t.Fatalf("expected 5, got %d", s)
	}
''',
                base_behavior_test='''	if s := LoadSkew([]int{-3, 5, 2}); s != 8 {
		t.Fatalf("expected 8, got %d", s)
	}
''',
            ),
            EditDelta(
                delta_id="new_balancer_dedupe_ids",
                instruction="Update `NewBalancer` to skip duplicate backend IDs, keeping only the first occurrence of each `ID`.",
                old_block='''func NewBalancer(backends []Backend) *Balancer {
	list := make([]*Backend, 0, len(backends))
	for _, b := range backends {
		cp := b
		if cp.Weight < 1 {
			cp.Weight = 1
		}
		list = append(list, &cp)
	}
	return &Balancer{backends: list}
}''',
                new_block='''func NewBalancer(backends []Backend) *Balancer {
	seen := make(map[string]bool, len(backends))
	list := make([]*Backend, 0, len(backends))
	for _, b := range backends {
		if seen[b.ID] {
			continue
		}
		seen[b.ID] = true
		cp := b
		if cp.Weight < 1 {
			cp.Weight = 1
		}
		list = append(list, &cp)
	}
	return &Balancer{backends: list}
}''',
                touched_symbols=("NewBalancer",),
                test_body='''	bd := NewBalancer([]Backend{{ID: "a", Weight: 1, Healthy: true}, {ID: "a", Weight: 5, Healthy: true}})
	if bd.HealthyCount() != 1 {
		t.Fatalf("expected 1 unique backend, got %d", bd.HealthyCount())
	}
''',
                base_behavior_test='''	bd := NewBalancer([]Backend{{ID: "a", Weight: 1, Healthy: true}, {ID: "a", Weight: 5, Healthy: true}})
	if bd.HealthyCount() != 2 {
		t.Fatalf("expected 2, got %d", bd.HealthyCount())
	}
''',
            ),
        ),
    ),
    # =========================================================================
    # 6. go_cidr_matcher — IPv4/CIDR subnet parser & longest-prefix router
    # =========================================================================
    CodebaseSpec(
        family="go_cidr_matcher",
        language="go",
        split="train",
        file_path="cidr_matcher.go",
        all_symbols=(
            "CIDR",
            "Route",
            "ParseIPv4",
            "ParseCIDR",
            "Contains",
            "LongestPrefixMatch",
            "HostCount",
        ),
        base_code='''package cidr

import (
	"fmt"
	"strconv"
	"strings"
)

type CIDR struct {
	Network uint32
	Mask    uint32
	Prefix  int
}

type Route struct {
	Subnet  CIDR
	NextHop string
}

func ParseIPv4(s string) (uint32, error) {
	parts := strings.Split(strings.TrimSpace(s), ".")
	if len(parts) != 4 {
		return 0, fmt.Errorf("invalid ipv4: %s", s)
	}
	var out uint32
	for _, p := range parts {
		v, err := strconv.Atoi(p)
		if err != nil || v < 0 || v > 255 {
			return 0, fmt.Errorf("invalid octet: %s", p)
		}
		out = (out << 8) | uint32(v)
	}
	return out, nil
}

func ParseCIDR(s string) (CIDR, error) {
	parts := strings.Split(strings.TrimSpace(s), "/")
	if len(parts) != 2 {
		return CIDR{}, fmt.Errorf("invalid cidr: %s", s)
	}
	ip, err := ParseIPv4(parts[0])
	if err != nil {
		return CIDR{}, err
	}
	pref, err := strconv.Atoi(parts[1])
	if err != nil || pref < 0 || pref > 32 {
		return CIDR{}, fmt.Errorf("invalid prefix: %s", parts[1])
	}
	var mask uint32
	if pref > 0 {
		mask = ^uint32(0) << (32 - pref)
	}
	return CIDR{Network: ip & mask, Mask: mask, Prefix: pref}, nil
}

func (c CIDR) Contains(ip uint32) bool {
	return (ip & c.Mask) == c.Network
}

func LongestPrefixMatch(routes []Route, ip uint32) (string, bool) {
	bestPref := -1
	bestHop := ""
	for _, r := range routes {
		if r.Subnet.Contains(ip) && r.Subnet.Prefix > bestPref {
			bestPref = r.Subnet.Prefix
			bestHop = r.NextHop
		}
	}
	if bestPref == -1 {
		return "", false
	}
	return bestHop, true
}

func (c CIDR) HostCount() uint64 {
	return uint64(1) << (32 - c.Prefix)
}
''',
        test_header='package cidr\n\nimport "testing"\n\nfunc TestCIDR(t *testing.T) {\n',
        base_tests='''	c1, err := ParseCIDR("10.0.0.0/8")
	if err != nil {
		t.Fatal(err)
	}
	c2, err := ParseCIDR("10.1.2.0/24")
	if err != nil {
		t.Fatal(err)
	}
	ip, _ := ParseIPv4("10.1.2.55")
	hop, ok := LongestPrefixMatch([]Route{{c1, "gw1"}, {c2, "gw2"}}, ip)
	if !ok || hop != "gw2" {
		t.Fatalf("got %q %v", hop, ok)
	}
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="reject_leading_zeros_ipv4",
                instruction="Harden `ParseIPv4` to reject octets with leading zeros (e.g., `01`, `008`) except for a single `'0'`.",
                old_block='''	for _, p := range parts {
		v, err := strconv.Atoi(p)
		if err != nil || v < 0 || v > 255 {
			return 0, fmt.Errorf("invalid octet: %s", p)
		}''',
                new_block='''	for _, p := range parts {
		if len(p) > 1 && p[0] == '0' {
			return 0, fmt.Errorf("leading zero in octet: %s", p)
		}
		v, err := strconv.Atoi(p)
		if err != nil || v < 0 || v > 255 {
			return 0, fmt.Errorf("invalid octet: %s", p)
		}''',
                touched_symbols=("ParseIPv4",),
                test_body='''	if _, err := ParseIPv4("10.01.0.1"); err == nil {
		t.Fatal("expected error for leading zero")
	}
''',
                base_behavior_test='''	if _, err := ParseIPv4("10.01.0.1"); err != nil {
		t.Fatal("expected legacy accept")
	}
''',
            ),
            EditDelta(
                delta_id="parse_cidr_bare_ip_host",
                instruction="Update `ParseCIDR` so a bare IPv4 address without `/prefix` (e.g., `192.168.1.5`) is accepted as a `/32` host CIDR.",
                old_block='''func ParseCIDR(s string) (CIDR, error) {
	parts := strings.Split(strings.TrimSpace(s), "/")
	if len(parts) != 2 {
		return CIDR{}, fmt.Errorf("invalid cidr: %s", s)
	}
	ip, err := ParseIPv4(parts[0])
	if err != nil {
		return CIDR{}, err
	}
	pref, err := strconv.Atoi(parts[1])''',
                new_block='''func ParseCIDR(s string) (CIDR, error) {
	parts := strings.Split(strings.TrimSpace(s), "/")
	if len(parts) != 1 && len(parts) != 2 {
		return CIDR{}, fmt.Errorf("invalid cidr: %s", s)
	}
	ip, err := ParseIPv4(parts[0])
	if err != nil {
		return CIDR{}, err
	}
	pref := 32
	if len(parts) == 2 {
		pref, err = strconv.Atoi(parts[1])
	}''',
                touched_symbols=("ParseCIDR",),
                test_body='''	ch, err := ParseCIDR("192.168.1.5")
	if err != nil || ch.Prefix != 32 {
		t.Fatalf("expected /32, got %+v %v", ch, err)
	}
''',
                base_behavior_test='''	if _, err := ParseCIDR("192.168.1.5"); err == nil {
		t.Fatal("expected error without slash")
	}
''',
            ),
            EditDelta(
                delta_id="lpm_lexicographic_tiebreak",
                instruction="Update `LongestPrefixMatch` so when two matching routes have the exact same prefix length, it selects the lexicographically smaller `NextHop`.",
                old_block='''	for _, r := range routes {
		if r.Subnet.Contains(ip) && r.Subnet.Prefix > bestPref {
			bestPref = r.Subnet.Prefix
			bestHop = r.NextHop
		}
	}''',
                new_block='''	for _, r := range routes {
		if r.Subnet.Contains(ip) && (r.Subnet.Prefix > bestPref || (r.Subnet.Prefix == bestPref && r.NextHop < bestHop)) {
			bestPref = r.Subnet.Prefix
			bestHop = r.NextHop
		}
	}''',
                touched_symbols=("LongestPrefixMatch",),
                test_body='''	ct, _ := ParseCIDR("10.0.0.0/8")
	ipt, _ := ParseIPv4("10.0.0.1")
	if h, _ := LongestPrefixMatch([]Route{{ct, "z-gw"}, {ct, "a-gw"}}, ipt); h != "a-gw" {
		t.Fatalf("expected a-gw, got %s", h)
	}
''',
                base_behavior_test='''	ct, _ := ParseCIDR("10.0.0.0/8")
	ipt, _ := ParseIPv4("10.0.0.1")
	if h, _ := LongestPrefixMatch([]Route{{ct, "z-gw"}, {ct, "a-gw"}}, ipt); h != "z-gw" {
		t.Fatalf("expected z-gw, got %s", h)
	}
''',
            ),
            EditDelta(
                delta_id="host_count_usable_subtract",
                instruction="Update `CIDR.HostCount` to return usable host count: for `Prefix <= 30`, subtract 2 (network and broadcast addresses); keep `2` for `/31` and `1` for `/32`.",
                old_block='''func (c CIDR) HostCount() uint64 {
	return uint64(1) << (32 - c.Prefix)
}''',
                new_block='''func (c CIDR) HostCount() uint64 {
	total := uint64(1) << (32 - c.Prefix)
	if c.Prefix <= 30 {
		return total - 2
	}
	return total
}''',
                touched_symbols=("HostCount",),
                test_body='''	c24, _ := ParseCIDR("192.168.1.0/24")
	if c24.HostCount() != 254 {
		t.Fatalf("expected 254, got %d", c24.HostCount())
	}
''',
                base_behavior_test='''	c24, _ := ParseCIDR("192.168.1.0/24")
	if c24.HostCount() != 256 {
		t.Fatalf("expected 256, got %d", c24.HostCount())
	}
''',
            ),
            EditDelta(
                delta_id="contains_validate_prefix_range",
                instruction="In `CIDR.Contains`, return `false` if `c.Prefix < 0 || c.Prefix > 32` instead of matching against an invalid struct.",
                old_block='''func (c CIDR) Contains(ip uint32) bool {
	return (ip & c.Mask) == c.Network
}''',
                new_block='''func (c CIDR) Contains(ip uint32) bool {
	if c.Prefix < 0 || c.Prefix > 32 {
		return false
	}
	return (ip & c.Mask) == c.Network
}''',
                touched_symbols=("Contains",),
                test_body='''	bad := CIDR{Network: 0, Mask: 0, Prefix: 40}
	if bad.Contains(123) {
		t.Fatal("expected false for invalid prefix")
	}
''',
                base_behavior_test='''	bad := CIDR{Network: 0, Mask: 0, Prefix: 40}
	if !bad.Contains(123) {
		t.Fatal("expected legacy true")
	}
''',
            ),
        ),
    ),
    # =========================================================================
    # 7. [VAL] go_val_glob_matcher — Filepath glob & ignore-rule stack (VAL)
    # =========================================================================
    CodebaseSpec(
        family="go_val_glob_matcher",
        language="go",
        split="val",
        file_path="glob_matcher.go",
        all_symbols=(
            "IgnoreRule",
            "MatchSegment",
            "MatchPath",
            "ParseIgnoreRules",
            "IsIgnored",
            "FilterPaths",
        ),
        base_code=r'''package globmatch

import "strings"

type IgnoreRule struct {
	Pattern string
	Negated bool
}

func MatchSegment(pattern, text string) bool {
	p, t := 0, 0
	starIdx, matchIdx := -1, 0
	for t < len(text) {
		if p < len(pattern) && (pattern[p] == '?' || pattern[p] == text[t]) {
			p++
			t++
		} else if p < len(pattern) && pattern[p] == '*' {
			starIdx = p
			matchIdx = t
			p++
		} else if starIdx != -1 {
			p = starIdx + 1
			matchIdx++
			t = matchIdx
		} else {
			return false
		}
	}
	for p < len(pattern) && pattern[p] == '*' {
		p++
	}
	return p == len(pattern)
}

func MatchPath(pattern, path string) bool {
	pSegs := strings.Split(strings.Trim(pattern, "/"), "/")
	tSegs := strings.Split(strings.Trim(path, "/"), "/")
	if len(pSegs) != len(tSegs) {
		return false
	}
	for i := range pSegs {
		if !MatchSegment(pSegs[i], tSegs[i]) {
			return false
		}
	}
	return true
}

func ParseIgnoreRules(text string) []IgnoreRule {
	rules := make([]IgnoreRule, 0)
	for _, raw := range strings.Split(text, "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		neg := false
		if strings.HasPrefix(line, "!") {
			neg = true
			line = strings.TrimSpace(line[1:])
		}
		if line != "" {
			rules = append(rules, IgnoreRule{Pattern: line, Negated: neg})
		}
	}
	return rules
}

func IsIgnored(path string, rules []IgnoreRule) bool {
	ignored := false
	for _, r := range rules {
		if MatchPath(r.Pattern, path) {
			ignored = !r.Negated
		}
	}
	return ignored
}

func FilterPaths(paths []string, rules []IgnoreRule) []string {
	kept := make([]string, 0, len(paths))
	for _, p := range paths {
		if !IsIgnored(p, rules) {
			kept = append(kept, p)
		}
	}
	return kept
}
''',
        test_header='package globmatch\n\nimport "testing"\n\nfunc TestGlobMatcher(t *testing.T) {\n',
        base_tests=r'''	if !MatchSegment("*.go", "main.go") || MatchSegment("*.go", "main.rs") {
		t.Fatal("segment match failed")
	}
	rules := ParseIgnoreRules("*.log\n!keep.log\n")
	if !IsIgnored("app.log", rules) || IsIgnored("keep.log", rules) {
		t.Fatal("ignore evaluation failed")
	}
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="match_path_doublestar",
                instruction="Extend `MatchPath` to support `**` segments matching zero or more path segments (e.g., `src/**/test.go` matches both `src/test.go` and `src/a/b/test.go`).",
                old_block='''func MatchPath(pattern, path string) bool {
	pSegs := strings.Split(strings.Trim(pattern, "/"), "/")
	tSegs := strings.Split(strings.Trim(path, "/"), "/")
	if len(pSegs) != len(tSegs) {
		return false
	}
	for i := range pSegs {
		if !MatchSegment(pSegs[i], tSegs[i]) {
			return false
		}
	}
	return true
}''',
                new_block='''func matchSegSlices(p, t []string) bool {
	if len(p) == 0 {
		return len(t) == 0
	}
	if p[0] == "**" {
		if matchSegSlices(p[1:], t) {
			return true
		}
		return len(t) > 0 && matchSegSlices(p, t[1:])
	}
	if len(t) == 0 || !MatchSegment(p[0], t[0]) {
		return false
	}
	return matchSegSlices(p[1:], t[1:])
}

func MatchPath(pattern, path string) bool {
	pSegs := strings.Split(strings.Trim(pattern, "/"), "/")
	tSegs := strings.Split(strings.Trim(path, "/"), "/")
	return matchSegSlices(pSegs, tSegs)
}''',
                touched_symbols=("MatchPath",),
                test_body='''	if !MatchPath("src/**/test.go", "src/test.go") || !MatchPath("src/**/test.go", "src/a/b/test.go") {
		t.Fatal("doublestar match failed")
	}
''',
                base_behavior_test='''	if MatchPath("src/**/test.go", "src/a/b/test.go") {
		t.Fatal("expected false without doublestar")
	}
''',
            ),
            EditDelta(
                delta_id="parse_rules_escaped_hash",
                instruction="Update `ParseIgnoreRules` so lines starting with `\\#` are treated as literal patterns beginning with `#` (stripping the leading backslash) rather than comments.",
                old_block='''		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		neg := false''',
                new_block=r'''		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, `\#`) {
			line = line[1:]
		}
		neg := false''',
                touched_symbols=("ParseIgnoreRules",),
                test_body=r'''	rs := ParseIgnoreRules("\\#notes.txt\n")
	if len(rs) != 1 || rs[0].Pattern != "#notes.txt" {
		t.Fatalf("unexpected rules: %+v", rs)
	}
''',
                base_behavior_test=r'''	rs := ParseIgnoreRules("#comment\n*.tmp\n")
	if len(rs) != 1 || rs[0].Pattern != "*.tmp" {
		t.Fatalf("unexpected rules: %+v", rs)
	}
''',
            ),
            EditDelta(
                delta_id="is_ignored_basename_rule",
                instruction="Update `IsIgnored` so a rule whose `Pattern` contains no `/` matches either the full `path` OR just the final basename segment of `path` (like `.gitignore`).",
                old_block='''func IsIgnored(path string, rules []IgnoreRule) bool {
	ignored := false
	for _, r := range rules {
		if MatchPath(r.Pattern, path) {
			ignored = !r.Negated
		}
	}
	return ignored
}''',
                new_block='''func IsIgnored(path string, rules []IgnoreRule) bool {
	ignored := false
	base := path
	if idx := strings.LastIndexByte(path, '/'); idx != -1 {
		base = path[idx+1:]
	}
	for _, r := range rules {
		matched := MatchPath(r.Pattern, path)
		if !matched && !strings.Contains(r.Pattern, "/") {
			matched = MatchSegment(r.Pattern, base)
		}
		if matched {
			ignored = !r.Negated
		}
	}
	return ignored
}''',
                touched_symbols=("IsIgnored",),
                test_body=r'''	rb := ParseIgnoreRules("*.tmp\n")
	if !IsIgnored("dir/sub/file.tmp", rb) {
		t.Fatal("expected basename rule to match nested path")
	}
''',
                base_behavior_test=r'''	rb := ParseIgnoreRules("*.tmp\n")
	if IsIgnored("dir/sub/file.tmp", rb) {
		t.Fatal("expected false without basename match")
	}
''',
            ),
            EditDelta(
                delta_id="filter_paths_normalize_backslash",
                instruction="Update `FilterPaths` to normalize Windows backslashes (`\\` -> `/`) on each path before checking `IsIgnored` and return the normalized paths.",
                old_block='''func FilterPaths(paths []string, rules []IgnoreRule) []string {
	kept := make([]string, 0, len(paths))
	for _, p := range paths {
		if !IsIgnored(p, rules) {
			kept = append(kept, p)
		}
	}
	return kept
}''',
                new_block=r'''func FilterPaths(paths []string, rules []IgnoreRule) []string {
	kept := make([]string, 0, len(paths))
	for _, p := range paths {
		norm := strings.ReplaceAll(p, "\\", "/")
		if !IsIgnored(norm, rules) {
			kept = append(kept, norm)
		}
	}
	return kept
}''',
                touched_symbols=("FilterPaths",),
                test_body=r'''	rf := ParseIgnoreRules("build/*.o\n")
	kept := FilterPaths([]string{"build\\a.o", "src\\main.go"}, rf)
	if len(kept) != 1 || kept[0] != "src/main.go" {
		t.Fatalf("unexpected kept: %v", kept)
	}
''',
                base_behavior_test=r'''	rf := ParseIgnoreRules("build/*.o\n")
	kept := FilterPaths([]string{"build/a.o", "src/main.go"}, rf)
	if len(kept) != 1 || kept[0] != "src/main.go" {
		t.Fatalf("unexpected kept: %v", kept)
	}
''',
            ),
            EditDelta(
                delta_id="match_segment_empty_pattern",
                instruction="Update `MatchSegment` to support backslash-escaped wildcards (`\\*` and `\\?`) matching literal `*` and `?` characters instead of acting as wildcards.",
                old_block='''	for t < len(text) {
		if p < len(pattern) && (pattern[p] == '?' || pattern[p] == text[t]) {
			p++
			t++
		} else if p < len(pattern) && pattern[p] == '*' {''',
                new_block=r'''	for t < len(text) {
		if p+1 < len(pattern) && pattern[p] == '\\' && (pattern[p+1] == '*' || pattern[p+1] == '?') {
			if text[t] != pattern[p+1] {
				if starIdx != -1 {
					p = starIdx + 1
					matchIdx++
					t = matchIdx
					continue
				}
				return false
			}
			p += 2
			t++
		} else if p < len(pattern) && (pattern[p] == '?' || pattern[p] == text[t]) {
			p++
			t++
		} else if p < len(pattern) && pattern[p] == '*' {''',
                touched_symbols=("MatchSegment",),
                test_body=r'''	if !MatchSegment(`a\*b`, "a*b") || MatchSegment(`a\*b`, "axxxb") {
		t.Fatal("escaped star failed")
	}
''',
                base_behavior_test=r'''	if MatchSegment(`a\*b`, "a*b") {
		t.Fatal("expected false without escape support")
	}
''',
            ),
        ),
    ),
    # =========================================================================
    # 8. [VAL] go_val_metric_hist — Fixed-bucket histogram & quantile estimator
    # =========================================================================
    CodebaseSpec(
        family="go_val_metric_hist",
        language="go",
        split="val",
        file_path="metric_hist.go",
        all_symbols=(
            "Histogram",
            "NewHistogram",
            "Observe",
            "Count",
            "Mean",
            "Quantile",
            "Merge",
        ),
        base_code='''package mhist

import "math"

type Histogram struct {
	bounds []float64
	counts []uint64
	total  uint64
	sum    float64
}

func NewHistogram(bounds []float64) *Histogram {
	cp := make([]float64, len(bounds))
	copy(cp, bounds)
	return &Histogram{
		bounds: cp,
		counts: make([]uint64, len(cp)+1),
	}
}

func (h *Histogram) Observe(v float64) {
	if math.IsNaN(v) {
		return
	}
	placed := false
	for i, b := range h.bounds {
		if v <= b {
			h.counts[i]++
			placed = true
			break
		}
	}
	if !placed {
		h.counts[len(h.bounds)]++
	}
	h.total++
	h.sum += v
}

func (h *Histogram) Count() uint64 {
	return h.total
}

func (h *Histogram) Mean() float64 {
	if h.total == 0 {
		return 0
	}
	return h.sum / float64(h.total)
}

func (h *Histogram) Quantile(q float64) float64 {
	if h.total == 0 || len(h.bounds) == 0 {
		return 0
	}
	if q <= 0 {
		return h.bounds[0]
	}
	if q >= 1 {
		return h.bounds[len(h.bounds)-1]
	}
	target := q * float64(h.total)
	var cum uint64
	for i, b := range h.bounds {
		cum += h.counts[i]
		if float64(cum) >= target {
			return b
		}
	}
	return h.bounds[len(h.bounds)-1]
}

func (h *Histogram) Merge(other *Histogram) bool {
	if other == nil || len(h.bounds) != len(other.bounds) {
		return false
	}
	for i := range h.bounds {
		if h.bounds[i] != other.bounds[i] {
			return false
		}
	}
	for i := range h.counts {
		h.counts[i] += other.counts[i]
	}
	h.total += other.total
	h.sum += other.sum
	return true
}

func (h *Histogram) BucketCounts() []uint64 {
	out := make([]uint64, len(h.counts))
	copy(out, h.counts)
	return out
}
''',
        test_header='package mhist\n\nimport (\n\t"math"\n\t"testing"\n)\n\nfunc TestHistogram(t *testing.T) {\n',
        base_tests='''	h := NewHistogram([]float64{10, 50, 100})
	h.Observe(5)
	h.Observe(25)
	h.Observe(75)
	h.Observe(150)
	if h.Count() != 4 || h.Quantile(0.5) != 50 {
		t.Fatalf("unexpected count=%d p50=%v", h.Count(), h.Quantile(0.5))
	}
''',
        test_footer="}\n",
        deltas=(
            EditDelta(
                delta_id="observe_ignore_inf",
                instruction="Update `Histogram.Observe` to also ignore `+Inf` and `-Inf` (`math.IsInf(v, 0)`) so non-finite values cannot corrupt `h.sum`.",
                old_block='''func (h *Histogram) Observe(v float64) {
	if math.IsNaN(v) {
		return
	}''',
                new_block='''func (h *Histogram) Observe(v float64) {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return
	}''',
                touched_symbols=("Observe",),
                test_body='''	hi := NewHistogram([]float64{10})
	hi.Observe(5)
	hi.Observe(math.Inf(1))
	if hi.Count() != 1 || hi.Mean() != 5 {
		t.Fatalf("expected inf ignored, got count=%d mean=%v", hi.Count(), hi.Mean())
	}
''',
                base_behavior_test='''	hi := NewHistogram([]float64{10})
	hi.Observe(math.Inf(1))
	if hi.Count() != 1 {
		t.Fatal("expected inf counted in base")
	}
''',
            ),
            EditDelta(
                delta_id="quantile_linear_interpolation",
                instruction="Upgrade `Histogram.Quantile` to linearly interpolate within the matching bucket `[lo, hi]` (`lo + (hi-lo)*(target-prev)/count`, using `lo = 0` for bucket `0`).",
                old_block='''	var cum uint64
	for i, b := range h.bounds {
		cum += h.counts[i]
		if float64(cum) >= target {
			return b
		}
	}''',
                new_block='''	var cum uint64
	for i, b := range h.bounds {
		prev := cum
		cum += h.counts[i]
		if float64(cum) >= target {
			lo := 0.0
			if i > 0 {
				lo = h.bounds[i-1]
			}
			if h.counts[i] == 0 {
				return b
			}
			frac := (target - float64(prev)) / float64(h.counts[i])
			return lo + (b-lo)*frac
		}
	}''',
                touched_symbols=("Quantile",),
                test_body='''	hq := NewHistogram([]float64{10, 20})
	hq.Observe(12)
	hq.Observe(18)
	if math.Abs(hq.Quantile(0.5)-15.0) > 1e-9 {
		t.Fatalf("expected interpolated 15.0, got %v", hq.Quantile(0.5))
	}
''',
                base_behavior_test='''	hq := NewHistogram([]float64{10, 20})
	hq.Observe(12)
	hq.Observe(18)
	if hq.Quantile(0.5) != 20.0 {
		t.Fatalf("expected upper bound 20.0, got %v", hq.Quantile(0.5))
	}
''',
            ),
            EditDelta(
                delta_id="merge_reject_self",
                instruction="Fix `Histogram.Merge` so calling `h.Merge(h)` (merging a histogram into itself) returns `false` instead of doubling its own counts.",
                old_block='''func (h *Histogram) Merge(other *Histogram) bool {
	if other == nil || len(h.bounds) != len(other.bounds) {
		return false
	}''',
                new_block='''func (h *Histogram) Merge(other *Histogram) bool {
	if other == nil || other == h || len(h.bounds) != len(other.bounds) {
		return false
	}''',
                touched_symbols=("Merge",),
                test_body='''	hm := NewHistogram([]float64{10})
	hm.Observe(5)
	if hm.Merge(hm) || hm.Count() != 1 {
		t.Fatal("self-merge should return false")
	}
''',
                base_behavior_test='''	hm := NewHistogram([]float64{10})
	hm.Observe(5)
	if !hm.Merge(hm) || hm.Count() != 2 {
		t.Fatal("expected legacy self-merge")
	}
''',
            ),
            EditDelta(
                delta_id="bucket_counts_cumulative",
                instruction="Update `Histogram.BucketCounts` to return cumulative bucket counts (where `out[i]` is the sum of `h.counts[0..i]`).",
                old_block='''func (h *Histogram) BucketCounts() []uint64 {
	out := make([]uint64, len(h.counts))
	copy(out, h.counts)
	return out
}''',
                new_block='''func (h *Histogram) BucketCounts() []uint64 {
	out := make([]uint64, len(h.counts))
	var run uint64
	for i, c := range h.counts {
		run += c
		out[i] = run
	}
	return out
}''',
                touched_symbols=("BucketCounts",),
                test_body='''	hb := NewHistogram([]float64{10, 20})
	hb.Observe(5)
	hb.Observe(15)
	hb.Observe(25)
	got := hb.BucketCounts()
	if got[0] != 1 || got[1] != 2 || got[2] != 3 {
		t.Fatalf("expected cumulative [1 2 3], got %v", got)
	}
''',
                base_behavior_test='''	hb := NewHistogram([]float64{10, 20})
	hb.Observe(5)
	hb.Observe(15)
	hb.Observe(25)
	got := hb.BucketCounts()
	if got[0] != 1 || got[1] != 1 || got[2] != 1 {
		t.Fatalf("expected [1 1 1], got %v", got)
	}
''',
            ),
            EditDelta(
                delta_id="mean_nan_when_empty",
                instruction="Change `Histogram.Mean` to return `math.NaN()` when `h.total == 0` instead of `0`.",
                old_block='''func (h *Histogram) Mean() float64 {
	if h.total == 0 {
		return 0
	}
	return h.sum / float64(h.total)
}''',
                new_block='''func (h *Histogram) Mean() float64 {
	if h.total == 0 {
		return math.NaN()
	}
	return h.sum / float64(h.total)
}''',
                touched_symbols=("Mean",),
                test_body='''	he := NewHistogram([]float64{10})
	if !math.IsNaN(he.Mean()) {
		t.Fatal("expected NaN for empty mean")
	}
''',
                base_behavior_test='''	he := NewHistogram([]float64{10})
	if he.Mean() != 0 {
		t.Fatal("expected 0 for empty mean")
	}
''',
            ),
        ),
    ),
)
