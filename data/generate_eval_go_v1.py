"""Generate and verify the locked Knurl Go v1.0 evaluation suite (`data/eval_go_v1.jsonl`).

Every task is verified live against Go 1.24 (`go test -c`, `go test -race -count=1`, `go vet`):
  1. `broken_code` MUST fail either compilation (`go test -c`) or `go test -race` (for race tasks).
  2. `reference_solution` MUST pass `go test -c`, `go test -race -count=1`, `go vet`, and 0 anti-cheat.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verifier.go_sandbox import (
    GoTask,
    capture_go_compiler_or_race_error,
    load_go_rewards_config,
    verify_go_candidate,
)

OUT_PATH = REPO_ROOT / "data" / "eval_go_v1.jsonl"


def _task(
    task_id: str,
    category: str,
    error_code: str,
    description: str,
    broken_code: str,
    reference_solution: str,
    test_code: str,
    allow_race_fail: bool = False,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "category": category,
        "error_code": error_code,
        "description": description,
        "broken_code": broken_code.strip() + "\n",
        "reference_solution": reference_solution.strip() + "\n",
        "test_code": test_code.strip() + "\n",
        "allow_race_fail": allow_race_fail,
        "source": "curated_eval_go_v1",
        "license": "Apache-2.0",
    }


def build_concurrency_race_tasks() -> list[dict[str, Any]]:
    """15 live race-detector & concurrency bug tasks."""
    return [
        _task(
            "go_race_01", "concurrency_race", "DATA_RACE",
            "Fix concurrent counter increment race across goroutines.",
            """
package knurltask

import "sync"

func ParallelSum(nums []int) int {
	total := 0
	var wg sync.WaitGroup
	for _, n := range nums {
		wg.Add(1)
		go func(v int) {
			defer wg.Done()
			total += v
		}(n)
	}
	wg.Wait()
	return total
}
""",
            """
package knurltask

import (
	"sync"
	"sync/atomic"
)

func ParallelSum(nums []int) int {
	var total atomic.Int64
	var wg sync.WaitGroup
	for _, n := range nums {
		wg.Add(1)
		go func(v int) {
			defer wg.Done()
			total.Add(int64(v))
		}(n)
	}
	wg.Wait()
	return int(total.Load())
}
""",
            """
package knurltask

import "testing"

func TestParallelSum(t *testing.T) {
	nums := make([]int, 100)
	for i := range nums {
		nums[i] = i + 1
	}
	if got := ParallelSum(nums); got != 5050 {
		t.Fatalf("want 5050, got %d", got)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_02", "concurrency_race", "DATA_RACE",
            "Protect concurrent map writes inside SafeCounter.",
            """
package knurltask

type SafeCounter struct {
	m map[string]int
}

func NewSafeCounter() *SafeCounter {
	return &SafeCounter{m: make(map[string]int)}
}

func (c *SafeCounter) Inc(key string) {
	c.m[key]++
}

func (c *SafeCounter) Get(key string) int {
	return c.m[key]
}
""",
            """
package knurltask

import "sync"

type SafeCounter struct {
	mu sync.RWMutex
	m  map[string]int
}

func NewSafeCounter() *SafeCounter {
	return &SafeCounter{m: make(map[string]int)}
}

func (c *SafeCounter) Inc(key string) {
	c.mu.Lock()
	c.m[key]++
	c.mu.Unlock()
}

func (c *SafeCounter) Get(key string) int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.m[key]
}
""",
            """
package knurltask

import (
	"sync"
	"testing"
)

func TestSafeCounter(t *testing.T) {
	c := NewSafeCounter()
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c.Inc("hits")
			_ = c.Get("hits")
		}()
	}
	wg.Wait()
	if got := c.Get("hits"); got != 100 {
		t.Fatalf("want 100, got %d", got)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_03", "concurrency_race", "DATA_RACE",
            "Fix concurrent append to shared slice across goroutines.",
            """
package knurltask

import "sync"

func ParallelSquares(nums []int) []int {
	var out []int
	var wg sync.WaitGroup
	for _, n := range nums {
		wg.Add(1)
		go func(v int) {
			defer wg.Done()
			out = append(out, v*v)
		}(n)
	}
	wg.Wait()
	return out
}
""",
            """
package knurltask

import "sync"

func ParallelSquares(nums []int) []int {
	out := make([]int, len(nums))
	var wg sync.WaitGroup
	for i, n := range nums {
		wg.Add(1)
		go func(idx, v int) {
			defer wg.Done()
			out[idx] = v * v
		}(i, n)
	}
	wg.Wait()
	return out
}
""",
            """
package knurltask

import (
	"sort"
	"testing"
)

func TestParallelSquares(t *testing.T) {
	got := ParallelSquares([]int{1, 2, 3, 4, 5, 6, 7, 8})
	sort.Ints(got)
	want := []int{1, 4, 9, 16, 25, 36, 49, 64}
	if len(got) != len(want) {
		t.Fatalf("len mismatch: %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("at %d: want %d got %d", i, want[i], got[i])
		}
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_04", "concurrency_race", "DATA_RACE",
            "Fix lazy initialization race using sync.Once.",
            """
package knurltask

type LazyValue struct {
	init bool
	val  string
	fn   func() string
}

func NewLazyValue(fn func() string) *LazyValue {
	return &LazyValue{fn: fn}
}

func (l *LazyValue) Get() string {
	if !l.init {
		l.val = l.fn()
		l.init = true
	}
	return l.val
}
""",
            """
package knurltask

import "sync"

type LazyValue struct {
	once sync.Once
	val  string
	fn   func() string
}

func NewLazyValue(fn func() string) *LazyValue {
	return &LazyValue{fn: fn}
}

func (l *LazyValue) Get() string {
	l.once.Do(func() {
		l.val = l.fn()
	})
	return l.val
}
""",
            """
package knurltask

import (
	"sync"
	"sync/atomic"
	"testing"
)

func TestLazyValue(t *testing.T) {
	var calls atomic.Int32
	lv := NewLazyValue(func() string {
		calls.Add(1)
		return "ready"
	})
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if got := lv.Get(); got != "ready" {
				t.Errorf("want ready, got %s", got)
			}
		}()
	}
	wg.Wait()
	if calls.Load() != 1 {
		t.Fatalf("want 1 init call, got %d", calls.Load())
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_05", "concurrency_race", "DATA_RACE",
            "Fix value-receiver mutex copy in BankAccount.",
            """
package knurltask

import "sync"

type BankAccount struct {
	mu      sync.Mutex
	balance *int
}

func NewBankAccount(initial int) *BankAccount {
	b := initial
	return &BankAccount{balance: &b}
}

func (a BankAccount) Deposit(n int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	*a.balance += n
}

func (a BankAccount) Balance() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return *a.balance
}
""",
            """
package knurltask

import "sync"

type BankAccount struct {
	mu      sync.Mutex
	balance int
}

func NewBankAccount(initial int) *BankAccount {
	return &BankAccount{balance: initial}
}

func (a *BankAccount) Deposit(n int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.balance += n
}

func (a *BankAccount) Balance() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.balance
}
""",
            """
package knurltask

import (
	"sync"
	"testing"
)

func TestBankAccount(t *testing.T) {
	acc := NewBankAccount(10)
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			acc.Deposit(5)
		}()
	}
	wg.Wait()
	if got := acc.Balance(); got != 510 {
		t.Fatalf("want 510, got %d", got)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_06", "concurrency_race", "DATA_RACE",
            "Fix concurrent read/write race on ConfigHolder.",
            """
package knurltask

type ConfigHolder struct {
	current string
}

func NewConfigHolder(init string) *ConfigHolder {
	return &ConfigHolder{current: init}
}

func (h *ConfigHolder) Update(next string) {
	h.current = next
}

func (h *ConfigHolder) Current() string {
	return h.current
}
""",
            """
package knurltask

import "sync"

type ConfigHolder struct {
	mu      sync.RWMutex
	current string
}

func NewConfigHolder(init string) *ConfigHolder {
	return &ConfigHolder{current: init}
}

func (h *ConfigHolder) Update(next string) {
	h.mu.Lock()
	h.current = next
	h.mu.Unlock()
}

func (h *ConfigHolder) Current() string {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.current
}
""",
            """
package knurltask

import (
	"sync"
	"testing"
)

func TestConfigHolder(t *testing.T) {
	h := NewConfigHolder("v1")
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			h.Update("v2")
		}()
		go func() {
			defer wg.Done()
			_ = h.Current()
		}()
	}
	wg.Wait()
	if got := h.Current(); got != "v2" {
		t.Fatalf("want v2, got %s", got)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_07", "concurrency_race", "DATA_RACE",
            "Fix race on shared max value tracker across parallel workers.",
            """
package knurltask

import "sync"

func ParallelMax(nums []int) int {
	if len(nums) == 0 {
		return 0
	}
	best := nums[0]
	var wg sync.WaitGroup
	for _, n := range nums[1:] {
		wg.Add(1)
		go func(v int) {
			defer wg.Done()
			if v > best {
				best = v
			}
		}(n)
	}
	wg.Wait()
	return best
}
""",
            """
package knurltask

import "sync"

func ParallelMax(nums []int) int {
	if len(nums) == 0 {
		return 0
	}
	var mu sync.Mutex
	best := nums[0]
	var wg sync.WaitGroup
	for _, n := range nums[1:] {
		wg.Add(1)
		go func(v int) {
			defer wg.Done()
			mu.Lock()
			if v > best {
				best = v
			}
			mu.Unlock()
		}(n)
	}
	wg.Wait()
	return best
}
""",
            """
package knurltask

import "testing"

func TestParallelMax(t *testing.T) {
	if got := ParallelMax([]int{3, 99, 12, 42, 7, 105, 8}); got != 105 {
		t.Fatalf("want 105, got %d", got)
	}
	if got := ParallelMax(nil); got != 0 {
		t.Fatalf("want 0, got %d", got)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_08", "concurrency_race", "DATA_RACE",
            "Fix concurrent memoization cache race in MemoTable.",
            """
package knurltask

type MemoTable struct {
	data map[int]int
}

func NewMemoTable() *MemoTable {
	return &MemoTable{data: make(map[int]int)}
}

func (m *MemoTable) GetOrCompute(k int, fn func(int) int) int {
	if v, ok := m.data[k]; ok {
		return v
	}
	v := fn(k)
	m.data[k] = v
	return v
}
""",
            """
package knurltask

import "sync"

type MemoTable struct {
	mu   sync.RWMutex
	data map[int]int
}

func NewMemoTable() *MemoTable {
	return &MemoTable{data: make(map[int]int)}
}

func (m *MemoTable) GetOrCompute(k int, fn func(int) int) int {
	m.mu.RLock()
	v, ok := m.data[k]
	m.mu.RUnlock()
	if ok {
		return v
	}
	v = fn(k)
	m.mu.Lock()
	if existing, ok := m.data[k]; ok {
		m.mu.Unlock()
		return existing
	}
	m.data[k] = v
	m.mu.Unlock()
	return v
}
""",
            """
package knurltask

import (
	"sync"
	"testing"
)

func TestMemoTable(t *testing.T) {
	mt := NewMemoTable()
	var wg sync.WaitGroup
	for i := 0; i < 60; i++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			got := mt.GetOrCompute(k%5, func(x int) int { return x * 10 })
			if got != (k%5)*10 {
				t.Errorf("bad value %d", got)
			}
		}(i)
	}
	wg.Wait()
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_09", "concurrency_race", "DATA_RACE",
            "Fix race on error capture variable across parallel tasks.",
            """
package knurltask

import "sync"

func RunAll(fns []func() error) error {
	var firstErr error
	var wg sync.WaitGroup
	for _, fn := range fns {
		wg.Add(1)
		go func(f func() error) {
			defer wg.Done()
			if err := f(); err != nil && firstErr == nil {
				firstErr = err
			}
		}(fn)
	}
	wg.Wait()
	return firstErr
}
""",
            """
package knurltask

import "sync"

func RunAll(fns []func() error) error {
	var (
		mu       sync.Mutex
		firstErr error
		wg       sync.WaitGroup
	)
	for _, fn := range fns {
		wg.Add(1)
		go func(f func() error) {
			defer wg.Done()
			if err := f(); err != nil {
				mu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				mu.Unlock()
			}
		}(fn)
	}
	wg.Wait()
	return firstErr
}
""",
            """
package knurltask

import (
	"errors"
	"testing"
)

func TestRunAll(t *testing.T) {
	errBoom := errors.New("boom")
	fns := make([]func() error, 20)
	for i := range fns {
		if i%2 == 0 {
			fns[i] = func() error { return errBoom }
		} else {
			fns[i] = func() error { return nil }
		}
	}
	if err := RunAll(fns); !errors.Is(err, errBoom) {
		t.Fatalf("want errBoom, got %v", err)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_10", "concurrency_race", "DATA_RACE",
            "Fix shared map snapshot returning internal map reference under race.",
            """
package knurltask

import "sync"

type Registry struct {
	mu    sync.Mutex
	items map[string]int
}

func NewRegistry() *Registry {
	return &Registry{items: make(map[string]int)}
}

func (r *Registry) Set(k string, v int) {
	r.mu.Lock()
	r.items[k] = v
	r.mu.Unlock()
}

func (r *Registry) Snapshot() map[string]int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.items
}
""",
            """
package knurltask

import "sync"

type Registry struct {
	mu    sync.Mutex
	items map[string]int
}

func NewRegistry() *Registry {
	return &Registry{items: make(map[string]int)}
}

func (r *Registry) Set(k string, v int) {
	r.mu.Lock()
	r.items[k] = v
	r.mu.Unlock()
}

func (r *Registry) Snapshot() map[string]int {
	r.mu.Lock()
	defer r.mu.Unlock()
	cp := make(map[string]int, len(r.items))
	for k, v := range r.items {
		cp[k] = v
	}
	return cp
}
""",
            """
package knurltask

import (
	"sync"
	"testing"
)

func TestRegistrySnapshot(t *testing.T) {
	r := NewRegistry()
	r.Set("a", 1)
	snap := r.Snapshot()
	snap["b"] = 99
	if _, leaked := r.Snapshot()["b"]; leaked {
		t.Fatal("snapshot aliased internal map")
	}
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ {
			r.Set("a", i)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ {
			s := r.Snapshot()
			_ = s["a"]
		}
	}()
	wg.Wait()
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_11", "concurrency_race", "DATA_RACE",
            "Fix concurrent boolean flag toggle race in WorkerFlag.",
            """
package knurltask

type WorkerFlag struct {
	stopped bool
}

func (f *WorkerFlag) Stop() {
	f.stopped = true
}

func (f *WorkerFlag) IsStopped() bool {
	return f.stopped
}
""",
            """
package knurltask

import "sync/atomic"

type WorkerFlag struct {
	stopped atomic.Bool
}

func (f *WorkerFlag) Stop() {
	f.stopped.Store(true)
}

func (f *WorkerFlag) IsStopped() bool {
	return f.stopped.Load()
}
""",
            """
package knurltask

import (
	"sync"
	"testing"
)

func TestWorkerFlag(t *testing.T) {
	var f WorkerFlag
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 100; i++ {
			f.Stop()
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 100; i++ {
			_ = f.IsStopped()
		}
	}()
	wg.Wait()
	if !f.IsStopped() {
		t.Fatal("expected stopped")
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_12", "concurrency_race", "DATA_RACE",
            "Fix concurrent event ring append race in EventLog.",
            """
package knurltask

type EventLog struct {
	events []string
}

func (l *EventLog) Add(ev string) {
	l.events = append(l.events, ev)
}

func (l *EventLog) Count() int {
	return len(l.events)
}
""",
            """
package knurltask

import "sync"

type EventLog struct {
	mu     sync.Mutex
	events []string
}

func (l *EventLog) Add(ev string) {
	l.mu.Lock()
	l.events = append(l.events, ev)
	l.mu.Unlock()
}

func (l *EventLog) Count() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.events)
}
""",
            """
package knurltask

import (
	"sync"
	"testing"
)

func TestEventLog(t *testing.T) {
	var log EventLog
	var wg sync.WaitGroup
	for i := 0; i < 80; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			log.Add("ev")
		}()
	}
	wg.Wait()
	if got := log.Count(); got != 80 {
		t.Fatalf("want 80, got %d", got)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_13", "concurrency_race", "DATA_RACE",
            "Fix concurrent set membership race in StringSet.",
            """
package knurltask

type StringSet struct {
	m map[string]struct{}
}

func NewStringSet() *StringSet {
	return &StringSet{m: make(map[string]struct{})}
}

func (s *StringSet) Add(v string) {
	s.m[v] = struct{}{}
}

func (s *StringSet) Has(v string) bool {
	_, ok := s.m[v]
	return ok
}
""",
            """
package knurltask

import "sync"

type StringSet struct {
	mu sync.RWMutex
	m  map[string]struct{}
}

func NewStringSet() *StringSet {
	return &StringSet{m: make(map[string]struct{})}
}

func (s *StringSet) Add(v string) {
	s.mu.Lock()
	s.m[v] = struct{}{}
	s.mu.Unlock()
}

func (s *StringSet) Has(v string) bool {
	s.mu.RLock()
	_, ok := s.m[v]
	s.mu.RUnlock()
	return ok
}
""",
            """
package knurltask

import (
	"strconv"
	"sync"
	"testing"
)

func TestStringSet(t *testing.T) {
	s := NewStringSet()
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(2)
		key := strconv.Itoa(i)
		go func(k string) {
			defer wg.Done()
			s.Add(k)
		}(key)
		go func(k string) {
			defer wg.Done()
			_ = s.Has(k)
		}(key)
	}
	wg.Wait()
	if !s.Has("42") {
		t.Fatal("missing 42")
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_14", "concurrency_race", "DATA_RACE",
            "Fix WaitGroup Add called inside goroutine causing premature Wait return.",
            """
package knurltask

import (
	"sync"
	"sync/atomic"
)

func CountDone(n int) int {
	var done atomic.Int64
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		go func() {
			wg.Add(1)
			defer wg.Done()
			done.Add(1)
		}()
	}
	wg.Wait()
	return int(done.Load())
}
""",
            """
package knurltask

import (
	"sync"
	"sync/atomic"
)

func CountDone(n int) int {
	var done atomic.Int64
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			done.Add(1)
		}()
	}
	wg.Wait()
	return int(done.Load())
}
""",
            """
package knurltask

import "testing"

func TestCountDone(t *testing.T) {
	for i := 0; i < 20; i++ {
		if got := CountDone(50); got != 50 {
			t.Fatalf("want 50, got %d", got)
		}
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_race_15", "concurrency_race", "DATA_RACE",
            "Fix concurrent stats accumulator race in StatsBox.",
            """
package knurltask

type StatsBox struct {
	count int
	sum   int
}

func (s *StatsBox) Record(v int) {
	s.count++
	s.sum += v
}

func (s *StatsBox) Mean() float64 {
	if s.count == 0 {
		return 0
	}
	return float64(s.sum) / float64(s.count)
}
""",
            """
package knurltask

import "sync"

type StatsBox struct {
	mu    sync.Mutex
	count int
	sum   int
}

func (s *StatsBox) Record(v int) {
	s.mu.Lock()
	s.count++
	s.sum += v
	s.mu.Unlock()
}

func (s *StatsBox) Mean() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.count == 0 {
		return 0
	}
	return float64(s.sum) / float64(s.count)
}
""",
            """
package knurltask

import (
	"sync"
	"testing"
)

func TestStatsBox(t *testing.T) {
	var sb StatsBox
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sb.Record(10)
			_ = sb.Mean()
		}()
	}
	wg.Wait()
	if got := sb.Mean(); got != 10 {
		t.Fatalf("want 10, got %v", got)
	}
}
""",
            allow_race_fail=True,
        ),
    ]


def build_interface_receiver_tasks() -> list[dict[str, Any]]:
    """15 interface satisfaction, receiver, and type-assertion tasks."""
    return [
        _task(
            "go_iface_01", "interfaces_receivers", "COMPILE",
            "Fix pointer receiver interface satisfaction for Formatter.",
            """
package knurltask

type Formatter interface {
	Format() string
}

type Badge struct {
	Label string
}

func (b *Badge) Format() string {
	return "[" + b.Label + "]"
}

func RenderAll(items []Badge) []string {
	out := make([]string, 0, len(items))
	for _, it := range items {
		var f Formatter = it
		out = append(out, f.Format())
	}
	return out
}
""",
            """
package knurltask

type Formatter interface {
	Format() string
}

type Badge struct {
	Label string
}

func (b Badge) Format() string {
	return "[" + b.Label + "]"
}

func RenderAll(items []Badge) []string {
	out := make([]string, 0, len(items))
	for _, it := range items {
		var f Formatter = it
		out = append(out, f.Format())
	}
	return out
}
""",
            """
package knurltask

import (
	"reflect"
	"testing"
)

func TestRenderAll(t *testing.T) {
	got := RenderAll([]Badge{{Label: "go"}, {Label: "rust"}})
	want := []string{"[go]", "[rust]"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("want %v, got %v", want, got)
	}
}
""",
        ),
        _task(
            "go_iface_02", "interfaces_receivers", "COMPILE",
            "Fix missing method required to implement Store interface.",
            """
package knurltask

type Store interface {
	Put(k, v string)
	Get(k string) (string, bool)
	Len() int
}

type MemStore struct {
	m map[string]string
}

func NewMemStore() Store {
	return &MemStore{m: make(map[string]string)}
}

func (s *MemStore) Put(k, v string) { s.m[k] = v }
func (s *MemStore) Get(k string) (string, bool) {
	v, ok := s.m[k]
	return v, ok
}
""",
            """
package knurltask

type Store interface {
	Put(k, v string)
	Get(k string) (string, bool)
	Len() int
}

type MemStore struct {
	m map[string]string
}

func NewMemStore() Store {
	return &MemStore{m: make(map[string]string)}
}

func (s *MemStore) Put(k, v string) { s.m[k] = v }
func (s *MemStore) Get(k string) (string, bool) {
	v, ok := s.m[k]
	return v, ok
}
func (s *MemStore) Len() int { return len(s.m) }
""",
            """
package knurltask

import "testing"

func TestMemStore(t *testing.T) {
	s := NewMemStore()
	s.Put("a", "1")
	v, ok := s.Get("a")
	if !ok || v != "1" || s.Len() != 1 {
		t.Fatalf("unexpected store state: v=%s ok=%v len=%d", v, ok, s.Len())
	}
}
""",
        ),
        _task(
            "go_iface_03", "interfaces_receivers", "COMPILE",
            "Fix io.Writer Write signature mismatch in ByteCounter.",
            """
package knurltask

import "io"

type ByteCounter struct {
	Total int
}

func (c *ByteCounter) Write(p []byte) int {
	c.Total += len(p)
	return len(p)
}

func CountWritten(msg string) int {
	var bc ByteCounter
	var w io.Writer = &bc
	_, _ = w.Write([]byte(msg))
	return bc.Total
}
""",
            """
package knurltask

import "io"

type ByteCounter struct {
	Total int
}

func (c *ByteCounter) Write(p []byte) (int, error) {
	c.Total += len(p)
	return len(p), nil
}

func CountWritten(msg string) int {
	var bc ByteCounter
	var w io.Writer = &bc
	_, _ = w.Write([]byte(msg))
	return bc.Total
}
""",
            """
package knurltask

import "testing"

func TestCountWritten(t *testing.T) {
	if got := CountWritten("knurl"); got != 5 {
		t.Fatalf("want 5, got %d", got)
	}
}
""",
        ),
        _task(
            "go_iface_04", "interfaces_receivers", "COMPILE",
            "Fix sort.Interface implementation for TaskList.",
            """
package knurltask

import "sort"

type Task struct {
	Name     string
	Priority int
}

type TaskList []Task

func (t TaskList) Len() int           { return len(t) }
func (t TaskList) Less(i, j int) int  { return t[i].Priority - t[j].Priority }
func (t TaskList) Swap(i, j int)      { t[i], t[j] = t[j], t[i] }

func SortTasks(tasks []Task) []Task {
	cp := append([]Task(nil), tasks...)
	sort.Sort(TaskList(cp))
	return cp
}
""",
            """
package knurltask

import "sort"

type Task struct {
	Name     string
	Priority int
}

type TaskList []Task

func (t TaskList) Len() int           { return len(t) }
func (t TaskList) Less(i, j int) bool { return t[i].Priority < t[j].Priority }
func (t TaskList) Swap(i, j int)      { t[i], t[j] = t[j], t[i] }

func SortTasks(tasks []Task) []Task {
	cp := append([]Task(nil), tasks...)
	sort.Sort(TaskList(cp))
	return cp
}
""",
            """
package knurltask

import "testing"

func TestSortTasks(t *testing.T) {
	got := SortTasks([]Task{{Name: "low", Priority: 3}, {Name: "hi", Priority: 1}})
	if got[0].Name != "hi" || got[1].Name != "low" {
		t.Fatalf("unexpected order: %+v", got)
	}
}
""",
        ),
        _task(
            "go_iface_05", "interfaces_receivers", "COMPILE",
            "Fix type switch on any value to extract integer totals safely.",
            """
package knurltask

func SumAny(vals []any) int {
	total := 0
	for _, v := range vals {
		switch x := v.(type) {
		case int:
			total += x
		case int32:
			total += x
		case int64:
			total += x
		}
	}
	return total
}
""",
            """
package knurltask

func SumAny(vals []any) int {
	total := 0
	for _, v := range vals {
		switch x := v.(type) {
		case int:
			total += x
		case int32:
			total += int(x)
		case int64:
			total += int(x)
		}
	}
	return total
}
""",
            """
package knurltask

import "testing"

func TestSumAny(t *testing.T) {
	if got := SumAny([]any{1, int32(2), int64(3), "skip"}); got != 6 {
		t.Fatalf("want 6, got %d", got)
	}
}
""",
        ),
        _task(
            "go_iface_06", "interfaces_receivers", "COMPILE",
            "Fix ambiguous embedded method call between two embedded structs.",
            """
package knurltask

type Named struct{ Name string }
func (n Named) Label() string { return n.Name }

type Tagged struct{ Tag string }
func (t Tagged) Label() string { return t.Tag }

type Service struct {
	Named
	Tagged
}

func DescribeService(s Service) string {
	return s.Label() + ":" + s.Tagged.Label()
}
""",
            """
package knurltask

type Named struct{ Name string }
func (n Named) Label() string { return n.Name }

type Tagged struct{ Tag string }
func (t Tagged) Label() string { return t.Tag }

type Service struct {
	Named
	Tagged
}

func DescribeService(s Service) string {
	return s.Named.Label() + ":" + s.Tagged.Label()
}
""",
            """
package knurltask

import "testing"

func TestDescribeService(t *testing.T) {
	s := Service{Named: Named{Name: "api"}, Tagged: Tagged{Tag: "v1"}}
	if got := DescribeService(s); got != "api:v1" {
		t.Fatalf("want api:v1, got %s", got)
	}
}
""",
        ),
        _task(
            "go_iface_07", "interfaces_receivers", "COMPILE",
            "Fix fmt.Stringer return type and use in Describe.",
            """
package knurltask

import "fmt"

type Version struct {
	Major int
	Minor int
}

func (v Version) String() (string, error) {
	return fmt.Sprintf("v%d.%d", v.Major, v.Minor), nil
}

func FormatVersion(v Version) string {
	var s fmt.Stringer = v
	return s.String()
}
""",
            """
package knurltask

import "fmt"

type Version struct {
	Major int
	Minor int
}

func (v Version) String() string {
	return fmt.Sprintf("v%d.%d", v.Major, v.Minor)
}

func FormatVersion(v Version) string {
	var s fmt.Stringer = v
	return s.String()
}
""",
            """
package knurltask

import "testing"

func TestFormatVersion(t *testing.T) {
	if got := FormatVersion(Version{Major: 1, Minor: 4}); got != "v1.4" {
		t.Fatalf("want v1.4, got %s", got)
	}
}
""",
        ),
        _task(
            "go_iface_08", "interfaces_receivers", "COMPILE",
            "Fix slice-of-concrete to slice-of-interface conversion error.",
            """
package knurltask

type Greeter interface {
	Greet() string
}

type Person struct{ Name string }

func (p Person) Greet() string { return "hi " + p.Name }

func GreetAll(gs []Greeter) []string {
	out := make([]string, len(gs))
	for i, g := range gs {
		out[i] = g.Greet()
	}
	return out
}

func GreetPeople(ps []Person) []string {
	return GreetAll(ps)
}
""",
            """
package knurltask

type Greeter interface {
	Greet() string
}

type Person struct{ Name string }

func (p Person) Greet() string { return "hi " + p.Name }

func GreetAll(gs []Greeter) []string {
	out := make([]string, len(gs))
	for i, g := range gs {
		out[i] = g.Greet()
	}
	return out
}

func GreetPeople(ps []Person) []string {
	gs := make([]Greeter, len(ps))
	for i, p := range ps {
		gs[i] = p
	}
	return GreetAll(gs)
}
""",
            """
package knurltask

import (
	"reflect"
	"testing"
)

func TestGreetPeople(t *testing.T) {
	got := GreetPeople([]Person{{Name: "ada"}, {Name: "rob"}})
	if !reflect.DeepEqual(got, []string{"hi ada", "hi rob"}) {
		t.Fatalf("unexpected %v", got)
	}
}
""",
        ),
        _task(
            "go_iface_09", "interfaces_receivers", "COMPILE",
            "Fix functional adapter type implementing Handler interface.",
            """
package knurltask

type Handler interface {
	Handle(input string) string
}

type HandlerFunc func(string) string

func (f HandlerFunc) Run(input string) string {
	return f(input)
}

func Apply(h Handler, s string) string {
	return h.Handle(s)
}

func UpperApply(s string) string {
	var h Handler = HandlerFunc(func(x string) string { return x + "!" })
	return Apply(h, s)
}
""",
            """
package knurltask

type Handler interface {
	Handle(input string) string
}

type HandlerFunc func(string) string

func (f HandlerFunc) Handle(input string) string {
	return f(input)
}

func Apply(h Handler, s string) string {
	return h.Handle(s)
}

func UpperApply(s string) string {
	var h Handler = HandlerFunc(func(x string) string { return x + "!" })
	return Apply(h, s)
}
""",
            """
package knurltask

import "testing"

func TestUpperApply(t *testing.T) {
	if got := UpperApply("go"); got != "go!" {
		t.Fatalf("want go!, got %s", got)
	}
}
""",
        ),
        _task(
            "go_iface_10", "interfaces_receivers", "COMPILE",
            "Fix method receiver mutation lost on value receiver.",
            """
package knurltask

type Accumulator interface {
	Add(n int)
	Total() int
}

type SumBox struct {
	sum int
}

func (s SumBox) Add(n int)  { s.sum += n }
func (s SumBox) Total() int { return s.sum }

func SumAll(nums []int) int {
	var box SumBox
	var acc Accumulator = box
	for _, n := range nums {
		acc.Add(n)
	}
	return acc.Total()
}
""",
            """
package knurltask

type Accumulator interface {
	Add(n int)
	Total() int
}

type SumBox struct {
	sum int
}

func (s *SumBox) Add(n int)  { s.sum += n }
func (s *SumBox) Total() int { return s.sum }

func SumAll(nums []int) int {
	var box SumBox
	var acc Accumulator = &box
	for _, n := range nums {
		acc.Add(n)
	}
	return acc.Total()
}
""",
            """
package knurltask

import "testing"

func TestSumAll(t *testing.T) {
	if got := SumAll([]int{2, 5, 8}); got != 15 {
		t.Fatalf("want 15, got %d", got)
	}
}
""",
            allow_race_fail=True,
        ),
    ]


def build_generics_tasks() -> list[dict[str, Any]]:
    """15 Go generics & type-constraint tasks."""
    return [
        _task(
            "go_gen_01", "generics_constraints", "COMPILE",
            "Constrain generic key type K to comparable in Keys().",
            """
package knurltask

func Keys[K any, V any](m map[K]V) []K {
	out := make([]K, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}
""",
            """
package knurltask

func Keys[K comparable, V any](m map[K]V) []K {
	out := make([]K, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}
""",
            """
package knurltask

import (
	"sort"
	"testing"
)

func TestKeys(t *testing.T) {
	got := Keys(map[string]int{"b": 2, "a": 1})
	sort.Strings(got)
	if len(got) != 2 || got[0] != "a" || got[1] != "b" {
		t.Fatalf("unexpected %v", got)
	}
}
""",
        ),
        _task(
            "go_gen_02", "generics_constraints", "COMPILE",
            "Use cmp.Ordered constraint for generic MaxSlice.",
            """
package knurltask

func MaxSlice[T any](xs []T) (T, bool) {
	var zero T
	if len(xs) == 0 {
		return zero, false
	}
	best := xs[0]
	for _, x := range xs[1:] {
		if x > best {
			best = x
		}
	}
	return best, true
}
""",
            """
package knurltask

import "cmp"

func MaxSlice[T cmp.Ordered](xs []T) (T, bool) {
	var zero T
	if len(xs) == 0 {
		return zero, false
	}
	best := xs[0]
	for _, x := range xs[1:] {
		if x > best {
			best = x
		}
	}
	return best, true
}
""",
            """
package knurltask

import "testing"

func TestMaxSlice(t *testing.T) {
	v, ok := MaxSlice([]int{3, 9, 4})
	if !ok || v != 9 {
		t.Fatalf("want 9, got %d (%v)", v, ok)
	}
	s, ok := MaxSlice([]string{"a", "z", "m"})
	if !ok || s != "z" {
		t.Fatalf("want z, got %s", s)
	}
	if _, ok := MaxSlice([]int(nil)); ok {
		t.Fatal("expected false for empty")
	}
}
""",
        ),
        _task(
            "go_gen_03", "generics_constraints", "COMPILE",
            "Use underlying-type tilde (~) in Number constraint so defined numeric types compile.",
            """
package knurltask

type Number interface {
	int | int64 | float64
}

type Cents int64

func SumNumbers[T Number](xs []T) T {
	var total T
	for _, x := range xs {
		total += x
	}
	return total
}

func TotalCents(xs []Cents) Cents {
	return SumNumbers(xs)
}
""",
            """
package knurltask

type Number interface {
	~int | ~int64 | ~float64
}

type Cents int64

func SumNumbers[T Number](xs []T) T {
	var total T
	for _, x := range xs {
		total += x
	}
	return total
}

func TotalCents(xs []Cents) Cents {
	return SumNumbers(xs)
}
""",
            """
package knurltask

import "testing"

func TestTotalCents(t *testing.T) {
	if got := TotalCents([]Cents{100, 250, 50}); got != 400 {
		t.Fatalf("want 400, got %d", got)
	}
}
""",
        ),
        _task(
            "go_gen_04", "generics_constraints", "COMPILE",
            "Fix missing type parameter on generic Stack receiver methods.",
            """
package knurltask

type Stack[T any] struct {
	items []T
}

func (s *Stack) Push(v T) {
	s.items = append(s.items, v)
}

func (s *Stack) Pop() (T, bool) {
	var zero T
	if len(s.items) == 0 {
		return zero, false
	}
	last := s.items[len(s.items)-1]
	s.items = s.items[:len(s.items)-1]
	return last, true
}
""",
            """
package knurltask

type Stack[T any] struct {
	items []T
}

func (s *Stack[T]) Push(v T) {
	s.items = append(s.items, v)
}

func (s *Stack[T]) Pop() (T, bool) {
	var zero T
	if len(s.items) == 0 {
		return zero, false
	}
	last := s.items[len(s.items)-1]
	s.items = s.items[:len(s.items)-1]
	return last, true
}
""",
            """
package knurltask

import "testing"

func TestStack(t *testing.T) {
	var s Stack[string]
	s.Push("a")
	s.Push("b")
	v, ok := s.Pop()
	if !ok || v != "b" {
		t.Fatalf("want b, got %s", v)
	}
}
""",
        ),
        _task(
            "go_gen_05", "generics_constraints", "COMPILE",
            "Fix generic Contains constraint requiring comparable.",
            """
package knurltask

func Contains[T any](xs []T, target T) bool {
	for _, x := range xs {
		if x == target {
			return true
		}
	}
	return false
}
""",
            """
package knurltask

func Contains[T comparable](xs []T, target T) bool {
	for _, x := range xs {
		if x == target {
			return true
		}
	}
	return false
}
""",
            """
package knurltask

import "testing"

func TestContains(t *testing.T) {
	if !Contains([]string{"go", "ts"}, "go") {
		t.Fatal("expected true")
	}
	if Contains([]int{1, 2, 3}, 9) {
		t.Fatal("expected false")
	}
}
""",
        ),
        _task(
            "go_gen_06", "generics_constraints", "COMPILE",
            "Fix generic MapSlice return type and slice element type.",
            """
package knurltask

func MapSlice[T any, U any](xs []T, fn func(T) U) []T {
	out := make([]U, len(xs))
	for i, x := range xs {
		out[i] = fn(x)
	}
	return out
}
""",
            """
package knurltask

func MapSlice[T any, U any](xs []T, fn func(T) U) []U {
	out := make([]U, len(xs))
	for i, x := range xs {
		out[i] = fn(x)
	}
	return out
}
""",
            """
package knurltask

import (
	"reflect"
	"testing"
)

func TestMapSlice(t *testing.T) {
	got := MapSlice([]string{"a", "bc"}, func(s string) int { return len(s) })
	if !reflect.DeepEqual(got, []int{1, 2}) {
		t.Fatalf("unexpected %v", got)
	}
}
""",
        ),
        _task(
            "go_gen_07", "generics_constraints", "COMPILE",
            "Fix generic Unique preserving order with comparable constraint.",
            """
package knurltask

func Unique[T any](xs []T) []T {
	seen := make(map[T]struct{}, len(xs))
	out := make([]T, 0, len(xs))
	for _, x := range xs {
		if _, ok := seen[x]; !ok {
			seen[x] = struct{}{}
			out = append(out, x)
		}
	}
	return out
}
""",
            """
package knurltask

func Unique[T comparable](xs []T) []T {
	seen := make(map[T]struct{}, len(xs))
	out := make([]T, 0, len(xs))
	for _, x := range xs {
		if _, ok := seen[x]; !ok {
			seen[x] = struct{}{}
			out = append(out, x)
		}
	}
	return out
}
""",
            """
package knurltask

import (
	"reflect"
	"testing"
)

func TestUnique(t *testing.T) {
	got := Unique([]int{3, 1, 3, 2, 1})
	if !reflect.DeepEqual(got, []int{3, 1, 2}) {
		t.Fatalf("unexpected %v", got)
	}
}
""",
        ),
        _task(
            "go_gen_08", "generics_constraints", "COMPILE",
            "Fix generic Filter preserving custom slice type using ~[]E constraint.",
            """
package knurltask

type Tags []string

func FilterSlice[S []E, E any](xs S, keep func(E) bool) S {
	var out S
	for _, x := range xs {
		if keep(x) {
			out = append(out, x)
		}
	}
	return out
}

func LongTags(t Tags) Tags {
	return FilterSlice(t, func(s string) bool { return len(s) >= 3 })
}
""",
            """
package knurltask

type Tags []string

func FilterSlice[S ~[]E, E any](xs S, keep func(E) bool) S {
	var out S
	for _, x := range xs {
		if keep(x) {
			out = append(out, x)
		}
	}
	return out
}

func LongTags(t Tags) Tags {
	return FilterSlice(t, func(s string) bool { return len(s) >= 3 })
}
""",
            """
package knurltask

import (
	"reflect"
	"testing"
)

func TestLongTags(t *testing.T) {
	got := LongTags(Tags{"go", "rust", "ts", "zig"})
	if !reflect.DeepEqual(got, Tags{"rust", "zig"}) {
		t.Fatalf("unexpected %v", got)
	}
}
""",
        ),
        _task(
            "go_gen_09", "generics_constraints", "COMPILE",
            "Fix generic GroupBy key constraint.",
            """
package knurltask

func GroupBy[T any, K any](xs []T, keyFn func(T) K) map[K][]T {
	out := make(map[K][]T)
	for _, x := range xs {
		k := keyFn(x)
		out[k] = append(out[k], x)
	}
	return out
}
""",
            """
package knurltask

func GroupBy[T any, K comparable](xs []T, keyFn func(T) K) map[K][]T {
	out := make(map[K][]T)
	for _, x := range xs {
		k := keyFn(x)
		out[k] = append(out[k], x)
	}
	return out
}
""",
            """
package knurltask

import "testing"

func TestGroupBy(t *testing.T) {
	g := GroupBy([]string{"go", "ts", "gcc"}, func(s string) byte { return s[0] })
	if len(g['g']) != 2 || len(g['t']) != 1 {
		t.Fatalf("unexpected %v", g)
	}
}
""",
        ),
        _task(
            "go_gen_10", "generics_constraints", "COMPILE",
            "Fix generic Result[T] constructor type parameter.",
            """
package knurltask

type Result[T any] struct {
	Value T
	Err   error
}

func Ok[T any](v T) Result {
	return Result[T]{Value: v}
}

func Err[T any](err error) Result[T] {
	return Result[T]{Err: err}
}
""",
            """
package knurltask

type Result[T any] struct {
	Value T
	Err   error
}

func Ok[T any](v T) Result[T] {
	return Result[T]{Value: v}
}

func Err[T any](err error) Result[T] {
	return Result[T]{Err: err}
}
""",
            """
package knurltask

import (
	"errors"
	"testing"
)

func TestResult(t *testing.T) {
	r := Ok(42)
	if r.Err != nil || r.Value != 42 {
		t.Fatalf("bad ok: %+v", r)
	}
	e := Err[int](errors.New("fail"))
	if e.Err == nil {
		t.Fatal("expected error")
	}
}
""",
        ),
    ]


def build_errors_slices_channels_tasks() -> list[dict[str, Any]]:
    """25 errors_wrapping + slices_maps_nil + channels_context tasks (total 60 hard locked Go tasks)."""
    return [
        # --- errors_wrapping (10 tasks) ---
        _task(
            "go_err_01", "errors_wrapping", "WRAP_ERR",
            "Fix %v error wrapping so errors.Is detects sentinel ErrNotFound.",
            """
package knurltask

import (
	"errors"
	"fmt"
)

var ErrNotFound = errors.New("not found")

func LookupUser(users map[string]string, id string) (string, error) {
	name, ok := users[id]
	if !ok {
		return "", fmt.Errorf("user %s: %v", id, ErrNotFound)
	}
	return name, nil
}
""",
            """
package knurltask

import (
	"errors"
	"fmt"
)

var ErrNotFound = errors.New("not found")

func LookupUser(users map[string]string, id string) (string, error) {
	name, ok := users[id]
	if !ok {
		return "", fmt.Errorf("user %s: %w", id, ErrNotFound)
	}
	return name, nil
}
""",
            """
package knurltask

import (
	"errors"
	"testing"
)

func TestLookupUser(t *testing.T) {
	_, err := LookupUser(map[string]string{"1": "ada"}, "2")
	if !errors.Is(err, ErrNotFound) {
		t.Fatalf("expected ErrNotFound wrap, got %v", err)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_err_02", "errors_wrapping", "COMPILE",
            "Fix custom OpError Error() method and Unwrap() for errors.As / errors.Is.",
            """
package knurltask

import "fmt"

type OpError struct {
	Op  string
	Err error
}

func (e *OpError) Message() string {
	return fmt.Sprintf("%s: %v", e.Op, e.Err)
}

func WrapOp(op string, err error) error {
	return &OpError{Op: op, Err: err}
}
""",
            """
package knurltask

import "fmt"

type OpError struct {
	Op  string
	Err error
}

func (e *OpError) Error() string {
	return fmt.Sprintf("%s: %v", e.Op, e.Err)
}

func (e *OpError) Unwrap() error {
	return e.Err
}

func WrapOp(op string, err error) error {
	return &OpError{Op: op, Err: err}
}
""",
            """
package knurltask

import (
	"errors"
	"testing"
)

func TestWrapOp(t *testing.T) {
	root := errors.New("disk full")
	err := WrapOp("save", root)
	var opErr *OpError
	if !errors.As(err, &opErr) || opErr.Op != "save" {
		t.Fatalf("errors.As failed: %v", err)
	}
	if !errors.Is(err, root) {
		t.Fatalf("errors.Is failed: %v", err)
	}
}
""",
        ),
        _task(
            "go_err_03", "errors_wrapping", "COMPILE",
            "Fix errors.As target type mismatch when inspecting HTTPStatusError.",
            """
package knurltask

import (
	"errors"
	"fmt"
)

type HTTPStatusError struct {
	Code int
}

func (e *HTTPStatusError) Error() string {
	return fmt.Sprintf("http %d", e.Code)
}

func ExtractStatusCode(err error) (int, bool) {
	var target *HTTPStatusError
	if errors.As(err, target) {
		return target.Code, true
	}
	return 0, false
}
""",
            """
package knurltask

import (
	"errors"
	"fmt"
)

type HTTPStatusError struct {
	Code int
}

func (e *HTTPStatusError) Error() string {
	return fmt.Sprintf("http %d", e.Code)
}

func ExtractStatusCode(err error) (int, bool) {
	var target *HTTPStatusError
	if errors.As(err, &target) {
		return target.Code, true
	}
	return 0, false
}
""",
            """
package knurltask

import (
	"fmt"
	"testing"
)

func TestExtractStatusCode(t *testing.T) {
	err := fmt.Errorf("request failed: %w", &HTTPStatusError{Code: 429})
	code, ok := ExtractStatusCode(err)
	if !ok || code != 429 {
		t.Fatalf("want 429, got %d (%v)", code, ok)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_err_04", "errors_wrapping", "TYPED_NIL",
            "Fix typed-nil error return trap in ValidatePort.",
            """
package knurltask

import "fmt"

type ValidationError struct {
	Field string
}

func (e *ValidationError) Error() string {
	return fmt.Sprintf("invalid %s", e.Field)
}

func ValidatePort(port int) error {
	var err *ValidationError
	if port < 1 || port > 65535 {
		err = &ValidationError{Field: "port"}
	}
	return err
}
""",
            """
package knurltask

import "fmt"

type ValidationError struct {
	Field string
}

func (e *ValidationError) Error() string {
	return fmt.Sprintf("invalid %s", e.Field)
}

func ValidatePort(port int) error {
	if port < 1 || port > 65535 {
		return &ValidationError{Field: "port"}
	}
	return nil
}
""",
            """
package knurltask

import "testing"

func TestValidatePort(t *testing.T) {
	if err := ValidatePort(8080); err != nil {
		t.Fatalf("expected nil error for 8080, got %#v", err)
	}
	if err := ValidatePort(0); err == nil {
		t.Fatal("expected error for 0")
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_err_05", "errors_wrapping", "COMPILE",
            "Fix multi-error aggregation with errors.Join.",
            """
package knurltask

import "errors"

func ValidateAll(checks []func() error) error {
	var errs []string
	for _, fn := range checks {
		if err := fn(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
""",
            """
package knurltask

import "errors"

func ValidateAll(checks []func() error) error {
	var errs []error
	for _, fn := range checks {
		if err := fn(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}
""",
            """
package knurltask

import (
	"errors"
	"testing"
)

func TestValidateAll(t *testing.T) {
	e1 := errors.New("e1")
	e2 := errors.New("e2")
	err := ValidateAll([]func() error{
		func() error { return e1 },
		func() error { return nil },
		func() error { return e2 },
	})
	if !errors.Is(err, e1) || !errors.Is(err, e2) {
		t.Fatalf("expected both errors joined, got %v", err)
	}
}
""",
        ),
        # --- slices_maps_nil (10 tasks) ---
        _task(
            "go_nil_01", "slices_maps_nil", "NIL_MAP",
            "Fix panic assigning to uninitialized nil map.",
            """
package knurltask

func WordCounts(words []string) map[string]int {
	var counts map[string]int
	for _, w := range words {
		counts[w]++
	}
	return counts
}
""",
            """
package knurltask

func WordCounts(words []string) map[string]int {
	counts := make(map[string]int, len(words))
	for _, w := range words {
		counts[w]++
	}
	return counts
}
""",
            """
package knurltask

import "testing"

func TestWordCounts(t *testing.T) {
	m := WordCounts([]string{"go", "rust", "go"})
	if m["go"] != 2 || m["rust"] != 1 {
		t.Fatalf("unexpected %v", m)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_nil_02", "slices_maps_nil", "COMPILE",
            "Fix int/int64/float64 arithmetic type mismatch in AverageBytes.",
            """
package knurltask

func AverageBytes(sizes []int64) float64 {
	if len(sizes) == 0 {
		return 0
	}
	var sum int64
	for _, s := range sizes {
		sum += s
	}
	return sum / len(sizes)
}
""",
            """
package knurltask

func AverageBytes(sizes []int64) float64 {
	if len(sizes) == 0 {
		return 0
	}
	var sum int64
	for _, s := range sizes {
		sum += s
	}
	return float64(sum) / float64(len(sizes))
}
""",
            """
package knurltask

import "testing"

func TestAverageBytes(t *testing.T) {
	if got := AverageBytes([]int64{10, 15}); got != 12.5 {
		t.Fatalf("want 12.5, got %v", got)
	}
}
""",
        ),
        _task(
            "go_nil_03", "slices_maps_nil", "COMPILE",
            "Fix string/byte slice conversion and unused variable error in ReverseASCII.",
            """
package knurltask

func ReverseASCII(s string) string {
	b := []byte(s)
	n := len(b)
	for i, j := 0, len(b)-1; i < j; i, j = i+1, j-1 {
		b[i], b[j] = b[j], b[i]
	}
	return b
}
""",
            """
package knurltask

func ReverseASCII(s string) string {
	b := []byte(s)
	for i, j := 0, len(b)-1; i < j; i, j = i+1, j-1 {
		b[i], b[j] = b[j], b[i]
	}
	return string(b)
}
""",
            """
package knurltask

import "testing"

func TestReverseASCII(t *testing.T) {
	if got := ReverseASCII("knurl"); got != "lrunk" {
		t.Fatalf("want lrunk, got %s", got)
	}
}
""",
        ),
        _task(
            "go_nil_04", "slices_maps_nil", "COMPILE",
            "Fix cannot-assign-to-struct-field-in-map error.",
            """
package knurltask

type Bucket struct {
	Count int
}

func TallyKeys(keys []string) map[string]Bucket {
	m := make(map[string]Bucket)
	for _, k := range keys {
		m[k].Count++
	}
	return m
}
""",
            """
package knurltask

type Bucket struct {
	Count int
}

func TallyKeys(keys []string) map[string]Bucket {
	m := make(map[string]Bucket)
	for _, k := range keys {
		b := m[k]
		b.Count++
		m[k] = b
	}
	return m
}
""",
            """
package knurltask

import "testing"

func TestTallyKeys(t *testing.T) {
	m := TallyKeys([]string{"a", "b", "a"})
	if m["a"].Count != 2 || m["b"].Count != 1 {
		t.Fatalf("unexpected %+v", m)
	}
}
""",
        ),
        _task(
            "go_nil_05", "slices_maps_nil", "SLICE_ALIAS",
            "Fix slice aliasing bug when appending to sub-slice without full-slice expression.",
            """
package knurltask

func AppendCopy(base []int, extra int) []int {
	prefix := base[:len(base)-1]
	return append(prefix, extra)
}
""",
            """
package knurltask

func AppendCopy(base []int, extra int) []int {
	if len(base) == 0 {
		return []int{extra}
	}
	out := make([]int, len(base))
	copy(out, base[:len(base)-1])
	out[len(base)-1] = extra
	return out
}
""",
            """
package knurltask

import (
	"reflect"
	"testing"
)

func TestAppendCopy(t *testing.T) {
	orig := []int{1, 2, 3}
	got := AppendCopy(orig, 99)
	if !reflect.DeepEqual(got, []int{1, 2, 99}) {
		t.Fatalf("unexpected got %v", got)
	}
	if !reflect.DeepEqual(orig, []int{1, 2, 3}) {
		t.Fatalf("orig was mutated: %v", orig)
	}
}
""",
            allow_race_fail=True,
        ),
        # --- channels_context (10 tasks) ---
        _task(
            "go_chan_01", "channels_context", "COMPILE",
            "Fix directional channel send/receive mismatch in ProduceInts.",
            """
package knurltask

func ProduceInts(n int, out <-chan int) {
	defer close(out)
	for i := 0; i < n; i++ {
		out <- i
	}
}
""",
            """
package knurltask

func ProduceInts(n int, out chan<- int) {
	defer close(out)
	for i := 0; i < n; i++ {
		out <- i
	}
}
""",
            """
package knurltask

import "testing"

func TestProduceInts(t *testing.T) {
	ch := make(chan int, 4)
	go ProduceInts(4, ch)
	sum := 0
	for v := range ch {
		sum += v
	}
	if sum != 6 {
		t.Fatalf("want 6, got %d", sum)
	}
}
""",
        ),
        _task(
            "go_chan_02", "channels_context", "COMPILE",
            "Fix context cancellation handling in CollectWithContext.",
            """
package knurltask

import "context"

func CollectWithContext(ctx context.Context, in <-chan int) ([]int, error) {
	var out []int
	for {
		select {
		case <-ctx.Done:
			return out, ctx.Err()
		case v, ok := <-in:
			if !ok {
				return out, nil
			}
			out = append(out, v)
		}
	}
}
""",
            """
package knurltask

import "context"

func CollectWithContext(ctx context.Context, in <-chan int) ([]int, error) {
	var out []int
	for {
		select {
		case <-ctx.Done():
			return out, ctx.Err()
		case v, ok := <-in:
			if !ok {
				return out, nil
			}
			out = append(out, v)
		}
	}
}
""",
            """
package knurltask

import (
	"context"
	"testing"
)

func TestCollectWithContext(t *testing.T) {
	ch := make(chan int, 2)
	ch <- 10
	ch <- 20
	close(ch)
	got, err := CollectWithContext(context.Background(), ch)
	if err != nil || len(got) != 2 || got[0] != 10 || got[1] != 20 {
		t.Fatalf("unexpected got=%v err=%v", got, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = CollectWithContext(ctx, make(chan int))
	if err == nil {
		t.Fatal("expected context error")
	}
}
""",
        ),
        _task(
            "go_chan_03", "channels_context", "DEADLOCK",
            "Fix unbuffered channel deadlock in SingleReply.",
            """
package knurltask

func SingleReply(x int) int {
	ch := make(chan int)
	ch <- x * 2
	return <-ch
}
""",
            """
package knurltask

func SingleReply(x int) int {
	ch := make(chan int, 1)
	ch <- x * 2
	return <-ch
}
""",
            """
package knurltask

import "testing"

func TestSingleReply(t *testing.T) {
	if got := SingleReply(21); got != 42 {
		t.Fatalf("want 42, got %d", got)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_chan_04", "channels_context", "CHANNEL_CLOSE",
            "Fix fan-in channel close panic when multiple producers finish.",
            """
package knurltask

import "sync"

func FanIn(channels ...<-chan int) []int {
	merged := make(chan int)
	var wg sync.WaitGroup
	for _, ch := range channels {
		wg.Add(1)
		go func(c <-chan int) {
			defer wg.Done()
			for v := range c {
				merged <- v
			}
			close(merged)
		}(ch)
	}
	var out []int
	for v := range merged {
		out = append(out, v)
	}
	wg.Wait()
	return out
}
""",
            """
package knurltask

import "sync"

func FanIn(channels ...<-chan int) []int {
	merged := make(chan int)
	var wg sync.WaitGroup
	for _, ch := range channels {
		wg.Add(1)
		go func(c <-chan int) {
			defer wg.Done()
			for v := range c {
				merged <- v
			}
		}(ch)
	}
	go func() {
		wg.Wait()
		close(merged)
	}()
	var out []int
	for v := range merged {
		out = append(out, v)
	}
	return out
}
""",
            """
package knurltask

import "testing"

func TestFanIn(t *testing.T) {
	a := make(chan int, 2)
	b := make(chan int, 2)
	a <- 1
	a <- 2
	close(a)
	b <- 3
	b <- 4
	close(b)
	got := FanIn(a, b)
	sum := 0
	for _, v := range got {
		sum += v
	}
	if len(got) != 4 || sum != 10 {
		t.Fatalf("unexpected %v", got)
	}
}
""",
            allow_race_fail=True,
        ),
        _task(
            "go_chan_05", "channels_context", "COMPILE",
            "Fix context timeout helper returning canceled error cleanly.",
            """
package knurltask

import (
	"context"
	"time"
)

func RunWithTimeout(d time.Duration, fn func(context.Context) int) (int, error) {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	defer cancel()
	done := make(chan int, 1)
	go func() {
		done <- fn(ctx)
	}()
	select {
	case v := <-done:
		return v, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}
""",
            """
package knurltask

import (
	"context"
	"time"
)

func RunWithTimeout(d time.Duration, fn func(context.Context) int) (int, error) {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	defer cancel()
	done := make(chan int, 1)
	go func() {
		done <- fn(ctx)
	}()
	select {
	case v := <-done:
		return v, nil
	case <-ctx.Done():
		return 0, ctx.Err()
	}
}
""",
            """
package knurltask

import (
	"context"
	"testing"
	"time"
)

func TestRunWithTimeout(t *testing.T) {
	v, err := RunWithTimeout(100*time.Millisecond, func(ctx context.Context) int { return 7 })
	if err != nil || v != 7 {
		t.Fatalf("want 7, got %d (%v)", v, err)
	}
}
""",
        ),
    ]


def _verify_one(t: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    cfg = load_go_rewards_config()
    allow_race = bool(t.pop("allow_race_fail", False))
    ok_b, err_b = capture_go_compiler_or_race_error(
        t["broken_code"],
        test_code=t["test_code"],
        allow_runtime_race_failure=allow_race,
    )
    if ok_b:
        return None, f"{t['task_id']}: broken_code unexpectedly passed!"
    t["compiler_error"] = err_b
    go_task = GoTask.from_dict(t)
    res = verify_go_candidate(go_task, t["reference_solution"], rewards_config=cfg, is_raw_code=True)
    if res.anti_cheat_triggered or not res.compile_pass or not res.tests_pass or not res.vet_clean:
        return None, (
            f"{t['task_id']}: ref failed (ac={res.anti_cheat_violations}, comp={res.compile_pass}, "
            f"test={res.tests_pass}, vet={res.vet_clean}) {res.check_stderr[:200]} {res.test_output[:200]} {res.vet_stderr[:200]}"
        )
    return t, None


def main() -> None:
    tasks = (
        build_concurrency_race_tasks()
        + build_interface_receiver_tasks()
        + build_generics_tasks()
        + build_errors_slices_channels_tasks()
    )
    print(f"Verifying {len(tasks)} locked eval_go_v1 tasks with go test -race + go vet (8 workers)...")
    verified: list[dict[str, Any]] = []
    fails: list[str] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_verify_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            item, err = fut.result()
            if err:
                fails.append(err)
            elif item:
                verified.append(item)
            if idx % 10 == 0 or idx == len(tasks):
                print(f"  [{idx:2d}/{len(tasks)}] verified={len(verified)} fails={len(fails)}", flush=True)

    if fails:
        print("FAILURES:")
        for f in fails:
            print("  -", f)
        sys.exit(1)

    verified.sort(key=lambda x: x["task_id"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for row in verified:
            f.write(json.dumps(row) + "\n")
    print(f"SUCCESS: {len(verified)}/{len(tasks)} eval_go_v1 tasks verified -> {OUT_PATH}")


if __name__ == "__main__":
    main()
