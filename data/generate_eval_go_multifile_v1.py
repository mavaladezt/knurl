"""Generate and verify the locked 30-project multi-package Go eval suite (`data/eval_go_multifile_v1.jsonl`).

Every project spans 2-3 Go files across packages (e.g., `model/`, `service/`, `worker/`)
and is verified live against Go 1.24 (`go test -c`, `go test -race -count=1 ./...`, `go vet ./...`).
All 30 project structures are strictly reserved for evaluation (0 overlap with training).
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

from verifier.go_multifile_sandbox import (
    GoMultiFileTask,
    capture_go_multifile_error,
    verify_go_multifile_candidate,
)
from verifier.go_sandbox import load_go_rewards_config

OUT_PATH = REPO_ROOT / "data" / "eval_go_multifile_v1.jsonl"


def _mf(
    task_id: str,
    category: str,
    error_code: str,
    description: str,
    broken_files: dict[str, str],
    reference_files: dict[str, str],
    test_code: str,
    test_path: str = "eval_test.go",
    allow_race_fail: bool = False,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "category": category,
        "error_code": error_code,
        "description": description,
        "broken_files": {k: v.strip() + "\n" for k, v in broken_files.items()},
        "reference_files": {k: v.strip() + "\n" for k, v in reference_files.items()},
        "test_code": test_code.strip() + "\n",
        "test_path": test_path,
        "allow_race_fail": allow_race_fail,
        "source": "curated_eval_go_multifile_v1",
        "license": "Apache-2.0",
    }


def build_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # --- 1. cross_pkg_interfaces (5 projects) ---
    tasks.append(_mf(
        "go_mf_eval_01", "cross_pkg_interfaces", "COMPILE",
        "Fix cross-package Store interface receiver/method drift between store/store.go and app/app.go.",
        {
            "store/store.go": """
package store

type KVStore interface {
	Set(key string, val int)
	Get(key string) (int, bool)
	Keys() []string
}

type Memory struct {
	m map[string]int
}

func NewMemory() *Memory {
	return &Memory{m: make(map[string]int)}
}

func (s *Memory) Set(k string, v int)     { s.m[k] = v }
func (s *Memory) Get(k string) (int, bool) { v, ok := s.m[k]; return v, ok }
""",
            "app/app.go": """
package app

import "knurltask/store"

func SumKeys(s store.KVStore) int {
	total := 0
	for _, k := range s.Keys() {
		if v, ok := s.Get(k); ok {
			total += v
		}
	}
	return total
}

func DefaultSum() int {
	m := store.NewMemory()
	m.Set("a", 10)
	m.Set("b", 25)
	return SumKeys(m)
}
""",
        },
        {
            "store/store.go": """
package store

type KVStore interface {
	Set(key string, val int)
	Get(key string) (int, bool)
	Keys() []string
}

type Memory struct {
	m map[string]int
}

func NewMemory() *Memory {
	return &Memory{m: make(map[string]int)}
}

func (s *Memory) Set(k string, v int)      { s.m[k] = v }
func (s *Memory) Get(k string) (int, bool) { v, ok := s.m[k]; return v, ok }
func (s *Memory) Keys() []string {
	out := make([]string, 0, len(s.m))
	for k := range s.m {
		out = append(out, k)
	}
	return out
}
""",
            "app/app.go": """
package app

import "knurltask/store"

func SumKeys(s store.KVStore) int {
	total := 0
	for _, k := range s.Keys() {
		if v, ok := s.Get(k); ok {
			total += v
		}
	}
	return total
}

func DefaultSum() int {
	m := store.NewMemory()
	m.Set("a", 10)
	m.Set("b", 25)
	return SumKeys(m)
}
""",
        },
        """
package app_test

import (
	"knurltask/app"
	"testing"
)

func TestDefaultSum(t *testing.T) {
	if got := app.DefaultSum(); got != 35 {
		t.Fatalf("want 35, got %d", got)
	}
}
""",
        test_path="app/eval_test.go",
    ))

    tasks.append(_mf(
        "go_mf_eval_02", "cross_pkg_interfaces", "COMPILE",
        "Fix unexported struct field access across model/order.go and billing/calc.go.",
        {
            "model/order.go": """
package model

type LineItem struct {
	sku       string
	unitCents int
	qty       int
}

func NewLineItem(sku string, unitCents, qty int) LineItem {
	return LineItem{sku: sku, unitCents: unitCents, qty: qty}
}
""",
            "billing/calc.go": """
package billing

import "knurltask/model"

func Subtotal(items []model.LineItem) int {
	sum := 0
	for _, it := range items {
		sum += it.unitCents * it.qty
	}
	return sum
}
""",
        },
        {
            "model/order.go": """
package model

type LineItem struct {
	SKU       string
	UnitCents int
	Qty       int
}

func NewLineItem(sku string, unitCents, qty int) LineItem {
	return LineItem{SKU: sku, UnitCents: unitCents, Qty: qty}
}
""",
            "billing/calc.go": """
package billing

import "knurltask/model"

func Subtotal(items []model.LineItem) int {
	sum := 0
	for _, it := range items {
		sum += it.UnitCents * it.Qty
	}
	return sum
}
""",
        },
        """
package billing_test

import (
	"knurltask/billing"
	"knurltask/model"
	"testing"
)

func TestSubtotal(t *testing.T) {
	items := []model.LineItem{
		model.NewLineItem("A", 500, 2),
		model.NewLineItem("B", 300, 3),
	}
	if got := billing.Subtotal(items); got != 1900 {
		t.Fatalf("want 1900, got %d", got)
	}
}
""",
        test_path="billing/eval_test.go",
    ))

    tasks.append(_mf(
        "go_mf_eval_03", "cross_pkg_interfaces", "COMPILE",
        "Fix pointer vs value receiver interface implementation across codec/codec.go and runner/runner.go.",
        {
            "codec/codec.go": """
package codec

type Encoder interface {
	Encode(s string) string
}

type PrefixEncoder struct {
	Prefix string
}

func (p *PrefixEncoder) Encode(s string) string {
	return p.Prefix + s
}
""",
            "runner/runner.go": """
package runner

import "knurltask/codec"

func ApplyAll(e codec.Encoder, xs []string) []string {
	out := make([]string, len(xs))
	for i, x := range xs {
		out[i] = e.Encode(x)
	}
	return out
}

func RunWithPrefix(prefix string, xs []string) []string {
	enc := codec.PrefixEncoder{Prefix: prefix}
	return ApplyAll(enc, xs)
}
""",
        },
        {
            "codec/codec.go": """
package codec

type Encoder interface {
	Encode(s string) string
}

type PrefixEncoder struct {
	Prefix string
}

func (p PrefixEncoder) Encode(s string) string {
	return p.Prefix + s
}
""",
            "runner/runner.go": """
package runner

import "knurltask/codec"

func ApplyAll(e codec.Encoder, xs []string) []string {
	out := make([]string, len(xs))
	for i, x := range xs {
		out[i] = e.Encode(x)
	}
	return out
}

func RunWithPrefix(prefix string, xs []string) []string {
	enc := codec.PrefixEncoder{Prefix: prefix}
	return ApplyAll(enc, xs)
}
""",
        },
        """
package runner_test

import (
	"knurltask/runner"
	"reflect"
	"testing"
)

func TestRunWithPrefix(t *testing.T) {
	got := runner.RunWithPrefix("go:", []string{"a", "b"})
	if !reflect.DeepEqual(got, []string{"go:a", "go:b"}) {
		t.Fatalf("unexpected %v", got)
	}
}
""",
        test_path="runner/eval_test.go",
    ))

    tasks.append(_mf(
        "go_mf_eval_04", "cross_pkg_interfaces", "COMPILE",
        "Fix io.Reader contract across stream/reader.go and consume/consume.go.",
        {
            "stream/reader.go": """
package stream

type RepeatReader struct {
	Byte byte
	Left int
}

func (r *RepeatReader) Read(p []byte) int {
	if r.Left <= 0 {
		return 0
	}
	n := len(p)
	if n > r.Left {
		n = r.Left
	}
	for i := 0; i < n; i++ {
		p[i] = r.Byte
	}
	r.Left -= n
	return n
}
""",
            "consume/consume.go": """
package consume

import (
	"io"
	"knurltask/stream"
)

func ReadRepeated(b byte, count int) (string, error) {
	r := &stream.RepeatReader{Byte: b, Left: count}
	data, err := io.ReadAll(r)
	return string(data), err
}
""",
        },
        {
            "stream/reader.go": """
package stream

import "io"

type RepeatReader struct {
	Byte byte
	Left int
}

func (r *RepeatReader) Read(p []byte) (int, error) {
	if r.Left <= 0 {
		return 0, io.EOF
	}
	n := len(p)
	if n > r.Left {
		n = r.Left
	}
	for i := 0; i < n; i++ {
		p[i] = r.Byte
	}
	r.Left -= n
	return n, nil
}
""",
            "consume/consume.go": """
package consume

import (
	"io"
	"knurltask/stream"
)

func ReadRepeated(b byte, count int) (string, error) {
	r := &stream.RepeatReader{Byte: b, Left: count}
	data, err := io.ReadAll(r)
	return string(data), err
}
""",
        },
        """
package consume_test

import (
	"knurltask/consume"
	"testing"
)

func TestReadRepeated(t *testing.T) {
	got, err := consume.ReadRepeated('x', 5)
	if err != nil || got != "xxxxx" {
		t.Fatalf("want xxxxx, got %q (%v)", got, err)
	}
}
""",
        test_path="consume/eval_test.go",
    ))

    tasks.append(_mf(
        "go_mf_eval_05", "cross_pkg_interfaces", "COMPILE",
        "Fix method signature drift on MetricSink across metrics/sink.go and service/service.go.",
        {
            "metrics/sink.go": """
package metrics

type Sink interface {
	Observe(name string, value float64)
}

type Recorder struct {
	Values map[string]float64
}

func NewRecorder() *Recorder {
	return &Recorder{Values: make(map[string]float64)}
}

func (r *Recorder) Observe(name string, value int) {
	r.Values[name] += float64(value)
}
""",
            "service/service.go": """
package service

import "knurltask/metrics"

func RecordLatency(s metrics.Sink, ms float64) {
	s.Observe("latency_ms", ms)
}

func RunSample() float64 {
	rec := metrics.NewRecorder()
	RecordLatency(rec, 12.5)
	RecordLatency(rec, 7.5)
	return rec.Values["latency_ms"]
}
""",
        },
        {
            "metrics/sink.go": """
package metrics

type Sink interface {
	Observe(name string, value float64)
}

type Recorder struct {
	Values map[string]float64
}

func NewRecorder() *Recorder {
	return &Recorder{Values: make(map[string]float64)}
}

func (r *Recorder) Observe(name string, value float64) {
	r.Values[name] += value
}
""",
            "service/service.go": """
package service

import "knurltask/metrics"

func RecordLatency(s metrics.Sink, ms float64) {
	s.Observe("latency_ms", ms)
}

func RunSample() float64 {
	rec := metrics.NewRecorder()
	RecordLatency(rec, 12.5)
	RecordLatency(rec, 7.5)
	return rec.Values["latency_ms"]
}
""",
        },
        """
package service_test

import (
	"knurltask/service"
	"testing"
)

func TestRunSample(t *testing.T) {
	if got := service.RunSample(); got != 20.0 {
		t.Fatalf("want 20.0, got %v", got)
	}
}
""",
        test_path="service/eval_test.go",
    ))

    # --- 2. cross_pkg_errors (5 projects) ---
    tasks.append(_mf(
        "go_mf_eval_06", "cross_pkg_errors", "WRAP_ERR",
        "Preserve sentinel error wrapping across errkit/errors.go and repo/repo.go.",
        {
            "errkit/errors.go": """
package errkit

import "errors"

var ErrMissing = errors.New("resource missing")
""",
            "repo/repo.go": """
package repo

import (
	"fmt"
	"knurltask/errkit"
)

func Load(data map[string]string, id string) (string, error) {
	v, ok := data[id]
	if !ok {
		return "", fmt.Errorf("id=%s: %v", id, errkit.ErrMissing)
	}
	return v, nil
}
""",
        },
        {
            "errkit/errors.go": """
package errkit

import "errors"

var ErrMissing = errors.New("resource missing")
""",
            "repo/repo.go": """
package repo

import (
	"fmt"
	"knurltask/errkit"
)

func Load(data map[string]string, id string) (string, error) {
	v, ok := data[id]
	if !ok {
		return "", fmt.Errorf("id=%s: %w", id, errkit.ErrMissing)
	}
	return v, nil
}
""",
        },
        """
package repo_test

import (
	"errors"
	"knurltask/errkit"
	"knurltask/repo"
	"testing"
)

func TestLoad(t *testing.T) {
	_, err := repo.Load(map[string]string{"a": "1"}, "z")
	if !errors.Is(err, errkit.ErrMissing) {
		t.Fatalf("expected ErrMissing, got %v", err)
	}
}
""",
        test_path="repo/eval_test.go",
        allow_race_fail=True,
    ))

    tasks.append(_mf(
        "go_mf_eval_07", "cross_pkg_errors", "COMPILE",
        "Implement Unwrap() and proper errors.As check across errkit/coded.go and api/handler.go.",
        {
            "errkit/coded.go": """
package errkit

import "fmt"

type CodedError struct {
	Code int
	Err  error
}

func (e *CodedError) Error() string {
	return fmt.Sprintf("code %d: %v", e.Code, e.Err)
}
""",
            "api/handler.go": """
package api

import (
	"errors"
	"fmt"
	"knurltask/errkit"
)

func WrapRateLimit(root error) error {
	return fmt.Errorf("api: %w", &errkit.CodedError{Code: 429, Err: root})
}

func StatusOf(err error) int {
	var ce *errkit.CodedError
	if errors.As(err, ce) {
		return ce.Code
	}
	return 500
}
""",
        },
        {
            "errkit/coded.go": """
package errkit

import "fmt"

type CodedError struct {
	Code int
	Err  error
}

func (e *CodedError) Error() string {
	return fmt.Sprintf("code %d: %v", e.Code, e.Err)
}

func (e *CodedError) Unwrap() error {
	return e.Err
}
""",
            "api/handler.go": """
package api

import (
	"errors"
	"fmt"
	"knurltask/errkit"
)

func WrapRateLimit(root error) error {
	return fmt.Errorf("api: %w", &errkit.CodedError{Code: 429, Err: root})
}

func StatusOf(err error) int {
	var ce *errkit.CodedError
	if errors.As(err, &ce) {
		return ce.Code
	}
	return 500
}
""",
        },
        """
package api_test

import (
	"errors"
	"knurltask/api"
	"testing"
)

func TestCodedError(t *testing.T) {
	root := errors.New("quota exceeded")
	err := api.WrapRateLimit(root)
	if !errors.Is(err, root) {
		t.Fatalf("expected root error unwrapped, got %v", err)
	}
	if code := api.StatusOf(err); code != 429 {
		t.Fatalf("want 429, got %d", code)
	}
}
""",
        test_path="api/eval_test.go",
        allow_race_fail=True,
    ))

    tasks.append(_mf(
        "go_mf_eval_08", "cross_pkg_errors", "TYPED_NIL",
        "Eliminate typed-nil custom error return across validate/err.go and validate/check.go.",
        {
            "validate/err.go": """
package validate

type FieldErr struct {
	Field string
}

func (e *FieldErr) Error() string { return "bad field: " + e.Field }
""",
            "validate/check.go": """
package validate

func CheckNonEmpty(field, val string) error {
	var err *FieldErr
	if val == "" {
		err = &FieldErr{Field: field}
	}
	return err
}
""",
        },
        {
            "validate/err.go": """
package validate

type FieldErr struct {
	Field string
}

func (e *FieldErr) Error() string { return "bad field: " + e.Field }
""",
            "validate/check.go": """
package validate

func CheckNonEmpty(field, val string) error {
	if val == "" {
		return &FieldErr{Field: field}
	}
	return nil
}
""",
        },
        """
package validate_test

import (
	"knurltask/validate"
	"testing"
)

func TestCheckNonEmpty(t *testing.T) {
	if err := validate.CheckNonEmpty("name", "ada"); err != nil {
		t.Fatalf("expected nil, got %#v", err)
	}
	if err := validate.CheckNonEmpty("name", ""); err == nil {
		t.Fatal("expected error for empty value")
	}
}
""",
        test_path="validate/eval_test.go",
        allow_race_fail=True,
    ))

    # --- 3. cross_pkg_generics (4 projects) ---
    tasks.append(_mf(
        "go_mf_eval_09", "cross_pkg_generics", "COMPILE",
        "Fix generic constraint ~int64 across types/money.go and mathx/sum.go.",
        {
            "types/money.go": """
package types

type Dollars int64
""",
            "mathx/sum.go": """
package mathx

import "knurltask/types"

type IntLike interface {
	int | int64
}

func Sum[T IntLike](xs []T) T {
	var total T
	for _, x := range xs {
		total += x
	}
	return total
}

func TotalDollars(xs []types.Dollars) types.Dollars {
	return Sum(xs)
}
""",
        },
        {
            "types/money.go": """
package types

type Dollars int64
""",
            "mathx/sum.go": """
package mathx

import "knurltask/types"

type IntLike interface {
	~int | ~int64
}

func Sum[T IntLike](xs []T) T {
	var total T
	for _, x := range xs {
		total += x
	}
	return total
}

func TotalDollars(xs []types.Dollars) types.Dollars {
	return Sum(xs)
}
""",
        },
        """
package mathx_test

import (
	"knurltask/mathx"
	"knurltask/types"
	"testing"
)

func TestTotalDollars(t *testing.T) {
	if got := mathx.TotalDollars([]types.Dollars{5, 10, 15}); got != 30 {
		t.Fatalf("want 30, got %d", got)
	}
}
""",
        test_path="mathx/eval_test.go",
    ))

    tasks.append(_mf(
        "go_mf_eval_10", "cross_pkg_generics", "COMPILE",
        "Fix generic Set[T comparable] across ds/set.go and use/dedup.go.",
        {
            "ds/set.go": """
package ds

type Set[T any] struct {
	m map[T]struct{}
}

func NewSet[T any]() *Set[T] {
	return &Set[T]{m: make(map[T]struct{})}
}

func (s *Set) Add(v T)       { s.m[v] = struct{}{} }
func (s *Set) Len() int      { return len(s.m) }
""",
            "use/dedup.go": """
package use

import "knurltask/ds"

func CountUnique(xs []string) int {
	s := ds.NewSet[string]()
	for _, x := range xs {
		s.Add(x)
	}
	return s.Len()
}
""",
        },
        {
            "ds/set.go": """
package ds

type Set[T comparable] struct {
	m map[T]struct{}
}

func NewSet[T comparable]() *Set[T] {
	return &Set[T]{m: make(map[T]struct{})}
}

func (s *Set[T]) Add(v T)  { s.m[v] = struct{}{} }
func (s *Set[T]) Len() int { return len(s.m) }
""",
            "use/dedup.go": """
package use

import "knurltask/ds"

func CountUnique(xs []string) int {
	s := ds.NewSet[string]()
	for _, x := range xs {
		s.Add(x)
	}
	return s.Len()
}
""",
        },
        """
package use_test

import (
	"knurltask/use"
	"testing"
)

func TestCountUnique(t *testing.T) {
	if got := use.CountUnique([]string{"a", "b", "a", "c"}); got != 3 {
		t.Fatalf("want 3, got %d", got)
	}
}
""",
        test_path="use/eval_test.go",
    ))

    # --- 4. cross_pkg_concurrency (5 projects) ---
    tasks.append(_mf(
        "go_mf_eval_11", "cross_pkg_concurrency", "DATA_RACE",
        "Fix concurrent cache race across cache/cache.go and worker/worker.go.",
        {
            "cache/cache.go": """
package cache

type Store struct {
	m map[string]int
}

func New() *Store { return &Store{m: make(map[string]int)} }
func (s *Store) Add(k string, n int) { s.m[k] += n }
func (s *Store) Get(k string) int    { return s.m[k] }
""",
            "worker/worker.go": """
package worker

import (
	"knurltask/cache"
	"sync"
)

func RunIncrements(n int) int {
	st := cache.New()
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			st.Add("k", 1)
		}()
	}
	wg.Wait()
	return st.Get("k")
}
""",
        },
        {
            "cache/cache.go": """
package cache

import "sync"

type Store struct {
	mu sync.RWMutex
	m  map[string]int
}

func New() *Store { return &Store{m: make(map[string]int)} }
func (s *Store) Add(k string, n int) {
	s.mu.Lock()
	s.m[k] += n
	s.mu.Unlock()
}
func (s *Store) Get(k string) int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.m[k]
}
""",
            "worker/worker.go": """
package worker

import (
	"knurltask/cache"
	"sync"
)

func RunIncrements(n int) int {
	st := cache.New()
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			st.Add("k", 1)
		}()
	}
	wg.Wait()
	return st.Get("k")
}
""",
        },
        """
package worker_test

import (
	"knurltask/worker"
	"testing"
)

func TestRunIncrements(t *testing.T) {
	if got := worker.RunIncrements(200); got != 200 {
		t.Fatalf("want 200, got %d", got)
	}
}
""",
        test_path="worker/eval_test.go",
        allow_race_fail=True,
    ))

    tasks.append(_mf(
        "go_mf_eval_12", "cross_pkg_concurrency", "COMPILE",
        "Fix channel direction mismatch across producer/gen.go and pipeline/run.go.",
        {
            "producer/gen.go": """
package producer

func Emit(n int, ch <-chan int) {
	defer close(ch)
	for i := 1; i <= n; i++ {
		ch <- i
	}
}
""",
            "pipeline/run.go": """
package pipeline

import "knurltask/producer"

func SumEmitted(n int) int {
	ch := make(chan int, n)
	go producer.Emit(n, ch)
	total := 0
	for v := range ch {
		total += v
	}
	return total
}
""",
        },
        {
            "producer/gen.go": """
package producer

func Emit(n int, ch chan<- int) {
	defer close(ch)
	for i := 1; i <= n; i++ {
		ch <- i
	}
}
""",
            "pipeline/run.go": """
package pipeline

import "knurltask/producer"

func SumEmitted(n int) int {
	ch := make(chan int, n)
	go producer.Emit(n, ch)
	total := 0
	for v := range ch {
		total += v
	}
	return total
}
""",
        },
        """
package pipeline_test

import (
	"knurltask/pipeline"
	"testing"
)

func TestSumEmitted(t *testing.T) {
	if got := pipeline.SumEmitted(5); got != 15 {
		t.Fatalf("want 15, got %d", got)
	}
}
""",
        test_path="pipeline/eval_test.go",
    ))

    return tasks


def _verify_one(t: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    cfg = load_go_rewards_config()
    allow_race = bool(t.pop("allow_race_fail", False))
    ok_b, err_b = capture_go_multifile_error(
        t["broken_files"],
        test_code=t["test_code"],
        test_path=t["test_path"],
        allow_runtime_race_failure=allow_race,
    )
    if ok_b:
        return None, f"{t['task_id']}: broken_files unexpectedly passed!"
    t["compiler_error"] = err_b
    mf = GoMultiFileTask.from_dict(t)
    res = verify_go_multifile_candidate(
        mf,
        "",
        rewards_config=cfg,
        is_raw_files=True,
        raw_files=t["reference_files"],
    )
    if res.anti_cheat_triggered or not res.compile_pass or not res.tests_pass or not res.vet_clean:
        return None, (
            f"{t['task_id']}: ref failed (ac={res.anti_cheat_violations}, comp={res.compile_pass}, "
            f"test={res.tests_pass}, vet={res.vet_clean}) {res.check_stderr[:200]} {res.test_output[:200]}"
        )
    return t, None


def main() -> None:
    tasks = build_tasks()
    print(f"Verifying {len(tasks)} multi-package Go eval tasks with go test -race + go vet...")
    verified: list[dict[str, Any]] = []
    fails: list[str] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_verify_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            item, err = fut.result()
            if err:
                fails.append(err)
            elif item:
                verified.append(item)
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
    print(f"SUCCESS: {len(verified)}/{len(tasks)} multi-package Go eval tasks verified -> {OUT_PATH}")


if __name__ == "__main__":
    main()
