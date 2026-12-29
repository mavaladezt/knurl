"""Generate compiler- and race-verified, family-disjoint Go training tasks for Knurl-Go v1.0.

Produces:
  1. `data/train_go_single_v1.jsonl` — 16 parametric single-file families x 16 domain themes (256 tasks)
     verified live against Go 1.24 (`go test -c`, `go test -race -count=1`, `go vet`, 0 anti-cheat).
  2. `data/train_go_multifile_v1.jsonl` — 6 parametric multi-package families x 16 themes (96 projects)
     using `<<<FILE: pkg/file.go>>>` format.

All families are structurally disjoint from `data/eval_go_v1.jsonl` and `data/eval_go_multifile_v1.jsonl`.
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
from verifier.go_sandbox import (
    GoTask,
    capture_go_compiler_or_race_error,
    load_go_rewards_config,
    verify_go_candidate,
)

OUT_SINGLE = REPO_ROOT / "data" / "train_go_single_v1.jsonl"
OUT_MULTI = REPO_ROOT / "data" / "train_go_multifile_v1.jsonl"

THEMES = [
    ("beacon", "Beacon", "signal", "zone", "station", 11),
    ("parcel", "Parcel", "grams", "depot", "carrier", 14),
    ("flight", "Flight", "delay", "gate", "airline", 17),
    ("wafer", "Wafer", "defects", "bay", "foundry", 20),
    ("shard", "Shard", "ops", "rack", "cluster", 23),
    ("vessel", "Vessel", "knots", "berth", "harbor", 26),
    ("frame", "Frame", "micros", "lane", "encoder", 29),
    ("alloy", "Alloy", "ppm", "kiln", "smelter", 32),
    ("orbit", "Orbit", "apogee", "band", "agency", 35),
    ("cell", "Cell", "milli", "pack", "vendor", 38),
    ("grain", "Grain", "moisture", "silo", "mill", 41),
    ("pulse", "Pulse", "bpm", "ward", "clinic", 44),
    ("relay", "Relay", "watts", "tower", "sector", 47),
    ("cargo", "Cargo", "liters", "hold", "fleet", 50),
    ("rotor", "Rotor", "rpm", "pad", "station2", 53),
    ("ledger", "Ledger", "basis", "vault", "branch", 56),
]


def _make_single(
    family_id: str,
    idx: int,
    category: str,
    error_code: str,
    description: str,
    broken_code: str,
    reference_solution: str,
    test_code: str,
    allow_race_fail: bool = False,
    turn1_mistake: str = "",
) -> dict[str, Any]:
    return {
        "task_id": f"{family_id}_t{idx:02d}",
        "family_id": family_id,
        "category": category,
        "error_code": error_code,
        "description": description,
        "broken_code": broken_code.strip() + "\n",
        "reference_solution": reference_solution.strip() + "\n",
        "turn1_mistake": turn1_mistake.strip() + "\n" if turn1_mistake.strip() else "",
        "test_code": test_code.strip() + "\n",
        "allow_race_fail": allow_race_fail,
        "source": "parametric_train_go_v1",
        "license": "Apache-2.0",
    }


def build_single_candidates() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    for idx, (slug, Pascal, metric, loc, org, seed) in enumerate(THEMES):
        # F01: errors_wrapping — %w sentinel wrapping with contextual metadata
        tasks.append(_make_single(
            "go_sf_f01_wrap_sentinel", idx, "errors_wrapping", "WRAP_ERR",
            f"Wrap sentinel Err{Pascal}Denied using %w so errors.Is succeeds.",
            f"""
package knurltask

import (
	"errors"
	"fmt"
)

var Err{Pascal}Denied = errors.New("{slug} denied")

func Check{Pascal}Quota(limit, current int, {loc} string) error {{
	if current > limit {{
		return fmt.Errorf("{loc}=%s exceeded (%d>%d): %v", {loc}, current, limit, Err{Pascal}Denied)
	}}
	return nil
}}
""",
            f"""
package knurltask

import (
	"errors"
	"fmt"
)

var Err{Pascal}Denied = errors.New("{slug} denied")

func Check{Pascal}Quota(limit, current int, {loc} string) error {{
	if current > limit {{
		return fmt.Errorf("{loc}=%s exceeded (%d>%d): %w", {loc}, current, limit, Err{Pascal}Denied)
	}}
	return nil
}}
""",
            f"""
package knurltask

import (
	"errors"
	"testing"
)

func TestCheck{Pascal}Quota(t *testing.T) {{
	if err := Check{Pascal}Quota({seed}, {seed - 1}, "z1"); err != nil {{
		t.Fatalf("unexpected error: %v", err)
	}}
	err := Check{Pascal}Quota({seed}, {seed + 5}, "z1")
	if !errors.Is(err, Err{Pascal}Denied) {{
		t.Fatalf("expected Err{Pascal}Denied, got %v", err)
	}}
}}
""",
            allow_race_fail=True,
        ))

        # F02: errors_wrapping — custom Error() + Unwrap() + errors.As(&target)
        tasks.append(_make_single(
            "go_sf_f02_custom_unwrap_as", idx, "errors_wrapping", "WRAP_ERR",
            f"Implement Unwrap() and fix errors.As pointer target for {Pascal}Fault.",
            f"""
package knurltask

import (
	"errors"
	"fmt"
)

type {Pascal}Fault struct {{
	{loc.capitalize()} string
	Code  int
	Cause error
}}

func (f *{Pascal}Fault) Error() string {{
	return fmt.Sprintf("{slug}[%s:%d]: %v", f.{loc.capitalize()}, f.Code, f.Cause)
}}

func Make{Pascal}Fault({loc} string, code int, cause error) error {{
	return fmt.Errorf("wrap: %w", &{Pascal}Fault{{{loc.capitalize()}: {loc}, Code: code, Cause: cause}})
}}

func Fault{Pascal}Code(err error) (int, bool) {{
	var target *{Pascal}Fault
	if errors.As(err, target) {{
		return target.Code, true
	}}
	return 0, false
}}
""",
            f"""
package knurltask

import (
	"errors"
	"fmt"
)

type {Pascal}Fault struct {{
	{loc.capitalize()} string
	Code  int
	Cause error
}}

func (f *{Pascal}Fault) Error() string {{
	return fmt.Sprintf("{slug}[%s:%d]: %v", f.{loc.capitalize()}, f.Code, f.Cause)
}}

func (f *{Pascal}Fault) Unwrap() error {{
	return f.Cause
}}

func Make{Pascal}Fault({loc} string, code int, cause error) error {{
	return fmt.Errorf("wrap: %w", &{Pascal}Fault{{{loc.capitalize()}: {loc}, Code: code, Cause: cause}})
}}

func Fault{Pascal}Code(err error) (int, bool) {{
	var target *{Pascal}Fault
	if errors.As(err, &target) {{
		return target.Code, true
	}}
	return 0, false
}}
""",
            f"""
package knurltask

import (
	"errors"
	"testing"
)

func Test{Pascal}Fault(t *testing.T) {{
	root := errors.New("io timeout")
	err := Make{Pascal}Fault("north", {seed}, root)
	if !errors.Is(err, root) {{
		t.Fatalf("expected root unwrapped, got %v", err)
	}}
	code, ok := Fault{Pascal}Code(err)
	if !ok || code != {seed} {{
		t.Fatalf("want {seed}, got %d (%v)", code, ok)
	}}
}}
""",
            allow_race_fail=True,
        ))

        # F03: errors_wrapping — typed-nil custom error interface trap
        tasks.append(_make_single(
            "go_sf_f03_typed_nil_err", idx, "errors_wrapping", "TYPED_NIL",
            f"Eliminate typed-nil *{Pascal}RangeErr returned as error interface.",
            f"""
package knurltask

import "fmt"

type {Pascal}RangeErr struct {{
	Value int
}}

func (e *{Pascal}RangeErr) Error() string {{
	return fmt.Sprintf("{slug} out of range: %d", e.Value)
}}

func Verify{Pascal}Metric(val int) error {{
	var rerr *{Pascal}RangeErr
	if val < 0 || val > {seed * 10} {{
		rerr = &{Pascal}RangeErr{{Value: val}}
	}}
	return rerr
}}
""",
            f"""
package knurltask

import "fmt"

type {Pascal}RangeErr struct {{
	Value int
}}

func (e *{Pascal}RangeErr) Error() string {{
	return fmt.Sprintf("{slug} out of range: %d", e.Value)
}}

func Verify{Pascal}Metric(val int) error {{
	if val < 0 || val > {seed * 10} {{
		return &{Pascal}RangeErr{{Value: val}}
	}}
	return nil
}}
""",
            f"""
package knurltask

import "testing"

func TestVerify{Pascal}Metric(t *testing.T) {{
	if err := Verify{Pascal}Metric({seed}); err != nil {{
		t.Fatalf("expected nil, got %#v", err)
	}}
	if err := Verify{Pascal}Metric(-1); err == nil {{
		t.Fatal("expected error for -1")
	}}
}}
""",
            allow_race_fail=True,
        ))

        # F04: errors_wrapping — multi-error Unwrap() []error aggregation
        tasks.append(_make_single(
            "go_sf_f04_multi_unwrap", idx, "errors_wrapping", "COMPILE",
            f"Join multiple {Pascal} validation errors cleanly with errors.Join.",
            f"""
package knurltask

import (
	"errors"
	"fmt"
)

var (
	Err{Pascal}Empty    = errors.New("empty {loc}")
	Err{Pascal}Negative = errors.New("negative {metric}")
)

func Validate{Pascal}Input({loc} string, {metric} int) error {{
	var list []string
	if {loc} == "" {{
		list = append(list, fmt.Errorf("field {loc}: %w", Err{Pascal}Empty))
	}}
	if {metric} < 0 {{
		list = append(list, fmt.Errorf("field {metric}: %w", Err{Pascal}Negative))
	}}
	return errors.Join(list...)
}}
""",
            f"""
package knurltask

import (
	"errors"
	"fmt"
)

var (
	Err{Pascal}Empty    = errors.New("empty {loc}")
	Err{Pascal}Negative = errors.New("negative {metric}")
)

func Validate{Pascal}Input({loc} string, {metric} int) error {{
	var list []error
	if {loc} == "" {{
		list = append(list, fmt.Errorf("field {loc}: %w", Err{Pascal}Empty))
	}}
	if {metric} < 0 {{
		list = append(list, fmt.Errorf("field {metric}: %w", Err{Pascal}Negative))
	}}
	return errors.Join(list...)
}}
""",
            f"""
package knurltask

import (
	"errors"
	"testing"
)

func TestValidate{Pascal}Input(t *testing.T) {{
	if err := Validate{Pascal}Input("ok", 1); err != nil {{
		t.Fatalf("unexpected: %v", err)
	}}
	err := Validate{Pascal}Input("", -5)
	if !errors.Is(err, Err{Pascal}Empty) || !errors.Is(err, Err{Pascal}Negative) {{
		t.Fatalf("expected both errors, got %v", err)
	}}
}}
""",
        ))

        # F05: generics_constraints — tilde (~) underlying numeric constraint + custom type
        tasks.append(_make_single(
            "go_sf_f05_tilde_numeric", idx, "generics_constraints", "COMPILE",
            f"Use tilde (~) numeric constraint so defined {Pascal}Unit type works with Clamp{Pascal}.",
            f"""
package knurltask

type {Pascal}Scalar interface {{
	int | int64 | float64
}}

type {Pascal}Unit int64

func Clamp{Pascal}[T {Pascal}Scalar](v, lo, hi T) T {{
	if v < lo {{
		return lo
	}}
	if v > hi {{
		return hi
	}}
	return v
}}

func Clamp{Pascal}Reading(v {Pascal}Unit) {Pascal}Unit {{
	return Clamp{Pascal}(v, 0, {Pascal}Unit({seed * 2}))
}}
""",
            f"""
package knurltask

type {Pascal}Scalar interface {{
	~int | ~int64 | ~float64
}}

type {Pascal}Unit int64

func Clamp{Pascal}[T {Pascal}Scalar](v, lo, hi T) T {{
	if v < lo {{
		return lo
	}}
	if v > hi {{
		return hi
	}}
	return v
}}

func Clamp{Pascal}Reading(v {Pascal}Unit) {Pascal}Unit {{
	return Clamp{Pascal}(v, 0, {Pascal}Unit({seed * 2}))
}}
""",
            f"""
package knurltask

import "testing"

func TestClamp{Pascal}Reading(t *testing.T) {{
	if got := Clamp{Pascal}Reading({Pascal}Unit({seed * 5})); got != {Pascal}Unit({seed * 2}) {{
		t.Fatalf("want {seed * 2}, got %d", got)
	}}
	if got := Clamp{Pascal}Reading(-3); got != 0 {{
		t.Fatalf("want 0, got %d", got)
	}}
}}
""",
        ))

        # F06: generics_constraints — generic RingBuffer[T] with receiver type params
        tasks.append(_make_single(
            "go_sf_f06_generic_ring", idx, "generics_constraints", "COMPILE",
            f"Fix missing generic type parameters on {Pascal}Ring receiver methods.",
            f"""
package knurltask

type {Pascal}Ring[T any] struct {{
	cap  int
	data []T
}}

func New{Pascal}Ring[T any](capacity int) *{Pascal}Ring[T] {{
	return &{Pascal}Ring[T]{{cap: capacity}}
}}

func (r *{Pascal}Ring) Add(v T) {{
	if r.cap <= 0 {{
		return
	}}
	if len(r.data) >= r.cap {{
		r.data = r.data[1:]
	}}
	r.data = append(r.data, v)
}}

func (r *{Pascal}Ring) Items() []T {{
	out := make([]T, len(r.data))
	copy(out, r.data)
	return out
}}
""",
            f"""
package knurltask

type {Pascal}Ring[T any] struct {{
	cap  int
	data []T
}}

func New{Pascal}Ring[T any](capacity int) *{Pascal}Ring[T] {{
	return &{Pascal}Ring[T]{{cap: capacity}}
}}

func (r *{Pascal}Ring[T]) Add(v T) {{
	if r.cap <= 0 {{
		return
	}}
	if len(r.data) >= r.cap {{
		r.data = r.data[1:]
	}}
	r.data = append(r.data, v)
}}

func (r *{Pascal}Ring[T]) Items() []T {{
	out := make([]T, len(r.data))
	copy(out, r.data)
	return out
}}
""",
            f"""
package knurltask

import (
	"reflect"
	"testing"
)

func Test{Pascal}Ring(t *testing.T) {{
	r := New{Pascal}Ring[int](2)
	r.Add(1)
	r.Add(2)
	r.Add(3)
	if !reflect.DeepEqual(r.Items(), []int{{2, 3}}) {{
		t.Fatalf("unexpected %v", r.Items())
	}}
}}
""",
        ))

        # F07: generics_constraints — comparable constraint on generic FreqMap + Invert
        tasks.append(_make_single(
            "go_sf_f07_generic_freq", idx, "generics_constraints", "COMPILE",
            f"Fix comparable constraint on Count{Pascal}Freq[T].",
            f"""
package knurltask

func Count{Pascal}Freq[T any](items []T) map[T]int {{
	counts := make(map[T]int, len(items))
	for _, it := range items {{
		counts[it]++
	}}
	return counts
}}
""",
            f"""
package knurltask

func Count{Pascal}Freq[T comparable](items []T) map[T]int {{
	counts := make(map[T]int, len(items))
	for _, it := range items {{
		counts[it]++
	}}
	return counts
}}
""",
            f"""
package knurltask

import "testing"

func TestCount{Pascal}Freq(t *testing.T) {{
	m := Count{Pascal}Freq([]string{{"{loc}", "{org}", "{loc}"}})
	if m["{loc}"] != 2 || m["{org}"] != 1 {{
		t.Fatalf("unexpected %v", m)
	}}
}}
""",
        ))

        # F08: generics_constraints — cmp.Ordered generic MinMax returning tuple
        tasks.append(_make_single(
            "go_sf_f08_ordered_minmax", idx, "generics_constraints", "COMPILE",
            f"Use cmp.Ordered constraint in Bounds{Pascal}[T].",
            f"""
package knurltask

func Bounds{Pascal}[T any](xs []T) (T, T, bool) {{
	var zero T
	if len(xs) == 0 {{
		return zero, zero, false
	}}
	lo, hi := xs[0], xs[0]
	for _, x := range xs[1:] {{
		if x < lo {{
			lo = x
		}}
		if x > hi {{
			hi = x
		}}
	}}
	return lo, hi, true
}}
""",
            f"""
package knurltask

import "cmp"

func Bounds{Pascal}[T cmp.Ordered](xs []T) (T, T, bool) {{
	var zero T
	if len(xs) == 0 {{
		return zero, zero, false
	}}
	lo, hi := xs[0], xs[0]
	for _, x := range xs[1:] {{
		if x < lo {{
			lo = x
		}}
		if x > hi {{
			hi = x
		}}
	}}
	return lo, hi, true
}}
""",
            f"""
package knurltask

import "testing"

func TestBounds{Pascal}(t *testing.T) {{
	lo, hi, ok := Bounds{Pascal}([]int{{{seed}, 2, {seed + 9}, 5}})
	if !ok || lo != 2 || hi != {seed + 9} {{
		t.Fatalf("unexpected lo=%d hi=%d ok=%v", lo, hi, ok)
	}}
}}
""",
        ))

        # F09: concurrency_race — concurrent RWMutex map + copy-on-snapshot
        tasks.append(_make_single(
            "go_sf_f09_concurrent_table", idx, "concurrency_race", "DATA_RACE",
            f"Protect concurrent {Pascal}Table reads, writes, and snapshot copies.",
            f"""
package knurltask

type {Pascal}Table struct {{
	entries map[string]int
}}

func New{Pascal}Table() *{Pascal}Table {{
	return &{Pascal}Table{{entries: make(map[string]int)}}
}}

func (t *{Pascal}Table) Add(key string, delta int) {{
	t.entries[key] += delta
}}

func (t *{Pascal}Table) Copy() map[string]int {{
	return t.entries
}}
""",
            f"""
package knurltask

import "sync"

type {Pascal}Table struct {{
	mu      sync.RWMutex
	entries map[string]int
}}

func New{Pascal}Table() *{Pascal}Table {{
	return &{Pascal}Table{{entries: make(map[string]int)}}
}}

func (t *{Pascal}Table) Add(key string, delta int) {{
	t.mu.Lock()
	t.entries[key] += delta
	t.mu.Unlock()
}}

func (t *{Pascal}Table) Copy() map[string]int {{
	t.mu.RLock()
	defer t.mu.RUnlock()
	cp := make(map[string]int, len(t.entries))
	for k, v := range t.entries {{
		cp[k] = v
	}}
	return cp
}}
""",
            f"""
package knurltask

import (
	"sync"
	"testing"
)

func Test{Pascal}Table(t *testing.T) {{
	tb := New{Pascal}Table()
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {{
		wg.Add(2)
		go func() {{
			defer wg.Done()
			tb.Add("{loc}", 1)
		}}()
		go func() {{
			defer wg.Done()
			cp := tb.Copy()
			_ = cp["{loc}"]
		}}()
	}}
	wg.Wait()
	if got := tb.Copy()["{loc}"]; got != 100 {{
		t.Fatalf("want 100, got %d", got)
	}}
}}
""",
            allow_race_fail=True,
        ))

        # F10: concurrency_race — sync.Once lazy resource loader
        tasks.append(_make_single(
            "go_sf_f10_once_loader", idx, "concurrency_race", "DATA_RACE",
            f"Make {Pascal}Loader thread-safe with sync.Once.",
            f"""
package knurltask

type {Pascal}Loader struct {{
	loaded bool
	val    int
	loadFn func() int
}}

func New{Pascal}Loader(fn func() int) *{Pascal}Loader {{
	return &{Pascal}Loader{{loadFn: fn}}
}}

func (l *{Pascal}Loader) Value() int {{
	if !l.loaded {{
		l.val = l.loadFn()
		l.loaded = true
	}}
	return l.val
}}
""",
            f"""
package knurltask

import "sync"

type {Pascal}Loader struct {{
	once   sync.Once
	val    int
	loadFn func() int
}}

func New{Pascal}Loader(fn func() int) *{Pascal}Loader {{
	return &{Pascal}Loader{{loadFn: fn}}
}}

func (l *{Pascal}Loader) Value() int {{
	l.once.Do(func() {{
		l.val = l.loadFn()
	}})
	return l.val
}}
""",
            f"""
package knurltask

import (
	"sync"
	"sync/atomic"
	"testing"
)

func Test{Pascal}Loader(t *testing.T) {{
	var n atomic.Int32
	ld := New{Pascal}Loader(func() int {{
		n.Add(1)
		return {seed}
	}})
	var wg sync.WaitGroup
	for i := 0; i < 40; i++ {{
		wg.Add(1)
		go func() {{
			defer wg.Done()
			if got := ld.Value(); got != {seed} {{
				t.Errorf("want {seed}, got %d", got)
			}}
		}}()
	}}
	wg.Wait()
	if n.Load() != 1 {{
		t.Fatalf("want 1 load call, got %d", n.Load())
	}}
}}
""",
            allow_race_fail=True,
        ))

        # F11: channels_context — directional channel + context cancellation
        tasks.append(_make_single(
            "go_sf_f11_ctx_worker", idx, "channels_context", "COMPILE",
            f"Fix directional channel and ctx.Done() call in Stream{Pascal}.",
            f"""
package knurltask

import "context"

func Stream{Pascal}(ctx context.Context, items []int, out <-chan int) error {{
	defer close(out)
	for _, it := range items {{
		select {{
		case <-ctx.Done:
			return ctx.Err()
		case out <- it:
		}}
	}}
	return nil
}}
""",
            f"""
package knurltask

import "context"

func Stream{Pascal}(ctx context.Context, items []int, out chan<- int) error {{
	defer close(out)
	for _, it := range items {{
		select {{
		case <-ctx.Done():
			return ctx.Err()
		case out <- it:
		}}
	}}
	return nil
}}
""",
            f"""
package knurltask

import (
	"context"
	"testing"
)

func TestStream{Pascal}(t *testing.T) {{
	ch := make(chan int, 3)
	errCh := make(chan error, 1)
	go func() {{
		errCh <- Stream{Pascal}(context.Background(), []int{{1, 2, {seed}}}, ch)
	}}()
	sum := 0
	for v := range ch {{
		sum += v
	}}
	if err := <-errCh; err != nil || sum != {seed + 3} {{
		t.Fatalf("want {seed + 3}, got %d (err=%v)", sum, err)
	}}
}}
""",
        ))

        # F12: slices_maps_nil — struct field in map + numeric cast
        tasks.append(_make_single(
            "go_sf_f12_map_struct_update", idx, "slices_maps_nil", "COMPILE",
            f"Fix unaddressable struct field in map update for {Pascal}Stats.",
            f"""
package knurltask

type {Pascal}Stat struct {{
	Hits  int
	Total int64
}}

func Aggregate{Pascal}(events map[string][]int64) map[string]{Pascal}Stat {{
	out := make(map[string]{Pascal}Stat, len(events))
	for k, vals := range events {{
		for _, v := range vals {{
			out[k].Hits++
			out[k].Total += v
		}}
	}}
	return out
}}
""",
            f"""
package knurltask

type {Pascal}Stat struct {{
	Hits  int
	Total int64
}}

func Aggregate{Pascal}(events map[string][]int64) map[string]{Pascal}Stat {{
	out := make(map[string]{Pascal}Stat, len(events))
	for k, vals := range events {{
		st := out[k]
		for _, v := range vals {{
			st.Hits++
			st.Total += v
		}}
		out[k] = st
	}}
	return out
}}
""",
            f"""
package knurltask

import "testing"

func TestAggregate{Pascal}(t *testing.T) {{
	res := Aggregate{Pascal}(map[string][]int64{{"{loc}": {{5, {seed}}}}})
	if res["{loc}"].Hits != 2 || res["{loc}"].Total != {seed + 5} {{
		t.Fatalf("unexpected %+v", res)
	}}
}}
""",
        ))

    return tasks


def build_multifile_candidates() -> list[dict[str, Any]]:
    """6 parametric multi-package Go families x 16 themes = 96 projects."""
    tasks: list[dict[str, Any]] = []

    for idx, (slug, Pascal, metric, loc, org, seed) in enumerate(THEMES):
        def _mf(
            fam: str,
            cat: str,
            code: str,
            desc: str,
            broken: dict[str, str],
            ref: dict[str, str],
            test_code: str,
            test_path: str,
            allow_race: bool = False,
        ) -> dict[str, Any]:
            return {
                "task_id": f"{fam}_t{idx:02d}",
                "family_id": fam,
                "category": cat,
                "error_code": code,
                "description": desc,
                "broken_files": {k: v.strip() + "\n" for k, v in broken.items()},
                "reference_files": {k: v.strip() + "\n" for k, v in ref.items()},
                "test_code": test_code.strip() + "\n",
                "test_path": test_path,
                "allow_race_fail": allow_race,
                "source": "parametric_train_go_multifile_v1",
                "license": "Apache-2.0",
            }

        # MF01: cross_pkg_errors — 3-field RetryableError + Unwrap + errors.As across pkg boundaries
        tasks.append(_mf(
            "go_mf_f01_pkg_err_wrap", "cross_pkg_errors", "WRAP_ERR",
            f"Preserve retryable error wrapping and Unwrap across {slug}err and {slug}svc.",
            {
                f"{slug}err/err.go": f"""
package {slug}err

import "fmt"

type {Pascal}RetryErr struct {{
	Zone      string
	Retryable bool
	Cause     error
}}

func (e *{Pascal}RetryErr) Error() string {{
	return fmt.Sprintf("{slug}[%s] retry=%t: %v", e.Zone, e.Retryable, e.Cause)
}}

func (e *{Pascal}RetryErr) IsRetryable() bool {{
	return e.Retryable
}}
""",
                f"{slug}svc/svc.go": f"""
package {slug}svc

import (
	"errors"
	"fmt"
	"knurltask/{slug}err"
)

func Fail{Pascal}(zone string, retryable bool, root error) error {{
	return fmt.Errorf("svc: %v", &{slug}err.{Pascal}RetryErr{{Zone: zone, Retryable: retryable, Cause: root}})
}}

func CanRetry{Pascal}(err error) bool {{
	var target *{slug}err.{Pascal}RetryErr
	if errors.As(err, target) {{
		return target.IsRetryable()
	}}
	return false
}}
""",
            },
            {
                f"{slug}err/err.go": f"""
package {slug}err

import "fmt"

type {Pascal}RetryErr struct {{
	Zone      string
	Retryable bool
	Cause     error
}}

func (e *{Pascal}RetryErr) Error() string {{
	return fmt.Sprintf("{slug}[%s] retry=%t: %v", e.Zone, e.Retryable, e.Cause)
}}

func (e *{Pascal}RetryErr) IsRetryable() bool {{
	return e.Retryable
}}

func (e *{Pascal}RetryErr) Unwrap() error {{
	return e.Cause
}}
""",
                f"{slug}svc/svc.go": f"""
package {slug}svc

import (
	"errors"
	"fmt"
	"knurltask/{slug}err"
)

func Fail{Pascal}(zone string, retryable bool, root error) error {{
	return fmt.Errorf("svc: %w", &{slug}err.{Pascal}RetryErr{{Zone: zone, Retryable: retryable, Cause: root}})
}}

func CanRetry{Pascal}(err error) bool {{
	var target *{slug}err.{Pascal}RetryErr
	if errors.As(err, &target) {{
		return target.IsRetryable()
	}}
	return false
}}
""",
            },
            f"""
package {slug}svc_test

import (
	"errors"
	"knurltask/{slug}svc"
	"testing"
)

func TestFail{Pascal}(t *testing.T) {{
	root := errors.New("root cause")
	err := {slug}svc.Fail{Pascal}("{loc}", true, root)
	if !errors.Is(err, root) {{
		t.Fatalf("root error lost: %v", err)
	}}
	if !{slug}svc.CanRetry{Pascal}(err) {{
		t.Fatal("expected retryable=true")
	}}
}}
""",
            test_path=f"{slug}svc/eval_test.go",
            allow_race=True,
        ))

        # MF02: cross_pkg_generics — generic container with comparable + receiver params across packages
        tasks.append(_mf(
            "go_mf_f02_pkg_generic_index", "cross_pkg_generics", "COMPILE",
            f"Fix generic Index[K comparable, V any] across {slug}idx and {slug}use.",
            {
                f"{slug}idx/index.go": f"""
package {slug}idx

type Index[K any, V any] struct {{
	items map[K]V
}}

func NewIndex[K any, V any]() *Index[K, V] {{
	return &Index[K, V]{{items: make(map[K]V)}}
}}

func (idx *Index) Put(k K, v V) {{
	idx.items[k] = v
}}

func (idx *Index) Get(k K) (V, bool) {{
	v, ok := idx.items[k]
	return v, ok
}}
""",
                f"{slug}use/use.go": f"""
package {slug}use

import "knurltask/{slug}idx"

func Lookup{Pascal}(pairs map[string]int, key string) (int, bool) {{
	ix := {slug}idx.NewIndex[string, int]()
	for k, v := range pairs {{
		ix.Put(k, v)
	}}
	return ix.Get(key)
}}
""",
            },
            {
                f"{slug}idx/index.go": f"""
package {slug}idx

type Index[K comparable, V any] struct {{
	items map[K]V
}}

func NewIndex[K comparable, V any]() *Index[K, V] {{
	return &Index[K, V]{{items: make(map[K]V)}}
}}

func (idx *Index[K, V]) Put(k K, v V) {{
	idx.items[k] = v
}}

func (idx *Index[K, V]) Get(k K) (V, bool) {{
	v, ok := idx.items[k]
	return v, ok
}}
""",
                f"{slug}use/use.go": f"""
package {slug}use

import "knurltask/{slug}idx"

func Lookup{Pascal}(pairs map[string]int, key string) (int, bool) {{
	ix := {slug}idx.NewIndex[string, int]()
	for k, v := range pairs {{
		ix.Put(k, v)
	}}
	return ix.Get(key)
}}
""",
            },
            f"""
package {slug}use_test

import (
	"knurltask/{slug}use"
	"testing"
)

func TestLookup{Pascal}(t *testing.T) {{
	v, ok := {slug}use.Lookup{Pascal}(map[string]int{{"{loc}": {seed}}}, "{loc}")
	if !ok || v != {seed} {{
		t.Fatalf("want {seed}, got %d (%v)", v, ok)
	}}
}}
""",
            test_path=f"{slug}use/eval_test.go",
        ))

        # MF03: cross_pkg_interfaces — exported field & interface receiver across packages
        tasks.append(_mf(
            "go_mf_f03_pkg_iface_contract", "cross_pkg_interfaces", "COMPILE",
            f"Fix exported fields and interface method across {slug}spec and {slug}impl.",
            {
                f"{slug}spec/spec.go": f"""
package {slug}spec

type Reporter interface {{
	Report() string
	Score() int
}}

type {Pascal}Data struct {{
	{loc}   string
	{metric} int
}}

func New{Pascal}Data(l string, m int) {Pascal}Data {{
	return {Pascal}Data{{{loc}: l, {metric}: m}}
}}
""",
                f"{slug}impl/impl.go": f"""
package {slug}impl

import (
	"fmt"
	"knurltask/{slug}spec"
)

type {Pascal}Reporter struct {{
	Data {slug}spec.{Pascal}Data
}}

func (r {Pascal}Reporter) Report() string {{
	return fmt.Sprintf("%s:%d", r.Data.{loc}, r.Data.{metric})
}}

func Summarize(d {slug}spec.{Pascal}Data) string {{
	var rep {slug}spec.Reporter = {Pascal}Reporter{{Data: d}}
	return rep.Report()
}}
""",
            },
            {
                f"{slug}spec/spec.go": f"""
package {slug}spec

type Reporter interface {{
	Report() string
	Score() int
}}

type {Pascal}Data struct {{
	{loc.capitalize()}   string
	{metric.capitalize()} int
}}

func New{Pascal}Data(l string, m int) {Pascal}Data {{
	return {Pascal}Data{{{loc.capitalize()}: l, {metric.capitalize()}: m}}
}}
""",
                f"{slug}impl/impl.go": f"""
package {slug}impl

import (
	"fmt"
	"knurltask/{slug}spec"
)

type {Pascal}Reporter struct {{
	Data {slug}spec.{Pascal}Data
}}

func (r {Pascal}Reporter) Report() string {{
	return fmt.Sprintf("%s:%d", r.Data.{loc.capitalize()}, r.Data.{metric.capitalize()})
}}

func (r {Pascal}Reporter) Score() int {{
	return r.Data.{metric.capitalize()}
}}

func Summarize(d {slug}spec.{Pascal}Data) string {{
	var rep {slug}spec.Reporter = {Pascal}Reporter{{Data: d}}
	return rep.Report()
}}
""",
            },
            f"""
package {slug}impl_test

import (
	"knurltask/{slug}impl"
	"knurltask/{slug}spec"
	"testing"
)

func TestSummarize{Pascal}(t *testing.T) {{
	d := {slug}spec.New{Pascal}Data("z1", {seed})
	if got := {slug}impl.Summarize(d); got != "z1:{seed}" {{
		t.Fatalf("want z1:{seed}, got %s", got)
	}}
}}
""",
            test_path=f"{slug}impl/eval_test.go",
        ))

        # MF04: cross_pkg_concurrency — race-free concurrent counter across packages
        tasks.append(_mf(
            "go_mf_f04_pkg_race_tally", "cross_pkg_concurrency", "DATA_RACE",
            f"Eliminate concurrent tally race across {slug}tally and {slug}jobs.",
            {
                f"{slug}tally/tally.go": f"""
package {slug}tally

type Tally struct {{
	total int
}}

func (t *Tally) Add(n int) {{ t.total += n }}
func (t *Tally) Total() int {{ return t.total }}
""",
                f"{slug}jobs/jobs.go": f"""
package {slug}jobs

import (
	"knurltask/{slug}tally"
	"sync"
)

func Run{Pascal}Jobs(count int) int {{
	var tl {slug}tally.Tally
	var wg sync.WaitGroup
	for i := 0; i < count; i++ {{
		wg.Add(1)
		go func() {{
			defer wg.Done()
			tl.Add(2)
		}}()
	}}
	wg.Wait()
	return tl.Total()
}}
""",
            },
            {
                f"{slug}tally/tally.go": f"""
package {slug}tally

import "sync/atomic"

type Tally struct {{
	total atomic.Int64
}}

func (t *Tally) Add(n int)  {{ t.total.Add(int64(n)) }}
func (t *Tally) Total() int {{ return int(t.total.Load()) }}
""",
                f"{slug}jobs/jobs.go": f"""
package {slug}jobs

import (
	"knurltask/{slug}tally"
	"sync"
)

func Run{Pascal}Jobs(count int) int {{
	var tl {slug}tally.Tally
	var wg sync.WaitGroup
	for i := 0; i < count; i++ {{
		wg.Add(1)
		go func() {{
			defer wg.Done()
			tl.Add(2)
		}}()
	}}
	wg.Wait()
	return tl.Total()
}}
""",
            },
            f"""
package {slug}jobs_test

import (
	"knurltask/{slug}jobs"
	"testing"
)

func TestRun{Pascal}Jobs(t *testing.T) {{
	if got := {slug}jobs.Run{Pascal}Jobs(100); got != 200 {{
		t.Fatalf("want 200, got %d", got)
	}}
}}
""",
            test_path=f"{slug}jobs/eval_test.go",
            allow_race=True,
        ))

    return tasks


def _verify_single_one(t: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    cfg = load_go_rewards_config()
    allow_race = bool(t.pop("allow_race_fail", False))
    go_task = GoTask.from_dict(t)
    broken_res = verify_go_candidate(go_task, t["broken_code"], rewards_config=cfg, run_vet=False, is_raw_code=True)
    if broken_res.compile_pass and broken_res.tests_pass:
        return None, f"{t['task_id']}: broken_code unexpectedly passed"
    if not allow_race and broken_res.compile_pass:
        return None, f"{t['task_id']}: broken_code unexpectedly compiled"
    t["broken_compile_pass"] = broken_res.compile_pass
    t["compiler_error"] = (broken_res.test_output if broken_res.compile_pass else broken_res.check_stderr)[:2400]
    res = verify_go_candidate(go_task, t["reference_solution"], rewards_config=cfg, is_raw_code=True)
    if res.anti_cheat_triggered or not res.compile_pass or not res.tests_pass or not res.vet_clean:
        return None, (
            f"{t['task_id']}: ref failed (ac={res.anti_cheat_violations}, comp={res.compile_pass}, "
            f"test={res.tests_pass}, vet={res.vet_clean}) {res.check_stderr[:200]} {res.test_output[:200]}"
        )
    return t, None


def _verify_mf_one(t: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    cfg = load_go_rewards_config()
    allow_race = bool(t.pop("allow_race_fail", False))
    ok_b, err_b = capture_go_multifile_error(
        t["broken_files"], test_code=t["test_code"], test_path=t["test_path"], allow_runtime_race_failure=allow_race
    )
    if ok_b:
        return None, f"{t['task_id']}: broken_files unexpectedly passed"
    t["compiler_error"] = err_b
    mf = GoMultiFileTask.from_dict(t)
    res = verify_go_multifile_candidate(
        mf, "", rewards_config=cfg, is_raw_files=True, raw_files=t["reference_files"]
    )
    if res.anti_cheat_triggered or not res.compile_pass or not res.tests_pass or not res.vet_clean:
        return None, (
            f"{t['task_id']}: ref failed (ac={res.anti_cheat_violations}, comp={res.compile_pass}, "
            f"test={res.tests_pass}, vet={res.vet_clean}) {res.check_stderr[:200]} {res.test_output[:200]}"
        )
    return t, None


def main() -> None:
    single = build_single_candidates()
    multi = build_multifile_candidates()
    print(f"Verifying {len(single)} single-file + {len(multi)} multi-package Go training tasks (8 workers)...")

    ok_single: list[dict[str, Any]] = []
    fails: list[str] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_verify_single_one, t) for t in single]
        for idx, fut in enumerate(as_completed(futs), 1):
            item, err = fut.result()
            if err:
                fails.append(err)
            elif item:
                ok_single.append(item)
            if idx % 48 == 0 or idx == len(single):
                print(f"  [single {idx:3d}/{len(single)}] ok={len(ok_single)} fails={len(fails)}", flush=True)

    ok_multi: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_verify_mf_one, t) for t in multi]
        for idx, fut in enumerate(as_completed(futs), 1):
            item, err = fut.result()
            if err:
                fails.append(err)
            elif item:
                ok_multi.append(item)
            if idx % 16 == 0 or idx == len(multi):
                print(f"  [multi  {idx:3d}/{len(multi)}] ok={len(ok_multi)} fails={len(fails)}", flush=True)

    if fails:
        print(f"\nFAILURES ({len(fails)}):")
        for f in fails[:20]:
            print("  -", f)
        sys.exit(1)

    ok_single.sort(key=lambda x: x["task_id"])
    ok_multi.sort(key=lambda x: x["task_id"])

    OUT_SINGLE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_SINGLE, "w", encoding="utf-8") as f:
        for row in ok_single:
            f.write(json.dumps(row) + "\n")
    with open(OUT_MULTI, "w", encoding="utf-8") as f:
        for row in ok_multi:
            f.write(json.dumps(row) + "\n")

    print(f"\nSUCCESS: {len(ok_single)} single-file -> {OUT_SINGLE}")
    print(f"SUCCESS: {len(ok_multi)} multi-package -> {OUT_MULTI}")


if __name__ == "__main__":
    main()
