"""Clean-room Python Diff-R2 codebases (part B: 7 train + 3 held-out val families)."""

from __future__ import annotations

from .types import CodebaseSpec, EditDelta

PYTHON_SPECS_B: tuple[CodebaseSpec, ...] = (
    # =========================================================================
    # 9. py_matrix_ops — Dense 2D matrix algebra library
    # =========================================================================
    CodebaseSpec(
        family="py_matrix_ops",
        language="python",
        split="train",
        file_path="matrix_ops.py",
        all_symbols=(
            "shape",
            "transpose",
            "matmul",
            "trace",
            "frobenius_norm",
            "submatrix",
        ),
        base_code='''from __future__ import annotations

import math

Matrix = list[list[float]]


def shape(mat: Matrix) -> tuple[int, int]:
    """Return (rows, cols) for a rectangular 2D matrix, raising ValueError if ragged."""
    if not mat:
        return (0, 0)
    cols = len(mat[0])
    for row in mat[1:]:
        if len(row) != cols:
            raise ValueError("matrix rows have inconsistent lengths")
    return (len(mat), cols)


def transpose(mat: Matrix) -> Matrix:
    """Return the transpose of a rectangular 2D matrix."""
    rows, cols = shape(mat)
    if rows == 0 or cols == 0:
        return []
    return [[mat[r][c] for r in range(rows)] for c in range(cols)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    """Multiply two compatible matrices A (m x k) and B (k x n)."""
    m, k1 = shape(a)
    k2, n = shape(b)
    if k1 != k2:
        raise ValueError(f"incompatible shapes ({m},{k1}) and ({k2},{n})")
    if m == 0 or n == 0:
        return []
    bt = transpose(b)
    return [
        [sum(x * y for x, y in zip(row_a, col_b)) for col_b in bt]
        for row_a in a
    ]


def trace(mat: Matrix) -> float:
    """Return the sum of the main diagonal of a square matrix."""
    rows, cols = shape(mat)
    if rows != cols:
        raise ValueError("trace requires a square matrix")
    return float(sum(mat[i][i] for i in range(rows)))


def frobenius_norm(mat: Matrix) -> float:
    """Return the Frobenius norm sqrt(sum(x^2)) of a matrix."""
    shape(mat)
    total = 0.0
    for row in mat:
        for val in row:
            total += val * val
    return math.sqrt(total)


def submatrix(
    mat: Matrix,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
) -> Matrix:
    """Extract slice [r0:r1, c0:c1] from a rectangular matrix."""
    rows, cols = shape(mat)
    if not (0 <= r0 <= r1 <= rows and 0 <= c0 <= c1 <= cols):
        raise IndexError("submatrix bounds out of range")
    return [row[c0:c1] for row in mat[r0:r1]]
''',
        test_header="import matrix_ops as m\n",
        base_tests="""
a = [[1.0, 2.0], [3.0, 4.0]]
assert m.transpose(a) == [[1.0, 3.0], [2.0, 4.0]]
assert m.matmul(a, [[1.0, 0.0], [0.0, 1.0]]) == a
assert m.trace(a) == 5.0
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="transpose_scale_param",
                instruction="Add an optional `scale: float = 1.0` parameter to `transpose` so every entry of the transposed matrix is multiplied by `scale`.",
                old_block='''def transpose(mat: Matrix) -> Matrix:
    """Return the transpose of a rectangular 2D matrix."""
    rows, cols = shape(mat)
    if rows == 0 or cols == 0:
        return []
    return [[mat[r][c] for r in range(rows)] for c in range(cols)]''',
                new_block='''def transpose(mat: Matrix, scale: float = 1.0) -> Matrix:
    """Return the transpose of a rectangular 2D matrix."""
    rows, cols = shape(mat)
    if rows == 0 or cols == 0:
        return []
    return [[mat[r][c] * scale for r in range(rows)] for c in range(cols)]''',
                touched_symbols=("transpose",),
                test_body="""
assert m.transpose([[1.0, 2.0], [3.0, 4.0]], scale=2.0) == [[2.0, 6.0], [4.0, 8.0]]
""",
                base_behavior_test="""
assert m.transpose([[1.0, 2.0], [3.0, 4.0]]) == [[1.0, 3.0], [2.0, 4.0]]
""",
            ),
            EditDelta(
                delta_id="matmul_round_digits",
                instruction="Add an optional `round_digits: int | None = None` parameter to `matmul` that rounds each product entry with `round(val, round_digits)` when provided.",
                old_block='''def matmul(a: Matrix, b: Matrix) -> Matrix:
    """Multiply two compatible matrices A (m x k) and B (k x n)."""
    m, k1 = shape(a)
    k2, n = shape(b)
    if k1 != k2:
        raise ValueError(f"incompatible shapes ({m},{k1}) and ({k2},{n})")
    if m == 0 or n == 0:
        return []
    bt = transpose(b)
    return [
        [sum(x * y for x, y in zip(row_a, col_b)) for col_b in bt]
        for row_a in a
    ]''',
                new_block='''def matmul(a: Matrix, b: Matrix, round_digits: int | None = None) -> Matrix:
    """Multiply two compatible matrices A (m x k) and B (k x n)."""
    m, k1 = shape(a)
    k2, n = shape(b)
    if k1 != k2:
        raise ValueError(f"incompatible shapes ({m},{k1}) and ({k2},{n})")
    if m == 0 or n == 0:
        return []
    bt = transpose(b)
    out = [
        [sum(x * y for x, y in zip(row_a, col_b)) for col_b in bt]
        for row_a in a
    ]
    if round_digits is not None:
        return [[round(v, round_digits) for v in row] for row in out]
    return out''',
                touched_symbols=("matmul",),
                test_body="""
res = m.matmul([[0.1, 0.2]], [[0.3], [0.4]], round_digits=3)
assert res == [[0.11]]
""",
                base_behavior_test="""
assert m.matmul([[2.0]], [[3.0]]) == [[6.0]]
""",
            ),
            EditDelta(
                delta_id="trace_offset_diag",
                instruction="Add an optional `offset: int = 0` parameter to `trace` to sum the `offset`-th diagonal (`offset > 0` above main diagonal, `offset < 0` below) and support rectangular matrices when `offset` is used.",
                old_block='''def trace(mat: Matrix) -> float:
    """Return the sum of the main diagonal of a square matrix."""
    rows, cols = shape(mat)
    if rows != cols:
        raise ValueError("trace requires a square matrix")
    return float(sum(mat[i][i] for i in range(rows)))''',
                new_block='''def trace(mat: Matrix, offset: int = 0) -> float:
    """Return the sum of the main diagonal of a square matrix."""
    rows, cols = shape(mat)
    if offset == 0 and rows != cols:
        raise ValueError("trace requires a square matrix")
    total = 0.0
    for r in range(rows):
        c = r + offset
        if 0 <= c < cols:
            total += mat[r][c]
    return float(total)''',
                touched_symbols=("trace",),
                test_body="""
assert m.trace([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], offset=1) == 8.0
assert m.trace([[1.0, 2.0], [3.0, 4.0]], offset=-1) == 3.0
""",
                base_behavior_test="""
assert m.trace([[1.0, 2.0], [3.0, 4.0]]) == 5.0
""",
            ),
            EditDelta(
                delta_id="frobenius_p_norm_mode",
                instruction="Add an optional `ord_kind: str = 'fro'` parameter to `frobenius_norm` supporting `'fro'` (Frobenius), `'max'` (maximum absolute entry), and `'l1'` (sum of absolute entries), raising `ValueError` otherwise.",
                old_block='''def frobenius_norm(mat: Matrix) -> float:
    """Return the Frobenius norm sqrt(sum(x^2)) of a matrix."""
    shape(mat)
    total = 0.0
    for row in mat:
        for val in row:
            total += val * val
    return math.sqrt(total)''',
                new_block='''def frobenius_norm(mat: Matrix, ord_kind: str = "fro") -> float:
    """Return the Frobenius norm sqrt(sum(x^2)) of a matrix."""
    shape(mat)
    if ord_kind == "fro":
        return math.sqrt(sum(val * val for row in mat for val in row))
    if ord_kind == "l1":
        return float(sum(abs(val) for row in mat for val in row))
    if ord_kind == "max":
        return float(max((abs(val) for row in mat for val in row), default=0.0))
    raise ValueError(f"unsupported norm kind: {ord_kind}")''',
                touched_symbols=("frobenius_norm",),
                test_body="""
assert m.frobenius_norm([[1.0, -4.0], [2.0, 3.0]], ord_kind="max") == 4.0
assert m.frobenius_norm([[1.0, -4.0], [2.0, 3.0]], ord_kind="l1") == 10.0
""",
                base_behavior_test="""
assert abs(m.frobenius_norm([[3.0, 4.0]]) - 5.0) < 1e-9
""",
            ),
            EditDelta(
                delta_id="submatrix_step_params",
                instruction="Add optional `r_step: int = 1` and `c_step: int = 1` stride parameters to `submatrix` (validating both are positive).",
                old_block='''def submatrix(
    mat: Matrix,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
) -> Matrix:
    """Extract slice [r0:r1, c0:c1] from a rectangular matrix."""
    rows, cols = shape(mat)
    if not (0 <= r0 <= r1 <= rows and 0 <= c0 <= c1 <= cols):
        raise IndexError("submatrix bounds out of range")
    return [row[c0:c1] for row in mat[r0:r1]]''',
                new_block='''def submatrix(
    mat: Matrix,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    r_step: int = 1,
    c_step: int = 1,
) -> Matrix:
    """Extract slice [r0:r1, c0:c1] from a rectangular matrix."""
    if r_step <= 0 or c_step <= 0:
        raise ValueError("step must be positive")
    rows, cols = shape(mat)
    if not (0 <= r0 <= r1 <= rows and 0 <= c0 <= c1 <= cols):
        raise IndexError("submatrix bounds out of range")
    return [row[c0:c1:c_step] for row in mat[r0:r1:r_step]]''',
                touched_symbols=("submatrix",),
                test_body="""
mat = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
assert m.submatrix(mat, 0, 3, 0, 3, r_step=2, c_step=2) == [[1.0, 3.0], [7.0, 9.0]]
""",
                base_behavior_test="""
mat = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
assert m.submatrix(mat, 0, 2, 1, 3) == [[2.0, 3.0], [5.0, 6.0]]
""",
            ),
        ),
    ),
    # =========================================================================
    # 10. py_booking_cal — Room/resource booking calendar
    # =========================================================================
    CodebaseSpec(
        family="py_booking_cal",
        language="python",
        split="train",
        file_path="booking_calendar.py",
        all_symbols=(
            "Booking",
            "merge_busy_intervals",
            "has_conflict",
            "find_free_slots",
            "expand_recurring",
            "utilization_ratio",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Booking:
    room: str
    start_min: int
    end_min: int
    title: str = ""


def merge_busy_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent [start, end) intervals into sorted disjoint spans."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def has_conflict(bookings: list[Booking], candidate: Booking) -> bool:
    """Return True if `candidate` overlaps any existing booking in the same room."""
    if candidate.end_min <= candidate.start_min:
        raise ValueError("candidate booking must have positive duration")
    for b in bookings:
        if b.room != candidate.room:
            continue
        if b.start_min < candidate.end_min and candidate.start_min < b.end_min:
            return True
    return False


def find_free_slots(
    bookings: list[Booking],
    room: str,
    day_start: int,
    day_end: int,
    min_duration: int,
) -> list[tuple[int, int]]:
    """Return all free [start, end) gaps within [day_start, day_end) of length >= min_duration."""
    busy = [
        (max(day_start, b.start_min), min(day_end, b.end_min))
        for b in bookings
        if b.room == room
    ]
    merged = merge_busy_intervals(busy)
    cursor = day_start
    slots: list[tuple[int, int]] = []
    for s, e in merged:
        if s - cursor >= min_duration:
            slots.append((cursor, s))
        cursor = max(cursor, e)
    if day_end - cursor >= min_duration:
        slots.append((cursor, day_end))
    return slots


def expand_recurring(
    base: Booking,
    step_min: int,
    count: int,
) -> list[Booking]:
    """Generate `count` recurring bookings offset by `step_min` minutes."""
    if count < 0 or step_min <= 0:
        raise ValueError("invalid recurrence parameters")
    return [
        Booking(
            room=base.room,
            start_min=base.start_min + i * step_min,
            end_min=base.end_min + i * step_min,
            title=base.title,
        )
        for i in range(count)
    ]


def utilization_ratio(
    bookings: list[Booking],
    room: str,
    day_start: int,
    day_end: int,
) -> float:
    """Compute fraction of [day_start, day_end) occupied by bookings in `room`."""
    span = day_end - day_start
    if span <= 0:
        return 0.0
    busy = [
        (max(day_start, b.start_min), min(day_end, b.end_min))
        for b in bookings
        if b.room == room
    ]
    merged = merge_busy_intervals(busy)
    occupied = sum(e - s for s, e in merged)
    return occupied / span
''',
        test_header="import booking_calendar as m\n",
        base_tests="""
bs = [m.Booking("R1", 60, 120), m.Booking("R1", 180, 240)]
assert m.find_free_slots(bs, "R1", 0, 300, 60) == [(0, 60), (120, 180), (240, 300)]
assert abs(m.utilization_ratio(bs, "R1", 0, 240) - 0.5) < 1e-9
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="merge_gap_tolerance",
                instruction="Add an optional `gap_tolerance: int = 0` parameter to `merge_busy_intervals` so intervals separated by at most `gap_tolerance` minutes (`s <= pe + gap_tolerance`) are merged together.",
                old_block='''def merge_busy_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent [start, end) intervals into sorted disjoint spans."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged''',
                new_block='''def merge_busy_intervals(
    intervals: list[tuple[int, int]],
    gap_tolerance: int = 0,
) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent [start, end) intervals into sorted disjoint spans."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe + gap_tolerance:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged''',
                touched_symbols=("merge_busy_intervals",),
                test_body="""
assert m.merge_busy_intervals([(0, 30), (35, 60)], gap_tolerance=5) == [(0, 60)]
assert m.merge_busy_intervals([(0, 30), (36, 60)], gap_tolerance=5) == [(0, 30), (36, 60)]
""",
                base_behavior_test="""
assert m.merge_busy_intervals([(0, 30), (35, 60)]) == [(0, 30), (35, 60)]
""",
            ),
            EditDelta(
                delta_id="conflict_buffer_minutes",
                instruction="Add an optional `buffer_min: int = 0` parameter to `has_conflict` that enforces a cleaning buffer of `buffer_min` minutes before and after each existing booking (`b.start_min - buffer_min < candidate.end_min and candidate.start_min < b.end_min + buffer_min`).",
                old_block='''def has_conflict(bookings: list[Booking], candidate: Booking) -> bool:
    """Return True if `candidate` overlaps any existing booking in the same room."""
    if candidate.end_min <= candidate.start_min:
        raise ValueError("candidate booking must have positive duration")
    for b in bookings:
        if b.room != candidate.room:
            continue
        if b.start_min < candidate.end_min and candidate.start_min < b.end_min:
            return True
    return False''',
                new_block='''def has_conflict(
    bookings: list[Booking],
    candidate: Booking,
    buffer_min: int = 0,
) -> bool:
    """Return True if `candidate` overlaps any existing booking in the same room."""
    if candidate.end_min <= candidate.start_min:
        raise ValueError("candidate booking must have positive duration")
    for b in bookings:
        if b.room != candidate.room:
            continue
        if b.start_min - buffer_min < candidate.end_min and candidate.start_min < b.end_min + buffer_min:
            return True
    return False''',
                touched_symbols=("has_conflict",),
                test_body="""
bs = [m.Booking("R1", 60, 120)]
assert m.has_conflict(bs, m.Booking("R1", 125, 150), buffer_min=10)
assert not m.has_conflict(bs, m.Booking("R1", 130, 150), buffer_min=10)
""",
                base_behavior_test="""
bs = [m.Booking("R1", 60, 120)]
assert not m.has_conflict(bs, m.Booking("R1", 125, 150))
""",
            ),
            EditDelta(
                delta_id="free_slots_guard_invalid_window",
                instruction="Fix `find_free_slots` to return `[]` immediately when `day_end <= day_start` or `min_duration <= 0`.",
                old_block='''def find_free_slots(
    bookings: list[Booking],
    room: str,
    day_start: int,
    day_end: int,
    min_duration: int,
) -> list[tuple[int, int]]:
    """Return all free [start, end) gaps within [day_start, day_end) of length >= min_duration."""
    busy = [''',
                new_block='''def find_free_slots(
    bookings: list[Booking],
    room: str,
    day_start: int,
    day_end: int,
    min_duration: int,
) -> list[tuple[int, int]]:
    """Return all free [start, end) gaps within [day_start, day_end) of length >= min_duration."""
    if day_end <= day_start or min_duration <= 0:
        return []
    busy = [''',
                touched_symbols=("find_free_slots",),
                test_body="""
assert m.find_free_slots([], "R1", 100, 50, 10) == []
assert m.find_free_slots([], "R1", 0, 100, 0) == []
""",
                base_behavior_test="""
assert m.find_free_slots([], "R1", 0, 100, 0) == [(0, 100)]
""",
            ),
            EditDelta(
                delta_id="expand_recurring_until_bound",
                instruction="Add an optional `max_end_min: int | None = None` parameter to `expand_recurring` that stops generating instances whose `end_min > max_end_min`.",
                old_block='''def expand_recurring(
    base: Booking,
    step_min: int,
    count: int,
) -> list[Booking]:
    """Generate `count` recurring bookings offset by `step_min` minutes."""
    if count < 0 or step_min <= 0:
        raise ValueError("invalid recurrence parameters")
    return [
        Booking(
            room=base.room,
            start_min=base.start_min + i * step_min,
            end_min=base.end_min + i * step_min,
            title=base.title,
        )
        for i in range(count)
    ]''',
                new_block='''def expand_recurring(
    base: Booking,
    step_min: int,
    count: int,
    max_end_min: int | None = None,
) -> list[Booking]:
    """Generate `count` recurring bookings offset by `step_min` minutes."""
    if count < 0 or step_min <= 0:
        raise ValueError("invalid recurrence parameters")
    out: list[Booking] = []
    for i in range(count):
        s = base.start_min + i * step_min
        e = base.end_min + i * step_min
        if max_end_min is not None and e > max_end_min:
            break
        out.append(Booking(room=base.room, start_min=s, end_min=e, title=base.title))
    return out''',
                touched_symbols=("expand_recurring",),
                test_body="""
b = m.Booking("R1", 0, 30, "standup")
assert len(m.expand_recurring(b, 60, 10, max_end_min=150)) == 3
""",
                base_behavior_test="""
b = m.Booking("R1", 0, 30, "standup")
assert len(m.expand_recurring(b, 60, 3)) == 3
""",
            ),
            EditDelta(
                delta_id="utilization_case_insensitive_room",
                instruction="Update `utilization_ratio` to compare room names case-insensitively (`b.room.lower() == room.lower()`).",
                old_block='''    busy = [
        (max(day_start, b.start_min), min(day_end, b.end_min))
        for b in bookings
        if b.room == room
    ]
    merged = merge_busy_intervals(busy)
    occupied = sum(e - s for s, e in merged)''',
                new_block='''    target = room.lower()
    busy = [
        (max(day_start, b.start_min), min(day_end, b.end_min))
        for b in bookings
        if b.room.lower() == target
    ]
    merged = merge_busy_intervals(busy)
    occupied = sum(e - s for s, e in merged)''',
                touched_symbols=("utilization_ratio",),
                test_body="""
bs = [m.Booking("RoomA", 0, 60)]
assert abs(m.utilization_ratio(bs, "rooma", 0, 120) - 0.5) < 1e-9
""",
                base_behavior_test="""
bs = [m.Booking("RoomA", 0, 60)]
assert m.utilization_ratio(bs, "rooma", 0, 120) == 0.0
""",
            ),
        ),
    ),
    # =========================================================================
    # 11. py_cli_flagparser — POSIX/GNU CLI argument parser
    # =========================================================================
    CodebaseSpec(
        family="py_cli_flagparser",
        language="python",
        split="train",
        file_path="cli_flagparser.py",
        all_symbols=(
            "FlagSpec",
            "ParseResult",
            "expand_short_bundles",
            "coerce_value",
            "parse_args",
            "format_usage",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FlagSpec:
    name: str
    short: str = ""
    kind: str = "str"  # "bool", "int", "str"
    default: object = None


@dataclass
class ParseResult:
    values: dict[str, object]
    positionals: list[str]


def expand_short_bundles(argv: list[str], bool_shorts: set[str]) -> list[str]:
    """Expand bundled short boolean flags like `-vf` into `['-v', '-f']`."""
    out: list[str] = []
    for tok in argv:
        if tok == "--":
            out.append(tok)
            continue
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 2:
            chars = tok[1:]
            if all(ch in bool_shorts for ch in chars):
                out.extend(f"-{ch}" for ch in chars)
                continue
        out.append(tok)
    return out


def coerce_value(raw: str, kind: str) -> object:
    """Coerce raw string argument to bool, int, or str."""
    if kind == "str":
        return raw
    if kind == "int":
        return int(raw)
    if kind == "bool":
        low = raw.lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise ValueError(f"invalid bool literal: {raw}")
    raise ValueError(f"unknown kind: {kind}")


def parse_args(argv: list[str], specs: list[FlagSpec]) -> ParseResult:
    """Parse CLI arguments according to FlagSpec definitions."""
    by_long = {s.name: s for s in specs}
    by_short = {s.short: s for s in specs if s.short}
    bool_shorts = {s.short for s in specs if s.short and s.kind == "bool"}
    tokens = expand_short_bundles(argv, bool_shorts)

    values: dict[str, object] = {
        s.name: (False if s.kind == "bool" and s.default is None else s.default)
        for s in specs
    }
    positionals: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--":
            positionals.extend(tokens[i + 1 :])
            break
        if tok.startswith("--") and len(tok) > 2:
            body = tok[2:]
            if "=" in body:
                name, raw_val = body.split("=", 1)
                if name not in by_long:
                    raise ValueError(f"unknown flag: --{name}")
                spec = by_long[name]
                values[spec.name] = coerce_value(raw_val, spec.kind)
                i += 1
                continue
            if body not in by_long:
                raise ValueError(f"unknown flag: --{body}")
            spec = by_long[body]
            if spec.kind == "bool":
                values[spec.name] = True
                i += 1
            else:
                if i + 1 >= len(tokens):
                    raise ValueError(f"missing value for --{body}")
                values[spec.name] = coerce_value(tokens[i + 1], spec.kind)
                i += 2
            continue
        if tok.startswith("-") and len(tok) == 2:
            ch = tok[1]
            if ch not in by_short:
                raise ValueError(f"unknown flag: -{ch}")
            spec = by_short[ch]
            if spec.kind == "bool":
                values[spec.name] = True
                i += 1
            else:
                if i + 1 >= len(tokens):
                    raise ValueError(f"missing value for -{ch}")
                values[spec.name] = coerce_value(tokens[i + 1], spec.kind)
                i += 2
            continue
        positionals.append(tok)
        i += 1
    return ParseResult(values=values, positionals=positionals)


def format_usage(prog: str, specs: list[FlagSpec]) -> str:
    """Format a compact one-line usage string listing all defined flags."""
    parts = [prog]
    for s in specs:
        piece = f"--{s.name}"
        if s.short:
            piece = f"-{s.short}|--{s.name}"
        if s.kind != "bool":
            piece += f" <{s.kind}>"
        parts.append(f"[{piece}]")
    return " ".join(parts)
''',
        test_header="import cli_flagparser as m\n",
        base_tests="""
specs = [m.FlagSpec("verbose", "v", "bool"), m.FlagSpec("force", "f", "bool"), m.FlagSpec("count", "n", "int", 1)]
r = m.parse_args(["-vf", "--count=5", "file.txt"], specs)
assert r.values == {"verbose": True, "force": True, "count": 5}
assert r.positionals == ["file.txt"]
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="stop_expanding_after_terminator",
                instruction="Fix `expand_short_bundles` so tokens appearing after the `--` end-of-options terminator are passed through verbatim without expanding bundled short flags.",
                old_block='''    for tok in argv:
        if tok == "--":
            out.append(tok)
            continue
        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 2:''',
                new_block='''    after_sep = False
    for tok in argv:
        if tok == "--":
            after_sep = True
            out.append(tok)
            continue
        if not after_sep and tok.startswith("-") and not tok.startswith("--") and len(tok) > 2:''',
                touched_symbols=("expand_short_bundles",),
                test_body="""
assert m.expand_short_bundles(["-vf", "--", "-vf"], {"v", "f"}) == ["-v", "-f", "--", "-vf"]
""",
                base_behavior_test="""
assert m.expand_short_bundles(["-vf", "--", "-vf"], {"v", "f"}) == ["-v", "-f", "--", "-v", "-f"]
""",
            ),
            EditDelta(
                delta_id="coerce_float_and_hex_int",
                instruction="Update `coerce_value` to support `kind == 'float'` (returning `float(raw)`) and parse base-0 integers (`int(raw, 0)`) for `kind == 'int'` so hex literals like `'0x10'` work.",
                old_block='''    if kind == "int":
        return int(raw)''',
                new_block='''    if kind == "int":
        return int(raw, 0)
    if kind == "float":
        return float(raw)''',
                touched_symbols=("coerce_value",),
                test_body="""
assert m.coerce_value("0x10", "int") == 16
assert abs(m.coerce_value("2.5", "float") - 2.5) < 1e-9
""",
                base_behavior_test="""
assert m.coerce_value("42", "int") == 42
""",
            ),
            EditDelta(
                delta_id="negated_long_bool_flags",
                instruction="Update `parse_args` to support `--no-<name>` for boolean flags (setting `values[name] = False` when `body.startswith('no-')` and `body[3:]` is a known bool flag).",
                old_block='''            if body not in by_long:
                raise ValueError(f"unknown flag: --{body}")
            spec = by_long[body]''',
                new_block='''            if body.startswith("no-") and body[3:] in by_long and by_long[body[3:]].kind == "bool":
                values[body[3:]] = False
                i += 1
                continue
            if body not in by_long:
                raise ValueError(f"unknown flag: --{body}")
            spec = by_long[body]''',
                touched_symbols=("parse_args",),
                test_body="""
specs = [m.FlagSpec("color", "c", "bool", True)]
r = m.parse_args(["--no-color"], specs)
assert r.values["color"] is False
""",
                base_behavior_test="""
specs = [m.FlagSpec("color", "c", "bool", True)]
assert m.parse_args([], specs).values["color"] is True
""",
            ),
            EditDelta(
                delta_id="env_fallback_in_parse_args",
                instruction="Add an optional `env: dict[str, str] | None = None` parameter to `parse_args`. Before parsing `argv`, initialize any flag whose uppercased name (`spec.name.upper().replace('-', '_')`) exists in `env` using `coerce_value`, while still letting explicit CLI flags override it.",
                old_block='''def parse_args(argv: list[str], specs: list[FlagSpec]) -> ParseResult:
    """Parse CLI arguments according to FlagSpec definitions."""
    by_long = {s.name: s for s in specs}
    by_short = {s.short: s for s in specs if s.short}
    bool_shorts = {s.short for s in specs if s.short and s.kind == "bool"}
    tokens = expand_short_bundles(argv, bool_shorts)

    values: dict[str, object] = {
        s.name: (False if s.kind == "bool" and s.default is None else s.default)
        for s in specs
    }''',
                new_block='''def parse_args(
    argv: list[str],
    specs: list[FlagSpec],
    env: dict[str, str] | None = None,
) -> ParseResult:
    """Parse CLI arguments according to FlagSpec definitions."""
    by_long = {s.name: s for s in specs}
    by_short = {s.short: s for s in specs if s.short}
    bool_shorts = {s.short for s in specs if s.short and s.kind == "bool"}
    tokens = expand_short_bundles(argv, bool_shorts)

    values: dict[str, object] = {
        s.name: (False if s.kind == "bool" and s.default is None else s.default)
        for s in specs
    }
    if env:
        for s in specs:
            ek = s.name.upper().replace("-", "_")
            if ek in env:
                values[s.name] = coerce_value(env[ek], s.kind)''',
                touched_symbols=("parse_args",),
                test_body="""
specs = [m.FlagSpec("max-jobs", "j", "int", 1)]
r1 = m.parse_args([], specs, env={"MAX_JOBS": "8"})
r2 = m.parse_args(["--max-jobs=3"], specs, env={"MAX_JOBS": "8"})
assert r1.values["max-jobs"] == 8 and r2.values["max-jobs"] == 3
""",
                base_behavior_test="""
specs = [m.FlagSpec("max-jobs", "j", "int", 1)]
assert m.parse_args([], specs).values["max-jobs"] == 1
""",
            ),
            EditDelta(
                delta_id="format_usage_show_defaults",
                instruction="Add an optional `show_defaults: bool = False` flag to `format_usage` that appends `=<default>` inside the flag bracket whenever `s.default is not None` and `s.kind != 'bool'`.",
                old_block='''def format_usage(prog: str, specs: list[FlagSpec]) -> str:
    """Format a compact one-line usage string listing all defined flags."""
    parts = [prog]
    for s in specs:
        piece = f"--{s.name}"
        if s.short:
            piece = f"-{s.short}|--{s.name}"
        if s.kind != "bool":
            piece += f" <{s.kind}>"
        parts.append(f"[{piece}]")
    return " ".join(parts)''',
                new_block='''def format_usage(prog: str, specs: list[FlagSpec], show_defaults: bool = False) -> str:
    """Format a compact one-line usage string listing all defined flags."""
    parts = [prog]
    for s in specs:
        piece = f"--{s.name}"
        if s.short:
            piece = f"-{s.short}|--{s.name}"
        if s.kind != "bool":
            piece += f" <{s.kind}>"
            if show_defaults and s.default is not None:
                piece += f"={s.default}"
        parts.append(f"[{piece}]")
    return " ".join(parts)''',
                touched_symbols=("format_usage",),
                test_body="""
u = m.format_usage("tool", [m.FlagSpec("jobs", "j", "int", 4)], show_defaults=True)
assert u == "tool [-j|--jobs <int>=4]"
""",
                base_behavior_test="""
u = m.format_usage("tool", [m.FlagSpec("jobs", "j", "int", 4)])
assert u == "tool [-j|--jobs <int>]"
""",
            ),
        ),
    ),
    # =========================================================================
    # 12. py_order_fsm — E-commerce order fulfillment state machine
    # =========================================================================
    CodebaseSpec(
        family="py_order_fsm",
        language="python",
        split="train",
        file_path="order_fsm.py",
        all_symbols=(
            "Order",
            "can_transition",
            "apply_transition",
            "apply_refund",
            "is_sla_breached",
            "summarize_orders",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass, field


ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "CREATED": {"PAID", "CANCELLED"},
    "PAID": {"PACKED", "CANCELLED", "REFUNDED"},
    "PACKED": {"SHIPPED", "CANCELLED"},
    "SHIPPED": {"DELIVERED", "RETURNED"},
    "DELIVERED": {"RETURNED", "REFUNDED"},
    "RETURNED": {"REFUNDED"},
    "CANCELLED": set(),
    "REFUNDED": set(),
}


@dataclass
class Order:
    order_id: str
    total_cents: int
    state: str = "CREATED"
    created_ts: int = 0
    updated_ts: int = 0
    refunded_cents: int = 0
    history: list[tuple[int, str, str]] = field(default_factory=list)


def can_transition(current: str, target: str) -> bool:
    """Return True if transitioning from `current` state to `target` state is valid."""
    return target in ALLOWED_TRANSITIONS.get(current, set())


def apply_transition(order: Order, target: str, ts: int) -> bool:
    """Attempt to transition `order` to `target` at timestamp `ts`."""
    if not can_transition(order.state, target):
        return False
    prev = order.state
    order.state = target
    order.updated_ts = ts
    order.history.append((ts, prev, target))
    return True


def apply_refund(order: Order, amount_cents: int, ts: int) -> int:
    """Record a partial or full refund on an order, returning the refunded delta."""
    if amount_cents <= 0:
        raise ValueError("refund amount must be positive")
    remaining = order.total_cents - order.refunded_cents
    if remaining <= 0:
        return 0
    delta = min(amount_cents, remaining)
    order.refunded_cents += delta
    order.updated_ts = ts
    if order.refunded_cents == order.total_cents and can_transition(order.state, "REFUNDED"):
        apply_transition(order, "REFUNDED", ts)
    return delta


def is_sla_breached(order: Order, now_ts: int, max_age_sec: int) -> bool:
    """Return True if an active (non-terminal) order exceeded `max_age_sec` since creation."""
    if order.state in ("DELIVERED", "CANCELLED", "REFUNDED"):
        return False
    return (now_ts - order.created_ts) > max_age_sec


def summarize_orders(orders: list[Order]) -> dict[str, int]:
    """Return counts per state plus net_revenue_cents across all orders."""
    summary: dict[str, int] = {"net_revenue_cents": 0}
    for o in orders:
        summary[o.state] = summary.get(o.state, 0) + 1
        if o.state not in ("CREATED", "CANCELLED"):
            summary["net_revenue_cents"] += o.total_cents - o.refunded_cents
    return summary
''',
        test_header="import order_fsm as m\n",
        base_tests="""
o = m.Order("O1", 1000, created_ts=10)
assert m.apply_transition(o, "PAID", 20)
assert m.apply_transition(o, "PACKED", 30)
assert not m.apply_transition(o, "DELIVERED", 40)
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="idempotent_same_state",
                instruction="Add an optional `allow_noop: bool = False` flag to `can_transition` so `can_transition(state, state, allow_noop=True)` returns `True` for any known state in `ALLOWED_TRANSITIONS`.",
                old_block='''def can_transition(current: str, target: str) -> bool:
    """Return True if transitioning from `current` state to `target` state is valid."""
    return target in ALLOWED_TRANSITIONS.get(current, set())''',
                new_block='''def can_transition(current: str, target: str, allow_noop: bool = False) -> bool:
    """Return True if transitioning from `current` state to `target` state is valid."""
    if allow_noop and current == target and current in ALLOWED_TRANSITIONS:
        return True
    return target in ALLOWED_TRANSITIONS.get(current, set())''',
                touched_symbols=("can_transition",),
                test_body="""
assert m.can_transition("PAID", "PAID", allow_noop=True)
assert not m.can_transition("UNKNOWN", "UNKNOWN", allow_noop=True)
""",
                base_behavior_test="""
assert not m.can_transition("PAID", "PAID")
""",
            ),
            EditDelta(
                delta_id="monotonic_timestamp_guard",
                instruction="In `apply_transition`, reject transitions where `ts < order.updated_ts` by raising a `ValueError('timestamp cannot move backwards')`.",
                old_block='''def apply_transition(order: Order, target: str, ts: int) -> bool:
    """Attempt to transition `order` to `target` at timestamp `ts`."""
    if not can_transition(order.state, target):
        return False''',
                new_block='''def apply_transition(order: Order, target: str, ts: int) -> bool:
    """Attempt to transition `order` to `target` at timestamp `ts`."""
    if ts < order.updated_ts:
        raise ValueError("timestamp cannot move backwards")
    if not can_transition(order.state, target):
        return False''',
                touched_symbols=("apply_transition",),
                test_body="""
o = m.Order("O2", 500, updated_ts=50)
try:
    m.apply_transition(o, "PAID", 40)
    assert False
except ValueError:
    pass
""",
                base_behavior_test="""
o = m.Order("O2", 500, updated_ts=50)
assert m.apply_transition(o, "PAID", 40)
""",
            ),
            EditDelta(
                delta_id="disallow_refund_unpaid",
                instruction="Fix `apply_refund` so orders in `'CREATED'` or `'CANCELLED'` state cannot be refunded (return `0` without mutating `order`).",
                old_block='''    if amount_cents <= 0:
        raise ValueError("refund amount must be positive")
    remaining = order.total_cents - order.refunded_cents''',
                new_block='''    if amount_cents <= 0:
        raise ValueError("refund amount must be positive")
    if order.state in ("CREATED", "CANCELLED"):
        return 0
    remaining = order.total_cents - order.refunded_cents''',
                touched_symbols=("apply_refund",),
                test_body="""
o = m.Order("O3", 1000, state="CREATED")
assert m.apply_refund(o, 500, 10) == 0 and o.refunded_cents == 0
""",
                base_behavior_test="""
o = m.Order("O3", 1000, state="CREATED")
assert m.apply_refund(o, 500, 10) == 500
""",
            ),
            EditDelta(
                delta_id="sla_since_last_update",
                instruction="Add an optional `from_last_update: bool = False` flag to `is_sla_breached` that measures age against `order.updated_ts` instead of `order.created_ts` when `True`.",
                old_block='''def is_sla_breached(order: Order, now_ts: int, max_age_sec: int) -> bool:
    """Return True if an active (non-terminal) order exceeded `max_age_sec` since creation."""
    if order.state in ("DELIVERED", "CANCELLED", "REFUNDED"):
        return False
    return (now_ts - order.created_ts) > max_age_sec''',
                new_block='''def is_sla_breached(
    order: Order,
    now_ts: int,
    max_age_sec: int,
    from_last_update: bool = False,
) -> bool:
    """Return True if an active (non-terminal) order exceeded `max_age_sec` since creation."""
    if order.state in ("DELIVERED", "CANCELLED", "REFUNDED"):
        return False
    ref_ts = order.updated_ts if from_last_update else order.created_ts
    return (now_ts - ref_ts) > max_age_sec''',
                touched_symbols=("is_sla_breached",),
                test_body="""
o = m.Order("O4", 100, state="PAID", created_ts=0, updated_ts=80)
assert m.is_sla_breached(o, 100, 50, from_last_update=False)
assert not m.is_sla_breached(o, 100, 50, from_last_update=True)
""",
                base_behavior_test="""
o = m.Order("O4", 100, state="PAID", created_ts=0, updated_ts=80)
assert m.is_sla_breached(o, 100, 50)
""",
            ),
            EditDelta(
                delta_id="summarize_total_refunded",
                instruction="Add `'total_refunded_cents'` to the dictionary returned by `summarize_orders`, summing `o.refunded_cents` across all orders.",
                old_block='''    summary: dict[str, int] = {"net_revenue_cents": 0}
    for o in orders:
        summary[o.state] = summary.get(o.state, 0) + 1
        if o.state not in ("CREATED", "CANCELLED"):
            summary["net_revenue_cents"] += o.total_cents - o.refunded_cents
    return summary''',
                new_block='''    summary: dict[str, int] = {"net_revenue_cents": 0, "total_refunded_cents": 0}
    for o in orders:
        summary[o.state] = summary.get(o.state, 0) + 1
        summary["total_refunded_cents"] += o.refunded_cents
        if o.state not in ("CREATED", "CANCELLED"):
            summary["net_revenue_cents"] += o.total_cents - o.refunded_cents
    return summary''',
                touched_symbols=("summarize_orders",),
                test_body="""
os_list = [m.Order("1", 500, state="PAID", refunded_cents=120), m.Order("2", 300, state="DELIVERED", refunded_cents=30)]
s = m.summarize_orders(os_list)
assert s["total_refunded_cents"] == 150 and s["net_revenue_cents"] == 650
""",
                base_behavior_test="""
s = m.summarize_orders([m.Order("1", 500, state="PAID", refunded_cents=100)])
assert "total_refunded_cents" not in s and s["net_revenue_cents"] == 400
""",
            ),
        ),
    ),
    # =========================================================================
    # 13. py_semver_resolver — SemVer 2.0 parser & range matcher
    # =========================================================================
    CodebaseSpec(
        family="py_semver_resolver",
        language="python",
        split="train",
        file_path="semver_resolver.py",
        all_symbols=(
            "SemVer",
            "parse_version",
            "compare_versions",
            "matches_constraint",
            "select_best_version",
            "bump_version",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass
import re


SEMVER_RE = re.compile(
    r"^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)(?:-([0-9A-Za-z.-]+))?(?:\\+([0-9A-Za-z.-]+))?$"
)


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: str = ""
    build: str = ""


def parse_version(raw: str) -> SemVer:
    """Parse a strict SemVer 2.0 string into a SemVer object."""
    m = SEMVER_RE.match(raw.strip())
    if not m:
        raise ValueError(f"invalid semver: {raw}")
    return SemVer(
        major=int(m.group(1)),
        minor=int(m.group(2)),
        patch=int(m.group(3)),
        prerelease=m.group(4) or "",
        build=m.group(5) or "",
    )


def compare_versions(a: SemVer, b: SemVer) -> int:
    """Compare two SemVer versions returning -1, 0, or 1 (ignoring build metadata)."""
    core_a = (a.major, a.minor, a.patch)
    core_b = (b.major, b.minor, b.patch)
    if core_a != core_b:
        return -1 if core_a < core_b else 1
    if a.prerelease == b.prerelease:
        return 0
    if not a.prerelease:
        return 1
    if not b.prerelease:
        return -1
    return -1 if a.prerelease < b.prerelease else 1


def matches_constraint(ver: SemVer, constraint: str) -> bool:
    """Check whether `ver` satisfies an exact, >=, <=, ^, or ~ constraint."""
    c = constraint.strip()
    if c.startswith("^"):
        base = parse_version(c[1:])
        upper = SemVer(base.major + 1, 0, 0)
        return compare_versions(ver, base) >= 0 and compare_versions(ver, upper) < 0
    if c.startswith("~"):
        base = parse_version(c[1:])
        upper = SemVer(base.major, base.minor + 1, 0)
        return compare_versions(ver, base) >= 0 and compare_versions(ver, upper) < 0
    if c.startswith(">="):
        return compare_versions(ver, parse_version(c[2:])) >= 0
    if c.startswith("<="):
        return compare_versions(ver, parse_version(c[2:])) <= 0
    return compare_versions(ver, parse_version(c)) == 0


def select_best_version(available: list[str], constraint: str) -> str | None:
    """Select the highest available version string matching `constraint`."""
    matched: list[tuple[SemVer, str]] = []
    for raw in available:
        sv = parse_version(raw)
        if matches_constraint(sv, constraint):
            matched.append((sv, raw))
    if not matched:
        return None
    best = matched[0]
    for item in matched[1:]:
        if compare_versions(item[0], best[0]) > 0:
            best = item
    return best[1]


def bump_version(ver: SemVer, part: str) -> SemVer:
    """Bump major, minor, or patch component, resetting lower parts and metadata."""
    if part == "major":
        return SemVer(ver.major + 1, 0, 0)
    if part == "minor":
        return SemVer(ver.major, ver.minor + 1, 0)
    if part == "patch":
        return SemVer(ver.major, ver.minor, ver.patch + 1)
    raise ValueError(f"unknown bump part: {part}")
''',
        test_header="import semver_resolver as m\n",
        base_tests="""
assert m.parse_version("1.2.3-alpha.1+exp") == m.SemVer(1, 2, 3, "alpha.1", "exp")
assert m.select_best_version(["1.0.0", "1.4.2", "2.0.0"], "^1.2.0") == "1.4.2"
assert m.bump_version(m.SemVer(1, 2, 3), "minor") == m.SemVer(1, 3, 0)
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="parse_optional_v_prefix",
                instruction="Update `parse_version` to accept an optional leading `'v'` or `'V'` prefix (e.g., `'v1.2.3'`).",
                old_block='''def parse_version(raw: str) -> SemVer:
    """Parse a strict SemVer 2.0 string into a SemVer object."""
    m = SEMVER_RE.match(raw.strip())''',
                new_block='''def parse_version(raw: str) -> SemVer:
    """Parse a strict SemVer 2.0 string into a SemVer object."""
    cleaned = raw.strip()
    if cleaned.startswith(("v", "V")):
        cleaned = cleaned[1:]
    m = SEMVER_RE.match(cleaned)''',
                touched_symbols=("parse_version",),
                test_body="""
assert m.parse_version("v2.3.4") == m.SemVer(2, 3, 4)
""",
                base_behavior_test="""
try:
    m.parse_version("v2.3.4")
    assert False
except ValueError:
    pass
""",
            ),
            EditDelta(
                delta_id="semver_numeric_prerelease_cmp",
                instruction="Fix `compare_versions` to follow SemVer 2.0 dot-separated prerelease identifier comparison: compare identifier-by-identifier, comparing numeric identifiers numerically (`alpha.2 < alpha.10`), numeric identifiers before alphanumeric, and shorter prefix before longer.",
                old_block='''    if not b.prerelease:
        return -1
    return -1 if a.prerelease < b.prerelease else 1''',
                new_block='''    if not b.prerelease:
        return -1
    pa = a.prerelease.split(".")
    pb = b.prerelease.split(".")
    for x, y in zip(pa, pb):
        if x == y:
            continue
        x_num, y_num = x.isdigit(), y.isdigit()
        if x_num and y_num:
            return -1 if int(x) < int(y) else 1
        if x_num != y_num:
            return -1 if x_num else 1
        return -1 if x < y else 1
    return -1 if len(pa) < len(pb) else 1''',
                touched_symbols=("compare_versions",),
                test_body="""
assert m.compare_versions(m.parse_version("1.0.0-alpha.2"), m.parse_version("1.0.0-alpha.10")) == -1
assert m.compare_versions(m.parse_version("1.0.0-1"), m.parse_version("1.0.0-alpha")) == -1
""",
                base_behavior_test="""
assert m.compare_versions(m.parse_version("1.0.0-alpha.2"), m.parse_version("1.0.0-alpha.10")) == 1
""",
            ),
            EditDelta(
                delta_id="caret_zero_major_rule",
                instruction="Fix `^` handling in `matches_constraint` for `0.x.y` versions per Cargo/NPM SemVer rules: for `0.minor.patch` with `minor > 0`, upper bound is `SemVer(0, minor + 1, 0)`; for `0.0.patch`, upper bound is `SemVer(0, 0, patch + 1)`.",
                old_block='''    if c.startswith("^"):
        base = parse_version(c[1:])
        upper = SemVer(base.major + 1, 0, 0)
        return compare_versions(ver, base) >= 0 and compare_versions(ver, upper) < 0''',
                new_block='''    if c.startswith("^"):
        base = parse_version(c[1:])
        if base.major > 0:
            upper = SemVer(base.major + 1, 0, 0)
        elif base.minor > 0:
            upper = SemVer(0, base.minor + 1, 0)
        else:
            upper = SemVer(0, 0, base.patch + 1)
        return compare_versions(ver, base) >= 0 and compare_versions(ver, upper) < 0''',
                touched_symbols=("matches_constraint",),
                test_body="""
assert m.matches_constraint(m.parse_version("0.2.9"), "^0.2.3")
assert not m.matches_constraint(m.parse_version("0.3.0"), "^0.2.3")
assert not m.matches_constraint(m.parse_version("0.0.4"), "^0.0.3")
""",
                base_behavior_test="""
assert m.matches_constraint(m.parse_version("0.3.0"), "^0.2.3")
""",
            ),
            EditDelta(
                delta_id="select_exclude_prerelease",
                instruction="Add an optional `include_prerelease: bool = False` flag to `select_best_version`. When `False`, skip candidate versions that have a non-empty `prerelease` tag.",
                old_block='''def select_best_version(available: list[str], constraint: str) -> str | None:
    """Select the highest available version string matching `constraint`."""
    matched: list[tuple[SemVer, str]] = []
    for raw in available:
        sv = parse_version(raw)
        if matches_constraint(sv, constraint):
            matched.append((sv, raw))''',
                new_block='''def select_best_version(
    available: list[str],
    constraint: str,
    include_prerelease: bool = False,
) -> str | None:
    """Select the highest available version string matching `constraint`."""
    matched: list[tuple[SemVer, str]] = []
    for raw in available:
        sv = parse_version(raw)
        if sv.prerelease and not include_prerelease:
            continue
        if matches_constraint(sv, constraint):
            matched.append((sv, raw))''',
                touched_symbols=("select_best_version",),
                test_body="""
assert m.select_best_version(["1.2.0", "1.3.0-rc.1"], "^1.0.0") == "1.2.0"
assert m.select_best_version(["1.2.0", "1.3.0-rc.1"], "^1.0.0", include_prerelease=True) == "1.3.0-rc.1"
""",
                base_behavior_test="""
assert m.select_best_version(["1.2.0", "1.3.0-rc.1"], "^1.0.0") == "1.3.0-rc.1"
""",
            ),
            EditDelta(
                delta_id="bump_graduate_prerelease",
                instruction="Update `bump_version` so bumping `'patch'` on a prerelease version (e.g., `1.2.3-rc.1`) graduates it to the clean release `1.2.3` instead of incrementing to `1.2.4`.",
                old_block='''    if part == "patch":
        return SemVer(ver.major, ver.minor, ver.patch + 1)''',
                new_block='''    if part == "patch":
        if ver.prerelease:
            return SemVer(ver.major, ver.minor, ver.patch)
        return SemVer(ver.major, ver.minor, ver.patch + 1)''',
                touched_symbols=("bump_version",),
                test_body="""
assert m.bump_version(m.SemVer(1, 2, 3, "rc.1"), "patch") == m.SemVer(1, 2, 3)
assert m.bump_version(m.SemVer(1, 2, 3), "patch") == m.SemVer(1, 2, 4)
""",
                base_behavior_test="""
assert m.bump_version(m.SemVer(1, 2, 3, "rc.1"), "patch") == m.SemVer(1, 2, 4)
""",
            ),
        ),
    ),
    # =========================================================================
    # 14. py_csv_dialect — RFC-4180 CSV parser, projector & aggregator
    # =========================================================================
    CodebaseSpec(
        family="py_csv_dialect",
        language="python",
        split="train",
        file_path="csv_table.py",
        all_symbols=(
            "parse_csv_line",
            "load_records",
            "project_columns",
            "deduplicate_records",
            "group_sum",
        ),
        base_code='''from __future__ import annotations


def parse_csv_line(line: str, delimiter: str = ",") -> list[str]:
    """Parse one RFC-4180 CSV line supporting double-quoted fields and escaped quotes."""
    fields: list[str] = []
    buf: list[str] = []
    in_quotes = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and line[i + 1] == '"':
                    buf.append('"')
                    i += 2
                    continue
                in_quotes = False
            else:
                buf.append(ch)
        else:
            if ch == '"':
                in_quotes = True
            elif ch == delimiter:
                fields.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        i += 1
    fields.append("".join(buf))
    return fields


def load_records(text: str, delimiter: str = ",") -> list[dict[str, str]]:
    """Parse CSV text with a header row into a list of row dicts."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    headers = parse_csv_line(lines[0], delimiter)
    records: list[dict[str, str]] = []
    for ln in lines[1:]:
        vals = parse_csv_line(ln, delimiter)
        row: dict[str, str] = {}
        for idx, h in enumerate(headers):
            row[h] = vals[idx] if idx < len(vals) else ""
        records.append(row)
    return records


def project_columns(
    records: list[dict[str, str]],
    columns: list[str],
) -> list[dict[str, str]]:
    """Return new row dicts containing only the requested `columns`."""
    return [{col: r.get(col, "") for col in columns} for r in records]


def deduplicate_records(
    records: list[dict[str, str]],
    key_cols: list[str],
) -> list[dict[str, str]]:
    """Deduplicate records by `key_cols`, keeping the first occurrence."""
    seen: set[tuple[str, ...]] = set()
    out: list[dict[str, str]] = []
    for r in records:
        key = tuple(r.get(c, "") for c in key_cols)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def group_sum(
    records: list[dict[str, str]],
    group_col: str,
    value_col: str,
) -> dict[str, float]:
    """Sum numeric values in `value_col` grouped by `group_col`."""
    totals: dict[str, float] = {}
    for r in records:
        grp = r.get(group_col, "")
        val = float(r[value_col])
        totals[grp] = totals.get(grp, 0.0) + val
    return totals
''',
        test_header="import csv_table as m\n",
        base_tests="""
assert m.parse_csv_line('a,"b,c","d""e"') == ["a", "b,c", 'd"e']
recs = m.load_records("k,v\\nx,10\\ny,20\\nx,5")
assert m.group_sum(recs, "k", "v") == {"x": 15.0, "y": 20.0}
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="detect_unclosed_quote",
                instruction="Fix `parse_csv_line` to raise `ValueError('unterminated quoted field')` if `in_quotes` is still `True` when the end of `line` is reached.",
                old_block='''        i += 1
    fields.append("".join(buf))
    return fields''',
                new_block='''        i += 1
    if in_quotes:
        raise ValueError("unterminated quoted field")
    fields.append("".join(buf))
    return fields''',
                touched_symbols=("parse_csv_line",),
                test_body="""
try:
    m.parse_csv_line('a,"unterminated')
    assert False
except ValueError:
    pass
""",
                base_behavior_test="""
assert m.parse_csv_line('a,"unterminated') == ["a", "unterminated"]
""",
            ),
            EditDelta(
                delta_id="load_records_strip_headers",
                instruction="Add an optional `strip_whitespace: bool = False` flag to `load_records` that trims leading/trailing whitespace from both header names and cell values when enabled.",
                old_block='''def load_records(text: str, delimiter: str = ",") -> list[dict[str, str]]:
    """Parse CSV text with a header row into a list of row dicts."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    headers = parse_csv_line(lines[0], delimiter)
    records: list[dict[str, str]] = []
    for ln in lines[1:]:
        vals = parse_csv_line(ln, delimiter)
        row: dict[str, str] = {}
        for idx, h in enumerate(headers):
            row[h] = vals[idx] if idx < len(vals) else ""
        records.append(row)
    return records''',
                new_block='''def load_records(
    text: str,
    delimiter: str = ",",
    strip_whitespace: bool = False,
) -> list[dict[str, str]]:
    """Parse CSV text with a header row into a list of row dicts."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    headers = parse_csv_line(lines[0], delimiter)
    if strip_whitespace:
        headers = [h.strip() for h in headers]
    records: list[dict[str, str]] = []
    for ln in lines[1:]:
        vals = parse_csv_line(ln, delimiter)
        row: dict[str, str] = {}
        for idx, h in enumerate(headers):
            v = vals[idx] if idx < len(vals) else ""
            row[h] = v.strip() if strip_whitespace else v
        records.append(row)
    return records''',
                touched_symbols=("load_records",),
                test_body="""
recs = m.load_records(" name , age \\n Alice , 30 ", strip_whitespace=True)
assert recs == [{"name": "Alice", "age": "30"}]
""",
                base_behavior_test="""
recs = m.load_records(" name , age \\n Alice , 30 ")
assert " name " in recs[0]
""",
            ),
            EditDelta(
                delta_id="project_rename_map",
                instruction="Add an optional `rename: dict[str, str] | None = None` parameter to `project_columns` that renames output keys using `rename.get(col, col)`.",
                old_block='''def project_columns(
    records: list[dict[str, str]],
    columns: list[str],
) -> list[dict[str, str]]:
    """Return new row dicts containing only the requested `columns`."""
    return [{col: r.get(col, "") for col in columns} for r in records]''',
                new_block='''def project_columns(
    records: list[dict[str, str]],
    columns: list[str],
    rename: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Return new row dicts containing only the requested `columns`."""
    mapping = rename or {}
    return [{mapping.get(col, col): r.get(col, "") for col in columns} for r in records]''',
                touched_symbols=("project_columns",),
                test_body="""
assert m.project_columns([{"a": "1", "b": "2"}], ["a"], rename={"a": "alpha"}) == [{"alpha": "1"}]
""",
                base_behavior_test="""
assert m.project_columns([{"a": "1", "b": "2"}], ["a"]) == [{"a": "1"}]
""",
            ),
            EditDelta(
                delta_id="dedupe_keep_last",
                instruction="Add an optional `keep: str = 'first'` parameter to `deduplicate_records` supporting `'first'` and `'last'` (preserving the order of kept rows, raising `ValueError` for other values).",
                old_block='''def deduplicate_records(
    records: list[dict[str, str]],
    key_cols: list[str],
) -> list[dict[str, str]]:
    """Deduplicate records by `key_cols`, keeping the first occurrence."""
    seen: set[tuple[str, ...]] = set()
    out: list[dict[str, str]] = []
    for r in records:
        key = tuple(r.get(c, "") for c in key_cols)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out''',
                new_block='''def deduplicate_records(
    records: list[dict[str, str]],
    key_cols: list[str],
    keep: str = "first",
) -> list[dict[str, str]]:
    """Deduplicate records by `key_cols`, keeping the first occurrence."""
    if keep not in ("first", "last"):
        raise ValueError("keep must be 'first' or 'last'")
    if keep == "first":
        seen: set[tuple[str, ...]] = set()
        out: list[dict[str, str]] = []
        for r in records:
            key = tuple(r.get(c, "") for c in key_cols)
            if key not in seen:
                seen.add(key)
                out.append(r)
        return out
    seen_last: set[tuple[str, ...]] = set()
    rev: list[dict[str, str]] = []
    for r in reversed(records):
        key = tuple(r.get(c, "") for c in key_cols)
        if key not in seen_last:
            seen_last.add(key)
            rev.append(r)
    rev.reverse()
    return rev''',
                touched_symbols=("deduplicate_records",),
                test_body="""
rs = [{"id": "1", "v": "a"}, {"id": "2", "v": "b"}, {"id": "1", "v": "c"}]
assert m.deduplicate_records(rs, ["id"], keep="last") == [{"id": "2", "v": "b"}, {"id": "1", "v": "c"}]
""",
                base_behavior_test="""
rs = [{"id": "1", "v": "a"}, {"id": "2", "v": "b"}, {"id": "1", "v": "c"}]
assert m.deduplicate_records(rs, ["id"]) == [{"id": "1", "v": "a"}, {"id": "2", "v": "b"}]
""",
            ),
            EditDelta(
                delta_id="group_sum_skip_missing",
                instruction="Update `group_sum` to safely skip rows where `value_col` is missing or empty/whitespace instead of raising `KeyError`/`ValueError`.",
                old_block='''    for r in records:
        grp = r.get(group_col, "")
        val = float(r[value_col])
        totals[grp] = totals.get(grp, 0.0) + val''',
                new_block='''    for r in records:
        raw_v = r.get(value_col, "").strip()
        if not raw_v:
            continue
        grp = r.get(group_col, "")
        val = float(raw_v)
        totals[grp] = totals.get(grp, 0.0) + val''',
                touched_symbols=("group_sum",),
                test_body="""
rs = [{"k": "a", "v": "2"}, {"k": "a", "v": ""}, {"k": "b"}]
assert m.group_sum(rs, "k", "v") == {"a": 2.0}
""",
                base_behavior_test="""
rs = [{"k": "a", "v": "2"}, {"k": "b", "v": "3"}]
assert m.group_sum(rs, "k", "v") == {"a": 2.0, "b": 3.0}
""",
            ),
        ),
    ),
    # =========================================================================
    # 15. py_cron_matcher — 5-field cron expression parser & schedule walker
    # =========================================================================
    CodebaseSpec(
        family="py_cron_matcher",
        language="python",
        split="train",
        file_path="cron_matcher.py",
        all_symbols=(
            "CronSpec",
            "parse_field",
            "parse_cron",
            "matches_dt",
            "next_fire",
            "list_fires_in_window",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class CronSpec:
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0=Sun..6=Sat


def parse_field(expr: str, lo: int, hi: int) -> frozenset[int]:
    """Parse one cron field supporting `*`, `*/step`, `a-b`, `a-b/step`, and comma lists."""
    values: set[int] = set()
    for part in expr.split(","):
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError("step must be positive")
        else:
            base = part
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            a_s, b_s = base.split("-", 1)
            start, end = int(a_s), int(b_s)
        else:
            val = int(base)
            start, end = val, val
        if start < lo or end > hi or start > end:
            raise ValueError(f"range out of bounds: {part}")
        values.update(range(start, end + 1, step))
    return frozenset(values)


def parse_cron(expr: str) -> CronSpec:
    """Parse a standard 5-field cron expression."""
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError("cron expression must have 5 fields")
    return CronSpec(
        minutes=parse_field(parts[0], 0, 59),
        hours=parse_field(parts[1], 0, 23),
        days=parse_field(parts[2], 1, 31),
        months=parse_field(parts[3], 1, 12),
        weekdays=parse_field(parts[4], 0, 6),
    )


def matches_dt(spec: CronSpec, dt: datetime) -> bool:
    """Return True if `dt` (truncated to minute) matches `spec`."""
    cron_wday = (dt.weekday() + 1) % 7
    return (
        dt.minute in spec.minutes
        and dt.hour in spec.hours
        and dt.day in spec.days
        and dt.month in spec.months
        and cron_wday in spec.weekdays
    )


def next_fire(spec: CronSpec, after: datetime, max_minutes: int = 525600) -> datetime | None:
    """Find the earliest minute strictly after `after` matching `spec`."""
    cur = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    for _ in range(max_minutes):
        if matches_dt(spec, cur):
            return cur
        cur += timedelta(minutes=1)
    return None


def list_fires_in_window(spec: CronSpec, start: datetime, end: datetime) -> list[datetime]:
    """Enumerate all matching datetimes within [start, end] inclusive."""
    out: list[datetime] = []
    cur = start.replace(second=0, microsecond=0)
    if cur < start:
        cur += timedelta(minutes=1)
    while cur <= end:
        if matches_dt(spec, cur):
            out.append(cur)
        cur += timedelta(minutes=1)
    return out
''',
        test_header="from datetime import datetime\nimport cron_matcher as m\n",
        base_tests="""
spec = m.parse_cron("*/15 9 * * *")
assert m.matches_dt(spec, datetime(2026, 1, 5, 9, 30))
assert m.next_fire(spec, datetime(2026, 1, 5, 9, 30)) == datetime(2026, 1, 5, 9, 45)
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="parse_field_single_with_step",
                instruction="Update `parse_field` so a single starting value with a step (e.g., `5/15`) means starting at `5` up to `hi` stepping by `15`, matching standard Vixie cron behavior.",
                old_block='''        else:
            val = int(base)
            start, end = val, val''',
                new_block='''        else:
            val = int(base)
            start = val
            end = hi if "/" in part else val''',
                touched_symbols=("parse_field",),
                test_body="""
assert m.parse_field("5/15", 0, 59) == frozenset({5, 20, 35, 50})
""",
                base_behavior_test="""
assert m.parse_field("5/15", 0, 59) == frozenset({5})
""",
            ),
            EditDelta(
                delta_id="parse_cron_macros_and_sunday7",
                instruction="Update `parse_cron` to support `@hourly` (`0 * * * *`), `@daily` (`0 0 * * *`), and `@weekly` (`0 0 * * 0`) macros, and normalize weekday `7` to `0` (Sunday).",
                old_block='''def parse_cron(expr: str) -> CronSpec:
    """Parse a standard 5-field cron expression."""
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError("cron expression must have 5 fields")
    return CronSpec(
        minutes=parse_field(parts[0], 0, 59),
        hours=parse_field(parts[1], 0, 23),
        days=parse_field(parts[2], 1, 31),
        months=parse_field(parts[3], 1, 12),
        weekdays=parse_field(parts[4], 0, 6),
    )''',
                new_block='''def parse_cron(expr: str) -> CronSpec:
    """Parse a standard 5-field cron expression."""
    macros = {"@hourly": "0 * * * *", "@daily": "0 0 * * *", "@weekly": "0 0 * * 0"}
    raw = macros.get(expr.strip().lower(), expr.strip())
    parts = raw.split()
    if len(parts) != 5:
        raise ValueError("cron expression must have 5 fields")
    raw_wdays = parse_field(parts[4], 0, 7)
    wdays = frozenset(0 if d == 7 else d for d in raw_wdays)
    return CronSpec(
        minutes=parse_field(parts[0], 0, 59),
        hours=parse_field(parts[1], 0, 23),
        days=parse_field(parts[2], 1, 31),
        months=parse_field(parts[3], 1, 12),
        weekdays=wdays,
    )''',
                touched_symbols=("parse_cron",),
                test_body="""
assert m.parse_cron("@daily") == m.parse_cron("0 0 * * *")
assert m.parse_cron("0 0 * * 7").weekdays == frozenset({0})
""",
                base_behavior_test="""
try:
    m.parse_cron("@daily")
    assert False
except ValueError:
    pass
""",
            ),
            EditDelta(
                delta_id="matches_dt_or_day_weekday",
                instruction="Add an optional `standard_or: bool = False` flag to `matches_dt`. When `True` and BOTH `days` (len < 31) and `weekdays` (len < 7) are restricted, match if EITHER `dt.day in spec.days` OR `cron_wday in spec.weekdays`.",
                old_block='''def matches_dt(spec: CronSpec, dt: datetime) -> bool:
    """Return True if `dt` (truncated to minute) matches `spec`."""
    cron_wday = (dt.weekday() + 1) % 7
    return (
        dt.minute in spec.minutes
        and dt.hour in spec.hours
        and dt.day in spec.days
        and dt.month in spec.months
        and cron_wday in spec.weekdays
    )''',
                new_block='''def matches_dt(spec: CronSpec, dt: datetime, standard_or: bool = False) -> bool:
    """Return True if `dt` (truncated to minute) matches `spec`."""
    cron_wday = (dt.weekday() + 1) % 7
    if dt.minute not in spec.minutes or dt.hour not in spec.hours or dt.month not in spec.months:
        return False
    if standard_or and len(spec.days) < 31 and len(spec.weekdays) < 7:
        return dt.day in spec.days or cron_wday in spec.weekdays
    return dt.day in spec.days and cron_wday in spec.weekdays''',
                touched_symbols=("matches_dt",),
                test_body="""
sp = m.parse_cron("0 12 15 * 1")
# 2026-01-15 is a Thursday (cron_wday=4), day=15
assert not m.matches_dt(sp, datetime(2026, 1, 15, 12, 0), standard_or=False)
assert m.matches_dt(sp, datetime(2026, 1, 15, 12, 0), standard_or=True)
""",
                base_behavior_test="""
sp = m.parse_cron("0 12 15 * 1")
assert not m.matches_dt(sp, datetime(2026, 1, 15, 12, 0))
""",
            ),
            EditDelta(
                delta_id="next_fire_inclusive_flag",
                instruction="Add an optional `inclusive: bool = False` flag to `next_fire`. When `inclusive=True` and `after` has zero seconds/microseconds, check `after` itself before advancing by 1 minute.",
                old_block='''def next_fire(spec: CronSpec, after: datetime, max_minutes: int = 525600) -> datetime | None:
    """Find the earliest minute strictly after `after` matching `spec`."""
    cur = after.replace(second=0, microsecond=0) + timedelta(minutes=1)''',
                new_block='''def next_fire(
    spec: CronSpec,
    after: datetime,
    max_minutes: int = 525600,
    inclusive: bool = False,
) -> datetime | None:
    """Find the earliest minute strictly after `after` matching `spec`."""
    cur = after.replace(second=0, microsecond=0)
    if not inclusive or cur < after:
        cur += timedelta(minutes=1)''',
                touched_symbols=("next_fire",),
                test_body="""
sp = m.parse_cron("30 9 * * *")
t = datetime(2026, 1, 5, 9, 30)
assert m.next_fire(sp, t, inclusive=True) == t
assert m.next_fire(sp, t.replace(second=1), inclusive=True) == datetime(2026, 1, 6, 9, 30)
""",
                base_behavior_test="""
sp = m.parse_cron("30 9 * * *")
assert m.next_fire(sp, datetime(2026, 1, 5, 9, 30)) == datetime(2026, 1, 6, 9, 30)
""",
            ),
            EditDelta(
                delta_id="list_fires_limit_param",
                instruction="Add an optional `limit: int | None = None` parameter to `list_fires_in_window` that stops collecting once `len(out) >= limit`.",
                old_block='''def list_fires_in_window(spec: CronSpec, start: datetime, end: datetime) -> list[datetime]:
    """Enumerate all matching datetimes within [start, end] inclusive."""
    out: list[datetime] = []
    cur = start.replace(second=0, microsecond=0)
    if cur < start:
        cur += timedelta(minutes=1)
    while cur <= end:
        if matches_dt(spec, cur):
            out.append(cur)
        cur += timedelta(minutes=1)
    return out''',
                new_block='''def list_fires_in_window(
    spec: CronSpec,
    start: datetime,
    end: datetime,
    limit: int | None = None,
) -> list[datetime]:
    """Enumerate all matching datetimes within [start, end] inclusive."""
    if limit is not None and limit <= 0:
        return []
    out: list[datetime] = []
    cur = start.replace(second=0, microsecond=0)
    if cur < start:
        cur += timedelta(minutes=1)
    while cur <= end:
        if matches_dt(spec, cur):
            out.append(cur)
            if limit is not None and len(out) >= limit:
                break
        cur += timedelta(minutes=1)
    return out''',
                touched_symbols=("list_fires_in_window",),
                test_body="""
sp = m.parse_cron("*/10 * * * *")
res = m.list_fires_in_window(sp, datetime(2026, 1, 1, 0, 0), datetime(2026, 1, 1, 1, 0), limit=3)
assert len(res) == 3 and res[-1] == datetime(2026, 1, 1, 0, 20)
""",
                base_behavior_test="""
sp = m.parse_cron("*/30 * * * *")
res = m.list_fires_in_window(sp, datetime(2026, 1, 1, 0, 0), datetime(2026, 1, 1, 1, 0))
assert len(res) == 3
""",
            ),
        ),
    ),
    # =========================================================================
    # 16. [VAL] py_val_url_router — HTTP path router & query parser (HELD-OUT VAL)
    # =========================================================================
    CodebaseSpec(
        family="py_val_url_router",
        language="python",
        split="val",
        file_path="url_router.py",
        all_symbols=(
            "Route",
            "normalize_path",
            "parse_query",
            "match_route",
            "resolve_request",
            "reverse_url",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Route:
    method: str
    pattern: str
    handler: str


def normalize_path(path: str) -> str:
    """Normalize a URL path to start with `/` and strip trailing slashes (except root)."""
    p = path.strip()
    if not p.startswith("/"):
        p = "/" + p
    while "//" in p:
        p = p.replace("//", "/")
    if len(p) > 1 and p.endswith("/"):
        p = p[:-1]
    return p


def parse_query(query: str) -> dict[str, list[str]]:
    """Parse `a=1&b=2&a=3` query string into key -> list of values."""
    q = query.lstrip("?")
    if not q:
        return {}
    out: dict[str, list[str]] = {}
    for pair in q.split("&"):
        if not pair:
            continue
        if "=" in pair:
            k, v = pair.split("=", 1)
        else:
            k, v = pair, ""
        out.setdefault(k, []).append(v)
    return out


def match_route(pattern: str, path: str) -> dict[str, str] | None:
    """Match a normalized path against a pattern with `:param` segments."""
    pat_parts = [s for s in normalize_path(pattern).split("/") if s]
    path_parts = [s for s in normalize_path(path).split("/") if s]
    if len(pat_parts) != len(path_parts):
        return None
    params: dict[str, str] = {}
    for pp, seg in zip(pat_parts, path_parts):
        if pp.startswith(":"):
            params[pp[1:]] = seg
        elif pp != seg:
            return None
    return params


def resolve_request(
    routes: list[Route],
    method: str,
    full_path: str,
) -> tuple[str, dict[str, str]] | None:
    """Find the first matching route for `method` and `full_path` (stripping query)."""
    path_only = full_path.split("?", 1)[0]
    m_up = method.upper()
    for r in routes:
        if r.method.upper() != m_up:
            continue
        params = match_route(r.pattern, path_only)
        if params is not None:
            return (r.handler, params)
    return None


def reverse_url(pattern: str, params: dict[str, str]) -> str:
    """Substitute `:param` placeholders in `pattern` using `params`."""
    parts = [s for s in normalize_path(pattern).split("/") if s]
    built: list[str] = []
    for p in parts:
        if p.startswith(":"):
            name = p[1:]
            if name not in params:
                raise KeyError(f"missing param: {name}")
            built.append(params[name])
        else:
            built.append(p)
    return "/" + "/".join(built)
''',
        test_header="import url_router as m\n",
        base_tests="""
assert m.normalize_path("//users//42/") == "/users/42"
assert m.match_route("/users/:id/posts/:pid", "/users/7/posts/9") == {"id": "7", "pid": "9"}
assert m.reverse_url("/users/:id", {"id": "99"}) == "/users/99"
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="normalize_strip_fragment",
                instruction="Update `normalize_path` to strip any URL fragment (`#...`) before normalizing slashes.",
                old_block='''def normalize_path(path: str) -> str:
    """Normalize a URL path to start with `/` and strip trailing slashes (except root)."""
    p = path.strip()
    if not p.startswith("/"):''',
                new_block='''def normalize_path(path: str) -> str:
    """Normalize a URL path to start with `/` and strip trailing slashes (except root)."""
    p = path.strip().split("#", 1)[0]
    if not p.startswith("/"):''',
                touched_symbols=("normalize_path",),
                test_body="""
assert m.normalize_path("/docs/api/#section-2") == "/docs/api"
""",
                base_behavior_test="""
assert m.normalize_path("/docs/api/") == "/docs/api"
""",
            ),
            EditDelta(
                delta_id="parse_query_percent_decode",
                instruction="Update `parse_query` to decode `+` as space and `%XX` hex escapes in both keys and values using `urllib.parse.unquote_plus` (or manual decoding).",
                old_block='''        if "=" in pair:
            k, v = pair.split("=", 1)
        else:
            k, v = pair, ""
        out.setdefault(k, []).append(v)''',
                new_block='''        if "=" in pair:
            k, v = pair.split("=", 1)
        else:
            k, v = pair, ""
        from urllib.parse import unquote_plus
        out.setdefault(unquote_plus(k), []).append(unquote_plus(v))''',
                touched_symbols=("parse_query",),
                test_body="""
assert m.parse_query("q=hello+world&tag=a%2Fb") == {"q": ["hello world"], "tag": ["a/b"]}
""",
                base_behavior_test="""
assert m.parse_query("q=hello+world") == {"q": ["hello+world"]}
""",
            ),
            EditDelta(
                delta_id="match_route_wildcard_tail",
                instruction="Extend `match_route` to support a trailing `*name` wildcard segment (e.g., `/files/*rest`) that captures all remaining path segments joined by `'/'` (requiring at least one segment).",
                old_block='''    pat_parts = [s for s in normalize_path(pattern).split("/") if s]
    path_parts = [s for s in normalize_path(path).split("/") if s]
    if len(pat_parts) != len(path_parts):
        return None
    params: dict[str, str] = {}
    for pp, seg in zip(pat_parts, path_parts):
        if pp.startswith(":"):
            params[pp[1:]] = seg
        elif pp != seg:
            return None
    return params''',
                new_block='''    pat_parts = [s for s in normalize_path(pattern).split("/") if s]
    path_parts = [s for s in normalize_path(path).split("/") if s]
    params: dict[str, str] = {}
    if pat_parts and pat_parts[-1].startswith("*"):
        prefix = pat_parts[:-1]
        if len(path_parts) <= len(prefix):
            return None
        for pp, seg in zip(prefix, path_parts):
            if pp.startswith(":"):
                params[pp[1:]] = seg
            elif pp != seg:
                return None
        params[pat_parts[-1][1:]] = "/".join(path_parts[len(prefix) :])
        return params
    if len(pat_parts) != len(path_parts):
        return None
    for pp, seg in zip(pat_parts, path_parts):
        if pp.startswith(":"):
            params[pp[1:]] = seg
        elif pp != seg:
            return None
    return params''',
                touched_symbols=("match_route",),
                test_body="""
assert m.match_route("/files/*rest", "/files/a/b/c.txt") == {"rest": "a/b/c.txt"}
assert m.match_route("/files/*rest", "/files") is None
""",
                base_behavior_test="""
assert m.match_route("/files/*rest", "/files/a/b/c.txt") is None
""",
            ),
            EditDelta(
                delta_id="resolve_prefer_static_over_param",
                instruction="Update `resolve_request` so when multiple routes match, static/literal routes take priority over parameterized routes (select the match with the highest count of non-parameter literal segments, preserving registration order on ties).",
                old_block='''    for r in routes:
        if r.method.upper() != m_up:
            continue
        params = match_route(r.pattern, path_only)
        if params is not None:
            return (r.handler, params)
    return None''',
                new_block='''    best: tuple[int, str, dict[str, str]] | None = None
    for r in routes:
        if r.method.upper() != m_up:
            continue
        params = match_route(r.pattern, path_only)
        if params is not None:
            segs = [s for s in normalize_path(r.pattern).split("/") if s]
            score = sum(1 for s in segs if not s.startswith((":", "*")))
            if best is None or score > best[0]:
                best = (score, r.handler, params)
    return (best[1], best[2]) if best is not None else None''',
                touched_symbols=("resolve_request",),
                test_body="""
rs = [m.Route("GET", "/users/:id", "user_by_id"), m.Route("GET", "/users/me", "current_user")]
assert m.resolve_request(rs, "GET", "/users/me") == ("current_user", {})
""",
                base_behavior_test="""
rs = [m.Route("GET", "/users/:id", "user_by_id"), m.Route("GET", "/users/me", "current_user")]
assert m.resolve_request(rs, "GET", "/users/me") == ("user_by_id", {"id": "me"})
""",
            ),
            EditDelta(
                delta_id="reverse_url_query_params",
                instruction="Add an optional `query: dict[str, str] | None = None` parameter to `reverse_url` that appends `?k1=v1&k2=v2` sorted by key when non-empty.",
                old_block='''def reverse_url(pattern: str, params: dict[str, str]) -> str:
    """Substitute `:param` placeholders in `pattern` using `params`."""
    parts = [s for s in normalize_path(pattern).split("/") if s]
    built: list[str] = []
    for p in parts:
        if p.startswith(":"):
            name = p[1:]
            if name not in params:
                raise KeyError(f"missing param: {name}")
            built.append(params[name])
        else:
            built.append(p)
    return "/" + "/".join(built)''',
                new_block='''def reverse_url(
    pattern: str,
    params: dict[str, str],
    query: dict[str, str] | None = None,
) -> str:
    """Substitute `:param` placeholders in `pattern` using `params`."""
    parts = [s for s in normalize_path(pattern).split("/") if s]
    built: list[str] = []
    for p in parts:
        if p.startswith(":"):
            name = p[1:]
            if name not in params:
                raise KeyError(f"missing param: {name}")
            built.append(params[name])
        else:
            built.append(p)
    url = "/" + "/".join(built)
    if query:
        qs = "&".join(f"{k}={query[k]}" for k in sorted(query))
        url = f"{url}?{qs}"
    return url''',
                touched_symbols=("reverse_url",),
                test_body="""
assert m.reverse_url("/items/:id", {"id": "5"}, query={"b": "2", "a": "1"}) == "/items/5?a=1&b=2"
""",
                base_behavior_test="""
assert m.reverse_url("/items/:id", {"id": "5"}) == "/items/5"
""",
            ),
        ),
    ),
    # =========================================================================
    # 17. [VAL] py_val_ledger_recon — Double-entry accounting ledger reconciler
    # =========================================================================
    CodebaseSpec(
        family="py_val_ledger_recon",
        language="python",
        split="val",
        file_path="ledger_recon.py",
        all_symbols=(
            "Posting",
            "JournalEntry",
            "is_balanced",
            "trial_balance",
            "reconcile_batches",
            "aging_buckets",
            "account_activity",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Posting:
    account: str
    debit_cents: int = 0
    credit_cents: int = 0


@dataclass(frozen=True)
class JournalEntry:
    entry_id: str
    day: int
    postings: tuple[Posting, ...]


def is_balanced(entry: JournalEntry) -> bool:
    """Return True if an entry has >= 2 postings and total debits == total credits."""
    if len(entry.postings) < 2:
        return False
    debits = sum(p.debit_cents for p in entry.postings)
    credits = sum(p.credit_cents for p in entry.postings)
    return debits == credits


def trial_balance(entries: list[JournalEntry]) -> dict[str, int]:
    """Compute net balance (debits - credits) per account across balanced entries."""
    balances: dict[str, int] = {}
    for entry in entries:
        if not is_balanced(entry):
            raise ValueError(f"unbalanced entry: {entry.entry_id}")
        for p in entry.postings:
            balances[p.account] = balances.get(p.account, 0) + p.debit_cents - p.credit_cents
    return balances


def reconcile_batches(
    ledger_amounts: list[int],
    bank_amounts: list[int],
) -> tuple[list[int], list[int]]:
    """Return (unmatched_ledger, unmatched_bank) after exact 1-to-1 amount matching."""
    remaining_bank = list(bank_amounts)
    unmatched_ledger: list[int] = []
    for amt in ledger_amounts:
        if amt in remaining_bank:
            remaining_bank.remove(amt)
        else:
            unmatched_ledger.append(amt)
    return unmatched_ledger, remaining_bank


def aging_buckets(
    open_items: list[tuple[int, int]],
    as_of_day: int,
) -> dict[str, int]:
    """Bucket (issue_day, amount_cents) items into 0-30, 31-60, 61-90, and 90+ days."""
    buckets = {"0-30": 0, "31-60": 0, "61-90": 0, "90+": 0}
    for issue_day, amount in open_items:
        age = as_of_day - issue_day
        if age <= 30:
            buckets["0-30"] += amount
        elif age <= 60:
            buckets["31-60"] += amount
        elif age <= 90:
            buckets["61-90"] += amount
        else:
            buckets["90+"] += amount
    return buckets


def account_activity(entries: list[JournalEntry]) -> dict[str, int]:
    """Count total posting lines recorded per account across all journal entries."""
    counts: dict[str, int] = {}
    for entry in entries:
        for p in entry.postings:
            counts[p.account] = counts.get(p.account, 0) + 1
    return counts
''',
        test_header="import ledger_recon as m\n",
        base_tests="""
e = m.JournalEntry("J1", 1, (m.Posting("cash", debit_cents=500), m.Posting("rev", credit_cents=500)))
assert m.is_balanced(e)
assert m.trial_balance([e]) == {"cash": 500, "rev": -500}
assert m.reconcile_batches([100, 200], [200, 300]) == ([100], [300])
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="reject_negative_or_zero_postings",
                instruction="Tighten `is_balanced` so any posting with negative `debit_cents`/`credit_cents`, or with both debit and credit non-zero, or total debits == 0 returns `False`.",
                old_block='''    if len(entry.postings) < 2:
        return False
    debits = sum(p.debit_cents for p in entry.postings)
    credits = sum(p.credit_cents for p in entry.postings)
    return debits == credits''',
                new_block='''    if len(entry.postings) < 2:
        return False
    for p in entry.postings:
        if p.debit_cents < 0 or p.credit_cents < 0:
            return False
        if p.debit_cents > 0 and p.credit_cents > 0:
            return False
    debits = sum(p.debit_cents for p in entry.postings)
    credits = sum(p.credit_cents for p in entry.postings)
    return debits > 0 and debits == credits''',
                touched_symbols=("is_balanced",),
                test_body="""
bad1 = m.JournalEntry("B1", 1, (m.Posting("a", 0, 0), m.Posting("b", 0, 0)))
bad2 = m.JournalEntry("B2", 1, (m.Posting("a", 10, 10), m.Posting("b", 0, 0)))
assert not m.is_balanced(bad1) and not m.is_balanced(bad2)
""",
                base_behavior_test="""
bad1 = m.JournalEntry("B1", 1, (m.Posting("a", 0, 0), m.Posting("b", 0, 0)))
assert m.is_balanced(bad1)
""",
            ),
            EditDelta(
                delta_id="trial_balance_as_of_day",
                instruction="Add an optional `as_of_day: int | None = None` filter to `trial_balance` that skips entries with `entry.day > as_of_day`.",
                old_block='''def trial_balance(entries: list[JournalEntry]) -> dict[str, int]:
    """Compute net balance (debits - credits) per account across balanced entries."""
    balances: dict[str, int] = {}
    for entry in entries:
        if not is_balanced(entry):
            raise ValueError(f"unbalanced entry: {entry.entry_id}")''',
                new_block='''def trial_balance(
    entries: list[JournalEntry],
    as_of_day: int | None = None,
) -> dict[str, int]:
    """Compute net balance (debits - credits) per account across balanced entries."""
    balances: dict[str, int] = {}
    for entry in entries:
        if as_of_day is not None and entry.day > as_of_day:
            continue
        if not is_balanced(entry):
            raise ValueError(f"unbalanced entry: {entry.entry_id}")''',
                touched_symbols=("trial_balance",),
                test_body="""
e1 = m.JournalEntry("J1", 5, (m.Posting("cash", 100, 0), m.Posting("rev", 0, 100)))
e2 = m.JournalEntry("J2", 15, (m.Posting("cash", 200, 0), m.Posting("rev", 0, 200)))
assert m.trial_balance([e1, e2], as_of_day=10) == {"cash": 100, "rev": -100}
""",
                base_behavior_test="""
e1 = m.JournalEntry("J1", 5, (m.Posting("cash", 100, 0), m.Posting("rev", 0, 100)))
assert m.trial_balance([e1]) == {"cash": 100, "rev": -100}
""",
            ),
            EditDelta(
                delta_id="activity_unique_entries_flag",
                instruction="Add an optional `unique_entries: bool = False` flag to `account_activity`. When `True`, count each account at most once per `JournalEntry` even if it appears in multiple postings of the same entry.",
                old_block='''def account_activity(entries: list[JournalEntry]) -> dict[str, int]:
    """Count total posting lines recorded per account across all journal entries."""
    counts: dict[str, int] = {}
    for entry in entries:
        for p in entry.postings:
            counts[p.account] = counts.get(p.account, 0) + 1
    return counts''',
                new_block='''def account_activity(
    entries: list[JournalEntry],
    unique_entries: bool = False,
) -> dict[str, int]:
    """Count total posting lines recorded per account across all journal entries."""
    counts: dict[str, int] = {}
    for entry in entries:
        accounts = {p.account for p in entry.postings} if unique_entries else [p.account for p in entry.postings]
        for acct in accounts:
            counts[acct] = counts.get(acct, 0) + 1
    return counts''',
                touched_symbols=("account_activity",),
                test_body="""
e = m.JournalEntry("J1", 1, (m.Posting("cash", 50, 0), m.Posting("cash", 50, 0), m.Posting("rev", 0, 100)))
assert m.account_activity([e], unique_entries=True) == {"cash": 1, "rev": 1}
assert m.account_activity([e], unique_entries=False) == {"cash": 2, "rev": 1}
""",
                base_behavior_test="""
e = m.JournalEntry("J1", 1, (m.Posting("cash", 50, 0), m.Posting("cash", 50, 0), m.Posting("rev", 0, 100)))
assert m.account_activity([e]) == {"cash": 2, "rev": 1}
""",
            ),
            EditDelta(
                delta_id="reconcile_tolerance",
                instruction="Add an optional `tolerance_cents: int = 0` parameter to `reconcile_batches` that matches each ledger amount against the first remaining bank amount within `abs(b - amt) <= tolerance_cents`.",
                old_block='''def reconcile_batches(
    ledger_amounts: list[int],
    bank_amounts: list[int],
) -> tuple[list[int], list[int]]:
    """Return (unmatched_ledger, unmatched_bank) after exact 1-to-1 amount matching."""
    remaining_bank = list(bank_amounts)
    unmatched_ledger: list[int] = []
    for amt in ledger_amounts:
        if amt in remaining_bank:
            remaining_bank.remove(amt)
        else:
            unmatched_ledger.append(amt)
    return unmatched_ledger, remaining_bank''',
                new_block='''def reconcile_batches(
    ledger_amounts: list[int],
    bank_amounts: list[int],
    tolerance_cents: int = 0,
) -> tuple[list[int], list[int]]:
    """Return (unmatched_ledger, unmatched_bank) after exact 1-to-1 amount matching."""
    remaining_bank = list(bank_amounts)
    unmatched_ledger: list[int] = []
    for amt in ledger_amounts:
        match_idx = next(
            (i for i, b in enumerate(remaining_bank) if abs(b - amt) <= tolerance_cents),
            None,
        )
        if match_idx is not None:
            remaining_bank.pop(match_idx)
        else:
            unmatched_ledger.append(amt)
    return unmatched_ledger, remaining_bank''',
                touched_symbols=("reconcile_batches",),
                test_body="""
assert m.reconcile_batches([100, 250], [102, 500], tolerance_cents=2) == ([250], [500])
""",
                base_behavior_test="""
assert m.reconcile_batches([100, 250], [102, 500]) == ([100, 250], [102, 500])
""",
            ),
            EditDelta(
                delta_id="aging_skip_future_items",
                instruction="Fix `aging_buckets` to ignore future-dated items (`issue_day > as_of_day`) instead of placing them into the `'0-30'` bucket.",
                old_block='''    for issue_day, amount in open_items:
        age = as_of_day - issue_day
        if age <= 30:''',
                new_block='''    for issue_day, amount in open_items:
        age = as_of_day - issue_day
        if age < 0:
            continue
        if age <= 30:''',
                touched_symbols=("aging_buckets",),
                test_body="""
b = m.aging_buckets([(100, 50), (120, 75), (40, 20)], as_of_day=110)
assert b == {"0-30": 50, "31-60": 0, "61-90": 20, "90+": 0}
""",
                base_behavior_test="""
b = m.aging_buckets([(100, 50), (120, 75)], as_of_day=110)
assert b["0-30"] == 125
""",
            ),
        ),
    ),
    # =========================================================================
    # 18. [VAL] py_val_diff_patcher — Line-diff & hunk stats utility (HELD-OUT VAL)
    # =========================================================================
    CodebaseSpec(
        family="py_val_diff_patcher",
        language="python",
        split="val",
        file_path="line_patcher.py",
        all_symbols=(
            "Hunk",
            "normalize_lines",
            "find_block",
            "apply_hunks",
            "compute_diff_stats",
            "render_side_summary",
        ),
        base_code='''from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Hunk:
    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]


def normalize_lines(text: str) -> list[str]:
    """Split text into lines with CRLF normalized to LF."""
    return text.replace("\\r\\n", "\\n").splitlines()


def find_block(lines: list[str], target: tuple[str, ...]) -> list[int]:
    """Return all start indices where `target` occurs verbatim inside `lines`."""
    if not target:
        return []
    t_list = list(target)
    t_len = len(t_list)
    return [i for i in range(len(lines) - t_len + 1) if lines[i : i + t_len] == t_list]


def apply_hunks(text: str, hunks: list[Hunk]) -> str:
    """Apply a sequence of unique-match Hunks to `text` and return updated text."""
    lines = normalize_lines(text)
    for idx, h in enumerate(hunks):
        hits = find_block(lines, h.old_lines)
        if len(hits) != 1:
            raise ValueError(f"hunk {idx} matched {len(hits)} locations")
        pos = hits[0]
        lines[pos : pos + len(h.old_lines)] = list(h.new_lines)
    return "\\n".join(lines) + ("\\n" if text.endswith("\\n") else "")


def compute_diff_stats(before: str, after: str) -> dict[str, int]:
    """Compute added, removed, and unchanged line counts via multiset difference."""
    old_lines = normalize_lines(before)
    new_lines = normalize_lines(after)
    old_counts: dict[str, int] = {}
    for ln in old_lines:
        old_counts[ln] = old_counts.get(ln, 0) + 1
    unchanged = 0
    for ln in new_lines:
        if old_counts.get(ln, 0) > 0:
            unchanged += 1
            old_counts[ln] -= 1
    return {
        "added": len(new_lines) - unchanged,
        "removed": len(old_lines) - unchanged,
        "unchanged": unchanged,
    }


def render_side_summary(file_name: str, stats: dict[str, int]) -> str:
    """Render a compact one-line diff summary like `app.py | +3 -1`."""
    return f"{file_name} | +{stats['added']} -{stats['removed']}"
''',
        test_header="import line_patcher as m\n",
        base_tests="""
src = "a\\nb\\nc\\n"
out = m.apply_hunks(src, [m.Hunk(("b",), ("B1", "B2"))])
assert out == "a\\nB1\\nB2\\nc\\n"
st = m.compute_diff_stats(src, out)
assert st["added"] == 2 and st["removed"] == 1 and st["unchanged"] == 2
""",
        test_footer="print('OK')\n",
        deltas=(
            EditDelta(
                delta_id="normalize_strip_trailing_spaces",
                instruction="Add an optional `trim_trailing: bool = False` parameter to `normalize_lines` that strips trailing spaces/tabs from each line when enabled.",
                old_block='''def normalize_lines(text: str) -> list[str]:
    """Split text into lines with CRLF normalized to LF."""
    return text.replace("\\r\\n", "\\n").splitlines()''',
                new_block='''def normalize_lines(text: str, trim_trailing: bool = False) -> list[str]:
    """Split text into lines with CRLF normalized to LF."""
    lines = text.replace("\\r\\n", "\\n").splitlines()
    return [ln.rstrip(" \\t") for ln in lines] if trim_trailing else lines''',
                touched_symbols=("normalize_lines",),
                test_body="""
assert m.normalize_lines("a  \\r\\nb\\t\\n", trim_trailing=True) == ["a", "b"]
""",
                base_behavior_test="""
assert m.normalize_lines("a  \\r\\nb\\n") == ["a  ", "b"]
""",
            ),
            EditDelta(
                delta_id="find_block_ignore_ws",
                instruction="Add an optional `ignore_whitespace: bool = False` flag to `find_block` that compares lines after stripping leading and trailing whitespace.",
                old_block='''def find_block(lines: list[str], target: tuple[str, ...]) -> list[int]:
    """Return all start indices where `target` occurs verbatim inside `lines`."""
    if not target:
        return []
    t_list = list(target)
    t_len = len(t_list)
    return [i for i in range(len(lines) - t_len + 1) if lines[i : i + t_len] == t_list]''',
                new_block='''def find_block(
    lines: list[str],
    target: tuple[str, ...],
    ignore_whitespace: bool = False,
) -> list[int]:
    """Return all start indices where `target` occurs verbatim inside `lines`."""
    if not target:
        return []
    if ignore_whitespace:
        norm_lines = [ln.strip() for ln in lines]
        t_list = [ln.strip() for ln in target]
    else:
        norm_lines = lines
        t_list = list(target)
    t_len = len(t_list)
    return [i for i in range(len(norm_lines) - t_len + 1) if norm_lines[i : i + t_len] == t_list]''',
                touched_symbols=("find_block",),
                test_body="""
assert m.find_block(["  x = 1", "  y = 2"], ("x = 1", "y = 2"), ignore_whitespace=True) == [0]
""",
                base_behavior_test="""
assert m.find_block(["  x = 1", "  y = 2"], ("x = 1", "y = 2")) == []
""",
            ),
            EditDelta(
                delta_id="apply_hunks_atomic_dry_run",
                instruction="Add an optional `require_changes: bool = False` flag to `apply_hunks` that raises `ValueError('hunk produces no change')` if any hunk has `h.old_lines == h.new_lines`.",
                old_block='''def apply_hunks(text: str, hunks: list[Hunk]) -> str:
    """Apply a sequence of unique-match Hunks to `text` and return updated text."""
    lines = normalize_lines(text)
    for idx, h in enumerate(hunks):
        hits = find_block(lines, h.old_lines)''',
                new_block='''def apply_hunks(text: str, hunks: list[Hunk], require_changes: bool = False) -> str:
    """Apply a sequence of unique-match Hunks to `text` and return updated text."""
    lines = normalize_lines(text)
    for idx, h in enumerate(hunks):
        if require_changes and h.old_lines == h.new_lines:
            raise ValueError("hunk produces no change")
        hits = find_block(lines, h.old_lines)''',
                touched_symbols=("apply_hunks",),
                test_body="""
try:
    m.apply_hunks("a\\nb\\n", [m.Hunk(("a",), ("a",))], require_changes=True)
    assert False
except ValueError:
    pass
""",
                base_behavior_test="""
assert m.apply_hunks("a\\nb\\n", [m.Hunk(("a",), ("a",))]) == "a\\nb\\n"
""",
            ),
            EditDelta(
                delta_id="diff_stats_net_delta",
                instruction="Add a `'net'` integer key (`added - removed`) to the dictionary returned by `compute_diff_stats`.",
                old_block='''    return {
        "added": len(new_lines) - unchanged,
        "removed": len(old_lines) - unchanged,
        "unchanged": unchanged,
    }''',
                new_block='''    added = len(new_lines) - unchanged
    removed = len(old_lines) - unchanged
    return {
        "added": added,
        "removed": removed,
        "unchanged": unchanged,
        "net": added - removed,
    }''',
                touched_symbols=("compute_diff_stats",),
                test_body="""
st = m.compute_diff_stats("a\\nb\\n", "a\\nb\\nc\\nd\\n")
assert st["net"] == 2
""",
                base_behavior_test="""
st = m.compute_diff_stats("a\\nb\\n", "a\\nb\\nc\\n")
assert "net" not in st
""",
            ),
            EditDelta(
                delta_id="render_summary_bar",
                instruction="Add an optional `max_bar: int = 0` parameter to `render_side_summary`. When `max_bar > 0`, append a space followed by `+` repeated `min(max_bar, stats['added'])` times and `-` repeated `min(max_bar, stats['removed'])` times.",
                old_block='''def render_side_summary(file_name: str, stats: dict[str, int]) -> str:
    """Render a compact one-line diff summary like `app.py | +3 -1`."""
    return f"{file_name} | +{stats['added']} -{stats['removed']}"''',
                new_block='''def render_side_summary(file_name: str, stats: dict[str, int], max_bar: int = 0) -> str:
    """Render a compact one-line diff summary like `app.py | +3 -1`."""
    base = f"{file_name} | +{stats['added']} -{stats['removed']}"
    if max_bar > 0:
        bar = "+" * min(max_bar, stats["added"]) + "-" * min(max_bar, stats["removed"])
        return f"{base} {bar}".rstrip()
    return base''',
                touched_symbols=("render_side_summary",),
                test_body="""
assert m.render_side_summary("a.py", {"added": 3, "removed": 2}, max_bar=2) == "a.py | +3 -2 ++--"
""",
                base_behavior_test="""
assert m.render_side_summary("a.py", {"added": 3, "removed": 2}) == "a.py | +3 -2"
""",
            ),
        ),
    ),
)
