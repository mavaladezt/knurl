"""Schema DDL and dual-database (DB1 primary + DB2 adversarial) generators for all 8 topologies."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from .domains import DomainSpec


@dataclass(frozen=True)
class TopologyDatabases:
    schema_sql: str
    schema_with_hints: str
    db1_seed_sql: str
    db2_seed_sql: str


def _rng(domain_name: str, salt: str) -> random.Random:
    digest = hashlib.sha256(f"{domain_name}:{salt}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _sql_str(val: str | None) -> str:
    if val is None:
        return "NULL"
    return "'" + val.replace("'", "''") + "'"


def _sql_num(val: int | float | None) -> str:
    if val is None:
        return "NULL"
    return str(val)


def _jstr(obj: dict) -> str:
    return _sql_str(json.dumps(obj, separators=(",", ":")))


def _insert_rows(table: str, cols: list[str], rows: list[tuple]) -> str:
    if not rows:
        return ""
    col_list = ", ".join(cols)
    vals = []
    for r in rows:
        rendered = []
        for x in r:
            if x is None:
                rendered.append("NULL")
            elif isinstance(x, str):
                rendered.append(_sql_str(x))
            else:
                rendered.append(str(x))
        vals.append("(" + ", ".join(rendered) + ")")
    return f"INSERT INTO {table} ({col_list}) VALUES\n  " + ",\n  ".join(vals) + ";"


def _add_hints(schema_sql: str, hints: dict[str, str]) -> str:
    out = []
    for line in schema_sql.splitlines():
        added = line
        for key, hint in hints.items():
            if f"  {key} " in line and "--" not in line:
                added = f"{line} -- e.g. {hint}"
                break
        out.append(added)
    return "\n".join(out)


# =============================================================================
# 1. TOPOLOGY: star_ops
# =============================================================================
def _build_star_ops(d: DomainSpec, include_staging: bool, include_audit: bool) -> TopologyDatabases:
    t = d.tables
    v = d.vocab
    metric_col = str(v["metric_label"])
    score_col = str(v["score_label"])
    cost_col = str(v["cost_label"])
    jkey = str(v["json_key"])

    ddl_parts = [
        f"""CREATE TABLE {t['site']} (
  site_id INTEGER PRIMARY KEY,
  site_name TEXT NOT NULL UNIQUE,
  region TEXT NOT NULL,
  opened_year INTEGER NOT NULL,
  is_active INTEGER NOT NULL DEFAULT 1
);""",
        f"""CREATE TABLE {t['unit']} (
  unit_id INTEGER PRIMARY KEY,
  site_id INTEGER NOT NULL REFERENCES {t['site']}(site_id),
  unit_code TEXT NOT NULL UNIQUE,
  model_name TEXT NOT NULL,
  capacity_rating REAL NOT NULL,
  parent_unit_id INTEGER REFERENCES {t['unit']}(unit_id)
);""",
        f"""CREATE TABLE {t['staff']} (
  staff_id INTEGER PRIMARY KEY,
  full_name TEXT NOT NULL,
  role_title TEXT NOT NULL,
  home_site_id INTEGER NOT NULL REFERENCES {t['site']}(site_id),
  hired_date TEXT NOT NULL
);""",
        f"""CREATE TABLE {t['event']} (
  event_id INTEGER PRIMARY KEY,
  unit_id INTEGER NOT NULL REFERENCES {t['unit']}(unit_id),
  staff_id INTEGER NOT NULL REFERENCES {t['staff']}(staff_id),
  batch_code TEXT NOT NULL UNIQUE,
  category TEXT NOT NULL,
  event_date TEXT NOT NULL,
  {metric_col} REAL,
  {score_col} REAL,
  {cost_col} REAL NOT NULL,
  status TEXT NOT NULL,
  meta_json TEXT
);""",
        f"""CREATE TABLE {t['log']} (
  log_id INTEGER PRIMARY KEY,
  event_id INTEGER NOT NULL REFERENCES {t['event']}(event_id),
  log_type TEXT NOT NULL,
  severity INTEGER NOT NULL,
  reading_val REAL,
  resolved_date TEXT
);""",
    ]
    if include_staging:
        ddl_parts.append(
            f"""CREATE TABLE {t['staging']} (
  batch_code TEXT PRIMARY KEY,
  unit_id INTEGER NOT NULL,
  staff_id INTEGER NOT NULL,
  category TEXT NOT NULL,
  event_date TEXT NOT NULL,
  {metric_col} REAL,
  {score_col} REAL,
  {cost_col} REAL NOT NULL,
  status TEXT NOT NULL,
  meta_json TEXT
);"""
        )
    if include_audit:
        ddl_parts.append(
            f"""CREATE TABLE {t['audit']} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL,
  old_status TEXT,
  new_status TEXT NOT NULL,
  cost_delta REAL NOT NULL
);"""
        )

    schema_sql = "\n\n".join(ddl_parts)
    hints = {
        "site_name": repr(v["site_names"][0]),
        "region": repr(v["regions"][0]),
        "model_name": repr(v["unit_models"][0]),
        "role_title": repr(v["staff_roles"][0]),
        "category": repr(v["categories"][0]),
        "event_date": "'2024-06-15'",
        "status": "'completed' | 'active' | 'hold' | 'cancelled'",
        "meta_json": repr(json.dumps({jkey: v["json_vals"][0], "priority": 2})),
        "log_type": repr(v["log_types"][0]),
    }

    def gen_seed(is_adv: bool) -> str:
        rng = _rng(d.name, "db2" if is_adv else "db1")
        sites = []
        for idx, sname in enumerate(v["site_names"], 1):
            reg = v["regions"][(idx - 1) % len(v["regions"])]
            sites.append((idx, sname, reg, 2016 + idx + (1 if is_adv else 0), 1 if idx <= 4 else 0))

        # 8 units across first 4 sites (site 5 intentionally empty in DB2; site 5 has 1 unit with 0 events in DB1)
        units = []
        for u in range(1, 9):
            site_id = ((u - 1) % 4) + 1 if (is_adv or u <= 7) else 5
            parent = None if u <= 3 else (u - 3)
            units.append((
                u, site_id, f"{v['unit_prefix']}-{100 + u + (10 if is_adv else 0)}",
                v["unit_models"][(u - 1) % len(v["unit_models"])],
                round(50.0 + u * 12.5 + rng.uniform(0, 5), 1),
                parent,
            ))

        staff = []
        for sid, nm in enumerate(v["staff_names"], 1):
            staff.append((
                sid, nm, v["staff_roles"][(sid - 1) % len(v["staff_roles"])],
                ((sid - 1) % 4) + 1,
                f"202{1 + (sid % 3)}-0{(sid % 9) + 1}-10",
            ))

        dates_primary = [
            "2024-01-12", "2024-02-18", "2024-03-05", "2024-04-22",
            "2024-05-14", "2024-06-09", "2024-07-19", "2024-08-27",
            "2024-09-11", "2024-10-03", "2024-11-16", "2024-12-08",
            "2025-01-14", "2025-02-05",
        ]
        dates_adv = [
            "2024-01-01", "2024-02-29", "2024-03-31", "2024-04-01",
            "2024-06-30", "2024-07-01", "2024-09-30", "2024-10-01",
            "2024-12-31", "2025-01-01", "2025-01-31", "2025-02-28",
            "2024-05-15", "2024-08-15",
        ]
        dates = dates_adv if is_adv else dates_primary
        statuses = ["completed", "completed", "active", "hold", "cancelled"]
        events = []
        # In DB2, unit 7 and unit 8 have 0 events (empty groups!), and deliberate score ties
        max_unit = 6 if is_adv else 7
        for eid in range(1, 23):
            uid = ((eid - 1) % max_unit) + 1
            sid = ((eid - 1) % 5) + 1  # staff 6 has 0 events in both -> tests anti-join!
            cat = v["categories"][(eid - 1) % len(v["categories"])]
            dt = dates[(eid - 1) % len(dates)]
            if is_adv and eid in (3, 9, 17):
                mval = None
            elif is_adv and eid in (4, 10):
                mval = 120.0  # deliberate tie
            else:
                mval = round(80.0 + eid * 7.5 + rng.uniform(0, 18), 1)
            if is_adv and eid in (5, 14):
                sval = None
            elif is_adv and eid in (1, 2, 7, 8):
                sval = 88.5  # deliberate tie
            else:
                sval = round(65.0 + (eid % 7) * 5.0 + rng.uniform(0, 4), 1)
            cval = round(250.0 + eid * 45.0 + rng.uniform(0, 80), 2)
            st = statuses[eid % len(statuses)]
            jval = v["json_vals"][eid % len(v["json_vals"])]
            meta = None if (is_adv and eid in (6, 18)) else json.dumps(
                {jkey: jval, "priority": (eid % 3) + 1, "verified": (eid % 2 == 0)},
                separators=(",", ":"),
            )
            events.append((
                eid, uid, sid, f"B-{2024}-{eid:03d}", cat, dt, mval, sval, cval, st, meta,
            ))

        logs = []
        lid = 1
        for eid in range(1, 19):  # events 19..22 have 0 logs!
            if is_adv and eid in (4, 8, 12):
                continue
            n_logs = 2 if eid % 3 == 0 else 1
            for k in range(n_logs):
                ltype = v["log_types"][(eid + k) % len(v["log_types"])]
                sev = ((eid + k) % 3) + 1
                rval = None if (is_adv and lid % 5 == 0) else round(10.0 + lid * 2.3, 2)
                res_dt = None if (lid % 3 == 0) else f"2024-{((eid % 11) + 1):02d}-20"
                logs.append((lid, eid, ltype, sev, rval, res_dt))
                lid += 1

        stmts = [
            _insert_rows(t["site"], ["site_id", "site_name", "region", "opened_year", "is_active"], sites),
            _insert_rows(t["unit"], ["unit_id", "site_id", "unit_code", "model_name", "capacity_rating", "parent_unit_id"], units),
            _insert_rows(t["staff"], ["staff_id", "full_name", "role_title", "home_site_id", "hired_date"], staff),
            _insert_rows(
                t["event"],
                ["event_id", "unit_id", "staff_id", "batch_code", "category", "event_date", metric_col, score_col, cost_col, "status", "meta_json"],
                events,
            ),
            _insert_rows(t["log"], ["log_id", "event_id", "log_type", "severity", "reading_val", "resolved_date"], logs),
        ]
        if include_staging:
            # 2 updates to existing batch_codes + 2 brand-new batch_codes
            stg_rows = [
                ("B-2024-001", 1, 1, v["categories"][0], "2024-01-12", 150.0 if not is_adv else 175.0, 91.0, 50.0 if not is_adv else 85.0, "completed", json.dumps({jkey: v["json_vals"][0], "priority": 3})),
                ("B-2024-004", 2, 2, v["categories"][1], "2024-04-22", 130.0 if not is_adv else 140.0, 89.5, 75.0 if not is_adv else 40.0, "active", json.dumps({jkey: v["json_vals"][1], "priority": 2})),
                ("B-2025-901", 1, 3, v["categories"][2], "2025-03-01", 210.0, 94.0, 420.0 if not is_adv else 515.0, "completed", json.dumps({jkey: v["json_vals"][2], "priority": 1})),
                ("B-2025-902", 2, 4, v["categories"][3], "2025-03-05", 165.0 if not is_adv else None, 86.0, 390.0 if not is_adv else 460.0, "hold", json.dumps({jkey: v["json_vals"][3], "priority": 2})),
            ]
            stmts.append(_insert_rows(
                t["staging"],
                ["batch_code", "unit_id", "staff_id", "category", "event_date", metric_col, score_col, cost_col, "status", "meta_json"],
                stg_rows,
            ))
        return "\n".join(stmts)

    return TopologyDatabases(
        schema_sql=schema_sql,
        schema_with_hints=_add_hints(schema_sql, hints),
        db1_seed_sql=gen_seed(False),
        db2_seed_sql=gen_seed(True),
    )


# =============================================================================
# 2. TOPOLOGY: marketplace_billing
# =============================================================================
def _build_marketplace_billing(d: DomainSpec, include_staging: bool, include_audit: bool) -> TopologyDatabases:
    t = d.tables
    v = d.vocab
    jkey = str(v["json_key"])

    ddl_parts = [
        f"""CREATE TABLE {t['plan']} (
  plan_id INTEGER PRIMARY KEY,
  plan_name TEXT NOT NULL UNIQUE,
  base_rate REAL NOT NULL,
  included_units INTEGER NOT NULL,
  parent_plan_id INTEGER REFERENCES {t['plan']}(plan_id)
);""",
        f"""CREATE TABLE {t['account']} (
  account_id INTEGER PRIMARY KEY,
  account_name TEXT NOT NULL UNIQUE,
  segment TEXT NOT NULL,
  plan_id INTEGER NOT NULL REFERENCES {t['plan']}(plan_id),
  created_date TEXT NOT NULL,
  tax_exempt INTEGER NOT NULL DEFAULT 0
);""",
        f"""CREATE TABLE {t['invoice']} (
  invoice_id INTEGER PRIMARY KEY,
  account_id INTEGER NOT NULL REFERENCES {t['account']}(account_id),
  invoice_no TEXT NOT NULL UNIQUE,
  issued_date TEXT NOT NULL,
  due_date TEXT NOT NULL,
  subtotal REAL NOT NULL,
  tax_amount REAL,
  status TEXT NOT NULL,
  meta_json TEXT
);""",
        f"""CREATE TABLE {t['line_item']} (
  line_id INTEGER PRIMARY KEY,
  invoice_id INTEGER NOT NULL REFERENCES {t['invoice']}(invoice_id),
  charge_type TEXT NOT NULL,
  quantity REAL NOT NULL,
  unit_price REAL NOT NULL
);""",
        f"""CREATE TABLE {t['payment']} (
  payment_id INTEGER PRIMARY KEY,
  invoice_id INTEGER NOT NULL REFERENCES {t['invoice']}(invoice_id),
  paid_date TEXT NOT NULL,
  paid_amount REAL NOT NULL,
  method TEXT NOT NULL
);""",
        f"""CREATE TABLE {t['credit']} (
  credit_id INTEGER PRIMARY KEY,
  invoice_id INTEGER NOT NULL REFERENCES {t['invoice']}(invoice_id),
  issued_date TEXT NOT NULL,
  credit_amount REAL NOT NULL,
  reason TEXT NOT NULL
);""",
        f"""CREATE TABLE {t['dispute']} (
  dispute_id INTEGER PRIMARY KEY,
  invoice_id INTEGER NOT NULL REFERENCES {t['invoice']}(invoice_id),
  opened_date TEXT NOT NULL,
  resolved_date TEXT,
  dispute_reason TEXT NOT NULL
);""",
    ]
    if include_staging:
        ddl_parts.append(
            f"""CREATE TABLE {t['staging']} (
  invoice_no TEXT PRIMARY KEY,
  account_id INTEGER NOT NULL,
  issued_date TEXT NOT NULL,
  due_date TEXT NOT NULL,
  subtotal REAL NOT NULL,
  tax_amount REAL,
  status TEXT NOT NULL,
  meta_json TEXT
);"""
        )
    if include_audit:
        ddl_parts.append(
            f"""CREATE TABLE {t['audit']} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  invoice_id INTEGER NOT NULL,
  old_status TEXT,
  new_status TEXT NOT NULL,
  subtotal_delta REAL NOT NULL
);"""
        )

    schema_sql = "\n\n".join(ddl_parts)
    hints = {
        "plan_name": repr(v["plans"][0]),
        "segment": repr(v["segments"][0]),
        "charge_type": repr(v["charge_types"][0]),
        "method": repr(v["methods"][0]),
        "status": "'paid' | 'open' | 'overdue' | 'void'",
        "meta_json": repr(json.dumps({jkey: v["json_vals"][0], "autopay": True})),
    }

    def gen_seed(is_adv: bool) -> str:
        rng = _rng(d.name, "db2" if is_adv else "db1")
        plans = []
        for idx, pn in enumerate(v["plans"], 1):
            parent = None if idx == 1 else idx - 1
            plans.append((idx, pn, round(150.0 * idx + (25.0 if is_adv else 0.0), 2), 100 * idx, parent))

        accounts = []
        for idx, an in enumerate(v["accounts"], 1):
            seg = v["segments"][(idx - 1) % len(v["segments"])]
            pid = ((idx - 1) % len(plans)) + 1
            accounts.append((idx, an, seg, pid, f"2023-0{idx}-01", 1 if idx % 3 == 0 else 0))

        dates = [
            "2024-01-05", "2024-02-10", "2024-03-15", "2024-04-20",
            "2024-05-05", "2024-06-12", "2024-07-18", "2024-08-22",
            "2024-09-10", "2024-10-14", "2024-11-19", "2024-12-28",
            "2025-01-01", "2025-02-15",
        ]
        if is_adv:
            dates = [
                "2024-01-01", "2024-02-29", "2024-03-31", "2024-04-01",
                "2024-06-30", "2024-07-01", "2024-09-30", "2024-12-31",
                "2025-01-01", "2025-01-31", "2025-02-28", "2024-05-15",
                "2024-08-15", "2024-11-30",
            ]
        statuses = ["paid", "paid", "open", "overdue", "void"]
        invoices = []
        # Account 6 has 0 invoices in DB2 (empty group!)
        max_acct = 5 if is_adv else 6
        for iid in range(1, 21):
            aid = ((iid - 1) % max_acct) + 1
            idt = dates[(iid - 1) % len(dates)]
            due_m = int(idt[5:7])
            due_y = int(idt[:4]) + (1 if due_m == 12 else 0)
            due_m2 = 1 if due_m == 12 else due_m + 1
            ddt = f"{due_y}-{due_m2:02d}-15"
            if is_adv and iid in (2, 3):
                sub = 1200.0  # deliberate tie
            elif is_adv and iid == 15:
                sub = 0.0  # zero denominator test!
            else:
                sub = round(400.0 + iid * 115.0 + rng.uniform(0, 90), 2)
            tax = None if (is_adv and iid % 4 == 0) else round(sub * 0.08, 2)
            st = statuses[iid % len(statuses)]
            meta = None if (is_adv and iid in (5, 16)) else json.dumps(
                {jkey: v["json_vals"][iid % len(v["json_vals"])], "autopay": (iid % 2 == 0)},
                separators=(",", ":"),
            )
            invoices.append((iid, aid, f"INV-24-{iid:04d}", idt, ddt, sub, tax, st, meta))

        lines = []
        lid = 1
        for inv in invoices:
            iid, _, _, _, _, sub, _, _, _ = inv
            if is_adv and iid == 15:
                lines.append((lid, iid, v["charge_types"][0], 0.0, 100.0))
                lid += 1
                continue
            n_lines = 2 if iid % 2 == 0 else 1
            for k in range(n_lines):
                ct = v["charge_types"][(iid + k) % len(v["charge_types"])]
                qty = float(2 + ((iid + k) % 5))
                up = round((sub / n_lines) / qty, 2)
                lines.append((lid, iid, ct, qty, up))
                lid += 1

        payments = []
        pid = 1
        for inv in invoices:
            iid, _, _, idt, ddt, sub, _, st, _ = inv
            if st == "paid":
                payments.append((pid, iid, ddt, round(sub * (0.6 if is_adv and iid % 4 == 0 else 1.0), 2), v["methods"][iid % len(v["methods"])]))
                pid += 1
                if is_adv and iid % 4 == 0:
                    payments.append((pid, iid, ddt, round(sub * 0.4, 2), v["methods"][(iid + 1) % len(v["methods"])]))
                    pid += 1
            elif st == "open" and iid % 3 == 0:
                payments.append((pid, iid, idt, round(sub * 0.35, 2), v["methods"][0]))
                pid += 1

        credits = []
        cid = 1
        for iid in (2, 5, 8, 12, 16):
            credits.append((cid, iid, "2024-10-05", round(35.0 + cid * 15.0 + (10.0 if is_adv else 0.0), 2), v["dispute_reasons"][cid % len(v["dispute_reasons"])]))
            cid += 1

        disputes = []
        did = 1
        for iid in (3, 6, 9, 13, 17, 19):
            res = None if did % 2 == 1 else "2024-11-20"
            disputes.append((did, iid, "2024-09-12", res, v["dispute_reasons"][did % len(v["dispute_reasons"])]))
            did += 1

        stmts = [
            _insert_rows(t["plan"], ["plan_id", "plan_name", "base_rate", "included_units", "parent_plan_id"], plans),
            _insert_rows(t["account"], ["account_id", "account_name", "segment", "plan_id", "created_date", "tax_exempt"], accounts),
            _insert_rows(t["invoice"], ["invoice_id", "account_id", "invoice_no", "issued_date", "due_date", "subtotal", "tax_amount", "status", "meta_json"], invoices),
            _insert_rows(t["line_item"], ["line_id", "invoice_id", "charge_type", "quantity", "unit_price"], lines),
            _insert_rows(t["payment"], ["payment_id", "invoice_id", "paid_date", "paid_amount", "method"], payments),
            _insert_rows(t["credit"], ["credit_id", "invoice_id", "issued_date", "credit_amount", "reason"], credits),
            _insert_rows(t["dispute"], ["dispute_id", "invoice_id", "opened_date", "resolved_date", "dispute_reason"], disputes),
        ]
        if include_staging:
            stg_rows = [
                ("INV-24-0001", 1, "2024-01-05", "2024-02-15", 100.0 if not is_adv else 150.0, 12.0, "paid", json.dumps({jkey: v["json_vals"][0], "autopay": True})),
                ("INV-24-0003", 3, "2024-03-15", "2024-04-15", 75.0 if not is_adv else 95.0, None, "overdue", json.dumps({jkey: v["json_vals"][1], "autopay": False})),
                ("INV-25-9001", 2, "2025-03-01", "2025-04-01", 980.0 if not is_adv else 1120.0, 78.4, "open", json.dumps({jkey: v["json_vals"][2], "autopay": True})),
                ("INV-25-9002", 4, "2025-03-10", "2025-04-10", 640.0 if not is_adv else 710.0, 51.2, "open", json.dumps({jkey: v["json_vals"][0], "autopay": False})),
            ]
            stmts.append(_insert_rows(
                t["staging"],
                ["invoice_no", "account_id", "issued_date", "due_date", "subtotal", "tax_amount", "status", "meta_json"],
                stg_rows,
            ))
        return "\n".join(stmts)

    return TopologyDatabases(
        schema_sql=schema_sql,
        schema_with_hints=_add_hints(schema_sql, hints),
        db1_seed_sql=gen_seed(False),
        db2_seed_sql=gen_seed(True),
    )


# =============================================================================
# 3. TOPOLOGY: graph_dispatch
# =============================================================================
def _build_graph_dispatch(d: DomainSpec, include_staging: bool, include_audit: bool) -> TopologyDatabases:
    t = d.tables
    v = d.vocab
    jkey = str(v["json_key"])

    ddl_parts = [
        f"""CREATE TABLE {t['hub']} (
  hub_id INTEGER PRIMARY KEY,
  hub_name TEXT NOT NULL UNIQUE,
  zone TEXT NOT NULL,
  parent_hub_id INTEGER REFERENCES {t['hub']}(hub_id),
  capacity_slots INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['corridor']} (
  corridor_id INTEGER PRIMARY KEY,
  origin_hub_id INTEGER NOT NULL REFERENCES {t['hub']}(hub_id),
  dest_hub_id INTEGER NOT NULL REFERENCES {t['hub']}(hub_id),
  distance_km REAL NOT NULL,
  standard_mins INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['vehicle']} (
  vehicle_id INTEGER PRIMARY KEY,
  fleet_code TEXT NOT NULL UNIQUE,
  vehicle_class TEXT NOT NULL,
  home_hub_id INTEGER NOT NULL REFERENCES {t['hub']}(hub_id),
  in_service INTEGER NOT NULL DEFAULT 1
);""",
        f"""CREATE TABLE {t['dispatch']} (
  dispatch_id INTEGER PRIMARY KEY,
  dispatch_code TEXT NOT NULL UNIQUE,
  corridor_id INTEGER NOT NULL REFERENCES {t['corridor']}(corridor_id),
  vehicle_id INTEGER NOT NULL REFERENCES {t['vehicle']}(vehicle_id),
  service_type TEXT NOT NULL,
  depart_date TEXT NOT NULL,
  actual_mins INTEGER,
  payload_units REAL,
  status TEXT NOT NULL,
  meta_json TEXT
);""",
        f"""CREATE TABLE {t['checkpoint']} (
  checkpoint_id INTEGER PRIMARY KEY,
  dispatch_id INTEGER NOT NULL REFERENCES {t['dispatch']}(dispatch_id),
  seq_no INTEGER NOT NULL,
  hub_id INTEGER NOT NULL REFERENCES {t['hub']}(hub_id),
  dwell_mins INTEGER
);""",
        f"""CREATE TABLE {t['alert']} (
  alert_id INTEGER PRIMARY KEY,
  dispatch_id INTEGER NOT NULL REFERENCES {t['dispatch']}(dispatch_id),
  alert_code TEXT NOT NULL,
  severity INTEGER NOT NULL,
  delay_mins INTEGER NOT NULL
);""",
    ]
    if include_staging:
        ddl_parts.append(
            f"""CREATE TABLE {t['staging']} (
  dispatch_code TEXT PRIMARY KEY,
  corridor_id INTEGER NOT NULL,
  vehicle_id INTEGER NOT NULL,
  service_type TEXT NOT NULL,
  depart_date TEXT NOT NULL,
  actual_mins INTEGER,
  payload_units REAL,
  status TEXT NOT NULL,
  meta_json TEXT
);"""
        )
    if include_audit:
        ddl_parts.append(
            f"""CREATE TABLE {t['audit']} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  dispatch_id INTEGER NOT NULL,
  old_status TEXT,
  new_status TEXT NOT NULL,
  mins_delta INTEGER NOT NULL
);"""
        )

    schema_sql = "\n\n".join(ddl_parts)
    hints = {
        "hub_name": repr(v["hub_names"][0]),
        "zone": repr(v["zones"][0]),
        "vehicle_class": repr(v["vehicle_classes"][0]),
        "service_type": repr(v["service_types"][0]),
        "status": "'arrived' | 'in_transit' | 'delayed' | 'cancelled'",
        "meta_json": repr(json.dumps({jkey: v["json_vals"][0], "escort": False})),
    }

    def gen_seed(is_adv: bool) -> str:
        rng = _rng(d.name, "db2" if is_adv else "db1")
        # 6 hubs in a 3-level hierarchy: 1 -> (2,3) -> (4,5,6)
        parents = [None, 1, 1, 2, 2, 3]
        hubs = []
        for idx, hname in enumerate(v["hub_names"], 1):
            hubs.append((idx, hname, v["zones"][(idx - 1) % len(v["zones"])], parents[idx - 1], 20 + idx * 5 + (4 if is_adv else 0)))

        corridors = [
            (1, 1, 2, 120.5, 95),
            (2, 1, 3, 185.0, 140),
            (3, 2, 4, 92.0, 75),
            (4, 2, 5, 148.5, 115),
            (5, 3, 6, 210.0, 165),
            (6, 4, 1, 160.0, 130),
        ]
        if is_adv:
            corridors = [(cid, o, dst, dist + 12.0, sm + 10) for cid, o, dst, dist, sm in corridors]

        vehicles = []
        for vid in range(1, 7):
            vehicles.append((
                vid, f"{v['vehicle_prefix']}-{300 + vid}",
                v["vehicle_classes"][(vid - 1) % len(v["vehicle_classes"])],
                ((vid - 1) % 5) + 1, 1 if vid <= 5 else 0,
            ))

        dates = [
            "2024-01-10", "2024-02-14", "2024-03-19", "2024-04-21",
            "2024-05-08", "2024-06-17", "2024-07-23", "2024-08-11",
            "2024-09-25", "2024-10-12", "2024-11-04", "2024-12-19",
            "2025-01-08", "2025-02-11",
        ]
        if is_adv:
            dates = [
                "2024-01-01", "2024-02-29", "2024-03-31", "2024-04-01",
                "2024-06-30", "2024-07-01", "2024-09-30", "2024-12-31",
                "2025-01-01", "2025-01-31", "2025-02-28", "2024-05-15",
                "2024-08-15", "2024-11-30",
            ]
        statuses = ["arrived", "arrived", "delayed", "in_transit", "cancelled"]
        dispatches = []
        # Corridor 6 has 0 dispatches in DB2; Vehicle 6 has 0 dispatches in both
        max_corr = 5 if is_adv else 6
        for did in range(1, 21):
            cid = ((did - 1) % max_corr) + 1
            vid = ((did - 1) % 5) + 1
            stype = v["service_types"][(did - 1) % len(v["service_types"])]
            dt = dates[(did - 1) % len(dates)]
            base_m = corridors[cid - 1][4]
            if is_adv and did in (4, 13):
                am = None
            elif is_adv and did in (1, 2):
                am = 125  # deliberate tie
            else:
                am = base_m + rng.randint(-10, 45)
            pu = None if (is_adv and did in (6, 15)) else round(40.0 + did * 6.5 + rng.uniform(0, 12), 1)
            st = statuses[did % len(statuses)]
            meta = None if (is_adv and did == 11) else json.dumps(
                {jkey: v["json_vals"][did % len(v["json_vals"])], "priority_tier": (did % 3) + 1},
                separators=(",", ":"),
            )
            dispatches.append((did, f"DSP-24-{did:03d}", cid, vid, stype, dt, am, pu, st, meta))

        ckpts = []
        cpid = 1
        for did in range(1, 17):
            for seq in (1, 2):
                dwell = None if (is_adv and cpid % 5 == 0) else (8 + ((did + seq) % 15))
                ckpts.append((cpid, did, seq, ((did + seq) % 6) + 1, dwell))
                cpid += 1

        alerts = []
        aid = 1
        for did in range(1, 18):
            if did % 2 == 0:
                alerts.append((aid, did, v["alert_codes"][did % len(v["alert_codes"])], (did % 3) + 1, 10 + (did % 5) * 8 + (5 if is_adv else 0)))
                aid += 1

        stmts = [
            _insert_rows(t["hub"], ["hub_id", "hub_name", "zone", "parent_hub_id", "capacity_slots"], hubs),
            _insert_rows(t["corridor"], ["corridor_id", "origin_hub_id", "dest_hub_id", "distance_km", "standard_mins"], corridors),
            _insert_rows(t["vehicle"], ["vehicle_id", "fleet_code", "vehicle_class", "home_hub_id", "in_service"], vehicles),
            _insert_rows(t["dispatch"], ["dispatch_id", "dispatch_code", "corridor_id", "vehicle_id", "service_type", "depart_date", "actual_mins", "payload_units", "status", "meta_json"], dispatches),
            _insert_rows(t["checkpoint"], ["checkpoint_id", "dispatch_id", "seq_no", "hub_id", "dwell_mins"], ckpts),
            _insert_rows(t["alert"], ["alert_id", "dispatch_id", "alert_code", "severity", "delay_mins"], alerts),
        ]
        if include_staging:
            stg_rows = [
                ("DSP-24-001", 1, 1, v["service_types"][0], "2024-01-10", 112 if not is_adv else 130, 55.0, "arrived", json.dumps({jkey: v["json_vals"][0], "priority_tier": 2})),
                ("DSP-24-003", 3, 3, v["service_types"][2], "2024-03-19", 99 if not is_adv else 118, 62.5, "delayed", json.dumps({jkey: v["json_vals"][1], "priority_tier": 3})),
                ("DSP-25-901", 2, 2, v["service_types"][1], "2025-03-04", 145 if not is_adv else 155, 88.0, "arrived", json.dumps({jkey: v["json_vals"][2], "priority_tier": 1})),
                ("DSP-25-902", 4, 4, v["service_types"][3], "2025-03-09", 120 if not is_adv else None, 71.0, "in_transit", json.dumps({jkey: v["json_vals"][0], "priority_tier": 2})),
            ]
            stmts.append(_insert_rows(
                t["staging"],
                ["dispatch_code", "corridor_id", "vehicle_id", "service_type", "depart_date", "actual_mins", "payload_units", "status", "meta_json"],
                stg_rows,
            ))
        return "\n".join(stmts)

    return TopologyDatabases(
        schema_sql=schema_sql,
        schema_with_hints=_add_hints(schema_sql, hints),
        db1_seed_sql=gen_seed(False),
        db2_seed_sql=gen_seed(True),
    )


# =============================================================================
# 4. TOPOLOGY: clinical_experiment
# =============================================================================
def _build_clinical_experiment(d: DomainSpec, include_staging: bool, include_audit: bool) -> TopologyDatabases:
    t = d.tables
    v = d.vocab
    jkey = str(v["json_key"])

    ddl_parts = [
        f"""CREATE TABLE {t['study']} (
  study_id INTEGER PRIMARY KEY,
  protocol_code TEXT NOT NULL UNIQUE,
  phase_num INTEGER NOT NULL,
  target_enrollment INTEGER NOT NULL,
  parent_study_id INTEGER REFERENCES {t['study']}(study_id)
);""",
        f"""CREATE TABLE {t['center']} (
  center_id INTEGER PRIMARY KEY,
  center_name TEXT NOT NULL UNIQUE,
  country_code TEXT NOT NULL,
  certified_year INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['subject']} (
  subject_id INTEGER PRIMARY KEY,
  subject_code TEXT NOT NULL UNIQUE,
  study_id INTEGER NOT NULL REFERENCES {t['study']}(study_id),
  center_id INTEGER NOT NULL REFERENCES {t['center']}(center_id),
  arm_name TEXT NOT NULL,
  enrolled_date TEXT NOT NULL,
  meta_json TEXT
);""",
        f"""CREATE TABLE {t['visit']} (
  visit_id INTEGER PRIMARY KEY,
  subject_id INTEGER NOT NULL REFERENCES {t['subject']}(subject_id),
  visit_no INTEGER NOT NULL,
  visit_date TEXT NOT NULL,
  completed INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['assay']} (
  assay_id INTEGER PRIMARY KEY,
  assay_code TEXT NOT NULL UNIQUE,
  visit_id INTEGER NOT NULL REFERENCES {t['visit']}(visit_id),
  assay_type TEXT NOT NULL,
  measured_val REAL,
  ref_upper REAL NOT NULL,
  qc_flag TEXT NOT NULL
);""",
        f"""CREATE TABLE {t['adverse']} (
  adverse_id INTEGER PRIMARY KEY,
  subject_id INTEGER NOT NULL REFERENCES {t['subject']}(subject_id),
  event_date TEXT NOT NULL,
  grade TEXT NOT NULL,
  resolved INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['amendment']} (
  amendment_id INTEGER PRIMARY KEY,
  study_id INTEGER NOT NULL REFERENCES {t['study']}(study_id),
  version_no INTEGER NOT NULL,
  effective_date TEXT NOT NULL
);""",
    ]
    if include_staging:
        ddl_parts.append(
            f"""CREATE TABLE {t['staging']} (
  assay_code TEXT PRIMARY KEY,
  visit_id INTEGER NOT NULL,
  assay_type TEXT NOT NULL,
  measured_val REAL,
  ref_upper REAL NOT NULL,
  qc_flag TEXT NOT NULL
);"""
        )
    if include_audit:
        ddl_parts.append(
            f"""CREATE TABLE {t['audit']} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  assay_id INTEGER NOT NULL,
  old_qc TEXT,
  new_qc TEXT NOT NULL,
  val_delta REAL NOT NULL
);"""
        )

    schema_sql = "\n\n".join(ddl_parts)
    hints = {
        "protocol_code": repr(v["studies"][0]),
        "arm_name": repr(v["arms"][0]),
        "country_code": repr(v["countries"][0]),
        "assay_type": repr(v["assay_types"][0]),
        "qc_flag": "'pass' | 'borderline' | 'fail'",
        "meta_json": repr(json.dumps({jkey: v["json_vals"][0], "consent_v": 2})),
    }

    def gen_seed(is_adv: bool) -> str:
        rng = _rng(d.name, "db2" if is_adv else "db1")
        studies = []
        for idx, sc in enumerate(v["studies"], 1):
            parent = None if idx == 1 else (1 if idx <= 3 else 2)
            studies.append((idx, sc, (idx % 3) + 1, 80 + idx * 30 + (15 if is_adv else 0), parent))

        centers = []
        for idx, cn in enumerate(v["centers"], 1):
            centers.append((idx, cn, v["countries"][(idx - 1) % len(v["countries"])], 2015 + idx))

        subjects = []
        # Center 5 has 0 subjects in DB2 (empty group!)
        max_ctr = 4 if is_adv else 5
        for sid in range(1, 13):
            st_id = ((sid - 1) % 4) + 1
            c_id = ((sid - 1) % max_ctr) + 1
            arm = v["arms"][(sid - 1) % len(v["arms"])]
            edt = f"2024-{((sid - 1) % 6) + 1:02d}-{10 + (sid % 15):02d}"
            if is_adv and sid == 1:
                edt = "2024-01-01"
            elif is_adv and sid == 2:
                edt = "2024-02-29"
            meta = None if (is_adv and sid in (5, 11)) else json.dumps(
                {jkey: v["json_vals"][sid % len(v["json_vals"])], "consent_v": (sid % 2) + 1},
                separators=(",", ":"),
            )
            subjects.append((sid, f"SUBJ-{sid:03d}", st_id, c_id, arm, edt, meta))

        visits = []
        vid = 1
        for sid in range(1, 12):  # subject 12 has 0 visits!
            for vno in (1, 2, 3):
                m = ((sid + vno * 2) % 12) + 1
                yr = 2024 if m >= 3 else 2025
                vdt = f"{yr}-{m:02d}-{12 + vno:02d}"
                if is_adv and vid == 3:
                    vdt = "2024-12-31"
                elif is_adv and vid == 4:
                    vdt = "2025-01-01"
                visits.append((vid, sid, vno, vdt, 0 if (is_adv and vid % 7 == 0) else 1))
                vid += 1

        assays = []
        aid = 1
        qc_flags = ["pass", "pass", "borderline", "fail"]
        for vis in visits[:26]:
            vid_i = vis[0]
            atype = v["assay_types"][(vid_i - 1) % len(v["assay_types"])]
            ref_u = round(25.0 + ((vid_i - 1) % 4) * 15.0, 1)
            if is_adv and aid in (3, 11, 19):
                mval = None
            elif is_adv and aid in (1, 2):
                mval = 32.5  # tie!
            else:
                mval = round(12.0 + (aid % 9) * 5.2 + rng.uniform(0, 6), 2)
            assays.append((aid, f"ASY-24-{aid:03d}", vid_i, atype, mval, ref_u, qc_flags[aid % len(qc_flags)]))
            aid += 1

        adverses = []
        for idx, sid in enumerate((1, 2, 4, 6, 8, 9, 10), 1):
            adverses.append((idx, sid, f"2024-0{(idx % 8) + 2}-18", v["event_grades"][idx % len(v["event_grades"])], 1 if idx % 2 == 0 else 0))

        amendments = [
            (1, 1, 1, "2024-02-01"), (2, 1, 2, "2024-07-15"),
            (3, 2, 1, "2024-03-10"), (4, 3, 1, "2024-05-20"),
        ]

        stmts = [
            _insert_rows(t["study"], ["study_id", "protocol_code", "phase_num", "target_enrollment", "parent_study_id"], studies),
            _insert_rows(t["center"], ["center_id", "center_name", "country_code", "certified_year"], centers),
            _insert_rows(t["subject"], ["subject_id", "subject_code", "study_id", "center_id", "arm_name", "enrolled_date", "meta_json"], subjects),
            _insert_rows(t["visit"], ["visit_id", "subject_id", "visit_no", "visit_date", "completed"], visits),
            _insert_rows(t["assay"], ["assay_id", "assay_code", "visit_id", "assay_type", "measured_val", "ref_upper", "qc_flag"], assays),
            _insert_rows(t["adverse"], ["adverse_id", "subject_id", "event_date", "grade", "resolved"], adverses),
            _insert_rows(t["amendment"], ["amendment_id", "study_id", "version_no", "effective_date"], amendments),
        ]
        if include_staging:
            stg_rows = [
                ("ASY-24-001", 1, v["assay_types"][0], 28.4 if not is_adv else 35.1, 25.0, "pass"),
                ("ASY-24-004", 4, v["assay_types"][3], 64.2 if not is_adv else 71.0, 70.0, "borderline"),
                ("ASY-25-901", 2, v["assay_types"][1], 41.8 if not is_adv else 49.3, 40.0, "pass"),
                ("ASY-25-902", 5, v["assay_types"][2], 52.0 if not is_adv else None, 55.0, "fail"),
            ]
            stmts.append(_insert_rows(t["staging"], ["assay_code", "visit_id", "assay_type", "measured_val", "ref_upper", "qc_flag"], stg_rows))
        return "\n".join(stmts)

    return TopologyDatabases(
        schema_sql=schema_sql,
        schema_with_hints=_add_hints(schema_sql, hints),
        db1_seed_sql=gen_seed(False),
        db2_seed_sql=gen_seed(True),
    )


# =============================================================================
# 5. TOPOLOGY: supply_batch
# =============================================================================
def _build_supply_batch(d: DomainSpec, include_staging: bool, include_audit: bool) -> TopologyDatabases:
    t = d.tables
    v = d.vocab
    jkey = str(v["json_key"])

    ddl_parts = [
        f"""CREATE TABLE {t['vendor']} (
  vendor_id INTEGER PRIMARY KEY,
  vendor_name TEXT NOT NULL UNIQUE,
  origin_code TEXT NOT NULL,
  quality_tier INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['material']} (
  material_id INTEGER PRIMARY KEY,
  vendor_id INTEGER NOT NULL REFERENCES {t['vendor']}(vendor_id),
  material_name TEXT NOT NULL,
  unit_cost REAL NOT NULL
);""",
        f"""CREATE TABLE {t['facility']} (
  facility_id INTEGER PRIMARY KEY,
  facility_name TEXT NOT NULL UNIQUE,
  max_daily_kg REAL NOT NULL
);""",
        f"""CREATE TABLE {t['batch']} (
  batch_id INTEGER PRIMARY KEY,
  batch_code TEXT NOT NULL UNIQUE,
  material_id INTEGER NOT NULL REFERENCES {t['material']}(material_id),
  facility_id INTEGER NOT NULL REFERENCES {t['facility']}(facility_id),
  parent_batch_id INTEGER REFERENCES {t['batch']}(batch_id),
  produced_date TEXT NOT NULL,
  output_kg REAL,
  defect_kg REAL,
  status TEXT NOT NULL,
  meta_json TEXT
);""",
        f"""CREATE TABLE {t['inspection']} (
  inspection_id INTEGER PRIMARY KEY,
  batch_id INTEGER NOT NULL REFERENCES {t['batch']}(batch_id),
  inspector_code TEXT NOT NULL,
  checked_date TEXT NOT NULL,
  score_pct REAL,
  passed INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['shipment']} (
  shipment_id INTEGER PRIMARY KEY,
  shipped_date TEXT NOT NULL,
  destination_code TEXT NOT NULL,
  freight_cost REAL NOT NULL
);""",
        f"""CREATE TABLE {t['ship_item']} (
  item_id INTEGER PRIMARY KEY,
  shipment_id INTEGER NOT NULL REFERENCES {t['shipment']}(shipment_id),
  batch_id INTEGER NOT NULL REFERENCES {t['batch']}(batch_id),
  shipped_kg REAL NOT NULL
);""",
    ]
    if include_staging:
        ddl_parts.append(
            f"""CREATE TABLE {t['staging']} (
  batch_code TEXT PRIMARY KEY,
  material_id INTEGER NOT NULL,
  facility_id INTEGER NOT NULL,
  parent_batch_id INTEGER,
  produced_date TEXT NOT NULL,
  output_kg REAL,
  defect_kg REAL,
  status TEXT NOT NULL,
  meta_json TEXT
);"""
        )
    if include_audit:
        ddl_parts.append(
            f"""CREATE TABLE {t['audit']} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  batch_id INTEGER NOT NULL,
  old_status TEXT,
  new_status TEXT NOT NULL,
  kg_delta REAL NOT NULL
);"""
        )

    schema_sql = "\n\n".join(ddl_parts)
    hints = {
        "vendor_name": repr(v["vendors"][0]),
        "origin_code": repr(v["origins"][0]),
        "material_name": repr(v["materials"][0]),
        "facility_name": repr(v["facilities"][0]),
        "status": "'released' | 'quarantine' | 'in_process' | 'scrapped'",
        "meta_json": repr(json.dumps({jkey: v["json_vals"][0], "shift": "A"})),
    }

    def gen_seed(is_adv: bool) -> str:
        rng = _rng(d.name, "db2" if is_adv else "db1")
        vendors = [(i, vn, v["origins"][(i - 1) % len(v["origins"])], (i % 3) + 1) for i, vn in enumerate(v["vendors"], 1)]
        materials = []
        # Vendor 5 has 0 materials in DB2 (empty group!)
        max_v = 4 if is_adv else 5
        for mid in range(1, 9):
            vid = ((mid - 1) % max_v) + 1
            mname = f"{v['materials'][(mid - 1) % len(v['materials'])]}-{mid}"
            materials.append((mid, vid, mname, round(18.0 + mid * 4.5 + rng.uniform(0, 3), 2)))

        facilities = [(i, fn, round(300.0 + i * 75.0, 1)) for i, fn in enumerate(v["facilities"], 1)]

        dates = [
            "2024-01-11", "2024-02-15", "2024-03-20", "2024-04-18",
            "2024-05-22", "2024-06-14", "2024-07-19", "2024-08-25",
            "2024-09-12", "2024-10-08", "2024-11-17", "2024-12-21",
            "2025-01-09", "2025-02-14",
        ]
        if is_adv:
            dates = [
                "2024-01-01", "2024-02-29", "2024-03-31", "2024-04-01",
                "2024-06-30", "2024-07-01", "2024-09-30", "2024-12-31",
                "2025-01-01", "2025-01-31", "2025-02-28", "2024-05-15",
                "2024-08-15", "2024-11-30",
            ]
        statuses = ["released", "released", "quarantine", "in_process", "scrapped"]
        batches = []
        for bid in range(1, 21):
            mid = ((bid - 1) % len(materials)) + 1
            fid = ((bid - 1) % (3 if is_adv else 4)) + 1  # facility 4 empty in DB2!
            pbid = None if bid <= 4 else (bid - 4)
            dt = dates[(bid - 1) % len(dates)]
            if is_adv and bid == 12:
                okg = 0.0  # zero denominator!
            elif is_adv and bid in (5, 16):
                okg = None
            elif is_adv and bid in (1, 2):
                okg = 210.0  # tie!
            else:
                okg = round(120.0 + bid * 11.5 + rng.uniform(0, 20), 1)
            dkg = None if (is_adv and bid in (7, 17)) else round(2.0 + (bid % 6) * 3.1, 1)
            st = statuses[bid % len(statuses)]
            meta = None if (is_adv and bid == 14) else json.dumps(
                {jkey: v["json_vals"][bid % len(v["json_vals"])], "shift": ["A", "B", "C"][bid % 3]},
                separators=(",", ":"),
            )
            batches.append((bid, f"LOT-24-{bid:03d}", mid, fid, pbid, dt, okg, dkg, st, meta))

        inspections = []
        iid = 1
        for bid in range(1, 17):  # batches 17..20 uninspected!
            sc = None if (is_adv and bid % 5 == 0) else round(82.0 + (bid % 7) * 2.5 + rng.uniform(0, 1.5), 1)
            passed = 1 if (sc is not None and sc >= 88.0) else 0
            inspections.append((iid, bid, v["inspectors"][bid % len(v["inspectors"])], dates[(bid) % len(dates)], sc, passed))
            iid += 1

        shipments = [
            (1, "2024-03-25", "DEST-N", 420.0),
            (2, "2024-06-20", "DEST-S", 510.0),
            (3, "2024-09-18", "DEST-E", 390.0),
            (4, "2024-12-27", "DEST-W", 615.0),
            (5, "2025-02-02", "DEST-N", 480.0),
        ]
        ship_items = []
        si = 1
        shipped_bids = (1, 3, 5, 6, 8, 10) if is_adv else (1, 2, 3, 4, 5, 7, 9, 11)
        for bid in shipped_bids:
            ship_items.append((si, ((bid - 1) % 5) + 1, bid, round(45.0 + bid * 5.0 + (8.0 if is_adv else 0.0), 1)))
            si += 1

        stmts = [
            _insert_rows(t["vendor"], ["vendor_id", "vendor_name", "origin_code", "quality_tier"], vendors),
            _insert_rows(t["material"], ["material_id", "vendor_id", "material_name", "unit_cost"], materials),
            _insert_rows(t["facility"], ["facility_id", "facility_name", "max_daily_kg"], facilities),
            _insert_rows(t["batch"], ["batch_id", "batch_code", "material_id", "facility_id", "parent_batch_id", "produced_date", "output_kg", "defect_kg", "status", "meta_json"], batches),
            _insert_rows(t["inspection"], ["inspection_id", "batch_id", "inspector_code", "checked_date", "score_pct", "passed"], inspections),
            _insert_rows(t["shipment"], ["shipment_id", "shipped_date", "destination_code", "freight_cost"], shipments),
            _insert_rows(t["ship_item"], ["item_id", "shipment_id", "batch_id", "shipped_kg"], ship_items),
        ]
        if include_staging:
            stg_rows = [
                ("LOT-24-001", 1, 1, None, "2024-01-11", 25.0 if not is_adv else 40.0, 1.5, "released", json.dumps({jkey: v["json_vals"][0], "shift": "A"})),
                ("LOT-24-003", 3, 3, None, "2024-03-20", 30.0 if not is_adv else 20.0, 2.0, "quarantine", json.dumps({jkey: v["json_vals"][1], "shift": "B"})),
                ("LOT-25-901", 2, 2, 1, "2025-03-02", 180.0 if not is_adv else 215.0, 3.0, "released", json.dumps({jkey: v["json_vals"][2], "shift": "C"})),
                ("LOT-25-902", 4, 1, 2, "2025-03-08", 160.0 if not is_adv else None, 0.0, "in_process", json.dumps({jkey: v["json_vals"][0], "shift": "A"})),
            ]
            stmts.append(_insert_rows(t["staging"], ["batch_code", "material_id", "facility_id", "parent_batch_id", "produced_date", "output_kg", "defect_kg", "status", "meta_json"], stg_rows))
        return "\n".join(stmts)

    return TopologyDatabases(
        schema_sql=schema_sql,
        schema_with_hints=_add_hints(schema_sql, hints),
        db1_seed_sql=gen_seed(False),
        db2_seed_sql=gen_seed(True),
    )


# =============================================================================
# 6. TOPOLOGY: catalog_circulation
# =============================================================================
def _build_catalog_circulation(d: DomainSpec, include_staging: bool, include_audit: bool) -> TopologyDatabases:
    t = d.tables
    v = d.vocab
    jkey = str(v["json_key"])

    ddl_parts = [
        f"""CREATE TABLE {t['branch']} (
  branch_id INTEGER PRIMARY KEY,
  branch_name TEXT NOT NULL UNIQUE,
  district TEXT NOT NULL,
  parent_branch_id INTEGER REFERENCES {t['branch']}(branch_id)
);""",
        f"""CREATE TABLE {t['title']} (
  title_id INTEGER PRIMARY KEY,
  title_name TEXT NOT NULL UNIQUE,
  category TEXT NOT NULL,
  replacement_value REAL NOT NULL,
  meta_json TEXT
);""",
        f"""CREATE TABLE {t['copy']} (
  copy_id INTEGER PRIMARY KEY,
  barcode TEXT NOT NULL UNIQUE,
  title_id INTEGER NOT NULL REFERENCES {t['title']}(title_id),
  branch_id INTEGER NOT NULL REFERENCES {t['branch']}(branch_id),
  condition_grade TEXT NOT NULL
);""",
        f"""CREATE TABLE {t['member']} (
  member_id INTEGER PRIMARY KEY,
  member_name TEXT NOT NULL,
  tier TEXT NOT NULL,
  home_branch_id INTEGER NOT NULL REFERENCES {t['branch']}(branch_id),
  joined_date TEXT NOT NULL
);""",
        f"""CREATE TABLE {t['loan']} (
  loan_id INTEGER PRIMARY KEY,
  loan_code TEXT NOT NULL UNIQUE,
  copy_id INTEGER NOT NULL REFERENCES {t['copy']}(copy_id),
  member_id INTEGER NOT NULL REFERENCES {t['member']}(member_id),
  checkout_date TEXT NOT NULL,
  due_date TEXT NOT NULL,
  returned_date TEXT,
  usage_days INTEGER
);""",
        f"""CREATE TABLE {t['fine']} (
  fine_id INTEGER PRIMARY KEY,
  loan_id INTEGER NOT NULL REFERENCES {t['loan']}(loan_id),
  assessed_date TEXT NOT NULL,
  amount_usd REAL NOT NULL,
  waived INTEGER NOT NULL DEFAULT 0
);""",
    ]
    if include_staging:
        ddl_parts.append(
            f"""CREATE TABLE {t['staging']} (
  loan_code TEXT PRIMARY KEY,
  copy_id INTEGER NOT NULL,
  member_id INTEGER NOT NULL,
  checkout_date TEXT NOT NULL,
  due_date TEXT NOT NULL,
  returned_date TEXT,
  usage_days INTEGER
);"""
        )
    if include_audit:
        ddl_parts.append(
            f"""CREATE TABLE {t['audit']} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  loan_id INTEGER NOT NULL,
  old_returned TEXT,
  new_returned TEXT,
  days_delta INTEGER NOT NULL
);"""
        )

    schema_sql = "\n\n".join(ddl_parts)
    hints = {
        "branch_name": repr(v["branches"][0]),
        "district": repr(v["districts"][0]),
        "category": repr(v["categories"][0]),
        "tier": repr(v["tiers"][0]),
        "condition_grade": "'mint' | 'good' | 'worn'",
        "meta_json": repr(json.dumps({jkey: v["json_vals"][0], "fragile": True})),
    }

    def gen_seed(is_adv: bool) -> str:
        rng = _rng(d.name, "db2" if is_adv else "db1")
        branches = []
        for idx, bn in enumerate(v["branches"], 1):
            p = None if idx == 1 else (1 if idx <= 3 else 2)
            branches.append((idx, bn, v["districts"][(idx - 1) % len(v["districts"])], p))

        titles = []
        for idx, tn in enumerate(v["titles"], 1):
            meta = None if (is_adv and idx == 6) else json.dumps(
                {jkey: v["json_vals"][(idx - 1) % len(v["json_vals"])], "fragile": (idx % 2 == 1)},
                separators=(",", ":"),
            )
            titles.append((idx, tn, v["categories"][(idx - 1) % len(v["categories"])], round(120.0 + idx * 85.0 + (30.0 if is_adv else 0.0), 2), meta))

        copies = []
        grades = ["mint", "good", "worn"]
        for cid in range(1, 13):
            tid = ((cid - 1) % 6) + 1
            bid = ((cid - 1) % (3 if is_adv else 4)) + 1  # branch 4 empty in DB2!
            copies.append((cid, f"BC-{1000 + cid}", tid, bid, grades[cid % len(grades)]))

        members = []
        for mid, mn in enumerate(v["members"], 1):
            members.append((mid, mn, v["tiers"][(mid - 1) % len(v["tiers"])], ((mid - 1) % 4) + 1, f"2023-0{mid}-12"))

        dates = [
            "2024-01-08", "2024-02-12", "2024-03-14", "2024-04-19",
            "2024-05-07", "2024-06-18", "2024-07-22", "2024-08-15",
            "2024-09-10", "2024-10-05", "2024-11-11", "2024-12-16",
            "2025-01-06", "2025-02-09",
        ]
        if is_adv:
            dates = [
                "2024-01-01", "2024-02-29", "2024-03-31", "2024-04-01",
                "2024-06-30", "2024-07-01", "2024-09-30", "2024-12-31",
                "2025-01-01", "2025-01-31", "2025-02-28", "2024-05-15",
                "2024-08-15", "2024-11-30",
            ]
        loans = []
        # Copies 11, 12 never loaned; member 6 has 0 loans in DB2!
        max_m = 5 if is_adv else 6
        for lid in range(1, 21):
            cid = ((lid - 1) % 10) + 1
            mid = ((lid - 1) % max_m) + 1
            cdt = dates[(lid - 1) % len(dates)]
            due_m = int(cdt[5:7])
            due_y = int(cdt[:4]) + (1 if due_m == 12 else 0)
            due_m2 = 1 if due_m == 12 else due_m + 1
            ddt = f"{due_y}-{due_m2:02d}-10"
            if lid % 4 == 0:
                rdt = None
                udays = None
            else:
                rdt = f"{due_y}-{due_m2:02d}-{6 + (lid % 12):02d}"
                udays = 14 if (is_adv and lid in (1, 2)) else (7 + (lid % 18) + rng.randint(0, 4))
            loans.append((lid, f"LN-24-{lid:03d}", cid, mid, cdt, ddt, rdt, udays))

        fines = []
        fid = 1
        for lid in (2, 5, 7, 10, 14, 17, 19):
            fines.append((fid, lid, "2024-11-01", round(12.5 + fid * 6.0 + (4.0 if is_adv else 0.0), 2), 1 if fid % 3 == 0 else 0))
            fid += 1

        stmts = [
            _insert_rows(t["branch"], ["branch_id", "branch_name", "district", "parent_branch_id"], branches),
            _insert_rows(t["title"], ["title_id", "title_name", "category", "replacement_value", "meta_json"], titles),
            _insert_rows(t["copy"], ["copy_id", "barcode", "title_id", "branch_id", "condition_grade"], copies),
            _insert_rows(t["member"], ["member_id", "member_name", "tier", "home_branch_id", "joined_date"], members),
            _insert_rows(t["loan"], ["loan_id", "loan_code", "copy_id", "member_id", "checkout_date", "due_date", "returned_date", "usage_days"], loans),
            _insert_rows(t["fine"], ["fine_id", "loan_id", "assessed_date", "amount_usd", "waived"], fines),
        ]
        if include_staging:
            stg_rows = [
                ("LN-24-001", 1, 1, "2024-01-08", "2024-02-10", "2024-02-18", 21 if not is_adv else 25),
                ("LN-24-004", 4, 4, "2024-04-19", "2024-05-10", "2024-05-12", 18 if not is_adv else 22),
                ("LN-25-901", 2, 2, "2025-03-01", "2025-04-01", "2025-03-19", 18 if not is_adv else 15),
                ("LN-25-902", 3, 3, "2025-03-05", "2025-04-05", None, None),
            ]
            stmts.append(_insert_rows(t["staging"], ["loan_code", "copy_id", "member_id", "checkout_date", "due_date", "returned_date", "usage_days"], stg_rows))
        return "\n".join(stmts)

    return TopologyDatabases(
        schema_sql=schema_sql,
        schema_with_hints=_add_hints(schema_sql, hints),
        db1_seed_sql=gen_seed(False),
        db2_seed_sql=gen_seed(True),
    )


# =============================================================================
# 7. TOPOLOGY: telemetry_timeseries
# =============================================================================
def _build_telemetry_timeseries(d: DomainSpec, include_staging: bool, include_audit: bool) -> TopologyDatabases:
    t = d.tables
    v = d.vocab
    jkey = str(v["json_key"])

    ddl_parts = [
        f"""CREATE TABLE {t['zone']} (
  zone_id INTEGER PRIMARY KEY,
  zone_name TEXT NOT NULL UNIQUE,
  parent_zone_id INTEGER REFERENCES {t['zone']}(zone_id),
  latitude REAL NOT NULL
);""",
        f"""CREATE TABLE {t['station']} (
  station_id INTEGER PRIMARY KEY,
  station_code TEXT NOT NULL UNIQUE,
  zone_id INTEGER NOT NULL REFERENCES {t['zone']}(zone_id),
  elevation_m REAL NOT NULL,
  commissioned_date TEXT NOT NULL
);""",
        f"""CREATE TABLE {t['sensor']} (
  sensor_id INTEGER PRIMARY KEY,
  station_id INTEGER NOT NULL REFERENCES {t['station']}(station_id),
  sensor_type TEXT NOT NULL,
  warn_threshold REAL NOT NULL,
  active INTEGER NOT NULL DEFAULT 1,
  meta_json TEXT
);""",
        f"""CREATE TABLE {t['reading']} (
  reading_id INTEGER PRIMARY KEY,
  reading_key TEXT NOT NULL UNIQUE,
  sensor_id INTEGER NOT NULL REFERENCES {t['sensor']}(sensor_id),
  recorded_date TEXT NOT NULL,
  measured_val REAL,
  quality_flag TEXT NOT NULL
);""",
        f"""CREATE TABLE {t['calibration']} (
  cal_id INTEGER PRIMARY KEY,
  sensor_id INTEGER NOT NULL REFERENCES {t['sensor']}(sensor_id),
  cal_date TEXT NOT NULL,
  offset_adj REAL NOT NULL,
  technician TEXT NOT NULL
);""",
        f"""CREATE TABLE {t['advisory']} (
  advisory_id INTEGER PRIMARY KEY,
  station_id INTEGER NOT NULL REFERENCES {t['station']}(station_id),
  issued_date TEXT NOT NULL,
  level TEXT NOT NULL,
  duration_hrs INTEGER NOT NULL
);""",
    ]
    if include_staging:
        ddl_parts.append(
            f"""CREATE TABLE {t['staging']} (
  reading_key TEXT PRIMARY KEY,
  sensor_id INTEGER NOT NULL,
  recorded_date TEXT NOT NULL,
  measured_val REAL,
  quality_flag TEXT NOT NULL
);"""
        )
    if include_audit:
        ddl_parts.append(
            f"""CREATE TABLE {t['audit']} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  reading_id INTEGER NOT NULL,
  old_flag TEXT,
  new_flag TEXT NOT NULL,
  val_delta REAL NOT NULL
);"""
        )

    schema_sql = "\n\n".join(ddl_parts)
    hints = {
        "zone_name": repr(v["zones"][0]),
        "station_code": repr(v["stations"][0]),
        "sensor_type": repr(v["sensor_types"][0]),
        "quality_flag": "'ok' | 'suspect' | 'gap'",
        "level": repr(v["advisory_levels"][0]),
        "meta_json": repr(json.dumps({jkey: v["json_vals"][0], "fw_ver": 3})),
    }

    def gen_seed(is_adv: bool) -> str:
        rng = _rng(d.name, "db2" if is_adv else "db1")
        zones = []
        for idx, zn in enumerate(v["zones"], 1):
            p = None if idx == 1 else (1 if idx <= 3 else 2)
            zones.append((idx, zn, p, round(32.5 + idx * 4.2, 2)))

        stations = []
        # Zone 4 has 0 stations in DB2!
        max_z = 3 if is_adv else 4
        for idx, sc in enumerate(v["stations"], 1):
            stations.append((idx, sc, ((idx - 1) % max_z) + 1, round(15.0 + idx * 180.0, 1), f"2021-0{idx}-15"))

        sensors = []
        for sid in range(1, 11):
            st_id = ((sid - 1) % 5) + 1
            stype = v["sensor_types"][(sid - 1) % len(v["sensor_types"])]
            thr = round(50.0 + ((sid - 1) % 4) * 20.0, 1)
            meta = None if (is_adv and sid == 9) else json.dumps(
                {jkey: v["json_vals"][sid % len(v["json_vals"])], "fw_ver": (sid % 3) + 1},
                separators=(",", ":"),
            )
            sensors.append((sid, st_id, stype, thr, 1 if sid <= 9 else 0, meta))

        dates = [
            "2024-01-10", "2024-02-14", "2024-03-18", "2024-04-22",
            "2024-05-12", "2024-06-16", "2024-07-20", "2024-08-24",
            "2024-09-14", "2024-10-18", "2024-11-22", "2024-12-26",
            "2025-01-10", "2025-02-14",
        ]
        if is_adv:
            dates = [
                "2024-01-01", "2024-02-29", "2024-03-31", "2024-04-01",
                "2024-06-30", "2024-07-01", "2024-09-30", "2024-12-31",
                "2025-01-01", "2025-01-31", "2025-02-28", "2024-05-15",
                "2024-08-15", "2024-11-30",
            ]
        readings = []
        flags = ["ok", "ok", "ok", "suspect", "gap"]
        # Sensor 9 and 10 have 0 readings!
        rid = 1
        for sid in range(1, 9):
            for k in range(3):
                dt = dates[(sid + k * 3) % len(dates)]
                fl = flags[(rid) % len(flags)]
                if fl == "gap" or (is_adv and rid in (4, 15)):
                    val = None
                elif is_adv and rid in (1, 2):
                    val = 74.5  # deliberate tie!
                else:
                    val = round(35.0 + sid * 8.5 + k * 7.2 + rng.uniform(0, 9), 2)
                readings.append((rid, f"RD-24-{rid:04d}", sid, dt, val, fl))
                rid += 1

        cals = []
        for idx, sid in enumerate((1, 2, 3, 5, 7, 8), 1):
            cals.append((idx, sid, f"2024-0{idx + 2}-05", round(-1.2 + idx * 0.45, 2), f"TECH-{idx:02d}"))

        advisories = []
        for idx in range(1, 8):
            st_id = ((idx - 1) % 4) + 1  # station 5 has 0 advisories!
            advisories.append((idx, st_id, dates[idx % len(dates)], v["advisory_levels"][idx % len(v["advisory_levels"])], 6 * idx + (4 if is_adv else 0)))

        stmts = [
            _insert_rows(t["zone"], ["zone_id", "zone_name", "parent_zone_id", "latitude"], zones),
            _insert_rows(t["station"], ["station_id", "station_code", "zone_id", "elevation_m", "commissioned_date"], stations),
            _insert_rows(t["sensor"], ["sensor_id", "station_id", "sensor_type", "warn_threshold", "active", "meta_json"], sensors),
            _insert_rows(t["reading"], ["reading_id", "reading_key", "sensor_id", "recorded_date", "measured_val", "quality_flag"], readings),
            _insert_rows(t["calibration"], ["cal_id", "sensor_id", "cal_date", "offset_adj", "technician"], cals),
            _insert_rows(t["advisory"], ["advisory_id", "station_id", "issued_date", "level", "duration_hrs"], advisories),
        ]
        if include_staging:
            stg_rows = [
                ("RD-24-0001", 1, "2024-01-10", 68.4 if not is_adv else 79.2, "ok"),
                ("RD-24-0005", 2, "2024-05-12", 82.1 if not is_adv else 91.5, "suspect"),
                ("RD-25-9001", 3, "2025-03-03", 95.0 if not is_adv else 104.0, "ok"),
                ("RD-25-9002", 4, "2025-03-07", None if is_adv else 61.2, "gap" if is_adv else "ok"),
            ]
            stmts.append(_insert_rows(t["staging"], ["reading_key", "sensor_id", "recorded_date", "measured_val", "quality_flag"], stg_rows))
        return "\n".join(stmts)

    return TopologyDatabases(
        schema_sql=schema_sql,
        schema_with_hints=_add_hints(schema_sql, hints),
        db1_seed_sql=gen_seed(False),
        db2_seed_sql=gen_seed(True),
    )


# =============================================================================
# 8. TOPOLOGY: tournament_schedule
# =============================================================================
def _build_tournament_schedule(d: DomainSpec, include_staging: bool, include_audit: bool) -> TopologyDatabases:
    t = d.tables
    v = d.vocab
    jkey = str(v["json_key"])

    ddl_parts = [
        f"""CREATE TABLE {t['league']} (
  league_id INTEGER PRIMARY KEY,
  league_name TEXT NOT NULL UNIQUE,
  tier_rank INTEGER NOT NULL,
  parent_league_id INTEGER REFERENCES {t['league']}(league_id)
);""",
        f"""CREATE TABLE {t['team']} (
  team_id INTEGER PRIMARY KEY,
  team_name TEXT NOT NULL UNIQUE,
  league_id INTEGER NOT NULL REFERENCES {t['league']}(league_id),
  founded_year INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['player']} (
  player_id INTEGER PRIMARY KEY,
  player_name TEXT NOT NULL,
  team_id INTEGER NOT NULL REFERENCES {t['team']}(team_id),
  role_name TEXT NOT NULL,
  rating REAL
);""",
        f"""CREATE TABLE {t['venue']} (
  venue_id INTEGER PRIMARY KEY,
  venue_name TEXT NOT NULL UNIQUE,
  capacity INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['match']} (
  match_id INTEGER PRIMARY KEY,
  match_code TEXT NOT NULL UNIQUE,
  league_id INTEGER NOT NULL REFERENCES {t['league']}(league_id),
  venue_id INTEGER NOT NULL REFERENCES {t['venue']}(venue_id),
  home_team_id INTEGER NOT NULL REFERENCES {t['team']}(team_id),
  away_team_id INTEGER NOT NULL REFERENCES {t['team']}(team_id),
  match_date TEXT NOT NULL,
  home_score INTEGER,
  away_score INTEGER,
  status TEXT NOT NULL,
  meta_json TEXT
);""",
        f"""CREATE TABLE {t['stat']} (
  stat_id INTEGER PRIMARY KEY,
  match_id INTEGER NOT NULL REFERENCES {t['match']}(match_id),
  player_id INTEGER NOT NULL REFERENCES {t['player']}(player_id),
  points REAL NOT NULL,
  errors INTEGER NOT NULL
);""",
        f"""CREATE TABLE {t['penalty']} (
  penalty_id INTEGER PRIMARY KEY,
  match_id INTEGER NOT NULL REFERENCES {t['match']}(match_id),
  team_id INTEGER NOT NULL REFERENCES {t['team']}(team_id),
  penalty_type TEXT NOT NULL,
  fine_usd REAL NOT NULL
);""",
    ]
    if include_staging:
        ddl_parts.append(
            f"""CREATE TABLE {t['staging']} (
  match_code TEXT PRIMARY KEY,
  league_id INTEGER NOT NULL,
  venue_id INTEGER NOT NULL,
  home_team_id INTEGER NOT NULL,
  away_team_id INTEGER NOT NULL,
  match_date TEXT NOT NULL,
  home_score INTEGER,
  away_score INTEGER,
  status TEXT NOT NULL,
  meta_json TEXT
);"""
        )
    if include_audit:
        ddl_parts.append(
            f"""CREATE TABLE {t['audit']} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  match_id INTEGER NOT NULL,
  old_status TEXT,
  new_status TEXT NOT NULL,
  score_delta INTEGER NOT NULL
);"""
        )

    schema_sql = "\n\n".join(ddl_parts)
    hints = {
        "league_name": repr(v["leagues"][0]),
        "team_name": repr(v["teams"][0]),
        "role_name": repr(v["roles"][0]),
        "venue_name": repr(v["venues"][0]),
        "status": "'final' | 'scheduled' | 'forfeit'",
        "meta_json": repr(json.dumps({jkey: v["json_vals"][0], "broadcast": True})),
    }

    def gen_seed(is_adv: bool) -> str:
        rng = _rng(d.name, "db2" if is_adv else "db1")
        leagues = [(i, ln, i, None if i == 1 else i - 1) for i, ln in enumerate(v["leagues"], 1)]
        teams = [(i, tn, ((i - 1) % 3) + 1, 2015 + i) for i, tn in enumerate(v["teams"], 1)]
        players = []
        for pid, pn in enumerate(v["players"], 1):
            tid = ((pid - 1) % (5 if is_adv else 6)) + 1  # team 6 has 0 players in DB2!
            rtg = None if (is_adv and pid == 7) else round(1400.0 + pid * 45.0 + rng.uniform(0, 30), 1)
            players.append((pid, pn, tid, v["roles"][(pid - 1) % len(v["roles"])], rtg))
        venues = [(i, vn, 2500 * i) for i, vn in enumerate(v["venues"], 1)]

        dates = [
            "2024-01-14", "2024-02-18", "2024-03-22", "2024-04-12",
            "2024-05-19", "2024-06-21", "2024-07-14", "2024-08-25",
            "2024-09-15", "2024-10-19", "2024-11-16", "2024-12-14",
            "2025-01-18", "2025-02-22",
        ]
        if is_adv:
            dates = [
                "2024-01-01", "2024-02-29", "2024-03-31", "2024-04-01",
                "2024-06-30", "2024-07-01", "2024-09-30", "2024-12-31",
                "2025-01-01", "2025-01-31", "2025-02-28", "2024-05-15",
                "2024-08-15", "2024-11-30",
            ]
        matches = []
        # Venue 4 has 0 matches in DB2!
        max_ven = 3 if is_adv else 4
        for mid in range(1, 19):
            lg = ((mid - 1) % 3) + 1
            ven = ((mid - 1) % max_ven) + 1
            ht = ((mid - 1) % 5) + 1
            at = (ht % 5) + 1
            dt = dates[(mid - 1) % len(dates)]
            st = "scheduled" if mid >= 16 else ("forfeit" if mid == 15 else "final")
            if st == "scheduled":
                hs, as_ = None, None
            elif is_adv and mid in (1, 2):
                hs, as_ = 14, 14  # tie score!
            else:
                hs = 10 + (mid % 9) + rng.randint(0, 4)
                as_ = 8 + ((mid + 2) % 8) + rng.randint(0, 4)
            meta = None if (is_adv and mid == 10) else json.dumps(
                {jkey: v["json_vals"][mid % len(v["json_vals"])], "broadcast": (mid % 2 == 0)},
                separators=(",", ":"),
            )
            matches.append((mid, f"MCH-24-{mid:03d}", lg, ven, ht, at, dt, hs, as_, st, meta))

        stats = []
        sid = 1
        for mid in range(1, 15):
            for k in (0, 1):
                pid = ((mid + k) % 7) + 1  # player 8 has 0 stats!
                pts = 22.0 if (is_adv and sid in (1, 2)) else round(12.0 + (sid % 8) * 3.5 + rng.uniform(0, 4), 1)
                errs = (sid % 4)
                stats.append((sid, mid, pid, pts, errs))
                sid += 1

        penalties = []
        for idx, mid in enumerate((2, 4, 7, 10, 13, 15), 1):
            penalties.append((idx, mid, ((mid - 1) % 5) + 1, v["penalty_types"][idx % len(v["penalty_types"])], round(250.0 * idx + (75.0 if is_adv else 0.0), 2)))

        stmts = [
            _insert_rows(t["league"], ["league_id", "league_name", "tier_rank", "parent_league_id"], leagues),
            _insert_rows(t["team"], ["team_id", "team_name", "league_id", "founded_year"], teams),
            _insert_rows(t["player"], ["player_id", "player_name", "team_id", "role_name", "rating"], players),
            _insert_rows(t["venue"], ["venue_id", "venue_name", "capacity"], venues),
            _insert_rows(t["match"], ["match_id", "match_code", "league_id", "venue_id", "home_team_id", "away_team_id", "match_date", "home_score", "away_score", "status", "meta_json"], matches),
            _insert_rows(t["stat"], ["stat_id", "match_id", "player_id", "points", "errors"], stats),
            _insert_rows(t["penalty"], ["penalty_id", "match_id", "team_id", "penalty_type", "fine_usd"], penalties),
        ]
        if include_staging:
            stg_rows = [
                ("MCH-24-001", 1, 1, 1, 2, "2024-01-14", 21 if not is_adv else 24, 17, "final", json.dumps({jkey: v["json_vals"][0], "broadcast": True})),
                ("MCH-24-016", 1, 1, 1, 2, "2025-01-18", 19 if not is_adv else 15, 16, "final", json.dumps({jkey: v["json_vals"][1], "broadcast": False})),
                ("MCH-25-901", 2, 2, 2, 3, "2025-03-04", 18 if not is_adv else 22, 14, "final", json.dumps({jkey: v["json_vals"][2], "broadcast": True})),
                ("MCH-25-902", 3, 3, 3, 4, "2025-03-11", None, None, "scheduled", json.dumps({jkey: v["json_vals"][0], "broadcast": False})),
            ]
            stmts.append(_insert_rows(t["staging"], ["match_code", "league_id", "venue_id", "home_team_id", "away_team_id", "match_date", "home_score", "away_score", "status", "meta_json"], stg_rows))
        return "\n".join(stmts)

    return TopologyDatabases(
        schema_sql=schema_sql,
        schema_with_hints=_add_hints(schema_sql, hints),
        db1_seed_sql=gen_seed(False),
        db2_seed_sql=gen_seed(True),
    )


TOPOLOGY_BUILDERS = {
    "star_ops": _build_star_ops,
    "marketplace_billing": _build_marketplace_billing,
    "graph_dispatch": _build_graph_dispatch,
    "clinical_experiment": _build_clinical_experiment,
    "supply_batch": _build_supply_batch,
    "catalog_circulation": _build_catalog_circulation,
    "telemetry_timeseries": _build_telemetry_timeseries,
    "tournament_schedule": _build_tournament_schedule,
}


def build_topology_dbs(
    domain: DomainSpec,
    include_staging: bool = False,
    include_audit: bool = False,
) -> TopologyDatabases:
    return TOPOLOGY_BUILDERS[domain.topology](domain, include_staging, include_audit)
