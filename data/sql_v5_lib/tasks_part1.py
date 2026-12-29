"""Task builders (16 archetypes each) for Topologies 1-4:
star_ops, marketplace_billing, graph_dispatch, clinical_experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

from .domains import DomainSpec


@dataclass(frozen=True)
class RawTaskSpec:
    archetype: str
    kind: str  # "query" | "upsert" | "trigger"
    difficulty: str  # "medium" | "hard"
    question: str
    columns: str
    notes: str
    oracle_sql: str
    order_sensitive: bool
    include_staging: bool = False
    include_audit: bool = False
    verify_sql: str | None = None
    db1_post_action_sql: str | None = None
    db2_post_action_sql: str | None = None
    expect_returning: bool = False


def _star_ops_tasks(d: DomainSpec) -> list[RawTaskSpec]:
    t, a, v = d.tables, d.aliases, d.vocab
    vid = d.variant_id
    mcol = str(v["metric_label"])
    scol = str(v["score_label"])
    ccol = str(v["cost_label"])
    jkey = str(v["json_key"])
    jval0 = str(v["json_vals"][0])
    cat0, cat1 = str(v["categories"][0]), str(v["categories"][1])
    tasks: list[RawTaskSpec] = []

    # 1. multi_hop_join
    if vid == 0:
        q = f"List each non-cancelled event from `{t['event']}` joined with its unit (`{t['unit']}`), site (`{t['site']}`), and staff member (`{t['staff']}`) where `{ccol}` is at least 400. Return site name, unit code, staff full name, batch code, and `{ccol}` ordered by `{ccol}` descending then batch code ascending."
        cols = f"site_name, unit_code, full_name, batch_code, {ccol}"
        sql = (
            f"SELECT {a['site']}.site_name, {a['unit']}.unit_code, {a['staff']}.full_name, "
            f"{a['event']}.batch_code, {a['event']}.{ccol}\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"INNER JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.unit_id = {a['event']}.unit_id\n"
            f"INNER JOIN {t['site']} AS {a['site']} ON {a['site']}.site_id = {a['unit']}.site_id\n"
            f"INNER JOIN {t['staff']} AS {a['staff']} ON {a['staff']}.staff_id = {a['event']}.staff_id\n"
            f"WHERE {a['event']}.status <> 'cancelled' AND {a['event']}.{ccol} >= 400\n"
            f"ORDER BY {a['event']}.{ccol} DESC, {a['event']}.batch_code ASC;"
        )
    elif vid == 1:
        q = f"Find all events in `{t['event']}` with status in ('completed', 'active') alongside their site region, unit model, and severity-3 logs from `{t['log']}`. Return region, model name, batch code, and log type ordered by batch code and log type."
        cols = "region, model_name, batch_code, log_type"
        sql = (
            f"SELECT {a['site']}.region, {a['unit']}.model_name, {a['event']}.batch_code, {a['log']}.log_type\n"
            f"FROM {t['log']} AS {a['log']}\n"
            f"INNER JOIN {t['event']} AS {a['event']} ON {a['event']}.event_id = {a['log']}.event_id\n"
            f"INNER JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.unit_id = {a['event']}.unit_id\n"
            f"INNER JOIN {t['site']} AS {a['site']} ON {a['site']}.site_id = {a['unit']}.site_id\n"
            f"WHERE {a['event']}.status IN ('completed', 'active') AND {a['log']}.severity >= 2\n"
            f"ORDER BY {a['event']}.batch_code ASC, {a['log']}.log_type ASC;"
        )
    elif vid == 2:
        q = f"Join `{t['site']}`, `{t['unit']}`, `{t['event']}`, and `{t['staff']}` for active sites (`is_active = 1`) where `{mcol}` is not NULL. Return site name, batch code, staff role title, and rounded `{ccol}` divided by `{mcol}` (2 decimals) ordered by batch code."
        cols = "site_name, batch_code, role_title, cost_per_unit"
        sql = (
            f"SELECT {a['site']}.site_name, {a['event']}.batch_code, {a['staff']}.role_title, "
            f"ROUND({a['event']}.{ccol} / NULLIF({a['event']}.{mcol}, 0), 2) AS cost_per_unit\n"
            f"FROM {t['site']} AS {a['site']}\n"
            f"JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.site_id = {a['site']}.site_id\n"
            f"JOIN {t['event']} AS {a['event']} ON {a['event']}.unit_id = {a['unit']}.unit_id\n"
            f"JOIN {t['staff']} AS {a['staff']} ON {a['staff']}.staff_id = {a['event']}.staff_id\n"
            f"WHERE {a['site']}.is_active = 1 AND {a['event']}.{mcol} IS NOT NULL\n"
            f"ORDER BY {a['event']}.batch_code ASC;"
        )
    elif vid == 3:
        q = f"Retrieve events from `{t['event']}` where `{scol}` is between 70 and 95 (inclusive), joined to `{t['unit']}` and `{t['site']}`. Return site name, unit code, category, event date, and `{scol}` sorted by `{scol}` descending and batch code ascending."
        cols = f"site_name, unit_code, category, event_date, {scol}"
        sql = (
            f"SELECT {a['site']}.site_name, {a['unit']}.unit_code, {a['event']}.category, "
            f"{a['event']}.event_date, {a['event']}.{scol}\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.unit_id = {a['event']}.unit_id\n"
            f"JOIN {t['site']} AS {a['site']} ON {a['site']}.site_id = {a['unit']}.site_id\n"
            f"WHERE {a['event']}.{scol} BETWEEN 70 AND 95\n"
            f"ORDER BY {a['event']}.{scol} DESC, {a['event']}.batch_code ASC;"
        )
    else:
        q = f"For events in categories '{cat0}' or '{cat1}', join `{t['event']}`, `{t['unit']}`, `{t['site']}`, and `{t['staff']}` and return region, site name, unit code, full name, and `{ccol}`, sorted by region then `{ccol}` descending then unit code."
        cols = f"region, site_name, unit_code, full_name, {ccol}"
        sql = (
            f"SELECT {a['site']}.region, {a['site']}.site_name, {a['unit']}.unit_code, "
            f"{a['staff']}.full_name, {a['event']}.{ccol}\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"INNER JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.unit_id = {a['event']}.unit_id\n"
            f"INNER JOIN {t['site']} AS {a['site']} ON {a['site']}.site_id = {a['unit']}.site_id\n"
            f"INNER JOIN {t['staff']} AS {a['staff']} ON {a['staff']}.staff_id = {a['event']}.staff_id\n"
            f"WHERE {a['event']}.category IN ('{cat0}', '{cat1}')\n"
            f"ORDER BY {a['site']}.region ASC, {a['event']}.{ccol} DESC, {a['unit']}.unit_code ASC;"
        )
    tasks.append(RawTaskSpec("multi_hop_join", "query", "medium", q, cols, "Preserve exact sort order.", sql, True))

    # 2. left_join_null
    if vid in (0, 2):
        q = f"For EVERY site in `{t['site']}` (including sites with zero units or zero events), report site name, count of distinct units, count of completed events, and total `{ccol}` across completed events (0.0 when none). Sort by site name."
        cols = "site_name, unit_count, completed_events, completed_cost"
        sql = (
            f"SELECT {a['site']}.site_name, COUNT(DISTINCT {a['unit']}.unit_id) AS unit_count, "
            f"COUNT({a['event']}.event_id) AS completed_events, "
            f"ROUND(COALESCE(SUM({a['event']}.{ccol}), 0.0), 2) AS completed_cost\n"
            f"FROM {t['site']} AS {a['site']}\n"
            f"LEFT JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.site_id = {a['site']}.site_id\n"
            f"LEFT JOIN {t['event']} AS {a['event']} ON {a['event']}.unit_id = {a['unit']}.unit_id AND {a['event']}.status = 'completed'\n"
            f"GROUP BY {a['site']}.site_id, {a['site']}.site_name\n"
            f"ORDER BY {a['site']}.site_name ASC;"
        )
    elif vid in (1, 3):
        q = f"List every event in `{t['event']}` that has NO associated rows in `{t['log']}`. Return batch code, category, event date, and `{ccol}` ordered by event_id ascending."
        cols = f"batch_code, category, event_date, {ccol}"
        sql = (
            f"SELECT {a['event']}.batch_code, {a['event']}.category, {a['event']}.event_date, {a['event']}.{ccol}\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"LEFT JOIN {t['log']} AS {a['log']} ON {a['log']}.event_id = {a['event']}.event_id\n"
            f"WHERE {a['log']}.log_id IS NULL\n"
            f"ORDER BY {a['event']}.event_id ASC;"
        )
    else:
        q = f"For EVERY unit in `{t['unit']}`, report unit code, model name, number of events, and count of unresolved logs (`resolved_date IS NULL`). Include units with zero events/logs. Order by unit code ascending."
        cols = "unit_code, model_name, event_cnt, unresolved_log_cnt"
        sql = (
            f"SELECT {a['unit']}.unit_code, {a['unit']}.model_name, "
            f"COUNT(DISTINCT {a['event']}.event_id) AS event_cnt, "
            f"COUNT({a['log']}.log_id) AS unresolved_log_cnt\n"
            f"FROM {t['unit']} AS {a['unit']}\n"
            f"LEFT JOIN {t['event']} AS {a['event']} ON {a['event']}.unit_id = {a['unit']}.unit_id\n"
            f"LEFT JOIN {t['log']} AS {a['log']} ON {a['log']}.event_id = {a['event']}.event_id AND {a['log']}.resolved_date IS NULL\n"
            f"GROUP BY {a['unit']}.unit_id, {a['unit']}.unit_code, {a['unit']}.model_name\n"
            f"ORDER BY {a['unit']}.unit_code ASC;"
        )
    tasks.append(RawTaskSpec("left_join_null", "query", "medium", q, cols, "Preserve zero-count parent rows using LEFT JOIN.", sql, True))

    # 3. cte_pipeline
    if vid in (0, 3):
        q = f"Using a CTE, compute total `{ccol}` and event count per site (joining `{t['site']}`, `{t['unit']}`, `{t['event']}`). Then return only sites whose total `{ccol}` exceeds the average site total across sites that have at least one event. Return site name, event count, and rounded total `{ccol}` (2 decimals) ordered by total descending, site name ascending."
        cols = "site_name, event_cnt, total_cost"
        sql = (
            f"WITH site_totals AS (\n"
            f"  SELECT {a['site']}.site_id, {a['site']}.site_name, COUNT({a['event']}.event_id) AS event_cnt, "
            f"ROUND(SUM({a['event']}.{ccol}), 2) AS total_cost\n"
            f"  FROM {t['site']} AS {a['site']}\n"
            f"  JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.site_id = {a['site']}.site_id\n"
            f"  JOIN {t['event']} AS {a['event']} ON {a['event']}.unit_id = {a['unit']}.unit_id\n"
            f"  GROUP BY {a['site']}.site_id, {a['site']}.site_name\n"
            f")\n"
            f"SELECT site_name, event_cnt, total_cost\n"
            f"FROM site_totals\n"
            f"WHERE total_cost > (SELECT AVG(total_cost) FROM site_totals)\n"
            f"ORDER BY total_cost DESC, site_name ASC;"
        )
    else:
        q = f"Using two CTEs: first compute each category's average non-NULL `{scol}` (rounded to 2 decimals) in `{t['event']}`; second compute each event's deviation `{scol} - category_avg`. Return batch code, category, `{scol}`, and rounded deviation (2 decimals) for events strictly above their category average, ordered by deviation descending then batch code ascending."
        cols = f"batch_code, category, {scol}, score_above_avg"
        sql = (
            f"WITH cat_bench AS (\n"
            f"  SELECT category, AVG({scol}) AS avg_score\n"
            f"  FROM {t['event']}\n"
            f"  WHERE {scol} IS NOT NULL\n"
            f"  GROUP BY category\n"
            f"),\n"
            f"scored AS (\n"
            f"  SELECT {a['event']}.batch_code, {a['event']}.category, {a['event']}.{scol}, "
            f"ROUND({a['event']}.{scol} - cb.avg_score, 2) AS score_above_avg\n"
            f"  FROM {t['event']} AS {a['event']}\n"
            f"  JOIN cat_bench AS cb ON cb.category = {a['event']}.category\n"
            f"  WHERE {a['event']}.{scol} IS NOT NULL AND {a['event']}.{scol} > cb.avg_score\n"
            f")\n"
            f"SELECT batch_code, category, {scol}, score_above_avg\n"
            f"FROM scored\n"
            f"ORDER BY score_above_avg DESC, batch_code ASC;"
        )
    tasks.append(RawTaskSpec("cte_pipeline", "query", "hard", q, cols, "Round floating outputs to 2 decimals.", sql, True))

    # 4. window_rank
    rank_fn = ["DENSE_RANK()", "RANK()", "ROW_NUMBER()", "DENSE_RANK()", "RANK()"][vid]
    order_col = scol if vid % 2 == 0 else ccol
    tie_clause = f", {a['event']}.batch_code ASC" if rank_fn == "ROW_NUMBER()" else ""
    null_guard = f"WHERE {a['event']}.{order_col} IS NOT NULL\n" if order_col == scol else ""
    q = f"Rank events within each category by `{order_col}` descending using `{rank_fn}`" + (f" (breaking ties by `batch_code` ascending)" if tie_clause else "") + (f", excluding rows where `{order_col}` is NULL" if null_guard else "") + f". Return category, batch code, `{order_col}`, and rank, ordered by category ascending, rank ascending, and batch code ascending."
    cols = f"category, batch_code, {order_col}, rnk"
    sql = (
        f"SELECT {a['event']}.category, {a['event']}.batch_code, {a['event']}.{order_col}, "
        f"{rank_fn} OVER (PARTITION BY {a['event']}.category ORDER BY {a['event']}.{order_col} DESC{tie_clause}) AS rnk\n"
        f"FROM {t['event']} AS {a['event']}\n"
        f"{null_guard}"
        f"ORDER BY {a['event']}.category ASC, rnk ASC, {a['event']}.batch_code ASC;"
    )
    tasks.append(RawTaskSpec("window_rank", "query", "hard", q, cols, "Use the exact specified window ranking function.", sql, True))

    # 5. window_lag_running
    if vid in (0, 2, 4):
        q = f"For each event in `{t['event']}`, compute the cumulative running total of `{ccol}` within its `unit_id` ordered chronologically by `event_date` ascending then `event_id` ascending, plus the previous event's `{ccol}` on the same unit (NULL for the first). Return unit_id, event_date, batch_code, `{ccol}`, previous cost, and rounded running total (2 decimals). Sort by unit_id, event_date, event_id."
        cols = f"unit_id, event_date, batch_code, {ccol}, prev_cost, running_cost"
        sql = (
            f"SELECT {a['event']}.unit_id, {a['event']}.event_date, {a['event']}.batch_code, {a['event']}.{ccol}, "
            f"LAG({a['event']}.{ccol}) OVER (PARTITION BY {a['event']}.unit_id ORDER BY {a['event']}.event_date ASC, {a['event']}.event_id ASC) AS prev_cost, "
            f"ROUND(SUM({a['event']}.{ccol}) OVER (PARTITION BY {a['event']}.unit_id ORDER BY {a['event']}.event_date ASC, {a['event']}.event_id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_cost\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"ORDER BY {a['event']}.unit_id ASC, {a['event']}.event_date ASC, {a['event']}.event_id ASC;"
        )
    else:
        q = f"For events where `{mcol}` is not NULL, compute the change in `{mcol}` compared to the immediately preceding non-NULL event in the same `category` ordered by `event_date` ascending then `event_id` ascending (NULL if none). Return category, event_date, batch_code, `{mcol}`, and rounded delta (2 decimals). Sort by category, event_date, event_id."
        cols = f"category, event_date, batch_code, {mcol}, metric_delta"
        sql = (
            f"SELECT {a['event']}.category, {a['event']}.event_date, {a['event']}.batch_code, {a['event']}.{mcol}, "
            f"ROUND({a['event']}.{mcol} - LAG({a['event']}.{mcol}) OVER (PARTITION BY {a['event']}.category ORDER BY {a['event']}.event_date ASC, {a['event']}.event_id ASC), 2) AS metric_delta\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"WHERE {a['event']}.{mcol} IS NOT NULL\n"
            f"ORDER BY {a['event']}.category ASC, {a['event']}.event_date ASC, {a['event']}.event_id ASC;"
        )
    tasks.append(RawTaskSpec("window_lag_running", "query", "hard", q, cols, "Follow exact partition and chronological tie-breaker ordering.", sql, True))

    # 6. having_cond_agg
    if vid in (0, 2):
        q = f"Group `{t['event']}` by `category` and return categories with at least 3 total events. Return category, total events, count of completed events, and rounded average `{ccol}` across completed events (2 decimals). Order by category ascending."
        cols = "category, total_events, completed_cnt, avg_completed_cost"
        sql = (
            f"SELECT {a['event']}.category, COUNT(*) AS total_events, "
            f"SUM(CASE WHEN {a['event']}.status = 'completed' THEN 1 ELSE 0 END) AS completed_cnt, "
            f"ROUND(AVG(CASE WHEN {a['event']}.status = 'completed' THEN {a['event']}.{ccol} END), 2) AS avg_completed_cost\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"GROUP BY {a['event']}.category\n"
            f"HAVING COUNT(*) >= 3\n"
            f"ORDER BY {a['event']}.category ASC;"
        )
    else:
        q = f"Join `{t['site']}`, `{t['unit']}`, and `{t['event']}`, group by `region`, and keep regions with total `{ccol}` greater than 1500. Return region, count of active/completed events, count of hold/cancelled events, and rounded total `{ccol}` (2 decimals). Sort by total cost descending, region ascending."
        cols = "region, active_or_done, hold_or_cancel, total_cost"
        sql = (
            f"SELECT {a['site']}.region, "
            f"SUM(CASE WHEN {a['event']}.status IN ('active', 'completed') THEN 1 ELSE 0 END) AS active_or_done, "
            f"SUM(CASE WHEN {a['event']}.status IN ('hold', 'cancelled') THEN 1 ELSE 0 END) AS hold_or_cancel, "
            f"ROUND(SUM({a['event']}.{ccol}), 2) AS total_cost\n"
            f"FROM {t['site']} AS {a['site']}\n"
            f"JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.site_id = {a['site']}.site_id\n"
            f"JOIN {t['event']} AS {a['event']} ON {a['event']}.unit_id = {a['unit']}.unit_id\n"
            f"GROUP BY {a['site']}.region\n"
            f"HAVING SUM({a['event']}.{ccol}) > 1500\n"
            f"ORDER BY total_cost DESC, {a['site']}.region ASC;"
        )
    tasks.append(RawTaskSpec("having_cond_agg", "query", "medium", q, cols, "Use conditional aggregation inside SUM/AVG.", sql, True))

    # 7. correlated_subquery
    if vid in (0, 3):
        q = f"Return events from `{t['event']}` whose `{ccol}` is strictly greater than the average `{ccol}` for all events on the SAME `unit_id`. Return unit_id, batch_code, event_date, and `{ccol}`, ordered by unit_id ascending, `{ccol}` descending, batch_code ascending."
        cols = f"unit_id, batch_code, event_date, {ccol}"
        sql = (
            f"SELECT {a['event']}.unit_id, {a['event']}.batch_code, {a['event']}.event_date, {a['event']}.{ccol}\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"WHERE {a['event']}.{ccol} > (\n"
            f"  SELECT AVG(sub_ev.{ccol}) FROM {t['event']} AS sub_ev WHERE sub_ev.unit_id = {a['event']}.unit_id\n"
            f")\n"
            f"ORDER BY {a['event']}.unit_id ASC, {a['event']}.{ccol} DESC, {a['event']}.batch_code ASC;"
        )
    else:
        q = f"For each staff member in `{t['staff']}` who has led at least one event, return their full_name, batch_code, and event_date for their LATEST event (by `event_date`, breaking ties by largest `event_id`). Order by staff_id ascending."
        cols = "full_name, batch_code, event_date"
        sql = (
            f"SELECT {a['staff']}.full_name, {a['event']}.batch_code, {a['event']}.event_date\n"
            f"FROM {t['staff']} AS {a['staff']}\n"
            f"JOIN {t['event']} AS {a['event']} ON {a['event']}.staff_id = {a['staff']}.staff_id\n"
            f"WHERE {a['event']}.event_id = (\n"
            f"  SELECT latest_ev.event_id FROM {t['event']} AS latest_ev\n"
            f"  WHERE latest_ev.staff_id = {a['staff']}.staff_id\n"
            f"  ORDER BY latest_ev.event_date DESC, latest_ev.event_id DESC LIMIT 1\n"
            f")\n"
            f"ORDER BY {a['staff']}.staff_id ASC;"
        )
    tasks.append(RawTaskSpec("correlated_subquery", "query", "hard", q, cols, "Ensure deterministic tie-breaking.", sql, True))

    # 8. exists_antijoin
    if vid in (0, 2, 4):
        q = f"Using `NOT EXISTS`, find all staff members in `{t['staff']}` who have NEVER been assigned to any event in `{t['event']}` with status `'completed'`. Return staff_id, full_name, and role_title ordered by staff_id ascending."
        cols = "staff_id, full_name, role_title"
        sql = (
            f"SELECT {a['staff']}.staff_id, {a['staff']}.full_name, {a['staff']}.role_title\n"
            f"FROM {t['staff']} AS {a['staff']}\n"
            f"WHERE NOT EXISTS (\n"
            f"  SELECT 1 FROM {t['event']} AS done_ev\n"
            f"  WHERE done_ev.staff_id = {a['staff']}.staff_id AND done_ev.status = 'completed'\n"
            f")\n"
            f"ORDER BY {a['staff']}.staff_id ASC;"
        )
    else:
        q = f"Find all units in `{t['unit']}` that have at least one event in `{t['event']}` (`EXISTS`) AND have zero severity-3 logs in `{t['log']}` (`NOT EXISTS`). Return unit_id, unit_code, and model_name ordered by unit_id ascending."
        cols = "unit_id, unit_code, model_name"
        sql = (
            f"SELECT {a['unit']}.unit_id, {a['unit']}.unit_code, {a['unit']}.model_name\n"
            f"FROM {t['unit']} AS {a['unit']}\n"
            f"WHERE EXISTS (\n"
            f"  SELECT 1 FROM {t['event']} AS has_ev WHERE has_ev.unit_id = {a['unit']}.unit_id\n"
            f") AND NOT EXISTS (\n"
            f"  SELECT 1 FROM {t['event']} AS bad_ev\n"
            f"  JOIN {t['log']} AS bad_lg ON bad_lg.event_id = bad_ev.event_id\n"
            f"  WHERE bad_ev.unit_id = {a['unit']}.unit_id AND bad_lg.severity = 3\n"
            f")\n"
            f"ORDER BY {a['unit']}.unit_id ASC;"
        )
    tasks.append(RawTaskSpec("exists_antijoin", "query", "hard", q, cols, "Use EXISTS / NOT EXISTS semantics cleanly.", sql, True))

    # 9. set_ops
    if vid in (0, 3):
        q = f"Return `unit_id` values that appear in `{t['event']}` with status `'completed'` EXCEPT those that have any log in `{t['log']}` with `severity = 3`. Order by `unit_id` ascending."
        cols = "unit_id"
        sql = (
            f"SELECT unit_id FROM {t['event']} WHERE status = 'completed'\n"
            f"EXCEPT\n"
            f"SELECT {a['event']}.unit_id FROM {t['event']} AS {a['event']}\n"
            f"JOIN {t['log']} AS {a['log']} ON {a['log']}.event_id = {a['event']}.event_id\n"
            f"WHERE {a['log']}.severity = 3\n"
            f"ORDER BY unit_id ASC;"
        )
    elif vid == 1:
        q = f"Return distinct `staff_id` values who either belong to `home_site_id = 1` OR have led a `'hold'` event in `{t['event']}`, using `UNION`. Order by `staff_id` ascending."
        cols = "staff_id"
        sql = (
            f"SELECT staff_id FROM {t['staff']} WHERE home_site_id = 1\n"
            f"UNION\n"
            f"SELECT staff_id FROM {t['event']} WHERE status = 'hold'\n"
            f"ORDER BY staff_id ASC;"
        )
    else:
        q = f"Using `INTERSECT`, return `unit_id` values that have at least one event in 2024 AND at least one event in 2025 in `{t['event']}`. Order by `unit_id` ascending."
        cols = "unit_id"
        sql = (
            f"SELECT unit_id FROM {t['event']} WHERE strftime('%Y', event_date) = '2024'\n"
            f"INTERSECT\n"
            f"SELECT unit_id FROM {t['event']} WHERE strftime('%Y', event_date) = '2025'\n"
            f"ORDER BY unit_id ASC;"
        )
    tasks.append(RawTaskSpec("set_ops", "query", "medium", q, cols, "Use SQL set operations (EXCEPT / UNION / INTERSECT).", sql, True))

    # 10. date_strftime_rollup
    if vid in (0, 2, 4):
        q = f"Roll up `{t['event']}` by year-month (`strftime('%Y-%m', event_date)`) for all events occurring in 2024 (`event_date >= '2024-01-01' AND event_date <= '2024-12-31'`). Return year_month, event_count, and rounded total `{ccol}` (2 decimals) ordered by year_month ascending."
        cols = "year_month, event_count, total_cost"
        sql = (
            f"SELECT strftime('%Y-%m', {a['event']}.event_date) AS year_month, "
            f"COUNT(*) AS event_count, ROUND(SUM({a['event']}.{ccol}), 2) AS total_cost\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"WHERE {a['event']}.event_date >= '2024-01-01' AND {a['event']}.event_date <= '2024-12-31'\n"
            f"GROUP BY strftime('%Y-%m', {a['event']}.event_date)\n"
            f"ORDER BY year_month ASC;"
        )
    else:
        q = f"Group `{t['event']}` by calendar quarter of 2024 (`'2024-Q1'`..`'2024-Q4'`) and return quarter_label, count of events, and rounded average non-NULL `{mcol}` (2 decimals). Order by quarter_label ascending."
        cols = "quarter_label, event_count, avg_metric"
        sql = (
            f"SELECT '2024-Q' || ((CAST(strftime('%m', {a['event']}.event_date) AS INTEGER) - 1) / 3 + 1) AS quarter_label, "
            f"COUNT(*) AS event_count, ROUND(AVG({a['event']}.{mcol}), 2) AS avg_metric\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"WHERE strftime('%Y', {a['event']}.event_date) = '2024'\n"
            f"GROUP BY quarter_label\n"
            f"ORDER BY quarter_label ASC;"
        )
    tasks.append(RawTaskSpec("date_strftime_rollup", "query", "medium", q, cols, "Use SQLite strftime() date formatting.", sql, True))

    # 11. top_n_per_group
    n_top = 2 if vid % 2 == 0 else 3
    q = f"Find the top {n_top} highest-cost events per `region` (joining `{t['site']}`, `{t['unit']}`, `{t['event']}`), using `ROW_NUMBER()` ordered by `{ccol}` descending and `batch_code` ascending as tie-breaker. Return region, batch_code, `{ccol}`, and rank_in_region, ordered by region ascending then rank_in_region ascending."
    cols = f"region, batch_code, {ccol}, rank_in_region"
    sql = (
        f"WITH ranked_ev AS (\n"
        f"  SELECT {a['site']}.region, {a['event']}.batch_code, {a['event']}.{ccol}, "
        f"ROW_NUMBER() OVER (PARTITION BY {a['site']}.region ORDER BY {a['event']}.{ccol} DESC, {a['event']}.batch_code ASC) AS rank_in_region\n"
        f"  FROM {t['event']} AS {a['event']}\n"
        f"  JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.unit_id = {a['event']}.unit_id\n"
        f"  JOIN {t['site']} AS {a['site']} ON {a['site']}.site_id = {a['unit']}.site_id\n"
        f")\n"
        f"SELECT region, batch_code, {ccol}, rank_in_region\n"
        f"FROM ranked_ev\n"
        f"WHERE rank_in_region <= {n_top}\n"
        f"ORDER BY region ASC, rank_in_region ASC;"
    )
    tasks.append(RawTaskSpec("top_n_per_group", "query", "hard", q, cols, "Use CTE + ROW_NUMBER() with exact tie-breaking.", sql, True))

    # 12. recursive_cte
    if vid in (0, 2, 4):
        q = f"Using a `WITH RECURSIVE` CTE over `{t['unit']}` (`parent_unit_id`), compute each unit's hierarchy depth (root units where `parent_unit_id IS NULL` have depth 0) and root `unit_code`. Return unit_id, unit_code, root_code, and depth ordered by depth ascending, unit_id ascending."
        cols = "unit_id, unit_code, root_code, depth"
        sql = (
            f"WITH RECURSIVE unit_tree AS (\n"
            f"  SELECT unit_id, unit_code, unit_code AS root_code, 0 AS depth\n"
            f"  FROM {t['unit']}\n"
            f"  WHERE parent_unit_id IS NULL\n"
            f"  UNION ALL\n"
            f"  SELECT sub_unit.unit_id, sub_unit.unit_code, ut.root_code, ut.depth + 1\n"
            f"  FROM {t['unit']} AS sub_unit\n"
            f"  JOIN unit_tree AS ut ON sub_unit.parent_unit_id = ut.unit_id\n"
            f")\n"
            f"SELECT unit_id, unit_code, root_code, depth\n"
            f"FROM unit_tree\n"
            f"ORDER BY depth ASC, unit_id ASC;"
        )
    else:
        q = f"Using a `WITH RECURSIVE` CTE over `{t['unit']}` (`parent_unit_id`), compute for every root unit (where `parent_unit_id IS NULL`) the total number of descendant units (including itself) and total `{ccol}` across all events on that unit subtree (0.0 if none). Return root_unit_code, subtree_unit_count, and rounded subtree_cost (2 decimals) ordered by root_unit_code ascending."
        cols = "root_unit_code, subtree_unit_count, subtree_cost"
        sql = (
            f"WITH RECURSIVE unit_lineage AS (\n"
            f"  SELECT unit_id AS root_id, unit_code AS root_unit_code, unit_id AS node_id\n"
            f"  FROM {t['unit']}\n"
            f"  WHERE parent_unit_id IS NULL\n"
            f"  UNION ALL\n"
            f"  SELECT ul.root_id, ul.root_unit_code, sub_unit.unit_id\n"
            f"  FROM unit_lineage AS ul\n"
            f"  JOIN {t['unit']} AS sub_unit ON sub_unit.parent_unit_id = ul.node_id\n"
            f")\n"
            f"SELECT ul.root_unit_code, COUNT(DISTINCT ul.node_id) AS subtree_unit_count, "
            f"ROUND(COALESCE(SUM({a['event']}.{ccol}), 0.0), 2) AS subtree_cost\n"
            f"FROM unit_lineage AS ul\n"
            f"LEFT JOIN {t['event']} AS {a['event']} ON {a['event']}.unit_id = ul.node_id\n"
            f"GROUP BY ul.root_id, ul.root_unit_code\n"
            f"ORDER BY ul.root_unit_code ASC;"
        )
    tasks.append(RawTaskSpec("recursive_cte", "query", "hard", q, cols, "Use WITH RECURSIVE over parent_unit_id.", sql, True))

    # 13. json_text_analytics
    if vid in (0, 2, 4):
        q = f"Using SQLite `json_extract` on `{t['event']}.meta_json`, extract `$.{jkey}` (replacing NULL with `'unknown'`) and aggregate total events and rounded total `{ccol}` (2 decimals) per extracted tag. Order by tag ascending."
        cols = f"{jkey}, event_cnt, total_cost"
        sql = (
            f"SELECT COALESCE(json_extract({a['event']}.meta_json, '$.{jkey}'), 'unknown') AS {jkey}, "
            f"COUNT(*) AS event_cnt, ROUND(SUM({a['event']}.{ccol}), 2) AS total_cost\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"GROUP BY COALESCE(json_extract({a['event']}.meta_json, '$.{jkey}'), 'unknown')\n"
            f"ORDER BY {jkey} ASC;"
        )
    else:
        q = f"Filter `{t['event']}` where `meta_json` is not NULL and `json_extract(meta_json, '$.priority') >= 2` or `LOWER(COALESCE(json_extract(meta_json, '$.{jkey}'), '')) = '{jval0.lower()}'`. Return batch_code, extracted `{jkey}`, priority, and `{ccol}` ordered by priority descending, batch_code ascending."
        cols = f"batch_code, {jkey}, priority, {ccol}"
        sql = (
            f"SELECT {a['event']}.batch_code, json_extract({a['event']}.meta_json, '$.{jkey}') AS {jkey}, "
            f"json_extract({a['event']}.meta_json, '$.priority') AS priority, {a['event']}.{ccol}\n"
            f"FROM {t['event']} AS {a['event']}\n"
            f"WHERE {a['event']}.meta_json IS NOT NULL "
            f"AND (json_extract({a['event']}.meta_json, '$.priority') >= 2 "
            f"OR LOWER(COALESCE(json_extract({a['event']}.meta_json, '$.{jkey}'), '')) = '{jval0.lower()}')\n"
            f"ORDER BY priority DESC, {a['event']}.batch_code ASC;"
        )
    tasks.append(RawTaskSpec("json_text_analytics", "query", "hard", q, cols, "Use SQLite json_extract() and handle NULL meta_json rows.", sql, True))

    # 14. upsert_returning
    q = (
        f"Merge all rows from `{t['staging']}` into `{t['event']}` using `INSERT INTO ... SELECT ... WHERE 1 ON CONFLICT(batch_code) DO UPDATE`. "
        f"Insert new batch codes as-is (auto-assigning `event_id`). On conflict on `batch_code`, add `excluded.{ccol}` to existing `{ccol}`, keep the greater of existing and incoming `{scol}` (handling NULLs via `COALESCE(..., 0)`), and overwrite `status` with `excluded.status`. "
        f"Include `RETURNING batch_code, status, ROUND({ccol}, 2)`."
    )
    sql = (
        f"INSERT INTO {t['event']} (unit_id, staff_id, batch_code, category, event_date, {mcol}, {scol}, {ccol}, status, meta_json)\n"
        f"SELECT unit_id, staff_id, batch_code, category, event_date, {mcol}, {scol}, {ccol}, status, meta_json\n"
        f"FROM {t['staging']} WHERE 1\n"
        f"ON CONFLICT(batch_code) DO UPDATE SET\n"
        f"  {ccol} = {t['event']}.{ccol} + excluded.{ccol},\n"
        f"  {scol} = MAX(COALESCE({t['event']}.{scol}, 0), COALESCE(excluded.{scol}, 0)),\n"
        f"  status = excluded.status\n"
        f"RETURNING batch_code, status, ROUND({ccol}, 2);"
    )
    verify_sql = f"SELECT batch_code, status, ROUND({ccol}, 2), {scol} FROM {t['event']} WHERE batch_code IN ('B-2024-001','B-2024-004','B-2025-901','B-2025-902') ORDER BY batch_code;"
    tasks.append(RawTaskSpec(
        "upsert_returning", "upsert", "hard", q,
        f"batch_code, status, rounded_{ccol}",
        "Use SQLite 3.46+ ON CONFLICT(batch_code) DO UPDATE with RETURNING.",
        sql, False, include_staging=True, verify_sql=verify_sql, expect_returning=True,
    ))

    # 15. trigger_audit
    trig_name = f"trg_{d.name[:12]}_status_audit"
    q = (
        f"Create an SQLite `AFTER UPDATE` trigger named `{trig_name}` on `{t['event']}` that fires only WHEN `OLD.status IS NOT NEW.status OR OLD.{ccol} != NEW.{ccol}`. "
        f"When triggered, insert a row into `{t['audit']}` with `(event_id, old_status, new_status, cost_delta)` where `cost_delta = ROUND(NEW.{ccol} - OLD.{ccol}, 2)`."
    )
    sql = (
        f"CREATE TRIGGER {trig_name}\n"
        f"AFTER UPDATE ON {t['event']}\n"
        f"FOR EACH ROW\n"
        f"WHEN OLD.status IS NOT NEW.status OR OLD.{ccol} != NEW.{ccol}\n"
        f"BEGIN\n"
        f"  INSERT INTO {t['audit']} (event_id, old_status, new_status, cost_delta)\n"
        f"  VALUES (NEW.event_id, OLD.status, NEW.status, ROUND(NEW.{ccol} - OLD.{ccol}, 2));\n"
        f"END;"
    )
    post1 = (
        f"UPDATE {t['event']} SET status = 'completed', {ccol} = {ccol} + 45.5 WHERE event_id = 3;\n"
        f"UPDATE {t['event']} SET category = category WHERE event_id = 4;\n"
        f"UPDATE {t['event']} SET {ccol} = {ccol} - 12.25 WHERE event_id = 5;"
    )
    post2 = (
        f"UPDATE {t['event']} SET status = 'hold', {ccol} = {ccol} + 99.0 WHERE event_id = 1;\n"
        f"UPDATE {t['event']} SET status = status, {ccol} = {ccol} WHERE event_id = 2;\n"
        f"UPDATE {t['event']} SET status = 'cancelled' WHERE event_id = 6;"
    )
    vsql = f"SELECT event_id, old_status, new_status, cost_delta FROM {t['audit']} ORDER BY audit_id ASC;"
    tasks.append(RawTaskSpec(
        "trigger_audit", "trigger", "hard", q,
        "trigger DDL",
        "Must fire only when status or cost actually changes; ignore no-op updates.",
        sql, True, include_audit=True, verify_sql=vsql, db1_post_action_sql=post1, db2_post_action_sql=post2,
    ))

    # 16. ratio_nullsafe
    q = (
        f"For every site in `{t['site']}`, compute the percentage of its events that are `'completed'` (`ROUND(100.0 * completed / NULLIF(total, 0), 2)`, returning 0.0 when a site has zero events) and the average non-NULL `{scol}` (rounded to 2 decimals, NULL if none). "
        f"Return site_name, total_events, completed_pct, and avg_score ordered by site_name ascending."
    )
    sql = (
        f"SELECT {a['site']}.site_name, COUNT({a['event']}.event_id) AS total_events, "
        f"COALESCE(ROUND(100.0 * SUM(CASE WHEN {a['event']}.status = 'completed' THEN 1 ELSE 0 END) / NULLIF(COUNT({a['event']}.event_id), 0), 2), 0.0) AS completed_pct, "
        f"ROUND(AVG({a['event']}.{scol}), 2) AS avg_score\n"
        f"FROM {t['site']} AS {a['site']}\n"
        f"LEFT JOIN {t['unit']} AS {a['unit']} ON {a['unit']}.site_id = {a['site']}.site_id\n"
        f"LEFT JOIN {t['event']} AS {a['event']} ON {a['event']}.unit_id = {a['unit']}.unit_id\n"
        f"GROUP BY {a['site']}.site_id, {a['site']}.site_name\n"
        f"ORDER BY {a['site']}.site_name ASC;"
    )
    tasks.append(RawTaskSpec("ratio_nullsafe", "query", "hard", q, "site_name, total_events, completed_pct, avg_score", "Guard against division by zero with NULLIF and COALESCE.", sql, True))

    return tasks


def _marketplace_billing_tasks(d: DomainSpec) -> list[RawTaskSpec]:
    t, a, v = d.tables, d.aliases, d.vocab
    vid = d.variant_id
    jkey = str(v["json_key"])
    jval0 = str(v["json_vals"][0])
    seg0 = str(v["segments"][0])
    tasks: list[RawTaskSpec] = []

    # 1. multi_hop_join
    if vid in (0, 2, 4):
        q = f"Join `{t['account']}`, `{t['plan']}`, `{t['invoice']}`, and `{t['line_item']}` for non-void invoices issued in 2024. Return account_name, plan_name, invoice_no, charge_type, and rounded line amount (`quantity * unit_price`, 2 decimals), ordered by invoice_no ascending, line_id ascending."
        cols = "account_name, plan_name, invoice_no, charge_type, line_total"
        sql = (
            f"SELECT {a['account']}.account_name, {a['plan']}.plan_name, {a['invoice']}.invoice_no, "
            f"{a['line_item']}.charge_type, ROUND({a['line_item']}.quantity * {a['line_item']}.unit_price, 2) AS line_total\n"
            f"FROM {t['invoice']} AS {a['invoice']}\n"
            f"INNER JOIN {t['account']} AS {a['account']} ON {a['account']}.account_id = {a['invoice']}.account_id\n"
            f"INNER JOIN {t['plan']} AS {a['plan']} ON {a['plan']}.plan_id = {a['account']}.plan_id\n"
            f"INNER JOIN {t['line_item']} AS {a['line_item']} ON {a['line_item']}.invoice_id = {a['invoice']}.invoice_id\n"
            f"WHERE {a['invoice']}.status <> 'void' AND strftime('%Y', {a['invoice']}.issued_date) = '2024'\n"
            f"ORDER BY {a['invoice']}.invoice_no ASC, {a['line_item']}.line_id ASC;"
        )
    else:
        q = f"List all paid invoices alongside account segment, plan name, payment method, and paid amount where `paid_amount >= 300`. Order by paid_amount descending, payment_id ascending."
        cols = "account_name, segment, plan_name, invoice_no, method, paid_amount"
        sql = (
            f"SELECT {a['account']}.account_name, {a['account']}.segment, {a['plan']}.plan_name, "
            f"{a['invoice']}.invoice_no, {a['payment']}.method, {a['payment']}.paid_amount\n"
            f"FROM {t['payment']} AS {a['payment']}\n"
            f"JOIN {t['invoice']} AS {a['invoice']} ON {a['invoice']}.invoice_id = {a['payment']}.invoice_id\n"
            f"JOIN {t['account']} AS {a['account']} ON {a['account']}.account_id = {a['invoice']}.account_id\n"
            f"JOIN {t['plan']} AS {a['plan']} ON {a['plan']}.plan_id = {a['account']}.plan_id\n"
            f"WHERE {a['invoice']}.status = 'paid' AND {a['payment']}.paid_amount >= 300\n"
            f"ORDER BY {a['payment']}.paid_amount DESC, {a['payment']}.payment_id ASC;"
        )
    tasks.append(RawTaskSpec("multi_hop_join", "query", "medium", q, cols, "Preserve exact column order and sort order.", sql, True))

    # 2. left_join_null
    if vid in (0, 3):
        q = f"For EVERY account in `{t['account']}`, return account_name, segment, count of invoices, and total gross billed (`subtotal + COALESCE(tax_amount, 0)`, rounded to 2 decimals, 0.0 if no invoices). Order by account_name ascending."
        cols = "account_name, segment, invoice_cnt, gross_billed"
        sql = (
            f"SELECT {a['account']}.account_name, {a['account']}.segment, "
            f"COUNT({a['invoice']}.invoice_id) AS invoice_cnt, "
            f"ROUND(COALESCE(SUM({a['invoice']}.subtotal + COALESCE({a['invoice']}.tax_amount, 0)), 0.0), 2) AS gross_billed\n"
            f"FROM {t['account']} AS {a['account']}\n"
            f"LEFT JOIN {t['invoice']} AS {a['invoice']} ON {a['invoice']}.account_id = {a['account']}.account_id\n"
            f"GROUP BY {a['account']}.account_id, {a['account']}.account_name, {a['account']}.segment\n"
            f"ORDER BY {a['account']}.account_name ASC;"
        )
    else:
        q = f"Find all non-void invoices in `{t['invoice']}` that have NO recorded payment in `{t['payment']}` and NO credit memo in `{t['credit']}`. Return invoice_no, issued_date, status, and subtotal ordered by invoice_id ascending."
        cols = "invoice_no, issued_date, status, subtotal"
        sql = (
            f"SELECT {a['invoice']}.invoice_no, {a['invoice']}.issued_date, {a['invoice']}.status, {a['invoice']}.subtotal\n"
            f"FROM {t['invoice']} AS {a['invoice']}\n"
            f"LEFT JOIN {t['payment']} AS {a['payment']} ON {a['payment']}.invoice_id = {a['invoice']}.invoice_id\n"
            f"LEFT JOIN {t['credit']} AS {a['credit']} ON {a['credit']}.invoice_id = {a['invoice']}.invoice_id\n"
            f"WHERE {a['invoice']}.status <> 'void' AND {a['payment']}.payment_id IS NULL AND {a['credit']}.credit_id IS NULL\n"
            f"ORDER BY {a['invoice']}.invoice_id ASC;"
        )
    tasks.append(RawTaskSpec("left_join_null", "query", "medium", q, cols, "Use LEFT JOIN cleanly for zero-match rows.", sql, True))

    # 3. cte_pipeline
    q = f"Using CTEs, compute per-invoice total payments (0.0 if none) and total credits (0.0 if none), then compute each invoice's net remaining balance `ROUND(subtotal + COALESCE(tax_amount, 0) - paid_total - credit_total, 2)` for non-void invoices with positive balance (> 0.01). Return invoice_no, status, and remaining_balance ordered by remaining_balance descending, invoice_no ascending."
    cols = "invoice_no, status, remaining_balance"
    sql = (
        f"WITH pay_sum AS (\n"
        f"  SELECT invoice_id, SUM(paid_amount) AS paid_total FROM {t['payment']} GROUP BY invoice_id\n"
        f"),\n"
        f"cred_sum AS (\n"
        f"  SELECT invoice_id, SUM(credit_amount) AS credit_total FROM {t['credit']} GROUP BY invoice_id\n"
        f")\n"
        f"SELECT {a['invoice']}.invoice_no, {a['invoice']}.status, "
        f"ROUND({a['invoice']}.subtotal + COALESCE({a['invoice']}.tax_amount, 0) - COALESCE(pay_sum.paid_total, 0) - COALESCE(cred_sum.credit_total, 0), 2) AS remaining_balance\n"
        f"FROM {t['invoice']} AS {a['invoice']}\n"
        f"LEFT JOIN pay_sum ON pay_sum.invoice_id = {a['invoice']}.invoice_id\n"
        f"LEFT JOIN cred_sum ON cred_sum.invoice_id = {a['invoice']}.invoice_id\n"
        f"WHERE {a['invoice']}.status <> 'void'\n"
        f"  AND ({a['invoice']}.subtotal + COALESCE({a['invoice']}.tax_amount, 0) - COALESCE(pay_sum.paid_total, 0) - COALESCE(cred_sum.credit_total, 0)) > 0.01\n"
        f"ORDER BY remaining_balance DESC, {a['invoice']}.invoice_no ASC;"
    )
    tasks.append(RawTaskSpec("cte_pipeline", "query", "hard", q, cols, "Pre-aggregate payments and credits in separate CTEs to prevent fan-out.", sql, True))

    # 4. window_rank
    rfn = ["DENSE_RANK()", "RANK()", "ROW_NUMBER()", "DENSE_RANK()", "RANK()"][vid]
    tie = f", {a['invoice']}.invoice_no ASC" if rfn == "ROW_NUMBER()" else ""
    q = f"Rank non-void invoices within each `account_id` by `subtotal` descending using `{rfn}`" + (" (breaking ties by `invoice_no` ascending)" if tie else "") + ". Return account_id, invoice_no, subtotal, and rnk ordered by account_id ascending, rnk ascending, invoice_no ascending."
    sql = (
        f"SELECT {a['invoice']}.account_id, {a['invoice']}.invoice_no, {a['invoice']}.subtotal, "
        f"{rfn} OVER (PARTITION BY {a['invoice']}.account_id ORDER BY {a['invoice']}.subtotal DESC{tie}) AS rnk\n"
        f"FROM {t['invoice']} AS {a['invoice']}\n"
        f"WHERE {a['invoice']}.status <> 'void'\n"
        f"ORDER BY {a['invoice']}.account_id ASC, rnk ASC, {a['invoice']}.invoice_no ASC;"
    )
    tasks.append(RawTaskSpec("window_rank", "query", "hard", q, "account_id, invoice_no, subtotal, rnk", "Use exact ranking function.", sql, True))

    # 5. window_lag_running
    q = f"For each non-void invoice in `{t['invoice']}`, compute the running cumulative subtotal per `account_id` ordered by `issued_date` ascending, `invoice_id` ascending, AND the difference from the previous invoice's subtotal for the same account (NULL for first). Return account_id, issued_date, invoice_no, subtotal, rounded delta (2 decimals), and rounded running_subtotal (2 decimals). Order by account_id, issued_date, invoice_id."
    sql = (
        f"SELECT {a['invoice']}.account_id, {a['invoice']}.issued_date, {a['invoice']}.invoice_no, {a['invoice']}.subtotal, "
        f"ROUND({a['invoice']}.subtotal - LAG({a['invoice']}.subtotal) OVER (PARTITION BY {a['invoice']}.account_id ORDER BY {a['invoice']}.issued_date ASC, {a['invoice']}.invoice_id ASC), 2) AS subtotal_delta, "
        f"ROUND(SUM({a['invoice']}.subtotal) OVER (PARTITION BY {a['invoice']}.account_id ORDER BY {a['invoice']}.issued_date ASC, {a['invoice']}.invoice_id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_subtotal\n"
        f"FROM {t['invoice']} AS {a['invoice']}\n"
        f"WHERE {a['invoice']}.status <> 'void'\n"
        f"ORDER BY {a['invoice']}.account_id ASC, {a['invoice']}.issued_date ASC, {a['invoice']}.invoice_id ASC;"
    )
    tasks.append(RawTaskSpec("window_lag_running", "query", "hard", q, "account_id, issued_date, invoice_no, subtotal, subtotal_delta, running_subtotal", "Use LAG and running SUM OVER.", sql, True))

    # 6. having_cond_agg
    q = f"Join `{t['account']}` and `{t['invoice']}`, group by `segment`, and return segments with at least 2 non-void invoices. Return segment, total_invoices, overdue_count, and rounded sum of paid invoice subtotals (2 decimals, 0.0 if none). Order by segment ascending."
    sql = (
        f"SELECT {a['account']}.segment, COUNT({a['invoice']}.invoice_id) AS total_invoices, "
        f"SUM(CASE WHEN {a['invoice']}.status = 'overdue' THEN 1 ELSE 0 END) AS overdue_count, "
        f"ROUND(COALESCE(SUM(CASE WHEN {a['invoice']}.status = 'paid' THEN {a['invoice']}.subtotal ELSE 0 END), 0.0), 2) AS paid_subtotal\n"
        f"FROM {t['account']} AS {a['account']}\n"
        f"JOIN {t['invoice']} AS {a['invoice']} ON {a['invoice']}.account_id = {a['account']}.account_id\n"
        f"WHERE {a['invoice']}.status <> 'void'\n"
        f"GROUP BY {a['account']}.segment\n"
        f"HAVING COUNT({a['invoice']}.invoice_id) >= 2\n"
        f"ORDER BY {a['account']}.segment ASC;"
    )
    tasks.append(RawTaskSpec("having_cond_agg", "query", "medium", q, "segment, total_invoices, overdue_count, paid_subtotal", "Exclude void invoices before grouping.", sql, True))

    # 7. correlated_subquery
    q = f"Find all invoices in `{t['invoice']}` whose `subtotal` exceeds the average `subtotal` of all invoices belonging to the same `account_id`. Return account_id, invoice_no, issued_date, and subtotal ordered by account_id ascending, subtotal descending, invoice_no ascending."
    sql = (
        f"SELECT {a['invoice']}.account_id, {a['invoice']}.invoice_no, {a['invoice']}.issued_date, {a['invoice']}.subtotal\n"
        f"FROM {t['invoice']} AS {a['invoice']}\n"
        f"WHERE {a['invoice']}.subtotal > (\n"
        f"  SELECT AVG(peer_inv.subtotal) FROM {t['invoice']} AS peer_inv WHERE peer_inv.account_id = {a['invoice']}.account_id\n"
        f")\n"
        f"ORDER BY {a['invoice']}.account_id ASC, {a['invoice']}.subtotal DESC, {a['invoice']}.invoice_no ASC;"
    )
    tasks.append(RawTaskSpec("correlated_subquery", "query", "hard", q, "account_id, invoice_no, issued_date, subtotal", "Compare strictly greater than per-account average.", sql, True))

    # 8. exists_antijoin
    q = f"Return all accounts in `{t['account']}` that have at least one invoice (`EXISTS`) AND have NO unresolved disputes (`resolved_date IS NULL` in `{t['dispute']}`) (`NOT EXISTS`). Return account_id, account_name, and segment ordered by account_id ascending."
    sql = (
        f"SELECT {a['account']}.account_id, {a['account']}.account_name, {a['account']}.segment\n"
        f"FROM {t['account']} AS {a['account']}\n"
        f"WHERE EXISTS (\n"
        f"  SELECT 1 FROM {t['invoice']} AS inv_chk WHERE inv_chk.account_id = {a['account']}.account_id\n"
        f") AND NOT EXISTS (\n"
        f"  SELECT 1 FROM {t['invoice']} AS inv_d\n"
        f"  JOIN {t['dispute']} AS open_d ON open_d.invoice_id = inv_d.invoice_id\n"
        f"  WHERE inv_d.account_id = {a['account']}.account_id AND open_d.resolved_date IS NULL\n"
        f")\n"
        f"ORDER BY {a['account']}.account_id ASC;"
    )
    tasks.append(RawTaskSpec("exists_antijoin", "query", "hard", q, "account_id, account_name, segment", "Use EXISTS and NOT EXISTS.", sql, True))

    # 9. set_ops
    if vid % 2 == 0:
        q = f"Using `EXCEPT`, return `invoice_id` values that have a dispute in `{t['dispute']}` EXCEPT those that received a credit memo in `{t['credit']}`. Order by `invoice_id` ascending."
        sql = f"SELECT invoice_id FROM {t['dispute']}\nEXCEPT\nSELECT invoice_id FROM {t['credit']}\nORDER BY invoice_id ASC;"
    else:
        q = f"Using `UNION`, return distinct `invoice_id` values that either received a credit memo in `{t['credit']}` OR have an unresolved dispute (`resolved_date IS NULL`) in `{t['dispute']}`. Order by `invoice_id` ascending."
        sql = f"SELECT invoice_id FROM {t['credit']}\nUNION\nSELECT invoice_id FROM {t['dispute']} WHERE resolved_date IS NULL\nORDER BY invoice_id ASC;"
    tasks.append(RawTaskSpec("set_ops", "query", "medium", q, "invoice_id", "Use SQL set operations.", sql, True))

    # 10. date_strftime_rollup
    q = f"Group non-void invoices from `{t['invoice']}` by `strftime('%Y-%m', issued_date)` for invoices issued between `'2024-01-01'` and `'2024-12-31'`. Return billing_month, invoice_cnt, and rounded sum of `subtotal + COALESCE(tax_amount, 0)` (2 decimals). Order by billing_month ascending."
    sql = (
        f"SELECT strftime('%Y-%m', {a['invoice']}.issued_date) AS billing_month, "
        f"COUNT(*) AS invoice_cnt, "
        f"ROUND(SUM({a['invoice']}.subtotal + COALESCE({a['invoice']}.tax_amount, 0)), 2) AS gross_total\n"
        f"FROM {t['invoice']} AS {a['invoice']}\n"
        f"WHERE {a['invoice']}.status <> 'void' AND {a['invoice']}.issued_date BETWEEN '2024-01-01' AND '2024-12-31'\n"
        f"GROUP BY strftime('%Y-%m', {a['invoice']}.issued_date)\n"
        f"ORDER BY billing_month ASC;"
    )
    tasks.append(RawTaskSpec("date_strftime_rollup", "query", "medium", q, "billing_month, invoice_cnt, gross_total", "Handle NULL tax_amount with COALESCE.", sql, True))

    # 11. top_n_per_group
    q = f"Return the top 2 largest non-void invoices by `subtotal` (tie-break by `invoice_no` ascending) within each account `segment`. Return segment, account_name, invoice_no, subtotal, and seg_rank ordered by segment ascending, seg_rank ascending."
    sql = (
        f"WITH seg_ranked AS (\n"
        f"  SELECT {a['account']}.segment, {a['account']}.account_name, {a['invoice']}.invoice_no, {a['invoice']}.subtotal, "
        f"ROW_NUMBER() OVER (PARTITION BY {a['account']}.segment ORDER BY {a['invoice']}.subtotal DESC, {a['invoice']}.invoice_no ASC) AS seg_rank\n"
        f"  FROM {t['invoice']} AS {a['invoice']}\n"
        f"  JOIN {t['account']} AS {a['account']} ON {a['account']}.account_id = {a['invoice']}.account_id\n"
        f"  WHERE {a['invoice']}.status <> 'void'\n"
        f")\n"
        f"SELECT segment, account_name, invoice_no, subtotal, seg_rank\n"
        f"FROM seg_ranked\n"
        f"WHERE seg_rank <= 2\n"
        f"ORDER BY segment ASC, seg_rank ASC;"
    )
    tasks.append(RawTaskSpec("top_n_per_group", "query", "hard", q, "segment, account_name, invoice_no, subtotal, seg_rank", "Use CTE + ROW_NUMBER().", sql, True))

    # 12. recursive_cte
    q = f"Using a `WITH RECURSIVE` CTE over `{t['plan']}` (`parent_plan_id`), walk the plan upgrade hierarchy from root plans (`parent_plan_id IS NULL`) down to every descendant plan, tracking `tier_depth` (0 for root) and cumulative `base_rate` along the path. Return plan_id, plan_name, tier_depth, and rounded path_rate_sum (2 decimals) ordered by tier_depth ascending, plan_id ascending."
    sql = (
        f"WITH RECURSIVE plan_chain AS (\n"
        f"  SELECT plan_id, plan_name, 0 AS tier_depth, base_rate AS path_rate_sum\n"
        f"  FROM {t['plan']}\n"
        f"  WHERE parent_plan_id IS NULL\n"
        f"  UNION ALL\n"
        f"  SELECT nxt.plan_id, nxt.plan_name, pc.tier_depth + 1, pc.path_rate_sum + nxt.base_rate\n"
        f"  FROM {t['plan']} AS nxt\n"
        f"  JOIN plan_chain AS pc ON nxt.parent_plan_id = pc.plan_id\n"
        f")\n"
        f"SELECT plan_id, plan_name, tier_depth, ROUND(path_rate_sum, 2) AS path_rate_sum\n"
        f"FROM plan_chain\n"
        f"ORDER BY tier_depth ASC, plan_id ASC;"
    )
    tasks.append(RawTaskSpec("recursive_cte", "query", "hard", q, "plan_id, plan_name, tier_depth, path_rate_sum", "Walk parent_plan_id recursively.", sql, True))

    # 13. json_text_analytics
    q = f"Extract `$.{jkey}` from `{t['invoice']}.meta_json` (using `'missing'` when NULL) and summarize non-void invoices by that value: return tag, invoice_count, autopay_count (where `json_extract(meta_json, '$.autopay') = 1`), and rounded total subtotal (2 decimals). Order by tag ascending."
    sql = (
        f"SELECT COALESCE(json_extract({a['invoice']}.meta_json, '$.{jkey}'), 'missing') AS tag, "
        f"COUNT(*) AS invoice_count, "
        f"SUM(CASE WHEN json_extract({a['invoice']}.meta_json, '$.autopay') = 1 THEN 1 ELSE 0 END) AS autopay_count, "
        f"ROUND(SUM({a['invoice']}.subtotal), 2) AS total_subtotal\n"
        f"FROM {t['invoice']} AS {a['invoice']}\n"
        f"WHERE {a['invoice']}.status <> 'void'\n"
        f"GROUP BY COALESCE(json_extract({a['invoice']}.meta_json, '$.{jkey}'), 'missing')\n"
        f"ORDER BY tag ASC;"
    )
    tasks.append(RawTaskSpec("json_text_analytics", "query", "hard", q, "tag, invoice_count, autopay_count, total_subtotal", "Handle NULL meta_json rows cleanly.", sql, True))

    # 14. upsert_returning
    q = (
        f"Upsert all rows from `{t['staging']}` into `{t['invoice']}` on `invoice_no`. "
        f"Insert new rows directly. On conflict on `invoice_no`, add `excluded.subtotal` to existing `subtotal`, set `tax_amount = COALESCE(excluded.tax_amount, {t['invoice']}.tax_amount)`, and update `status = excluded.status`. "
        f"Return `invoice_no, status, ROUND(subtotal, 2)` via `RETURNING`."
    )
    sql = (
        f"INSERT INTO {t['invoice']} (account_id, invoice_no, issued_date, due_date, subtotal, tax_amount, status, meta_json)\n"
        f"SELECT account_id, invoice_no, issued_date, due_date, subtotal, tax_amount, status, meta_json\n"
        f"FROM {t['staging']} WHERE 1\n"
        f"ON CONFLICT(invoice_no) DO UPDATE SET\n"
        f"  subtotal = {t['invoice']}.subtotal + excluded.subtotal,\n"
        f"  tax_amount = COALESCE(excluded.tax_amount, {t['invoice']}.tax_amount),\n"
        f"  status = excluded.status\n"
        f"RETURNING invoice_no, status, ROUND(subtotal, 2);"
    )
    vsql = f"SELECT invoice_no, status, ROUND(subtotal, 2), tax_amount FROM {t['invoice']} WHERE invoice_no IN ('INV-24-0001','INV-24-0003','INV-25-9001','INV-25-9002') ORDER BY invoice_no;"
    tasks.append(RawTaskSpec("upsert_returning", "upsert", "hard", q, "invoice_no, status, subtotal", "Use ON CONFLICT(invoice_no) DO UPDATE ... RETURNING.", sql, False, include_staging=True, verify_sql=vsql, expect_returning=True))

    # 15. trigger_audit
    trig = f"trg_{d.name[:12]}_inv_audit"
    q = f"Create an SQLite `AFTER UPDATE` trigger `{trig}` on `{t['invoice']}` firing ONLY WHEN `OLD.status IS NOT NEW.status OR OLD.subtotal != NEW.subtotal`. Insert `(NEW.invoice_id, OLD.status, NEW.status, ROUND(NEW.subtotal - OLD.subtotal, 2))` into `{t['audit']}`."
    sql = (
        f"CREATE TRIGGER {trig}\n"
        f"AFTER UPDATE ON {t['invoice']}\n"
        f"FOR EACH ROW\n"
        f"WHEN OLD.status IS NOT NEW.status OR OLD.subtotal != NEW.subtotal\n"
        f"BEGIN\n"
        f"  INSERT INTO {t['audit']} (invoice_id, old_status, new_status, subtotal_delta)\n"
        f"  VALUES (NEW.invoice_id, OLD.status, NEW.status, ROUND(NEW.subtotal - OLD.subtotal, 2));\n"
        f"END;"
    )
    post1 = f"UPDATE {t['invoice']} SET status='paid', subtotal=subtotal+50.0 WHERE invoice_id=3;\nUPDATE {t['invoice']} SET due_date=due_date WHERE invoice_id=4;\nUPDATE {t['invoice']} SET subtotal=subtotal-25.5 WHERE invoice_id=5;"
    post2 = f"UPDATE {t['invoice']} SET status='overdue', subtotal=subtotal+120.0 WHERE invoice_id=2;\nUPDATE {t['invoice']} SET status=status, subtotal=subtotal WHERE invoice_id=1;\nUPDATE {t['invoice']} SET status='void' WHERE invoice_id=7;"
    vsql = f"SELECT invoice_id, old_status, new_status, subtotal_delta FROM {t['audit']} ORDER BY audit_id ASC;"
    tasks.append(RawTaskSpec("trigger_audit", "trigger", "hard", q, "trigger DDL", "Ignore no-op updates.", sql, True, include_audit=True, verify_sql=vsql, db1_post_action_sql=post1, db2_post_action_sql=post2))

    # 16. ratio_nullsafe
    q = f"For every non-void invoice in `{t['invoice']}`, compute the payment collection percentage `COALESCE(ROUND(100.0 * total_paid / NULLIF(subtotal, 0), 2), 0.0)` (handling zero subtotal and zero payments cleanly). Return invoice_no, subtotal, rounded total_paid (2 decimals), and collected_pct ordered by invoice_id ascending."
    sql = (
        f"SELECT {a['invoice']}.invoice_no, {a['invoice']}.subtotal, "
        f"ROUND(COALESCE(SUM({a['payment']}.paid_amount), 0.0), 2) AS total_paid, "
        f"COALESCE(ROUND(100.0 * COALESCE(SUM({a['payment']}.paid_amount), 0.0) / NULLIF({a['invoice']}.subtotal, 0), 2), 0.0) AS collected_pct\n"
        f"FROM {t['invoice']} AS {a['invoice']}\n"
        f"LEFT JOIN {t['payment']} AS {a['payment']} ON {a['payment']}.invoice_id = {a['invoice']}.invoice_id\n"
        f"WHERE {a['invoice']}.status <> 'void'\n"
        f"GROUP BY {a['invoice']}.invoice_id, {a['invoice']}.invoice_no, {a['invoice']}.subtotal\n"
        f"ORDER BY {a['invoice']}.invoice_id ASC;"
    )
    tasks.append(RawTaskSpec("ratio_nullsafe", "query", "hard", q, "invoice_no, subtotal, total_paid, collected_pct", "Use NULLIF(subtotal, 0) so zero-subtotal invoices return 0.0 instead of NULL/error.", sql, True))

    return tasks


def _graph_dispatch_tasks(d: DomainSpec) -> list[RawTaskSpec]:
    t, a, v = d.tables, d.aliases, d.vocab
    vid = d.variant_id
    jkey = str(v["json_key"])
    tasks: list[RawTaskSpec] = []

    # 1. multi_hop_join (includes dual self-join on hub for origin & destination!)
    q = f"Join `{t['dispatch']}`, `{t['corridor']}`, `{t['vehicle']}`, and `{t['hub']}` twice (for origin and destination hub names) for dispatches where `actual_mins` is not NULL and exceeds `standard_mins`. Return dispatch_code, fleet_code, origin_hub, dest_hub, and excess_mins (`actual_mins - standard_mins`), ordered by excess_mins descending, dispatch_code ascending."
    sql = (
        f"SELECT {a['dispatch']}.dispatch_code, {a['vehicle']}.fleet_code, "
        f"orig_hub.hub_name AS origin_hub, dest_hub.hub_name AS dest_hub, "
        f"({a['dispatch']}.actual_mins - {a['corridor']}.standard_mins) AS excess_mins\n"
        f"FROM {t['dispatch']} AS {a['dispatch']}\n"
        f"INNER JOIN {t['corridor']} AS {a['corridor']} ON {a['corridor']}.corridor_id = {a['dispatch']}.corridor_id\n"
        f"INNER JOIN {t['vehicle']} AS {a['vehicle']} ON {a['vehicle']}.vehicle_id = {a['dispatch']}.vehicle_id\n"
        f"INNER JOIN {t['hub']} AS orig_hub ON orig_hub.hub_id = {a['corridor']}.origin_hub_id\n"
        f"INNER JOIN {t['hub']} AS dest_hub ON dest_hub.hub_id = {a['corridor']}.dest_hub_id\n"
        f"WHERE {a['dispatch']}.actual_mins IS NOT NULL AND {a['dispatch']}.actual_mins > {a['corridor']}.standard_mins\n"
        f"ORDER BY excess_mins DESC, {a['dispatch']}.dispatch_code ASC;"
    )
    tasks.append(RawTaskSpec("multi_hop_join", "query", "medium", q, "dispatch_code, fleet_code, origin_hub, dest_hub, excess_mins", "Join hub twice for origin and destination.", sql, True))

    # 2. left_join_null
    q = f"For EVERY corridor in `{t['corridor']}`, report corridor_id, origin_hub_id, dest_hub_id, total dispatch count, and total delay minutes from `{t['alert']}` (0 if none). Order by corridor_id ascending."
    sql = (
        f"SELECT {a['corridor']}.corridor_id, {a['corridor']}.origin_hub_id, {a['corridor']}.dest_hub_id, "
        f"COUNT(DISTINCT {a['dispatch']}.dispatch_id) AS dispatch_cnt, "
        f"COALESCE(SUM({a['alert']}.delay_mins), 0) AS total_delay_mins\n"
        f"FROM {t['corridor']} AS {a['corridor']}\n"
        f"LEFT JOIN {t['dispatch']} AS {a['dispatch']} ON {a['dispatch']}.corridor_id = {a['corridor']}.corridor_id\n"
        f"LEFT JOIN {t['alert']} AS {a['alert']} ON {a['alert']}.dispatch_id = {a['dispatch']}.dispatch_id\n"
        f"GROUP BY {a['corridor']}.corridor_id, {a['corridor']}.origin_hub_id, {a['corridor']}.dest_hub_id\n"
        f"ORDER BY {a['corridor']}.corridor_id ASC;"
    )
    tasks.append(RawTaskSpec("left_join_null", "query", "medium", q, "corridor_id, origin_hub_id, dest_hub_id, dispatch_cnt, total_delay_mins", "Keep corridors with zero dispatches.", sql, True))

    # 3. cte_pipeline
    q = f"Using CTEs, compute per-dispatch total dwell minutes from `{t['checkpoint']}` (0 if none) and total alert delay minutes from `{t['alert']}` (0 if none). Return dispatch_code, service_type, dwell_total, and alert_delay for dispatches where `dwell_total + alert_delay >= 25`, ordered by `(dwell_total + alert_delay)` descending, dispatch_code ascending."
    sql = (
        f"WITH dwell_agg AS (\n"
        f"  SELECT dispatch_id, COALESCE(SUM(dwell_mins), 0) AS dwell_total FROM {t['checkpoint']} GROUP BY dispatch_id\n"
        f"),\n"
        f"alert_agg AS (\n"
        f"  SELECT dispatch_id, COALESCE(SUM(delay_mins), 0) AS alert_delay FROM {t['alert']} GROUP BY dispatch_id\n"
        f")\n"
        f"SELECT {a['dispatch']}.dispatch_code, {a['dispatch']}.service_type, "
        f"COALESCE(dwell_agg.dwell_total, 0) AS dwell_total, COALESCE(alert_agg.alert_delay, 0) AS alert_delay\n"
        f"FROM {t['dispatch']} AS {a['dispatch']}\n"
        f"LEFT JOIN dwell_agg ON dwell_agg.dispatch_id = {a['dispatch']}.dispatch_id\n"
        f"LEFT JOIN alert_agg ON alert_agg.dispatch_id = {a['dispatch']}.dispatch_id\n"
        f"WHERE COALESCE(dwell_agg.dwell_total, 0) + COALESCE(alert_agg.alert_delay, 0) >= 25\n"
        f"ORDER BY (COALESCE(dwell_agg.dwell_total, 0) + COALESCE(alert_agg.alert_delay, 0)) DESC, {a['dispatch']}.dispatch_code ASC;"
    )
    tasks.append(RawTaskSpec("cte_pipeline", "query", "hard", q, "dispatch_code, service_type, dwell_total, alert_delay", "Avoid join multiplication between checkpoints and alerts.", sql, True))

    # 4. window_rank
    rfn = ["DENSE_RANK()", "RANK()", "ROW_NUMBER()", "DENSE_RANK()", "RANK()"][vid]
    tie = f", {a['dispatch']}.dispatch_code ASC" if rfn == "ROW_NUMBER()" else ""
    q = f"Within each `service_type`, rank dispatches with non-NULL `actual_mins` from fastest to slowest (`actual_mins` ascending) using `{rfn}`" + (" (breaking ties by `dispatch_code` ascending)" if tie else "") + ". Return service_type, dispatch_code, actual_mins, and speed_rank ordered by service_type ascending, speed_rank ascending, dispatch_code ascending."
    sql = (
        f"SELECT {a['dispatch']}.service_type, {a['dispatch']}.dispatch_code, {a['dispatch']}.actual_mins, "
        f"{rfn} OVER (PARTITION BY {a['dispatch']}.service_type ORDER BY {a['dispatch']}.actual_mins ASC{tie}) AS speed_rank\n"
        f"FROM {t['dispatch']} AS {a['dispatch']}\n"
        f"WHERE {a['dispatch']}.actual_mins IS NOT NULL\n"
        f"ORDER BY {a['dispatch']}.service_type ASC, speed_rank ASC, {a['dispatch']}.dispatch_code ASC;"
    )
    tasks.append(RawTaskSpec("window_rank", "query", "hard", q, "service_type, dispatch_code, actual_mins, speed_rank", "Filter out NULL actual_mins before ranking.", sql, True))

    # 5. window_lag_running
    q = f"For dispatches with non-NULL `payload_units`, compute per-vehicle cumulative `payload_units` ordered by `depart_date` ascending, `dispatch_id` ascending, plus the prior dispatch's `payload_units` on the same vehicle (NULL if first). Return vehicle_id, depart_date, dispatch_code, payload_units, prev_payload, and rounded cum_payload (2 decimals). Sort by vehicle_id, depart_date, dispatch_id."
    sql = (
        f"SELECT {a['dispatch']}.vehicle_id, {a['dispatch']}.depart_date, {a['dispatch']}.dispatch_code, {a['dispatch']}.payload_units, "
        f"LAG({a['dispatch']}.payload_units) OVER (PARTITION BY {a['dispatch']}.vehicle_id ORDER BY {a['dispatch']}.depart_date ASC, {a['dispatch']}.dispatch_id ASC) AS prev_payload, "
        f"ROUND(SUM({a['dispatch']}.payload_units) OVER (PARTITION BY {a['dispatch']}.vehicle_id ORDER BY {a['dispatch']}.depart_date ASC, {a['dispatch']}.dispatch_id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cum_payload\n"
        f"FROM {t['dispatch']} AS {a['dispatch']}\n"
        f"WHERE {a['dispatch']}.payload_units IS NOT NULL\n"
        f"ORDER BY {a['dispatch']}.vehicle_id ASC, {a['dispatch']}.depart_date ASC, {a['dispatch']}.dispatch_id ASC;"
    )
    tasks.append(RawTaskSpec("window_lag_running", "query", "hard", q, "vehicle_id, depart_date, dispatch_code, payload_units, prev_payload, cum_payload", "Exclude NULL payload_units before windowing.", sql, True))

    # 6. having_cond_agg
    q = f"Group `{t['dispatch']}` by `service_type` and keep service types with at least 3 dispatches. Return service_type, total_runs, delayed_runs (where `status = 'delayed'`), and rounded average non-NULL `actual_mins` (2 decimals). Order by service_type ascending."
    sql = (
        f"SELECT {a['dispatch']}.service_type, COUNT(*) AS total_runs, "
        f"SUM(CASE WHEN {a['dispatch']}.status = 'delayed' THEN 1 ELSE 0 END) AS delayed_runs, "
        f"ROUND(AVG({a['dispatch']}.actual_mins), 2) AS avg_actual_mins\n"
        f"FROM {t['dispatch']} AS {a['dispatch']}\n"
        f"GROUP BY {a['dispatch']}.service_type\n"
        f"HAVING COUNT(*) >= 3\n"
        f"ORDER BY {a['dispatch']}.service_type ASC;"
    )
    tasks.append(RawTaskSpec("having_cond_agg", "query", "medium", q, "service_type, total_runs, delayed_runs, avg_actual_mins", "Use HAVING COUNT(*) >= 3.", sql, True))

    # 7. correlated_subquery
    q = f"Find dispatches in `{t['dispatch']}` where `payload_units` is not NULL and strictly exceeds the average `payload_units` for the same `corridor_id`, joining `{t['vehicle']}` for `fleet_code`. Return corridor_id, fleet_code, dispatch_code, depart_date, and payload_units ordered by corridor_id ascending, payload_units descending, dispatch_code ascending."
    sql = (
        f"SELECT {a['dispatch']}.corridor_id, {a['vehicle']}.fleet_code, {a['dispatch']}.dispatch_code, "
        f"{a['dispatch']}.depart_date, {a['dispatch']}.payload_units\n"
        f"FROM {t['dispatch']} AS {a['dispatch']}\n"
        f"JOIN {t['vehicle']} AS {a['vehicle']} ON {a['vehicle']}.vehicle_id = {a['dispatch']}.vehicle_id\n"
        f"WHERE {a['dispatch']}.payload_units IS NOT NULL AND {a['dispatch']}.payload_units > (\n"
        f"  SELECT AVG(peer_d.payload_units) FROM {t['dispatch']} AS peer_d WHERE peer_d.corridor_id = {a['dispatch']}.corridor_id\n"
        f")\n"
        f"ORDER BY {a['dispatch']}.corridor_id ASC, {a['dispatch']}.payload_units DESC, {a['dispatch']}.dispatch_code ASC;"
    )
    tasks.append(RawTaskSpec("correlated_subquery", "query", "hard", q, "corridor_id, fleet_code, dispatch_code, depart_date, payload_units", "Filter NULL payload_units.", sql, True))

    # 8. exists_antijoin
    q = f"Using `NOT EXISTS`, return all vehicles in `{t['vehicle']}` that have NEVER been assigned to a `'cancelled'` dispatch in `{t['dispatch']}` (including idle vehicles). Return vehicle_id, fleet_code, and vehicle_class ordered by vehicle_id ascending."
    sql = (
        f"SELECT {a['vehicle']}.vehicle_id, {a['vehicle']}.fleet_code, {a['vehicle']}.vehicle_class\n"
        f"FROM {t['vehicle']} AS {a['vehicle']}\n"
        f"WHERE NOT EXISTS (\n"
        f"  SELECT 1 FROM {t['dispatch']} AS canc_d WHERE canc_d.vehicle_id = {a['vehicle']}.vehicle_id AND canc_d.status = 'cancelled'\n"
        f")\n"
        f"ORDER BY {a['vehicle']}.vehicle_id ASC;"
    )
    tasks.append(RawTaskSpec("exists_antijoin", "query", "hard", q, "vehicle_id, fleet_code, vehicle_class", "Include vehicles with zero dispatches.", sql, True))

    # 9. set_ops
    if vid % 2 == 0:
        q = f"Using `EXCEPT`, return `dispatch_id` values that have at least one checkpoint in `{t['checkpoint']}` with `dwell_mins IS NOT NULL` EXCEPT those that have an alert in `{t['alert']}`. Order by `dispatch_id` ascending."
        sql = f"SELECT dispatch_id FROM {t['checkpoint']} WHERE dwell_mins IS NOT NULL\nEXCEPT\nSELECT dispatch_id FROM {t['alert']}\nORDER BY dispatch_id ASC;"
    else:
        q = f"Using `INTERSECT`, return `dispatch_id` values that appear in both `{t['checkpoint']}` and `{t['alert']}`. Order by `dispatch_id` ascending."
        sql = f"SELECT dispatch_id FROM {t['checkpoint']}\nINTERSECT\nSELECT dispatch_id FROM {t['alert']}\nORDER BY dispatch_id ASC;"
    tasks.append(RawTaskSpec("set_ops", "query", "medium", q, "dispatch_id", "Use SQL set operations.", sql, True))

    # 10. date_strftime_rollup
    q = f"Roll up `{t['dispatch']}` by `strftime('%Y-%m', depart_date)` for departures in 2024. Return dep_month, run_count, and rounded total `COALESCE(payload_units, 0)` (2 decimals). Order by dep_month ascending."
    sql = (
        f"SELECT strftime('%Y-%m', {a['dispatch']}.depart_date) AS dep_month, "
        f"COUNT(*) AS run_count, ROUND(SUM(COALESCE({a['dispatch']}.payload_units, 0)), 2) AS total_payload\n"
        f"FROM {t['dispatch']} AS {a['dispatch']}\n"
        f"WHERE strftime('%Y', {a['dispatch']}.depart_date) = '2024'\n"
        f"GROUP BY strftime('%Y-%m', {a['dispatch']}.depart_date)\n"
        f"ORDER BY dep_month ASC;"
    )
    tasks.append(RawTaskSpec("date_strftime_rollup", "query", "medium", q, "dep_month, run_count, total_payload", "Filter to year 2024.", sql, True))

    # 11. top_n_per_group
    q = f"Find the top 2 dispatches by `payload_units` descending (tie-break by `dispatch_code` ascending) per origin hub `zone` (excluding NULL `payload_units`). Return zone, dispatch_code, payload_units, and zone_rank ordered by zone ascending, zone_rank ascending."
    sql = (
        f"WITH zoned_runs AS (\n"
        f"  SELECT orig_h.zone, {a['dispatch']}.dispatch_code, {a['dispatch']}.payload_units, "
        f"ROW_NUMBER() OVER (PARTITION BY orig_h.zone ORDER BY {a['dispatch']}.payload_units DESC, {a['dispatch']}.dispatch_code ASC) AS zone_rank\n"
        f"  FROM {t['dispatch']} AS {a['dispatch']}\n"
        f"  JOIN {t['corridor']} AS {a['corridor']} ON {a['corridor']}.corridor_id = {a['dispatch']}.corridor_id\n"
        f"  JOIN {t['hub']} AS orig_h ON orig_h.hub_id = {a['corridor']}.origin_hub_id\n"
        f"  WHERE {a['dispatch']}.payload_units IS NOT NULL\n"
        f")\n"
        f"SELECT zone, dispatch_code, payload_units, zone_rank\n"
        f"FROM zoned_runs\n"
        f"WHERE zone_rank <= 2\n"
        f"ORDER BY zone ASC, zone_rank ASC;"
    )
    tasks.append(RawTaskSpec("top_n_per_group", "query", "hard", q, "zone, dispatch_code, payload_units, zone_rank", "Join through corridor to origin hub.", sql, True))

    # 12. recursive_cte
    q = f"Using a `WITH RECURSIVE` CTE over `{t['hub']}` (`parent_hub_id`), build the full path string from the root hub (`parent_hub_id IS NULL`) to each hub separated by `' > '` (e.g. `'Root > Child'`), tracking `depth` (0 for root) and cumulative `capacity_slots` along the path. Return hub_id, hub_name, depth, cum_capacity, and hub_path ordered by depth ascending, hub_id ascending."
    sql = (
        f"WITH RECURSIVE hub_tree AS (\n"
        f"  SELECT hub_id, hub_name, 0 AS depth, capacity_slots AS cum_capacity, hub_name AS hub_path\n"
        f"  FROM {t['hub']}\n"
        f"  WHERE parent_hub_id IS NULL\n"
        f"  UNION ALL\n"
        f"  SELECT sub_hub.hub_id, sub_hub.hub_name, ht.depth + 1, ht.cum_capacity + sub_hub.capacity_slots, ht.hub_path || ' > ' || sub_hub.hub_name\n"
        f"  FROM {t['hub']} AS sub_hub\n"
        f"  JOIN hub_tree AS ht ON sub_hub.parent_hub_id = ht.hub_id\n"
        f")\n"
        f"SELECT hub_id, hub_name, depth, cum_capacity, hub_path\n"
        f"FROM hub_tree\n"
        f"ORDER BY depth ASC, hub_id ASC;"
    )
    tasks.append(RawTaskSpec("recursive_cte", "query", "hard", q, "hub_id, hub_name, depth, cum_capacity, hub_path", "Concatenate hub names with ' > '.", sql, True))

    # 13. json_text_analytics
    q = f"Using `json_extract` on `{t['dispatch']}.meta_json`, group by `COALESCE(json_extract(meta_json, '$.{jkey}'), 'unspecified')` and return tag, dispatch_cnt, and high_priority_cnt (where `json_extract(meta_json, '$.priority_tier') >= 2`). Order by tag ascending."
    sql = (
        f"SELECT COALESCE(json_extract({a['dispatch']}.meta_json, '$.{jkey}'), 'unspecified') AS tag, "
        f"COUNT(*) AS dispatch_cnt, "
        f"SUM(CASE WHEN json_extract({a['dispatch']}.meta_json, '$.priority_tier') >= 2 THEN 1 ELSE 0 END) AS high_priority_cnt\n"
        f"FROM {t['dispatch']} AS {a['dispatch']}\n"
        f"GROUP BY COALESCE(json_extract({a['dispatch']}.meta_json, '$.{jkey}'), 'unspecified')\n"
        f"ORDER BY tag ASC;"
    )
    tasks.append(RawTaskSpec("json_text_analytics", "query", "hard", q, "tag, dispatch_cnt, high_priority_cnt", "Use COALESCE for NULL meta_json.", sql, True))

    # 14. upsert_returning
    q = (
        f"Merge `{t['staging']}` into `{t['dispatch']}` on `dispatch_code`. Insert new dispatches directly. "
        f"On conflict on `dispatch_code`, update `actual_mins = COALESCE(excluded.actual_mins, {t['dispatch']}.actual_mins)`, add `COALESCE(excluded.payload_units, 0)` to `COALESCE({t['dispatch']}.payload_units, 0)`, and set `status = excluded.status`. "
        f"Use `RETURNING dispatch_code, status, actual_mins`."
    )
    sql = (
        f"INSERT INTO {t['dispatch']} (dispatch_code, corridor_id, vehicle_id, service_type, depart_date, actual_mins, payload_units, status, meta_json)\n"
        f"SELECT dispatch_code, corridor_id, vehicle_id, service_type, depart_date, actual_mins, payload_units, status, meta_json\n"
        f"FROM {t['staging']} WHERE 1\n"
        f"ON CONFLICT(dispatch_code) DO UPDATE SET\n"
        f"  actual_mins = COALESCE(excluded.actual_mins, {t['dispatch']}.actual_mins),\n"
        f"  payload_units = COALESCE({t['dispatch']}.payload_units, 0) + COALESCE(excluded.payload_units, 0),\n"
        f"  status = excluded.status\n"
        f"RETURNING dispatch_code, status, actual_mins;"
    )
    vsql = f"SELECT dispatch_code, status, actual_mins, ROUND(COALESCE(payload_units, 0), 1) FROM {t['dispatch']} WHERE dispatch_code IN ('DSP-24-001','DSP-24-003','DSP-25-901','DSP-25-902') ORDER BY dispatch_code;"
    tasks.append(RawTaskSpec("upsert_returning", "upsert", "hard", q, "dispatch_code, status, actual_mins", "Use SQLite ON CONFLICT(dispatch_code) DO UPDATE ... RETURNING.", sql, False, include_staging=True, verify_sql=vsql, expect_returning=True))

    # 15. trigger_audit
    trig = f"trg_{d.name[:12]}_dsp_audit"
    q = f"Create an SQLite `AFTER UPDATE` trigger `{trig}` on `{t['dispatch']}` firing ONLY WHEN `OLD.status IS NOT NEW.status OR COALESCE(OLD.actual_mins, 0) != COALESCE(NEW.actual_mins, 0)`. Insert `(NEW.dispatch_id, OLD.status, NEW.status, COALESCE(NEW.actual_mins, 0) - COALESCE(OLD.actual_mins, 0))` into `{t['audit']}`."
    sql = (
        f"CREATE TRIGGER {trig}\n"
        f"AFTER UPDATE ON {t['dispatch']}\n"
        f"FOR EACH ROW\n"
        f"WHEN OLD.status IS NOT NEW.status OR COALESCE(OLD.actual_mins, 0) != COALESCE(NEW.actual_mins, 0)\n"
        f"BEGIN\n"
        f"  INSERT INTO {t['audit']} (dispatch_id, old_status, new_status, mins_delta)\n"
        f"  VALUES (NEW.dispatch_id, OLD.status, NEW.status, COALESCE(NEW.actual_mins, 0) - COALESCE(OLD.actual_mins, 0));\n"
        f"END;"
    )
    post1 = f"UPDATE {t['dispatch']} SET status='arrived', actual_mins=COALESCE(actual_mins, 100)+15 WHERE dispatch_id=2;\nUPDATE {t['dispatch']} SET service_type=service_type WHERE dispatch_id=3;\nUPDATE {t['dispatch']} SET status='delayed' WHERE dispatch_id=5;"
    post2 = f"UPDATE {t['dispatch']} SET status='arrived', actual_mins=142 WHERE dispatch_id=4;\nUPDATE {t['dispatch']} SET status=status WHERE dispatch_id=1;\nUPDATE {t['dispatch']} SET actual_mins=COALESCE(actual_mins, 90)+20 WHERE dispatch_id=6;"
    vsql = f"SELECT dispatch_id, old_status, new_status, mins_delta FROM {t['audit']} ORDER BY audit_id ASC;"
    tasks.append(RawTaskSpec("trigger_audit", "trigger", "hard", q, "trigger DDL", "Handle NULL actual_mins with COALESCE.", sql, True, include_audit=True, verify_sql=vsql, db1_post_action_sql=post1, db2_post_action_sql=post2))

    # 16. ratio_nullsafe
    q = f"For every corridor in `{t['corridor']}`, compute the on-time percentage among dispatches with non-NULL `actual_mins` (`actual_mins <= standard_mins`), returning `0.0` when a corridor has zero non-NULL dispatches. Return corridor_id, measured_runs, and on_time_pct (rounded to 2 decimals) ordered by corridor_id ascending."
    sql = (
        f"SELECT {a['corridor']}.corridor_id, "
        f"COUNT({a['dispatch']}.actual_mins) AS measured_runs, "
        f"COALESCE(ROUND(100.0 * SUM(CASE WHEN {a['dispatch']}.actual_mins <= {a['corridor']}.standard_mins THEN 1 ELSE 0 END) / NULLIF(COUNT({a['dispatch']}.actual_mins), 0), 2), 0.0) AS on_time_pct\n"
        f"FROM {t['corridor']} AS {a['corridor']}\n"
        f"LEFT JOIN {t['dispatch']} AS {a['dispatch']} ON {a['dispatch']}.corridor_id = {a['corridor']}.corridor_id\n"
        f"GROUP BY {a['corridor']}.corridor_id, {a['corridor']}.standard_mins\n"
        f"ORDER BY {a['corridor']}.corridor_id ASC;"
    )
    tasks.append(RawTaskSpec("ratio_nullsafe", "query", "hard", q, "corridor_id, measured_runs, on_time_pct", "Use COUNT(actual_mins) and NULLIF(..., 0).", sql, True))

    return tasks


def _clinical_experiment_tasks(d: DomainSpec) -> list[RawTaskSpec]:
    t, a, v = d.tables, d.aliases, d.vocab
    vid = d.variant_id
    jkey = str(v["json_key"])
    tasks: list[RawTaskSpec] = []

    # 1. multi_hop_join
    q = f"Join `{t['study']}`, `{t['center']}`, `{t['subject']}`, `{t['visit']}`, and `{t['assay']}` for completed visits (`completed = 1`) where `measured_val` is not NULL and strictly exceeds `ref_upper`. Return protocol_code, center_name, subject_code, assay_type, and rounded excess (`measured_val - ref_upper`, 2 decimals), ordered by excess descending, assay_code ascending."
    sql = (
        f"SELECT {a['study']}.protocol_code, {a['center']}.center_name, {a['subject']}.subject_code, "
        f"{a['assay']}.assay_type, ROUND({a['assay']}.measured_val - {a['assay']}.ref_upper, 2) AS excess_val\n"
        f"FROM {t['assay']} AS {a['assay']}\n"
        f"INNER JOIN {t['visit']} AS {a['visit']} ON {a['visit']}.visit_id = {a['assay']}.visit_id\n"
        f"INNER JOIN {t['subject']} AS {a['subject']} ON {a['subject']}.subject_id = {a['visit']}.subject_id\n"
        f"INNER JOIN {t['study']} AS {a['study']} ON {a['study']}.study_id = {a['subject']}.study_id\n"
        f"INNER JOIN {t['center']} AS {a['center']} ON {a['center']}.center_id = {a['subject']}.center_id\n"
        f"WHERE {a['visit']}.completed = 1 AND {a['assay']}.measured_val IS NOT NULL AND {a['assay']}.measured_val > {a['assay']}.ref_upper\n"
        f"ORDER BY excess_val DESC, {a['assay']}.assay_code ASC;"
    )
    tasks.append(RawTaskSpec("multi_hop_join", "query", "medium", q, "protocol_code, center_name, subject_code, assay_type, excess_val", "5-table join with exact tie-breaker.", sql, True))

    # 2. left_join_null
    q = f"For EVERY center in `{t['center']}`, return center_name, country_code, count of enrolled subjects, and count of adverse events across those subjects (0 if none). Order by center_name ascending."
    sql = (
        f"SELECT {a['center']}.center_name, {a['center']}.country_code, "
        f"COUNT(DISTINCT {a['subject']}.subject_id) AS subject_cnt, "
        f"COUNT({a['adverse']}.adverse_id) AS adverse_cnt\n"
        f"FROM {t['center']} AS {a['center']}\n"
        f"LEFT JOIN {t['subject']} AS {a['subject']} ON {a['subject']}.center_id = {a['center']}.center_id\n"
        f"LEFT JOIN {t['adverse']} AS {a['adverse']} ON {a['adverse']}.subject_id = {a['subject']}.subject_id\n"
        f"GROUP BY {a['center']}.center_id, {a['center']}.center_name, {a['center']}.country_code\n"
        f"ORDER BY {a['center']}.center_name ASC;"
    )
    tasks.append(RawTaskSpec("left_join_null", "query", "medium", q, "center_name, country_code, subject_cnt, adverse_cnt", "Preserve centers with 0 subjects.", sql, True))

    # 3. cte_pipeline
    q = f"Using CTEs, compute per-subject average non-NULL `measured_val` across all assays and count of adverse events (0 if none). Return subject_code, arm_name, rounded avg_val (2 decimals), and adverse_cnt for subjects who have at least one non-NULL assay. Order by avg_val descending, subject_code ascending."
    sql = (
        f"WITH subj_assay AS (\n"
        f"  SELECT {a['visit']}.subject_id, AVG({a['assay']}.measured_val) AS avg_val\n"
        f"  FROM {t['visit']} AS {a['visit']}\n"
        f"  JOIN {t['assay']} AS {a['assay']} ON {a['assay']}.visit_id = {a['visit']}.visit_id\n"
        f"  WHERE {a['assay']}.measured_val IS NOT NULL\n"
        f"  GROUP BY {a['visit']}.subject_id\n"
        f"),\n"
        f"subj_adv AS (\n"
        f"  SELECT subject_id, COUNT(*) AS adverse_cnt FROM {t['adverse']} GROUP BY subject_id\n"
        f")\n"
        f"SELECT {a['subject']}.subject_code, {a['subject']}.arm_name, ROUND(subj_assay.avg_val, 2) AS avg_val, "
        f"COALESCE(subj_adv.adverse_cnt, 0) AS adverse_cnt\n"
        f"FROM {t['subject']} AS {a['subject']}\n"
        f"JOIN subj_assay ON subj_assay.subject_id = {a['subject']}.subject_id\n"
        f"LEFT JOIN subj_adv ON subj_adv.subject_id = {a['subject']}.subject_id\n"
        f"ORDER BY avg_val DESC, {a['subject']}.subject_code ASC;"
    )
    tasks.append(RawTaskSpec("cte_pipeline", "query", "hard", q, "subject_code, arm_name, avg_val, adverse_cnt", "Keep separate CTEs to prevent fan-out.", sql, True))

    # 4. window_rank
    rfn = ["DENSE_RANK()", "RANK()", "ROW_NUMBER()", "DENSE_RANK()", "RANK()"][vid]
    tie = f", {a['assay']}.assay_code ASC" if rfn == "ROW_NUMBER()" else ""
    q = f"Within each `assay_type`, rank assays with non-NULL `measured_val` by `measured_val` descending using `{rfn}`" + (" (tie-break by `assay_code` ascending)" if tie else "") + ". Return assay_type, assay_code, measured_val, and val_rank ordered by assay_type ascending, val_rank ascending, assay_code ascending."
    sql = (
        f"SELECT {a['assay']}.assay_type, {a['assay']}.assay_code, {a['assay']}.measured_val, "
        f"{rfn} OVER (PARTITION BY {a['assay']}.assay_type ORDER BY {a['assay']}.measured_val DESC{tie}) AS val_rank\n"
        f"FROM {t['assay']} AS {a['assay']}\n"
        f"WHERE {a['assay']}.measured_val IS NOT NULL\n"
        f"ORDER BY {a['assay']}.assay_type ASC, val_rank ASC, {a['assay']}.assay_code ASC;"
    )
    tasks.append(RawTaskSpec("window_rank", "query", "hard", q, "assay_type, assay_code, measured_val, val_rank", "Exclude NULL measured_val.", sql, True))

    # 5. window_lag_running
    q = f"For each subject's visits joined to `{t['assay']}` where `measured_val` is not NULL, compute the change in `measured_val` from the subject's immediately prior visit (`visit_no` ascending, `assay_id` ascending) using `LAG`. Return subject_id, visit_no, assay_code, measured_val, and rounded delta (2 decimals, NULL for first). Sort by subject_id, visit_no, assay_id."
    sql = (
        f"SELECT {a['visit']}.subject_id, {a['visit']}.visit_no, {a['assay']}.assay_code, {a['assay']}.measured_val, "
        f"ROUND({a['assay']}.measured_val - LAG({a['assay']}.measured_val) OVER (PARTITION BY {a['visit']}.subject_id ORDER BY {a['visit']}.visit_no ASC, {a['assay']}.assay_id ASC), 2) AS val_delta\n"
        f"FROM {t['visit']} AS {a['visit']}\n"
        f"JOIN {t['assay']} AS {a['assay']} ON {a['assay']}.visit_id = {a['visit']}.visit_id\n"
        f"WHERE {a['assay']}.measured_val IS NOT NULL\n"
        f"ORDER BY {a['visit']}.subject_id ASC, {a['visit']}.visit_no ASC, {a['assay']}.assay_id ASC;"
    )
    tasks.append(RawTaskSpec("window_lag_running", "query", "hard", q, "subject_id, visit_no, assay_code, measured_val, val_delta", "Order partition by visit_no then assay_id.", sql, True))

    # 6. having_cond_agg
    q = f"Join `{t['subject']}`, `{t['visit']}`, and `{t['assay']}`, group by `arm_name`, and keep arms with at least 4 assays. Return arm_name, total_assays, pass_cnt (`qc_flag = 'pass'`), and fail_cnt (`qc_flag = 'fail'`), ordered by arm_name ascending."
    sql = (
        f"SELECT {a['subject']}.arm_name, COUNT({a['assay']}.assay_id) AS total_assays, "
        f"SUM(CASE WHEN {a['assay']}.qc_flag = 'pass' THEN 1 ELSE 0 END) AS pass_cnt, "
        f"SUM(CASE WHEN {a['assay']}.qc_flag = 'fail' THEN 1 ELSE 0 END) AS fail_cnt\n"
        f"FROM {t['subject']} AS {a['subject']}\n"
        f"JOIN {t['visit']} AS {a['visit']} ON {a['visit']}.subject_id = {a['subject']}.subject_id\n"
        f"JOIN {t['assay']} AS {a['assay']} ON {a['assay']}.visit_id = {a['visit']}.visit_id\n"
        f"GROUP BY {a['subject']}.arm_name\n"
        f"HAVING COUNT({a['assay']}.assay_id) >= 4\n"
        f"ORDER BY {a['subject']}.arm_name ASC;"
    )
    tasks.append(RawTaskSpec("having_cond_agg", "query", "medium", q, "arm_name, total_assays, pass_cnt, fail_cnt", "Use HAVING COUNT >= 4.", sql, True))

    # 7. correlated_subquery
    q = f"Return assays from `{t['assay']}` whose `measured_val` is not NULL and strictly exceeds the average `measured_val` for the same `assay_type`, including their `qc_flag` and `ref_upper`. Return assay_type, assay_code, qc_flag, ref_upper, and measured_val ordered by assay_type ascending, measured_val descending, assay_code ascending."
    sql = (
        f"SELECT {a['assay']}.assay_type, {a['assay']}.assay_code, {a['assay']}.qc_flag, {a['assay']}.ref_upper, {a['assay']}.measured_val\n"
        f"FROM {t['assay']} AS {a['assay']}\n"
        f"WHERE {a['assay']}.measured_val IS NOT NULL AND {a['assay']}.measured_val > (\n"
        f"  SELECT AVG(peer_a.measured_val) FROM {t['assay']} AS peer_a WHERE peer_a.assay_type = {a['assay']}.assay_type\n"
        f")\n"
        f"ORDER BY {a['assay']}.assay_type ASC, {a['assay']}.measured_val DESC, {a['assay']}.assay_code ASC;"
    )
    tasks.append(RawTaskSpec("correlated_subquery", "query", "hard", q, "assay_type, assay_code, qc_flag, ref_upper, measured_val", "Correlated average per assay_type.", sql, True))

    # 8. exists_antijoin
    q = f"Find all subjects in `{t['subject']}` who have at least one visit in `{t['visit']}` (`EXISTS`) AND have NO unresolved adverse events (`resolved = 0` in `{t['adverse']}`) (`NOT EXISTS`). Return subject_id, subject_code, and arm_name ordered by subject_id ascending."
    sql = (
        f"SELECT {a['subject']}.subject_id, {a['subject']}.subject_code, {a['subject']}.arm_name\n"
        f"FROM {t['subject']} AS {a['subject']}\n"
        f"WHERE EXISTS (SELECT 1 FROM {t['visit']} AS v_ok WHERE v_ok.subject_id = {a['subject']}.subject_id)\n"
        f"  AND NOT EXISTS (SELECT 1 FROM {t['adverse']} AS adv_open WHERE adv_open.subject_id = {a['subject']}.subject_id AND adv_open.resolved = 0)\n"
        f"ORDER BY {a['subject']}.subject_id ASC;"
    )
    tasks.append(RawTaskSpec("exists_antijoin", "query", "hard", q, "subject_id, subject_code, arm_name", "Use EXISTS and NOT EXISTS.", sql, True))

    # 9. set_ops
    q = f"Using `EXCEPT`, return `subject_id` values that have at least one completed visit (`completed = 1` in `{t['visit']}`) EXCEPT those that have an unresolved adverse event (`resolved = 0` in `{t['adverse']}`). Order by `subject_id` ascending."
    sql = f"SELECT subject_id FROM {t['visit']} WHERE completed = 1\nEXCEPT\nSELECT subject_id FROM {t['adverse']} WHERE resolved = 0\nORDER BY subject_id ASC;"
    tasks.append(RawTaskSpec("set_ops", "query", "medium", q, "subject_id", "Use EXCEPT with WHERE filters.", sql, True))

    # 10. date_strftime_rollup
    q = f"Group completed visits in `{t['visit']}` by `strftime('%Y-%m', visit_date)` for visits in 2024. Return visit_month, completed_visits, and distinct_subjects ordered by visit_month ascending."
    sql = (
        f"SELECT strftime('%Y-%m', {a['visit']}.visit_date) AS visit_month, "
        f"COUNT(*) AS completed_visits, COUNT(DISTINCT {a['visit']}.subject_id) AS distinct_subjects\n"
        f"FROM {t['visit']} AS {a['visit']}\n"
        f"WHERE {a['visit']}.completed = 1 AND strftime('%Y', {a['visit']}.visit_date) = '2024'\n"
        f"GROUP BY strftime('%Y-%m', {a['visit']}.visit_date)\n"
        f"ORDER BY visit_month ASC;"
    )
    tasks.append(RawTaskSpec("date_strftime_rollup", "query", "medium", q, "visit_month, completed_visits, distinct_subjects", "Filter completed = 1 and year 2024.", sql, True))

    # 11. top_n_per_group
    q = f"Find the top 2 highest `measured_val` assays per `arm_name` (excluding NULL `measured_val`, breaking ties by `assay_code` ascending). Return arm_name, subject_code, assay_code, measured_val, and arm_rank ordered by arm_name ascending, arm_rank ascending."
    sql = (
        f"WITH arm_ranked AS (\n"
        f"  SELECT {a['subject']}.arm_name, {a['subject']}.subject_code, {a['assay']}.assay_code, {a['assay']}.measured_val, "
        f"ROW_NUMBER() OVER (PARTITION BY {a['subject']}.arm_name ORDER BY {a['assay']}.measured_val DESC, {a['assay']}.assay_code ASC) AS arm_rank\n"
        f"  FROM {t['assay']} AS {a['assay']}\n"
        f"  JOIN {t['visit']} AS {a['visit']} ON {a['visit']}.visit_id = {a['assay']}.visit_id\n"
        f"  JOIN {t['subject']} AS {a['subject']} ON {a['subject']}.subject_id = {a['visit']}.subject_id\n"
        f"  WHERE {a['assay']}.measured_val IS NOT NULL\n"
        f")\n"
        f"SELECT arm_name, subject_code, assay_code, measured_val, arm_rank\n"
        f"FROM arm_ranked\n"
        f"WHERE arm_rank <= 2\n"
        f"ORDER BY arm_name ASC, arm_rank ASC;"
    )
    tasks.append(RawTaskSpec("top_n_per_group", "query", "hard", q, "arm_name, subject_code, assay_code, measured_val, arm_rank", "Use CTE + ROW_NUMBER().", sql, True))

    # 12. recursive_cte
    q = f"Using `WITH RECURSIVE` over `{t['study']}` (`parent_study_id`), compute each study's depth (0 for root where `parent_study_id IS NULL`), root `protocol_code`, and `target_enrollment`. Return study_id, protocol_code, root_protocol, target_enrollment, and depth ordered by depth ascending, study_id ascending."
    sql = (
        f"WITH RECURSIVE study_tree AS (\n"
        f"  SELECT study_id, protocol_code, protocol_code AS root_protocol, target_enrollment, 0 AS depth\n"
        f"  FROM {t['study']}\n"
        f"  WHERE parent_study_id IS NULL\n"
        f"  UNION ALL\n"
        f"  SELECT sub_st.study_id, sub_st.protocol_code, st.root_protocol, sub_st.target_enrollment, st.depth + 1\n"
        f"  FROM {t['study']} AS sub_st\n"
        f"  JOIN study_tree AS st ON sub_st.parent_study_id = st.study_id\n"
        f")\n"
        f"SELECT study_id, protocol_code, root_protocol, target_enrollment, depth\n"
        f"FROM study_tree\n"
        f"ORDER BY depth ASC, study_id ASC;"
    )
    tasks.append(RawTaskSpec("recursive_cte", "query", "hard", q, "study_id, protocol_code, root_protocol, target_enrollment, depth", "Traverse parent_study_id recursively.", sql, True))

    # 13. json_text_analytics
    q = f"From `{t['subject']}.meta_json` joined with `{t['center']}`, extract `$.{jkey}` (defaulting NULL to `'untagged'`) and compute subject_count, distinct_centers, and count of subjects with `consent_v = 2`. Order by cohort_tag ascending."
    sql = (
        f"SELECT COALESCE(json_extract({a['subject']}.meta_json, '$.{jkey}'), 'untagged') AS cohort_tag, "
        f"COUNT(*) AS subject_count, COUNT(DISTINCT {a['center']}.center_id) AS distinct_centers, "
        f"SUM(CASE WHEN json_extract({a['subject']}.meta_json, '$.consent_v') = 2 THEN 1 ELSE 0 END) AS v2_consent_cnt\n"
        f"FROM {t['subject']} AS {a['subject']}\n"
        f"JOIN {t['center']} AS {a['center']} ON {a['center']}.center_id = {a['subject']}.center_id\n"
        f"GROUP BY COALESCE(json_extract({a['subject']}.meta_json, '$.{jkey}'), 'untagged')\n"
        f"ORDER BY cohort_tag ASC;"
    )
    tasks.append(RawTaskSpec("json_text_analytics", "query", "hard", q, "cohort_tag, subject_count, distinct_centers, v2_consent_cnt", "Use json_extract and handle NULL meta_json.", sql, True))

    # 14. upsert_returning
    q = (
        f"Merge `{t['staging']}` into `{t['assay']}` on `assay_code`. Insert new assay codes directly. "
        f"On conflict on `assay_code`, update `measured_val = COALESCE(excluded.measured_val, {t['assay']}.measured_val)` and `qc_flag = excluded.qc_flag`. "
        f"Use `RETURNING assay_code, qc_flag, measured_val`."
    )
    sql = (
        f"INSERT INTO {t['assay']} (assay_code, visit_id, assay_type, measured_val, ref_upper, qc_flag)\n"
        f"SELECT assay_code, visit_id, assay_type, measured_val, ref_upper, qc_flag\n"
        f"FROM {t['staging']} WHERE 1\n"
        f"ON CONFLICT(assay_code) DO UPDATE SET\n"
        f"  measured_val = COALESCE(excluded.measured_val, {t['assay']}.measured_val),\n"
        f"  qc_flag = excluded.qc_flag\n"
        f"RETURNING assay_code, qc_flag, measured_val;"
    )
    vsql = f"SELECT assay_code, qc_flag, measured_val FROM {t['assay']} WHERE assay_code IN ('ASY-24-001','ASY-24-004','ASY-25-901','ASY-25-902') ORDER BY assay_code;"
    tasks.append(RawTaskSpec("upsert_returning", "upsert", "hard", q, "assay_code, qc_flag, measured_val", "Use ON CONFLICT(assay_code) DO UPDATE ... RETURNING.", sql, False, include_staging=True, verify_sql=vsql, expect_returning=True))

    # 15. trigger_audit
    trig = f"trg_{d.name[:12]}_qc_audit"
    q = f"Create an SQLite `AFTER UPDATE` trigger `{trig}` on `{t['assay']}` firing ONLY WHEN `OLD.qc_flag IS NOT NEW.qc_flag OR COALESCE(OLD.measured_val, 0) != COALESCE(NEW.measured_val, 0)`. Insert `(NEW.assay_id, OLD.qc_flag, NEW.qc_flag, ROUND(COALESCE(NEW.measured_val, 0) - COALESCE(OLD.measured_val, 0), 2))` into `{t['audit']}`."
    sql = (
        f"CREATE TRIGGER {trig}\n"
        f"AFTER UPDATE ON {t['assay']}\n"
        f"FOR EACH ROW\n"
        f"WHEN OLD.qc_flag IS NOT NEW.qc_flag OR COALESCE(OLD.measured_val, 0) != COALESCE(NEW.measured_val, 0)\n"
        f"BEGIN\n"
        f"  INSERT INTO {t['audit']} (assay_id, old_qc, new_qc, val_delta)\n"
        f"  VALUES (NEW.assay_id, OLD.qc_flag, NEW.qc_flag, ROUND(COALESCE(NEW.measured_val, 0) - COALESCE(OLD.measured_val, 0), 2));\n"
        f"END;"
    )
    post1 = f"UPDATE {t['assay']} SET qc_flag='fail', measured_val=COALESCE(measured_val, 10)+4.5 WHERE assay_id=1;\nUPDATE {t['assay']} SET ref_upper=ref_upper WHERE assay_id=2;\nUPDATE {t['assay']} SET qc_flag='pass' WHERE assay_id=4;"
    post2 = f"UPDATE {t['assay']} SET qc_flag='borderline', measured_val=38.25 WHERE assay_id=3;\nUPDATE {t['assay']} SET qc_flag=qc_flag WHERE assay_id=5;\nUPDATE {t['assay']} SET measured_val=COALESCE(measured_val, 20)-3.5 WHERE assay_id=6;"
    vsql = f"SELECT assay_id, old_qc, new_qc, val_delta FROM {t['audit']} ORDER BY audit_id ASC;"
    tasks.append(RawTaskSpec("trigger_audit", "trigger", "hard", q, "trigger DDL", "Handle NULL measured_val via COALESCE.", sql, True, include_audit=True, verify_sql=vsql, db1_post_action_sql=post1, db2_post_action_sql=post2))

    # 16. ratio_nullsafe
    q = f"For EVERY center in `{t['center']}`, compute the QC pass rate percentage across its subjects' assays (`COALESCE(ROUND(100.0 * pass_cnt / NULLIF(total_assays, 0), 2), 0.0)`). Return center_name, total_assays, and pass_pct ordered by center_name ascending."
    sql = (
        f"SELECT {a['center']}.center_name, COUNT({a['assay']}.assay_id) AS total_assays, "
        f"COALESCE(ROUND(100.0 * SUM(CASE WHEN {a['assay']}.qc_flag = 'pass' THEN 1 ELSE 0 END) / NULLIF(COUNT({a['assay']}.assay_id), 0), 2), 0.0) AS pass_pct\n"
        f"FROM {t['center']} AS {a['center']}\n"
        f"LEFT JOIN {t['subject']} AS {a['subject']} ON {a['subject']}.center_id = {a['center']}.center_id\n"
        f"LEFT JOIN {t['visit']} AS {a['visit']} ON {a['visit']}.subject_id = {a['subject']}.subject_id\n"
        f"LEFT JOIN {t['assay']} AS {a['assay']} ON {a['assay']}.visit_id = {a['visit']}.visit_id\n"
        f"GROUP BY {a['center']}.center_id, {a['center']}.center_name\n"
        f"ORDER BY {a['center']}.center_name ASC;"
    )
    tasks.append(RawTaskSpec("ratio_nullsafe", "query", "hard", q, "center_name, total_assays, pass_pct", "Return 0.0 for centers with 0 assays.", sql, True))

    return tasks


PART1_TASK_BUILDERS = {
    "star_ops": _star_ops_tasks,
    "marketplace_billing": _marketplace_billing_tasks,
    "graph_dispatch": _graph_dispatch_tasks,
    "clinical_experiment": _clinical_experiment_tasks,
}
