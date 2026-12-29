"""Task builders (16 archetypes each) for Topologies 5-8:
supply_batch, catalog_circulation, telemetry_timeseries, tournament_schedule.
"""

from __future__ import annotations

from .domains import DomainSpec
from .tasks_part1 import RawTaskSpec


def _supply_batch_tasks(d: DomainSpec) -> list[RawTaskSpec]:
    t, a, v = d.tables, d.aliases, d.vocab
    vid = d.variant_id
    jkey = str(v["json_key"])
    tasks: list[RawTaskSpec] = []

    # 1. multi_hop_join
    q = f"Join `{t['vendor']}`, `{t['material']}`, `{t['facility']}`, and `{t['batch']}` for `'released'` batches where `output_kg` is not NULL and `output_kg >= 150`. Return vendor_name, material_name, facility_name, batch_code, and output_kg ordered by output_kg descending, batch_code ascending."
    sql = (
        f"SELECT {a['vendor']}.vendor_name, {a['material']}.material_name, {a['facility']}.facility_name, "
        f"{a['batch']}.batch_code, {a['batch']}.output_kg\n"
        f"FROM {t['batch']} AS {a['batch']}\n"
        f"INNER JOIN {t['material']} AS {a['material']} ON {a['material']}.material_id = {a['batch']}.material_id\n"
        f"INNER JOIN {t['vendor']} AS {a['vendor']} ON {a['vendor']}.vendor_id = {a['material']}.vendor_id\n"
        f"INNER JOIN {t['facility']} AS {a['facility']} ON {a['facility']}.facility_id = {a['batch']}.facility_id\n"
        f"WHERE {a['batch']}.status = 'released' AND {a['batch']}.output_kg IS NOT NULL AND {a['batch']}.output_kg >= 150\n"
        f"ORDER BY {a['batch']}.output_kg DESC, {a['batch']}.batch_code ASC;"
    )
    tasks.append(RawTaskSpec("multi_hop_join", "query", "medium", q, "vendor_name, material_name, facility_name, batch_code, output_kg", "Filter released batches with output_kg >= 150.", sql, True))

    # 2. left_join_null
    q = f"For EVERY vendor in `{t['vendor']}`, return vendor_name, origin_code, count of batches produced from their materials, and total `output_kg` (rounded to 1 decimal, 0.0 if none). Order by vendor_name ascending."
    sql = (
        f"SELECT {a['vendor']}.vendor_name, {a['vendor']}.origin_code, "
        f"COUNT({a['batch']}.batch_id) AS batch_cnt, "
        f"ROUND(COALESCE(SUM({a['batch']}.output_kg), 0.0), 1) AS total_output_kg\n"
        f"FROM {t['vendor']} AS {a['vendor']}\n"
        f"LEFT JOIN {t['material']} AS {a['material']} ON {a['material']}.vendor_id = {a['vendor']}.vendor_id\n"
        f"LEFT JOIN {t['batch']} AS {a['batch']} ON {a['batch']}.material_id = {a['material']}.material_id\n"
        f"GROUP BY {a['vendor']}.vendor_id, {a['vendor']}.vendor_name, {a['vendor']}.origin_code\n"
        f"ORDER BY {a['vendor']}.vendor_name ASC;"
    )
    tasks.append(RawTaskSpec("left_join_null", "query", "medium", q, "vendor_name, origin_code, batch_cnt, total_output_kg", "Preserve vendors with zero materials or batches.", sql, True))

    # 3. cte_pipeline
    q = f"Using CTEs, compute per-batch total `shipped_kg` from `{t['ship_item']}` (0.0 if none) and best inspection `score_pct` from `{t['inspection']}` (NULL if uninspected). Return batch_code, output_kg, shipped_kg, and best_score for batches with non-NULL `output_kg` where `shipped_kg > 0`. Order by shipped_kg descending, batch_code ascending."
    sql = (
        f"WITH ship_agg AS (\n"
        f"  SELECT batch_id, ROUND(SUM(shipped_kg), 1) AS shipped_kg FROM {t['ship_item']} GROUP BY batch_id\n"
        f"),\n"
        f"insp_agg AS (\n"
        f"  SELECT batch_id, MAX(score_pct) AS best_score FROM {t['inspection']} GROUP BY batch_id\n"
        f")\n"
        f"SELECT {a['batch']}.batch_code, {a['batch']}.output_kg, COALESCE(ship_agg.shipped_kg, 0.0) AS shipped_kg, insp_agg.best_score\n"
        f"FROM {t['batch']} AS {a['batch']}\n"
        f"LEFT JOIN ship_agg ON ship_agg.batch_id = {a['batch']}.batch_id\n"
        f"LEFT JOIN insp_agg ON insp_agg.batch_id = {a['batch']}.batch_id\n"
        f"WHERE {a['batch']}.output_kg IS NOT NULL AND COALESCE(ship_agg.shipped_kg, 0.0) > 0\n"
        f"ORDER BY shipped_kg DESC, {a['batch']}.batch_code ASC;"
    )
    tasks.append(RawTaskSpec("cte_pipeline", "query", "hard", q, "batch_code, output_kg, shipped_kg, best_score", "Pre-aggregate shipments and inspections separately.", sql, True))

    # 4. window_rank
    rfn = ["DENSE_RANK()", "RANK()", "ROW_NUMBER()", "DENSE_RANK()", "RANK()"][vid]
    tie = f", {a['batch']}.batch_code ASC" if rfn == "ROW_NUMBER()" else ""
    q = f"Join `{t['batch']}` and `{t['facility']}` and rank batches with non-NULL `output_kg` within each `facility_name` by `output_kg` descending using `{rfn}`" + (" (breaking ties by `batch_code` ascending)" if tie else "") + ". Return facility_name, batch_code, status, output_kg, and out_rank ordered by facility_name ascending, out_rank ascending, batch_code ascending."
    sql = (
        f"SELECT {a['facility']}.facility_name, {a['batch']}.batch_code, {a['batch']}.status, {a['batch']}.output_kg, "
        f"{rfn} OVER (PARTITION BY {a['facility']}.facility_name ORDER BY {a['batch']}.output_kg DESC{tie}) AS out_rank\n"
        f"FROM {t['batch']} AS {a['batch']}\n"
        f"JOIN {t['facility']} AS {a['facility']} ON {a['facility']}.facility_id = {a['batch']}.facility_id\n"
        f"WHERE {a['batch']}.output_kg IS NOT NULL\n"
        f"ORDER BY {a['facility']}.facility_name ASC, out_rank ASC, {a['batch']}.batch_code ASC;"
    )
    tasks.append(RawTaskSpec("window_rank", "query", "hard", q, "facility_name, batch_code, status, output_kg, out_rank", "Exclude NULL output_kg.", sql, True))

    # 5. window_lag_running
    q = f"For batches with non-NULL `output_kg`, compute per-facility cumulative `output_kg` ordered by `produced_date` ascending, `batch_id` ascending, plus the delta from the previous batch's `output_kg` at the same facility (NULL for first). Return facility_id, produced_date, batch_code, output_kg, rounded kg_delta (1 decimal), and rounded cum_kg (1 decimal). Sort by facility_id, produced_date, batch_id."
    sql = (
        f"SELECT {a['batch']}.facility_id, {a['batch']}.produced_date, {a['batch']}.batch_code, {a['batch']}.output_kg, "
        f"ROUND({a['batch']}.output_kg - LAG({a['batch']}.output_kg) OVER (PARTITION BY {a['batch']}.facility_id ORDER BY {a['batch']}.produced_date ASC, {a['batch']}.batch_id ASC), 1) AS kg_delta, "
        f"ROUND(SUM({a['batch']}.output_kg) OVER (PARTITION BY {a['batch']}.facility_id ORDER BY {a['batch']}.produced_date ASC, {a['batch']}.batch_id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 1) AS cum_kg\n"
        f"FROM {t['batch']} AS {a['batch']}\n"
        f"WHERE {a['batch']}.output_kg IS NOT NULL\n"
        f"ORDER BY {a['batch']}.facility_id ASC, {a['batch']}.produced_date ASC, {a['batch']}.batch_id ASC;"
    )
    tasks.append(RawTaskSpec("window_lag_running", "query", "hard", q, "facility_id, produced_date, batch_code, output_kg, kg_delta, cum_kg", "Exclude NULL output_kg before windowing.", sql, True))

    # 6. having_cond_agg
    q = f"Join `{t['facility']}` and `{t['batch']}`, group by `facility_name`, and keep facilities with at least 3 batches. Return facility_name, total_batches, released_batches, and rounded sum of `COALESCE(defect_kg, 0)` (1 decimal). Order by facility_name ascending."
    sql = (
        f"SELECT {a['facility']}.facility_name, COUNT({a['batch']}.batch_id) AS total_batches, "
        f"SUM(CASE WHEN {a['batch']}.status = 'released' THEN 1 ELSE 0 END) AS released_batches, "
        f"ROUND(SUM(COALESCE({a['batch']}.defect_kg, 0)), 1) AS total_defect_kg\n"
        f"FROM {t['facility']} AS {a['facility']}\n"
        f"JOIN {t['batch']} AS {a['batch']} ON {a['batch']}.facility_id = {a['facility']}.facility_id\n"
        f"GROUP BY {a['facility']}.facility_id, {a['facility']}.facility_name\n"
        f"HAVING COUNT({a['batch']}.batch_id) >= 3\n"
        f"ORDER BY {a['facility']}.facility_name ASC;"
    )
    tasks.append(RawTaskSpec("having_cond_agg", "query", "medium", q, "facility_name, total_batches, released_batches, total_defect_kg", "Use HAVING COUNT >= 3.", sql, True))

    # 7. correlated_subquery
    q = f"Find batches in `{t['batch']}` whose `output_kg` is not NULL and strictly greater than the average `output_kg` of all batches at the same `facility_id`, returning facility_id, batch_code, status, output_kg, and rounded difference above facility average (1 decimal). Order by facility_id ascending, output_kg descending, batch_code ascending."
    sql = (
        f"SELECT {a['batch']}.facility_id, {a['batch']}.batch_code, {a['batch']}.status, {a['batch']}.output_kg, "
        f"ROUND({a['batch']}.output_kg - (SELECT AVG(peer_b.output_kg) FROM {t['batch']} AS peer_b WHERE peer_b.facility_id = {a['batch']}.facility_id), 1) AS above_avg_kg\n"
        f"FROM {t['batch']} AS {a['batch']}\n"
        f"WHERE {a['batch']}.output_kg IS NOT NULL AND {a['batch']}.output_kg > (\n"
        f"  SELECT AVG(peer_b2.output_kg) FROM {t['batch']} AS peer_b2 WHERE peer_b2.facility_id = {a['batch']}.facility_id\n"
        f")\n"
        f"ORDER BY {a['batch']}.facility_id ASC, {a['batch']}.output_kg DESC, {a['batch']}.batch_code ASC;"
    )
    tasks.append(RawTaskSpec("correlated_subquery", "query", "hard", q, "facility_id, batch_code, status, output_kg, above_avg_kg", "Correlated average per facility.", sql, True))

    # 8. exists_antijoin
    q = f"Using `NOT EXISTS`, list all batches in `{t['batch']}` that have NO inspection record in `{t['inspection']}`. Return batch_id, batch_code, produced_date, and status ordered by batch_id ascending."
    sql = (
        f"SELECT {a['batch']}.batch_id, {a['batch']}.batch_code, {a['batch']}.produced_date, {a['batch']}.status\n"
        f"FROM {t['batch']} AS {a['batch']}\n"
        f"WHERE NOT EXISTS (\n"
        f"  SELECT 1 FROM {t['inspection']} AS chk_i WHERE chk_i.batch_id = {a['batch']}.batch_id\n"
        f")\n"
        f"ORDER BY {a['batch']}.batch_id ASC;"
    )
    tasks.append(RawTaskSpec("exists_antijoin", "query", "hard", q, "batch_id, batch_code, produced_date, status", "Use NOT EXISTS.", sql, True))

    # 9. set_ops
    q = f"Using `EXCEPT`, return `batch_id` values that passed inspection (`passed = 1` in `{t['inspection']}`) EXCEPT those already shipped in `{t['ship_item']}`. Order by `batch_id` ascending."
    sql = f"SELECT batch_id FROM {t['inspection']} WHERE passed = 1\nEXCEPT\nSELECT batch_id FROM {t['ship_item']}\nORDER BY batch_id ASC;"
    tasks.append(RawTaskSpec("set_ops", "query", "medium", q, "batch_id", "Use EXCEPT.", sql, True))

    # 10. date_strftime_rollup
    q = f"Roll up `{t['batch']}` by `strftime('%Y-%m', produced_date)` for batches produced in 2024. Return prod_month, batch_cnt, and rounded sum of `COALESCE(output_kg, 0)` (1 decimal). Order by prod_month ascending."
    sql = (
        f"SELECT strftime('%Y-%m', {a['batch']}.produced_date) AS prod_month, "
        f"COUNT(*) AS batch_cnt, ROUND(SUM(COALESCE({a['batch']}.output_kg, 0)), 1) AS total_kg\n"
        f"FROM {t['batch']} AS {a['batch']}\n"
        f"WHERE strftime('%Y', {a['batch']}.produced_date) = '2024'\n"
        f"GROUP BY strftime('%Y-%m', {a['batch']}.produced_date)\n"
        f"ORDER BY prod_month ASC;"
    )
    tasks.append(RawTaskSpec("date_strftime_rollup", "query", "medium", q, "prod_month, batch_cnt, total_kg", "Filter year 2024.", sql, True))

    # 11. top_n_per_group
    q = f"Return the top 2 highest-output batches per vendor `origin_code` (excluding NULL `output_kg`, tie-breaking by `batch_code` ascending). Return origin_code, batch_code, output_kg, and orig_rank ordered by origin_code ascending, orig_rank ascending."
    sql = (
        f"WITH orig_ranked AS (\n"
        f"  SELECT {a['vendor']}.origin_code, {a['batch']}.batch_code, {a['batch']}.output_kg, "
        f"ROW_NUMBER() OVER (PARTITION BY {a['vendor']}.origin_code ORDER BY {a['batch']}.output_kg DESC, {a['batch']}.batch_code ASC) AS orig_rank\n"
        f"  FROM {t['batch']} AS {a['batch']}\n"
        f"  JOIN {t['material']} AS {a['material']} ON {a['material']}.material_id = {a['batch']}.material_id\n"
        f"  JOIN {t['vendor']} AS {a['vendor']} ON {a['vendor']}.vendor_id = {a['material']}.vendor_id\n"
        f"  WHERE {a['batch']}.output_kg IS NOT NULL\n"
        f")\n"
        f"SELECT origin_code, batch_code, output_kg, orig_rank\n"
        f"FROM orig_ranked\n"
        f"WHERE orig_rank <= 2\n"
        f"ORDER BY origin_code ASC, orig_rank ASC;"
    )
    tasks.append(RawTaskSpec("top_n_per_group", "query", "hard", q, "origin_code, batch_code, output_kg, orig_rank", "Use CTE + ROW_NUMBER().", sql, True))

    # 12. recursive_cte
    q = f"Using `WITH RECURSIVE` over `{t['batch']}` (`parent_batch_id`), compute for every batch its root ancestor `batch_code` (where `parent_batch_id IS NULL`), generation depth (0 for roots), and cumulative `COALESCE(output_kg, 0)` along the lineage chain. Return batch_id, batch_code, root_batch_code, gen_depth, and rounded lineage_kg (1 decimal) ordered by gen_depth ascending, batch_id ascending."
    sql = (
        f"WITH RECURSIVE lot_lineage AS (\n"
        f"  SELECT batch_id, batch_code, batch_code AS root_batch_code, 0 AS gen_depth, COALESCE(output_kg, 0.0) AS lineage_kg\n"
        f"  FROM {t['batch']}\n"
        f"  WHERE parent_batch_id IS NULL\n"
        f"  UNION ALL\n"
        f"  SELECT sub_lot.batch_id, sub_lot.batch_code, ll.root_batch_code, ll.gen_depth + 1, ll.lineage_kg + COALESCE(sub_lot.output_kg, 0.0)\n"
        f"  FROM {t['batch']} AS sub_lot\n"
        f"  JOIN lot_lineage AS ll ON sub_lot.parent_batch_id = ll.batch_id\n"
        f")\n"
        f"SELECT batch_id, batch_code, root_batch_code, gen_depth, ROUND(lineage_kg, 1) AS lineage_kg\n"
        f"FROM lot_lineage\n"
        f"ORDER BY gen_depth ASC, batch_id ASC;"
    )
    tasks.append(RawTaskSpec("recursive_cte", "query", "hard", q, "batch_id, batch_code, root_batch_code, gen_depth, lineage_kg", "Traverse parent_batch_id recursively.", sql, True))

    # 13. json_text_analytics
    q = f"Extract `$.{jkey}` from `{t['batch']}.meta_json` (replacing NULL with `'unknown'`) and summarize batches by tag: return tag, batch_cnt, shift_a_cnt (where `json_extract(meta_json, '$.shift') = 'A'`), and rounded sum of `COALESCE(output_kg, 0)` (1 decimal). Order by tag ascending."
    sql = (
        f"SELECT COALESCE(json_extract({a['batch']}.meta_json, '$.{jkey}'), 'unknown') AS tag, "
        f"COUNT(*) AS batch_cnt, "
        f"SUM(CASE WHEN json_extract({a['batch']}.meta_json, '$.shift') = 'A' THEN 1 ELSE 0 END) AS shift_a_cnt, "
        f"ROUND(SUM(COALESCE({a['batch']}.output_kg, 0)), 1) AS total_output_kg\n"
        f"FROM {t['batch']} AS {a['batch']}\n"
        f"GROUP BY COALESCE(json_extract({a['batch']}.meta_json, '$.{jkey}'), 'unknown')\n"
        f"ORDER BY tag ASC;"
    )
    tasks.append(RawTaskSpec("json_text_analytics", "query", "hard", q, "tag, batch_cnt, shift_a_cnt, total_output_kg", "Handle NULL meta_json rows.", sql, True))

    # 14. upsert_returning
    q = (
        f"Merge `{t['staging']}` into `{t['batch']}` on `batch_code`. Insert new batches as-is. "
        f"On conflict on `batch_code`, add `COALESCE(excluded.output_kg, 0)` to `COALESCE({t['batch']}.output_kg, 0)`, add `COALESCE(excluded.defect_kg, 0)` to `COALESCE({t['batch']}.defect_kg, 0)`, and set `status = excluded.status`. "
        f"Use `RETURNING batch_code, status, ROUND(COALESCE(output_kg, 0), 1)`."
    )
    sql = (
        f"INSERT INTO {t['batch']} (batch_code, material_id, facility_id, parent_batch_id, produced_date, output_kg, defect_kg, status, meta_json)\n"
        f"SELECT batch_code, material_id, facility_id, parent_batch_id, produced_date, output_kg, defect_kg, status, meta_json\n"
        f"FROM {t['staging']} WHERE 1\n"
        f"ON CONFLICT(batch_code) DO UPDATE SET\n"
        f"  output_kg = COALESCE({t['batch']}.output_kg, 0) + COALESCE(excluded.output_kg, 0),\n"
        f"  defect_kg = COALESCE({t['batch']}.defect_kg, 0) + COALESCE(excluded.defect_kg, 0),\n"
        f"  status = excluded.status\n"
        f"RETURNING batch_code, status, ROUND(COALESCE(output_kg, 0), 1);"
    )
    vsql = f"SELECT batch_code, status, ROUND(COALESCE(output_kg, 0), 1), ROUND(COALESCE(defect_kg, 0), 1) FROM {t['batch']} WHERE batch_code IN ('LOT-24-001','LOT-24-003','LOT-25-901','LOT-25-902') ORDER BY batch_code;"
    tasks.append(RawTaskSpec("upsert_returning", "upsert", "hard", q, "batch_code, status, output_kg", "Use ON CONFLICT(batch_code) DO UPDATE ... RETURNING.", sql, False, include_staging=True, verify_sql=vsql, expect_returning=True))

    # 15. trigger_audit
    trig = f"trg_{d.name[:12]}_lot_audit"
    q = f"Create an SQLite `AFTER UPDATE` trigger `{trig}` on `{t['batch']}` firing ONLY WHEN `OLD.status IS NOT NEW.status OR COALESCE(OLD.output_kg, 0) != COALESCE(NEW.output_kg, 0)`. Insert `(NEW.batch_id, OLD.status, NEW.status, ROUND(COALESCE(NEW.output_kg, 0) - COALESCE(OLD.output_kg, 0), 1))` into `{t['audit']}`."
    sql = (
        f"CREATE TRIGGER {trig}\n"
        f"AFTER UPDATE ON {t['batch']}\n"
        f"FOR EACH ROW\n"
        f"WHEN OLD.status IS NOT NEW.status OR COALESCE(OLD.output_kg, 0) != COALESCE(NEW.output_kg, 0)\n"
        f"BEGIN\n"
        f"  INSERT INTO {t['audit']} (batch_id, old_status, new_status, kg_delta)\n"
        f"  VALUES (NEW.batch_id, OLD.status, NEW.status, ROUND(COALESCE(NEW.output_kg, 0) - COALESCE(OLD.output_kg, 0), 1));\n"
        f"END;"
    )
    post1 = f"UPDATE {t['batch']} SET status='released', output_kg=COALESCE(output_kg, 100)+14.5 WHERE batch_id=3;\nUPDATE {t['batch']} SET produced_date=produced_date WHERE batch_id=4;\nUPDATE {t['batch']} SET status='scrapped' WHERE batch_id=6;"
    post2 = f"UPDATE {t['batch']} SET status='quarantine', output_kg=195.0 WHERE batch_id=5;\nUPDATE {t['batch']} SET status=status WHERE batch_id=2;\nUPDATE {t['batch']} SET output_kg=COALESCE(output_kg, 120)-8.5 WHERE batch_id=8;"
    vsql = f"SELECT batch_id, old_status, new_status, kg_delta FROM {t['audit']} ORDER BY audit_id ASC;"
    tasks.append(RawTaskSpec("trigger_audit", "trigger", "hard", q, "trigger DDL", "Handle NULL output_kg with COALESCE.", sql, True, include_audit=True, verify_sql=vsql, db1_post_action_sql=post1, db2_post_action_sql=post2))

    # 16. ratio_nullsafe
    q = f"For every batch in `{t['batch']}`, compute defect percentage `COALESCE(ROUND(100.0 * COALESCE(defect_kg, 0) / NULLIF(output_kg, 0), 2), 0.0)` (handling zero and NULL `output_kg` safely). Return batch_code, output_kg, defect_kg, and defect_pct ordered by batch_id ascending."
    sql = (
        f"SELECT {a['batch']}.batch_code, {a['batch']}.output_kg, {a['batch']}.defect_kg, "
        f"COALESCE(ROUND(100.0 * COALESCE({a['batch']}.defect_kg, 0) / NULLIF({a['batch']}.output_kg, 0), 2), 0.0) AS defect_pct\n"
        f"FROM {t['batch']} AS {a['batch']}\n"
        f"ORDER BY {a['batch']}.batch_id ASC;"
    )
    tasks.append(RawTaskSpec("ratio_nullsafe", "query", "hard", q, "batch_code, output_kg, defect_kg, defect_pct", "Guard against zero/NULL output_kg.", sql, True))

    return tasks


def _catalog_circulation_tasks(d: DomainSpec) -> list[RawTaskSpec]:
    t, a, v = d.tables, d.aliases, d.vocab
    vid = d.variant_id
    jkey = str(v["json_key"])
    tasks: list[RawTaskSpec] = []

    # 1. multi_hop_join
    q = f"Join `{t['loan']}`, `{t['copy']}`, `{t['title']}`, `{t['branch']}`, and `{t['member']}` for returned loans (`returned_date IS NOT NULL`) where `returned_date > due_date` (late returns). Return branch_name, title_name, member_name, loan_code, and usage_days ordered by usage_days descending, loan_code ascending."
    sql = (
        f"SELECT {a['branch']}.branch_name, {a['title']}.title_name, {a['member']}.member_name, "
        f"{a['loan']}.loan_code, {a['loan']}.usage_days\n"
        f"FROM {t['loan']} AS {a['loan']}\n"
        f"INNER JOIN {t['copy']} AS {a['copy']} ON {a['copy']}.copy_id = {a['loan']}.copy_id\n"
        f"INNER JOIN {t['title']} AS {a['title']} ON {a['title']}.title_id = {a['copy']}.title_id\n"
        f"INNER JOIN {t['branch']} AS {a['branch']} ON {a['branch']}.branch_id = {a['copy']}.branch_id\n"
        f"INNER JOIN {t['member']} AS {a['member']} ON {a['member']}.member_id = {a['loan']}.member_id\n"
        f"WHERE {a['loan']}.returned_date IS NOT NULL AND {a['loan']}.returned_date > {a['loan']}.due_date\n"
        f"ORDER BY {a['loan']}.usage_days DESC, {a['loan']}.loan_code ASC;"
    )
    tasks.append(RawTaskSpec("multi_hop_join", "query", "medium", q, "branch_name, title_name, member_name, loan_code, usage_days", "Filter late returned loans.", sql, True))

    # 2. left_join_null
    q = f"For EVERY branch in `{t['branch']}`, return branch_name, district, count of distinct copies, and count of loans across those copies (0 if none). Order by branch_name ascending."
    sql = (
        f"SELECT {a['branch']}.branch_name, {a['branch']}.district, "
        f"COUNT(DISTINCT {a['copy']}.copy_id) AS copy_cnt, "
        f"COUNT({a['loan']}.loan_id) AS loan_cnt\n"
        f"FROM {t['branch']} AS {a['branch']}\n"
        f"LEFT JOIN {t['copy']} AS {a['copy']} ON {a['copy']}.branch_id = {a['branch']}.branch_id\n"
        f"LEFT JOIN {t['loan']} AS {a['loan']} ON {a['loan']}.copy_id = {a['copy']}.copy_id\n"
        f"GROUP BY {a['branch']}.branch_id, {a['branch']}.branch_name, {a['branch']}.district\n"
        f"ORDER BY {a['branch']}.branch_name ASC;"
    )
    tasks.append(RawTaskSpec("left_join_null", "query", "medium", q, "branch_name, district, copy_cnt, loan_cnt", "Keep branches with zero copies/loans.", sql, True))

    # 3. cte_pipeline
    q = f"Using CTEs, compute per-member total loans and total non-waived fine dollars (`waived = 0` in `{t['fine']}`, 0.0 if none). Return member_name, tier, loan_cnt, and unpaid_fines (rounded to 2 decimals) for every member with at least 1 loan, ordered by unpaid_fines descending, member_name ascending."
    sql = (
        f"WITH mem_loans AS (\n"
        f"  SELECT member_id, COUNT(*) AS loan_cnt FROM {t['loan']} GROUP BY member_id\n"
        f"),\n"
        f"mem_fines AS (\n"
        f"  SELECT {a['loan']}.member_id, ROUND(SUM({a['fine']}.amount_usd), 2) AS unpaid_fines\n"
        f"  FROM {t['fine']} AS {a['fine']}\n"
        f"  JOIN {t['loan']} AS {a['loan']} ON {a['loan']}.loan_id = {a['fine']}.loan_id\n"
        f"  WHERE {a['fine']}.waived = 0\n"
        f"  GROUP BY {a['loan']}.member_id\n"
        f")\n"
        f"SELECT {a['member']}.member_name, {a['member']}.tier, mem_loans.loan_cnt, COALESCE(mem_fines.unpaid_fines, 0.0) AS unpaid_fines\n"
        f"FROM {t['member']} AS {a['member']}\n"
        f"JOIN mem_loans ON mem_loans.member_id = {a['member']}.member_id\n"
        f"LEFT JOIN mem_fines ON mem_fines.member_id = {a['member']}.member_id\n"
        f"ORDER BY unpaid_fines DESC, {a['member']}.member_name ASC;"
    )
    tasks.append(RawTaskSpec("cte_pipeline", "query", "hard", q, "member_name, tier, loan_cnt, unpaid_fines", "Separate loan and fine aggregations.", sql, True))

    # 4. window_rank
    rfn = ["DENSE_RANK()", "RANK()", "ROW_NUMBER()", "DENSE_RANK()", "RANK()"][vid]
    tie = f", {a['loan']}.loan_code ASC" if rfn == "ROW_NUMBER()" else ""
    q = f"Rank returned loans (`usage_days IS NOT NULL`) within each `member_id` by `usage_days` descending using `{rfn}`" + (" (breaking ties by `loan_code` ascending)" if tie else "") + ". Return member_id, loan_code, usage_days, and dur_rank ordered by member_id ascending, dur_rank ascending, loan_code ascending."
    sql = (
        f"SELECT {a['loan']}.member_id, {a['loan']}.loan_code, {a['loan']}.usage_days, "
        f"{rfn} OVER (PARTITION BY {a['loan']}.member_id ORDER BY {a['loan']}.usage_days DESC{tie}) AS dur_rank\n"
        f"FROM {t['loan']} AS {a['loan']}\n"
        f"WHERE {a['loan']}.usage_days IS NOT NULL\n"
        f"ORDER BY {a['loan']}.member_id ASC, dur_rank ASC, {a['loan']}.loan_code ASC;"
    )
    tasks.append(RawTaskSpec("window_rank", "query", "hard", q, "member_id, loan_code, usage_days, dur_rank", "Exclude NULL usage_days.", sql, True))

    # 5. window_lag_running
    q = f"For each member's loans with non-NULL `usage_days`, compute cumulative `usage_days` ordered by `checkout_date` ascending, `loan_id` ascending, and the previous loan's `usage_days` (NULL for first). Return member_id, checkout_date, loan_code, usage_days, prev_days, and cum_days. Sort by member_id, checkout_date, loan_id."
    sql = (
        f"SELECT {a['loan']}.member_id, {a['loan']}.checkout_date, {a['loan']}.loan_code, {a['loan']}.usage_days, "
        f"LAG({a['loan']}.usage_days) OVER (PARTITION BY {a['loan']}.member_id ORDER BY {a['loan']}.checkout_date ASC, {a['loan']}.loan_id ASC) AS prev_days, "
        f"SUM({a['loan']}.usage_days) OVER (PARTITION BY {a['loan']}.member_id ORDER BY {a['loan']}.checkout_date ASC, {a['loan']}.loan_id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_days\n"
        f"FROM {t['loan']} AS {a['loan']}\n"
        f"WHERE {a['loan']}.usage_days IS NOT NULL\n"
        f"ORDER BY {a['loan']}.member_id ASC, {a['loan']}.checkout_date ASC, {a['loan']}.loan_id ASC;"
    )
    tasks.append(RawTaskSpec("window_lag_running", "query", "hard", q, "member_id, checkout_date, loan_code, usage_days, prev_days, cum_days", "Use LAG and cumulative SUM OVER.", sql, True))

    # 6. having_cond_agg
    q = f"Join `{t['title']}`, `{t['copy']}`, and `{t['loan']}`, group by `category`, and keep categories with at least 3 loans. Return category, total_loans, still_out_cnt (`returned_date IS NULL`), and rounded average non-NULL `usage_days` (2 decimals). Order by category ascending."
    sql = (
        f"SELECT {a['title']}.category, COUNT({a['loan']}.loan_id) AS total_loans, "
        f"SUM(CASE WHEN {a['loan']}.returned_date IS NULL THEN 1 ELSE 0 END) AS still_out_cnt, "
        f"ROUND(AVG({a['loan']}.usage_days), 2) AS avg_usage_days\n"
        f"FROM {t['title']} AS {a['title']}\n"
        f"JOIN {t['copy']} AS {a['copy']} ON {a['copy']}.title_id = {a['title']}.title_id\n"
        f"JOIN {t['loan']} AS {a['loan']} ON {a['loan']}.copy_id = {a['copy']}.copy_id\n"
        f"GROUP BY {a['title']}.category\n"
        f"HAVING COUNT({a['loan']}.loan_id) >= 3\n"
        f"ORDER BY {a['title']}.category ASC;"
    )
    tasks.append(RawTaskSpec("having_cond_agg", "query", "medium", q, "category, total_loans, still_out_cnt, avg_usage_days", "Use HAVING COUNT >= 3.", sql, True))

    # 7. correlated_subquery
    q = f"Find all loans in `{t['loan']}` joined with `{t['member']}` where `usage_days` is not NULL and strictly exceeds the average `usage_days` across all returned loans by the SAME `member_id`. Return member_name, loan_code, checkout_date, and usage_days ordered by member_name ascending, usage_days descending, loan_code ascending."
    sql = (
        f"SELECT {a['member']}.member_name, {a['loan']}.loan_code, {a['loan']}.checkout_date, {a['loan']}.usage_days\n"
        f"FROM {t['loan']} AS {a['loan']}\n"
        f"JOIN {t['member']} AS {a['member']} ON {a['member']}.member_id = {a['loan']}.member_id\n"
        f"WHERE {a['loan']}.usage_days IS NOT NULL AND {a['loan']}.usage_days > (\n"
        f"  SELECT AVG(peer_l.usage_days) FROM {t['loan']} AS peer_l WHERE peer_l.member_id = {a['loan']}.member_id\n"
        f")\n"
        f"ORDER BY {a['member']}.member_name ASC, {a['loan']}.usage_days DESC, {a['loan']}.loan_code ASC;"
    )
    tasks.append(RawTaskSpec("correlated_subquery", "query", "hard", q, "member_name, loan_code, checkout_date, usage_days", "Correlated average per member.", sql, True))

    # 8. exists_antijoin
    q = f"Using `NOT EXISTS`, return all physical copies in `{t['copy']}` joined with `{t['title']}` that have NEVER been checked out in `{t['loan']}`. Return copy_id, barcode, title_name, and condition_grade ordered by copy_id ascending."
    sql = (
        f"SELECT {a['copy']}.copy_id, {a['copy']}.barcode, {a['title']}.title_name, {a['copy']}.condition_grade\n"
        f"FROM {t['copy']} AS {a['copy']}\n"
        f"JOIN {t['title']} AS {a['title']} ON {a['title']}.title_id = {a['copy']}.title_id\n"
        f"WHERE NOT EXISTS (SELECT 1 FROM {t['loan']} AS chk_l WHERE chk_l.copy_id = {a['copy']}.copy_id)\n"
        f"ORDER BY {a['copy']}.copy_id ASC;"
    )
    tasks.append(RawTaskSpec("exists_antijoin", "query", "hard", q, "copy_id, barcode, title_name, condition_grade", "Use NOT EXISTS.", sql, True))

    # 9. set_ops
    q = f"Using `EXCEPT`, return `loan_id` values that were returned (`returned_date IS NOT NULL` in `{t['loan']}`) EXCEPT those that incurred a fine in `{t['fine']}`. Order by `loan_id` ascending."
    sql = f"SELECT loan_id FROM {t['loan']} WHERE returned_date IS NOT NULL\nEXCEPT\nSELECT loan_id FROM {t['fine']}\nORDER BY loan_id ASC;"
    tasks.append(RawTaskSpec("set_ops", "query", "medium", q, "loan_id", "Use EXCEPT.", sql, True))

    # 10. date_strftime_rollup
    q = f"Roll up `{t['loan']}` by `strftime('%Y-%m', checkout_date)` for checkouts in 2024. Return co_month, loan_cnt, and unreturned_cnt (`returned_date IS NULL`). Order by co_month ascending."
    sql = (
        f"SELECT strftime('%Y-%m', {a['loan']}.checkout_date) AS co_month, "
        f"COUNT(*) AS loan_cnt, SUM(CASE WHEN {a['loan']}.returned_date IS NULL THEN 1 ELSE 0 END) AS unreturned_cnt\n"
        f"FROM {t['loan']} AS {a['loan']}\n"
        f"WHERE strftime('%Y', {a['loan']}.checkout_date) = '2024'\n"
        f"GROUP BY strftime('%Y-%m', {a['loan']}.checkout_date)\n"
        f"ORDER BY co_month ASC;"
    )
    tasks.append(RawTaskSpec("date_strftime_rollup", "query", "medium", q, "co_month, loan_cnt, unreturned_cnt", "Filter year 2024.", sql, True))

    # 11. top_n_per_group
    q = f"Find the top 2 longest-usage loans (`usage_days` descending, tie-break `loan_code` ascending) per member `tier` (excluding NULL `usage_days`). Return tier, member_name, loan_code, usage_days, and tier_rank ordered by tier ascending, tier_rank ascending."
    sql = (
        f"WITH tier_ranked AS (\n"
        f"  SELECT {a['member']}.tier, {a['member']}.member_name, {a['loan']}.loan_code, {a['loan']}.usage_days, "
        f"ROW_NUMBER() OVER (PARTITION BY {a['member']}.tier ORDER BY {a['loan']}.usage_days DESC, {a['loan']}.loan_code ASC) AS tier_rank\n"
        f"  FROM {t['loan']} AS {a['loan']}\n"
        f"  JOIN {t['member']} AS {a['member']} ON {a['member']}.member_id = {a['loan']}.member_id\n"
        f"  WHERE {a['loan']}.usage_days IS NOT NULL\n"
        f")\n"
        f"SELECT tier, member_name, loan_code, usage_days, tier_rank\n"
        f"FROM tier_ranked\n"
        f"WHERE tier_rank <= 2\n"
        f"ORDER BY tier ASC, tier_rank ASC;"
    )
    tasks.append(RawTaskSpec("top_n_per_group", "query", "hard", q, "tier, member_name, loan_code, usage_days, tier_rank", "Use CTE + ROW_NUMBER().", sql, True))

    # 12. recursive_cte
    q = f"Using `WITH RECURSIVE` over `{t['branch']}` (`parent_branch_id`), compute each branch's depth from root (`parent_branch_id IS NULL`, depth 0), district, and full slash path `'Root/Child'`. Return branch_id, district, depth, and branch_path ordered by depth ascending, branch_id ascending."
    sql = (
        f"WITH RECURSIVE br_tree AS (\n"
        f"  SELECT branch_id, district, 0 AS depth, branch_name AS branch_path\n"
        f"  FROM {t['branch']}\n"
        f"  WHERE parent_branch_id IS NULL\n"
        f"  UNION ALL\n"
        f"  SELECT sub_br.branch_id, sub_br.district, bt.depth + 1, bt.branch_path || '/' || sub_br.branch_name\n"
        f"  FROM {t['branch']} AS sub_br\n"
        f"  JOIN br_tree AS bt ON sub_br.parent_branch_id = bt.branch_id\n"
        f")\n"
        f"SELECT branch_id, district, depth, branch_path\n"
        f"FROM br_tree\n"
        f"ORDER BY depth ASC, branch_id ASC;"
    )
    tasks.append(RawTaskSpec("recursive_cte", "query", "hard", q, "branch_id, district, depth, branch_path", "Traverse parent_branch_id recursively.", sql, True))

    # 13. json_text_analytics
    q = f"From `{t['title']}.meta_json`, extract `$.{jkey}` (using `'standard'` when NULL) and aggregate titles by that tag: return tag, title_cnt, and rounded sum of `replacement_value` (2 decimals). Order by tag ascending."
    sql = (
        f"SELECT COALESCE(json_extract({a['title']}.meta_json, '$.{jkey}'), 'standard') AS tag, "
        f"COUNT(*) AS title_cnt, ROUND(SUM({a['title']}.replacement_value), 2) AS total_value\n"
        f"FROM {t['title']} AS {a['title']}\n"
        f"GROUP BY COALESCE(json_extract({a['title']}.meta_json, '$.{jkey}'), 'standard')\n"
        f"ORDER BY tag ASC;"
    )
    tasks.append(RawTaskSpec("json_text_analytics", "query", "hard", q, "tag, title_cnt, total_value", "Use COALESCE for NULL meta_json.", sql, True))

    # 14. upsert_returning
    q = (
        f"Merge `{t['staging']}` into `{t['loan']}` on `loan_code`. Insert new loans as-is. "
        f"On conflict on `loan_code`, set `returned_date = COALESCE(excluded.returned_date, {t['loan']}.returned_date)` and `usage_days = MAX(COALESCE({t['loan']}.usage_days, 0), COALESCE(excluded.usage_days, 0))`. "
        f"Return `loan_code, returned_date, usage_days` via `RETURNING`."
    )
    sql = (
        f"INSERT INTO {t['loan']} (loan_code, copy_id, member_id, checkout_date, due_date, returned_date, usage_days)\n"
        f"SELECT loan_code, copy_id, member_id, checkout_date, due_date, returned_date, usage_days\n"
        f"FROM {t['staging']} WHERE 1\n"
        f"ON CONFLICT(loan_code) DO UPDATE SET\n"
        f"  returned_date = COALESCE(excluded.returned_date, {t['loan']}.returned_date),\n"
        f"  usage_days = MAX(COALESCE({t['loan']}.usage_days, 0), COALESCE(excluded.usage_days, 0))\n"
        f"RETURNING loan_code, returned_date, usage_days;"
    )
    vsql = f"SELECT loan_code, returned_date, usage_days FROM {t['loan']} WHERE loan_code IN ('LN-24-001','LN-24-004','LN-25-901','LN-25-902') ORDER BY loan_code;"
    tasks.append(RawTaskSpec("upsert_returning", "upsert", "hard", q, "loan_code, returned_date, usage_days", "Use ON CONFLICT(loan_code) DO UPDATE ... RETURNING.", sql, False, include_staging=True, verify_sql=vsql, expect_returning=True))

    # 15. trigger_audit
    trig = f"trg_{d.name[:12]}_ret_audit"
    q = f"Create an SQLite `AFTER UPDATE` trigger `{trig}` on `{t['loan']}` firing ONLY WHEN `OLD.returned_date IS NOT NEW.returned_date OR COALESCE(OLD.usage_days, 0) != COALESCE(NEW.usage_days, 0)`. Insert `(NEW.loan_id, OLD.returned_date, NEW.returned_date, COALESCE(NEW.usage_days, 0) - COALESCE(OLD.usage_days, 0))` into `{t['audit']}`."
    sql = (
        f"CREATE TRIGGER {trig}\n"
        f"AFTER UPDATE ON {t['loan']}\n"
        f"FOR EACH ROW\n"
        f"WHEN OLD.returned_date IS NOT NEW.returned_date OR COALESCE(OLD.usage_days, 0) != COALESCE(NEW.usage_days, 0)\n"
        f"BEGIN\n"
        f"  INSERT INTO {t['audit']} (loan_id, old_returned, new_returned, days_delta)\n"
        f"  VALUES (NEW.loan_id, OLD.returned_date, NEW.returned_date, COALESCE(NEW.usage_days, 0) - COALESCE(OLD.usage_days, 0));\n"
        f"END;"
    )
    post1 = f"UPDATE {t['loan']} SET returned_date='2024-05-18', usage_days=24 WHERE loan_id=4;\nUPDATE {t['loan']} SET due_date=due_date WHERE loan_id=1;\nUPDATE {t['loan']} SET usage_days=usage_days+3 WHERE loan_id=2;"
    post2 = f"UPDATE {t['loan']} SET returned_date='2024-09-25', usage_days=19 WHERE loan_id=8;\nUPDATE {t['loan']} SET returned_date=returned_date WHERE loan_id=3;\nUPDATE {t['loan']} SET usage_days=COALESCE(usage_days, 0)+5 WHERE loan_id=5;"
    vsql = f"SELECT loan_id, old_returned, new_returned, days_delta FROM {t['audit']} ORDER BY audit_id ASC;"
    tasks.append(RawTaskSpec("trigger_audit", "trigger", "hard", q, "trigger DDL", "Handle NULL returned_date and usage_days.", sql, True, include_audit=True, verify_sql=vsql, db1_post_action_sql=post1, db2_post_action_sql=post2))

    # 16. ratio_nullsafe
    q = f"For EVERY branch in `{t['branch']}`, compute the percentage of loans that have been returned (`returned_date IS NOT NULL`), returning `0.0` when a branch has zero loans. Return branch_name, total_loans, and return_pct (rounded to 2 decimals) ordered by branch_name ascending."
    sql = (
        f"SELECT {a['branch']}.branch_name, COUNT({a['loan']}.loan_id) AS total_loans, "
        f"COALESCE(ROUND(100.0 * COUNT({a['loan']}.returned_date) / NULLIF(COUNT({a['loan']}.loan_id), 0), 2), 0.0) AS return_pct\n"
        f"FROM {t['branch']} AS {a['branch']}\n"
        f"LEFT JOIN {t['copy']} AS {a['copy']} ON {a['copy']}.branch_id = {a['branch']}.branch_id\n"
        f"LEFT JOIN {t['loan']} AS {a['loan']} ON {a['loan']}.copy_id = {a['copy']}.copy_id\n"
        f"GROUP BY {a['branch']}.branch_id, {a['branch']}.branch_name\n"
        f"ORDER BY {a['branch']}.branch_name ASC;"
    )
    tasks.append(RawTaskSpec("ratio_nullsafe", "query", "hard", q, "branch_name, total_loans, return_pct", "Guard division by zero with NULLIF.", sql, True))

    return tasks


def _telemetry_timeseries_tasks(d: DomainSpec) -> list[RawTaskSpec]:
    t, a, v = d.tables, d.aliases, d.vocab
    vid = d.variant_id
    jkey = str(v["json_key"])
    tasks: list[RawTaskSpec] = []

    # 1. multi_hop_join
    q = f"Join `{t['zone']}`, `{t['station']}`, `{t['sensor']}`, and `{t['reading']}` for readings where `measured_val` is not NULL and strictly exceeds `warn_threshold`. Return zone_name, station_code, sensor_type, reading_key, and rounded exceedance (`measured_val - warn_threshold`, 2 decimals), ordered by exceedance descending, reading_key ascending."
    sql = (
        f"SELECT {a['zone']}.zone_name, {a['station']}.station_code, {a['sensor']}.sensor_type, "
        f"{a['reading']}.reading_key, ROUND({a['reading']}.measured_val - {a['sensor']}.warn_threshold, 2) AS exceedance\n"
        f"FROM {t['reading']} AS {a['reading']}\n"
        f"INNER JOIN {t['sensor']} AS {a['sensor']} ON {a['sensor']}.sensor_id = {a['reading']}.sensor_id\n"
        f"INNER JOIN {t['station']} AS {a['station']} ON {a['station']}.station_id = {a['sensor']}.station_id\n"
        f"INNER JOIN {t['zone']} AS {a['zone']} ON {a['zone']}.zone_id = {a['station']}.zone_id\n"
        f"WHERE {a['reading']}.measured_val IS NOT NULL AND {a['reading']}.measured_val > {a['sensor']}.warn_threshold\n"
        f"ORDER BY exceedance DESC, {a['reading']}.reading_key ASC;"
    )
    tasks.append(RawTaskSpec("multi_hop_join", "query", "medium", q, "zone_name, station_code, sensor_type, reading_key, exceedance", "4-table join with exact sort order.", sql, True))

    # 2. left_join_null
    q = f"For EVERY zone in `{t['zone']}`, return zone_name, count of distinct stations, and count of advisories in `{t['advisory']}` (0 if none). Order by zone_name ascending."
    sql = (
        f"SELECT {a['zone']}.zone_name, COUNT(DISTINCT {a['station']}.station_id) AS station_cnt, "
        f"COUNT({a['advisory']}.advisory_id) AS advisory_cnt\n"
        f"FROM {t['zone']} AS {a['zone']}\n"
        f"LEFT JOIN {t['station']} AS {a['station']} ON {a['station']}.zone_id = {a['zone']}.zone_id\n"
        f"LEFT JOIN {t['advisory']} AS {a['advisory']} ON {a['advisory']}.station_id = {a['station']}.station_id\n"
        f"GROUP BY {a['zone']}.zone_id, {a['zone']}.zone_name\n"
        f"ORDER BY {a['zone']}.zone_name ASC;"
    )
    tasks.append(RawTaskSpec("left_join_null", "query", "medium", q, "zone_name, station_cnt, advisory_cnt", "Preserve zones with zero stations.", sql, True))

    # 3. cte_pipeline
    q = f"Using CTEs, compute per-sensor average non-NULL `measured_val` and total calibration count from `{t['calibration']}` (0 if none). Return sensor_id, sensor_type, rounded avg_val (2 decimals), and cal_cnt for sensors with at least 1 non-NULL reading, ordered by avg_val descending, sensor_id ascending."
    sql = (
        f"WITH rdg_avg AS (\n"
        f"  SELECT sensor_id, ROUND(AVG(measured_val), 2) AS avg_val FROM {t['reading']} WHERE measured_val IS NOT NULL GROUP BY sensor_id\n"
        f"),\n"
        f"cal_cnt AS (\n"
        f"  SELECT sensor_id, COUNT(*) AS cal_cnt FROM {t['calibration']} GROUP BY sensor_id\n"
        f")\n"
        f"SELECT {a['sensor']}.sensor_id, {a['sensor']}.sensor_type, rdg_avg.avg_val, COALESCE(cal_cnt.cal_cnt, 0) AS cal_cnt\n"
        f"FROM {t['sensor']} AS {a['sensor']}\n"
        f"JOIN rdg_avg ON rdg_avg.sensor_id = {a['sensor']}.sensor_id\n"
        f"LEFT JOIN cal_cnt ON cal_cnt.sensor_id = {a['sensor']}.sensor_id\n"
        f"ORDER BY rdg_avg.avg_val DESC, {a['sensor']}.sensor_id ASC;"
    )
    tasks.append(RawTaskSpec("cte_pipeline", "query", "hard", q, "sensor_id, sensor_type, avg_val, cal_cnt", "Avoid fan-out across readings and calibrations.", sql, True))

    # 4. window_rank
    rfn = ["DENSE_RANK()", "RANK()", "ROW_NUMBER()", "DENSE_RANK()", "RANK()"][vid]
    tie = f", {a['reading']}.reading_key ASC" if rfn == "ROW_NUMBER()" else ""
    q = f"Rank readings with non-NULL `measured_val` within each `sensor_id` by `measured_val` descending using `{rfn}`" + (" (breaking ties by `reading_key` ascending)" if tie else "") + ". Return sensor_id, reading_key, measured_val, and val_rank ordered by sensor_id ascending, val_rank ascending, reading_key ascending."
    sql = (
        f"SELECT {a['reading']}.sensor_id, {a['reading']}.reading_key, {a['reading']}.measured_val, "
        f"{rfn} OVER (PARTITION BY {a['reading']}.sensor_id ORDER BY {a['reading']}.measured_val DESC{tie}) AS val_rank\n"
        f"FROM {t['reading']} AS {a['reading']}\n"
        f"WHERE {a['reading']}.measured_val IS NOT NULL\n"
        f"ORDER BY {a['reading']}.sensor_id ASC, val_rank ASC, {a['reading']}.reading_key ASC;"
    )
    tasks.append(RawTaskSpec("window_rank", "query", "hard", q, "sensor_id, reading_key, measured_val, val_rank", "Exclude NULL measured_val.", sql, True))

    # 5. window_lag_running
    q = f"For readings with non-NULL `measured_val`, compute per-sensor step change from the prior reading (`recorded_date` ascending, `reading_id` ascending) and cumulative average rounded to 2 decimals. Return sensor_id, recorded_date, reading_key, measured_val, rounded step_delta (2 decimals, NULL for first), and running_avg. Order by sensor_id, recorded_date, reading_id."
    sql = (
        f"SELECT {a['reading']}.sensor_id, {a['reading']}.recorded_date, {a['reading']}.reading_key, {a['reading']}.measured_val, "
        f"ROUND({a['reading']}.measured_val - LAG({a['reading']}.measured_val) OVER (PARTITION BY {a['reading']}.sensor_id ORDER BY {a['reading']}.recorded_date ASC, {a['reading']}.reading_id ASC), 2) AS step_delta, "
        f"ROUND(AVG({a['reading']}.measured_val) OVER (PARTITION BY {a['reading']}.sensor_id ORDER BY {a['reading']}.recorded_date ASC, {a['reading']}.reading_id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_avg\n"
        f"FROM {t['reading']} AS {a['reading']}\n"
        f"WHERE {a['reading']}.measured_val IS NOT NULL\n"
        f"ORDER BY {a['reading']}.sensor_id ASC, {a['reading']}.recorded_date ASC, {a['reading']}.reading_id ASC;"
    )
    tasks.append(RawTaskSpec("window_lag_running", "query", "hard", q, "sensor_id, recorded_date, reading_key, measured_val, step_delta, running_avg", "Use LAG and cumulative AVG OVER.", sql, True))

    # 6. having_cond_agg
    q = f"Join `{t['sensor']}` and `{t['reading']}`, group by `sensor_type`, and keep sensor types with at least 4 readings. Return sensor_type, total_readings, ok_cnt (`quality_flag = 'ok'`), and suspect_or_gap_cnt (`quality_flag IN ('suspect', 'gap')`). Order by sensor_type ascending."
    sql = (
        f"SELECT {a['sensor']}.sensor_type, COUNT({a['reading']}.reading_id) AS total_readings, "
        f"SUM(CASE WHEN {a['reading']}.quality_flag = 'ok' THEN 1 ELSE 0 END) AS ok_cnt, "
        f"SUM(CASE WHEN {a['reading']}.quality_flag IN ('suspect', 'gap') THEN 1 ELSE 0 END) AS suspect_or_gap_cnt\n"
        f"FROM {t['sensor']} AS {a['sensor']}\n"
        f"JOIN {t['reading']} AS {a['reading']} ON {a['reading']}.sensor_id = {a['sensor']}.sensor_id\n"
        f"GROUP BY {a['sensor']}.sensor_type\n"
        f"HAVING COUNT({a['reading']}.reading_id) >= 4\n"
        f"ORDER BY {a['sensor']}.sensor_type ASC;"
    )
    tasks.append(RawTaskSpec("having_cond_agg", "query", "medium", q, "sensor_type, total_readings, ok_cnt, suspect_or_gap_cnt", "Use HAVING COUNT >= 4.", sql, True))

    # 7. correlated_subquery
    q = f"Return readings from `{t['reading']}` where `measured_val` is not NULL and strictly exceeds the average `measured_val` for the SAME `sensor_id`. Return sensor_id, reading_key, measured_val ordered by sensor_id ascending, measured_val descending, reading_key ascending."
    sql = (
        f"SELECT {a['reading']}.sensor_id, {a['reading']}.reading_key, {a['reading']}.measured_val\n"
        f"FROM {t['reading']} AS {a['reading']}\n"
        f"WHERE {a['reading']}.measured_val IS NOT NULL AND {a['reading']}.measured_val > (\n"
        f"  SELECT AVG(peer_r.measured_val) FROM {t['reading']} AS peer_r WHERE peer_r.sensor_id = {a['reading']}.sensor_id\n"
        f")\n"
        f"ORDER BY {a['reading']}.sensor_id ASC, {a['reading']}.measured_val DESC, {a['reading']}.reading_key ASC;"
    )
    tasks.append(RawTaskSpec("correlated_subquery", "query", "hard", q, "sensor_id, reading_key, measured_val", "Correlated average per sensor.", sql, True))

    # 8. exists_antijoin
    q = f"Using `NOT EXISTS`, return all sensors in `{t['sensor']}` joined with `{t['station']}` that have NO readings in `{t['reading']}`. Return station_code, sensor_id, sensor_type, and active ordered by sensor_id ascending."
    sql = (
        f"SELECT {a['station']}.station_code, {a['sensor']}.sensor_id, {a['sensor']}.sensor_type, {a['sensor']}.active\n"
        f"FROM {t['sensor']} AS {a['sensor']}\n"
        f"JOIN {t['station']} AS {a['station']} ON {a['station']}.station_id = {a['sensor']}.station_id\n"
        f"WHERE NOT EXISTS (SELECT 1 FROM {t['reading']} AS chk_r WHERE chk_r.sensor_id = {a['sensor']}.sensor_id)\n"
        f"ORDER BY {a['sensor']}.sensor_id ASC;"
    )
    tasks.append(RawTaskSpec("exists_antijoin", "query", "hard", q, "station_code, sensor_id, sensor_type, active", "Use NOT EXISTS.", sql, True))

    # 9. set_ops
    q = f"Using `UNION`, return distinct `sensor_id` values that either have a `'suspect'` reading in `{t['reading']}` OR have a calibration record with `offset_adj > 0` in `{t['calibration']}`. Order by `sensor_id` ascending."
    sql = f"SELECT sensor_id FROM {t['reading']} WHERE quality_flag = 'suspect'\nUNION\nSELECT sensor_id FROM {t['calibration']} WHERE offset_adj > 0\nORDER BY sensor_id ASC;"
    tasks.append(RawTaskSpec("set_ops", "query", "medium", q, "sensor_id", "Use UNION.", sql, True))

    # 10. date_strftime_rollup
    q = f"Roll up `{t['reading']}` by `strftime('%Y-%m', recorded_date)` for readings in 2024. Return rec_month, total_readings, non_null_readings, and rounded max `measured_val` (2 decimals). Order by rec_month ascending."
    sql = (
        f"SELECT strftime('%Y-%m', {a['reading']}.recorded_date) AS rec_month, "
        f"COUNT(*) AS total_readings, COUNT({a['reading']}.measured_val) AS non_null_readings, "
        f"ROUND(MAX({a['reading']}.measured_val), 2) AS max_val\n"
        f"FROM {t['reading']} AS {a['reading']}\n"
        f"WHERE strftime('%Y', {a['reading']}.recorded_date) = '2024'\n"
        f"GROUP BY strftime('%Y-%m', {a['reading']}.recorded_date)\n"
        f"ORDER BY rec_month ASC;"
    )
    tasks.append(RawTaskSpec("date_strftime_rollup", "query", "medium", q, "rec_month, total_readings, non_null_readings, max_val", "Filter year 2024.", sql, True))

    # 11. top_n_per_group
    q = f"Return the top 2 highest `measured_val` readings per `station_code` (excluding NULL `measured_val`, tie-break `reading_key` ascending). Return station_code, sensor_type, reading_key, measured_val, and stn_rank ordered by station_code ascending, stn_rank ascending."
    sql = (
        f"WITH stn_ranked AS (\n"
        f"  SELECT {a['station']}.station_code, {a['sensor']}.sensor_type, {a['reading']}.reading_key, {a['reading']}.measured_val, "
        f"ROW_NUMBER() OVER (PARTITION BY {a['station']}.station_code ORDER BY {a['reading']}.measured_val DESC, {a['reading']}.reading_key ASC) AS stn_rank\n"
        f"  FROM {t['reading']} AS {a['reading']}\n"
        f"  JOIN {t['sensor']} AS {a['sensor']} ON {a['sensor']}.sensor_id = {a['reading']}.sensor_id\n"
        f"  JOIN {t['station']} AS {a['station']} ON {a['station']}.station_id = {a['sensor']}.station_id\n"
        f"  WHERE {a['reading']}.measured_val IS NOT NULL\n"
        f")\n"
        f"SELECT station_code, sensor_type, reading_key, measured_val, stn_rank\n"
        f"FROM stn_ranked\n"
        f"WHERE stn_rank <= 2\n"
        f"ORDER BY station_code ASC, stn_rank ASC;"
    )
    tasks.append(RawTaskSpec("top_n_per_group", "query", "hard", q, "station_code, sensor_type, reading_key, measured_val, stn_rank", "Use CTE + ROW_NUMBER().", sql, True))

    # 12. recursive_cte
    q = f"Using `WITH RECURSIVE` over `{t['zone']}` (`parent_zone_id`), compute each zone's depth (0 for root where `parent_zone_id IS NULL`), root `zone_name`, and latitude. Return zone_id, zone_name, root_zone, latitude, and depth ordered by depth ascending, zone_id ascending."
    sql = (
        f"WITH RECURSIVE zone_tree AS (\n"
        f"  SELECT zone_id, zone_name, zone_name AS root_zone, latitude, 0 AS depth\n"
        f"  FROM {t['zone']}\n"
        f"  WHERE parent_zone_id IS NULL\n"
        f"  UNION ALL\n"
        f"  SELECT sub_zn.zone_id, sub_zn.zone_name, zt.root_zone, sub_zn.latitude, zt.depth + 1\n"
        f"  FROM {t['zone']} AS sub_zn\n"
        f"  JOIN zone_tree AS zt ON sub_zn.parent_zone_id = zt.zone_id\n"
        f")\n"
        f"SELECT zone_id, zone_name, root_zone, latitude, depth\n"
        f"FROM zone_tree\n"
        f"ORDER BY depth ASC, zone_id ASC;"
    )
    tasks.append(RawTaskSpec("recursive_cte", "query", "hard", q, "zone_id, zone_name, root_zone, latitude, depth", "Traverse parent_zone_id recursively.", sql, True))

    # 13. json_text_analytics
    q = f"Extract `$.{jkey}` from `{t['sensor']}.meta_json` (using `'unknown'` for NULL) for active sensors (`active = 1`), and return tag, sensor_cnt, avg_threshold (rounded to 1 decimal), and fw3_cnt (where `json_extract(meta_json, '$.fw_ver') = 3`). Order by tag ascending."
    sql = (
        f"SELECT COALESCE(json_extract({a['sensor']}.meta_json, '$.{jkey}'), 'unknown') AS tag, "
        f"COUNT(*) AS sensor_cnt, ROUND(AVG({a['sensor']}.warn_threshold), 1) AS avg_threshold, "
        f"SUM(CASE WHEN json_extract({a['sensor']}.meta_json, '$.fw_ver') = 3 THEN 1 ELSE 0 END) AS fw3_cnt\n"
        f"FROM {t['sensor']} AS {a['sensor']}\n"
        f"WHERE {a['sensor']}.active = 1\n"
        f"GROUP BY COALESCE(json_extract({a['sensor']}.meta_json, '$.{jkey}'), 'unknown')\n"
        f"ORDER BY tag ASC;"
    )
    tasks.append(RawTaskSpec("json_text_analytics", "query", "hard", q, "tag, sensor_cnt, avg_threshold, fw3_cnt", "Filter active = 1 and handle NULL meta_json.", sql, True))

    # 14. upsert_returning
    q = (
        f"Merge `{t['staging']}` into `{t['reading']}` on `reading_key`. Insert new rows directly. "
        f"On conflict on `reading_key`, update `measured_val = COALESCE(excluded.measured_val, {t['reading']}.measured_val)` and `quality_flag = excluded.quality_flag`. "
        f"Return `reading_key, quality_flag, measured_val` via `RETURNING`."
    )
    sql = (
        f"INSERT INTO {t['reading']} (reading_key, sensor_id, recorded_date, measured_val, quality_flag)\n"
        f"SELECT reading_key, sensor_id, recorded_date, measured_val, quality_flag\n"
        f"FROM {t['staging']} WHERE 1\n"
        f"ON CONFLICT(reading_key) DO UPDATE SET\n"
        f"  measured_val = COALESCE(excluded.measured_val, {t['reading']}.measured_val),\n"
        f"  quality_flag = excluded.quality_flag\n"
        f"RETURNING reading_key, quality_flag, measured_val;"
    )
    vsql = f"SELECT reading_key, quality_flag, measured_val FROM {t['reading']} WHERE reading_key IN ('RD-24-0001','RD-24-0005','RD-25-9001','RD-25-9002') ORDER BY reading_key;"
    tasks.append(RawTaskSpec("upsert_returning", "upsert", "hard", q, "reading_key, quality_flag, measured_val", "Use ON CONFLICT(reading_key) DO UPDATE ... RETURNING.", sql, False, include_staging=True, verify_sql=vsql, expect_returning=True))

    # 15. trigger_audit
    trig = f"trg_{d.name[:12]}_rdg_audit"
    q = f"Create an SQLite `AFTER UPDATE` trigger `{trig}` on `{t['reading']}` firing ONLY WHEN `OLD.quality_flag IS NOT NEW.quality_flag OR COALESCE(OLD.measured_val, 0) != COALESCE(NEW.measured_val, 0)`. Insert `(NEW.reading_id, OLD.quality_flag, NEW.quality_flag, ROUND(COALESCE(NEW.measured_val, 0) - COALESCE(OLD.measured_val, 0), 2))` into `{t['audit']}`."
    sql = (
        f"CREATE TRIGGER {trig}\n"
        f"AFTER UPDATE ON {t['reading']}\n"
        f"FOR EACH ROW\n"
        f"WHEN OLD.quality_flag IS NOT NEW.quality_flag OR COALESCE(OLD.measured_val, 0) != COALESCE(NEW.measured_val, 0)\n"
        f"BEGIN\n"
        f"  INSERT INTO {t['audit']} (reading_id, old_flag, new_flag, val_delta)\n"
        f"  VALUES (NEW.reading_id, OLD.quality_flag, NEW.quality_flag, ROUND(COALESCE(NEW.measured_val, 0) - COALESCE(OLD.measured_val, 0), 2));\n"
        f"END;"
    )
    post1 = f"UPDATE {t['reading']} SET quality_flag='suspect', measured_val=COALESCE(measured_val, 50)+6.25 WHERE reading_id=1;\nUPDATE {t['reading']} SET recorded_date=recorded_date WHERE reading_id=2;\nUPDATE {t['reading']} SET quality_flag='ok' WHERE reading_id=4;"
    post2 = f"UPDATE {t['reading']} SET quality_flag='ok', measured_val=88.5 WHERE reading_id=4;\nUPDATE {t['reading']} SET quality_flag=quality_flag WHERE reading_id=3;\nUPDATE {t['reading']} SET measured_val=COALESCE(measured_val, 60)-4.5 WHERE reading_id=6;"
    vsql = f"SELECT reading_id, old_flag, new_flag, val_delta FROM {t['audit']} ORDER BY audit_id ASC;"
    tasks.append(RawTaskSpec("trigger_audit", "trigger", "hard", q, "trigger DDL", "Handle NULL measured_val via COALESCE.", sql, True, include_audit=True, verify_sql=vsql, db1_post_action_sql=post1, db2_post_action_sql=post2))

    # 16. ratio_nullsafe
    q = f"For EVERY sensor in `{t['sensor']}`, compute the valid-reading percentage (`quality_flag = 'ok'` and `measured_val IS NOT NULL`, returning `0.0` if a sensor has zero readings). Return sensor_id, sensor_type, total_readings, and valid_pct (rounded to 2 decimals) ordered by sensor_id ascending."
    sql = (
        f"SELECT {a['sensor']}.sensor_id, {a['sensor']}.sensor_type, COUNT({a['reading']}.reading_id) AS total_readings, "
        f"COALESCE(ROUND(100.0 * SUM(CASE WHEN {a['reading']}.quality_flag = 'ok' AND {a['reading']}.measured_val IS NOT NULL THEN 1 ELSE 0 END) / NULLIF(COUNT({a['reading']}.reading_id), 0), 2), 0.0) AS valid_pct\n"
        f"FROM {t['sensor']} AS {a['sensor']}\n"
        f"LEFT JOIN {t['reading']} AS {a['reading']} ON {a['reading']}.sensor_id = {a['sensor']}.sensor_id\n"
        f"GROUP BY {a['sensor']}.sensor_id, {a['sensor']}.sensor_type\n"
        f"ORDER BY {a['sensor']}.sensor_id ASC;"
    )
    tasks.append(RawTaskSpec("ratio_nullsafe", "query", "hard", q, "sensor_id, sensor_type, total_readings, valid_pct", "Guard division by zero with NULLIF.", sql, True))

    return tasks


def _tournament_schedule_tasks(d: DomainSpec) -> list[RawTaskSpec]:
    t, a, v = d.tables, d.aliases, d.vocab
    vid = d.variant_id
    jkey = str(v["json_key"])
    tasks: list[RawTaskSpec] = []

    # 1. multi_hop_join (dual self-join on team for home & away!)
    q = f"Join `{t['match']}`, `{t['league']}`, `{t['venue']}`, and `{t['team']}` twice (home and away teams) for `'final'` matches where `home_score` and `away_score` are not NULL. Return league_name, venue_name, match_code, home_team, away_team, and margin (`home_score - away_score`), ordered by ABS(home_score - away_score) descending, match_code ascending."
    sql = (
        f"SELECT {a['league']}.league_name, {a['venue']}.venue_name, {a['match']}.match_code, "
        f"home_tm.team_name AS home_team, away_tm.team_name AS away_team, "
        f"({a['match']}.home_score - {a['match']}.away_score) AS margin\n"
        f"FROM {t['match']} AS {a['match']}\n"
        f"INNER JOIN {t['league']} AS {a['league']} ON {a['league']}.league_id = {a['match']}.league_id\n"
        f"INNER JOIN {t['venue']} AS {a['venue']} ON {a['venue']}.venue_id = {a['match']}.venue_id\n"
        f"INNER JOIN {t['team']} AS home_tm ON home_tm.team_id = {a['match']}.home_team_id\n"
        f"INNER JOIN {t['team']} AS away_tm ON away_tm.team_id = {a['match']}.away_team_id\n"
        f"WHERE {a['match']}.status = 'final' AND {a['match']}.home_score IS NOT NULL AND {a['match']}.away_score IS NOT NULL\n"
        f"ORDER BY ABS({a['match']}.home_score - {a['match']}.away_score) DESC, {a['match']}.match_code ASC;"
    )
    tasks.append(RawTaskSpec("multi_hop_join", "query", "medium", q, "league_name, venue_name, match_code, home_team, away_team, margin", "Join team twice for home and away names.", sql, True))

    # 2. left_join_null
    q = f"For EVERY venue in `{t['venue']}`, return venue_name, capacity, count of matches hosted, and total penalty fines in `{t['penalty']}` (0.0 if none). Order by venue_name ascending."
    sql = (
        f"SELECT {a['venue']}.venue_name, {a['venue']}.capacity, "
        f"COUNT(DISTINCT {a['match']}.match_id) AS match_cnt, "
        f"ROUND(COALESCE(SUM({a['penalty']}.fine_usd), 0.0), 2) AS total_fines\n"
        f"FROM {t['venue']} AS {a['venue']}\n"
        f"LEFT JOIN {t['match']} AS {a['match']} ON {a['match']}.venue_id = {a['venue']}.venue_id\n"
        f"LEFT JOIN {t['penalty']} AS {a['penalty']} ON {a['penalty']}.match_id = {a['match']}.match_id\n"
        f"GROUP BY {a['venue']}.venue_id, {a['venue']}.venue_name, {a['venue']}.capacity\n"
        f"ORDER BY {a['venue']}.venue_name ASC;"
    )
    tasks.append(RawTaskSpec("left_join_null", "query", "medium", q, "venue_name, capacity, match_cnt, total_fines", "Preserve venues with zero matches.", sql, True))

    # 3. cte_pipeline
    q = f"Using CTEs, compute per-team total points scored by their players in `{t['stat']}` (0.0 if none) and total disciplinary fines in `{t['penalty']}` (0.0 if none). Return team_name, total_player_pts (rounded 1 decimal), and total_fines (rounded 2 decimals) for all teams ordered by total_player_pts descending, team_name ascending."
    sql = (
        f"WITH team_pts AS (\n"
        f"  SELECT {a['player']}.team_id, ROUND(SUM({a['stat']}.points), 1) AS total_player_pts\n"
        f"  FROM {t['player']} AS {a['player']}\n"
        f"  JOIN {t['stat']} AS {a['stat']} ON {a['stat']}.player_id = {a['player']}.player_id\n"
        f"  GROUP BY {a['player']}.team_id\n"
        f"),\n"
        f"team_pen AS (\n"
        f"  SELECT team_id, ROUND(SUM(fine_usd), 2) AS total_fines FROM {t['penalty']} GROUP BY team_id\n"
        f")\n"
        f"SELECT {a['team']}.team_name, COALESCE(team_pts.total_player_pts, 0.0) AS total_player_pts, "
        f"COALESCE(team_pen.total_fines, 0.0) AS total_fines\n"
        f"FROM {t['team']} AS {a['team']}\n"
        f"LEFT JOIN team_pts ON team_pts.team_id = {a['team']}.team_id\n"
        f"LEFT JOIN team_pen ON team_pen.team_id = {a['team']}.team_id\n"
        f"ORDER BY total_player_pts DESC, {a['team']}.team_name ASC;"
    )
    tasks.append(RawTaskSpec("cte_pipeline", "query", "hard", q, "team_name, total_player_pts, total_fines", "Keep player stats and team fines in separate CTEs.", sql, True))

    # 4. window_rank
    rfn = ["DENSE_RANK()", "RANK()", "ROW_NUMBER()", "DENSE_RANK()", "RANK()"][vid]
    tie = f", {a['stat']}.stat_id ASC" if rfn == "ROW_NUMBER()" else ""
    q = f"Within each `player_id`, rank their match stat rows in `{t['stat']}` by `points` descending using `{rfn}`" + (" (breaking ties by `stat_id` ascending)" if tie else "") + ". Return player_id, match_id, points, and pts_rank ordered by player_id ascending, pts_rank ascending, match_id ascending."
    sql = (
        f"SELECT {a['stat']}.player_id, {a['stat']}.match_id, {a['stat']}.points, "
        f"{rfn} OVER (PARTITION BY {a['stat']}.player_id ORDER BY {a['stat']}.points DESC{tie}) AS pts_rank\n"
        f"FROM {t['stat']} AS {a['stat']}\n"
        f"ORDER BY {a['stat']}.player_id ASC, pts_rank ASC, {a['stat']}.match_id ASC;"
    )
    tasks.append(RawTaskSpec("window_rank", "query", "hard", q, "player_id, match_id, points, pts_rank", "Use exact ranking window function.", sql, True))

    # 5. window_lag_running
    q = f"For each player's performances in `{t['stat']}` joined to `{t['match']}`, compute cumulative `points` ordered by `match_date` ascending, `stat_id` ascending, and the prior match's `points` (NULL for first). Return player_id, match_date, match_id, points, prev_points, and rounded cum_points (1 decimal). Sort by player_id, match_date, stat_id."
    sql = (
        f"SELECT {a['stat']}.player_id, {a['match']}.match_date, {a['stat']}.match_id, {a['stat']}.points, "
        f"LAG({a['stat']}.points) OVER (PARTITION BY {a['stat']}.player_id ORDER BY {a['match']}.match_date ASC, {a['stat']}.stat_id ASC) AS prev_points, "
        f"ROUND(SUM({a['stat']}.points) OVER (PARTITION BY {a['stat']}.player_id ORDER BY {a['match']}.match_date ASC, {a['stat']}.stat_id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 1) AS cum_points\n"
        f"FROM {t['stat']} AS {a['stat']}\n"
        f"JOIN {t['match']} AS {a['match']} ON {a['match']}.match_id = {a['stat']}.match_id\n"
        f"ORDER BY {a['stat']}.player_id ASC, {a['match']}.match_date ASC, {a['stat']}.stat_id ASC;"
    )
    tasks.append(RawTaskSpec("window_lag_running", "query", "hard", q, "player_id, match_date, match_id, points, prev_points, cum_points", "Use LAG and running SUM OVER.", sql, True))

    # 6. having_cond_agg
    q = f"Join `{t['league']}` and `{t['match']}`, group by `league_name`, and keep leagues with at least 4 matches. Return league_name, total_matches, home_wins (`status = 'final' AND home_score > away_score`), and draws (`status = 'final' AND home_score = away_score`). Order by league_name ascending."
    sql = (
        f"SELECT {a['league']}.league_name, COUNT({a['match']}.match_id) AS total_matches, "
        f"SUM(CASE WHEN {a['match']}.status = 'final' AND {a['match']}.home_score > {a['match']}.away_score THEN 1 ELSE 0 END) AS home_wins, "
        f"SUM(CASE WHEN {a['match']}.status = 'final' AND {a['match']}.home_score = {a['match']}.away_score THEN 1 ELSE 0 END) AS draws\n"
        f"FROM {t['league']} AS {a['league']}\n"
        f"JOIN {t['match']} AS {a['match']} ON {a['match']}.league_id = {a['league']}.league_id\n"
        f"GROUP BY {a['league']}.league_id, {a['league']}.league_name\n"
        f"HAVING COUNT({a['match']}.match_id) >= 4\n"
        f"ORDER BY {a['league']}.league_name ASC;"
    )
    tasks.append(RawTaskSpec("having_cond_agg", "query", "medium", q, "league_name, total_matches, home_wins, draws", "Use HAVING COUNT >= 4.", sql, True))

    # 7. correlated_subquery
    q = f"Find all stat rows in `{t['stat']}` whose `points` strictly exceed the average `points` recorded in the SAME `match_id`. Return match_id, player_id, points ordered by match_id ascending, points descending, player_id ascending."
    sql = (
        f"SELECT {a['stat']}.match_id, {a['stat']}.player_id, {a['stat']}.points\n"
        f"FROM {t['stat']} AS {a['stat']}\n"
        f"WHERE {a['stat']}.points > (\n"
        f"  SELECT AVG(peer_s.points) FROM {t['stat']} AS peer_s WHERE peer_s.match_id = {a['stat']}.match_id\n"
        f")\n"
        f"ORDER BY {a['stat']}.match_id ASC, {a['stat']}.points DESC, {a['stat']}.player_id ASC;"
    )
    tasks.append(RawTaskSpec("correlated_subquery", "query", "hard", q, "match_id, player_id, points", "Correlated average per match.", sql, True))

    # 8. exists_antijoin
    q = f"Using `NOT EXISTS`, return all players in `{t['player']}` who have NO stat rows in `{t['stat']}`. Return player_id, player_name, and role_name ordered by player_id ascending."
    sql = (
        f"SELECT {a['player']}.player_id, {a['player']}.player_name, {a['player']}.role_name\n"
        f"FROM {t['player']} AS {a['player']}\n"
        f"WHERE NOT EXISTS (SELECT 1 FROM {t['stat']} AS chk_s WHERE chk_s.player_id = {a['player']}.player_id)\n"
        f"ORDER BY {a['player']}.player_id ASC;"
    )
    tasks.append(RawTaskSpec("exists_antijoin", "query", "hard", q, "player_id, player_name, role_name", "Use NOT EXISTS.", sql, True))

    # 9. set_ops
    q = f"Using `EXCEPT`, return `match_id` values with status `'final'` in `{t['match']}` EXCEPT those that had a disciplinary penalty in `{t['penalty']}`. Order by `match_id` ascending."
    sql = f"SELECT match_id FROM {t['match']} WHERE status = 'final'\nEXCEPT\nSELECT match_id FROM {t['penalty']}\nORDER BY match_id ASC;"
    tasks.append(RawTaskSpec("set_ops", "query", "medium", q, "match_id", "Use EXCEPT.", sql, True))

    # 10. date_strftime_rollup
    q = f"Roll up `'final'` matches in `{t['match']}` by `strftime('%Y-%m', match_date)` for matches in 2024. Return match_month, final_matches, and sum of `home_score + away_score`. Order by match_month ascending."
    sql = (
        f"SELECT strftime('%Y-%m', {a['match']}.match_date) AS match_month, "
        f"COUNT(*) AS final_matches, SUM({a['match']}.home_score + {a['match']}.away_score) AS total_points\n"
        f"FROM {t['match']} AS {a['match']}\n"
        f"WHERE {a['match']}.status = 'final' AND strftime('%Y', {a['match']}.match_date) = '2024'\n"
        f"GROUP BY strftime('%Y-%m', {a['match']}.match_date)\n"
        f"ORDER BY match_month ASC;"
    )
    tasks.append(RawTaskSpec("date_strftime_rollup", "query", "medium", q, "match_month, final_matches, total_points", "Filter status = 'final' and year 2024.", sql, True))

    # 11. top_n_per_group
    q = f"Find the top 2 highest-scoring individual performances (`points` descending, tie-break `stat_id` ascending) per player `role_name`. Return role_name, player_name, match_id, points, and role_rank ordered by role_name ascending, role_rank ascending."
    sql = (
        f"WITH role_ranked AS (\n"
        f"  SELECT {a['player']}.role_name, {a['player']}.player_name, {a['stat']}.match_id, {a['stat']}.points, "
        f"ROW_NUMBER() OVER (PARTITION BY {a['player']}.role_name ORDER BY {a['stat']}.points DESC, {a['stat']}.stat_id ASC) AS role_rank\n"
        f"  FROM {t['stat']} AS {a['stat']}\n"
        f"  JOIN {t['player']} AS {a['player']} ON {a['player']}.player_id = {a['stat']}.player_id\n"
        f")\n"
        f"SELECT role_name, player_name, match_id, points, role_rank\n"
        f"FROM role_ranked\n"
        f"WHERE role_rank <= 2\n"
        f"ORDER BY role_name ASC, role_rank ASC;"
    )
    tasks.append(RawTaskSpec("top_n_per_group", "query", "hard", q, "role_name, player_name, match_id, points, role_rank", "Use CTE + ROW_NUMBER().", sql, True))

    # 12. recursive_cte
    q = f"Using `WITH RECURSIVE` over `{t['league']}` (`parent_league_id`), walk from root leagues (`parent_league_id IS NULL`) down the tier hierarchy, tracking `depth` (0 for root), `tier_rank`, and full path separated by `' -> '`. Return league_id, tier_rank, depth, and tier_path ordered by depth ascending, league_id ascending."
    sql = (
        f"WITH RECURSIVE lg_tree AS (\n"
        f"  SELECT league_id, tier_rank, 0 AS depth, league_name AS tier_path\n"
        f"  FROM {t['league']}\n"
        f"  WHERE parent_league_id IS NULL\n"
        f"  UNION ALL\n"
        f"  SELECT sub_lg.league_id, sub_lg.tier_rank, lt.depth + 1, lt.tier_path || ' -> ' || sub_lg.league_name\n"
        f"  FROM {t['league']} AS sub_lg\n"
        f"  JOIN lg_tree AS lt ON sub_lg.parent_league_id = lt.league_id\n"
        f")\n"
        f"SELECT league_id, tier_rank, depth, tier_path\n"
        f"FROM lg_tree\n"
        f"ORDER BY depth ASC, league_id ASC;"
    )
    tasks.append(RawTaskSpec("recursive_cte", "query", "hard", q, "league_id, tier_rank, depth, tier_path", "Traverse parent_league_id recursively.", sql, True))

    # 13. json_text_analytics
    q = f"Extract `$.{jkey}` from `{t['match']}.meta_json` (replacing NULL with `'unknown'`) for `'final'` matches and summarize by tag: return tag, match_cnt, and broadcast_cnt (where `json_extract(meta_json, '$.broadcast') = 1`). Order by tag ascending."
    sql = (
        f"SELECT COALESCE(json_extract({a['match']}.meta_json, '$.{jkey}'), 'unknown') AS tag, "
        f"COUNT(*) AS match_cnt, "
        f"SUM(CASE WHEN json_extract({a['match']}.meta_json, '$.broadcast') = 1 THEN 1 ELSE 0 END) AS broadcast_cnt\n"
        f"FROM {t['match']} AS {a['match']}\n"
        f"WHERE {a['match']}.status = 'final'\n"
        f"GROUP BY COALESCE(json_extract({a['match']}.meta_json, '$.{jkey}'), 'unknown')\n"
        f"ORDER BY tag ASC;"
    )
    tasks.append(RawTaskSpec("json_text_analytics", "query", "hard", q, "tag, match_cnt, broadcast_cnt", "Filter status = 'final' and handle NULL meta_json.", sql, True))

    # 14. upsert_returning
    q = (
        f"Merge `{t['staging']}` into `{t['match']}` on `match_code`. Insert new matches directly. "
        f"On conflict on `match_code`, update `home_score = excluded.home_score`, `away_score = excluded.away_score`, and `status = excluded.status`. "
        f"Return `match_code, status, home_score, away_score` via `RETURNING`."
    )
    sql = (
        f"INSERT INTO {t['match']} (match_code, league_id, venue_id, home_team_id, away_team_id, match_date, home_score, away_score, status, meta_json)\n"
        f"SELECT match_code, league_id, venue_id, home_team_id, away_team_id, match_date, home_score, away_score, status, meta_json\n"
        f"FROM {t['staging']} WHERE 1\n"
        f"ON CONFLICT(match_code) DO UPDATE SET\n"
        f"  home_score = excluded.home_score,\n"
        f"  away_score = excluded.away_score,\n"
        f"  status = excluded.status\n"
        f"RETURNING match_code, status, home_score, away_score;"
    )
    vsql = f"SELECT match_code, status, home_score, away_score FROM {t['match']} WHERE match_code IN ('MCH-24-001','MCH-24-016','MCH-25-901','MCH-25-902') ORDER BY match_code;"
    tasks.append(RawTaskSpec("upsert_returning", "upsert", "hard", q, "match_code, status, home_score, away_score", "Use ON CONFLICT(match_code) DO UPDATE ... RETURNING.", sql, False, include_staging=True, verify_sql=vsql, expect_returning=True))

    # 15. trigger_audit
    trig = f"trg_{d.name[:12]}_mch_audit"
    q = f"Create an SQLite `AFTER UPDATE` trigger `{trig}` on `{t['match']}` firing ONLY WHEN `OLD.status IS NOT NEW.status OR COALESCE(OLD.home_score, 0) != COALESCE(NEW.home_score, 0)`. Insert `(NEW.match_id, OLD.status, NEW.status, COALESCE(NEW.home_score, 0) - COALESCE(OLD.home_score, 0))` into `{t['audit']}`."
    sql = (
        f"CREATE TRIGGER {trig}\n"
        f"AFTER UPDATE ON {t['match']}\n"
        f"FOR EACH ROW\n"
        f"WHEN OLD.status IS NOT NEW.status OR COALESCE(OLD.home_score, 0) != COALESCE(NEW.home_score, 0)\n"
        f"BEGIN\n"
        f"  INSERT INTO {t['audit']} (match_id, old_status, new_status, score_delta)\n"
        f"  VALUES (NEW.match_id, OLD.status, NEW.status, COALESCE(NEW.home_score, 0) - COALESCE(OLD.home_score, 0));\n"
        f"END;"
    )
    post1 = f"UPDATE {t['match']} SET status='final', home_score=18, away_score=15 WHERE match_id=16;\nUPDATE {t['match']} SET match_date=match_date WHERE match_id=2;\nUPDATE {t['match']} SET home_score=COALESCE(home_score, 0)+2 WHERE match_id=3;"
    post2 = f"UPDATE {t['match']} SET status='final', home_score=22, away_score=19 WHERE match_id=17;\nUPDATE {t['match']} SET status=status WHERE match_id=1;\nUPDATE {t['match']} SET status='forfeit' WHERE match_id=18;"
    vsql = f"SELECT match_id, old_status, new_status, score_delta FROM {t['audit']} ORDER BY audit_id ASC;"
    tasks.append(RawTaskSpec("trigger_audit", "trigger", "hard", q, "trigger DDL", "Handle NULL home_score with COALESCE.", sql, True, include_audit=True, verify_sql=vsql, db1_post_action_sql=post1, db2_post_action_sql=post2))

    # 16. ratio_nullsafe
    q = f"For EVERY team in `{t['team']}`, compute the home win percentage across their `'final'` home matches (`COALESCE(ROUND(100.0 * home_wins / NULLIF(final_home_matches, 0), 2), 0.0)`). Return team_name, final_home_matches, and home_win_pct ordered by team_name ascending."
    sql = (
        f"SELECT {a['team']}.team_name, COUNT({a['match']}.match_id) AS final_home_matches, "
        f"COALESCE(ROUND(100.0 * SUM(CASE WHEN {a['match']}.home_score > {a['match']}.away_score THEN 1 ELSE 0 END) / NULLIF(COUNT({a['match']}.match_id), 0), 2), 0.0) AS home_win_pct\n"
        f"FROM {t['team']} AS {a['team']}\n"
        f"LEFT JOIN {t['match']} AS {a['match']} ON {a['match']}.home_team_id = {a['team']}.team_id AND {a['match']}.status = 'final'\n"
        f"GROUP BY {a['team']}.team_id, {a['team']}.team_name\n"
        f"ORDER BY {a['team']}.team_name ASC;"
    )
    tasks.append(RawTaskSpec("ratio_nullsafe", "query", "hard", q, "team_name, final_home_matches, home_win_pct", "Guard division by zero with NULLIF.", sql, True))

    return tasks


PART2_TASK_BUILDERS = {
    "supply_batch": _supply_batch_tasks,
    "catalog_circulation": _catalog_circulation_tasks,
    "telemetry_timeseries": _telemetry_timeseries_tasks,
    "tournament_schedule": _tournament_schedule_tasks,
}
