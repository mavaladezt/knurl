"""Exercise all new families without requiring generated JSONL in git."""

from data import generate_train_sql_v2_extra as extra
from training.build_lang_bundle import Audit, units


def test_sql_v2_isolation_and_repairs():
    tasks = extra.generate()
    samples = {t.error_code: t for t in tasks}
    assert len(tasks) == len({t.task_id for t in tasks}) == 400
    assert len(samples) == 25
    extra.audit(tasks)

    audit = Audit(extra.DATA, "sql_v2")
    for task in tasks:
        row = dict(task.to_dict(), family_id=task.error_code)
        audit.check(row, units(row, "sql"))
    assert audit.finish()["overlaps"] == 0

    config = extra.load_sql_rewards_config()
    for task in samples.values():
        assert task.extra_cases
        extra.verify(task, config)
        assert task.compiler_error
