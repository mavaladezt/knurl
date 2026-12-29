"""Unified SQL-v5 task builder combining all 50 domains x 16 archetypes = 800 clean-room tasks."""

from __future__ import annotations

from dataclasses import dataclass

from .domains import DomainSpec, get_domains
from .prompts import format_task_prompts
from .tasks_part1 import PART1_TASK_BUILDERS
from .tasks_part2 import PART2_TASK_BUILDERS
from .topologies import build_topology_dbs

ALL_TASK_BUILDERS = {**PART1_TASK_BUILDERS, **PART2_TASK_BUILDERS}


@dataclass(frozen=True)
class SqlTask:
    task_id: str
    split: str  # "train" or "val"
    domain: str
    topology: str
    archetype: str
    family: str  # f"{domain}_{archetype}" — guaranteed disjoint between train and val
    kind: str  # "query" | "upsert" | "trigger"
    difficulty: str  # "medium" | "hard"
    system_prompt: str
    user_prompt: str
    oracle_sql: str
    schema_sql: str
    db1_seed_sql: str
    db2_seed_sql: str
    order_sensitive: bool
    verify_sql: str | None = None
    db1_post_action_sql: str | None = None
    db2_post_action_sql: str | None = None
    expect_returning: bool = False


def build_domain_tasks(domain: DomainSpec) -> list[SqlTask]:
    raw_specs = ALL_TASK_BUILDERS[domain.topology](domain)
    # Cache topology DBs per (include_staging, include_audit) combo for speed
    db_cache = {}
    out: list[SqlTask] = []
    for raw in raw_specs:
        key = (raw.include_staging, raw.include_audit)
        if key not in db_cache:
            db_cache[key] = build_topology_dbs(
                domain,
                include_staging=raw.include_staging,
                include_audit=raw.include_audit,
            )
        dbs = db_cache[key]
        task_id = f"sqlv5_{domain.split}_{domain.name}_{raw.archetype}"
        family = f"{domain.name}_{raw.archetype}"
        sys_p, usr_p = format_task_prompts(
            task_id=task_id,
            domain_title=domain.title,
            kind=raw.kind,
            schema_sql=dbs.schema_sql,
            schema_with_hints=dbs.schema_with_hints,
            question=raw.question,
            columns=raw.columns,
            notes=raw.notes,
        )
        out.append(
            SqlTask(
                task_id=task_id,
                split=domain.split,
                domain=domain.name,
                topology=domain.topology,
                archetype=raw.archetype,
                family=family,
                kind=raw.kind,
                difficulty=raw.difficulty,
                system_prompt=sys_p,
                user_prompt=usr_p,
                oracle_sql=raw.oracle_sql,
                schema_sql=dbs.schema_sql,
                db1_seed_sql=dbs.db1_seed_sql,
                db2_seed_sql=dbs.db2_seed_sql,
                order_sensitive=raw.order_sensitive,
                verify_sql=raw.verify_sql,
                db1_post_action_sql=raw.db1_post_action_sql,
                db2_post_action_sql=raw.db2_post_action_sql,
                expect_returning=raw.expect_returning,
            )
        )
    return out


def build_all_tasks(split: str | None = None) -> list[SqlTask]:
    """Return tasks interleaved round-robin across domains (train first, then val)
    so --limit N gets broad domain & archetype coverage immediately."""
    domains = get_domains(split)
    train_doms = [d for d in domains if d.split == "train"]
    val_doms = [d for d in domains if d.split == "val"]

    def _interleave(dom_list: list[DomainSpec]) -> list[SqlTask]:
        per_dom = [build_domain_tasks(d) for d in dom_list]
        if not per_dom:
            return []
        max_len = max(len(x) for x in per_dom)
        merged: list[SqlTask] = []
        for i in range(max_len):
            for bucket in per_dom:
                if i < len(bucket):
                    merged.append(bucket[i])
        return merged

    return _interleave(train_doms) + _interleave(val_doms)
