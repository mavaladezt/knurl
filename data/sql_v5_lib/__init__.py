"""Clean-room SQL-v5 verified self-distillation library for Knurl Round 2."""

from .domains import DOMAINS, DomainSpec, get_domains
from .tasks import SqlTask, build_all_tasks
from .verifier import VerificationResult, extract_sql_from_response, verify_candidate_sql

__all__ = [
    "DOMAINS",
    "DomainSpec",
    "SqlTask",
    "VerificationResult",
    "build_all_tasks",
    "extract_sql_from_response",
    "get_domains",
    "verify_candidate_sql",
]
