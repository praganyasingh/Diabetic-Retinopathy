"""
Lightweight analytics store: every screening logs patient age, gender,
predicted severity, and confidence to a single SQLite file — no database
server needed, which matters for an offline/rural deployment.
"""

import os
import sqlite3
import datetime
from contextlib import contextmanager

from src.config import ANALYTICS_DB_PATH, CLASS_NAMES, REFERABLE_GRADES

CLASS_ORDER = CLASS_NAMES

AGE_BUCKETS = [
    (0, 18, "0-17"),
    (18, 31, "18-30"),
    (31, 46, "31-45"),
    (46, 61, "46-60"),
    (61, 76, "61-75"),
    (76, 200, "76+"),
]


def get_age_group(age: int) -> str:
    for low, high, label in AGE_BUCKETS:
        if low <= age < high:
            return label
    return "Unknown"


@contextmanager
def _connect():
    os.makedirs(os.path.dirname(ANALYTICS_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(ANALYTICS_DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT,
                age INTEGER,
                age_group TEXT,
                gender TEXT,
                prediction TEXT,
                confidence REAL,
                created_at TEXT
            )
            """
        )


def add_record(filename: str, age: int, gender: str, prediction: str, confidence: float):
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO records (filename, age, age_group, gender, prediction, confidence, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (filename, age, get_age_group(age), gender, prediction, confidence,
             datetime.datetime.utcnow().isoformat()),
        )


def get_all_records() -> list:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM records ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


def get_analytics_summary() -> dict:
    records = get_all_records()
    total = len(records)

    severity_distribution = {c: 0 for c in CLASS_ORDER}
    by_age_group = {}
    by_gender = {}
    age_sum_by_severity = {c: 0 for c in CLASS_ORDER}
    age_count_by_severity = {c: 0 for c in CLASS_ORDER}

    for r in records:
        pred = r["prediction"]
        severity_distribution.setdefault(pred, 0)
        severity_distribution[pred] += 1

        ag = r["age_group"]
        by_age_group.setdefault(ag, {c: 0 for c in CLASS_ORDER})
        by_age_group[ag].setdefault(pred, 0)
        by_age_group[ag][pred] += 1

        gender = r["gender"] or "Unspecified"
        by_gender.setdefault(gender, {c: 0 for c in CLASS_ORDER})
        by_gender[gender].setdefault(pred, 0)
        by_gender[gender][pred] += 1

        if pred in age_sum_by_severity:
            age_sum_by_severity[pred] += r["age"]
            age_count_by_severity[pred] += 1

    average_age_by_severity = {
        c: round(age_sum_by_severity[c] / age_count_by_severity[c], 1)
        if age_count_by_severity[c] > 0 else None
        for c in CLASS_ORDER
    }

    # Derived from config.REFERABLE_GRADES rather than hardcoded class-name
    # strings, so this doesn't silently break if CLASS_NAMES ever changes
    # (e.g. switching between the binary and 5-grade framing).
    referable_classes = {CLASS_ORDER[g] for g in REFERABLE_GRADES}
    most_affected_age_group = None
    best_rate = -1
    age_group_totals = {}
    for ag, dist in by_age_group.items():
        group_total = sum(dist.values())
        age_group_totals[ag] = group_total
        if group_total == 0:
            continue
        referable_count = sum(v for k, v in dist.items() if k in referable_classes)
        rate = referable_count / group_total
        if rate > best_rate:
            best_rate = rate
            most_affected_age_group = ag

    return {
        "total_records": total,
        "severity_distribution": severity_distribution,
        "by_age_group": by_age_group,
        "by_gender": by_gender,
        "age_group_totals": age_group_totals,
        "average_age_by_severity": average_age_by_severity,
        "most_affected_age_group": most_affected_age_group,
        "most_affected_age_group_referable_rate": (
            round(best_rate * 100, 1) if most_affected_age_group else None
        ),
        "class_order": CLASS_ORDER,
    }
