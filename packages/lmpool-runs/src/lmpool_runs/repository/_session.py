
from __future__ import annotations

import sqlite3
import threading
from decimal import Decimal
from typing import Any, Literal


class _RepositorySession:
    def __init__(self, connection: sqlite3.Connection, lock: threading.RLock) -> None:
        self.connection = connection
        self.lock = lock

    def __enter__(self) -> sqlite3.Connection:
        self.lock.acquire()
        self.nested = self.connection.in_transaction
        return self.connection

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object | None,
    ) -> Literal[False]:
        try:
            if self.nested:
                return False
            if exc_type is None:
                self.connection.commit()
            else:
                self.connection.rollback()
        finally:
            self.lock.release()
        return False


def _sum_money_column(
    db: sqlite3.Connection,
    sql: str,
    params: tuple[Any, ...],
) -> Decimal:
    total = Decimal(0)
    for row in db.execute(sql, params):
        value = row[0]
        if value is None:
            continue
        total += Decimal(str(value))
    return total


def _sum_money_columns(
    db: sqlite3.Connection,
    sql: str,
    params: tuple[Any, ...],
    *,
    column_count: int,
) -> tuple[Decimal, ...]:
    totals = [Decimal(0) for _ in range(column_count)]
    for row in db.execute(sql, params):
        for index in range(column_count):
            value = row[index]
            if value is None:
                continue
            totals[index] += Decimal(str(value))
    return tuple(totals)


def _decimal_add(
    db: sqlite3.Connection,
    select_sql: str,
    params: tuple[Any, ...],
    delta: Decimal,
) -> Decimal:
    row = db.execute(select_sql, params).fetchone()
    current = Decimal(0) if row is None or row[0] is None else Decimal(str(row[0]))
    return current + delta
