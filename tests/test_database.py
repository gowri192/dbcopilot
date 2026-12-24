import datetime
import decimal
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from app.database import (
    Database, ForeignKey, QueryError, SecurityConfigError,
    make_engine, plain_value, reflect_schema, secure_connection,
)

DDL = [
    "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL)",
    "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), total NUMERIC)",
    "CREATE TABLE order_items (order_id INTEGER REFERENCES orders(id), product TEXT, qty INTEGER)",
]


@pytest.fixture
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 't.db'}")
    with eng.begin() as conn:
        for stmt in DDL:
            conn.exec_driver_sql(stmt)
        conn.exec_driver_sql("INSERT INTO customers VALUES (1,'Ann'),(2,'Bob'),(3,'Cy')")
        conn.exec_driver_sql("INSERT INTO orders VALUES (1,1,10.5),(2,2,20)")
    return eng


# ---------------------------------------------------------------- schema reflection
def test_reflects_tables_keys_and_foreign_keys(engine):
    snap = reflect_schema(engine)
    assert set(snap.tables) == {"main.customers", "main.orders", "main.order_items"}
    orders = snap.tables["main.orders"]
    assert orders.primary_key == ("id",)
    assert orders.foreign_keys == (ForeignKey(("customer_id",), "main", "customers", ("id",)),)
    assert snap.tables["main.order_items"].primary_key == ()


def test_catalog_has_the_shape_the_validator_expects(engine):
    cat = reflect_schema(engine).catalog()
    assert cat["main.orders"] == ["id", "customer_id", "total"]


def test_fingerprint_is_stable_and_changes_with_the_schema(engine):
    first = reflect_schema(engine).fingerprint
    assert reflect_schema(engine).fingerprint == first
    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE customers ADD COLUMN country TEXT")
    assert reflect_schema(engine).fingerprint != first


# ---------------------------------------------------------------- execution
def test_execute_returns_columns_and_rows(engine):
    r = Database(engine, max_rows=10).execute("SELECT id, name FROM customers ORDER BY id")
    assert r.columns == ["id", "name"]
    assert r.rows == [[1, "Ann"], [2, "Bob"], [3, "Cy"]] and r.truncated is False


def test_row_cap_and_truncation_flag(engine):
    assert Database(engine, max_rows=2).execute("SELECT id FROM customers ORDER BY id").truncated is True
    r = Database(engine, max_rows=3).execute("SELECT id FROM customers ORDER BY id")
    assert len(r.rows) == 3 and r.truncated is False        # exactly at the cap is not truncated


def test_always_rolls_back_even_if_a_write_got_through(engine):
    db = Database(engine, max_rows=10)
    with pytest.raises(QueryError):                          # an INSERT returns no rows
        db.execute("INSERT INTO customers VALUES (9, 'Zed')")
    assert len(db.execute("SELECT id FROM customers").rows) == 3


def test_errors_never_leak_names_or_driver_text(engine):
    with pytest.raises(QueryError) as exc:
        Database(engine, max_rows=10).execute("SELECT x FROM secret_table_name")
    assert exc.value.code == "DB_ERROR"
    assert "secret_table_name" not in str(exc.value)


# ---------------------------------------------------------------- snapshot cache
class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def test_snapshot_is_cached_then_refreshed(engine):
    clock, calls = Clock(), []

    def reflector(eng):
        calls.append(1)
        return reflect_schema(eng)

    db = Database(engine, max_rows=10, clock=clock, reflector=reflector)
    db.snapshot(); db.snapshot()
    assert len(calls) == 1                                   # second call used the cache
    clock.t = 6.0
    db.snapshot()
    assert len(calls) == 2                                   # cache expired after 5 s
    db.snapshot(force=True)
    assert len(calls) == 3                                   # force always reloads


def test_schema_change_appears_after_expiry(engine):
    clock = Clock()
    db = Database(engine, max_rows=10, clock=clock)
    assert "main.extra" not in db.snapshot().tables
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE extra (id INTEGER)")
    assert "main.extra" not in db.snapshot().tables          # still cached
    clock.t = 6.0
    assert "main.extra" in db.snapshot().tables


# ---------------------------------------------------------------- restricted identity (fake driver)
class FakeCursor:
    def __init__(self, conn):
        self.conn, self.last = conn, ""

    def execute(self, sql):
        self.conn.executed.append(sql)
        self.last = sql

    def fetchone(self):
        if "USER_NAME" in self.last:
            return (self.conn.user_name,)
        if "HAS_PERMS_BY_NAME" in self.last:
            return self.conn.perms
        return None

    def close(self):
        pass


class FakeConn:
    def __init__(self, user_name="copilot_reader", perms=(0, 0, 0)):
        self.user_name, self.perms = user_name, perms
        self.executed, self.timeout, self.committed = [], None, False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.committed = True


def test_secure_connection_impersonates_then_verifies():
    conn = FakeConn()
    secure_connection(conn, "copilot_reader", 5000)
    assert conn.executed[0] == "EXECUTE AS USER = N'copilot_reader' WITH NO REVERT"
    assert "SET LOCK_TIMEOUT 5000" in conn.executed
    assert conn.timeout == 5 and conn.committed is True


def test_timeout_rounds_up_to_whole_seconds():
    conn = FakeConn()
    secure_connection(conn, "copilot_reader", 1500)
    assert conn.timeout == 2


def test_refuses_when_identity_does_not_match():
    with pytest.raises(SecurityConfigError):
        secure_connection(FakeConn(user_name="dbo"), "copilot_reader", 5000)


@pytest.mark.parametrize("perms", [(1, 0, 0), (0, 1, 0), (0, 0, 2)])
def test_refuses_when_user_has_too_many_rights(perms):
    with pytest.raises(SecurityConfigError, match="grant_read_access"):
        secure_connection(FakeConn(perms=perms), "copilot_reader", 5000)


@pytest.mark.parametrize("user", ["x'; DROP TABLE t; --", "a b", "1abc", ""])
def test_bad_user_name_is_refused_before_any_sql(user):
    conn = FakeConn()
    with pytest.raises(SecurityConfigError):
        secure_connection(conn, user, 5000)
    assert conn.executed == []


def test_make_engine_has_no_pool_and_does_not_connect(settings):
    engine = make_engine(settings)
    assert isinstance(engine.pool, NullPool)


# ---------------------------------------------------------------- JSON-safe values
@pytest.mark.parametrize("value,expected", [
    (None, None), (3, 3), (2.5, 2.5), (True, True), ("x", "x"),
    (decimal.Decimal("1.50"), "1.50"),
    (datetime.datetime(2026, 1, 2, 3, 4, 5), "2026-01-02T03:04:05"),
    (datetime.date(2026, 1, 2), "2026-01-02"),
    (b"\x0a\x0b", "0x0a0b"),
    (b"\x01" * 40, "0x" + "01" * 32 + "..."),
])
def test_plain_value(value, expected):
    assert plain_value(value) == expected


def test_plain_value_falls_back_to_text():
    u = uuid.uuid4()
    assert plain_value(u) == str(u)