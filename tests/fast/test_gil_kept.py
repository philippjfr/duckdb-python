"""Calls that wait for no engine lock keep the GIL.

A call that gives up the GIL lets a busy Python thread take it, and the caller gets it back only after the switch
interval. With a long interval, a call that gives it up takes about that long, so these tests need no fine timing.
"""

import sys
import threading
import time

import pytest

import duckdb
from duckdb.sqltypes import DuckDBPyType

SWITCH_INTERVAL = 1.0
CALLS = 5

pytestmark = pytest.mark.skipif(
    hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled(),
    reason="without the GIL another thread takes nothing from the caller",
)


def elapsed_beside_a_busy_thread(call, calls: int = CALLS) -> float:
    call()
    previous = sys.getswitchinterval()
    sys.setswitchinterval(SWITCH_INTERVAL)
    stop = threading.Event()
    started = threading.Event()

    def spin() -> None:
        started.set()
        while not stop.is_set():
            pass

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    try:
        # The spinner has run, and this thread has the GIL back for a whole switch interval
        started.wait()
        start = time.perf_counter()
        for _ in range(calls):
            call()
        return time.perf_counter() - start
    finally:
        stop.set()
        spinner.join()
        sys.setswitchinterval(previous)


def test_a_built_in_type_name_parses_without_giving_up_the_gil():
    con = duckdb.connect()
    # A transaction that has ended leaves the connection between transactions again
    con.execute("BEGIN")
    con.execute("COMMIT")

    def parse() -> None:
        con.type("INTEGER")
        con.sqltype("STRUCT(a INTEGER, b VARCHAR[])")
        duckdb.sqltype("MAP(VARCHAR, DECIMAL(10, 2))", connection=con)
        DuckDBPyType("TIMESTAMP WITH TIME ZONE")
        con.list_type("INTEGER")

    assert elapsed_beside_a_busy_thread(parse) < SWITCH_INTERVAL / 2


def test_appending_a_row_keeps_the_gil():
    # Giving the GIL up for a moment only rarely lets the busy thread in, so this takes many rows. They are cleared
    # before the appender stages enough to move them into its buffer, which gives the GIL up.
    con = duckdb.connect()
    con.execute("CREATE TABLE t (a BIGINT, b VARCHAR)")
    appender = con.appender("t")
    staged = 0

    def append() -> None:
        nonlocal staged
        appender.append_row(1, "x")
        staged += 1
        if staged == 1000:
            appender.clear()
            staged = 0

    assert elapsed_beside_a_busy_thread(append, 20_000) < SWITCH_INTERVAL / 2
    appender.flush()
    assert con.sql("SELECT count(*) FROM t").fetchall() == [(staged,)]


def test_reading_profiling_information_keeps_the_gil():
    con = duckdb.connect()
    con.execute("SET enable_profiling = 'no_output'")
    con.execute("SELECT 42").fetchall()
    assert elapsed_beside_a_busy_thread(con.get_profiling_information) < SWITCH_INTERVAL / 2
    assert "42" in con.get_profiling_information()
