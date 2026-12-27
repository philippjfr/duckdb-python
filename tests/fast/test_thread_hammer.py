# ruff: noqa: F841
"""Thread hammers for state that threads share through the binding.

Each scenario runs in a fresh interpreter, so a hang or an interpreter abort fails one test instead of the run, and a
hang ends at a deadline with every thread's stack. Threads meet at a barrier before every round, so their calls
overlap as much as the scheduler allows.

DUCKDB_HAMMER_ROUNDS sets the rounds per scenario.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import threading
import traceback

import pytest

pytestmark = pytest.mark.xfail(
    condition=platform.system() == "Emscripten",
    reason="Emscripten builds cannot use threads",
)

ROUNDS = int(os.environ.get("DUCKDB_HAMMER_ROUNDS", "200"))
THREADS = 8
# A child that hangs dumps every thread's stack and exits once this many seconds have passed
DEADLINE = 240
DONE = "HAMMER DONE"


SCENARIOS = [
    ("one_connection", ROUNDS),
    ("close_while_held", ROUNDS),
]


@pytest.mark.parametrize(("scenario", "rounds"), SCENARIOS, ids=[scenario for scenario, _ in SCENARIOS])
def test_hammer(scenario: str, rounds: int) -> None:
    command = [sys.executable, __file__, scenario, str(rounds), str(THREADS)]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = child.communicate(timeout=DEADLINE + 60)
    except subprocess.TimeoutExpired:
        child.kill()
        out, err = child.communicate()
    assert child.returncode == 0, f"exit status {child.returncode}\n{out[-2000:]}\n{err[-8000:]}"
    assert DONE in out, f"{out[-2000:]}\n{err[-8000:]}"


# Everything below runs in the child interpreter.


class _Hammer:
    """Runs work(index, round) on every thread for each round.

    The threads meet at a barrier before each round. The first error a thread raises is kept and ends the run.
    """

    def __init__(self, threads: int, rounds: int, before_round=None) -> None:
        self.threads = threads
        self.rounds = rounds
        self.barrier = threading.Barrier(threads)
        # Runs on one thread while all wait, before the round starts
        self.before = threading.Barrier(threads, action=before_round) if before_round else None
        self.errors: list[str] = []

    def run(self, work) -> None:
        def body(index: int) -> None:
            try:
                for round_index in range(self.rounds):
                    if self.before is not None:
                        self.before.wait()
                    self.barrier.wait()
                    work(index, round_index)
            except threading.BrokenBarrierError:
                pass
            except BaseException:
                self.errors.append(f"thread {index}:\n{traceback.format_exc()}")
                self.barrier.abort()
                if self.before is not None:
                    self.before.abort()

        workers = [threading.Thread(target=body, args=(index,)) for index in range(self.threads)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        if self.errors:
            raise AssertionError(self.errors[0])


def _allowed(error: BaseException, *needles: str) -> bool:
    import duckdb

    if not isinstance(error, duckdb.Error):
        return False
    message = str(error)
    return any(needle in message for needle in needles)


CLOSED = ("closed", "Connection has already been closed", "No open result set")
BUSY = ("busy with another call", "inside a query cannot use that query's connection")
UNFINISHED = ("unfinished result from execute()",)


def one_connection(rounds: int, threads: int) -> None:
    """Every thread calls one connection object, while another thread keeps collecting garbage.

    Between them the threads call every public method of the connection but close() and those that need the network
    or packages the tests do not install. The calls are refused while the connection is busy; none may hang or fail
    otherwise.
    """
    import collections
    import contextlib
    import gc
    import io
    import time
    import warnings

    import pyarrow as pa
    import pyarrow.parquet as pq
    from fsspec.implementations.memory import MemoryFileSystem

    import duckdb
    import numpy as np
    import pandas as pd

    rows = 5000
    expected = sum(range(rows))
    warnings.filterwarnings("ignore", message="Arrow output on a DB-API result")
    con = duckdb.connect(config={"threads": 4})
    con.execute(f"CREATE TABLE t AS SELECT range AS a FROM range({rows})")
    con.execute("CREATE TABLE app (a BIGINT)")
    con.execute("CREATE TABLE checked (a BIGINT CHECK (a >= 0))")
    # Profiling toggled by one thread applies to every thread's queries, which then print nothing
    con.execute("SET enable_profiling = 'no_output'")
    con.execute("PRAGMA disable_profiling")
    frame = pd.DataFrame({"a": np.arange(rows)})
    arrow_table = pa.table({"a": np.arange(rows)})
    # Files read through a Python file system
    store = MemoryFileSystem(skip_instance_cache=True)
    store.store = {}
    store.pseudo_dirs = [""]
    with store.open("t.parquet", "wb") as out:
        pq.write_table(arrow_table, out)
    with store.open("t.json", "w") as out:
        frame.to_json(out, orient="records", lines=True)
    con.register_filesystem(store)
    # One file system per thread, registered and unregistered under its own name
    filesystems = []
    for index in range(threads):
        filesystem = MemoryFileSystem(skip_instance_cache=True)
        filesystem.protocol = f"hammer{index}"
        filesystems.append(filesystem)

    def twice(x):
        return x * 2

    # The DB-API result is shared by every thread on the connection, so what a fetch returns is not checked
    def dbapi(c, index: int) -> None:
        c.execute("SELECT * FROM range(100)")
        c.fetchmany(10)
        c.fetchone()

    # A replacement scan finds Python data among the calling function's own variables, so each call names a local
    def replacement_scan(c, index: int) -> None:
        data = frame
        assert c.sql("SELECT sum(a) FROM data").fetchall()[0][0] == expected

    def table(c, index: int) -> None:
        assert c.sql("SELECT count(*) FROM t").fetchall()[0][0] == rows
        assert len(c.table("t").df()) == rows

    created = [0] * threads

    def udf(c, index: int) -> None:
        # A removal refused while the connection is busy leaves the function behind, so each one gets a new name
        created[index] += 1
        name = f"twice{index}_{created[index]}"
        c.create_function(name, twice, ["BIGINT"], "BIGINT")
        try:
            data = arrow_table
            assert c.sql(f"SELECT sum({name}(a)) FROM data").fetchall()[0][0] == 2 * expected
        finally:
            c.remove_function(name)

    def register(c, index: int) -> None:
        name = f"registered{index}"
        c.register(name, frame)
        try:
            assert c.sql(f"SELECT count(*) FROM {name}").fetchall()[0][0] == rows
        finally:
            c.unregister(name)

    def metadata(c, index: int) -> None:
        data = frame
        assert c.get_table_names("SELECT * FROM t, data WHERE t.a = data.a") == {"t", "data"}
        c.enable_profiling()
        c.disable_profiling()
        assert str(c.type("STRUCT(a INTEGER)")) == "STRUCT(a INTEGER)"
        assert len(c.extract_statements("SELECT 1; SELECT 2")) == 2

    def cursor(c, index: int) -> None:
        own = c.cursor()
        data = frame
        assert own.sql("SELECT sum(a) FROM data").fetchall()[0][0] == expected
        own.close()
        c.duplicate().close()

    def conversions(c, index: int) -> None:
        assert c.sql("SELECT * FROM t").arrow().read_all().num_rows == rows
        assert len(c.sql("SELECT * FROM t").fetchnumpy()["a"]) == rows
        assert c.sql("SELECT * FROM t").pl(lazy=True).collect().height == rows

    # Drops its prepared statement after the last set, and while the error of a failing set unwinds
    def executemany(c, index: int) -> None:
        c.executemany("INSERT INTO app VALUES (?)", [[index], [index + 1]])
        try:
            c.executemany("INSERT INTO checked VALUES (?)", [[index], [-1]])
        except duckdb.ConstraintException:
            pass
        else:
            message = "the CHECK constraint did not refuse -1"
            raise AssertionError(message)

    # The transaction is the connection's, so the other threads' calls run in it until it ends, and a statement that
    # fails in it aborts it for all of them
    def transaction(c, index: int) -> None:
        try:
            # An interrupt can fail BEGIN after the transaction began, so a failed begin() rolls back too
            c.begin()
            c.execute("INSERT INTO app VALUES (?)", [index])
            if index % 2:
                c.commit()
        finally:
            # Retried until it went through, so no transaction outlives the call that began it
            for _ in range(100_000):
                try:
                    c.rollback()
                    break
                except duckdb.Error as error:
                    # Another thread's commit or rollback ended it first
                    if "no transaction is active" in str(error):
                        break
                    if not any(needle in str(error) for needle in refusals):
                        raise
                    # Gives up the GIL, which the call holding the connection needs to end
                    time.sleep(0.0001)

    def appends(c, index: int) -> None:
        c.append("app", pd.DataFrame({"a": [index]}))
        with c.appender("app") as appender:
            appender.append_row(index)
        with c.query_appender("INSERT INTO app FROM appender_data", {"a": "BIGINT"}) as rows_in:
            rows_in.append_row(index)

    def maintenance(c, index: int) -> None:
        c.checkpoint()
        assert c.query_progress() >= -1
        c.load_extension("parquet")
        assert "memory" in c.list_filesystems()
        assert c.filesystem_is_registered("memory")
        assert c.get_profiling_information() is not None
        # Interrupts whichever call another thread is running, which then fails with an interrupt
        c.interrupt()

    def relations(c, index: int) -> None:
        assert len(c.read_csv(io.StringIO("a\n1\n2\n")).fetchall()) == 2
        assert c.from_df(frame).aggregate("sum(a)").fetchall()[0][0] == expected
        assert c.from_arrow(arrow_table).aggregate("sum(a)").fetchall()[0][0] == expected
        assert c.values([1, 2]).fetchall() == [(1, 2)]
        assert c.query("SELECT 42").fetchall() == [(42,)]
        assert len(c.table_function("range", [10]).fetchall()) == 10
        c.sql("SELECT a FROM t").create_view(f"v{index}")
        assert len(c.view(f"v{index}").fetchall()) == rows
        assert c.from_query("SELECT 42").fetchall() == [(42,)]
        assert len(c.from_csv_auto(io.StringIO("a\n1\n2\n")).fetchall()) == 2
        assert c.read_parquet("memory://t.parquet").aggregate("sum(a)").fetchall()[0][0] == expected
        assert len(c.from_parquet("memory://t.parquet").fetchall()) == rows
        assert c.read_json("memory://t.json").aggregate("sum(a)").fetchall()[0][0] == expected

    # A registration or removal refused while the connection is busy leaves the file system as it was
    def filesystem(c, index: int) -> None:
        name = f"hammer{index}"
        if not c.filesystem_is_registered(name):
            c.register_filesystem(filesystems[index])
        c.unregister_filesystem(name)

    # As in dbapi, another thread's execute() can replace the result between these calls
    def dbapi_results(c, index: int) -> None:
        c.execute("SELECT * FROM t")
        c.description  # noqa: B018
        c.rowcount  # noqa: B018
        c.to_arrow_table()
        c.execute("SELECT * FROM t")
        reader = c.to_arrow_reader()
        if reader is not None:
            reader.read_all()
        c.execute("SELECT * FROM t")
        c.fetch_df_chunk()
        c.abort()
        c.execute("SELECT * FROM t")
        c.complete()
        c.execute("SELECT * FROM t")
        c.fetchdf()
        c.execute("SELECT * FROM t")
        c.fetch_df()

    def types(c, index: int) -> None:
        assert str(c.list_type(c.type("INTEGER"))) == "INTEGER[]"
        assert str(c.struct_type({"a": "INTEGER"})) == "STRUCT(a INTEGER)"
        assert str(c.decimal_type(10, 2)) == "DECIMAL(10,2)"
        assert str(c.sqltype("VARCHAR")) == "VARCHAR"
        assert str(duckdb.sqltype("INTEGER[]", connection=c)) == "INTEGER[]"
        assert str(c.array_type(c.type("INTEGER"), 3)) == "INTEGER[3]"
        assert str(c.map_type("VARCHAR", "INTEGER")) == "MAP(VARCHAR, INTEGER)"
        assert str(c.row_type({"a": "INTEGER"})) == "STRUCT(a INTEGER)"
        assert str(c.union_type({"a": "INTEGER"})) == "UNION(a INTEGER)"
        assert str(c.string_type()) == "VARCHAR"
        assert str(c.dtype("BIGINT")) == "BIGINT"
        # Not implemented yet, so it always raises
        with contextlib.suppress(duckdb.NotImplementedException):
            c.enum_type("e", "VARCHAR", ["a", "b"])

    calls = [
        dbapi,
        replacement_scan,
        table,
        udf,
        register,
        metadata,
        cursor,
        conversions,
        executemany,
        transaction,
        appends,
        maintenance,
        relations,
        filesystem,
        dbapi_results,
        types,
    ]
    # Another thread's call, or the DB-API result another thread left open, holds the connection. The transaction
    # call shares its transaction with every other call, so a function, view or registration created in it is gone
    # when it rolls back, and the maintenance call interrupts them.
    refusals = (
        *BUSY,
        *UNFINISHED,
        "connection has an open result",
        "No open result set",
        "There is no query result",
        "Current transaction is aborted",
        "within a transaction",
        "no transaction is active",
        "Cannot CHECKPOINT",
        "Table with name v",
        "Table with name registered",
        "Scalar Function with name twice",
        "Interrupted",
    )
    successes = [collections.Counter() for _ in range(threads)]

    def work(index: int, round_index: int) -> None:
        if index == 0:
            # Runs while the other threads are inside calls and waiting on locks, so what they left in reference
            # cycles is destroyed on this thread
            for _ in range(4):
                gc.collect()
            return
        # Every call twice a round, each thread from its own start, so calls keep overlapping in every pairing
        # rather than only at the barrier
        for offset in range(2 * len(calls)):
            call = calls[(index + round_index + offset) % len(calls)]
            try:
                call(con, index)
            except (duckdb.Error, OSError) as error:
                # pyarrow's reader raises a refusal of the stream it reads as an OSError
                if not any(needle in str(error) for needle in refusals):
                    raise
            else:
                successes[index][call.__name__] += 1

    _Hammer(threads, rounds).run(work)
    con.close()

    total = sum(successes, collections.Counter())
    for call in calls:
        print(f"one_connection {call.__name__}: {total[call.__name__]}")
    # Over enough rounds every call runs to its end at least once
    if rounds >= 100:
        never = [call.__name__ for call in calls if not total[call.__name__]]
        assert not never, f"calls that never succeeded: {never}"


def close_while_held(rounds: int, threads: int) -> None:
    """A connection closed while other threads append to it through appenders and register data on it.

    Each call that holds the connection's context when the close drops it is left its last owner, and has to destroy
    the context without the GIL, as close() does. register() runs Python while it holds the context, which hands the
    GIL to the closing thread.
    """
    import time

    import duckdb
    import pandas as pd

    frame = pd.DataFrame({"a": range(10)})
    base = duckdb.connect()
    base.execute("CREATE TABLE t (a BIGINT)")
    state = {}

    def before_round() -> None:
        # A connection of its own for each pair of threads: one closes it while the other uses it. The first pair's
        # is a fresh database, which its close destroys; the others are cursors of one database, which are cheaper
        # to make, so a round can hold more closes.
        fresh = duckdb.connect()
        fresh.execute("CREATE TABLE t (a BIGINT)")
        state["cons"] = cons = [fresh] + [base.cursor() for _ in range(threads // 2 - 1)]
        state["appenders"] = [con.appender("t") for con in cons]
        state["calls"] = [0] * threads

    def work(index: int, round_index: int) -> None:
        pair = index // 2
        if pair >= len(state["cons"]):
            return
        con = state["cons"][pair]
        calls = state["calls"]
        if index % 2 == 0:
            # Closes once the other thread has made a call, so the close lands while it still makes them
            while not calls[index + 1] and not hammer.errors:
                # Gives up the GIL, which the other thread needs for its call
                time.sleep(0.0001)
            while True:
                try:
                    con.close()
                except duckdb.Error as error:  # noqa: PERF203
                    # Refused while the other thread's registration runs a statement on the connection; retried at
                    # once, so the close lands as soon as the statement ends
                    if not _allowed(error, *BUSY):
                        raise
                else:
                    return
        appender = state["appenders"][pair]
        while not hammer.errors:
            try:
                # A registration holds the context in a session across its statements, an appender call in its hold
                if calls[index] % 2:
                    con.register("v", frame)
                    con.unregister("v")
                else:
                    appender.append_row(index)
            except duckdb.Error as error:
                if _allowed(error, *CLOSED):
                    return
                if not _allowed(error, *BUSY):
                    raise
            calls[index] += 1

    # Every wait of a closing thread above costs a switch interval
    sys.setswitchinterval(0.0001)
    hammer = _Hammer(threads, rounds, before_round)
    hammer.run(work)
    base.close()


def _main(argv: list[str]) -> None:
    import faulthandler

    faulthandler.enable()
    faulthandler.dump_traceback_later(DEADLINE, exit=True)
    # The heavy modules are imported before any thread starts, so the scenarios meet duckdb's own lazy state cold
    # rather than concurrent first imports of these packages. polars also imports numpy lazily on first use, which
    # is not safe from several threads at once, so one frame from numpy is built up front.
    import polars
    import pyarrow  # noqa: F401

    import numpy
    import pandas  # noqa: F401

    polars.DataFrame({"a": numpy.arange(1)})

    scenario, rounds, threads = argv[1], int(argv[2]), int(argv[3])
    globals()[scenario](rounds, threads)
    print(DONE)
    sys.stdout.flush()


if __name__ == "__main__":
    _main(sys.argv)
