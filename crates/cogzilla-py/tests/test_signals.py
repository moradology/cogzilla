"""Signals must interrupt a call that is waiting on the network (#3492)."""

from __future__ import annotations

import contextlib
import signal
import socket
import sys
import threading
import time

import pytest

import cogzilla

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")

SIGNAL_AFTER = 0.3
SERVER_GIVES_UP_AFTER = 5.0
PROMPT = 1.5


class SilentServer:
    """Accepts connections and never answers, until `give_up_after` seconds pass."""

    def __init__(self, give_up_after: float = SERVER_GIVES_UP_AFTER):
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.settimeout(0.02)
        self._deadline = time.monotonic() + give_up_after
        self._stop = threading.Event()
        self.client_closed = threading.Event()
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}/silent"
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self):
        conns = []
        while not self._stop.is_set() and time.monotonic() < self._deadline:
            with contextlib.suppress(socket.timeout):
                conn, _ = self._listener.accept()
                conn.settimeout(0.001)
                conns.append(conn)
            for conn in conns:
                try:
                    if conn.recv(65536) == b"":
                        self.client_closed.set()
                except socket.timeout:
                    pass
                except OSError:
                    self.client_closed.set()
        self._listener.close()
        for conn in conns:
            conn.close()

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


@contextlib.contextmanager
def sigint_after(handler, delay: float = SIGNAL_AFTER):
    """Install `handler` for SIGINT and signal the main thread after `delay` seconds."""
    previous = signal.signal(signal.SIGINT, handler)
    timer = threading.Timer(
        delay, signal.pthread_kill, (threading.main_thread().ident, signal.SIGINT)
    )
    try:
        timer.start()
        yield
    finally:
        timer.cancel()
        timer.join()
        signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize(
    "open_fn",
    [cogzilla.open_cog, cogzilla.open_zarr, cogzilla.open_stac, cogzilla.open_catalog],
)
def test_ctrl_c_interrupts_network_wait(open_fn):
    with SilentServer() as server:
        start = time.monotonic()
        # Caught by hand: a late KeyboardInterrupt must fail this test, not end the session.
        try:
            with sigint_after(signal.default_int_handler):
                open_fn(server.url)
        except BaseException as exc:
            raised = exc
        else:
            raised = None
        assert time.monotonic() - start < PROMPT
        assert type(raised) is KeyboardInterrupt
        # The abandoned request is cancelled, not left running in the runtime.
        assert server.client_closed.wait(1.0)


class Interrupted(Exception):
    pass


def test_exception_from_custom_signal_handler_propagates_unwrapped():
    def handler(signum, frame):
        raise Interrupted

    with SilentServer() as server:
        start = time.monotonic()
        with sigint_after(handler):
            with pytest.raises(Interrupted):
                cogzilla.open_cog(server.url)
        assert time.monotonic() - start < PROMPT


def test_signal_handler_that_returns_runs_during_wait_without_aborting_it():
    handled_at = []

    with SilentServer(give_up_after=1.5) as server:
        start = time.monotonic()
        with sigint_after(lambda signum, frame: handled_at.append(time.monotonic())):
            with pytest.raises(cogzilla.CogzillaError):
                cogzilla.open_cog(server.url)
        end = time.monotonic()

    assert len(handled_at) == 1
    assert handled_at[0] - start < 1.0
    assert end - start >= 1.4


def test_signal_handler_may_call_cogzilla_during_wait(tmp_path):
    outcomes = []

    def handler(signum, frame):
        try:
            cogzilla.open_cog(str(tmp_path / "missing.tif"))
        except BaseException as exc:  # a Rust panic is not an `Exception`
            outcomes.append(exc)
        raise Interrupted

    with SilentServer() as server:
        with sigint_after(handler):
            with pytest.raises(Interrupted):
                cogzilla.open_cog(server.url)

    assert [type(e) for e in outcomes] == [cogzilla.NotFoundError]


def test_wait_on_non_main_thread_is_unaffected_by_signal_polling():
    errors = []

    def open_silent(url):
        try:
            cogzilla.open_cog(url)
        except BaseException as exc:
            errors.append(exc)

    with SilentServer(give_up_after=0.6) as server:
        worker = threading.Thread(target=open_silent, args=(server.url,))
        worker.start()
        worker.join(10.0)

    assert not worker.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], cogzilla.CogzillaError)
