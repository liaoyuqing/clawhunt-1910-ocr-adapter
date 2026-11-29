"""Shared fixtures: an offline guard and small synthetic lines."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OFFLINE_ENV = "KB_OCR_OFFLINE_SCAN"


def _install_blocker(record: list[str]) -> dict[str, object]:
    """Replace the outbound entry points; return the originals for restoration.

    ``record`` collects every attempt.  Only *outbound* entries are recorded -
    a bare ``socket()`` is not one: some libraries, urllib3 among them, build
    an AF_INET6 socket at import time to ask the kernel whether IPv6 exists,
    and that probe never leaves the process.  What must never happen is a
    connection or a name lookup.
    """

    originals: dict[str, object] = {
        "socket": socket.socket,
        "create_connection": socket.create_connection,
        "getaddrinfo": socket.getaddrinfo,
    }

    real_socket = originals["socket"]

    class _Guarded(real_socket):  # type: ignore[misc, valid-type]
        def connect(self, *args, **kwargs):
            record.append("connect")
            raise OSError("network disabled by the offline test guard")

        def connect_ex(self, *args, **kwargs):
            record.append("connect_ex")
            raise OSError("network disabled by the offline test guard")

    def _no_create(*args, **kwargs):
        record.append("create_connection")
        raise OSError("network disabled by the offline test guard")

    def _no_dns(*args, **kwargs):
        record.append("getaddrinfo")
        raise OSError("network disabled by the offline test guard")

    socket.socket = _Guarded  # type: ignore[assignment]
    socket.create_connection = _no_create  # type: ignore[assignment]
    socket.getaddrinfo = _no_dns  # type: ignore[assignment]
    return originals


def _restore(originals: dict[str, object]) -> None:
    socket.socket = originals["socket"]  # type: ignore[assignment]
    socket.create_connection = originals["create_connection"]  # type: ignore[assignment]
    socket.getaddrinfo = originals["getaddrinfo"]  # type: ignore[assignment]


@pytest.fixture(scope="session", autouse=True)
def session_network_block():
    """Block every outbound call for the whole run when KB_OCR_OFFLINE_SCAN=1.

    This is the switch behind the AC4 evidence file: the suite is executed
    with the flag set, so a single outbound connection anywhere - an adapter,
    a library import, a model download - fails the run instead of passing
    because the machine happened to be online.
    """

    if os.environ.get(OFFLINE_ENV) != "1":
        yield
        return

    attempts: list[str] = []
    originals = _install_blocker(attempts)
    try:
        yield attempts
        assert attempts == [], f"tests attempted network access: {attempts}"
    finally:
        _restore(originals)


@pytest.fixture
def no_network():
    """Make any outbound connection attempt for one test fail and be recorded."""

    attempts: list[str] = []
    originals = _install_blocker(attempts)
    try:
        yield attempts
    finally:
        _restore(originals)
