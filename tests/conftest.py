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

from kbocr.adapters.ocr.base import OcrLine  # noqa: E402

OFFLINE_ENV = "KB_OCR_OFFLINE_SCAN"


@pytest.fixture(scope="session", autouse=True)
def session_network_block():
    """Block every socket for the whole run when KB_OCR_OFFLINE_SCAN=1.

    This is the switch behind the AC4 evidence file: the suite is executed
    with the flag set, so a single outbound call anywhere - an adapter, a
    library import, a model download - fails the run instead of passing on a
    machine that happens to be online.
    """

    if os.environ.get(OFFLINE_ENV) != "1":
        yield
        return

    blocked: list[str] = []
    original_socket = socket.socket
    original_create = socket.create_connection
    original_dns = socket.getaddrinfo

    class _Offline(socket.socket):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            blocked.append("socket")
            raise OSError("network disabled: KB_OCR_OFFLINE_SCAN=1")

    def _no_create(*args, **kwargs):
        blocked.append("create_connection")
        raise OSError("network disabled: KB_OCR_OFFLINE_SCAN=1")

    def _no_dns(*args, **kwargs):
        blocked.append("getaddrinfo")
        raise OSError("network disabled: KB_OCR_OFFLINE_SCAN=1")

    socket.socket = _Offline  # type: ignore[assignment]
    socket.create_connection = _no_create  # type: ignore[assignment]
    socket.getaddrinfo = _no_dns  # type: ignore[assignment]
    try:
        yield blocked
        assert blocked == [], f"tests attempted network access: {blocked}"
    finally:
        socket.socket = original_socket  # type: ignore[assignment]
        socket.create_connection = original_create  # type: ignore[assignment]
        socket.getaddrinfo = original_dns  # type: ignore[assignment]


@pytest.fixture
def no_network(monkeypatch):
    """Make any outbound connection attempt fail loudly inside one test."""

    attempts: list[object] = []

    class _Blocked(socket.socket):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            attempts.append(args)
            raise OSError("network access is blocked by the offline test fixture")

    def _blocked_create_connection(*args, **kwargs):
        attempts.append(args)
        raise OSError("network access is blocked by the offline test fixture")

    def _blocked_getaddrinfo(*args, **kwargs):
        attempts.append(args)
        raise OSError("DNS is blocked by the offline test fixture")

    monkeypatch.setattr(socket, "socket", _Blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked_getaddrinfo)

    class Guard:
        def __init__(self) -> None:
            self.attempts = attempts

    return Guard()
