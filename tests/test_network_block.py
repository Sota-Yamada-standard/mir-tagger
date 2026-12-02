"""通信遮断の確認。DNS を引かずに遮断が効いていることを確かめる。"""
import socket

import pytest

from tests.conftest import NetworkBlocked


def test_getaddrinfo_is_blocked():
    with pytest.raises(NetworkBlocked):
        socket.getaddrinfo("example.invalid", 80)


def test_connect_is_blocked():
    with pytest.raises(NetworkBlocked):
        socket.create_connection(("127.0.0.1", 9))
