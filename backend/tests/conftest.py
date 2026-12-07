from datetime import datetime

import pytest

from app.domain import MessageKind, RawMessage
from app.store.db import connect


@pytest.fixture
def conn():
    c = connect(":memory:")
    yield c
    c.close()


def raw(speaker, content, at=datetime(2026, 7, 1, 12, 0), kind=MessageKind.TEXT):
    return RawMessage(at, speaker, content, kind)
