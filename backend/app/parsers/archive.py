from __future__ import annotations

import io
import zipfile

from app.domain import ParsedFile
from app.parsers.base import UnsupportedFormat, registry


def parse_upload(filename: str, data: bytes) -> ParsedFile:
    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            inner = next((n for n in z.namelist() if n.lower().endswith((".txt", ".csv"))), None)
            if inner is None:
                raise UnsupportedFormat(0, filename)
            filename, data = inner.rsplit("/", 1)[-1], z.read(inner)
    for parser in registry():
        if parser.detect(filename, data):
            return parser.parse(filename, data)
    raise UnsupportedFormat(0, filename)
