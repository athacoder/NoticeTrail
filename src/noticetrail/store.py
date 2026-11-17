"""Content-addressed raw page store: gzip files named by the SHA-256 of the raw bytes."""

from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path


class BlobStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, sha256: str) -> Path:
        return self.root / sha256[:2] / f"{sha256}.gz"

    def put(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        target = self.path(digest)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            # mtime=0 keeps the gzip bytes identical for identical input.
            tmp.write_bytes(gzip.compress(data, mtime=0))
            os.replace(tmp, target)
        return digest

    def get(self, sha256: str) -> bytes:
        return gzip.decompress(self.path(sha256).read_bytes())

    def has(self, sha256: str) -> bool:
        return self.path(sha256).exists()
