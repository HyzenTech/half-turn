"""Read single files out of a remote zip with HTTP range requests, without downloading the zip.

Used for the coverage table: SN-GSR-2025's split zips are 5 to 11 GB of frames, but the label
files inside are a few hundred MB, and only those are fetched (held in memory, never saved).
"""
from __future__ import annotations

import io
import urllib.request
import zipfile

HF_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{name}"


class HTTPRangeFile(io.RawIOBase):
    """A seekable, read-only file over HTTP range requests."""

    def __init__(self, url: str, timeout: float = 120):
        self.url, self.timeout, self.pos = url, timeout, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or len(buf) == 0:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 2:
                    raise
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_remote_zip(repo: str, name: str) -> zipfile.ZipFile:
    raw = HTTPRangeFile(HF_URL.format(repo=repo, name=name))
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20))
