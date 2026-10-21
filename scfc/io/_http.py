"""Seekable HTTP Range reader so single zip members can be extracted without
downloading whole archives. Size is resolved with a ``Range: bytes=0-0`` GET
(some proxies, e.g. EBRAINS data-proxy, reject HEAD)."""
from __future__ import annotations

import io


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, session=None, timeout: int = 120):
        import requests
        self.s = session or requests.Session()
        self.timeout = timeout
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=timeout)
        r.raise_for_status()
        if r.status_code != 206 or "Content-Range" not in r.headers:
            raise IOError(f"server does not support Range requests: {url}")
        self.url = r.url                      # final (post-redirect) URL
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.n_requests = 1

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=self.timeout)
        r.raise_for_status()
        if r.status_code != 206:
            raise IOError("server ignored Range request")
        self.n_requests += 1
        b = r.content
        self.pos += len(b)
        return b

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def open_remote_zip(url: str):
    import zipfile
    f = HTTPRangeFile(url)
    return f, zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16))
