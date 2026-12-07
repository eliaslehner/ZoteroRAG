"""Download the public benchmark PDFs and verify the publisher files against the manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


MANIFEST = Path(__file__).with_name("public") / "manifest.json"


def require_https(url: str):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError(f"Expected an HTTPS download URL, got {url!r}")


class HTTPSRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(manifest: Path, *, refresh: bool = False):
    documents = json.loads(manifest.read_text(encoding="utf-8"))["documents"]
    directory = manifest.parent / "pdfs"
    directory.mkdir(exist_ok=True)
    opener = build_opener(HTTPSRedirects())
    seen = set()
    for doc in documents:
        name, url, expected = doc["filename"], doc["download_url"], doc["sha256"]
        filename = PureWindowsPath(name)
        if (
            filename.name != name or filename.suffix.lower() != ".pdf"
            or filename.is_reserved() or ":" in name or name.casefold() in seen
        ):
            raise ValueError(f"Expected a unique PDF filename, got {name!r}")
        seen.add(name.casefold())
        require_https(url)
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid SHA-256 for {name}")
        target = directory / name
        if not refresh and target.is_file() and digest(target) == expected:
            print(f"Verified cached {name}")
            continue
        request = Request(url, headers={"User-Agent": "ZoteroRAG public evaluation"})
        with tempfile.TemporaryDirectory(dir=directory) as work:
            candidate = Path(work) / name
            with opener.open(request, timeout=60) as response, candidate.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            actual = digest(candidate)
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {name}: expected {expected}, got {actual}")
            with candidate.open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise ValueError(f"Expected PDF content for {name}")
            candidate.replace(target)
        print(f"Downloaded and verified {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--refresh", action="store_true", help="Download even verified files again")
    args = parser.parse_args()
    try:
        fetch(args.manifest, refresh=args.refresh)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Download failed: {exc}\n")


if __name__ == "__main__":
    main()
