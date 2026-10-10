"""Collect all pages of the Arbeitnow Job Board API into a new raw snapshot.

Run:  python -m src.collect_arbeitnow [--delay 1.5] [--max-pages 200]

Each run writes data/raw/arbeitnow/<UTC timestamp>/ with page_001.json, ...
(response bodies byte for byte) and manifest.json. Older snapshots are never
touched.
"""

import argparse
import email.utils
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src import config


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def retry_after_seconds(value) -> float | None:
    """Parse a Retry-After header (seconds or HTTP date)."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - utc_now()).total_seconds())


class FetchError(Exception):
    """A page could not be fetched; the run must stop."""

    def __init__(self, reason: str, http_status: int | None = None):
        super().__init__(reason)
        self.reason = reason
        self.http_status = http_status


def fetch(session, url: str, *, sleep=time.sleep, log=print) -> requests.Response:
    """GET with retries on connection errors, 429 and 5xx; raise FetchError."""
    for attempt in range(config.MAX_RETRIES + 1):
        wait = None
        try:
            resp = session.get(url, timeout=config.REQUEST_TIMEOUT_S)
        except (requests.ConnectionError, requests.Timeout) as exc:
            problem, status = f"{type(exc).__name__}: {exc}", None
        else:
            status = resp.status_code
            if status == 200:
                return resp
            if status == 429 or 500 <= status < 600:
                problem = f"HTTP {status}"
                wait = retry_after_seconds(resp.headers.get("Retry-After"))
            else:
                raise FetchError(f"http_{status}", status)
        if attempt == config.MAX_RETRIES:
            raise FetchError(f"gave up after {config.MAX_RETRIES} retries: {problem}", status)
        if wait is None:
            wait = config.BACKOFF_S[attempt]
        log(f"    {problem} -> retry {attempt + 1}/{config.MAX_RETRIES} in {wait:.0f} s")
        sleep(wait)
    raise AssertionError("unreachable")


def new_snapshot_dir(out_root: Path, started: datetime) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    folder = out_root / started.strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(exist_ok=False)  # never reuse an existing snapshot
    return folder


def collect(session, *, base_url: str, out_root: Path, delay: float, max_pages: int,
            sleep=time.sleep, log=print) -> tuple[Path | None, dict]:
    """Fetch pages 1, 2, ... until a stop condition. Returns (folder, manifest).

    The snapshot folder is created when the first page arrives, so a run that
    receives nothing leaves no folder behind (folder is None then).
    """
    started = utc_now()
    manifest = {
        "source": "arbeitnow",
        "base_url": base_url,
        "collection_started_utc": iso(started),
        "collection_finished_utc": None,
        "stop_reason": None,
        "python_version": platform.python_version(),
        "requests_version": requests.__version__,
        "user_agent": session.headers.get("User-Agent"),
        "delay_s": delay,
        "max_pages": max_pages,
        "pages": [],
    }
    folder = None

    def write_manifest():
        if folder is not None:
            (folder / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    prev_first_slug = None
    page = 0
    try:
        while True:
            page += 1
            if page > max_pages:
                manifest["stop_reason"] = "max_pages"
                break
            if page > 1:
                sleep(delay)
            url = f"{base_url}?page={page}"
            try:
                resp = fetch(session, url, sleep=sleep, log=log)
            except FetchError as exc:
                manifest["stop_reason"] = f"error on page {page}: {exc.reason}"
                manifest["error"] = {"page": page, "url": url, "http_status": exc.http_status,
                                     "reason": exc.reason}
                log(f"page {page:3d}  STOP: {exc.reason}")
                break
            fetched_at = utc_now()
            body = resp.content
            try:
                payload = json.loads(body)
            except ValueError:
                payload = None
            if folder is None:
                folder = new_snapshot_dir(out_root, started)
            fname = f"page_{page:03d}.json"
            (folder / fname).write_bytes(body)
            jobs = payload.get("data") if isinstance(payload, dict) else None
            n_jobs = len(jobs) if isinstance(jobs, list) else None
            manifest["pages"].append({
                "page": page,
                "file": fname,
                "url": url,
                "http_status": resp.status_code,
                "fetched_at_utc": iso(fetched_at),
                "n_jobs": n_jobs,
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            })
            if page == 1 and isinstance(payload, dict) and isinstance(payload.get("meta"), dict) \
                    and isinstance(payload.get("links"), dict):
                manifest["api_meta_page1"] = {"meta": payload["meta"], "links": payload["links"]}
            write_manifest()

            first_slug = jobs[0].get("slug") if n_jobs and isinstance(jobs[0], dict) else None
            log(f"page {page:3d}  HTTP {resp.status_code}  jobs={n_jobs}  bytes={len(body)}  "
                f"first_slug={first_slug}")

            if n_jobs is None:
                manifest["stop_reason"] = "unexpected_payload (no data list)"
                break
            if n_jobs == 0:
                manifest["stop_reason"] = "empty_data"
                break
            if prev_first_slug is not None and first_slug == prev_first_slug:
                manifest["stop_reason"] = "page_parameter_ignored (first slug repeated)"
                log(f"WARNING: page {page} starts with the same slug as page {page - 1}; "
                    "the server seems to ignore the page parameter. Stopping.")
                break
            links = payload.get("links")
            if not isinstance(links, dict) or not links.get("next"):
                manifest["stop_reason"] = "no_next_link"
                break
            prev_first_slug = first_slug
    except KeyboardInterrupt:
        manifest["stop_reason"] = "interrupted"
        log("Interrupted by user.")
    finally:
        manifest["collection_finished_utc"] = iso(utc_now())
        write_manifest()
    return folder, manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--delay", type=float, default=config.DEFAULT_DELAY_S,
                    help="seconds between requests (default %(default)s)")
    ap.add_argument("--max-pages", type=int, default=config.DEFAULT_MAX_PAGES,
                    help="maximum number of pages (default %(default)s)")
    ap.add_argument("--out", type=Path, default=config.RAW_ARBEITNOW_DIR,
                    help="snapshot root folder (default data/raw/arbeitnow)")
    args = ap.parse_args(argv)

    session = requests.Session()
    session.headers["User-Agent"] = config.USER_AGENT
    session.headers["Accept"] = "application/json"

    print(f"Collecting {config.ARBEITNOW_BASE_URL} (delay {args.delay} s, "
          f"max {args.max_pages} pages)")
    folder, manifest = collect(session, base_url=config.ARBEITNOW_BASE_URL, out_root=args.out,
                               delay=args.delay, max_pages=args.max_pages)
    pages = manifest["pages"]
    n_jobs = sum(p["n_jobs"] or 0 for p in pages)
    print("-" * 70)
    print(f"Snapshot:     {folder if folder else '(none: no page was received)'}")
    print(f"Started:      {manifest['collection_started_utc']}")
    print(f"Finished:     {manifest['collection_finished_utc']}")
    print(f"Pages saved:  {len(pages)}")
    print(f"Job objects:  {n_jobs}")
    print(f"Stop reason:  {manifest['stop_reason']}")
    ok = not str(manifest["stop_reason"]).startswith(("error", "interrupted", "unexpected"))
    return 0 if ok and pages else 1


if __name__ == "__main__":
    sys.exit(main())
