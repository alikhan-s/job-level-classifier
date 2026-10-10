import hashlib
import json

import pytest
import requests

from src import collect_arbeitnow as ca


class FakeResponse:
    def __init__(self, status, body=b"", headers=None):
        self.status_code = status
        self.content = body
        self.headers = headers or {}


def page_body(page, slugs, next_link=True, meta=False):
    payload = {"data": [{"slug": s, "title": s} for s in slugs],
               "links": {"next": f"x?page={page + 1}" if next_link else None}}
    if meta:
        payload["meta"] = {"terms": "be nice", "current_page": page}
    return json.dumps(payload, separators=(",", ":")).encode()


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []
        self.headers = {"User-Agent": "test"}

    def get(self, url, timeout):
        self.urls.append(url)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run(tmp_path, responses, **kw):
    sleeps = []
    session = FakeSession(responses)
    folder, manifest = ca.collect(session, base_url="https://example.test/api", out_root=tmp_path,
                                  delay=kw.get("delay", 1.5), max_pages=kw.get("max_pages", 200),
                                  sleep=sleeps.append, log=lambda *a: None)
    return folder, manifest, session, sleeps


def test_saves_bytes_and_stops_on_null_next(tmp_path):
    b1 = page_body(1, ["a", "b"], meta=True)
    b2 = page_body(2, ["c"], next_link=False)
    folder, manifest, session, sleeps = run(tmp_path, [FakeResponse(200, b1), FakeResponse(200, b2)])
    assert manifest["stop_reason"] == "no_next_link"
    assert (folder / "page_001.json").read_bytes() == b1
    assert (folder / "page_002.json").read_bytes() == b2
    assert manifest["pages"][0]["sha256"] == hashlib.sha256(b1).hexdigest()
    assert manifest["pages"][1]["n_jobs"] == 1
    assert manifest["api_meta_page1"]["meta"]["terms"] == "be nice"
    assert session.urls == ["https://example.test/api?page=1", "https://example.test/api?page=2"]
    assert sleeps == [1.5]
    on_disk = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["collection_finished_utc"] is not None


def test_stops_on_empty_data(tmp_path):
    _, m, _, _ = run(tmp_path, [FakeResponse(200, page_body(1, ["a"])),
                                FakeResponse(200, page_body(2, []))])
    assert m["stop_reason"] == "empty_data"


def test_stops_when_page_parameter_ignored(tmp_path):
    _, m, _, _ = run(tmp_path, [FakeResponse(200, page_body(1, ["a", "b"])),
                                FakeResponse(200, page_body(2, ["a", "b"]))])
    assert m["stop_reason"].startswith("page_parameter_ignored")


def test_max_pages(tmp_path):
    _, m, _, _ = run(tmp_path, [FakeResponse(200, page_body(1, ["a"])),
                                FakeResponse(200, page_body(2, ["b"]))], max_pages=2)
    assert m["stop_reason"] == "max_pages" and len(m["pages"]) == 2


def test_retries_with_backoff_and_retry_after(tmp_path):
    responses = [requests.ConnectionError("down"), FakeResponse(503),
                 FakeResponse(429, headers={"Retry-After": "7"}),
                 FakeResponse(200, page_body(1, ["a"], next_link=False))]
    _, m, _, sleeps = run(tmp_path, responses)
    assert m["stop_reason"] == "no_next_link"
    assert sleeps == [2, 4, 7]


def test_gives_up_after_four_retries(tmp_path):
    folder, m, session, sleeps = run(tmp_path, [FakeResponse(500)] * 5)
    assert sleeps == [2, 4, 8, 16]
    assert len(session.urls) == 5
    assert m["stop_reason"].startswith("error on page 1")
    assert folder is None and list(tmp_path.iterdir()) == []


def test_other_4xx_stops_immediately(tmp_path):
    _, m, session, sleeps = run(tmp_path, [FakeResponse(200, page_body(1, ["a"])),
                                           FakeResponse(404)])
    assert m["error"]["http_status"] == 404 and len(session.urls) == 2
    assert sleeps == [1.5]


def test_new_folder_each_run(tmp_path):
    from datetime import datetime, timezone
    t = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert ca.new_snapshot_dir(tmp_path, t).name == "20260102T030405Z"
    with pytest.raises(FileExistsError):
        ca.new_snapshot_dir(tmp_path, t)
