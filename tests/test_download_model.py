"""Tests for src/download_model.py (offline, fake HTTP session)."""

import pytest

from src import download_model as dm


class FakeResponse:
    def __init__(self, status_code=200, body=b"joblib-bytes", headers=None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {"Content-Type": "application/octet-stream"}

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_downloads_atomically_and_skips_if_present(tmp_path):
    dest = tmp_path / "models" / "final_model.joblib"
    session = FakeSession(FakeResponse(200, b"payload-123"))
    out = dm.download_model(url="https://example.test/final_model.joblib", dest=dest, session=session)
    assert out == dest
    assert dest.read_bytes() == b"payload-123"
    assert not dest.with_suffix(".joblib.part").exists()
    assert len(session.calls) == 1

    # Second call without force skips HTTP GET
    out2 = dm.download_model(url="https://example.test/final_model.joblib", dest=dest, session=session)
    assert out2 == dest
    assert len(session.calls) == 1

    # force=True downloads again
    session.response = FakeResponse(200, b"updated-payload")
    dm.download_model(url="https://example.test/final_model.joblib", dest=dest, force=True, session=session)
    assert dest.read_bytes() == b"updated-payload"
    assert len(session.calls) == 2


def test_http_error_raises_clear_message(tmp_path):
    dest = tmp_path / "final_model.joblib"
    session = FakeSession(FakeResponse(404, b"Not Found"))
    with pytest.raises(RuntimeError, match="src.train_final"):
        dm.download_model(url="https://example.test/missing.joblib", dest=dest, session=session)
    assert not dest.exists()


def test_rejects_html_response(tmp_path):
    dest = tmp_path / "final_model.joblib"
    session = FakeSession(
        FakeResponse(200, b"<html>login</html>", headers={"Content-Type": "text/html; charset=utf-8"})
    )
    with pytest.raises(RuntimeError, match="Content-Type"):
        dm.download_model(url="https://example.test/page", dest=dest, session=session)
    assert not dest.exists()


def test_resolve_url_prefers_explicit_then_env(monkeypatch):
    monkeypatch.setenv("MODEL_URL", "https://example.test/from-env.joblib")
    assert dm.resolve_url() == "https://example.test/from-env.joblib"
    assert dm.resolve_url("https://example.test/explicit.joblib") == "https://example.test/explicit.joblib"
