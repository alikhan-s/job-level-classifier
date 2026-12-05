"""Download the pre-trained model bundle (models/final_model.joblib).

Run from the project folder:
    python -m src.download_model

Update ``MODEL_URL`` below (or pass ``--url`` / set ``MODEL_URL`` in the environment)
to point at the GitHub Release asset containing ``final_model.joblib``.
"""

import argparse
import os
import sys
from pathlib import Path

import requests

from src import config

# Replace with the GitHub Release asset URL after uploading models/final_model.joblib
MODEL_URL = "https://github.com/alikhan-s/job-level-classifier/releases/download/v1.0.0/final_model.joblib"
DEFAULT_DEST = Path(config.PROJECT_ROOT) / "models" / "final_model.joblib"


def resolve_url(url: str | None = None) -> str:
    return (url or os.environ.get("MODEL_URL") or MODEL_URL).strip()


def download_model(
    url: str | None = None,
    dest: Path = DEFAULT_DEST,
    *,
    force: bool = False,
    timeout: int = 60,
    session=None,
) -> Path:
    """Download the model bundle atomically to ``dest``."""
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    resolved = resolve_url(url)
    if not resolved or not resolved.startswith(("http://", "https://")):
        raise ValueError(f"Invalid model URL: {resolved!r}")

    client = session if session is not None else requests
    headers = {"User-Agent": config.USER_AGENT}
    try:
        resp = client.get(resolved, stream=True, timeout=timeout, headers=headers)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not download model bundle from {resolved}: {exc}. "
            "Upload models/final_model.joblib to a GitHub Release or train it locally with "
            "`python -m src.train_final`."
        ) from exc

    if getattr(resp, "status_code", None) != 200:
        raise RuntimeError(
            f"Download failed with HTTP {getattr(resp, 'status_code', 'unknown')} from {resolved}. "
            "Check MODEL_URL in src/download_model.py (or train locally with `python -m src.train_final`)."
        )
    content_type = (getattr(resp, "headers", {}) or {}).get("Content-Type", "")
    if content_type.lower().startswith("text/html"):
        raise RuntimeError(
            f"Expected a binary joblib file from {resolved}, got Content-Type {content_type!r}."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with tmp.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    handle.write(chunk)
        if tmp.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty file from {resolved}.")
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--url",
        default=None,
        help="Release asset URL (default: MODEL_URL env var or src.download_model.MODEL_URL)",
    )
    ap.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help="Destination path (default: models/final_model.joblib)",
    )
    ap.add_argument("--force", action="store_true", help="Re-download even if the destination already exists")
    args = ap.parse_args(argv)
    already = args.dest.exists() and not args.force
    try:
        path = download_model(url=args.url, dest=args.dest, force=args.force)
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if already:
        print(f"Already present: {path} (use --force to re-download)")
    else:
        print(f"Downloaded {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
