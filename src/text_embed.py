"""Pretrained text component: frozen multilingual-e5 sentence embeddings (Final stage).

Why this model. 82 % of the descriptions are German and the rest English, and the same
job sometimes appears in both languages, so the encoder must be multilingual.
intfloat/multilingual-e5-small (Wang et al., 2024; MIT licence) is a 12-layer, 118M-parameter
transformer trained to give sentence embeddings in about 100 languages; it reads up to 512
tokens, runs on a laptop CPU, and its 384-dimensional embeddings are meant to be used as
features for a linear classifier ("linear probing"). We do not fine-tune it: with 188
entry-level training postings a fine-tuned transformer would mostly memorise them.

How a posting is encoded.
- Title: one embedding of "query: <title>".
- Description: the text is cut into consecutive pieces of at most 510 tokens (the encoder's
  limit), each piece is embedded, and the piece embeddings are averaged (then L2-normalised),
  so long descriptions are read completely instead of being cut after 512 tokens.
- The "query: " prefix is the one the model authors recommend for classification features.

The embeddings of all postings are computed once and stored in
data/processed/text_embeddings_e5_small.npz (python -m src.text_embed); the file stores a
hash of every encoded text, so a changed text is never matched with an old embedding. New
input (the app) is encoded on the fly with the same function.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src import config
from src.text_prep import clean_description, clean_title

MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"   # commit of the Hugging Face repo we used
PREFIX = "query: "
MAX_TOKENS = 512               # encoder limit, including the two special tokens
MAX_PIECES = 12                # a description of 12 x 510 tokens is longer than any in our data
BATCH_SIZE = 16
CACHE_PATH = Path(config.PROCESSED_DIR) / "text_embeddings_e5_small.npz"

_ENCODER = None
_CACHES: dict = {}             # cache file path -> {"title": {key: vec}, "description": {key: vec}}
_LIVE: dict = {"title": {}, "description": {}}   # texts encoded on the fly in this process


def text_key(text: str) -> str:
    """Identifies an encoded text: sha1 of the model name, the prefix and the text."""
    return hashlib.sha1(f"{MODEL_NAME}|{PREFIX}|{text}".encode("utf-8")).hexdigest()


def get_encoder():
    """Load the pretrained encoder once per process (CPU, inference only)."""
    global _ENCODER
    if _ENCODER is None:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()      # silence "sequence longer than 512" when we only count tokens
        torch.manual_seed(0)
        _ENCODER = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device="cpu")
        _ENCODER.max_seq_length = MAX_TOKENS
        _ENCODER.eval()
    return _ENCODER


def split_into_pieces(text: str, tokenizer, max_tokens: int = MAX_TOKENS, max_pieces: int = MAX_PIECES):
    """Cut `text` into consecutive pieces that each fit into the encoder together with the prefix.

    Uses the tokenizer's character offsets, so every piece is an exact substring of the text.
    Returns (pieces, number of tokens in the text, number of tokens covered by the pieces).
    """
    if not text:
        return [], 0, 0
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    room = max_tokens - 2 - len(tokenizer(PREFIX, add_special_tokens=False)["input_ids"])
    pieces = []
    for start in range(0, len(offsets), room):
        chunk = offsets[start:start + room]
        pieces.append(text[chunk[0][0]:chunk[-1][1]])
        if len(pieces) == max_pieces:
            break
    covered = min(len(offsets), room * len(pieces))
    return pieces, len(offsets), covered


def embedding_dimension() -> int:
    model = get_encoder()
    get = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    return int(get())


def encode(texts: list[str]) -> np.ndarray:
    """L2-normalised embeddings of "query: <text>" for each text (one row per text)."""
    model = get_encoder()
    return model.encode([PREFIX + t for t in texts], batch_size=BATCH_SIZE, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def embed_titles(titles: list[str]) -> np.ndarray:
    return encode(list(titles))


def embed_descriptions(descriptions: list[str], return_stats: bool = False):
    """Mean of the piece embeddings of each description, L2-normalised. Empty text -> zero vector."""
    tok = get_encoder().tokenizer
    pieces, owner, stats = [], [], []
    for i, d in enumerate(descriptions):
        p, n_tok, n_cov = split_into_pieces(d, tok)
        pieces += p
        owner += [i] * len(p)
        stats.append({"tokens": n_tok, "tokens_covered": n_cov, "pieces": len(p)})
    dim = embedding_dimension()
    out = np.zeros((len(descriptions), dim), dtype=np.float32)
    if pieces:
        vecs = encode(pieces)
        owner = np.asarray(owner)
        for i in range(len(descriptions)):
            rows = vecs[owner == i]
            if len(rows):
                m = rows.mean(axis=0)
                out[i] = m / np.linalg.norm(m)
    return (out, pd.DataFrame(stats)) if return_stats else out


# ------------------------------------------------------------------------ cache

def build_cache(frames: list[pd.DataFrame], path: Path = CACHE_PATH) -> pd.DataFrame:
    """Encode the cleaned titles and descriptions of all rows and save them with their text hashes."""
    rows = pd.concat(frames, ignore_index=True).drop_duplicates("id")
    titles = rows["title"].map(clean_title).tolist()
    descs = rows["description_text"].map(clean_description).tolist()
    t0 = time.time()
    title_emb = embed_titles(titles)
    t1 = time.time()
    desc_emb, stats = embed_descriptions(descs, return_stats=True)
    t2 = time.time()
    stats.insert(0, "id", rows["id"].to_numpy())
    meta = {"model": MODEL_NAME, "revision": resolved_revision(), "prefix": PREFIX, "max_tokens": MAX_TOKENS,
            "dimension": int(title_emb.shape[1]), "rows": len(rows),
            "seconds_titles": round(t1 - t0, 1), "seconds_descriptions": round(t2 - t1, 1),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    np.savez_compressed(path, ids=rows["id"].to_numpy().astype(str),
                        title_keys=np.array([text_key(t) for t in titles]), title_emb=title_emb.astype(np.float16),
                        desc_keys=np.array([text_key(d) for d in descs]), desc_emb=desc_emb.astype(np.float16),
                        desc_tokens=stats["tokens"].to_numpy(), desc_tokens_covered=stats["tokens_covered"].to_numpy(),
                        desc_pieces=stats["pieces"].to_numpy(), meta=json.dumps(meta))
    _CACHES.pop(str(path), None)
    return stats


def load_cache(path: Path = CACHE_PATH) -> dict:
    """{"title": {key: vector}, "description": {key: vector}, "meta": {...}} (memoised per process)."""
    key = str(path)
    if key not in _CACHES:
        z = np.load(path, allow_pickle=False)
        _CACHES[key] = {
            "title": dict(zip(z["title_keys"], z["title_emb"].astype(np.float32))),
            "description": dict(zip(z["desc_keys"], z["desc_emb"].astype(np.float32))),
            "meta": json.loads(str(z["meta"])),
        }
    return _CACHES[key]


def cache_stats(path: Path = CACHE_PATH) -> pd.DataFrame:
    z = np.load(path, allow_pickle=False)
    return pd.DataFrame({"id": z["ids"], "tokens": z["desc_tokens"], "tokens_covered": z["desc_tokens_covered"],
                         "pieces": z["desc_pieces"]})


def resolved_revision() -> str | None:
    """Commit hash of the downloaded model files (recorded in the cache and in the model card)."""
    if MODEL_REVISION:
        return MODEL_REVISION
    try:
        from huggingface_hub import scan_cache_dir
        for repo in scan_cache_dir().repos:
            if repo.repo_id == MODEL_NAME:
                return sorted(repo.revisions, key=lambda r: r.last_modified)[-1].commit_hash
    except Exception:  # noqa: BLE001 - the revision is informative only
        return None
    return None


class EmbeddingFeatures(BaseEstimator, TransformerMixin):
    """scikit-learn step: cleaned title / description -> frozen e5 embeddings (nothing is learned).

    Rows whose text is in the cache file are looked up (identical numbers on every run);
    any other text is encoded on the fly with the same encoder and settings.
    """

    def __init__(self, parts=("title", "description"), cache_path=None):
        self.parts = parts
        self.cache_path = cache_path

    def fit(self, X, y=None):
        self.n_features_in_ = 2
        return self

    def _vectors(self, part: str, texts: list[str]) -> np.ndarray:
        path = Path(self.cache_path) if self.cache_path else CACHE_PATH
        cache = load_cache(path)[part] if path.exists() else {}
        keys = [text_key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in cache and k not in _LIVE[part]]
        if missing:
            todo = [texts[i] for i in missing]
            vecs = embed_titles(todo) if part == "title" else embed_descriptions(todo)
            for i, v in zip(missing, vecs):
                _LIVE[part][keys[i]] = v
        return np.vstack([cache[k] if k in cache else _LIVE[part][k] for k in keys])

    def transform(self, X):
        blocks = []
        if "title" in self.parts:
            blocks.append(self._vectors("title", [str(t) for t in X["title"]]))
        if "description" in self.parts:
            blocks.append(self._vectors("description", [str(t) for t in X["description_text"]]))
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features=None):
        dim = 384
        return np.array([f"e5_{p}_{i}" for p in self.parts for i in range(dim)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Encode all postings with the pretrained e5 model (CPU).")
    ap.add_argument("--no-extra", action="store_true", help="skip the second snapshot (jobs_extra_train.csv)")
    args = ap.parse_args(argv)
    frames = [pd.read_csv(Path(config.PROCESSED_DIR) / "jobs_main.csv", encoding="utf-8")]
    extra = Path(config.PROCESSED_DIR) / "jobs_extra_train.csv"
    if extra.exists() and not args.no_extra:
        frames.append(pd.read_csv(extra, encoding="utf-8"))
    stats = build_cache(frames)
    meta = load_cache()["meta"]
    print(json.dumps(meta, indent=2))
    print(f"descriptions: {stats['pieces'].mean():.2f} pieces on average, "
          f"{(stats['tokens_covered'] == stats['tokens']).mean():.1%} read completely")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
