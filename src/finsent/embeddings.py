"""Sentence embeddings from all-MiniLM-L6-v2, run on CPU with ONNX Runtime.

Optional: install with `pip install -e ".[embeddings]"`. The 83 MB model is downloaded
once from the copy that the Chroma project hosts, and checked against a known hash.
"""

import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from finsent.data import ROOT

URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
CACHE = ROOT / ".cache"
MAX_TOKENS = 256


def _download() -> Path:
    folder = CACHE / "onnx"
    if (folder / "model.onnx").exists():
        return folder
    CACHE.mkdir(exist_ok=True)
    archive = CACHE / "onnx.tar.gz"
    urllib.request.urlretrieve(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        archive.unlink()
        raise RuntimeError("The downloaded embedding model does not match the expected hash")
    with tarfile.open(archive) as tar:
        tar.extractall(CACHE, filter="data")
    archive.unlink()
    return folder


def embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Mean-pooled, unit-length embeddings, in the order of `texts`."""
    import onnxruntime as ort
    from tokenizers import Padding, Tokenizer, Truncation

    folder = _download()
    tokenizer = Tokenizer.from_file(folder / "tokenizer.json").compile()
    session = ort.InferenceSession(folder / "model.onnx", providers=["CPUExecutionProvider"])

    vectors = np.zeros((len(texts), 384), dtype=np.float32)
    by_length = np.argsort([len(t) for t in texts])  # less padding per batch
    for start in range(0, len(texts), batch_size):
        idx = by_length[start : start + batch_size]
        batch = tokenizer.encode_batch(
            [texts[i] for i in idx],
            padding=Padding(),
            truncation=Truncation(max_length=MAX_TOKENS),
        )
        ids = np.array([e.ids for e in batch], dtype=np.int64)
        mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
        hidden = session.run(
            None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        )[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        vectors[idx] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return vectors
