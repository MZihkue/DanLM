"""Shared provenance and streaming format for the DanLM RC2 research tools."""

import hashlib
import json

COMMIT = "37437a500d5c643e5d4499c57b9aff11c596a6c4"
WEIGHT = "5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244"
CHECKPOINT = "ckpts/DanLM_v1/dansformer_v1_best_eval.pt"
SCHEMA = "danlm-rc2/1"
TOLERANCE = {"atol": 1e-5, "rtol": 1e-4}
RANKS = "23456789TJQKABR"
TYPES = ("pass", "single", "double", "triple", "fullhouse", "tube", "plate",
         "straight", "normalbomb", "flushbomb", "jokerbomb")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def emit(stream, record):
    stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")

