"""Stable hashed bag-of-words. Python's hash() is not used."""

import zlib

import numpy as np
from numpy.typing import NDArray

WIDTH = 64


def token_bucket(token: str, width: int = WIDTH) -> int:
    return zlib.crc32(token.encode("utf-8")) % width


def hash_matrix(texts: tuple[str, ...] | list[str], width: int = WIDTH) -> NDArray[np.float64]:
    matrix = np.zeros((len(texts), width), dtype=np.float64)
    for row, text in enumerate(texts):
        for token in text.split():
            matrix[row, token_bucket(token, width)] += 1.0
        norm = float(np.linalg.norm(matrix[row]))
        if norm > 0:
            matrix[row] /= norm
    return matrix
