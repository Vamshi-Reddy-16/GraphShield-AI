import numpy as np
import pytest

from graph.scalable import deterministic_chunks, sparse_edge_index


def test_chunks_cover_nodes_once():
    chunks = deterministic_chunks(11, 4)
    assert np.concatenate(chunks).tolist() == list(range(11))
    assert len(chunks) == 3


def test_sparse_edge_index_validates_bounds():
    pytest.importorskip("torch")
    edges = sparse_edge_index([0, 1], [1, 2], 3)
    assert tuple(edges.shape) == (2, 2)
    with pytest.raises(ValueError, match="outside"):
        sparse_edge_index([0], [3], 3)


def test_chunk_size_is_positive():
    with pytest.raises(ValueError):
        deterministic_chunks(5, 0)
