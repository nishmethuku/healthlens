import numpy as np
import pytest

from retrieval import _top_k_indices


@pytest.mark.parametrize("k", [0, 1, 5, 100, 5000])
def test_matches_full_sort(k):
    scores = np.random.default_rng(k).random(1000)
    expected = np.argsort(scores)[::-1][:k]
    assert _top_k_indices(scores, k).tolist() == expected.tolist()


def test_ties_return_the_same_scores_as_full_sort():
    scores = np.random.default_rng(0).integers(0, 3, 1000).astype(np.float32)
    got = scores[_top_k_indices(scores, 50)]
    assert got.tolist() == np.sort(scores)[::-1][:50].tolist()
