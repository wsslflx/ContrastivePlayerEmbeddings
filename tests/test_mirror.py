from __future__ import annotations

import numpy as np
import pandas as pd

from women_player_embedding.dataset import TokenStore
from women_player_embedding.features import CAT_FIELDS
from women_player_embedding.mirror import (
    attribute_agreement,
    mirror_store,
    side_of,
    symmetrize,
)

CONT = ("x", "y", "end_x", "end_y", "dt_prev")
VOCAB = {f: ["a", "b"] for f in CAT_FIELDS} | {
    "body_part": ["Head", "Left Foot", "Left Hand", "Right Foot", "Right Hand"]
}


def _store() -> TokenStore:
    bp = CAT_FIELDS.index("body_part")
    cat = np.full((4, len(CAT_FIELDS)), 2, dtype=np.int32)
    cat[:, bp] = [2, 3, 4, 5]  # Head, Left Foot, Left Hand, Right Foot
    cont = np.array([[0.1, 0.2, 0.3, 0.9, 0.5]] * 4, dtype=np.float32)  # y = 0.2, end_y = 0.9
    index = pd.DataFrame({"offset": [0], "length": [4]})
    sizes = tuple(len(VOCAB[f]) + 2 for f in CAT_FIELDS)
    return TokenStore(cat, cont, index, sizes, CONT, vocab=VOCAB)


def test_mirror_flips_y_and_swaps_sides_and_is_involution() -> None:
    s = _store()
    m = mirror_store(s)
    bp = CAT_FIELDS.index("body_part")
    assert m.cat[:, bp].tolist() == [2, 5, 6, 3]  # Head stays; L foot<->R foot; L hand->R hand
    assert np.allclose(m.cont[:, 1], 0.8) and np.allclose(m.cont[:, 3], 0.1)
    assert np.array_equal(m.cont[:, [0, 2, 4]], s.cont[:, [0, 2, 4]])  # x, end_x, time unchanged
    mm = mirror_store(m)
    assert np.array_equal(mm.cat, s.cat) and np.allclose(mm.cont, s.cont)
    assert np.array_equal(s.cat[:, bp], [2, 3, 4, 5])  # original untouched


def test_symmetrize_is_mirror_invariant() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(5, 8)), rng.normal(size=(5, 8))
    assert np.allclose(symmetrize(a, b), symmetrize(b, a), atol=1e-6)
    assert np.allclose(np.linalg.norm(symmetrize(a, b), axis=1), 1.0, atol=1e-5)


def test_side_and_agreement() -> None:
    assert [side_of(p) for p in ("Left Back", "Right Wing", "Center Forward")] == [
        "left",
        "right",
        "centre",
    ]
    x = np.array([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.1, 0.99]])
    labels = pd.Series(["L", "L", "R", "R"])
    same, rnd = attribute_agreement(x, labels, k=1)
    assert same == 1.0 and rnd == 0.5
    assert attribute_agreement(x, labels, k=1, only="L") == (1.0, 0.5)
