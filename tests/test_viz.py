from __future__ import annotations

import json

import numpy as np
import pandas as pd

from women_player_embedding.viz import TEMPLATE, neighbours, population


def test_neighbours_exclude_self_and_sorted() -> None:
    x = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]])
    nn, sims = neighbours(x, k=2)
    assert nn[0] == [1, 2] and all(0 not in row[:1] for row in nn[:1])
    assert all(row == sorted(row, reverse=True) for row in sims)
    assert all(i not in row for i, row in enumerate(nn))


def test_population_filters_and_orders() -> None:
    meta = pd.DataFrame(
        {
            "player_id": [1, 2, 3],
            "player_name": ["B", "A", "C"],
            "minutes": [500.0, 900.0, 100.0],
            "position_group": ["CF", "CB", "GK"],
        }
    )
    pop = population(meta, 450)
    assert pop["player_id"].tolist() == [2, 1]  # CB before CF, player 3 below threshold


def test_template_has_data_placeholder() -> None:
    html = TEMPLATE.read_text()
    assert html.count("/*__DATA__*/null") == 1
    payload = json.dumps({"x": "</script>"}).replace("</", "<\\/")
    assert "</script>" not in payload
