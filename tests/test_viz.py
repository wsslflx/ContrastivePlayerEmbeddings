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


def _page(tmp_path, payload: dict, logo: bool = True):
    from women_player_embedding.viz import TEMPLATE

    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
    html = html.replace("/*__LOGO__*/", "data:image/png;base64,AAAA" if logo else "")
    path = tmp_path / "page.html"
    path.write_text(html)
    return path


def _payload() -> dict:
    space = {
        "key": "model",
        "label": "m",
        "dim": 64,
        "nn": [[1], [0]],
        "sims": [[0.9], [0.9]],
        "pca2": [[0, 1], [1, 0]],
        "pca3": [[0, 1, 2], [1, 0, 2]],
        "umap2": [[0, 1], [1, 0]],
        "pca_var": [0.2, 0.1, 0.05],
    }
    player = {
        "id": 1,
        "name": "A",
        "team": "T",
        "league": "L",
        "pos": "CM",
        "position": "Center Midfield",
        "foot": "right",
        "minutes": 900,
    }
    return {
        "generated": "2026-01-01",
        "min_minutes": 450,
        "repo_url": "https://x",
        "players": [player, {**player, "id": 2}],
        "spaces": [space],
        "stats": {"defs": [], "values": [], "pct": [], "heat": [], "grid": [6, 4]},
    }


def test_check_publishable_accepts_aggregates_and_rejects_the_rest(tmp_path) -> None:
    import pytest

    from women_player_embedding.viz import check_publishable

    check_publishable(_page(tmp_path, _payload()))  # passes
    bad = _payload() | {"embeddings": [[0.1] * 64]}
    with pytest.raises(ValueError, match="unexpected payload keys"):
        check_publishable(_page(tmp_path, bad))
    bad = _payload()
    bad["spaces"][0]["umap2"] = [[0.0] * 64, [0.0] * 64]  # a full vector disguised
    with pytest.raises(ValueError, match="more than 3 dimensions"):
        check_publishable(_page(tmp_path, bad))
    with pytest.raises(ValueError, match="logo"):
        check_publishable(_page(tmp_path, _payload(), logo=False))


def test_logo_data_uri(tmp_path) -> None:
    from women_player_embedding.viz import logo_data_uri

    assert logo_data_uri(tmp_path / "missing.png") == ""
    (tmp_path / "logo.png").write_bytes(b"\x89PNG")
    assert logo_data_uri(tmp_path / "logo.png").startswith("data:image/png;base64,")
