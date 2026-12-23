"""Visualizações da interface (ui/viz.py): imagens, isolamento, suites e guia."""

import numpy as np
import pandas as pd

from ui import viz


def test_mosaic_and_signed_images():
    m = viz.mosaic(np.random.rand(5, 784), ncols=3, pad=2)
    assert m.shape == (2 * 30 + 2, 3 * 30 + 2) and m.min() >= 0 and m.max() <= 1
    assert viz.mosaic(None).shape == (1, 1)
    rgb = viz.signed_rgb(np.array([[-1.0, 0.0, 1.0]]))
    assert rgb.shape == (1, 3, 3) and rgb.dtype == np.uint8
    assert rgb[0, 0, 2] > rgb[0, 0, 0] and rgb[0, 2, 0] > rgb[0, 2, 2]  # azul negativo, vermelho positivo
    assert viz.signed_mosaic(np.random.randn(4, 784), ncols=2).shape[2] == 3
    w, b = viz.first_layer_rows(np.arange(784 * 3 + 3 + 30 + 10, dtype=float), 3)
    assert w.shape == (3, 784) and b.tolist() == [2352.0, 2353.0, 2354.0]
    assert viz.upscale(np.ones((2, 2)), 3).shape == (6, 6)


def test_suite_helpers(tmp_path):
    d = tmp_path / "replication_check"
    d.mkdir()
    rows = pd.DataFrame([{"condition": f"{f}_dp{s}", "seed": k, "analytic_ssim": s * k}
                         for f in ("ind_last", "agg_pairs20") for s in (0.0001, 0.01) for k in (1, 2)])
    rows.to_csv(d / "rows.csv", index=False)
    (tmp_path / "_arquivo").mkdir()
    assert viz.list_suites(tmp_path) == ["replication_check"]
    data = viz.load_suite("replication_check", tmp_path)
    assert "réplica do artigo" in data["description"] and not data["rows"].empty
    curves = viz.dp_curves(data["rows"], "analytic_ssim")
    assert set(curves["forma"]) == {"ind_last", "agg_pairs20"} and len(curves) == 4
    grid = viz.capacity_grid(pd.DataFrame([{"condition": "h10_n50", "m": 1.0}, {"condition": "h100_n1", "m": 2.0}]), "m")
    assert grid.to_dict("records") == [{"h": 10, "n": 50, "m": 1.0}, {"h": 100, "n": 1, "m": 2.0}]
    assert viz.capacity_grid(rows, "inexistente").empty


def test_guide_sections(tmp_path):
    p = tmp_path / "g.md"
    p.write_text("# T\nintro\n## A\ntexto a\n```\n## não é seção\n```\n## B\ntexto b\n", encoding="utf-8")
    secs = viz.guide_sections(p)
    assert [t for t, _ in secs] == ["Abertura", "A", "B"]
    assert "não é seção" in secs[1][1]
