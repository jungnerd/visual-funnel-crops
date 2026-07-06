import numpy as np
import pytest
from PIL import Image

from visual_funnel_crops import (
    build_visual_funnel_portfolio,
    normalize_attention_map,
    parse_visual_funnel_views,
    visual_funnel_images,
)


def test_normalize_attention_map_handles_zero_map():
    normalized = normalize_attention_map(np.zeros((2, 2)))

    assert normalized.shape == (2, 2)
    assert np.isclose(normalized.sum(), 1.0)
    assert np.allclose(normalized, 0.25)


def test_build_visual_funnel_portfolio_returns_ordered_boxes():
    attention = np.zeros((4, 4), dtype=float)
    attention[1:3, 1:3] = 1.0

    portfolio = build_visual_funnel_portfolio(
        attention,
        image_size=(400, 300),
        base_size=100,
    )

    assert set(portfolio["bboxes"]) == {"focal", "alpha1", "alpha2"}
    assert 0.0 <= portfolio["entropy"] <= 1.0
    assert portfolio["alpha2"] >= portfolio["alpha1"]

    for bbox in portfolio["bboxes"].values():
        x1, y1, x2, y2 = bbox
        assert 0 <= x1 < x2 <= 400
        assert 0 <= y1 < y2 <= 300


def test_visual_funnel_images_respects_view_order():
    image = Image.new("RGB", (100, 100), "white")
    bboxes = {
        "focal": [25, 25, 75, 75],
        "alpha1": [10, 10, 90, 90],
        "alpha2": [0, 0, 100, 100],
    }

    crops, views = visual_funnel_images(image, bboxes, "focal,alpha2")

    assert views == ["focal", "alpha2"]
    assert [crop.size for crop in crops] == [(50, 50), (100, 100)]


def test_parse_visual_funnel_views_rejects_unknown_view():
    with pytest.raises(ValueError):
        parse_visual_funnel_views("original,unknown")
