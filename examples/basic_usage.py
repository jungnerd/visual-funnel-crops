"""Minimal Visual Funnel crop portfolio example."""

import numpy as np
from PIL import Image

from visual_funnel_crops import build_visual_funnel_portfolio, visual_funnel_images


image = Image.new("RGB", (640, 480), "white")

attention = np.zeros((12, 16), dtype=float)
attention[4:8, 6:10] = 1.0

portfolio = build_visual_funnel_portfolio(
    attention,
    image.size,
    base_size=160,
)
images, views = visual_funnel_images(
    image,
    portfolio["bboxes"],
    "original,focal,alpha1,alpha2",
)

print(portfolio)
print(f"Created {len(images)} views: {views}")
