"""Visual Funnel Crops.

Utilities for building attention-guided, multi-scale image crop portfolios for
multimodal large language model inference.
"""

from .portfolio import (
    attention_weighted_center,
    build_visual_funnel_portfolio,
    crop_portfolio_images,
    normalize_attention_map,
    normalized_attention_entropy,
    parse_visual_funnel_views,
    square_bbox_from_center,
    visual_funnel_images,
    visual_funnel_scales,
)

__all__ = [
    "attention_weighted_center",
    "build_visual_funnel_portfolio",
    "crop_portfolio_images",
    "normalize_attention_map",
    "normalized_attention_entropy",
    "parse_visual_funnel_views",
    "square_bbox_from_center",
    "visual_funnel_images",
    "visual_funnel_scales",
]

__version__ = "0.1.0"
