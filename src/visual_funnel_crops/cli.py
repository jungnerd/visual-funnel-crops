"""Command line interface for Visual Funnel Crops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .portfolio import build_visual_funnel_portfolio, visual_funnel_images


def _load_attention(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return np.asarray(data, dtype=np.float64)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visual-funnel-crops",
        description="Build attention-guided multi-scale crop portfolios for MLLM inputs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    portfolio = subparsers.add_parser(
        "portfolio",
        help="Build crop metadata from an image and a 2D attention map JSON file.",
    )
    portfolio.add_argument("--image", required=True, help="Input image path.")
    portfolio.add_argument(
        "--attention",
        required=True,
        help="JSON file containing a 2D attention map.",
    )
    portfolio.add_argument(
        "--base-size",
        type=float,
        default=224,
        help="Base focal crop side length in image pixels.",
    )
    portfolio.add_argument("--output", required=True, help="Output JSON path.")
    portfolio.add_argument(
        "--save-crops",
        help="Optional directory for selected crop images.",
    )
    portfolio.add_argument(
        "--views",
        default="original,focal,alpha1,alpha2",
        help="Comma-separated views to save when --save-crops is set.",
    )
    portfolio.add_argument("--alpha1-base", type=float, default=1.2)
    portfolio.add_argument("--alpha1-entropy", type=float, default=0.6)
    portfolio.add_argument("--alpha2-base", type=float, default=1.6)
    portfolio.add_argument("--alpha2-entropy", type=float, default=1.2)

    return parser


def cmd_portfolio(args: argparse.Namespace) -> int:
    image = Image.open(args.image).convert("RGB")
    attention = _load_attention(args.attention)

    metadata = build_visual_funnel_portfolio(
        attention,
        image.size,
        args.base_size,
        alpha1_base=args.alpha1_base,
        alpha1_entropy=args.alpha1_entropy,
        alpha2_base=args.alpha2_base,
        alpha2_entropy=args.alpha2_entropy,
    )
    metadata["image_path"] = args.image

    if args.save_crops:
        output_dir = Path(args.save_crops)
        images, views = visual_funnel_images(image, metadata["bboxes"], args.views)
        metadata["saved_views"] = {}
        for view, crop in zip(views, images):
            crop_path = output_dir / f"{view}.png"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            crop.save(crop_path)
            metadata["saved_views"][view] = str(crop_path)

    _write_json(Path(args.output), metadata)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "portfolio":
        return cmd_portfolio(args)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
