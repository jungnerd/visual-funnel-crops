# visual-funnel-crops

Attention-guided multi-scale crop portfolio generation for multimodal large
language model inference.

This repository packages the crop construction component of **Visual Funnel**,
a training-free method for mitigating contextual blindness in multimodal large
language models. Given an image, a question, and an attention or localization
signal, the software builds a visual input portfolio that preserves both
fine-grained detail and surrounding context.

> Based on the Visual Funnel research project  
> **Visual Funnel: Resolving Contextual Blindness in Multimodal Large Language Models**  
> Accepted to CVPR 2026 Findings. [[Paper](https://arxiv.org/abs/2512.10362)]

<p align="center">
  <img src="images/visual_funnel_method.png" width="900" alt="Visual Funnel method overview">
</p>

## What It Does

`visual-funnel-crops` converts a visual attention map into a structured set of
image views for MLLM inference.

1. normalize a 2D attention or localization map,
2. compute attention entropy,
3. identify a focal region of interest,
4. expand the region with entropy-scaled context windows,
5. return or save a portfolio such as `original`, `focal`, `alpha1`, `alpha2`.

Default scale functions.

```text
alpha1 = 1.2 + 0.6 * H_norm
alpha2 = 1.6 + 1.2 * H_norm
```

## Installation

```bash
pip install -e .
```

For Qwen2.5-VL based attention extraction and end-to-end inference.

```bash
pip install -e ".[qwen,eval]"
```

## Python Usage

```python
import numpy as np
from PIL import Image

from visual_funnel_crops import build_visual_funnel_portfolio, visual_funnel_images

image = Image.open("example.jpg").convert("RGB")
attention = np.load("attention.npy")

portfolio = build_visual_funnel_portfolio(
    attention,
    image.size,
    base_size=224,
)

images, views = visual_funnel_images(
    image,
    portfolio["bboxes"],
    "original,focal,alpha1,alpha2",
)
```

## CLI Usage

Build crop metadata from an image and a 2D attention map stored as JSON:

```bash
visual-funnel-crops portfolio \
  --image example.jpg \
  --attention attention.json \
  --base-size 224 \
  --output portfolio.json \
  --save-crops crops/
```

The output JSON includes normalized entropy, scale parameters, crop centers, and
bounding boxes for the focal and context-expanded views.

## End-to-End Qwen2.5-VL Inference

The package also keeps the original Visual Funnel Qwen2.5-VL runner for
reproducible experiments.

```bash
python -m visual_funnel_crops.runner \
  --model qwen2_5 \
  --task textvqa \
  --save_path ./results \
  --max_samples 20 \
  --overwrite
```

Dataset paths are configured in `visual_funnel_crops.config`. You can override
them with the path override options.

```bash
python -m visual_funnel_crops.runner \
  --model qwen2_5 \
  --task textvqa \
  --question_path_override /path/to/data.json \
  --image_path_override /path/to/images \
  --save_path ./results \
  --overwrite
```

## Input Data

The pure crop CLI expects a 2D JSON array.

```json
[
  [0.0, 0.1, 0.2],
  [0.0, 0.6, 0.1],
  [0.0, 0.0, 0.0]
]
```

For dataset inference, each JSON row should include this shape.

```json
{
  "id": "example-id",
  "question": "What is written on the sign?",
  "labels": ["answer"],
  "image_path": "relative/path/to/image.jpg"
}
```

## Repository Scope

This repository is software-registration oriented. It focuses on the reusable
program components that generate attention-guided multi-scale crops and visual
input portfolios. The broader research code remains available in the original
Visual Funnel repository.

## Citation

If you use this software in research, please cite the Visual Funnel paper.

```bibtex
@article{jung2025visualfunnel,
  title   = {Visual Funnel: Resolving Contextual Blindness in Multimodal Large Language Models},
  author  = {Jung, Woojun and Go, Jaehoon and Jeon, Mingyu and Yoon, Sunjae and Kim, Junyeong},
  journal = {arXiv preprint arXiv:2512.10362},
  year    = {2025}
}
```

## License

This project is licensed under the MIT License.
