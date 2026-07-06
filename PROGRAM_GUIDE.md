# visual-funnel-crops 프로그램 안내

## 프로그램 개요

`visual-funnel-crops`는 멀티모달 대형언어모델이 이미지 질의응답을 수행할 때 사용할 수 있는 다중 스케일 시각 입력을 생성하는 프로그램입니다. 입력 이미지와 질문에 대한 관심도 또는 위치 단서를 바탕으로 핵심 관심영역을 찾고, 해당 영역과 주변 문맥을 함께 보존하는 crop portfolio를 구성합니다.

본 프로그램은 Visual Funnel 연구에서 제안한 Contextual Blindness 완화 아이디어를 소프트웨어 형태로 구현한 것입니다. 모델이 세부 정보를 보기 위해 이미지를 좁게 잘라낼 때 주변 문맥이 사라지는 문제를 줄이고, 원본 이미지, 핵심 영역, 확장된 문맥 영역을 함께 제공할 수 있도록 설계되었습니다.

## 본 프로그램의 특징

### 관심영역 기반 시각 입력 구성

- **Attention-guided ROI 추출** - 이미지와 질문에 대한 attention 또는 localization map을 이용해 핵심 관심영역을 계산합니다.
- **다중 스케일 crop 생성** - focal crop, 중간 문맥 crop, 확장 문맥 crop을 계층적으로 생성합니다.
- **문맥 보존 설계** - 세부 정보만 확대하는 방식이 아니라 주변 문맥까지 함께 보존하는 시각 입력을 구성합니다.
- **Entropy-scaled 확장** - attention 분포의 불확실성에 따라 문맥 확장 비율을 자동 조정합니다.

### 멀티모달 모델 추론 지원

- **MLLM 입력 portfolio 생성** - `original`, `focal`, `alpha1`, `alpha2`와 같은 입력 view를 한 번에 구성합니다.
- **Qwen2.5-VL 실행 파이프라인** - Qwen2.5-VL 기반 attention 추출과 Visual Funnel inference를 실행할 수 있습니다.
- **데이터셋 배치 처리** - TextVQA, DocVQA, GQA 등 VQA 형식 데이터셋에 대해 일괄 추론을 수행할 수 있습니다.
- **결과 metadata 기록** - crop bounding box, center, entropy, scale parameter를 JSON으로 저장합니다.

### 개발자 친화적 구조

- **Python API 제공** - 핵심 crop 생성 기능을 라이브러리로 import하여 사용할 수 있습니다.
- **CLI 제공** - JSON attention map과 이미지 파일만으로 crop portfolio를 생성할 수 있습니다.
- **패키지형 구성** - `pyproject.toml` 기반 Python package로 설치와 배포가 가능합니다.
- **테스트 가능한 핵심 로직** - attention normalization, bbox 생성, view selection 로직을 독립적으로 검증할 수 있습니다.

## 주요 기능

### 1. Attention map 정규화

입력 attention map을 음수와 NaN에 강건한 확률 분포로 변환합니다.

```python
from visual_funnel_crops import normalize_attention_map

att_norm = normalize_attention_map(attention)
```

### 2. 관심영역 중심점 계산

정규화된 attention map을 이미지 좌표계로 변환하고, attention-weighted center를 계산합니다.

```python
from visual_funnel_crops import attention_weighted_center

center = attention_weighted_center(att_norm, image_size=(640, 480))
```

### 3. Visual Funnel crop portfolio 생성

focal crop과 두 단계의 context-expanded crop을 생성합니다.

```python
from visual_funnel_crops import build_visual_funnel_portfolio

portfolio = build_visual_funnel_portfolio(
    attention,
    image_size=(640, 480),
    base_size=224,
)
```

생성되는 metadata 예시는 다음과 같습니다.

```json
{
  "entropy": 0.53,
  "alpha1": 1.52,
  "alpha2": 2.24,
  "bboxes": {
    "focal": [210, 120, 434, 344],
    "alpha1": [150, 62, 491, 403],
    "alpha2": [70, 0, 572, 480]
  }
}
```

### 4. crop image 생성

생성된 bounding box를 실제 이미지에 적용하여 선택된 view들을 만듭니다.

```python
from visual_funnel_crops import visual_funnel_images

images, views = visual_funnel_images(
    image,
    portfolio["bboxes"],
    "original,focal,alpha1,alpha2",
)
```

### 5. CLI 기반 portfolio 생성

이미지와 2D attention map JSON을 입력하면 crop metadata와 이미지 파일을 생성합니다.

```bash
visual-funnel-crops portfolio \
  --image example.jpg \
  --attention attention.json \
  --base-size 224 \
  --output portfolio.json \
  --save-crops crops/
```

### 6. Qwen2.5-VL 기반 end-to-end 실행

Qwen2.5-VL 모델을 사용하여 attention map 추출부터 Visual Funnel 답변 생성까지 실행할 수 있습니다.

```bash
python -m visual_funnel_crops.runner \
  --model qwen2_5 \
  --task textvqa \
  --save_path ./results \
  --max_samples 20 \
  --overwrite
```

## 사용 방법

### 설치

기본 crop 생성 기능만 사용할 경우입니다.

```bash
pip install -e .
```

Qwen2.5-VL 기반 inference까지 사용할 경우입니다.

```bash
pip install -e ".[qwen,eval]"
```

### Python API 사용

```python
import numpy as np
from PIL import Image

from visual_funnel_crops import build_visual_funnel_portfolio, visual_funnel_images

image = Image.open("sample.jpg").convert("RGB")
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

### 입력 데이터 형식

CLI의 attention 입력은 2D JSON array입니다.

```json
[
  [0.0, 0.1, 0.2],
  [0.0, 0.6, 0.1],
  [0.0, 0.0, 0.0]
]
```

데이터셋 inference 입력은 다음 형식을 사용합니다.

```json
{
  "id": "example-id",
  "question": "What is written on the sign?",
  "labels": ["answer"],
  "image_path": "relative/path/to/image.jpg"
}
```

## 적용 분야

- 멀티모달 질의응답
- 문서 이미지 이해
- scene text 기반 이미지 이해
- 고해상도 이미지 reasoning
- MLLM inference preprocessing
- attention 기반 시각 입력 구성

## 기대 효과

- 세부 정보 확대와 주변 문맥 보존을 동시에 지원합니다.
- 단일 crop 방식에서 발생하는 Contextual Blindness를 완화할 수 있습니다.
- 모델 재학습 없이 inference-time 입력 구성만으로 활용할 수 있습니다.
- 실험 재현과 소프트웨어 등록에 필요한 프로그램 단위 설명이 가능합니다.
