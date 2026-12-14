# GateNet

카메라 영상에서 게이트 프레임을 분할하는 U-Net입니다 (SkyDreamer Appendix A 구조). 최종 모델은 왜곡 보정한 320×240 입력을 받아 64×64 마스크를 출력하고, 이 마스크가 월드 모델의 관측으로 들어갑니다.

![데이터셋 장면 구성](../docs/figures/gatenet_dataset_scenes.jpg)

## 설치

```bash
cd gatenet
pip install -r requirements.txt
```

스크립트의 기본 장치는 `--device mps`(맥 M1)입니다. 다른 환경에서는 `--device cuda` 또는 `--device cpu`로 바꿔 주세요.

## 학습된 가중치

| 파일 | 위치 |
|---|---|
| ONNX (240×320 입력, Jetson 배포용) | [`ros/gatenet_ros/configs/gatenet_240x320.onnx`](ros/gatenet_ros/configs/gatenet_240x320.onnx) |
| PyTorch 체크포인트 (ep 47, 채택 모델) | [Releases v1.0](https://github.com/jkp030424/world-model-e2e-drone-racing/releases/tag/v1.0)의 `gatenet_u320_ep47.zip` |

## 데이터

데이터셋(545장, 촬영 원본 포함 약 6 GB)은 레포에 넣지 않았습니다. 스크립트는 아래 경로를 기본값으로 씁니다.

```
data/
├── frames/                       촬영 영상에서 뽑은 1640×1232 프레임
├── roboflow_export_v1/           Roboflow COCO Segmentation 내보내기 (train 448 / valid 97)
├── review_removed_verdict_v1.csv 필터가 지운 덩어리 재검수 결과 (60개 중 게이트 15개)
└── u320_v1/                      build_u320.py 결과 (320×240 보정 학습셋)
```

## 실행

### 1. 라벨링 파이프라인 (`tools/labeling/`)

HSV 자동 라벨 → 오탐 필터(빨간 간판·소화기 등) → Roboflow 수동 검수 순서입니다. 버전별 기록은 [`docs/PRELABEL*.md`](docs/), 라벨링 기준은 [`docs/LABELING.md`](docs/LABELING.md)에 있습니다.

```bash
python tools/labeling/prelabel.py --help        # HSV 자동 라벨
python tools/labeling/filter_signs.py --help    # 간판류 오탐 제거
python tools/labeling/export_roboflow.py --help # Roboflow 업로드용 내보내기
python scripts/review_removed.py --help         # 필터가 지운 덩어리 재검수
```

### 2. 320×240 학습셋 만들기

```bash
python scripts/build_u320.py --out data/u320_v1
```

카메라 캘리브레이션(`configs/calib_1640x1232_v2.yaml`)으로 왜곡을 보정하고, 재검수에서 복원한 게이트 15개를 라벨에 다시 넣습니다.

### 3. 학습

```bash
python scripts/train_320.py --name u320_scratch --epochs 100
```

AdamW 1e-3, 배치 16, Dice + 2·BCE (출력 5개 전부), 증강은 줌 2배·회전 15°·색조 5. 게이트가 있는 valid 프레임의 IoU가 가장 높은 체크포인트를 `runs/<name>/best.pt`로 저장합니다.

### 4. 평가

```bash
python scripts/eval_320.py --new runs/u320_scratch/best.pt --out runs/u320_scratch/eval_best
```

전체 / 게이트 있는 프레임 / 더블 게이트 / 근접 / 블러 / 트랙 주행 장면별 IoU와 게이트 없는 프레임의 오탐을 출력합니다.

### 5. ONNX 내보내기

```bash
python scripts/export_onnx.py --ckpt runs/u320_scratch/best.pt --out runs/u320_scratch/gatenet.onnx
```

CPU에서 고정 입력 크기로 내보내고, PyTorch 대비 최대 출력 오차를 함께 출력합니다.

### 6. Jetson에서 실행

[`ros/README.md`](ros/README.md)를 보세요. TensorRT FP16 엔진 변환, ROS 2 노드 실행, 파라미터 설명이 있습니다.

## 결과

| 항목 | 값 |
|---|---|
| Valid IoU (게이트 있는 프레임) | **0.929** |
| 64×64 출력 IoU | 0.931 |
| 더블 게이트 / 근접 / 블러 / 트랙 주행 | 0.921 / 0.955 / 0.935 / 0.931 |
| Jetson Orin Nano 추론 | **3.2 ms** |

자세한 기록: [`docs/RETRAIN_320.md`](docs/RETRAIN_320.md)
