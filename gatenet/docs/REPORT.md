# GateNet 파이프라인 — 구현 보고서

드론 레이싱 게이트 테두리 분할(segmentation) + 자세 추정 파이프라인.
**실제 데이터는 아직 없으며, 아래 수치는 전부 합성 데이터로 파이프라인이 끝까지 도는지 확인한 결과입니다. 실제 성능 지표가 아닙니다.**

---

## 1. 폴더 구조

```
gatenet/
├── config/
│   ├── gate_map.yaml              방 크기 + 게이트 4개 위치/방향/크기
│   └── camera_placeholder.yaml    FOV 에서 역산한 임시 내부파라미터 + 장착각
├── gnet/                          라이브러리
│   ├── geometry.py                좌표계, 회전, Gate/Room/GateMap
│   ├── camera.py                  어안(Kannala-Brandt) 카메라 + 장착 변환
│   ├── cvat_io.py                 CVAT XML 읽기/쓰기, 마스크 래스터화
│   ├── dataset.py                 clip 단위 split, 증강, Dataset
│   ├── losses.py                  멀티스케일 Dice+BCE, IoU/Dice 지표
│   ├── postprocess.py             마스크 → 코너 → 게이트 ID → PnP
│   └── vis.py                     오버레이 렌더링
├── models/
│   └── gatenet.py                 U-Net (출력 5개). 교체 지점
├── scripts/
│   ├── extract_frames.py          영상 → 프레임 (중복 제거)
│   ├── make_synthetic.py          합성 데이터 렌더러
│   ├── train.py                   학습
│   ├── eval.py                    IoU/Dice (전체/clip별/거리별) + 오버레이
│   ├── eval_pnp.py                후처리 + PnP 오차
│   ├── export_onnx.py             ONNX 내보내기 + 출력 차이 검증
│   ├── bench_latency.py           해상도별 추론 속도 (참고용)
│   └── visibility_study.py        거리별 코너 가시성 통계
├── data/                          데이터 (git 추적 안 함)
├── runs/                          체크포인트/로그/평가 결과
├── LABELING.md                    라벨러용 가이드
├── INTERFACE.md                   모듈 경계 정의 (보성/성호 인계)
└── REPORT.md                      이 문서
```

## 2. 스크립트별 한 줄 사용법

| 스크립트 | 명령 |
|---|---|
| 프레임 추출 | `python scripts/extract_frames.py --videos data/raw_video --out data/frames --every 5 --dedup phash --dedup-threshold 6` |
| 합성 데이터 | `python scripts/make_synthetic.py --out data/synthetic --clips 10 --frames 60` |
| 학습 | `python scripts/train.py --data data/synthetic --name synth10 --epochs 10 --device mps` |
| 평가 | `python scripts/eval.py --data data/synthetic --ckpt runs/synth10/best.pt --split val` |
| 후처리+PnP | `python scripts/eval_pnp.py --data data/synthetic --ckpt runs/synth10/best.pt --source pred --prior noisy` |
| ONNX | `python scripts/export_onnx.py --ckpt runs/synth10/best.pt --full-res-only` |
| 속도 | `python scripts/bench_latency.py --ckpt runs/synth10/best.pt --sizes 360x240 480x320 720x480` |
| 가시성 | `python scripts/visibility_study.py --samples 4000 --pitch-up 0 --pitch-up -15 --pitch-up -30` |

환경: conda `gatenet`, PyTorch MPS. 긴 작업은 `PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i ...` 로 실행.

---

## 3. 합성 데이터 검증 결과

**조건**: 10 clip × 60 프레임 = 600장, clip 단위 split (train 8 clip 480장 / val 2 clip 120장), 입력 360×240, `width_factor=4` (파라미터 1,747,461개), **10 epoch**, batch 16, 증강 strength 1.0. 학습 시간 약 7분 (MPS).

> 10 epoch 는 "파이프라인이 도는가" 확인용입니다. 논문 설정은 100 epoch 이며 `--epochs` 기본값도 100 입니다.

### 3.1 분할 성능 (val, threshold 0.5)

| 구분 | IoU | Dice |
|---|---|---|
| 전체 (120장) | **0.8419** | 0.9051 |
| 게이트가 있는 프레임 (117장) | 0.8378 | 0.9026 |
| clip `syn07` | 0.8051 | 0.8775 |
| clip `syn08` | 0.8787 | 0.9326 |

거리 구간별:

| 거리 | n | IoU | Dice |
|---|---|---|---|
| 0.0–1.5 m | 12 | 0.8298 | 0.9026 |
| 1.5–3.0 m | 91 | 0.8296 | 0.8959 |
| 3.0–5.0 m | 14 | 0.8979 | 0.9461 |

오버레이: `runs/synth10/eval_val/overlays.png` (빨강 = 예측 마스크, 초록 = GT 경계).

### 3.2 후처리 + PnP

prior 는 정답 pose 에 **15 cm / 3°** 노이즈를 준 것 — "직전 프레임 추정치"를 흉내낸 값입니다.

| 지표 | GT 마스크 기준 | 예측 마스크 기준 |
|---|---|---|
| 검출된 구멍 | 112 | 100 |
| 코너 추출 실패율 | **0.0%** (0/112) | **0.0%** (0/100) |
| 게이트 ID 정확도 | **99.1%** (110/111) | **98.9%** (89/90) |
| **G2/G3 매칭 정확도** | **98.7%** (75/76) | **98.4%** (63/64) |
| PnP 성공 | 107/112 | 76/100 |
| 위치 오차 중앙값 | **9.64 cm** | **16.27 cm** |
| 위치 오차 p90 | 45.67 cm | 56.55 cm |
| 자세 오차 중앙값 | **2.00°** | **3.32°** |

거리 구간별 (예측 마스크):

| 거리 | n | 코너 오차 (px) | 위치 오차 (cm) | 자세 오차 (°) |
|---|---|---|---|---|
| 1.5–3.0 m | 47 | 3.29 | 9.84 | 2.55 |
| 3.0–5.0 m | 22 | 2.55 | 24.74 | 4.18 |
| 5.0–8.0 m | 7 | 2.86 | 57.50 | 4.68 |

GT 마스크 기준 거리별 (= 기하 코드의 바닥값):

| 거리 | n | 코너 오차 (px) | 위치 오차 (cm) | 자세 오차 (°) |
|---|---|---|---|---|
| 1.5–3.0 m | 55 | 2.18 | 5.51 | 1.51 |
| 3.0–5.0 m | 24 | 1.86 | 12.82 | 2.54 |
| 5.0–8.0 m | 28 | 2.05 | 37.20 | 3.03 |

읽는 법:
- **코너 오차는 거리와 무관하게 ~2 px** (원본 720×480 기준). 이건 `approxPolyDP` + 윤곽 양자화의 바닥값이지 분할 품질 문제가 아닙니다.
- **위치 오차는 거리에 비례해 커집니다.** 코너 오차가 일정한데 게이트가 작게 보이므로 당연한 결과입니다. 5–8 m 에서 37 cm 는 각도로 환산하면 ~2.7 mrad 수준.
- 예측 마스크가 GT 마스크보다 2배 정도 나쁜 건 10 epoch 짜리 모델이기 때문입니다.
- 거부된 24건 중 14건은 `prior_offset` (prior 에서 1 m 이상 벗어나 버림), 10건은 `unmatched` (마스크 노이즈로 생긴 가짜 구멍). **거부 로직이 의도대로 동작하고 있습니다** — 최대 34 m 짜리 터무니없는 해를 전부 걸러냈습니다.

### 3.3 추론 속도 (참고용)

Apple MPS, batch 1, 출력 5개 전부:

| 해상도 | 평균 (ms) | 중앙값 | p90 | FPS |
|---|---|---|---|---|
| 360×240 | 20.27 | 18.48 | 32.25 | 49.3 |
| 480×320 | 41.02 | 34.70 | 54.23 | 24.4 |
| 720×480 | 77.53 | 65.23 | 102.34 | 12.9 |

**이 숫자는 해상도 간 상대 비교용일 뿐입니다.** 실제 목표는 Jetson + TensorRT 이고, Mac MPS 수치는 그것을 예측하지 못합니다.

### 3.4 ONNX 내보내기

| 항목 | 값 |
|---|---|
| 파일 | `runs/synth10/gatenet.onnx` (7.00 MB, opset 17) |
| 입력 | `image`, `1×3×240×360` 고정 |
| 출력 | `mask_16, mask_8, mask_4, mask_2, mask_1` |
| **torch ↔ onnxruntime 최대 출력 차이** | **2.801 × 10⁻⁶** |

헤드별: `mask_16` 1.19e-6, `mask_8` 1.55e-6, `mask_4` 1.85e-6, `mask_2` 2.80e-6, `mask_1` 2.15e-6.

float32 반올림 수준이므로 TensorRT 변환을 진행해도 됩니다. 단 **shape 이 고정**입니다 — 이유는 [INTERFACE.md](INTERFACE.md) §7.

### 3.5 코너 가시성 — 주의해야 할 결과

카메라가 **40° 위를 보게** 달려 있어서, "게이트가 보인다"와 "PnP 에 쓸 수 있다"가 크게 다릅니다. 방 전체에 카메라를 균일하게 뿌려 측정했습니다 (자세당 16,000 sighting, 고도 0.5–2.5 m, roll 0).

**기수 수평 (pitch_up = 0°, 광축은 수평보다 40° 위)**:

| 거리 | 중심 보임 | 코너 1개 이상 | **4개 전부** | 중심 보일 때 4개 전부 |
|---|---|---|---|---|
| 0–1 m | 12.6% | 60.0% | **0.4%** | 2.9% |
| 1–1.5 m | 15.1% | 38.8% | **1.9%** | 12.8% |
| 1.5–2 m | 15.5% | 32.0% | **4.4%** | 28.1% |
| 2–3 m | 16.4% | 28.9% | **5.6%** | 34.2% |
| 3–4 m | 17.9% | 28.9% | **7.3%** | 40.6% |
| 4–5 m | 18.6% | 28.7% | **9.2%** | 49.3% |
| 5–6.5 m | 19.6% | 29.9% | **9.7%** | 49.7% |
| 6.5–8 m | 24.0% | 32.5% | **13.2%** | 54.7% |
| 전체 | 18.9% | 30.7% | **8.4%** | 44.6% |

기수를 숙이면 크게 나아집니다 (레이싱 쿼드의 실제 순항 자세):

| pitch_up | 광축 | 4개 전부 (전체) | 중심 보일 때 4개 전부 |
|---|---|---|---|
| 0° | +40° | 8.4% | 44.6% |
| −15° | +25° | 18.5% | 68.9% |
| **−30°** | **+10°** | **22.6%** | **76.4%** |

**결론 3가지:**

1. **1 m 이내 게이트는 PnP 로 못 씁니다.** 기수 수평에서 코너 4개가 다 들어올 확률이 0.4%. 통과 직전 구간은 구조적으로 코너가 안 나오므로, 그 구간은 **다른 수단(관성 추측항법 등)으로 메워야 합니다.** 테두리 마스크 자체는 잘 보이므로(60%가 코너 1개 이상) 분할 결과를 버릴 필요는 없습니다.
2. **기수를 숙인 자세에서만 쓸만합니다.** 순항 자세(−30°)에서 "보이는 게이트의 76%가 PnP 가능"은 받아들일 만하지만, 수평 자세의 44.6%는 낮습니다. 호버링/저속 구간에서 자세 추정이 끊길 수 있습니다.
3. **40° 라는 장착각을 재검토할 가치가 있습니다.** 이 수치는 설계 의도일 뿐 측정값이 아닙니다(`config/camera_placeholder.yaml`). 실측 후 다시 돌려보세요.

---

## 4. 모델 구조 — 논문과 다르게 했거나 추측한 부분

SkyDreamer 부록 A / MonoRace GateNet 의 채널 표를 오프라인에서 구할 수 없어 아래는 **추측**입니다. 논문을 확인할 수 있으면 `models/gatenet.py` 만 고치면 됩니다.

| # | 항목 | 한 것 | 근거 / 위험 |
|---|---|---|---|
| 1 | **기본 채널 수** | `(64, 128, 256, 512, 1024)` 를 `f` 로 나눔 | 표준 U-Net 사다리. 논문이 다른 값을 쓸 수 있음. `--width-factor` 로 조절 가능하므로 절대값보다 비율이 중요 |
| 2 | **출력 5개의 위치** | 병목(1/16) 1개 + 디코더 4단(1/8, 1/4, 1/2, 1/1) | 4단 디코더에서 크기가 다른 맵 5개를 만들 방법이 이것뿐. 논문이 입력쪽에 헤드를 더 달았을 가능성 있음 |
| 3 | **출력 헤드** | 1×1 conv → 1채널, 중간 활성화 없음 | 가장 단순한 형태. 논문에 중간 conv 가 있을 수 있음 |
| 4 | **transposed conv 뒤 ReLU** | BN 만 적용, **덧셈 skip 전에는 ReLU 없음** (ReLU 는 뒤따르는 double-conv 에서) | skip 전에 ReLU 를 넣으면 음수 정보가 날아감. 논문 명시 없음 |
| 5 | **BN 하이퍼파라미터** | affine, eps/momentum torch 기본값, dropout 없음 | 명시 없음 |
| 6 | **`_match_hw` 패딩/크롭** | 논문에 없는 추가 코드 | **360 이 16 의 배수가 아닙니다** (360/16 = 22.5). max-pool 내림 때문에 디코더가 1 px 모자라게 돌아오는데, **덧셈 skip 은 concat 과 달리 shape 이 정확히 같아야 합니다.** 중앙 정렬로 패딩/크롭 |
| 7 | **GT 다운스케일 방식** | **max pooling** (평균 아님) | 테두리가 15 cm 라 1/16 스케일에서 면적 평균을 하면 값이 0 에 수렴해 coarse 헤드가 학습 신호를 거의 못 받습니다. max 는 테두리를 살리는 대신 상대적으로 두껍게 만듦 |
| 8 | **5개 헤드 가중치** | 전부 동일 (1.0) | 명시 없음. 추론은 1/1 헤드만 사용 |
| 9 | **좌우 반전 증강** | **기본 끔** (`hflip_prob=0.0`) | 게이트 ID 매칭이 좌우 방향에 의존하므로 반전하면 G2/G3 규칙과 코너 순서가 깨집니다 |
| 10 | **weight decay** | AdamW `1e-4` | 논문 명시 없음 |

학습 설정은 요구사항 그대로입니다: AdamW, lr 1e-3, epoch 10/33/66/90 에서 ×√0.1, 100 epoch, batch 16. **batch 16 이 MPS 에서 OOM 없이 돌았습니다** (360×240, `width_factor=4`). 줄일 필요 없었습니다.

---

## 5. 구현 중 발견한 문제 4가지

기록용입니다. 전부 수정했고 수정 내용은 각 파일 주석에 남겼습니다.

1. **`SOLVEPNP_IPPE_SQUARE` 가 objectPoints 순서를 무시함.** OpenCV 가 정사각형 배치를 하드코딩해서, 대응 관계를 objectPoints 치환으로 표현하면 조용히 틀린 자세(재투영 오차 ~200 px)를 돌려줍니다. 대응은 imagePoints 쪽에서 표현해야 합니다.

2. **좌상단 코너를 `min(x+y)` 로 고르면 틀립니다.** 그건 이미지 대각선 방향 거리라 사각형 종횡비에 편향됩니다. 세로로 긴 사각형이 적당히 roll 되면 **우상단**을 돌려줍니다. 무게중심에서의 방위각이 −135° 에 가장 가까운 코너를 고르는 방식으로 교체했습니다 (겉보기 회전 45° 미만에서 유효 = ±30° roll 범위를 덮음).

3. **평면 정사각형 PnP 는 코너 순서를 재투영 오차로 구분할 수 없습니다.** 코너 4개 = 제약 8개, 호모그래피 = 자유도 8 이라 8가지 순서 **전부가 0.000 px** 로 맞습니다. 서로 13 m 떨어진 해들이 전부 "완벽"했습니다. 수평성으로 90° 회전 4가지는 걸러지지만 **거울상은 원리적으로 못 걸릅니다.** → prior pose 필수. 측정: prior 있으면 107/112 (자세 오차 10° 초과 1건), prior 없으면 **64.3% 만 맞고 28건이 180° 가까이 뒤집힘**.

4. **FLU 프레임의 pitch 부호 함정.** body Y 축이 왼쪽을 향하므로 오른손 법칙상 `R_y(양수)` 는 기수를 **아래로** 내립니다. pitch 를 [−30, +10] 에서 뽑았더니 실제로는 대부분 기수가 **위로** 향했고, +40° 장착각과 겹쳐 렌더링의 42%가 천장만 비췄습니다. `attitude_matrix(roll, pitch_up, yaw)` 를 부호 규약의 단일 기준으로 만들어 해결 (현재 97.2%의 프레임에 게이트가 있음).

추가로, **코너 순서를 개별 최근접으로 매칭하던 코드**가 현실적인 prior(15 cm/3°)에서 검출의 약 1/5(21/112)을 버리고 있었습니다. 투영 코너 2개가 같은 검출 코너로 몰려 순열이 깨지는 경우입니다. 8가지 순서를 통째로 점수 매기는 방식으로 바꿔 112건 중 거부 0건이 되었습니다.

---

## 6. 카메라 설정에 대한 경고

`config/camera_placeholder.yaml` 의 내부파라미터는 **FOV 에서 역산한 값이지 측정값이 아닙니다.** 체커보드 캘리브레이션 전까지 위 PnP 오차 수치의 절대값은 의미가 없습니다 (상대 비교는 유효).

발견한 모순 하나:
- 등거리(equidistant) 모델로 FOV 114.6°×92.15° 를 맞추면 `fx=359.97, fy=298.45` 로 **둘이 20% 차이**납니다. 정사각 픽셀 어안 렌즈에서는 `fx ≈ fy` 여야 합니다.
- 같은 FOV 를 **핀홀(rectilinear)** 모델로 풀면 `fx=231.12, fy=231.16` 으로 **0.02% 이내 일치**합니다.

→ 주어진 FOV 수치는 거의 확실히 **데이터시트의 핀홀 환산 FOV** 이지 어안 FOV 가 아닙니다. 그렇다면 실제 렌즈의 FOV 는 명시값보다 넓거나, 아니면 왜곡이 약해서 핀홀+방사왜곡 모델이 더 잘 맞을 수 있습니다. **투영 모델 선택 자체가 걸린 문제이므로 캘리브레이션에서 반드시 확인하세요.**

---

## 7. 실제 데이터가 들어오면 돌릴 명령 순서

```bash
# 0) 환경
conda activate gatenet
export PYTORCH_ENABLE_MPS_FALLBACK=1

# 1) 카메라 캘리브레이션 결과를 config/camera.yaml 로 저장 (calibrated: true)
#    키 구조는 config/camera_placeholder.yaml 과 동일하게. mount: 블록은 그대로 둘 것.

# 2) 영상 → 프레임 (원본 해상도 PNG, 왜곡 보정 절대 하지 말 것)
python scripts/extract_frames.py \
    --videos data/raw_video --out data/frames \
    --every 5 --dedup phash --dedup-threshold 6 --note "2026-11 1차 촬영"

# 3) data/frames/images/ 를 zip 으로 묶어 CVAT 업로드
#    LABELING.md 대로 라벨링 (gate_outer / gate_inner, 속성 gate_id=1..4)
#    내보내기: "CVAT for images 1.1"  →  data/frames/annotations.xml

# 4) 라벨이 제대로 읽히는지 확인
python -c "from gnet.dataset import load_annotations as L; a=L('data/frames/annotations.xml'); \
print(len(a),'frames,',sum(len(x.polygons) for x in a),'polygons')"

# 5) 학습 (clip 단위로 자동 분할. 논문 설정 = 100 epoch)
caffeinate -i python scripts/train.py \
    --data data/frames --name real01 \
    --epochs 100 --batch-size 16 --device mps --aug-strength 1.0
#    OOM 이면 --batch-size 8, 그래도 안 되면 --width-factor 8

# 6) 평가 (거리 구간별은 GT pose 가 없으므로 자동으로 생략됨)
python scripts/eval.py --data data/frames --ckpt runs/real01/best.pt --split val
#    runs/real01/eval_val/overlays.png 를 눈으로 반드시 확인할 것

# 7) 후처리 점검 — GT 마스크로 먼저 돌려 라벨/기하 문제를 분리
python scripts/eval_pnp.py --data data/frames --source gt --split all --prior gt
#    poses.json 이 없으면 PnP 비교는 건너뜀. 코너 추출 실패율만 보면 됨

# 8) ONNX 내보내기 (Jetson 인계)
python scripts/export_onnx.py --ckpt runs/real01/best.pt \
    --out runs/real01/gatenet.onnx --full-res-only
#    최대 출력 차이가 1e-4 를 넘으면 TensorRT 로 넘기기 전에 원인 확인

# 9) (선택) 실측 장착각으로 코너 가시성 다시 확인
python scripts/visibility_study.py --camera config/camera.yaml \
    --samples 4000 --pitch-up 0 --pitch-up -15 --pitch-up -30
```

**순서상 주의**
- (1) 캘리브레이션을 먼저 하세요. 내부파라미터가 바뀌면 PnP 수치가 전부 바뀝니다. 분할 학습 자체는 내부파라미터와 무관하므로 (2)~(6)은 먼저 진행해도 됩니다.
- (3) 라벨링 전에 라벨러에게 [LABELING.md](LABELING.md) 를 읽히세요. 특히 **G2/G3 분리 규칙**. 이걸 틀리면 다시 라벨링해야 합니다.
- (7) 을 (6) 보다 먼저 돌려도 됩니다. GT 마스크 후처리가 실패하면 모델이 아니라 **라벨이 잘못된 것**입니다.
- 실비행 PnP 는 성호 코드로 교체됩니다. 넘길 데이터 형식과 두 가지 함정은 [INTERFACE.md](INTERFACE.md) §4 에 정리했습니다.
