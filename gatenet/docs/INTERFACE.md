# 인터페이스 정의

모듈 경계 문서. **모델 교체(보성)** 와 **PnP 교체(성호)** 두 지점이 핵심입니다.

---

## 1. 좌표계 (geometry.py)

| 프레임 | 축 | 비고 |
|---|---|---|
| `world` | X 오른쪽, Y 앞(방 길이), Z 위 | 미터 |
| `body` | X 앞, Y 왼쪽, Z 위 (FLU) | 드론 기체 |
| `camera` | X 오른쪽, Y 아래, Z 앞 | OpenCV optical |
| `gate` | X 게이트 오른쪽, Y 위(= world +Z), Z = −법선 | 접근하는 조종사 기준 |

**자세 부호**: `attitude_matrix(roll, pitch_up, yaw)` 가 유일한 기준입니다. `pitch_up` 이 **양수면 기수가 위**입니다.

> ⚠️ FLU 에서 body Y 축이 왼쪽을 향하므로, 순수 `R_y(θ)` 는 오른손 법칙상 기수를 **아래로** 내립니다. 원시 함수 `rpy_to_matrix()` 를 직접 쓰면 부호가 뒤집힙니다. 파이프라인 전체는 `attitude_matrix()` 만 씁니다.

게이트의 `yaw_deg` 는 통과 법선 방향이고, world +X 에서 반시계로 잽니다.

---

## 2. 모델 (models/gatenet.py) — 보성 교체 지점

```python
from models.gatenet import build_model
model = build_model(width_factor=4.0)     # 논문 채널 수를 4로 나눔
```

### 입력
| 항목 | 값 |
|---|---|
| shape | `(N, 3, H, W)` |
| dtype | `float32` |
| 범위 | `[0, 1]` |
| 채널 순서 | **RGB** (OpenCV 의 BGR 아님) |
| 기본 해상도 | `W=360, H=240`. **이보다 작게 쓰지 말 것** |
| 정규화 | 없음 (`/255.0` 만) |

### 출력
```python
outs = model(x)                  # list[Tensor], 길이 5, 확률 (sigmoid 적용됨)
outs = model(x, return_logits=True)   # 손실함수용 raw logits
mask = model.predict(x)          # (N, 1, H, W) 최종 해상도 확률만
```

| 인덱스 | 스케일 | 360×240 기준 shape |
|---|---|---|
| 0 | 1/16 | `(N,1,15,22)` |
| 1 | 1/8 | `(N,1,30,45)` |
| 2 | 1/4 | `(N,1,60,90)` |
| 3 | 1/2 | `(N,1,120,180)` |
| 4 | 1/1 | `(N,1,240,360)` ← 추론에 쓰는 것 |

**교체 조건**: 위 입출력 계약만 지키면 `build_model` 을 통째로 바꿔도 됩니다. 출력이 5개가 아니면 `gnet/losses.py` 의 `MultiScaleDiceBCE` 가 길이를 자동으로 따라가므로 학습은 그대로 돕니다. 단 `model.predict()` 가 **최종 해상도 확률 맵**을 돌려줘야 후처리가 동작합니다.

---

## 3. 후처리 출력 (gnet/postprocess.py)

```python
from gnet.postprocess import estimate_poses, PostprocessConfig
dets = estimate_poses(mask, gate_map, camera, T_world_from_body_prior, cfg)
```

### 입력 `mask`
- `np.ndarray`, shape `(H, W)`, `float32`, 값 `[0,1]` — 또는 `uint8` 이진 맵
- 네트워크 작업 해상도여도 됩니다. 코너 픽셀은 내부에서 카메라 원본 해상도(720×480)로 **자동 리스케일**된 뒤 PnP 에 들어갑니다. 이미 원본 해상도면 `mask_is_native_res=True`.

### 출력 `list[HoleDetection]`

| 필드 | 타입 | 의미 |
|---|---|---|
| `contour` | `(N,2) float64` | 구멍 윤곽, **마스크** 픽셀 좌표 |
| `centroid` | `(2,) float64` | 윤곽 무게중심, 마스크 좌표 |
| `area` | `float` | 구멍 면적 (마스크 px²) |
| `corners` | `(4,2) float64` 또는 `None` | **좌상단 시작 시계방향**, 마스크 좌표. `None` = 사각형화 실패 |
| `touches_border` | `bool` | 구멍이 프레임 경계에 닿음 (잘린 게이트) |
| `n_approx` | `int` | `approxPolyDP` 가 낸 꼭지점 수 (실패 원인 추적용) |
| `gate_id` | `int` 또는 `None` | 1–4. `None` = 매칭 실패 |
| `T_world_from_cam` | `(4,4) float64` 또는 `None` | PnP 결과 |
| `reproj_px` | `float` | 재투영 오차, **원본 해상도** px |
| `rejected` | `str` 또는 `None` | 버린 이유. `None` 이어야 신뢰 가능 |

`rejected` 가 가질 수 있는 값: `"unmatched"`, `"no_corners"`, `"corner_order_ambiguous"`, `"pnp_failed"`, `"prior_offset_<X>m"`.

**사용 규칙**: `d.rejected is None and d.T_world_from_cam is not None` 인 것만 쓰세요.

body 자세로 변환:
```python
from gnet.postprocess import body_pose_from_cam
T_wb = body_pose_from_cam(d.T_world_from_cam, camera)
```

---

## 4. PnP — 성호 교체 지점

`solve_gate_pnp()` 는 **검증용 레퍼런스**입니다. 실비행에서는 성호의 PnP 가 대신 들어갑니다. 넘겨줄 것:

```python
d.corners * np.array([camera.width / mask_w, camera.height / mask_h])   # (4,2) 원본 해상도 px
gate_map.by_id(d.gate_id).object_points("inner")                        # (4,3) gate 프레임, 1.2 m 정사각
camera.K, camera.D                                                      # cv2.fisheye 규약
```

### 반드시 알아야 할 두 가지 함정

**(1) `SOLVEPNP_IPPE_SQUARE` 는 objectPoints 순서를 무시합니다.**
OpenCV 가 이 플래그에 대해 정사각형 배치를 하드코딩합니다:
```
p0 = (-a, +a, 0),  p1 = (+a, +a, 0),  p2 = (+a, -a, 0),  p3 = (-a, -a, 0)
```
대응 관계를 바꾸려고 **objectPoints 를 치환하면 조용히 틀린 자세**가 나옵니다 (실측 재투영 오차 ~200 px). 대응은 반드시 **imagePoints 쪽을 치환**해서 표현하세요.

**(2) 평면 정사각형 PnP 는 코너 순서를 재투영 오차로 구분할 수 없습니다.**
코너 4개 = 제약 8개, 정사각형→사각형 호모그래피 = 자유도 8. 즉 8가지 순서 **모두가 재투영 오차 0.000 px** 로 완벽히 맞습니다. 측정 결과 서로 13 m 떨어진 카메라 위치들이 전부 동일하게 "완벽"했습니다.

- 90° 회전 4가지는 "카메라 위쪽이 world +Z 에 가까움"(수평성)으로 구분됩니다.
- **거울상(mirror) 1가지는 구분 불가**입니다. 거울상은 수평성을 보존하기 때문입니다.

따라서 **게이트 하나의 코너만으로는 자세가 원리적으로 결정되지 않습니다.** 외부 정보가 반드시 필요합니다:
- **이전 추정 pose** (권장) — `order_corners_by_prior()` 가 투영된 코너와 8가지 순서 전체를 비교해 총 거리가 최소인 것을 고릅니다. 15 cm / 3° 노이즈가 섞인 prior 로 **107/112 성공, 그 중 자세 오차 10° 초과는 1건**.
- 또는 "드론이 게이트의 어느 쪽에 있는가" 라는 부호 하나.

prior 없이 쓰는 `search_orders=True` 폴백은 방 안쪽 + 수평성으로 점수를 매기며, 측정 결과 **64.3% (72/112)** 만 맞았고 **28건이 180° 가까이 뒤집혔습니다**. 콜드 스타트 전용으로만 쓰고, 실비행에서는 prior 를 쓰세요.

> 코너를 개별 최근접으로 매칭하지 말 것. 현실적인 prior 에서는 투영 코너 2개가 같은 검출 코너로 몰려 순열이 깨지고, 멀쩡한 검출의 약 1/5 가 버려집니다. 8가지 순서를 통째로 점수 매기는 쪽이 맞습니다.

---

## 5. 게이트 ID 매칭 규칙

`assign_gate_ids()` 가 prior pose 로 게이트 중심을 투영해 가장 가까운 구멍에 greedy 로 붙입니다.

1. 마스크 좌표에서 `max_match_px` (기본 80 px) 보다 멀면 매칭하지 않습니다.
2. **G2 와 G3 가 동시에 보이면, 화면에서 위쪽 구멍이 무조건 G2 입니다.** 이 규칙이 거리 기반 매칭을 덮어씁니다.
3. PnP 결과가 prior 위치에서 `max_prior_offset_m` (기본 1.0 m) 이상 벗어나면 버립니다.

---

## 6. 카메라 (gnet/camera.py)

```python
from gnet.camera import FisheyeCamera
cam = FisheyeCamera.from_yaml("config/camera_placeholder.yaml")
cam.K, cam.D                      # cv2.fisheye 규약 (Kannala-Brandt)
cam.scaled(360, 240)              # 리사이즈된 이미지용 내부파라미터
cam.T_body_from_cam               # 장착 변환 (4x4)
cam.T_cam_from_world(T_world_from_body)
cam.project_world(pts_world, T_cam_from_world) -> (uv, valid)
cam.undistort_points(uv)          # 픽셀 -> 정규화 핀홀 좌표
```

**장착각은 내부파라미터와 분리되어 있습니다** (`mount:` 블록). 체커보드 캘리브레이션 결과가 나오면 `intrinsics:` 블록만 교체하고 `calibrated: true` 로 바꾸면 됩니다. `mount:` 는 건드리지 마세요.

---

## 7. ONNX 출력 (Jetson/TensorRT 인계)

```bash
python scripts/export_onnx.py --ckpt runs/<name>/best.pt --full-res-only
```

| 항목 | 값 |
|---|---|
| 입력 이름 | `image`, shape `1×3×240×360` **고정** |
| 출력 이름 | `mask_16, mask_8, mask_4, mask_2, mask_1` (또는 `--full-res-only` 시 `mask` 하나) |
| opset | 17 |
| 후처리 | 그래프가 **sigmoid 로 끝납니다**. 밖에서 또 적용하지 마세요 |

동적 shape 을 쓰지 않는 이유: TensorRT 가 정적 shape 을 선호하고, `models/gatenet.py:_match_hw` 의 패딩량이 트레이스에 상수로 구워지기 때문입니다 (360 이 16 의 배수가 아니라 필요한 보정). **다른 해상도가 필요하면 그 해상도로 다시 export 하세요.**

측정된 torch ↔ onnxruntime 최대 출력 차이: **2.8 × 10⁻⁶**.
