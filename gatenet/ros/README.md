# gatenet_ros — GateNet 실시간 노드 (Jetson Orin Nano · JetPack 6.2 · ROS 2 Humble)

카메라 → GateNet → **64×64 게이트 마스크**를 ROS 토픽으로 냅니다. 보성 정책 노드가 `/gatenet/mask` 를 구독합니다.
처리 경로는 `handoff_boseong_v2` 의 실비행 코드를 **그대로** 씁니다(`gatenet_rt/pipeline.py`, `camera320.py` 를 바꾸지 않고 복사).

> **주의 — ROS 에서 실제로 돌려보지 못했습니다.** 맥에는 ROS 가 없어서 아래까지만 확인했습니다.
> - 처리 코어(ROS 없는 부분): 샘플 10장의 64×64 마스크가 `handoff_boseong_v2` 결과와 **픽셀 단위로 일치**
> - 노드 코드(`node.py`): 가짜 rclpy 로 topic 모드를 돌려 마스크·stamp·최신 프레임만 처리·녹화 확인
> - 전체 파이썬 파일 문법 검사(`python -m py_compile`)
>
> colcon 빌드, 실제 rclpy, QoS, gst 카메라 캡처, TensorRT 는 젯슨에서 처음 돌리는 것입니다.

## 1. 설치

### 의존성 — JetPack 에 들어 있는 것을 쓰세요

| 무엇 | 어떻게 | 확인 |
|---|---|---|
| ROS 2 Humble | apt (`ros-humble-ros-base`) | `ros2 --help` |
| numpy, yaml | `sudo apt install python3-numpy python3-yaml` | |
| OpenCV | JetPack 것 (`pip install opencv-python` 하지 말 것) | `python3 -c "import cv2; print(cv2.__version__)"` |
| GStreamer 파이썬 (gst 모드) | `sudo apt install python3-gi gir1.2-gstreamer-1.0` | `python3 -c "import gi; gi.require_version('Gst','1.0')"` |
| TensorRT 파이썬 | JetPack 포함 (`python3-libnvinfer`) | `python3 -c "import tensorrt; print(tensorrt.__version__)"` |
| pycuda (TensorRT 백엔드) | `export PATH=/usr/local/cuda/bin:$PATH; pip3 install pycuda` | `python3 -c "import pycuda.autoinit"` |
| onnxruntime (예비) | TensorRT 가 안 될 때만. GPU 는 Jetson AI Lab 의 JetPack 6 용 `onnxruntime-gpu` 휠, 아니면 `pip3 install onnxruntime`(CPU, 느림) | |

TensorRT 엔진이 있으면 TensorRT, 없거나 못 열면 **자동으로 ONNX Runtime** 으로 넘어갑니다(로그에 `backend:` 로 표시).

### TensorRT FP16 엔진 만들기 (젯슨에서, 한 번)

엔진은 그 젯슨·그 TensorRT 버전에서만 돌아가므로 맥이나 다른 보드에서 만든 것을 쓰면 안 됩니다.

```bash
cd ~/gatenet_ws/src/handoff_ros/gatenet_ros/configs
/usr/src/tensorrt/bin/trtexec --onnx=gatenet_240x320.onnx --saveEngine=gatenet_240x320_fp16.plan --fp16
```

ONNX 입력은 `input` 1×3×240×320 고정이라 `--shapes` 는 필요 없습니다. 출력은 `logits` 1×1×240×320 입니다.
trtexec 끝의 `GPU Compute Time` 이 GateNet 단계 시간입니다.

### 빌드

```bash
mkdir -p ~/gatenet_ws/src && cd ~/gatenet_ws/src
unzip ~/handoff_ros.zip          # src/handoff_ros/gatenet_ros 가 패키지 (colcon 이 하위 폴더까지 찾음)
# (위 trtexec 로 configs/ 에 엔진을 먼저 만든 뒤)
cd ~/gatenet_ws && source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select gatenet_ros
source install/setup.bash
```

`--symlink-install` 이면 `configs/` 의 파일(엔진, yaml)을 고친 뒤 다시 빌드하지 않아도 됩니다.

## 2. 실행

```bash
ros2 launch gatenet_ros gatenet.launch.py
```

설정은 `configs/gatenet_params.yaml` 하나입니다(입력 방식, 노출, 모델·캘리·gatenet_K 경로, 녹화).
다른 파일을 쓰려면 `ros2 launch gatenet_ros gatenet.launch.py params_file:=/path/to/my.yaml`.

| 파라미터 | 기본 | 뜻 |
|---|---|---|
| `input_mode` | `gst` | `gst`: 노드가 카메라를 직접 염(지연 최소). `topic`: `image_topic` 구독 |
| `image_topic` | `/camera/image_raw` | topic 모드. **1640×1232**(INTER_AREA 로 320×240) 또는 **320×240**(그대로)만 받음. bgr8/rgb8/bgra8/rgba8/mono8 |
| `exposure_ms` | `4.0` | gst 모드 수동 노출. 노출과 함께 **게인·ISP 디지털 게인도 고정**. 0 이하면 자동 노출 |
| `gain` | `1.0` | gst 모드 고정 아날로그 게인. 4 ms 로 어두우면 2–8 정도로 올리세요 |
| `nvvidconv_interp` | `1` | nvvidconv 축소 보간. **0(nearest) 금지** — 얇은 게이트 테두리가 사라짐 |
| `engine_file` / `onnx_file` | configs 안 | TensorRT 엔진 / ONNX |
| `remap_file`, `gatenet_K_file`, `calib_file` | configs 안 | 시작할 때 remap 이 gatenet_K + 캘리와 같은지 검사, 다르면 멈춤 |
| `publish_mask_full` | `false` | `/gatenet/mask_full` 발행 |
| `record`, `record_dir` | `false`, `~/gatenet_records` | 녹화 (아래) |

gst 모드 파이프라인(`handoff_boseong_v2` 와 같음):
`nvarguscamerasrc 1640×1232@30 NV12 → nvvidconv 320×240 BGRx → videoconvert BGR → appsink(drop, max-buffers 1)`.

### 토픽 확인

```bash
ros2 topic hz /gatenet/mask
ros2 topic echo /gatenet/latency_ms --qos-reliability best_effort
ros2 run rqt_image_view rqt_image_view /gatenet/mask_full      # publish_mask_full: true 일 때. 64×64 는 너무 작음
```

토픽이 best effort 라서 도구가 reliable 로 구독하면 아무것도 안 보일 수 있습니다. 그때는 QoS 를 best effort 로 바꿔 보세요.
노드는 5초마다 `Hz, latency, infer, dropped` 를 로그로 찍습니다.

**카메라 색감이 분홍·붉게 뜨면 IMX219 ISP 오버라이드 파일(`/var/nvidia/nvcam/settings/camera_overrides.isp`)부터 확인하세요.** 게이트가 빨강이라 색이 틀어지면 마스크가 바로 망가집니다.

## 3. 인터페이스 — 보성 정책 노드는 `/gatenet/mask` 를 구독합니다

| 토픽 | 타입 | 크기 | 값 | 주파수 | `header.stamp` | QoS |
|---|---|---|---|---|---|---|
| **`/gatenet/mask`** | `sensor_msgs/Image` mono8 | **64×64** | 0 배경 / 255 게이트 | 카메라 주기(최대 30 Hz). 처리가 밀리면 오래된 프레임은 버림 | **카메라 센서 시각** (처리 완료 시각 아님) | best effort, depth 1 |
| `/gatenet/mask_full` | `sensor_msgs/Image` mono8 | 320×240 (W×H) | 0 / 255 | 위와 같음 | 위와 같음 | best effort, depth 1 |
| `/gatenet/latency_ms` | `std_msgs/Float32` | — | ms | 위와 같음 | — | best effort, depth 1 |

- **64×64 마스크**: 240×320 마스크를 INTER_AREA 로 64×64 로 줄여 0.5 에서 자른 것. 4:3 을 위아래 공백 없이 **정사각으로 늘린** 영상입니다.
  카메라 K: fx 52.015, fy 69.254, cx = cy = 32 (시뮬 +0.5 규약, OpenCV 로는 31.5). 시뮬 렌더와 같은 카메라입니다.
- **mask_full (디버그·Track B PnP 용)**: **왜곡 보정이 끝난** 영상 좌표입니다. PnP 에는 왜곡 계수 0 과
  gatenet_K (fx 260.076, fy 259.704, cx 159.5, cy 119.5, OpenCV 규약) 를 쓰세요.
- **stamp**: gst 모드는 GStreamer 버퍼 PTS 를 ROS 시각(system clock)으로 바꾼 값입니다(`base_time + PTS` 를 CLOCK_MONOTONIC → REALTIME 으로 변환).
  topic 모드는 입력 메시지 stamp 를 그대로 복사합니다.
  PTS 를 못 얻으면(PyGObject 없음 등) 도착 시각으로 찍고 경고를 한 번 남깁니다.
- **`latency_ms`** = 발행 직전 ROS 시각 − stamp. gst 모드에서 이 값이 센서 노출 시점부터인지는 nvarguscamerasrc 가 PTS 를 어떻게 찍는지에 달려 있어 **확인되지 않았습니다.** 지금까지 계획대로 LED 로 따로 재서 이 값과 비교해 주세요.
- `frame_id` 는 파라미터(기본 `gatenet_camera`).

## 4. 녹화 (`record: true`)

`record_dir/YYYYmmdd_HHMMSS/` 에 저장합니다(`handoff_boseong_v2` 의 Recorder 그대로).

| 파일 | 내용 |
|---|---|
| `frames/0000000.jpg` | GateNet 에 들어가기 전 **320×240 원본**(왜곡 보정 전, JPEG 품질 95) |
| `masks64/0000000.png` | 64×64 마스크 {0,255} |
| `index.csv` | idx, t_mono_s, t_wall_s, **sensor_ts_s(= 메시지 stamp)**, 파일 이름, 크기 |

쓰기는 별도 스레드이고 큐가 차면 녹화만 빠집니다(비행 루프는 안 멈춤, 종료 로그에 빠진 수).
이 녹화가 StochGAN 재검토 때 실제 도메인으로 쓰입니다.

## 5. 구조

```
gatenet_ros/                    ament_python 패키지 (src/ 에 넣는 것)
├── gatenet_ros/
│   ├── node.py                 ROS 부분: 파라미터, 입력 스레드, 워커 스레드, 발행
│   ├── core.py                 ROS 없는 처리 코어 (아래 테스트 대상)
│   └── gatenet_rt/             handoff_boseong_v2 코드 그대로 (pipeline.py, camera320.py)
├── launch/gatenet.launch.py
└── configs/                    gatenet_params.yaml, calib_1640x1232_v2.yaml, gatenet_K.yaml,
                                remap_320x240.npz, gatenet_240x320.onnx (+ export 오차 json)
tests/                          ROS 없이 돌리는 검증 (젯슨에서도 그대로 돌릴 수 있음)
samples/                        handoff_boseong_v2 샘플 10장 + 그 묶음이 낸 64×64 (expected_64)
```

- 입력 스레드(gst 캡처 또는 구독 콜백)는 프레임을 **한 칸짜리 슬롯**에 덮어쓰기만 합니다. 워커는 늘 가장 최신 프레임을 처리하고,
  그 사이에 온 프레임은 버립니다(`dropped` 로 셈). 구독 QoS 도 best effort·depth 1.
- TensorRT/pycuda 컨텍스트는 스레드에 묶이므로 백엔드는 워커 스레드 안에서 만듭니다.
- 처리 단계: `scale_cpu`(1640×1232 일 때만 INTER_AREA) → `Undistort`(remap) → `preprocess` → GateNet → `postprocess`(sigmoid 0.5) → `to64`. 모두 `pipeline.py` 의 함수입니다.
- 새로 짠 것은 ROS 연결, 슬롯, GStreamer 버퍼 PTS 를 얻는 캡처(파이프라인 문자열은 v2 `gst_pipeline()` 의 것, appsink 이름만 붙임), `gain` 파라미터(v2 문자열의 `gainrange="1 1"` 값만 바꿈), sensor_msgs ↔ numpy 변환(cv_bridge 안 씀)입니다.

## 6. 검증

```bash
cd ~/gatenet_ws/src/handoff_ros
python3 tests/test_core_vs_v2.py                                   # 젯슨에서는 --engine configs/... 로 TensorRT 도
python3 tests/test_core_vs_v2.py --v2 ../handoff_boseong_v2        # v2 코드를 직접 돌려 비교
python3 tests/test_node_mock.py                                    # 가짜 rclpy 로 node.py 실행
```

맥(onnxruntime 1.31.1 CPU, OpenCV 5.0.0) 결과:

| 검사 | 결과 |
|---|---|
| remap npz vs gatenet_K.yaml + 캘리로 다시 만든 맵 | 차이 0.0 px |
| 샘플 10장 64×64 vs `samples/expected_64` (v2 묶음 결과) | **10/10 픽셀 일치** |
| 같은 10장 vs v2 `pipeline.frame_to_64` 를 직접 실행 | 10/10 픽셀 일치 |
| topic 입력 rgb8(행 패딩 포함)·bgra8·320×240 bgr8 | 10/10 같은 마스크 |
| 출력 값 | {0, 255} 만, mask_full 240×320 |
| node.py (가짜 rclpy, topic 모드) | 마스크 10/10 일치, 입력 stamp 그대로, 바쁠 때 5장 연속 → 최신 1장만 처리(4장 버림), 녹화 11행 |
| `python -m py_compile` 전체 | 통과 |

젯슨에서 할 일: `test_core_vs_v2.py --engine gatenet_ros/configs/gatenet_240x320_fp16.plan` 으로 FP16 엔진도 64×64 가 같은지(FP16 이라 경계에서 몇 픽셀 다를 수 있음),
그 다음 gst 모드로 실제 Hz·latency·마스크 확인.
