# World Model-based End-to-End Autonomous Drone Racing

**월드 모델 기반 종단 간 자율 드론 레이싱**: 인하대학교 인공지능공학과 종합설계 프로젝트(2026 2학기)

<p align="center"><img src="docs/figures/team/sim_3laps.gif" width="640" alt="최종 정책의 시뮬레이션 3랩 비행"></p>
<p align="center"><sub>최종 월드 모델 정책의 시뮬레이션 3랩 비행 (그림: 서보성)</sub></p>

카메라로 게이트를 인식하고, 월드 모델(DreamerV3) 정책이 비행 명령을 내리는 자율 드론 레이싱 시스템입니다. 자작 기체의 Jetson Orin Nano에서 모든 연산을 온보드로 수행하는 것을 목표로 했습니다. 이 레포에는 프로젝트 전체 개요와 함께, 제가 맡은 **게이트 인식(GateNet)**, **sim-to-real 마스크 변환(StochGAN)**, **카메라·온보드 설정**의 코드와 기록을 정리했습니다.

> 팀: 서보성 · 김성호 · 전강표 | 지도교수: 김재홍 (NAIS Lab)
> 논문: *월드 모델 기반 종단 간 자율 드론 레이싱 (World Model-based End-to-End Autonomous Drone Racing)*, KROS 2027 투고

---

## 프로젝트 개요

### 문제

- 기존 챔피언급 드론 레이싱 시스템은 상태 추정, 경로 계획, 제어를 각각 별도 모듈로 설계합니다. 그래서 앞단의 추정 오차가 뒤로 그대로 전파됩니다.
- 월드 모델 기반 종단 간 방식(SkyDreamer 등)은 실기체 검증이 오프보드 추론에 한정되거나, 모터를 직접 제어하기 때문에 정밀한 추진계 모델이 필요합니다.

### 접근

정책은 **CTBA**(collective thrust, roll/pitch 각도, yaw 각속도)를 출력하고, 상용 Betaflight FC의 Angle 모드가 자세 추정·안정화·모터 분배를 맡는 **계층형 구조**입니다.

![학습과 배포 구조](docs/figures/team/framework.jpg)
<sub>왼쪽: CTBA 시뮬레이터에서의 학습 · 오른쪽: 온보드 실시간 배포 (그림: 서보성)</sub>

온보드 경로는 카메라(IMX219, 1640×1232 @ 30 fps) → 320×240 축소·왜곡 보정 → GateNet → 64×64 게이트 마스크 → 월드 모델 정책(100 Hz) → CTBA → Betaflight FC(4 kHz) → 모터입니다.

학습은 FC 응답을 식별한 CTBA 시뮬레이터에서 진행했습니다. 시뮬레이터가 그리는 깨끗한 마스크와 실제 GateNet 마스크 사이의 차이는 StochGAN으로 메웠습니다.

### 팀 결과 (시뮬레이션, 600회 비행)

| 지표 | 값 |
|---|---|
| 3랩 성공률 (바닥 이륙) | **79.7%** |
| 1랩 성공률 | **91.7%** |
| 3랩 중앙값 시간 / 최고 속도 | 14.1 s / 6.0 m/s |

자작 기체(0.95 kg)와 8 × 11 m 실내 split-S 트랙, 온보드 파이프라인(카메라 → GateNet → 정책 → FC)까지 구축했고, 실기체 closed-loop 비행은 진행 중입니다.

![기체와 트랙](docs/figures/team/setup.jpg)
<sub>(a) 자작 기체 (b) 실내 트랙, G2·G3 위아래 더블 게이트로 split-S 구성 (c) 시뮬레이터 속 게이트 배치 (그림: 서보성)</sub>

### 두 트랙으로 진행

| | Track A | Track B |
|---|---|---|
| 접근 | 월드 모델 종단 간 (마스크 → 정책) | 모듈형 (마스크 → 게이트 좌표 → RL 정책) |
| 역할 | 성능 잠재력, 논문의 주축 | 실기체 검증용 안전망, 파이프라인 선구축 |
| 담당 | 서보성 (학습 실행), 보상·로그 분석은 전강표와 공동 | 전강표 |

두 트랙은 GateNet, 게이트 규격, 기체를 공유합니다. 기체 제작과 ROS 2 비행 파이프라인(위치 추정, PX4 연동)은 김성호가 맡았고, Track B 정책도 이 파이프라인에 연결해 시뮬레이션에서 검증했습니다.

### 팀 레포와 역할

| 레포 | 내용 | 담당 |
|---|---|---|
| [B-logg/E2E-Autonomous-DroneRacing](https://github.com/B-logg/E2E-Autonomous-DroneRacing) | 월드 모델 학습, CTBA 시뮬레이터, FC 식별 | 서보성 |
| [sungho2574/autonomous-drone-racing](https://github.com/sungho2574/autonomous-drone-racing) | ROS 2 비행 파이프라인 (PX4 · OpenVINS · PnP), 기체 | 김성호 |
| **이 레포** | GateNet, StochGAN, 카메라·온보드 설정 | 전강표 |
| [jkp030424/modular-drone-racing](https://github.com/jkp030424/modular-drone-racing) | Track B: 모듈형 접근 (게이트 좌표 기반 RL 정책) | 전강표 |

### 내 기여 (전강표)

| 시기 | 한 일 | 결과물 |
|---|---|---|
| 9~10월 | **Track B 상태 기반 RL** — gym-pybullet 환경, CTBR 액션 레이어, MonoRace 보상 설계, 커리큘럼 5단계, 실패 진단 5회 | [modular-drone-racing](https://github.com/jkp030424/modular-drone-racing) |
| 10~11월 | **실제 기체 스펙(250급) RotorPy 정책** — A2RL 트랙 split-S 해결, 실내 경기장 정책 완주율 98.4% | 성호 레포 `adr_control/policies/`의 ONNX 정책 5종 |
| 11월 | **게이트 인식** — 게이트 제작 요구사항, 촬영, 라벨링 파이프라인, GateNet 학습·320×240 재학습, Jetson ROS 2 노드 | 이 레포 [`gatenet/`](gatenet/) |
| 11월 | **카메라·온보드** — 화각 오류 발견·정정, 카메라 틸트 분석, Jetson Orin Nano 세팅 | 팀 공통 설정 |
| 11월 말 | **sim-to-real** — StochGAN v0~v4 | 이 레포 [`stochgan/`](stochgan/) |
| 공동 | **월드 모델 학습** — 보상함수 수정, 실패 로그 분석, 개선 방향 논의 (서보성과) · GateNet 지연 측정 · KROS 2027 논문 related work·2.3절 · GPU 확보 | 보성 레포, 논문 |

월드 모델 학습은 클라우드 GPU 대여 비용 때문에 한 사람이 학습을 돌리는 구조로 정해 서보성이 실행을 맡았고, GPU 비용은 팀원 3명이 똑같이 나눠 부담했습니다. 학습 방향과 보상 설계, 실패 로그 분석은 함께 진행했습니다.

---

## 1. GateNet: 게이트 인식

![GateNet 입력 · 마스크 · 오버레이](gatenet/figures/fig_triptych.png)

카메라 영상에서 게이트 프레임을 분할하는 U-Net입니다. 이 마스크가 월드 모델의 관측 입력이 됩니다.

### 데이터셋 구축
- 송도 경기장을 사용할 수 없어서, 같은 규격(외곽 1.5 m / 내경 1.2 m)의 빨간 게이트를 제작해 다른 장소에서 실기체 카메라(IMX219)로 촬영했습니다. 장면은 통과 주행, 근접·사선, 위아래 더블 게이트, 모션 블러, 게이트 없는 배경으로 구성했습니다.
- **HSV 자동 라벨링 → 오탐 필터링 → Roboflow 수동 검수**를 반복했습니다(v1~v6). 오탐 필터링에서는 빨간 간판, 소화기 등을 걸렀습니다. 최종 데이터는 **545장**입니다(train 448 / valid 97).
- 필터가 화면 가장자리에 걸친 게이트 조각을 간판으로 오인해 지운 사례가 있었습니다. 리뷰 스크립트로 후보 60개를 다시 검수해 실제 게이트 15개를 복원했습니다.

### 모델과 학습
- SkyDreamer Appendix A의 U-Net 구조를 따랐습니다. 구현 중에 down4 채널 수가 논문과 다른 것을 찾아 수정했습니다.
- 온보드 경로에 맞춰 **왜곡 보정한 320×240 입력**으로 재학습했고, ep 47 체크포인트를 채택했습니다.

| 항목 | 값 |
|---|---|
| Valid IoU (게이트 있는 프레임, 320×240) | **0.929** |
| 64×64 출력 IoU | 0.931 |
| 더블 게이트 / 근접 / 블러 IoU | 0.921 / 0.955 / 0.935 |
| Jetson Orin Nano 추론 | **3.2 ms** (서보성과 공동 측정) |

![GateNet 장면별 결과](docs/figures/gatenet_predictions.jpg)

valid 셋의 장면별 예시입니다 (원본 · GateNet 출력 · 겹친 결과). 오른쪽 IoU는 1차 학습 모델(384×288 입력)로 잰 해당 프레임 하나의 값입니다.

### 온보드 (ROS 2)
`gatenet/ros/`는 Jetson(JetPack 6.2, ROS 2 Humble)에서 카메라 → GateNet → 64×64 마스크를 `/gatenet/mask` 토픽으로 내보내는 노드입니다. TensorRT FP16을 쓰고, 엔진이 없으면 ONNX Runtime으로 넘어갑니다.

실행 방법: [`gatenet/README.md`](gatenet/README.md) · 자세한 기록: [`gatenet/docs/RETRAIN_320.md`](gatenet/docs/RETRAIN_320.md), [`gatenet/docs/LABELING.md`](gatenet/docs/LABELING.md)

---

## 2. StochGAN: sim-to-real 마스크 변환

시뮬레이터가 그린 깨끗한 게이트 마스크를 실제 GateNet 출력처럼 바꿔 주는 CycleGAN 계열 생성기입니다(SkyDreamer Appendix B). 실제 GateNet 마스크에는 끊긴 테두리, 얇아진 프레임, 잡음 덩어리가 섞여 있는데, 이를 학습 데이터에 반영하려는 목적입니다.

![StochGAN ep50 결과](docs/figures/stochgan_ep50_grid.png)

위: 시뮬 마스크 · 가운데: Generator(ep50) 출력 · 아래: 실제 GateNet 출력

| 버전 | 내용 | 결과 |
|---|---|---|
| v0 → v1 | 실제·시뮬 데이터 구축 방식 개선 | 게이트가 완전히 사라지는 비율 47.4% → 13.8%, 다음 통과 게이트 삭제 0% |
| v2 · v3 | 카메라 틸트 30°, 새 캘리브레이션 반영 | GateNet 오차가 매우 작아(64×64 IoU 0.944) GAN이 배울 오차가 거의 없음. 가짜 점을 과하게 생성해 미채택 |
| v4 | 논문 Appendix B 설정 그대로 | 체크포인트 3개 전달, **ep50 추천** |

**v4 평가**

| 지표 | GateNet 기준선 | GAN 없음 | ep50 | ep100 | ep150 |
|---|---|---|---|---|---|
| IoU | 0.931 | 1.000 | 0.691 | 0.565 | 0.529 |
| 가짜 점 / 프레임 | 0.043 | 0 | 1.28 | 1.95 | 1.60 |
| 게이트 덩어리 생존 | 1.000 | 1.000 | 0.883 | 0.800 | 0.737 |
| 게이트 통째 삭제 | 0.0% | 0.0% | 0.1% | 4.0% | 6.5% |

- 서보성의 JAX 학습 파이프라인에 넣을 수 있도록 Flax용 가중치로 변환했습니다. PyTorch 대비 최대 오차는 2.4e-4 이하이고, 이진화 후 뒤집힌 픽셀은 0개입니다.
- **한계:** 게이트 대비가 높으면 GateNet 오차가 작아서 GAN 효과도 작습니다. SkyDreamer 논문의 관찰과 같은 결과입니다.
- 시뮬 마스크 생성에는 서보성의 렌더러를 사용했고, 이 레포에는 포함하지 않았습니다.

실행 방법: [`stochgan/README.md`](stochgan/README.md) · 자세한 기록: [`stochgan/docs/`](stochgan/docs/)

---

## 3. 카메라 · 온보드 설정

- **화각 정정:** 팀에서 쓰던 FOV 114.6° × 92.15°는 실제 렌즈 값이 아니라 Gazebo 설정값(2 rad)이었습니다. 이를 찾아내 실제 IMX219 표준 렌즈 값(캘리브레이션 기준 64.3° × 50.3°)으로 통일했습니다.
- **카메라 틸트:** 렌더러로 각도별 다음 게이트 가시성을 분석해 30°로 정하는 데 반영했습니다.
- **센서 모드:** 1640×1232 @ 30 fps를 사용합니다. 1280×720 모드는 센서 중앙을 잘라 화각이 50.5° × 29.7°로 줄어서 제외했습니다.
- **Jetson Orin Nano:** JetPack 6.2 / ROS 2 Humble 환경 세팅, GateNet 노드 작성

---

## 빠른 시작

```bash
git clone https://github.com/jkp030424/world-model-e2e-drone-racing.git
cd world-model-e2e-drone-racing

# GateNet
pip install -r gatenet/requirements.txt
python gatenet/scripts/train_320.py --help

# StochGAN
pip install -r stochgan/requirements.txt
python stochgan/v4/scripts/train_v4.py --help
```

전체 실행 순서는 [`gatenet/README.md`](gatenet/README.md), [`stochgan/README.md`](stochgan/README.md)에 있습니다.

## 학습된 가중치

[Releases v1.0](https://github.com/jkp030424/world-model-e2e-drone-racing/releases/tag/v1.0)

| 파일 | 내용 |
|---|---|
| `gatenet_u320_ep47.zip` | GateNet PyTorch 체크포인트 (채택 모델, ep 47) + 학습 설정 |
| `stochgan_v4_G_pytorch.zip` | StochGAN Generator `G_ep50/100/150.pt` |
| `stochgan_v4_flax_handoff.zip` | StochGAN JAX/Flax 변환 가중치 + numpy 참조 forward + 테스트 벡터 |

GateNet ONNX(Jetson 배포용)는 레포 안 [`gatenet/ros/gatenet_ros/configs/`](gatenet/ros/gatenet_ros/configs/)에 있습니다.

## 레포 구조

```
.
├── docs/figures/    README 그림
├── gatenet/
│   ├── README.md    설치 · 데이터 구조 · 실행 순서
│   ├── gnet/        라이브러리 (데이터셋, 손실, 후처리, 카메라 모델)
│   ├── models/      U-Net
│   ├── scripts/     학습 · 평가 · ONNX 내보내기 · 라벨 검수
│   ├── tools/       라벨링 도구
│   ├── ros/         Jetson용 ROS 2 노드 (ONNX 포함)
│   ├── config*/     게이트 맵, 카메라 캘리브레이션
│   └── docs/        라벨링·재학습 기록
└── stochgan/
    ├── README.md    설치 · 데이터 구조 · 실행 순서
    ├── stochgan/    모델, 재투영, 샘플링
    ├── scripts*/    v0 ~ v3 학습 · 평가
    ├── v4/          최종 버전 (논문 설정)
    └── docs/        버전별 학습 기록
```

데이터셋과 학습 로그는 용량 문제로 포함하지 않았고, 체크포인트는 Releases에 있습니다.

## 참고

- SkyDreamer, arXiv:2510.14783 (TU Delft MAVLab)
- MonoRace (A2RL 우승 시스템), Science Robotics
- DreamerV3, Dream to Fly (arXiv:2501.14377)
