# StochGAN

시뮬레이터가 그린 깨끗한 게이트 마스크를 실제 GateNet 출력처럼 바꿔 주는 CycleGAN 계열 생성기입니다 (SkyDreamer Appendix B). 64×64 이진 마스크를 입력받고, 노이즈 채널을 추가로 받아 같은 입력에도 매번 다른 출력을 냅니다.

![StochGAN ep50 결과](../docs/figures/stochgan_ep50_grid.png)

위: 시뮬 마스크 · 가운데: Generator(ep50) 출력 · 아래: 실제 GateNet 출력

## 설치

```bash
cd stochgan
pip install -r requirements.txt
```

## 학습된 가중치

[Releases v1.0](https://github.com/jkp030424/world-model-e2e-drone-racing/releases/tag/v1.0)에 두 가지 형식으로 올려 두었습니다.

| 파일 | 내용 |
|---|---|
| `stochgan_v4_G_pytorch.zip` | Generator 체크포인트 `G_ep50.pt` · `G_ep100.pt` · `G_ep150.pt` (PyTorch) |
| `stochgan_v4_flax_handoff.zip` | JAX/Flax 레이아웃으로 변환한 가중치 + numpy 참조 forward + 테스트 벡터 (월드 모델 학습 파이프라인 연동용) |

**ep50을 추천합니다.** 가짜 점이 가장 적고(1.28/프레임) 게이트를 통째로 지우는 비율이 0.1%입니다.

## 데이터

데이터는 레포에 넣지 않았습니다. 두 도메인으로 구성됩니다.

- **시뮬 도메인:** 서보성의 렌더러로 만든 64×64 마스크 5,000장 (렌더러 코드는 이 레포에 없음)
- **실제 도메인:** 손으로 들고 찍은 영상 → GateNet 실비행 경로(320×240 → 왜곡 보정 → GateNet → 64×64)로 만든 마스크 4,478장

실제 도메인을 만드는 `scripts_v3/build_real_v3.py`는 GateNet 실비행 경로 코드를 그대로 가져다 씁니다. 그 코드는 [`../gatenet/ros/gatenet_ros/gatenet_ros/gatenet_rt/`](../gatenet/ros/gatenet_ros/gatenet_ros/gatenet_rt/)와 같습니다.

## 실행 (v4, 최종)

```bash
# 1. 실제 도메인 마스크 만들기
python scripts_v3/build_real_v3.py --videos ../gatenet/data/raw --out out/v3/real

# 2. GateNet 기준선 (GateNet이 정답 마스크를 얼마나 망가뜨리는지)
python scripts_v3/baseline_v3.py --out out/v3/baseline

# 3. 시뮬·실제 분포 맞추기 → v4/data_matched/ (시뮬 2,798장 선택)
python v4/scripts/select_v4.py

# 4. 구조 확인 (논문 Appendix B 표와 층별 대조)
python v4/scripts/arch_check.py

# 5. 학습 (150 epoch, 75 epoch부터 lr 선형 감소)
python v4/scripts/train_v4.py --sim v4/data_matched/sim_masks.npz \
    --real v4/data_matched/real_masks.npz --out v4/runs/matched

# 6. 평가
python v4/scripts/eval_v4.py --ckpt v4/runs/matched/G_ep50.pt --draws 8 --out v4/eval_matched/ep50

# 7. Flax 레이아웃으로 내보내기 + PyTorch 대비 일치 확인
python v4/scripts/export_v4.py --ckpt v4/runs/matched/G_ep50.pt --out handoff_v4/ep50
```

기본 장치는 `--device mps`(맥 M1)입니다. 다른 환경에서는 `--device cuda` 또는 `--device cpu`로 바꿔 주세요.

## 버전별 진행

| 버전 | 바꾼 것 | 결과 | 기록 |
|---|---|---|---|
| v0 | 첫 구현 | 게이트가 완전히 사라지는 비율 47.4% | [TRAIN_V0](docs/TRAIN_V0.md) |
| v1 | 데이터 구축 방식 개선 | 47.4% → 13.8%, 다음 통과 게이트 삭제 0% | [TRAIN_V1](docs/TRAIN_V1.md) |
| v2 · v3 | 카메라 틸트 30°, 새 캘리브레이션, 분포 맞춤 | GateNet 오차가 거의 없어 GAN이 가짜 점을 과하게 생성 → 미채택 | [TRAIN_V3](docs/TRAIN_V3.md) |
| v4 | 논문 Appendix B 설정 그대로 | ep50 추천 (IoU 0.691, 가짜 점 1.28/프레임) | [TRAIN_V4](docs/TRAIN_V4.md), [결과 요약](docs/v4_results.md) |

작은 덩어리가 사라지는 문제의 분석: [`docs/ANALYSIS_SMALL_BLOBS.md`](docs/ANALYSIS_SMALL_BLOBS.md)
