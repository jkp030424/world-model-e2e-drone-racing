# StochGAN v4 — SkyDreamer 부록 B 그대로

**학습 완료 (150 / 150 epoch).**

**결론:** **G 불채택 → GAN 없음 권장** (v3 규칙: 세 지표 모두 G 가 기준선에 더 가까워야 채택); 빈 프레임 지표까지 넣은 4지표 판정: 불채택.

- 전달물: `handoff_v4/` + **`handoff_v4.zip` 22,810,073 B (22.8 MB)** (결과와 상관없이 만듦).
- 기존 결과(v0–v3, `runs_v3/`, `out/v3/`)는 건드리지 않았고 새 결과는 모두 `v4/`, `handoff_v4/`, 이 문서입니다.

## 1. 구조 대조 (부록 B 원문 `~/Downloads/skydremer.pdf` 17쪽 vs 코드)

코드: `v4/models_v4.py` (CycleGAN 공식 `ResnetGenerator` / `NLayerDiscriminator` 와 같은 꼴). 확인 스크립트 `v4/scripts/arch_check.py` → `v4/arch.json`.

| 항목 | 부록 B | v3 코드 (`stochgan/models_v3.py`) | **v4 코드** | 고침 |
|---|---|---|---|---|
| 생성기 층 | c7s1-32, d64, d128, 6×R128, u64, u32, c7s1-1-tanh | 같음 | 같음 | |
| 입력 | 마스크 + U[−1,1] 잡음 1채널 | 같음 | input_nc 2, output_nc 1, ngf 32, n_blocks 6 | |
| c7s1 패딩 | reflection | reflect 3 | reflect 3 | |
| Rk | 3×3 conv-IN-ReLU 2개 + skip, reflection | conv-IN-ReLU-conv-IN + skip | 같음 (CycleGAN 공식: 두 번째 conv 뒤 ReLU 없음, dropout 없음) | |
| dk | 3×3 conv-IN-ReLU stride 2 (패딩 명시 없음) | zero 1 | zero 1 (CycleGAN 공식) | |
| **uk** | **3×3 transposed conv**-IN-ReLU stride 2 | nearest ×2 + 3×3 conv | **`ConvTranspose2d(3, s2, p1, output_padding 1)`** | **고침** |
| **InstanceNorm** | InstanceNorm (affine 언급 없음) | affine=True | **affine=False** (CycleGAN 공식 `norm='instance'`) | **고침** |
| 출력층 | c7s1-1-tanh | conv-tanh | ReflectionPad 3 + conv7 + tanh (IN·ReLU 없음) | |
| dropout | 없음 | 없음 | 없음 (`arch.json: G_dropout false`) | |
| 판별기 | C32(IN 없음), C64, C128, C256, 4×4 s2, LeakyReLU 0.2, zero-pad + conv4-1 | 같음 | 같음 — **마지막 Ck 도 stride 2** (CycleGAN 기본 C512 s1 아님), ndf 32 | |
| 초기화 | 언급 없음 | N(0, 0.02) | N(0, 0.02), bias 0 (CycleGAN `init_type=normal`) | |

**64×64 입력에서: 생성기 출력 64×64, 판별기 출력 패치 3×3** (32 → 16 → 8 → 4 → zero-pad 6 → conv4 3).
**파라미터 수: G 1,960,353, D 693,217** (G, F 각각 / D_A, D_B 각각).

해석한 곳 (멈출 만큼 애매하지는 않다고 판단, 기록만):
- 부록 B 는 uk 에도 "reflection padding" 이라고 씁니다. PyTorch `ConvTranspose2d` 는 zero 외의 패딩을 지원하지 않고,
  CycleGAN 공식 코드(부록 B 가 따른다고 한 Zhu et al.)도 uk 는 `ConvTranspose2d(padding=1, output_padding=1)` 입니다.
  지시서도 "업샘플은 3×3 ConvTranspose stride 2" 라고 해서 공식 코드대로 했습니다.
- 지시서의 "dropout 없음", "판별기 마지막 블록 stride 2" 는 그대로 반영됐습니다.

## 2. 학습 설정 — `v4/scripts/train_v4.py`

| 항목 | 값 | 출처 |
|---|---|---|
| Adam β1, β2 | 0.5, 0.999 | 부록 B |
| lr | 1.5e-4 | 부록 B |
| 적대 손실 | LSGAN (MSE), 판별기 손실 ×0.5 | CycleGAN 공식 기본값 |
| cycle | L1, λ = 10 | CycleGAN 공식 기본값 |
| identity | L1, 0.5 × λ | CycleGAN 공식 기본값 |
| 이미지 풀 | 50 | CycleGAN 공식 기본값 |
| lr 일정 | 앞 절반 고정, 뒤 절반 선형으로 0 (75 epoch 부터) | CycleGAN 공식 기본값 |
| 배치 / 에폭 | 16 / 150 | **논문 미기재** — v3 와 같게 |
| 에폭 정의 | min(시뮬, 실제) // 16 = 174 iter, 두 도메인 각각 섞어서 | **논문 미기재** — v3 와 같게 |
| 기기 | M1 MPS, seed 0 | |

**소요 시간**
- 첫 실행(00:31, 랜덤 3000장): 시작 전 예상은 GPU 가 비어 있으면 약 4.2 시간, 실측 속도로는 14–22 시간. 같은 시각 v3 모델도
  2.07 s/iter (v3 학습 당시 0.53 s/iter) 라 모델 문제가 아니라 맥이 열 제한(Heavy) 상태였고, 시스템 작업(Apple Intelligence,
  Spotlight `mds`, `duetexpertd`)도 GPU 를 쓰고 있었습니다. ep 3 에서 멈췄습니다 (`v4/runs/main.log`).
- 재시작(02:01, v3 맞춤 2798장): 직전 벤치(`v4/scripts/bench_v4.py`) — v4 G 순전파+역전파 74 ms, 학습 한 스텝 0.53 s, 행렬곱 1.63 TFLOPS →
  예상 92 s/epoch (174 iter), **150 epoch 3.8 시간**.
- 재시작 실제 에폭 시간: 평균 91 s (최소 88, 최대 125 — 25 에폭마다 평가가 겹친 에폭이 느림), 누적 3.8 시간.
에폭 수는 지시대로 150 으로 두고, 오전 전달을 위해 25 에폭마다 그 체크포인트로 평가·전달물·이 문서를 다시 만들게 했습니다.

### 학습 경과 (`v4/runs/matched/history.json`)

| epoch | g_adv | cycle L1 | identity | d_a | d_b |
|---|---|---|---|---|---|
| 1 | 1.157 | 0.3569 | 1.7622 | 0.238 | 0.221 |
| 10 | 1.071 | 0.2078 | 1.0389 | 0.166 | 0.122 |
| 25 | 0.868 | 0.1626 | 0.4599 | 0.184 | 0.192 |
| 50 | 1.294 | 0.0319 | 0.0994 | 0.117 | 0.121 |
| 75 | 1.319 | 0.0315 | 0.0949 | 0.116 | 0.114 |
| 100 | 1.350 | 0.0317 | 0.0885 | 0.109 | 0.107 |
| 125 | 1.378 | 0.0307 | 0.0829 | 0.103 | 0.101 |
| 150 | 1.368 | 0.0278 | 0.0738 | 0.100 | 0.095 |

## 3. 데이터 — `v4/scripts/select_v4.py` → `v4/data_matched/`

- **시뮬**: 보성 렌더(v3 에서 쓴 것, `data/sim_v4/stochgan_rendered_v1/rendered`, 5000장, commit e55da7b) 중 **2798장**.
  - v3 분포 맞춤 기준(`dist_v3.strata` full: 덩어리 수·가장자리 수·크기·중심 행 층마다 min(시뮬, 실제), seed 0, 빈 프레임 상한 없음)을
    실제 도메인 전체에 적용하면 **2798장** → 3000장이 안 돼서 처음 실행(00:31)은 seed 0 랜덤 3000장(`v4/data/`)으로 했습니다.
  - 맥 열 제한으로 처음 실행을 ep 3 에서 멈추고, 재시작 때 지시에 따라 **v3 분포 맞춤 2798장 전부**로 바꿨습니다(실제 쪽은 그대로).
    처음 실행 기록은 `v4/data/`, `v4/runs/main.log` 에 남아 있습니다.
  - 방식: `v3 strata matching (full strata, n(s)=min(sim,real), no empty cap), sim side only`. 파일 목록 `v4/data_matched/sim_files.txt`, 통계 `v4/data_matched/selection.json`.
- **실제**: v3 실제 도메인 그대로 (`out/v3/real/real_masks.npz` + `empty_masks.npz`, 현재 채택 GateNet ep 47, 원본 → 320×240 → gatenet_K 왜곡 보정 → GateNet → 64×64).
  목록 `v4/data_matched/real_ids.txt`.

| 도메인 | 전체 | 게이트 프레임 | 빈 프레임 |
|---|---|---|---|
| 시뮬 | **2798** | 1496 | 1302 |
| 실제 | **4478** | 3176 | 1302 |

| 지표 | 시뮬 2798 | 실제 |
|---|---|---|
| 게이트 픽셀 비율 | 0.0473 | 0.0579 |
| 빈 프레임 비율 | 0.465 | 0.291 |
| 가장자리 닿는 덩어리 (잘린 조각) | 0.843 | 0.651 |
| 덩어리 수 / 게이트 프레임 | 1.45 | 2.05 |
| 크기 분포 L1 / 중심 행 분포 L1 | 0.278 / 0.239 | |

실제 쪽을 줄이지 않고 시뮬만 층마다 min 으로 뽑았기 때문에, 시뮬의 층 비율이 실제와 같지는 않습니다.
특히 빈 프레임 층은 min(시뮬 1545, 실제 1302) = 1302장이 들어가 **시뮬의 빈 프레임 비율이 0.465 (실제 0.291)** 가 됩니다.
(참고: 랜덤 3000장이었다면 차이는 픽셀 비율 0.003 · 빈 프레임 0.021 · 잘린 조각 0.266 · 크기 L1 0.457 · 중심 행 L1 0.271.)

## 4. 평가 — `v4/scripts/eval_v4.py` (v3 와 같은 지표, epoch 150)

평가셋: 시뮬 2798장 중 게이트 있는 1496장, 노이즈 8회 평균. 기준선은 v3 와 같은 `out/v3/baseline/baseline.json` (GateNet, 실제 valid 97장).
채택 규칙은 v3 와 같습니다(세 지표 모두 |지표 − 기준선| 이 GAN 없음보다 작을 때만). 빈 프레임 비율은 이번에 추가한 4번째 지표입니다.

| 지표 | GateNet 기준선 | GAN 없음 | G | 거리: GAN 없음 | 거리: G |
|---|---|---|---|---|---|
| 기하 IoU | 0.9313 | 1.0000 | **0.5289** | 0.0687 | 0.4024 |
| 가짜 점 / 프레임 | 0.043 | 0.000 | **1.602** | 0.043 | 1.559 |
| 두께비 (살아남은 덩어리) | 1.019 | 1.000 | **0.948** | 0.019 | 0.070 |
| 빈 프레임 비율 변화 (출력 − 입력) | -0.021 (0.289→0.268) | +0.000 | **+0.035** (0.465→0.500) | 0.021 | 0.055 |
| (참고) 게이트 있는 프레임이 빈 프레임이 된 비율 | 0.000 | 0.000 | 0.065 | | |
| (참고) 빈 프레임에 무언가 생긴 비율 | 0.071 | 0.000 | 0.000 | | |
| (참고) 덩어리 생존 | 1.000 | 1.000 | 0.737 | | |

그림: `v4/eval_matched/<epoch>/grid_sim_G_real.png` (위 시뮬 · 가운데 G · 아래 실제).

## 5. 보성 전달물 — `handoff_v4/`, `handoff_v4.zip` (22,810,073 B (22.8 MB))

ep50 · ep100 · ep150 세 체크포인트를 모두 넣었습니다 (`v4/runs/matched/G_ep50.pt`, `G_ep100.pt`, `G_ep150.pt` 를 `export_v4.py` 로 각각 내보냄,
평가는 위 `v4/eval_matched/epXX/` 결과를 그대로 복사 — 다시 돌리지 않음). README 맨 위 추천은 **ep50**
(가짜 점 최소, 게이트 통째 삭제 0.1%, 빈 프레임 변화 0). ep150 은 학습을 끝까지 돌린 논문 절차 버전, ep100 은 중간.

| 파일 | 내용 |
|---|---|
| `reference_forward.py`, `arch.json` | 공통 (최상위에 하나) |
| `epXX/G_flax.npz` | G 가중치 (HWIO, u64/u32 는 Flax `nn.ConvTranspose(padding=((1,2),(1,2)))` 용으로 변환) + `_meta` |
| `epXX/test_vectors.npz` | 16장 (게이트 면적 고르게), 노이즈, PyTorch 출력 |
| `epXX/check.json` | 일치 오차 |
| `epXX/eval.json`, `epXX/grid_sim_G_real.png` | `v4/eval_matched/epXX/` 복사 |
| `README.md` | 한국어: 추천, 비교 표, 입력 규격, 잡음, 끼울 위치, gatenet_K |

**체크포인트별 비교**

| 지표 | GateNet 기준선 | GAN 없음 | ep50 | ep100 | ep150 |
|---|---|---|---|---|---|
| 기하 IoU | 0.931 | 1.000 | 0.691 | 0.565 | 0.529 |
| 가짜 점 / 프레임 | 0.043 | 0.000 | 1.28 | 1.95 | 1.60 |
| 게이트 덩어리 생존 | 1.000 | 1.000 | 0.883 | 0.800 | 0.737 |
| 게이트 통째 삭제 (게이트 프레임 → 빈 프레임) | 0.0% | 0.0% | 0.1% | 4.0% | 6.5% |
| 빈 프레임 비율 변화 (출력 − 입력) | -0.021 | +0.000 | -0.000 | +0.021 | +0.035 |

**일치 오차** (16장 × 64×64 = 65536 px)

| 체크포인트 | numpy vs PyTorch 최대 오차 | 뒤집힌 픽셀 | jax.lax vs PyTorch 최대 오차 | 뒤집힌 픽셀 |
|---|---|---|---|---|
| ep50 | 1.06e-04 | 0 / 65536 | 1.06e-04 | 0 / 65536 |
| ep100 | 1.60e-04 | 0 / 65536 | 1.65e-04 | 0 / 65536 |
| ep150 | 2.40e-04 | 0 / 65536 | 2.40e-04 | 0 / 65536 |

Flax 는 설치돼 있지 않아 `flax.linen` 자체로는 확인하지 않았습니다 (Flax 층이 부르는 `jax.lax` 함수로 확인).
이전의 ep150 한 개짜리 전달물은 `v4/prev_handoff/handoff_v4_ep150_flat/`, `.zip` 으로 옮겨 두었습니다.

## 6. 재현

```bash
python v4/scripts/arch_check.py
python v4/scripts/select_v4.py
python v4/scripts/train_v4.py --sim v4/data_matched/sim_masks.npz --real v4/data_matched/real_masks.npz --out v4/runs/matched
v4/scripts/finalize_v4.sh v4/runs/matched/last.pt ep150      # 평가 (eval_matched/ep150)
v4/scripts/handoff_multi_v4.sh                               # ep50/100/150 내보내기 → README → zip → 이 문서
```
