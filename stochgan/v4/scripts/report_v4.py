#!/usr/bin/env python
"""Write handoff_v4/README.md (before zipping) or TRAIN_V4.md (after) from the json results.

    python v4/scripts/report_v4.py readme <eval_dir>
    python v4/scripts/report_v4.py train  <eval_dir>
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = lambda p: json.load(open(os.path.join(ROOT, p)))


def f(x, d=4):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def compare_table(e):
    b, g, n, er = e["baseline"], e["G"], e["noGAN"], e["empty_ratio"]
    d = e["distance"]
    rows = [("기하 IoU", "iou", 4), ("가짜 점 / 프레임", "fake_per_frame", 3), ("두께비 (살아남은 덩어리)", "thick_ratio", 3)]
    s = ["| 지표 | GateNet 기준선 | GAN 없음 | G | 거리: GAN 없음 | 거리: G |", "|---|---|---|---|---|---|"]
    for name, k, p in rows:
        s.append(f"| {name} | {f(b[k], p)} | {f(n[k], p)} | **{f(g[k], p)}** | {f(d[k]['noGAN'], p)} | {f(d[k]['G'], p)} |")
    s.append(f"| 빈 프레임 비율 변화 (출력 − 입력) | {er['baseline']['delta']:+.3f} "
             f"({er['baseline']['input']:.3f}→{er['baseline']['output']:.3f}) | +0.000 | "
             f"**{er['G']['delta']:+.3f}** ({er['G']['input']:.3f}→{er['G']['output']:.3f}) | "
             f"{d['empty_delta']['noGAN']:.3f} | {d['empty_delta']['G']:.3f} |")
    s.append(f"| (참고) 게이트 있는 프레임이 빈 프레임이 된 비율 | {er['baseline']['gate_deleted']:.3f} | 0.000 | "
             f"{er['G']['gate_deleted']:.3f} | | |")
    s.append(f"| (참고) 빈 프레임에 무언가 생긴 비율 | {f(e['empty_frame_fp']['GateNet_on_empty_valid64'], 3)} | 0.000 | "
             f"{f(e['empty_frame_fp']['G_on_empty_sim'], 3)} | | |")
    s.append(f"| (참고) 덩어리 생존 | 1.000 | 1.000 | {f(g.get('blob_survival'), 3)} | | |")
    verdict = ("**G 채택 조건 충족** (세 지표 모두 G 가 기준선에 더 가까움)" if e["adopt_G"]
               else "**G 불채택 → GAN 없음 권장** (v3 규칙: 세 지표 모두 G 가 기준선에 더 가까워야 채택)")
    verdict += f"; 빈 프레임 지표까지 넣은 4지표 판정: {'채택' if e.get('adopt_G_4metrics') else '불채택'}."
    return "\n".join(s), verdict


def readme(ev):
    e, chk, sel, arch = J(f"{ev}/eval.json"), J("handoff_v4/check.json"), J("v4/data_matched/selection.json"), J("v4/arch.json")
    tab, verdict = compare_table(e)
    hist = J("v4/runs/matched/history.json")
    partial = chk["epoch"] < 150
    K = "fx 260.076, fy 259.704, cx 159.5, cy 119.5 (320×240) → 64×64 로 늘린 K: fx 52.015, fy 69.254, cx = cy = 32"
    txt = f"""# StochGAN v4 생성기 — 보성 전달물

{"> **주의: 학습이 끝나지 않은 중간 체크포인트 (epoch " + str(chk['epoch']) + " / 150) 입니다.** 학습 끝나면 같은 이름으로 교체됩니다." if partial else ""}

**결론:** {verdict}
결과와 상관없이 지시대로 전달물을 만들었습니다. 채택이 아니면 정책 학습에는 **끼우지 말고** 지금처럼 렌더 → 롤링셔터 → 침식으로 가세요.

## 파일

| 파일 | 내용 |
|---|---|
| `G_flax.npz` | G 가중치 (Flax 레이아웃, HWIO). `_meta` 에 구조·패딩·평가 결과 JSON |
| `reference_forward.py` | numpy 만 쓰는 참조 forward (이식 기준). `python reference_forward.py` 로 test_vectors 재현 |
| `test_vectors.npz` | 입력 마스크 16장 `mask_in` ({{0,255}} uint8), 노이즈 `noise`, PyTorch CPU 출력 `out_tanh`, `out_binary` ({{0,1}}) |
| `check.json` | numpy / jax.lax 참조 vs PyTorch 일치 오차 |
| `eval.json`, `grid_sim_G_real.png` | 평가 결과, 그림 (위 시뮬 · 가운데 G · 아래 실제) |
| `arch.json` | 층별 출력 크기, 파라미터 수 |

## 일치 오차 (epoch {chk['epoch']})

| 비교 | tanh 최대 절대 오차 | 0.5 이진화에서 뒤집힌 픽셀 |
|---|---|---|
| numpy 참조 vs PyTorch CPU | {chk['numpy_vs_torch_max_abs_tanh']:.2e} | {chk['numpy_vs_torch_flipped_px']} / {chk['total_px']} |
| jax.lax (Flax 층이 부르는 연산) vs PyTorch CPU | {f(chk.get('jax_lax_vs_torch_max_abs_tanh'))} | {chk.get('jax_lax_vs_torch_flipped_px', '—')} / {chk['total_px']} |

Flax 자체는 이 맥에 없어 `flax.linen` 으로는 돌려 보지 않았습니다. jax {chk.get('jax_version', '?')} 의 `lax.conv_general_dilated` /
`lax.conv_transpose` 로 같은 그래프를 돌려 확인했습니다 (Flax `nn.Conv` / `nn.ConvTranspose` 가 그대로 부르는 함수).

## 입력 규격

- **크기·늘림**: 64×64 한 장. 320×240(4:3) 화면을 **가로세로 비율 무시하고 64×64 로 늘린 것**입니다.
  실제 쪽은 1640×1232 → INTER_AREA 320×240 → gatenet_K 로 왜곡 보정 → GateNet → sigmoid 0.5 → **INTER_AREA 64×64 → 0.5 임계값**.
  시뮬 쪽은 보성 렌더(64×64 K = fx 52.015, fy 69.254, cx = cy = 32) 그대로.
- **값**: 마스크는 **{{0,255}}** (또는 {{0,1}}) → 네트워크 입력 채널 0 = `2·m − 1` (m ∈ {{0,1}}).
- **노이즈 채널**: 채널 1 = **U[−1, 1]** 균등 잡음, 64×64 한 장. **프레임마다 새로** 뽑습니다.
- 입력 텐서 `(N, 64, 64, 2)` NHWC float32. 출력 `(N, 64, 64, 1)` tanh → `(y + 1)/2 > 0.5` → {{0,1}} (×255 하면 {{0,255}}).
- 사용한 gatenet_K: {K}. 캘리 `calib_1640x1232_v2.yaml`.

## 끼울 위치

```
렌더 (64×64 {{0,255}})  →  **G (여기)**  →  롤링셔터  →  침식  →  정책
```
G 는 **렌더 직후**, 롤링셔터·침식 **앞**입니다. G 는 GateNet 출력(왜곡 보정된 좌표의 마스크)을 흉내 내도록 학습했으므로,
롤링셔터·침식 같은 기존 증강은 G 뒤에 그대로 둡니다.

## 구조 (SkyDreamer 부록 B)

`c7s1-32, d64, d128, R128×6, u64, u32, c7s1-1-tanh`, 입력 2채널(마스크 + 잡음), ngf 32. G 파라미터 {arch['G_params']:,}.

Flax 로 옮길 때:
- conv 커널 `<층>/kernel` 은 HWIO 그대로 `nn.Conv(..., padding="VALID")` 에, 패딩은 직접:
  c7s1 은 reflect 3, R 은 reflect 1, **d64·d128 (stride 2) 은 zero 1**.
- **u64·u32**: `nn.ConvTranspose(features, (3, 3), strides=(2, 2), padding=((1, 2), (1, 2)), transpose_kernel=False)`.
  커널은 이미 이 설정용으로 바꿔 넣었습니다 (PyTorch `ConvTranspose2d(3, stride=2, padding=1, output_padding=1)` 과 같음).
- InstanceNorm 은 **scale/bias 없음**, 분산 biased, eps 1e-5:
  `nn.GroupNorm(num_groups=None, group_size=1, use_scale=False, use_bias=False, epsilon=1e-5)`.
- 마지막 층은 conv → tanh (IN·ReLU 없음). 잔차 블록은 conv-IN-ReLU-conv-IN 후 더하기(더한 뒤 활성화 없음).

## 비교 (평가셋: 시뮬 {e['n_sim']}장 중 게이트 있는 {e['n_sim_nonempty']}장, 노이즈 {e['draws']}회 평균)

{tab}

- G 지표는 G(시뮬)을 시뮬 입력과 비교, 기준선은 GateNet(실제 valid 97장)을 정답과 비교한 값. GAN 없음 = 렌더 그대로.
- 학습: 시뮬 {sel['n_sim']}장 (보성 렌더 5000장 중 v3 분포 맞춤 기준, seed {sel['seed']}), 실제 {sel['n_real']}장 (v3 실제 도메인 그대로). epoch {chk['epoch']} / 150.
"""
    open(os.path.join(ROOT, "handoff_v4/README.md"), "w").write(txt)


EPS = (50, 100, 150)


def multi_table():
    E = {ep: J(f"handoff_v4/ep{ep}/eval.json") for ep in EPS}
    b, er0 = E[150]["baseline"], E[150]["empty_ratio"]["baseline"]
    bl = J("out/v3/baseline/baseline.json")["thickness_change"]
    b_surv = bl["n_survivors"] / bl["n_pairs"]
    hdr = "| 지표 | GateNet 기준선 | GAN 없음 | " + " | ".join(f"ep{ep}" for ep in EPS) + " |"
    s = [hdr, "|---|---|---|" + "---|" * len(EPS)]
    g = lambda ep: E[ep]["G"]
    er = lambda ep: E[ep]["empty_ratio"]["G"]
    s.append("| 기하 IoU | %.3f | 1.000 | %s |" % (b["iou"], " | ".join(f"{g(ep)['iou']:.3f}" for ep in EPS)))
    s.append("| 가짜 점 / 프레임 | %.3f | 0.000 | %s |" % (b["fake_per_frame"], " | ".join(f"{g(ep)['fake_per_frame']:.2f}" for ep in EPS)))
    s.append("| 게이트 덩어리 생존 | %.3f | 1.000 | %s |" % (b_surv, " | ".join(f"{g(ep)['blob_survival']:.3f}" for ep in EPS)))
    s.append("| 게이트 통째 삭제 (게이트 프레임 → 빈 프레임) | %.1f%% | 0.0%% | %s |" % (
        100 * er0["gate_deleted"], " | ".join(f"{100 * er(ep)['gate_deleted']:.1f}%" for ep in EPS)))
    s.append("| 빈 프레임 비율 변화 (출력 − 입력) | %+.3f | +0.000 | %s |" % (
        er0["delta"], " | ".join(f"{er(ep)['delta']:+.3f}" for ep in EPS)))
    return "\n".join(s), E


def check_table(prefix=""):
    s = ["| 체크포인트 | numpy vs PyTorch 최대 오차 | 뒤집힌 픽셀 | jax.lax vs PyTorch 최대 오차 | 뒤집힌 픽셀 |",
         "|---|---|---|---|---|"]
    for ep in EPS:
        c = J(f"handoff_v4/ep{ep}/check.json")
        s.append(f"| {prefix}ep{ep} | {c['numpy_vs_torch_max_abs_tanh']:.2e} | {c['numpy_vs_torch_flipped_px']} / {c['total_px']} | "
                 f"{c['jax_lax_vs_torch_max_abs_tanh']:.2e} | {c['jax_lax_vs_torch_flipped_px']} / {c['total_px']} |")
    return "\n".join(s)


def readme_multi():
    sel, arch = J("v4/data_matched/selection.json"), J("v4/arch.json")
    tab, E = multi_table()
    e50, c150 = E[50], J("handoff_v4/ep150/check.json")
    g50, r50 = e50["G"], e50["empty_ratio"]["G"]
    K = "fx 260.076, fy 259.704, cx 159.5, cy 119.5 (320×240) → 64×64 로 늘린 K: fx 52.015, fy 69.254, cx = cy = 32"
    txt = f"""# StochGAN v4 생성기 — 보성 전달물 (ep50 · ep100 · ep150)

**추천: `ep50/`** — 가짜 점 {g50['fake_per_frame']:.2f}/프레임 (세 체크포인트 중 최소), 게이트 통째 삭제 {100 * r50['gate_deleted']:.1f}%,
빈 프레임 변화 {abs(r50['delta']):.3f} (사실상 0), IoU {g50['iou']:.3f}.

- `ep150/` 은 학습을 끝까지(150 epoch) 돌린 버전으로, 논문 절차 그대로입니다.
- `ep100/` 은 그 중간입니다 (lr 감소가 75 epoch 부터 시작돼 25 epoch 지난 시점).
- 참고: v3 채택 규칙(IoU·가짜 점·두께비 세 지표 모두 GAN 없음보다 기준선에 가까울 때만 채택)으로는 **세 체크포인트 모두 불채택**입니다.
  넣을지는 보성 쪽 정책 실험으로 정하고, 안 넣으면 지금처럼 렌더 → 롤링셔터 → 침식으로 가면 됩니다.

## 비교 (평가셋: 시뮬 {e50['n_sim']}장 중 게이트 있는 {e50['n_sim_nonempty']}장, 노이즈 {e50['draws']}회 평균)

{tab}

- G 지표는 G(시뮬)을 시뮬 입력과 비교, 기준선은 GateNet(실제 valid 97장)을 정답과 비교한 값. GAN 없음 = 렌더 그대로.
- 학습이 길어질수록 IoU 가 떨어지고(G 가 실제 마스크처럼 보이려고 게이트를 더 지우고 바꿈) 게이트 통째 삭제가 늘어납니다.
- 학습: 시뮬 {sel['n_sim']}장 (보성 렌더 5000장 중 v3 분포 맞춤 기준, seed {sel['seed']}), 실제 {sel['n_real']}장 (v3 실제 도메인 그대로).

## 파일

| 파일 | 내용 |
|---|---|
| `reference_forward.py` | numpy 만 쓰는 참조 forward (이식 기준, 세 체크포인트 공통) |
| `arch.json` | 층별 출력 크기, 파라미터 수 (공통) |
| `epXX/G_flax.npz` | G 가중치 (Flax 레이아웃, HWIO). `_meta` 에 구조·패딩·그 체크포인트 평가 결과 JSON |
| `epXX/test_vectors.npz` | 입력 마스크 16장 `mask_in` ({{0,255}} uint8), 노이즈 `noise`, PyTorch CPU 출력 `out_tanh`, `out_binary` ({{0,1}}) |
| `epXX/check.json` | numpy / jax.lax 참조 vs PyTorch 일치 오차 |
| `epXX/eval.json`, `epXX/grid_sim_G_real.png` | 평가 결과, 그림 (위 시뮬 · 가운데 G · 아래 실제) |

`epXX` 는 `ep50`, `ep100`, `ep150`. 확인 (이 폴더에서):

```bash
python reference_forward.py --weights ep50/G_flax.npz --vectors ep50/test_vectors.npz
```

## 일치 오차 (16장 × 64×64)

{check_table()}

Flax 자체는 이 맥에 없어 `flax.linen` 으로는 돌려 보지 않았습니다. jax {c150.get('jax_version', '?')} 의 `lax.conv_general_dilated` /
`lax.conv_transpose` 로 같은 그래프를 돌려 확인했습니다 (Flax `nn.Conv` / `nn.ConvTranspose` 가 그대로 부르는 함수).

## 입력 규격

- **크기·늘림**: 64×64 한 장. 320×240(4:3) 화면을 **가로세로 비율 무시하고 64×64 로 늘린 것**입니다.
  실제 쪽은 1640×1232 → INTER_AREA 320×240 → gatenet_K 로 왜곡 보정 → GateNet → sigmoid 0.5 → **INTER_AREA 64×64 → 0.5 임계값**.
  시뮬 쪽은 보성 렌더(64×64 K = fx 52.015, fy 69.254, cx = cy = 32) 그대로.
- **값**: 마스크는 **{{0,255}}** (또는 {{0,1}}) → 네트워크 입력 채널 0 = `2·m − 1` (m ∈ {{0,1}}).
- **노이즈 채널**: 채널 1 = **U[−1, 1]** 균등 잡음, 64×64 한 장. **프레임마다 새로** 뽑습니다.
- 입력 텐서 `(N, 64, 64, 2)` NHWC float32. 출력 `(N, 64, 64, 1)` tanh → `(y + 1)/2 > 0.5` → {{0,1}} (×255 하면 {{0,255}}).
- 사용한 gatenet_K: {K}. 캘리 `calib_1640x1232_v2.yaml`.

## 끼울 위치

```
렌더 (64×64 {{0,255}})  →  **G (여기)**  →  롤링셔터  →  침식  →  정책
```
G 는 **렌더 직후**, 롤링셔터·침식 **앞**입니다. G 는 GateNet 출력(왜곡 보정된 좌표의 마스크)을 흉내 내도록 학습했으므로,
롤링셔터·침식 같은 기존 증강은 G 뒤에 그대로 둡니다.

## 구조 (SkyDreamer 부록 B)

`c7s1-32, d64, d128, R128×6, u64, u32, c7s1-1-tanh`, 입력 2채널(마스크 + 잡음), ngf 32. G 파라미터 {arch['G_params']:,}. 세 체크포인트 구조 동일.

Flax 로 옮길 때 (`epXX/G_flax.npz` 어느 것이든 같은 키):
- conv 커널 `<층>/kernel` 은 HWIO 그대로 `nn.Conv(..., padding="VALID")` 에, 패딩은 직접:
  c7s1 은 reflect 3, R 은 reflect 1, **d64·d128 (stride 2) 은 zero 1**.
- **u64·u32**: `nn.ConvTranspose(features, (3, 3), strides=(2, 2), padding=((1, 2), (1, 2)), transpose_kernel=False)`.
  커널은 이미 이 설정용으로 바꿔 넣었습니다 (PyTorch `ConvTranspose2d(3, stride=2, padding=1, output_padding=1)` 과 같음).
- InstanceNorm 은 **scale/bias 없음**, 분산 biased, eps 1e-5:
  `nn.GroupNorm(num_groups=None, group_size=1, use_scale=False, use_bias=False, epsilon=1e-5)`.
- 마지막 층은 conv → tanh (IN·ReLU 없음). 잔차 블록은 conv-IN-ReLU-conv-IN 후 더하기(더한 뒤 활성화 없음).
"""
    open(os.path.join(ROOT, "handoff_v4/README.md"), "w").write(txt)


def train(ev):
    e, chk, sel, arch = J(f"{ev}/eval.json"), J("handoff_v4/ep150/check.json"), J("v4/data_matched/selection.json"), J("v4/arch.json")
    hist = J("v4/runs/matched/history.json")
    tab, verdict = compare_table(e)
    zp = os.path.join(ROOT, "handoff_v4.zip")
    zsize = os.path.getsize(zp)
    st = sel["stats"]
    import re
    secs = [int(m) for m in re.findall(r"lr \S+ (\d+)s", open(os.path.join(ROOT, "v4/runs/matched.log")).read())]
    hrows = "\n".join(f"| {h['epoch'] + 1} | {h['g_adv']:.3f} | {h['cycle_l1']:.4f} | {h['idt']:.4f} | {h['d_a']:.3f} | {h['d_b']:.3f} |"
                      for h in hist if (h["epoch"] + 1) in (1, 10, 25, 50, 75, 100, 125, 150) or h is hist[-1])
    partial = chk["epoch"] < 150
    tpl = open(os.path.join(ROOT, "v4/TRAIN_V4.template.md")).read()
    out = tpl.format(
        status=("**중간 결과 — epoch %d / 150 체크포인트 기준. 학습은 계속 진행 중이며, 끝나면 이 문서·전달물이 같은 스크립트로 다시 만들어집니다.**" % chk["epoch"]) if partial else "**학습 완료 (150 / 150 epoch).**",
        verdict=verdict, table=tab, epoch=chk["epoch"], G_params=f"{arch['G_params']:,}", D_params=f"{arch['D_params']:,}",
        G_out="×".join(map(str, arch["G_out"][2:])), D_out="×".join(map(str, arch["D_out_patch"][2:])),
        sel_method=sel["method"], sel_max=sel["v3_matching_max_frames"], n_sim=sel["n_sim"], n_sim_empty=sel["n_sim_empty"], n_sim_gate=sel["n_sim"] - sel["n_sim_empty"],
        n_real=sel["n_real"], n_real_gate=sel["n_real_gate"], n_real_empty=sel["n_real_empty"],
        g_pix=f(st["sim_selected"]["pixel_ratio"]), r_pix=f(st["real"]["pixel_ratio"]),
        g_emp=f(st["sim_selected"]["empty_frac"], 3), r_emp=f(st["real"]["empty_frac"], 3),
        g_edge=f(st["sim_selected"]["edge_frac"], 3), r_edge=f(st["real"]["edge_frac"], 3),
        g_bpf=f(st["sim_selected"]["blobs_per_nonempty_frame"], 2), r_bpf=f(st["real"]["blobs_per_nonempty_frame"], 2),
        gap_size=f(sel["gap_sim_vs_real"]["size_L1"], 3), gap_cy=f(sel["gap_sim_vs_real"]["centre_y_L1"], 3),
        hist=hrows, n_eval=e["n_sim_nonempty"], draws=e["draws"],
        np_err=f"{chk['numpy_vs_torch_max_abs_tanh']:.2e}", np_flip=chk["numpy_vs_torch_flipped_px"],
        jx_err=f(chk.get("jax_lax_vs_torch_max_abs_tanh")), jx_flip=chk.get("jax_lax_vs_torch_flipped_px", "—"),
        total_px=chk["total_px"], multi_tab=multi_table()[0], check_tab=check_table(), zsize=f"{zsize:,} B ({zsize / 1e6:.1f} MB)",
        ep_time=f"{sum(secs) / max(1, len(secs)):.0f}", ep_min=min(secs), ep_max=max(secs), tot_h=f"{sum(secs) / 3600:.1f}")
    open(os.path.join(ROOT, "TRAIN_V4.md"), "w").write(out)


if __name__ == "__main__":
    if sys.argv[1] == "readme_multi":
        readme_multi()
    else:
        {"readme": readme, "train": train}[sys.argv[1]](sys.argv[2])
