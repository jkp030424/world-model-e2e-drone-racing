# PRELABEL v6 — valid만 보강 (train 무수정)

v5는 건드리지 않았습니다. train은 **v5와 레코드 단위로 완전히 동일**합니다(빌드 시 자동 검증, 다르면 쓰기를 거부).

| 항목 | v5 | v6 |
|---|---|---|
| 라벨 | `labels_v5.json` (510장) | `labels_v6.json` (**548장**) |
| train | 450 | **450 (그대로)** |
| valid | 60 | **98** |
| 제외 목록 | `excluded_v5.csv` (200행) | `excluded_v6.csv` (**223행**) |
| 업로드 | `roboflow_upload_v5/` | `roboflow_upload_v6/` |
| 검수 | `review_v5/valid_check/` | `review_v6/valid_check/` (98장) |
| 추가 프레임 | — | `addv_*.png` 38장 |

```bash
python tools/labeling/add_valid.py --dry-run                 # 클립별 여유 구간만 계산
python tools/labeling/add_valid.py --fill-room               # labels_addv_v1.json
python tools/labeling/filter_signs.py   --labels data/labels_addv_v1.json --out data/labels_addv_v2.json
python tools/labeling/filter_objects.py --labels data/labels_addv_v2.json --out data/labels_addv_v3.json
python tools/labeling/exclude_frames.py --labels data/labels_addv_v3.json --out data/labels_addv_v4.json \
       --excluded data/excluded_addv.csv
python tools/labeling/build_v6.py                            # labels_v6.json + excluded_v6.csv
python tools/labeling/export_roboflow.py --labels data/labels_v6.json --out data/roboflow_upload_v6 --clean
python tools/labeling/valid_check.py    --labels data/labels_v6.json --out data/review_v6/valid_check
```

---

## 1. 뽑을 수 있는 자리가 어디인지부터 — "0.7초 규칙"이 실제로 남기는 구간

후보는 **같은 클립의 기존 valid 프레임에서 0.7초 이상 떨어진 시점**이어야 합니다.
그런데 원본 샘플링 간격이 0.98~1.57초입니다. 살아남은 이웃 두 장의 **중간 지점은
0.5초밖에 안 떨어져 있어서 애초에 후보가 될 수 없습니다.**

즉 **쓸 수 있는 자리는 거의 전부 v4가 오염 프레임을 빼면서 생긴 구멍**이고,
거기에 마지막 샘플 이후의 꼬리가 조금 붙습니다.

| clip | valid 구간 | 기존 | 0.7초 규칙이 남긴 여유 | 구간 수 | 후보(0.05초 격자) |
|---|---|---|---|---|---|
| bg | 26.7–29.0 (2.3 s) | 3 | **0.00 s** | 0 | 0 |
| blur | 46.9–54.3 (7.4 s) | 3 | 3.38 s | 2 | 68 |
| g23 | 106.7–129.0 (22.3 s) | 14 | 5.12 s | 5 | 103 |
| g14 | 89.2–107.1 (17.9 s) | 11 | 4.66 s | 3 | 94 |
| track | 247.1–304.5 (57.4 s) | 29 | 17.41 s | 28 | 355 |

**bg는 여유가 0.00초입니다.** 2.3초 구간에 1.0초 간격으로 3장이 있으니 ±0.7초 금지대가
구간 전체를 덮습니다. 지시하신 "bg는 구간이 허락하는 만큼"의 답은 **0장**이고, 이건 제가
정한 숫자가 아니라 구간이 정한 숫자입니다(스크립트에서 bg 목표는 일부러 8로 두고
여유 계산이 0을 만들게 했습니다).

**중요한 귀결:** 뽑을 수 있는 자리가 곧 오염이 살던 자리이므로, **새 프레임은 무작위
샘플보다 오염 제외에 훨씬 많이 걸릴 수밖에 없습니다.** 실제로 그렇게 됐습니다(§3).

## 2. "약 100장"에 도달하는 방법 — 목표치가 아니라 여유를 채움

목표치(blur 10, g23 25, g14 25, track 35)만큼만 뽑으면 **파이프라인을 통과한 뒤에는
목표에 한참 못 미칩니다.** 새 후보의 36 %가 오염 제외로 죽기 때문입니다.
실제로 두 방식을 모두 돌려서 비교했습니다:

| 방식 | 추가 후보 | 파이프라인 통과 | 최종 valid |
|---|---|---|---|
| 목표치까지만 뽑음 | 38 | 16 | **76** |
| `--fill-room` (여유를 전부 채움) | 61 | 39 | **98** |

v6는 **`--fill-room`** 으로 만들었습니다. 클립마다 "0.7초 규칙이 허락하는 만큼"을
똑같이 적용한 것이라 특정 클립을 봐준 선택이 아니고, 지시하신 "약 100장"에
정확히 닿습니다(98장). **대신 클립별 목표치는 지켜지지 않았습니다** — §5 참조.

### 선택 순서 — farthest-point, g14는 inner 우선

여유 구간 안에서 아무 데나 뽑으면 제일 큰 구멍 하나에 몰립니다. 그래서 **이미 뽑힌
모든 프레임(기존+신규)에서 가장 멀리 떨어진 후보**를 매번 고르는 farthest-point 방식을
썼습니다. `--prefer-inner`에 든 **g14는 HSV 사전라벨에 `gate_inner`가 있는 후보를
먼저** 줄 세우고(그 안에서 다시 farthest-point), 남은 자리를 나머지로 채웁니다.
g14 valid에 `gate_inner`가 0개인 문제(v5 §7)를 직접 겨냥한 것입니다.

### 중복 제거 — phash는 믿을 수 없었습니다

**측정 결과를 먼저 적습니다.** 시간 간격 제약을 끄고 phash(해밍 ≥ 6)만 걸었더니
**0.05초 간격(4프레임) 후보 203장 중 183장이 통과**했습니다.
phash는 이 데이터에서 "거의 같은 그림"을 거르지 못하고 정지 화면만 겁니다.

그래서 **0.7초를 신규↔신규에도 대칭으로 적용**했습니다(`--min-new-gap`, 기본값은
`--min-gap`과 동일). 요청하신 "기존 프레임과 0.7초"의 의도가 "valid가 같은 순간의
반복으로 채워지지 않게"라고 읽었기 때문입니다. 이 해석이 **요청 문구보다 한 단계 엄격**하며,
느슨하게 가면 valid를 숫자로는 150장 넘게 만들 수 있었다는 점을 밝혀 둡니다.

탈락 로그 `data/review_v6/addv_rejected.csv` — **559건 전부 시간 간격 탈락, phash 탈락 0건**.
최종 결과에서 같은 클립 valid 프레임 사이의 **최소 간격**은 bg 0.96 s, blur 0.85 s,
g23 1.09 s, g14 0.74 s, track 0.75 s로 전부 0.7초를 넘습니다(검증 완료).

## 3. v2~v5와 똑같은 파이프라인 — 그리고 36 % 손실

코드를 복사하지 않고 **실제 CLI 스크립트를 중간 JSON에 그대로 돌렸습니다.**

| 단계 | 프레임 | outer | inner | NULL | 제거 |
|---|---|---|---|---|---|
| v1 HSV 사전라벨 | 61 | 104 | 40 | 10 | — |
| v2 간판 필터 | 61 | 96 | 40 | 11 | outer 8개 (7.7 %) |
| v3 작은 덩어리 필터 | 61 | 95 | 40 | 11 | outer 1개 (1.0 %) |
| v4 오염 프레임 제외 | **39** | 49 | 21 | 11 | **프레임 22장 (36.1 %)** |

**36.1 %는 다른 어떤 묶음보다 높습니다** (v4 원본 17.8 %, track 추가분 14.5 %).
§1에서 예고한 대로 — 뽑을 수 있던 자리가 오염이 살던 구멍이었기 때문입니다.
예상된 손실이지 파이프라인이 추가분을 차별한 것이 아닙니다.
사유별로는 `solid_red_block` 13, `wall_fused_gate` 5, 둘 다 4입니다.

## 4. 눈으로 확인한 것 — 그리고 수동 제외 1장

`data/review_v6/`에 전수 오버레이를 만들어 직접 봤습니다.

| 파일 | 내용 |
|---|---|
| `sheet_addv_dropped.jpg` | 제외된 22장 |
| `sheet_addv_g14.jpg` | g14 후보 7장 (제외 3 + 채택 4) |
| `sheet_addv_kept_small.jpg` | track 외 채택분 10장 |
| `sheet_addv_track.jpg` | track 채택분 29장 |
| `zoom_g14_borderline.jpg` | 경계 사례 2장 확대 |

**제외 판정은 맞았습니다.** g14에서 빠진 `addv_g14_007312`(GS25 빨간 외벽),
`addv_g14_007380`(BURGERRY 빨간 벽이 화면을 꽉 채움, fill 0.86 / area 308,629)은
지시하셨던 "버거리 같은 큰 빨간 벽" 바로 그것입니다.
v4 §8의 위험 1번("구멍 큰 초근접 게이트가 잘못 걸릴 수 있음")이 현실이 된 사례는 없었습니다.

**반대로, 규칙이 놓친 오염이 1장 있었습니다 — `addv_g14_007464`.**
BURGERRY 빨간 벽의 모서리가 `gate_outer`로 라벨됐는데,
**ㄱ자(L자) 모양이라 구멍이 없고(→ `wall_fused_gate` 통과) 볼록껍질도 못 채웁니다
(→ `solid_red_block` 통과).** 두 기하 규칙의 사각지대입니다.
train이면 나쁜 샘플 1장이지만 **valid면 "빨간 벽에 반응하는 것"에 점수를 주게 되므로**
v4가 막으려던 실패 그 자체입니다. 그래서 `build_v6.py`의 `MANUAL_DROP`으로 빼고
`excluded_v6.csv`에 `stage=v6, reason=reviewer_confirmed_error`로 남겼습니다.

**이건 제 판단이지 검수하신 결과가 아닙니다.** 되돌리는 건 한 줄입니다:

```bash
python tools/labeling/build_v6.py --keep-reviewed   # 98 -> 99장
```

## 5. 최종 valid — 클립별 (라벨 / NULL / gate_inner)

| clip | v5 | **+추가** | **v6** | 라벨 | NULL | gate_outer | gate_inner | inner 프레임 | 목표(대략) |
|---|---|---|---|---|---|---|---|---|---|
| bg | 3 | +0 | **3** | 0 | 3 | 0 | 0 | 0 | 구간이 허락하는 만큼 → 0 |
| blur | 3 | +4 | **7** | 6 | 1 | 13 | 2 | 2 | 10 |
| g23 | 14 | +2 | **16** | 10 | 6 | 19 | 5 | 5 | 25 |
| g14 | 11 | +3 | **14** | 12 | 2 | 14 | 3 | **2** | 25 |
| track | 29 | +29 | **58** | 42 | 16 | 67 | 29 | 25 | 35 |
| **합계** | **60** | **+38** | **98** | **70** | **28** | **113** | **39** | **34** | ~98 |

**g14 valid의 `gate_inner`가 0 → 3개(프레임 2장)가 됐습니다.** v5 §7에서 경고했던
"g14는 `gate_inner` IoU 숫자가 아예 안 나온다"가 풀렸습니다. 다만 2장뿐이라
**g14 `gate_inner` IoU는 여전히 1장 차이에 크게 흔들립니다.**
근접·닫힌 게이트를 우선 고르라는 지시는 지켰지만(g14 후보 7장 중 5장이 inner 우선 선발),
그 중 3장이 빨간 벽이어서 오염 제외와 수동 제외로 빠진 결과입니다.

train은 **450장 그대로**(라벨 327 / NULL 123, outer 574, inner 180)입니다.

## 6. 제외 사유별 개수 — `excluded_v6.csv` 223행

| stage | reason | 장수 |
|---|---|---|
| v4 | `user_confirmed_error` | 20 |
| v4 | `solid_red_block` / `wall_fused_gate` / 둘 다 | 43 / 22 / 6 |
| v5 | `trim` / `split_gap` | 69 / 11 |
| add | `solid_red_block` / `wall_fused_gate` / 둘 다 | 16 / 6 / 7 |
| **addv** | `solid_red_block` / `wall_fused_gate` / 둘 다 | **13 / 5 / 4** |
| **v6** | `reviewer_confirmed_error` | **1** |
| | **합계** | **223** |

검산: 원본 510 + track 추가 200 + valid 추가 61 = 771 = 생존 548 + 제외 223. ✅

## 7. Roboflow v6 업로드

| split | 이미지 | NULL | annotation | gate_outer | gate_inner |
|---|---|---|---|---|---|
| train | 450 | 123 | 754 | 574 | 180 |
| valid | **98** | 28 | **152** | 113 | 39 |

검증 — train 레코드가 v5와 **완전 일치**, valid 98장 전부 각 클립 valid 구간 내부,
같은 클립 valid 프레임 간 최소 간격 ≥ 0.70 s, 파일명 ↔ `images` 일치,
`image_id` 전부 유효, segmentation 전부 폴리곤, `gate_inner.parent` 무효값 0건,
파일명 중복 0건, 제외 223장 혼입 0건, 누락 PNG 0건.

## 8. 남은 문제

| | v5 | v6 |
|---|---|---|
| valid 비율 | 60/510 = 11.8 % | **98/548 = 17.9 %** |
| valid 중 track | 29/60 = 48 % | **58/98 = 59 %** |
| 라벨 있는 valid | 43 | **70** |
| g14 valid `gate_inner` 프레임 | 0 | **2** |
| bg / blur valid | 3 / 3 | 3 / **7** |

1. **클립별 목표치는 못 맞췄습니다** (blur 7/10, g23 16/25, g14 14/25, track 58/35).
   원인은 둘 다 구조적입니다 — 0.7초 규칙이 남긴 여유가 blur 3.4 s · g23 5.1 s · g14 4.7 s뿐이고,
   그 여유마저 오염 구멍이라 36 %가 제외됐습니다. track만 여유가 17.4 s여서 혼자 넘쳤습니다.
2. **valid가 더 track에 쏠렸습니다**(48 % → 59 %). track을 목표치 35장으로 깎으면
   `--targets "track=35"`로 한 줄이지만 전체는 98 → 75장이 됩니다. 어느 쪽을 쓸지는
   지시가 없어 바꾸지 않았습니다.
3. **bg valid는 3장 그대로**입니다. 늘리려면 `--min-gap`을 0.5 이하로 내리거나
   bg의 trim(앞뒤 10초)을 줄여야 하는데, 둘 다 v5의 결정을 되돌리는 일이라 하지 않았습니다.

## 9. 추정/가정

| # | 추정 | 근거 | 위험 |
|---|---|---|---|
| 1 | 0.7초를 신규↔신규에도 **대칭 적용** | phash가 0.05초 간격을 통과시킴(측정) → 간격이 유일한 실질 방어선 | 요청 문구보다 엄격 → 장수 손해 |
| 2 | `--fill-room` (목표치 대신 여유를 전부 채움) | 목표치까지만 뽑으면 파이프라인 후 76장 | 클립별 목표 분포가 깨짐, track 59 % |
| 3 | 후보 격자 0.05초 | 선택 자유도를 위해 촘촘하게, 최종 간격은 §2 규칙이 결정 | — |
| 4 | g14만 inner 우선 | 지시된 클립, v5에서 inner 0개 | inner 후보 7장 중 5장이 빨간 벽이라 효과 제한적 |
| 5 | `addv_g14_007464` 수동 제외 | 오버레이 육안 확인, L자라 두 규칙 모두 통과 | 제 판단 — `--keep-reviewed`로 복구 |
| 6 | 프레임 디코딩은 순차 grab만 사용 | `cap.set()`이 g14·g23에서 1프레임 어긋남(측정, 기존 PNG와 phash 비교) | — |
| 7 | 미채택 후보 PNG 133장을 삭제하지 않고 격리 | `data/review_v6/_unused_candidates/`로 이동 | 디스크만 차지 |
