# PRELABEL v3 — 소화기·작은 빨간 물체 제거 + 수정 우선순위 목록

v2는 덮어쓰지 않았습니다. 전부 `_v3`로 따로 만들었습니다.

| 항목 | v1 | v2 | v3 |
|---|---|---|---|
| 라벨 | `labels.json` | `labels_v2.json` | `labels_v3.json` |
| 리포트 | `report.csv` | `report_v2.csv` | `report_v3.csv` |
| 리뷰 | `review/` | `review_v2/` | `review_v3/` |
| 업로드 | `roboflow_upload/` | `roboflow_upload_v2/` | `roboflow_upload_v3/` |
| 수정 목록 | — | — | `fix_list_v3.csv` |

```bash
python tools/labeling/filter_objects.py --montage      # 제거 후보 확인
python tools/labeling/filter_objects.py                # labels_v3.json
python tools/labeling/fix_list.py                      # fix_list_v3.csv
python tools/labeling/export_roboflow.py --labels data/labels_v3.json \
       --out data/roboflow_upload_v3 --clean
python tools/labeling/review.py --labels data/labels_v3.json \
       --report data/report_v3.csv --review-dir data/review_v3
python tools/labeling/valid_check.py --labels data/labels_v3.json \
       --out data/review_v3/valid_check
```

---

## 1. 판정 규칙 (`filter_objects.py`)

다섯 조건을 **전부** 만족할 때만 제거합니다.

```
구멍 없음                 구멍은 게이트의 증거
화면 가장자리에 안 닿음    잘린 막대는 무엇이든 될 수 있으니, 전체가 보이는 것만 판단
area    <  7000 px
aspect  <  3.0            minAreaRect 장축/단축 — "뭉툭한"의 정의
fill_ratio >= 0.55        면적 / 볼록껍질 — 덩어리는 껍질을 채우고, 굽은 막대는 못 채움
```

### `fill_ratio`를 추가한 이유 (지시사항에 없던 조건)

요청하신 조건은 "구멍 없음 + 가장자리 안 닿음 + 면적 작음 + 뭉툭함"이었는데,
**`aspect` 단독은 함정입니다.** L자로 꺾인 **게이트 모서리**는 바운딩 박스가 거의 정사각형이라
`aspect` ≈ 1.1이 나옵니다. 얇은 띠인데도 "뭉툭"으로 분류됩니다.

눈으로 확인한 두 집단의 `fill_ratio` 실측:

```
작고 뭉툭한 물체   0.60 ~ 1.06   (중앙값 0.76)
게이트 모서리/토막  0.25 ~ 0.39   (최대 0.39)
```

0.39와 0.60 사이가 넓게 비어 있어서 **0.55는 안전지대 한가운데**입니다.
이 조건이 "게이트는 멀리 있어도 가는 막대이거나 구멍이 있어"를 그대로 코드로 옮긴 부분입니다.

### 면적을 7000 px로 끊은 이유

구멍 없고 화면 안쪽에 있는 덩어리 113개를 면적순으로 전수 렌더링해서 봤습니다
(`data/review_v3/cells/small_blunt_*.jpg`, `band_7k_20k.jpg`).

- **~7000 px 이하**: 소화기, 소화전, 버거 광고 포스터(잠봉 플러스), 빨간 옷 입은 행인,
  모션블러로 번진 빨간 얼룩. 게이트 없음.
- **11000 px 이상**: 거의 전부 **진짜 게이트 모서리** — 구멍이 눌려 붙어서 contour로 안 잡힌
  게이트 프레임의 일부였습니다 (`track_006211`, `g14_003784`, `track_000816` 등).
- **7000~11000 px**: 애매(행인 빨간 모자, 흐릿한 간판). 지시대로 **남겼습니다.**

## 2. 제거 결과

| clip | v2 outer | 제거 | 비율 | 제거 발생 프레임 |
|---|---|---|---|---|
| bg | 0 | 0 | — | 0/40 |
| blur | 94 | 12 | 12.8% | 9/50 |
| g23 | 225 | 4 | 1.8% | 4/120 |
| g14 | 126 | 7 | 5.6% | 7/100 |
| track | 285 | 14 | 4.9% | 13/200 |
| **합계** | **730** | **37** | **5.1%** | **33/510** |

- `gate_outer` 730 → **693**
- `gate_inner` 229 → **229** (변화 없음) → 고아가 된 hole **0개**, 잘못된 `parent` **0개**
- 제거 대상 37개는 `data/review_v3/cells/removeset_0.jpg`, `removeset_1.jpg`에
  **전수** 들어 있습니다. 직접 확인했고, 게이트로 보이는 것은 없었습니다.

누적: outer 794(v1) → 730(v2) → **693(v3)**

## 3. 수정 우선순위 목록 — `data/fix_list_v3.csv` (총 **176행**)

프레임 1개당 1행. 위에서부터 순서대로 작업하면 됩니다.
컬럼: `priority, split, clip, filename, reason, detail, n_outer, n_inner, max_area_frac`

| 우선순위 | 행 수 | 내용 |
|---|---|---|
| **1** | **20** | 직접 검수해서 확인하신 오류 (`user_confirmed_error`) — 전부 valid |
| **2** | **82** | valid 나머지 전부 (`valid_split`) |
| **3** | **74** | train 중 위험 프레임 |

priority 3 내역: `large_outer` 47 / `suspect_wall` 16 / 둘 다 11

- `suspect_wall` — 구멍 없고 `fill_ratio >= 0.80`이며 면적 50,000 px 이상.
  **v2가 알면서 남긴 쇼핑몰 벽의 특징 프로파일**입니다 (`track_023778`, `g23_002539` 류).
- `large_outer` — `gate_outer` 하나가 화면의 **10% 이상**을 차지.
  근접·잘린 게이트라서 폴리곤이 가장 부정확한 구간입니다.

valid 102장은 priority 1+2로 **전부** 포함됩니다 (20 + 82 = 102).

### 지시사항 해석을 적어둡니다

"자동으로 고치지 말고"는 **그 20장을 위한 특수 처리 코드를 넣지 않았다**는 뜻으로 받았습니다.
`filter_objects.py`의 일반 규칙은 전체 프레임에 똑같이 적용했고, 그 결과
20장 중 일부(`blur_004153`, `g23_010570` 등)에서도 작은 빨간 물체가 제거됐습니다.
20장 전부는 priority 1로 그대로 맨 위에 있습니다.
**20장을 필터에서 아예 제외하길 원하시면 말씀해 주세요** — 한 줄로 바꿀 수 있습니다.

## 4. Roboflow v3 업로드 폴더

| split | 이미지 | NULL | annotation | gate_outer | gate_inner |
|---|---|---|---|---|---|
| train | 408 | 108 | 748 | 571 | 177 |
| valid | 102 | 30 | 174 | 122 | 52 |

카테고리 `1=gate_outer, 2=gate_inner`, segmentation은 **폴리곤**, NULL 이미지도 `images`에 포함.

## 5. 의심 비율 변화 (참고)

| clip | v1 | v2 | v3 |
|---|---|---|---|
| bg | 47.5% | 47.5% | 47.5% |
| blur | 52.0% | 52.0% | **42.0%** |
| g23 | 39.2% | 35.8% | **35.0%** |
| g14 | 44.0% | 44.0% | **40.0%** |
| track | 44.5% | 43.5% | **40.0%** |

high 플래그 290 → 272 → **242**. `outer_no_inner` 135 → 112 → **75**.

`no_detection`은 반대로 조금 늘었습니다(86 → 91 → **98**).
작은 빨간 물체만 있던 프레임에서 그것을 지우면 그 프레임은 NULL이 되기 때문이고,
**의도한 동작입니다** — 그런 프레임은 "게이트 없음"을 가르치는 음성 샘플이 맞습니다.
NULL 이미지가 train 102 → 108, valid 29 → 30으로 늘어난 것이 같은 현상입니다.

## 6. 추정/가정

| # | 추정 | 근거 | 위험 |
|---|---|---|---|
| 1 | `max_area` 7000 | 11000 이상은 전수 확인 결과 게이트 모서리 | 7k~11k 쓰레기 생존 |
| 2 | `max_aspect` 3.0 | 먼 게이트 막대는 가는 스틱 | — |
| 3 | `min_fill` 0.55 (추가 조건) | 두 집단 0.39 / 0.60 사이 빈 구간 | — |
| 4 | `suspect_wall` = fill≥0.80 & area≥50k | v2가 남긴 벽의 프로파일 | 벽 아닌 근접 게이트도 포함 |
| 5 | `large_outer` = 화면 10% 이상 | train 분포 p90 | — |
| 6 | 확인하신 20장에도 일반 필터 적용 | 3절 참고 | 원하시면 제외 가능 |
