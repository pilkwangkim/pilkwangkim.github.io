---
title: "BirdCLEF 2026: OOF로 종별 가중치를 정하고 순위로 PCEN 보정 구간 고르기"
date: 2026-05-30 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, birdclef-2026, audio-classification, ensemble, oof, pcen, sidecar, taxonomy]
math: true
pin: false
topic: birdclef-2026
lang: ko
translation_key: birdclef-2026-eos9-pcen
image:
  path: /assets/img/posts/2026-05-30-birdclef-eos-oof-gated-pcen/fig-02-oof-gate.svg
  alt: "OOF 검증 결과와 mask, class gate, movement budget에 따라 sidecar가 anchor의 순위를 보정하는 과정"
  hide_caption: true
  fit: contain
  width: 1600
  height: 900
interactive_labs: [birdclef]
---

# BirdCLEF 2026: OOF로 종별 가중치를 정하고 순위로 PCEN 보정 구간 고르기
{: id="birdclef-2026-eos9-anchor-먼저--oof-gated-pcen-보정은-그-다음" }

대회<br>
[BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026)

Kaggle notebook<br>
[BirdCLEF 2026: EoS9 + OOF-Gated PCEN](https://www.kaggle.com/code/pilkwang/birdclef-2026-eos-oof-gated-pcen)

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-30-birdclef-eos-oof-gated-pcen/cover.png" alt="BirdCLEF 2026 EoS9 and OOF-gated PCEN cover" width="88%">
</p>

BirdCLEF 2026의 제출 파일에서 `row_id` 하나는 soundscape의 짧은 시간 구간을, 각 예측 열은 종이나 분류군 하나를 가리킵니다. 한 종에 대해 두 구간의 점수가 비슷하면 작은 보정으로도 순위가 바뀝니다.

가령 어떤 새의 울음소리가 희미하게 들리는 구간보다 아예 들리지 않는 구간에 더 높은 점수를 줬다고 합시다. 그 소리를 잘 잡는 보조 모델이 있다면 두 구간의 순위를 바로잡을 수 있습니다. 하지만 다른 종에서는 기존 모델이 이미 순서를 잘 맞혔을 수도 있습니다. 보조 모델의 예측은 어느 종의 어느 구간에 반영하는 게 좋을까요?

> EoS9 계열 모델의 예측을 기준(anchor)으로 고정합니다. Out-of-fold(OOF) 검증에서 보조 모델이 도움이 된 class를 고른 다음, 각 구간에서 mask를 통과한 예측값만 보정합니다.

제출 파일을 만드는 과정은 세 단계로 나뉩니다.

| 단계 | 역할 |
|---|---|
| **Anchor** | 공개 EoS9 계열의 3-branch ensemble을 기본 예측에 사용합니다. |
| **Taxonomy smoothing** | 분류상 가까운 종들의 예측값을 조금씩 반영합니다. |
| **Sidecar correction** | Mask와 OOF class weight로 BirdNET과 PCEN/ConvNeXt의 예측을 반영할 위치와 비중을 정하고, movement budget으로 순위 변화의 폭을 제한합니다. |

실제로 사용한 설정은 다음과 같습니다.

| 항목 | 값 |
|---|---|
| `RUN_MODE` | `eos9_tax` |
| Anchor weights | `0.012` yukiZ, `0.021` PowerOptimization PSSM, `0.967` PowerOptimization EoS9 |
| Main rank blend | `0.600` ProtoSSM rank + `0.400` SED rank |
| Taxonomy smoothing | genus `0.15`, class `0.05` |
| BirdNET sidecar | enabled, public dry-run에서는 row ID mismatch 시 anchor 유지 |
| PCEN sidecar | enabled, `exp002b_5s`, fold `[0]`, OOF gate enabled |
| Final dry-run result | `3` rows, `235` columns, finite probabilities in `[0.461531, 0.529922]` |

먼저 anchor를 만들고 필요한 부분만 보정합니다. 제출 형식은 매번 확인합니다.

```text
anchor first, correction second, validation always
```

## **1. 제출 pipeline**
{: id="1-제출-파이프라인" }

기본 anchor는 세 branch의 가중 평균입니다.

$$
p_{\text{anchor raw}}
=
w_y p_{\text{yukiZ}}
+
w_p p_{\text{PSSM}}
+
w_s p_{\text{EoS9}}
$$

가중치는 다음과 같습니다.

$$
(w_y, w_p, w_s) = (0.012,\ 0.021,\ 0.967)
$$

가중치가 가장 큰 branch는 EoS9 / PowerOptimization 계열입니다. 이 branch에서는 ProtoSSM과 distilled SED가 예측한 확률을 각각 class별 순위로 바꾼 뒤 섞습니다.

$$
z
=
0.60 \cdot R(p_{\text{ProtoSSM}})
+
0.40 \cdot R(p_{\text{SED}})
$$

여기서 $R(\cdot)$는 class별 percentile rank입니다. 한 class를 고정하고 여러 시간 구간의 예측값을 비교해 각 구간의 상대적 위치를 구합니다. 모델마다 calibration이 다르더라도 이 변환을 거치면 같은 척도로 비교할 수 있습니다. 그런 다음 한 구간 안에서 class별 순위 값을 비교해 상위 후보를 찾습니다.

```text
각 branch가 이 row에서 어떤 class를 상대적으로 위에 올려두는가?
```

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-30-birdclef-eos-oof-gated-pcen/fig-01-pipeline.svg" alt="EoS9 anchor를 만든 뒤 조건을 통과한 예측만 sidecar로 보정하는 순서" width="90%">
</p>

Direct blend에 taxonomy smoothing을 적용한 뒤 `submission.csv`를 먼저 저장합니다. 이어서 조건이 맞는 경우에만 sidecar로 순위를 보정합니다.

```text
branch CSVs -> direct anchor -> taxonomy smoothing -> submission_before_all_sidecars.csv
            -> optional sidecars -> final submission.csv
```

이렇게 저장해 둔 anchor가 비교 기준입니다. Sidecar는 일부 구간과 class의 순위 값만 조정하는 후처리 모듈입니다.

## **2. Anchor가 기준선이 되는 이유**

EoS9 anchor에는 여러 모델의 예측 외에도 녹음 장소와 시간, 소리가 얼마나 이어지는지에 대한 정보도 반영됩니다. 작은 보조 모델 하나에 이 역할을 모두 맡기기는 어렵습니다.

| Anchor 구성 | 역할 |
|---|---|
| **yukiZ Perch / ProtoSSM / ResidualSSM** | Perch pretrained 모델의 예측을 낮은 비중으로 섞어 다양성을 높입니다. |
| **PowerOptimization PSSM branch** | Karnakbayev PowerOptimization pipeline의 중간 branch입니다. |
| **PowerOptimization EoS9 branch** | 가중치가 가장 큰 branch로, ProtoSSM과 distilled SED의 순위를 섞습니다. |
| **Ecological priors** | 녹음 장소와 시간, test prior를 이용해 해당 환경에 나타날 법한 분류군의 순위를 보정합니다. |
| **Temporal smoothing and continuity gates** | 한 window에서만 예측값이 튀는 현상을 줄이고 soundscape의 연속성을 반영합니다. |
| **Rank-aware scaling** | 녹음 파일 전체에서 신뢰도가 높은 class의 점수를 추가로 조정합니다. |

Branch별 가중치와 출력 파일은 branch registry에서 한눈에 확인할 수 있습니다.

| Branch | Weight | Output File | 역할 |
|---|---:|---|---|
| `yukiZ_Perch_ProtoSSM_ResSSM` | `0.012` | `subm_yukiz_perch_proto_res.csv` | 작은 pretrained diversity |
| `Karnakbayev_PowerOptimization_PSSM` | `0.021` | `subm_karnakbayev_poweropt_pssm.csv` | 중간 PSSM side branch |
| `Karnakbayev_PowerOptimization_EoS9` | `0.967` | `subm_karnakbayev_poweropt_sz2.csv` | dominant EoS9 rank branch |

<details markdown="1">
<summary>코드: notebook 상단 control weight</summary>

```python
RUN_MODE = "eos9_tax"

if RUN_MODE == "eos9_tax":
    YUKIZ_BLEND_WEIGHT = 0.012
    POWEROPT_PSSM_BLEND_WEIGHT = 0.021
    POWEROPT_SZ2_BLEND_WEIGHT = 0.967
elif RUN_MODE == "eos9_no_pssm":
    YUKIZ_BLEND_WEIGHT = 0.012
    POWEROPT_PSSM_BLEND_WEIGHT = 0.0
    POWEROPT_SZ2_BLEND_WEIGHT = 0.988
elif RUN_MODE == "poweropt_eos9_only":
    YUKIZ_BLEND_WEIGHT = 0.0
    POWEROPT_PSSM_BLEND_WEIGHT = 0.0
    POWEROPT_SZ2_BLEND_WEIGHT = 1.0

PROTO_RANK_WEIGHT = 0.600
SED_RANK_WEIGHT = 1.0 - PROTO_RANK_WEIGHT

assert abs(
    YUKIZ_BLEND_WEIGHT
    + POWEROPT_PSSM_BLEND_WEIGHT
    + POWEROPT_SZ2_BLEND_WEIGHT
    - 1.0
) < 1e-9
assert abs((PROTO_RANK_WEIGHT + SED_RANK_WEIGHT) - 1.0) < 1e-9
```

</details>

점수에 영향을 주는 가중치를 코드 상단에 모아 두었습니다. 가중치를 바꾸고 나면 assert로 합이 1인지 확인합니다.

## **3. Taxonomy Smoothing**

BirdCLEF의 label은 서로 독립적이지 않습니다. 같은 genus나 class에 속한 종들 중에는 서식 환경이 비슷하거나 울음소리만으로 구별하기 어려운 경우가 있습니다. 그래서 anchor가 이미 class별 순위를 잘 매기더라도 분류상 가까운 종의 예측값을 조금 반영하면 도움이 될 수 있습니다.

Genus group $g$에 대해서는 다음 보정을 적용합니다.

$$
p_c
\leftarrow
(1 - \alpha_g)p_c
+
\alpha_g
\operatorname{mean}_{j \in g}(p_j)
$$

더 넓은 class group $k$에 대해서도 같은 방식으로 약하게 보정합니다.

$$
p_c
\leftarrow
(1 - \alpha_k)p_c
+
\alpha_k
\operatorname{mean}_{j \in k}(p_j)
$$

실제 사용한 값은 다음과 같습니다.

$$
\alpha_g = 0.15,
\qquad
\alpha_k = 0.05
$$

Dry run에서 `taxonomy.csv`를 기준으로 묶어 보니, 여러 종이 속한 genus가 `29`개, 여러 label이 속한 class가 `4`개였습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-30-birdclef-eos-oof-gated-pcen/fig-03-taxonomy.svg" alt="같은 genus와 class에 속한 label 사이에서 예측값을 일부 공유하는 taxonomy smoothing" width="90%">
</p>

여기서 class는 생물 분류상의 강(綱)을 뜻합니다. 제출 파일에서 예측 열 하나를 가리키는 class와 구분해야 합니다. 이 단계에서는 anchor의 예측값을 대부분 유지하면서 분류상 가까운 label의 정보만 조금씩 반영합니다.

```text
anchor score는 대부분 유지한다.
관련 label끼리 약하게 정보를 나눈다.
최종 schema와 probability range는 다시 검증한다.
```

<details markdown="1">
<summary>코드: taxonomy smoothing</summary>

```python
def f_TAX_SMOOTHING_POSTPROC(f_direct=direct, genus_alpha=None, class_alpha=None):
    submission = f_direct()
    genus_alpha = TAX_GENUS_ALPHA if genus_alpha is None else float(genus_alpha)
    class_alpha = TAX_CLASS_ALPHA if class_alpha is None else float(class_alpha)

    taxonomy_path = _find_taxonomy_path_for_smoothing()
    if taxonomy_path is None:
        msg = "taxonomy.csv not found; TAX_SMOOTHING cannot be applied"
        if globals().get("TAX_SMOOTHING_REQUIRE", True):
            raise FileNotFoundError(msg)
        submission.index.name = "row_id"
        return submission

    tax = pd.read_csv(taxonomy_path)
    species_to_genus = {}
    species_to_class = {}
    for _, row in tax.iterrows():
        label = str(row.get("primary_label", ""))
        sci = str(row.get("scientific_name", ""))
        class_name = str(row.get("class_name", ""))
        genus = sci.split(" ")[0] if " " in sci else sci
        if label:
            species_to_genus[label] = genus
            species_to_class[label] = class_name

    cols = list(submission.columns)
    genus_groups = {}
    class_groups = {}
    for col in cols:
        genus = species_to_genus.get(col, col)
        class_name = species_to_class.get(col, "")
        genus_groups.setdefault(genus, []).append(col)
        if class_name:
            class_groups.setdefault(class_name, []).append(col)

    multi_genus = {k: v for k, v in genus_groups.items() if len(v) > 1}
    multi_class = {k: v for k, v in class_groups.items() if len(v) > 1}

    probs = submission.to_numpy(dtype=np.float32, copy=True)
    col_to_idx = {col: i for i, col in enumerate(cols)}

    for members in multi_genus.values():
        idx = [col_to_idx[m] for m in members]
        group_mean = probs[:, idx].mean(axis=1, keepdims=True)
        probs[:, idx] = (1.0 - genus_alpha) * probs[:, idx] + genus_alpha * group_mean

    for members in multi_class.values():
        idx = [col_to_idx[m] for m in members]
        group_mean = probs[:, idx].mean(axis=1, keepdims=True)
        probs[:, idx] = (1.0 - class_alpha) * probs[:, idx] + class_alpha * group_mean

    probs = np.clip(probs, 0.0, 1.0)
    return pd.DataFrame(probs, index=submission.index, columns=submission.columns)
```

</details>

## **4. Sidecar는 새 Anchor가 아니라 국소 보정입니다**

이번에 사용한 sidecar는 두 가지입니다.

| Sidecar | 상태 | 사용 목적 |
|---|---|---|
| **BirdNET v2.4** | enabled | BirdNET이 인식할 수 있는 Aves label의 순위를 소폭 조정 |
| **PCEN/ConvNeXt exp002b** | enabled | OOF에서 효과를 확인한 class에 한해 약한 오디오 신호 보완 |

공통 수식은 다음과 같습니다.

$$
A = R(p_{\text{anchor}}), \qquad
S = R(p_{\text{sidecar}})
$$

$$
B = A + W_{\text{class}} \cdot M \cdot (S - A)
$$

각 기호의 의미는 다음과 같습니다.

| 기호 | 의미 |
|---|---|
| $A$ | taxonomy smoothing 이후 anchor rank |
| $S$ | sidecar rank |
| $M$ | 보정할 수 있는 셀을 표시하는 boolean mask |
| $W_{\text{class}}$ | scalar 또는 class-wise correction weight |
| $B$ | 보정된 rank table |

Mask가 꺼져 있거나 해당 class의 가중치가 0이면 보정값은 anchor와 같습니다. 두 조건을 모두 통과한 셀만 sidecar 쪽으로 움직입니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-05-30-birdclef-eos-oof-gated-pcen/fig-02-oof-gate.svg" alt="OOF에서 class별로 구한 가중치와 구간별 mask로 보정 대상을 고르는 과정" width="90%">
</p>

보정을 적용하기 전에 다음 조건을 확인합니다.

| Guard | 목적 |
|---|---|
| **Top-k mask** | 각 시간 구간에서 anchor 또는 sidecar의 상위권에 든 class를 후보로 고릅니다. |
| **Anchor threshold `tau`** | Sidecar에서만 상위권에 든 class는 anchor의 순위 값도 이 기준 이상이어야 합니다. |
| **OOF class gate** | Offline replay에서 anchor의 성능을 높인 class에만 보정을 허용합니다. |
| **Movement budget `D`** | Anchor 대비 순위 변화량의 절댓값을 전체 셀에서 평균해 상한을 적용합니다. |
| **Top-3 / top-10 overlap** | 보정 전후에 상위권 구성이 지나치게 바뀌지 않는지 확인합니다. |
| **Schema validation** | 행 순서와 class 열이 맞는지, 예측값이 모두 유한하고 `[0, 1]` 범위에 있는지 확인합니다. |

Perturbation budget은 아래의 평균 절대 변화량에 적용합니다. 보정하지 않은 셀도 평균에 포함됩니다.

$$
D = \operatorname{mean}\left(\left|B - A\right|\right)
$$

예를 들어 한 셀에서 anchor의 순위 값이 0.60, sidecar가 0.90이고 적용할 가중치가 0.02라고 합시다. Mask를 통과하면 0.60 + 0.02 × (0.90 − 0.60) = 0.606이 됩니다. 전체 셀 중 10%만 이만큼 바뀌고 나머지는 그대로라면 평균 절대 변화량은 0.10 × 0.006 = 0.0006입니다. 한 셀의 변화량 0.006이 아래의 예산 0.004보다 커도 전체 평균은 한도 안에 있습니다.

이번 PCEN sidecar 설정은 다음과 같습니다.

| Knob | Value |
|---|---:|
| `SIDECAR_EXP002_VARIANT` | `exp002b_5s` |
| `SIDECAR_EXP002_FOLDS` | `[0]` |
| `SIDECAR_EXP002_GATE_MAX_WEIGHT` | `0.030` (OOF gate 사용 시 class별 상한) |
| `SIDECAR_EXP002_WEIGHT_CAP` | `0.030` (class별 가중치가 없을 때만 적용) |
| `SIDECAR_EXP002_D_BUDGET` | `0.004` |
| `SIDECAR_EXP002_ANCHOR_TOPK` | `48` |
| `SIDECAR_EXP002_SIDE_TOPK` | `32` |
| `SIDECAR_EXP002_TAU` | `0.55` |
| `SIDECAR_EXP002_GATE_CSV` | `exp002b_oof_gate.csv` |
| `SIDECAR_EXP002_USE_OOF_GATE` | `True` |

Notebook 밖에서 OOF artifact를 replay해 gate CSV를 만듭니다. Class $c$별로 다음 값을 계산합니다.

$$
\Delta_c(w)
=
\operatorname{AUC}_c\left(A + wM(S-A)\right)
-
\operatorname{AUC}_c(A)
$$

Shrinkage를 적용한 뒤에도 masked blend의 개선 폭이 일관되게 양수인 class에만 보정을 허용합니다. 나머지 class는 `gate_weight = 0`이므로 anchor 순위를 그대로 유지합니다.

<details markdown="1">
<summary>코드: PCEN OOF gate weight 로딩</summary>

```python
def _load_exp002_gate_weights(asset_root, class_cols):
    if not SIDECAR_EXP002_USE_OOF_GATE:
        return None
    gate_path = Path(asset_root) / str(SIDECAR_EXP002_GATE_CSV)
    if not gate_path.exists():
        if SIDECAR_EXP002_GATE_REQUIRE_FILE:
            raise FileNotFoundError(f"{SIDECAR_EXP002_LABEL} OOF gate CSV not found")
        return None

    gate = pd.read_csv(gate_path)
    assert "primary_label" in gate.columns
    assert "gate_weight" in gate.columns
    assert gate["primary_label"].is_unique

    weight_map = dict(zip(gate["primary_label"], gate["gate_weight"]))
    weights = np.array(
        [float(weight_map.get(str(col), 0.0)) for col in class_cols],
        dtype=np.float32,
    )
    weights = np.clip(weights, 0.0, float(SIDECAR_EXP002_GATE_MAX_WEIGHT))
    assert np.isfinite(weights).all()

    enabled_count = int((weights > 0).sum())
    if SIDECAR_EXP002_REQUIRE and enabled_count == 0:
        raise ValueError(f"{SIDECAR_EXP002_LABEL} OOF gate has zero enabled classes")
    return weights
```

</details>

{% include interactive/article-lab.html id="birdclef-gated-ranks" %}

## **5. PCEN/ConvNeXt Correction Logic**

PCEN sidecar에는 log-mel / PCEN을 입력으로 받는 ConvNeXt를 사용합니다. 이번에 선택한 `exp002b_5s`의 주요 설정은 다음과 같습니다.

| Asset Field | Value |
|---|---:|
| context seconds | `5.0` |
| target seconds | `5.0` |
| image time | `256` |
| timeout | `600` seconds |
| requested folds | `[0]` |

Anchor는 주로 Perch, ProtoSSM, distilled SED와 prior correction, rank scaling에 의존합니다. PCEN sidecar는 이와 다른 방식으로 소리를 분석하므로, 신호가 약해 anchor가 낮은 순위를 매긴 일부 class에서 도움이 될 수 있습니다.

PCEN이 어떤 종의 울음소리를 잘 잡는다고 해서 모든 종에서 도움이 되지는 않습니다. 아래처럼 같은 비율로 섞으면 anchor가 이미 순위를 잘 맞힌 종까지 영향을 받습니다. 점수가 비슷한 두 구간은 조금만 보정해도 순위가 뒤집힐 수 있습니다.

```text
p_final = 0.97 * p_anchor + 0.03 * p_pcen
```

대신 class별로 가중치를 정하고, 보정할 구간만 골라 순위를 조정합니다. 이를 masked rank correction이라고 합니다.

<details markdown="1">
<summary>PCEN masked rank blend 코드 발췌</summary>

아래 코드는 보정 계산을 발췌한 것입니다. 보정 대상 비율(active)을 구하는 부분과 최종 반환 과정은 생략했습니다.

```python
def _exp002_masked_rank_blend(anchor_df, side_df, class_weights=None):
    assert anchor_df.index.equals(side_df.index)
    assert anchor_df.columns.equals(side_df.columns)

    A = _exp002_rank_cols(anchor_df).to_numpy(np.float32)
    S = _exp002_rank_cols(side_df).to_numpy(np.float32)
    mask = _exp002_topk_mask(A, SIDECAR_EXP002_ANCHOR_TOPK) | (
        _exp002_topk_mask(S, SIDECAR_EXP002_SIDE_TOPK)
        & (A >= float(SIDECAR_EXP002_TAU))
    )

    if class_weights is None:
        E = float(np.mean(mask * np.abs(S - A)))
        w_budget = 0.0 if E <= 1e-12 else float(SIDECAR_EXP002_D_BUDGET) / E
        w = min(float(SIDECAR_EXP002_WEIGHT_CAP), w_budget)
        B = A.copy()
        if mask.any() and w > 0:
            B[mask] = A[mask] + w * (S[mask] - A[mask])
    else:
        W = np.clip(class_weights, 0.0, float(SIDECAR_EXP002_GATE_MAX_WEIGHT))
        WW = np.broadcast_to(W[None, :], A.shape)
        B0 = A.copy()
        if mask.any() and W.max() > 0:
            B0[mask] = A[mask] + WW[mask] * (S[mask] - A[mask])
        D0 = float(np.mean(np.abs(B0 - A)))
        if D0 > float(SIDECAR_EXP002_D_BUDGET) and D0 > 1e-12:
            W = W * (float(SIDECAR_EXP002_D_BUDGET) / D0)

        WW = np.broadcast_to(W[None, :], A.shape)
        B = A.copy()
        if mask.any() and W.max() > 0:
            B[mask] = A[mask] + WW[mask] * (S[mask] - A[mask])

    D = float(np.mean(np.abs(B - A)))
    top3 = _exp002_topk_overlap(A, B, 3)
    top10 = _exp002_topk_overlap(A, B, 10)
    ok = (
        D > 0.0
        and active <= float(SIDECAR_EXP002_MAX_ACTIVE_FRACTION)
        and top3 >= float(SIDECAR_EXP002_MIN_TOP3_OVERLAP)
        and top10 >= float(SIDECAR_EXP002_MIN_TOP10_OVERLAP)
    )
```

</details>

OOF gate는 class별 가중치를 정합니다. 같은 class에서도 구간마다 예측이 다르므로 어느 구간을 실제로 바꿀지는 mask가 결정합니다.

> 보조 모델이 해당 class에서 anchor의 성능을 높였다는 근거가 있을 때만 순위를 보정합니다.

전체 예측에 같은 비율로 blend를 적용하려면 sidecar의 calibration이 전반적으로 잘 맞아야 합니다. OOF-gated masked rank correction은 한 class에 도움이 된 sidecar가 다른 class에서는 오히려 성능을 떨어뜨릴 수 있다는 점을 반영합니다.

## **6. BirdNET Sidecar**

BirdNET의 예측은 이 모델이 인식할 수 있는 조류 label에만 반영합니다.

| Group | Weight Cap |
|---|---:|
| BirdNET이 지원하고 Perch mapping이 있는 Aves class | `0.015` |
| BirdNET이 지원하지만 Perch 예측이 약하거나 mapping이 없는 Aves class | `0.060` |
| non-bird classes | `0.000` |

의도는 다음과 같습니다.

```text
BirdNET이 직접 다룰 수 있는 조류 label에서만 사용한다.
Anchor의 직접 mapping이 약한 곳에서는 조금 더 큰 목소리를 준다.
Non-bird taxa는 anchor 그대로 둔다.
```

Public dry-run에서는 이 branch가 최종 제출을 바꾸지 않았습니다.

```text
BirdNET row_id mismatch; keeping anchor submission. missing=3, extra=12
BirdNET sidecar elapsed: 2.1s
```

행이 어긋난 상태에서 보정하면 다른 구간의 예측값을 바꿀 수 있습니다. 그래서 이때는 anchor를 그대로 둡니다.

## **7. Public Dry-Run 동작**

Public 환경에서는 hidden test soundscape를 불러올 수 없습니다. 이때 dry run 결과는 다음과 같습니다.

| Stage | Dry-Run Result |
|---|---|
| yukiZ branch | Dry run용 행에서 예측한 뒤 `sample_submission.csv`의 순서에 맞춥니다. |
| PowerOptimization PSSM branch | 진단 결과와 중간 CSV를 저장합니다. |
| PowerOptimization EoS9 branch | Anchor에서 비중이 가장 큰 branch의 결과를 CSV로 저장합니다. |
| taxonomy smoothing | `taxonomy.csv`를 이용해 정상적으로 보정합니다. |
| BirdNET sidecar | Anchor와 row ID가 달라 보정을 건너뜁니다. |
| PCEN sidecar | `test_soundscapes/*.ogg` 파일이 없어 보정을 건너뜁니다. |
| final output | Taxonomy smoothing을 적용한 anchor를 그대로 사용합니다. |

Notebook에 기록된 결과도 이를 보여 줍니다.

```text
Wrote submission.csv: rows=3, cols=235, min=0.461531, max=0.529922
final_D_vs_base_anchor: 0.0
final_top3_overlap_vs_base: 1.0
final_top10_overlap_vs_base: 1.0
```

Preview에서 순위 변화가 0인 이유는 public dry run에 보정할 soundscape가 없었기 때문입니다. 이 결과만으로 hidden test에서의 효과를 판단할 수는 없습니다. 실제 test run에서는 asset, row ID, class 열, OOF gate, 순위 변화량을 모두 확인한 뒤 조건을 만족할 때만 sidecar 보정을 반영합니다.

## **8. 최종 제출 Writer와 안전 장치**

모델이 예측을 잘해도 `submission.csv`의 schema가 맞지 않으면 제출에 실패할 수 있습니다.

| 실패 유형 | 예시 |
|---|---|
| row mismatch | Sidecar가 출력한 `row_id` 집합이 anchor와 다릅니다. |
| column mismatch | 모델이 출력한 class 순서가 `sample_submission.csv`와 다릅니다. |
| duplicate rows | merge 뒤 `row_id`가 중복됩니다. |
| invalid values | NaN, inf, `[0, 1]` 밖의 값이 생깁니다. |
| index leakage | `Unnamed: 0` column이 들어갑니다. |

그래서 파일을 저장한 뒤 다시 읽어 제출 형식을 확인합니다.

<details markdown="1">
<summary>코드: 최종 submission writer</summary>

```python
def _align_to_sample_submission_if_possible(df):
    sample_path = _find_sample_submission_path()
    if sample_path is None:
        return df
    sample = pd.read_csv(sample_path)
    assert "row_id" in sample.columns
    assert sample["row_id"].is_unique
    sample_cols = sample.columns.tolist()
    missing_cols = [c for c in sample_cols if c not in df.columns]
    assert not missing_cols

    final_ids = set(df["row_id"])
    sample_ids = set(sample["row_id"])
    if final_ids == sample_ids:
        aligned = (
            df.set_index("row_id")
              .loc[sample["row_id"], sample_cols[1:]]
              .reset_index()
        )
        aligned.columns = sample_cols
        return aligned
    raise AssertionError("final row_id set differs from sample_submission")


def write_final_submission(pred, path="submission.csv"):
    df = _as_explicit_submission_table(pred)
    df = _align_to_sample_submission_if_possible(df)
    prob_cols = [c for c in df.columns if c != "row_id"]
    values = df[prob_cols].to_numpy(dtype=np.float32)
    assert np.isfinite(values).all()
    assert values.min() >= 0.0 and values.max() <= 1.0
    df.to_csv(path, index=False)

    check = pd.read_csv(path)
    assert check.columns.tolist() == df.columns.tolist()
    assert len(check) == len(df)
    assert check["row_id"].is_unique
    return df
```

</details>

BirdNET, PCEN, taxonomy smoothing, branch alignment 중 어느 단계에서든 schema가 어긋날 수 있습니다. 이때는 anchor를 유지하거나 오류를 명시하고 실행을 중단합니다.

## **9. Output을 읽는 법**

Inference log가 길어도 다음 요약 항목을 보면 실제로 어떤 보정이 적용됐는지 알 수 있습니다.

| Output | 해석 |
|---|---|
| Active model list | 어떤 anchor branch가 실제로 기여하는지 확인합니다. |
| Weight table | outer blend weight 합이 1인지 확인합니다. |
| Sidecar overview | BirdNET과 PCEN이 active인지, 어떤 gate와 budget을 쓰는지 확인합니다. |
| Taxonomy smoothing printout | `taxonomy.csv`, genus group, class group, alpha 값을 확인합니다. |
| Branch diagnostics | row count, class count, min/max probability, duplicate row를 확인합니다. |
| Final preview | 모든 correction 이후 실제 `submission.csv`를 보여줍니다. |
| Final delta summary | 최종 rank가 pre-sidecar anchor에서 얼마나 움직였는지 확인합니다. |

Public dry run에서의 핵심 흐름은 다음과 같습니다.

```text
Anchor branches run -> taxonomy smoothing applies -> sidecars cannot match dry-run inputs -> final remains anchor.
```

Public notebook은 이렇게 같은 결과를 재현할 수 있습니다. Hidden test에서는 실제 soundscape가 있을 때만 sidecar를 적용합니다.

## **10. 구조가 주는 장점**

세 단계의 역할을 나눠 두면 점수가 바뀌었을 때 어느 단계에서 차이가 났는지 확인하기 쉽습니다.

| 책임 | 구현 방식 |
|---|---|
| 공개 anchor의 강점 유지 | EoS9를 control path로 유지합니다. |
| 생물학적 prior 추가 | direct blend 이후 taxonomy smoothing을 적용합니다. |
| 새 모델의 안전한 사용 | sidecar를 전체 blend가 아니라 masked correction으로 둡니다. |
| 과도한 순위 변동 방지 | `D`로 변화량을 제한하고 top-k overlap을 확인합니다. |
| offline evidence 사용 | class-wise OOF gate weight를 사용합니다. |
| 제출 형식 보호 | final writer에서 schema와 range를 확인합니다. |

Anchor를 고정해 두면 PCEN sidecar를 적용한 뒤 점수가 얼마나 달라졌는지 분리해서 볼 수 있습니다. 점수가 떨어졌다면 보정한 셀이 너무 많았는지, 순위를 너무 크게 바꿨는지, OOF gate가 느슨했는지, 행 순서가 어긋났는지 차례로 확인할 수 있습니다.

전체 구조를 한 줄로 쓰면 다음과 같습니다.

```text
fixed anchor
    + controlled taxonomy prior
    + class gate를 통과한 sidecar correction
    + strict final validation
```

## **11. 참고 notebook**
{: id="11-참고-노트북" }

| Reference | 여기서의 역할 |
|---|---|
| [F.A.Nina, birdclef-2026-eos-9](https://www.kaggle.com/code/nina2025/birdclef-2026-eos-9) | primary EoS9 anchor structure |
| [Karnakbayev Artur, power-optimization](https://www.kaggle.com/code/karnakbaevarthur/power-optimization) | PowerOptimization branch and validation style |
| [yukiZ, Perch + ProtoSSM + ResSSM](https://www.kaggle.com/code/hideyukizushi/bird26-reproduce-perch-protossm-resssm-inf-train/notebook) | low-weight pretrained diversity branch |
| [Tucker Arrants, BC2026 Distilled SED](https://www.kaggle.com/code/tuckerarrants/bc2026-distilled-sed) | distilled SED ONNX branch |
| custom `exp002` / `exp002b` assets | optional PCEN/log-mel ConvNeXt sidecars |

## **12. 이 구조가 세우는 원칙**

BirdCLEF처럼 class가 많은 multilabel audio 대회에서는 새 모델을 추가할 때 그 예측을 어느 범위까지 반영할지 먼저 정해야 합니다.

이번 제출에는 다음 원칙을 적용했습니다.

1. EoS9 계열의 예측을 anchor로 고정합니다.
2. Taxonomy smoothing으로 분류학적 관계를 나타내는 biological prior를 약하게 반영합니다.
3. 보조 모델은 일부 순위만 보정하는 데 사용합니다.
4. OOF에서 효과를 확인한 class에만 보정을 허용합니다.
5. 최종 파일에서 행과 열의 순서, 값의 유한성과 범위, 중복 행을 확인합니다.

PCEN/ConvNeXt와 BirdNET 모두 mask, class gate, perturbation budget 조건을 만족해야 예측에 반영됩니다.

결국 보조 모델을 평가할 때는 두 가지를 함께 봐야 합니다.

> 어떤 class에서 도움이 됐는지 확인하고, 그 class에서도 어느 시간 구간을 보정할지 따로 정합니다.
