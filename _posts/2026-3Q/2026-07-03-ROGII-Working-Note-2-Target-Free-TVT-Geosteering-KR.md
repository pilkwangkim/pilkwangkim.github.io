---
title: "ROGII Working Note (2편): Target-Free TVT Geosteering의 오차 해부"
date: 2026-07-03 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, rogii, error-anatomy, geosteering, stratigraphy, target-free-alignment, tvt, working-note]
math: true
interactive_labs: [rogii]
pin: false
topic: rogii
lang: ko
translation_key: rogii-error-anatomy
series: rogii
series_order: 2
image:
  path: /assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-06-error-anatomy.png
  alt: "숨겨진 구간의 TVT 오차를 datum 편차, 지층 mode의 불확실성, shape와 slope 오차로 나눈 그림"
  hide_caption: true
  fit: contain
  width: 1672
  height: 941
---

# ROGII Working Note (2편): Target-Free TVT Geosteering의 오차 해부

Series 1 읽기:

- [ROGII: Target-Free 지층 대비와 data leakage를 막는 TVT 복원 설계 (KR)](https://pilkwangkim.github.io/posts/ROGII-Target-Free-Stratigraphic-Alignment-for-TVT-KR/)
- [ROGII: Leakage-Controlled TVT Recovery Through Target-Free Stratigraphic Alignment (EN)](https://pilkwangkim.github.io/posts/ROGII-Target-Free-Stratigraphic-Alignment-for-TVT/)

English version:  
[ROGII Working Note (Part 2): Error Anatomy of Target-Free TVT Geosteering](https://pilkwangkim.github.io/posts/ROGII-Working-Note-2-Target-Free-TVT-Geosteering/)

Kaggle 대회:  
[ROGII Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction)

Kaggle Working Note:  
[Working Note: Target-Free TVT Geosteering](https://www.kaggle.com/code/pilkwang/working-note-target-free-tvt-geosteering)

핵심 참고 노트:  
[Georgy Mamarin - Stop reforking: the best GR fit is the wrong depth](https://www.kaggle.com/code/georgymamarin/stop-reforking-the-best-gr-fit-is-the-wrong-depth)

Georgy Mamarin의 notebook을 보고 실험 방향을 바꿨습니다. GR matching cost가 낮아도 엉뚱한 지층 깊이를 고를 수 있다면, 공개 코드를 조금씩 바꿔 다시 제출하는 것보다 오차가 어디서 생기는지 먼저 구분해야 했습니다.

---

## 대회 배경과 지층 좌표 복원
{: id="대회-배경-이것은-깊이-예측이-아니라-지층-좌표-복원이다" }

Kaggle ROGII 대회의 목표는 각 horizontal well의 evaluation zone에서 `TVT`를 예측하는 것입니다. 여기서 `TVT`는 지표면에서 잰 절대 깊이보다는 well이 지층 단면의 어디를 지나는지 나타내는 좌표(stratigraphic position)에 가깝습니다.

실제 geosteering에서도 lateral gamma log를 하나 이상의 typewell과 대조합니다. 필요에 따라 구간을 나누고(segmenting), 구간의 길이를 늘이거나 줄이고(stretching/squeezing), 단층의 영향(faulting)을 고려합니다. 이렇게 보면 각 row에서 TVT를 따로 예측하기보다 horizontal trajectory 전체를 typewell의 좌표계에 맞추는 편이 자연스럽습니다.

수식으로 쓰면 row-wise regression은 다음처럼 보입니다.

$$
\hat T_{w,i}=f(MD_{w,i},X_{w,i},Y_{w,i},Z_{w,i},GR_{w,i}).
$$

하지만 geosteering 관점에서는 먼저 well 단위의 coordinate transform을 생각하는 편이 자연스럽습니다.

$$
s_i=\frac{MD_i-MD_{start}}{MD_{end}-MD_{start}},\qquad
\hat T_w(s_i)=\hat D_w+\hat\phi_w(s_i).
$$

여기서 $\hat D_w$는 지층 내에서 well 전체의 기준 위치를 나타내는 datum이고, $\hat\phi_w$는 tail이 그 기준에서 얼마나 벗어나는지를 나타냅니다. 따라서 **datum, mode, shape를 각각 어떤 근거로 추정할지**가 중요합니다.

행마다 feature를 더 넣어도 well 전체의 기준 위치를 잘못 잡은 오차가 저절로 줄어들지는 않습니다.

---

## 0. Series 1 이후 달라진 점

첫 번째 글에서는 **정답 TVT를 보지 않고 지층 좌표를 맞추는 target-free stratigraphic alignment**로 문제를 정의했습니다. 관측 가능한 값으로 궤적을 추정한 다음 잔차를 보정했습니다.

```text
visible trajectory + GR + typewell + prefix TVT_input
-> target-free pseudo-path
-> residual correction
-> leakage-controlled submission
```

이후 공개 notebook과 토론, refork 실험을 검토하면서 다음 질문이 생겼습니다.

```text
If the target-free framing is correct,
where does the remaining error actually live?
```

관측한 GR 곡선의 봉우리와 골이 typewell의 한 구간에서만 같은 순서로 나타난다면, 그 구간을 찾아 두 곡선을 맞추면 깊이를 짐작할 수 있습니다. 그렇다면 GR 곡선이 더 잘 맞을수록 깊이도 더 정확할까요?

Georgy Mamarin이 지적했듯이 **GR fit이 가장 좋은 깊이가 실제 TVT depth와 다를 수 있습니다.** Gamma-ray curve는 암상을 구분하는 바코드처럼 쓸 수 있지만, 지층에서 비슷한 패턴이 반복되면 여러 깊이에서 잘 맞습니다. 이럴 때는 GR cost의 최솟값 하나를 고르기에 앞서 datum 오차, mode ambiguity, shape error를 구분해야 합니다.

1편의 EDA 결과를 세 가지 오차로 나누면 다음과 같습니다.

| 축 | 질문 | 결론 |
|---|---|---|
| datum | 수평정 tail의 기준 TVT level | 많은 well에서 prefix/heel calibration으로 추정 가능. 잘못 추정하면 MSE가 크게 증가 |
| mode | 둘 이상의 stratigraphic bundle 중 어느 쪽에 속하는지 | GR cost margin만으로 구분하기 어려울 때 posterior mean으로 위험 분산 |
| shape | datum을 맞춘 뒤의 tail slope와 curvature | 두 효과의 상대적 크기는 보정 순서에 따라 달라짐 |

이렇게 나누면 어느 오차는 직접 줄일 수 있고, 어느 오차는 여러 후보에 가중치를 나눠 위험을 줄여야 하는지 판단할 수 있습니다.

---

## 1. Row 단위 회귀의 한계
{: id="1-왜-tabular-regression이-아닌가" }

ROGII의 target은 한 컬럼 `TVT`입니다. 그래서 처음 보면 `MD`, `X`, `Y`, `Z`, `GR` 같은 행별 feature를 넣고 row-wise regressor를 학습하면 될 것처럼 보입니다.

하지만 각 row는 독립 표본이 아닙니다. 하나의 horizontal well을 따라 지나가는 궤적상의 한 지점입니다. 따라서 예측 대상도 행별 숫자 하나라기보다 **hidden tail 전체의 TVT path**에 가깝습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-01-tabular-vs-geosteering.png" alt="Tabular regression versus target-free geosteering" width="94%">
</p>

일반적인 row model은 다음 질문을 풉니다.

$$
\hat T_{w,i}=f(x_{w,i}).
$$

반면 target-free geosteering은 well 단위의 hidden-tail 함수를 추정합니다.

$$
\hat T_w(s)=\hat D_w+\hat\phi_w(s),\qquad s\in[0,1].
$$

여기서 $\hat D_w$는 well별 datum, $\hat\phi_w(s)$는 tail shape입니다. 핵심은 $\hat D_w$와 $\hat\phi_w$를 뒷받침하는 근거가 서로 다르다는 점입니다.

| 구성 | 주로 읽는 근거 |
|---|---|
| datum | prefix `TVT_input`, heel calibration, contact/formation prior |
| mode | GR/typewell likelihood landscape, PF/beam path, competing minima |
| shape | trajectory, `Z`, formation surface, low-order projection, residual model |

실제로 필요한 건 여러 단서를 모아 경로를 추정하는 모델입니다. 각 행의 깊이를 따로 예측하는 모델도 이 과정의 일부로 쓸 수 있습니다.

---

## 2. 정보 경계: 보이는 것과 숨겨진 것

1편에서 정한 leakage boundary는 그대로 적용합니다. 예측 시점에 관측할 수 있는 정보만 사용합니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-02-data-contract.png" alt="ROGII data contract and prediction target" width="94%">
</p>

각 well $w$는 관측 가능한 prefix와 숨겨진 tail로 나뉩니다.

$$
\mathcal P_w=\{i:T^{input}_{w,i}\ \text{is observed}\},\qquad
\mathcal H_w=\{i:T^{input}_{w,i}\ \text{is missing}\}.
$$

제출해야 하는 행은 $\mathcal H_w$에 해당합니다. 추정기가 사용할 수 있는 정보는 다음처럼 쓸 수 있습니다.

$$
\hat T_{w,\mathcal H}
=F\left(
X_{w,\mathcal P\cup\mathcal H},
T^{input}_{w,\mathcal P},
\text{typewell}_w
\right).
$$

여기서 $X$는 `MD/X/Y/Z/GR` 같은 관측 covariate trace입니다. 중요한 점은 full tail의 covariate은 Kaggle input으로 주어져 있으므로 batch setting에서는 사용할 수 있다는 것입니다. 금지되는 것은 hidden target $T_{w,\mathcal H}$ 자체, 또는 그 target에서 파생된 통계량입니다.

이 구분은 실제로 매우 중요합니다.

| 신호 | 사용할 수 있나요? | 이유 |
|---|---:|---|
| full horizontal GR trace | 가능 | test file에 주어진 covariate |
| typewell GR-vs-TVT curve | 가능 | 기준 reference |
| prefix `TVT_input` | 가능 | visible anchor |
| hidden-tail `TVT` | 불가 | target |
| hidden-tail target mean / fitted oracle shape | 불가 | target에서 파생된 통계량 |
| train-side oracle ladder | 분석용 가능 | inference feature가 아니라 ceiling 측정용 |

따라서 이 문제의 좋은 표현은 “future GR을 쓰면 leakage다”가 아닙니다. 더 정확한 표현은 다음입니다.

```text
Use future observed covariates if they are in the test file.
Do not use future target values, or summaries fitted from them.
```

실제 notebook에서는 이 경계를 먼저 코드 수준으로 고정했습니다. 핵심은 `T_input`이 보이는 prefix와 숨겨진 tail을 분리하고, tail target은 평가에만 쓰는 것입니다.

```python
is_prefix = horizontal["TVT_input"].notna()
prefix = horizontal.loc[is_prefix].copy()
tail = horizontal.loc[~is_prefix].copy()

safe_covariates = ["MD", "X", "Y", "Z", "GR"]
X_full = horizontal[safe_covariates]          # allowed: observed trace
T_prefix = prefix["TVT_input"]               # allowed: visible anchor
T_tail_true = tail["TVT"]                    # analysis / validation only
```

위 코드에서 tail의 실제 TVT는 검증에만 씁니다. 이 값을 다른 열과 함께 집계해 feature를 만들면 입력에 이미 정답의 일부가 들어갑니다. 모델이 단순해도 이런 leakage는 생길 수 있습니다.

---

## 3. Well-level EDA에서 드러난 anchor의 한계
{: id="3-well-level-eda-anchor는-강하지만-완전하지-않다" }

Hidden tail이 길면 작은 datum 오차도 여러 행에서 반복됩니다. 그래서 일부 well이 전체 제곱 오차에서 큰 비중을 차지할 수 있습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-03-well-summary.png" alt="Well-level prediction zone anatomy" width="94%">
</p>

constant-anchor baseline은 다음과 같습니다.

$$
\hat T_{w,i}^{const}=T^{input}_{w,L(w)},\qquad i\in\mathcal H_w.
$$

이 단순 baseline은 의외로 강합니다. horizontal well은 목표 지층을 따라가도록 뚫리기 때문에, 많은 well에서 `TVT`가 거의 일정하게 유지됩니다. 하지만 이 baseline은 두 종류의 well에서 크게 깨집니다.

1. tail이 길고 실제 TVT가 서서히 drift하는 well
2. 지층 mode가 하나의 bundle만큼 잘못 잡힌 well

row-wise RMSE는 긴 tail을 가진 well의 지속적인 오차에 특히 민감합니다.

$$
RMSE_{row}
=
\sqrt{
\frac{1}{\sum_w n_w}
\sum_w\sum_{i\in\mathcal H_w}e_{w,i}^2
}.
$$

따라서 “well 수로는 80%가 잘 맞는다”는 말과 “tail 평균의 이동이 MSE에서 큰 비중을 차지한다”는 말은 모순이 아닙니다. 몇 개의 어려운 well이 아주 긴 tail에 걸쳐 큰 offset을 반복하면, squared error mass는 그쪽으로 몰립니다.

---

## 4. GR/typewell matching의 역할과 한계
{: id="4-grtypewell-matching-바코드일-수-있지만-정답-라벨은-아니다" }

GR은 이 대회에서 가장 강력한 target-free signal 중 하나입니다. typewell에는 `TVT -> GR` reference curve가 있고, horizontal well에는 `MD -> GR` trace가 있습니다. 자연스러운 생각은 horizontal GR을 typewell GR에 맞춰서 TVT position을 읽는 것입니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-04-prefix-typewell-alignment.png" alt="Prefix typewell alignment" width="94%">
</p>

prefix에는 실제 `TVT_input`이 있으므로, 다음과 같은 prefix consistency check를 만들 수 있습니다.

$$
C_w(\delta)
=
\left[
\frac{1}{|\mathcal P_w(\delta)|}
\sum_{i\in\mathcal P_w(\delta)}
\left(
GR^h_{w,i}
-
GR^{tw}_w(T^{input}_{w,i}+\delta)
\right)^2
\right]^{1/2}.
$$

$\mathcal P_w(\delta)$에는 이동 후에도 typewell 범위에 들고 두 GR 값이 모두 있는 prefix 행만 넣습니다. 실제 notebook은 극단값의 영향을 줄이기 위해 위 식의 차이를 −75에서 75 사이로 제한한 뒤 제곱합니다.

만약 $\delta=0$ 근처에서 cost가 낮으면, prefix GR이 typewell reference와 잘 맞는다는 뜻입니다. 하지만 문제는 여기서 끝나지 않습니다. cost landscape가 multimodal할 수 있기 때문입니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-05-prefix-gr-shift-landscape.png" alt="Prefix GR shift landscape" width="94%">
</p>

위치가 알려진 prefix에서 기준 이동량은 $\delta=0$입니다. 실제로 773개 well 중 752개는 최적 이동량이 0에서 2 ft 이내였고, 5 ft를 넘은 경우는 15개였습니다. 이 scan은 horizontal GR과 typewell이 이미 알려진 위치에서 얼마나 잘 맞는지를 보여 줍니다.

반면 tail에서는 TVT가 움직이는 폭이 작아 대조할 수 있는 GR 무늬가 더 짧을 수 있습니다. 이때 어느 mode에 얼마만큼 가중치를 줄지는 tail에서 따로 계산해야 합니다. 먼저 기준 경로 $T^{base}\_{w,i}$를 정하고, tail에서 관측한 GR과 $GR^{tw}\_w(T^{base}\_{w,i}+\delta)$를 비교합니다. 아래 식에서 $C\_w$는 이때 얻은 cost입니다. 이 값을 이용해 각 이동량에 다음과 같이 가중치를 줄 수 있습니다.

$$
q_w(\delta)
\propto
\exp\{-C_w(\delta)^2/\tau\}.
$$

이 관점이 Georgy의 “best GR fit is the wrong depth”와 연결됩니다. 가장 낮은 GR cost가 실제 TVT datum을 보장하지 않습니다. 반복되는 lithology motif가 있으면, GR은 서로 다른 stratigraphic depth에서 비슷하게 맞을 수 있습니다.

그래서 refork를 계속하는 것보다 더 중요한 일은 cost landscape의 구조를 읽는 것입니다.

| 경우 | 해석 | 행동 |
|---|---|---|
| 단일 sharp minimum | datum confidence 높음 | 단일 경로 또는 강한 correction 가능 |
| 경쟁 minima가 가까움 | mode ambiguity | posterior mean / hedge |
| minimum이 prefix anchor와 충돌 | calibration 또는 wrong mode 의심 | guard / downweight |
| broad flat landscape | GR evidence 약함 | anchor 또는 model stack 쪽으로 후퇴 |

---

{% include interactive/article-lab.html id="rogii-alignment" %}

### 4.1 Notebook snippet: GR shift landscape

GR 곡선을 맞췄을 때 그럴듯한 깊이가 하나뿐인지부터 확인해 봅시다. TVT를 아는 prefix 구간에서 각 지점의 TVT에 $\delta$를 더합니다. 그 깊이에서 읽은 typewell GR과 해당 지점의 horizontal GR이 얼마나 다른지 계산합니다.

```python
SHIFT_GRID = np.linspace(-40.0, 40.0, 321)
tw = typewell[["TVT", "GR"]].dropna().sort_values("TVT")
pairs = prefix[["TVT_input", "GR"]].dropna()
if len(tw) < 8 or len(pairs) < 80:
    raise ValueError("Insufficient typewell or prefix data")
if len(pairs) > 1400:
    idx = np.linspace(0, len(pairs) - 1, 1400).round().astype(int)
    pairs = pairs.iloc[idx]

tvt = pairs["TVT_input"].to_numpy()
obs = pairs["GR"].to_numpy()
cost = np.full(len(SHIFT_GRID), np.inf)
for i, delta in enumerate(SHIFT_GRID):
    ref = np.interp(tvt + delta, tw["TVT"], tw["GR"],
                    left=np.nan, right=np.nan)
    valid = np.isfinite(obs) & np.isfinite(ref)
    if valid.sum() >= 80:
        residual = np.clip(obs[valid] - ref[valid], -75.0, 75.0)
        cost[i] = np.sqrt(np.mean(residual ** 2))

if not np.any(np.isfinite(cost)):
    raise ValueError("No shift has enough overlap")
best_delta = SHIFT_GRID[np.argmin(cost)]
```

문제는 `best_delta` 하나를 고르는 것만으로는 충분하지 않다는 점입니다. 더 중요한 값은 최솟값 주변의 모양입니다.

$$
margin_w=C_{w,(2)}-C_{w,(1)},\qquad
q_w(\delta)\propto \exp\{-C_w(\delta)^2/\tau\}.
$$

$C_{w,(1)}$은 가장 낮은 cost입니다. 그 위치에서 8 ft 이상 떨어진 local minimum 중 가장 낮은 값이 $C_{w,(2)}$입니다. 이런 후보가 없으면 margin을 계산하지 않습니다. 0.25 ft 간격으로 이웃한 두 점을 비교하면 뚜렷한 최솟값이 하나만 있어도 차이가 작게 나옵니다.

Tail에서 구한 `margin`이 작거나 $q_w$의 entropy가 크면, 가장 잘 맞는 shift 하나에 예측을 맡기기 어렵습니다.

---

## 5. Georgy가 구분한 여러 가지 오차 하한
{: id="5-georgy의-정정-floor는-하나가-아니다" }

Georgy의 notebook이 중요했던 이유는 단지 “점수가 좋은 공개 노트북”이어서가 아닙니다. 오히려 public fork cluster 자체를 의심해야 한다고 말했기 때문입니다.

요지는 다음에 가깝습니다.

```text
carry-last baseline: around 15.9
public fork cluster: around 7.2
public heads: around 5.3-5.5
smooth oracle: around 3
```

하나의 성능 한계처럼 보인 수치에도 서로 다른 원인으로 생긴 오차가 섞여 있습니다.

| 구간 | 의미 |
|---|---|
| 15.9 -> 9.0 | 완만한 drift의 평균 성분까지 포함해 tail 평균에 맞추는 효과 |
| 9.0 -> 6-7 | slope/dip을 읽는 효과 |
| 6-7 -> 5.x | wiggle, break, piecewise structure를 더 읽는 효과 |
| 5.x -> 3.x | oracle-like smooth shape가 보여주는 남은 ceiling |

처음에는 “GR fit이 안 되는 곳이 wall이다”라고 생각했습니다. 이후 논의에서 이 해석을 네 가지로 나누어 다시 검토했습니다.

1. 많은 well에서 예측 시점에 허용된 정보만으로도 datum을 비교적 정확하게 추정할 수 있습니다.
2. 소수의 well에서 datum을 크게 잘못 잡으면 전체 MSE가 이 오차에 좌우될 수 있습니다.
3. GR cost margin만으로는 여러 mode 중 어느 쪽이 맞는지 단정하기 어렵습니다.
4. Shape와 slope를 개선할 여지는 있지만, 이 둘로 남은 MSE를 모두 설명할 수는 없습니다.

따라서 평균적인 적합도뿐 아니라 개별 well에서 크게 빗나간 datum이 전체 오차에 얼마나 기여하는지도 확인해야 합니다.

---

## 6. Error anatomy: datum, mode, shape

전체 오차를 하나의 숫자로만 보면 datum, mode, shape 중 어디를 먼저 개선해야 할지 알기 어렵습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-06-error-anatomy.png" alt="Error anatomy of hidden-tail TVT prediction" width="94%">
</p>

오차가 생기는 위치를 세 부분으로 나누어 봅시다.

$$
\begin{aligned}
T_w(s)-\hat T_w(s)
&=\underbrace{D_w^{(m)}-D_w^{(\hat m)}}_{\text{mode}}\\
&\quad+\underbrace{D_w^{(\hat m)}-\hat D_w}_{\text{within-mode datum}}\\
&\quad+\underbrace{\phi_w(s)-\hat\phi_w(s)}_{\text{shape}}.
\end{aligned}
$$

$m$은 실제 bundle, $\hat m$은 모델이 고른 bundle입니다. $D_w^{(k)}$는 well이 bundle $k$에 있을 때의 datum입니다. 각 bundle의 shape가 같다고 가정하면 mode를 잘못 골랐을 때 두 datum의 차이만큼 tail 전체가 이동합니다. 세 항이 서로 직교한다고 가정하지 않으므로 각각의 제곱을 그대로 더해 전체 MSE를 구할 수는 없습니다.

| Error component | 잘못되면 생기는 현상 | 대응 |
|---|---|---|
| datum | tail 전체가 위아래로 밀림 | heel calibration, contact, formation prior |
| mode | 비슷한 GR motif 중 잘못된 bundle 선택 | GR likelihood, PF/beam, hedge |
| shape | anchor는 맞지만 slope/curvature가 틀림 | projection, path smoothing, residual model |

Tail 전체가 위아래로 밀렸는데 slope만 조정하면 곡선의 모양까지 틀어질 수 있습니다. 또 여러 mode가 비슷하게 맞는데 cost가 가장 작은 하나만 남기면, 다른 깊이에서 더 잘 맞는 구간이 나와도 경로를 바꾸기 어렵습니다.

---

## 7. Tail 평균과 shape를 차례로 보정하면 MSE가 얼마나 줄어들까
{: id="7-mse-split-shape만-남은-것이-아니다" }

마지막으로 알려진 TVT를 tail 끝까지 유지한 예측을 기준으로, 정답을 이용해 tail 평균과 shape를 차례로 맞췄을 때 RMSE가 얼마나 줄어드는지 비교했습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-07-shape-slope-decomposition.png" alt="Shape and slope decomposition" width="88%">
</p>

보정에 허용한 정보와 곡선의 형태에 따라 다음 결과를 얻었습니다.

| Model | Pooled RMSE |
|---|---:|
| carry-last (`datum_only`) | 15.9018 |
| oracle constant | 9.0354 |
| prefix slope | 76.3878 |
| oracle slope through datum | 8.5008 |
| oracle quadratic through datum | 6.0717 |
| smooth shape oracle | 3.0458 |

앞부분의 국소 기울기를 tail 끝까지 연장한 prefix slope의 RMSE가 특히 큽니다. 추론에 허용된 정보만 사용해도 작은 기울기 오차가 거리에 비례해 커질 수 있습니다.

Datum만 쓴 경우와 smooth shape oracle 사이의 차이를 MSE 단위로 구합니다.

$$
MSE_{\text{recoverable}}
=
RMSE_{\text{datum}}^2
-
RMSE_{\text{smooth}}^2.
$$

중간에 constant oracle을 두면 전체 차이를 두 항으로 나눌 수 있습니다.

$$
MSE_{\text{tail-mean shift}}
=
RMSE_{\text{datum}}^2
-
RMSE_{\text{constant oracle}}^2,
$$

$$
MSE_{\text{remaining shape}}
=
RMSE_{\text{constant oracle}}^2
-
RMSE_{\text{smooth oracle}}^2.
$$

표의 RMSE를 제곱해 빼면 tail 평균을 맞춰 줄어드는 MSE는 약 171.23, 이어서 shape를 보정해 줄어드는 MSE는 약 72.36입니다. 전체 감소량 243.59로 각각 나누면 다음 비율을 얻습니다.

| Component | Share of recoverable MSE |
|---|---:|
| anchor에서 tail 평균까지의 이동 | 70.3% |
| 평균을 뺀 나머지 shape | 29.7% |

이 비율은 위 순서로 oracle을 적용했을 때의 결과입니다. 실제 모델이 같은 폭으로 오차를 줄일 수 있다고 보장하지는 않습니다. Tail 평균의 이동에는 완만한 기울기가 만드는 변화도 섞여 있습니다. 예를 들어 정확한 anchor에서 시작해 일정한 기울기로 $0$에서 $a$까지 움직이면, 연속 구간에서 평균 제곱은 $a^2/3$이고 평균의 제곱은 $a^2/4$입니다. 평균을 먼저 빼는 것만으로도 오차의 75%가 사라집니다.

실제로 위 표에서 anchor를 지나는 직선을 먼저 맞추면 RMSE는 8.5008 ft로 줄어 전체 감소량의 74.1%를 설명합니다. 따라서 70.3%를 datum 자체를 잘못 맞춘 탓으로 해석할 수는 없습니다.

```text
The carry-last error includes both a mean shift and a trend.
Their shares depend on which oracle is fitted first.
```

Notebook에서는 각 단계의 RMSE에서 두 비율을 직접 계산합니다.

```python
rmse_datum = ladder.loc["datum_only", "pooled_rmse"]
rmse_const = ladder.loc["oracle_constant", "pooled_rmse"]
rmse_smooth = ladder.loc["smooth_shape_oracle", "pooled_rmse"]

recoverable_mse = rmse_datum**2 - rmse_smooth**2
datum_residual_mse = rmse_datum**2 - rmse_const**2
pure_shape_mse = rmse_const**2 - rmse_smooth**2

datum_share = datum_residual_mse / recoverable_mse
shape_share = pure_shape_mse / recoverable_mse
```

MSE의 차이는 같은 행에서 줄어든 제곱 오차를 합산해 전체 행 수로 나눈 값입니다. 따라서 tail이 긴 well일수록 결과에 더 큰 영향을 줍니다.

---

## 8. Tie wells: 단정 대신 posterior mean

서로 다른 두 구간에서 GR이 비슷하게 맞는 well에서는 두 datum $a$, $b$가 모두 그럴듯할 수 있습니다. 이때 실제 깊이가 둘 중 하나라고 합시다.

$$
T\in\{a,b\},\qquad \Pr(T=a)=p.
$$

어느 mode가 맞는지 고르는 문제라면 확률이 더 높은 쪽을 택하는 게 유리합니다. 하지만 제출하는 값은 mode가 아니라 깊이입니다. 한쪽을 골랐다가 틀리면 두 깊이의 차이만큼 오차가 납니다. 두 깊이 사이의 값을 제출하면 어느 쪽도 정확히 맞히지 못하지만, 아무리 빗나가도 두 깊이의 차이보다는 오차가 작습니다. 큰 오차에 더 큰 불이익을 주는 squared loss로 평가하면 오히려 유리할 수 있습니다. 이때 squared loss의 기댓값이 가장 작은 깊이는 posterior mean입니다.

$$
\hat T = p a + (1-p)b.
$$

조건부 분산은 다음과 같습니다.

$$
\operatorname{Var}(T\mid a,b,p)=p(1-p)(a-b)^2.
$$

두 mode의 사전확률이 비슷하고 관측값으로도 우열을 가리기 어렵다면 $p\approx 1/2$이므로 두 값의 중간을 택할 만합니다. souldrive의 tie 분석에서 cost margin과의 상관계수는 $r=+0.054$였습니다. 이처럼 약한 선형 관계만으로는 한쪽 mode를 확신하기 어렵습니다.

여기서 구분할 점이 있습니다.

```text
p is not a magic mode detector.
p is a confidence weight.
```

즉 $p$가 항상 올바른 mode를 찍어주는 것은 아닙니다. 다만 ambiguity가 클 때 전부 한쪽에 걸지 않게 만들어줍니다. public fork cluster에서 보였던 작은 점수 차이도 상당 부분 이 영역에 있었던 것으로 보입니다.

$p\ge 1/2$일 때 항상 $a$를 택하면 $b$가 정답인 경우에만 오차가 발생합니다. 이때 기대 손실은 다음과 같습니다.

$$
R_{\text{hard}}=(1-p)(a-b)^2.
$$

Posterior mean $\hat T=pa+(1-p)b$를 선택하면 두 경우 모두 오차가 생길 수 있습니다. 각각의 확률을 곱해 더하면 다음과 같습니다.

$$
R_{\text{mean}}=p(1-p)(a-b)^2.
$$

두 기대 손실을 빼면 어느 쪽이 유리한지 알 수 있습니다.

$$
R_{\text{hard}}-R_{\text{mean}}=(1-p)^2(a-b)^2\ge 0.
$$

즉 $p$가 완전히 0 또는 1에 가깝지 않다면, hard decision은 squared loss에서 불필요하게 위험합니다. 이것이 tie well에서 hedge가 단순한 요령이 아니라 loss function과 맞는 정책인 이유입니다.

---

{% include interactive/article-lab.html id="rogii-hedge" %}

## 9. Evidence-to-architecture ladder

EDA에서 유용해 보인 feature를 실제 제출에 넣으려면, 그 feature가 어느 오차를 줄이고 최종 예측을 얼마나 바꾸는지 단계별로 확인해야 합니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-08-evidence-architecture-ladder.png" alt="Evidence to architecture ladder" width="94%">
</p>

한 줄로 쓰면:

$$
\text{observation}
\rightarrow
\text{estimator}
\rightarrow
\text{validation}
\rightarrow
\text{profile policy}.
$$

예를 들어 GR/typewell landscape는 다음처럼 흘러야 합니다.

```text
observed GR/typewell mismatch
-> likelihood surface
-> posterior-like mode weight
-> guarded estimator or hedge
-> profile-specific use
```

반대로 하면 위험합니다. 즉:

```text
public score improves
-> therefore the signal is private-safe
```

이 결론은 너무 빠릅니다. public-aggressive policy와 private-safe policy는 분리해야 합니다.

---

## 10. 세 가지 operating profile

마지막 그림은 이 정책 차이를 요약합니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-09-operating-profiles.png" alt="Three operating profiles" width="94%">
</p>

같은 evidence base에서도 세 가지 profile가 나올 수 있습니다.

| Profile | 목적 | 위험 |
|---|---|---|
| public-aggressive | public LB 재현 | overlap signal에 의존할 수 있음 |
| hybrid | path + learned correction의 균형 | 작은 override도 검증 필요 |
| private-safe | unseen-well robustness | public score는 낮을 수 있음 |

개념적으로는 다음처럼 쓸 수 있습니다.

$$
\hat T_i^{profile}
=
\hat T_i^{path}
+
g_i^{profile}\Delta_i^{model}
+
h_i^{profile}\Delta_i^{overlap}.
$$

private-safe profile에서는 $h_i^{profile}=0$이어야 합니다. public-aggressive profile는 $h_i^{profile}>0$를 허용할 수 있지만, 그때는 이것이 private-safe evidence가 아니라 public-overlap exploitation임을 명시해야 합니다.

이 구분을 하지 않으면, notebook에서의 논의는 쉽게 뒤섞입니다.

```text
This scores well on public LB.
```

와

```text
This generalizes to unseen wells.
```

이 두 문장은 같은 뜻이 아닙니다.

---

## 11. Stop reforking의 실제 의미

“stop reforking”이라는 조언에서 특히 중요했던 것은 같은 코드를 다시 실행할 때 생기는 점수 변동이었습니다.

```text
If the score difference is inside the stochastic refork band,
it is not yet evidence of a better method.
```

PF와 beam의 후보 생성, selector, 무작위 표본 추출, train well과 public test well의 중복, Kaggle 실행 환경이 모두 결과에 영향을 줄 수 있습니다. 같은 코드를 다시 실행해도 점수가 소수점 둘째 자리에서 몇 단위씩 달라진다면 7.20과 7.25의 차이를 전략 변경만으로 설명하기 어렵습니다.

점수 차이를 해석하려면 실험 조건부터 확인해야 합니다.

| 점수만 볼 때 | 추가로 확인할 내용 |
|---|---|
| 이 fork가 0.03 좋아졌나요? | 이 변화가 datum/mode/shape 중 무엇을 개선했나요? |
| GR cost가 가장 낮은 깊이는 어디인가요? | Cost landscape에서 뚜렷한 후보가 하나인가요, 둘인가요? |
| Public 점수가 좋아졌나요? | 처음 보는 well에서도 쓸 수 있는 근거인가요, 아니면 공개 데이터의 중복에 의존하나요? |
| CV RMSE가 낮은가요? | 실제 제출할 때와 같은 절차로 모든 단계를 함께 검증했나요? |

남은 오차가 어디에 집중돼 있는지 알면 leaderboard 점수에 맞춰 recipe를 조금씩 고치는 대신 다음 실험의 목표를 정할 수 있습니다.

---

## 12. Series 2의 결론

Series 1에서 정의한 target-free stratigraphic alignment를 출발점으로 삼으면 Series 2의 질문은 분명해집니다.

```text
Once we agree this is geosteering,
what exactly are we trying to recover?
```

현재 답은 다음과 같습니다.

1. **Datum recovery is strong but not perfect.**  
   Heel calibration과 typewell alignment로 많은 well에서 datum을 추정할 수 있습니다. 다만 datum을 잘못 잡으면 오차가 tail 전체에 걸쳐 나타나 MSE가 크게 늘어납니다.

2. **GR argmin is not a label.**  
   지층에 비슷한 패턴이 반복되면 잘못된 깊이에서 GR이 가장 잘 맞을 수도 있습니다. 여러 깊이에서의 적합도를 likelihood landscape로 살펴봐야 합니다.

3. **Tie wells should be hedged.**  
   어느 mode가 맞는지 단정하기 어렵다면 squared loss를 최소화하는 예측값은 posterior mean입니다.

4. **The order of corrections matters.**<br>
   Offset과 slope를 어느 순서로 제거하느냐에 따라 각각의 비중이 달라집니다. 현재 모델이 어느 쪽에서 오차를 내는지 알려면 그 모델의 잔차에서 well별 평균 오차와 분산을 따로 계산해야 합니다.

5. **Validation must be composed.**  
   Selector, projection, guard, correction, postprocess의 효과를 따로 재면 단계 사이의 영향을 놓치기 쉽습니다. 실제로 제출할 전체 과정을 함께 평가해야 합니다.

다음 실험의 우선순위는 refork 횟수보다 이 오차들을 얼마나 잘 구분할 수 있느냐에 달려 있습니다.

```text
datum: recover when evidence is strong
mode: hedge when evidence is ambiguous
shape: model only after datum/mode are under control
policy: never confuse public-aggressive with private-safe
```



---

## References

- [ROGII - Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction)
- [ROGII Geological Operations / StarSteer overview](https://rogii.com/solutions/geological-operations)
- mycarta, [ROGII Geosteering Toolkit](https://github.com/mycarta/rogii-geosteering-toolkit)
- Pilkwang Kim, [*Working Note: Target-Free TVT Geosteering*](https://www.kaggle.com/code/pilkwang/working-note-target-free-tvt-geosteering)
- Georgy Mamarin, [*Stop reforking: the best GR fit is the wrong depth*](https://www.kaggle.com/code/georgymamarin/stop-reforking-the-best-gr-fit-is-the-wrong-depth)
- Pilkwang Kim, [ROGII: Target-Free 지층 대비와 data leakage를 막는 TVT 복원 설계](https://pilkwangkim.github.io/posts/ROGII-Target-Free-Stratigraphic-Alignment-for-TVT-KR/)
- Pilkwang Kim, [ROGII: Leakage-Controlled TVT Recovery Through Target-Free Stratigraphic Alignment](https://pilkwangkim.github.io/posts/ROGII-Target-Free-Stratigraphic-Alignment-for-TVT/)
