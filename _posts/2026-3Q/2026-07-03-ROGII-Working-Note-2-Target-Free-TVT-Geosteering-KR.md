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
[Georgy Mamarin — Stop reforking: the best GR fit is the wrong depth](https://www.kaggle.com/code/georgymamarin/stop-reforking-the-best-gr-fit-is-the-wrong-depth)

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

GR fit을 더 개선하면 충분할까요? Georgy Mamarin이 지적했듯이 **GR fit이 가장 좋은 깊이가 실제 TVT depth와 다를 수 있습니다.** Gamma-ray curve는 암상을 구분하는 바코드처럼 쓸 수 있지만, 지층에서 비슷한 패턴이 반복되면 여러 깊이에서 잘 맞습니다. 이럴 때는 GR cost의 최솟값 하나를 고르기에 앞서 datum 오차, mode ambiguity, shape error를 구분해야 합니다.

1편의 EDA 결과를 세 가지 오차로 나누면 다음과 같습니다.

| 축 | 질문 | 결론 |
|---|---|---|
| datum | 수평정 tail의 기준 TVT level | 많은 well에서 prefix/heel calibration으로 추정 가능. 잘못 추정하면 MSE가 크게 증가 |
| mode | 둘 이상의 stratigraphic bundle 중 어느 쪽에 속하는지 | GR cost margin만으로 구분하기 어려울 때 posterior mean으로 위험 분산 |
| shape | datum을 맞춘 뒤의 tail slope와 curvature | 추가로 개선할 여지가 있지만 MSE에서 차지하는 비중은 residual datum miss보다 작음 |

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

이렇게 보면 모델은 하나의 black-box regressor가 아니라 여러 근거를 조합하는 경로 추정 시스템입니다. row-wise model을 쓸 수는 있지만, 그것은 전체 path system의 일부로 들어가야 합니다.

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

이 작은 분리가 중요합니다. 많은 leakage는 복잡한 모델에서 생기는 것이 아니라, 이 경계를 흐리게 만드는 편의성 feature에서 시작합니다.

---

## 3. Well-level EDA에서 드러난 anchor의 한계
{: id="3-well-level-eda-anchor는-강하지만-완전하지-않다" }

학습 데이터의 hidden tail은 깁니다. 그래서 작은 datum error도 row-wise RMSE에서는 크게 누적됩니다. 다시 계산한 well-level summary는 이 점을 분명히 보여줍니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-03-well-summary.png" alt="Well-level prediction zone anatomy" width="94%">
</p>

constant-anchor baseline은 다음과 같습니다.

$$
\hat T_{w,i}^{const}=T^{input}_{w,L(w)},\qquad i\in\mathcal H_w.
$$

이 단순 baseline은 의외로 강합니다. horizontal well은 목표 지층을 따라가도록 뚫리기 때문에, 많은 well에서 `TVT`가 거의 flat하게 유지됩니다. 하지만 이 baseline은 두 종류의 well에서 크게 깨집니다.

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

따라서 “well 수로는 80%가 잘 맞는다”는 말과 “MSE에서는 datum miss가 더 크다”는 말은 모순이 아닙니다. 몇 개의 어려운 well이 아주 긴 tail에 걸쳐 큰 offset을 반복하면, squared error mass는 그쪽으로 몰립니다.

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
\frac{1}{|\mathcal P_w|}
\sum_{i\in\mathcal P_w}
\left(
GR^h_{w,i}
-
GR^{tw}_w(T^{input}_{w,i}+\delta)
\right)^2
\right]^{1/2}.
$$

만약 $\delta=0$ 근처에서 cost가 낮으면, prefix GR이 typewell reference와 잘 맞는다는 뜻입니다. 하지만 문제는 여기서 끝나지 않습니다. cost landscape가 multimodal할 수 있기 때문입니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-05-prefix-gr-shift-landscape.png" alt="Prefix GR shift landscape" width="94%">
</p>

GR match는 정답 label이 아니라 가능도 신호입니다. 더 좋은 표현은 argmin 하나가 아니라 posterior-like weight입니다.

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

GR이 정답 label이 아니라 likelihood landscape라는 말은 다음과 같은 scan으로 확인할 수 있습니다. prefix 구간에서만 여러 vertical shift $\delta$를 시험하고, typewell GR과 horizontal GR의 mismatch를 계산합니다.

```python
SHIFT_GRID = np.linspace(-40.0, 40.0, 321)

def typewell_gr_at(typewell, tvt):
    tw = typewell[["TVT", "GR"]].dropna().sort_values("TVT")
    return np.interp(tvt, tw["TVT"], tw["GR"])

cost = []
for delta in SHIFT_GRID:
    ref = typewell_gr_at(typewell, prefix["TVT_input"].to_numpy() + delta)
    obs = prefix["GR"].to_numpy()
    cost.append(np.sqrt(np.nanmean((obs - ref) ** 2)))

cost = np.asarray(cost)
best_delta = SHIFT_GRID[np.argmin(cost)]
```

문제는 `best_delta` 하나를 고르는 것만으로는 충분하지 않다는 점입니다. 더 중요한 값은 최솟값 주변의 모양입니다.

$$
margin_w=C_{w,(2)}-C_{w,(1)},\qquad
q_w(\delta)\propto \exp\{-C_w(\delta)^2/\tau\}.
$$

`margin`이 작거나 $q_w$의 entropy가 크면, 그 well은 하나의 GR minimum으로 단정하기 어렵습니다. 이때는 “best shift”보다 “mode uncertainty”가 더 중요한 feature가 됩니다.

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
| 15.9 -> 9.0 | well별 datum/offset을 잡는 효과 |
| 9.0 -> 6-7 | slope/dip을 읽는 효과 |
| 6-7 -> 5.x | wiggle, break, piecewise structure를 더 읽는 효과 |
| 5.x -> 3.x | oracle-like smooth shape가 보여주는 남은 ceiling |

처음에는 “GR fit이 안 되는 곳이 wall이다”라고 생각했습니다. 이후 논의에서 이 해석을 네 가지로 나누어 다시 검토했습니다.

1. 많은 well에서 예측 시점에 허용된 정보만으로도 datum을 비교적 정확하게 추정할 수 있습니다.
2. 소수의 well에서 datum을 크게 잘못 잡으면 전체 MSE가 이 오차에 좌우됩니다.
3. GR cost margin만으로는 여러 mode 중 어느 쪽이 맞는지 단정하기 어렵습니다.
4. Shape와 slope를 개선할 여지는 있지만, 이 둘로 남은 MSE를 모두 설명할 수는 없습니다.

따라서 평균적인 적합도뿐 아니라 개별 well에서 크게 빗나간 datum이 전체 오차에 얼마나 기여하는지도 확인해야 합니다.

---

## 6. Error anatomy: datum, mode, shape

전체 오차를 하나의 숫자로만 보면 datum, mode, shape 중 어디를 먼저 개선해야 할지 알기 어렵습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-06-error-anatomy.png" alt="Error anatomy of hidden-tail TVT prediction" width="94%">
</p>

개념적으로 쓰면:

$$
T_w(s)-\hat T_w(s)
=
\underbrace{(D_w-\hat D_w)}_{\text{datum}}
+
\underbrace{(M_w-\hat M_w)}_{\text{mode}}
+
\underbrace{(\phi_w(s)-\hat\phi_w(s))}_{\text{shape}}.
$$

여기서 $M_w$는 숫자라기보다는 stratigraphic mode 또는 bundle choice를 나타냅니다. 이 decomposition은 엄밀한 orthogonal decomposition이라기보다, 각 모델 구성요소가 어떤 책임을 져야 하는지 나누는 지도에 가깝습니다.

| Error component | 잘못되면 생기는 현상 | 대응 |
|---|---|---|
| datum | tail 전체가 위아래로 밀림 | heel calibration, contact, formation prior |
| mode | 비슷한 GR motif 중 잘못된 bundle 선택 | GR likelihood, PF/beam, hedge |
| shape | anchor는 맞지만 slope/curvature가 틀림 | projection, path smoothing, residual model |

중요한 것은 이 세 가지가 같은 방법으로 해결되지 않는다는 점입니다. datum error를 slope model로 고치려 하면 tail 전체가 뒤틀릴 수 있고, mode ambiguity를 hard argmin으로 처리하려 하면 잘못된 bundle에 완전히 고정될 수 있습니다.

---

## 7. MSE에서 datum 오차와 shape 오차가 차지하는 비중
{: id="7-mse-split-shape만-남은-것이-아니다" }

따로 계산한 shape/slope decomposition은 이 논의를 수치화합니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-07-shape-slope-decomposition.png" alt="Shape and slope decomposition" width="88%">
</p>

주요 rung은 다음과 같습니다.

| Model | Pooled RMSE |
|---|---:|
| datum only | 15.9018 |
| oracle constant | 9.0354 |
| prefix slope | 76.3878 |
| oracle slope through datum | 8.5008 |
| oracle quadratic through datum | 6.0717 |
| smooth shape oracle | 3.0458 |

여기서 prefix slope가 매우 나쁘게 나온다는 점이 중요합니다. 합법적인 정보만 쓴다고 해서 항상 견고한 것은 아닙니다. visible heel의 local slope를 tail 전체로 외삽하면, 일부 well에서는 재앙에 가까운 결과가 나옵니다.

MSE 관점에서는 다음 split이 나옵니다.

$$
MSE_{\text{recoverable}}
=
RMSE_{\text{datum}}^2
-
RMSE_{\text{smooth}}^2.
$$

이를 두 부분으로 나누면:

$$
MSE_{\text{datum residual}}
=
RMSE_{\text{datum}}^2
-
RMSE_{\text{constant oracle}}^2,
$$

$$
MSE_{\text{pure shape}}
=
RMSE_{\text{constant oracle}}^2
-
RMSE_{\text{smooth oracle}}^2.
$$

줄일 수 있는 MSE를 다시 계산해 보니 대략 다음과 같이 나뉘었습니다.

| Component | Share of recoverable MSE |
|---|---:|
| residual datum miss | 70.3% |
| pure shape | 29.7% |

이 결과는 “shape가 중요하지 않다”는 뜻이 아닙니다. 오히려 shape는 상위권 해법이 fork cluster보다 더 내려가기 위해 필요한 신호입니다. 다만 MSE의 오차량을 기준으로 보면, residual datum miss가 여전히 더 큰 덩어리입니다. 그래서 “shape is the remaining frontier”라는 단순 문장은 부정확합니다. 더 정확한 표현은:

```text
After datum recovery, shape is the modeling frontier,
but residual datum misses still dominate recoverable MSE.
```

notebook에서는 이 split을 하드코딩하지 않고 RMSE rung에서 직접 계산했습니다.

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

이 계산이 중요한 이유는, RMSE 차이를 눈으로 비교하면 shape/slope가 더 커 보일 수 있지만, squared error mass로 보면 긴 tail에 반복되는 datum miss가 훨씬 큰 비중을 차지하기 때문입니다.

---

## 8. Tie wells: 단정 대신 posterior mean

mode ambiguity가 있는 well에서는 두 datum $a$, $b$가 모두 그럴듯할 수 있습니다. 이때 실제 target이 다음처럼 생겼다고 합시다.

$$
T\in\{a,b\},\qquad \Pr(T=a)=p.
$$

squared loss에서 최적 추정량은 hard argmax가 아니라 posterior mean입니다.

$$
\hat T = p a + (1-p)b.
$$

조건부 분산은 다음과 같습니다.

$$
\operatorname{Var}(T\mid a,b,p)=p(1-p)(a-b)^2.
$$

따라서 근거가 mode를 구분하지 못하면 $p\approx 1/2$이고, midpoint hedge가 자연스럽습니다. 이것이 souldrive의 tie analysis와 연결됩니다. cost-margin correlation이 $r=+0.054$ 수준이라면, GR cost margin은 mode discriminator로 매우 약합니다. 이 경우 한쪽 mode로 단정하는 것은 과신입니다.

중요한 뉘앙스는 다음입니다.

```text
p is not a magic mode detector.
p is a confidence weight.
```

즉 $p$가 항상 올바른 mode를 찍어주는 것은 아닙니다. 다만 ambiguity가 클 때 전부 한쪽에 걸지 않게 만들어줍니다. public fork cluster에서 보였던 작은 점수 차이도 상당 부분 이 영역에 있었던 것으로 보입니다.

왜 midpoint나 posterior mean이 자연스러운지는 squared loss만 봐도 알 수 있습니다. $p\ge 1/2$라고 해서 항상 $a$로 hard commit하면 기대 손실은:

$$
R_{\text{hard}}=(1-p)(a-b)^2.
$$

posterior mean $\hat T=pa+(1-p)b$를 쓰면:

$$
R_{\text{mean}}=p(1-p)(a-b)^2.
$$

둘의 차이는:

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

ROGII에서는 PF, beam, selector, stochastic sampling, public/private overlap, Kaggle execution variance가 모두 섞입니다. 같은 코드 또는 거의 같은 코드도 점수가 몇 hundredths, 즉 0.01 단위로 움직일 수 있습니다. 그러면 7.20과 7.25의 차이가 항상 전략 차이라는 보장은 없습니다.

따라서 더 나은 질문은 다음입니다.

| 나쁜 질문 | 좋은 질문 |
|---|---|
| 이 fork가 0.03 좋아졌나요? | 이 변화가 datum/mode/shape 중 무엇을 개선했나요? |
| best GR argmin이 어디인가요? | cost landscape가 unimodal인가, bimodal인가요? |
| public score가 올랐나요? | private-safe evidence인가, public-overlap policy인가요? |
| CV RMSE가 낮은가요? | composed system을 실제 inference path로 검증했나요? |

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

4. **Shape is real but secondary in MSE mass.**  
   상위권과의 격차를 줄이려면 slope, curvature, piecewise surface도 모델링해야 합니다. 다만 줄일 수 있는 MSE에서 더 큰 비중을 차지하는 것은 residual datum miss입니다.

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
