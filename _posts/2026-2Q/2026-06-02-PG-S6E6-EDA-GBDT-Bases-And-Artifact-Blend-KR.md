---
title: "PG S6E6: Redshift와 색지수로 천체를 분류하고 OOF 예측을 섞는 법"
date: 2026-06-02 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, playground-series, artifact-blend, balanced-accuracy, eda, gbdt, stellar-classification]
math: true
pin: false
topic: playground-series
lang: ko
interactive_labs: [predictive]
translation_key: playground-s6e6-stellar-classification
image:
  path: /assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-04-photometric-geometry.png
  alt: "Redshift와 u-z 색지수에 따라 별, 은하, 퀘이사가 어디에서 구분되고 어디에서 겹치는지 보여 주는 산점도"
  hide_caption: true
  fit: contain
  width: 889
  height: 590
---

# PG S6E6: Redshift와 색지수로 천체를 분류하고 OOF 예측을 섞는 법
{: id="pg-s6e6-적색편이와-색지수로-풀어내는-천체-분류--oof-artifact-블렌딩까지" }

대회<br>
[Playground Series S6E6](https://www.kaggle.com/competitions/playground-series-s6e6)

Kaggle 코드:  
[PG S6E6 EDA + GBDT Bases + Artifact Blend](https://www.kaggle.com/code/pilkwang/pg-s6e6-eda-gbdt-bases-and-artifact-blend)

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/cover.png" alt="PG S6E6 stellar classification cover" width="88%">
</p>

관측한 천체가 은하(`GALAXY`), 퀘이사(`QSO`), 별(`STAR`)일 확률을 각각 추정합니다. 제출할 때는 이 세 확률을 바탕으로 하나의 label을 골라야 합니다.

제출에 쓸 수 있는 class 이름은 다음 세 가지입니다.

```text
GALAXY / QSO / STAR
```

평가 지표인 **balanced accuracy**는 `GALAXY`, `QSO`, `STAR`의 recall을 각각 구해 같은 비중으로 평균합니다. 표본 수가 많은 class에서 정답을 더 많이 맞혀도 다른 class의 recall이 크게 떨어지면 점수가 낮아질 수 있지요.

그래서 feature engineering과 fold 설계부터 외부 artifact 검증, blending 비율과 class별 보정 계수 선택까지 각 단계에서 세 class의 recall을 함께 확인합니다.

작업 순서는 다음과 같습니다.

```text
평가지표
-> 피처의 물리적 의미
-> OOF 검증
-> 확률 분포의 형태
-> 보정된 최종 라벨 결정
```

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/map.png" alt="PG S6E6 modeling flow diagram" width="92%">
</p>

선택한 blend의 성능 요약입니다.

| 항목 | 값 |
|---|---:|
| 단일 모델 중 가장 높은 OOF BA | `0.968129` |
| 최종 blend의 OOF BA | `0.969191` |
| OOF BA 개선 폭 | `+0.001062` |
| OOF log loss | `0.091453` |
| OOF macro-F1 | `0.952234` |

점수 차이는 작습니다. 단일 모델 중 성능이 가장 좋은 모델을 중심에 두고, 다른 모델이 그 오류를 얼마나 보완하는지 OOF로 확인하며 가중치를 조정한 결과입니다.

## **1. 지표가 먼저입니다**

학습 데이터에서 class별 비율은 다음과 같습니다.

| class | 비율 |
|---|---:|
| `GALAXY` | `0.653818` |
| `QSO` | `0.202899` |
| `STAR` | `0.143283` |

일반 accuracy라면 `GALAXY` 쪽으로 조금 치우친 모델도 꽤 좋아 보일 수 있습니다. 하지만 balanced accuracy에서는 각 class가 같은 비중을 갖습니다.

$$
\operatorname{BA}
=
\frac{1}{K}
\sum_{k=1}^{K}
\frac{\operatorname{TP}_k}{\operatorname{TP}_k + \operatorname{FN}_k}
$$

이 대회에서는 `K = 3`입니다. 즉 최종 점수는 `GALAXY`, `QSO`, `STAR` 각각의 recall 평균입니다.

전부 은하라고 예측하면 train에서 accuracy는 약 65.4%입니다. 하지만 은하의 recall만 1이고 나머지는 0이므로 balanced accuracy는 (1 + 0 + 0) / 3 ≈ 33.3%입니다. 학습할 때는 class마다 다른 가중치를 주고, 최종 label을 고를 때 적용할 보정 계수는 OOF 예측으로 찾습니다.

학습 가중치는 class별 빈도에 거의 반비례하도록 정했습니다.

| class | Train 비율 | 가중치 |
|---|---:|---:|
| `GALAXY` | `0.653818` | `0.509826` |
| `QSO` | `0.202899` | `1.642856` |
| `STAR` | `0.143283` | `2.326397` |

`STAR`는 표본 수가 가장 적지만, 이 class의 recall도 최종 점수에서 1/3을 차지합니다.

## **2. 데이터가 실제로 말해주는 것**

입력 데이터는 다음과 같이 구분할 수 있습니다.

| feature 묶음 | 열 |
|---|---|
| 하늘 좌표 | `alpha`, `delta` |
| 측광 등급 | `u`, `g`, `r`, `i`, `z` |
| redshift | `redshift` |
| 범주형 단서 | `spectral_type`, `galaxy_population` |

`u/g/r/i/z`는 파장대별 밝기를 나타내고 `redshift`는 스펙트럼의 파장이 얼마나 달라졌는지를 나타냅니다. 두 범주형 변수는 같은 행의 등급 차이, 즉 색지수만으로 재현할 수 있습니다. `spectral_type`은 g−r를 0, 0.5, 1에서 나누고 `galaxy_population`은 u−r가 2.2 이하이면 `Blue_Cloud`, 그보다 크면 `Red_Sequence`로 나누면 됩니다. 대회 discussion 703535에서 소개한 이 규칙은 train과 test의 모든 행에서 일치했습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-01-executive-dashboard.png" alt="PG S6E6 executive EDA dashboard" width="90%">
</p>

Class에 따른 값의 차이가 가장 뚜렷한 변수는 `redshift`입니다. 변수별 effect size를 비교해 보겠습니다.

| feature | eta squared |
|---|---:|
| `redshift` | `0.55006` |
| `z` | `0.24737` |
| `i` | `0.19920` |
| `u` | `0.15091` |
| `r` | `0.11217` |
| `g` | `0.10464` |

Eta squared는 전체 변동에서 class 간 차이가 차지하는 비율입니다.

$$
\eta^2
=
\frac{\text{between-class variation}}
{\text{total variation}}
$$

`redshift`의 전체 변동 중 절반 이상을 class 간 차이로 설명할 수 있습니다.

범주형 변수에서는 각 범주 안에서 가장 흔한 class의 비율인 class purity를 살펴봤습니다. 표본 수가 충분한 그룹에서 최댓값은 `spectral_type`이 `0.94956`, `galaxy_population`이 `0.90285`였습니다.

각 구간에서 특정 class가 우세해도 여러 class가 섞여 있습니다. 색지수를 이미 쓴다면 구간을 표시하는 변수나 `redshift`와의 조합을 추가했을 때의 효과는 ablation으로 확인해야 합니다.

## **3. 적색편이는 강한 분리 축이지만 완전한 규칙은 아닙니다**

Redshift의 분포를 보면 class를 쉽게 구분할 수 있는 구간과 서로 겹치는 구간이 드러납니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-02-target-feature-signal.png" alt="PG S6E6 target and feature signal distributions" width="92%">
</p>

class별 `redshift` 중앙값은 다음과 같습니다.

| class | `redshift` 중앙값 |
|---|---:|
| `STAR` | `0.05649` |
| `GALAXY` | `0.48196` |
| `QSO` | `1.79889` |

여기서 `STAR`의 중앙값 0.05649를 실제 별의 시선속도로 해석하면 곤란합니다. 순전히 Doppler 효과라고 가정하면 약 16,500 km/s로, 우리은하의 일반적인 별에서는 기대하기 어려운 속도입니다. 원본 SDSS17과 달리 대회 데이터에서는 0 부근에 몰려 있던 값이 데이터 생성 과정에서 퍼진 것으로 보입니다. 아래 구분은 이 데이터 안에서 세 class를 서로 비교한 결과입니다.

```text
STAR   -> near-zero redshift
GALAXY -> moderate redshift
QSO    -> often high redshift
```

다만 `redshift`가 낮은 구간에서는 여러 class가 겹치고 magnitude도 겹치는 범위가 넓습니다. 이럴 때는 각 class에 속할 확률을 함께 추정하는 것이 유용합니다.

예를 들어 다음처럼 거친 규칙을 만들 수는 있습니다.

$$
\hat{y}
=
\begin{cases}
\text{STAR}, & z_{\text{redshift}} < \tau_1 \\
\text{QSO}, & z_{\text{redshift}} > \tau_2 \\
\text{GALAXY}, & \text{otherwise}
\end{cases}
$$

이 규칙만으로는 분포가 겹치는 구간을 구별하기 어렵습니다. 그래서 `redshift`를 다른 feature와 함께 사용합니다.

## **4. 측광 등급은 색지수로 풀어야 합니다**

`u`, `g`, `r`, `i`, `z`는 서로 다른 파장대의 magnitude입니다. Magnitude는 로그 척도이므로 두 값의 차이인 **색지수(color index)**를 구하면 파장대에 따른 상대적인 밝기를 비교할 수 있습니다.

색지수는 다음처럼 정의합니다.

$$
\operatorname{color}_{a,b}
=
m_a - m_b
$$

Magnitude는 관측한 flux를 기준 flux와 비교해 로그 척도로 나타낸 값입니다.

$$
m
=
-2.5\log_{10}(F/F_0)
$$

두 파장대의 flux를 같은 기준으로 나타내면 magnitude를 뺄 때 기준값이 사라집니다. 두 파장대의 기준이 다르면 아래 비율은 각 기준값으로 나눈 flux끼리의 비율로 읽어야 합니다.

$$
\frac{F_a}{F_b}
=
10^{-0.4(m_a - m_b)}
$$

두 종류를 모두 넣고 `u_div_g`처럼 등급끼리 나눈 값도 시험했습니다. 등급은 로그 척도라서 이 비율은 flux ratio와 다릅니다. 등급 차이가 1이면 flux ratio는 약 0.398로 같아도 19/18과 22/21은 서로 다릅니다.

```text
u_minus_g, g_minus_r, r_minus_i, i_minus_z, ...
flux_ratio_u_g, flux_ratio_g_r, ...
```

파장대별 밝기에서 이렇게 차이와 비율을 구하면 천체의 spectrum이 어떤 모양인지 표현할 수 있습니다.

Class별 색지수의 중앙값을 heatmap으로 비교해 보겠습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-03-redshift-color-panels.png" alt="PG S6E6 median photometric color heatmap" width="78%">
</p>

예를 들면 다음과 같습니다.

| Color | GALAXY | QSO | STAR |
|---|---:|---:|---:|
| `u-z` | `4.288` | `0.906` | `1.875` |
| `u-r` | `3.061` | `0.586` | `1.638` |
| `g-i` | `2.342` | `0.350` | `0.607` |
| `g-r` | `1.481` | `0.214` | `0.453` |

`GALAXY`는 멀리 떨어진 파장대끼리 비교할 때 훨씬 붉게 나타납니다. `QSO`의 spectrum은 상대적으로 평탄합니다. `STAR`는 일부 색지수에서 두 class의 중간에 놓이고 양쪽 모두와 많이 겹칩니다.

그래서 아래 feature를 함께 사용합니다.

| feature 묶음 | 역할 |
|---|---|
| color differences | Spectrum의 기울기를 나타내고 class를 구분하는 데 쓰입니다. |
| flux ratios | 같은 색 차이를 두 파장대의 밝기 비율로 표현합니다. |
| magnitude summaries | 전체 밝기와 spectrum의 형태를 요약합니다. |
| redshift interactions | Redshift에 따라 달라지는 색지수의 의미를 반영합니다. |

`redshift`와 `u-z`의 산점도를 보면 두 변수의 상호작용이 왜 중요한지 알 수 있습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-04-photometric-geometry.png" alt="PG S6E6 redshift and color separation scatter" width="78%">
</p>

Class마다 밀집한 영역은 다르지만 직선 하나로 경계를 그을 수는 없습니다. GBDT는 구간별로 서로 다른 임계값을 적용할 수 있어 이런 비선형 경계와 변수 간 상호작용을 학습하기에 적합합니다.

<details markdown="1">
<summary>코드: 색지수와 flux-ratio feature</summary>

```python
color_pairs = [
    ("u", "g"), ("g", "r"), ("r", "i"), ("i", "z"),
    ("u", "r"), ("u", "i"), ("u", "z"),
    ("g", "i"), ("g", "z"), ("r", "z"),
]

for a, b in color_pairs:
    color = out[a] - out[b]
    out[f"{a}_minus_{b}"] = color
    out[f"{a}_div_{b}"] = safe_divide(out[a], out[b])
    out[f"flux_ratio_{a}_{b}"] = np.power(
        10.0, -0.4 * color.clip(-50, 50)
    ).astype("float32")
```

</details>

{% include interactive/article-lab.html id="predictive-colors" %}

## **5. 적색편이를 여러 형태로 확장하는 이유**

`redshift`는 변환 전에도 effect size가 가장 큽니다. 이 값의 분포와 구간별 특성을 다음과 같이 표현했습니다.

| feature | 역할 |
|---|---|
| `redshift_abs` | 부호와 관계없이 영점에서 얼마나 멀리 떨어져 있는지 나타냅니다. |
| `redshift_sq` | Redshift가 큰 구간의 차이를 강조합니다. |
| `redshift_log1p` | 긴 오른쪽 꼬리를 압축합니다. |
| `redshift_signed_log1p` | 부호를 보존하면서 scale을 압축합니다. |
| `near_zero_redshift` | `STAR`의 비율이 높은 구간을 표시합니다. |
| `high_redshift` | 퀘이사가 많이 나타나는 구간을 표시합니다. |
| `very_high_redshift` | Redshift가 특히 큰 퀘이사 후보를 구분합니다. |

원래 값 $x$와 일곱 가지 변환을 모은 basis expansion입니다. 여기서 $x_+=\max(x,0)$입니다.

$$
x
\rightarrow
\phi(x)
=
\left[\begin{gathered}
x,\ |x|,\ x^2,\ \log(1+x_+),\\
\operatorname{sgn}(x)\log(1+|x|),\\
\mathbf{1}(|x|<0.1),\ \mathbf{1}(x>1),\ \mathbf{1}(x>2)
\end{gathered}\right]
$$

값을 변환해서 분포가 달라지면 tree가 표본을 나누는 방식도 달라질 것 같습니다. 원래 값이 작은 순서대로 행을 늘어놓고, 값이 다른 두 이웃 사이에 선을 그어 봅시다. 변환한 뒤에도 대소 관계가 같으면 똑같은 자리에 선을 그을 수 있습니다. 한 번에 변수 하나만 쓰고 가능한 모든 경계값을 검사하는 tree라면, 이렇게 순서를 그대로 유지하는 변환으로는 새로운 분할이 생기지 않습니다.

예를 들어 `high_redshift`로 나눈 두 집단은 원래 값에 같은 기준을 적용해도 한 번에 나눌 수 있습니다. 반면 절댓값에 상한을 두면 음수 쪽과 양수 쪽에서 0에 가까운 값만 한꺼번에 고를 수 있습니다. 이 표는 직접 학습한 GBDT의 feature를 정리한 것입니다. 외부에서 가져온 RealMLP도 같은 변환을 썼는지는 확인하지 못했습니다.

`redshift`와 색지수의 상호작용도 중요합니다.

$$
\text{redshift} \times (u-z)
$$

같은 색 차이라도 redshift 구간에 따라 가장 가능성이 높은 class가 달라질 수 있기 때문입니다.

## **6. 천문 데이터의 구조를 읽는 EDA**

EDA에서는 관측값이 어떻게 만들어졌는지, **class 경계가 어디서 휘고 겹치는지** 살펴봅니다. 한 class에 관측값이 몰려 있는 feature도 예외가 얼마나 있는지 함께 확인해야 합니다.

범주형 변수와 class의 결합 정도는 Cramer's `V`로 요약할 수 있습니다.

$$
V
=
\sqrt{
\frac{\chi^2}
{n\cdot \min(r-1,\ c-1)}
}
$$

여기서 `r`과 `c`는 각각 분할표의 행과 열 개수입니다. 두 범주형 변수 모두 class와 뚜렷한 연관성을 보입니다.

| feature | class와의 Cramer's `V` | 의미 |
|---|---:|---|
| `galaxy_population` | `0.59349` | u−r를 2.2에서 나눈 두 구간 |
| `spectral_type` | `0.52480` | g−r를 나눈 네 구간 |

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-05-astro-categorical-class-rates.png" alt="PG S6E6 categorical class-rate heatmaps" width="92%">
</p>

`M`과 `O/B`는 각각 g−r가 1 이상인 구간과 0 미만인 구간입니다. 실제 별의 분광형을 나타내는 값이 아니므로 heatmap에서 `M`은 거의 모두 `GALAXY`이고 `O/B`는 `QSO` 쪽으로 치우친 결과도 이해할 수 있습니다. `Red_Sequence`도 대부분 `GALAXY`입니다. 다만 `Blue_Cloud`처럼 여러 class가 섞인 그룹도 있고, 다른 색 구간에도 소수 class가 남아 있습니다. 따라서 범주만 보고 label을 확정하기는 어렵습니다.

두 색지수를 축으로 그린 color-color diagram에서도 class가 일부 겹칩니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-06-astro-color-color-diagram.png" alt="PG S6E6 u-g versus g-r color-color diagram" width="82%">
</p>

두 축은 인접한 파장대 사이의 spectrum 기울기를 근사합니다.

$$
\Delta_{ug}=u-g,
\qquad
\Delta_{gr}=g-r
$$

`QSO`는 `g-r`가 낮은 곳에 많이 분포하고, `GALAXY`는 `g-r`가 높은 곳에 모여 있습니다. `STAR`는 그 사이에서 양쪽과 겹칩니다. 색지수 하나의 임계값만으로는 세 class를 구별하기 어려운 이유입니다.

`redshift` ECDF는 임계값이 필요한 구간을 더 분명하게 보여줍니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-07-astro-redshift-ecdf-by-class.png" alt="PG S6E6 redshift ECDF by class" width="78%">
</p>

class `c`의 ECDF는 다음과 같습니다.

$$
F_c(z)
=
P(\text{redshift}\le z\mid y=c)
$$

`STAR`의 ECDF는 `redshift`가 0에 가까운 곳에서 가파르게 올라갑니다. `GALAXY`는 주로 중간 구간에 분포하고, `QSO`는 `redshift`가 큰 쪽으로 긴 꼬리를 보입니다. `near_zero_redshift`, `high_redshift`, `very_high_redshift`는 이렇게 class별 분포가 달라지는 구간을 표시하는 flag입니다.

대회 데이터와 원본 참조 데이터의 ECDF도 비교해 보겠습니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-08-astro-dataset-ecdf.png" alt="PG S6E6 train test and original ECDF comparisons" width="94%">
</p>

대회 train/test는 `redshift`, `u-g`, `g-r`, `u-z`에서 거의 겹칩니다. 원본과 가장 크게 다른 곳은 `redshift`가 0에 가까운 구간입니다. g−r와 u−z도 분포 중간에서 차이가 벌어지다가 양 끝에서 다시 가까워지고, u−g는 거의 겹칩니다. 원본 `u`, `g`, `z`에는 `-9999` sentinel도 보입니다. 따라서 원본 데이터는 물리적 직관을 얻는 데는 유용하지만, 그대로 검증 기준으로 삼기에는 위험합니다.

`alpha`와 `delta`는 함께 천구상의 한 위치를 나타냅니다.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-06-02-pg-s6e6-eda-gbdt-artifact-blend/fig-09-astro-sky-projection.png" alt="PG S6E6 Mollweide projection of sky coordinates" width="84%">
</p>

가로축 눈금은 적경입니다. 투영할 때는 적경에서 180°를 빼서 180°가 가운데 오게 했습니다. 표본은 천구에 고르게 퍼져 있지 않고 실제로 관측한 영역에 모여 있습니다. 또 적경은 `0°/360°`에서 이어지므로 각도의 주기성을 반영한 encoding과 구면 좌표를 함께 사용합니다.

<details markdown="1">
<summary>코드: 하늘 좌표와 범주형 조합</summary>

```python
alpha_rad = np.deg2rad(out["alpha"])
delta_rad = np.deg2rad(out["delta"])

out["alpha_sin"] = np.sin(alpha_rad).astype("float32")
out["alpha_cos"] = np.cos(alpha_rad).astype("float32")
out["delta_sin"] = np.sin(delta_rad).astype("float32")
out["delta_cos"] = np.cos(delta_rad).astype("float32")

out["sky_x"] = out["delta_cos"] * out["alpha_cos"]
out["sky_y"] = out["delta_cos"] * out["alpha_sin"]
out["sky_z"] = out["delta_sin"]

out["spectral_population"] = (
    out["spectral_type"].astype(str)
    + "__"
    + out["galaxy_population"].astype(str)
)
out["spectral_highz"] = (
    out["spectral_type"].astype(str)
    + "__highz_"
    + out["high_redshift"].astype(str)
)
```

</details>

정리하면 다음과 같습니다.

| EDA에서 확인한 특징 | feature 설계에 반영한 내용 |
|---|---|
| 범주별 class 비율 차이 | 색 구간과 `redshift`의 조합을 시험합니다. |
| 색-색 평면의 겹침 | 여러 색지수와 flux-ratio 변환을 사용합니다. |
| class별 `redshift` ECDF | `redshift`에 basis expansion을 적용하고 threshold flag를 추가합니다. |
| train/test ECDF의 유사성 | 원본 참조 데이터보다 대회 OOF를 더 신뢰합니다. |
| 하늘 좌표의 관측 영역 | 각도의 주기성을 반영하고 구면 좌표를 추가합니다. |

## **7. 분포 이동 점검은 신뢰도 문제입니다**

Distribution shift를 살펴보는 이유는 OOF에서 측정한 성능을 test에서도 기대할 수 있을지 판단하기 위해서입니다.

Train과 test의 분포 차이가 큰 순서대로 정렬해도 상위 feature의 값이 모두 작았습니다.

| feature | Drift statistic |
|---|---:|
| `z` | `0.00666` |
| `r` | `0.00626` |
| `g` | `0.00606` |
| `i` | `0.00596` |
| `redshift` | `0.00311` |

수치형 feature의 분포 차이는 KS 통계량으로 측정합니다.

$$
D_{KS}
=
\sup_x
\left|
F_{\text{train}}(x)
-
F_{\text{test}}(x)
\right|
$$

범주형 feature에는 Jensen-Shannon distance를 사용합니다.

개별 feature를 하나씩 비교했을 때는 대회 train과 test 사이에 큰 drift가 보이지 않았습니다. 그래서 대회 데이터로 fold를 나누고, 같은 분할로 얻은 OOF 예측을 모델 비교에 사용합니다.

반면 원본 SDSS17 참조 데이터는 다릅니다. class 비율이 다르고, 대회 train과의 `redshift` KS도 훨씬 큽니다.

| 비교 | 신호 |
|---|---:|
| 원본 `STAR` 비율 - 대회 train `STAR` 비율 | `+0.07266` |
| 원본과 대회 데이터의 `redshift` KS | `0.19553` |

따라서 원본 참조 데이터는 feature를 해석하는 데 활용하고, 모델의 성능은 대회 데이터에서 검증합니다.

## **8. OOF가 있어야 믿을 수 있습니다**

서로 다른 모델의 확률 파일을 섞으려면 먼저 각 예측이 같은 기준으로 검증됐는지 확인해야 합니다.

행 `i`의 OOF 예측은 다음과 같이 정의됩니다.

$$
\hat{p}^{\text{OOF}}_i
=
f_{-k_i}(x_i)
$$

여기서 `k_i`는 행 `i`가 속한 validation fold이고, `f_{-k_i}`는 그 fold를 제외하고 학습한 모델입니다.

In-sample prediction은 모델이 이미 본 행에 대한 예측입니다. OOF prediction에서는 각 행을 학습에서 제외한 모델이 그 행을 예측합니다.

OOF의 역할은 네 가지입니다.

| OOF의 역할 | 의미 |
|---|---|
| 새 GBDT 모델 평가 | 학습 데이터가 검증에 섞이지 않도록 하고 각 모델이 점수에 얼마나 기여하는지 확인합니다. |
| 외부 artifact 검증 | 외부 확률 파일의 행/class 순서가 맞는지 확인합니다. |
| 상관관계에 따른 후보 선별 | OOF 확률을 비교해 비슷한 예측을 내는 모델을 찾습니다. |
| blending 가중치 탐색 | 대회 지표 기준으로 가중치를 찾습니다. |

외부 artifact를 고를 때는 public score만으로 판단하기 어렵습니다. 같은 기준으로 비교할 수 있는 OOF 확률 행렬과 그에 대응하는 test 확률 행렬이 모두 있어야 합니다.

## **9. 새 GBDT 모델은 내부 기준점입니다**

앞에서 만든 feature로 CatBoost, LightGBM, XGBoost를 학습했습니다. 각 모델의 OOF 점수는 다음과 같습니다.

| Model | OOF BA | OOF Log Loss |
|---|---:|---:|
| `public_xgboost` | `0.965352` | `0.098110` |
| `public_catboost` | `0.964304` | `0.112588` |
| `public_lightgbm` | `0.964266` | `0.095724` |

세 모델이 최종 blend에서 차지하는 비중은 작지만 다음과 같은 역할을 합니다.

1. feature engineering이 실제로 예측력을 갖는지 확인합니다.
2. 같은 절차로 다시 만들 수 있는 OOF와 test 예측 확률을 제공합니다.
3. Neural network 위주의 후보군에 tree 모델의 결정 경계를 더합니다.

GBDT의 단독 점수가 neural network보다 낮아도 두 모델이 틀리는 행은 다를 수 있습니다. GBDT가 일부 오류를 보완한다면 최종 blend에서 이 모델의 가중치를 0보다 크게 둘 이유가 생깁니다.

<details markdown="1">
<summary>코드: fold-safe GBDT 확률 생성</summary>

```python
for fold in range(N_FOLDS):
    trn_idx = np.where(fold_id != fold)[0]
    val_idx = np.where(fold_id == fold)[0]

    # Omitted here: CatBoost auto_class_weights and sample_weight for the other GBDTs.
    model.fit(X_train.iloc[trn_idx], y[trn_idx])

    oof[val_idx] = normalize_probs(
        model.predict_proba(X_train.iloc[val_idx])
    )
    test_probs += normalize_probs(
        model.predict_proba(X_test)
    ) / N_FOLDS
```

</details>

Test에서는 각 fold의 모델이 내놓은 예측을 합칩니다.

$$
\hat{p}^{\text{test}}
=
\frac{1}{K}
\sum_{k=1}^{K}
f_{-k}(x_{\text{test}})
$$

## **10. artifact blending은 2차 모델입니다**
{: id="10-아티팩트-블렌딩은-2차-모델입니다" }

단일 모델 중 OOF 점수가 가장 높았던 모델은 다음과 같습니다.

| 멤버 | 출처 | OOF BA |
|---|---|---:|
| `realmlp_pytorch_5fold_6epoch` | 첨부 artifact | `0.968129` |

최종 blend에서는 이 모델의 예측을 기준으로 다른 모델을 이용해 일부 오류를 보완합니다.

모델 `m`의 확률 벡터를 `p_m(x)`라고 하면 확률 blending은 다음과 같습니다.

$$
p_{\text{blend}}(x)
=
\sum_{m=1}^{M}
w_m p_m(x),
\qquad
w_m \ge 0,\quad
\sum_m w_m = 1
$$

최종 가중치를 보면 방향이 잘 드러납니다.

| 멤버 | 가중치 |
|---|---:|
| `realmlp_pytorch_5fold_6epoch` | `0.62239` |
| `public_lightgbm` | `0.18710` |
| `realmlp_seed2026_full_fullrows_fullorig_5fold` | `0.05725` |
| `public_catboost` | `0.05381` |
| high-score stack artifact | `0.03036` |
| RealMLP full artifact | `0.02729` |
| `public_xgboost` | `0.02071` |
| Cat artifact | `0.00110` |

가중치 대부분을 성능이 가장 좋은 artifact에 두고, GBDT와 나머지 artifact에는 작은 가중치를 주어 잔차를 보정합니다.

단일 모델의 점수가 이미 높다면 다른 모델이 어떤 오류를 보완할 수 있는지가 중요합니다. 이 차이를 활용하면 일부 class의 recall을 조금 더 높일 수 있습니다.

## **11. 상관 기반 가지치기는 가짜 다양성을 줄입니다**

별도로 학습한 모델이라도 OOF 예측의 상관관계가 매우 높을 수 있습니다. 같은 `redshift`, 색지수, 범주형 변수에서 비슷한 class 경계를 학습하기 때문입니다.

상관 기반 가지치기는 다음 값을 봅니다.

$$
\rho_{ij}
=
\operatorname{corr}
\left(
\operatorname{vec}(P_i^{OOF}),
\operatorname{vec}(P_j^{OOF})
\right)
$$

이미 선택한 모델과 OOF 확률이 거의 같으면서 점수는 더 낮은 모델을 제외하면 탐색할 조합이 줄어듭니다.

이렇게 후보를 줄인 뒤에도 남은 모델 간 상관관계는 높습니다.

| Pair | OOF Corr | Disagreement |
|---|---:|---:|
| RealMLP PyTorch vs public XGBoost | `0.990921` | `0.018535` |
| RealMLP PyTorch vs public CatBoost | `0.988360` | `0.022361` |
| RealMLP PyTorch vs public LightGBM | `0.989980` | `0.019027` |
| RealMLP PyTorch vs high-score stack | `0.985997` | `0.023951` |

이처럼 상관관계가 높아 가장 좋은 모델의 비중을 크게 유지한 채 나머지 가중치를 조정했습니다.

모델의 다양성을 판단할 때는 **OOF에서 서로 얼마나 다른 오류를 내는지** 살펴보는 편이 유용합니다.

## **12. class별 보정 계수는 지표에 맞춘 결정 규칙입니다**
{: id="12-클래스별-보정-계수는-지표에-맞춘-결정-규칙입니다" }

Blend로 얻은 확률을 label로 바꿀 때는 balanced accuracy에 맞춰 class별 보정 계수로 결정 경계를 조정할 수 있습니다.

$$
\hat{y}
=
\arg\max_c
\left[
\lambda_c p_c(x)
\right]
$$

선택된 보정 계수는 다음과 같습니다.

| class | 보정 계수 |
|---|---:|
| `GALAXY` | `0.770524` |
| `QSO` | `1.020000` |
| `STAR` | `1.275000` |

가장 흔한 `GALAXY`에는 작은 계수를, 표본 수가 가장 적은 `STAR`에는 큰 계수를 곱합니다.

입력 $x$에서 실제 class 확률을 $p(y=c\mid x)$, 각 class의 비율을 $\pi_c$라고 하겠습니다. 예측 확률이 train 분포에 맞게 보정돼 있다면 balanced accuracy를 최대화하려면 확률을 class 비율로 나눈 뒤 가장 큰 값을 고르면 됩니다.

$$
\hat y=\arg\max_c \frac{p(y=c\mid x)}{\pi_c}
$$

이 규칙대로라면 `STAR`의 계수는 `GALAXY`의 약 4.56배입니다. 하지만 class 가중치 $w_c$를 적용해 cross-entropy를 최소화하면 모델 출력은 $w_c\,p(y=c\mid x)$를 정규화한 값에 가까워집니다. GBDT는 학습 단계에서 이미 드문 class에 가중치를 더 줬습니다. 외부 RealMLP의 학습 조건은 확인할 수 없으므로 이것만으로 OOF에서 고른 계수의 비가 약 1.65인 이유를 설명하기는 어렵습니다. 여기서는 blend 출력을 판정용 점수로 해석합니다.

가령 은하, 퀘이사, 별의 점수가 각각 0.50, 0.15, 0.35라면 은하의 점수가 가장 높습니다. 표의 계수를 곱하면 점수는 약 0.385, 0.153, 0.446입니다. 제출할 label은 별로 바뀝니다. 세 점수의 합이 1일 필요는 없습니다.

최종 제출의 class 비율도 이 방향을 반영합니다.

| class | Train 비율 | 제출 비율 |
|---|---:|---:|
| `GALAXY` | `0.653818` | `0.632223` |
| `QSO` | `0.202899` | `0.208047` |
| `STAR` | `0.143283` | `0.159731` |

Train의 실제 비율과 비교하면 제출한 label에서는 가장 흔한 class의 비중이 줄고 가장 드문 class의 비중이 늘었습니다. Label의 비율만으로는 class별 recall이 어떻게 달라졌는지 알 수 없습니다.

{% include interactive/article-lab.html id="predictive-multipliers" %}

## **13. 제출 파일보다 확률 artifact가 중요합니다**
{: id="13-제출-파일보다-확률-아티팩트가-중요합니다" }

재사용 가능한 artifact는 다음 묶음입니다.

```text
OOF 확률 + test 확률 + manifest + 선택된 블렌딩 metadata
```

다음 실험에서는 이 묶음을 하나의 모델처럼 사용할 수 있습니다.

1. 이전 artifact를 읽습니다.
2. OOF로 검증합니다.
3. 새 GBDT 모델의 예측과 섞습니다.
4. 검증을 마친 확률을 새 artifact로 저장합니다.

선택된 출력은 다음과 같습니다.

| artifact | 종류 | OOF BA | OOF Log Loss | OOF Macro-F1 |
|---|---|---:|---:|---:|
| `eda03_gbdt_artifact_blend` | `selected:dirichlet_blend_22` | `0.969191` | `0.091453` | `0.952234` |

실행할 때마다 행 순서를 유지한 OOF와 test 확률을 남겨 두면 다음 실험에서 모델을 다시 학습하지 않고도 다른 조합을 시험할 수 있습니다. 최종 제출 파일만 남기면 선택한 label 외의 확률 정보는 사라집니다.

## **14. 전체 논리 정리**

전체 논리 흐름은 다음과 같습니다.

```text
평가지표 -> 피처의 의미 -> OOF 근거 -> 확률의 형태 -> 보정된 결정 규칙
```

먼저 관측값의 특성에 따라 feature를 만들었습니다.

| 관측 결과 | 모델에 반영한 내용 |
|---|---|
| `redshift`의 class 효과가 가장 큽니다. | `redshift`를 확장하고 색지수와의 상호작용을 만듭니다. |
| magnitude는 로그 스케일입니다. | 색지수와 flux ratio를 사용합니다. |
| 색-색 평면과 `redshift` ECDF는 class별로 다른 모양을 보입니다. | 하나의 임계값 규칙보다 구간별 비선형 모델이 필요합니다. |
| 천구에서 관측한 범위가 한정돼 있습니다. | 각도의 주기성과 구면상 위치를 encoding합니다. |
| 범주별 class purity가 높습니다. | 색 구간과 조합 feature의 효과를 ablation으로 확인합니다. |
| train/test의 단일 feature drift가 작습니다. | 원본 참조 데이터보다 대회 OOF를 더 신뢰합니다. |
| class 비율이 불균형합니다. | 일반 accuracy가 아니라 balanced accuracy를 최적화합니다. |

모델 선택과 가중치 조정에는 OOF 결과를 사용했습니다.

| OOF 검증 결과 | 모델에 반영한 내용 |
|---|---|
| RealMLP artifact의 단독 점수가 가장 높습니다. | 최종 blend에서 가장 큰 가중치를 줍니다. |
| GBDT는 다른 모델과 틀리는 행이 조금 다릅니다. | 일부 오류를 보정하는 데 사용합니다. |
| 여러 artifact의 OOF 예측이 비슷합니다. | 예측이 거의 같은 모델 중 점수가 낮은 쪽을 제외합니다. |
| class별 보정 계수가 BA를 개선합니다. | 최종 label 규칙을 class별 recall에 맞춥니다. |

최종 blend의 개선 폭은 다음과 같습니다.

$$
0.969191 - 0.968129 = 0.001062
$$

같은 OOF 데이터로 blend 가중치와 class별 계수를 조정하고 최종 후보 `dirichlet_blend_22`까지 골랐습니다. 따라서 0.969191이라는 점수와 0.001062의 개선 폭은 독립된 데이터에서 평가했을 때보다 낙관적일 수 있습니다.

## **15. 요약**

Artifact를 섞어 성능을 비교하려면 같은 fold 기준으로 학습과 검증을 분리하고, 각 모델의 예측을 같은 행과 class 순서로 맞춰야 합니다. 그다음 예측 간 상관관계를 확인하고 평가 지표에 맞춰 label을 정합니다.

관측 데이터부터 최종 제출까지의 과정을 요약하면 다음과 같습니다.

```text
적색편이와 색지수가 신호를 설명합니다.
OOF가 신뢰도를 설명합니다.
상관관계가 가지치기를 설명합니다.
클래스별 보정 계수가 최종 라벨을 설명합니다.
```

OOF에서 선택한 가중치가 어떤 역할을 했는지 확인하려면 blend 전후에 예측이 바뀐 행을 찾아 class별 recall을 비교하면 됩니다.
