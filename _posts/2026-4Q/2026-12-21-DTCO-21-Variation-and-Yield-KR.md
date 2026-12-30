---
title: "DTCO A · 평균 delay가 같아도 timing yield가 달라지는 이유"
description: "gate 여덟 개의 delay 분포가 각각 같아도 한 die 안에서 함께 느려지는 경향이 강하면 path delay의 편차가 커집니다. 도착 시한이 평균보다 늦다면 통과율이 떨어집니다."
date: 2026-12-21 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, static-timing-analysis, variation, yield]
topic: dtco
math: true
lang: ko
translation_key: dtco-21
series: dtco-from-scratch
series_order: 21
dtco_id: "21"
dtco_part: A
image:
  path: /assets/img/posts/dtco/21-cover.png
  alt: "같은 gate offset 32개를 두 방식으로 나누자 path delay가 달라집니다."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/21-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1078
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

두 공장에서 같은 종류의 gate를 만듭니다. 어느 쪽이든 gate delay의 평균은 12.5 ps, 표준편차는 2 ps입니다. Wafer에서 잘라 낸 칩 하나를 **die**라고 합니다. 각 die에 gate를 여덟 개씩 직렬로 연결하면 신호가 여덟 단계를 차례로 거치므로 두 공장 모두 path delay가 평균 100 ps입니다. 신호가 110 ps 안에 도착하는지만 검사하고 통과한 제품은 전부 출하한다고 합시다.

그런데 한 공장에서는 만들어 낸 제품의 약 96%를 출하할 수 있는 반면 다른 공장에서는 80%밖에 출하하지 못할 수 있습니다. 개별 gate를 수천 개씩 측정해도 놓칠 수 있는 정보가 뭘까요?

{% include dtco/notebook.html %}

## Gate를 측정할 때 어느 die에 있는지도 기록해야 하는 이유

첫 번째 공장에서는 gate마다 조금씩 다른 국소적인 공정 조건 때문에 delay가 달라진다고 합시다. 한 path 안에 느린 gate와 빠른 gate가 섞여 있을 수 있습니다. 두 번째 공장에서는 die 전체에 영향을 주는 공정 편차 때문에 같은 die의 gate들이 한꺼번에 느려지곤 합니다. 어느 die에서 측정했는지 구분하지 않고 값을 전부 섞어 놓으면 두 경우를 구별할 수 없습니다.

{% include dtco/diagram.html %}

## 동전으로 gate 두 개의 delay를 계산해 보면

잠시 gate 하나가 평균보다 2 ps 빠르거나 2 ps 느릴 확률이 반반이라고 합시다. 여기서 음수는 delay 자체가 아니라 **평균과의 차이**가 음수라는 뜻입니다. 두 gate에 대해 동전을 한 번씩 따로 던져 앞면이면 2 ps를 더하고 뒷면이면 2 ps를 뺍니다. 네 경우의 확률은 모두 같고, 두 gate의 편차를 합하면 각각 $+4,0,0,-4$ ps가 됩니다.

{% include dtco/diagram.html panel="2" %}

이번에는 동전을 한 번만 던져 두 gate에 똑같이 적용합니다. Gate 하나만 보면 여전히 빠를 확률과 느릴 확률이 같습니다. 그런데 두 gate를 합하면 평균과 정확히 일치하는 경우가 아예 없어집니다. 이 차이를 어떻게 숫자로 나타낼까요? 편차를 그대로 평균하면 두 실험 모두 영이 나옵니다. 빠른 경우와 느린 경우가 서로 상쇄되지 않게 먼저 제곱한 뒤 평균한 값이 **분산(variance)**입니다.

$$
\begin{aligned}
\text{separate: } &\frac{16+0+0+16}{4}=8\ \mathrm{ps}^2,\\
\text{shared: } &\frac{16+16}{2}=16\ \mathrm{ps}^2.
\end{aligned}
$$

다시 시간 단위로 비교하려고 제곱근을 취하면 **표준편차(standard deviation)**가 나옵니다. 각각 2.83 ps와 4 ps입니다. 동전을 따로 던지면 두 편차가 서로 독립이고, 한 번만 던져 함께 쓰면 두 편차가 똑같습니다. 그렇다면 편차의 일부만 공통인 경우는 어떻게 나타낼까요?

## 같은 die에 있는 gate들은 어느 정도 함께 느려질까?

Gate $i$의 delay가 평균에서 얼마나 벗어나는지를 두 요인으로 나눕니다. Die마다 공통으로 쓸 난수 $G$를 하나 뽑고, 각 gate에 쓸 난수 $L_i$를 따로 뽑습니다. 모두 평균이 0이고 분산이 1인 표준정규분포에서 서로 독립적으로 뽑습니다. Delay를 ps 단위로 나타내면 다음과 같습니다.

$$
\begin{aligned}
d_i&=12.5+2\sqrt{\rho}\,G\\
&\quad+2\sqrt{1-\rho}\,L_i .
\end{aligned}
$$

$0\le\rho\le1$ 범위에서 $\rho$를 바꾸면 두 요인이 분산에서 차지하는 비율만 달라집니다. 개별 gate의 delay 분포는 그대로입니다. $\rho=0$이면 gate마다 편차가 독립이고, $\rho=1$이면 같은 die의 모든 gate에 똑같은 편차가 생깁니다. 여기서 $\rho$는 서로 다른 두 gate의 delay 사이의 상관계수입니다.

예를 들어 $\rho=0.5$이면 두 요인이 **분산의 절반씩**을 차지합니다. 난수에 어떤 수를 곱하면 편차의 제곱에는 그 수의 제곱이 곱해집니다. 그래서 각각에 절반이 아니라 $\sqrt{0.5}$를 곱합니다. 두 요인은 서로 독립이므로 gate 하나의 분산은 ps의 제곱 단위로 $4(0.5+0.5)=4$가 됩니다.

왜 공통 요인이 차지하는 비율이 곧 상관계수일까요? 같은 die에서 서로 다른 두 gate의 편차를 곱한 다음 die 전체에 걸쳐 평균을 냅니다. 개별 편차가 들어간 항은 서로 독립이고 평균이 영인 난수끼리 곱하므로 평균을 내면 사라집니다. 남는 건 두 gate에 공통인 편차를 제곱한 항의 평균입니다. 이를 두 gate의 표준편차의 곱으로 나누면 전체 분산에서 공통 요인이 차지하는 비율이 됩니다.

정규분포는 종 모양의 곡선이 양쪽으로 끝없이 이어집니다. 아주 멀리 가면 물리적으로 불가능한 음의 delay에도 확률이 배정됩니다. 이 모델로는 동작점 부근의 작은 편차를 분석할 수 있지만 극히 드문 불량까지 예측하는 건 무리입니다. 한 단계의 slew가 달라져서 다음 단계의 delay에 미치는 영향은 무시했습니다. 실제로는 [Chang과 Sapatnekar의 statistical timing 분석](https://experts.umn.edu/en/publications/statistical-timing-analysis-under-spatial-correlations/)처럼 gate 사이의 거리나 방향에 따라 상관관계가 달라질 수 있습니다.

## Path delay의 분포에서 timing yield 구하기

공통 편차는 같은 부호로 여덟 번 더해지므로 이 항의 분산은 gate 수의 **제곱**에 비례합니다. 서로 독립인 항은 분산을 더하면 됩니다. Path delay $T=\sum_i d_i$는 평균이 100 ps인 정규분포를 따르며 표준편차는 다음과 같습니다.

$$
\sigma_T=2\sqrt{8^2\rho+8(1-\rho)}\ \mathrm{ps}.
$$

첫 번째 공장에서는 편차가 서로 독립이라고 합시다. Path delay의 표준편차는 5.66 ps입니다. 두 번째 공장에서는 상관계수를 0.5로 두면 표준편차가 12 ps로 늘어납니다. 넉넉해 보였던 10 ps의 여유가 이제는 표준편차보다도 작습니다.

두 번째 공장에서 $G=1$인 die를 보면 개별 편차를 더하기 전부터 gate 하나당 $\sqrt{2}$ ps가 더 걸립니다. Path 전체로는 약 11.31 ps입니다. 이 die에서는 개별 편차가 완벽하게 상쇄돼도 이미 도착 시한을 넘깁니다. 그래서 때로는 gate를 더 많이 측정하는 것보다 측정한 값이 어느 die에서 나왔는지 기록해 두는 게 더 중요합니다.

{% include dtco/diagram.html panel="3" %}

이 검사에서 **timing yield**는 정해진 시간 $t$ 안에 신호가 도착할 확률입니다. $\Phi(z)$는 표준정규분포 곡선에서 $z$까지 왼쪽 면적을 뜻합니다. 도착 시한에서 평균을 빼고 path의 표준편차로 나누면 어느 지점까지의 면적을 구하면 될지 알 수 있습니다.

$$
Y(t)=\Pr(T\le t)=\Phi\left(\frac{t-100}{\sigma_T}\right).
$$

110 ps를 기준으로 두 경우의 통과율은 각각 96.15%와 79.77%입니다. 여기서 분포가 넓어질수록 통과율이 떨어지는 이유는 도착 시한이 **평균보다 늦기** 때문입니다. 평균을 기준으로 잡으면 대칭인 연속분포에서는 폭과 무관하게 절반씩 나뉩니다.

이번에는 도착 시한을 90 ps로 바꾸고 correlation을 조절해 보세요. 평균보다 훨씬 빠른 제품만 통과할 수 있죠. 분포가 넓어지면 유난히 느린 제품도 늘지만 **유난히 빠른 제품도 늘어납니다**. 그래서 시한을 어디에 두느냐에 따라 수율이 오르기도 하고 떨어지기도 합니다. 거의 모든 제품이 통과해야 하는데 평균부터 목표에 못 미친다면 편차만 조절해서는 해결하기 어렵습니다.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>표준편차에 제곱근이 들어가는 이유</summary>

분산은 평균에서 벗어난 정도를 제곱한 뒤 평균한 값입니다. 편차의 합을 제곱해 전개해 보면 서로 독립인 국소 편차끼리 곱한 항은 평균이 0입니다. 반면 같은 공통 항이 반복해서 곱해진 부분은 사라지지 않습니다. $N$단으로 연결하고 각 단계의 표준편차가 $\sigma$라면 다음과 같습니다.

$$
\operatorname{Var}(T)=N\sigma^2+N(N-1)\rho\sigma^2.
$$

따라서 gate당 **평균** delay의 표준편차는 $\sigma\sqrt{\rho}$에 가까워집니다. $N$이 아무리 커져도 모든 gate에 공통인 편차는 평균을 내서 없앨 수 없습니다.

</details>

## 두 공장의 결과를 직접 재현해 보기

가상의 die를 많이 만들어 같은 검사를 통과한 비율을 세면 **Monte Carlo** 방식으로 yield를 추정할 수 있습니다. 배열의 한 행은 die 하나, 각 열은 gate 하나에 해당합니다. 한 행의 여덟 열에 모두 같은 공통 난수를 씁니다. 이 값을 gate마다 따로 뽑아 버리면 두 번째 공장도 첫 번째 공장과 같은 결과가 나옵니다.

```python
import numpy as np
from statistics import NormalDist

rng = np.random.default_rng(21)
n = 100_000
global_shift = rng.standard_normal((n, 1))
local_shift = rng.standard_normal((n, 8))
for rho in (0, .5, 1):
    gate = 12.5 + 2*(np.sqrt(rho)*global_shift
                     + np.sqrt(1-rho)*local_shift)
    path = gate.sum(axis=1)
    model = NormalDist(100, float(2*np.sqrt(64*rho + 8*(1-rho))))
    estimate = np.mean(path <= 110)
    print(rho, round(estimate, 4), round(model.cdf(110), 4))
    assert abs(estimate-model.cdf(110)) < .005
```

<details markdown="1">
<summary>simulation과 계산식은 얼마나 비슷해야 할까요?</summary>

통과한 die를 1, 탈락한 die를 0으로 표시합니다. 통과 확률이 $p$이면 이 값의 평균은 $p$, 분산은 $p(1-p)$입니다. 서로 독립적으로 뽑은 die $n$개의 평균을 내면 분산은 $n$으로 나눈 만큼 작아집니다. $p\approx0.8$이고 표본이 100,000개라면 통과율 추정치의 표준편차는 약 0.00126, 즉 0.126%p입니다. 코드의 허용 오차 0.005는 이런 통계적 편차를 감안한 값이지 어떤 random seed에서나 지켜진다는 보장은 없습니다.

반대로 실제 불량률이 백만 개 중 하나라면 십만 번을 실험해도 불량이 하나도 안 나올 때가 많습니다. 각 실험이 독립이라면 그 확률은 $(1-10^{-6})^{100000}\approx0.905$입니다. 불량이 관찰되지 않았다고 해서 불량이 없다고 결론 내릴 수는 없죠.

</details>

계산식과 코드 결과가 일치하면 가정한 모델을 코드로 제대로 구현했는지 확인할 수 있습니다. 모델 자체가 현실에 맞는지 알려면 die 식별 정보와 gate 위치, load, 동작 조건을 보존한 측정값이 필요합니다. Timing corner에 ‘slow’라고 적혀 있어도 이런 조건이 얼마나 자주 나타나는지는 알 수 없습니다. Corner는 분석할 조건을 지정할 뿐입니다. Yield를 계산하려면 분포와 불량 판정 기준이 필요합니다.

## Timing yield와 칩 전체의 yield, 장기 reliability는 어떻게 다를까?

두 path가 각각 99%의 확률로 검사를 통과한다고 합시다. 두 path의 불량이 서로 독립이면 98.01%의 die에서 둘 다 통과합니다. 반대로 두 path에서 늘 같은 die만 탈락한다면 99%가 통과합니다. Block 전체로는 짧은 path의 hold 검사까지 필요한 조건을 **동시에** 만족해야 합니다. 여러 path가 cell을 공유하거나 같은 공정 편차의 영향을 받으면 simulation에서도 한 die 안에서 같은 값을 써야 합니다. 여기에 결함이나 memory 불량, 수리 가능 여부에 따라 최종 수율이 다시 달라집니다.

수율은 원가에도 직접 영향을 줍니다. Wafer 한 장의 가격이 $W$이고 여기서 얻는 die $N$개 중 양품 비율이 $Y$라면, 검사와 패키징 전 양품 하나당 wafer 비용은 약 $W/(NY)$입니다. Die를 작게 만들면 한 장에서 더 많이 얻을 수 있지만 공정이 까다로워져 양품 비율이 낮아질 수도 있습니다. 이때 $Y$는 여덟 gate만의 통과율이 아니라 die 전체의 수율입니다.

출하할 때는 정상이더라도 오래 쓰다 보면 timing을 만족하지 못할 수 있습니다. 전기적 stress를 받으면 bias temperature instability 때문에 threshold voltage가 달라질 수 있고, 변화 폭은 그동안 어떻게 사용했는지에 따라 달라집니다. [IBM의 장기 측정 연구](https://research.ibm.com/publications/long-term-nbti-degradation-under-real-use-conditions-in-ibm-microprocessors)에서는 실제 processor에서 이런 영향을 살펴봤습니다. 계산할 때 일정한 delay를 더해 보면 시간 여유가 얼마나 남는지는 알 수 있지만 수명까지 예측할 수는 없습니다.

<details markdown="1">
<summary>연습: path의 99%가 통과하려면 도착 시한을 얼마로 정해야 할까요?</summary>

$\rho=0.5$에서 99번째 백분위수는 $100+2.326\times12\approx127.9$ ps입니다. 분산은 그대로 두고 aging으로 단계마다 0.5 ps가 더 걸린다고 가정하면 필요한 시간은 4 ps 늘어난 131.9 ps입니다. Die마다 늘어나는 시간이 다르거나 어떤 gate가 오래 stress를 받았는지에 따라 결과가 달라진다면 분포 자체를 다시 구해야 합니다.

</details>

한 timing corner에서 검사하면 그 조건에서 path가 통과하는지는 알 수 있습니다. 출하할 수 있는 칩이 몇 개나 될지 알려면 어떤 gate들이 함께 느려지는지, 한 die에서 어떤 검사를 모두 통과해야 하는지도 알아야 합니다. Memory array에서는 수백만 개의 cell 중 하나만 잘못 동작해도 bit를 잃을 수 있습니다.
