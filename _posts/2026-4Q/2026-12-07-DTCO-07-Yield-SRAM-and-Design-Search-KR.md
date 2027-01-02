---
title: "DTCO 07 - 설계대로 동작하는 칩은 몇 개나 나올까? Timing yield와 SRAM"
description: "카메라 회로가 제시간에 계산을 마쳐도 SRAM에서 데이터를 잘못 읽으면 영상이 깨집니다. 어떤 조건에서 문제가 생기는지 확인하고 남은 시간에 검증할 설계를 고릅니다."
date: 2026-12-10 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, static-timing-analysis, variation, yield, cmos, sram, bayesian-optimization, optimization, ppa]
topic: dtco
math: true
lang: ko
translation_key: dtco-07
series: dtco-from-scratch
series_order: 7
dtco_id: "07"
dtco_units: ["21-Variation-and-Yield","22-SRAM","23-Sequential-Optimization"]
image:
  path: /assets/img/posts/dtco/21-cover.png
  alt: "두 gate의 delay가 독립적으로 변할 때와 함께 변할 때를 비교한 확률 분포."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/21-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1010
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

대표적인 공정 조건으로 timing을 계산했더니 카메라가 400 ps마다 pixel 하나를 처리할 수 있었습니다. 실제로 만든 칩 중에서도 이 시간을 맞추는 제품이 얼마나 될까요? 필터 옆에는 앞에서 읽은 영상을 몇 줄씩 보관하는 메모리도 있습니다. 연산이 아무리 빨라도 메모리에서 한 줄이라도 제대로 읽지 못하면 카메라에 쓸 수 없습니다.

우선 신호가 gate 여덟 개를 차례로 거치는 path 하나만 봅시다. Wafer에서 잘라 낸 칩 하나를 **die**라고 합니다. 한 주기 중 다른 부분에 290 ps가 필요해서 이 path에 쓸 수 있는 시간은 110 ps입니다. 나머지 회로에서 걸리는 시간은 일정하다고 가정하고, die마다 이 시간 안에 신호가 도착하는지만 검사합니다.

두 공장에서 같은 칩을 만듭니다. 두 곳 모두 gate 하나의 delay는 평균 12.5 ps, 표준편차 2 ps입니다. 여기서 2 ps는 gate별 delay가 얼마나 흩어져 있는지를 나타내는 값이지, 아무리 늦어도 평균보다 2 ps 더 걸린다는 뜻은 아닙니다. 여덟 단계를 거치면 평균 100 ps가 걸립니다. 이제 칩 하나하나를 들여다봅시다. 칩 하나를 die라고 합니다. 빠른 gate와 느린 gate가 die마다 비슷하게 섞여 있다면 정해진 시간 안에 신호가 도착하는 die의 비율도 두 공장에서 비슷할 것 같습니다. 그런데 같은 검사를 해 보면 한 공장에서는 약 96%가 통과하고 다른 공장에서는 80%밖에 통과하지 못할 수도 있습니다. 왜 차이가 날까요? **어떤 gate들이 같은 die에 있었는지**부터 확인해 봅시다.

{% include dtco/notebook.html %}

## 같은 설계로 만든 칩마다 delay가 다른 이유
{: #unit-21 }

각 공장의 gate delay를 작은 값부터 차례로 정리하면 두 목록이 비슷해 보입니다. 이번에는 같은 die에서 측정한 값끼리 한 줄에 놓고 여덟 개를 모두 더해 봅시다. Gate마다 조금씩 다른 공정 조건이 주된 원인이라면 한 줄에 느린 gate와 빠른 gate가 섞여 있을 수 있습니다. 반면 die 전체가 공정 편차의 영향을 받으면 느린 gate가 한 줄에 몰립니다. 이런 die에서는 신호가 예상보다 한참 늦게 도착할 수 있습니다.

{% include dtco/diagram.html unit="21" %}

### Gate 두 개의 delay를 동전 던지기로 정해 보면

Gate를 두 개만 남기고 각 gate가 평균보다 2 ps 빠르거나 2 ps 느릴 확률이 반반이라고 합시다. 음수는 delay가 음수라는 뜻이 아니라 **평균보다 빠르다**는 뜻입니다. Gate마다 동전을 한 번씩 던져 앞면이면 2 ps를 더하고 뒷면이면 2 ps를 뺍니다. 네 경우의 확률은 모두 같고 두 gate의 편차를 합하면 각각 $+4,0,0,-4$ ps입니다.

{% include dtco/diagram.html unit="21" panel="2" %}

이번에는 die당 동전을 한 번만 던지고 그 결과를 두 gate에 똑같이 적용합니다. Gate 하나만 보면 여전히 빠를 확률과 느릴 확률이 같습니다. 그런데 전체 delay가 평균과 정확히 일치하는 경우가 없어졌습니다. 평균보다 늦지만 않으면 통과라고 할 때, 동전을 따로 던지면 네 경우 중 세 경우가 통과하지만 한 번만 던지면 두 경우 중 하나만 통과합니다.

이렇게 결과가 다른데도 편차의 평균은 양쪽 모두 영입니다. 빠른 경우와 느린 경우가 서로 상쇄되지 않도록 편차를 먼저 제곱하고 평균을 구하면 **분산(variance)**이 됩니다.

$$
\begin{aligned}
\text{separate: } &\frac{16+0+0+16}{4}=8\ \mathrm{ps}^2,\\
\text{shared: } &\frac{16+16}{2}=16\ \mathrm{ps}^2.
\end{aligned}
$$

제곱근을 취하면 시간 단위로 비교할 수 있는 **표준편차(standard deviation)**가 나옵니다. 두 경우에 각각 2.83 ps와 4 ps입니다. 동전을 따로 던지면 두 편차가 서로 독립이고 한 번만 던지면 편차가 똑같습니다. 일부만 공통으로 작용하는 경우는 어떻게 계산할까요?

### 같은 die에 있는 gate들은 어느 정도 함께 느려질까?

다시 여덟 개의 gate가 있는 회로로 돌아갑시다. 소자 하나의 치수가 달라지면 그 소자에만 영향이 있을 수 있지만 die 전체의 공정 조건이 달라지면 여덟 개가 모두 영향을 받습니다. 두 효과를 함께 계산하려고 이번에는 동전 대신 종 모양의 분포에서 난수를 뽑습니다. 평균이 0이고 분산이 1인 **표준정규분포**를 씁니다. Die마다 공통으로 쓸 난수 $G$를 하나 뽑고, 각 gate에 쓸 난수 $L_i$를 서로 독립적으로 뽑습니다. 공통 난수와도 독립입니다. Gate의 delay를 ps 단위로 다음과 같이 정합니다.

$$
\begin{aligned}
d_i&=12.5+2\sqrt{\rho}\,G\\
&\quad+2\sqrt{1-\rho}\,L_i .
\end{aligned}
$$

$0\le\rho\le1$ 범위에서 $\rho$를 바꾸면 두 요인이 분산에서 차지하는 비율만 달라집니다. 개별 gate의 delay 분포는 그대로입니다. $\rho=0$이면 gate마다 편차가 독립이고, $\rho=1$이면 같은 die의 모든 gate에 똑같은 편차가 생깁니다. 여기서 $\rho$는 서로 다른 두 gate의 delay 사이의 상관계수입니다.

예를 들어 $\rho=0.5$이면 두 요인이 **분산의 절반씩**을 차지합니다. 난수에 어떤 수를 곱하면 편차의 제곱에는 그 수의 제곱이 곱해집니다. 그래서 각각에 절반이 아니라 $\sqrt{0.5}$를 곱합니다. 두 요인은 서로 독립이므로 gate 하나의 분산은 ps의 제곱 단위로 $4(0.5+0.5)=4$가 됩니다.

왜 공통 요인이 차지하는 비율이 곧 상관계수일까요? 같은 die에서 서로 다른 두 gate의 편차를 곱한 다음 여러 die에 걸쳐 평균을 냅니다. 개별 편차가 들어간 항은 평균이 영이고 서로 독립인 두 값을 곱하므로 평균을 내면 사라집니다. 공통 편차를 제곱한 항 $4\rho G^2$만 남습니다. $G^2$의 평균은 1이므로 두 편차를 곱한 값의 평균, 즉 **covariance**는 ps의 제곱 단위로 $4\rho$입니다. 이를 같은 단위로 쓴 두 표준편차의 곱 $2\times2=4$로 나누면 단위가 사라지고 상관계수 $\rho$가 나옵니다.

정규분포의 양 끝은 한없이 이어집니다. 확률은 작지만 물리적으로 불가능한 음의 delay도 나올 수 있으니 이 모델로는 동작점 근처의 작은 편차만 다룹니다. 극히 드문 불량까지 예측하기에는 무리가 있습니다. 앞 단계의 slew 변화가 다음 단계의 delay에 미치는 영향도 무시했습니다. 실제로는 [Chang과 Sapatnekar의 statistical timing 분석](https://experts.umn.edu/en/publications/statistical-timing-analysis-under-spatial-correlations/)처럼 gate 사이의 거리나 방향에 따라 상관관계가 달라질 수 있습니다.

### 110 ps 안에 신호가 도착할 확률은?

공통 편차는 같은 부호로 여덟 번 더해지므로 이 항의 분산은 gate 수의 **제곱**에 비례합니다. 서로 독립인 항은 분산을 더하면 됩니다. Path delay $T=\sum_i d_i$는 평균이 100 ps인 정규분포를 따르며 표준편차는 다음과 같습니다.

$$
\sigma_T=2\sqrt{8^2\rho+8(1-\rho)}\ \mathrm{ps}.
$$

첫 번째 공장에서는 편차가 서로 독립이라고 합시다. Path delay의 표준편차는 5.66 ps입니다. 두 번째 공장에서는 상관계수를 0.5로 두면 표준편차가 12 ps로 늘어납니다. 넉넉해 보였던 10 ps의 여유가 이제는 표준편차보다도 작습니다.

두 번째 공장에서 $G=1$인 die를 보면 개별 편차를 더하기 전부터 gate 하나당 $\sqrt{2}$ ps가 더 걸립니다. Path 전체로는 약 11.31 ps입니다. 이 die에서는 개별 편차가 완벽하게 상쇄돼도 이미 도착 시한을 넘깁니다. 그래서 때로는 gate를 더 많이 측정하는 것보다 측정한 값이 어느 die에서 나왔는지 기록해 두는 게 더 중요합니다.

{% include dtco/diagram.html unit="21" panel="3" %}

이 검사에서 **timing yield**는 생산한 die 중 정해진 시간 $t$ 안에 신호가 도착하는 비율을 뜻합니다. 종 모양 곡선의 높이는 확률밀도입니다. 어떤 구간에 die가 얼마나 몰려 있는지 보려면 그 구간에서 곡선 아래의 **면적**을 구해야 합니다. 그래프에서 세로선 왼쪽의 면적이 통과할 확률이고 오른쪽이 탈락할 확률입니다. 같은 정규분포 표로 두 공장의 결과를 구하려면 주어진 시간에서 평균을 빼고, 남은 시간이 각 공장 표준편차의 몇 배인지 계산하면 됩니다. $\Phi(z)$를 표준정규분포에서 $z$까지의 면적이라고 하면 다음과 같습니다.

$$
Y(t)=\Pr(T\le t)=\Phi\left(\frac{t-100}{\sigma_T}\right).
$$

시간 여유가 첫 번째 공장에서는 표준편차의 약 $10/5.66=1.77$배이고 두 번째 공장에서는 $10/12\approx0.83$배에 불과합니다. 110 ps 안에 신호가 도착할 확률은 각각 96.15%, 79.77%입니다. 평균을 기준으로 삼으면 두 공장 모두 절반이 통과합니다. 동전 던지기와 달리 연속분포에서는 평균과 정확히 같을 확률이 영이기 때문입니다.

이번에는 도착 시한을 90 ps로 바꾸고 correlation을 조절해 보세요. 평균보다 훨씬 빠른 제품만 통과할 수 있죠. 분포가 넓어지면 유난히 느린 제품도 늘지만 **유난히 빠른 제품도 늘어납니다**. 그래서 시한을 어디에 두느냐에 따라 수율이 오르기도 하고 떨어지기도 합니다. 거의 모든 제품이 통과해야 하는데 평균부터 목표에 못 미친다면 편차만 조절해서는 해결하기 어렵습니다.

{% include dtco/experiment.html lab="21" %}

<details markdown="1">
<summary>표준편차에 제곱근이 들어가는 이유</summary>

분산은 평균에서 벗어난 정도를 제곱한 뒤 평균한 값입니다. 편차의 합을 제곱해 전개해 보면 서로 독립인 국소 편차끼리 곱한 항은 평균이 0입니다. 반면 같은 공통 항이 반복해서 곱해진 부분은 사라지지 않습니다. $N$단으로 연결하고 각 단계의 표준편차가 $\sigma$라면 다음과 같습니다.

$$
\operatorname{Var}(T)=N\sigma^2+N(N-1)\rho\sigma^2.
$$

따라서 gate당 **평균** delay의 표준편차는 $\sigma\sqrt{\rho}$에 가까워집니다. $N$이 아무리 커져도 모든 gate에 공통인 편차는 평균을 내서 없앨 수 없습니다.

</details>

### Gate 한 개씩이 아니라 die 단위로 simulation하기

가상의 die를 많이 만들어 검사를 통과하는 비율을 세는 게 **Monte Carlo simulation**입니다. 아래 코드에서 배열의 한 행은 die 하나, 각 열은 gate 하나에 해당합니다. 한 행의 여덟 열에서 공통 난수는 같은 값을 쓰고 개별 난수만 다르게 뽑습니다. 공통 난수마저 gate마다 따로 뽑으면 두 번째 공장도 첫 번째 공장과 같은 분포가 나옵니다.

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

### 한 path의 통과율만으로 칩 전체의 yield를 알 수 없는 이유

Die 10,000개에서 두 path를 검사했더니 각각 99%가 통과했습니다. Path마다 100개씩 탈락했는데, 양쪽 모두 같은 100개가 탈락했을까요? 두 path의 불량이 독립이라면 둘 다 통과할 확률은 98.01%입니다. 같은 die에서만 두 path가 불량이면 99%가 통과합니다. 반대로 불량이 하나도 겹치지 않으면 98%만 통과합니다.

칩을 쓰려면 짧은 path의 hold 검사까지 필요한 조건을 **동시에** 만족해야 합니다. 여러 path가 cell을 공유하거나 같은 공정 편차의 영향을 받으면 simulation에서도 한 die 안에서 같은 값을 써야 합니다. 여기에 결함이나 메모리 불량을 어떻게 처리하느냐에 따라 최종 수율이 다시 달라집니다.

수율은 원가에도 직접 영향을 줍니다. Wafer 한 장의 가격이 $W$이고 여기서 얻는 die $N$개 중 양품 비율이 $Y$라면, 검사와 패키징 전 양품 하나당 wafer 비용은 약 $W/(NY)$입니다. Die를 작게 만들면 한 장에서 더 많이 얻을 수 있지만 공정이 까다로워져 양품 비율이 낮아질 수도 있습니다. 이때 $Y$는 여덟 gate만의 통과율이 아니라 die 전체의 수율입니다.

출하할 때는 정상이더라도 오래 쓰다 보면 timing을 만족하지 못할 수 있습니다. 전기적 stress를 받으면 bias temperature instability 때문에 threshold voltage가 달라질 수 있고, 변화 폭은 그동안 어떻게 사용했는지에 따라 달라집니다. [IBM의 장기 측정 연구](https://research.ibm.com/publications/long-term-nbti-degradation-under-real-use-conditions-in-ibm-microprocessors)에서는 실제 processor에서 이런 영향을 살펴봤습니다. 계산할 때 일정한 delay를 더해 보면 시간 여유가 얼마나 남는지는 알 수 있지만 수명까지 예측할 수는 없습니다.

<details markdown="1">
<summary>연습: path의 99%가 통과하려면 도착 시한을 얼마로 정해야 할까요?</summary>

이번에는 통과율을 99%로 정하고 거꾸로 시간을 구합니다. 표준정규분포 표에서 $\Phi(z)=0.99$가 되는 $z$를 찾으면 약 2.326입니다. $\rho=0.5$에서 99번째 백분위수는 $100+2.326\times12\approx127.9$ ps입니다. 분산은 그대로 두고 aging으로 단계마다 0.5 ps가 더 걸린다고 가정하면 필요한 시간은 4 ps 늘어난 131.9 ps입니다. Die마다 늘어나는 시간이 다르거나 어떤 gate가 오래 stress를 받았는지에 따라 결과가 달라진다면 분포 자체를 다시 구해야 합니다.

</details>

카메라에서 이 path에 주어진 시간은 정해져 있습니다. 두 번째 공장에서 편차는 그대로 두고 99%를 통과시키려면 평균 delay를 약 $110-2.326\times12=82.1$ ps까지 줄여야 합니다. 평균만 보고 통과 여부를 따질 때와는 설계 목표부터 달라집니다. 게다가 연산 회로가 아무리 빨라도 메모리에서 엉뚱한 pixel을 읽어 오면 소용이 없습니다. 그러면 메모리에서는 무엇을 불량으로 봐야 할까요?

## SRAM에 pixel을 저장하고 읽는 과정
{: #unit-22 }

센서에서 막 들어온 pixel을 바로 위에 있는 pixel과 비교하는 필터를 생각해 봅시다. 위쪽 줄의 데이터는 이미 지나갔습니다. 따라서 한 줄을 메모리에 저장해 두었다가 같은 열에 있던 값을 읽고, 그 자리에 새로 들어온 값을 써 두어야 다음 줄을 처리할 수 있습니다. 연산 회로가 아무리 빨라도 메모리가 따라오지 못하면 매 cycle마다 결과를 낼 수 없습니다.

위쪽 pixel의 한 bit가 0이라고 합시다. 이 값을 저장하는 회로인 cell 안에는 전압이 ground에 가까운 node가 있습니다. 그런데 이 값을 읽으려면 그 node에 방금 **높은 전압으로 충전한** 긴 배선을 연결합니다. 읽으려다가 오히려 저장한 값이 바뀌지는 않을까요?

그래서 배선을 두 가닥 준비해 같은 전압으로 충전합니다. 한쪽 전압을 조금만 낮춰도 어느 쪽이 더 낮은지 판별할 수 있다면 ground까지 방전될 때보다 훨씬 일찍 읽을 수 있습니다. 이제 두 가지를 따로 확인해야 합니다. 읽는 도중에 저장한 값이 바뀔 수도 있고, 값은 멀쩡한데 회로에서 잘못 읽을 수도 있습니다.

### 주소를 고르는 배선과 데이터를 읽는 배선

영상 한 줄을 보관하는 데 **static random-access memory(SRAM)**를 쓸 수 있습니다. *Random access*는 앞의 데이터를 차례로 읽지 않고 주소만 지정해 원하는 위치에 바로 접근할 수 있다는 뜻입니다. *Static*은 전원을 공급하고 동작 조건을 지키면 값을 주기적으로 다시 쓰는 refresh가 필요 없다는 뜻입니다. 대기 중에도 전류가 조금씩 흐르고 전원을 오래 꺼 두면 데이터가 사라집니다.

한 줄에 pixel이 네 개밖에 없고 한 pixel이 두 bit인 작은 영상을 가정합시다. 주소 하나로 한꺼번에 읽고 쓰는 데이터 단위를 **word**라고 합니다. 여기서는 pixel 하나가 한 word입니다. 주소로 이진수 `10`을 넣으면 **row decoder**라는 회로가 위에서 세 번째 가로선의 전압을 올립니다. 그러면 그 행에 있는 두 cell이 동시에 선택됩니다. 각 cell에 저장된 값은 열마다 한 쌍씩 있는 세로선을 통해 읽습니다.

{% include dtco/diagram.html unit="22" panel="4" %}

가로선이 **wordline(WL)**입니다. 세로로 나란히 그린 **bitline** 두 가닥은 BL과 BLB라고 부릅니다. 열마다 한 쌍씩 있고, 같은 열에 속한 cell들이 이 두 선을 함께 씁니다. 두 선 중 어느 쪽 전압이 높은지 판별하는 회로가 **sense amplifier**입니다. 반대로 값을 쓸 때는 **write driver**가 두 선에 원하는 전압을 걸어 줍니다. 이 그림에서는 열마다 읽기 회로가 따로 있지만, 큰 메모리에서는 여러 열 중 하나를 골라 읽기 회로를 함께 쓰기도 합니다. [MIT Computation Structures의 SRAM 구조 설명][array]

그림에서 `10`은 **어디를 읽을지** 정하는 주소이고 `01`은 **그곳에 저장된 값**입니다. 여기서 메모리의 한 행은 사진 한 줄이 아니라 pixel 하나에 해당합니다. 사진에서 오른쪽으로 한 칸 옮기려면 메모리에서는 그다음 행을 선택해야 합니다.

### Inverter 두 개로 어떻게 값을 기억할까?

왼쪽 bit를 저장한 cell을 확대해 봅시다. CMOS inverter 하나에는 transistor가 두 개 들어갑니다. 입력이 high이면 출력을 ground에 연결하는 NMOS가 켜집니다. 이쪽이 **pull-down**입니다. 입력이 low이면 출력을 전원에 연결하는 PMOS가 켜집니다. 이쪽이 **pull-up**입니다. 두 inverter의 출력을 각각 상대편 입력에 연결합니다. 이제 $Q$가 low일 때 $\bar Q$는 high가 되고, 이 높은 전압 덕분에 $Q$는 계속 low로 유지됩니다. 두 node의 high와 low를 맞바꿔도 그 상태가 유지됩니다.

전압이 두 개지만 서로 독립된 값이 아니라 **한 bit**를 나타냅니다. 여기에 양쪽 node를 bitline에 연결해 줄 NMOS 스위치를 하나씩 붙입니다. 안쪽의 네 소자에 바깥의 **access transistor** 두 개를 더하면 총 여섯 개입니다. 그래서 **6T SRAM**이라고 부릅니다.

{% include dtco/diagram.html unit="22" %}

그림을 보고 어느 transistor가 켜져 있는지 먼저 짚어 볼까요? $Q$가 low이면 위쪽 inverter의 PMOS가 켜져 $\bar Q$를 high로 유지합니다. 이 전압 덕분에 아래쪽 inverter의 NMOS가 켜져 $Q$가 low로 유지되죠. 배선을 연결해 $Q$의 전압을 올리려고 하면 **이미 켜져 있는 NMOS로 전류가 빠져나갑니다.**

**Hold.** 그림은 WL이 high인 상태에서 값을 읽는 모습입니다. 값을 읽거나 쓰지 않을 때는 WL을 low로 내립니다. 양쪽 access transistor가 꺼지면 leakage를 제외하고는 cell과 bitline 사이에 전류가 흐르지 않습니다. 두 inverter에는 여전히 전원이 연결돼 있어 feedback으로 각 node의 전압을 유지합니다. Capacitor에 전하를 한 번 채워 두고 그 전하에만 의존하는 방식과는 다릅니다.

외부의 영향으로 high인 node에서 전하가 잠깐 빠져나갔다고 합시다. 반대쪽이 여전히 low라면 켜져 있는 pull-up을 통해 전하가 다시 들어옵니다. 이때는 작은 전압 변화가 반대쪽에 거의 전달되지 않습니다. 그런데 교란이 크거나 오래 지속되면 두 inverter가 모두 입력 전압이 조금만 바뀌어도 출력이 급격히 바뀌는 구간에 들어갈 수 있습니다. 이 구간에서는 **positive feedback**으로 두 node 사이의 작은 전압 차이도 커집니다. 어느 쪽의 전압이 더 높은지가 뒤바뀌면 반대 값이 저장될 수 있습니다. 결국 외부 영향이 사라진 뒤 두 전압이 어디에 머무는지가 중요합니다.

### 높은 전압을 걸어 놓고도 저장된 0을 읽을 수 있을까?

먼저 두 bitline을 모두 높은 전압으로 충전합니다. 이렇게 **precharge**를 해 두면 두 선의 출발 전압이 같아집니다. 충전 회로를 끈 다음 WL을 올립니다. $Q$가 low라면 BL에서 access transistor와 pull-down을 거쳐 ground까지 전류가 흐릅니다. BL 전압은 조금 내려가고 BLB는 전원 전압 근처에 머뭅니다. 반대 값이 저장돼 있다면 두 선의 역할이 바뀝니다.

{% include dtco/diagram.html unit="22" panel="5" %}

앞의 array 그림을 보면 sense amplifier의 (+) 입력에는 BL이, (−) 입력에는 BLB가 연결돼 있습니다. **0**을 읽을 때는 BL 전압이 내려가므로 그래프에서는 두 전압을 반대 순서로 빼서 $\Delta V=V_{\rm BLB}-V_{\rm BL}$로 표시했습니다. 이 값이 양수라고 해서 **1**을 읽은 건 아닙니다. BL이 BLB보다 충분히 낮으면 sense amplifier의 출력은 **0**입니다.

WL을 올린 뒤 sense amplifier가 두 전압을 비교하기 전까지를 봅시다. BL 전압이 내려가는 중에도 한동안은 $Q$ 쪽으로 전류가 흐릅니다. 읽는 도중에 이렇게 $Q$의 전압이 잠깐 올라가는 현상을 **read disturb**라고 합니다. 그 영향으로 feedback이 반대 상태에서 안정되면 원래 값이 사라집니다.

한편 **sense amplifier**는 두 선에 생긴 작은 전압 차이만으로 어느 쪽이 높은지 판별해야 합니다. 내부 소자들의 특성이 서로 다르면 두 입력이 같아도 한쪽으로 치우쳐 판정할 수 있습니다. 이 차이를 입력 전압으로 환산한 값이 **input offset**입니다. 너무 일찍 읽으면 이 차이가 실제 신호보다 커서 저장한 값이 멀쩡해도 잘못 읽을 수 있습니다.

확인할 때는 미리 정해 둔 값을 쓰고 목표 속도에서 한 번 읽습니다. 그런 다음 정상 동작을 따로 확인해 둔 여유 있는 조건에서 한 번 더 읽습니다. 처음에만 잘못 읽었다면 판정 시점부터 의심해 볼 수 있습니다. 저장한 값 자체가 바뀌었다면 cell이 그 값을 유지할 수 있었는지 확인해야 합니다. Simulation에서는 WL을 내린 뒤 cell 내부의 두 전압을 직접 볼 수도 있습니다. [Guo 등의 SRAM 측정 연구, 그림 1과 Section II][measure]

### 새 pixel을 쓸 때는 기존 값이 바뀌어야 한다

이번에는 $Q$를 high로 바꿔야 한다고 합시다. BL은 high, BLB는 low로 설정한 뒤 WL을 올립니다. 오른쪽 access transistor는 PMOS가 켜져 있어도 $\bar Q$의 전압을 끌어내릴 수 있어야 합니다. $\bar Q$의 전압이 떨어지면 반대쪽 inverter가 $Q$의 전압을 높입니다. 이때부터는 feedback이 오히려 새 값을 쓰는 데 도움이 됩니다. WL을 내린 뒤에도 새 값이 남아 있는지 확인합니다.

방금 쓴 **1**을 다시 읽어 볼까요? 이번에는 오른쪽이 low라서 BLB가 방전됩니다. 값을 쓸 때는 오른쪽 access transistor를 통해 $\bar Q$에서 BLB로 전류가 빠져나갔습니다. 읽을 때는 반대로 미리 충전해 둔 BLB에서 $\bar Q$로 전류가 들어옵니다. 이 소자에 전류가 잘 흐를수록 쓰기는 쉬워지지만, 읽는 도중에 저장한 값이 바뀔 위험도 커집니다.

**Write margin**을 재는 방법 중 하나는 처음에 high였던 저장 node에 연결된 bitline의 전압을 천천히 낮춰 보는 겁니다. WL과 반대쪽 bitline은 전원 전압으로 유지합니다. 기존 값이 뒤집히는 순간의 bitline 전압을 기록합니다. 이 기준에서는 그 전압이 **높을수록** 쓰기 쉽습니다. Driver가 전압을 조금만 내려도 값이 바뀌니까요. 반대로 전압을 얼마나 **내려야 하는지**로 표시하면 대소 관계가 뒤집힙니다. 어떤 단자의 전압을 바꾸고 무엇을 기록했는지 확인해야 합니다. [Grossar 등의 write 특성 연구][grossar]

실제 회로에서는 쓰기를 마쳐야 하는 시점도 정해져 있습니다. WL에 pulse를 준 뒤 다시 낮추고 충분히 기다렸다가 저장된 값을 읽어 봅니다. Pulse 폭을 조금씩 줄여 가며 언제부터 실패하는지 확인하면 쓰기에 필요한 **최소 WL pulse 폭**을 알 수 있습니다. 같은 데이터와 bias 조건이라면 짧을수록 유리합니다. 양쪽 소자가 완전히 같지 않을 수 있으니 반대 방향으로도 써 봐야 합니다. [Dong 등의 dynamic stability 연구][dynamic]

그렇다면 값을 쓸 때 $\bar Q$의 전압은 얼마나 빨리 내려갈까요? 처음에 켜져 있던 pull-up이 계속 켜져 있고, 이 소자와 오른쪽 access transistor의 conductance도 일정하다고 가정해 봅시다. 아래 두 곡선은 이때 한쪽 node의 전압이 어떻게 변하는지 보여 줍니다. 이 곡선만으로는 실제 cell에 필요한 최소 pulse 폭을 알 수 없습니다.

{% include dtco/diagram.html unit="22" panel="6" %}

<details markdown="1">
<summary>Access transistor가 켜져도 쓰기에 실패할 수 있을까?</summary>

처음에 켜져 있던 pull-up을 계속 켜 둔다고 가정해 보죠. 처음에 high였던 node의 전압을 $u$라고 하겠습니다. 이 node의 capacitance는 $C$입니다. Conductance가 $g_u$인 pull-up을 통해 전원에서 전하가 들어오고, $g_a$인 access transistor를 통해 ground에 연결한 bitline으로 전하가 빠져나갑니다. 처음에는 $u(0)=V_{DD}$입니다. 전하 보존식을 쓰면 다음과 같습니다.

$$
C\dot u=g_u(V_{DD}-u)-g_a u .
$$

두 전류는 $u_\infty=V_{DD}g_u/(g_u+g_a)$에서 같아집니다. 전압에서 이 값을 빼면 time constant가 $\tau=C/(g_u+g_a)$인 지수함수로 풀 수 있습니다.

$$
u(t)=u_\infty+(V_{DD}-u_\infty)e^{-t/\tau}.
$$

$C=2\,\mathrm{fF}$, $V_{DD}=0.8\,\mathrm V$, $g_u=0.10\,\mathrm{mS}$로 두겠습니다. $g_a=0.05\,\mathrm{mS}$라면 아무리 기다려도 전압이 약 $0.533\,\mathrm V$ 아래로 떨어지지 않습니다. 반면 $g_a=0.15\,\mathrm{mS}$라면 전압은 $0.32\,\mathrm V$에 가까워지고 $\tau=8\,\mathrm{ps}$입니다. 비교를 위해 정한 기준 전압 $0.4\,\mathrm V$를 지나는 데 $8\ln 6\simeq14.33\,\mathrm{ps}$가 걸립니다.

여기서 구한 시간은 **pull-up이 계속 켜져 있을 때** 한쪽 node가 기준 전압에 도달하는 데 걸리는 시간입니다. 실제 cell에서는 반대쪽 전압도 변하고 feedback이 작용하면서 pull-up이 약해집니다. WL을 내린 뒤에도 새 값이 남아 있어야 쓰기에 성공한 겁니다.

</details>

### Low인 쪽의 전압은 얼마나 올라갈까?

처음처럼 **0**을 읽는 경우로 돌아가 봅시다. 이번에 low인 쪽은 왼쪽의 $Q$입니다. BL에서 왼쪽 access transistor와 아래쪽 inverter의 pull-down을 거쳐 ground로 전류가 흐릅니다.

전압이 얼마나 올라갈지 가늠해 보려고 WL을 high로 둔 채 BL이 방전되지 않도록 두 bitline의 전압을 모두 $V_{DD}$로 고정합니다. Access transistor와 pull-down의 conductance를 각각 $g_a$, $g_d$로 두고 두 값이 일정하다고 가정합니다. 전압이 더 이상 변하지 않을 때는 두 소자에 같은 전류가 흐릅니다.

$$
\begin{aligned}
g_a(V_{DD}-V_Q)&=g_d V_Q,\\
r=\frac{V_Q}{V_{DD}}&=\frac{1}{1+g_d/g_a}.
\end{aligned}
$$

두 conductance의 비가 9이고 전원 전압이 0.8 V라면 low인 node의 전압은 80 mV까지 올라갑니다. 이때 쓴 비율은 transistor의 폭이 아니라 conductance의 비입니다. 실제 cell에서는 $Q$의 전압이 오르면 반대편 출력인 $\bar Q$의 전압이 내려갈 수 있습니다. 이 전압이 바로 $Q$를 low로 유지하는 pull-down의 gate 전압입니다. $V_Q$가 같다면 gate 전압이 낮을수록 pull-down에 전류가 덜 흐릅니다. 실제로는 두 전압이 함께 변하니 전류가 무조건 줄어든다고 볼 수는 없습니다. 그렇다면 두 inverter를 연결한 상태에서 어느 정도의 전압 변화까지 견딜 수 있을까요?

### 두 전압 곡선 사이에 정사각형을 그리는 이유

$x$는 $Q$의 전압을, $y$는 $\bar Q$의 전압을 각각 공급 전압으로 나눈 값입니다. 그래프에서 가로축이나 세로축을 따라 잰 길이에 공급 전압을 곱하면 전압 차이가 나옵니다. 두 inverter의 부하 조건이 같아서 서로 같은 voltage transfer curve $F$를 갖는다고 합시다. 한쪽은 $y=F(x)$를, 다른 쪽은 $x=F(y)$를 만족해야 합니다. 첫 곡선의 가로와 세로 좌표를 바꾸면 두 번째 곡선이 나옵니다. 두 관계를 동시에 만족하는 상태가 두 곡선의 교점입니다. 양쪽 끝의 교점은 저장 가능한 두 상태이고 가운데 교점은 이 모델에서 불안정합니다.

{% include dtco/diagram.html unit="22" panel="2" %}

두 곡선 사이의 빈 공간이 나비 날개처럼 보여서 **butterfly plot**이라고 부릅니다. 양쪽 날개에 각각 좌표축과 나란한 정사각형을 최대한 크게 그려 넣습니다. 두 정사각형 중 더 작은 쪽의 한 변을 전압으로 읽은 값이 일반적으로 쓰는 **static noise margin**(SNM)입니다. Feedback loop 양쪽에 크기가 같고 방향이 반대인 DC noise를 가할 때 얼마까지 견딜 수 있는지를 정사각형 하나로 나타낸 겁니다. 측정 회로와 다른 평가 방법은 [Grossar 등의 SRAM read 안정성과 write 특성 연구](https://lirias.kuleuven.be/retrieve/b678ddf6-09eb-46e7-a73d-8c876310fadb)에서 확인할 수 있습니다.

입력이 작을 때는 출력을 1로 놓습니다. 입력이 0.35를 넘으면 출력이 직선으로 감소하고, 입력이 0.65에 도달하면 그때부터 출력은 $r$로 일정합니다. Hold와 read의 차이는 출력의 최솟값에만 반영했습니다. WL을 low로 둔 hold 상태에서는 최솟값을 0으로 놓습니다. Read SNM을 구할 때는 WL과 두 bitline을 모두 high로 고정하고, 앞에서 전압 분배로 구한 값을 $r$로 씁니다. Butterfly plot의 각 점은 입력 전압을 고정했을 때 출력 전압이 어디에서 안정되는지를 보여 줍니다.

공급 전압을 0.8 V로 놓고 그림에서 한 점씩 찾아봅시다. $r=0.1$일 때 $x=0.1$을 넣으면 첫 inverter에서 $y=1$이 나옵니다. 이 값을 다시 반대편에 넣으면 $F(1)=0.1$이므로 처음 값으로 돌아오죠. 이게 왼쪽 위 교점입니다. 전압으로 읽으면 low가 80 mV, high가 800 mV입니다. 두 전압을 맞바꾸면 같은 cell에 반대 값을 저장한 상태가 됩니다.

가운데 교점은 어떨까요? 전압이 급격히 바뀌는 구간에서는 입력을 조금 높이면 출력은 그 세 배만큼 내려갑니다. 반대쪽 inverter에서 부호가 다시 바뀌고 변화 폭은 더 커집니다. 그래서 가운데 교점 부근에서는 양쪽 전압의 작은 차이도 점점 커집니다. 반면 양 끝 교점 부근에서는 이 예제의 두 곡선을 각각 입력에서 출력으로 읽으면 모두 기울기가 영입니다. 작은 변화가 반대편까지 전달되지 않죠.

첫 번째 그래프는 read 중에 양쪽 bitline을 모두 high로 고정했을 때의 butterfly plot입니다. 색칠한 정사각형의 넓이가 아니라 **한 변의 길이**를 보세요. 두 번째 그래프에서는 precharge 회로를 끄고 BL이 방전되도록 합니다. 방전이 시작된 뒤 20 ps 안에 두 bitline의 전압 차이가 50 mV에 도달해야 sense amplifier가 값을 읽을 수 있다고 합시다. 저장한 값이 그대로 남아 있어도 제시간에 읽지 못할 수 있습니다.

공급 전압을 0.8 V로 맞추고 $g_d/g_a$를 9에서 15로 올려 보세요. Pull-down의 conductance는 그대로이므로 access transistor의 conductance인 $g_a$가 **작아집니다**. Low인 node의 전압이 덜 올라가서 정사각형은 커집니다. 대신 BL에서 빠져나가는 전류도 줄어듭니다. 두 bitline의 전압 차이가 50 mV에 도달하는 시각이 처음에는 20 ps보다 빨랐는데 이제는 그보다 늦어집니다.

{% include dtco/experiment.html lab="22" %}

<details markdown="1">
<summary>정사각형의 한 변을 눈대중이 아니라 식으로 구하려면</summary>

꺾이는 두 지점을 $a=0.35$, $b=0.65$로 두고 기울기의 절댓값을 $k=(1-r)/(b-a)$라고 합시다. 왼쪽 위 날개에 넣을 정사각형의 왼쪽 아래 꼭짓점을 $(r,b)$에 둡니다. 오른쪽 위 꼭짓점이 경사진 선에 닿는 조건은 다음과 같습니다.

$$
\begin{aligned}
b+s&=1-k(r+s-a),\\
s&=\frac{1-b+k(a-r)}{1+k}.
\end{aligned}
$$

오른쪽으로 옮겨 보면 어떨까요? 왼쪽 변을 오른쪽으로 $\delta$만큼 옮기면 대칭인 곡선의 기울기 때문에 아래쪽 변은 $\delta/k$만큼만 내릴 수 있습니다. 반면 오른쪽 변이 닿는 위쪽 경계는 $k\delta$만큼 내려옵니다. $k>1$이므로 같은 크기의 정사각형이 더는 들어가지 않습니다. 왼쪽으로 옮기면 $r$에 있는 수직 경계를 넘어갑니다. 그림에서 다루는 $0\le r\le0.25$ 범위에서는 이 방법으로 구한 정사각형이 경사진 선에 닿습니다. 이 정사각형을 대각선에 대해 대칭으로 옮기면 반대쪽 날개에 들어가는 정사각형이 됩니다.

$r=0.1$이면 $k=3$, $s=0.275$입니다. 0.8 V에서 read SNM은 220 mV이고 hold SNM은 280 mV입니다. SNM이 줄어든 양은 60 mV로 앞에서 구한 node의 전압 상승 폭 80 mV와 다릅니다. SNM은 두 곡선이 함께 결정하기 때문입니다.

</details>

### Read margin이 같은데 왜 읽는 시간은 다를까?

BL에 같은 전압을 걸었을 때 두 cell에서 전압이 나뉘는 비율이 같다면 low인 저장 node의 전압도 같은 만큼 올라갑니다. 저장한 값이 바뀌지 않는지만 보면 둘을 구분하기 어렵겠지요. 그런데 sense amplifier는 저장 node가 아니라 두 bitline의 전압을 비교합니다. Sense amplifier가 두 전압의 차이를 구별하려면 비교를 시작하기 전에 한쪽 bitline에서 전하가 충분히 빠져나가야 합니다.

BL을 0.8 V까지 충전하고 충전 회로를 끕니다. BLB의 전압은 그대로라고 가정합시다. 저장 node의 capacitance를 무시하면 BL의 전압이 내려갈 때 $Q$의 전압도 분압 비율에 맞게 따라 내려갑니다. BL에서 ground까지 두 소자가 직렬로 연결돼 있으니 각각의 conductance를 상수로 근사하면 전체 conductance는 다음과 같습니다.

$$
g_{\rm eq}=\frac{g_a g_d}{g_a+g_d}.
$$

두 conductance의 비율만으로는 전류가 얼마나 흐를지 알 수 없습니다. BL의 초기 전압이 같을 때 $g_d$를 키우고 $g_a$를 그대로 두면 처음 흐르는 전류가 **늘어납니다**. 반대로 $g_a$를 줄이고 $g_d$를 그대로 두면 전류가 **줄어듭니다**. 두 경우 모두 비율이 커지지만 전류는 정반대로 변합니다.

먼저 $g_a=0.10$ mS, $g_d=0.90$ mS라면 처음에 $0.09\ \mathrm{mS}\times0.8\ \mathrm V=72\ \mathrm{\mu A}$의 전류가 흐릅니다. **두 값 모두** 절반으로 줄여 볼까요? 비율은 여전히 9입니다. 전압 분배로 구한 초기 전압도, 앞에서 계산한 SNM도 그대로지만 처음 흐르는 전류는 36 µA밖에 안 됩니다.

{% include dtco/diagram.html unit="22" panel="3" %}

Bitline 하나의 capacitance가 20 fF이고 판정에 필요한 전압 차이가 50 mV라면 처음 조합에서는 약 14.3 ps, 두 값을 절반으로 줄인 조합에서는 28.7 ps가 걸립니다. 20 ps 안에 읽어야 한다면 첫 번째 조합만 통과합니다. 두 conductance의 비가 같아서 정적인 검사 결과는 같았지만 방전 시간은 두 값의 크기에도 좌우됩니다. 위의 실습에서는 pull-down을 0.90 mS로 고정하고 access 쪽만 바꿉니다.

<details markdown="1">
<summary>전류를 알면 두 bitline의 전압 차이가 생기는 시간을 어떻게 구할까요?</summary>

전하 보존식은 $C_{\rm BL}\dot V_{\rm BL}=-g_{\rm eq} V_{\rm BL}$입니다. 이 식을 풀어 전압이 지수함수 형태로 감소할 때 $\Delta V$만큼 떨어지는 시각을 구합니다.

$$
t=-\frac{C_{\rm BL}}{g_{\rm eq}}\ln\left(1-\frac{\Delta V}{V_{DD}}\right).
$$

이 식으로 구한 건 bitline 사이에 전압 차이가 생기는 시간뿐입니다. Wordline의 delay와 sense amplifier가 판정하는 시간도 따로 더해야 합니다. 실제 access 전류는 bias에 따라 바뀌므로 timing을 검증할 때는 transient simulation의 파형을 확인합니다.

</details>

### 선택하지 않은 행에서도 전력이 소모될까?

메모리에 아무 요청도 하지 않고 기다려 봅시다. NMOS의 gate와 source 사이 전압이 threshold보다 낮아도 **subthreshold current**가 흐를 수 있습니다. 공정과 bias에 따라서는 gate 절연막을 통과하는 tunneling 전류나 reverse bias가 걸린 접합의 leakage도 무시하기 어렵습니다. 전원이 켜져 있으면 이렇게 빠져나간 전하를 켜져 있는 소자가 보충합니다. 전압이 일정하다는 건 들어오고 나가는 전류가 같다는 뜻이지, 각 전류가 다 영이라는 뜻은 아닙니다. [6T cell의 leakage 경로][leak]

대기 전력을 구할 때는 각 전원에서 공급하는 전력을 **더합니다**. 반면 값을 읽을 때는 두 bitline의 전압 **차이**가 중요합니다. 양쪽에서 같은 전류가 새서 전압 차이가 그대로여도 대기 중에는 전력이 소모됩니다.

<details markdown="1">
<summary>다음 요청을 기다리는 동안 메모리가 쓰는 에너지는 얼마일까?</summary>

전원이 하나이고, 대기 중에 $N$개의 cell이 각각 평균 $I_{\rm cell}$, decoder와 bitline driver 등 나머지 회로 전체가 $I_{\rm periphery}$만큼 전류를 쓴다고 합시다. 다른 전원이 있다면 그쪽에서 공급하는 전력도 따로 더해야 합니다.

$$
\begin{aligned}
I_{\rm standby}&=N I_{\rm cell}+I_{\rm periphery},\\
P_{\rm standby}&=V_{DD}I_{\rm standby}.
\end{aligned}
$$

예를 들어 $2^{20}$ bit를 저장할 때 전원 전압이 $0.8\,\mathrm V$이고 cell 하나당 $10\,\mathrm{pA}$, 나머지 회로에서 $2\,\mu\mathrm A$를 쓴다고 가정하면 총전류가 약 $12.49\,\mu\mathrm A$입니다. 전력은 약 $9.99\,\mu\mathrm W$입니다. 한 번도 읽고 쓰지 않아도 $1\,\mathrm{ms}$ 동안 약 $9.99\,\mathrm{nJ}$를 씁니다. 대기 전류는 저장된 데이터, threshold 편차, bias와 온도에 따라 달라집니다.

선택된 cell의 read 전류를 전체 bit 수만큼 곱하면 안 됩니다. 그 전류가 모든 cell에서 동시에 흐르지 않기 때문입니다. 또 전원 쪽에서 이미 센 전류를 bitline에서 중복해서 세지 않도록 주의해야 합니다.

</details>

### 저장된 값이 그대로인데도 판정에 필요한 전압 차이가 부족한 이유

선택한 cell에 0을, 같은 열의 나머지 행에는 모두 1을 써 봅시다. 나머지 행에서는 BLB 쪽의 저장 node가 low입니다. 각 행의 access transistor가 꺼져 있어도 조금씩 새는 전류가 모이면 **높은 전압을 유지할 줄 알았던 BLB**까지 방전됩니다. [데이터에 따라 달라지는 bitline leakage][column]

{% include dtco/diagram.html unit="22" panel="7" %}

앞에서는 BL만 방전된다고 보고 전압을 지수함수로 나타냈습니다. 이번에는 짧은 시간 동안 각 전류가 일정하다고 보고 **두 선 모두** 전압이 변하는 경우를 살펴봅니다. 두 선의 capacitance는 각각 $C_{\rm BL}$입니다. 선에서 빠져나가는 전류를 양수로 정했으므로 $C_{\rm BL}\,dV/dt=-I$입니다. BL에서는 선택한 cell로 흐르는 전류와 leakage를 모두 고려하고, BLB에서는 leakage만 고려합니다. 필요한 값은 $D=V_{\rm BLB}-V_{\rm BL}$이므로 BLB의 식에서 BL의 식을 뺍니다. 이때 BL 쪽 두 전류의 부호가 모두 바뀝니다.

$$
C_{\rm BL}\frac{dD}{dt}
=I_{\rm read}+I_{\ell,\rm BL}-I_{\ell,\rm BLB}.
$$

마지막 두 항은 선택하지 않은 행에서 각 bitline을 통해 흐르는 leakage current를 더한 값입니다. 양쪽의 leakage가 같으면 전압 차이를 구할 때는 상쇄되지만 두 전압 자체는 내려갑니다. 두 전압의 평균인 **common-mode level**이 달라지면 sense amplifier의 동작도 달라질 수 있습니다.

{% include dtco/experiment.html lab="22b" %}

선택한 cell에 $60\,\mu\mathrm A$가 흐르고 각 bitline의 capacitance가 $20\,\mathrm{fF}$라면 다른 행의 영향이 없을 때 $20\,\mathrm{ps}$ 후 전압 차이는 $60\,\mathrm{mV}$입니다. BLB에서만 $12\,\mu\mathrm A$가 더 빠져나가면 차이가 $48\,\mathrm{mV}$로 줄어들어 기준인 $50\,\mathrm{mV}$에 못 미칩니다. 그래도 BLB의 전압이 여전히 높습니다. **필요한 전압 차이를 확보하지 못했다고 해서 실제로 잘못 읽었다는 뜻은 아닙니다.** 여기서 쓴 전류는 읽는 동안 열 전체에서 흐르는 값으로, 앞서 가정한 cell 하나의 대기 전류와는 다릅니다.

이번에는 BL에도 같은 크기의 leakage를 추가해 보세요. 양쪽 전압이 모두 처음보다 낮아지지만 차이는 다시 60 mV가 됩니다. 두 전압의 차이만 확인하다가는 sense amplifier의 입력 전압이 허용 범위를 벗어나도 놓칠 수 있습니다.

<details markdown="1">
<summary>연습: 읽는 시점이나 배선 구조를 바꿔서 부족한 전압 차이를 확보할 수 있을까?</summary>

두 선의 처음 전압이 같으면 $D(t)=I_{\rm net}t/C_{\rm BL}$입니다. $I_{\rm net}$은 앞 식의 우변입니다. BLB 쪽에서 전류가 얼마나 더 새도 되는지 구해 봅시다.

$$
\begin{aligned}
&I_{\ell,\rm BLB}-I_{\ell,\rm BL}\\
&\quad\le I_{\rm read}-\frac{C_{\rm BL}D_{\rm req}}{t_{\rm sense}} .
\end{aligned}
$$

허용되는 차이는 $10\,\mu\mathrm A$입니다. 원래 조건에서도 약 $20.83\,\mathrm{ps}$까지 기다리면 기준에 도달합니다. 슬라이더에서 바로 다음 정수 시각을 골라 보세요. Clock 주기 때문에 기다릴 수 없다면 한 열에 연결하는 행 수를 줄여서 bitline의 capacitance와 leakage 경로를 함께 줄일 수 있습니다. 대신 열이나 읽기 회로가 더 필요해 면적과 에너지 비용이 커질 수도 있습니다. Cell 하나만 보고 결정할 수 없는 이유입니다.

```python
def bitlines(t_ps, leak_bl, leak_blb, selected=60, c_ff=20):
    # µA × ps / fF = mV. Voltages here are in mV.
    bl = 800 - (selected + leak_bl)*t_ps/c_ff
    blb = 800 - leak_blb*t_ps/c_ff
    return bl, blb, blb-bl

for pair in [(0, 0), (12, 12), (0, 12)]:
    print(pair, bitlines(20, *pair))
assert bitlines(20, 0, 10)[2] == 50
assert bitlines(20, 0, 12)[2] < 50 < bitlines(21, 0, 12)[2]
```

</details>

### 공급 전압을 어디까지 낮출 수 있을까?

**Data retention voltage(DRV)**는 정해진 대기 조건에서 데이터를 잃지 않는 최저 전원 전압입니다. 예를 들어 정상 전압에서 특정 데이터를 쓰고 전압을 낮춘 뒤 일정 시간 기다립니다. 그다음 전압을 원래대로 올려서 읽어 봅니다. 읽기 회로 자체가 제대로 동작하는지는 따로 확인합니다. 이 검사를 통과해도 **낮춘 전압에서 바로 읽을 수 있는지**는 모릅니다. 모두 같은 전원을 쓰고 불량 cell을 교체하지 않는다면, 전압을 높일수록 값이 더 잘 유지된다는 가정 아래 개별 cell의 DRV 중 가장 높은 값에 맞춰야 합니다. [Qin 등의 대기 전압 연구][drv], [Array 전체의 DRV][arraydrv]

{% include dtco/diagram.html unit="22" panel="8" %}

그림을 보면 $0.50\,\mathrm V$에서도 값은 유지됩니다. $0.60\,\mathrm V$에서는 읽기까지 되지만 쓰기는 안 됩니다. $0.70\,\mathrm V$가 돼야 셋 다 됩니다. 각 행에서 테두리로 표시한 칸은 **해당 검사를 통과한 전압 중 가장 낮은 값**입니다. 실제 한계는 두 측정점 사이에 있을 수도 있습니다. 앞의 butterfly plot으로 예측한 결과가 아닙니다. 그 모델은 정규화한 곡선 모양이 고정돼 있어 전원 전압이 아무리 작아도 양수이기만 하면 hold SNM이 양수로 나옵니다.

그래서 **minimum operating voltage**($V_{\min}$)를 정할 때는 필요한 동작과 timing, 데이터 패턴, 온도, 전체 제품 중 몇 퍼센트가 통과해야 하는지까지 정합니다. 실제로는 decoder나 sense amplifier 같은 주변 회로도 함께 확인합니다. 대기할 때 전압을 얼마나 낮출지와 동작할 때 전압을 얼마나 낮출지는 서로 다른 문제입니다.

### SRAM 사양표에서 무엇을 확인할까?

| 항목 | 확인할 값 |
|:--|:--|
| Hold | 대기 후 남아 있는 값, hold SNM과 DRV |
| Read 안정성 | 읽은 뒤의 저장값, read SNM과 읽는 동안의 전압 변화 |
| Read timing | 판정 시점의 bitline 전압 차이, 요청부터 유효한 출력이 나올 때까지 걸린 시간 |
| Write | WL을 내린 뒤의 저장값, trip voltage와 최소 pulse 폭 |
| 전력과 면적 | 대기 전력, 한 번 읽거나 쓰는 데 드는 에너지, 주변 회로를 포함한 면적 |

**Access time**은 요청을 보낸 뒤 유효한 데이터가 나올 때까지 걸리는 시간입니다. **Cycle time**은 정해진 종류의 요청을 연달아 보낼 때 필요한 최소 간격입니다. 데이터를 읽은 뒤에도 bitline을 다시 충전해야 할 수 있으므로 두 시간이 꼭 같지는 않습니다. 읽기 한 번에 드는 에너지를 구할 때는 이렇게 회로가 원래 상태로 돌아올 때까지 전원에서 공급한 전력을 적분합니다. 대기 전력에 해당하는 부분을 뺐는지도 표시합니다.

**카메라에 적용해 봅시다.** 필터는 400 ps마다 위쪽 pixel을 읽고 그 자리에 새 pixel을 써야 합니다. 메모리에 요청을 보내는 데 쓰는 단자 묶음을 port라고 합니다. Port가 하나뿐이라 읽기와 쓰기를 동시에 할 수 없다고 합시다. 이전 값이 160 ps 만에 나온다면 충분히 빠른 걸까요?

<details markdown="1">
<summary>한 번 읽고, 새 값을 쓰고, 다음 값을 읽기까지</summary>

읽기를 시작하고 230 ps가 지나야 쓰기를 시작할 수 있고, 쓰기를 시작한 뒤 다시 읽을 수 있을 때까지 190 ps가 걸린다고 합시다. 이전 값은 제때 나오지만 pixel 하나당 420 ps가 필요합니다. 다음 pixel이 20 ps 먼저 도착합니다. 읽을 때마다 정확한 값이 나와도 처리량이 부족한 겁니다.

한 가지 방법은 메모리를 둘로 나눠 이전 줄과 새 줄을 따로 저장하고 한 줄을 끝낼 때마다 두 메모리의 역할을 맞바꾸는 겁니다. 이렇게 독립적으로 접근할 수 있는 메모리 단위를 **bank**라고 합니다. 두 줄을 저장할 공간이 필요하고 한쪽에서 읽는 동안 다른 쪽에 쓸 수 있어야 합니다. 이때는 면적과 전력, bank를 고르는 회로에서 생기는 delay, 두 bank의 역할을 바꾼 직후 첫 요청도 다시 확인해야 합니다.

</details>

### Bit 하나의 불량률로 array 전체의 yield 계산하기

수리나 오류 정정 기능이 없다고 합시다. 각 bit가 검사에 실패할 확률은 $p$로 같고, 한 bit의 불량 여부는 다른 bit와 독립입니다. Bit 하나가 통과할 확률은 $1-p$입니다. Array가 통과하려면 $N$개 bit가 모두 정상이어야 하므로 수율은 $(1-p)^N$입니다. 평균적으로 백만 bit당 하나가 불량이라면 거의 모든 bit가 정상입니다. 그런데 카메라에 필요한 건 **불량이 하나도 없는 array**입니다. 저장 용량이 $2^{20}=1{,}048{,}576$ bit인 array를 많이 만들면 이 중 몇 퍼센트나 검사를 통과할까요?

반대로 목표 수율 $Y$가 주어지면 bit당 불량 확률의 상한을 구할 수 있습니다. $(1-p)^N\ge Y$에서 양변의 $N$제곱근을 취해 정리하면 $p\le 1-Y^{1/N}$입니다. 아래 코드는 두 가지를 모두 계산합니다. 불량 확률이 아주 작으면 거의 같은 두 수를 뺄 때 유효숫자를 잃기 쉽습니다. $x$가 0에 가까울 때도 `log1p`와 `expm1`은 각각 $\ln(1+x)$와 $e^x-1$을 정밀하게 계산하는 함수입니다.

```python
from math import exp, log1p, expm1

N, p = 2**20, 1e-6
print(round(exp(N*log1p(-p)), 4))  # array pass probability
target = .99
p_max = -expm1(log1p(target-1)/N)
print(f"{p_max:.3g}")
assert 9.5e-9 < p_max < 9.7e-9
```

전체 array 중 약 35%만 통과합니다. 99%를 통과시키려면 bit당 불량 확률이 약 $9.6\times10^{-9}$보다 낮아야 합니다. 공통으로 작용하는 편차나 여분의 cell, 오류 정정 기능이 있으면 계산도 달라집니다. Cell 간 편차에 대한 가정은 [대규모 array 측정 결과](https://people.eecs.berkeley.edu/~bora/Journals/2009/JSSC2009-Nov.pdf)와 비교해 검증할 수 있습니다.

불량이 평균 한 개 남짓이라는 말이 모든 array에 불량이 꼭 하나씩 있다는 뜻은 아닙니다. 하나도 없는 곳도 있고 여러 개가 몰린 곳도 있죠. $p$가 작으면 $\ln(1-p)\approx-p$이므로 불량이 하나도 없을 확률은 $e^{-Np}$에 가깝습니다. 수율이 예상보다 낮은 이유입니다.

### 출하 검사에 합격한 뒤에도 계속 잘 동작할까?

앞에서 구한 $35\%$는 정해진 검사에서의 **yield**입니다. 다음 읽기에서 오답이 나올 확률이 아닙니다. 처음부터 pull-down이 약한 cell이라면 같은 데이터를 쓸 때마다 반복해서 실패할 수 있습니다. 같은 cell을 여러 번 검사해도 매번 독립적인 새 표본을 얻는 건 아닙니다.

**Reliability**를 따질 때는 처음에 정상인 메모리가 정해진 환경에서 일정 기간 작업을 수행하는 동안 계속 사양을 만족하는지 봅니다. 예를 들어 다음 두 경우는 확인할 내용이 다릅니다.

* **Aging.** Bias와 온도의 영향으로 시간이 지나면서 transistor의 threshold voltage가 바뀔 수 있습니다. 같은 값을 오래 저장하면 양쪽 소자가 서로 다른 조건에서 오랫동안 동작합니다. 두 가지 값을 각각 저장해 보고 stress를 가하기 전후에 margin의 분포가 어떻게 달라지는지 비교합니다. [Threshold 변화와 SRAM 안정성 측정][aging]
* **Soft error.** 입자가 소자를 통과할 때 생긴 전하 때문에 회로가 영구적으로 손상되지 않고도 저장값이 뒤집힐 수 있습니다. 뒤집힌 값은 다시 쓸 때까지 계속 남기도 합니다. 어떤 조건으로 입자에 노출했을 때 몇 번 뒤집혔는지 세고, 내부에서 정정한 오류와 사용자가 실제로 본 오류를 구분합니다. DC noise를 몇 volt까지 견디는지 안다고 해서 순간적으로 얼마의 전하가 들어오면 값이 뒤집힐지 바로 알 수는 없습니다. [Proton에 의한 SRAM 오류 측정][upset]

{% include dtco/diagram.html unit="22" panel="9" %}

값을 다시 썼더니 정상으로 돌아왔다고 해서 입자 때문이라고 단정할 수는 없습니다. 먼저 데이터 패턴, 전압, 온도, timing을 확인하고 같은 주소에서 반복되는지 살펴보세요. 통과율만 남기기보다 언제 어디서 실패했는지 기록해 두는 편이 원인을 찾는 데 도움이 됩니다.

<details markdown="1">
<summary>연습: 0.8 V에서 20 ps 안에 필요한 전압 차이를 확보하려면 access 쪽을 어디까지 약하게 할 수 있을까요?</summary>

실습처럼 $g_d=0.90$ mS를 유지합니다. 비율이 12.5일 때는 19.36 ps가 걸립니다. 바로 다음 값인 13에서는 20.08 ps로 시한을 넘깁니다. 비율이 커질수록 $g_{\rm eq}=g_d/(1+g_d/g_a)$가 계속 작아지니 이보다 더 높여도 시간 안에 읽을 수 없습니다. 슬라이더를 끝까지 밀면 정적인 margin은 가장 커지지만 이 조건에서는 선택할 수 없죠.

</details>

Access transistor를 키우면 제시간에 읽거나 새 값을 쓰기는 쉬워져도 읽는 도중에 원래 bit가 바뀔 위험이 커집니다. 열을 짧게 나누면 판정에 필요한 전압 차이를 확보하기 쉽지만 그만큼 읽기 회로가 더 필요할 수 있습니다. Cell 자체가 값을 유지하고 읽고 쓰는 데 모두 성공해도 카메라에서 요구하는 시간 안에 읽기와 쓰기를 번갈아 끝낼 수 있을지는 별개의 문제입니다.

그런데 가능한 layout은 수십 가지이고 자세히 계산해 볼 시간은 몇 번밖에 없다면 어떨까요? 어느 설계부터 확인할지 정할 때는 간단한 근사값도 쓸모가 있습니다. 다만 직접 확인해서 통과한 설계와는 구분해야 합니다.

[array]: https://computationstructures.org/lectures/caches/caches.html
[measure]: https://people.eecs.berkeley.edu/~bora/Journals/2009/JSSC2009-Nov.pdf#page=2
[grossar]: https://lirias.kuleuven.be/retrieve/b678ddf6-09eb-46e7-a73d-8c876310fadb
[dynamic]: https://www.cecs.uci.edu/~papers/iccad08/PDFs/Papers/05C.1.pdf#page=3
[leak]: https://mpedram.com/Papers/dual-vt-tox-sram-tvlsi08.pdf#page=3
[column]: https://pure.tue.nl/ws/portalfiles/portal/2895107/657045.pdf#page=72
[drv]: https://www2.eecs.berkeley.edu/bears/2004/STARS/final/qin.pdf
[arraydrv]: https://doi.org/10.1109/ESSCIRC.2007.4430327
[aging]: https://research.ibm.com/publications/impact-of-nbti-induced-statistical-variation-to-sram-cell-stability
[upset]: https://research.ibm.com/publications/low-energy-proton-seus-in-32-nm-soi-srams-at-low-vdd

## 남은 시간에 어떤 설계를 더 검증할까?
{: #unit-23 }

카메라의 메모리 구조는 그대로 두고 layout 변수 하나만 바꾼다고 합시다. 선택할 수 있는 값은 41가지입니다. 배선 길이와 cell의 delay 표만 있으면 대략 얼마나 걸릴지 금방 계산할 수 있습니다. 하지만 실제로 cell을 배치하고 배선을 연결한 뒤 parasitic을 추출해 timing까지 확인하려면 시간이 많이 듭니다. 여덟 번만 해 볼 수 있다면 무엇부터 확인할까요?

**유망한 후보를 찾는 일**과 **최종 설계를 고르는 일**을 나눠 봅시다. 탐색 방법을 비교하는 동안에는 모든 후보가 다른 요구 사항을 만족한다고 가정하고 delay만 비교합니다. 각 방법으로 고른 후보를 정밀하게 계산해 보고 그중 가장 짧은 delay로 평가합니다. 아무리 예측값이 좋아도 직접 확인하지 않은 후보는 제외합니다. 카메라에 쓸 설계를 결정할 때는 나머지 조건도 다시 따져야 합니다.

### 정답을 가려 놓고 layout 고르기

변수를 조금씩 바꿔 가며 0부터 40까지 번호를 붙입니다. Gate를 키우면 처음에는 빨라지다가 load가 커지면서 다시 느려지는 상황을 생각해 봅시다. 간단한 계산으로는 17에서 최솟값을 갖는 매끄러운 포물선이 나올 수 있습니다. 그런데 실제로 배치해 보면 크기에 따라 배선이 돌아가는 구간도 생깁니다. 이런 차이를 흉내 내려고 첫 곡선에 작은 굴곡과 특정 구간에서 delay가 늘어나는 효과를 더했습니다. 두 곡선은 탐색 연습용으로 만든 예이고, 단위는 ps입니다. SRAM cell을 simulation한 결과는 아닙니다.

{% include dtco/diagram.html unit="23" %}

파란 점선은 간단한 모델로 예측한 delay이고 주황색 실선은 각 설정에서 정밀 계산으로 구한 delay입니다. 예측보다 느린 곳도, 빠른 곳도 있죠. 코드에서는 나중에 탐색 결과를 평가하려고 주황색 곡선을 미리 계산해 둡니다. 다만 탐색 알고리즘은 설정을 하나 고를 때마다 그 위치에서 주황색 곡선의 값만 확인할 수 있습니다.

### 한 번의 simulation으로 이웃한 설정에 대해 어디까지 알 수 있을까?

배선 길이를 조금씩 바꾸면서 번호를 붙였다면 번호가 가까울수록 delay도 비슷하리라고 예상할 수 있습니다. 반면 서로 관련 없는 layout에 임의로 번호를 붙였다면 번호가 가깝다는 사실은 별 도움이 되지 않습니다.

앞서 공장 예제에서 본 상관관계는 같은 die에 있는 gate들이 공정 편차의 영향을 함께 받아서 생겼습니다. 여기서는 이웃한 설정의 **예측 오차**가 얼마나 비슷할지 따집니다. 같은 설정으로 같은 simulation을 반복하면 결과는 그대로입니다.

시간이 오래 걸리는 계산을 대신해 결과를 빠르게 예측하는 모델을 **surrogate**라고 합니다. Gaussian process(GP)를 쓰면 실제 delay 곡선이 어떤 모양일지 확률분포로 나타낼 수 있습니다. 우선 각 설정 $x$에서 delay를 평균 $m_0(x)$로 예상했다고 합시다. 그런데 simulation을 해 보니 $x$에서 신호가 예상보다 늦게 도착했습니다. 그렇다면 다른 설정 $z$에서도 예상 시간을 늘려 잡아야 할까요? 두 곳의 예측 오차가 얼마나 비슷할지에 대해 다음과 같이 가정해 보겠습니다.

$$
k(x,z)=5^2\exp\left[-\frac{(x-z)^2}{2\cdot4^2}\right].
$$

데이터를 보기 전에 가능한 곡선을 여러 개 그려 놓았다고 합시다. 한 지점에서 각 곡선의 높이를 읽어 모으면 정규분포를 따릅니다. GP에서는 여기에 조건이 하나 더 붙습니다. 한 곡선에서 읽은 **여러 지점의 높이를 한 묶음으로** 보면 결합정규분포를 따른다고 가정합니다.

이제 설정 두 개를 고릅니다. 곡선마다 두 지점의 높이에서 각각 해당 지점의 평균을 빼고 두 편차를 곱합니다. 그 곱의 평균이 **공분산(covariance)**입니다. 두 지점에서 평균보다 함께 높거나 함께 낮으면 곱이 양수이고, 한쪽만 높고 다른 쪽은 낮으면 음수입니다. 이 곱을 평균했을 때 양수라면 두 값은 대체로 같은 방향으로 움직입니다. 이 공분산을 정하는 함수 $k$를 **kernel**이라고 합니다. 공분산을 두 표준편차의 곱으로 나누면 상관계수가 나옵니다.

식에 나온 두 숫자의 역할은 다릅니다. $z=x$를 대입하면 지수함수 값은 1입니다. 자기 자신과의 covariance는 분산이므로 $k(x,x)=25$가 되고, 단위를 고려해 제곱근을 구하면 표준편차는 5 ps입니다. 반면 분모의 4는 시간이 아니라 **설정끼리 몇 칸 떨어져 있는지**를 재는 기준입니다. 네 칸 떨어진 두 설정의 상관계수는 $e^{-1/2}$로 약 0.61입니다. 두 숫자 모두 모델을 만들 때 정한 값입니다. 한 칸만 옮겨도 설계가 크게 달라진다면 곡선이 매끄럽다는 가정부터 맞지 않을 수 있습니다.

처음에 모든 설정의 delay를 70 ps로 예상했는데 설정 0에서 정밀 계산을 해 보니 76.404 ps가 나왔습니다. 예상보다 6.404 ps 더 걸렸습니다. 설정 4에서는 그 차이에 상관계수를 곱한 $6.404 e^{-1/2}$ ps만 더합니다. 따라서 예상 delay는 70 ps에서 73.884 ps로 늘어납니다. 확인한 지점에서 멀어질수록 더해 주는 값은 작아지고 표준편차는 다시 5 ps에 가까워집니다.

{% include dtco/diagram.html unit="23" panel="2" %}

<details markdown="1">
<summary>한 곳만 확인했는데 왜 다른 곳의 불확실성도 줄어들까요?</summary>

서로 독립인 표준정규분포 난수 $U$와 $V$를 뽑아 두 설정의 delay를 다음과 같이 나타냅니다.

$$
\begin{aligned}
D_0 &= 70+5U,\\
D_4 &= 70+5cU\\
&\quad+5\sqrt{1-c^2}\,V,\\
c&=e^{-1/2}.
\end{aligned}
$$

첫 번째 난수는 두 delay에 모두 들어가고 두 번째 난수는 두 번째 delay에만 들어갑니다. 두 delay의 분산은 각각 25이고 공분산은 $25c$입니다. 첫 번째 delay를 확인하면 이 모델에서는 $U=(76.404-70)/5$로 값이 정해집니다. 이제 $V$가 들어 있는 항만 모릅니다. 두 번째 설정에서 새로 구한 평균은 73.884 ps, 표준편차는 $5\sqrt{1-c^2}\approx3.975$ ps입니다.

예상보다 짧은 delay가 나왔다면 평균은 반대쪽으로 움직이지만 표준편차는 똑같습니다. Kernel과 관측 잡음의 크기가 정해져 있으면 여기서 계산하는 불확실성은 결과가 얼마나 의외였는지가 아니라 **어디를 확인했는지**에 따라 달라집니다.

</details>

결과가 하나 나올 때마다 평균 $m$과 표준편차 $\sigma$를 다시 구합니다. **Bayesian optimization**에서는 이 예측을 바탕으로 다음에 어느 설정을 계산할지 정합니다. 지금 당장 설계를 골라야 하고 평균 delay만 중요하다면 예측한 평균이 가장 작은 쪽을 고르면 되겠지요. 하지만 simulation을 더 해 볼 수 있다면 지금까지 확인한 후보 중 가장 빠른 설계를 남겨 두고 다른 설정을 시험해 봐도 됩니다. 새 후보가 더 느리면 원래 설계를 쓰면 되니까요. 평균 delay가 조금 더 길어도 예측의 불확실성이 큰 후보라면 지금까지의 최고 기록을 앞지를 수도 있습니다. 이런 가능성을 선택에 어떻게 반영할까요? 한 가지 방법은 아직 시도하지 않은 설정마다 아래 점수를 구해서 가장 낮은 쪽을 고르는 겁니다.

$$
a(x)=m(x)-w\sigma(x).
$$

첫 항만 보면 delay가 짧을 것으로 예상되는 쪽이 유리합니다. 그런데 아직 잘 모르는 설정에서는 예상보다 훨씬 좋은 결과가 나올 수도 있습니다. 그래서 표준편차가 클수록 점수를 더 많이 깎아 줍니다. 이 **lower confidence bound**는 탐색 순서를 정하는 점수이지 다음 결과가 반드시 이 값보다 크다는 보장은 아닙니다. $w=0$이면 예측의 불확실성을 무시합니다.

후보가 둘뿐인 예를 따로 봅시다. A는 평균 64 ps에 표준편차 1 ps, B는 평균 68 ps에 표준편차 5 ps로 예측했습니다. 평균만 보면 A가 낫습니다. 가중치를 2로 두면 점수는 각각 62 ps와 58 ps로 B가 더 낮습니다. 그러면 **다음 simulation**은 B로 합니다. B로 설계하겠다고 결정한 건 아닙니다. 막상 계산해 보니 B가 73 ps일 수도 있으니까요.

{% include dtco/diagram.html unit="23" panel="3" %}

좋은 결과가 예상되는 곳을 더 살펴볼지, 아직 잘 모르는 곳을 알아볼지 결정하는 문제를 흔히 **exploitation과 exploration 사이의 선택**이라고 합니다. [Snoek, Larochelle, Adams의 논문](https://www.cs.princeton.edu/~rpa/pubs/snoek2012practical.pdf)에서는 이때 쓸 만한 여러 방법을 다룹니다.

<details markdown="1">
<summary>GP를 갱신할 때 어떤 연립방정식을 풀까</summary>

이미 계산한 설정의 목록을 $X$, 각 설정에서 얻은 delay를 $y$라고 합시다. 모든 설정 쌍의 $k(x,z)$를 표로 정리한 행렬이 $K$입니다. 이 중에서 이미 계산한 설정에 해당하는 행과 열만 남기면 $K_{XX}$입니다. 각 설정과 새 후보 $x$ 사이의 covariance를 한 열로 모으면 $K_{Xx}$가 됩니다. 다음 식을 풀면 관측값마다 가중치가 하나씩 나옵니다.

$$
(K_{XX}+\epsilon I)v_x=K_{Xx}.
$$

이미 계산한 곳에서 예측이 얼마나 빗나갔는지 알면, 그 오차에 가중치 $v_x$를 적용해 $x$에서의 예측을 수정할 수 있습니다. 관측값 사이의 관계까지 고려하는 이유는 거의 같은 정보를 두 번 얻고도 서로 독립적인 단서 두 개가 생겼다고 판단하지 않기 위해서입니다. 분산을 구할 때는 기존 분산에서 관측값으로 설명할 수 있는 부분을 뺍니다.

$$
\begin{aligned}
m(x)&=m_0(x)\\
&\quad+(y-m_0(X))^T v_x,\\
\sigma^2(x)&=K_{xx}-K_{xX}v_x.
\end{aligned}
$$

아래 코드에서 대각선에 매우 작은 값을 더한 이유는 수치 계산을 안정적으로 하기 위해서입니다. 측정에 잡음이 있다면 그 영향도 모델에 반영합니다. [Rasmussen과 Williams의 책 2장](https://gaussianprocess.org/gpml/chapters/RW2.pdf)에서는 결합정규분포에 관측값이 주어졌을 때의 조건부분포를 구해 위 식을 유도합니다. 여기서 계산한 불확실성은 가정한 모델 안에서의 값입니다. 모델에서 빠진 물리 현상의 영향까지 알려 주지는 않습니다.

</details>

### 여덟 번 계산할 비용으로 어디까지 찾을 수 있을까?

Grid search에서는 간격이 가급적 고르게 여덟 곳을 고르고, random search에서는 중복 없이 여덟 곳을 무작위로 고릅니다. 기본 GP에도 같은 횟수를 주고 처음에는 모든 설정에서 평균을 70 ps로 둡니다. 마지막으로 간단한 모델로 모든 설정을 한 번씩 계산하는 비용이 정밀 계산 한 번과 같다고 합시다. 그러면 그 결과를 평균 곡선으로 쓰고 나머지 일곱 번의 정밀 계산으로 어디서 오차가 나는지 학습할 수 있습니다.

두 GP 모두 처음에는 양 끝과 가운데를 계산합니다. 이 세 번도 예산에 포함하고 탐색 가중치는 2로 둡니다. 여기서는 간단한 모델로 전체 곡선을 미리 계산했지만 [multi-fidelity optimization](https://proceedings.mlr.press/v70/kandasamy17a.html)에서는 매번 얼마나 정밀하게 계산할지도 정할 수 있습니다.

```python
import numpy as np

x = np.arange(41)
cheap = 63 + .036*(x-17)**2
truth = cheap + 3*np.cos(.60*x) + 4*np.exp(-.5*((x-20)/2)**2)
K = 25*np.exp(-.5*((x[:, None]-x[None, :])/4)**2)

def search(prior, calls, weight=2):
    seen = [0, 20, 40]
    while len(seen) < calls:
        # Columns of W contain the weights for all 41 predictions.
        A = K[np.ix_(seen, seen)] + 1e-8*np.eye(len(seen))
        W = np.linalg.solve(A, K[seen])
        mean = prior + (truth[seen]-prior[seen]) @ W
        var = K.diagonal() - (K[seen]*W).sum(axis=0)
        score = mean - weight*np.sqrt(np.maximum(0, var))
        score[seen] = np.inf
        seen.append(int(score.argmin()))
    return seen

def best(ids):
    return min(truth[ids])

grid = np.rint(np.linspace(0, 40, 8)).astype(int)
plain = search(np.full(41, 70.), 8)
mixed = search(cheap, 7)
rng = np.random.default_rng(23)
random_best = [best(rng.choice(41, 8, replace=False)) for _ in range(1000)]
for ids in (grid, plain, mixed):
    print(ids, round(best(ids), 3))
print(np.round(np.percentile(random_best, [25, 50, 75]), 3))
print(truth.argmin(), round(truth.min(), 3))
assert len(set(plain)) == 8 and len(set(mixed)) == 7
```

Grid search에서 얻은 최단 delay는 62.156 ps입니다. Random search를 독립적으로 1,000번 반복했을 때 각 탐색에서 얻은 최단 delay의 중앙값도 62.156 ps입니다. 가운데 절반은 60.623~63.201 ps에 분포합니다. 한 번의 탐색에 정밀 계산을 여덟 번씩 썼으니 1,000번 중 가장 운이 좋았을 때의 값을 가져와 여덟 번만 계산한 결과라고 하면 안 됩니다.

Random search는 모델을 만들지 않고도 확인할 수 있습니다. 서로 다른 설정 여덟 개를 무작위로 고르면 특정 설정이 포함될 확률은 $8/41\approx19.5\%$입니다. 최솟값이 한 곳에만 있으니 정답을 고를 확률도 같습니다. 한 번 놓쳤다고 해서 이상할 게 없죠. 실무에서는 timing 목표를 만족하는 설정을 하나라도 찾을 수 있을지가 더 중요할 수 있습니다. 목표를 만족하는 설정이 다섯 개라고 합시다. 그 다섯 개를 모두 놓치는 경우는 나머지 36개 중에서만 여덟 개를 뽑았을 때입니다.

$$
\Pr(\text{no success})=\frac{36}{41}\frac{35}{40}\cdots\frac{29}{34}.
$$

한 번씩 빗나갈 때마다 남은 후보 중에서 다시 빗나갈 확률을 차례로 곱합니다. 코드처럼 이미 고른 설정을 제외하고 나머지 중에서 같은 확률로 뽑으면 전부 놓칠 확률은 약 31.7%, 하나라도 찾을 확률은 약 68.3%입니다.

기본 GP에서는 63.201 ps, 두 모델을 함께 썼을 때는 63.965 ps가 나옵니다. 세 방법 중에서는 grid search가 설정 17에서 얻은 62.156 ps가 가장 짧습니다. 세 방법 모두 설정 15에 있는 최솟값 60.586 ps를 놓쳤습니다.

아래 실습에서는 기본 GP를 씁니다. `4, w = 2`를 눌러 보세요. 가중치를 2로 두면 처음 세 곳에 이어 네 번째로 설정 12를 평가합니다. 그다음에는 어디를 평가하면 좋을까요? 위 그래프에서 15와 28을 비교해 봅시다.

파란색 평균 곡선을 보면 15에서 delay가 더 짧을 것으로 예상되지만, 예측이 더 불확실한 곳은 28입니다. 불확실성까지 반영한 점수(주황색 점선)는 각각 약 61.40 ps와 60.30 ps입니다. 점수가 더 낮은 28을 다음에 평가하는 이유입니다. 아래 그래프를 보면 모델이 놓친 곳에서 실제로는 곡선이 움푹 들어가 있습니다. `8, w = 2`를 누르고 평가 순서를 따라가 보세요. 마지막으로 평가한 곳은 설정 25입니다.

{% include dtco/experiment.html lab="23" %}

<details markdown="1">
<summary>연습: 탐색 가중치를 1로 바꾸면 grid search보다 좋은 결과를 얻을까요?</summary>

이번에는 15를 선택해 최솟값을 찾습니다. 다만 결과를 본 다음 가장 유리한 가중치를 고르는 것도 시작할 때는 없었던 정보를 쓰는 셈입니다. 새로 비교할 때는 가중치와 탐색 방법을 미리 정해 두고 처음 보는 문제로 평가해야 합니다. 조정에 든 비용도 예산에 넣거나 별도로 밝혀야 합니다.

</details>

### GP는 경로를 가장 빠르게 만드는 receiver 크기를 찾을까?

6편에서 비교한 네 가지 크기로 돌아가 봅시다. 최종 load는 14 fF로 고정하고 배선이 바뀌면 처음부터 다시 탐색합니다. 단일 지수 함수로 근사한 모델로 **세 가지 크기**의 delay만 계산할 수 있다고 합시다. 탐색 알고리즘에는 식을 알려 주지 않고 고른 크기의 delay만 알려 줍니다. 이 정도 계산이라면 네 가지를 모두 구해도 되지만, 하나를 가려 두면 탐색 결과가 맞았는지 확인할 수 있습니다.

GP는 X1과 X4를 평가한 뒤 X2와 X3 중 하나를 고릅니다. 관측 전 평균은 50 ps, 표준편차는 5 ps로 두고 kernel의 길이 척도는 크기 한 단계로 정합니다. 탐색 가중치는 앞에서와 같이 2입니다. Grid search는 중간값을 내림해 X1, X2, X4를 고릅니다. Random search는 크기가 겹치지 않게 세 가지를 같은 확률로 뽑습니다.

| 배선 저항 | GP 최단 시간(ps) | Grid 최단 시간(ps) | 네 가지 중 가장 빠른 크기 |
|:--|--:|--:|:--|
| 0.6 kΩ | 43.576 | 43.668 | X3 |
| 1 kΩ | 45.517 | 45.055 | X2 |

GP는 **두 배선 모두** X3를 고릅니다. 아직 평가하지 않은 두 크기는 양 끝에서 대칭인 위치에 있어 예측의 불확실성이 같습니다. X1보다 X4가 빠르니 X4에 가까운 쪽을 고른 겁니다. 하지만 저항이 큰 배선에서는 X3의 입력을 충전하는 데 시간이 더 걸려 예측이 빗나갑니다. 무작위로 세 가지씩 뽑을 때는 어느 배선에서든 가능한 네 조합 중 세 조합에 가장 빠른 크기가 들어 있습니다. 기존 배선에서는 가장 빠른 크기조차 44 ps를 넘깁니다.

<details markdown="1">
<summary>GP에 나머지 두 크기의 delay를 알려 주지 않고 세 방법 비교하기</summary>

Covariance 행렬도, 처음 평가할 두 크기도 정해져 있습니다. 따라서 delay를 알기 전에 가중치와 표준편차를 구해 둘 수 있습니다. 배선별로 마지막에 출력하는 네 값은 뽑힐 확률이 같은 네 조합에서 각각 얻은 최단 시간입니다. GP가 네 번 더 평가한 결과가 아닙니다.

```python
from itertools import combinations
import numpy as np

s = np.arange(1, 5)
K = 25*np.exp(-.5*(s[:, None]-s[None, :])**2)
start = [0, 3]  # X1 and X4
W = np.linalg.solve(K[np.ix_(start, start)], K[start])
sd = np.sqrt(np.maximum(0, K.diagonal() - (K[start]*W).sum(axis=0)))

for rw in (.6, 1.):
    def run(size):
        return np.log(2)*(4*(3+2*size) + rw*(1+2*size) + 4*(1+14/size))

    measured = run(s[start])
    mean = 50 + (measured-50) @ W
    score = mean - 2*sd
    score[start] = np.inf
    third = s[score.argmin()]
    best_gp = min(measured.min(), run(third))

    # Reveal all four only for scoring and alternate policies.
    y = run(s)
    best_grid = y[[0, 1, 3]].min()
    random_bests = [min(sample) for sample in combinations(y, 3)]
    print(rw, "X"+str(third), np.round([best_gp, best_grid, y.min()], 3))
    print("Random:", np.round(sorted(random_bests), 3))
    assert sum(v == y.min() for v in random_bests) == 3
```

</details>

### 어떤 불확실성을 줄일 수 있을까?
{: id="실제-설계에서-탐색을-자동화하기-전에" }

**Active learning**에서는 지금까지 얻은 결과를 보고 다음에 어떤 데이터를 모을지 정합니다. 소자 특성 곡선을 더 정확히 그리려 할 때와 block 설계를 고르려 할 때는 마지막 한 번의 계산을 어디에 쓸지도 달라집니다.

| 알고 싶은 것 | 무엇을 예측하고 어디서 데이터를 더 얻을까? | 따로 검증할 것 |
|:--|:--|:--|
| TCAD로 계산한 소자 특성 | 소자 형상, bias, 온도에 따라 간단한 모델의 전류나 전하 예측이 얼마나 빗나가는지 GP로 학습합니다. 동작 조건 근처에서 불확실성이 큰 곳을 더 계산합니다. | 한 가지 형상은 통째로 빼 두고 검증합니다. 곡선이 급격히 꺾이는 곳을 놓쳤다면 학습용 소자에서 그 주변을 더 계산하고 새 데이터로 다시 검증합니다. |
| 측정값에 맞는 compact model | 계수와 bias로 전류와 전하를 예측합니다. 각 오차를 측정 불확실성으로 나눈 뒤 제곱합이 작아지도록 계수를 맞춥니다. 여러 모델이 비슷하게 맞으면 예측이 서로 다른 조건을 찾습니다. | 계수를 맞출 때 빼 둔 전하 데이터나 inverter의 반대쪽 edge로 검증합니다. 어느 모델도 맞지 않으면 가정부터 다시 살핍니다. |
| 구현할 block | Cell 종류와 연결 구조, 배치 조건처럼 성격이 다른 입력을 함께 다루려면 여러 decision tree의 예측을 종합하는 방법을 써 볼 수 있습니다. 전력, delay, 면적을 예측하고 제약을 만족할 확률도 구합니다. | 설계 단위로 빼 둔 데이터에서 예측 오차와 통과 확률을 검증합니다. 선택한 후보는 직접 구현하고 report를 확인합니다. |

서로 다른 계수 조합이 한 측정값을 똑같이 재현하기도 합니다. 한 조합으로 실행한 simulation 결과를 GP가 아무리 정확히 예측해도 이런 **parameter degeneracy**는 남습니다. 3편의 두 저항 모델을 떠올려 보세요. 두 모델 모두 1.3 kΩ을 예측하는 overdrive는 0.50 V입니다. 반면 0.25 V에서는 각각 2.3 kΩ과 1.8 kΩ을 예측합니다. 두 조건 모두 측정 오차의 표준편차가 0.10 kΩ이라면 처음에는 차이가 없다가 나중에는 표준편차의 다섯 배만큼 벌어집니다. 두 bias 중에서는 0.25 V에서 측정하는 편이 낫습니다. [Yu 등의 연구](https://doi.org/10.1109/TCAD.2015.2514083)에서는 compact model의 계수를 구할 때 기대하는 정보량의 증가를 기준으로 bias를 고르는 방법을 다룹니다.

어느 모델을 쓰느냐에 따라 실제 선택도 달라질까요? 처음 bias에서 access resistance를 20% 줄이는 안과 channel 저항을 10% 줄이는 안을 비교해 봅시다. 모델 A에서는 각각 0.06 kΩ과 0.10 kΩ을, 모델 B에서는 각각 0.16 kΩ과 0.05 kΩ을 줄일 수 있습니다. **어느 저항부터 줄일지 결론이 바뀝니다.** 두 안을 모두 시험하는 비용과, 두 모델을 구별한 뒤 한쪽 안만 검증하는 비용을 비교합니다. 후자가 더 저렴하고 측정으로 어느 안이 유리한지 가릴 수 있다면 측정부터 합니다. 두 모델 모두 같은 설계가 확실히 유리하다고 예측하면 그 설계를 바로 검증해도 됩니다.

<details markdown="1">
<summary>Bayesian optimization에 두 모델을 함께 쓰려면?</summary>

가능한 모델은 둘뿐이고 처음에는 둘 다 맞을 확률이 같다고 가정합니다. 이번에는 0.25 V에서 2.10 kΩ이 나왔다고 합시다. 측정 오차는 평균이 0이고 표준편차가 0.10 kΩ인 정규분포를 따릅니다. 측정값과 모델 A, B의 예측값은 각각 표준편차의 두 배와 세 배만큼 차이가 납니다. 따라서 likelihood ratio는 $e^{(3^2-2^2)/2}\approx12.18$이고, A가 맞을 확률은 $12.18/(1+12.18)\approx0.924$로 올라갑니다. 계산할 때는 B도 남겨 둡니다. 두 모델이 모두 측정값을 제대로 설명하지 못한다면 어느 쪽이 상대적으로 더 잘 맞는지만 봐서는 안 됩니다.

두 공정 변경안의 저항 감소량을 각 모델이 맞을 확률에 따라 가중평균해 봅시다. 처음에 두 모델의 가중치가 같을 때는 access 저항을 줄이면 0.110 kΩ, channel 저항을 줄이면 0.075 kΩ을 아낄 것으로 예상했습니다. 측정 후에는 기대하는 감소량이 각각 약 0.068 kΩ과 0.096 kΩ으로 바뀝니다. 이제는 channel 저항을 줄이는 안부터 시험합니다.

Block 전체의 성능을 예측할 때는 모델별 예측에도 불확실성이 있습니다. 각 설계에 대해 이 확률대로 모델을 하나 뽑고, 해당 모델의 결과를 학습한 surrogate에서 성능과 제약 조건에 해당하는 값을 함께 뽑습니다. 매번 같은 검증 결과를 기준으로 얼마나 나아지는지 계산하되 제약을 어긴 경우에는 개선량을 0으로 둡니다. 이렇게 얻은 개선량을 평균해 예산 안에서 가장 유망한 설계를 평가하고, 새 결과를 얻을 때마다 예측을 갱신합니다. A로 simulation을 하면 A의 응답을 더 잘 예측할 수는 있지만 A가 실제 소자에 잘 맞는지까지 검증한 건 아닙니다.

</details>

### 어느 설계를 더하면 선택지가 늘어날까?

Block 설계에서는 routing에 실패한 경우와 배선까지 마쳤지만 timing이 좋지 않은 경우부터 구분합니다. [Constrained search](https://proceedings.mlr.press/v32/gardner14.html)에서는 제약을 만족할 가능성이 높은 곳도 학습할 수 있습니다.

전력과 delay를 모두 줄여야 한다면 그래프에서 모든 설계보다 오른쪽 위에 기준점을 하나 잡습니다. 지금까지 제약을 만족한 각 점에서 기준점까지 직사각형을 그려 색칠합니다. 색칠한 영역 안의 어느 점을 골라도 이미 찾은 설계 중에 전력을 더 쓰지 않으면서 delay도 더 길지 않은 설계가 있습니다. 새 후보를 추가했을 때 색칠한 면적이 늘어나면 전력과 delay 사이에서 선택할 수 있는 최선의 조합, 즉 **Pareto frontier**가 달라집니다. 아직 평가하지 않은 후보의 결과는 불확실하므로 예측 분포에 따라 늘어날 면적의 평균을 구합니다. 이것이 [expected hypervolume improvement](https://arxiv.org/abs/2006.05078)입니다.

{% include dtco/diagram.html unit="23" panel="4" %}

새 점은 7 mW, 80 ps입니다. 여기서 기준점까지 직사각형을 그리면 꽤 넓어 보이지만 기존 설계로 이미 색칠한 부분을 빼야 합니다. 전력 7에서 9 mW, delay 80에서 95 ps 사이만 새로 늘었습니다. 넓이는 $2\times15=30$ mW·ps입니다. 선택한 좌표에서 면적으로 매긴 점수이지, 실제 동작 중에 소비한 에너지를 측정한 값은 아닙니다.

이번에는 그 점을 **평가하기 전**으로 돌아가 봅시다. 한 번 더 평가할 예산이 남았고 두 후보의 평가 비용은 같습니다. Workload와 그래프의 기준점은 고정하고 칩 면적에는 한도를 둡니다.

- A는 면적 한도 안에 들어오면 그림에 표시한 점을 얻습니다. 한도를 지킬 확률을 50%로 가정합니다. 한도를 넘으면 그래프에서 새로 얻는 면적은 0입니다.
- B는 면적 한도를 반드시 지키고 8 mW, 75 ps를 얻습니다. 그래프에서 새로 늘어나는 직사각형의 넓이는 $1\times20=20$ mW·ps입니다.

A를 평가할 때 그래프에서 늘어날 면적의 기댓값은 $0.5\times30=15$ mW·ps입니다. 따라서 **B를 먼저 평가합니다.** A가 칩 면적 한도를 지킬 확률 $p$가 $2/3$보다 높으면 A를 고릅니다. $p=2/3$이면 두 점수가 같습니다. 여기서 확률은 가정한 값입니다. 카메라의 검사 통과율과는 별개입니다.

{% include dtco/experiment.html lab="23b" %}

<details markdown="1">
<summary>한 번 더 평가할 수 있다면 A를 평가한 뒤에도 B가 유리할까?</summary>

세 번째 후보 C가 새로 생겼다고 합시다. C는 9.5 mW, 62 ps이고 칩 면적 한도를 지킵니다. 평가 비용은 앞의 두 후보와 같습니다. C를 더하면 그래프에서 $(11-9.5)(70-62)=12$ mW·ps만큼 늘어나는데, 전부 A가 추가할 수 있는 영역의 오른쪽에 있습니다.

A가 한도를 지켰다면 B로 더 얻는 건 8에서 9 mW, 75에서 80 ps 사이의 $1\times5=5$ mW·ps뿐입니다. 이때는 C를 고릅니다. A가 면적 한도를 넘었다면 B로 여전히 20 mW·ps를 더 얻을 수 있어 B를 고릅니다. B와 C의 예측값은 그대로인데 다음 선택은 달라집니다.

</details>

### Agent가 읽은 report를 믿어도 될까?

탐색을 맡은 agent는 설계 후보를 제안하고 [OpenROAD AutoTuner](https://openroad-flow-scripts.readthedocs.io/en/latest/user/InstructionsForAutoTuner.html) 같은 도구에 실행을 요청할 수 있습니다. 오늘은 배선 도중에 실행이 멈췄는데 report 폴더에 어제 timing이 잘 나왔을 때의 결과가 남아 있다면 어떨까요? 숫자를 정확히 읽어도 엉뚱한 설계를 좋은 후보로 학습하게 됩니다.

{% include dtco/diagram.html unit="23" panel="5" %}

실행할 때마다 새 ID를 붙이고 빈 폴더를 만듭니다. 명령과 입력 파일, 파일별 hash, 도구와 library 버전, seed, corner, workload, 제약 조건과 필요한 출력 목록을 **run manifest**에 고정합니다. Runner가 이 명세대로 실행하면 parser는 이번에 만든 파일에서 요청한 항목의 값과 단위를 읽습니다. 별도의 checker가 출력 파일과 읽어 온 값을 명세와 대조합니다. 매번 종료 상태, 로그, 출력 파일의 경로와 hash, 검증 결과와 실제 비용을 기록합니다. 재실행할 때도 예산을 차감하고 새 ID를 붙입니다.

- 3편의 inverter에서는 [ngspice](https://ngspice.sourceforge.io/docs.html)가 구한 `tphl`을 입력이 처음 올라가면서 0.4 V를 지나는 시각과 출력이 처음 내려가면서 같은 전압을 지나는 시각의 차이로 검산합니다. 단위는 초에서 ps로 바꿉니다. 정상 종료했어도 기준 전압을 지나지 않았다면 **delay를 구할 수 없습니다.** 소자가 전환되지 않았다고 판단하기 전에 파형, 입력 신호와 관측 구간을 확인합니다.
- [OpenROAD timing](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html)에서는 최종 단계의 결과인지, clock과 corner가 맞는지, parasitic과 경로별 제약이 적용됐는지 확인합니다. 이전 실행의 report는 **이번 관측값으로 쓸 수 없습니다.** 반면 setup 분석을 끝까지 마쳤는데 slack이 음수라면 **제약을 위반한 유효한 결과**입니다. 제약을 학습할 때 쓰고 frontier에서는 뺍니다.

<details markdown="1">
<summary>측정값이 없거나, 오래됐거나, 기한을 넘긴 경우로 checker 시험하기</summary>

단위 변환까지 마쳤다고 가정한 테스트용 기록입니다. Runner는 어떤 실행에서 나온 값인지와 완료 여부를 기록하고, 파형을 검사한 결과는 `edges_ok`에 넣습니다. 한 번에 한 항목씩 검사하므로 한 가지 검사를 통과했다는 사실만으로 block을 채택할 수는 없습니다.

```python
from math import isfinite

def check(request, result):
    # Match these fields against the request, not the optimizer's summary.
    for key in ("run", "stage", "metric", "unit"):
        if result.get(key) != request[key]:
            return "mismatch: " + key
    if result.get("exit") != 0 or result.get("complete") is not True:
        return "incomplete"
    x = result.get("value")
    if type(x) not in (int, float) or not isfinite(x):
        return "no measurement"
    if request["metric"] == "tphl":
        if result.get("edges_ok") is not True:
            return "check waveform"
        ok = x <= request["limit"]
    elif request["metric"] == "setup_slack":
        ok = x >= request["limit"]
    else:
        return "unknown metric"
    return "pass" if ok else "violation"

inv = dict(run="inv7", stage="tran", metric="tphl", unit="ps", limit=20)
sta = dict(run="sta9", stage="final", metric="setup_slack", unit="ps", limit=0)
pulse = dict(inv, exit=0, complete=True, value=18.40, edges_ok=True)
path = dict(sta, exit=0, complete=True, value=-12)
for request, record, expected in [
    (inv, pulse, "pass"),
    (inv, dict(pulse, value=None, edges_ok=False), "no measurement"),
    (inv, dict(pulse, edges_ok=False), "check waveform"),
    (sta, dict(path, run="sta8", value=30), "mismatch: run"),
    (sta, dict(path, unit="ns"), "mismatch: unit"),
    (sta, dict(path, exit=1), "incomplete"),
    (sta, path, "violation"),
]:
    status = check(request, record)
    assert status == expected
    print(request["run"], status)
```

</details>

### 카메라에 쓸 설계로 어느 쪽을 더 검증할까?

다시 2.50 GHz로 동작하는 영상 필터를 생각해 봅시다. 새 설계가 두 가지 있습니다. **연산 우선안**에서는 연산 회로를 더 빠르게 만들었고, **메모리 우선안**에서는 여유 공간의 일부를 메모리 읽기 회로에 썼습니다. 두 설계 모두 면적 한도를 지켰고 같은 영상을 처리할 때 소비 전력도 15 mW 이내입니다. 각각 10,000개씩 만들었다고 가정하고, die마다 연산 회로와 메모리를 **둘 다** 검사합니다. 저장한 값이 바뀌거나 잘못 읽었을 때, 정해진 시간 안에 읽기와 쓰기를 끝내지 못했을 때는 모두 메모리 불량으로 셉니다.

| 검사 항목 | 연산 우선안 | 메모리 우선안 |
|:--|--:|--:|
| 기준 조건에서 연산 한 단계에 걸리는 시간(ps) | 386 | 394 |
| 연산 회로 불량 | 40 | 70 |
| 메모리 불량 | 90 | 50 |
| 둘 다 불량 | 10 | 30 |

이번에 만든 제품의 99% 이상이 두 검사를 모두 통과해야 한다면 어느 쪽을 고를까요? 각 검사의 통과율만 알아도 같은 결론을 낼 수 있을까요?

<details markdown="1">
<summary>두 검사에서 모두 탈락한 die는 한 번만 셉니다</summary>

기준 조건에서 목표인 400 ps까지 여유가 더 많은 쪽은 연산 우선안입니다. 그런데 두 검사의 불량 개수를 그냥 더하면 양쪽 모두에서 탈락한 die를 두 번 세게 됩니다. 겹치는 개수를 한 번 빼면 연산 우선안의 불량은 $40+90-10=120$개로, 두 검사를 모두 통과한 제품은 98.8%에 그칩니다. 메모리 우선안은 $70+50-30=90$개가 불량이라 99.1%가 통과합니다. 검사별로만 보면 둘 다 통과율이 99%를 넘습니다. 양쪽에서 모두 탈락한 die가 몇 개인지 모르면 어느 설계가 최종 조건을 만족하는지 알 수 없습니다.

</details>

**다음에는 메모리 우선안을 검증합니다.** Die별로 검사 기록을 남기고 메모리 불량이 어떤 주소와 데이터 패턴, 온도에서 발생했는지 확인합니다. 통과율 99.1%는 이번 생산분이 정한 기준을 넘었다는 뜻입니다. 앞으로 생산할 칩의 수율이나 오래 사용한 메모리의 reliability까지 보장하지는 않습니다.

Transistor에 전류가 더 많이 흐르면 전압이 바뀌는 시간을 줄일 수 있습니다. 하지만 카메라에서 필요한 건 정확한 pixel 값이 제때 나오는 겁니다. 정해진 전력 안에서 그렇게 동작하는 칩을 충분히 많이 만들 수 있어야 합니다. 소자만 비교했을 때와 달리 메모리까지 포함해 검증하면 어떤 공정과 회로를 선택할지가 달라지는 이유입니다.
