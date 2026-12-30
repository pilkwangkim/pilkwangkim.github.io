---
title: "DTCO 13 · 배선 끝에는 왜 신호가 늦게 도착할까?"
description: "같은 capacitance도 배선의 어느 쪽에 있느냐에 따라 delay에 미치는 영향이 달라집니다. 충전 전류가 흐르는 경로를 따라가면 transistor, contact, 배선 중 어디를 개선하는 게 유리한지 알 수 있습니다."
date: 2026-12-13 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, interconnect]
topic: dtco
math: true
lang: ko
translation_key: dtco-13
series: dtco-from-scratch
series_order: 13
dtco_id: "13"
dtco_part: IV
image:
  path: /assets/img/posts/dtco/13-cover.png
  alt: "Driver, 네 구간으로 나눈 RC 배선, 마지막 receiver의 capacitance"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/13-mobile-cover.png
  mobile_width: 1280
  mobile_height: 924
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Inverter가 5 fF짜리 입력을 구동합니다. 여기에 길이 100 µm인 배선을 연결했더니 배선 자체의 capacitance가 20 fF입니다. 그렇다면 inverter 출력에 25 fF짜리 capacitor 하나를 달고 다시 시뮬레이션하면 될까요?

이때 신호를 보내는 inverter를 **driver**, 반대편에서 신호를 받는 gate를 **receiver**라고 합니다. 여기서 5 fF는 receiver의 입력 capacitance입니다. 이 모델에서는 전압 변화에 이 값을 곱하면 입력에 공급해야 할 전하량이 나옵니다. 배선과 아래층의 도체 사이가 절연되어 있어도 배선 자체에 전하가 쌓입니다. 전압이 1 V 올라갈 때 driver가 공급한 전하량은 두 capacitance를 더해 구할 수 있습니다. 총 25 fC입니다. 하지만 전하량이 맞아도 신호의 도착 시각까지 맞는 건 아닙니다.

배선의 한가운데에 가상의 단면을 하나 그어 보세요. Inverter 쪽 절반을 충전하는 전류는 이 단면을 지날 필요가 없습니다. 반면 신호를 받는 쪽인 receiver를 충전하는 전류는 반드시 단면을 지나야 합니다. Inverter의 출력 pin에 capacitor를 하나만 놓으면 이 차이가 사라집니다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Contact resistance는 어디에 넣어야 할까?

Transistor를 만드는 공정이 **front end of line**(FEOL)입니다. **Middle of line**(MOL)에서는 소자의 단자를 가까운 배선에 연결하고, **back end of line**(BEOL)에서는 더 먼 곳까지 연결할 수 있도록 여러 층의 금속 배선과 via를 만듭니다. 어느 공정에 해당하는지 알면 문제가 생긴 위치를 짐작할 수 있습니다. 다만 공정 이름만으로는 사용 중인 transistor 모델이 어디까지 포함하는지 알 수 없습니다.

예를 들어 측정한 on-state 저항에 drain contact의 저항 40 Ω이 포함돼 있다고 합시다. 이 측정값 전체에 맞춰 transistor 모델을 만든 뒤 layout에서 추출한 40 Ω을 또 더하면 같은 전압 강하를 두 번 계산합니다. 모델의 단자를 contact 앞에 둘지 뒤에 둘지 먼저 정해야 하는 이유입니다. Gate overlap이나 gate 가장자리에서 주변 도체로 퍼지는 전기장에 의한 capacitance도 마찬가지입니다.

소자 시뮬레이션에는 필요에 따라 contact와 주변 도체를 포함할 수 있습니다. 한편 **parasitic extraction**(PEX)은 layout의 모양과 재료 특성으로 resistance와 capacitance를 추정하는 과정입니다. 전자기장을 직접 계산하는 field solver의 결과에 맞춰 둔 규칙을 쓰기도 합니다. [OpenRCX](https://openroad.readthedocs.io/en/latest/main/openroad/rcx/README.html)는 배선의 모양과 주변 배선의 위치 등을 고려해 배선과 ground 사이의 capacitance와 배선 사이의 coupling capacitance, 배선 저항을 추정합니다. 두 결과를 연결하려면 각 모델에 어느 부분까지 들어갔는지 먼저 확인해야 합니다.

## 저항마다 통과하는 전하량이 다릅니다

켜진 transistor를 이상적인 step 전압원과 그 뒤에 직렬로 연결한 일정한 저항 $R_d$로 바꿔 봅시다. 배선 시작점에 직렬로 붙는 contact resistance도 $R_d$에 포함합니다. 균일한 배선의 길이를 $L$, 단위 길이당 저항을 $r$, 단위 길이당 ground capacitance를 $c$, receiver의 capacitance를 $C_L$이라고 하겠습니다. 처음에는 모든 capacitor가 방전돼 있다고 가정합니다. Inductance와 중간 분기, 주변 신호의 영향은 무시합니다.

Receiver의 전압을 최종 전압으로 나누고 시간에 따라 그려 보세요. 처음에는 목표치까지 1만큼 모자라다가 시간이 충분히 지나면 그 차이가 사라집니다. 처음 10 ps 동안 그대로 있다가 한 번에 목표치에 도달한다면 그래프 위에 높이 1, 폭 10 ps인 직사각형이 남습니다. 면적은 10 ps입니다. 전압이 서서히 올라간다면 같은 자리에 남는 면적을 가느다란 조각으로 나눠 더하면 됩니다.

이렇게 정규화한 전압 $v(t)/V$의 곡선과 최종값을 나타내는 수평선 사이의 면적은 시간 단위로 나타낼 수 있습니다. 이 RC 배선에서 그 면적은 다음과 같은 [Elmore first moment](https://doi.org/10.1063/1.1697872)입니다.

$$
\begin{aligned}
\tau_E&=R_d(C_L+cL)\\
&\quad+rLC_L+\tfrac12rcL^2.
\end{aligned}
$$

왼쪽부터 각 항을 읽어 보면 **저항마다 그 저항을 거쳐 충전할 capacitance를 곱한다**는 공통점이 있습니다. Driver는 모든 capacitor를 충전합니다. Receiver를 충전할 전하는 배선 전체를 지나야 하지만 배선 자체를 충전할 전하는 평균적으로 배선 길이의 절반만 지나면 됩니다. 그래서 마지막 항에 절반이 곱해집니다.

배선 길이를 두 배로 늘리면 배선의 저항과 capacitance가 각각 두 배가 됩니다. 따라서 두 값을 곱하는 마지막 항만 길이의 제곱에 비례합니다. 어느 항에도 기준 전압은 나오지 않습니다. 그래프의 면적을 구한 것이지 신호가 특정 전압을 지나는 시각을 구한 게 아니기 때문입니다.

<details markdown="1">
<summary>전압을 적분하면 왜 전하량으로 설명할 수 있을까?</summary>

매 순간 전압원의 전압과 배선 끝 전압의 차이는 경로에 있는 각 저항의 전압 강하를 모두 더한 값입니다. 저항 하나에 걸리는 전압 $R i(t)$를 시간에 대해 적분해 보세요. 전류의 적분은 그 저항을 통과한 전하량입니다. 처음에 모든 capacitor가 방전돼 있었다면 이 전하량은 저항 뒤쪽에 연결된 capacitance의 합에 최종 전압을 곱한 값입니다. 따라서 전압 강하의 적분을 최종 전압으로 나누면 저항과 capacitance의 곱, 즉 시간이 남습니다.

배선 시작점에서 $x$만큼 떨어진 곳의 미소 저항 $r\,dx$를 지나는 전류는 $C_L+c(L-x)$를 충전합니다. 배선 전체에 대해 더하면 다음 두 항을 얻습니다.

$$
\begin{aligned}
&\int_0^L r[C_L+c(L-x)]\,dx\\
&\quad=rLC_L+\frac{rcL^2}{2}.
\end{aligned}
$$

전압이 하나의 지수함수에 따라 변한다면 초깃값과 최종값의 중간에 도달하는 시간은 $\ln(2)\tau_E$입니다. 하지만 배선을 여러 RC 구간으로 나누면 충전 속도가 서로 다른 성분이 섞여 이 관계가 일반적으로 성립하지 않습니다.

[Gupta 등의 RC tree 분석](https://www.cecs.uci.edu/~papers/compendium94-03/papers/1995/dac95/pdffiles/21_2.pdf)에서는 이 차이를 평균과 중앙값으로 설명합니다. 정규화한 impulse response를 시간에 대한 확률분포로 보면 Elmore delay는 이 분포의 평균입니다. Step 입력에 대한 출력 전압은 impulse response를 적분한 값에 비례하므로 전체 면적의 절반이 쌓이는 시각, 즉 중앙값에서 최종 전압의 50%에 도달합니다. 이때 Elmore delay는 50% 도달 시간의 상한입니다.

</details>

## 어느 쪽 저항을 줄이는 게 유리할까?

$R_d=400$ Ω, $r=2$ Ω/µm, $c=0.2$ fF/µm, $C_L=5$ fF로 두겠습니다. 배선 길이가 100 µm이면 세 항은 차례로 10, 1, 2 ps입니다. Capacitance를 모두 driver에 붙여서 계산하면 10 ps밖에 나오지 않습니다. 길이를 두 배로 늘리면 각각 18, 2, 8 ps로 합은 28 ps입니다. 처음의 13 ps에 비해 네 배가 되는 것은 아닙니다.

미적분 없이도 13 ps가 나오는지 계산해 보겠습니다. 맨 위 그림처럼 배선을 네 구간으로 나누면 한 구간은 길이가 25 µm이고 저항은 50 Ω입니다. 각 구간 끝에 5 fF를 모아 놓았습니다. 첫 번째 배선 저항 오른쪽에는 이런 capacitor가 네 개 있고 5 fF짜리 receiver도 있습니다. 두 번째 저항 오른쪽에는 세 개와 receiver가 남습니다. 끝까지 세어 보면 각 저항을 거쳐서 충전해야 할 capacitance는 차례로 25, 20, 15, 10 fF입니다. 따라서 이 회로에서 배선 저항 때문에 늘어나는 시간은 다음과 같습니다.

$$
\frac{50(25+20+15+10)}{1000}
=3.5\ \mathrm{ps}.
$$

Ω과 fF를 곱한 값을 ps로 환산하려고 나눗셈을 했습니다. 여기에 driver의 10 ps를 더하면 13.5 ps입니다. 왜 아까 계산한 13 ps와 다를까요?

{% include dtco/diagram.html panel="2" %}

계단 모양으로 근사한 회로에서는 각 구간을 충전하려면 그 끝까지 전류가 흘러야 합니다. 실제로 균일한 배선이라면 구간 전체에 걸쳐 전하가 쌓입니다. 구간마다 한가운데를 기준으로 오른쪽에 남은 capacitance를 세어 보면 차례로 22.5, 17.5, 12.5, 7.5 fF입니다. 합이 60 fF이므로 배선 저항 때문에 늘어나는 시간은 $50\times60/1000=3$ ps입니다. 직선 아래 면적을 구할 때는 구간 한가운데의 높이로 직사각형을 그리면 한쪽에서 모자란 삼각형과 반대쪽에서 남는 삼각형의 크기가 같습니다. 그래서 이 방법으로 균일한 배선의 **moment**를 정확히 계산할 수 있습니다. Capacitor 네 개로 실제 파형까지 똑같이 재현할 수 있다는 뜻은 아닙니다.

<details markdown="1">
<summary>반대로 25 fF를 전부 배선 끝에 놓으면 어떨까요?</summary>

이번에는 모든 전하가 배선 저항 200 Ω을 전부 거쳐야 합니다. 계산하면 $(400+200)\times25/1000=15$ ps입니다. 양 끝에 놓았을 때의 결과인 10 ps와 15 ps를 평균한 12.5 ps도 정답은 아닙니다. 그렇게 계산하면 receiver까지 배선 한가운데로 옮긴 셈입니다. 여기에서 한가운데에 놓고 계산해도 되는 건 배선 전체에 분포한 20 fF뿐입니다.

</details>

두 저항 중 하나를 20% 줄인다고 생각해 보세요. 배선이 얼마나 길어지면 driver보다 배선의 저항을 줄이는 편이 더 유리해질까요?

{% include dtco/experiment.html %}

<details markdown="1">
<summary>두 결과가 역전되는 길이를 찾고 배선을 잘게 나눠 first moment 검산하기</summary>

```python
from math import isclose

def moments(L, rd=400, r=2, c=0.2, load=5, n=100):
    # Ω × fF = 0.001 ps. Place each slice's capacitance at its midpoint.
    driver = rd * (load + c*L)
    wire = r*L*load + 0.5*r*c*L**2
    dx = L/n
    total = (rd + r*L)*load
    total += sum((rd + r*(i+0.5)*dx)*c*dx for i in range(n))
    assert isclose(driver + wire, total)
    return driver/1000, wire/1000

assert sum(moments(100)) == 13
assert sum(moments(200)) == 28
for L in range(1, 601):
    driver, wire = moments(L)
    if wire > driver:
        print(L, "µm: wire saving first exceeds driver saving")
        break
assert L == 377
```

초기 설정에서 배선 길이를 µm 단위로 하나씩 늘리면 377 µm에서 처음으로 배선 저항을 줄이는 쪽이 더 유리해집니다. 배선 길이가 늘수록 배선 저항이 기여하는 항이 더 빠르게 커지기 때문입니다.

여기서는 두 **저항**을 같은 비율로 줄였을 때를 비교합니다. Effective current가 20% 늘었다고 해서 저항이 20% 줄었다는 뜻은 아닙니다. 실제로 소자를 바꾸면 input capacitance도 달라질 수 있습니다. 공정 후보를 비교할 때는 해당 소자의 모델을 적용하고 입력과 배선 조건을 맞춰 다시 측정해야 합니다.

</details>

## 옆 배선도 동시에 바뀐다면?

두 배선 사이에 있는 capacitor에 흐르는 전류는 두 배선 사이의 전압 차이가 **얼마나 빨리 변하느냐**에 따라 달라집니다. A에서 이 capacitor로 흐르는 전류는 $C_c\,d(V_A-V_B)/dt$입니다. 두 전압이 같은 기울기로 변하면 전류는 흐르지 않습니다. B의 전압이 일정하면 A에서 본 load는 $C_c$입니다. B가 같은 속도로 반대 방향으로 변하면 A에서는 두 배의 전류를 공급해야 합니다.

{% include dtco/diagram.html panel="3" %}

위의 세 경우는 각 파형에 해당하는 결과입니다. 항상 같은 배수를 적용할 수는 없습니다. 두 신호의 전환 시점이 어긋나면 결과도 달라집니다. 한쪽 신호가 바뀌면서 가만히 있어야 할 옆 배선의 전압까지 흔들기도 합니다. 이런 간섭이 **crosstalk**입니다.

전원 배선에서는 또 다른 문제가 생깁니다. 전류가 계속 흐르면 $IR$만큼 전압이 떨어져 회로에 실제로 걸리는 전압이 작아집니다. 같은 전류가 흐를 때 금속 단면적을 줄이면 전류 밀도가 커집니다. 경계면에서의 scattering 때문에 resistivity 자체가 커질 수도 있습니다. 전류가 흐르는 동안 금속 원자가 서서히 이동하는 **electromigration**에는 온도와 전류 밀도가 모두 중요합니다. [Imec의 배선 연구](https://www.imec-int.com/en/articles/mitigating-thermal-bottleneck-advanced-interconnects)는 전기적 특성과 열 문제를 함께 다룹니다.

## 40 Ω짜리 via를 어디에 놓을까?

100 µm 배선의 바로 앞에 via를 하나 넣는 경우와 배선 끝의 receiver 직전에 넣는 경우를 비교해 보세요. 두 경우의 first moment가 같을까요?

<details markdown="1">
<summary>Via를 통과한 전류가 어느 capacitor를 충전하는지 확인하기</summary>

앞에 놓으면 $40\times25/1000=1$ ps가 늘고, 끝에 놓으면 $40\times5/1000=0.2$ ps가 늘어납니다. Via의 저항은 같지만 앞에 놓은 via를 통과하는 전하량이 다섯 배입니다. Via 자체의 capacitance는 무시한 계산입니다.

</details>

긴 배선을 거친 신호는 기준 전압을 지나는 시각이 늦어질 뿐 아니라 일정한 전압 구간을 지나는 데도 더 오래 걸릴 수 있습니다. 이 파형을 입력으로 받는 다음 gate의 delay를 구하려면 경로에 있는 transistor를 매번 전부 시뮬레이션해야 할까요?
