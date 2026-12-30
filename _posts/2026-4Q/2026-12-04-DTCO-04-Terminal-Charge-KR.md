---
title: "DTCO 04 · Gate capacitance를 잰다는 건 무엇을 측정하는 걸까?"
description: "Gate 전압을 세 번 모두 똑같이 0.8 V만큼 올립니다. Drain 전압이 어떻게 변하느냐에 따라 앞단의 driver가 공급해야 하는 전하량이 달라집니다."
date: 2026-12-04 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, capacitance, cmos]
topic: dtco
math: true
lang: ko
translation_key: dtco-04
series: dtco-from-scratch
series_order: 4
dtco_id: "04"
dtco_part: I
image:
  path: /assets/img/posts/dtco/04-cover.png
  alt: "Gate 전압이 일정할 때 drain 전압이 내려가면서 양쪽 전극의 전하가 변하는 모습."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/04-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1030
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Transistor의 gate 전압을 일정하게 유지한 채 drain 전압을 내려 봅시다. Gate oxide가 완벽한 절연체여도 gate에 연결된 전압원에서 전류가 흐를 수 있을까요?

Gate에 전압계를 연결해 봐야 읽히는 전압은 늘 같습니다. 대신 gate 전압을 유지하는 전압원에 전류계를 직렬로 연결해 봅시다. 전기장이 바뀌는 동안 전압을 일정하게 유지하려면 전압원이 gate 전극에 전하를 더 공급해야 할 수 있습니다.

{% include dtco/notebook.html %}

## 금속판 두 장으로 생각해 보자

다음 inverter의 입력 쪽을 보죠. 앞의 driver는 transistor의 gate에 연결돼 있지만 **같은 transistor의 drain**은 다음 출력에 연결돼 있습니다. 둘은 서로 다른 배선입니다. 두 배선 사이의 coupling만 따로 보려고 일단 transistor 대신 $0.5\,\mathrm{fF}$의 capacitor를 연결해 봅시다. 양쪽에 전압원을 따로 연결하면 각 전극의 전압을 원하는 대로 바꿀 수 있습니다.

첫 식에서는 이 두 전극 사이의 capacitance만 고려합니다. Gate 전압이 더 높을 때 gate 쪽 전하가 양수가 되도록 하고, gate로 들어오는 전류를 양수로 정합니다. 그림에서 ground에 연결된 다른 capacitor는 gate 전압이 일정한 동안에는 전류가 흐르지 않습니다.

{% include dtco/diagram.html %}

$$
\begin{aligned}
Q_g&=C_{gd}(V_g-V_d),\\
i_g&=C_{gd}\left(\frac{dV_g}{dt}-\frac{dV_d}{dt}\right).
\end{aligned}
$$

Gate 전압을 고정하고 drain 전압을 $0.8\,\mathrm V$만큼 내리면 전압원에서 gate로 $0.4\,\mathrm{fC}$의 전하가 들어옵니다. 반대쪽 전극에서는 같은 양의 양전하가 빠져나갑니다. 전하가 유전체를 통과할 필요는 없습니다. 전압이 바뀌기 전에도, 다 바뀐 뒤에도 전류는 0 A입니다.

## 앞단의 driver가 공급할 전하량은 얼마일까?

이번에는 gate 전압을 0에서 $0.8\,\mathrm V$까지 올립니다. Gate와 ground 사이의 $1\,\mathrm{fF}$도 계산에 넣고, 이 값을 $C_0$라고 하겠습니다. 그러면 **gate 전체의 전하 변화량**은 다음과 같습니다.

$$
\Delta Q_g=C_0\Delta V_g+C_{gd}(\Delta V_g-\Delta V_d).
$$

Gate와 ground 사이의 capacitor를 충전하는 데는 어느 경우든 $0.8\,\mathrm{fC}$가 필요합니다. 두 번째 항은 **양쪽 전압이 각각 어느 방향으로 얼마나 변했는지**에 따라 달라집니다. Gate 전압은 ground에서 전원 전압까지 올라가고, 반대로 drain 전압은 전원 전압에서 ground까지 내려간다고 합시다. 그러면 $V_g-V_d$는 $-0.8$에서 $+0.8\,\mathrm V$로 바뀝니다. 어느 단자도 전원 전압을 넘지 않는데 두 단자 사이의 전압은 $1.6\,\mathrm V$만큼 변합니다.

| Drain 전압 | Gate와 drain 사이 전압 차이의 변화량 | Gate의 전체 전하 변화량 |
|:--|--:|--:|
| 0.8 V 상승 | 0 V | 0.8 fC |
| 일정 | 0.8 V | 1.2 fC |
| 0.8 V 하강 | 1.6 V | 1.6 fC |

마지막 줄이 inverter 동작과 비슷합니다. Gate와 drain 사이의 capacitor에만 필요한 전하량을 보면 drain 전압을 고정했을 때의 두 배입니다. 이를 **Miller multiplication**이라고 합니다. 모든 capacitance가 두 배가 되는 건 아닙니다. 첫 줄은 두 전극을 별도로 구동한 예로, 입력과 출력이 반대로 바뀌는 inverter의 일반적인 동작과는 다릅니다.

## 전하가 driver로 되돌아갈 수도 있을까?

표의 첫 줄에서 gate에 최종적으로 더해진 전하량이 가장 적습니다. **최대 전류**도 가장 작을까요? 먼저 두 전압을 동시에 같은 속도로 올려 보세요. 그다음에는 gate 전압이 다 올라간 뒤에 drain 전압을 올려 봅니다. 두 실험에서 달라지는 건 각 전압이 올라가는 시점뿐입니다.

{% include dtco/diagram.html panel="4" %}

두 번째 실험에서는 driver가 처음에 $1.2\,\mathrm{fC}$를 공급했다가 나중에 $0.4\,\mathrm{fC}$를 **돌려받습니다**. 이때 gate 전압은 그대로입니다. Drain 전압이 gate 전압에 가까워지면 두 전극 사이의 전기장이 약해집니다. Gate에 더 쌓아 뒀던 양전하가 필요 없어지는 겁니다. 이때 전류가 음수라고 해서 gate leakage가 생긴 건 아닙니다. 전하가 돌아왔다는 사실만으로 driver가 에너지를 얼마나 회수했는지도 알 수 없습니다.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>전체 전하량이 같아도 최대 전류가 다른 이유</summary>

Gate 전압의 변화율이 0이 아닌 구간에서 gate로 들어오는 전체 전류를 그 변화율로 나눠 봅시다. 이 값이 **apparent input capacitance**입니다. Gate와 ground 사이에 capacitor를 하나만 달아서 그 순간 똑같은 전류가 흐르게 하려면 capacitance가 얼마여야 하는지를 나타냅니다.

$$
C_{\mathrm{app}}=C_0+C_{gd}\left(1-\frac{dV_d}{dV_g}\right).
$$

이렇게 계산한 값은 두 전압이 함께 변하는 방식에 따라 달라집니다. 두 전압이 동시에 반대 방향으로 20 ps 동안 일정한 속도로 변하면 $1.6\,\mathrm{fC}$가 $80\,\mu\mathrm A$의 일정한 전류로 공급됩니다. 반면 gate 전압이 다 올라간 직후에 drain 전압이 내려가기 시작하면 앞 구간의 전류는 $60\,\mu\mathrm A$, 뒤 구간은 $20\,\mu\mathrm A$입니다. 두 경우의 총전하량은 같습니다. 두 번째 경우의 뒷구간은 gate 전류가 흐르는데도 gate 전압의 기울기가 0이라 위 식을 쓸 수 없습니다.

```python
def charge(drain_step, gate_step=0.8):
    return 1.0*gate_step + 0.5*(gate_step-drain_step)  # fC

for dv in (0.8, 0., -0.8):
    print(dv, round(charge(dv), 3))
first, second = charge(0.), charge(-0.8, 0.)
assert abs(first+second-charge(-0.8)) < 1e-12
print([round(q/20*1000) for q in (first, second)])  # µA
```

</details>

## 금속판 대신 실제 transistor에서는 어떻게 계산할까?

두 금속판으로 만든 capacitor에서는 한쪽 전극에 쌓인 만큼 다른 쪽 전극에서 전하가 빠져나갑니다. MOSFET에는 gate, drain, source, body가 있습니다. Gate 전압을 바꾸면 source와 drain **양쪽에서** channel로 전하가 들어올 수 있고, drain 전압을 바꾸면 channel 안의 전하 분포도 달라집니다. 그래서 channel에 있는 전하량을 모두 더한 값만으로는 각 단자에 흐르는 전류를 계산할 수 없습니다.

한 가지 방법이 **linear charge partition**입니다. Channel을 길이 방향으로 잘게 나눈 뒤 각 구간의 전하를 source와 drain에 나눠 배정합니다. Source 끝에서는 전부 source에, drain 끝에서는 전부 drain에 배정하고, 그 사이에서는 거리에 따라 두 비율이 선형으로 달라지게 합니다.

{% include dtco/diagram.html panel="2" %}

Channel의 전하를 단자별로 나눈다는 게 무슨 뜻일까요? Source에서 drain까지 거리의 3/4 지점에 있는 얇은 구간을 봅시다. 이 구간의 전하가 $-0.08\,\mathrm{fC}$만큼 변하면 그림과 같은 linear partition에서는 drain 쪽에 $-0.06\,\mathrm{fC}$, source 쪽에 $-0.02\,\mathrm{fC}$를 더합니다. 모든 구간에서 구한 값을 더하면 됩니다. 전자 하나하나의 이동 경로를 추적한 게 아닙니다.

<details markdown="1">
<summary>Channel 전체 전하를 반씩 나누면 안 될까?</summary>

$q(x)$를 channel의 폭까지 고려한 단위 길이당 mobile charge라고 합시다. 전하의 부호도 포함합니다. Linear partition에서 drain과 source에 배정하는 양은 다음과 같습니다.

$$
\begin{aligned}
Q_d^{ch}&=\int_0^L\frac{x}{L}q(x)\,dx,\\
Q_s^{ch}&=\int_0^L\left(1-\frac{x}{L}\right)q(x)\,dx .
\end{aligned}
$$

{% include dtco/diagram.html panel="5" %}

전하가 고르게 분포하면 첫 번째 적분은 전체의 절반입니다. 이번에는 $q(x)=q_0(1-x/L)$인 삼각형 분포를 넣어 보세요. 전체 전하는 $q_0L/2$이고 drain 쪽은 $q_0L(1/2-1/3)=q_0L/6$로 전체의 1/3에 불과합니다. 전하가 많이 모인 곳이 source 근처라서 대부분을 source 쪽에 배정하기 때문입니다. 두 분포는 가중치의 영향을 비교하기 위한 예입니다. 특정 bias에서 실제 전하 분포가 이렇다는 뜻은 아닙니다. [Ward와 Dutton][ward]

</details>

**Compact model**은 회로 시뮬레이터에서 소자의 동작을 계산할 때 쓰는 방정식들의 모음입니다. Quasi-static 근사에서는 전하 분포가 그 순간의 단자 전압에 따라 지체 없이 정해진다고 봅니다. 따라서 네 단자의 전하 $Q_g,Q_d,Q_s,Q_b$를 단자 전압의 함수로 쓸 수 있습니다. 미분값 $dQ_i/dt$는 단자 $i$로 들어가는 전류 중 전하가 변해서 생기는 성분입니다. 여기에 conduction current도 더해야 합니다. [Ward와 Dutton의 논문][ward]에서 전하 보존을 만족하도록 모델을 구성하는 방법을 볼 수 있습니다.

<details markdown="1">
<summary>Capacitance matrix의 각 원소는 무슨 뜻일까?</summary>

특정 bias에서 전압을 아주 조금 바꿔 봅니다. 미분값의 부호를 그대로 둔 행렬을 다음과 같이 정의합니다.

$$
\begin{aligned}
J_{ij}&=\frac{\partial Q_i}{\partial V_j},\\
i_i^{(Q)}&=\sum_j J_{ij}\frac{dV_j}{dt}.
\end{aligned}
$$

한 전압으로 미분할 때 나머지 단자의 전압은 고정합니다. 앞의 금속판 예에서는 $J_{gd}=-C_{gd}$입니다. 반면 표에 capacitance를 기재할 때는 대각선 밖의 미분값에 음수를 곱해 표시하는 경우가 많습니다. 여러 항을 더하기 전에 부호를 어떻게 정의했는지 확인해야 합니다.

* 모델에 포함한 단자 전하의 합이 일정하면 $J$의 각 열을 더한 값은 0입니다. 한 단자의 전압만 바꿨을 때 모든 단자에서 일어난 전하 변화를 합한 결과입니다.
* 모든 단자의 전압을 똑같이 올려도 각 단자의 전하가 변하지 않으면 각 행을 더한 값도 0입니다. 전압의 차이만 중요하기 때문입니다.

두 조건을 모두 만족해도 $J_{gd}=J_{dg}$일 필요는 없습니다. 전류가 흐르는 transistor를 양쪽에서 똑같이 보이는 capacitor만으로 표현할 수는 없습니다. Channel의 한 구간에 있는 전하 중 $x/L$만큼의 비율을 drain에, 나머지를 source에 배정하는 방법이 있습니다. $x$는 source부터 잰 거리입니다. 어느 위치에서나 두 비율의 합은 1입니다. 각 단자의 전하를 계산하기 위한 가중치이지, 개별 전자가 어느 단자에 도달할 확률은 아닙니다.

전압이 크게 바뀌면 미분값 자체도 달라질 수 있습니다. 다른 전압을 고정한 상태에서 gate 전압이 0.8 V만큼 오르는 동안 $J_{gg}$가 1에서 2 fF까지 선형으로 증가한다고 합시다. 전하량을 구하려면 마지막 값에 전체 전압 변화를 곱하는 대신 구간 전체에서 적분해야 합니다. 필요한 전하량은 $1.5\times0.8=1.2$ fC입니다.

</details>

## 어느 단자에서 본 capacitance일까?

{% include dtco/diagram.html panel="3" %}

Source를 ground에 연결하고, 이번 계산에서는 소자의 전하 변화를 값이 일정한 capacitor 세 개로 나타낼 수 있다고 가정합시다. Drain 전압을 고정하고 입력에서 보면 $C_{gg}=1.5\,\mathrm{fF}$입니다. 반대로 gate 전압을 고정하고 drain에서 보면 $C_{gd}+C_{ds}=0.7\,\mathrm{fF}$입니다. 그런데 두 전압이 같은 속도로 반대 방향으로 변할 때는 앞단에서 $1+2(0.5)=2\,\mathrm{fF}$를 충전하는 것과 같습니다. 세 값 모두 같은 회로에서 나온 결과입니다. 무엇을 고정하고 어디에서 봤느냐가 다릅니다.

$C_{ds}$를 더해도 drain 전압을 고정한 상태에서 gate 쪽을 측정하면 차이가 없습니다. 하지만 실제 switching 중에는 drain 전압이 바뀌는 속도가 달라집니다. 그래서 $C_{gd}$를 통해 gate 전류에도 **간접적으로** 영향을 줍니다. $C_{gg}$만 측정해서는 switching 중의 load를 알 수 없는 이유입니다.

<details markdown="1">
<summary>세 단자에서 전하량이 변한 만큼을 더하면 정말 0이 될까?</summary>

Source를 ground에 연결하기 전에 독립된 세 번째 단자로 둡니다. 두 단자 사이에 capacitor가 하나 있으면 양쪽 대각 성분에는 그 값을 더하고, 서로 상대 단자의 전압으로 미분한 두 성분에서는 그 값을 뺍니다. 예를 들어 gate와 drain 사이의 capacitor는 gate 전하를 gate 전압으로 미분한 값에 $+0.5$, drain 전압으로 미분한 값에 $-0.5$만큼 기여합니다. Gate, drain, source 순으로 쓰면 다음과 같습니다. 단위는 fF입니다.

$$
J=\begin{pmatrix}
1.5&-0.5&-1\\
-0.5&0.7&-0.2\\
-1&-0.2&1.2
\end{pmatrix}.
$$

어느 행이든, 어느 열이든 더하면 0입니다. Gate와 drain 전압이 반대 방향으로 변할 때 각 단자의 전압 변화량을 volt 단위로 넣어 봅시다. 결과의 단위는 fC입니다.

$$
\Delta \mathbf Q=J
\begin{pmatrix}0.8\\-0.8\\0\end{pmatrix}
=\begin{pmatrix}1.60\\-0.96\\-0.64\end{pmatrix}.
$$

Source 전압은 그대로인데 전하량은 달라졌습니다. Source를 ground에 연결하는 배선을 빼고 계산하면 $0.64\,\mathrm{fC}$만큼 전하가 안 맞습니다. 여기서는 capacitance가 일정하므로 전압이 크게 바뀌어도 이렇게 한 번에 곱해 계산할 수 있습니다. Bias에 따라 capacitance가 달라지는 transistor라면 일반적으로 양 끝의 전하량을 구해 빼거나, 미분값이 달라지는 걸 고려해 적분해야 합니다.

</details>

## 어디까지가 이미 모델에 포함된 값일까?

Channel에서 비롯된 성분은 흔히 **intrinsic**이라고 합니다. Gate가 source나 drain과 겹치는 영역과 가장자리의 fringing field도 전하량에 영향을 줍니다. 이런 성분은 **extrinsic**으로 분류합니다. [BSIM-CMG 매뉴얼의 intrinsic 모델][intrinsic]과 [추가 parasitic 성분을 다룬 부분][extrinsic]을 비교해 보세요. Layout에서 배선의 capacitance를 별도로 추출하기도 합니다. 소자 모델에 어디까지 포함됐고 추출한 회로망은 어디서부터 시작하는지 확인해야 합니다.

<details markdown="1">
<summary>모델에 gate와 drain 사이의 overlap capacitance가 이미 0.5 fF 들어 있다. 다른 자료에도 같은 값이 있다면 한 번 더 넣어야 할까?</summary>

같은 전기장에 의한 기여분이라면 한 번만 넣습니다. 앞에서 두 전압이 반대로 바뀌던 예에서는 이 항을 중복으로 넣으면 필요한 전하량이 $0.8\,\mathrm{fC}$만큼 부풀려집니다. 반면 금속 배선에서 별도로 생기는 성분이라면 실제로 연결된 두 지점 사이에 추가해야 합니다. 둘 다 parasitic이라고 부르니 이름만으로는 구별할 수 없습니다.

</details>

이제 inverter 두 개를 차례로 연결해 봅시다. 뒷단의 transistor 폭을 키우면 더 큰 전류로 load를 구동할 수 있습니다. 그런데 보통은 뒷단의 입력을 충전하는 데 필요한 전하량도 늘어납니다. 그 전하는 앞단에서 공급합니다. 뒷단은 빨라져도 앞단은 오히려 느려질 수 있는 거죠. **두 단계를 모두 거치는 시간**이 가장 짧으려면 뒷단의 크기를 어떻게 정해야 할까요?

[ward]: https://docenti.ing.unipi.it/~a008309/mat_stud/PSM/2023/Optional_Material/Articles/Dutton_Ward_JSSC_1978_charge_oriented_cap_model.pdf
[intrinsic]: https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=41
[extrinsic]: https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=44
