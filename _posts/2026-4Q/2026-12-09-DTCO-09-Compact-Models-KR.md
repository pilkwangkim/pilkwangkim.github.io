---
title: "DTCO 09 · SPICE에 drain 전류만 알려 주면 안 되는 이유"
description: "Drain 전류가 같은 두 transistor의 switching 속도가 다를 수 있습니다. BSIM-CMG 같은 compact model은 전류뿐 아니라 각 단자의 전하량과 그 변화도 계산합니다."
date: 2026-12-09 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, bsim-cmg, compact-modeling, spice]
topic: dtco
math: true
lang: ko
translation_key: dtco-09
series: dtco-from-scratch
series_order: 9
dtco_id: "09"
dtco_part: III
image:
  path: /assets/img/posts/dtco/09-cover.png
  alt: "Fin의 세 면을 감싸는 gate의 단면과 gate를 충전하는 전류 및 drain 전류의 방향."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/09-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1020
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Transistor의 전류식을 완벽한 DC drain 전류표로 대신할 수 있다고 합시다. 회로가 동작하는 동안 나타날 모든 gate와 drain의 bias 조합에 대해 전류를 구해 두었습니다. Newton 방법을 쓸 수 있도록 측정점 사이도 매끄럽게 보간했습니다. 이 표만 있으면 여러 inverter를 차례로 연결한 회로의 delay를 예측할 수 있을까요?

두 inverter 사이의 배선을 생각해 봅시다. 표를 보면 첫 번째 inverter가 공급할 수 있는 전류는 알 수 있습니다. 하지만 두 번째 inverter의 **입력**을 바꾸는 데 전하가 얼마나 필요한지는 알 수 없습니다. Gate에 DC 전류가 흐르지 않아도 앞단이 느려질 수 있는 이유입니다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## 회로에 필요한 건 각 단자의 전압과 전류 사이의 관계입니다

Gate를 충전하는 데 필요한 전하량을 알아내는 한 가지 방법은 소자 내부의 전하 분포를 직접 구하는 겁니다. **Technology computer-aided design**(TCAD)에 쓰이는 소자 simulator는 반도체 내부를 작은 영역으로 나눠 계산합니다. 예를 들어 drift–diffusion 계산에서는 contact 조건과 물질 특성을 반영해 mesh 전체에서 electrostatic potential과 carrier transport를 구합니다. 소자 내부의 어느 부분에서 전압이 얼마나 떨어지는지도 확인할 수 있습니다.

소자 안의 여러 지점에서 전위나 전자 밀도 같은 미지수를 구하려면 계산할 위치와 이웃한 지점 사이의 연결 관계를 정해야 합니다. 이렇게 만든 격자가 **mesh**입니다. Poisson 방정식은 전하 분포와 전위의 관계를 나타냅니다. 이 전위에서 전자와 hole이 어떻게 이동하고 각 위치의 밀도가 어떻게 달라지는지는 transport 식과 continuity 방정식으로 계산합니다. Contact에 거는 전압을 바꾸면 전위와 전하 분포가 모두 바뀔 수 있습니다. [DEVSIM 예제](https://devsim.net/examples_short.html)에서 electrostatics만 풀면 되는 capacitor와 carrier transport까지 계산하는 diode를 비교해 볼 수 있습니다.

## 두 겹의 절연막을 단자에서 측정하면?

회로의 전류를 구할 때도 소자 내부의 전위 분포를 이렇게 자세히 알아야 할까요? 평행한 두 전극 사이에 서로 다른 절연막을 한 겹씩 쌓았습니다. 가장자리에서 전기장이 휘는 효과와 절연막에 갇힌 전하는 무시합니다. 두 막의 두께 $d$와 면적 $S$는 같고, 첫 번째 막의 permittivity는 두 번째 막의 두 배입니다. 한 겹씩 따로 떼어 두께 $d$인 capacitor를 만들면 각각의 capacitance는 $C_i=\epsilon_i S/d$입니다. 그 값이 각각 $6$ fF, $3$ fF가 되도록 치수를 정했다고 합시다.

{% include dtco/diagram.html panel="2" %}

두 막의 경계에 free charge가 없으므로 경계에 수직인 electric displacement는 양쪽에서 같습니다. 양극의 전하량이 $Q$라면 각 막 안의 전기장 크기는 $Q/(\epsilon_i S)$입니다. 여기에 두께를 곱하면 각 막에 걸리는 전압을 구할 수 있습니다. 두 전압을 더하면 다음과 같습니다.

$$
\begin{aligned}
V&=\frac{Q}{C_1}+\frac{Q}{C_2},\\
C_{\rm eq}&=\frac{Q}{V}
=\frac{C_1 C_2}{C_1+C_2}.
\end{aligned}
$$

두 단자 사이에 $0.6$ V를 걸어 봅시다. 전체 capacitance는 $2$ fF이고 전하량은 $1.2$ fC입니다. 그런데 내부를 보면 각 막에 걸리는 전압은 $0.2$ V와 $0.4$ V입니다. 두 번째 막의 전기장 크기는 첫 번째 막의 두 배입니다. 이 둘을 전체 capacitance가 같은 균일한 절연막 하나로 바꾸면 전기장의 차이는 사라집니다. 그래도 충전 전류는 똑같습니다. 어느 구조에서든 단자 전압을 영에서 같은 최종값까지 $20$ ps 동안 일정한 속도로 올리려면 $60$ µA가 필요합니다.

어느 절연막에 전기장이 더 강하게 걸리는지 알려면 내부의 전위 분포를 구해야 합니다. 반면 이 이상적인 capacitor를 충전하려면 driver가 전류를 얼마나 공급해야 하는지 궁금하다면 단자 전압과 전하량의 관계만 알아도 됩니다. Transistor는 단자가 더 많고 전류가 통하는 경로도 있지만 어떤 정보가 필요한지 판단하는 기준은 같습니다.

앞의 두 inverter를 계산할 때도 SPICE에는 각 단자의 전압과 전류 사이의 관계가 필요합니다. 단자 전압을 일단 가정했을 때 각 단자로 들어오는 전류가 얼마인지, 전압을 조금 바꾸면 전류가 얼마나 달라지는지를 알아야 합니다. Transient 계산의 한 단계 안에서도 이 과정을 여러 번 반복합니다. **Compact model**을 쓰면 매번 소자 내부의 공간 분포를 다시 구하지 않고도 이 관계를 계산할 수 있습니다.

**Quasi-static** 근사에서는 bias가 바뀔 때마다 전하량이 즉시 해당 bias에서의 정상 상태 값에 도달한다고 봅니다. 온도를 고정하고 model parameter를 $\boldsymbol{\theta}$, 단자 전압을 모은 벡터를 $\mathbf V$라고 하면 각 단자의 전류는 다음과 같습니다.

$$
I_i=I_{i,\rm cond}(\mathbf V;\boldsymbol{\theta})
+\frac{dQ_i(\mathbf V;\boldsymbol{\theta})}{dt}.
$$

첫째 항은 소자를 통해 한 단자에서 다른 단자로 흐르는 전류입니다. Channel 전류나 model에 포함된 leakage는 bias가 일정해도 흐를 수 있습니다. 둘째 항은 단자 $i$에 배분된 전하량 $Q_i$가 변할 때 그 단자로 드나드는 전류입니다. 절연된 gate에는 DC 전류가 거의 흐르지 않아도 gate 전하량이 바뀌는 동안에는 전류가 흐릅니다.

Backward Euler를 쓰면 둘째 항은 $(Q_i^{n+1}-Q_i^n)/h$입니다. 앞의 RC 회로에서 capacitor를 대신하던 conductance에 해당하는 값도 구할 수 있습니다. Newton 방법에 쓰이는 행렬에는 현재 가정한 bias에서 계산한 $(\partial Q_i/\partial V_j)/h$가 더해집니다. Model에서 전하량이 불연속적으로 바뀌면 time step을 작게 할수록 더 큰 전류가 순간적으로 나타납니다.

Bias가 너무 빨리 바뀌어 channel 전하량이 그 변화를 따라가지 못하면 지금의 전압만으로 전하량을 정할 수 없습니다. **Non-quasi-static** model은 시간에 따라 따로 변하는 내부 변수를 도입해 이런 효과를 반영할 수 있습니다.

<details markdown="1">
<summary>Gate 전압이 일정해도 drain 전압이 변하면 gate에 전류가 흐를까?</summary>

Gate와 drain 사이에 coupling capacitor $C_{gd}$ 하나만 있다고 합시다. Gate 쪽 전하량은 $Q_g=C_{gd}(V_g-V_d)$입니다. $C_{gd}=1$ fF일 때 gate 전압을 고정하고 drain 전압을 $0.6$ V 내리면 gate 쪽 전하량은 $0.6$ fC 늘어납니다. 이 변화가 $20$ ps 동안 일어났다면 gate 전압을 일정하게 유지하는 전원이 이 경로에 평균 $30$ µA를 공급한 셈입니다. 전자가 oxide를 통과할 필요는 없습니다.

단자가 여러 개일 때도 quasi-static 근사에서 전하량을 시간에 대해 미분하면 chain rule에 따라 다음 식이 나옵니다.

$$
\frac{dQ_i}{dt}=\sum_j
\frac{\partial Q_i}{\partial V_j}\frac{dV_j}{dt}.
$$

앞의 capacitor에서 gate 쪽 전하량을 각 단자 전압에 대해 편미분하면 $+C_{gd}$와 $-C_{gd}$입니다. 두 전압을 똑같이 올리면 전하량은 그대로입니다. Drain 쪽은 두 부호가 모두 반대여서 두 단자의 충전 전류를 더하면 영입니다. 앞에서는 전압의 기준을 바꿔도 결과가 같은지, 뒤에서는 전하가 보존되는지를 확인한 겁니다.

</details>

## BSIM-CMG는 전하량을 어떻게 계산할까?

FinFET에서는 얇게 세운 반도체 구조인 fin에 channel이 생깁니다. 맨 위 단면도에서 보듯이 gate 전극 하나로 fin의 양옆과 윗면을 모두 제어할 수 있습니다. **Common multi-gate**는 이 여러 면을 전기적으로 함께 제어한다는 뜻입니다. 회로에 독립적인 입력 단자가 세 개 생기는 건 아닙니다.

[Berkeley의 BSIM-CMG](https://www.bsim.berkeley.edu/models/bsimcmg/)는 surface potential을 이용해 소자의 특성을 계산합니다. **Surface potential**은 gate dielectric과 반도체의 경계에서 반도체 쪽의 전위를 일정한 기준에 대해 나타낸 값입니다. Gate에 걸어 준 전압이 전부 반도체 안에 걸리지는 않습니다. Dielectric 양단에 걸리는 전압은 전하량에 따라 달라지고, 그 전하량은 다시 반도체 내부 전위에 따라 달라집니다.

이 model은 channel의 source 쪽 끝과 drain 쪽 끝에서 전위와 전하량의 관계를 해석식으로 구합니다. Body가 얇으면 inversion charge가 표면 부근에만 모이지 않고 반도체 안쪽까지 분포할 수 있습니다. BSIM-CMG는 이런 **volume inversion**도 고려합니다. 회로 계산에 쓰려면 한 가지 on-state bias뿐 아니라 weak inversion부터 strong inversion에 이르는 구간에서 전하량과 전류를 모두 설명할 수 있어야 합니다.

## 간단한 식으로 전류와 전하량을 비교해 봅시다

Drain 전류표를 아무리 촘촘하게 만들어도 전하량을 알 수 없는 이유는 무엇일까요? Fin 대신 평면 구조를 쓰는 long-channel NMOS가 strong inversion 상태에 있다고 합시다. Mobility $\mu$는 일정하고, 단위 면적당 oxide capacitance는 $C_{\rm ox}$, channel 폭은 $W$, 길이는 $L$입니다. Source를 ground에 연결하고 overdrive를 $U=V_{GS}-V_T>0$로 정의합니다. $V_{DS}$가 아주 작으면 단위 면적당 inversion charge의 크기는 channel 전반에 걸쳐 거의 $C_{\rm ox}U$로 일정합니다. Channel을 따라 걸리는 전기장의 크기는 약 $V_{DS}/L$입니다. 단위 면적당 전하량에 drift 속력과 폭을 곱해 전류를 구하면 다음 관계가 나옵니다.

$$
\begin{aligned}
G_{\rm ch}=\left.\frac{\partial I_D}{\partial V_{DS}}\right|_{0}
&\approx \mu C_{\rm ox}\frac{W}{L}U=\beta U,\\
\lvert Q_{\rm ch}\rvert &\approx C_{\rm ox}WL\,U.
\end{aligned}
$$

$G_{\rm ch}$은 drain bias가 작을 때 전류가 얼마나 잘 흐르는지를 나타내는 conductance입니다. 둘째 줄은 channel 안에서 움직일 수 있는 전하의 총량입니다. 전하가 이동하는 속도를 정하는 mobility는 첫째 줄에만 들어가지만, 이동할 수 있는 전하량을 정하는 oxide capacitance는 두 식에 모두 들어갑니다. 위 식은 두 물리량을 비교하기 위한 charge-sheet 근사식으로, BSIM-CMG의 식 자체는 아닙니다.

$\beta=2$ mA/V²이고 $C_{\rm ox}WL=4$ fF라고 합시다. $U=0.5$ V일 때 channel conductance는 $1$ mS이고 mobile charge의 크기는 $2$ fC입니다. Threshold는 그대로 두고 $C_{\rm ox}$를 $25\%$ 늘리는 대신 mobility를 원래 값의 $80\%$로 낮춰 봅시다. 이 model에서는 어떤 overdrive를 택해도 낮은 drain bias에서의 conductance가 전과 같습니다. 그런데 같은 조건에서 channel의 전하량은 $2.5$ fC로 늘었습니다.

{% include dtco/experiment.html %}

그럼 충전 시간은 얼마나 달라질까요? Drain bias를 아주 작게 유지하면서 $U$를 $0.25$ V에서 $0.50$ V까지 올려 봅시다. 양 끝 모두 strong inversion이고, mobile charge가 변한 만큼 gate 쪽에 반대 부호의 전하가 쌓이며 나머지 전하량 변화는 무시할 수 있다고 가정합니다. 두 경우에 gate에 더 공급해야 하는 전하는 각각 $4\times0.25=1$ fC와 $5\times0.25=1.25$ fC입니다. Driver가 일정하게 $50$ µA를 공급하면 충전에 각각 $20$ ps와 $25$ ps가 걸립니다. 입력 전압이 이 구간을 지나는 데 걸리는 시간이지 inverter 전체의 delay는 아닙니다.

두 입력에 모두 배선의 capacitance가 $16$ fF씩 추가된다면 같은 만큼 전압을 올리는 데 각각 $4$ fC가 더 필요합니다. 충전 시간은 $100$ ps와 $105$ ps가 됩니다. 소자 자체의 capacitance가 $25\%$ 늘어도 전체 충전 시간은 이제 $5\%$만 늘어납니다. 배선 때문에 시간 차이가 비율로는 작아졌어도 conductance만으로 두 소자를 구별할 수 없다는 점은 그대로입니다. 실제로 dielectric을 바꾸면 threshold나 mobility, leakage도 달라질 수 있습니다.

<details markdown="1">
<summary>Drain bias가 작지 않을 때의 전류식도 구해 보면</summary>

Gradual-channel model에서 위치에 따른 channel 전압을 $V(x)$라고 합시다. Pinch-off가 일어나기 전에는 단위 면적당 전하량의 크기를 $C_{\rm ox}[U-V(x)]$로 근사합니다. Drift가 지배적이고 channel을 따라 전류가 일정하다면 다음 관계가 성립합니다.

$$
I_D\,dx=\mu W C_{\rm ox}[U-V(x)]\,dV.
$$

Source에서 drain까지 적분하면 $I_D=\beta(UV_{DS}-V_{DS}^2/2)$입니다. 이 식은 $0\le V_{DS}\le U$에서 적용할 수 있습니다. Drain 전압이 영일 때의 기울기가 앞에서 구한 conductance입니다. 이 이상적인 전류 곡선 전체를 알아도 두 물리량의 곱만 알 수 있다는 사실은 달라지지 않습니다. Short channel에서 나타나는 velocity saturation과 drain-induced barrier lowering을 설명하려면 다른 항도 필요합니다.

</details>

## Channel 전하량을 source와 drain에 어떻게 배분할까?

두 inverter 사이의 배선에는 두 번째 inverter의 gate뿐 아니라 첫 번째 inverter의 **drain**도 연결됩니다. 이때 drain 쪽에는 얼마만큼의 전하를 배분해야 할까요?

Channel의 전체 전하량을 알아도 전하량 변화가 source와 drain 전류에 각각 얼마나 기여하는지는 알 수 없습니다. $q(x)$를 부호까지 포함한 **단위 길이당** mobile charge로 놓고 source 쪽을 $x=0$으로 정합니다. [Ward–Dutton partition](https://docenti.ing.unipi.it/~a008309/mat_stud/PSM/Archive/2020/Optional_Material/articles/Dutton_Ward_JSSC_1978_charge_oriented_cap_model.pdf)에서는 위치에 따라 두 단자에 다음과 같은 가중치를 줍니다.

$$
\begin{aligned}
Q_D&=\int_0^L \frac{x}{L}q(x)\,dx,\\
Q_S&=\int_0^L\left(1-\frac{x}{L}\right)q(x)\,dx.
\end{aligned}
$$

{% include dtco/diagram.html panel="3" %}

어느 위치에서나 두 가중치를 더하면 하나가 됩니다. 따라서 $Q_S+Q_D$는 전체 channel 전하량과 같습니다. 전하를 보존하는 intrinsic model에서는 이 전하와 합해서 영이 되도록 gate와 body에도 전하가 분포합니다. 위의 가중치는 단자별 전하량을 계산하기 위한 값입니다. 전자 하나가 어느 contact로 빠져나갈 확률을 뜻하지는 않습니다.

예를 들어 source에서 drain까지 거리의 사분의 일 지점에 있는 짧은 구간에 $-0.04$ fC가 있다고 합시다. 이 중 $-0.03$ fC를 source에, $-0.01$ fC를 drain에 배분합니다. 아래 코드는 channel을 잘게 나누고 각 구간의 중간 지점에서 전하 밀도를 구해 이 계산을 반복합니다. 앞의 strong inversion 예에서는 단위 면적당 전하량을 썼습니다. 여기에 폭을 곱하면 단위 길이당 전하량이 되고, 다시 각 구간의 길이를 곱하면 두 단자에 나눠 배분할 전하량이 됩니다.

```python
def partition(taper, n=1000):
    # Position in units of L; signed charge per unit fractional length in fC.
    qs = qd = 0.0
    for i in range(n):
        u = (i + 0.5)/n
        dq = -2*(1 - taper*u)/n
        qs += (1 - u)*dq
        qd += u*dq
    return qs, qd

for taper in (0, 1):
    qs, qd = partition(taper)
    assert abs(qs + qd + 2 - taper) < 1e-10
    print("Source, drain (fC):", qs, qd)
```

**코드를 검증해 봅시다.** 전하가 균일할 때와 drain 쪽으로 갈수록 줄어들 때는 전체 전하량부터 다릅니다. 각 경우에 **전체 전하 중 drain에 배정한 비율**은 얼마인가요? 두 단자의 전하를 더한 값이 분포를 적분한 결과와 같은지도 확인해 보세요. 합만 비교하면 무조건 절반씩 나누는 코드도 검사를 통과합니다.

<details markdown="1">
<summary>직접 적분한 값과 코드의 결과를 비교해 보세요</summary>

균일한 분포에서는 두 단자에 절반씩 배정합니다. 삼각형 분포에서는 source에 삼분의 이, drain에 나머지 삼분의 일을 배정합니다. 위치를 $u=x/L$로 정규화하면 source 쪽의 피적분 함수는 $(1-u)^2$, drain 쪽은 $u(1-u)$입니다. 적분값은 각각 $1/3$과 $1/6$입니다. 여기에 $-2$ fC를 곱하면 $-2/3$, $-1/3$ fC가 됩니다. 두 값을 더하면 부호까지 고려한 삼각형의 면적과 같습니다. 반복문 안의 검증식은 이 합을 확인합니다. 여기서는 코드를 검증하려고 삼각형 분포를 썼습니다. Saturation 영역에서 항상 이런 분포가 되는 건 아닙니다.

</details>

## Model card를 수정하기 전에 확인할 것

SPICE에서 두 inverter를 연결해 계산하려면 전류와 전하량을 구하는 식, 그 식에 대입할 수치, 그리고 어느 단자끼리 연결되는지에 관한 정보가 필요합니다.

실제 방정식은 **model implementation**에 들어 있습니다. Analog 소자의 동작을 기술하는 언어인 Verilog-A로 구현하는 경우가 많습니다. **Model card**에는 어떤 옵션을 쓸지, 식에 어떤 수치를 넣을지 지정합니다. **Instance**는 개별 소자를 회로의 node에 연결하고 gate 길이나 fin 개수 등을 정합니다. Simulator에서 실행하려면 card뿐 아니라 호환되는 model 구현도 있어야 합니다.

<details markdown="1">
<summary>공개된 sample card 읽어 보기</summary>

[BSIM-MG 105 NMOS 예제(ngspice 39.3에 포함)](https://sources.debian.org/src/ngspice/39.3%2Bds-1/examples/adms/bsimcmg/modelcard.nmos/)를 열어 보세요. 파일 첫머리에 model 구현을 시험하는 용도로만 쓰라고 명시되어 있습니다. 용도별로 나눠 읽어 보면 다음과 같습니다.

- HFIN과 EOT는 각각 fin 높이와 equivalent oxide thickness입니다. U0와 VSAT은 low-field mobility와 saturation velocity에 관련된 항목입니다.
- RDSW는 series resistance, CGSO와 CGDO는 overlap capacitance에 관련된 항목입니다. 소자 치수나 model 옵션을 확인하지 않은 채 각 값을 그대로 저항이나 capacitor 하나의 값으로 쓰면 안 됩니다.
- RTH0와 CTH0가 있지만 SHMOD는 영입니다. 파일에 열 관련 parameter가 있다고 해서 self-heating 계산을 켜 둔 건 아닙니다.

실행할 때는 [ngspice OSDI 예제](https://sourceforge.net/p/ngspice/ngspice/ci/master/tree/examples/osdi/bsimcmg/)를 참고해 구현 버전과 지원하는 옵션, 단자 순서를 확인하세요. 소자 바깥에 어떤 capacitance를 더할지 결정할 때도 [intrinsic charge model](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=43)과 [fringe capacitance 옵션](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=53)을 먼저 확인해야 합니다.

</details>

앞의 간단한 model에서 소자 치수와 threshold를 안다면 gate 전압에 따른 전하량 변화로 oxide capacitance를 구할 수 있습니다. 그 값을 알면 channel conductance에서 mobility도 구할 수 있습니다. 그런데 외부 단자에서 잰 저항에는 channel 밖의 저항까지 포함됩니다. 두 저항은 어떻게 구분할까요?
