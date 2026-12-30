---
title: "DTCO 06 · Ring oscillator로 gate delay를 재는 방법"
description: "Rising edge가 회로를 한 바퀴 돌면 falling edge가 되어 돌아옵니다. 두 바퀴 도는 시간을 재면 어떤 delay를 알 수 있고, 무엇은 알 수 없을까요?"
date: 2026-12-06 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, ring-oscillator, spice]
topic: dtco
math: true
lang: ko
translation_key: dtco-06
series: dtco-from-scratch
series_order: 6
dtco_id: "06"
dtco_part: II
image:
  path: /assets/img/posts/dtco/06-cover.png
  alt: "Inverter 다섯 개를 연결한 ring과 node A에 buffer를 거쳐 연결한 외부 counter."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/06-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1024
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Inverter 하나의 delay가 $10$ ps 정도라고 합시다. 입력에 pulse를 주고 입력과 출력에서 거의 동시에 나타나는 두 edge의 시간 차이를 직접 잴 수도 있습니다. 또 다른 방법은 홀수 개의 inverter를 고리 모양으로 연결해 **ring oscillator**를 만드는 겁니다. 발진 주기가 일정해지면 한 node에서 정해진 시간 동안 rising edge가 몇 번 나타나는지 셉니다. 이 횟수를 측정 시간으로 나누면 주파수를 알 수 있습니다.

그런데 counter를 ring에 직접 연결하면 load가 늘어나 측정하려던 delay 자체가 달라질 수 있습니다. 중간에 buffer를 넣어 counter를 구동하면 ring에는 buffer의 입력만큼만 load가 추가됩니다. 신호가 너무 빠르면 정해진 주기 수마다 pulse를 하나씩 내보내는 frequency divider를 거쳐 counter에 연결합니다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## 왜 두 바퀴가 한 주기일까?

각 inverter의 출력을 다음 inverter의 입력에 연결하고 마지막 출력을 첫 번째 입력에 연결합니다. 그림처럼 inverter가 홀수 개라면 모든 node를 high나 low로 고정할 수는 없습니다. 한 node를 high로 정하고 inverter를 지날 때마다 논리값을 뒤집어 보면 한 바퀴 돌아 같은 node에 왔을 때는 low여야 하기 때문입니다.

실제로는 각 inverter에 delay가 있습니다. 회로가 일정한 주기로 발진하는 상태에서 **한 번의 신호 변화가 어떻게 전달되는지** 따라가 봅시다. Node A에서 전압이 올라가면 다음 출력은 내려가고 그다음 출력은 올라갑니다. 한 바퀴 돌아 A에 도착하면 이번엔 전압이 내려갑니다. A의 전압이 다시 올라가려면 한 바퀴를 더 돌아야 합니다.

$t_{pHL}$는 **출력이 high에서 low로 바뀔 때의 delay**, $t_{pLH}$는 출력이 low에서 high로 바뀔 때의 delay입니다. 각각 입력이 전원 전압의 절반을 지나는 시점부터 출력이 같은 전압을 지나는 시점까지 잽니다. 한 주기 동안 각 inverter의 출력은 한 번씩 올라가고 한 번씩 내려갑니다. Ring을 구성하는 inverter의 수를 N이라고 합시다. 각 단계가 동일하다면 다음 관계가 성립합니다.

$$
\begin{aligned}
T&=N(t_{pHL}+t_{pLH})\\
&=2Nt_d,\\
f_{\rm RO}&=1/T,
\end{aligned}
$$

여기서 $t_d$는 발진 중인 ring에서 두 delay를 평균한 값입니다. 단계마다 다르다면 각 단계의 두 delay를 모두 더하면 됩니다. [Ring oscillator의 주파수로 구한 delay](https://sums.gatech.edu/articles/TestRing)는 평균값입니다. 어느 쪽 edge가 더 느린지는 주파수만으로 알 수 없습니다.

일단 측정 회로가 추가하는 load는 무시합니다. 예를 들어 $N=5$이고 출력이 내려갈 때는 $8$ ps, 올라갈 때는 $12$ ps가 걸린다고 합시다. A의 rising edge부터 한 바퀴 도는 동안 출력이 세 번 내려가고 두 번 올라가므로 $48$ ps가 걸립니다. 그다음 한 바퀴는 $52$ ps가 걸립니다. 따라서 주기는 $100$ ps, 주파수는 $10$ GHz입니다. 한 주기 동안 rising edge와 falling edge의 개수가 같아도 high인 시간과 low인 시간이 같은 건 아닙니다.

{% include dtco/diagram.html panel="2" %}

그림의 시간축에서 A와 B의 변화를 비교해 보세요. B의 전압이 처음 **내려가는** 시점은 $8$ ps입니다. 그런데 A에서 전압이 올라간 뒤 B에서 처음 전압이 **올라가는** 시점은 $60$ ps입니다. A에서 $48$ ps에 전압이 내려가야 B에서 전압이 올라가기 때문입니다. A의 rising edge로 B에 생긴 변화는 falling edge입니다. Rising edge끼리 시간을 재면 이 inverter의 delay를 구할 수 없습니다.

대신 rising edge끼리 비교하면 한 주기 안에서 두 신호가 얼마나 어긋나 있는지 알 수 있습니다. 한 주기를 원 한 바퀴, 즉 $360^\circ$로 보면 B의 rising edge는 A보다 $360^\circ\times60/100=216^\circ$ 늦게 나타납니다. 이렇게 특정 시점을 기준으로 두 신호의 **phase**를 비교할 수 있습니다. 두 신호의 pulse 폭이 다르면 어느 edge를 기준으로 삼느냐에 따라 결과도 달라질 수 있습니다. 한 주기 중 high인 시간의 비율을 **duty cycle**이라고 합니다. A에서는 $48\%$입니다.

## NMOS 전류가 늘어난 만큼 주파수도 올라갈까?

충·방전해야 하는 전하량과 PMOS의 특성은 그대로 두고 NMOS의 방전 전류만 $25\%$ 늘려 봅시다. 전류가 일정하다고 근사하면 출력이 내려갈 때의 delay만 $8/1.25=6.4$ ps로 줄어듭니다. 주기는 $92$ ps, 주파수는 약 $10.87$ GHz가 됩니다. 여기서 출력이 올라갈 때와 내려갈 때 **모두** 충·방전해야 하는 load가 $10\%$ 커지면 주기는 $101.2$ ps가 됩니다. NMOS의 전류는 늘었지만 주파수는 오히려 처음보다 낮아졌습니다.

NMOS의 구동 능력을 높인 다음 load만 조절해서 주기를 처음과 비슷하게 맞춰 보세요. A가 high인 시간까지 원래대로 돌아왔나요? 아래 파형은 각 출력이 바뀌는 시점을 나타냅니다. 실제 전압이 변하는 모양까지 그린 것은 아닙니다.

{% include dtco/experiment.html %}

실제로 NMOS의 폭을 바꾸면 다음 단계의 input slew도 달라집니다. 두 transistor가 동시에 켜지는 동안 PMOS가 공급하는 전류도 달라질 수 있습니다. 여기서는 전하량이 늘어나는 효과만 따로 볼 수 있도록 구동 능력과 load를 독립적으로 조절합니다.

예를 들어 구동 능력을 $1.25$배로 높였을 때 원래 주기를 정확히 맞추려면 load를 $100/92\approx1.087$배로 늘려야 합니다. 가장 가까운 값인 $1.09$배로 설정하면 주기는 $100.28$ ps가 됩니다. 그런데 high인 시간은 $(3\times6.4+2\times12)\times1.09=47.088$ ps입니다. 주기는 거의 원래대로 돌아왔는데 high인 시간은 여전히 짧습니다.

## 맨 처음에는 어떻게 발진할까?

Inverter의 출력이 꼭 high나 low여야 하는 건 아닙니다. 모든 단계가 완전히 대칭이라면 각 inverter에서 PMOS와 NMOS에 흐르는 전류가 같아져 모든 node의 전압이 전원 전압의 절반 근처에 머물 수도 있습니다. 그중 한 곳에서 전압이 살짝 올라가면 다음 inverter의 출력 전압은 내려갑니다. 이때 얼마나 크게 변하는지도 중요하지만, 변화가 얼마나 빨리 일어나는지도 중요합니다. 처음의 작은 진동은 점차 사라질까요, 아니면 갈수록 커질까요?

{% include dtco/diagram.html panel="3" %}

이번에는 똑같은 inverter **세 개**를 연결하고 평형 상태에서 조금 벗어났을 때를 계산했습니다. 그래프는 한 node의 전압 변화를 나타냅니다. 두 경우 모두 이 node의 초기 전압과 평형 전압의 차이는 같습니다. Inverter의 입출력 곡선이 더 가파르면 진동이 잦아들지 않고 오히려 커질 수 있습니다. 외부에서 clock을 공급하지 않아도 발진에 필요한 에너지는 전원에서 받을 수 있습니다.

<details markdown="1">
<summary>작은 진동의 진폭이 커지는 조건은?</summary>

$V_{\rm out}=V_{\rm in}$인 평형점에서 입출력 곡선의 기울기의 크기를 $A$라고 합시다. 입력이 올라가면 출력은 내려가므로 기울기는 음수입니다. 평형값을 기준으로 입력과 출력이 각각 $x$, $y$만큼 변했다고 하고, 회로의 동작을 하나의 time constant $\tau$로 근사합니다.

$$
\tau\,\frac{dy}{dt}+y=-Ax.
$$

입력을 바꾼 뒤 그대로 두면 출력의 변화량은 시간에 따라 지수함수 형태로 $-Ax$에 가까워집니다. 이제 ring 안에서 작은 전압 변화가 어떻게 전달되는지 알아보기 위해 변화량이 $e^{st}$에 비례한다고 놓습니다. 그러면 시간에 대해 미분하는 대신 $s$를 곱하면 됩니다. 실수부는 진폭이 커질지 작아질지를, 허수부는 각주파수를 정합니다.

이 지수함수 형태의 해에서 한 단계의 입력에 대한 출력의 복소 진폭 비는 $-A/(1+s\tau)$입니다. 세 단계를 모두 거치면 처음 node의 진폭과 같아야 하므로 이 비율을 세 번 곱하면 원래 진폭이 그대로 남아야 합니다.

$$
(1+s\tau)^3=-A^3.
$$

세제곱해서 $-1$이 되는 수는 $-1$과 $(1\pm i\sqrt{3})/2$입니다. 첫 번째 값을 대입하면 $s=-(1+A)/\tau$이므로 시간이 갈수록 변화량이 줄어듭니다. 나머지 두 복소수 해를 조합하면 위 그림처럼 실수로 된 파형을 얻을 수 있습니다. 시간은 한 단계의 time constant를 기준으로 $u=t/\tau$로 나타냈습니다.

$$
\frac{y(t)}{y(0)}
=e^{(A/2-1)u}\cos\!\left(\tfrac{\sqrt{3}Au}{2}\right).
$$

여기서는 가능한 초기 phase 중 하나를 골랐습니다. $A=2$를 넘으면 진동의 진폭이 커집니다. 이 [single-pole model](https://people.engr.tamu.edu/spalermo/ecen689/lecture28_ee689_vcos.pdf)은 평형점 부근에서만 쓸 수 있습니다. 진폭이 커지면 입출력 곡선의 기울기도 달라지므로 선형 근사만으로는 최종 파형을 예측할 수 없습니다.

</details>

진폭이 커질 수 있는 조건을 갖춰도 처음에 작은 변화가 있어야 발진이 시작됩니다. 실제 회로에서는 잡음만으로도 충분할 수 있습니다. 반면 잡음이 없는 simulation에서 모든 node가 정확히 평형 전압에 놓여 있다면, 불안정한 평형이라도 외부에서 변화를 주기 전까지 그대로 유지될 수 있습니다.

## Unloaded ring에도 load가 있습니다

Unloaded는 각 단계에 load를 *일부러 더 달지 않았다*는 뜻입니다. 다음 단계의 입력과 연결 배선, driver 자체의 output capacitance는 여전히 충·방전해야 합니다. 측정용 buffer를 달면 그 input capacitance도 추가됩니다. Ring이 짧을수록 이 load 하나가 역산한 평균 delay에 미치는 영향이 클 수 있습니다.

{% include dtco/diagram.html panel="4" %}

다음 gate가 지금 신호를 보내는 gate와 같은 종류이고 크기도 같다면 입력 하나만 연결한 경우를 **FO1**이라고 합니다. Fan-out이 하나라는 뜻입니다. 이때도 실제로 충전하고 방전하는 capacitance는 입력 하나의 값보다 큽니다. Effective drive current가 같은 두 ring도 배선이나 출력 단자 자체의 capacitance가 다르면 주파수가 달라질 수 있습니다.

각 node에 다음 단계와 동일한 입력을 세 개씩 추가하면 원래 연결된 입력까지 합쳐 네 개를 구동하는 실험이 됩니다. 이때 input slew는 ring의 동작에 따라 결정됩니다. 반면 별도의 [FO4 inverter benchmark](https://pages.hmc.edu/harris/research/FO4.pdf)에서는 측정할 inverter 앞뒤에 어떤 회로를 연결할지 직접 정할 수 있습니다. 두 실험 모두 inverter로만 속도를 잽니다. 직렬로 연결된 transistor가 있는 NAND와 긴 배선을 거치는 신호도 같은 비율로 빨라지리라는 보장은 없습니다.

```python
def ring_period_ps(fall, rise):
    assert len(fall) == len(rise) and len(fall) % 2 == 1
    return sum(fall) + sum(rise)

# A probe doubles the delay of one stage, not of all five.
for extra in (1, 2):
    period = ring_period_ps([8]*4 + [8*extra], [12]*4 + [12*extra])
    print(period, "ps;", 1000/period, "GHz;", period/10, "ps per edge")
assert ring_period_ps([8]*5, [12]*5) == 100
```

위 코드에서는 probe가 연결된 한 단계의 delay만 두 배로 늘렸습니다. 주기는 $8+12$ ps만큼 늘어나 $120$ ps가 됩니다. 열 번의 전환에 걸린 시간이니 한 번에 평균 $12$ ps가 걸린 셈입니다. 하지만 실제로는 다섯 단계 중 네 단계의 속도는 그대로입니다.

<details markdown="1">
<summary>Counter에 표시된 값으로 gate delay 계산하기</summary>

Ring이 $100$주기를 돌 때마다 한 번씩 pulse를 내보내는 frequency divider를 연결했다고 합시다. Pulse를 $100$번 셌고 측정 시간이 $1$ µs였다면 그동안 ring은 $10\,000$주기를 돌았으므로 주파수는 $10$ GHz입니다. 다섯 단계라면 단계당 평균 delay는 $1/(2Nf_{\rm RO})=10$ ps입니다. 이때 pulse 하나를 더 세거나 덜 세면 주파수 계산값이 $1\%$ 달라집니다. 측정 시간을 늘리면 pulse 하나가 결과에 미치는 영향은 줄어들지만 A에 추가된 capacitance의 영향은 그대로 남습니다.

</details>

## SPICE로 열 주기에 걸리는 시간 재기

세 단계 ring으로 돌아가 봅시다. 이번에는 각 출력에 같은 capacitor를 달고 대칭형 Level 1 transistor model로 delay를 구합니다. 처음에는 한 곳에서만 inverter의 입력과 출력이 같은 논리값이 되도록 설정합니다. 그 뒤부터는 외부 입력 없이 회로가 발진합니다.

<details markdown="1">
<summary>ngspice에서 세 단계 ring 실행하기</summary>

```spice
DTCO three-stage ring
.temp 27
Vdd vdd 0 0.8
.model NM nmos level=1 vto=0.25 kp=200u lambda=0.05
.model PM pmos level=1 vto=-0.25 kp=100u lambda=0.05
.subckt inv in out vdd
Mn out in 0 0 NM W=1u L=0.2u
Mp out in vdd vdd PM W=2u L=0.2u
Cload out 0 5f
.ends inv
X1 c a vdd inv
X2 a b vdd inv
X3 b c vdd inv
.ic v(a)=0.8 v(b)=0 v(c)=0.8
.tran 0.1p 6n 0 0.1p uic
.measure tran ten trig v(a) val=0.4 rise=5 targ v(a) val=0.4 rise=15
.end
```

Subcircuit 하나가 inverter 하나입니다. 각 instance에는 입력, 출력, 전원 순으로 node를 지정합니다. 처음에 C와 A가 모두 high이므로 C를 입력으로 받는 inverter가 A를 low로 끌어내리면서 첫 전환이 시작됩니다. 이 초기 전압을 유지한 채 출발하려고 DC operating point 계산을 건너뜁니다. Rising edge가 기준 전압을 지나는 5번째 시점부터 15번째 시점까지가 열 주기입니다.

</details>

ngspice 47에서 열 주기에 걸린 시간은 $1.49534$ ns(단계당 $5$ fF)와 $2.99067$ ns(단계당 $10$ fF)였습니다. 작은 load에서 최대 time step을 $0.1$ ps에서 $0.05$ ps로 줄여도 표시한 자릿수까지는 결과가 같았습니다.

반올림 오차를 감안하면 주기가 정확히 두 배입니다. 위의 Level 1 model에는 gate oxide, overlap, junction capacitance를 결정하는 parameter를 지정하지 않아 ngspice가 세 성분을 모두 0으로 둡니다. 따라서 각 출력에서 충·방전되는 건 따로 연결한 capacitor뿐입니다. 각 단계의 전압을 모은 벡터를 $\mathbf V$, 출력 $i$로 들어오는 순전류를 $I_i$라고 하면 $C\,dV_i/dt=I_i(\mathbf V)$가 성립합니다. 같은 전압에서 흐르는 전류는 그대로이므로 모든 단계의 $C$를 두 배로 늘리면 같은 전압 변화를 거치는 데 두 배의 시간이 걸립니다. 실제 ring에는 소자와 배선의 capacitance도 있어서 외부 load만 두 배로 늘려서는 이런 비율을 기대하기 어렵습니다.

첫 번째 측정값을 열로 나누면 한 주기가 나옵니다. 세 단계의 출력이 한 번씩 올라갔다 내려오므로 한 주기를 다시 여섯으로 나누면 전환 한 번에 평균 $149.534/6\approx24.92$ ps가 걸립니다. Pulse generator로 inverter 하나를 구동한 결과와 비교할 때는 load뿐 아니라 **입력 파형도** 확인해야 합니다. Ring에서는 바로 앞 inverter의 출력이 입력 파형이 되기 때문입니다.

**측정 문제.** 다섯 단계로 만든 ring 두 개의 주파수가 모두 $10$ GHz입니다. 한쪽의 falling delay가 다른 쪽의 두 배일 수도 있을까요? 무엇을 더 측정하면 확인할 수 있을까요?

<details markdown="1">
<summary>주기 외에 high인 시간도 측정해 보세요</summary>

가능합니다. 예를 들어 falling delay와 rising delay가 ps 단위로 각각 $(6,14)$, $(12,8)$이면 둘의 합은 같습니다. 각 단계가 동일하다면 A가 high인 시간에서 low인 시간을 뺀 값은 $t_{pHL}-t_{pLH}$입니다. 첫 바퀴에는 falling edge가 하나 더 많고 다음 바퀴에는 rising edge가 하나 더 많기 때문입니다. 주기에서 두 delay의 합을 구하고 이 차이까지 알면 각각의 delay를 계산할 수 있습니다. 단계마다 load가 다르거나 측정용 buffer가 두 edge에 서로 다른 delay를 더하면 이 방법은 정확하지 않습니다.

</details>

한 주기 동안 각 출력은 한 번씩 충전됩니다. 주기가 같은 두 ring도 충전해야 하는 load는 다를 수 있습니다. 출력 하나가 올라갔다 내려오는 동안 전원은 얼마나 많은 에너지를 공급할까요?
