---
title: "DTCO 02 · Transistor 두 개로 전압을 0과 1로 구분하는 법"
description: "CMOS inverter에서 두 전류가 같아지는 지점을 찾으면 출력 전압을 알 수 있습니다. Inverter를 하나 더 연결하면 입력 전압에 오차가 있어도 신호가 복원되는 이유가 보입니다."
date: 2026-12-02 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, inverter]
topic: dtco
math: true
lang: ko
translation_key: dtco-02
series: dtco-from-scratch
series_order: 2
dtco_id: "02"
dtco_part: I
image:
  path: /assets/img/posts/dtco/02-cover.png
  alt: "입력은 두 gate에, 출력은 두 drain과 capacitor에 연결한 CMOS inverter."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/02-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1000
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

앞에서는 출력 전압이 전원 전압의 절반에 도달할 때까지 시간을 쟀습니다. 그렇다고 해서 신호를 받는 쪽에서도 절반을 기준으로 high와 low를 구분할까요?

전원 전압이 $0.8\,\mathrm V$인 회로의 입력에 전압원을 연결하고 $0.65\,\mathrm V$를 걸어 봅시다. 이렇게 하면 앞단의 회로나 배선은 일단 따로 계산하지 않고도 이 정도 전압을 high로 인식하는지 확인할 수 있습니다.

{% include dtco/notebook.html %}

## 입력은 하나인데 transistor는 왜 두 개일까?

**Inverter**는 입력이 high이면 low를, low이면 high를 출력합니다. Complementary MOS(CMOS) 회로에서는 PMOS가 출력과 전원 사이에, NMOS가 출력과 ground 사이에 있습니다. 두 gate는 입력에, 두 drain은 출력에 함께 연결합니다. 여기서는 각 transistor의 body를 자기 source에 연결합니다. 출력에 연결된 다음 gate는 절연돼 있어서 DC 전류가 흐르지 않는다고 가정합니다.

{% include dtco/diagram.html %}

$V_{in}=0$이면 NMOS의 gate와 source 사이 전압은 0 V입니다. 반면 PMOS는 source 전압이 gate보다 $0.8\,\mathrm V$ 높습니다. 출력 전압이 전원 전압보다 낮은 동안에는 PMOS를 통해 전하가 들어옵니다. 두 전압이 같아지면 PMOS의 channel 양 끝에 전압 차이가 없어집니다. 즉 PMOS가 **켜져 있어도 전류는 0 A**일 수 있습니다. 입력에 전원 전압을 걸면 반대로 PMOS가 꺼지고 NMOS를 통해 출력이 방전됩니다. 출력 전압이 ground까지 내려가면 NMOS는 여전히 켜져 있지만 전류는 흐르지 않습니다.

{% include dtco/diagram.html panel="3" %}

먼저 왼쪽과 오른쪽 그림을 비교해 보세요. **어느 쪽에 channel이 생기는지**는 입력 전압이 결정합니다. 그 channel에 **전류가 얼마나 흐를지**는 출력 전압에도 달려 있습니다. 특히 출력 전압을 올리는 데 필요한 전하는 입력에서 오는 게 아닙니다. 전원에서 PMOS를 거쳐 들어옵니다. 그래서 logic gate 하나가 여러 gate를 구동할 때도 그만큼의 충전 전류를 입력 단자로 받을 필요가 없습니다.

## 두 소자가 모두 켜져 있으면 어떻게 될까?

이번에는 입력을 $0.4\,\mathrm V$로 고정하고 두 소자의 threshold voltage 크기를 모두 $0.25\,\mathrm V$로 둡니다. 이제 두 channel에 모두 전류가 흐릅니다. 출력으로 들어오는 전류를 $I_p$, 빠져나가는 전류를 $I_n$이라 하고 둘 다 크기로 표시하겠습니다. 회로에서 서로 연결돼 전압이 같다고 보는 부분을 **node**라고 합니다. 출력 node에 전하 보존 법칙을 적용하면 다음과 같은 Kirchhoff’s current law(KCL)를 얻습니다.

$$
C_L\frac{dV_{out}}{dt}=I_p-I_n .
$$

여기서 $C_L$은 **출력에 연결된 capacitance를 모두 더한 값**입니다. 앞서 두 driver를 비교할 때 $C_i$로 따로 계산했던 부분도 포함합니다. 이 값은 일정하다고 가정합니다.

두 전류의 차이는 단위 시간에 capacitor에 쌓이는 전하량입니다. $I_p=I_n$이면 출력 전압은 더 이상 변하지 않습니다. 처음에는 두 전류가 다른데, 왜 시간이 지나면 차이가 줄어들까요?

입력은 고정한 채 출력에 잠깐 전압원을 연결했다가 떼어 봅시다. 처음에 출력 전압을 낮춰 두면 NMOS의 drain과 source 사이에는 전압이 거의 걸리지 않고 PMOS에는 전원 전압이 거의 다 걸립니다. 반대로 출력 전압을 높여 두면 두 소자의 역할이 바뀝니다. 아래 그래프는 이때 **들어오는 전류에서 빠져나가는 전류를 뺀 값**입니다.

{% include dtco/diagram.html panel="4" %}

Load는 $5\,\mathrm{fF}$로 두고, NMOS와 PMOS에 같은 크기의 전압을 각각 알맞은 극성으로 걸면 두 소자의 전류 크기가 같다고 합시다. 전자와 hole의 mobility가 다르므로 두 소자의 폭을 다르게 설계해야 할 수도 있습니다. 아래 모델로 계산하면 출력 전압이 $0.10\,\mathrm V$일 때 약 $11.64\,\mu\mathrm A$가 들어오고 $10.05\,\mu\mathrm A$가 빠져나갑니다. 두 값의 차이를 capacitance로 나누면 처음에 출력 전압이 얼마나 빨리 올라가는지 알 수 있습니다. 이때의 전압 변화율은 약 $0.32\,\mathrm{mV/ps}$입니다. $0.70\,\mathrm V$에서 시작하면 부호가 반대입니다. 전압이 바뀌면 전류도 달라지니, 처음 속도로 중간 전압까지 간다고 계산하면 안 됩니다.

출력이 $0.40\,\mathrm V$일 때 두 channel에는 각각 $11.475\,\mu\mathrm A$가 흐릅니다. Capacitor의 전하량은 그대로지만 전원은 여전히 $0.8\times11.475=9.18\,\mu\mathrm W$의 전력을 공급합니다. CMOS 회로에서는 입력을 중간 전압으로 유지하기만 해도 이렇게 전력이 소모됩니다.

## 교점을 하나씩 모으면 입력과 출력의 관계가 보인다

앞의 그래프에서는 두 전류의 차이를 그렸습니다. 이번에는 입력 전압을 고정한 채 출력 전압에 따라 각 transistor에 흐르는 전류를 따로 그려 봅시다. 두 곡선이 만나는 곳에서는 전류 차이가 0입니다. 앞에서 빨간 점으로 표시한 곳이죠. 이 교점의 **가로 좌표**가 충분히 기다린 뒤의 출력 전압입니다.

이제 두 번째 그래프의 가로축에 입력 전압을, **세로축**에 방금 구한 출력 전압을 표시합니다. 입력을 바꿔 가며 같은 방법으로 구한 점을 이어 그리면 **voltage transfer characteristic(VTC)**이 됩니다. 각 점은 저마다 다른 입력 전압을 걸고 출력이 안정될 때까지 기다린 결과입니다.

이번에는 출력을 건드리지 말고 **입력**을 바꿔 보세요. PMOS와 NMOS의 구동 능력은 같은 상태로 두고 입력에 $0.395$, $0.400$, $0.405\,\mathrm V$를 차례로 넣어 봅니다. 충분히 기다린 뒤의 출력은 각각 약 $0.694$, $0.400$, $0.106\,\mathrm V$입니다. 아까는 출력이 원래대로 돌아온다더니, 이번에는 왜 이렇게 많이 바뀔까요?

입력은 그대로 두고 출력 전압만 잠깐 바꾸면 출력이 원래대로 돌아옵니다. 반면 입력을 바꾸면 **두 전류가 같아지는 출력 전압 자체가 달라집니다**. 중간 전압 부근에서는 두 소자가 모두 saturation 영역에 있습니다. 이때 전류는 gate 전압에 민감한 반면 drain 전압에는 별로 민감하지 않습니다. 그래서 gate 전압을 조금만 바꿔도 두 전류가 다시 같아지려면 drain 전압이 크게 달라져야 할 수 있습니다.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>Transistor 전류식으로 두 전류가 같아지는 전압 구하기</summary>

긴 channel을 가정한 square-law model을 씁니다. $u$는 gate 전압이 threshold를 넘어선 정도인 overdrive, $v$는 channel 양 끝 전압 차이의 크기입니다. NMOS에서는 $u=V_{in}-V_{tn}$, $v=V_{out}$이고 PMOS에서는 $u=V_{DD}-V_{in}-\lvert V_{tp}\rvert$, $v=V_{DD}-V_{out}$입니다. 전류의 크기는 다음과 같습니다.

$$
\begin{gathered}
I=\beta(1+\lambda v)\,F,\\
F=\begin{cases}
0 & u\leq 0,\\
uv-v^2/2 & 0\leq v<u,\\
u^2/2 & v\geq u>0 .
\end{cases}
\end{gathered}
$$

$\beta$에는 mobility, 단위 면적당 oxide capacitance, channel의 폭과 길이의 비가 들어갑니다. 작은 양수 $\lambda$를 넣으면 saturation 영역에서도 전류 곡선에 기울기가 생깁니다. 이 값을 0으로 두면 두 소자가 대칭인 회로에서 입력이 중간 전압일 때 출력 전압이 어느 한 값으로 정해지지 않을 수 있습니다. 여기서는 subthreshold leakage를 무시하고 두 소자에 공통으로 $\beta=1\,\mathrm{mA/V^2}$와 $\lambda=0.05\,\mathrm{V^{-1}}$를 씁니다. [MIT 6.012: digital circuits][mit] · [ngspice: MOS level 1][spice]

가운데 그림에서 두 소자 모두 $u=0.15\,\mathrm V$입니다. 출력 전압이 중간이면 양쪽 모두 $v=0.40\,\mathrm V$이므로 saturation 영역입니다. 전류를 µA 단위로 구하면 $1000(0.15^2/2)(1+0.05\times0.40)=11.475$입니다. 출력 전압이 충분히 낮아지면 NMOS 전류는 가운데 식으로 계산해야 합니다.

아래 코드는 정답이 있을 만한 구간을 매번 절반씩 나눕니다. 중간값에서 capacitor가 충전된다면 위쪽 절반을, 그렇지 않다면 아래쪽 절반을 남깁니다. 여기서는 출력 전압이 높을수록 충전 전류가 줄어들기 때문에 이렇게 풀 수 있습니다. **DC** 계산이므로 반복 횟수가 시간의 경과를 뜻하지는 않습니다.

```python
def current(u, v, beta=1000):  # V, V, µA/V² -> µA
    d = min(max(u, 0), v)
    return beta * (u*d - d*d/2) * (1 + 0.05*v)

def out(x):
    lo, hi = 0., 0.8
    for _ in range(60):
        y = (lo+hi)/2
        if current(0.8-x-0.25, 0.8-y) > current(x-0.25, y):
            lo = y  # a net inflow would raise this trial voltage
        else:
            hi = y
    return (lo+hi)/2

for x in (0.15, 0.4, 0.65):
    print(x, round(out(x), 5))
assert abs(out(0.4)-0.4) < 1e-10
```

</details>

## 입력 전압에 오차가 얼마나 있어도 괜찮을까?

MOSFET의 threshold voltage는 소자 하나의 특성입니다. 반면 inverter의 **switching point** $V_M$은 $V_{out}=V_{in}$이 되는 입력 전압입니다. PMOS만 더 강하게 만들어 보세요. 원래의 교점에서는 이제 들어오는 전류가 더 큽니다. 다시 대각선 위에서 두 전류가 같아지려면 입력 전압을 더 올려야 합니다. 두 소자의 threshold voltage는 바꾸지 않았는데도 나타나는 변화입니다.

하지만 $V_M$만 알아서는 다음 gate가 어떤 전압까지 제대로 읽을 수 있을지 판단하기 어렵습니다. VTC가 가파른 곳에서는 입력이 조금만 달라도 출력이 크게 달라집니다. 반대로 곡선이 평평한 곳에서는 입력이 꽤 많이 바뀌어도 출력은 거의 그대로입니다.

{% include dtco/diagram.html panel="2" %}

VTC의 기울기를 보면 입력 전압의 오차가 출력에 얼마나 영향을 주는지 알 수 있습니다. 예를 들어 기울기가 −1인 곳에서 입력 전압이 조금 올라가면 출력 전압은 거의 같은 폭으로 내려갑니다. 곡선이 이보다 완만하면 오차는 줄어들고, 더 가파르면 오히려 커집니다.

그림처럼 매끄러운 VTC에서 기울기가 $-1$인 두 점을 찾습니다. 이때의 입력 전압을 작은 쪽부터 $V_{IL}$, $V_{IH}$라고 하겠습니다. 입력이 첫 번째 값보다 낮거나 두 번째 값보다 높으면 작은 전압 오차는 이 gate를 지나면서 줄어듭니다. 그 사이에서는 오히려 커질 수 있습니다. 중간 구간이 별도의 논리값을 뜻하는 건 아닙니다. 그 범위에서는 high와 low 중 어느 쪽으로 읽힐지 보장하지 않는다는 뜻입니다. [MIT 6.012: noise margin][nm]

<details markdown="1">
<summary>입력에 더해져도 되는 DC noise의 크기</summary>

{% include dtco/diagram.html panel="5" %}

같은 inverter 두 개를 이어 보세요. 첫 번째가 내보내는 low는 ground에 가깝습니다. 두 번째는 그보다 전압이 꽤 높아도 low로 받아들입니다. 두 한계 사이에 여유가 얼마나 있는지가 **noise margin**입니다. High 쪽은 오른쪽에서 왼쪽으로 읽으면 됩니다. 전압이 조금 낮아져도 여전히 high로 인식합니다.

허용 범위 안에서 다음 gate에 가장 불리한 출력을 고릅니다. 입력이 커질수록 출력이 작아지는 VTC $F$에서는 $V_{OH}=F(V_{IL})$와 $V_{OL}=F(V_{IH})$입니다. 다음 gate도 같은 inverter라면 noise margin은 다음과 같습니다.

$$
\begin{aligned}
NM_L&=V_{IL}-V_{OL},\\
NM_H&=V_{OH}-V_{IH}.
\end{aligned}
$$

계산해 보면 $V_{IL}\simeq0.361\,\mathrm V$, $V_{IH}\simeq0.439\,\mathrm V$입니다. 이때 high 출력의 최솟값과 low 출력의 최댓값은 각각 $0.763$, $0.037\,\mathrm V$입니다. 양쪽 모두 약 $0.324\,\mathrm V$의 여유가 있습니다. 아래에서는 구하려는 점의 양쪽에서 함수값을 구해 기울기를 어림하고, 입력 구간을 반으로 나눠 각각 기울기가 −1인 점을 찾습니다.

```python
def slope(x, h=1e-6):
    return (out(x+h) - out(x-h)) / (2*h)

def edge(lo, hi):
    for _ in range(45):
        mid = (lo+hi)/2
        if (slope(lo) < -1) == (slope(mid) < -1):
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2

vil, vih = edge(.01, .4), edge(.4, .79)
print(round(vil-out(vih), 4), round(out(vil)-vih, 4))
```

예를 들어 low 출력은 noise가 없을 때도 $V_{OL}$까지 높아질 수 있습니다. 여기에 $NM_L$만큼 더하면 다음 gate가 low로 받아들이는 상한에 딱 맞습니다. High에서는 반대로 $NM_H$만큼 빼면 됩니다. 이 두 값은 지금 연결한 두 gate의 DC 특성에서 구했습니다. 짧은 pulse가 들어왔을 때의 동작이나 제조 편차와 온도 변화까지 보장하는 값은 아닙니다.

</details>

## 처음의 신호를 다시 읽어 보면

입력이 $0.65\,\mathrm V$일 때 PMOS의 source와 gate 사이 전압은 $0.15\,\mathrm V$에 불과합니다. 이 모델에서는 PMOS가 꺼지고 NMOS가 출력 전압을 ground까지 낮춥니다. 같은 inverter를 한 번 더 거치면 $0.8\,\mathrm V$가 나옵니다. 원래 보내려던 high 신호가 **복원**된 겁니다.

<details markdown="1">
<summary>Load를 두 배로 늘리면 최종 전압도 달라질까? 가장 먼저 달라지는 값은?</summary>

이상적인 capacitor에는 DC 전류가 흐르지 않으므로 두 전류가 만나는 지점은 그대로입니다. 입력과 출력 전압이 각각 이전과 같은 순간에는 같은 전류로 두 배의 capacitance를 충전하거나 방전하므로 전압 변화율은 절반입니다. 다만 입력도 시간에 따라 바뀐다면 이후에 거쳐 가는 입력과 출력 전압의 조합은 달라집니다. 다음 실험에서 두 전압의 파형을 함께 기록하는 이유입니다.

</details>

VTC는 중간에서 가파르게 꺾입니다. 실제로 입력 전압이 올라갈 때도 출력이 이 곡선을 그대로 따라갈까요? 입력이 중간 전압을 빠르게 지나가면 그동안 출력 쪽 capacitor는 얼마 방전되지도 않았을 수 있습니다.

[mit]: https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-spring-2009/118cfea55bd035e209c3bbc649698326_MIT6_012S09_lec12.pdf
[nm]: https://live.ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-spring-2009/645f8389cfdb1018da932ff15110edd0_MIT6_012S09_rec12.pdf
[spice]: https://ngspice.sourceforge.io/docs.html
