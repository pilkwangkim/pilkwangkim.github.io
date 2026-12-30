---
title: "DTCO 03 · Inverter의 delay를 예측하려면 어느 전류를 봐야 할까?"
description: "출력 전압이 내려가는 동안 NMOS의 동작점은 계속 바뀝니다. 두 지점에서 측정한 전류로 추정한 시간과 아홉 가지 조건에서 얻은 파형을 비교합니다."
date: 2026-12-03 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, inverter, spice]
topic: dtco
math: true
lang: ko
translation_key: dtco-03
series: dtco-from-scratch
series_order: 3
dtco_id: "03"
dtco_part: I
image:
  path: /assets/img/posts/dtco/03-cover.png
  alt: "20 ps 동안 입력이 상승할 때 5 fF load에서 두 전압이 0.4 V를 지나는 시각."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/03-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1020
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

DC에서 구한 VTC는 입력 전압을 고정하고 **충분히 기다렸을 때**의 출력 전압을 보여 줍니다. 하지만 실제로는 출력 쪽 capacitor가 방전되기 전에 입력 전압이 먼저 올라갈 수 있습니다. 그동안에는 NMOS의 gate 전압과 drain 전압이 둘 다 높습니다.

NMOS의 구동 능력을 평가할 때도 이와 비슷하게 gate와 drain에 모두 전원 전압을 걸고 전류를 재곤 합니다. 이 조건에서 잰 전류만으로 출력 전압이 내려가는 데 얼마나 걸릴지 알 수 있을까요?

{% include dtco/notebook.html %}

## 어디서부터 어디까지가 delay일까?

앞서 두 소자의 구동 능력을 같게 맞춘 inverter를 다시 봅시다. 전원 전압은 $0.8\,\mathrm V$, 출력의 capacitance는 $5\,\mathrm{fF}$입니다. 처음에 입력은 ground, 출력은 전원 전압입니다. 입력 전압을 일정한 속도로 올려서 $20\,\mathrm{ps}$ 만에 전원 전압에 도달하면 그 값을 유지합니다. 이렇게 일정한 기울기로 전압이 변하는 구간을 **ramp**라고 부릅니다. 입력이 올라가기 시작한 순간을 시간의 원점으로 잡겠습니다.

처음에는 PMOS가 켜져 있어도 channel 양 끝에 전압 차이가 없습니다. 입력이 $0.25\,\mathrm V$를 넘으면 NMOS에 전류가 흐르기 시작합니다. 출력 전압이 내려가면서 PMOS를 통해서도 전류가 들어올 수 있습니다. Load를 방전시키는 건 **두 전류의 차이**입니다. 이 모델에서는 입력이 $0.55\,\mathrm V$를 넘으면 PMOS가 꺼집니다. 그 뒤에도 drain 전압은 계속 내려가고, 결국 NMOS 전류도 줄어듭니다.

{% include dtco/diagram.html %}

입력이 전원 전압의 절반을 지나는 시각을 $t_i$, 출력이 절반을 지나는 시각을 $t_o$라고 합시다. 출력이 high에서 low로 바뀌므로 이때의 delay를 $t_{PHL}=t_o-t_i$이라고 씁니다. 반대 방향은 $t_{PLH}$입니다. 사양에 따라 두 값의 평균을 쓰기도 하고 더 긴 쪽을 쓰기도 합니다. 반면 **한 신호**가 두 기준 전압 사이를 지나가는 시간은 transition time 또는 **slew**라고 합니다. 처음부터 끝까지 일정한 속도로 20 ps 동안 올라가면 10–90% 구간은 16 ps, 20–80% 구간은 12 ps입니다.

그림에서 입력은 $10\,\mathrm{ps}$에, 출력은 약 $28.40\,\mathrm{ps}$에 중간 전압을 지납니다. 두 시각의 차이가 $18.40\,\mathrm{ps}$입니다. 처음에 $50\,\mathrm{ps}$를 더 기다렸다가 입력을 올렸다면 두 시각 모두 그만큼 늦어지지만 delay는 같습니다.

## 두 시각 사이에 전하가 얼마나 빠져나갔을까?

아래 그림에서 색칠한 부분을 세로로 잘게 잘라 보세요. 가느다란 조각 하나의 높이는 $I_n-I_p$, 폭은 $dt$입니다. 둘을 곱한 면적이 그 짧은 시간에 빠져나간 전하량입니다. 출력 node의 전류식을 적분하면 같은 양을 출력 전압의 변화로도 구할 수 있습니다.

$$
\begin{aligned}
&C_L[V_{out}(t_i)-V_{DD}/2]\\
&\quad=\int_{t_i}^{t_o}(I_n-I_p)\,dt.
\end{aligned}
$$

{% include dtco/diagram.html panel="3" %}

입력이 전원 전압의 절반에 도달했을 때도 출력 전압은 약 $0.7972\,\mathrm V$나 됩니다. 그 순간의 입력 전압을 그대로 유지하고 기다리면 앞서 구한 VTC대로 출력이 $0.4\,\mathrm V$까지 내려갑니다. 아직 그만큼 전하가 빠져나갈 시간이 없었던 겁니다.

적분은 NMOS가 켜진 순간이 아니라 입력 전압이 절반에 도달한 순간부터 시작합니다. 전원 전압에서 절반까지 내려가는 데 필요한 $2\,\mathrm{fC}$ 중 약 $0.014\,\mathrm{fC}$는 그 전에 빠져나갔습니다. 색칠한 부분의 면적은 나머지 $1.986\,\mathrm{fC}$입니다.

$t_o>t_i$일 때 이 부분을 폭과 넓이가 같은 직사각형으로 바꿔 보세요. 높이가 **delay를 재는 동안 두 전류의 차이를 시간에 따라 평균한 값**입니다. 이 예에서는 약 $1000(1.986/18.40)=108\,\mu\mathrm A$입니다. 남은 전하량을 이 평균 전류로 나누면 delay가 정확히 나옵니다. 다만 직사각형을 그리려면 이미 파형을 알고 있어야 하니, 이 방법으로 delay를 미리 예측한 건 아닙니다.

## 파형을 전부 계산하지 않고도 추정할 수 있을까?

여기서 $I_{on}$은 $V_{GS}=V_{DS}=V_{DD}$ 조건에서 잰 전류입니다. 하지만 $t_i$ 부근에서는 gate 전압이 중간 정도이고 drain 전압은 아직 높을 수 있습니다. $t_o$ 부근에서는 반대로 drain 전압이 중간 정도이고 gate 전압이 높을 수 있습니다. [Na 등][na]은 이런 상황을 고려해 NMOS 전류를 다음 두 조건에서 측정하는 방법을 제안했습니다.

$$
\begin{aligned}
I_L&=I_D(V_{DD}/2,V_{DD}),\\
I_H&=I_D(V_{DD},V_{DD}/2),
\end{aligned}
$$

$$
I_{\mathrm{eff}}=(I_L+I_H)/2 .
$$

괄호 안 전압은 $(V_{GS},V_{DS})$ 순서입니다. 앞의 square-law model에서 $V_{DD}=0.8\,\mathrm V$일 때 두 전류는 각각 $11.7$과 $142.8\,\mu\mathrm A$입니다. 평균은 $77.25\,\mu\mathrm A$입니다. 두 점은 **DC 측정에 쓸 전압을 미리 정해 둔 것**입니다. 실제 동작점은 두 점을 모두 비켜 갈 수도 있습니다.

{% include dtco/diagram.html panel="2" %}

가로축은 시간이 아니라 **gate 전압**입니다. 점선으로 그린 VTC는 입력을 한 값에 고정하고 출력이 안정될 때까지 기다리는 실험을 여러 번 반복해 얻은 곡선입니다. 반면 파란 선은 입력이 한 번 올라가는 동안 같은 시각에 읽은 두 전압을 짝지어 그렸습니다.

입력이 빠르게 바뀌면 출력 전압이 높은 상태에서 파란 선이 오른쪽 끝까지 갑니다. 그림처럼 입력이 천천히 올라가면 그동안 출력 전압도 꽤 내려갑니다. 입력을 올리는 속도를 바꿔도 VTC와 두 DC 측정점은 그대로입니다.

<details markdown="1">
<summary>두 점에서 전류를 구해 보고, 평균을 써도 되는지 따져 보기</summary>

첫 번째 점의 overdrive는 $0.40-0.25=0.15\,\mathrm V$입니다. Drain 전압이 overdrive보다 높으므로 앞에서 살펴본 saturation 영역의 식을 씁니다. 두 번째 점에서는 overdrive가 $0.55\,\mathrm V$로 drain 전압보다 높으므로 linear 영역의 식을 씁니다. 전류를 µA 단위로 구하면 다음과 같습니다.

$$
\begin{aligned}
I_L&=1000(0.15^2/2)\\
&\quad\times(1+0.05\cdot0.8),\\
I_H&=1000\left(0.55\cdot0.4-\frac{0.4^2}{2}\right)\\
&\quad\times(1+0.05\cdot0.4).
\end{aligned}
$$

두 측정값이 delay 구간 양 끝의 전류이고, 그 사이에 전류가 **시간에 따라 직선으로** 변한다면 전류 그래프 아래에는 사다리꼴이 생깁니다. 이때 평균 전류는 두 값의 산술평균입니다. 하지만 MOSFET의 전류식이 이런 조건까지 보장하지는 않습니다. 실제로는 양 끝의 전압부터 다를 수 있고 PMOS 전류도 빼야 합니다. 파형도 직선이 아닙니다. 입력이 아주 빨리 올라간다면 delay를 재는 동안 gate 전압은 거의 내내 전원 전압에 가깝습니다. 이럴 때 두 값을 똑같이 반영하면 gate 전압이 낮을 때의 영향을 지나치게 크게 잡게 됩니다.

</details>

두 점에서 구한 평균 전류가 일정하게 흐른다고 가정하고 $5\,\mathrm{fF}$짜리 capacitor를 전원 전압의 절반까지 방전하는 시간을 구하면 $25.89\,\mathrm{ps}$입니다. 시뮬레이션으로 구한 propagation delay는 $18.40\,\mathrm{ps}$입니다. 왜 다를까요?

이 계산에서는 delay를 재는 동안 빠져나가는 전하량도, 평균 전류도 미리 정해 버렸습니다. 비슷한 소자끼리 비교할 때 두 점에서 구한 평균 전류와 실제 delay 사이의 관계를 확인해 두면 유용하지만, 전류를 두 번 잰 것만으로는 두 가정이 맞는지 알 수 없습니다.

{% include dtco/experiment.html %}

## 같은 소자에서 입력 속도만 바꾸면

회로 시뮬레이터 [ngspice][ng]로 구한 $t_{PHL}$입니다. 단위는 ps입니다. 같은 열에서 위아래로 비교하면 입력이 바뀌는 데 걸리는 시간만 다릅니다.

| 입력 상승 시간 전체 | 2 fF | 5 fF | 10 fF |
|:--|--:|--:|--:|
| 2 ps | 5.73 | 13.51 | 26.47 |
| 20 ps | 10.63 | 18.40 | 31.35 |
| 80 ps | 21.70 | 34.10 | 47.70 |

{% include dtco/diagram.html panel="4" %}

가운데 열에서 두 점의 전류로 추정한 값은 세 경우 모두 $25.89\,\mathrm{ps}$입니다. 입력이 빠를 때는 실제보다 **길게**, 느릴 때는 **짧게** 예측합니다. 일정한 시간을 빼서 바로잡을 수 있는 오차가 아닙니다.

입력이 $80\,\mathrm{ps}$에 걸쳐 올라가면 $40\,\mathrm{ps}$에 중간 전압을 지납니다. 출력은 약 $74.10\,\mathrm{ps}$에 중간 전압을 지나므로 아직 입력이 다 올라가지도 않았습니다. 이때 gate 전압은 $0.8(74.10/80)\simeq0.741\,\mathrm V$에 불과합니다. Delay를 재는 동안 두 전류의 차이는 평균 약 $57\,\mu\mathrm A$입니다. 가장 빠른 입력에서의 $148\,\mu\mathrm A$와 비교해 보세요. 같은 transistor라도 어느 전압에서 얼마나 오래 동작하는지가 달라진 결과입니다.

<details markdown="1">
<summary>표 한가운데 값 재현하기: SPICE 입력 파일 전체</summary>

SPICE **netlist**는 어떤 소자들이 같은 node에 연결되는지 적은 텍스트 파일입니다. 소자 이름의 첫 글자는 소자의 종류를 나타냅니다. `out`이라는 이름을 따라가 보세요. 두 소자의 drain과 capacitor의 한쪽 단자에 나옵니다. `0`은 ground입니다. `PULSE`에는 처음과 나중 전압, 시작 시각, 상승과 하강에 걸리는 시간, 높은 전압을 유지하는 시간, 주기를 순서대로 씁니다. 숫자 뒤의 `p`는 pico, `f`는 femto입니다.

`.tran`은 시간에 따른 회로 동작을 계산하라는 명령입니다. 첫 번째 `.measure`에서는 올라가는 입력이 기준 전압을 처음 지날 때(`trig`) 시간 측정을 시작해서 내려가는 출력이 기준 전압을 처음 지날 때(`targ`) 멈춥니다. 두 번째 측정은 입력과 출력이 변하는 방향이 모두 반대입니다.

다음 내용을 `inv.cir`로 저장한 뒤 `ngspice -b inv.cir`를 실행합니다. MOSFET을 정의하는 각 줄에는 drain, gate, source, body에 연결한 node를 차례대로 적고 모델 이름과 소자 치수를 덧붙입니다. PMOS는 전류 계수 `kp`가 NMOS의 절반이지만 폭이 두 배여서 전류 구동 능력이 같습니다. 이 Level 1 모델에서는 실제 소자의 내부 capacitance와 배선 capacitance를 추출해 넣지 않고 외부 load를 직접 지정했습니다. 특정 공정의 성능을 예측하는 예제는 아닙니다.

```text
DTCO: symmetric inverter, one rising input
.temp 27
Vdd vdd 0 0.8
Vin in 0 PULSE(0 0.8 50p 20p 20p 250p 600p)
Mn out in 0 0 NM W=1u L=0.2u
Mp out in vdd vdd PM W=2u L=0.2u
.model NM nmos level=1 vto=0.25 kp=200u lambda=0.05
.model PM pmos level=1 vto=-0.25 kp=100u lambda=0.05
Cload out 0 5f
.tran 0.05p 550p 0 0.05p
.measure tran tphl trig v(in) val=0.4 rise=1 targ v(out) val=0.4 fall=1
.measure tran tplh trig v(in) val=0.4 fall=1 targ v(out) val=0.4 rise=1
.end
```

입력이 50 ps에 상승하기 시작하므로 중간 전압에 도착하는 시각은 60 ps입니다. ngspice 47에서 측정한 양방향 delay는 모두 반올림하면 18.396 ps입니다. 표의 다른 칸을 계산하려면 두 곳의 20p와 load의 5f를 바꾸면 됩니다. 위 실험창에서는 같은 channel 전류식을 쓰되, 짧은 시간 구간마다 중간 시점의 전류를 추정해 출력 전압을 계산합니다.

</details>

<details markdown="1">
<summary>전류식과 짧은 시간 간격만으로 방전 과정 계산하기</summary>

전류 $1\,\mu\mathrm A$가 $1\,\mathrm{ps}$ 동안 $1\,\mathrm{fF}$의 capacitor로 들어오면 전압이 $0.001\,\mathrm V$만큼 바뀝니다. 아래 코드는 각 시간 구간의 **시작점**에서 구한 전류로 전압 변화량을 계산합니다. 시간 간격을 절반씩 줄이면 결과가 표의 값에 얼마나 가까워지는지 확인해 보세요.

```python
def ids(u, v):
    d = min(max(u, 0.), v)
    return 1000*(u*d-d*d/2)*(1+0.05*v)

def fall(ramp, load, dt):
    y = 0.8
    for j in range(int(160/dt)):
        t = j*dt
        x = 0.8*min(t/ramp, 1.)
        net = ids(x-0.25, y) - ids(0.55-x, 0.8-y)
        z = y - net*dt*0.001/load
        if z <= 0.4:
            return t + dt*(y-0.4)/(y-z) - ramp/2
        y = z
    raise ValueError("no crossing")

for step in (0.02, 0.01, 0.005):
    print(step, round(fall(20, 5, step), 5))
assert abs(fall(20, 5, 0.005) - 18.3958) < 0.01
```

</details>

## Load가 두 배면 delay도 두 배일까?

<details markdown="1">
<summary>입력이 가장 빠를 때와 가장 느릴 때, 표의 마지막 두 열 비교하기</summary>

2 ps일 때 비율은 약 1.96인데 80 ps일 때는 약 1.40입니다. 입력이 거의 순간적으로 바뀌면 두 load 모두 출력 전압에 따라 같은 전류식으로 방전됩니다. 이때는 capacitance에 비례해 시간을 늘리면 파형도 잘 맞습니다. 입력이 천천히 바뀔 때는 출력이 늦어진다고 입력도 함께 늦어지는 게 아닙니다. 출력 파형만 시간축 방향으로 늘리면 더 이상 전류식이 맞지 않습니다.

입력이 바뀌는 데 걸리는 시간이 무시할 만큼 짧지 않다면 load의 비율만으로 delay를 비교하기 어렵습니다.

</details>

앞에서는 load를 나타내는 capacitor의 한쪽 전극을 ground에 연결했습니다. 실제로는 다음 transistor의 gate와 drain 사이에도 capacitance가 있습니다. 앞단의 driver가 gate 전압을 바꾸면 그에 따라 drain 전압도 달라집니다. 양쪽 전압이 모두 변할 때 driver는 전하를 얼마나 공급해야 할까요?

[na]: https://research.ibm.com/publications/the-effective-drive-current-in-cmos-inverters
[ng]: https://ngspice.sourceforge.io/docs.html
