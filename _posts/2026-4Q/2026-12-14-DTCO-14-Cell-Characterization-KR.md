---
title: "DTCO 14 · SPICE 파형에서 Liberty timing table을 만들기까지"
description: "Inverter의 전압 파형에서 delay와 slew를 측정해 49개 조건의 lookup table을 만듭니다. 표에 없는 조건에서 값을 예측한 뒤 시뮬레이션 결과와 비교합니다."
date: 2026-12-14 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, liberty, spice]
topic: dtco
math: true
lang: ko
translation_key: dtco-14
series: dtco-from-scratch
series_order: 14
dtco_id: "14"
dtco_part: V
image:
  path: /assets/img/posts/dtco/14-cover.png
  alt: "입력이 0.8 V까지 상승하고 출력이 하강할 때 두 파형이 0.4 V를 지나는 시점"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/14-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1012
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Timing 분석을 하다 보면 똑같은 inverter가 수천 번씩 나옵니다. 어떤 곳에서는 짧은 배선 끝에 작은 입력 하나가 달려 있고, 다른 곳에서는 멀리 있는 여러 gate를 구동합니다. Transistor netlist가 똑같은 이 inverter들에 각각 어떤 delay를 적용해야 할까요?

두 구간으로 나눠 생각해 봅시다. 주어진 입력 파형과 load에서 cell의 출력 pin에는 어떤 파형이 나타날까요? 이 파형은 배선을 따라 다음 입력 pin까지 가면서 어떻게 달라질까요? 여러 조건에서 첫 번째 질문에 답할 수 있도록 cell의 특성을 측정하는 작업이 **cell characterization**입니다. 배선 자체의 delay가 측정에 섞이지 않도록 우선 출력 pin에 capacitor 하나만 바로 연결합니다.

입력 A가 올라가고 출력 Y가 내려가는 경우입니다. 아래는 ngspice 47로 대칭형 Level 1 inverter를 시뮬레이션한 결과입니다. 전원 전압은 0.8 V, 온도는 27 °C입니다. 입력은 50 ps에 ground에서 출발해 20 ps 동안 전원 전압까지 올라갑니다. 출력 load는 5 fF입니다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## 파형 두 개에서 측정할 시간 세 가지

A가 0.4 V를 지나는 시각은 60 ps입니다. Y는 약 18.396 ps 뒤에 같은 전압을 지납니다. 이 시간 차이가 이번 신호 전환의 **propagation delay**입니다. 입력이 전원 전압의 20%에서 80%까지 올라가는 데 걸리는 시간을 여기서는 입력 **slew**로 정합니다. 따라서 $0.6\times20=12$ ps입니다. 하강하는 출력에서는 80%에서 20%까지 내려가는 시간을 잽니다. 결과는 18.724 ps입니다. 우연히 출력 slew와 delay가 비슷하게 나왔지만 두 값을 구할 때 재는 구간은 다릅니다.

**Timing arc**에는 어떤 조건에서 어떤 입력이 바뀌면 어떤 출력이 변하는지 기록합니다. Inverter에서는 A가 올라가면 Y가 내려가고, A가 내려가면 Y가 올라갑니다. 입력이 두 개인 NAND라면 B를 high로 유지해야 A가 변할 때 Y도 바뀝니다. B가 low이면 Y는 계속 high입니다. 이때는 측정할 전환 자체가 없는 것이지 표에 무한대의 delay를 적어야 하는 건 아닙니다.

Inverter의 **출력이 내려갈** 때는 NMOS가 전하를 빼냅니다. 반대로 Y가 low인 상태에서 A를 내리면 PMOS가 전하를 공급해 출력이 올라갑니다. 입력 slew와 load가 같아도 이 두 과정에 걸리는 시간은 다를 수 있습니다. 조합 논리 회로의 delay 표에서 rise와 fall은 **출력** 전압이 변하는 방향을 가리킵니다.

## Slew와 load를 따로 바꿔 가며 측정하는 이유

입력 파형은 앞단 회로가 결정합니다. 출력에서 얼마나 많은 전하를 옮겨야 하는지는 뒷단의 gate와 배선에 달려 있습니다. Load가 같아도 입력이 천천히 변하면 두 transistor가 동시에 켜져 있는 시간이 길어질 수 있습니다. 입력 slew가 같아도 load가 크면 방전에 시간이 더 걸릴 수 있습니다. 이 두 조건을 따로 바꿔 가며 gate의 특성을 측정해 두면 같은 gate가 여러 곳에 쓰여도 결과를 재사용할 수 있습니다.

공정 모델과 전원 전압, 온도를 정한 한 가지 조건을 **PVT corner**라고 합니다. 이 조건을 고정하고 출력이 하강할 때를 보면 **nonlinear delay model**(NLDM)은 다음 두 함수를 표로 저장합니다.

$$
\begin{aligned}
d&=f(s_{\rm in},C_{\rm load}),\\
s_{\rm out}&=g(s_{\rm in},C_{\rm load}).
\end{aligned}
$$

**Liberty**는 이런 함수와 단위, 표의 각 축, 전압 측정 기준, pin과 동작 조건 등을 명시하는 library 형식입니다. NLDM 이외의 모델도 담을 수 있습니다. 아래 예에서는 입력 slew 일곱 가지와 출력에 연결한 capacitor 값 일곱 가지를 조합했습니다. 총 49회 시뮬레이션하는 동안 transistor parameter는 그대로 뒀습니다.

{% include dtco/diagram.html panel="2" %}

## 주변 네 값으로 표에 없는 조건을 예측할 수 있을까?

입력 slew가 15 ps이고 load가 6 fF일 때의 delay를 구해 봅시다. 두 값은 각각 12, 18 ps인 두 행과 5, 7 fF인 두 열의 한가운데 있습니다. 각 행에서 두 열 사이의 값을 보간한 뒤 두 행 사이를 다시 보간합니다. 이번에는 두 방향 모두 정중앙이므로 네 값에 똑같이 사분의 일씩 가중치를 주면 됩니다.

입력 slew가 12 ps인 행에서 18.3958과 23.5777 ps를 평균하면 20.98675 ps입니다. 18 ps인 행에서는 21.1207과 26.2986 ps의 평균이 23.70965 ps입니다. 두 결과의 평균은 22.3482 ps입니다. 위 그림에는 반올림한 값이 표시돼 있습니다.

조건이 네 점 중 한 점에 더 가깝다면 어떻게 계산할까요? 아래에서 두 값을 바꾸기 전에 먼저 막대 네 개를 보세요. 지금은 네 점에 똑같은 가중치를 주고 있습니다.

{% include dtco/experiment.html %}

초기 설정에서 구한 delay는 22.3482 ps입니다. 입력이 **처음부터 끝까지 올라가는 시간을 25 ps**로 두면 20%에서 80%까지 올라가는 데 15 ps가 걸립니다. 이 조건에서 load를 6 fF로 맞춰 시뮬레이션을 따로 돌려 보니 22.3472 ps가 나왔습니다. 출력 slew는 보간값이 22.5111 ps, 시뮬레이션 결과가 22.4682 ps입니다. 이 차이는 해당 조건에서 보간이 얼마나 정확한지를 알려 줍니다. 두 값이 완전히 일치하더라도 예제로 쓴 Level 1 모델이 실제로 만들어진 소자를 얼마나 잘 설명하는지는 알 수 없습니다.

입력 slew를 13.5 ps, load를 6.6 fF로 바꿔 보세요. Load는 5 fF에서 7 fF까지의 구간을 기준으로 80% 지점에 있습니다. 반면 입력 slew는 12 ps와 18 ps 사이에서 25% 지점에 불과합니다. 네 점 중 오른쪽 위에 있는 점의 가중치가 가장 큽니다. 입력 slew와 load를 각각 비교했을 때 **둘 다** 이 점에 더 가깝기 때문입니다.

{% include dtco/diagram.html panel="3" %}

<details markdown="1">
<summary>가중치 네 개를 구해서 두 번째 결과 확인하기</summary>

각 행에서 왼쪽 값의 20%와 오른쪽 값의 80%를 더합니다. 이렇게 구한 첫째 행의 결과에서 75%, 둘째 행의 결과에서 25%를 취해 더합니다. 따라서 첫째 행의 두 값에 곱할 가중치는 각각 $0.75\times0.20=0.15$와 $0.75\times0.80=0.60$입니다. 둘째 행은 0.05와 0.20입니다. 가중치를 모두 더하면 1입니다. 이 가중치로 구한 delay는 소수점 아래 네 자리까지 23.2217 ps입니다. 출력 slew 표에 같은 가중치를 적용하면 24.7236 ps가 나옵니다.

이렇게 두 축을 따라 각각 선형으로 보간하는 방법을 **bilinear interpolation**이라고 합니다. 사각형 안에서 계산한 값은 네 꼭짓점의 최댓값보다 크거나 최솟값보다 작을 수 없습니다. 측정 범위 밖에서는 가중치가 음수가 될 수도 있습니다. 범위 밖의 값까지 추정해야 한다면 먼저 library에서 허용하는 범위와 도구가 이런 조건을 어떻게 처리하는지 확인하세요.

</details>

<details markdown="1">
<summary>ngspice에서 조건별로 측정한 뒤 네 값으로 보간하기</summary>

조건마다 입력 slew를 0.6으로 나눈 값을 `Vin`의 상승과 하강 시간에 모두 넣고 `Cload`는 따로 설정하세요. 입력 slew는 3, 6, 9, 12, 18, 24, 36 ps이고 load는 1, 2, 3, 5, 7, 10, 14 fF입니다. [ngspice 매뉴얼](https://ngspice.sourceforge.io/docs.html)에서 transient 해석의 측정 방법을, [Libretto](https://github.com/snishizawa/libretto)에서 공개 characterization 도구가 측정을 자동화하는 방식을 확인할 수 있습니다.

```spice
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
.measure tran tf trig v(out) val=0.64 fall=1 targ v(out) val=0.16 fall=1
.end
```

`inv.cir`로 저장하고 `ngspice -b inv.cir`을 실행하세요. 측정한 시간의 단위는 초이므로 $10^{12}$을 곱하면 ps가 됩니다. 아래 코드는 네 조건에서 측정한 시간을 ps로 표시한 값으로 계산합니다. 행에 따라 입력 slew가 달라집니다.

```python
from math import isclose

def interpolate(values, slew, load):
    u = (slew-12)/6
    v = (load-5)/2
    assert 0 <= u <= 1 and 0 <= v <= 1
    a, b = [(1-v)*left + v*right for left, right in values]
    return (1-u)*a + u*b

d = interpolate([[18.3958, 23.5777], [21.1207, 26.2986]], 15, 6)
s = interpolate([[18.7235, 26.2129], [18.8949, 26.2129]], 15, 6)
print(d, s)
assert isclose(d, 22.3482) and isclose(s, 22.51105)
```

</details>

## Library를 비교하기 전에 단위부터 확인하세요

[SKY130 inverter 데이터](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1__tt_025C_1v80.lib.json)에서 `cell_fall,del_1_7_7`을 찾아보세요. 두 축의 첫 값이 각각 0.01과 0.0005입니다. 무슨 뜻일까요?

[Liberty 공통 설정](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/timing/sky130_fd_sc_hd__common.lib.json)을 보면 첫 축은 입력이 바뀌는 데 걸리는 시간이고 둘째 축은 출력 net 전체의 capacitance입니다. 단위는 각각 ns와 pF입니다. 따라서 첫 조건은 10 ps와 0.5 fF입니다. 그 자리에 적힌 0.0143656 ns는 delay가 14.3656 ps라는 뜻입니다. SKY130은 앞의 예와 cell, 전원 전압, 모델이 모두 다릅니다. 여기서 비교할 것은 두 공정의 속도가 아니라 두 표가 어떤 조건에서 측정한 값을 담고 있느냐입니다.

Inverter 데이터로 돌아가서 `pin,Y` 아래의 `timing`을 찾아보세요. `related_pin`은 A입니다. `negative_unate`는 입력이 바뀌어서 출력이 변할 때 그 방향이 입력과 반대라는 뜻입니다. A가 올라가는 경우라면 delay는 `cell_fall`에서, 출력 slew는 `fall_transition`에서 읽습니다. 출력 slew도 첫 행 첫 열을 보면 0.0078064 ns, 즉 7.8064 ps입니다. 공통 설정에서 delay를 재는 기준은 50%이고 slew는 20%와 80% 사이에서 잽니다.

A가 100 ps에 기준 전압을 통과했다고 합시다. 위 조건이면 Y가 기준 전압을 지나는 시각은 114.3656 ps입니다. 배선이 이상적이라면 다음 cell의 입력 전압도 **이 시각에 기준 전압을 통과하며 내려갑니다. 이때 slew는 7.8064 ps입니다.** 도착 시각에 slew를 또 더하지 마세요. Slew는 신호가 기준 전압 전후의 일정한 전압 구간을 지나는 데 걸린 시간이지, gate를 한 번 더 통과하는 데 걸린 시간이 아닙니다.

<details markdown="1">
<summary>Delay와 slew만으로 알 수 없는 파형과 에너지</summary>

두 입력이 전원 전압의 20%, 50%, 80%를 각각 같은 시각에 통과해도 transistor의 threshold 부근에서 머무는 시간은 다를 수 있습니다. 배선의 여러 지점에 분포한 RC도 capacitor 하나와 다르게 동작할 수 있습니다. **Composite Current Source**(CCS) 모델은 시간에 따라 전류가 어떻게 변하는지 더 자세한 정보를 제공합니다. 이 정보로 driver와 배선의 상호작용을 계산합니다. 보통은 저장할 데이터가 늘고 계산량도 많아집니다. 관심 있는 조건에서 예측이 더 정확해졌는지는 transient 시뮬레이션과 비교해야 합니다. [Synopsys의 CCS 소개](https://news.synopsys.com/home?item=122791)를 참고하세요.

Power arc를 구하려면 **전원에서 cell로 들어가는** 전류를 기준으로 신호가 바뀌는 동안 공급 전력을 적분합니다. 정상 상태의 leakage에 해당하는 부분을 분리하고, 외부 load의 switching energy는 해당 library의 계산 기준에 맞게 처리해야 합니다. 그렇지 않으면 같은 load를 충전하는 데 쓴 에너지가 internal power와 net switching power 양쪽에 들어갈 수 있습니다. Leakage는 각 논리 상태를 유지한 채 따로 측정합니다. 앞의 공개 inverter 데이터에서도 internal power와 leakage 항목이 구분돼 있습니다.

</details>

## 다음 cell에는 어느 값을 넘겨야 할까?

처음의 Level 1 예제에서 입력 A가 올라가는 경우를 생각해 봅시다. 출력 Y에 이상적인 배선으로 두 번째 inverter를 연결합니다. 첫 번째 inverter의 입력 slew는 12 ps이고, 두 번째 inverter의 입력까지 포함한 Y의 전체 load는 5 fF로 유지합니다. 두 번째 inverter가 받는 입력은 어느 방향으로 바뀌며 slew는 얼마일까요?

<details markdown="1">
<summary>입력 slew 자리에 앞단의 propagation delay를 넣으면 안 되는 이유</summary>

같은 전압 기준을 적용하면 두 번째 입력은 **하강**하며 slew는 약 18.724 ps입니다. 전원 전압의 50%를 통과하는 시각은 첫 번째 입력보다 18.396 ps 늦습니다. 이제 두 번째 inverter에서 출력이 상승할 때의 표를 찾고, 그 출력에 연결된 load를 적용해야 합니다. 두 cell 사이에 배선 저항이 있다면 다음 입력에 도달하기까지 신호의 도착 시각과 slew가 모두 달라집니다.

</details>

이렇게 도착 시각과 slew를 차례로 구하면 경로 끝에 신호가 언제 도착하는지 알 수 있습니다. 그 시각이 너무 이르거나 늦지는 않은지 판단하려면 다음 회로가 언제 결과를 읽는지 알아야 합니다.
