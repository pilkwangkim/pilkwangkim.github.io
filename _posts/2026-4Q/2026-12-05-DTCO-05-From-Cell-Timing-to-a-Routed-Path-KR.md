---
title: "DTCO 05 - 데이터가 너무 일찍 도착해도 문제가 되는 이유"
description: "전압 파형으로 timing table을 만들고 register 사이에서 신호가 전달되는 시간을 구합니다. 배선을 마친 뒤 buffer를 추가하면 setup과 hold가 어떻게 달라질까요?"
date: 2026-12-05 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, liberty, spice, static-timing-analysis, openroad, rtl, buffering, gate-sizing, ispd-2027]
topic: dtco
math: true
lang: ko
translation_key: dtco-05
series: dtco-from-scratch
series_order: 5
dtco_id: "05"
dtco_units: ["14-Cell-Characterization","15-Static-Timing-Analysis","16-RTL-to-GDS","17-Timing-Optimization"]
image:
  path: /assets/img/posts/dtco/14-cover.png
  alt: "전원 전압 0.8 V, 입력 slew 12 ps, load 5 fF에서 입력과 출력이 0.4 V를 지나는 시각의 차이는 18.396 ps입니다."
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

300 ps마다 새 계산 결과를 저장해야 하는 회로가 있습니다. Inverter 하나를 지나는 데 18 ps가 걸린다면 주기를 이 시간으로 나눠서 inverter를 연달아 몇 개까지 연결할 수 있을지 어림잡을 수 있습니다. 다만 이렇게 계산하면 300 ps를 전부 gate에 쓸 수 있다고 보는 셈입니다. 실제로는 배선을 따라 신호가 이동하는 데도, 결과를 내보내고 저장하는 데도 시간이 걸립니다.

Inverter 하나에 걸리는 시간도 다시 따져 봅시다. 배선의 굵기와 재료, 신호를 받는 회로는 그대로 두고 배선 길이만 늘려도 충전할 전하량이 늘어납니다. **똑같은 inverter도 어디에 쓰느냐에 따라 delay가 18 ps일 수도, 26 ps일 수도 있습니다.**

앞단 gate에서 보낸 신호가 입력 A에 도착하면 inverter의 출력 Y가 바뀝니다. 이 신호는 배선을 따라 다음 gate로 전달됩니다. Y를 기준으로 두 구간을 나눠 봅시다. Y에서 기준 전압을 지나는 시각과 배선 끝에서 같은 전압을 지나는 시각을 각각 알고 싶습니다. Cell에서 기준 전압까지 걸린 시간에 배선의 Elmore moment를 그대로 더하면 서로 다른 기준으로 잰 시간을 합하게 됩니다.

먼저 배선 없이 Y에 capacitor 하나만 연결합니다. 입력 파형과 출력 load를 바꿔 가며 transient 시뮬레이션을 반복하고 결과를 정리해 두는 작업이 **cell characterization**입니다. 이렇게 해 두면 timing 분석을 할 때 똑같은 cell이 나올 때마다 transistor 방정식을 다시 풀지 않고 조건에 맞는 값을 찾아 쓸 수 있습니다.

입력 A가 올라가고 출력 Y가 내려가는 경우부터 봅시다. 아래는 ngspice 47로 대칭형 Level 1 inverter를 시뮬레이션한 결과입니다. 전원 전압은 0.8 V, 온도는 27 °C입니다. 입력은 50 ps부터 20 ps에 걸쳐 ground에서 전원 전압까지 올라갑니다. 출력 load는 5 fF입니다.

{% include dtco/notebook.html %}

## 전압 파형으로 timing table 만들기
{: #unit-14 }

{% include dtco/diagram.html unit="14" %}

### Delay와 slew 중 도착 시각에 더할 값은?

파형에 커서를 두 개 놓아 보세요. A가 0.4 V를 지나는 시각은 60 ps, Y가 0.4 V를 지나는 시각은 약 78.396 ps입니다. 두 시각의 차이인 18.396 ps가 **propagation delay**입니다. 처음에 전압이 안정돼 있고 다른 조건이 같다면 입력을 50 ps 늦춰도 두 커서가 함께 이동할 뿐 그 간격은 같습니다.

이번에는 커서 두 개를 **모두 A에** 놓습니다. 전원 전압의 20%에서 80%까지 올라가는 데 걸리는 시간을 여기서는 입력 **slew**로 정합니다. 따라서 $0.6\times20=12$ ps입니다. Y에서는 80%에서 20%까지 내려가는 시간을 재면 18.724 ps입니다. A에 신호가 도착한 시각에 더하는 건 propagation delay뿐입니다. Slew는 그 신호가 얼마나 가파르게 변하는지 나타냅니다. Y가 기준 전압을 지날 때는 이미 전압이 내려가고 있습니다. 그때부터 출력 전압이 내려가기 시작하는 게 아니죠.

20 ps에 걸쳐 올라가는 파형은 1편과 같습니다. 입력이 바뀌기 전에 50 ps를 기다렸을 뿐입니다. 표에서 **12 ps, 5 fF**를 찾으면 같은 하강 delay 18.3958 ps와 출력 slew 18.7235 ps가 나옵니다. 앞의 20 ps는 입력이 처음부터 끝까지 올라가는 시간이고, 12 ps는 그중 가운데 구간만 잰 시간입니다.

NAND에서는 어떻게 측정할까요? B를 high로 유지하면 A가 올라갈 때 Y가 방전됩니다. B를 low로 두면 A가 어떻게 바뀌든 Y는 high로 유지되니 측정할 delay가 없습니다. 어느 입력의 변화가 어느 출력의 변화로 이어질 수 있는지를 나타내는 게 **timing arc**입니다. Library에 해당 arc가 유효한 조건도 명시할 수 있습니다. 앞에서 본 NAND처럼 내부 node에 처음부터 쌓여 있던 전하량이 다르면 어느 입력이 바뀌었느냐에 따라 delay도 다를 수 있습니다.

Inverter의 **출력이 내려갈** 때는 NMOS가 전하를 빼냅니다. 반대로 Y가 low인 상태에서 A를 내리면 PMOS가 전하를 공급해 출력이 올라갑니다. 입력 slew와 load가 같아도 이 두 과정에 걸리는 시간은 다를 수 있습니다. 조합 논리 회로의 delay 표에서 rise와 fall은 **출력** 전압이 변하는 방향을 가리킵니다.

4편의 active-low 쓰기 요청에서는 enable을 high로 유지합니다. 요청을 보낼 때는 NAND의 `cell_fall`을, 해제할 때는 `cell_rise`를 읽습니다. 어떤 pin에 연결했는지도 확인하세요. Data 배선을 A에서 B로 옮겼다면 이제 B에서 시작하는 arc를 써야 합니다.

### Slew와 load를 따로 바꿔 가며 측정하는 이유

Load는 그대로 두고 입력 전압을 더 천천히 올려 봅시다. NMOS가 완전히 켜질 때까지 시간이 더 걸립니다. 출력이 내려가는 동안에도 PMOS가 계속 전류를 공급할 수 있습니다. 이번에는 입력 파형을 원래대로 돌려놓고 load만 늘립니다. 같은 전압에서 transistor에 흐르는 전류는 같더라도 Y에서 빼내야 할 전하량이 많아집니다. 앞단 회로가 결정하는 입력 파형과 뒷단의 gate와 배선이 결정하는 load가 각각 다른 이유로 delay에 영향을 줍니다.

공정 모델과 전원 전압, 온도를 정한 한 가지 조건을 **PVT corner**라고 합니다. 이 조건을 고정하고 출력이 하강할 때를 보면 **nonlinear delay model**(NLDM)은 다음 두 함수를 표로 저장합니다.

$$
\begin{aligned}
d&=f(s_{\rm in},C_{\rm load}),\\
s_{\rm out}&=g(s_{\rm in},C_{\rm load}).
\end{aligned}
$$

두 표의 쓰임새가 다릅니다. Delay $d$로는 Y가 기준 전압을 지나는 시각을 구합니다. 출력 slew $s_{\rm out}$은 그 전후로 Y가 얼마나 빠르게 변하는지 알려 줍니다. 다음 gate까지 배선이 이상적이고 slew를 재는 전압 기준도 같다면 이 값을 다음 gate의 입력 slew로 넣고 delay를 찾습니다.

**Liberty**는 이런 함수와 단위, 표의 각 축, 전압 측정 기준, pin과 동작 조건 등을 명시하는 library 형식입니다. NLDM 이외의 모델도 담을 수 있습니다. 아래 예에서는 입력 slew 일곱 가지와 출력에 연결한 capacitor 값 일곱 가지를 조합했습니다. 총 49회 시뮬레이션하는 동안 transistor parameter는 그대로 뒀습니다.

{% include dtco/diagram.html unit="14" panel="2" %}

### 표에 없는 값은 어떻게 구할까?

입력 slew가 15 ps이고 load가 6 fF일 때의 delay를 구해 봅시다. 두 값은 각각 12, 18 ps인 두 행과 5, 7 fF인 두 열의 한가운데 있습니다. 각 행에서 두 열 사이의 값을 보간한 뒤 두 행 사이를 다시 보간합니다. 이번에는 두 방향 모두 정중앙이므로 네 값에 똑같이 사분의 일씩 가중치를 주면 됩니다.

입력 slew가 12 ps인 행에서 18.3958과 23.5777 ps를 평균하면 20.98675 ps입니다. 18 ps인 행에서는 21.1207과 26.2986 ps의 평균이 23.70965 ps입니다. 두 결과의 평균은 22.3482 ps입니다. 위 그림에는 반올림한 값이 표시돼 있습니다.

먼저 표에 있는 조건인 12 ps, 5 fF로 맞춰 보세요. 한 점의 가중치만 최대가 됩니다. 이번에는 가운데인 15 ps, 6 fF로 옮겨 보세요. 네 점의 가중치가 각각 25%가 되면서 막대 길이도 같아집니다. 이제 입력 slew는 15 ps로 두고 load만 늘려 보세요. 두 점이 곡선을 따라 움직입니다. 이 gate에서 신호가 얼마나 늦어지는지, 다음 gate가 받을 신호는 얼마나 완만하게 바뀌는지 함께 확인할 수 있습니다.

{% include dtco/experiment.html lab="14" %}

테두리로 표시한 네 점의 한가운데에서 보간한 delay는 22.3482 ps입니다. 입력이 **처음부터 끝까지 올라가는 시간을 25 ps**로 두면 20%에서 80%까지 올라가는 데 15 ps가 걸립니다. 이 조건에서 load를 6 fF로 맞춰 시뮬레이션을 따로 돌려 보니 22.3472 ps가 나왔습니다. 출력 slew는 보간값이 22.5111 ps, 시뮬레이션 결과가 22.4682 ps입니다. 이 차이는 해당 조건에서 보간이 얼마나 정확한지를 알려 줍니다. 두 값이 완전히 일치하더라도 예제로 쓴 Level 1 모델이 실제로 만들어진 소자를 얼마나 잘 설명하는지는 알 수 없습니다.

입력 slew를 13.5 ps, load를 6.6 fF로 바꿔 보세요. Load는 5 fF에서 7 fF까지의 구간을 기준으로 80% 지점에 있습니다. 반면 입력 slew는 12 ps와 18 ps 사이에서 25% 지점에 불과합니다. 앞의 표에서 사각형으로 표시한 네 칸 중 오른쪽 위(12 ps, 7 fF)의 가중치가 60%로 가장 큽니다. 입력 slew와 load를 각각 비교했을 때 **둘 다** 이 점에 더 가깝기 때문입니다.

{% include dtco/diagram.html unit="14" panel="3" %}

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

<details markdown="1">
<summary>어떤 결과를 표에 넣을까? 측정값부터 확인하기</summary>

위 deck을 ngspice 47에서 그대로 실행합니다. 회로와 20 ps 입력 ramp, delay를 재는 기준 전압 0.4 V는 고정합니다. 두 번째 실행에서는 `Cload`만 5에서 7 fF로 바꿉니다. 아래는 초 단위로 측정한 값입니다.

| 측정값 (s) | 5 fF | 7 fF |
|:--|--:|--:|
| 입력 0.4 V | 6.00000e-11 | 6.00000e-11 |
| 출력 0.4 V | 7.83958e-11 | 8.35777e-11 |
| `tphl` | 1.83958e-11 | 2.35777e-11 |
| `tf` | 1.87235e-11 | 2.62129e-11 |

각 열에서 출력이 기준 전압을 지난 시각에서 입력이 지난 시각을 빼면 `tphl`입니다. 여기에 $10^{12}$을 곱하면 ps가 됩니다. 하강 delay 한도가 20 ps라면 18.3958 ps는 통과하고 23.5777 ps는 탈락합니다. 그래도 **두 값 모두 표에 넣습니다.** 두 경우 모두 정상적으로 측정한 값이기 때문입니다.

다시 5 fF로 돌리고 종료 시각만 550에서 70 ps로 바꿔 보세요. 출력이 아직 기준 전압을 지나지 않아 두 측정 모두 `out of interval`로 끝납니다. 이 경우에는 표를 비워 둡니다. 시뮬레이션 시간을 늘리고 전압이 지나는 방향까지 확인한 뒤 값을 넣습니다. 종료 시각을 550 ps로 복구하고 두 step 설정을 0.025 ps로 절반씩 줄여도 두 측정값은 표시된 자릿수까지 같습니다. 다음에는 전체 ramp를 25 ps로, load를 6 fF로 정해 표 사이에서 보간한 값도 확인해 보세요.

</details>

### 실제 library에서 delay와 slew 찾기

[SKY130 inverter 데이터](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/cells/inv/sky130_fd_sc_hd__inv_1__tt_025C_1v80.lib.json)에서 `cell_fall,del_1_7_7`을 찾아보세요. 두 축의 첫 값이 각각 0.01과 0.0005입니다. 무슨 뜻일까요?

[Liberty 공통 설정](https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_sc_hd/main/timing/sky130_fd_sc_hd__common.lib.json)을 보면 첫 축은 입력이 바뀌는 데 걸리는 시간이고 둘째 축은 출력 net 전체의 capacitance입니다. 단위는 각각 ns와 pF입니다. 따라서 첫 조건은 10 ps와 0.5 fF입니다. 그 자리에 적힌 0.0143656 ns는 delay가 14.3656 ps라는 뜻입니다. SKY130은 앞의 예와 cell, 전원 전압, 모델이 모두 다릅니다. 여기서 비교할 것은 두 공정의 속도가 아니라 두 표가 어떤 조건에서 측정한 값을 담고 있느냐입니다.

Inverter 데이터로 돌아가서 `pin,Y` 아래의 `timing`을 찾아보세요. `related_pin`은 A입니다. `negative_unate`는 입력이 바뀌어서 출력이 변할 때 그 방향이 입력과 반대라는 뜻입니다. A가 올라가는 경우라면 delay는 `cell_fall`에서, 출력 slew는 `fall_transition`에서 읽습니다. 출력 slew도 첫 행 첫 열을 보면 0.0078064 ns, 즉 7.8064 ps입니다. 공통 설정에서 delay를 재는 기준은 50%이고 slew는 20%와 80% 사이에서 잽니다.

A가 100 ps에 기준 전압을 지났다고 합시다. 위 조건이면 Y가 기준 전압을 지나는 시각은 114.3656 ps입니다. 배선이 이상적이라면 다음 cell의 입력 전압도 **같은 시각에 기준 전압을 지나면서 내려갑니다. 이때 slew는 7.8064 ps입니다.** Slew는 기준 전압 전후의 일정한 전압 구간을 지나는 데 걸린 시간이므로 도착 시각에 따로 더하지 않습니다.

<details markdown="1">
<summary>전체 load가 같은데 전류가 다르면 NLDM과 CCS에서는 어떻게 계산할까?</summary>

1 V step 전원에 400 Ω의 driver 저항과 200 Ω의 배선 저항을 차례로 연결합니다. Driver pin에는 20 fF, receiver에는 5 fF를 놓습니다. 두 capacitor의 위치를 바꿔도 합은 25 fF입니다. 그런데 5 ps에 driver가 공급하는 전류는 처음에 1.497 mA였고, 위치를 바꾸니 1.264 mA입니다. 배선 끝의 전압도 각각 0.336 V와 0.279 V입니다. 배선 저항을 지나서 충전할 양이 달라지면 양쪽 파형이 모두 달라집니다.

```python
import numpy as np

# kΩ, fF, ps, V. Node order: driver pin, receiver.
G = np.array([[7.5, -5.0], [-5.0, 5.0]])
for c in np.array([[20, 5], [5, 20]]):
    rate, q = np.linalg.eigh(G / np.sqrt(np.outer(c, c)))
    v = 1 - q @ ((q.T @ np.sqrt(c))*np.exp(-5*rate)) / np.sqrt(c)
    print(c, (1-v[0])/0.4, "mA", v[1], "V")
```

4편과 같은 선형 RC 방정식을 푼 결과입니다. 전체 capacitance와 입력 slew만 같게 넣으면 표에서 두 회로를 구별할 수 없습니다. 그렇다고 NLDM을 쓸 때 배선 RC를 무시하는 건 아닙니다. 배선 RC를 이용해 driver에서 본 **effective capacitance**를 추정하고 각 receiver까지 신호가 어떻게 전달되는지도 계산할 수 있습니다. [OpenSTA의 delay 계산 방식](https://github.com/The-OpenROAD-Project/OpenSTA#delay-calculation)이 한 예입니다.

**Composite Current Source**(CCS) 모델은 시간에 따른 driver 전류를 제공하므로 이 정보로 driver와 배선의 상호작용을 계산할 수 있습니다. 보통은 저장할 데이터와 계산량이 늘어납니다. 정확도가 얼마나 좋아지는지 알려면 두 회로 모두에서 각 pin의 기준 전압 통과 시각과 slew를 transistor 수준의 transient 시뮬레이션 결과와 비교해야 합니다. 위 RC 계산만으로는 그 차이를 알 수 없습니다. [Synopsys의 CCS 소개](https://news.synopsys.com/home?item=122791)를 참고하세요.

</details>

<details markdown="1">
<summary>출력이 내려갈 때 power table에 왜 음수가 들어갈까?</summary>

앞의 5 fF, 전체 ramp 20 ps 조건에서만 `.end` 앞에 다음 네 줄을 추가합니다. 첫 적분 구간은 Y가 내려갈 때, 두 번째는 올라갈 때입니다. 두 구간 모두 전압이 안정된 상태에서 시작해 다음 입력 변화 전에 끝납니다. Leakage가 크다면 논리 상태별로 정지 전류를 측정해 둡니다. 입력이 중간 전압을 지나는 시각을 전후로 각 상태에 해당하는 정지 전류를 빼고 적분합니다. 여기서는 leakage를 무시합니다.

```text
.measure tran qf INTEG i(Vdd) FROM=40p TO=270p
.measure tran qr INTEG i(Vdd) FROM=310p TO=540p
.measure tran ef PARAM='-0.8*qf - 1.6e-15'
.measure tran er PARAM='-0.8*qr - 1.6e-15'
```

ngspice 47에서 구한 전류 적분값은 차례로 −2.31574e-18과 −4.00231e-15 C입니다. 전원이 전하를 내보낼 때 전류의 부호가 음수이므로 각각 −0.8 V를 곱합니다. 전원이 공급한 에너지는 출력이 내려갈 때 약 0.00185 fJ, 올라갈 때 약 3.20185 fJ입니다. 합하면 2편에서 구한 한 주기의 에너지 3.20370 fJ가 나옵니다.

외부 load를 충전하는 데 든 $CV^2$을 두 번의 전압 변화에 절반씩 배분해 net switching 에너지로 잡습니다. 각 측정값에서 1.6 fJ씩 빼면 내부 에너지는 **−1.59815 fJ**와 **+1.60185 fJ**입니다. 출력이 내려갈 때 실제로 전원에서 공급한 에너지보다 더 큰 값을 뺐기 때문에 음수가 남습니다. 같은 방식으로 유효한 arc와 slew, load, PVT 조합마다 적분 구간을 조절해 표를 채웁니다. 전력을 추정할 때는 각 변화에 드는 에너지에 초당 발생 횟수를 곱합니다. 여기에 net switching 전력과 각 논리 상태에 머문 비율로 가중한 leakage 전력을 한 번씩 더합니다.

공개된 SKY130 파일에서 TT, 25 °C, 1.8 V 조건의 `pin,Y` → `internal_power`를 찾아보세요. `related_pin`은 A입니다. 10 ps, 0.5 fF에서 `fall_power,power_outputs_1`과 `rise_power,power_outputs_1`의 첫 값은 −0.0020153과 +0.0077341입니다. [OpenSTA에서 에너지 단위를 정할 때는](https://github.com/The-OpenROAD-Project/OpenSTA/blob/6e95d93a44f7c46bb572933f5e2f8a624135820b/liberty/LibertyReader.cc#L701-L706) 전압 단위의 제곱에 capacitance 단위를 곱합니다. 여기서는 1 V의 제곱에 1 pF를 곱하므로 1 pJ입니다. 따라서 두 변화에 든 내부 에너지의 합은 $-2.0153+7.7341=5.7188$ fJ입니다. 공통 설정에서 `switching_power_split_model`은 true입니다. A가 high일 때와 low일 때의 `leakage_power`는 별도로 기록하며 단위는 nW입니다.

</details>

### 다음 cell에는 어느 값을 넘겨야 할까?

처음의 Level 1 예제에서 입력 A가 올라가는 경우를 생각해 봅시다. 출력 Y에 이상적인 배선으로 두 번째 inverter를 연결합니다. 첫 번째 inverter의 입력 slew는 12 ps이고, 두 번째 inverter의 입력까지 포함한 Y의 전체 load는 5 fF로 유지합니다. 두 번째 inverter가 받는 입력은 어느 방향으로 바뀌며 slew는 얼마일까요?

<details markdown="1">
<summary>입력 slew 자리에 앞단의 propagation delay를 넣으면 안 되는 이유</summary>

같은 전압 기준을 적용하면 두 번째 입력은 **하강**하며 slew는 약 18.724 ps입니다. 전원 전압의 50%를 통과하는 시각은 첫 번째 입력보다 18.396 ps 늦습니다. 이제 두 번째 inverter에서 출력이 상승할 때의 표를 찾고, 그 출력에 연결된 load를 적용해야 합니다. 두 cell 사이에 배선 저항이 있다면 다음 입력에 도달하기까지 신호의 도착 시각과 slew가 모두 달라집니다.

</details>

이번에는 **15 ps, 6 fF** 조건을 pin별로 정리해 봅시다. A가 60 ps에 기준 전압을 지나고, 배선을 지나면서 도착 시각은 4 ps 늦어지고 slew는 26 ps로 늘어난다고 가정합니다.

| Pin | Increment (ps) | 도착 시각 (ps) | Slew (ps) |
|:--|--:|--:|--:|
| Inverter A ↑ | 입력 | 60 | 15 |
| Inverter Y ↓ | 22.3482 | 82.3482 | 22.5111 |
| 다음 입력 ↓ | 4 | **86.3482** | **26** |

도착 시각을 위에서 아래로 읽다가 마지막 행에서 오른쪽을 보세요. 다음 cell의 입력 도착 시각은 **86.3482 ps**이고 표의 입력 slew 자리에 넣을 값은 **26 ps**입니다. Slew는 어느 쪽도 도착 시각에 더하지 않습니다.

같은 방식으로 경로 끝에 신호가 도착할 시각을 구할 수 있습니다. 300 ps마다 새 결과를 저장할 수 있을지 판단하려면 언제부터 시간을 재고 언제까지 결과가 나와야 하는지도 알아야 합니다. 마감 시각만 생각하면 신호가 빨리 도착할수록 여유가 생깁니다. 그런데 받는 쪽은 같은 배선에서 이전 값을 읽어야 합니다. 그 값을 저장하기도 전에 새 신호가 도착하면 어떻게 될까요?

## 두 register 사이의 setup과 hold
{: #unit-15 }

이전 계산의 결과와 새로 계산할 결과를 구분해 봅시다. 받는 쪽에서 이전 결과를 저장하는 순간 보내는 쪽에서는 새 계산을 시작하고 싶습니다. 다음 차례가 오면 그때는 새 결과를 저장해야 합니다. **이전 값은 다 읽을 때까지 그대로 있어야 하고, 새 값은 다음에 읽을 때까지 준비돼야 합니다.** 전송이 빠르기만 해서는 안 되는 이유입니다.

값을 읽을 시점을 알려 주는 신호가 **clock**입니다. 전압이 low와 high를 반복합니다. 여기서는 low에서 high로 바뀌는 순간, 즉 rising edge마다 값을 읽습니다. 한 rising edge에서 다음 rising edge까지의 시간이 주기입니다. 지금은 300 ps입니다.

**Flip-flop**은 한 bit를 저장하는 회로입니다. 아래 D flip-flop(**DFF**)에서 D는 데이터 입력이고 Q는 저장한 값을 내보내는 출력입니다. Clock이 상승할 때 읽은 값이 Q에 나타나기까지 걸리는 시간이 **clock-to-Q delay**입니다. DFF 하나가 한 bit짜리 register입니다. 같은 clock을 받는 DFF 여러 개를 나란히 놓으면 여러 bit를 한꺼번에 저장할 수 있습니다. 계산 단계 사이에 이렇게 register를 두면 앞 단계에서 새 데이터를 처리하는 동안 다음 단계에서는 이전 데이터를 처리할 수 있습니다. 이런 구조를 **pipeline**이라고 합니다.

데이터를 보내는 쪽을 **launch register**, 받는 쪽을 **capture register**라고 합니다. 신호는 보내는 쪽의 Q에서 출발해 gate와 배선을 거쳐 받는 쪽의 D까지 전달됩니다. 중간에 있는 gate에는 값을 저장하는 기능이 없습니다. 그래서 Q의 변화가 다음 clock edge를 기다리지 않고 D까지 전달될 수 있습니다. 두 register가 받는 clock은 같은 곳에서 출발하지만 서로 다른 gate와 배선을 거쳐 도착하므로 도착 시각까지 같을 필요는 없습니다.

{% include dtco/diagram.html unit="15" %}

### 받는 쪽의 D는 언제부터 언제까지 바뀌어도 될까?

데이터를 내보내는 쪽에 clock edge가 도착한 순간을 시간의 원점으로 정합니다. 같은 clock edge가 데이터를 받는 register에는 20 ps 뒤에 도착한다고 합시다. 받는 쪽의 clock 도착 시각에서 보내는 쪽의 도착 시각을 뺀 차이가 **clock skew** $s$입니다. 따라서 받는 쪽에는 이번 edge가 20 ps에, 다음 edge가 320 ps에 도착합니다.

{% include dtco/diagram.html unit="15" panel="2" %}

우선 받는 쪽만 봅시다. Register에 low가 저장돼 있고, clock이 올라가는 20 ps에는 D도 아직 low입니다. 이후 140 ps에 D가 high로 올라가 그대로 유지됩니다. 그렇다고 140 ps에 Q까지 high로 바뀌지는 않습니다. Register가 320 ps에 high를 읽고, clock-to-Q delay가 40 ps라면 360 ps에 Q가 high로 바뀝니다. 만약 D가 바뀌는 즉시 Q도 바뀐다면 다음 clock을 기다리지 않고 새 데이터가 여러 단계를 한꺼번에 통과할 수 있습니다.

이 그림에서는 register가 어느 값을 저장해야 할지 분명합니다. 실제 회로에서는 내부 전압이 한쪽으로 정해지기까지 시간이 필요합니다. 입력을 읽는 순간과 D가 바뀌는 순간이 너무 가까우면 내부 전압이 잠시 두 논리값 사이에 머물 수 있습니다. 이런 상태를 **metastability**라고 합니다. 의도와 다른 bit를 저장할 수도 있습니다. Timing 조건을 위반했다는 건 동작을 보장할 수 없다는 뜻이지 매번 오류가 난다는 뜻은 아닙니다.

20 ps에 도착한 edge에서는 아직 이전 값을 읽어야 합니다. 이때부터 20 ps 동안 입력 D가 바뀌면 안 된다고 합시다. 이 시간이 **hold time**입니다. 따라서 40 ps가 되기 전에는 새 데이터 때문에 D가 흔들려서는 안 됩니다. 여기에 timing 오차에 대비해 5 ps의 여유를 더 두면 D가 바뀌어도 되는 가장 이른 시각은 45 ps입니다.

320 ps에 도착하는 다음 edge에서는 새 결과를 읽어야 합니다. Edge가 오기 35 ps 전부터 D가 안정돼 있어야 한다고 합시다. 이 시간이 **setup time**입니다. 여기에 오차를 고려해 10 ps를 더 확보하면 늦어도 275 ps까지는 새 결과가 확정돼야 합니다. Setup과 hold는 D에서 지켜야 하는 조건이지 논리 회로에 추가로 생기는 delay가 아닙니다. [Sequential logic이 입력을 읽는 원리](https://computationstructures.org/notes/sequential_logic/notes.html)를 보면 clock edge 직전에 입력이 변할 때 어떤 문제가 생기는지 알 수 있습니다.

여유 시간을 따로 둔 건 두 clock edge의 상대적인 시각이 예상과 다를 수 있기 때문입니다. 예를 들어 다음에 값을 읽을 시각이 예상보다 이르면 새 값을 계산할 시간이 부족해집니다. 반대로 이번에 값을 읽을 시각이 예상보다 늦으면 이전 값을 읽기 전에 입력이 바뀔 수 있습니다.

우선 D가 한 번만 바뀐다고 합시다. 140 ps에 바뀌면 두 조건을 모두 만족합니다. 40 ps에 바뀌면 이전 값을 읽은 뒤에 확보하기로 한 시간이 부족합니다. 295 ps에 새 값이 정해지면 다음 edge인 320 ps보다는 이르지만 이미 마감 시각을 넘겼습니다.

여러 gate를 거치는 동안 D가 몇 번 바뀌었다가 최종값으로 정해질 수도 있습니다. **45 ps부터 275 ps까지**는 D가 일정해야 하는 구간이 아니라 바뀌어도 되는 구간입니다. 그러니 이전 값이 처음 달라지는 시각은 왼쪽 경계와, 새 값이 최종적으로 정해지는 시각은 오른쪽 경계와 비교해야 합니다.

### 신호가 가장 빨리 도착하는 경로와 가장 늦게 도착하는 경로

두 경로 A와 B가 서로 다른 gate를 지나 마지막에 공통 gate를 거쳐 D까지 이어진다고 합시다. 다른 입력들의 값을 잘 골랐을 때 이 경로를 따라 신호 변화가 끝까지 전달될 수 있으면 **sensitizable path**라고 합니다. 예를 들어 NAND의 한쪽 입력이 high로 고정돼 있으면 다른 입력의 변화를 반전해 출력합니다. 반면 한쪽 입력을 low로 고정하면 다른 입력이 아무리 바뀌어도 출력은 그대로입니다.

경로별로 아래와 같이 시간이 걸린다고 가정합니다. Gate에서는 해당 load와 slew에서 기준 전압을 통과하는 시각의 차이를 구해 더합니다. 배선에서는 양쪽 pin이 기준 전압을 지나는 시각의 차이를 더합니다. 앞에서 inverter 하나로 측정한 값과는 별개로 정한 예입니다.

| 구간 | A가 가장 늦을 때 | B가 가장 빠를 때 |
|:--|--:|--:|
| 보내는 쪽 clock에서 Q까지 | 60 ps | 20 ps |
| Gate | 220 ps | 15 ps |
| 배선 | 15 ps | 5 ps |
| D에 도착한 시각 | 295 ps | 40 ps |

B에서 가장 빠른 변화는 $20+15+5=40$ ps 만에 전달됩니다. 반대로 A에서 가장 늦을 때는 $60+220+15=295$ ps가 걸립니다. 둘 다 보내는 쪽에 clock edge가 도착한 순간부터 잰 시간입니다. 두 경우가 동시에 일어날 필요는 없습니다. Hold를 확인할 때는 짧은 pulse라도 입력이 처음 바뀔 수 있는 시각이 중요합니다. Setup을 확인할 때는 최종 결과가 안정되는 시각이 중요합니다. B가 항상 40 ps, A가 항상 295 ps 걸린다는 뜻은 아닙니다.

{% include dtco/diagram.html unit="15" panel="3" %}

보내는 쪽에 clock edge가 도착한 순간을 기준으로 D에 신호가 가장 늦게 도착하는 시각을 $A_{\rm late}$, 가장 일찍 도착하는 시각을 $A_{\rm early}$라고 하겠습니다. Setup을 만족하려면 가장 늦은 신호도 **마감 시각까지** 도착해야 합니다. Hold를 만족하려면 가장 이른 신호도 **이전 값을 보호하는 동안**에는 도착하면 안 됩니다. 각 한계까지 남는 시간이 **slack**입니다. 한 주기 안에 데이터를 전달하고 skew는 일정하다고 합시다. 주기를 $T$, setup과 hold에 추가로 확보할 시간을 각각 양수 $U_s,U_h$로 두면 두 조건의 slack은 다음과 같습니다.

$$
\begin{aligned}
S_{\rm setup}&=T+s-t_{\rm setup}-U_s-A_{\rm late},\\
S_{\rm hold}&=A_{\rm early}-(s+t_{\rm hold}+U_h).
\end{aligned}
$$

여유가 있으면 두 식 모두 양수가 됩니다. 지금은 setup slack이 $275-295=-20$ ps, hold slack이 $40-45=-5$ ps입니다. [Setup과 hold 보고서](https://docs.amd.com/r/2024.2-English/ug906-vivado-design-analysis/Timing-Path-Summary-Header-Information)에서 두 시각을 빼는 순서가 서로 반대인 이유입니다.

주기를 320 ps로 늘려 보세요. 오른쪽 경계가 가장 늦은 신호의 도착 시각과 일치하면서 setup은 간신히 통과합니다. 왼쪽 경계와 두 신호의 도착 시각은 그대로라서 hold는 여전히 실패합니다. 다음에 데이터를 읽는 시각을 늦춰도 **이번** edge에서 읽을 이전 값은 보호할 수 없습니다.

{% include dtco/experiment.html lab="15" %}

처음 주기로 돌아가서 skew만 20 ps에서 10 ps로 바꿔 보세요. 이번에는 양쪽 경계가 함께 움직입니다. 받는 쪽 register가 이번 값을 더 일찍 읽으면서 hold 위반은 사라집니다. 하지만 다음 값을 읽는 시각도 그만큼 빨라져서 setup slack은 −20 ps에서 −30 ps로 더 나빠집니다.

주기를 그대로 두면 skew를 어떻게 바꿔도 두 조건을 동시에 만족할 수 없습니다. 가장 빠른 신호와 가장 늦은 신호가 도착하는 시각의 차이는 255 ps입니다. 그런데 D가 바뀌어도 되는 시간은 230 ps뿐입니다. Skew를 바꾸면 이 구간이 통째로 이동할 뿐 길어지지 않습니다. 주기를 늘리거나, 두 신호의 도착 시각 차이가 줄도록 회로를 바꿔야 합니다.

### 모든 입력을 시뮬레이션하지 않고 가장 늦은 경로를 찾으려면?

회로도에서 각 pin 옆에 신호가 도착한 시각을 적어 봅시다. Cell 안에서 timing arc를 따라가거나 두 cell 사이의 배선을 따라갈 때마다 그 구간의 delay를 더합니다. 이렇게 보면 회로도는 pin이 점이고 신호가 전달될 수 있는 방향으로 점들을 이은 그래프가 됩니다.

**Static timing analysis**(STA)에서는 이 그래프를 따라 도착 시각을 계산합니다. 여러 경로가 만나는 곳에서는 setup을 확인할 때 가장 늦은 시각을, hold를 확인할 때 가장 이른 시각을 남깁니다. 상승 신호와 하강 신호는 구분해서 계산합니다. 앞단에서 구한 출력 slew는 다음 단계의 delay를 찾는 데 씁니다. 각 구간에서 가장 불리한 조건이 하나의 입력 조합에서 동시에 나타날 수 있는지까지 일일이 확인하지 않으므로 실제보다 여유가 적다고 판단할 수도 있습니다.

가장 늦은 도착 시각을 계산하는 예를 들어 보죠. 한 gate의 두 입력에 신호가 각각 90 ps와 110 ps에 도착합니다. 각 입력에서 같은 방향의 출력 변화가 일어나기까지 걸리는 시간은 각각 45 ps와 15 ps입니다. 두 경로로 계산한 출력의 도착 시각은 135 ps와 125 ps입니다. **입력이 더 늦게 도착하는 쪽**만 남겼다면 정작 **출력이 더 늦게 바뀌는 쪽**을 놓쳤겠죠. 그래서 STA에서는 각 경로의 시간을 더한 뒤 비교합니다. 두 경로로 각각 신호가 전달될 수 있다고 가정했지만, 두 신호가 동시에 바뀔 필요는 없습니다.

이번에는 timing을 검사할 지점인 **endpoint**에서 출발해 거꾸로 계산해 봅시다. 지금은 받는 쪽 register의 D가 endpoint입니다. 마지막 배선에 15 ps가 걸리고 D는 275 ps까지 안정돼야 한다면 driver의 출력은 260 ps까지 안정돼야 합니다. Driver 하나가 여러 receiver에 신호를 보낼 때는 그중 가장 이른 마감 시각을 지켜야 합니다. Timing report에서 신호를 따라가며 구한 시각이 **arrival time**이고, 지켜야 할 조건에서 거꾸로 계산한 시각이 **required time**입니다.

Setup 분석에서 여유가 가장 적은 경로를 **critical path**라고 합니다. 데이터가 도착하는 세 지점의 setup slack이 −20, −7, +40 ps라면 가장 큰 위반을 나타내는 worst negative slack(WNS)은 −20 ps이고, 음수인 slack을 더한 total negative slack(TNS)은 −27 ps입니다. 이때 한 지점에 도착하는 모든 경로를 더하지 않고 각 지점에서 가장 나쁜 값만 한 번씩 셉니다. Ring oscillator가 빨라져도 긴 배선이 있는 경로가 여전히 속도를 제한하거나 다른 경로가 새로 critical path가 되면 block의 동작 주파수는 별로 높아지지 않을 수 있습니다.

그렇다면 clock 주기는 누가 정할까요? Library에는 cell이 각 조건에서 어떻게 동작하는지가 나옵니다. **회로가 언제까지 계산을 마쳐야 하는지**는 설계자가 정합니다. 이런 timing 조건을 지정할 때 흔히 **SDC** 명령을 씁니다.

<details markdown="1">
<summary>설계자가 정하는 조건과 library가 제공하는 값</summary>

시간 단위가 ns이고 최상위 clock 입력의 이름이 `clk`라면 `create_clock -period 0.300 [get_ports clk]`로 주기를 300 ps로 정합니다. Clock uncertainty, 외부 입출력의 timing, 기존 clock에서 파생된 clock, 예외로 처리할 경로 등은 별도로 지정합니다. **False path**로 지정한 경로는 지정된 검사에서 제외합니다. 서로 동시에 켜질 수 없는 동작 모드처럼 기능상 근거가 있어야 합니다. Slack이 음수라는 이유로 예외를 두면 안 됩니다. [OpenSTA 예제](https://github.com/The-OpenROAD-Project/OpenSTA/blob/master/doc/Examples.md)에서 조건과 library, 배선 정보를 어떻게 함께 불러오는지 볼 수 있습니다.

Flip-flop library에는 setup과 hold 조건이 들어 있습니다. 데이터와 clock의 slew에 따라 값이 달라지기도 합니다. 비동기 reset을 해제할 때처럼 clock과 무관하게 바뀔 수 있는 제어 신호는 **recovery**와 **removal**이라는 조건으로 clock edge 전후에 신호가 안정적인지 확인합니다. Clock 간의 관계가 다르면 비교할 edge의 조합도 달라집니다. 앞에서처럼 같은 edge를 기준으로 hold를 계산한 것은 지금 예제의 조건에 맞춘 것입니다. [AMD의 hold와 removal 예제](https://docs.amd.com/r/2024.1-English/ug906-vivado-design-analysis/Hold/Removal-Relationship)를 참고하세요.

PVT corner로 기본 동작 조건을 정해도 같은 chip 안에서 경로별로 특성이 달라질 수 있습니다. 이 차이를 고려하는 것이 **on-chip variation**(OCV) 분석입니다. 간단한 방법은 빠른 경우와 느린 경우에 delay에 곱하는 계수를 다르게 두는 것입니다. Advanced OCV에서는 경로에 포함된 논리 단계 수나 거리에 따라 이 계수를 달리 적용할 수 있습니다. Parametric OCV에서는 편차의 통계 정보를 활용합니다. [Liberty Variation Format](https://news.synopsys.com/2014-09-30-Synopsys-Announces-New-Additions-to-Liberty-to-Significantly-Speed-up-Timing-Closure)은 이런 정보를 전달하는 형식입니다. Skew 하나와 두 가지 여유 시간만으로는 이런 편차까지 고려한 clock 분석을 대신할 수 없습니다.

Level 1 모델에서 변수 하나만 바꿔 봅시다. 3편처럼 NMOS의 KP를 200에서 250 µA/V²로 올립니다. 12 ps, 5 fF에서 같은 arc를 ngspice 47로 다시 측정하면 하강 delay는 18.3958에서 15.8026 ps로, 출력 slew는 18.7235에서 14.9970 ps로 줄어듭니다. 늦은 경로에서 이 delay만 바뀐다면 setup slack은 −20에서 −17.4068 ps로 늘어납니다. 경로 전체를 다시 계산할 때는 바뀐 slew도 다음 단에 넘겨야 합니다. KP를 이렇게 바꾼 건 영향을 알아보기 위해서입니다. 이 값이 나올 확률까지 정한 건 아닙니다. 실제 편차를 예측하려면 소자 간 상관관계를 유지한 공정 표본마다 같은 arc를 측정하고, 그 통계량이나 corner별 특성을 timing 분석에 반영해야 합니다.

</details>

### Clock이 도착하는 시각을 조정하면 두 문제를 해결할 수 있을까?

데이터가 도착하는 두 시각은 그대로 둡니다. Skew는 0에서 40 ps 사이에서 정수 ps 단위로 고를 수 있습니다. 두 조건을 모두 만족하는 가장 짧은 주기는 얼마일까요?

<details markdown="1">
<summary>Hold 조건에서 skew의 상한부터 구하기</summary>

Hold를 만족하려면 $s\le40-20-5=15$ ps여야 합니다. Setup 조건은 $T+s\ge295+35+10=340$ ps입니다. Skew를 허용 범위에서 가장 큰 15 ps로 택하면 최소 주기는 325 ps, 주파수는 약 3.08 GHz입니다.

```python
def slack(period, skew):
    setup = period + skew - 35 - 10 - 295
    hold = 40 - (skew + 20 + 5)
    return setup, hold

assert slack(300, 20) == (-20, -5)
solutions = [(t, s) for t in range(250, 401) for s in range(41)
             if min(slack(t, s)) >= 0]
period, skew = min(solutions)
print(period, skew, 1000/period, "GHz")
assert (period, skew) == (325, 15)
```

지금 계산은 두 register 사이만 따로 본 결과입니다. 데이터를 받는 register가 다음 경로에서는 데이터를 내보낼 수도 있습니다. 이 register의 clock을 늦추면 다음 경로의 setup 여유가 줄어들 수 있습니다. 실제 clock tree에서는 한 경로의 skew만 독립적으로 정하기 어렵습니다.

</details>

Skew를 자유롭게 골라도 두 조건을 모두 만족하는 최소 주기는 300 ps보다 깁니다. 원래 목표를 지키려면 회로를 바꿔야 합니다. 어디를 고쳐야 할지 알려면 어느 gate에서, 어느 배선에서 시간이 얼마나 걸렸는지부터 파악해야 합니다. 논리식만으로는 gate의 위치도 배선 길이도 load도 알 수 없습니다.

## 회로를 배치하고 배선을 연결하면 달라지는 것들
{: #unit-16 }

앞의 표에서는 느린 경로의 배선에 15 ps가 걸린다고 가정했습니다. 실제 timing 분석에서는 이 값을 어디서 구할까요? 배선 정보를 어디서 얻는지 확인하기 위해 register 하나만 있는 별도의 예를 들어 봅시다. Clock이 상승하는 순간 입력 두 개가 모두 high이면 high를, 아니면 low를 저장합니다. Verilog로는 아래처럼 쓸 수 있습니다.

```verilog
module sample(input wire clk, a, b, output reg q);
  always @(posedge clk) q <= a & b;
endmodule
```

이렇게 어떤 값을 언제 저장할지 표현하는 설계 방식을 **register-transfer level**(RTL)이라고 합니다. AND를 어떤 gate로 구현할지, 각 gate를 어디에 놓을지, 데이터와 clock이 얼마나 긴 배선을 거쳐 register에 도달할지는 코드에 없습니다.

`posedge clk`는 clock이 low에서 high로 바뀌는 순간을 뜻합니다. `a & b`는 한 bit씩인 두 입력의 AND를 계산합니다. 여기서 `<=`는 대소 비교가 아니라 **nonblocking assignment**입니다. Simulator는 clock edge에서 오른쪽 식을 먼저 계산해 두고, 같은 시뮬레이션 시각 안에서 나중에 왼쪽 값을 갱신합니다. 그래야 여러 register가 갱신 전의 값을 동시에 읽을 수 있습니다. 이 기호로 실제 회로의 clock-to-Q delay까지 지정하는 건 아닙니다.

Clock이 올라갈 때 a는 high, b는 low라면 low가 저장됩니다. 그다음 a는 그대로 두고 b를 high로 바꿔 보세요. AND를 계산하면 이제 high지만 q는 다음 rising edge까지 바뀌지 않습니다. 이 예에는 reset이나 초기값이 없어서 처음으로 값을 제대로 읽기 전까지는 q에 무엇이 들어 있을지 알 수 없습니다.

{% include dtco/diagram.html unit="16" %}

### 논리식에는 배선 길이가 없습니다

**Logic synthesis**는 주어진 연산을 수행할 논리 회로를 구성하고 다듬는 과정입니다. 이때 실제 library의 cell을 골라 회로를 구현하는 작업을 **technology mapping**이라고 합니다. NAND는 AND의 결과를 반전하므로 그 뒤에 inverter를 붙이면 다시 AND가 됩니다. Library에 적절한 AND cell이 있다면 하나만 써도 됩니다. 어느 쪽이든 결과는 flip-flop의 D에 연결합니다. 같은 cell을 여러 번 가져다 쓸 때 각각을 instance라고 합니다. **Netlist**에는 각 instance의 이름과 pin 사이의 연결 관계가 기록됩니다.

NAND에 U1, inverter에 U2라는 이름을 붙이겠습니다. U1/Y는 U1의 Y pin을 뜻합니다. 두 입력이 모두 high이면 신호가 안정된 뒤 U1/Y는 low입니다. 이 값이 U2/A로 전달돼 U2/Y는 high가 됩니다. 이번에는 U2를 register에 더 가깝게 옮겨 봅시다. U2의 출력 배선은 짧아지지만 U1/Y에서 U2/A로 오는 배선은 길어질 수 있습니다. 마지막 구간을 빨리 통과해도 정작 U2까지 신호가 오는 데 더 오래 걸린다면 어떨까요?

영향을 받는 곳을 앞단부터 짚어 봅시다. U1의 출력 배선이 길어지면 대개 U1에 연결된 capacitance도 커집니다. 따라서 표에서 찾는 U1의 delay와 출력 slew가 달라집니다. 신호가 배선을 지나 U2까지 오는 동안 파형이 또 변합니다. U2에서는 입력이 더 천천히 바뀌어서 delay가 늘어날 수 있지만, 반대로 출력 load가 작아져서 delay가 줄어들 수도 있습니다. Cell 하나를 옮겼는데 표의 **두 축**에 해당하는 조건이 모두 바뀐 겁니다. U2 앞뒤의 배선 길이가 각각 얼마나 바뀌었는지 알아도 도착 시각이 얼마나 달라질지 바로 알 수는 없습니다.

**Process design kit**(PDK)에는 해당 공정의 모델, 층 정보, 설계 규칙 등이 들어 있습니다. 실제로 쓸 회로는 standard-cell library가 제공합니다. 각각의 파일에서 같은 이름이 같은 대상을 가리켜야 합니다. 예를 들어 U1이라는 instance에 특정 NAND를 썼다면 netlist의 Y는 Liberty의 timing 정보와 LEF의 pin 도형에서도 같은 출력이어야 합니다. 제약 조건 파일인 SDC에 clock과 그 밖의 timing 조건을 지정하면 합성 도구는 면적이 크더라도 빠른 cell을 써야 할지 판단할 수 있습니다.

### 거리는 언제부터 중요해질까?

**Floorplan**을 정할 때는 cell을 놓을 core의 경계와 메모리 같은 대형 block의 위치, 외부 pin의 위치, cell을 줄지어 놓을 수 있는 영역을 정합니다. 각 줄에 전원도 공급해야 합니다. **Placement** 단계에서는 배선 거리와 timing, 특정 구역에 cell이 얼마나 몰리는지를 고려해 대략적인 위치를 잡습니다. 이어서 legalization을 통해 허용된 site에 cell이 서로 겹치지 않게 배치합니다. 서로 연결된 cell은 가까이 있을수록 좋겠지만 한곳에 pin이 너무 많이 모이면 배선할 공간이 모자랍니다.

**Clock tree synthesis**(CTS)는 clock을 여러 곳에 전달할 수 있도록 분기와 driver를 구성하는 작업입니다. Verilog에서 이름이 `clk` 하나여도 실제로 그 신호를 받아야 하는 register 수천 개를 한자리에 놓을 수는 없습니다. 두 register로 이어지는 clock 경로의 delay 차이가 바로 두 register 사이의 clock skew입니다. 이제 모든 곳에 clock이 동시에 도착한다고 가정하는 대신 실제로 구성한 경로의 delay를 반영해 timing을 검사할 수 있습니다.

{% include dtco/diagram.html unit="16" panel="2" %}

[Global routing](https://openroad.readthedocs.io/en/latest/main/openroad/grt/README.html)은 각 구역에 배선이 얼마나 들어가는지 고려해 대략적인 경로를 정합니다. [Detailed routing](https://openroad.readthedocs.io/en/latest/main/openroad/drt/README.html)에서는 실제로 쓸 track과 via를 선택하고 pin까지 연결합니다. 구역 전체로는 여유가 있어도 특정 pin에 규칙을 지키면서 연결할 방법이 없을 수 있습니다.

U2를 register 쪽으로 한 칸 옮겨 봅시다. 입력 쪽 거리는 2칸에서 3칸으로 늘고 출력 쪽은 5칸에서 4칸으로 줄면 합은 여전히 7칸입니다. 옮길 자리에 이미 다른 cell이 있으면 이 안은 제외합니다. 새로 입력 배선이 지나갈 구간에 빈 track이 없다면 출력 배선이 짧아진 것만 보지 말고 얼마나 우회해야 하는지부터 따져야 합니다. 배치와 배선이 가능하다면 달라진 load와 실제 clock tree를 반영해 timing을 다시 계산합니다. 가장 빡빡한 조건에 여유가 생기면서 hold나 배선에 새 문제가 없을 때만 U2를 옮깁니다.

### Cell 면적을 줄여도 block 크기는 그대로일 수 있습니다

새 library를 쓰니 cell 면적의 합이 10% 줄었다고 합시다. 이제 block 전체도 줄이면 일부 배선은 더 짧아질 겁니다. 그런데 배선을 나란히 놓을 자리는 충분할까요?

Cell과 배선이 들어가는 core에 위에서 아래까지 세로선을 하나 그어 보세요. 선의 양쪽을 연결하는 net이라면 적어도 한 번은 이 선을 지나야 합니다. 수평 배선에 한 층만 쓰고 서로 다른 배선이 각각 track 하나씩을 차지하며 외곽을 돌아갈 수 없다고 하겠습니다. Track 두 개는 다른 용도로 비워 둡니다. 계산하기 쉽게 pitch를 2 µm로 크게 잡습니다. 한 변의 길이가 $H$인 정사각형 core에서 한 pitch가 온전히 들어가는 칸만 세면 이 선을 지날 수 있는 track은 $\lfloor H/2\rfloor-2$개입니다. $H$는 µm 단위로 넣습니다.

여기서는 배치한 cell의 전체 면적을 정사각형 core 면적으로 나눈 비율을 **utilization**이라고 하겠습니다. 위치가 고정된 macro는 없습니다. Cell의 면적 합이 960 µm²이고 utilization이 60%라면 core 면적은 1,600 µm², 한 변은 40 µm입니다. 쓸 수 있는 track이 열여덟 개이므로 서로 다른 net 열일곱 개가 지날 자리는 있습니다.

Cell 면적이 같을 때 목표 utilization을 낮추면 core가 커집니다. Cell의 면적 합을 목표 utilization으로 나누면 core 면적이 나오고, 정사각형이므로 그 제곱근이 한 변의 길이입니다. 여기까지는 값을 조금씩 바꾸면 결과도 조금씩 달라집니다. 그런데 한 변의 길이를 pitch로 나눈 다음에는 소수점 아래를 버려야 합니다. 남는 공간이 track 하나를 더 넣을 만큼 커져야 비로소 배선 하나를 더 놓을 수 있습니다.

Cell 면적을 864 µm²로 줄여 봅시다. Utilization을 유지하면 core 면적은 1,440 µm²이고 한 변은 약 37.95 µm입니다. 이제 track이 열여섯 개밖에 남지 않습니다. Cell은 모두 들어가는데 열일곱 번째 배선이 지나갈 곳이 없습니다.

열일곱 개 net을 연결해 보세요. Cell 면적은 10% 줄인 상태로 유지하고 utilization을 60%에서 59%로 낮춥니다. 세로선을 지나는 track이 하나 더 생기는지 보세요. Cell은 그대로인데 core가 조금 커지면서 배선 하나가 더 들어갑니다. 이번에는 필요한 신호를 열여덟 개로 늘려 보세요. 원래보다 core 한 변의 길이를 얼마나 줄일 수 있을까요?

{% include dtco/experiment.html lab="16" %}

Utilization이 59%이면 한 변이 약 38.27 µm입니다. 열일곱 번째 배선을 놓을 자리는 다시 생겼지만 열여덟 번째 배선은 여전히 들어가지 않습니다. 지금 가정한 조건에서는 track이 부족하면 배선이 불가능합니다. 반대로 track이 충분해도 모든 pin에 연결할 수 있다는 보장은 없습니다. 실제 설계에서는 양쪽 끝의 cell을 옮기거나 다른 층을 더 쓰거나 가로세로 비율을 바꾸거나 막혀 있던 track을 비워 볼 수 있습니다.

<details markdown="1">
<summary>Cell에서 아낀 10% 중 core에서도 줄일 수 있는 면적은?</summary>

신호용 열일곱 개와 비워 둔 두 개를 합치면 한 변의 길이가 적어도 38 µm여야 합니다. 이 단면의 배선 수와 최대 utilization 60%를 모두 만족하는 가장 작은 정사각형의 면적은 1,444 µm²입니다. Cell 면적을 10% 줄여도 이 경우 core에서 줄일 수 있는 면적은 최대 9.75%입니다. 신호가 하나 더 늘어 열여덟 개가 되면 최소 면적이 원래의 1,600 µm²로 돌아갑니다.

```python
from math import floor, sqrt

def capacity(area, utilization):
    side = sqrt(area/utilization)
    return floor(side/2) - 2

def minimum_square(area, demand, max_utilization=0.60):
    return max(area/max_utilization, (2*(demand+2))**2)

assert capacity(960, 0.60) == 18
assert capacity(864, 0.60) == 16
for demand in (17, 18):
    core = minimum_square(864, demand)
    print(demand, core, 100*(1-core/1600))
assert minimum_square(864, 18) == 1600
```

</details>

### 배선 한 가닥을 timing report까지 따라가 보면

U1/Y와 U2/A 사이의 배선을 다시 봅시다. Netlist를 읽으면 두 pin을 연결해야 한다는 건 알 수 있지만, 배선이 어디를 돌아가는지는 알 수 없습니다. **DEF** 파일에는 cell의 위치와 실제 배선 경로, 어느 지점에서 다른 층으로 옮겨 갔는지까지 기록할 수 있습니다. 배선이 돌아가면서 신호가 얼마나 늦어지는지 알려면 각 구간과 via의 저항, capacitance도 필요합니다.

Layout 도형과 공정 정보로 이런 parasitic 성분을 계산하는 작업이 **extraction**입니다. 이렇게 구한 저항과 capacitor가 각 net에 어떻게 연결돼 있는지 **SPEF** 파일에 기록합니다. 이제 timing 분석 도구는 U1/Y에서 출발한 신호가 U2/A에 도착할 때까지 파형이 어떻게 변하는지 계산할 수 있습니다. Cell 내부의 전체 layout과 최상위 배선 등을 합친 도형은 흔히 **GDSII**로 저장합니다.

Pin마다 **이 성분을 이미 어느 모델에 넣었는지** 확인하세요. Cell 내부의 drain contact를 포함해 Liberty arc를 측정했다면 같은 저항을 외부 net에 또 넣지 않습니다. Receiver의 입력 capacitance도 library에서 가져오는지, 배선에서 추출한 값에 포함됐는지 확인하고 한 번만 반영합니다.

최종 layout을 확인할 때 서로 다른 두 가지 검사가 필요합니다. **Design rule checking**(DRC)은 배선 폭과 간격 등 도형이 설계 규칙에 맞는지 확인합니다. **Layout versus schematic**(LVS)은 layout에서 추출한 소자와 연결 관계를 원래 의도한 회로와 대조합니다. 배선 간격은 잘 지켰지만 다른 pin에 연결했다면 간격 검사는 통과해도 LVS에서 문제가 됩니다. 두 검사 모두 통과해도 원하는 clock 주기로 동작한다는 뜻은 아닙니다.

{% include dtco/diagram.html unit="16" panel="3" %}

Timing report에서 경로 하나를 골라 위에서부터 읽어 보세요. 보고서에 따라 각 구간에 걸린 시간인 **increment**와 그때까지의 시간을 누적한 **arrival time**을 나란히 보여 줍니다. NAND의 입력에서 U1/Y까지 걸린 시간은 cell delay이고, U1/Y에서 U2/A까지 걸린 시간은 배선 delay입니다. 누적된 시각만 나와 있다면 **같은 경로에서** 두 pin의 도착 시각을 빼면 됩니다. 누적값들을 다시 더하면 같은 구간을 여러 번 세게 됩니다.

예를 들어 U1/B가 high인 상태에서 60 ps에 U1/A가 올라갔다고 합시다. NAND의 increment가 30 ps라면 U1/Y의 도착 시각은 90 ps입니다. U2/A가 94 ps에 내려갔다면 이 net의 increment는 4 ps입니다. 다음 arc는 U2/A에서 시작해서 U2/Y가 올라갈 때 끝납니다.

어느 구간에서 시간이 더 걸렸나요? Load가 커지면 배선뿐 아니라 U1 자체도 느려질 수 있습니다. 배선이 메모리를 빙 돌아간다면 cell의 위치와 배선 경로부터 확인합니다. 배선은 짧은데 U1이 예상보다 훨씬 많은 입력을 구동한다면 netlist와 load를 확인합니다. 정작 보고서에 이 net의 parasitic 정보가 없다면 timing 분석에 쓴 데이터와 SPEF에서 이름이 일치하는지부터 살펴야 합니다. 원인에 따라 고쳐야 하는 부분도 다릅니다.

### 실제 설계에서 시간 조건 읽기: SKY130 HD로 구현한 Ibex

300 ps 예제에서는 block 안의 두 register 사이만 계산했습니다. 실제 block은 바깥과도 pin을 통해 데이터를 주고받습니다. 외부 회로에서 한 주기의 일부를 써야 한다면 내부에는 얼마나 남을까요? [OpenROAD Flow Scripts 튜토리얼](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html)에 공개된 프로세서 예제의 clock 설정을 확인해 봅시다. OpenROAD Flow Scripts를 줄여서 ORFS라고 합니다. 실행 결과를 비교하려면 사용한 저장소 버전과 [Ibex 설정 파일](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/master/flow/designs/sky130hd/ibex/config.mk), 도구별 버전을 함께 기록해 두세요.

실행하기 전에 짧은 파일 두 개만 읽어 봅시다. [이 버전의 설정 파일](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/designs/sky130hd/ibex/config.mk)에서 `DESIGN_NAME`은 `ibex_core`이고 `CORE_UTILIZATION`은 50입니다. 백분율로 표시한 floorplan 단계의 목표값이지, clock buffer를 넣고 timing까지 조정한 뒤 측정한 값이 아닙니다. `SDC_FILE`에 적힌 [같은 버전의 제약 조건](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/designs/sky130hd/ibex/constraint.sdc)을 보면 clock 주기는 8.0 ns, 입출력에 할당한 비율은 0.2입니다. 이만큼의 시간은 어디에 쓰일까요?

{% include dtco/diagram.html unit="16" panel="4" %}

스크립트는 `clk_i`에 clock을 하나 지정하고 실제 pin에 연결하지 않은 **virtual clock**을 하나 더 만듭니다. Virtual clock은 block 바깥 회로에서 신호를 주고받는 시각의 기준입니다. Layout 안에 별도로 clock tree를 만들 필요가 없습니다. 입력에는 이 기준 시각에서 $8.0\times0.2=1.6$ ns 뒤에 신호가 block 경계에 도착한다고 설정했습니다. 출력은 바깥 회로에서 신호를 읽을 기준 시각보다 1.6 ns 먼저 준비되어야 합니다.

두 clock의 기준 시각이 같고 한 주기 안에 전달하는 경로라면 입력에서 register까지 신호가 전달되고 setup 조건까지 만족하는 데 6.4 ns를 쓸 수 있습니다. Register에서 출력으로 가는 경로라면 이 6.4 ns에 clock-to-Q도 포함됩니다. 두 경우는 **서로 다른 경로**이므로 입출력에 할당한 시간을 한 경로에서 두 번 빼지 않습니다. 반면 block 내부의 register에서 다른 register로 가는 경로는 입출력 경계를 지나지 않으므로 어느 쪽의 시간도 뺄 필요가 없습니다. 그림에서는 clock 도착 시각의 차이와 uncertainty, 경로별 예외 조건을 생략했습니다. 어느 항목을 반영했는지는 실제 timing report에서 확인할 수 있습니다.

<details markdown="1">
<summary>두 실행 결과를 비교하기 전에 가정 하나만 바꿔서 계산해 보기</summary>

입출력에 할당한 비율은 0.2로 유지하고 주기를 7 ns로 바꿨다고 하죠. 이제 입출력에 할당한 시간은 1.4 ns, 내부에서 쓸 수 있는 시간은 5.6 ns입니다. 만약 바깥 소자가 여전히 1.6 ns를 필요로 한다면 내부에 남는 시간은 5.4 ns입니다. 주파수만 바꿨다고 생각했는데 이웃한 block의 성능에 대한 가정까지 달라진 셈입니다. 두 결과를 비교하기 전에 외부 회로에 필요한 시간이 고정값인지 주기에 비례하는 값인지부터 확인해야 합니다.

</details>

<details markdown="1">
<summary>직접 실행하고 보고서에 쓰인 파일 확인하기</summary>

필요한 도구를 설치하고 설정을 마쳤다면 ORFS 저장소의 최상위 디렉터리에서 시작하세요. 8.0 ns 조건으로 실행하려면 위에서 본 버전과 제약 조건부터 확인합니다.

```bash
git rev-parse HEAD
cd flow
make DESIGN_CONFIG=./designs/sky130hd/ibex/config.mk
make gui_final DESIGN_CONFIG=./designs/sky130hd/ibex/config.mk
```

GUI의 Tcl 콘솔에서 아래 명령을 실행해 보세요.

면적을 확인한 뒤 max와 min을 나눠 worst slack을 비교합니다. 개별 경로의 increment를 읽을 때는 [ORFS가 보고서에 넣는 항목](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/scripts/report_metrics.tcl)을 그대로 써 보세요. 전력 추정값은 현재 불러온 회로에 적용한 activity에 따라 달라집니다.

```tcl
report_design_area
report_worst_slack -max
report_worst_slack -min
report_tns
report_checks -path_delay max -fields {slew cap input net fanout} -digits 4
report_checks -path_delay min -fields {slew cap input net fanout} -digits 4
report_power
```

</details>

<details markdown="1">
<summary>두 번의 실행 결과가 다르면 어디부터 확인할까?</summary>

`results/sky130hd/ibex/base/`에서 합성 직후의 netlist `1_2_yosys.v`와 최종 netlist `6_final.v`를 비교해 보세요. [앞서 살펴본 버전의 Makefile](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/flow/Makefile#L399)을 보면 ORFS는 `1_2_yosys.v`를 읽어 합성 단계의 데이터베이스 `1_synth.odb`를 만듭니다. 최적화 도중에 driver가 추가되거나 gate 크기가 바뀌었나요? `3_place.odb`, `4_cts.odb`, `5_route.odb`에는 각 단계의 배치와 배선 정보가 저장됩니다. 최종 timing을 볼 때는 의도한 조건과 `6_final.spef`의 parasitic 정보가 실제로 반영됐는지 확인하세요. 파일이 생성된 것과 그 안의 값이 분석에 쓰인 것은 별개입니다.

`reports/sky130hd/ibex/base/`에 `congestion.rpt`와 `5_route_drc.rpt`가 생성됐다면 내용을 확인합니다. 검사가 정상적으로 끝나서 기록할 위반 사항이 없는 경우와 해당 단계를 아예 실행하지 않은 경우를 구분해야 합니다. [Flow 설정 변수](https://openroad-flow-scripts.readthedocs.io/en/latest/user/FlowVariables.html)를 보면 floorplan 크기와 목표 utilization 중 어떤 값을 고정했는지 확인할 수 있습니다.

전력은 leakage, cell 내부에서 소비한 전력, net의 switching에 쓴 전력으로 나눠 봅니다. **VCD**에는 시간에 따른 신호 변화가 기록됩니다. **SAIF**에는 신호가 몇 번 바뀌었는지, high인 시간이 얼마였는지 등을 요약할 수 있습니다. 어떤 workload를 어느 구간에서 시뮬레이션했는지, 결과에 기록된 신호 이름이 회로와 얼마나 잘 대응하는지 확인해야 합니다. 기본 activity 값을 썼다면 전력도 그 가정에 따른 추정치입니다. 실제 workload에서 측정한 결과로 볼 수는 없습니다.

</details>

### 배선 오류가 없어도 timing을 만족하지 못한 사례

배선이 몰린 곳을 멀리 돌아가더라도 설계 규칙을 지켰다면 배선 검사에서는 문제가 없습니다. 그 검사로는 긴 배선을 충전하는 데 얼마나 걸릴지 알 수 없지요. 같은 회로의 배선 검사 결과와 timing 분석 결과를 나란히 놓고 봅시다.

SKY130 HD의 `base` 조건으로 실행한 [Ibex 결과 파일](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/759a184520a7efa5720a27066436fd9ec8d458e2/flow/designs/sky130hd/ibex/metadata-base-ok.json)을 열어 보세요. ORFS에서 공개한 2025-02-14 실행 기록이며 OpenROAD 버전은 `v2.0-19022-g05f3fd926`입니다. 기록된 clock 주기와 [당시 저장소의 SDC](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/759a184520a7efa5720a27066436fd9ec8d458e2/flow/designs/sky130hd/ibex/constraint.sdc)는 모두 **10.0 ns**입니다. 앞의 8.0 ns와는 다른 조건입니다. 링크의 버전으로 결과 파일은 찾을 수 있지만 실행에 쓴 script의 정확한 commit은 기록에 남아 있지 않습니다.

| 보고서 항목 | 실행 결과 |
|:--|--:|
| 최종 instance 면적 | 184,431 µm² |
| Core / die 면적 | 300,280 / 304,549 µm² |
| 최악의 setup slack / setup TNS | −1.29703 / −251.904 ns |
| Setup / hold 위반 수 | 931 / 0 |
| 최종 상세 배선 DRC 오류 수 | 0 |
| 전체 전력 추정값 | 121.607 mW |

Instance 면적을 core 면적으로 나누면 utilization은 약 61.42%입니다. 배선 오류가 하나도 없는데도 **가장 늦은 경로는 setup 기준을 약 1.30 ns 넘겼습니다.** Hold 위반이 없다는 것만으로는 최소 여유 시간이 얼마인지 알 수 없습니다. 최종 DRC 오류 수만 보고 배선이 가장 많이 몰린 곳의 혼잡도를 알 수도 없습니다.

<details markdown="1">
<summary>공개된 실행 기록에서 항목과 전력 단위, 계산 조건 확인하기</summary>

`finish__design__instance__area`, `finish__timing__setup__ws`, `detailedroute__route__drc_errors`를 찾아보세요. 배선 오류는 뒤에 반복 횟수가 붙은 중간값이 아니라 최종값을 읽습니다. 혼잡도를 확인하려면 이 실행에서 생성한 global routing 보고서가 필요합니다.

[당시 저장소의 공정 설정](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/759a184520a7efa5720a27066436fd9ec8d458e2/flow/platforms/sky130hd/config.mk)에는 TT, 25 °C, 1.8 V와 OpenRCX 규칙이 지정돼 있습니다. 이 규칙을 쓰면 [최종 보고서를 만드는 script](https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/759a184520a7efa5720a27066436fd9ec8d458e2/flow/scripts/final_report.tcl)에서 배선 RC를 추출한 뒤 `6_final.spef`를 다시 읽습니다. 여기까지는 설정에서 확인한 내용입니다. 실제로 몇 개 net에 RC를 반영했는지, activity를 어디에서 얻었는지, 어떤 workload를 썼는지는 결과 요약만으로 알 수 없습니다.

`finish__power__total`에 공정 설정의 `1nW`를 곱하지 않는 이유는 뭘까요? [OpenROAD의 기록 코드](https://github.com/The-OpenROAD-Project/OpenROAD/blob/05f3fd926b4c5c1d69672c5922a3fd04cbc99d1a/src/Metrics.tcl#L143-L164)를 보면 `design_power`가 반환한 값을 그대로 저장합니다. [OpenSTA가 이 값을 표시하는 단위는 W입니다](https://github.com/The-OpenROAD-Project/OpenSTA/blob/6e95d93a44f7c46bb572933f5e2f8a624135820b/power/Power.tcl#L83-L94). 내부 전력 0.0546336 W, switching 전력 0.0669734 W, leakage 전력 7.62946e-08 W를 더하면 보고서 자릿수로 0.121607 W입니다. 이 값만으로는 명령어 하나를 처리할 때 드는 에너지를 알 수 없습니다.

</details>

<details markdown="1">
<summary>별도로 공개된 timing report에서 경로 하나를 끝까지 읽기</summary>

Ibex 요약 파일에는 pin별 도착 시각이 없습니다. [ORFS의 setup 위반 수정 예제](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/e678204a75ca9935bc466dc7c4488b853e5e019f/docs/tutorials/FlowTutorial.md#L1330-L1395)에는 **Nangate45**의 slow corner에서 구한 max 경로가 나옵니다. Clock은 이상적이고 metal3의 RC는 배치를 바탕으로 추정했습니다. 시작점은 `r1`, 끝점은 `r2`입니다. 수정 전 경로의 마지막 부분을 ns 단위로 읽어 봅시다.

| Pin | Increment | 도착 시각 |
|:--|--:|--:|
| `r1/Q` | 0.835 | 0.835 |
| `u5/A`까지 중간 gate와 배선 | 0.559 | 1.394 |
| `u5/Z` | 0.367 | 1.761 |
| `r2/D` | 0.048 | 1.809 |

중간에 묶은 구간은 보고서에 표시된 두 도착 시각의 차이로 계산했습니다. 마지막 buffer에서 0.367 ns, 마지막 배선에서 0.048 ns가 걸립니다. Clock 주기 0.300 ns에서 library의 setup 시간 0.155 ns를 빼면 required time은 0.145 ns입니다. 따라서 slack은 $0.145-1.809=-1.664$ ns입니다. 튜토리얼에서 수정 후 통과한 결과를 보면 clock 주기도 달라졌습니다. Slack이 늘어난 이유를 buffer 변경만으로 설명할 수는 없습니다.

</details>

**공정을 바꾼 뒤 합성부터 다시 해도 공정한 비교일까요?**

<details markdown="1">
<summary>무엇을 비교하려는지에 따라 달라집니다</summary>

기능과 workload, timing 제약, 면적 한도를 같게 두고 세 가지로 나눠 비교합니다.

1. **배선 고정.** Site와 rail, pin이 맞고 설계 규칙도 지키는지 확인합니다. 외부 배선 저항만 달라졌다면 배선의 parasitic 성분을 갱신하고 timing과 전력을 다시 계산합니다. Cell 자체와 PVT가 그대로라면 기존 표를 다시 쓸 수 있지만 표에서 읽을 위치는 달라질 수 있습니다.
2. **합성한 netlist는 고정하고 배치와 배선만 변경.** Instance와 연결 관계를 유지하려면 cell 추가와 크기 변경을 막아야 합니다. Clock tree도 고정할지 정해 둡니다. 배치와 배선을 다시 하고 RC를 추출하면 같은 cell의 위치를 바꿨을 때 얼마나 달라지는지 알 수 있습니다.
3. **합성부터 배치와 배선까지 다시 실행.** 어떤 cell로 구현할지도 다시 정합니다. Cell이 바뀌면 core 크기를 결정한 단면을 지나는 배선 수도 달라질 수 있습니다.

Contact 저항처럼 cell 안의 특성이 바뀌었다면 세 경우 모두 소자 모델이나 cell 내부에서 추출한 회로 중 한 곳만 수정하고 영향받는 arc를 다시 측정해야 합니다. Pin 위치까지 바뀌면 배선을 고정한 비교는 불가능할 수 있습니다.

</details>

이번에는 Ibex가 아니라 앞서 예로 든 두 경로를 다시 봅시다. Clock tree를 만든 뒤 skew가 20 ps라고 합시다. 배선까지 반영한 결과 가장 늦은 신호는 295 ps에, 가장 이른 신호는 40 ps에 도착합니다. 원래 목표인 300 ps를 지키려면 이제 데이터가 지나는 경로를 고쳐야 합니다.

## 다른 경로도 고려해서 timing 맞추기
{: #unit-17 }

신호가 너무 일찍 D에 도착하면 이전 값을 다 읽기 전에 입력이 바뀝니다. D 바로 앞에서 신호를 늦추면 어느 경로로 새 신호가 오더라도 받는 쪽에서 이전 값을 읽을 시간을 벌 수 있겠지요. 두 경로가 **합쳐진 뒤** 신호를 전부 5 ps씩 늦춰 봅시다. 가장 이른 신호의 도착 시각이 40 ps에서 45 ps로 바뀌어 hold 조건을 간신히 만족합니다. 그런데 가장 늦은 신호도 295 ps에서 300 ps로 늦어집니다. Setup 조건을 만족하려면 이 신호가 275 ps까지 도착해야 합니다. 원래 20 ps 늦던 신호가 이제는 25 ps나 늦습니다.

공통 구간을 빠르게 만들면 이번에는 반대 문제가 생깁니다. A에서 B가 지나지 않는 구간을 찾아야 A만 빠르게 만들 수 있습니다. B를 늦출 때도 마찬가지입니다. Clock tree는 바꾸지 않으므로 D에서 지켜야 하는 두 시각, 45 ps와 275 ps도 그대로입니다.

{% include dtco/diagram.html unit="17" %}

### A를 빠르게 하려고 U를 키우면 앞단은 어떻게 될까?

경로 A의 gate U에 쓸 drive strength $x$를 1, 2, 3, 4 중에서 고릅니다. U의 출력에 연결된 load는 그대로입니다. 전류를 공급하는 능력이 $x$에 비례한다면 U의 delay 중 출력 load에 따라 달라지는 부분은 대략 $100/x$ ps로 줄어든다고 볼 수 있습니다. 하지만 보통 크기를 키우면 input capacitance도 커집니다. 크기를 한 단계 올릴 때마다 바로 앞단의 delay가 20 ps씩 늘어난다고 가정합시다.

왜 한쪽은 빨라지고 다른 쪽은 느려질까요? 출력의 외부 capacitance가 같고 전압이 변하는 폭도 같다면 U가 옮겨야 할 전하량은 거의 같습니다. 전류가 두 배라면 그만큼의 전하를 옮기는 데 걸리는 시간은 절반입니다. 반면 channel의 폭이 커지면 앞단 배선에 연결된 gate의 면적은 대개 더 커집니다. 앞단 driver가 공급할 수 있는 전류는 그대로인데 충전해야 할 전하량은 늘어나는 거죠. 아래 식에서는 두 효과를 따로 계산합니다. Library의 모든 delay가 이 식을 따른다는 뜻은 아닙니다.

처음 크기에서 U의 delay가 100 ps라고 합시다. 경로에 있는 gate에서 총 220 ps가 걸리니까 나머지 gate에서 걸리는 시간은 120 ps입니다. 여기에 clock-to-Q delay 60 ps, 배선에서 걸리는 15 ps를 더하면 195 ps입니다. 여기에는 앞단 gate의 원래 delay가 이미 들어 있습니다. 따라서 U를 키울 때는 앞단에서 **추가로 걸리는 시간만** 더합니다.

$$
\begin{aligned}
\frac{A_{\rm late}(x)}{\rm ps}
&=195+20(x-1)\\
&\quad+\frac{100}{x}.
\end{aligned}
$$

크기가 2일 때 U에서만 보면 50 ps를 줄였지만 경로 전체로는 30 ps를 줄였습니다. 크기가 4일 때는 U에서 75 ps를 줄이고도 경로 전체에서는 15 ps밖에 줄이지 못합니다. 결국 가장 큰 gate를 쓰면 신호가 280 ps에 도착해 setup 조건보다 5 ps 늦습니다. 바로 앞단에서 더 걸리는 시간을 빼고 계산했다면 여유가 충분하다고 잘못 판단했을 겁니다.

<details markdown="1">
<summary>크기를 연속적으로 고를 수 있다면 왜 2.24 근처가 가장 좋을까?</summary>

식을 미분하면 기울기는 $20-100/x^2$입니다. $x=\sqrt{5}$에서 기울기가 영이고 이때 이차 미분값 $200/x^3$은 양수입니다. 그보다 조금 작은 크기와 조금 큰 크기를 비교해 봅시다. 크기가 2이면 265 ps, 3이면 약 268.33 ps입니다. 실제로는 계산상 최적값보다 library에서 고를 수 있는 cell의 종류, 입력 slew와 parasitic 성분이 중요합니다.

</details>

### B를 늦추려면 buffer를 몇 개까지 넣어도 될까?

신호가 너무 빨리 도착하는 경로 B에 **buffer**를 넣어 봅시다. Buffer는 입력과 같은 논리값을 출력하는 cell입니다. Buffer 자체에도 delay가 있습니다. 반면 구동 능력이 약한 driver가 큰 capacitance를 직접 충전하는 대신 buffer의 작은 입력만 충전하면 된다는 이점도 있습니다. 길고 load가 큰 배선에서는 buffer를 넣으면 오히려 신호가 **더 빨리** 도착할 수도 있습니다. 지금은 짧은 경로에서 buffer를 하나씩 추가해 다시 계산할 때마다 가장 이른 도착 시각은 8 ps씩, 가장 늦은 도착 시각은 16 ps씩 늦춰진다고 합시다.

{% include dtco/diagram.html unit="17" panel="2" %}

B를 거쳐 D까지 신호가 가장 일찍 도착하는 시각은 40 ps였습니다. Hold만 확인할 때는 이 값이면 충분했습니다. 그런데 B를 늦추기로 했으니 **B가 가장 늦을 때도** 확인해야 합니다. Buffer가 없으면 늦어도 230 ps에는 신호가 도착한다고 가정하겠습니다.

B에 넣는 buffer 수를 $m$이라고 하면 **B를 거쳐 D에 도착하는** 가장 이른 시각은 $40+8m$ ps, 가장 늦은 시각은 $230+16m$ ps입니다. 하나를 넣으면 B를 거친 신호는 빨라도 48 ps에, 늦어도 246 ps에 도착합니다. 그렇다고 이때까지 D의 값이 정해진다는 뜻은 아닙니다. A를 거친 신호가 더 늦게 도착할 수도 있으니까요. 세 개를 넣으면 B만 따져도 278 ps까지 걸릴 수 있어 setup 조건을 만족하지 못합니다.

여기서는 U의 크기와 관계없이 A를 따라 전달되는 변화가 100 ps 전에는 D에 도달하지 않는다고 가정합니다. 따라서 buffer가 없을 때부터 네 개일 때까지는 B가 가장 이른 도착 시각을 결정합니다. 가장 늦은 시각은 A와 B의 도착 시각 중 큰 값입니다. 입력 slew가 바뀌어도 두 경로가 함께 지나는 gate의 delay는 일정하다고 가정했습니다. 두 경로가 **합류한 뒤에** buffer를 넣으면 B뿐 아니라 A를 거친 신호도 늦어집니다.

먼저 U의 크기를 1로 맞추고 buffer는 모두 뺀 뒤 Stress를 끄세요. 크기를 2로 바꾸면 파란 곡선 위의 점이 내려갑니다. A가 마감 시각 안에 도착하면서 setup은 통과합니다. 하지만 가장 먼저 도착하는 신호는 여전히 B를 거치므로 hold 위반은 그대로입니다.

이번에는 B에 buffer를 하나 넣어 보세요. B에서 **가장 일찍** 도착하는 시각이 늦어지면서 hold 여유가 생깁니다. 이때 위로 올라가는 주황색 선은 B에서 **가장 늦게** 도착하는 시각입니다. 이 선이 파란 점 아래에 있는 동안에는 A가 setup 여유를 결정합니다. Buffer를 더 넣어서 주황색 선이 파란 점보다 높아지면 어느 경로가 동작 주파수를 제한할까요?

{% include dtco/experiment.html lab="17" %}

가능한 조합은 몇 가지일까요? Hold를 만족하려면 buffer가 적어도 하나 필요합니다. 반면 B에서 setup을 만족하려면 두 개까지만 넣을 수 있습니다. A에서는 크기가 2와 3일 때만 점이 마감 시각을 나타내는 점선 아래에 있습니다. 따라서 가능한 조합은 네 가지입니다. 크기를 한 단계 키우는 데 드는 면적과 buffer 한 개의 면적이 같다면 어떤 조합이 추가 면적을 가장 적게 쓸까요?

<details markdown="1">
<summary>한 번에 하나씩 고칠 때 중간 결과를 어떻게 판단할까?</summary>

크기 2에 buffer 한 개를 쓰면 추가 면적은 두 단위입니다. 크기 1에 buffer가 없는 상태에서 한 번에 하나씩만 바꿔 보죠. Buffer만 넣으면 hold는 만족하지만 setup slack은 여전히 −20 ps입니다. 크기만 바꾸면 setup은 만족하지만 hold slack이 −5 ps입니다. 중간에 조건을 하나라도 위반하면 변경을 무조건 취소하는 방식으로는 어느 쪽도 시도할 수 없습니다. 중간에는 위반 정도가 줄었는지 보고, 최종 설계에서는 모든 조건을 다시 확인하는 방법을 생각해 볼 수 있습니다.

</details>

### 동작 조건이 달라져도 이대로 괜찮을까?

회로를 어떤 용도로 동작시키느냐에 따라 **mode**를 구분합니다. 예를 들어 정상 동작 중에는 연산 결과를 저장하는 register를 scan test 때는 한 줄로 연결해 시험용 데이터를 차례로 전달할 수 있습니다. **Corner**는 소자 모델, 전원 전압, 온도, 배선 parameter 등 계산에 적용하는 조건입니다. **Multi-corner, multi-mode**(MCMM) 분석에서는 실제로 필요한 mode와 corner의 조합마다 timing을 검사합니다. 한 mode에서 신호가 전달되는 경로가 다른 mode에서는 차단될 수도 있습니다. 데이터가 빨라지는 조건에서 clock 도착 시각도 달라질 수 있으므로 데이터의 delay만 보고 hold를 판단하면 안 됩니다.

이번에는 Stress를 켜 보세요. 가장 늦은 도착 시각은 12 ps 늦춰지고 가장 이른 시각은 4 ps 앞당겨집니다. 지켜야 하는 시각은 그대로입니다. 일부러 불리한 조건을 만들어 본 것으로, 특정 공정 corner를 모델링한 수치는 아닙니다. 크기 2에 buffer 한 개를 썼을 때 원래는 setup slack이 10 ps, hold slack이 3 ps였습니다. 이제 각각 −2, −1 ps입니다. Buffer를 하나 더 넣으면 hold 문제는 해결되지만 A의 도착 시각은 277 ps 그대로입니다.

<details markdown="1">
<summary>모든 조합을 비교해 두 분석을 모두 통과할 수 있는 최소 주기 찾기</summary>

크기를 한 단계 올리거나 buffer를 하나 넣을 때마다 면적이 한 단위씩 늘어난다고 가정합니다. 여기서 비용은 추가 면적만 따집니다. 전력을 계산한 값은 아닙니다. 먼저 주기를 최소화하고 주기가 같을 때는 비용이 적은 쪽을 고릅니다. 주기를 늘린 만큼 setup에서 허용하는 마지막 시각도 늦어집니다. Hold 조건은 달라지지 않습니다.

`margins`에 들어가는 상수는 앞서 계산한 두 조건에서 나옵니다. Setup을 만족하려면 $T+20-35-10=T-25$ ps까지 결과가 정해져야 합니다. Hold를 만족하려면 $20+20+5=45$ ps가 지나기 전에 D가 바뀌면 안 됩니다. `stress`로는 원래 조건과 좀 더 불리한 조건 중 하나를 고릅니다.

```python
def margins(x, m, period, stress):
    a = 195 + 20*(x-1) + 100/x
    b = 230 + 16*m
    late = max(a, b) + 12*stress
    early = 40 + 8*m - 4*stress
    return period - 25 - late, early - 45

assert margins(2, 1, 300, 0) == (10, 3)
assert margins(2, 1, 300, 1) == (-2, -1)
feasible = [(t, x-1+m, x, m)
            for t in range(260, 351)
            for x in range(1, 5) for m in range(5)
            if all(min(margins(x, m, t, c)) >= 0 for c in (0, 1))]
print(min(feasible))
assert min(feasible) == (302, 3, 2, 2)
```

주어진 선택지로는 300 ps에서 두 분석을 모두 통과할 수 없습니다. 주기가 302 ps이고 크기가 2일 때 buffer 두 개를 넣으면 가장 불리한 경우에 setup은 여유 없이 간신히 통과하고 hold slack은 7 ps입니다. **주어진 선택지 안에서** 가능한 가장 짧은 주기를 구한 겁니다. 반드시 300 ps를 지켜야 하는 설계라면 다른 수정 방법을 찾아야 합니다.

</details>

### 더 큰 cell을 놓을 자리가 있을까?

**Timing closure**란 지정한 timing 조건을 모두 만족하도록 설계를 마무리하는 일입니다. 더 큰 cell을 넣으려면 이웃 cell을 옮겨야 할 수도 있습니다. Buffer 하나에도 배치 규칙을 지킬 수 있는 자리와 앞뒤 net을 연결할 배선 공간이 필요합니다. Threshold voltage가 낮은 cell로 바꾸면 대체로 drive strength가 커지지만 leakage도 늘어납니다. Library에서 threshold가 다른 여러 cell을 골라 쓸 수 있다면 이런 선택이 **multi-Vt** 최적화에 해당합니다. 크기와 pin 위치가 맞아 그대로 바꿔 넣을 수 있는 cell이라도 timing과 전력은 다시 계산해야 합니다.

{% include dtco/diagram.html unit="17" panel="3" %}

맨 위 줄에는 cell을 놓을 수 있는 site가 열 개 있습니다. U는 두 칸을 차지하고, drive strength가 더 큰 버전은 세 칸짜리밖에 없다고 합시다. 빈 곳은 두 칸이지만 U 바로 옆은 둘 다 차 있습니다. 이대로 U를 오른쪽으로 늘리면 X와 겹칩니다. X를 움직일 수 있다면 오른쪽으로 한 칸 옮기고 그 자리에 U를 늘려 넣으면 됩니다. 작은 buffer 하나가 들어갈 자리도 한 칸 남습니다. 반면 X와 왼쪽 driver가 모두 고정되어 있다면 빈칸 수는 같아도 상황이 달라지죠. 이 그림은 배치 예시입니다. Site 수는 앞서 timing 문제에서 가정한 면적 단위와 별개입니다.

X가 이 줄 위에 있는 다른 register로 신호를 보낸다고 합시다. X의 논리 기능과 drive strength를 그대로 둬도 위치가 달라지면 배선이 길어질 수 있습니다. Load가 늘어나면 X 자체의 delay도, 다음 cell에 입력되는 신호의 slew도 달라질 수 있습니다. U를 지나는 경로만 골라서 timing report를 보면 이 register에 생긴 문제를 놓치게 됩니다.

<details markdown="1">
<summary>배선을 다시 연결한 뒤에도 효과가 있는지 확인하기</summary>

원래의 path report에 launch pin과 capture pin, mode와 corner, clock 경로에서 걸린 시간을 함께 기록해 둡니다. 수정한 뒤에는 새 cell이 배치 규칙에 맞게 들어갔는지 확인하세요. 기존 경로에서 앞단 driver에 연결된 입력 capacitance가 어떻게 바뀌었는지, cell과 배선에서 걸린 시간이 각각 얼마나 달라졌는지 비교합니다. 이번에는 **해당 endpoint로 범위를 제한하지 말고** setup과 hold가 가장 불리한 경로를 다시 구하세요. 최악의 endpoint가 바뀌었다면 두 결과가 모두 필요합니다. 하나는 고친 곳에서 무엇이 달라졌는지, 다른 하나는 지금 설계의 성능을 어디에서 제한하는지 알려 줍니다.

</details>

일반적인 OpenROAD 설계에서 쓸 수 있는 sizing, buffer 추가, threshold 변경 방법은 [Resizer 문서](https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html)에 나옵니다. 수정한 cell을 규칙에 맞게 재배치하기 전후로 timing이 어떻게 달라졌는지 비교하세요. 배선과 parasitic 추정값을 갱신하고 영향을 받는 도착점을 모두 살펴야 합니다. 신호가 바뀌는 데 허용된 최대 시간과 load 제한도 확인해야 합니다. 실제로 연결할 수 없는 배선을 가정한 결과에서 slack이 좋아졌다고 수정을 끝낼 수는 없습니다.

[ISPD 2027 대회](https://github.com/ABKGroup/ISPD27-Contest)에서는 clock tree를 만든 뒤 이 문제를 풉니다. 바꿀 수 있는 항목과 채점 기준은 대회 규칙으로 따로 정해져 있습니다. {% include dtco/ispd.html %}에서는 공개 설계의 timing과 비용 보고서를 실제로 읽어 봅니다. 여기서 가정한 면적 단위는 대회 점수가 아닙니다.

### 마지막으로 timing을 다시 확인하면

처음 분석한 조건에서는 크기 2에 buffer 두 개면 이미 통과합니다. 동료가 buffer를 하나 더 넣으면 hold 여유가 8 ps 더 생긴다고 합니다. 어느 지점부터 확인해야 할까요? Stress 조건에서도 300 ps를 지키려면 정작 어디를 고쳐야 할까요?

<details markdown="1">
<summary>Hold 여유가 늘어난 바로 그 지점의 setup부터 확인하세요</summary>

Buffer가 두 개면 B는 늦어도 262 ps에 도착합니다. 265 ps에 오는 A보다 조금 빠릅니다. 그런데 세 개를 넣으면 B가 278 ps에 도착해 오히려 더 늦은 경로가 됩니다. 이 지점의 setup slack은 10 ps에서 −3 ps로 떨어집니다. 기존 critical path인 A만 확인하면 이런 문제를 놓칩니다.

Stress를 켜고 크기는 2, buffer는 **두 개**로 유지합니다. 가장 늦을 때 A는 277 ps, B는 274 ps에 도착합니다. 가장 이른 변화는 52 ps에 나타납니다. A는 2 ps 늦고 B도 setup 여유는 1 ps밖에 없습니다. Hold 여유는 7 ps입니다. 다른 곳에 영향을 주지 않고 A만 3 ps 단축할 수 있다면 두 신호가 늦어도 274 ps에는 도착하므로 setup 여유는 1 ps가 됩니다. 여기서 A만 10 ps 더 빨라져도 setup 여유는 늘지 않습니다.

이제 배치를 바꾸거나 다른 cell을 고를 때 어느 구간에서 얼마를 줄여야 할지 알 수 있습니다. 실제로 그만큼 줄어들지는 load와 slew, 배선 delay를 다시 계산한 뒤 두 경로에서 확인해야 합니다.

</details>

배치와 배선을 마치고 300 ps를 만족했다고 합시다. 공정 덕분에 빨라진 걸까요? 아니면 이번 설계에서 buffer를 더 넣고 면적과 전력을 더 써도 됐기 때문일까요? 두 설계를 비교할 때는 어디까지 수정할 수 있었는지 밝히고 같은 workload와 timing 조건을 적용해야 합니다. 무엇을 고정할지도 중요합니다. 예를 들어 **같은 전력 한도 안에서는** 어느 쪽이 더 빠를까요?
