---
title: "DTCO 15 · 신호가 너무 빨리 도착해도 왜 문제가 될까?"
description: "Setup은 다음 clock edge에서 새 값을 읽기 위한 조건입니다. Hold는 이번 edge에서 이전 값을 읽기 위한 조건이라 주기를 늘려도 해결되지 않는 문제가 생길 수 있습니다."
date: 2026-12-15 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, static-timing-analysis]
topic: dtco
math: true
lang: ko
translation_key: dtco-15
series: dtco-from-scratch
series_order: 15
dtco_id: "15"
dtco_part: V
image:
  path: /assets/img/posts/dtco/15-cover.png
  alt: "같은 clock이 두 register에 서로 다른 시각에 도착하는 회로"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/15-mobile-cover.png
  mobile_width: 1280
  mobile_height: 894
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

300 ps마다 새로운 데이터를 하나씩 처리하는 pipeline을 생각해 보죠. 앞 단계가 이번 데이터를 처리하는 동안 다음 단계는 이전 데이터를 처리합니다. 계산 결과가 너무 늦게 도착하면 다음 단계가 제때 받아 갈 수 없습니다. 그런데 너무 일찍 도착해도 문제가 될까요?

각 단계에서는 **clock**이라는 전압 신호에 맞춰 데이터를 주고받습니다. Clock은 low와 high를 반복합니다. Low에서 high로 바뀌는 순간이 rising edge이고, 한 rising edge에서 다음 rising edge까지 걸리는 시간이 주기입니다. 다음 결과를 받아들일 때까지는 이전 결과를 기억해야 하므로 단계와 단계 사이에 값을 저장하는 회로를 넣습니다.

**Flip-flop**은 한 bit를 저장하는 회로입니다. 여기서 쓰는 D flip-flop, 줄여서 **DFF**는 clock이 상승하는 순간에 입력 D의 값을 읽습니다. 그 값이 출력 Q에 나타나기까지 걸리는 시간이 **clock-to-Q delay**입니다. DFF 하나가 한 bit짜리 register입니다. 여러 bit를 저장하려면 같은 clock을 받는 DFF를 나란히 놓으면 됩니다.

데이터를 보내는 register(Launch)의 Q와 받는 register(Capture)의 D 사이에 논리 회로를 넣어 봅시다. 이 회로에는 값을 저장하는 기능이 없습니다. Q의 변화가 다음 clock edge를 기다리지 않고 D까지 전달될 수 있습니다. 두 register는 같은 clock을 쓰지만 clock이 전달되는 배선은 서로 다릅니다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## 이번 clock에서는 이전 값을, 다음 clock에서는 새 값을 읽습니다

데이터를 내보내는 쪽에 clock edge가 도착한 순간을 시간의 원점으로 정합니다. 같은 clock edge가 데이터를 받는 register에는 20 ps 뒤에 도착한다고 합시다. 받는 쪽의 clock 도착 시각에서 보내는 쪽의 도착 시각을 뺀 차이가 **clock skew** $s$입니다. 따라서 받는 쪽에는 이번 edge가 20 ps에, 다음 edge가 320 ps에 도착합니다.

{% include dtco/diagram.html panel="2" %}

받는 쪽 register에 low가 저장되어 있다고 합시다. 이쪽 clock이 올라가는 20 ps에는 입력도 아직 low입니다. 이후 140 ps에 D가 high로 바뀌어 그대로 유지됩니다. 하지만 140 ps에 Q까지 high로 바뀌지는 않습니다. Register는 320 ps에 high를 읽고, 여기서 clock-to-Q delay인 40 ps가 더 지나야 Q가 올라갑니다. D가 바뀔 때마다 Q도 따라 바뀐다면 단계를 나눠 놓아도 이전 데이터와 이번 데이터를 구분할 수 없겠죠.

이 그림에서는 register가 어느 값을 저장해야 할지 분명합니다. 실제 회로에서는 내부 전압이 한쪽으로 정해지기까지 시간이 필요합니다. 입력을 읽는 순간과 D가 바뀌는 순간이 너무 가까우면 내부 전압이 잠시 두 논리값 사이에 머물 수 있습니다. 이런 상태를 **metastability**라고 합니다. 의도와 다른 bit를 저장할 수도 있습니다. Timing 조건을 위반했다는 건 동작을 보장할 수 없다는 뜻이지 매번 오류가 난다는 뜻은 아닙니다.

20 ps에 도착한 edge에서는 아직 이전 값을 읽어야 합니다. 이때부터 20 ps 동안 입력 D가 바뀌면 안 된다고 합시다. 이 시간이 **hold time**입니다. 따라서 40 ps가 되기 전에는 새 데이터 때문에 D가 흔들려서는 안 됩니다. 여기에 timing 오차에 대비해 5 ps의 여유를 더 두면 D가 바뀌어도 되는 가장 이른 시각은 45 ps입니다.

320 ps에 도착하는 다음 edge에서는 새 결과를 읽어야 합니다. Edge가 오기 35 ps 전부터 D가 안정돼 있어야 한다고 합시다. 이 시간이 **setup time**입니다. 여기에 오차를 고려해 10 ps를 더 확보하면 늦어도 275 ps까지는 새 결과가 확정돼야 합니다. Setup과 hold는 D에서 지켜야 하는 조건이지 논리 회로에 추가로 생기는 delay가 아닙니다. [Sequential logic이 입력을 읽는 원리](https://computationstructures.org/notes/sequential_logic/notes.html)를 보면 clock edge 직전에 입력이 변할 때 어떤 문제가 생기는지 알 수 있습니다.

여유 시간을 따로 둔 건 두 clock edge의 상대적인 시각이 예상과 다를 수 있기 때문입니다. 예를 들어 다음에 값을 읽을 시각이 예상보다 조금 이르면 새 값을 계산할 시간이 부족해집니다. 반대로 이번에 값을 읽을 시각이 예상보다 조금 늦으면 이전 값을 읽기 전에 입력이 바뀔 수 있습니다.

## 가장 먼저 바뀌는 시각과 마지막으로 값이 정해지는 시각

서로 다른 두 경로를 거쳐 신호가 D까지 전달될 수 있다고 가정하겠습니다. 다른 입력들을 적절히 설정했을 때 해당 경로를 따라 신호 변화가 끝까지 전달될 수 있으면 그 경로를 **sensitizable**하다고 합니다. 예를 들어 NAND의 한쪽 입력이 올라갈 때 다른 쪽 입력이 high라면 출력이 내려갑니다. 반면 다른 입력을 low에 고정해 두면 신호 변화가 거기서 더 전달되지 않습니다.

한 경로에서는 가장 늦을 때 clock에서 Q까지 60 ps, cell을 거치는 데 220 ps, 배선에서 15 ps가 걸립니다. 도착 시각은 295 ps입니다. 다른 경로에서 각 구간을 가장 빨리 지나는 경우에는 $20+15+5=40$ ps 만에 신호 변화가 전달됩니다. 두 경우가 같은 순간에 일어날 필요는 없습니다. Hold를 확인할 때는 짧은 pulse라도 입력이 처음 바뀔 수 있는 시각이 중요합니다. Setup을 확인할 때는 최종 결과가 올바른 값으로 정해진 시각이 중요합니다.

{% include dtco/diagram.html panel="3" %}

보내는 쪽에 clock edge가 도착한 순간을 기준으로 D에 신호가 가장 늦게 도착하는 시각을 $A_{\rm late}$, 가장 일찍 도착하는 시각을 $A_{\rm early}$라고 하겠습니다. Setup을 만족하려면 가장 늦은 신호도 **마감 시각까지** 도착해야 합니다. Hold를 만족하려면 가장 이른 신호도 **이전 값을 보호하는 동안**에는 도착하면 안 됩니다. 각 한계까지 남는 시간이 **slack**입니다. 한 주기 안에 데이터를 전달하고 skew는 일정하다고 합시다. 주기를 $T$, setup과 hold에 추가로 확보할 시간을 각각 양수 $U_s,U_h$로 두면 두 조건의 slack은 다음과 같습니다.

$$
\begin{aligned}
S_{\rm setup}&=T+s-t_{\rm setup}-U_s-A_{\rm late},\\
S_{\rm hold}&=A_{\rm early}-(s+t_{\rm hold}+U_h).
\end{aligned}
$$

여유가 있으면 두 식 모두 양수가 됩니다. 지금은 setup slack이 $275-295=-20$ ps, hold slack이 $40-45=-5$ ps입니다. [Setup과 hold 보고서](https://docs.amd.com/r/2024.2-English/ug906-vivado-design-analysis/Timing-Path-Summary-Header-Information)에서 두 시각을 빼는 순서가 서로 반대인 이유입니다.

주기를 320 ps로 늘리면 setup은 간신히 통과합니다. 하지만 hold는 여전히 실패합니다. 다음에 데이터를 읽는 시각을 늦춰도 **이번** edge에서 지켜야 하는 이전 값에는 아무런 도움이 되지 않습니다.

{% include dtco/experiment.html %}

처음 주기에서 skew만 20 ps에서 10 ps로 바꿔 보세요. 받는 쪽 register가 이번 값을 더 일찍 읽으면서 hold 위반은 사라집니다. 하지만 다음 값을 읽는 시각도 그만큼 빨라져서 setup slack은 −20 ps에서 −30 ps로 더 나빠집니다. 신호가 도착해도 되는 구간의 양 끝을 보세요. **Skew를 바꾸면 구간 전체가 이동하고, 주기를 늘리면 오른쪽 끝만 움직입니다.**

## 모든 입력을 시뮬레이션하지 않고도 경로를 찾는 방법

**Static timing analysis**(STA)에서는 각 pin을 그래프의 점으로 나타냅니다. 점과 점을 잇는 선은 cell의 timing arc이거나 net을 통한 연결입니다. 계산은 데이터를 내보내는 시각에서 시작합니다. 가장 늦게 도착하는 시각을 구하려면 들어오는 경로마다 앞 pin의 도착 시각에 해당 구간의 delay를 더하고, 적용할 수 있는 후보 중 가장 늦은 값을 남깁니다. 가장 이른 시각을 구할 때는 반대로 가장 빠른 값을 택합니다. 상승 신호와 하강 신호는 구분해서 계산합니다. 앞단에서 구한 출력 slew는 다음 단계의 delay를 찾는 데 쓰입니다.

가장 늦은 도착 시각을 계산하는 예를 들어 보죠. 한 gate의 두 입력에 신호가 각각 90 ps와 110 ps에 도착합니다. 각 입력에서 같은 방향의 출력 변화가 일어나기까지 걸리는 시간은 각각 45 ps와 15 ps입니다. 두 경로로 계산한 출력의 도착 시각은 135 ps와 125 ps입니다. **입력이 더 늦게 도착하는 쪽**만 남겼다면 정작 **출력이 더 늦게 바뀌는 쪽**을 놓쳤겠죠. 그래서 STA에서는 각 경로의 시간을 더한 뒤 비교합니다. 두 경로로 각각 신호가 전달될 수 있다고 가정했지만, 두 신호가 동시에 바뀔 필요는 없습니다.

각 pin에서 언제까지 신호를 내보내야 하는지는 거꾸로 계산할 수도 있습니다. 마지막 구간에 15 ps가 걸리고 receiver의 입력은 275 ps까지 안정돼야 한다면 driver는 260 ps까지 신호를 내보내야 합니다. 경로가 여러 갈래로 나뉘면 그중 가장 이른 마감 시각을 지켜야 합니다. 이렇게 보면 어느 지점을 바꿨을 때 여러 도착점의 timing이 함께 좋아질지도 짐작할 수 있습니다.

Setup 분석에서 여유가 가장 적은 경로를 **critical path**라고 합니다. 데이터가 도착하는 세 지점의 setup slack이 −20, −7, +40 ps라면 가장 큰 위반을 나타내는 worst negative slack(WNS)은 −20 ps이고, 음수인 slack을 더한 total negative slack(TNS)은 −27 ps입니다. 이때 한 지점에 도착하는 모든 경로를 더하지 않고 각 지점에서 가장 나쁜 값만 한 번씩 셉니다. Ring oscillator가 빨라져도 긴 배선이 있는 경로가 여전히 속도를 제한하거나 다른 경로가 새로 critical path가 되면 block의 동작 주파수는 별로 높아지지 않을 수 있습니다.

<details markdown="1">
<summary>설계자가 정하는 조건과 library가 제공하는 값</summary>

**SDC**는 timing 조건을 지정하는 명령 형식입니다. 시간 단위가 ns이고 최상위 clock 입력의 이름이 `clk`라면 `create_clock -period 0.300 [get_ports clk]`로 주기를 300 ps로 정합니다. Clock uncertainty, 외부 입출력의 timing, 기존 clock에서 파생된 clock, 예외로 처리할 경로 등은 별도로 지정합니다. **False path**로 지정한 경로는 지정된 검사에서 제외합니다. 서로 동시에 켜질 수 없는 동작 모드처럼 기능상 근거가 있어야 합니다. Slack이 음수라는 이유로 예외를 두면 안 됩니다. [OpenSTA 예제](https://github.com/The-OpenROAD-Project/OpenSTA/blob/master/doc/Examples.md)에서 조건과 library, 배선 정보를 어떻게 함께 불러오는지 볼 수 있습니다.

Flip-flop library에는 setup과 hold 조건이 들어 있습니다. 데이터와 clock의 slew에 따라 값이 달라지기도 합니다. 비동기 reset을 해제할 때처럼 clock과 무관하게 바뀔 수 있는 제어 신호는 **recovery**와 **removal**이라는 조건으로 clock edge 전후에 신호가 안정적인지 확인합니다. Clock 간의 관계가 다르면 비교할 edge의 조합도 달라집니다. 앞에서처럼 같은 edge를 기준으로 hold를 계산한 것은 지금 예제의 조건에 맞춘 것입니다. [AMD의 hold와 removal 예제](https://docs.amd.com/r/2024.1-English/ug906-vivado-design-analysis/Hold/Removal-Relationship)를 참고하세요.

PVT corner로 기본 동작 조건을 정해도 같은 chip 안에서 경로별로 특성이 달라질 수 있습니다. 이 차이를 고려하는 것이 **on-chip variation**(OCV) 분석입니다. 간단한 방법은 빠른 경우와 느린 경우에 delay에 곱하는 계수를 다르게 두는 것입니다. Advanced OCV에서는 경로에 포함된 논리 단계 수나 거리에 따라 이 계수를 달리 적용할 수 있습니다. Parametric OCV에서는 편차의 통계 정보를 활용합니다. [Liberty Variation Format](https://news.synopsys.com/2014-09-30-Synopsys-Announces-New-Additions-to-Liberty-to-Significantly-Speed-up-Timing-Closure)은 이런 정보를 전달하는 형식입니다. Skew 하나와 두 가지 여유 시간만으로는 이런 편차까지 고려한 clock 분석을 대신할 수 없습니다.

</details>

## 이 회로의 최대 동작 주파수는?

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

예제에서는 배선의 delay와 clock skew를 미리 정해 두었습니다. 실제로는 register와 gate의 위치, 데이터를 전달하는 배선의 길이, clock을 각 register로 나눠 보내는 경로에 따라 두 값이 달라집니다. 논리식만 봐서는 어느 쪽도 알 수 없습니다.
