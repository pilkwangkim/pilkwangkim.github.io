---
title: "DTCO 18 · 어느 칩이 더 빠를까? 전력 한도에 따라 달라지는 답"
description: "두 영상 필터의 power–frequency 곡선이 교차합니다. 어느 쪽이 더 빠른지는 전력 한도와 선택 가능한 전압, 한 cycle에 처리하는 pixel 수에 따라 달라집니다."
date: 2026-12-18 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, benchmark, ppa]
topic: dtco
math: true
lang: ko
translation_key: dtco-18
series: dtco-from-scratch
series_order: 18
dtco_id: "18"
dtco_part: VI
image:
  path: /assets/img/posts/dtco/18-cover.png
  alt: "A와 B의 power 곡선이 두 번째와 세 번째 점 사이에서 교차합니다."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/18-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1120
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

배터리로 작동하는 카메라를 개발하는 팀에서 7 mW 이내로 동작하는 영상 필터 중 가장 빠른 제품을 찾고 있습니다. 다른 고객은 냉각에 여유가 있어 같은 필터에 15 mW까지 쓸 수 있습니다. 두 고객이 처리할 영상도, 물어본 내용도 같습니다. “두 제품 중 어느 쪽이 더 빠른가요?”

그런데 같은 그래프를 보고도 한쪽은 A를, 다른 쪽은 B를 주문할 만한 이유가 있습니다.

{% include dtco/notebook.html %}

## 같은 그래프를 가로와 세로로 읽어 보면

영상 필터 A와 B가 한 cycle에 처리하는 pixel 수는 같다고 합시다. 아래 그래프에서 점 하나가 **operating point** 하나입니다. 가로축은 해당 조건에서 timing을 만족하는 clock frequency이고 세로축은 정해 둔 영상을 처리할 때 쓰는 전체 전력입니다. 각 설계의 layout과 온도는 그대로 두고 공급 전압을 바꿔 가며 얻을 수 있는 예시입니다. 점과 점 사이는 직선으로 보간했습니다.

{% include dtco/diagram.html %}

7 mW에서 가로선을 그어 보세요. A는 1.50 GHz까지 올라가지만 B는 1.25 GHz에 그칩니다. 반면 15 mW에서는 B가 2.50 GHz까지 올라갑니다. A는 12 mW와 19 mW에서의 값 사이에 있겠죠. 두 점의 전력 차이 7 mW 중 3 mW를 더 쓸 수 있으니 주파수 차이인 0.50 GHz에도 같은 비율을 적용하면 됩니다.

$$
\begin{aligned}
f_A&=2.00+\frac{15-12}{19-12}(2.50-2.00)\\
&\approx 2.2143\ \mathrm{GHz}.
\end{aligned}
$$

이번에는 **같은 전력에서** B가 A보다 약 12.9% 더 빠릅니다. 두 제품의 순위가 바뀌는 지점은 1.75 GHz, 9.5 mW입니다. 성능이 몇 퍼센트 좋아졌다는 숫자 하나만으로는 두 고객이 각각 어떤 제품을 사야 할지 알 수 없습니다.

반대로 두 고객 모두 2.50 GHz가 꼭 필요하다면 어떨까요? 이번에는 세로선을 긋습니다. A는 19 mW, B는 15 mW가 필요합니다. **같은 주파수에서의 전력 절감률(iso-frequency power saving)**은 A 대비 약 21.1%입니다. 앞에서는 전력을 고정하고 주파수 차이를 A의 주파수로 나눴습니다. 이번에는 주파수를 고정하고 전력 차이를 A의 전력으로 나눕니다.

<details markdown="1">
<summary>증가율과 절감률의 기준은 무엇이고, 언제 주파수만으로 성능을 비교할 수 있을까요?</summary>

A를 기준으로 주파수 증가율과 전력 절감률을 각각 다음과 같이 정의합니다. 어느 쪽이든 값이 양수이면 B가 유리합니다.

$$
\begin{aligned}
G_f(P_0)&=\frac{f_B(P_0)}{f_A(P_0)}-1,\\
S_P(f_0)&=1-\frac{P_B(f_0)}{P_A(f_0)}.
\end{aligned}
$$

중간에 멈추지 않고 한 cycle에 pixel $b$개를 처리한다면 초당 처리량은 $bf$입니다. Pipeline 단계 수나 memory 대기 시간, architecture가 달라져 한 cycle에 실제로 처리하는 양이 달라졌다면 초당 처리한 pixel 수를 직접 비교해야 합니다. 동작 중에 쓰는 전체 전력을 이 처리량으로 나누면 pixel당 에너지가 나옵니다. 순간 전력은 낮아도 시간이 오래 걸리면 이미지 한 장을 처리하는 데 필요한 에너지는 오히려 커질 수 있습니다.

</details>

## 카메라에 필요한 건 높은 주파수일까, 빠른 영상 처리일까?

두 필터를 모두 2.50 GHz로 동작시키고, 한 cycle에 pixel 하나씩 처리한다고 합시다. 처음에는 pipeline을 채우는 시간이 걸립니다. 영상을 계속 보내면 처리량은 2.50 Gpixel/s에 가까워집니다. 이때 A는 초당 19 mJ, B는 15 mJ를 씁니다. 같은 시간 동안 실제로 처리한 pixel 수로 나누면 pixel 하나에 들어간 에너지를 알 수 있습니다.

$$
\begin{aligned}
E_A&=\frac{19\ \mathrm{mW}}{2.50\ \mathrm{Gpixel/s}}\\
&=7.6\ \mathrm{pJ/pixel},\\
E_B&=6.0\ \mathrm{pJ/pixel}.
\end{aligned}
$$

처리량이 같으니 전력 절감률과 에너지 절감률도 같습니다. 그런데 B에서 memory가 데이터를 제때 보내 주지 못하면 어떨까요? 세 cycle 동안 pixel을 하나씩 처리한 뒤 한 cycle을 기다리고, **대기 시간까지 포함한 평균 전력**은 여전히 15 mW라고 가정합시다. 실제로는 기다리는 동안 switching이 줄 수 있으니 전력을 다시 측정해야 합니다.

이제 B의 처리량은 $2.50\times 3/4=1.875$ Gpixel/s입니다. 한 pixel을 처리하는 데 **8.0 pJ**가 듭니다. 전력은 A보다 낮지만 같은 영상을 처리하는 데 필요한 에너지는 오히려 더 많습니다. 필터에서 소비한 에너지와 처리가 끝난 pixel 수를 *같은 시간 구간에서* 측정해야 하는 이유입니다. 짧은 영상이라면 pipeline을 채우고 마지막 pixel이 나올 때까지 배터리에서 쓴 에너지도 포함합니다.

<details markdown="1">
<summary>B가 데이터를 얼마나 자주 기다리면 에너지 절감 효과가 사라질까요?</summary>

B에서 전체 cycle 중 pixel 하나를 처리하는 cycle의 비율을 $q$라 합시다. 같은 주파수에서 A는 계속 매 cycle마다 pixel 하나씩 처리하므로 pixel당 에너지의 비는 다음과 같습니다.

$$
\frac{E_B}{E_A}=\frac{15}{19q}.
$$

두 필터의 평균 전력이 그대로라면 $q>15/19\approx 0.7895$여야 B가 에너지를 덜 씁니다. 그래도 처리량까지 같아지는 건 아닙니다. B가 한 cycle에 처리하는 양이 더 적다면 주파수를 더 높여야 처리량이 같아집니다. 그 주파수에서 timing을 만족하는지 확인하고 전력도 다시 측정해야 합니다.

</details>

## 필터의 전력은 어디까지 포함할까?

Block에서 쓰는 전력에는 cell과 배선의 switching power, cell 내부의 전력, leakage가 모두 포함됩니다. 어떤 입력으로 switching activity를 구했는지, clock gating을 어떻게 설정했는지, 동작 온도와 전력 집계 범위가 같은지 확인해야 합니다. Clock frequency만 맞춰 놓고 영상 처리를 쉬고 있을 때 전력을 재서는 고객이 궁금해한 답을 얻을 수 없습니다. Timing을 만족하지 못하거나 routing에 실패한 설계도 그 조건에서 동작한다고 볼 수 없습니다. 설계 제약과 배선 결과, 관련 report를 어디서 확인하는지는 [OpenROAD flow 실습](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html)에 나옵니다.

아래에서 두 고객의 전력 한도를 차례로 적용한 뒤 목표 주파수도 바꿔 보세요. 전력 한도를 나타내는 가로선과 목표 주파수를 나타내는 세로선은 서로 독립적으로 움직입니다.

첫 그래프의 동그라미는 전력 한도 안에서 선택할 수 있는 설정 중 가장 빠른 조합입니다. 보간한 교점이 움직여도 동그라미는 한동안 그대로 있죠. 동그라미가 옮겨가는 순간, 어떤 설정을 새로 쓸 수 있게 됐나요?

{% include dtco/experiment.html %}

## 보간한 지점에서 실제로 동작할 수 있을까?

Voltage regulator에 따라 설정할 수 있는 전압이 몇 개 안 될 수도 있습니다. 아래 다섯 가지 조합으로만 동작할 수 있다면 15 mW에서 A는 2.00 GHz가 한계입니다. B는 2.50 GHz까지 가능하니 25% 더 빠릅니다. 같은 데이터로 앞에서는 12.9%가 나왔죠. 반올림 때문이 아니라 하드웨어에서 어떤 설정까지 허용하는지에 대한 가정이 달라졌기 때문입니다.

7 mW에서는 B의 동그라미가 1.00 GHz에 머물고 A는 여전히 1.50 GHz로 동작합니다. 두 고객이 고를 제품은 앞과 같지만 두 경우 모두 실제 주파수 차이는 보간해서 구한 값보다 큽니다.

```python
from bisect import bisect_left

freq = [1, 1.5, 2, 2.5, 3]  # GHz
A, B = [4, 7, 12, 19, 28], [6, 8, 11, 15, 21]  # mW

def interp(x, xs, ys):
    assert all(a < b for a, b in zip(xs, xs[1:]))
    if not xs[0] <= x <= xs[-1]:
        raise ValueError("No bracket for this request")
    j = bisect_left(xs, x)
    if xs[j] == x:
        return ys[j]
    q = (x - xs[j-1]) / (xs[j] - xs[j-1])
    return ys[j-1] + q * (ys[j] - ys[j-1])

for cap in (7, 9.5, 15):
    fa, fb = (interp(cap, p, freq) for p in (A, B))
    print(cap, round(fa, 4), round(fb, 4), round(100*(fb/fa-1), 2))
assert interp(9.5, A, freq) == interp(9.5, B, freq) == 1.75
print("Saving at 2.5 GHz:", 100*(1-interp(2.5, freq, B)/19))
```

실제 sweep에서는 결과가 들쭉날쭉하거나 주파수를 높여도 전력이 계속 증가하지 않을 수 있습니다. 전력으로 주파수를 역산하기 전에 각 실행 결과부터 확인하세요. 같은 제약을 만족하면서 더 빠르고 전력까지 적게 쓰는 조합이 있다면 더 느린 쪽을 고를 이유가 없습니다. 두 설계의 차이가 같은 조건에서 반복 실행할 때의 편차보다 작다면 교차점부터 구하지 말고 다시 측정하는 편이 좋습니다.

## 설계를 고정할까, 공정에 맞게 다시 설계할까?

B에서 via 저항만 낮추면 어떤 효과가 있을까요? 두 공정에서 모두 허용하는 layout을 고른 다음 parasitic을 추출하는 모델에서 via 저항만 바꿉니다. Cell과 배선을 그대로 둔 채 timing과 전력을 다시 계산하면 **현재 설계에서** 저항이 낮아진 효과만 따로 알 수 있습니다. 공정 모델을 통째로 바꾸면 다른 parasitic도 달라질 수 있습니다. Cell 크기나 pin 위치가 호환되지 않으면 같은 layout으로 비교하기도 어렵습니다.

저항이 낮아진 덕에 buffer를 하나 빼도 된다면 그만큼 input capacitance가 줄고 cell을 배치할 자리도 생깁니다. 이때는 기능과 면적 한도를 같게 두고 비슷한 시간과 자원을 들여 synthesis부터 placement, routing까지 다시 해 봅니다. 공정별로 설계를 얼마나 더 개선할 수 있는지 알아보는 겁니다. 이렇게 얻은 최적점은 원래 곡선과 구분해서 표시해야 합니다. 이웃한 점 두 개가 서로 다른 layout에서 나온 결과일 수 있기 때문입니다. 이미 만든 칩에서 전압을 바꾼다고 cell의 위치가 달라지지는 않으니까요.

{% include dtco/diagram.html panel="2" %}

[imec과 Arm의 backside power delivery 비교 연구](https://www.imec-int.com/en/articles/backside-power-delivery-options-dtco-study)도 좋은 예입니다. 배선에 쓸 수 있는 공간과 실제 개선 폭은 cell architecture와 설계 목표에 따라 달라집니다. 전원망을 뒤쪽으로 옮겼을 때 어떤 이점이 있을지는 소자 전류만으로 예측하기 어렵습니다.

<details markdown="1">
<summary>연습: 전력을 24 mW까지 쓸 수 있는 고객에게 이 그래프만 보고 제품을 추천해도 될까요?</summary>

A는 24 mW보다 낮은 쪽과 높은 쪽에 모두 데이터가 있지만 B의 마지막 점은 21 mW입니다. 그래도 B가 한도 안에서 적어도 3 GHz로 동작한다는 건 압니다. 보간한 A의 주파수는 3 GHz에 못 미치므로 이미 확인한 B의 동작 속도가 A의 추정치보다 빠릅니다. 다만 24 mW에서 B의 최고 속도나 정확한 개선율까지는 알 수 없습니다. B에서 허용하는 다음 설정의 결과를 요청하거나 3 GHz가 실제 상한인지 확인해야 합니다.

</details>

## Threshold voltage가 같으면 leakage도 같을까?

Block을 비교할 때는 전력이나 주파수를 같게 뒀습니다. 공정 개발팀이 설계에 들어가기 전에 transistor만 비교해서도 어느 쪽이 유리할지 알 수 있을까요? 소자 특성표를 나란히 놓을 때도 무엇을 같게 두느냐에 따라 결론이 달라집니다.

Transistor를 비교할 때 leakage current $I_{\rm off}$를 맞추는 이유는 off 상태에서 전류가 똑같이 새는 조건에서 어느 쪽이 더 큰 전류를 공급할 수 있는지 보려는 겁니다. Drain과 gate의 bias, 온도, 전류를 어떤 기준으로 나눴는지까지 밝혀야 합니다. Transistor 하나당 비교할 때와 layout의 단위 폭당 비교할 때 결과가 다를 수 있습니다. 반면 threshold voltage를 맞춰 비교하려면 추출 방법부터 같아야 합니다. 그래도 subthreshold slope가 다르면 leakage는 다를 수 있습니다. 어느 쪽을 기준으로 삼아도 카메라의 전체 전력이 같아지지는 않습니다.

예를 들어 drain bias와 온도가 같은 두 NMOS를 비교해 볼까요? 여기서는 정해진 소자 폭에서 전류가 1 µA에 도달할 때의 gate 전압을 threshold voltage라고 하겠습니다. 두 소자 모두 300 mV에서 이 전류가 흐릅니다. 그 아래 구간에서는 전류를 log scale로 그렸을 때 직선이 나온다고 가정합니다. 전류가 열 배 달라질 때 gate 전압이 얼마나 변하는지를 **subthreshold swing** $S$로 나타냅니다. Gate 전압을 source 전압까지 내릴 때도 두 소자의 swing이 각각 75, 100 mV/decade로 일정하다고 합시다.

{% include dtco/diagram.html panel="3" %}

전압을 300 mV 내리면 첫 번째 소자의 전류는 만분의 일로, 두 번째는 천분의 일로 줄어듭니다. Off current가 각각 0.1 nA와 1 nA로 달라지죠. 두 번째 소자의 swing은 그대로 두고 leakage를 첫 번째 소자와 같게 맞추려면 이쪽도 만분의 일로 줄어야 하니 기준 전류에 도달하는 전압이 400 mV여야 합니다. **비교 조건 자체가 달라지는 셈입니다.** 이때 on current가 얼마나 바뀔지는 실제 transfer curve를 더 봐야 합니다. Subthreshold 구간의 직선을 strong inversion까지 그대로 연장해 계산할 수는 없습니다. [Chenming Hu의 교재 7장 중 leakage와 scaling을 다룬 부분](https://www.chu.berkeley.edu/wp-content/uploads/2020/01/Chenming-Hu_ch7.pdf)도 참고해 보세요.

On current가 커진 덕분에 카메라 필터가 같은 전력으로 더 빠르게 동작하려면 clock 주기를 결정하는 path의 delay를 줄여야 합니다. 가장 느린 path에서 gate를 하나만 바꿀 수 있다고 합시다. 그 path에서 줄인 시간만큼 필터의 clock 주기도 줄일 수 있을까요?
