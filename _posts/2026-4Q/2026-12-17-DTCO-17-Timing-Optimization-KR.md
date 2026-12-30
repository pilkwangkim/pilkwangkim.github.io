---
title: "DTCO 17 · Gate 크기와 buffer 수를 조절해 setup과 hold를 모두 맞추려면?"
description: "Clock tree는 그대로 두고 신호가 늦게 오는 경로와 너무 일찍 오는 경로를 함께 고쳐 봅니다. 어느 gate를 키우고 어느 경로에 buffer를 넣어야 할까요?"
date: 2026-12-17 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, buffering, gate-sizing, ispd-2027]
topic: dtco
math: true
lang: ko
translation_key: dtco-17
series: dtco-from-scratch
series_order: 17
dtco_id: "17"
dtco_part: V
image:
  path: /assets/img/posts/dtco/17-cover.png
  alt: "경로 A와 B의 신호가 공통 logic을 통과해 D에 도착하는 회로"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/17-mobile-cover.png
  mobile_width: 1280
  mobile_height: 876
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Clock 주기가 300 ps이고 받는 쪽에 clock이 20 ps 늦게 도착하던 두 register를 다시 생각해 봅시다. 이번에는 clock tree를 바꿀 수 없습니다. 새 데이터로 인해 D가 바뀌어도 되는 가장 이른 시각은 45 ps이고, 275 ps까지는 새 값이 정해져야 합니다.

이 두 조건은 같은 D에 적용됩니다. 이번 clock edge가 도착하는 20 ps에 hold time 20 ps와 여유 시간 5 ps를 더하면 D가 바뀌어도 되는 가장 이른 시각이 나옵니다. 다음 edge가 도착하는 320 ps에서 setup time 35 ps와 여유 시간 10 ps를 빼면 새 값이 정해져야 하는 마감 시각이 나옵니다.

두 경로 중 느린 쪽을 A, 빠른 쪽을 B라고 합시다. 두 경로의 신호는 같은 gate를 거쳐 D에 도착합니다. A는 늦으면 295 ps, B는 빠르면 40 ps에 신호가 도착합니다. A는 20 ps 늦고 B는 5 ps 빠릅니다. B는 더 빨라지지 않게 하면서 A만 앞당기려면 어디를 고쳐야 할까요?

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Gate를 키우면 앞단도 영향을 받습니다

경로 A의 gate U에 쓸 drive strength $x$를 1, 2, 3, 4 중에서 고릅니다. U의 출력에 연결된 load는 그대로입니다. 전류를 공급하는 능력이 $x$에 비례한다면 U의 delay 중 출력 load에 따라 달라지는 부분은 대략 $100/x$ ps로 줄어든다고 볼 수 있습니다. 하지만 보통 크기를 키우면 input capacitance도 커집니다. 크기를 한 단계 올릴 때마다 바로 앞단의 delay가 20 ps씩 늘어난다고 가정합시다.

왜 한쪽은 빨라지고 다른 쪽은 느려질까요? 출력의 외부 capacitance가 같고 전압이 변하는 폭도 같다면 U가 옮겨야 할 전하량은 거의 같습니다. 전류가 두 배라면 그만큼의 전하를 옮기는 데 걸리는 시간은 절반입니다. 반면 channel의 폭이 커지면 앞단 배선에 연결된 gate의 면적은 대개 더 커집니다. 앞단 driver가 공급할 수 있는 전류는 그대로인데 충전해야 할 전하량은 늘어나는 거죠. 아래 식에서는 두 효과를 따로 계산합니다. Library의 모든 delay가 이 식을 따른다는 뜻은 아닙니다.

앞단에 원래 걸리던 시간을 포함해 나머지 부분에 걸리는 시간은 195 ps로 고정합니다. 그러면 이 예에서 가장 늦은 도착 시각은 다음과 같습니다.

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

식을 미분하면 기울기는 $20-100/x^2$입니다. $x=\sqrt{5}$에서 기울기가 사라지고 이때 이차 미분값 $200/x^3$은 양수입니다. 실제로 고를 수 있는 양옆의 크기를 비교해 보세요. 크기가 2이면 265 ps, 3이면 약 268.33 ps입니다. 실제 library를 쓸 때는 연속적인 최적값보다 고를 수 있는 cell의 종류, 입력 slew와 parasitic 성분이 중요합니다.

</details>

## Delay가 필요한 곳에만 buffer 넣기

신호가 너무 빨리 오는 경로 B에 **buffer**를 넣어 봅시다. Buffer는 입력과 같은 논리값을 출력하는 cell입니다. Buffer 자체에 delay가 있지만 구동 능력이 약한 driver가 큰 capacitance를 직접 충전하지 않아도 되게 해 줍니다. 길고 load가 큰 배선에서는 buffer를 넣었더니 오히려 receiver에 신호가 **더 빨리** 도착할 수도 있습니다. 지금은 경로가 짧아서 하나씩 추가하고 다시 계산할 때마다 가장 이른 도착 시각은 8 ps씩, 가장 늦은 도착 시각은 16 ps씩 늦춰진다고 합시다.

{% include dtco/diagram.html panel="2" %}

B에 넣는 buffer 수를 $m$이라고 합시다. 빠른 경로도 setup을 확인하려면 가장 늦은 도착 시각을 알아야 합니다. Buffer가 없을 때 이 시각을 230 ps로 가정하겠습니다. 그러면 B를 거쳐 D에 도착하는 가장 이른 시각은 $40+8m$ ps, 가장 늦은 시각은 $230+16m$ ps입니다. 하나를 넣으면 빨라도 48 ps에 D에 변화가 나타나고 늦어도 246 ps까지는 새 값이 정해집니다. 그런데 세 개를 넣으면 도착 시각이 278 ps까지 늦어질 수 있습니다. Hold를 고치려다 setup 문제가 생긴 셈입니다.

여기서는 U의 크기와 관계없이 A를 따라 전달되는 변화가 100 ps 전에는 D에 도달하지 않는다고 가정합니다. 따라서 buffer가 없을 때부터 네 개일 때까지는 B가 가장 이른 도착 시각을 결정합니다. 가장 늦은 시각은 A와 B의 도착 시각 중 큰 값입니다. 입력 slew가 바뀌어도 두 경로가 함께 지나는 gate의 delay는 일정하다고 가정했습니다. 두 경로가 **합류한 뒤에** buffer를 넣으면 양쪽 모두 영향을 받으므로 이 가정은 더 이상 맞지 않습니다.

먼저 Stress를 끈 상태에서 파란 점을 보세요. U의 크기별로 A를 거친 신호가 가장 늦게 도착하는 시각입니다. B는 U를 지나지 않으므로 주황색 선은 수평입니다. Buffer 수를 바꿔 이 선을 움직여 보세요. 선택한 크기에서 두 값 중 더 늦은 시각으로 setup slack을 계산합니다.

{% include dtco/experiment.html %}

가능한 조합은 몇 가지일까요? Hold를 만족하려면 buffer가 적어도 하나 필요합니다. 반면 B에서 setup을 만족하려면 두 개까지만 넣을 수 있습니다. A에서는 크기가 2와 3일 때만 점이 마감 시각을 나타내는 점선 아래에 있습니다. 따라서 가능한 조합은 네 가지입니다. 크기를 한 단계 키우는 데 드는 면적과 buffer 한 개의 면적이 같다면 어떤 조합이 추가 면적을 가장 적게 쓸까요?

<details markdown="1">
<summary>한 번에 하나씩 고칠 때 중간 결과를 어떻게 판단할까?</summary>

크기 2에 buffer 한 개를 쓰면 추가 면적은 두 단위입니다. 크기 1에 buffer가 없는 상태에서 한 번에 하나씩만 바꿔 보죠. Buffer만 넣으면 hold는 만족하지만 setup slack은 여전히 −20 ps입니다. 크기만 바꾸면 setup은 만족하지만 hold slack이 −5 ps입니다. 중간에 조건을 하나라도 위반하면 변경을 무조건 취소하는 방식으로는 어느 쪽도 시도할 수 없습니다. 중간에는 위반 정도가 줄었는지 보고, 최종 설계에서는 모든 조건을 다시 확인하는 방법을 생각해 볼 수 있습니다.

</details>

## 한 corner에서 통과했다고 끝이 아닙니다

**Mode**는 회로가 평소처럼 동작하는지, scan test를 수행 중인지처럼 어떤 방식으로 동작하는지를 구분합니다. **Corner**는 소자 모델, 전원 전압, 온도, 배선 parameter 등 계산에 적용하는 조건입니다. **Multi-corner, multi-mode**(MCMM) 분석에서는 실제로 필요한 mode와 corner 조합마다 timing을 검사합니다. 한 mode에서 동작하는 경로가 다른 mode에서는 꺼져 있을 수 있습니다. 데이터가 빨라지는 조건에서 clock 도착 시각도 달라질 수 있으므로 데이터의 delay만 보고 hold를 판단하면 안 됩니다.

이번에는 Stress를 켜 보세요. 가장 늦은 도착 시각은 12 ps 늦춰지고 가장 이른 시각은 4 ps 앞당겨집니다. 지켜야 하는 시각은 그대로입니다. 일부러 불리한 조건을 만들어 본 것으로, 특정 공정 corner를 모델링한 수치는 아닙니다. 크기 2에 buffer 한 개를 썼을 때 원래는 setup slack이 10 ps, hold slack이 3 ps였습니다. 이제 각각 −2, −1 ps입니다. Buffer를 하나 더 넣으면 hold 문제는 해결되지만 A의 도착 시각은 277 ps 그대로입니다.

<details markdown="1">
<summary>모든 조합을 비교해 두 분석을 모두 통과할 수 있는 최소 주기 찾기</summary>

크기를 한 단계 올리거나 buffer를 하나 넣을 때마다 면적이 한 단위씩 늘어난다고 가정합니다. 여기서 비용은 추가 면적만 따집니다. 전력을 계산한 값은 아닙니다. 먼저 주기를 최소화하고 주기가 같을 때는 비용이 적은 쪽을 고릅니다. 주기를 늘린 만큼 setup에서 허용하는 마지막 시각도 늦어집니다. Hold 조건은 달라지지 않습니다.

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

주어진 선택지로는 300 ps에서 두 분석을 모두 통과할 수 없습니다. 주기가 302 ps이고 크기가 2일 때 buffer 두 개를 넣으면 가장 불리한 경우에 setup은 여유 없이 간신히 통과하고 hold slack은 7 ps입니다. 반드시 300 ps를 지켜야 하는 설계라면 다른 수정 방법을 찾아야 합니다.

</details>

## 이미 배치한 설계에서 무엇을 바꿀 수 있을까?

**Timing closure**란 지정한 timing 조건을 모두 만족하도록 설계를 마무리하는 일입니다. 더 큰 cell을 넣으려면 이웃 cell을 옮겨야 할 수도 있습니다. Buffer 하나에도 배치 규칙을 지킬 수 있는 자리와 앞뒤 net을 연결할 배선 공간이 필요합니다. Threshold voltage가 낮은 cell로 바꾸면 대체로 drive strength가 커지지만 leakage도 늘어납니다. Library에서 threshold가 다른 여러 cell을 골라 쓸 수 있다면 이런 선택이 **multi-Vt** 최적화에 해당합니다. 크기와 pin 위치가 맞아 그대로 바꿔 넣을 수 있는 cell이라도 timing과 전력은 다시 계산해야 합니다.

{% include dtco/diagram.html panel="3" %}

맨 위 줄에는 cell을 놓을 수 있는 site가 열 개 있습니다. U는 두 칸을 차지하고, drive strength가 더 큰 버전은 세 칸짜리밖에 없다고 합시다. 빈 곳은 두 칸이지만 U 바로 옆은 둘 다 차 있습니다. 이대로 U를 오른쪽으로 늘리면 X와 겹칩니다. X를 움직일 수 있다면 오른쪽으로 한 칸 옮기고 그 자리에 U를 늘려 넣으면 됩니다. 작은 buffer 하나가 들어갈 자리도 한 칸 남습니다. 반면 X와 왼쪽 driver가 모두 고정되어 있다면 빈칸 수는 같아도 상황이 달라지죠. 이 그림은 배치 예시입니다. Site 수는 앞서 timing 문제에서 가정한 면적 단위와 별개입니다.

X가 이 줄 위에 있는 다른 register로 신호를 보낸다고 합시다. X의 논리 기능과 drive strength를 그대로 둬도 위치가 달라지면 배선이 길어질 수 있습니다. Load가 늘어나면 X 자체의 delay도, 다음 cell에 입력되는 신호의 slew도 달라질 수 있습니다. U를 지나는 경로만 골라서 timing report를 보면 이 register에 생긴 문제를 놓치게 됩니다.

<details markdown="1">
<summary>배선을 다시 연결한 뒤에도 효과가 있는지 확인하기</summary>

원래의 path report에 launch pin과 capture pin, mode와 corner, clock 경로에서 걸린 시간을 함께 기록해 둡니다. 수정한 뒤에는 새 cell이 배치 규칙에 맞게 들어갔는지 확인하세요. 기존 경로에서 앞단 driver에 연결된 입력 capacitance가 어떻게 바뀌었는지, cell과 배선에서 걸린 시간이 각각 얼마나 달라졌는지 비교합니다. 이번에는 **해당 endpoint로 범위를 제한하지 말고** setup과 hold가 가장 불리한 경로를 다시 구하세요. 최악의 endpoint가 바뀌었다면 두 결과가 모두 필요합니다. 하나는 고친 곳에서 무엇이 달라졌는지, 다른 하나는 지금 설계의 성능을 어디에서 제한하는지 알려 줍니다.

</details>

일반적인 OpenROAD 설계에서 쓸 수 있는 sizing, buffer 추가, threshold 변경 방법은 [Resizer 문서](https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html)에 나옵니다. 수정한 cell을 규칙에 맞게 재배치하기 전후로 timing이 어떻게 달라졌는지 비교하세요. 배선과 parasitic 추정값을 갱신하고 영향을 받는 도착점을 모두 살펴야 합니다. 신호가 바뀌는 데 허용된 최대 시간과 load 제한도 확인해야 합니다. 실제로 연결할 수 없는 배선을 가정한 결과에서 slack이 좋아졌다고 수정을 끝낼 수는 없습니다.

[ISPD 2027 대회](https://github.com/ABKGroup/ISPD27-Contest)에서는 clock tree를 만든 뒤 이 문제를 풉니다. 바꿀 수 있는 항목과 채점 기준은 대회 규칙으로 따로 정해져 있습니다. {% include dtco/ispd.html %}에서는 공개 설계의 timing과 비용 보고서를 실제로 읽어 봅니다. 여기서 가정한 면적 단위는 대회 점수가 아닙니다.

## 세 번째 buffer를 그대로 둘까?

처음 분석한 조건에서는 크기 2에 buffer 두 개면 이미 통과합니다. 동료가 하나 더 넣으면 hold 여유가 8 ps 더 생긴다고 합니다. 어느 도착점부터 확인하겠습니까?

<details markdown="1">
<summary>Hold 여유가 늘어난 바로 그 지점의 setup부터 확인하세요</summary>

Buffer가 두 개면 B는 늦어도 262 ps에 도착합니다. 265 ps에 오는 A보다 조금 빠릅니다. 그런데 세 개를 넣으면 B가 278 ps에 도착해 오히려 더 늦은 경로가 됩니다. 이 지점의 setup slack은 10 ps에서 −3 ps로 떨어집니다. 기존 critical path인 A만 확인하면 이런 문제를 놓칩니다.

</details>

Gate를 키우고 buffer를 추가하면 배치할 공간이 충분해도 전력 소모가 늘 수 있습니다. 신호가 바뀔 때마다 충·방전하는 capacitance와 leakage가 달라지기 때문입니다. 두 설계를 비교하려면 어떤 수정까지 허용할지 정하고 같은 timing 조건과 workload를 적용해야 합니다. 더 빠른 설계가 전력도 더 많이 쓴다면 **같은 전력 한도 안에서는** 어느 쪽이 더 빠를까요?
