---
title: "DTCO 19 · Gate 크기를 바꾸면 어느 경로가 가장 느려질까?"
description: "Gate 하나를 키우면 갈림길 앞의 공통 배선을 통해 다른 경로의 delay까지 달라집니다. 전력과 면적 한도 안에서 gate 크기와 buffer 유무를 함께 결정해 봅니다."
date: 2026-12-19 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, optimization, ppa]
topic: dtco
math: true
lang: ko
translation_key: dtco-19
series: dtco-from-scratch
series_order: 19
dtco_id: "19"
dtco_part: VI
image:
  path: /assets/img/posts/dtco/19-cover.png
  alt: "한 driver가 크기를 바꿀 수 있는 gate와 buffer를 넣을 수 있는 다른 갈래를 함께 구동합니다."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/19-mobile-cover.png
  mobile_width: 1280
  mobile_height: 904
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Timing report를 보니 delay를 20 ps 줄여야 합니다. 가장 느린 path가 100 ps입니다. 이 path의 마지막 gate를 drive strength가 두 배인 cell로 바꾸고 다시 확인해 보니 70 ps가 나왔습니다. 이제 끝난 걸까요?

바로 다음 줄을 보니 원래 76 ps였던 다른 path가 84 ps로 늘었습니다. Gate는 빨라졌지만 block은 여전히 목표인 80 ps를 맞추지 못했습니다.

{% include dtco/notebook.html %}

## Gate 하나를 키우면 다른 경로도 느려지는 이유

Driver 하나의 출력이 두 갈래로 나뉘고 그중 한쪽에 크기를 바꾸려는 gate가 있다고 합시다. Gate를 키우면 출력 전류가 커지는 대신 앞단의 공통 net에 연결된 input capacitance도 커집니다. 이 net에서 생기는 추가 delay는 두 path에 모두 반영되지만 출력 전류가 커져서 유리한 건 한쪽뿐입니다. 중간에 buffer를 넣으면 앞단에서 직접 구동해야 하는 load를 일부 덜어 줄 수 있습니다. 그 대신 cell이 하나 더 필요하고 그 cell의 timing arc도 고려해야 합니다. 실제 [gate resizer](https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html)가 하는 일들입니다.

{% include dtco/diagram.html %}

선택할 수 있는 gate 크기는 $u=1,2,3,4$ 네 가지입니다. 또 다른 변수 $b$는 배선을 그대로 둘지(0), buffer를 넣을지(1) 정합니다. 두 효과를 모두 반영한 **전체 path delay**가 아래와 같다고 가정해 봅시다. 계산하기 쉽게 만든 예시이고 단위는 ps입니다.

$$
\begin{aligned}
D_1 &= 40+60/u,\\
D_2 &= 68+8u-b(7+3u),\\
D &= \max(D_1,D_2).
\end{aligned}
$$

첫 번째 식은 gate를 키울 때 늘어나는 input capacitance까지 고려한 전체 delay입니다. 여기서는 다른 갈래에 buffer를 넣어도 $D_1$은 그대로라고 가정합니다.

두 번째 식에서 gate를 한 단계 키우면 $D_2$는 buffer가 없을 때 8 ps, 있을 때 5 ps 늘어납니다. 이 차이가 어디서 왔을까요? 그림 1에서 buffer는 크기를 바꾸는 gate와 **다른 갈래**에 있습니다. 따라서 공통 driver는 여전히 그 gate의 input capacitance를 충전해야 합니다.

예를 들어 한 단계마다 공통 net에서 5 ps가 더 걸리고, 신호의 전환이 느려져 두 번째 갈래의 후단에서 3 ps가 더 걸린다고 해 봅시다. Buffer가 후단에 가파른 신호를 전달해 이 3 ps를 없앤다고 가정하면 기울기는 8에서 5로 바뀝니다. 크기와 무관한 지연도 7 ps 줄어든다고 두면 두 번째 식이 나옵니다. 이 값들은 예제의 가정입니다. 실제 회로에서는 buffer를 넣으면 공통 driver의 부하도 달라질 수 있으니 두 경로를 모두 다시 계산해야 합니다.

두 path 중 더 긴 delay를 block의 delay로 볼 수 있는 건 신호가 출발하는 시각과 도착해야 하는 시각이 같고 clock 관련 항도 같기 때문입니다. 도착 시한이 다르면 delay가 가장 긴 path와 slack이 가장 작은 path가 다를 수 있습니다.

두 신호가 각각 얼마나 일찍 또는 늦게 도착하는지 비교해 봅시다. Gate를 키우기 전에는 첫 번째 경로가 20 ps 늦고 두 번째 경로는 4 ps의 여유가 있었습니다. Gate를 키우자 첫 번째 경로에는 10 ps의 여유가 생겼지만, 이번에는 두 번째 경로가 4 ps 늦습니다. 가장 늦은 신호를 기준으로 보면 부족한 시간이 20 ps에서 4 ps로 줄었습니다. 한 경로에서는 30 ps를 줄였는데 block 전체로는 16 ps밖에 줄지 않은 이유는 **가장 느린 경로가 바뀌었기 때문입니다**.

공통 도착 시한이 $T$이면 각 path의 slack은 $T-D_i$이고, 그중 가장 작은 값이 $T-\max_i D_i$입니다. 이 값이 음수이면 그만큼 시간이 더 필요한 거죠.

{% include dtco/diagram.html panel="2" %}

크기 4를 선택하면 첫 번째 path는 55 ps로 가장 빠릅니다. 하지만 buffer가 없으면 두 번째 path가 100 ps까지 늘어납니다. Buffer 없이 네 가지 중에서 고른다면 크기 2가 최선입니다. 크기를 2에서 4로 키우면 해당 gate를 지나는 path는 15 ps 빨라지지만 block은 16 ps나 느려집니다. 처음에 가장 느렸던 path만 계속 봤다면 놓치기 쉬운 변화입니다.

## 변수를 1% 바꾸면 결과는 얼마나 달라질까?

양수이고 연속적으로 조절할 수 있는 변수 $x$와 양수인 결과값 $y$가 있을 때, 특정 동작점에서 **normalized sensitivity**를 다음과 같이 정의합니다.

$$
S_{yx}=\frac{\partial\ln y}{\partial\ln x}
=\frac{x}{y}\frac{\partial y}{\partial x}.
$$

이 값이 $-0.6$이면 다른 독립변수를 고정하고 $x$를 1% 늘릴 때 $y$는 약 0.6% 줄어듭니다. 실제 공정에서 그만큼 조절할 수 있는지는 별개의 문제입니다. 또 이 값만으로 $x$를 두 배로 늘렸을 때의 결과까지 예측할 수는 없습니다.

왜 log를 쓸까요? 기울기를 ps/Ω으로 적을 때와 ps/kΩ으로 적을 때는 숫자가 달라집니다. 대신 delay가 몇 % 변했는지를 저항이 몇 % 변했는지로 나누면 단위가 사라집니다. 식으로 쓰면 $(\Delta y/y)/(\Delta x/x)=(x/y)(\Delta y/\Delta x)$입니다. 양수인 값이 아주 조금 바뀔 때 상대 변화량은 log를 취한 값의 변화량과 거의 같습니다.

Buffer가 없고 gate 크기를 연속적으로 바꿀 수 있다고 합시다. 처음 크기에서 가장 느린 path의 기울기는 크기 한 단위당 $-60$ ps입니다. 접선을 다음 크기까지 연장하면 40 ps가 나오겠죠. 하지만 곡선이 휘어 있으니 첫 번째 path만 해도 실제로는 70 ps가 걸립니다. 게다가 이때는 다른 path가 더 느립니다. 접선을 너무 멀리까지 연장한 것도 잘못이지만, 어느 path가 더 느린지 다시 확인하지 않은 것도 문제입니다.

<details markdown="1">
<summary>소자의 물리적 특성이 그대로여도 미분값의 부호가 바뀌는 이유</summary>

잠시 $u$를 연속적으로 바꿀 수 있다고 가정하고 $b=0$으로 둡니다. 두 곡선이 만나는 $u=1.5$보다 작을 때 block delay의 미분값은 $-60/u^2$이고, 클 때는 $8$입니다. 교차점에서는 양쪽 기울기가 달라 미분값을 하나로 정할 수 없습니다. $u=1$에서 normalized sensitivity는 $-0.6$인데, $u=2$에서는 $16/84$로 양수가 됩니다.

교차점에서 양쪽으로 0.1씩 움직여 보세요. $u=1.4,1.5,1.6$일 때 delay는 각각 약 82.86, 80, 80.8 ps입니다. 양 끝 두 점을 이은 직선은 오른쪽으로 내려갑니다. 그런데 이걸 보고 크기를 키우면 오히려 delay가 **늘어납니다**. 양쪽 모두 교차점보다 느린데 왼쪽에서 더 많이 느려졌을 뿐입니다.

곡선이 매끄럽다면 기준값에서 조금씩 늘리거나 줄여 두 번 더 계산합니다. 두 결과 $y_+$와 $y_-$가 각각 $x e^h$와 $x e^{-h}$에서 얻은 값이라면 다음과 같이 근사할 수 있습니다.

$$
S_{yx}\approx\frac{\ln(y_+/y_-)}{2h}.
$$

변화 폭을 절반으로 줄여 다시 계산해 보세요. 추정값이 크게 달라진다면 timing을 결정하는 path가 바뀌었는지, 설계 도구가 다른 layout을 선택했는지 확인합니다. 같은 조건에서 반복했을 때의 편차와도 비교해야 합니다. 음수도 될 수 있는 slack은 값의 차이로 비교하고, sheet 수나 cell 크기는 실제 선택 가능한 단계별로 비교합니다.

</details>

## Buffer를 넣으면 gate 크기의 영향도 달라질까?

두 번째 path에 buffer를 넣으면 크기 1에서는 delay가 10 ps 줄고 크기 2에서는 13 ps 줄어듭니다. 네 번의 계산으로 두 변수의 **interaction**을 구할 수 있습니다. Buffer를 넣었을 때의 delay 변화량을 비교하면 차이는 $-3$ ps입니다. Gate 크기를 1에서 2로 바꿨을 때 buffer의 효과가 그만큼 더 커졌다는 뜻입니다.

이번에는 두 path 중 더 긴 delay를 비교해 봅시다. 크기 1에서는 path 1이 여전히 100 ps라서 buffer를 넣어도 block 전체로는 **전혀 빨라지지 않습니다**. 반면 크기 2에서는 buffer 덕분에 최대 delay가 84 ps에서 71 ps로 줄어듭니다. Block에서 계산한 interaction은 $-13$ ps입니다. 이 차이가 커 보이는 이유 중 하나는 두 값 중 큰 쪽만 골라 비교했기 때문입니다. 여기서 곧바로 소자 내부에 새로운 물리 현상이 있다고 결론 내리면 안 됩니다.

{% include dtco/diagram.html panel="3" %}

<details markdown="1">
<summary>세 가지 조합만 실험해도 같은 결론을 얻을 수 있을까요?</summary>

두 가지를 함께 바꾸는 실험을 빼 봅시다. 나머지 세 경우만 보면 gate를 키워서 16 ps를 줄였고 buffer를 넣어도 효과가 없습니다. 두 효과를 단순히 더하면 84 ps가 나오니 buffer는 더 검토하지 않을지도 모릅니다. 그런데 생략한 조합만이 유일하게 도착 시한을 지킵니다.

결과를 $Y$라 하면 여기서 말하는 interaction은 **두 변화량의 차이**입니다.

$$
\begin{aligned}
I={}&[Y(2,1)-Y(2,0)]\\
&-[Y(1,1)-Y(1,0)].
\end{aligned}
$$

단위는 %가 아니라 ps입니다. 두 변수를 각각 $-1,+1$로 표시해 regression을 하면 두 변수를 곱한 항의 계수는 $I/4$입니다. 첫 번째 괄호에서 두 변수의 곱은 음수에서 양수로 바뀌고, 두 번째 괄호에서는 양수에서 음수로 바뀝니다. 두 변화량을 빼면 곱에 붙은 계수의 네 배가 남습니다. 직접 구한 차이를 회귀계수와 비교하기 전에 변수를 어떻게 표현했는지 확인하세요. [NIST의 full factorial 실험 설명](https://www.itl.nist.gov/div898/handbook/pri/section3/pri333.htm)도 참고할 만합니다.

</details>

공정을 비교할 때도 실제로 서로 독립인 변수부터 골라야 합니다. Contacted gate pitch에 따라 가능한 layout이 달라집니다. Sheet 폭과 개수는 전류와 전하에 함께 영향을 주고, equivalent oxide thickness와 work function 모두 threshold voltage에 영향을 줄 수 있습니다. Threshold voltage를 목표값에 맞춘다면 어떤 변수를 다시 조절했는지도 밝혀야 합니다. 구조가 바뀌면 access resistance와 배선의 parasitic도 다시 계산합니다. 저항이 낮아져 이미 커진 전류를 같은 이유로 한 번 더 키우면 효과를 중복해서 계산하게 됩니다.

일곱 가지 독립변수를 각각 두 수준으로 설정하면 모든 조합을 확인하는 데 $2^7=128$번의 실험이 필요합니다. [Fractional factorial design](https://itl.nist.gov/div898/handbook/pri/section3/pri3345.htm)에서는 일부 효과를 따로 구분하기 어려워지는 대신 실험 횟수를 줄일 수 있습니다. 어떤 interaction은 반드시 구분해야 하는지부터 정해야 합니다.

## 전력과 면적 한도를 만족하는 조합 고르기

모든 설계가 동작할 수 있을 만큼 낮은 주파수에서 전력을 비교합니다. 전력은 mW 단위로 $P=4+1.5u+2b$이고, cell을 배치하는 데 site가 $u+b$개 필요하다고 합시다. 면적 한도를 넘는 조합은 제외하되, 목표 delay를 맞추려면 전력이 얼마나 더 필요한지 보려고 느린 조합은 일단 남겨 둡니다. 남은 두 설계 중 한쪽이 전력과 delay 모두 상대보다 나쁘지 않고 적어도 한 항목에서 더 좋으면 상대를 **지배한다(dominates)**고 합니다. 이 기준으로 다른 설계에 지배되는 조합을 모두 빼고 남은 점들이 이번 실험의 **Pareto frontier**입니다.

Site를 세 개까지 쓸 수 있다고 합시다. 크기 1에 buffer를 더하면 7.5 mW에 100 ps가 걸립니다. Buffer 없이 크기 2를 쓰면 같은 공간을 쓰고도 7 mW에 84 ps면 됩니다. 앞의 조합은 제외해도 되겠죠. 하지만 buffer 없는 크기 1은 5.5 mW라서 후보에 남습니다. 더 느린 대신 전력을 덜 쓰니까요.

전력 한도를 8.5에서 9 mW로 높이면서 빨간 점을 보세요. 한도를 바꿨다고 gate 자체가 빨라지지는 않습니다. 선택할 수 있는 조합이 하나 더 생긴 거죠. 앞에서 두 delay 곡선이 만날 때는 기울기만 달라졌지만 여기서는 가능한 최단 delay 자체가 뚝 떨어집니다.

{% include dtco/experiment.html %}

```python
def design(u, b):
    d1, d2 = 40 + 60/u, 68 + 8*u - b*(7 + 3*u)
    return 4 + 1.5*u + 2*b, max(d1, d2), u, b

def dominates(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and a[:2] != b[:2]

def frontier(sites):
    runs = [design(u, b) for u in range(1, 5) for b in (0, 1)
            if u + b <= sites]
    return sorted(r for r in runs if not any(dominates(t, r) for t in runs))

print(frontier(3))  # power, delay, size, buffer
assert [r[1] for r in frontier(3)] == [100, 84, 71]
```

<details markdown="1">
<summary>연습: 전력 8 mW와 site 세 개로 80 ps를 맞출 수 있을까요?</summary>

불가능합니다. 8 mW에서 가장 짧은 delay는 84 ps입니다. 배치 공간만 더 늘려도 해결되지 않습니다. 9 mW까지 쓸 수 있다면 site 세 개에 크기 2인 gate와 buffer를 넣어 71 ps를 맞출 수 있습니다. 전력 한도를 바꿀 수 없다면 결론은 “여덟 가지 중에는 없다”입니다. 제약을 가장 적게 어긴 설계를 추천할 수는 없습니다.

</details>

Pareto frontier를 보면 어떤 조합을 남길지는 알 수 있지만 공정을 바꾸면 왜 다른 조합이 유리해지는지는 알기 어렵습니다. 앞의 식에서는 큰 gate의 입력을 충전하는 데 드는 시간이 계수에 포함돼 있었습니다. 이 시간을 input capacitance와 배선 저항으로 직접 계산해 보면 어떨까요? 배선 저항을 낮췄을 때 어떤 크기의 gate가 가장 빠른지도 비교할 수 있습니다.
