---
title: "DTCO 12 · 한 줄의 높이를 줄였는데 cell은 오히려 커진 이유"
description: "Cell을 낮춰도 배선이 들어갈 자리는 필요합니다. Nanosheet, forksheet, CFET은 각각 어디에서 공간을 확보할 수 있을까요?"
date: 2026-12-12 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, cmos, standard-cell]
topic: dtco
math: true
lang: ko
translation_key: dtco-12
series: dtco-from-scratch
series_order: 12
dtco_id: "12"
dtco_part: IV
image:
  path: /assets/img/posts/dtco/12-cover.png
  alt: "같은 pitch에서 6 track과 4열을 쓴 cell, 5 track과 5열을 쓴 cell"
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/12-mobile-cover.png
  mobile_width: 1280
  mobile_height: 918
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

새로 설계할 inverter의 높이가 배선용 track 여섯 개에 해당한다고 합시다. Track 하나만큼 높이를 줄이면 면적도 육분의 일 줄어들까요? 입력 옆을 지나 출력까지 배선을 연결할 공간이 남는지가 관건입니다.

출력에 배선을 연결하려면 가로로 한 열을 더 써야 한다고 가정해 봅시다. 그림의 점선은 배선이 지나갈 수 있는 track을, 보라색 띠는 추가로 필요한 한 열을 나타냅니다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Track의 방향과 cell 높이의 관계

**Routing track**은 특정 금속층에 배선을 그을 때 배선의 중심이 놓일 수 있는 선입니다. 수평선을 24 nm 간격으로 여러 개 그려 보세요. 여기서 선 사이의 간격이 이 배선 층의 **metal pitch**입니다. Cell 한 줄의 높이가 세로로 여섯 칸이면 144 nm입니다. 다섯 칸이면 120 nm입니다. 여기서 track 수는 높이를 pitch 단위로 표시한 값입니다. 그만큼 배선을 자유롭게 쓸 수 있다는 뜻은 아닙니다. 전원 배선과 cell 내부 연결이 차지하는 자리, 경계에 대해 배선 격자가 놓이는 위치에 따라 쓸 수 있는 공간이 달라집니다.

이번에는 가로 방향을 보세요. 전류가 흐르는 방향으로 잰 gate 길이도 고려해야 하고, 이웃한 gate 사이에는 간격을 두고 diffusion에 연결할 contact도 넣어야 합니다. 이 구조가 반복되는 간격이 **contacted gate pitch**입니다. Contacted poly pitch의 약자인 **CPP**라고도 부릅니다. Channel 길이와는 다른 값입니다. CPP가 48 nm라면 네 열의 폭은 192 nm입니다.

가로 길이가 같다면 처음에 예상한 대로 면적이 육분의 일 줄어듭니다. 그런데 높이를 줄인 뒤 다섯 열이 필요하면 면적은 $240\times120=28{,}800$ nm²입니다. 원래의 $192\times144=27{,}648$ nm²보다 **4.17% 더 큽니다**. 여기서 pitch는 모두 예시로 정한 값입니다. 실제로는 배치할 site와 cell 경계에 관한 규칙도 지켜야 합니다.

배선 하나 때문에 왜 한 열씩이나 더 필요할까요? 출력 근처의 수평 track을 따라가 보세요. 다른 곳은 다 비어 있어도 입력을 다른 층과 연결하는 자리에서 딱 한 번 막힐 수 있습니다. 그 앞에서 배선을 끊고 반대쪽에서 다시 시작할 수는 없죠. 다른 층으로 올라갔다가 내려오면 되지만, 두 곳에 via를 놓을 자리가 없다면 입력을 옆으로 옮기고 cell을 더 넓게 만들어야 할 수도 있습니다. 배선이 돌아갈 자리를 마련하느라 transistor를 추가하지 않고도 한 열을 더 쓰게 되는 겁니다.

먼저 5 track에 4열로 설정해 보세요. Pitch는 그대로 두고 5열로 바꿔 봅니다. 이번에는 열 수를 그대로 두고 gate pitch를 46 nm로 줄여 보세요. 기준 cell과 면적은 거의 같지만 모양은 꽤 다릅니다. 지금 바꿔 본 항목 중 공정을 그대로 두고 layout 설계자가 바꿀 수 있는 건 무엇일까요? 배선을 다시 그려 열 하나를 덜 쓸 수는 있습니다. 반면 공정에서 허용하는 최소 pitch보다 더 작게 만들려면 설계 규칙부터 달라져야 합니다.

{% include dtco/experiment.html %}

열 수를 그대로 두고 CPP를 줄이면 가로 길이를 줄일 수 있습니다. 다만 CPP를 어떻게 줄였는지가 중요합니다. Gate 길이는 그대로인데 contact에 쓸 공간을 줄였다면 contact resistance가 커질 수 있습니다. Gate에 도체가 더 가까워지면 parasitic capacitance가 늘 수도 있습니다. 재료나 모양을 바꾸면 결과도 달라집니다. CPP를 몇 nm 줄였다는 정보만으로는 delay가 얼마나 바뀔지 계산할 수 없습니다.

<details markdown="1">
<summary>Gate pitch를 조금만 줄여도 contact resistance가 크게 달라질 수 있는 이유</summary>

한 gate의 중심에서 다음 gate의 중심까지 단면을 잘라 봅시다. 양 끝에서 gate가 차지하는 길이를 절반씩 더하면 16 nm, 반드시 띄워야 하는 간격도 합해서 16 nm라고 하죠. Pitch가 48 nm이면 contact에 쓸 수 있는 폭이 16 nm입니다. Pitch를 46 nm로 줄이면 14 nm가 남습니다. Pitch는 약 4% 줄었는데 contact의 폭은 12.5%나 줄었습니다.

면적이 $A$이고 전압과 전류가 비례하는 ohmic contact를 생각해 보세요. 계면 전체에 전류가 고르게 흐른다고 가정하겠습니다. 저항에 면적을 곱한 값을 specific contact resistivity $\rho_c$라고 합니다. 계면 양쪽의 전압 차가 $V$일 때 이 모델에서 전류 밀도는 $V/\rho_c$입니다. 여기에 면적을 곱하면 전류를 구할 수 있으므로 계면의 저항은 $R_c=\rho_c/A$가 됩니다. 위에서 계산한 폭만 달라진다면 저항은 $16/14\approx1.14$배가 됩니다. 실제로는 전류가 일부에 몰리거나 반도체 내부에서 contact까지 가는 경로에 저항이 있고, contact 공정 자체가 달라질 수도 있습니다. 계산한 비율은 어디까지나 **계면 하나의 저항**에 대한 값입니다. Transistor 전체의 저항이나 delay가 이만큼 커진다는 뜻은 아닙니다. 전류가 고르게 흐르지 않는 경우와 비교하려면 [논문의 Figure 5a에 나온 contact 모델](https://iopscience.iop.org/article/10.1149/2.0131611jss)을 참고하세요.

</details>

## 전원 배선 사이에 들어가야 하는 것들

전류가 흐르는 방향에 수직으로 channel을 잘라 단면을 봅시다. FinFET에서는 gate가 각 fin의 윗면과 양쪽 옆면을 감쌉니다. Fin 하나를 더 넣으면 gate가 감싸는 둘레가 길어지지만 옆에 자리도 하나 더 필요합니다. **Gate-all-around nanosheet**에서는 한 transistor의 channel을 여러 층으로 쌓습니다. Gate가 sheet 한 장 한 장을 둘러싸므로 높이 방향을 활용해 둘레를 늘릴 수 있습니다.

{% include dtco/diagram.html panel="2" %}

직사각형 sheet를 $N$장 쌓았다고 합시다. 한 장의 폭이 $w$, 두께가 $t$이면 gate가 감싸는 둘레의 합은 대략 다음과 같습니다.

$$
W_{\rm geom}=2N(w+t).
$$

폭 24 nm, 두께 5 nm인 sheet 세 장의 둘레를 합하면 174 nm입니다. Layout 때문에 폭을 18 nm까지만 쓸 수 있다면 세 장일 때 138 nm, 네 장일 때 184 nm입니다. 이 숫자는 gate가 감싸는 면을 따라 잰 길이입니다. 네 장을 쓴 소자에서 전류가 더 많이 흐른다는 뜻은 아닙니다. 표면에 따라 mobility가 다를 수 있고, contact를 통해 네 장 모두에 전류를 공급해야 합니다. Gate 면적이 커지면 충전할 전하량도 늘어납니다.

실제로 몇 장을 쌓을지는 대개 공정에서 정합니다. Layout 설계자가 cell마다 자유롭게 정하는 값이 아닙니다. Sheet의 폭을 늘리려 해도 반대 타입의 transistor와 절연 영역, contact, 배선이 들어갈 자리는 남겨야 합니다. [Imec의 nanosheet 공정 소개](https://www.imec-int.com/en/articles/entering-nanosheet-transistor-era-0)에서 이런 구조를 실제로 어떻게 만드는지 볼 수 있습니다.

## 높이를 24 nm 줄이려면 어디서 공간을 확보해야 할까?

Cell 높이와 sheet를 쌓은 높이는 서로 다른 방향으로 잽니다. Cell을 위에서 본 그림에서는 한 줄의 높이를 세로로 쟀습니다. 단면도에서는 같은 거리를 가로로 잽니다. 단면도에서 위쪽은 wafer 표면에서 수직으로 올라가는 방향입니다. 이 방향으로 sheet를 더 쌓아도 배치할 때 cell 한 줄이 차지하는 높이는 달라지지 않습니다.

{% include dtco/diagram.html panel="3" %}

높이를 줄인 cell에 두 종류의 transistor를 넣어 봅시다. 두 channel과 그 사이의 간격을 제외한 나머지 구조에 양쪽 끝에서 각각 36 nm씩 할당했다고 하죠. 폭이 24 nm인 channel 두 개를 24 nm 간격으로 놓으면 144 nm에 꼭 맞습니다. 높이를 120 nm로 줄이면 양 끝을 빼고 48 nm만 남습니다. 원래 폭대로 channel 두 개를 넣으면 **두 소자 사이에 간격이 전혀 없습니다.**

계산상으로는 간격을 12 nm로 줄이고 각 channel의 폭을 18 nm로 줄이면 됩니다. 가운데에서 12 nm, 양쪽에서 각각 6 nm씩 확보한 셈입니다. 앞서 sheet 둘레를 계산할 때 두 번째로 쓴 폭이 이렇게 나옵니다. 이제 공정 쪽에 확인할 내용도 구체적입니다. 이 간격으로 두 소자를 절연하고 gate와 contact까지 만들 수 있을까요? 불가능하다면 다른 부분에서 공간을 더 확보해야 합니다. 그림의 숫자는 공간을 나눠 본 예이지 실제 공정의 설계 규칙은 아닙니다.

## 두 소자를 더 가까이 놓을까, 위아래로 쌓을까?

그림처럼 p형과 n형을 나란히 놓으면 두 소자가 cell 높이의 일부를 각각 차지합니다. 기존의 **inner-wall forksheet**는 두 소자 사이에 절연벽을 세웁니다. Gate가 sheet 전체를 둘러싼 구조와 달리 벽에 맞닿은 면에는 gate가 없습니다. 대신 두 소자를 더 가깝게 놓을 수 있습니다. 이렇게 확보한 공간으로 channel 폭을 늘리거나 cell 높이를 줄일 수 있습니다. 같은 공간을 두 가지 용도에 모두 썼다고 계산하면 이득을 과대평가하게 됩니다. [Forksheet와 CFET의 초기 구조](https://www.imec-int.com/en/imec-magazine/imec-magazine-december-2019/scaling-cmos-beyond-finfets-from-nanosheets-and-forksheets-to-cfets)를 비교해 보세요.

**Complementary FET**, 즉 **CFET**은 두 타입의 transistor를 위아래로 쌓습니다. 소자 하나의 전류 성능이 그대로여도 옆에 나란히 놓이던 두 소자가 한 자리를 쓰므로 면적을 줄일 여지가 있습니다. 다만 아래쪽 소자에도 contact가 닿아야 합니다. 위쪽 소자를 돌아가거나 적층 구조를 관통할 경로가 필요합니다. Gate 연결, 층간 절연, 두 층의 위치를 맞추는 데 필요한 여유 공간까지 고려하면 실제로 줄일 수 있는 면적은 더 작습니다. [Imec의 monolithic CFET 공정](https://www.imec-int.com/en/articles/towards-process-flow-monolithic-cfet-transistor-architectures)에서 두 소자의 단자를 어떻게 연결하는지 확인할 수 있습니다.

배선 쪽에서 공간을 확보하는 방법도 있습니다. [Backside power delivery](https://www.imec-int.com/en/articles/backside-power-delivery-options-dtco-study)는 wafer 뒷면에서 수직 연결을 통해 전원을 공급합니다. 전원 배선을 앞면의 신호 배선과 분리하면 channel 구조를 바꾸지 않아도 신호용 공간이 생길 수 있습니다. 다만 위아래를 연결할 자리도 필요하고 연결부에는 저항도 있습니다. 새로 생긴 track까지 신호를 연결할 수 있는지는 layout에서 확인해야 합니다.

<details markdown="1">
<summary>면적을 줄이면서 최대 몇 열까지 쓸 수 있을까?</summary>

Pitch가 같다면 새 면적과 기존 면적의 비는 track 수의 비에 열 수의 비를 곱한 값입니다. 다섯 track에서 면적을 조금이라도 줄이려면 열 수가 $4\times6/5=4.8$보다 작아야 합니다. 따라서 최대 네 열까지 쓸 수 있습니다.

```python
from math import isclose

def area(tracks, columns, mp=24, cpp=48):
    return tracks * mp * columns * cpp  # nm²

ref = area(6, 4)
for cols in (4, 5):
    candidate = area(5, cols)
    print(candidate, f"{100*(candidate/ref-1):+.2f}%")
assert isclose(area(5, 5) / ref, 25/24)
assert [2*n*(w+5) for n, w in [(3,24), (3,18), (4,18)]] == [174,138,184]
```

</details>

## 꼭 다섯 열을 써야 한다면?

Metal pitch를 그대로 둘 때 원래 면적과 같아지려면 CPP가 얼마여야 할까요? 설계를 바꾸기로 결정하기 전에 소자 팀에 어떤 자료를 요청하겠습니까?

<details markdown="1">
<summary>필요한 pitch를 구한 뒤, 추가로 확인할 항목 정하기</summary>

27,648 nm²를 새 높이 120 nm로 나누고 다시 다섯 열로 나누면 CPP가 46.08 nm일 때 면적이 같습니다. **다섯 열로 공정 규칙을 지킬 수 있다면** 이보다 CPP가 작을 때 면적도 줄어듭니다. 각 pin까지 실제로 배선을 연결할 수 있는 layout과 contact 및 배선의 parasitic 성분을 추출한 결과를 요청하세요. 입력 파형과 출력 load를 같게 두고 timing도 비교해야 합니다. Block에서 면적을 얼마나 줄일 수 있는지 판단하려면 대표적인 cell들을 나란히 배치해 배선까지 해 봐야 합니다.

</details>

배선이 돌아갈 공간을 마련하느라 한 열을 더 썼습니다. 공간을 확보해도 길어진 배선 때문에 신호가 더 늦게 도착할 수 있습니다. 얼마나 늦어질지 알려면 충전 전류가 지나는 배선의 저항과 그 전류가 옮겨야 할 전하량을 함께 따져야 합니다.
