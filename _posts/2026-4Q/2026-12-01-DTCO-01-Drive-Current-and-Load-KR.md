---
title: "DTCO 01 · 전류가 더 많이 흐르는 transistor를 쓰면 칩도 빨라질까?"
description: "Load가 2 fF를 넘어서면 두 transistor 중 더 빠른 쪽이 바뀝니다. 전류만으로는 속도를 비교할 수 없는 이유가 여기에 있습니다."
date: 2026-12-01 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, device-modeling, ppa]
topic: dtco
math: true
lang: ko
translation_key: dtco-01
series: dtco-from-scratch
series_order: 1
dtco_id: "01"
dtco_part: I
image:
  path: /assets/img/posts/dtco/01-cover.png
  alt: "Driver가 병렬로 연결된 두 capacitor를 방전시키는 회로."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/01-mobile-cover.png
  mobile_width: 1280
  mobile_height: 916
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

공정팀에서 transistor의 전류를 늘리는 방법을 찾았습니다. 같은 bias에서 기존 소자 A에는 $100\,\mu\mathrm A$, 새로 만든 B에는 $110\,\mu\mathrm A$가 흐릅니다. 다음 칩에 한 가지를 고른다면 어느 쪽이 좋을까요?

그런데 출력 쪽 capacitance도 $1.0$에서 $1.3\,\mathrm{fF}$로 늘었습니다. 이 얘기를 들은 회로 설계자는 배선부터 물어봅니다. **“배선 길이는 얼마나 되나요? 끝에는 뭐가 연결되죠?”** 둘 다 transistor가 옮겨야 할 전하량에 영향을 주기 때문입니다.

{% include dtco/notebook.html %}

## 신호를 바꾸려면 전하가 얼마나 필요할까?

디지털 회로에서는 배선의 전압으로 값을 구분합니다. 전원 전압 $V_{DD}$에 가까우면 high, ground에 가까우면 low라고 하겠습니다. High인 배선을 transistor를 통해 ground에 연결하면 어떻게 될까요? 전압이 내려가려면 배선과 그 끝에 연결된 소자에서 전하가 빠져나가야 합니다.

이처럼 출력 전압을 바꾸는 회로를 **driver**, driver가 충전하거나 방전해야 하는 대상을 **load**라고 합니다. 신호를 받는 쪽의 gate도 load입니다. Gate oxide가 완벽한 절연체여도 gate 전극에는 전하가 쌓입니다. Gate에 DC 전류가 얼마나 흐르는지만 봐서는 전압을 바꿀 때 필요한 전하량을 알 수 없습니다.

{% include dtco/diagram.html %}

그림 위쪽의 선을 따라가 보세요. 이 선에 연결된 곳은 모두 전압이 같다고 보고, 통틀어 **node**라고 부릅니다. 아래쪽의 가로줄 세 개가 한 묶음인 기호는 전압의 기준인 ground입니다. 그림에 연결선을 일일이 그리지 않았지만 모두 같은 ground입니다. 지금은 배선의 capacitance는 고려하되 저항은 무시합니다. 배선이 길어져 저항을 무시하기 어려우면 여러 node로 나눠야 합니다.

그림에서 파란색 판 한 쌍과 주황색 판 한 쌍은 각각 capacitor 하나를 나타냅니다. 둘 다 위쪽 전극은 출력에, 아래쪽 전극은 ground에 연결돼 있습니다. 이렇게 양쪽 끝을 공유하면 **병렬**입니다. 출력 전압을 조금 올리려면 두 capacitor의 위쪽 전극에 각각 전하를 공급해야 합니다. 전압 변화는 같고 필요한 전하량은 더해지니, capacitance도 더하면 됩니다.

그럼 전압이 내려갈 때는 전하가 어디로 갈까요? 화살표는 양전하를 기준으로 정한 전류 방향입니다. 금속 안에서 전자는 그 반대로 움직입니다. 양전하를 띤 전극에 전자가 더 들어오면 전극의 전하량은 줄어듭니다. 이때 전자가 다음 소자의 oxide를 통과할 필요는 없습니다. 여기서 *gate*는 MOSFET의 전극이고, *logic gate*라고 하면 여러 transistor로 만든 논리 회로를 뜻합니다. [MIT Computation Structures: CMOS][cmos]

Driver의 출력 단자 자체에 있는 capacitance를 $C_i$, 배선과 신호를 받는 쪽에서 추가되는 capacitance를 $C_L$이라고 하겠습니다. 두 값은 일정하다고 가정합니다. 그림에서 화살표가 들어 있는 원은 transistor 대신 그려 넣은 전류원입니다. Transistor를 켠 순간부터 출력 전압이 전원 전압의 절반으로 내려갈 때까지 일정한 전류 $I$가 흐른다고 본 겁니다.

실제로는 한 가지 bias에서 잰 전류가 방전 내내 그대로 흐른다고 볼 수 없습니다. 일단은 두 소자에 각각 처음에 측정한 만큼의 전류가 계속 흐른다고 가정해 봅시다. 그래도 어느 쪽이 빠른지 알려면 계산이 하나 더 필요합니다.

전압을 $V_{DD}/2$만큼 낮추려면 전하가 $\Delta Q=(C_i+C_L)V_{DD}/2$만큼 빠져나가야 합니다. 전류는 단위 시간당 이동하는 전하량이므로 걸리는 시간은 다음과 같습니다.

$$
t_{1/2}=\frac{\Delta Q}{I}
=\frac{(C_i+C_L)V_{DD}}{2I}.
$$

그런데 왜 절반까지만 잴까요? Ground에 아주 가까워진 뒤에도 전압은 조금씩 변할 수 있습니다. 이상적인 저항을 통해 capacitor를 방전해도 전압은 지수함수를 따라 감소할 뿐, 유한한 시간 안에 정확히 0이 되지 않습니다. 그래서 파형을 비교할 때 같은 기준 전압을 정해 둡니다. 절반은 측정하기 편한 기준일 뿐, 다음 gate가 꼭 그 전압에서 동작을 바꾼다는 뜻은 아닙니다. 실제 소자에서는 기준을 달리하면 어느 쪽이 빠른지도 달라질 수 있습니다. [MIT 6.012: inverter delay][delay]

지금 구하는 건 방전 시간입니다. Logic gate를 거치면서 생기는 delay를 재려면 **입력이 언제 바뀌었다고 볼지**도 정해야 합니다. 일단 전류가 흐르기 시작한 순간부터 재겠습니다.

## 같은 전압에 먼저 도달하는 쪽은?

$V_{DD}=0.8\,\mathrm V$이고 load가 $1\,\mathrm{fF}$이라면 A는 $0.8\,\mathrm{fC}$, B는 $0.92\,\mathrm{fC}$를 빼내야 합니다. B의 전류가 10% 더 크지만 빼내야 할 전하는 15% 더 많습니다. 그래서 A의 출력 전압이 먼저 절반으로 떨어집니다.

{% include dtco/diagram.html panel="3" %}

$0.4\,\mathrm V$에서 수평선을 그어 보세요. 전압이 떨어지는 속도는 전류를 **전체 capacitance**로 나눈 값입니다. Load가 작을 때는 전류가 더 작은 A의 전압이 오히려 빨리 내려갑니다. 두 선이 워낙 가까우니 기준 전압을 지나는 시각을 직접 계산해 보죠.

| 외부 load | A: 전압이 절반이 될 때까지 | B: 전압이 절반이 될 때까지 |
|:--|--:|--:|
| 1 fF | 8.00 ps | 8.36 ps |
| 2 fF | 12.00 ps | 12.00 ps |
| 5 fF | 24.00 ps | 22.91 ps |

Load가 커지면 두 소자 자체의 capacitance 차이가 전체에서 차지하는 비중은 작아집니다. 이제는 전류가 더 큰 B가 유리합니다. 전원 전압도, transistor도, 목표 전압도 그대로입니다. 달라진 건 어디에 연결했느냐뿐입니다.

<details markdown="1">
<summary>fF와 µA로 ps를 계산하는 법, 그리고 평균 전류를 구할 때 주의할 점</summary>

Farad는 전압이 1 volt 변할 때 몇 coulomb의 전하가 필요한지 나타내는 단위입니다. Microampere는 초당 microcoulomb입니다.

$$
\begin{aligned}
1\,\mathrm{fF}\cdot 1\,\mathrm V&=10^{-15}\,\mathrm C,\\
\frac{1\,\mathrm{fC}}{1\,\mu\mathrm A}&=10^{-9}\,\mathrm s\\
&=1000\,\mathrm{ps}.
\end{aligned}
$$

A의 방전 시간은 $1000(0.8/100)=8\,\mathrm{ps}$입니다. 전체 capacitance는 $2\,\mathrm{fF}$로 두고, 이번에는 방전 도중에 전류가 $100$에서 $50\,\mu\mathrm A$로 줄어든다고 합시다. 처음 전압과 목표 전압의 중간인 $0.6\,\mathrm V$에서 전류가 바뀐다면, 두 구간에서 빠져나가는 전하량은 각각 $0.4\,\mathrm{fC}$로 같습니다.

{% include dtco/diagram.html panel="4" %}

앞 구간은 $4$, 뒤 구간은 $8\,\mathrm{ps}$가 걸립니다. 두 전류의 산술평균을 쓰면 $10.67\,\mathrm{ps}$가 나오지만 실제로는 $12\,\mathrm{ps}$입니다. 전류가 작을 때 더 오래 걸리기 때문입니다. 같은 전하량을 기준으로 구간을 나눴다면 전체 시간에 해당하는 전류는 **harmonic mean**인 $2/(1/I_1+1/I_2)$입니다. 양의 전류가 출력 전압에 따라서만 연속적으로 변할 때도 각 구간에 걸리는 시간을 더하면 됩니다.

$$
t_{1/2}=\int_{V_{DD}/2}^{V_{DD}}\frac{C_i+C_L}{I(V)}\,dV .
$$

전압은 높은 쪽에서 낮은 쪽으로 내려가지만, 빠져나간 전하량을 양수로 계산하려고 적분은 낮은 전압에서 시작했습니다. 입력도 함께 변한다면 출력 전압이 같더라도 그 순간의 gate 전압에 따라 전류가 달라집니다.

</details>

{% include dtco/experiment.html %}

<details markdown="1">
<summary>두 시간이 같아지는 load는 얼마일까? 두 직선이 만나지 않는 경우도 있을까?</summary>

두 시간을 같다고 놓고 양쪽에 공통으로 들어가는 전압 항을 약분합니다.

$$
C_L^\star=\frac{I_A C_{iB}-I_B C_{iA}}{I_B-I_A}.
$$

앞의 값을 대입하면 $2\,\mathrm{fF}$입니다. 결과가 음수라면 실제로 이런 load를 붙여 두 시간을 같게 만들 수는 없습니다. 전류가 같으면 기울기도 같습니다. 이때는 두 직선이 일치하지 않는 한 자체 capacitance가 작은 쪽이 항상 빠릅니다. 세로축 절편은 driver가 자기 출력 단자만 방전하는 데 걸리는 시간이고, 기울기는 load가 한 단위 늘 때마다 추가로 걸리는 시간입니다.

```python
V = 0.8
def ps(ci_fF, load_fF, current_uA):
    # fF × V / µA gives ns; convert to ps.
    return 1000 * (ci_fF + load_fF) * V / (2 * current_uA)

for load in (1, 2, 5):
    a, b = ps(1, load, 100), ps(1.3, load, 110)
    print(f"{load} fF: {a:.2f} ps vs {b:.2f} ps")
assert abs(ps(1, 2, 100) - ps(1.3, 2, 110)) < 1e-12
```

</details>

## Load는 누가 정할까?

작은 logic gate 하나가 바로 옆의 gate 하나를 구동하는 경우와 긴 금속 배선 끝에 있는 여러 gate를 구동하는 경우를 비교해 봅시다. 두 번째 경우에는 중간에서 신호를 받아 다음 구간을 구동하는 **buffer**를 넣어 일을 나눌 수 있습니다. 원래 gate가 감당할 load는 달라지지만, buffer도 동작하는 데 시간과 에너지가 들고 자리도 차지합니다. Transistor부터 정해 놓고 나중에 배선을 설계하면 더 나은 조합을 놓칠 수 있습니다.

{% include dtco/diagram.html panel="2" %}

그림에 숫자를 넣어 보죠. 신호를 받는 세 gate의 입력이 각각 $1\,\mathrm{fF}$, 배선이 $2\,\mathrm{fF}$라면 표에서 load가 가장 큰 경우입니다. 이번엔 buffer를 가까이 놓아 짧은 배선과 buffer 입력을 합쳐 $1\,\mathrm{fF}$만 되게 합니다. 그러면 **첫 구간**에서는 A가 더 빠릅니다. 이대로 buffer를 넣는 게 좋을까요?

원래 가장 빠른 시간은 $22.91\,\mathrm{ps}$였습니다. A를 쓰면 첫 구간에 $8.00\,\mathrm{ps}$가 걸리므로 buffer가 나머지 구간을 $14.91\,\mathrm{ps}$ 안에 처리해야 원래보다 빨라집니다. 여기서는 첫 구간의 전압이 기준을 지나는 순간부터 buffer가 동작한다고 보고, 그때부터 마지막 gate의 입력이 기준을 지날 때까지를 두 번째 구간으로 잽니다. 여기에 $16\,\mathrm{ps}$가 걸린다면 첫 구간이 아무리 빨라 보여도 전체 시간은 오히려 늘어납니다.

외부 배선을 회로에 연결할 수 있는 지점을 **pin**, 소자 단자를 가까운 배선에 연결하는 구조를 **contact**라고 합니다. Transistor를 배치할 자리는 충분한데 다른 신호선과의 간격을 지키면서 pin까지 배선을 연결할 수 없다면 어떨까요?

{% include dtco/diagram.html panel="5" %}

이처럼 공정과 설계를 함께 검토하는 게 **design–technology co-optimization(DTCO)**입니다. 공정팀은 contact 구조를 바꾸거나 더 작은 간격으로 배선을 만들 수 있는 공정을 개발하고, 설계팀은 pin을 옮겨 볼 수 있습니다. 어느 쪽이든 배선을 곧바로 연결할 수 있다면 멀리 돌아갈 때보다 load가 작아져 delay도 줄어듭니다.

회로에서 동작 시점을 정하는 주기적인 신호를 **clock**이라고 합니다. 다음 clock이 들어올 때까지 결과를 전달해야 한다면, 이렇게 줄인 delay 덕분에 제때 계산을 마칠 수도 있습니다.

작은 논리 기능을 반복해서 쓸 수 있게 미리 설계해 둔 회로와 layout을 *standard cell*이라고 합니다. 이런 cell을 연결해 더 큰 기능을 구현한 단위가 *block*입니다. Cell 하나가 작아져도 배선을 연결할 공간이 부족하면 block은 그만큼 작아지지 않습니다. 반대로 전원 공급 경로를 옮겨 신호선이 지나갈 자리를 확보하면 transistor 전류를 늘리지 않고도 설계에 여유가 생깁니다. [imec의 cell scaling과 system integration 사례][imec]

## 무엇을 기준으로 더 좋다고 할까?

같은 연산을 수행하는 두 설계를 비교할 때는 **PPA**를 따져 봅니다. *Power*는 정해진 작업과 동작 조건에서 초당 얼마의 에너지를 쓰는지, *performance*는 초당 몇 개의 결과를 내거나 결과 하나를 얻기까지 얼마나 걸리는지, *area*는 회로를 실제로 구현했을 때 필요한 실리콘 면적이 얼마인지를 뜻합니다. 배선 하나의 방전 시간만으로는 셋 중 어느 것도 제대로 평가할 수 없습니다.

두 번에 걸쳐 비교해 보면 차이가 분명해집니다. 먼저 두 공정에서 모두 가능한 범위 안에서 연결과 배치를 그대로 둡니다. 그러면 기존 설계에 공정 변화가 어떤 영향을 주는지 알 수 있습니다. 그다음에는 요구 사항을 동일하게 두고 양쪽에 비슷한 시간과 자원을 들여 각각 최적화합니다. 이렇게 해야 실제로 어느 정도까지 개선할 수 있는지 알 수 있습니다. 새 공정의 규칙을 위반해 구현할 수 없었던 경우도 결과에 남겨야 합니다.

규모를 더 키워서 memory array를 별도 die로 옮기고 logic과 연결하는 방식까지 바꾼다면 어떨까요? 시스템을 어떻게 나누고 각각 어떤 기술로 구현할지 함께 결정하는 문제는 **system–technology co-optimization(STCO)**에 해당합니다. Delay를 구하는 식이 새로 생기는 게 아니라 설계자가 결정할 수 있는 범위가 달라집니다. [imec의 3D integration 사례][imec]

## 두 조건을 모두 만족하려면

동작 모드에 따라 같은 배선에 $1\,\mathrm{fF}$ 또는 $5\,\mathrm{fF}$의 load가 연결됩니다. 어느 모드에서도 제대로 동작해야 합니다.

<details markdown="1">
<summary>가장 오래 걸리는 방전 시간을 줄이려면 어느 쪽이 나을까? 두 종류를 모두 쓸 수 있다면?</summary>

어느 쪽이든 큰 load에서 시간이 가장 오래 걸립니다. B를 쓰면 이 시간이 $24.00$에서 $22.91\,\mathrm{ps}$로 줄어듭니다. 두 작업을 서로 다른 gate가 맡는다면 작은 load에는 A가 더 빠릅니다. 그래도 가장 오래 걸리는 시간은 더 줄지 않습니다. 두 종류를 모두 준비할 가치가 있는지 판단하려면 에너지와 면적, 구현 비용도 알아야 합니다.

</details>

방전 시간을 잴 때는 transistor를 켜는 순간부터 전류가 흐른다고 가정했습니다. 실제 회로에서는 앞단의 출력 전압에 따라 transistor가 켜지거나 꺼집니다. 그 전압이 high도 low도 아닌 중간값이라면 어떻게 될까요?

[cmos]: https://computationstructures.org/notes/cmos/notes.html
[delay]: https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-fall-2009/c5d77f1bbdd91687cf4173d3de2c6574_MIT6_012F09_lec15_cmos.pdf

[imec]: https://www.imec-int.com/en/imec-magazine/imec-magazine-july-2019/a-3d-technology-toolbox-in-support-of-system-technology-co-optimization
