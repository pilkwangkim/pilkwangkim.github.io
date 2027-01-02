---
title: "DTCO 01 - 전류가 더 큰 MOSFET을 쓰면 회로도 빨라질까?"
description: "같은 배선에 연결해도 다음 inverter의 출력 전압이 언제 바뀌느냐에 따라 더 빠른 소자가 달라집니다. 전하량으로 계산한 시간과 실제 파형에서 잰 delay를 비교합니다."
date: 2026-11-17 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, device-modeling, ppa, cmos, inverter, spice, capacitance]
topic: dtco
math: true
lang: ko
translation_key: dtco-01
series: dtco-from-scratch
series_order: 1
dtco_id: "01"
dtco_units: ["01-Drive-Current-and-Load","02-CMOS-Inverter","03-Effective-Current","04-Terminal-Charge"]
image:
  path: /assets/img/posts/dtco/01-cover.png
  alt: "Driver가 병렬로 연결된 두 capacitor를 방전시키는 회로."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/01-mobile-cover.png
  mobile_width: 1280
  mobile_height: 964
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

공정팀에서 NMOS를 두 종류 만들었습니다. A와 B에 같은 gate bias를 걸고 drain bias도 두 소자에서 같게 맞췄습니다. 이때 A에는 $100\,\mu\mathrm A$, B에는 $110\,\mu\mathrm A$가 흐릅니다. 두 소자 중 어느 쪽을 골라도 설계해 둔 자리에 들어갑니다. 배선의 전압을 낮추려면 배선에서 전하를 빼내야 합니다. 빼낼 전하량이 같고 방전하는 동안에도 B에 더 큰 전류가 흐른다면 B 쪽 배선의 전압이 목표값까지 먼저 내려가겠지요. 그렇다면 출력 전압을 빨리 낮춰야 하는 곳에는 모두 B를 쓰면 될까요?

그런데 전류를 늘리는 과정에서 출력 쪽 capacitance도 $1.0$에서 $1.3\,\mathrm{fF}$로 커졌습니다. 같은 폭으로 전압을 낮추려면 B에서 더 많은 전하를 빼내야 합니다. 어느 쪽이 더 빠를지는 여기에 연결할 배선과 다음 소자까지 따져 봐야 알 수 있습니다.

배선이 길어서 신호가 늦게 도착한다면 전류가 더 큰 소자를 써도 되지만, 신호를 받는 회로를 가까이 옮겨도 됩니다. 그런데 배선이 짧아지고 나면 굳이 전류가 큰 소자를 쓸 이유가 없어질 수도 있죠. 이처럼 소자를 만드는 공정과 회로 설계를 함께 최적화하는 일을 **design-technology co-optimization(DTCO)**이라고 합니다.

{% include dtco/notebook.html %}

## 전류와 전하량으로 방전 시간 구하기
{: #unit-01 }

여러 회로를 한꺼번에 켜고 끄는 신호선을 생각해 봅시다. 처음에는 신호선에 전원 전압이 걸려 있고 회로는 모두 켜져 있습니다. 회로를 끄려면 신호선의 전압을 낮춰야 합니다. 이를 위해 source를 ground에, drain을 신호선에 연결해 둔 NMOS를 켭니다. 그러면 배선 반대편에서는 언제쯤 신호가 바뀐 걸 알 수 있을까요?

디지털 회로에서는 전원 전압 $V_{DD}$에 가까운 전압을 **high**, ground에 가까운 전압을 **low**로 구분합니다. 이 예에서는 high가 동작, low가 정지를 뜻합니다. High에서 low로 바뀌는 데 시간이 걸리는 건 배선과 그 끝에 연결된 전극에서 전하가 빠져나가야 하기 때문입니다.

배선의 전압을 바꾸는 회로를 **driver**라고 합니다. 배선과 그 끝에 연결된 입력 단자가 driver의 **load**입니다. 예를 들어 다음 MOSFET의 gate에 일정한 전압을 걸어 두면 전류가 거의 흐르지 않습니다. 하지만 gate 전압을 바꾸려면 driver가 배선을 통해 gate 전극에 전하를 공급하거나 전극에서 전하를 빼내야 합니다.

{% include dtco/diagram.html unit="01" %}

그림 위쪽의 선을 따라가 보세요. 이 선에 연결된 곳은 모두 전압이 같다고 보고, 통틀어 **node**라고 부릅니다. 아래쪽의 가로줄 세 개가 한 묶음인 기호는 전압의 기준인 ground입니다. 그림에 연결선을 일일이 그리지 않았지만 모두 같은 ground입니다. 지금은 배선의 capacitance는 고려하되 저항은 무시합니다. 배선이 길어져 저항을 무시하기 어려우면 여러 node로 나눠야 합니다.

그림에서 파란색 판 한 쌍과 주황색 판 한 쌍은 각각 capacitor 하나를 나타냅니다. 둘 다 위쪽 전극은 출력에, 아래쪽 전극은 ground에 연결돼 있습니다. 이렇게 양쪽 끝을 공유하면 **병렬**입니다. 출력 전압을 조금 올리려면 두 capacitor의 위쪽 전극에 각각 전하를 공급해야 합니다. 전압 변화는 같고 필요한 전하량은 더해지니, capacitance도 더하면 됩니다.

그럼 전압이 내려갈 때는 전하가 어디로 갈까요? 화살표는 양전하를 기준으로 정한 전류 방향입니다. 금속 안에서 전자는 그 반대로 움직입니다. 양전하를 띤 전극에 전자가 들어오면 그만큼 양전하가 상쇄됩니다. 이때 전자가 다음 소자의 oxide를 통과할 필요는 없습니다. 여기서 *gate*는 MOSFET의 전극이고, *logic gate*라고 하면 여러 transistor로 만든 논리 회로를 뜻합니다. [MIT Computation Structures: CMOS][cmos]

Driver의 출력 단자 자체에 있는 capacitance를 $C_i$, 배선과 신호를 받는 쪽에서 추가되는 capacitance를 $C_L$이라고 하겠습니다. 두 값은 일정하다고 가정합니다. 그림에서 화살표가 들어 있는 원은 transistor 대신 그려 넣은 전류원입니다. Transistor를 켠 순간부터 출력 전압이 전원 전압의 절반으로 내려갈 때까지 일정한 전류 $I$가 흐른다고 본 겁니다.

이렇게 가정하면 방전하는 내내 B에 더 큰 전류가 흐릅니다. 그럼 B의 출력 전압이 먼저 절반으로 떨어질까요? 두 소자가 각각 얼마나 많은 전하를 빼내야 하는지부터 계산해 봅시다.

전압을 $V_{DD}/2$만큼 낮추려면 전하가 $\Delta Q=(C_i+C_L)V_{DD}/2$만큼 빠져나가야 합니다. 전류는 단위 시간당 이동하는 전하량이므로 걸리는 시간은 다음과 같습니다.

$$
t_{1/2}=\frac{\Delta Q}{I}
=\frac{(C_i+C_L)V_{DD}}{2I}.
$$

그런데 왜 절반까지만 잴까요? Ground에 아주 가까워진 뒤에도 전압은 조금씩 변할 수 있습니다. 이상적인 저항을 통해 capacitor를 방전해도 전압은 지수함수를 따라 감소할 뿐, 유한한 시간 안에 정확히 0이 되지 않습니다. 그래서 파형을 비교할 때 같은 기준 전압을 정해 둡니다. 절반은 측정하기 편한 기준일 뿐, 다음 gate가 꼭 그 전압에서 동작을 바꾼다는 뜻은 아닙니다. 실제 소자에서는 기준을 달리하면 어느 쪽이 빠른지도 달라질 수 있습니다. [MIT 6.012: inverter delay][delay]

지금 구하는 건 방전 시간입니다. Logic gate를 거치면서 생기는 delay를 재려면 **입력이 언제 바뀌었다고 볼지**도 정해야 합니다. 일단 전류가 흐르기 시작한 순간부터 재겠습니다.

### 전류가 더 작은 A가 먼저 목표 전압에 도달하는 경우

$V_{DD}=0.8\,\mathrm V$이고 load가 $1\,\mathrm{fF}$이라면 A는 $0.8\,\mathrm{fC}$, B는 $0.92\,\mathrm{fC}$를 빼내야 합니다. B의 전류가 10% 더 크지만 빼내야 할 전하는 15% 더 많습니다. 그래서 A의 출력 전압이 먼저 절반으로 떨어집니다.

{% include dtco/diagram.html unit="01" panel="3" %}

$0.4\,\mathrm V$에서 수평선을 그어 보세요. 전압이 떨어지는 속도는 전류를 **전체 capacitance**로 나눈 값입니다. Load가 작을 때는 전류가 더 작은 A의 전압이 오히려 빨리 내려갑니다. 두 선이 워낙 가까우니 기준 전압을 지나는 시각을 직접 계산해 보죠.

| 외부 load | A: 전압이 절반이 될 때까지 | B: 전압이 절반이 될 때까지 |
|:--|--:|--:|
| 1 fF | 8.00 ps | 8.36 ps |
| 2 fF | 12.00 ps | 12.00 ps |
| 5 fF | 24.00 ps | 22.91 ps |

Load가 커지면 두 소자 자체의 capacitance 차이가 전체에서 차지하는 비중은 작아집니다. 이제는 전류가 더 큰 B가 유리합니다. 전원 전압도, transistor도, 목표 전압도 그대로입니다. 달라진 건 어디에 연결했느냐뿐입니다.

아래 실습에서 load만 바꾸면 두 점이 각각 직선을 따라 움직입니다. 이번에는 load를 그대로 두고 B 자체의 capacitance만 늘려 보세요. 어떤 load에서도 방전 시간이 늘어나므로 B의 직선 전체가 위로 올라갑니다. 반대로 B의 전류만 늘리면 직선의 기울기가 작아집니다. 아래쪽 그래프에서 두 시간의 차이가 어디서부터 음수가 되는지 확인해 보세요.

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

{% include dtco/diagram.html unit="01" panel="4" %}

앞 구간은 $4$, 뒤 구간은 $8\,\mathrm{ps}$가 걸립니다. 두 전류의 산술평균을 쓰면 $10.67\,\mathrm{ps}$가 나오지만 실제로는 $12\,\mathrm{ps}$입니다. 전류가 작을 때 더 오래 걸리기 때문입니다. 같은 전하량을 기준으로 구간을 나눴다면 전체 시간에 해당하는 전류는 **harmonic mean**인 $2/(1/I_1+1/I_2)$입니다. 양의 전류가 출력 전압에 따라서만 연속적으로 변할 때도 각 구간에 걸리는 시간을 더하면 됩니다.

$$
t_{1/2}=\int_{V_{DD}/2}^{V_{DD}}\frac{C_i+C_L}{I(V)}\,dV .
$$

전압은 높은 쪽에서 낮은 쪽으로 내려가지만, 빠져나간 전하량을 양수로 계산하려고 적분은 낮은 전압에서 시작했습니다. 입력도 함께 변한다면 출력 전압이 같더라도 그 순간의 gate 전압에 따라 전류가 달라집니다.

</details>

{% include dtco/experiment.html lab="01" %}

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

### Load는 누가 정할까?

작은 logic gate 하나가 바로 옆의 gate 하나를 구동하는 경우와 긴 금속 배선 끝에 있는 여러 gate를 구동하는 경우를 비교해 봅시다. 두 번째 경우에는 중간에서 신호를 받아 다음 구간을 구동하는 **buffer**를 넣어 일을 나눌 수 있습니다. 원래 gate가 감당할 load는 달라지지만, buffer도 동작하는 데 시간과 에너지가 들고 자리도 차지합니다. Transistor부터 정해 놓고 나중에 배선을 설계하면 더 나은 조합을 놓칠 수 있습니다.

{% include dtco/diagram.html unit="01" panel="2" %}

그림에 숫자를 넣어 보죠. 신호를 받는 세 gate의 입력이 각각 $1\,\mathrm{fF}$, 배선이 $2\,\mathrm{fF}$라면 표에서 load가 가장 큰 경우입니다. 이번엔 buffer를 가까이 놓아 짧은 배선과 buffer 입력을 합쳐 $1\,\mathrm{fF}$만 되게 합니다. 그러면 **첫 구간**에서는 A가 더 빠릅니다. 이대로 buffer를 넣는 게 좋을까요?

원래 가장 빠른 시간은 $22.91\,\mathrm{ps}$였습니다. A를 쓰면 첫 구간에 $8.00\,\mathrm{ps}$가 걸립니다. 원래보다 빨라지려면 두 번째 구간에 걸리는 시간이 약 $14.91\,\mathrm{ps}$보다 짧아야 합니다. 여기서는 첫 구간의 전압이 기준을 지나는 순간부터 buffer가 동작한다고 보고, 그때부터 마지막 gate의 입력이 기준을 지날 때까지를 두 번째 구간으로 잽니다. 여기에 $16\,\mathrm{ps}$가 걸린다면 첫 구간이 아무리 빨라 보여도 전체 시간은 오히려 늘어납니다.

그런데 배선을 어디로 지나가게 할지는 마음대로 정할 수 없습니다. **Pin**은 외부 배선을 회로에 연결하는 자리이고, **contact**는 소자 단자와 그 위의 배선을 잇는 구조입니다. 서로 연결할 단자들의 집합을 **net**이라고 합니다. 서로 다른 net에 속한 배선은 닿지만 않으면 될까요?

그림에서 위쪽의 넓은 금속 패드와 아래쪽 pin을 연결해 봅시다. 이 예에서는 같은 금속층에서 가로와 세로로 배선을 꺾을 수 있고, 세로 배선은 점선으로 표시한 **track**을 따라 놓습니다. 위쪽 패드는 두 track 중 어느 쪽에서 출발해도 됩니다.

{% include dtco/diagram.html unit="01" panel="5" %}

왼쪽 그림에서 아래쪽 pin을 향해 곧장 내려가면 옆 배선과의 간격이 공정에서 허용하는 최솟값보다 작아집니다. 그래서 오른쪽 track으로 내려가다가 갈색 배선을 지난 뒤 왼쪽으로 한 칸 돌아갑니다. 오른쪽 그림처럼 아래쪽 pin을 한 칸 옮길 수 있다면 이 구간이 필요 없겠죠. Track 간격을 $p$라고 하면 두 단자의 중심 높이 사이를 잇는 배선 길이가 $6p$에서 $5p$로 줄어듭니다.

재료와 단면이 같은 균일한 배선이라면 짧은 쪽의 저항이 더 작습니다. 하지만 delay가 같은 비율로 줄어드는 건 아닙니다. 주변 배선과의 capacitance도 달라질 수 있고, pin을 옮기느라 회로 안쪽 배선이 길어질 수도 있습니다. 그래서 설계팀이 pin 위치를 바꾸거나 공정팀이 contact 구조를 바꿨을 때는 양쪽 배선을 모두 포함해 비교해야 합니다.

회로에서 동작 시점을 정하는 주기적인 신호를 **clock**이라고 합니다. 다음 clock이 들어올 때까지 결과를 전달해야 한다면, 이렇게 줄인 delay 덕분에 제때 계산을 마칠 수도 있습니다.

작은 논리 기능을 반복해서 쓸 수 있게 미리 설계해 둔 회로와 layout을 *standard cell*이라고 합니다. 이런 cell을 연결해 더 큰 기능을 구현한 단위가 *block*입니다. Cell 하나가 작아져도 배선을 연결할 공간이 부족하면 block은 그만큼 작아지지 않습니다. 반대로 전원 공급 경로를 옮겨 신호선이 지나갈 자리를 확보하면 transistor 전류를 늘리지 않고도 설계에 여유가 생깁니다. [imec의 cell scaling과 system integration 사례][imec]

<details markdown="1">
<summary>칩 전체를 비교할 때는 무엇을 따져야 할까? PPA와 STCO</summary>

같은 연산을 수행하는 두 설계를 비교할 때는 **PPA**를 따져 봅니다. *Power*는 정해진 작업과 동작 조건에서 초당 얼마의 에너지를 쓰는지, *performance*는 초당 몇 개의 결과를 내거나 결과 하나를 얻기까지 얼마나 걸리는지, *area*는 회로를 실제로 구현했을 때 필요한 실리콘 면적이 얼마인지를 뜻합니다. 배선 하나의 방전 시간만으로는 셋 중 어느 것도 제대로 평가할 수 없습니다.

두 번에 걸쳐 비교해 보면 차이가 분명해집니다. 먼저 두 공정에서 모두 가능한 범위 안에서 연결과 배치를 그대로 둡니다. 그러면 기존 설계에 공정 변화가 어떤 영향을 주는지 알 수 있습니다. 그다음에는 요구 사항을 동일하게 두고 양쪽에 비슷한 시간과 자원을 들여 각각 최적화합니다. 이렇게 해야 실제로 어느 정도까지 개선할 수 있는지 알 수 있습니다. 새 공정의 규칙을 위반해 구현할 수 없었던 경우도 결과에 남겨야 합니다.

규모를 더 키워서 memory array를 별도 die로 옮기고 logic과 연결하는 방식까지 바꾼다면 어떨까요? 시스템을 어떻게 나누고 각각 어떤 기술로 구현할지 함께 결정하는 문제는 **system-technology co-optimization(STCO)**에 해당합니다. Delay를 구하는 식이 새로 생기는 게 아니라 설계자가 결정할 수 있는 범위가 달라집니다. [imec의 3D integration 사례][imec]

</details>

**연습 문제**

동작 모드에 따라 같은 배선에 $1\,\mathrm{fF}$ 또는 $5\,\mathrm{fF}$의 load가 연결됩니다. 어느 모드에서도 제대로 동작해야 합니다.

<details markdown="1">
<summary>가장 오래 걸리는 방전 시간을 줄이려면 어느 쪽이 나을까? 두 종류를 모두 쓸 수 있다면?</summary>

어느 쪽이든 큰 load에서 시간이 가장 오래 걸립니다. B를 쓰면 이 시간이 $24.00$에서 $22.91\,\mathrm{ps}$로 줄어듭니다. 두 작업을 서로 다른 gate가 맡는다면 작은 load에는 A가 더 빠릅니다. 그래도 가장 오래 걸리는 시간은 더 줄지 않습니다. 두 종류를 모두 준비할 가치가 있는지 판단하려면 에너지와 면적, 구현 비용도 알아야 합니다.

</details>

두 회로의 방전 시간을 비교할 때는 출력 전압이 절반으로 내려가는 순간에 측정을 멈췄습니다. 이때 배선 끝에 연결된 회로도 신호를 이미 low로 인식할까요?

[cmos]: https://computationstructures.org/notes/cmos/notes.html
[delay]: https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-fall-2009/c5d77f1bbdd91687cf4173d3de2c6574_MIT6_012F09_lec15_cmos.pdf

[imec]: https://www.imec-int.com/en/imec-magazine/imec-magazine-july-2019/a-3d-technology-toolbox-in-support-of-system-technology-co-optimization

## Inverter는 어디까지 high로 인식할까?
{: #unit-02 }

신호를 받는 쪽에 **inverter**를 연결해 봅시다. 입력이 high면 low를, low면 high를 출력하는 회로입니다. 그런데 입력 전압이 전원 전압에 조금 못 미치면 어떻게 될까요?

전원 전압이 $0.8\,\mathrm V$인 회로의 입력에 전압원을 연결하고 $0.65\,\mathrm V$를 걸어 봅시다. 이렇게 하면 앞단의 회로나 배선은 일단 따로 계산하지 않고도 이 정도 전압을 high로 인식하는지 확인할 수 있습니다.

### 입력은 하나인데 transistor는 왜 두 개일까?

앞에서 쓴 NMOS 하나로 출력 전압을 낮출 수는 있어도 다시 높일 수는 없습니다. NMOS를 끈다고 해서 방전된 capacitor에 저절로 전하가 쌓이지는 않으니까요. 그래서 전원에서 출력으로 전류가 흐를 수 있도록 PMOS를 하나 더 연결합니다.

이렇게 NMOS와 PMOS를 짝지어 쓰는 방식을 complementary MOS(CMOS)라고 합니다. 두 gate는 입력에, 두 drain은 출력에 연결합니다. 여기서는 각 transistor의 body를 해당 소자의 source에 연결하고, leakage와 다음 회로의 입력으로 흐르는 DC 전류는 무시합니다.

{% include dtco/diagram.html unit="02" %}

$V_{in}=0$이면 NMOS의 gate와 source 사이 전압은 0 V입니다. 반면 PMOS는 source 전압이 gate보다 $0.8\,\mathrm V$ 높습니다. 출력 전압이 전원 전압보다 낮은 동안에는 PMOS를 통해 전하가 들어옵니다. 두 전압이 같아지면 PMOS의 channel 양 끝에 전압 차이가 없어집니다. 즉 PMOS가 **켜져 있어도 전류는 0 A**일 수 있습니다. 입력에 전원 전압을 걸면 반대로 PMOS가 꺼지고 NMOS를 통해 출력이 방전됩니다. 출력 전압이 ground까지 내려가면 NMOS는 여전히 켜져 있지만 전류는 흐르지 않습니다.

{% include dtco/diagram.html unit="02" panel="3" %}

먼저 왼쪽과 오른쪽 그림을 비교해 보세요. **어느 쪽에 channel이 생기는지**는 입력 전압이 결정합니다. 그 channel에 **전류가 얼마나 흐를지**는 출력 전압에도 달려 있습니다. 특히 출력 전압을 올리는 데 필요한 전하는 입력에서 오는 게 아닙니다. 전원에서 PMOS를 거쳐 들어옵니다. 그래서 logic gate 하나가 여러 gate를 구동할 때도 그만큼의 충전 전류를 입력 단자로 받을 필요가 없습니다.

### 두 소자가 모두 켜져 있으면 어떻게 될까?

입력을 $0.4\,\mathrm V$로 고정하고 두 소자의 threshold voltage 크기를 모두 $0.25\,\mathrm V$로 둡니다. 이제 두 소자에 모두 channel이 생깁니다. 출력으로 들어오는 전류를 $I_p$, 빠져나가는 전류를 $I_n$이라 하고 두 값 모두 크기로 표시합니다.

짧은 시간 $dt$ 동안 PMOS를 통해 $I_p\,dt$만큼 전하가 들어오고 NMOS를 통해 $I_n\,dt$만큼 빠져나갑니다. 그 차이가 바로 출력 capacitor의 전하량 변화입니다. 양변을 시간 간격으로 나누고 그 간격을 한없이 작게 잡으면 출력 node에서 **Kirchhoff’s current law(KCL)**를 다음과 같이 쓸 수 있습니다.

$$
C_L\frac{dV_{out}}{dt}=I_p-I_n .
$$

여기서 $C_L$은 **출력에 연결된 capacitance를 모두 더한 값**입니다. 앞서 두 driver를 비교할 때 $C_i$로 따로 계산했던 부분도 포함합니다. 이 값은 일정하다고 가정합니다.

두 전류의 차이는 단위 시간에 capacitor에 쌓이는 전하량입니다. $I_p=I_n$이면 출력 전압은 더 이상 변하지 않습니다. 처음에는 두 전류가 다른데, 왜 시간이 지나면 차이가 줄어들까요?

입력은 고정한 채 출력에 잠깐 전압원을 연결했다가 떼어 봅시다. 처음에 출력 전압을 낮춰 두면 NMOS의 drain과 source 사이에는 전압이 거의 걸리지 않고 PMOS에는 전원 전압이 거의 다 걸립니다. 반대로 출력 전압을 높여 두면 두 소자의 역할이 바뀝니다. 아래 그래프는 이때 **들어오는 전류에서 빠져나가는 전류를 뺀 값**입니다.

{% include dtco/diagram.html unit="02" panel="4" %}

Load는 $5\,\mathrm{fF}$로 두고, NMOS와 PMOS에 같은 크기의 전압을 각각 알맞은 극성으로 걸면 두 소자의 전류 크기가 같다고 합시다. 전자와 hole의 mobility가 다르므로 두 소자의 폭을 다르게 설계해야 할 수도 있습니다. 아래 모델로 계산하면 출력 전압이 $0.10\,\mathrm V$일 때 약 $11.64\,\mu\mathrm A$가 들어오고 $10.05\,\mu\mathrm A$가 빠져나갑니다. 두 값의 차이를 capacitance로 나누면 처음에 출력 전압이 얼마나 빨리 올라가는지 알 수 있습니다. 이때의 전압 변화율은 약 $0.32\,\mathrm{mV/ps}$입니다. $0.70\,\mathrm V$에서 시작하면 부호가 반대입니다. 전압이 바뀌면 전류도 달라지니, 처음 속도로 중간 전압까지 간다고 계산하면 안 됩니다.

출력이 $0.40\,\mathrm V$일 때 두 channel에는 각각 $11.475\,\mu\mathrm A$가 흐릅니다. Capacitor의 전하량은 그대로지만 전원은 여전히 $0.8\times11.475=9.18\,\mu\mathrm W$의 전력을 공급합니다. CMOS 회로에서는 입력을 중간 전압으로 유지하기만 해도 이렇게 전력이 소모됩니다.

### 전류가 같아지는 지점에서 출력 전압을 읽는 법

앞의 그래프에서는 두 전류의 차이를 그렸습니다. 이번에는 입력 전압을 고정한 채 출력 전압에 따라 각 transistor에 흐르는 전류를 따로 그려 봅시다. 두 곡선이 만나는 곳에서는 전류 차이가 0입니다. 앞에서 빨간 점으로 표시한 곳이죠. 이 교점의 **가로 좌표**가 충분히 기다린 뒤의 출력 전압입니다.

이번에는 가로축에 입력 전압을 놓고 **세로축**에 방금 구한 출력 전압을 표시합니다. 입력을 바꿔 가며 같은 방법으로 구한 점을 이어 그리면 **voltage transfer characteristic(VTC)**이 됩니다. 각 점은 저마다 다른 입력 전압을 걸고 출력이 안정될 때까지 기다린 결과입니다.

이제 두 소자의 구동 능력을 같게 맞춰 놓고 **입력**에 $0.395$, $0.400$, $0.405\,\mathrm V$를 차례로 넣어 봅니다. 충분히 기다린 뒤의 출력은 각각 약 $0.694$, $0.400$, $0.106\,\mathrm V$입니다. 입력 전압은 조금만 바꿨는데 왜 출력 전압은 이렇게 많이 바뀔까요?

입력은 그대로 두고 출력 전압만 잠깐 바꾸면 출력이 원래 값으로 돌아옵니다. 반면 입력을 바꾸면 **두 전류가 같아지는 출력 전압 자체가 달라집니다**. 중간 전압 부근에서는 두 소자가 모두 saturation 영역에 있습니다. 이때 전류는 gate 전압에 민감한 반면 drain 전압에는 별로 민감하지 않습니다. 그래서 gate 전압을 조금만 바꿔도 두 전류가 다시 같아지려면 drain 전압이 크게 달라져야 할 수 있습니다.

실습에서 β는 같은 전압 조건에서 소자에 전류가 얼마나 흐르는지 결정하는 계수입니다. PMOS와 NMOS의 β 비율을 바꿀 때는 PMOS 쪽만 조절합니다. 입력을 중간 전압으로 두고 이 비율을 높여 보세요. 원래 교점에서는 이제 들어오는 전류가 더 크므로 capacitor가 충전됩니다. 두 전류가 다시 같아질 때는 출력 전압이 전보다 높아집니다. 이번에는 VTC의 모양도 달라집니다.

{% include dtco/experiment.html lab="02" %}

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

$\beta$에는 mobility, 단위 면적당 oxide capacitance, channel의 폭과 길이의 비가 들어갑니다. 작은 양수 $\lambda$를 넣으면 saturation 영역에서도 전류 곡선에 기울기가 생깁니다. 이 값을 0으로 두면 두 소자가 대칭인 회로에서 입력이 중간 전압일 때 출력 전압이 어느 한 값으로 정해지지 않을 수 있습니다. 여기서는 subthreshold leakage를 무시하고 두 소자에 공통으로 $\beta=1\,\mathrm{mA/V^2}$와 $\lambda=0.05\,\mathrm{V^{-1}}$를 씁니다. [MIT 6.012: digital circuits][mit], [ngspice: MOS level 1][spice]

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

### 입력 전압에 오차가 얼마나 있어도 괜찮을까?

MOSFET의 threshold voltage는 소자 하나의 특성입니다. 반면 inverter의 **switching point** $V_M$은 $V_{out}=V_{in}$이 되는 입력 전압입니다. 이번에는 두 전류 곡선의 교점이 아니라 **VTC와 대각선이 만나는 점**을 찾아야 합니다. PMOS의 구동 능력만 높이면 기존 switching point에서 출력 전압이 입력 전압보다 높아집니다. 입력 전압을 더 올려야 두 전압이 다시 같아집니다. 두 소자의 threshold voltage는 그대로인데도 switching point가 달라진 겁니다.

입력 전압이 $V_M$보다 낮으면 출력 전압이 입력 전압보다 높고, 그보다 높으면 반대로 출력 전압이 더 낮습니다. 이 기준으로 high와 low를 구분하면 될 것 같습니다. 그런데 이 출력을 다음 inverter에 연결하면 처음 입력에 섞인 작은 오차가 줄어들까요, 아니면 더 커질까요? VTC가 가파른 곳에서는 입력이 조금만 달라도 출력이 크게 달라집니다. 반대로 곡선이 평평한 곳에서는 입력이 꽤 많이 바뀌어도 출력은 거의 그대로입니다.

{% include dtco/diagram.html unit="02" panel="2" %}

VTC의 기울기를 보면 입력 전압의 오차가 출력에 얼마나 영향을 주는지 알 수 있습니다. 예를 들어 기울기가 −1인 곳에서 입력 전압이 조금 올라가면 출력 전압은 거의 같은 폭으로 내려갑니다. 곡선이 이보다 완만하면 오차는 줄어들고, 더 가파르면 오히려 커집니다.

그림처럼 매끄러운 VTC에서 기울기가 $-1$인 두 점을 찾습니다. 이때의 입력 전압을 작은 쪽부터 $V_{IL}$, $V_{IH}$라고 하겠습니다. 입력이 첫 번째 값보다 낮거나 두 번째 값보다 높으면 작은 전압 오차는 이 gate를 지나면서 줄어듭니다. 그 사이에서는 오히려 커질 수 있습니다. 중간 구간이 별도의 논리값을 뜻하는 건 아닙니다. 그 범위에서는 high와 low 중 어느 쪽으로 읽힐지 보장하지 않는다는 뜻입니다. [MIT 6.012: noise margin][nm]

<details markdown="1">
<summary>입력에 더해져도 되는 DC noise의 크기</summary>

{% include dtco/diagram.html unit="02" panel="5" %}

같은 inverter 두 개를 이어 봅시다. 첫 번째 inverter가 low를 출력할 때 전압이 가장 높아도, 두 번째 inverter가 low로 인식하는 최대 전압보다는 낮아야 여유가 있습니다. 두 전압의 차이가 low 쪽의 **noise margin**입니다. High 쪽은 반대입니다. 첫 번째 inverter가 내보내는 가장 낮은 high에서 전압이 얼마나 더 내려가도 다음 inverter가 high로 인식하는지 따집니다.

허용 범위 안에서 다음 gate에 가장 불리한 출력을 고릅니다. 입력이 커질수록 출력이 작아지는 VTC $F$에서는 $V_{OH}=F(V_{IL})$와 $V_{OL}=F(V_{IH})$입니다. 다음 gate도 같은 inverter라면 noise margin은 다음과 같습니다.

$$
\begin{aligned}
NM_L&=V_{IL}-V_{OL},\\
NM_H&=V_{OH}-V_{IH}.
\end{aligned}
$$

계산해 보면 $V_{IL}\simeq0.361\,\mathrm V$, $V_{IH}\simeq0.439\,\mathrm V$입니다. 이때 high 출력의 최솟값과 low 출력의 최댓값은 각각 $0.763$, $0.037\,\mathrm V$입니다. 양쪽 모두 약 $0.324\,\mathrm V$의 여유가 있습니다. 아래에서는 구하려는 점의 양쪽에서 함수값을 구해 기울기를 어림하고, 입력 구간을 반으로 나눠 각각 기울기가 −1인 점을 찾습니다.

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
assert abs(vil-out(vih) - 0.32350652) < 1e-7
```

예를 들어 low 출력은 noise가 없을 때도 $V_{OL}$까지 높아질 수 있습니다. 여기에 $NM_L$만큼 더하면 다음 gate가 low로 받아들이는 상한에 딱 맞습니다. High에서는 반대로 $NM_H$만큼 빼면 됩니다. 이 두 값은 지금 연결한 두 gate의 DC 특성에서 구했습니다. 짧은 pulse가 들어왔을 때의 동작이나 제조 편차와 온도 변화까지 보장하는 값은 아닙니다.

</details>

### 전원 전압보다 조금 낮아도 high로 인식할까?

입력이 $0.65\,\mathrm V$일 때 PMOS의 source와 gate 사이 전압은 $0.15\,\mathrm V$에 불과합니다. 이 모델에서는 PMOS가 꺼지고 NMOS가 출력 전압을 ground까지 낮춥니다. 같은 inverter를 한 번 더 거치면 $0.8\,\mathrm V$가 나옵니다. 원래 보내려던 high 신호가 **복원**된 겁니다.

<details markdown="1">
<summary>Load를 두 배로 늘리면 최종 전압도 달라질까? 가장 먼저 달라지는 값은?</summary>

이상적인 capacitor에는 DC 전류가 흐르지 않으므로 두 전류가 만나는 지점은 그대로입니다. 입력과 출력 전압이 각각 이전과 같은 순간에는 같은 전류로 두 배의 capacitance를 충전하거나 방전하므로 전압 변화율은 절반입니다. 다만 입력도 시간에 따라 바뀐다면 이후에 거쳐 가는 입력과 출력 전압의 조합은 달라집니다. 다음 실험에서 두 전압의 파형을 함께 기록하는 이유입니다.

</details>

입력 전압이 전원 전압의 절반이 됐을 때, 출력이 안정될 때까지 기다리지 않고 바로 전압을 재면 어떻게 될까요? 그때도 VTC에서 읽은 값이 나올까요?

[mit]: https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-spring-2009/118cfea55bd035e209c3bbc649698326_MIT6_012S09_lec12.pdf
[nm]: https://live.ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-spring-2009/645f8389cfdb1018da932ff15110edd0_MIT6_012S09_rec12.pdf
[spice]: https://ngspice.sourceforge.io/docs.html

## 파형에서 delay와 평균 전류 구하기
{: #unit-03 }

같은 inverter 두 개에 똑같이 입력 전압을 올려 봅시다. 한쪽은 입력이 전원 전압의 절반에 도달하면 거기서 멈추고 출력이 안정될 때까지 기다렸다가 전압을 잽니다. 다른 쪽은 입력이 절반을 지나는 순간에 곧바로 잽니다. 전압을 잴 때 두 NMOS의 gate 전압은 같아도 drain 전압은 크게 다를 수 있습니다.

Drain 전압이 다르면 같은 NMOS라도 흐르는 전류가 달라집니다. 흔히 구동 능력을 비교할 때는 gate와 drain에 모두 전원 전압을 걸고 전류를 잽니다. 그 전류로 실제 회로의 delay를 얼마나 잘 예측할 수 있을까요? 두 번째 inverter에서 입력과 출력을 동시에 측정해 비교해 봅시다.

### 입력과 출력 파형에서 delay를 재는 법

앞서 두 소자의 구동 능력을 같게 맞춘 inverter를 다시 봅시다. 전원 전압은 $0.8\,\mathrm V$, 출력의 capacitance는 $5\,\mathrm{fF}$입니다. 처음에 입력은 ground, 출력은 전원 전압입니다. 입력 전압을 일정한 속도로 올려서 $20\,\mathrm{ps}$ 만에 전원 전압에 도달하면 그 값을 유지합니다. 이렇게 일정한 기울기로 전압이 변하는 구간을 **ramp**라고 부릅니다. 입력이 올라가기 시작한 순간을 시간의 원점으로 잡겠습니다.

처음에는 PMOS가 켜져 있어도 channel 양 끝에 전압 차이가 없습니다. 입력이 $0.25\,\mathrm V$를 넘으면 NMOS에 전류가 흐르기 시작합니다. 출력 전압이 내려가면서 PMOS를 통해서도 전류가 들어올 수 있습니다. Load를 방전시키는 건 **두 전류의 차이**입니다. 이 모델에서는 입력이 $0.55\,\mathrm V$를 넘으면 PMOS가 꺼집니다. 그 뒤에도 drain 전압은 계속 내려가고, 결국 NMOS 전류도 줄어듭니다.

{% include dtco/diagram.html unit="03" %}

입력이 전원 전압의 절반을 지나는 시각을 $t_i$, 출력이 절반을 지나는 시각을 $t_o$라고 합시다. 출력이 high에서 low로 바뀌므로 이때의 delay를 $t_{PHL}=t_o-t_i$이라고 씁니다. 반대 방향은 $t_{PLH}$입니다. 사양에 따라 두 값의 평균을 쓰기도 하고 더 긴 쪽을 쓰기도 합니다. 반면 **한 신호**가 두 기준 전압 사이를 지나가는 시간은 transition time 또는 **slew**라고 합니다. 처음부터 끝까지 일정한 속도로 20 ps 동안 올라가면 10-90% 구간은 16 ps, 20-80% 구간은 12 ps입니다.

그림에서 입력은 $10\,\mathrm{ps}$에, 출력은 약 $28.40\,\mathrm{ps}$에 중간 전압을 지납니다. 두 시각의 차이가 $18.40\,\mathrm{ps}$입니다. 처음에 $50\,\mathrm{ps}$를 더 기다렸다가 입력을 올렸다면 두 시각 모두 그만큼 늦어지지만 delay는 같습니다.

### 두 시각 사이에 전하가 얼마나 빠져나갔을까?

아래 그림에서 색칠한 부분을 세로로 잘게 잘라 보세요. 가느다란 조각 하나의 높이는 $I_n-I_p$, 폭은 $dt$입니다. 둘을 곱한 면적이 그 짧은 시간에 빠져나간 전하량입니다. 출력 node의 전류식을 적분하면 같은 양을 출력 전압의 변화로도 구할 수 있습니다.

$$
\begin{aligned}
&C_L[V_{out}(t_i)-V_{DD}/2]\\
&\quad=\int_{t_i}^{t_o}(I_n-I_p)\,dt.
\end{aligned}
$$

{% include dtco/diagram.html unit="03" panel="3" %}

입력이 전원 전압의 절반에 도달했을 때도 출력 전압은 약 $0.7972\,\mathrm V$나 됩니다. 그 순간의 입력 전압을 그대로 유지하고 기다리면 앞서 구한 VTC대로 출력이 $0.4\,\mathrm V$까지 내려갑니다. 아직 그만큼 전하가 빠져나갈 시간이 없었던 겁니다.

적분은 NMOS가 켜진 순간이 아니라 입력 전압이 절반에 도달한 순간부터 시작합니다. 전원 전압에서 절반까지 내려가는 데 필요한 $2\,\mathrm{fC}$ 중 약 $0.014\,\mathrm{fC}$는 그 전에 빠져나갔습니다. 색칠한 부분의 면적은 나머지 $1.986\,\mathrm{fC}$입니다.

$t_o>t_i$일 때 색칠한 부분과 폭도 같고 면적도 같은 직사각형을 그려 봅시다. 그 높이가 바로 **delay를 재는 동안 출력에서 빠져나간 평균 전류**입니다. 이 예에서는 약 $1000(1.986/18.40)=108\,\mu\mathrm A$입니다. 남은 전하량을 이 평균 전류로 나누면 delay가 정확히 나옵니다. 다만 직사각형을 그리려면 이미 파형을 알고 있어야 하니, 이 방법으로 delay를 미리 예측한 건 아닙니다.

아래 실습에서 load는 그대로 두고 입력 전압이 올라가는 시간을 늘려 보세요. 입력이 전원 전압의 절반에 이르기도 전에 NMOS를 통해 전하가 빠져나가기 시작합니다. 그래프에서 색칠한 부분의 왼쪽 끝은 NMOS가 켜진 시각이 아니라 delay를 재기 시작한 시각입니다.

### 파형을 전부 계산하지 않고도 추정할 수 있을까?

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

{% include dtco/diagram.html unit="03" panel="2" %}

가로축은 시간이 아니라 **gate 전압**입니다. 점선으로 그린 VTC는 입력 전압을 하나씩 정해 놓고 출력이 안정될 때까지 기다렸다가 얻은 곡선입니다. 반면 파란 선은 입력을 한 번만 올려 가며 매 순간 gate 전압과 drain 전압을 함께 기록한 결과입니다. 오른쪽 끝에서 왜 선이 수직으로 내려갈까요? Gate 전압은 $0.8$ V에 도달한 뒤 그대로인데, load capacitor는 여전히 방전 중이라 drain 전압만 더 내려가기 때문입니다.

앞의 시간 그래프와 달리 여기서는 입력 전압을 더 천천히 올렸습니다. 입력이 다 올라가기 전에 출력 전압이 꽤 내려간 이유입니다. 아래 실험에서 입력을 올리는 속도만 바꿔 보세요. 파란 선은 달라져도 VTC와 두 DC 측정점은 그대로입니다.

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

출력에서 빠져나가는 전류를 구하려면 NMOS 전류에서 PMOS 전류를 빼야 합니다. 전류 파형도 직선이 아닙니다. 입력이 아주 빨리 올라가면 delay를 재는 동안 gate 전압은 거의 내내 전원 전압에 가깝습니다. 이럴 때 두 값을 똑같이 반영하면 gate 전압이 낮을 때의 영향을 지나치게 크게 잡게 됩니다.

</details>

그런데 왜 두 값을 더해 반으로 나눌까요? 출력에서 빠져나가는 순전류가 첫 번째 값에서 두 번째 값까지 **시간에 따라 직선으로** 변한다면 그래프 아래에는 사다리꼴이 생깁니다. 이때 평균 높이가 바로 두 값의 산술평균입니다. Load가 $5\,\mathrm{fF}$이고 입력이 $20\,\mathrm{ps}$ 동안 올라갈 때 두 계산을 비교해 보세요.

| 전류를 구한 방법 | 전하량 (fC) | 평균 전류 (µA) | Delay (ps) |
|:--|--:|--:|--:|
| 두 DC 측정값의 평균 | 2.000 | 77.25 | 25.89 |
| 두 신호의 기준 전압 통과 시점 사이의 평균 | 1.986 | ≈108 | 18.40 |

표의 단위로 전하량을 전류로 나눈 뒤 $1000$을 곱하면 ps 단위의 시간이 나옵니다. 전하량 차이는 $1\%$도 안 됩니다. 여기서는 **평균 전류**가 달라서 시간이 이렇게 차이 납니다. 입력을 더 천천히 올려 보세요. DC 전류 두 개는 그대로인데 빨간 직사각형의 윗변이 보라색 선 아래로 내려갑니다. 두 점의 전류로 delay를 추정하려면 실제로 쓸 입력 속도 범위에서 둘 사이의 관계를 확인해 둬야 합니다.

{% include dtco/experiment.html lab="03" %}

### 같은 소자에서 입력 속도만 바꾸면

회로 시뮬레이터 [ngspice][ng]로 구한 $t_{PHL}$입니다. 단위는 ps입니다. 같은 열에서 위아래로 비교하면 입력이 바뀌는 데 걸리는 시간만 다릅니다.

| 입력 상승 시간 전체 | 2 fF | 5 fF | 10 fF |
|:--|--:|--:|--:|
| 2 ps | 5.73 | 13.51 | 26.47 |
| 20 ps | 10.63 | 18.40 | 31.35 |
| 80 ps | 21.70 | 34.10 | 47.70 |

{% include dtco/diagram.html unit="03" panel="4" %}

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
.measure tran sf trig v(out) val=0.64 fall=1 targ v(out) val=0.16 fall=1
.end
```

세 번째로 측정한 값은 출력 전압이 전원 전압의 $80\%$에서 $20\%$까지 내려가는 데 걸린 시간입니다. ngspice 47에서 얻은 값은 다음과 같습니다. 단위는 초입니다.

```text
tphl = 1.83958e-11  targ=7.83958e-11  trig=6.00000e-11
tplh = 1.83958e-11  targ=3.48396e-10  trig=3.30000e-10
sf   = 1.87235e-11  targ=8.92604e-11  trig=7.05368e-11
```

초 단위의 값에 $10^{12}$을 곱하면 ps 단위가 됩니다. 입력은 50 ps에 오르기 시작해 60 ps에 전원 전압의 절반을 지납니다. 출력이 같은 전압을 지나는 시각은 78.3958 ps입니다. 두 시각의 차이인 delay는 18.3958 ps인데, **출력 slew**는 18.7235 ps입니다. 입력 slew는 12 ps에 불과합니다. 세 값 모두 같은 파형에서 읽은 값입니다.

실습을 재현할 때는 세 측정값이 각각 위 결과와 $0.01$ ps 이내로 일치하는지 확인하세요. 이번에는 종료 시각만 `550p`에서 `70p`로 앞당겨 보세요. 입력은 기준 전압을 지났지만 출력은 아직 도달하지 않았습니다. ngspice에 `out of interval`이 뜨면 delay가 0 ps인 게 아니라 측정값이 없는 겁니다. 종료 시각을 `550p`로 되돌린 뒤 두 곳의 `20p`만 바꾸거나 load의 `5f`만 바꾸면 표의 다른 칸도 계산할 수 있습니다. 위 실습에서는 같은 channel 전류식을 쓰되, 짧은 시간 구간마다 중간 시점의 전류를 추정해 출력 전압을 계산합니다.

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

### Load가 두 배면 delay도 두 배일까?

같은 만큼 출력 전압을 낮출 때 load capacitance가 두 배면 빼내야 할 전하량도 두 배입니다. 평균 방전 전류가 같다면 걸리는 시간도 두 배겠지요. 그런데 delay는 입력이 중간 전압을 지날 때부터 잽니다. 그때까지 두 load에서 각각 전하가 얼마나 빠져나갔을까요? 그때부터 출력이 중간 전압에 도달할 때까지의 평균 전류도 서로 같을까요?

<details markdown="1">
<summary>입력이 가장 빠를 때와 가장 느릴 때, 표의 마지막 두 열 비교하기</summary>

2 ps일 때 비율은 약 1.96인데 80 ps일 때는 약 1.40입니다. 입력이 거의 순간적으로 바뀌면 두 load 모두 출력 전압에 따라 같은 전류식으로 방전됩니다. 이때는 capacitance에 비례해 시간을 늘리면 파형도 잘 맞습니다. 입력이 천천히 바뀔 때는 출력이 늦어진다고 입력도 함께 늦어지는 게 아닙니다. 출력 파형만 시간축 방향으로 늘리면 더 이상 전류식이 맞지 않습니다.

입력이 바뀌는 데 걸리는 시간이 무시할 만큼 짧지 않다면 load의 비율만으로 delay를 비교하기 어렵습니다.

</details>

앞단에서 입력 전압을 얼마나 빨리 올려 주느냐에 따라 delay가 달라졌습니다. 그렇다면 출력에 연결된 회로는 어떨까요? 지금까지는 load를 나타내는 capacitor의 한쪽 전극을 ground에 연결했습니다. 하지만 다음 MOSFET의 gate와 drain 사이에도 capacitance가 있고, 신호가 바뀌면 drain 전압도 달라집니다.

[na]: https://research.ibm.com/publications/the-effective-drive-current-in-cmos-inverters
[ng]: https://ngspice.sourceforge.io/docs.html

## 다음 회로의 출력이 앞단에 미치는 영향
{: #unit-04 }

두 inverter 사이의 배선을 X라고 합시다. X는 첫 번째 inverter의 **출력**이자 두 번째 inverter의 **입력**입니다. 두 번째 inverter의 출력은 Y라고 하겠습니다. 앞에서처럼 X와 ground 사이에 capacitor가 있다면 X의 전압을 고정하는 것만으로 양쪽 전극 사이의 전압도 일정하게 유지됩니다. 더 이상 전하를 공급할 필요가 없지요. 이번에는 ground에 연결했던 전극을 Y로 옮겨 봅시다. X의 전압을 고정해도 Y의 전압이 바뀌면 **두 전극 사이의 전압**은 달라집니다.

X에 연결된 gate 전압은 고정하고 Y에 연결된 drain 전압만 내려 봅시다. Gate oxide가 완벽한 절연체라면 전류는 어디로 흐르는 걸까요?

### 금속판 두 장으로 생각해 보자

두 단자 사이의 coupling만 따로 보려고 $0.5\,\mathrm{fF}$짜리 capacitor를 연결합니다. 양쪽에 전압원을 따로 연결하면 한쪽 전압을 바꿀 때 다른 쪽 전압을 원하는 값에 고정할 수 있습니다.

첫 식에서는 이 두 전극 사이의 capacitance만 고려합니다. Gate 전압이 더 높을 때 gate 쪽 전하가 양수가 되도록 하고, gate로 들어오는 전류를 양수로 정합니다. 그림에서 ground에 연결된 다른 capacitor는 gate 전압이 일정한 동안에는 전류가 흐르지 않습니다.

{% include dtco/diagram.html unit="04" %}

$$
\begin{aligned}
Q_g&=C_{gd}(V_g-V_d),\\
i_g&=C_{gd}\left(\frac{dV_g}{dt}-\frac{dV_d}{dt}\right).
\end{aligned}
$$

Gate 전압을 고정하고 drain 전압을 $0.8\,\mathrm V$만큼 내리면 전압원에서 gate로 $0.4\,\mathrm{fC}$의 전하가 들어옵니다. 반대쪽 전극에서는 같은 양의 양전하가 빠져나갑니다. 전하가 유전체를 통과할 필요는 없습니다. 전압이 바뀌기 전에도, 다 바뀐 뒤에도 전류는 0 A입니다.

### 앞단의 driver가 공급할 전하량은 얼마일까?

이번에는 gate 전압을 0에서 $0.8\,\mathrm V$까지 올립니다. Gate와 ground 사이의 $1\,\mathrm{fF}$도 계산에 넣고, 이 값을 $C_0$라고 하겠습니다. 그러면 **gate 전체의 전하 변화량**은 다음과 같습니다.

$$
\Delta Q_g=C_0\Delta V_g+C_{gd}(\Delta V_g-\Delta V_d).
$$

Gate와 ground 사이의 capacitor를 충전하는 데는 어느 경우든 $0.8\,\mathrm{fC}$가 필요합니다. 두 번째 항은 **양쪽 전압이 각각 어느 방향으로 얼마나 변했는지**에 따라 달라집니다. Gate 전압은 ground에서 전원 전압까지 올라가고, 반대로 drain 전압은 전원 전압에서 ground까지 내려간다고 합시다. 그러면 $V_g-V_d$는 $-0.8$에서 $+0.8\,\mathrm V$로 바뀝니다. 어느 단자도 전원 전압을 넘지 않는데 두 단자 사이의 전압은 $1.6\,\mathrm V$만큼 변합니다.

| Drain 전압 | Gate와 drain 사이 전압 차이의 변화량 | Gate의 전체 전하 변화량 |
|:--|--:|--:|
| 0.8 V 상승 | 0 V | 0.8 fC |
| 일정 | 0.8 V | 1.2 fC |
| 0.8 V 하강 | 1.6 V | 1.6 fC |

마지막 줄이 inverter 동작과 비슷합니다. Gate와 drain 사이의 capacitor에만 필요한 전하량을 보면 drain 전압을 고정했을 때의 두 배입니다. 이를 **Miller multiplication**이라고 합니다. 모든 capacitance가 두 배가 되는 건 아닙니다. 첫 줄은 두 전극을 별도로 구동한 예로, 입력과 출력이 반대로 바뀌는 inverter의 일반적인 동작과는 다릅니다.

### 전하가 driver로 되돌아갈 수도 있을까?

표의 첫 줄에서 gate에 최종적으로 더해진 전하량이 가장 적습니다. **최대 전류**도 가장 작을까요? 먼저 두 전압을 동시에 같은 속도로 올려 보세요. 그다음에는 gate 전압이 다 올라간 뒤에 drain 전압을 올려 봅니다. 두 실험에서 달라지는 건 각 전압이 올라가는 시점뿐입니다.

{% include dtco/diagram.html unit="04" panel="4" %}

두 번째 실험에서는 driver가 처음에 $1.2\,\mathrm{fC}$를 공급했다가 나중에 $0.4\,\mathrm{fC}$를 **돌려받습니다**. 이때 gate 전압은 그대로입니다. Drain 전압이 gate 전압에 가까워지면 두 전극 사이의 전기장이 약해집니다. Gate에 더 쌓아 뒀던 양전하가 필요 없어지는 겁니다. 이때 전류가 음수라고 해서 gate leakage가 생긴 건 아닙니다. 전하가 돌아왔다는 사실만으로 driver가 에너지를 얼마나 회수했는지도 알 수 없습니다.

{% include dtco/experiment.html lab="04" %}

<details markdown="1">
<summary>전체 전하량이 같아도 최대 전류가 다른 이유</summary>

Gate 전압의 변화율이 0이 아닌 구간에서 gate로 들어오는 전체 전류를 그 변화율로 나눠 봅시다. 이 값이 **apparent input capacitance**입니다. Gate와 ground 사이에 capacitor를 하나만 달아서 그 순간 똑같은 전류가 흐르게 하려면 capacitance가 얼마여야 하는지를 나타냅니다.

$$
C_{\mathrm{app}}=C_0+C_{gd}\left(1-\frac{dV_d}{dV_g}\right).
$$

이렇게 계산한 값은 두 전압이 함께 변하는 방식에 따라 달라집니다. 두 전압이 동시에 반대 방향으로 20 ps 동안 일정한 속도로 변하면 $1.6\,\mathrm{fC}$가 $80\,\mu\mathrm A$의 일정한 전류로 공급됩니다. 반면 gate 전압이 다 올라간 직후에 drain 전압이 내려가기 시작하면 앞 구간의 전류는 $60\,\mu\mathrm A$, 뒤 구간은 $20\,\mu\mathrm A$입니다. 두 경우의 총전하량은 같습니다. 두 번째 경우의 뒷구간은 gate 전류가 흐르는데도 gate 전압의 기울기가 0이라 위 식을 쓸 수 없습니다.

```python
def charge(drain_step, gate_step=0.8):
    return 1.0*gate_step + 0.5*(gate_step-drain_step)  # fC

for dv in (0.8, 0., -0.8):
    print(dv, round(charge(dv), 3))
first, second = charge(0.), charge(-0.8, 0.)
assert abs(first+second-charge(-0.8)) < 1e-12
print([round(q/20*1000) for q in (first, second)])  # µA
```

</details>

### 회로 시뮬레이터는 각 단자의 전하량을 어떻게 계산할까?

두 금속판으로 만든 capacitor에서는 한쪽 전극에 쌓인 만큼 다른 쪽 전극에서 전하가 빠져나갑니다. MOSFET에는 gate, drain, source, body가 있습니다. Gate 전압을 바꾸면 source와 drain **양쪽에서** channel로 전하가 들어올 수 있고, drain 전압을 바꾸면 channel 안의 전하 분포도 달라집니다. 그래서 channel에 있는 전하량을 모두 더한 값만으로는 각 단자에 흐르는 전류를 계산할 수 없습니다.

한 가지 방법이 **linear charge partition**입니다. Channel을 길이 방향으로 잘게 나눈 뒤 각 구간의 전하를 source와 drain에 나눠 배정합니다. Source 끝에서는 전부 source에, drain 끝에서는 전부 drain에 배정하고, 그 사이에서는 거리에 따라 두 비율이 선형으로 달라지게 합니다.

{% include dtco/diagram.html unit="04" panel="2" %}

Channel의 전하를 단자별로 나눈다는 게 무슨 뜻일까요? Source에서 drain까지 거리의 3/4 지점에 있는 얇은 구간을 봅시다. 이 구간의 전하가 $-0.08\,\mathrm{fC}$만큼 변하면 그림과 같은 linear partition에서는 drain 쪽에 $-0.06\,\mathrm{fC}$, source 쪽에 $-0.02\,\mathrm{fC}$를 더합니다. 모든 구간에서 구한 값을 더하면 됩니다. 전자 하나하나의 이동 경로를 추적한 게 아닙니다.

<details markdown="1">
<summary>Channel 전체 전하를 반씩 나누면 안 될까?</summary>

$q(x)$를 channel의 폭까지 고려한 단위 길이당 mobile charge라고 합시다. 전하의 부호도 포함합니다. Linear partition에서 drain과 source에 배정하는 양은 다음과 같습니다.

$$
\begin{aligned}
Q_d^{ch}&=\int_0^L\frac{x}{L}q(x)\,dx,\\
Q_s^{ch}&=\int_0^L\left(1-\frac{x}{L}\right)q(x)\,dx .
\end{aligned}
$$

{% include dtco/diagram.html unit="04" panel="5" %}

전하가 고르게 분포하면 첫 번째 적분은 전체의 절반입니다. 이번에는 $q(x)=q_0(1-x/L)$인 삼각형 분포를 넣어 보세요. 전체 전하는 $q_0L/2$이고 drain 쪽은 $q_0L(1/2-1/3)=q_0L/6$로 전체의 1/3에 불과합니다. 전하가 많이 모인 곳이 source 근처라서 대부분을 source 쪽에 배정하기 때문입니다. 두 분포는 가중치의 영향을 비교하기 위한 예입니다. 특정 bias에서 실제 전하 분포가 이렇다는 뜻은 아닙니다. [Ward와 Dutton][ward]

</details>

**Compact model**은 회로 시뮬레이터에서 소자의 동작을 계산할 때 쓰는 방정식들의 모음입니다. Quasi-static 근사에서는 전하 분포가 그 순간의 단자 전압에 따라 지체 없이 정해진다고 봅니다. 따라서 네 단자의 전하 $Q_g,Q_d,Q_s,Q_b$를 단자 전압의 함수로 쓸 수 있습니다. 미분값 $dQ_i/dt$는 단자 $i$로 들어가는 전류 중 전하가 변해서 생기는 성분입니다. 여기에 conduction current도 더해야 합니다. [Ward와 Dutton의 논문][ward]에서 전하 보존을 만족하도록 모델을 구성하는 방법을 볼 수 있습니다.

<details markdown="1">
<summary>Capacitance matrix의 각 원소는 무슨 뜻일까?</summary>

특정 bias에서 전압을 아주 조금 바꿔 봅니다. 미분값의 부호를 그대로 둔 행렬을 다음과 같이 정의합니다.

$$
\begin{aligned}
J_{ij}&=\frac{\partial Q_i}{\partial V_j},\\
i_i^{(Q)}&=\sum_j J_{ij}\frac{dV_j}{dt}.
\end{aligned}
$$

한 전압으로 미분할 때 나머지 단자의 전압은 고정합니다. 앞의 금속판 예에서는 $J_{gd}=-C_{gd}$입니다. 반면 표에 capacitance를 기재할 때는 대각선 밖의 미분값에 음수를 곱해 표시하는 경우가 많습니다. 여러 항을 더하기 전에 부호를 어떻게 정의했는지 확인해야 합니다.

* 모델에 포함한 단자 전하의 합이 일정하면 $J$의 각 열을 더한 값은 0입니다. 한 단자의 전압만 바꿨을 때 모든 단자에서 일어난 전하 변화를 합한 결과입니다.
* 모든 단자의 전압을 똑같이 올려도 각 단자의 전하가 변하지 않으면 각 행을 더한 값도 0입니다. 전압의 차이만 중요하기 때문입니다.

두 조건을 모두 만족해도 $J_{gd}=J_{dg}$일 필요는 없습니다. 왼쪽은 drain 전압을 바꿨을 때 gate 전하가 얼마나 변하는지, 오른쪽은 gate 전압을 바꿨을 때 drain에 배정한 전하가 얼마나 변하는지 나타냅니다. 앞의 linear partition에서는 channel을 잘게 나눠 각 구간 전하의 $x/L$만큼을 drain에, 나머지를 source에 배정했습니다. $x$는 source부터 잰 거리입니다. 두 가중치의 합이 어디서나 1이라고 해서 두 미분값까지 같아지는 건 아닙니다.

전압이 크게 바뀌면 미분값 자체도 달라질 수 있습니다. 다른 전압을 고정한 상태에서 gate 전압이 0.8 V만큼 오르는 동안 $J_{gg}$가 1에서 2 fF까지 선형으로 증가한다고 합시다. 전하량을 구하려면 마지막 값에 전체 전압 변화를 곱하는 대신 구간 전체에서 적분해야 합니다. 필요한 전하량은 $1.5\times0.8=1.2$ fC입니다.

</details>

### 어느 단자에서 본 capacitance일까?

{% include dtco/diagram.html unit="04" panel="3" %}

Source를 ground에 연결하고, 이번 계산에서는 소자의 전하 변화를 값이 일정한 capacitor 세 개로 나타낼 수 있다고 가정합시다. Drain 전압을 고정하고 입력에서 보면 $C_{gg}=1.5\,\mathrm{fF}$입니다. 반대로 gate 전압을 고정하고 drain에서 보면 $C_{gd}+C_{ds}=0.7\,\mathrm{fF}$입니다. 그런데 두 전압이 같은 속도로 반대 방향으로 변할 때는 앞단에서 $1+2(0.5)=2\,\mathrm{fF}$를 충전하는 것과 같습니다. 세 값 모두 같은 회로에서 나온 결과입니다. 무엇을 고정하고 어디에서 봤느냐가 다릅니다.

$C_{ds}$를 더해도 drain 전압을 고정한 상태에서 gate 쪽을 측정하면 차이가 없습니다. 하지만 실제 switching 중에는 drain 전압이 바뀌는 속도가 달라집니다. 그래서 $C_{gd}$를 통해 gate 전류에도 **간접적으로** 영향을 줍니다. $C_{gg}$만 측정해서는 switching 중의 load를 알 수 없는 이유입니다.

<details markdown="1">
<summary>세 단자에서 전하량이 변한 만큼을 더하면 정말 0이 될까?</summary>

Source를 ground에 연결하기 전에 독립된 세 번째 단자로 둡니다. 두 단자 사이에 capacitor가 하나 있으면 양쪽 대각 성분에는 그 값을 더하고, 서로 상대 단자의 전압으로 미분한 두 성분에서는 그 값을 뺍니다. 예를 들어 gate와 drain 사이의 capacitor는 gate 전하를 gate 전압으로 미분한 값에 $+0.5$, drain 전압으로 미분한 값에 $-0.5$만큼 기여합니다. Gate, drain, source 순으로 쓰면 다음과 같습니다. 단위는 fF입니다.

$$
J=\begin{pmatrix}
1.5&-0.5&-1\\
-0.5&0.7&-0.2\\
-1&-0.2&1.2
\end{pmatrix}.
$$

어느 행이든, 어느 열이든 더하면 0입니다. Gate와 drain 전압이 반대 방향으로 변할 때 각 단자의 전압 변화량을 volt 단위로 넣어 봅시다. 결과의 단위는 fC입니다.

$$
\Delta \mathbf Q=J
\begin{pmatrix}0.8\\-0.8\\0\end{pmatrix}
=\begin{pmatrix}1.60\\-0.96\\-0.64\end{pmatrix}.
$$

Source 전압은 그대로인데 전하량은 달라졌습니다. Source를 ground에 연결하는 배선을 빼고 계산하면 $0.64\,\mathrm{fC}$만큼 전하가 안 맞습니다. 여기서는 capacitance가 일정하므로 전압이 크게 바뀌어도 이렇게 한 번에 곱해 계산할 수 있습니다. Bias에 따라 capacitance가 달라지는 transistor라면 일반적으로 양 끝의 전하량을 구해 빼거나, 미분값이 달라지는 걸 고려해 적분해야 합니다.

</details>

### 어디까지가 이미 모델에 포함된 값일까?

Channel에서 비롯된 성분은 흔히 **intrinsic**이라고 합니다. Gate가 source나 drain과 겹치는 영역과 가장자리의 fringing field도 전하량에 영향을 줍니다. 이런 성분은 **extrinsic**으로 분류합니다. [BSIM-CMG 매뉴얼의 intrinsic 모델][intrinsic]과 [추가 parasitic 성분을 다룬 부분][extrinsic]을 비교해 보세요. Layout에서 배선의 capacitance를 별도로 추출하기도 합니다. 소자 모델에 어디까지 포함됐고 추출한 회로망은 어디서부터 시작하는지 확인해야 합니다.

<details markdown="1">
<summary>모델에 gate와 drain 사이의 overlap capacitance가 이미 0.5 fF 들어 있다. 다른 자료에도 같은 값이 있다면 한 번 더 넣어야 할까?</summary>

같은 전기장에 의한 기여분이라면 한 번만 넣습니다. 앞에서 두 전압이 반대로 바뀌던 예에서는 이 항을 중복으로 넣으면 필요한 전하량이 $0.8\,\mathrm{fC}$만큼 부풀려집니다. 반면 금속 배선에서 별도로 생기는 성분이라면 실제로 연결된 두 지점 사이에 추가해야 합니다. 둘 다 parasitic이라고 부르니 이름만으로는 구별할 수 없습니다.

</details>

### 처음의 두 소자, 같은 배선에서도 순위가 바뀔까?

처음에 비교한 A와 B로 X의 전압을 $0.8$에서 $0.4\,\mathrm V$까지 낮춰 봅시다. 두 소자의 전류와 자체 capacitance는 처음과 같습니다. 이번에는 X에 연결된 배선이 $0.25\,\mathrm{fF}$, 다음 회로의 입력과 ground 사이가 $1\,\mathrm{fF}$, X와 Y 사이가 $0.5\,\mathrm{fF}$입니다. Y의 전압이 일정하다면 외부 load는 총 $1.75\,\mathrm{fF}$입니다. 두 소자의 방전 시간이 같아지는 $2\,\mathrm{fF}$보다 작으니 A가 먼저 도달하겠죠.

그런데 Y는 inverter의 출력입니다. X의 전압이 내려가는 동안 Y의 전압이 오르기 시작하면 두 전극 사이의 전압 차이는 **X의 전압보다 더 많이** 변합니다. 이 효과만 따로 보려고 Y에 전압원을 연결하고 ground에서 전원 전압까지 $20\,\mathrm{ps}$에 걸쳐 일정한 속도로 전압을 올립니다. 언제부터 올릴지는 우리가 정합니다. 실제 inverter의 출력이 꼭 이런 파형을 보인다는 뜻은 아닙니다.

측정을 마칠 때까지 X에서 전하가 얼마나 빠져나가야 할까요? 앞의 gate 전하 식에 이번에는 gate 전압이 내려간다는 조건을 넣고 **빠져나간 전하량**을 양수로 표시합니다. 첫째 항은 Y의 전압이 일정할 때 빼내야 할 전하량입니다. 여기에는 이미 X와 Y 사이의 capacitance가 들어 있습니다. 둘째 항은 Y의 전압이 오른 탓에 추가로 빼내야 하는 양입니다.

$$
\begin{aligned}
Q_{\rm out}&=(C_i+1.75\,\mathrm{fF})(0.4\,\mathrm V)\\
&\quad+(0.5\,\mathrm{fF})\,\Delta V_Y.
\end{aligned}
$$

$\Delta V_Y$는 **X의 전압이 절반으로 떨어질 때까지** Y의 전압이 얼마나 올랐는지를 나타냅니다. Y가 $12\,\mathrm{ps}$부터 오르게 해 보세요. X가 기준 전압을 지나는 시각은 A가 $11.000\,\mathrm{ps}$, B가 $11.091\,\mathrm{ps}$입니다. 두 시각은 다르지만 아직 Y가 오르기 전이라 $\Delta V_Y$는 둘 다 0 V입니다. 이제 Y가 오르기 시작하는 시각을 조금씩 앞당겨 보세요. 아래 그래프의 시간 차이는 femtosecond 단위입니다. $1000\,\mathrm{fs}=1\,\mathrm{ps}$입니다.

아래 그래프에서는 B의 방전 시간에서 A의 방전 시간을 뺀 값을 표시합니다. 차이가 음수이면 B가 먼저 도달합니다. 위의 파형도 함께 보세요. Y의 전압이 오르기 시작하면 X의 전압이 더 천천히 내려갑니다. 흐르는 전류는 그대로인데 Y의 전압이 오르는 만큼 전하를 더 빼내야 하기 때문입니다.

{% include dtco/experiment.html lab="04b" %}

**연습 문제.** Y의 전압이 $7\,\mathrm{ps}$부터 오르면 두 회로의 방전 시간이 같습니다. Slider를 움직여 보지 않고도 이 시각을 구할 수 있을까요?

<details markdown="1">
<summary>두 소자의 방전 시간이 같았을 때 외부 load에서 빠져나간 전하량을 이용하기</summary>

두 소자의 방전 시간이 같으려면 외부 load에서 빠져나간 전하량이 $2\,\mathrm{fF}$짜리 capacitor를 같은 전압만큼 방전할 때와 같아야 합니다. 이때 두 회로 모두 $12\,\mathrm{ps}$가 걸렸습니다. Y의 전압이 일정할 때보다 $(2-1.75)\times0.4=0.10\,\mathrm{fC}$가 더 빠져나간 셈입니다. 이만큼 차이가 나려면 Y의 전압이 $0.10/0.5=0.20\,\mathrm V$ 올라야 합니다. $0.04\,\mathrm{V/ps}$의 속도로 올리면 $5\,\mathrm{ps}$가 걸리니, 시작 시각은 $12-5=7\,\mathrm{ps}$입니다.

각 소자의 전류로 직접 계산해도 됩니다. Y의 전압이 오르는 동안에는 두 소자 모두 $20\,\mu\mathrm A$만큼의 전류를 더 흘려야 X의 전압이 원래 속도로 내려갑니다. 실제 전류는 그대로이므로 X의 전압이 내려가는 속도를 구할 때 이만큼 빼 줍니다. 아래 코드에서 전류의 단위는 fC/ps, 시간의 단위는 ps입니다.

```python
def crossing(current, ci, start):
    # Required charge with Y stationary; the added ramp lasts 20 ps.
    q = (ci + 1.75) * 0.4
    if q <= current * start:
        return q / current
    t = start + (q - current * start) / (current - 0.020)
    assert t <= start + 20
    return t

for start in (5, 7, 12):
    a = crossing(0.100, 1.0, start)
    b = crossing(0.110, 1.3, start)
    print(start, round(a, 3), round(b, 3))
    assert abs(a - b) < 1e-9 if start == 7 else (b < a) == (start < 7)
```

</details>

이 예에서 두 소자의 시간 차이는 워낙 작아 이 결과만으로 공정을 바꾸기는 어렵습니다. 대신 소자를 고르기 전에 무엇을 더 측정해야 할지는 분명해졌습니다. DC 전류와 drain 전압을 고정하고 잰 gate capacitance 외에도, 실제로 쓸 load를 연결했을 때 두 전압이 시간에 따라 어떻게 변하는지 알아야 합니다.

그렇다면 신호를 받는 쪽을 바꾸면 어떨까요? 두 번째 inverter의 폭을 늘리면 Y의 전압을 더 빨리 바꿀 수 있지만, 그만큼 첫 번째 inverter가 X에서 옮겨야 할 전하량도 늘어납니다. **두 단계를 모두 거쳐** 신호가 가장 빨리 전달되려면 두 번째 inverter의 크기를 얼마로 정해야 할까요?

[ward]: https://docenti.ing.unipi.it/~a008309/mat_stud/PSM/2023/Optional_Material/Articles/Dutton_Ward_JSSC_1978_charge_oriented_cap_model.pdf
[intrinsic]: https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=41
[extrinsic]: https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=44
