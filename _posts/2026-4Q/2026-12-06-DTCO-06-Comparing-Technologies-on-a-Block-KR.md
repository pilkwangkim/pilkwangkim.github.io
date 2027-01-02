---
title: "DTCO 06 - 카메라 칩에 쓸 공정과 회로를 함께 고르는 법"
description: "같은 전력으로 영상을 더 많이 처리하려면 어느 설계가 나을까요? 속도를 제한하는 경로를 찾고 gate 크기와 배선 저항을 함께 바꿔 봅니다."
date: 2026-12-07 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, benchmark, ppa, optimization, gate-sizing]
topic: dtco
math: true
lang: ko
translation_key: dtco-06
series: dtco-from-scratch
series_order: 6
dtco_id: "06"
dtco_units: ["18-PPA-Benchmarks","19-Sensitivity","20-Mini-DTCO"]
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

“영상 필터는 B가 더 빠릅니다.” 이 말만 믿고 B를 골랐다가 오히려 초당 처리하는 영상이 줄어들 수도 있습니다. 두 필터를 비교할 때 전력을 얼마까지 쓸 수 있었는지에 따라 결과가 달라지기 때문입니다. 같은 영상을 처리하더라도 배터리로 구동하는 카메라는 필터에 7 mW밖에 못 쓰고, 다른 기종은 15 mW까지 쓸 수 있다고 합시다.

필터 A와 B는 같은 알고리즘으로 똑같은 결과를 냅니다. 둘 다 칩에서 필터용으로 확보한 공간에 들어갑니다. 전력, 성능, 면적을 통틀어 **PPA**(power, performance, area)라고 하는데, 여기서는 면적을 먼저 따졌습니다. 정해진 공간 안에서 cell을 어떻게 배치할지는 자유지만 옆에 있는 메모리 자리까지 쓸 수는 없습니다.

성능은 무엇으로 비교하면 좋을까요? 필터가 처리를 끝내기도 전에 이미지 센서에서는 다음 pixel이 들어옵니다. 잠깐 밀리는 동안에는 buffer에 쌓아 두면 됩니다. 하지만 오래 촬영하려면 초당 처리하는 pixel 수가 센서에서 보내는 수보다 적어서는 안 됩니다. 쌓이는 속도가 더 빠르면 아무리 큰 buffer도 언젠가는 가득 차니까요.

{% include dtco/notebook.html %}

## 같은 전력에서 두 필터의 성능 비교하기
{: #unit-18 }

우선 두 필터 모두 처음에만 준비 시간이 걸리고 그 뒤로는 매 clock cycle마다 pixel 하나씩 처리를 끝낸다고 합시다. 이때는 주파수를 두 배로 높이면 처리량도 두 배가 됩니다. 그런데 왜 전력까지 늘어날까요? 한 cycle에 쓰는 에너지가 그대로여도 초당 cycle 수가 늘어납니다. 더 짧은 주기에 맞춰 동작하려고 전압까지 높이면 같은 capacitance를 충전하는 데도 에너지가 더 듭니다.

아래 그래프에서 점 하나가 **operating point** 하나입니다. 배선까지 마친 필터가 timing을 만족하는 조건에서 clock frequency와 소비 전력을 한 쌍으로 표시했습니다. 필터마다 layout과 온도, 처리할 영상은 그대로 두고 전압과 주파수를 바꿨다고 가정해 만든 예시 데이터입니다. 점과 점 사이는 직선으로 이어서 중간값을 추정했습니다.

{% include dtco/diagram.html unit="18" %}

7 mW에서 가로선을 그으면 A와 만나는 지점은 1.50 GHz, B와 만나는 지점은 1.25 GHz입니다. 이번에는 15 mW에서 가로선을 그어 보세요. B는 2.50 GHz까지 올라갑니다. A의 주파수는 12 mW와 19 mW에서 구한 두 값 사이에 있습니다. 두 점의 전력 차이 7 mW 중 3 mW를 더 쓸 수 있으니 주파수 차이 0.50 GHz에도 같은 비율을 적용합니다.

$$
\begin{aligned}
f_A&=2.00+\frac{15-12}{19-12}(2.50-2.00)\\
&\approx 2.2143\ \mathrm{GHz}.
\end{aligned}
$$

이번에는 **같은 전력으로** B가 A보다 약 12.9% 높은 주파수에서 동작할 수 있습니다. 순위가 뒤집히는 지점은 1.75 GHz, 9.5 mW입니다. 그래프에서는 두 선이 여기서 만나지만 실제 카메라에서도 이 조건을 설정할 수 있을지는 따로 확인해야 합니다.

반대로 센서에서 보내는 데이터를 빠짐없이 처리하려면 두 필터 모두 2.50 GHz로 동작해야 한다고 합시다. 이 주파수에서 위로 세로선을 그으면 필요한 전력이 나옵니다. A는 19 mW, B는 15 mW입니다. **주파수를 같게 맞추면** B가 전력을 약 21.1% 덜 씁니다. 앞에서는 주파수 차이를 A의 주파수로 나눴고, 이번에는 전력 차이를 A의 전력으로 나눈 겁니다.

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

### 같은 시간에 pixel을 몇 개나 처리했을까?

Pixel 하나를 처리하는 과정을 여러 단계로 나누고 단계 사이에 register를 둡니다. 한 단계에서 첫 pixel을 처리하는 동안 앞 단계에서는 그다음 pixel을 처리할 수 있습니다. 이런 구조를 **pipeline**이라고 합니다. 처음 결과가 나오기까지는 여러 cycle이 걸리지만 모든 단계가 일을 시작하고 나면 매 cycle마다 결과가 하나씩 나올 수 있습니다.

영상을 계속 보내면 2.50 GHz에서 처리량은 2.50 Gpixel/s에 가까워집니다. 이때 A는 초당 19 mJ, B는 15 mJ를 씁니다. 이 에너지를 같은 시간 동안 처리를 끝낸 pixel 수로 나눠 봅시다.

$$
\begin{aligned}
E_A&=\frac{19\ \mathrm{mW}}{2.50\ \mathrm{Gpixel/s}}\\
&=7.6\ \mathrm{pJ/pixel},\\
E_B&=6.0\ \mathrm{pJ/pixel}.
\end{aligned}
$$

처리량이 같으니 전력 절감률과 에너지 절감률이 같습니다. 그런데 B의 메모리에서 pixel 세 개 분량의 데이터를 보낸 뒤 한 cycle씩 쉬어야 한다면 어떨까요? 이렇게 처리가 잠깐 멈추는 걸 **stall**이라고 합니다. 계산할 때는 **기다리는 시간까지 포함한 평균 전력**이 여전히 15 mW라고 가정합니다. 실제로는 기다리는 동안 switching이 줄어들 수 있으니 전력을 다시 재야 합니다.

이제 B의 처리량은 $2.50\times 3/4=1.875$ Gpixel/s입니다. 한 pixel을 처리하는 데 **8.0 pJ**가 듭니다. 전력은 A보다 낮지만 같은 영상을 처리하는 데 필요한 에너지는 오히려 더 많습니다. 필터에서 소비한 에너지와 처리가 끝난 pixel 수를 *같은 시간 구간에서* 측정해야 하는 이유입니다. 짧은 영상이라면 pipeline을 채우고 마지막 pixel이 나올 때까지 배터리에서 쓴 에너지도 포함합니다.

<details markdown="1">
<summary>B가 데이터를 얼마나 자주 기다리면 에너지 절감 효과가 사라질까요?</summary>

B에서 전체 cycle 중 pixel 하나를 처리하는 cycle의 비율을 $q$라 합시다. 같은 주파수에서 A는 계속 매 cycle마다 pixel 하나씩 처리하므로 pixel당 에너지의 비는 다음과 같습니다.

$$
\frac{E_B}{E_A}=\frac{15}{19q}.
$$

두 필터의 평균 전력이 그대로라면 $q>15/19\approx 0.7895$여야 B가 에너지를 덜 씁니다. 그래도 처리량까지 같아지는 건 아닙니다. B가 한 cycle에 처리하는 양이 더 적다면 주파수를 더 높여야 처리량이 같아집니다. 그 주파수에서 timing을 만족하는지 확인하고 전력도 다시 측정해야 합니다.

</details>

### 필터의 전력은 어디까지 포함할까?

B에서 stall을 없애려고 필터 옆에 메모리를 따로 달았다고 합시다. 연산 회로의 전력만 비교한다면 B는 메모리 덕분에 빨라진 만큼만 이득을 보고, 그 메모리가 쓴 전력은 계산에서 빠집니다. 같은 기능을 수행하는 데 필요한 회로를 어디까지 포함할지 먼저 정해야 합니다. 그 안에 있는 cell과 배선의 switching power, cell 내부에서 쓰는 전력, leakage를 비롯해 clock 회로와 메모리의 전력도 포함합니다. 같은 영상을 같은 온도에서 처리하되, 쉬는 회로에 clock을 보내지 않는 **clock gating**을 언제 적용했는지도 기록해 둡니다.

아무리 전력을 적게 써도 배선을 마치지 못했거나 목표 주파수에서 timing을 만족하지 못했다면 그 조건으로 제품을 만들 수는 없습니다. [OpenROAD flow 실습](https://openroad-flow-scripts.readthedocs.io/en/latest/tutorials/FlowTutorial.html)을 보면 어떤 설계에 어떤 제약을 적용해 배선하고 결과를 얻었는지 확인하는 방법이 나옵니다.

### 그래프에서 15 mW라는 값은 어떻게 구했을까?

필터 B의 전압을 0.80 V로 맞췄더니 setup time과 clock에 필요한 여유까지 감안해 한 주기가 적어도 398 ps는 돼야 한다고 합시다. 2.50 GHz에서는 한 주기가 400 ps이니 이 조건을 만족합니다. Hold와 배선에도 문제가 없다면 pipeline이 가득 찬 뒤 2 µs 동안 처리한 pixel 수를 셉니다. 쉬지 않고 동작했다면 5,000개입니다. 같은 시간 동안 전원 전압과 전류의 곱을 적분한 값이 30 nJ라면 평균 전력은 **15 mW**, pixel 하나를 처리하는 데 쓴 에너지는 **6 pJ**입니다. 그런데 전압은 그대로 두고 2.75 GHz로 올리면 한 주기가 363.64 ps밖에 안 됩니다. 전력 계산 결과가 있더라도 이 점은 그래프에 넣으면 안 됩니다.

<details markdown="1">
<summary>가상의 timing과 에너지 데이터로 두 곡선 그리기</summary>

필터마다 배선까지 마친 설계 하나를 두고 전압과 주파수만 바꿉니다. 입력 영상, process corner, 온도는 그대로 두고 각 전압에 맞는 timing 모델과 전력 모델을 씁니다. 같은 pixel 패턴을 중간에 쉬지 않고 반복해서 처리하더라도 주기가 짧을수록 같은 시간에 더 많은 pixel을 처리합니다. 에너지는 각 조건에서 따로 구해야 합니다.

```python
# Fixed 2 us window, after fill. (GHz, V, minimum period in ps, total nJ).
# Hold, area and routing checks pass in this example.
trials = {
    "A": [(1, .62, 982, 8), (1.5, .70, 655, 14), (2, .76, 485, 24),
          (2.5, .84, 392, 38), (3, .90, 331, 56)],
    "B": [(1, .62, 964, 12), (1.5, .70, 647, 16), (2, .76, 493, 22),
          (2.5, .80, 398, 30), (2.75, .80, 398, None), (3, .90, 329, 42)]
}
valid = []
for name, rows in trials.items():
    for f, v, need, energy in rows:
        if 1000/f < need:
            print("late", name, f, v)
            continue
        assert energy is not None
        valid.append((name, f, energy/2))  # nJ / us = mW

def beats(a, b):
    return a[1] >= b[1] and a[2] <= b[2] and a[1:] != b[1:]

front = [b for b in valid if not any(beats(a, b) for a in valid)]
print(front)
assert max(f for _, f, p in front if p <= 15) == 2.5
assert min(p for _, f, p in front if f >= 2.5) == 15
```

주파수별로 비교하면 1, 1.5 GHz에서는 A가, 2, 2.5, 3 GHz에서는 B가 전력을 덜 씁니다. 코드에서는 더 빠르면서 전력도 적게 쓰거나, 한쪽이 같고 나머지가 더 나은 대안이 있으면 해당 설정을 제외합니다. 이렇게 남은 다섯 가지는 설계 단계에서 고를 수 있는 후보입니다. B를 넣어 만든 카메라가 낮은 주파수에서만 A를 쓸 수는 없습니다.

</details>

### 전력을 고정할 때와 주파수를 고정할 때

목표 주파수를 2.50 GHz로 맞추고 전력 한도를 7 mW에서 15 mW로 올려 보세요. 필터 자체가 달라진 건 아니니 두 곡선은 그대로입니다. 위쪽 그래프에서는 가로선과 각 곡선의 교점으로 최고 주파수를 추정합니다. 아래쪽 그래프에서는 반대로 목표 주파수에 세로선을 그어 두 필터가 각각 얼마의 전력을 필요로 하는지 읽어 보세요.

첫 그래프의 동그라미는 점으로 표시한 조합 중에서 전력 한도를 지키면서 가장 빠른 설정입니다. 이 설정으로도 목표 주파수를 못 맞출 수 있습니다. 전력 한도를 조금씩 올릴 때 가로선과 그래프의 교점은 움직이는데 동그라미는 왜 한동안 그대로일까요?

{% include dtco/experiment.html lab="18" %}

### 보간한 지점에서 실제로 동작할 수 있을까?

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

위 코드는 표에 없는 범위의 값이 들어오면 계산을 중단합니다. 또 이 코드로 전력에 해당하는 주파수를 하나로 정하려면 주파수가 올라갈 때마다 전력도 커져야 합니다. 실제로 측정한 값이 들쭉날쭉하다면 각 점을 그대로 놓고 timing과 전력 조건을 모두 만족하는 설정을 고릅니다. 더 빠르고 전력까지 적게 쓰는 설정이 있다면 느린 쪽은 제외해도 됩니다. 차이가 작을 때는 순위가 뒤집히는 지점을 구하기 전에 같은 조건에서 몇 번 더 측정해 보는 편이 좋습니다.

### 공정만 바꿨을 때와 회로까지 바꿨을 때

B에서 via 저항만 낮추면 어떤 효과가 있을까요? 두 공정에서 모두 허용하는 layout을 고른 다음 parasitic을 추출하는 모델에서 via 저항만 바꿉니다. Cell과 배선을 그대로 둔 채 timing과 전력을 다시 계산하면 **현재 설계에서** 저항이 낮아진 효과만 따로 알 수 있습니다. 공정 모델을 통째로 바꾸면 다른 parasitic도 달라질 수 있습니다. Cell 크기나 pin 위치가 호환되지 않으면 같은 layout으로 비교하기도 어렵습니다.

이번에는 gate의 크기와 buffer를 포함한 mapped netlist는 고정하고 배치와 배선만 새로 해 봅시다. Via 저항이 커져도 배선이 짧아져서 delay가 줄 수 있습니다. Floorplan과 제약 조건을 맞추고 설계를 최적화하는 데도 비슷한 시간과 자원을 씁니다. 도중에 도구가 buffer를 추가했다면 더 이상 같은 netlist를 비교하는 게 아닙니다.

마지막으로 낮아진 저항을 감안해 설계도 바꿔 봅시다. Buffer를 하나 빼면 cell을 놓을 자리가 생깁니다. 대신 앞단 gate가 배선과 다음 단의 입력을 직접 구동해야 하니 delay가 얼마나 달라지는지 먼저 확인해야 합니다. 두 공정에서 구현할 기능과 면적 한도를 같게 두고 비슷한 시간과 자원을 들여 synthesis부터 placement, routing까지 다시 합니다. 공정별로 어디까지 성능을 높일 수 있는지 알아보는 겁니다. 이렇게 목표값마다 가장 좋은 결과를 골라 이어 놓은 곡선에서는 이웃한 두 점이 서로 다른 layout에서 나올 수도 있습니다. 이미 만든 칩에서 전압을 바꾼다고 cell의 위치까지 달라지지는 않으니 앞의 그래프와는 구분해서 봐야 합니다.

{% include dtco/diagram.html unit="18" panel="2" %}

공개 연구에서 말하는 개선율은 무엇과 비교한 값일까요? [imec과 Arm의 연구](https://www.imec-int.com/en/articles/backside-power-delivery-options-dtco-study)에서는 고성능 A14 nanosheet용 설계 환경에서 64-bit processor block의 전원망 세 가지를 비교했습니다. Backside 방식은 웨이퍼 뒷면에서 수직으로 연결한 via를 통해 매립형 전원선(buried power rail)에 전력을 공급합니다. 허용한 IR drop은 35 mV입니다. 똑같은 backside 방식이라도 어떤 전원망과 비교하느냐에 따라 개선율이 달라집니다.

| Backside 방식과 비교한 기준 | 주파수 | Core 면적 |
| --- | ---: | ---: |
| 기존 frontside 전원망 | +6% | −16% |
| Buried power rail을 쓴 frontside 전원망 | +2% | −8% |

이 수치는 block을 설계해 평가한 결과입니다. 같은 자료에 나오는 소자 제작 결과나 ring oscillator simulation과는 구분해야 합니다. Ring oscillator 주파수가 곧 processor의 clock 주파수는 아니니까요.

그렇다면 왜 더 작은 core에 같은 회로를 넣을 수 있었을까요? 출력 pin에 접근할 수 있는 유일한 track을 전원선이 차지했다면, 그 선을 옮기는 것만으로도 신호선이 돌아갈 필요가 없어집니다. 반면 소자 폭 때문에 cell을 더 작게 만들 수 없다면 track이 비어도 면적은 그대로일 수 있습니다. 어느 쪽인지 알려면 같은 core 면적에서 우회하는 배선과 연결하지 못한 pin부터 비교합니다. 그다음 core 면적을 줄여 가며 timing, 배선, IR drop을 다시 확인합니다. 표에 나온 개선율만으로는 카메라의 배선 길이나 같은 처리량에서의 전력을 알 수 없습니다.

<details markdown="1">
<summary>연습: 전력을 24 mW까지 쓸 수 있는 고객에게 이 그래프만 보고 제품을 추천해도 될까요?</summary>

A는 24 mW보다 낮은 쪽과 높은 쪽에 모두 데이터가 있지만 B의 마지막 점은 21 mW입니다. 그래도 B가 한도 안에서 적어도 3 GHz로 동작한다는 건 압니다. 보간한 A의 주파수는 3 GHz에 못 미치므로 이미 확인한 B의 동작 속도가 A의 추정치보다 빠릅니다. 다만 24 mW에서 B의 최고 속도나 정확한 개선율까지는 알 수 없습니다. B에서 허용하는 다음 설정의 결과를 요청하거나 3 GHz가 실제 상한인지 확인해야 합니다.

</details>

### Threshold voltage가 같으면 leakage도 같을까?

후보 소자마다 회로를 다시 설계하려면 시간이 꽤 걸립니다. 우선 두 소자의 threshold voltage를 같게 맞추고 on current가 큰 쪽을 고르면 어떨까요? 같은 전원 전압으로 구동하면 두 소자의 gate overdrive가 같고, gate 전압을 영으로 내렸을 때 threshold와의 차이도 같습니다.

카메라는 다음 영상을 기다리는 동안에도 전력을 씁니다. 두 소자에서 threshold에 해당하는 전류가 같다고 해 봅시다. Gate 전압을 threshold에서 똑같이 내렸을 때 전류도 같은 비율로 줄어들까요?

$I_{\rm off}$를 맞춰 놓으면 off 상태에서 새는 전류가 같을 때 어느 소자가 더 큰 전류를 공급할 수 있는지 비교할 수 있습니다. 이때 gate와 drain의 bias, 온도, 소자 폭을 어떻게 정했는지도 중요합니다. Transistor 하나당 비교할 때와 layout의 단위 폭당 비교할 때 결과가 다를 수 있기 때문입니다. 반면 동일한 기준 전류에서 추출한 threshold voltage를 맞추면 transfer curve 위의 한 점이 일치합니다. 같은 방법으로 threshold voltage를 구해도 그 아래에서는 전류가 달라질 수 있습니다.

예를 들어 drain bias와 온도가 같은 두 NMOS를 비교해 볼까요? 여기서는 정해진 소자 폭에서 전류가 1 µA에 도달할 때의 gate 전압을 threshold voltage라고 하겠습니다. 두 소자 모두 300 mV에서 이 전류가 흐릅니다. 그 아래 구간에서는 전류를 log scale로 그렸을 때 직선이 나온다고 가정합니다. 전류가 열 배 달라질 때 gate 전압이 얼마나 변하는지를 **subthreshold swing** $S$로 나타냅니다. Gate 전압을 source 전압까지 내릴 때도 두 소자의 swing이 각각 75, 100 mV/decade로 일정하다고 합시다.

{% include dtco/diagram.html unit="18" panel="3" %}

전압을 300 mV 내리면 첫 번째 소자의 전류는 만분의 일로, 두 번째는 천분의 일로 줄어듭니다. Off current가 각각 0.1 nA와 1 nA로 달라지죠. 두 번째 소자의 swing은 그대로 두고 leakage를 첫 번째 소자와 같게 맞추려면 이쪽도 만분의 일로 줄어야 하니 기준 전류에 도달하는 전압이 400 mV여야 합니다. **비교 조건 자체가 달라지는 셈입니다.** 이때 on current가 얼마나 바뀔지는 실제 transfer curve를 더 봐야 합니다. Subthreshold 구간의 직선을 strong inversion까지 그대로 연장해 계산할 수는 없습니다. [Chenming Hu의 교재 7장 중 leakage와 scaling을 다룬 부분](https://www.chu.berkeley.edu/wp-content/uploads/2020/01/Chenming-Hu_ch7.pdf)도 참고해 보세요.

이제 15 mW까지 쓸 수 있는 카메라로 돌아갑시다. 데이터가 끊김 없이 들어올 때 B가 동작하던 2.50 GHz를 새 필터의 목표로 정합니다. Transistor나 배선을 바꾸더라도 같은 전력과 면적 한도 안에서 $1/(2.50\,\mathrm{GHz})=400\,\mathrm{ps}$마다 pixel 하나씩 처리를 끝내야 합니다.

## Gate를 키웠더니 다른 신호가 늦어진 이유
{: #unit-19 }

새 필터의 pipeline에서 한 단계만 떼어 봅시다. 한 주기 400 ps 중에서 register와 clock 관련 항, 지금 바꿀 수 없는 회로에 320 ps가 필요합니다. 남은 **80 ps** 안에 두 갈래로 나뉜 회로의 출력이 모두 나와야 합니다. 그런데 한쪽은 100 ps가 걸리고 다른 쪽은 76 ps가 걸립니다.

느린 쪽의 마지막 gate를 drive strength가 두 배인 cell로 바꿨더니 이 경로를 지나는 시간이 70 ps로 줄었습니다. 신호가 두 갈래로 나뉘는 지점에서 도착 시각과 파형이 그대로라면, 손대지 않은 쪽은 원래대로 시간 안에 도착하겠지요. 그러면 양쪽 다 통과입니다.

그런데 다시 계산해 보니 손대지 않은 쪽에서 84 ps나 걸립니다. 두 신호가 동시에 출발하므로 둘 중 더 늦게 도착하는 신호가 전체 시간을 결정합니다. 앞에서 빼 둔 시간을 더하면 $320+\max(70,84)=404$ ps입니다. Gate 하나를 바꿨는데 왜 그 gate를 거치지도 않는 신호가 늦어졌을까요?

### 두 신호가 같은 배선을 지나는 구간부터 살펴보자

두 출력에서 배선을 거슬러 올라가다 보면 한곳에서 만납니다. 여기 연결된 driver는 **두 갈래의 입력을 모두** 충전해야 합니다. 방금 키운 gate의 input capacitance도 포함됩니다. 이 배선의 전압이 늦게 바뀌면 두 신호가 모두 늦어집니다. 반면 gate를 키워서 출력 전류가 커지는 이점은 한쪽만 누립니다.

다른 쪽에 buffer를 넣으면 어떨까요? 큰 load는 buffer가 직접 충전하고, 앞단에서는 그 대신 buffer의 입력만 충전하면 됩니다. 다만 buffer를 놓을 자리도 필요하고 신호가 buffer를 거치는 데 시간도 더 걸립니다. 실제 [gate resizer](https://openroad.readthedocs.io/en/latest/main/openroad/rsz/README.html)에서도 gate를 바꾸거나 buffer를 추가해 timing을 조정할 수 있습니다.

{% include dtco/diagram.html unit="19" %}

두 경로 모두 앞단 driver의 입력이 바뀌는 시점부터 시간을 잽니다. 위쪽 gate의 출력이 바뀔 때까지 걸리는 시간이 $D_1$이고, 아래쪽 gate의 출력이 바뀔 때까지 걸리는 시간이 $D_2$입니다. 그림의 capacitor는 각 gate 입력에 걸리는 부하를 나타냅니다. 회로에 따로 추가한 부품은 아닙니다.

아래쪽 gate는 두 회로에서 같은 소자를 씁니다. 그렇다고 이 gate의 delay까지 같을까요? 입력 전압이 천천히 바뀌면 출력 전압이 바뀌는 데도 더 오래 걸릴 수 있습니다.

위쪽 gate의 크기는 $u=1,2,3,4$ 중에서 고릅니다. 아래쪽에 buffer가 없으면 $b$를 0으로, 있으면 1로 놓습니다. 두 경로의 **입력부터 출력까지 걸리는 시간**을 다음과 같이 가정해 봅시다. 단위는 ps입니다.

$$
\begin{aligned}
D_1 &= 40+60/u,\\
D_2 &= 68+8u-b(7+3u),\\
D &= \max(D_1,D_2).
\end{aligned}
$$

첫째 식은 **위쪽 path 전체**의 delay에 맞춘 근사식입니다. 앞단 driver는 느려지고 위쪽 gate는 빨라지는데, 두 효과를 합치면 얼마나 걸리는지를 나타냅니다. 두 항이 각각 gate 하나의 delay를 뜻하지는 않습니다. 기준 크기에서는 100 ps가 걸리고, 크기를 두 배로 늘리면 크기에 따라 달라지는 항만 절반이 됩니다. 여기서는 아래쪽에 buffer를 넣어도 $D_1$은 그대로라고 가정합니다.

Gate를 한 단계 키울 때마다 $D_2$는 buffer가 없으면 8 ps, 있으면 5 ps 늘어납니다. Buffer를 넣어도 왜 더 오래 걸릴까요? Buffer는 배선이 **두 갈래로 나뉜 다음**에 있습니다. 앞단의 driver가 커진 gate 입력을 충전해야 한다는 점은 달라지지 않습니다.

위쪽 gate의 크기를 한 단계 늘릴 때마다 공통 배선의 전압이 바뀌는 데 5 ps가 더 걸린다고 합시다. (a)에서는 이 전압이 완만하게 바뀌면 아래쪽 gate 자체의 delay도 단계마다 3 ps씩 늘어납니다. (b)에서는 buffer 덕분에 이 gate의 입력 전압이 빠르게 바뀌어 3 ps씩 늘어나던 시간이 사라진다고 봅시다. Buffer 자체의 delay까지 포함해도 크기와 무관한 항에서 7 ps를 더 아낄 수 있다면 둘째 식이 나옵니다. 실제로는 buffer를 넣으면 공통 배선의 load도 달라지므로 두 경로의 delay를 모두 다시 계산해야 합니다.

두 신호가 동시에 출발하고 도착해야 하는 시각도 같으므로 둘 중 늦게 도착하는 쪽을 기준으로 전체 delay를 구했습니다. 도착해야 하는 시각이 서로 다르면 짧은 path에서 오히려 시간이 더 부족할 수 있습니다.

Timing report에서 두 path의 **setup slack**을 비교해 봅시다. 신호가 도착해야 할 시각까지 얼마나 여유가 있을까요? Gate를 키우기 전에는 첫 번째 신호가 20 ps 늦고 두 번째 신호는 4 ps 여유가 있었습니다. 바꾸고 나니 첫 번째 신호는 10 ps 여유가 생겼지만 두 번째 신호가 4 ps 늦습니다. 한쪽에서 30 ps를 줄였는데도 **worst slack**은 16 ps밖에 나아지지 않았습니다. 이제는 두 번째 신호가 도착할 때까지 기다려야 하니까요.

공통 도착 시한이 $T$이면 각 path의 slack은 $T-D_i$이고, 그중 가장 작은 값이 $T-\max_i D_i$입니다. 이 값이 음수이면 그만큼 시간이 더 필요한 거죠.

{% include dtco/diagram.html unit="19" panel="2" %}

크기 4를 선택하면 첫 번째 path는 55 ps로 가장 빠릅니다. 하지만 buffer가 없으면 두 번째 path가 100 ps까지 늘어납니다. Buffer 없이 네 가지 중에서 고른다면 크기 2가 최선입니다. 크기를 2에서 4로 키우면 해당 gate를 지나는 path는 15 ps 빨라지지만 block은 16 ps나 느려집니다. 처음에 가장 느렸던 path만 계속 봤다면 놓치기 쉬운 변화입니다.

### 공정 변수를 1% 바꾸면 delay는 얼마나 달라질까?

공정을 바꿔서 저항을 조금 낮출 수 있다고 합시다. 저항을 낮춰서 아낄 시간은 ps/Ω 단위의 기울기로 계산할 수 있습니다. 그런데 capacitance를 줄이는 방법과 비교하려면 어떻게 해야 할까요? 두 물리량을 같은 비율로 줄였을 때 delay가 각각 몇 퍼센트 달라지는지 비교할 수 있습니다. 양수인 연속 변수 $x$와 양수인 결과값 $y$에 대해, 특정 동작점의 **normalized sensitivity**를 다음과 같이 정의합니다.

$$
S_{yx}=\frac{\partial\ln y}{\partial\ln x}
=\frac{x}{y}\frac{\partial y}{\partial x}.
$$

이 값이 $-0.6$이면 다른 독립변수를 고정하고 $x$를 1% 늘릴 때 $y$는 약 0.6% 줄어듭니다. 실제 공정에서 그만큼 조절할 수 있는지는 별개의 문제입니다. 또 이 값만으로 $x$를 두 배로 늘렸을 때의 결과까지 예측할 수는 없습니다.

왜 자연로그를 쓸까요? 기울기를 ps/Ω으로 적을 때와 ps/kΩ으로 적을 때는 숫자가 달라집니다. 대신 delay가 몇 % 변했는지를 저항이 몇 % 변했는지로 나누면 단위가 사라집니다. 식으로 쓰면 $(\Delta y/y)/(\Delta x/x)=(x/y)(\Delta y/\Delta x)$입니다. 양수인 값이 아주 조금 바뀔 때 상대 변화량은 자연로그의 변화량과 거의 같습니다.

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

### Gate를 먼저 키우면 buffer의 효과도 달라질까?

네 가지 조합을 계산하면 됩니다. Gate 크기를 1로 고정하고 두 번째 갈래에 buffer를 넣기 전후를 비교한 뒤, 크기를 2로 바꿔 똑같이 해 봅시다. Buffer 덕분에 두 번째 신호가 빨라진 시간이 10 ps에서 13 ps로 늘어납니다. 한 변수를 바꾼 효과가 다른 변수의 값에 따라 달라지는 걸 **interaction**이라고 합니다. Delay의 변화량으로 비교하면 차이는 $-3$ ps입니다.

그런데 카메라에서는 두 출력이 모두 필요합니다. 크기가 1일 때는 두 번째 신호를 아무리 앞당겨도 첫 번째 신호가 100 ps 뒤에나 도착합니다. 크기가 2일 때는 buffer를 추가하면 두 번째 신호가 도착하기까지 걸리는 시간이 84 ps에서 71 ps로 줄어듭니다. 첫 번째 신호는 70 ps면 도착하니까 이번에는 **회로 전체가** 13 ps 빨라져서 목표를 만족합니다. 전체 delay로 계산한 interaction은 $-13$ ps입니다. Buffer에서 새로운 물리 현상이 생긴 게 아니라 어느 쪽을 기다려야 하는지가 바뀐 겁니다.

{% include dtco/diagram.html unit="19" panel="3" %}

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

실험 횟수만큼이나 중요한 게 무엇을 바꿀지 정하는 일입니다. 예를 들어 contact resistance를 낮추고 그 값으로 단자 전류를 다시 구했다면 개선 효과가 이미 계산에 들어 있습니다. 여기에 contact를 개선해서 전류가 늘어난 비율을 한 번 더 곱하면 같은 효과를 두 번 반영합니다.

구조를 바꿀 때도 마찬가지입니다. Gate pitch가 달라지면 기존 layout을 그대로 쓸 수 없을 수도 있습니다. 전류가 흐르는 sheet의 폭이나 개수를 바꾸면 전류와 전하량이 함께 달라집니다. Threshold voltage를 맞춰서 비교하려면 어떤 변수를 다시 조절했는지 기록하고, 바뀐 구조에 맞춰 access resistance와 배선의 parasitic도 다시 계산합니다.

일곱 가지 독립변수를 각각 두 수준으로 설정하면 모든 조합을 확인하는 데 $2^7=128$번의 실험이 필요합니다. [Fractional factorial design](https://itl.nist.gov/div898/handbook/pri/section3/pri3345.htm)에서는 일부 효과를 따로 구분하기 어려워지는 대신 실험 횟수를 줄일 수 있습니다. 어떤 interaction은 반드시 구분해야 하는지부터 정해야 합니다.

### 시간은 줄였는데 전력과 면적은 얼마나 더 필요할까?

모든 설계가 동작할 수 있도록 우선 clock frequency를 낮춰 놓고 비교합니다. 이때 block의 전력이 mW 단위로 $P=4+1.5u+2b$이고, 크기와 배치를 바꿀 수 있는 cell들이 차지하는 공간이 $u+b$개의 site라고 합시다. 여기서 구하는 전력은 필터 전체를 목표 주파수로 동작시킬 때의 전력과는 다릅니다.

놓을 자리가 없는 조합은 제외합니다. 목표 시간을 맞추려면 전력이 얼마나 더 필요한지 보려고 느린 조합은 일단 남겨 둡니다. 두 후보를 비교했을 때 한쪽이 전력과 delay 모두에서 불리하지 않고 적어도 한 항목에서 더 낫다면 다른 쪽은 제외해도 됩니다. 이때 더 나은 쪽이 상대를 **dominate**한다고 합니다. 이런 식으로 비교하고 남은 후보들을 그래프에 표시하면 이번 실험의 **Pareto frontier**가 됩니다.

Site를 세 개까지 쓸 수 있다고 합시다. 크기 1에 buffer를 더하면 7.5 mW에 100 ps가 걸립니다. Buffer 없이 크기 2를 쓰면 같은 공간을 쓰고도 7 mW에 84 ps면 됩니다. 앞의 조합은 제외해도 되겠죠. 하지만 buffer 없는 크기 1은 5.5 mW라서 후보에 남습니다. 더 느린 대신 전력을 덜 쓰니까요.

Site를 세 개로 고정하고 전력 한도를 8.5에서 9 mW로 올려 보세요. 빨간 점이 갑자기 옮겨 가는 건 gate가 빨라져서가 아니라 다른 조합을 고를 수 있게 됐기 때문입니다. 전력은 그대로 두고 site를 두 개로 줄이면 그 조합을 다시 쓸 수 없게 됩니다.

{% include dtco/experiment.html lab="19" %}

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

크기가 2인 gate에 buffer를 추가하면 목표 시간까지 9 ps의 여유가 생깁니다. 이제 이 조합을 카메라의 목표 주파수에서 시험해 볼 만합니다. 낮은 주파수에서 구한 전력만으로는 필터 전체가 15 mW 안에서 2.50 GHz로 동작할지 알 수 없으니까요.

공정을 바꾸면 이 조합이 여전히 유리할까요? 앞에서 쓴 delay 식에는 배선 저항이 따로 나오지 않습니다. 저항의 영향까지 계수에 포함했기 때문입니다. 배선 저항을 낮출 수 있다면 gate를 더 키워도 될지 알아보려면 저항과 capacitance를 따로 계산해야 합니다.

## 배선 저항이 낮아지면 gate를 키워도 될까?
{: #unit-20 }

같은 영상 필터의 다른 단계에서 마지막 inverter 두 개가 제어 신호를 전달합니다. 한 주기 400 ps 중 나머지 회로에 356 ps가 걸리니 두 inverter에 남은 시간은 **44 ps**입니다. 공정 개발팀에서는 두 inverter를 잇는 배선의 저항을 40% 낮출 수 있다고 합니다. 두 번째 inverter를 키울 공간도 있습니다. 두 가지를 다 바꿔야 할까요?

두 번째 inverter를 키우면 마지막 load를 더 빨리 방전할 수 있습니다. 대신 앞단에서 보면 이 inverter의 **입력**이 더 큰 load가 됩니다. 배선 저항을 낮추면 그 입력을 충전하는 데 추가로 걸리는 시간을 줄일 수 있습니다. 이번에는 두 효과를 회로에서 직접 계산해 봅시다.

### 어느 capacitor를 충전할 때 배선에 전류가 흐를까?

첫 번째 inverter는 단위 크기로 고정합니다. 두 번째 inverter의 크기는 $s=1,2,3,4$ 중에서 고릅니다. 이 예제에서 저항은 $R/s$, 자체 output capacitance는 $sC_p$, input capacitance는 $2s$ fF입니다. 배선의 capacitance는 저항 $R_w$ 양쪽에 절반씩 나눠 놓습니다. 회로 모양이 그리스 문자 π와 비슷해서 **π model**이라고 부릅니다. 마지막 출력에는 별도의 load인 $C_L$을 연결합니다.

{% include dtco/diagram.html unit="20" %}

저항은 kΩ, capacitance는 fF, 시간은 ps 단위로 계산합니다. 기준 크기 driver의 effective resistance $R$은 channel resistance 3 kΩ과 channel 밖의 직렬 저항 1 kΩ을 합한 값입니다. $C_p=1$, $R_w=1$이고 배선 전체의 capacitance는 2로 둡니다. 직렬 저항이 channel 밖에 있더라도 **cell 모델에는 이미 포함돼 있습니다**. 배선 모델은 cell의 pin부터 시작합니다. 실제로 [parasitic을 추출할 때](https://openroad.readthedocs.io/en/latest/main/openroad/rcx/README.html)도 같은 부분을 두 번 계산하지 않으려면 경계를 이렇게 정해 두어야 합니다.

첫 번째 inverter의 입력 전압을 낮춰 봅시다. PMOS가 켜지면서 배선의 가까운 쪽 전압이 올라갑니다. 배선을 따라 전류가 흐르면 반대쪽 끝, 즉 두 번째 inverter의 **입력** 전압도 올라갑니다. 그러면 두 번째 inverter의 NMOS를 통해 마지막 load가 방전됩니다. 처음 입력과 마찬가지로 마지막 출력 전압도 내려가죠. 두 전압이 각각 공급 전압의 절반을 지나는 시각의 차이가 우리가 구하려는 delay입니다.

첫 번째 PMOS에서 나온 전류가 두 번째 gate oxide를 통과해 마지막 load로 가는 건 아닙니다. Gate 전압이 **별도의 전류 경로**를 제어합니다. 그래서 첫 단계에서는 두 번째 inverter의 입력까지만 capacitance를 더하고 출력에서는 새로 계산합니다. 여기서는 pull-up과 pull-down의 유효 저항이 같다고 가정해 두 경우에 같은 표를 씁니다.

### Cell의 delay 표로 path delay 구하기

우선 transistor의 switching을 저항에 step 전압을 가하는 상황으로 단순화합니다. Ground와 공급 전압 사이에서 capacitor를 충전하거나 방전하면 어느 방향이든 공급 전압의 절반에 도달하는 데 $\ln(2)RC$가 걸립니다. 따라서 **cell 밖에 있는** load $c$를 바꿔 가며 다음 식으로 delay를 구해 표에 넣습니다.

$$
t_s(c)=\ln(2)\frac{R}{s}(sC_p+c).
$$

Cell 자체의 output parasitic은 식에 이미 들어 있으니 $c$에 다시 더하지 않습니다. 첫 driver의 load는 배선 전체의 capacitance와 다음 gate의 input capacitance를 더한 $2+2s$입니다. 이 중 배선 저항을 거쳐 충전되는 건 배선의 먼 쪽 절반과 다음 gate의 입력뿐입니다. 따라서 path delay는 다음과 같이 근사할 수 있습니다.

$$
\begin{aligned}
D_s\approx{}&t_1(2+2s)\\
&+\ln(2)R_w(1+2s)\\
&+t_s(C_L).
\end{aligned}
$$

왜 첫째 항과 둘째 항에 모두 다음 gate의 input capacitance가 들어갈까요? 이 입력을 충전하는 전류는 $R$과 $R_w$를 모두 거칩니다. 반면 가까운 쪽 capacitor를 충전하는 전류는 $R$만 거칩니다. 같은 입력을 두 번 충전하는 게 아니라, 두 저항이 충전에 걸리는 시간에 각각 얼마나 영향을 주는지 계산한 겁니다.

앞의 두 항은 [Elmore first moment](https://www.eecis.udel.edu/~vsaxena/courses/ece445/Handouts/Elmore%20Delay.pdf)를 time constant로 삼아 배선 끝의 전압을 지수함수 하나로 근사한 결과입니다. 사실 배선 양쪽 끝의 전압은 따로 계산해야 합니다. 또 두 번째 inverter는 입력이 공급 전압의 절반에 도달하는 순간부터 일정한 저항으로 load를 **방전하기 시작한다**고 가정했습니다. 그때부터 출력 전압이 절반으로 떨어질 때까지 걸리는 시간이 셋째 항입니다. 이렇게 계산하면 입력 slew의 영향이 빠집니다. 두 설계의 delay 차이가 아주 작다면 이 가정에 따라 순위가 달라지는지도 확인해야 합니다.

우선 작은 load를 연결해서 계산이 맞는지 확인해 봅시다. $s=2$, $C_L=8$일 때 $\ln(2)$를 곱하기 전 세 항은 각각 28, 5, 20 ps입니다. 최종 delay는 36.74 ps입니다. 이 중 배선 저항에 직접 비례하는 항의 비중은 $5/53$에 불과합니다. 배선 저항을 40% 낮춰도 path 전체의 delay는 약 3.77%만 줄어듭니다.

그림에서 왼쪽부터 직접 더해 볼까요? 배선 저항 앞에는 $1+1=2$ fF가, 뒤에는 $1+4=5$ fF가 있습니다. 첫 driver는 둘 다 충전하므로 $4(2+5)=28$ ps입니다. 배선 저항에는 뒤쪽으로 가는 전류만 흐르므로 $1\times 5=5$ ps를 더합니다. 두 번째 driver에는 자체 2 fF와 마지막 load 8 fF가 연결돼 있고 저항은 절반이니 $2(2+8)=20$ ps가 됩니다. 단위도 $\mathrm{k\Omega}\cdot\mathrm{fF}=\mathrm{ps}$로 바로 맞아떨어집니다.

### 소자 특성이 달라지면 delay 표는 어떻게 바뀔까?
{: id="공정의-어느-부분을-바꾸면-cell의-delay-표를-다시-만들어야-할까" }

배선 대신 channel 밖의 직렬 저항을 20% 낮추거나, output parasitic capacitance를 10% 줄이거나, mobility를 10% 높일 수 있다고 합시다. Mobility를 바꾸는 실험에서만 channel resistance가 mobility에 반비례한다고 가정합니다. 전기장이 강할 때는 전류가 이렇게 단순하게 달라지지 않습니다. 네 번째로는 driver 저항이 낮아지는 대신 output capacitance가 커지는 경우를, 다섯 번째로는 배선 저항만 바꾸는 경우를 계산합니다.

코드에서 contact 변경안을 먼저 볼까요? Channel 밖이지만 cell 안에 있는 저항 1 kΩ만 오분의 일 줄이므로 **전체 저항**은 $3+0.8=3.8$ kΩ이 됩니다. Driver 전체의 저항이 오분의 일 줄어드는 게 아닙니다. 모든 크기의 cell에 대해 delay를 다시 구해야 하지만 배선 저항 항은 그대로입니다. 반대로 배선만 바꾸는 경우에는 cell의 표를 통째로 재사용할 수 있습니다. 두 실험에서 바꾼 저항이 parasitic을 추출할 때 정해 둔 경계의 서로 다른 쪽에 있기 때문입니다.

```python
import numpy as np
from math import log

# unit resistance (kΩ), unit output parasitic (fF), wire resistance (kΩ)
options = dict(base=(4, 1, 1), contact=(3.8, 1, 1), cap=(4, .9, 1),
               mobility=(3/1.1 + 1, 1, 1), coupled=(3.6, 1.3, 1),
               wire=(4, 1, .6))
loads = np.arange(0, 21, 5)
sizes = range(1, 5)

def characterize(R, Cp):
    return {s: log(2)*R/s*(s*Cp + loads) for s in sizes}

def evaluate(option, CL):
    R, Cp, Rw = options[option]
    table = characterize(R, Cp)
    def delay(s, c):
        assert loads[0] <= c <= loads[-1]
        return np.interp(c, loads, table[s])
    return [delay(1, 2+2*s) + log(2)*Rw*(1+2*s) + delay(s, CL)
            for s in sizes]

for name in options:
    print(name, np.round(evaluate(name, 8), 2))
assert np.isclose(evaluate("base", 8)[1], 53*log(2))
for name in ("base", "wire"):
    print(name, np.round(evaluate(name, 14), 3))
```

크기를 2, load를 8 fF로 고정하면 앞의 세 가지 변경안에서 delay는 차례로 35.07, 36.18, 34.47 ps입니다. 저항과 capacitance가 함께 바뀌면 34.91 ps, 배선만 바뀌면 35.35 ps입니다. 표에 8 fF 값이 없어서 코드에서는 5 fF일 때의 값에 10 fF까지 증가한 양의 오분의 삼을 더합니다. 여기서는 delay가 load에 따라 일정한 기울기로 늘어나므로 보간해도 오차가 없습니다. Transistor simulation으로 만든 표라면 중간값에서도 따로 계산해 봐야 합니다.

<details markdown="1">
<summary>계산 결과가 39.51 ps라면 무엇을 두 번 더했을까요?</summary>

기준 공정에서 크기 2에 외부 load 8 fF를 연결했습니다. 그림의 마지막 node를 보고 표에서 $c=8+2=10$ fF에 해당하는 값을 읽었다고 합시다. 그 node에 연결된 capacitance의 합은 맞습니다. 그런데 표를 만들 때는 **외부** load를 입력받아 내부의 2 fF를 이미 더했죠. 이렇게 두 번 더해서 늘어난 delay가 $\ln(2)\times2\times2=2.77$ ps입니다. 이만큼 빼면 처음 구한 값으로 돌아옵니다.

모델의 복잡한 부분을 다시 검토하기 전에 외부 load가 없는 경우부터 표에서 확인해 보세요. 이때도 cell 자체의 출력을 전환하는 데 $\ln(2)RC_p$만큼 시간이 걸립니다.

</details>

### 기존 timing table을 그대로 쓸 수 있는 조건은?

공정팀에서 저항을 낮췄다고 하면 먼저 **어디의 저항이 달라졌는지** 물어봐야 합니다. 같은 기능을 하는 회로에 같은 입력 파형과 외부 load를 적용합니다. 전원 전압, 온도, workload도 같게 두고 공정별로 서로 대응하는 process corner를 고릅니다.

| 달라진 부분 | 그대로 쓸 수 있는 것 | 다시 확인할 것 |
| --- | --- | --- |
| Cell 내부 contact | 호환된다면 기존 footprint와 외부 배선 | 저항이 card와 내부 RC 중 어디에 들어 있는지 찾아 한 번만 반영합니다. 해당 arc에서 양쪽 edge의 delay, 출력 slew, 에너지를 다시 구합니다. |
| Pin 바깥 배선 | 특성이 그대로인 cell의 library | 배선의 parasitic을 다시 추출합니다. 새로 구한 slew로 다음 arc의 표를 조회하고 도착 시각과 전력을 다시 계산합니다. |
| Pin 위치나 footprint | 논리 기능 | Site, 전원 rail, pin 접근 경로를 확인합니다. 필요하면 library와 배선도 바꿉니다. 면적과 혼잡도를 확인하고 같은 처리량에서 전력을 비교합니다. |

**같은 표를 써도 예전에 읽은 값이 맞는지는 다시 확인해야 합니다.** 예를 들어 출력 load는 여전히 5 fF인데 입력 slew가 달라졌다면, 바뀐 조건이 표의 범위 안에 있는지부터 확인합니다. Contact 변경으로 단자 전하까지 달라졌다면 예전 전류 데이터만으로 파형의 변화를 예측하기도 어렵습니다.

<details markdown="1">
<summary>새 배선과 X2를 쓸 때 어느 저항을 1% 줄이는 게 가장 유리할까?</summary>

검산할 때는 8 fF를 썼지만 카메라의 load는 14 fF입니다. 배선도 새것으로 바꿔 $R_w=0.6$으로 둡니다. 첫 driver가 충전하는 capacitance는 7 fF입니다. 두 번째 driver는 구동 능력이 두 배이므로 단위 저항을 기준으로 계산할 때는 $(2+14)/2=8$ fF로 환산합니다. 배선 저항을 통해 충전하는 건 5 fF뿐입니다. 두 driver 모두 단위 크기에서 channel 저항은 3 kΩ, cell 안에 직렬로 더해지는 저항은 1 kΩ입니다. 시간을 ps로 나타내면 다음과 같습니다.

$$
\begin{aligned}
D_2/\ln(2)&=(3+1)(7+8)+0.6(5)\\
&=45+15+3=63.
\end{aligned}
$$

나머지는 그대로 두고 각 저항만 바꿔 보면 channel, 직렬 저항, 배선 저항에 대한 normalized sensitivity는 차례로 $45/63$, $15/63$, $3/63$입니다. 직렬 저항을 1% 줄이면 $\ln(2)\times0.15\approx0.104$ ps를 아낍니다. 두 inverter를 지나는 시간의 약 0.24%인데, 나머지 356 ps까지 포함한 전체 시간과 비교하면 0.026%에 불과합니다.

한 공정 변수 $x$가 저항과 capacitance를 모두 바꾼다면 두 효과를 함께 계산해야 합니다. 다른 변화가 없다면 chain rule을 적용해 다음과 같이 쓸 수 있습니다.

$$
\frac{dD}{dx}=
\frac{\partial D}{\partial R}\frac{dR}{dx}
+\frac{\partial D}{\partial C}\frac{dC}{dx}.
$$

외부 배선까지 달라졌다면 그에 해당하는 항을 더합니다. 단, contact 저항을 이미 반영해 구동 전류를 구했다면 같은 저항의 효과를 또 더하면 안 됩니다. Effective current가 몇 % 늘었는지 알아도 저항이 그만큼 줄었다고 볼 수는 없습니다. 파형이나 충전해야 할 전하량까지 바뀔 수 있기 때문입니다. Layout이 달라지거나 다른 path가 가장 느려졌다면 각 설계에서 다시 계산해 비교해야 합니다.

</details>

### 배선을 바꾸면 X2와 X3의 순위가 바뀌는 이유

{% include dtco/diagram.html unit="20" panel="2" %}

제어 신호가 구동할 load를 14 fF로 둡니다. X2와 X3는 각각 기준 크기의 두 배와 세 배인 inverter입니다. 세로축은 X3의 delay에서 X2의 delay를 뺀 값입니다. 음수이면 큰 쪽이 더 빠릅니다. 기존 배선에서는 각각 45.055, 45.517 ps가 걸립니다. 둘 다 목표인 44 ps를 넘깁니다. 배선을 바꾸면 43.668, 43.576 ps로 둘 다 통과하고 순위까지 바뀝니다. 그래도 차이는 피코초의 십분의 일도 안 됩니다.

{% include dtco/diagram.html unit="20" panel="3" %}

X2를 X3로 바꾸면 배선 끝에 2 fF가 더 붙습니다. 따라서 첫 단계에서 $\ln(2)\,2(R+R_w)$만큼 시간이 더 걸립니다. 반대로 마지막 load를 방전하는 데 걸리는 시간은 $\ln(2)\,R C_L/6$만큼 줄어듭니다. $1/2-1/3=1/6$이기 때문입니다. Gate 크기에 비례해 자체 capacitance가 커지지만 저항은 크기에 반비례합니다. 둘의 곱은 일정하므로 gate 자체의 parasitic 때문에 생기는 delay는 그대로입니다.

14 fF라면 어느 배선을 쓰든 gate를 키우면 출력 쪽에서 6.47 ps를 줄입니다. 반면 입력 쪽에서 추가로 걸리는 시간은 배선 저항을 낮추면서 6.93에서 6.38 ps로 줄어듭니다. 양쪽에서 각각 몇 ps씩 차이가 나지만 서로 거의 상쇄되기 때문에 이 정도 변화로도 순위가 뒤집힙니다.

### 둘 중 더 빠르면 44 ps 안에 들어올까?

두 후보의 delay는 차이가 작고 둘 다 마감 시각에 가깝습니다. 근사식으로 구한 두 값이 실제보다 똑같은 양만큼 작다면 순위는 그대로여도 통과 여부는 달라질 수 있습니다. 한쪽의 오차가 더 크다면 순위까지 달라질 수 있겠지요.

지금까지는 배선 양 끝의 전압을 따로 구하지 않고 수신단 파형을 지수함수 하나로 근사했습니다(One pole). 이번에는 두 전압을 모두 구해서 수신단 전압이 전원 전압의 절반에 도달하는 시간을 계산합니다(Two nodes). 두 번째 inverter의 계산법은 그대로 둡니다. 첫 그래프에서 같은 크기의 빈 점과 채운 점을 비교해 보세요. 0보다 오른쪽에 있어야 시간 여유가 있습니다.

배선 저항은 0.6 kΩ으로 고정합니다. **마지막 출력**의 load를 14.0 fF에서 0.1 fF만큼 늘리면 어느 쪽에서 두 점이 0을 사이에 두고 갈리나요? 여기서 0.1 fF를 더 늘리면 두 gate의 순위도 바뀌나요?

{% include dtco/experiment.html lab="20" %}

14.1 fF에서 지수함수 하나로 근사한 X2와 X3의 delay는 각각 43.807 ps와 43.668 ps입니다. 배선 양 끝의 전압을 따로 구하면 **44.061 ps와 43.940 ps**입니다. 이번에는 X3만 통과합니다. 14.2 fF에서는 둘 다 늦습니다. 줄곧 X3가 더 빠른데도 말이죠. 두 모델 모두 한 단계마다 $\ln(2)\,(4/s)\,0.1$ ps씩 늘어나지만, 처음부터 남아 있던 시간이 다릅니다.

다시 14 fF로 돌아가서 X3와 X2의 delay 차이를 그린 그래프를 보세요. 배선 저항을 한 단계씩 바꿀 때 어느 두 눈금 사이에서 부호가 바뀌나요? 이 그래프는 지수함수 하나로 근사한 결과입니다.

<details markdown="1">
<summary>두 gate의 delay가 같아지는 load를 근사식에서 바로 구하기</summary>

상수항을 모으면 크기에 따라 변하는 항은 둘뿐입니다.

$$
\begin{aligned}
\frac{D_s}{\ln(2)}&=\text{constant}\\
&\quad+2(R+R_w)s\\
&\quad+\frac{RC_L}{s}.
\end{aligned}
$$

크기를 연속적으로 바꿀 수 있다면 $s=\sqrt{RC_L/[2(R+R_w)]}$에서 delay가 가장 짧습니다. 실제 선택 가능한 크기 2와 크기 3의 차이는 두 식을 직접 빼서 구합니다. 큰 gate가 더 빠른 조건은 $2(R+R_w)-RC_L/6<0$입니다. 두 delay가 같아지는 load는 15 fF에서 13.8 fF로 바뀝니다. 배선 저항을 낮추면 input capacitance가 커질 때 늘어나는 delay도 달라집니다. 반면 이 모델에서 $C_p$만 줄이면 두 delay가 같은 양만큼 줄어듭니다.

</details>

<details markdown="1">
<summary>두 node의 전압을 따로 계산해도 큰 gate가 더 빠를까요?</summary>

가까운 쪽과 먼 쪽의 전압을 $v_n,v_f$라 하고 처음에는 둘 다 영으로 둡니다. Capacitance를 fF 단위로 쓰면 각각 $C_n=C_p+1$, $C_f=1+2s$입니다. 여기서 $v_{\rm in}$은 첫 inverter에 들어오는 하강 신호가 아니라 driver 저항의 전원 쪽에 가하는 상승 step 전압입니다. 저항을 거친 전류는 가까운 쪽 capacitor와 배선으로 나뉩니다. 배선을 지난 전류는 전부 먼 쪽 capacitor로 갑니다.

$$
\begin{aligned}
C_n\dot v_n&=\frac{v_{\rm in}-v_n}{R}-\frac{v_n-v_f}{R_w},\\
C_f\dot v_f&=\frac{v_n-v_f}{R_w}.
\end{aligned}
$$

구하려는 값은 배선 끝의 전압이 최종값의 절반에 도달하는 시각입니다. Laplace transform을 쓰면 두 미분방정식을 연립해 풀 때 미분 대신 곱셈만 하면 됩니다. 전압 $v$를 변환한 결과를 $V$라고 쓰겠습니다. 두 capacitor의 초기 전압이 영이므로 시간 미분은 $z$를 곱하는 것으로 바뀝니다. 둘째 식을 정리하면 가까운 쪽 전압을 구할 수 있고, 두 식을 더하면 배선 전류가 소거됩니다.

$$
\begin{aligned}
V_n&=(1+zR_wC_f)V_f,\\
V_{\rm in}&=(1+zRC_n)V_n+zRC_fV_f.
\end{aligned}
$$

첫째 식을 둘째 식에 대입하면 transfer function $V_f/V_{\rm in}$은 $1/(1+az+bz^2)$가 됩니다. 여기서 $a=R(C_n+C_f)+R_wC_f$, $b=RR_wC_nC_f$입니다. 앞에서 지수함수 하나로 근사할 때는 $a$만 썼습니다. $b$까지 포함하면 time constant가 두 개 나옵니다. 분모를 $(1+h z)(1+l z)$로 인수분해하면 $h+l=a$, $hl=b$입니다. 아래 코드에서는 둘 중 긴 쪽을 $h$로 뒀습니다.

크기가 1인 step 전압을 가하면 $V_{\rm in}=1/z$입니다. 다시 시간에 관한 식으로 바꾸면 배선 끝의 전압이 최종값에 도달하려면 얼마나 더 올라야 하는지 알 수 있습니다.

$$
1-v_f(t)=\frac{h e^{-t/h}-l e^{-t/l}}{h-l}.
$$

이 차이는 1에서 0으로 줄어듭니다. 시간 구간의 중간에서 차이가 아직 절반보다 크다면 뒷부분만 다시 살펴보면 됩니다. 절반 이하라면 앞부분을 살펴봅니다. 코드의 반복문은 이렇게 구간을 반씩 나눠 전압이 절반에 이르는 시각을 찾습니다. 여기까지 바꾼 건 첫 driver와 배선의 계산법뿐입니다. 두 번째 inverter의 delay는 앞에서처럼 $t_s(C_L)$를 더합니다.

```python
from math import exp, log, sqrt

def two_pole(s, Rw, CL):
    cn, cf = 2, 1+2*s
    a, b = 4*(cn+cf) + Rw*cf, 4*Rw*cn*cf
    h = (a + sqrt(a*a-4*b))/2
    l = b/h
    lo, hi = 0, 10*h
    for _ in range(60):
        t = (lo+hi)/2
        if (h*exp(-t/h)-l*exp(-t/l))/(h-l) > .5:
            lo = t
        else:
            hi = t
    return (lo+hi)/2 + log(2)*4*(1+CL/s)

for CL, count in [(14, 2), (14.1, 1), (14.2, 0)]:
    one = [log(2)*(4*(3+2*s) + .6*(1+2*s) + 4*(1+CL/s)) for s in [2, 3]]
    two = [two_pole(s, .6, CL) for s in [2, 3]]
    print(CL, [round(d, 3) for d in one + two])
    assert one[1] < one[0] <= 44 and two[1] < two[0]
    assert sum(d <= 44 for d in two) == count
```

14 fF에서는 여전히 X3가 더 빠르지만 그 차이는 0.1 ps도 안 됩니다. 이번에 확인한 건 배선을 근사하는 방법에 따라 순위와 통과 여부가 달라지는지입니다. 입력 slew, transistor의 비선형성, 이웃 배선과의 coupling은 아직 반영하지 않았습니다.

</details>

<details markdown="1">
<summary>연습: 0.8 V에서 더 빠른 gate를 선택하면 에너지와 면적은 얼마나 더 필요할까요?</summary>

크기 3을 선택하면 두 번째 gate의 입력에 2 fF, 출력에 1 fF가 추가됩니다. 각 node의 전압이 양쪽 전원 전압 사이를 한 번씩 왕복하면 전원에서 추가로 공급하는 에너지는 $3\,\mathrm{fF}\,(0.8\,\mathrm V)^2=1.92$ fJ입니다. 크기에 비례해 cell 폭이 늘어난다면 단위 폭만큼의 공간도 더 필요합니다. 크기 2로 이미 timing을 만족한다면 delay만 보고 큰 gate를 골랐다가 전력과 면적을 모두 낭비할 수 있습니다.

</details>

### Sheet가 네 장일 때도 같은 공정 변경이 유리할까?

X2와 14 fF의 load를 그대로 두고 지수함수 하나로 근사해 봅시다. Gate stack을 바꿨더니 같은 전압에서 channel conductance가 5% 커지고 입력을 충전하는 데 필요한 전하량도 10% 늘었다고 합시다. 두 번째 inverter는 출력을 더 빨리 방전할 수 있지만 첫 번째 inverter가 공급해야 할 전하량도 늘었습니다. 어느 쪽 영향이 더 클까요?

{% include dtco/diagram.html unit="20" panel="4" %}

Sheet가 세 장일 때는 새 card를 쓰면 0.250 ps가 줄지만 네 장일 때는 오히려 **0.171 ps가 더 걸립니다.** 이 예에서는 sheet가 늘면 gate 면적도 커집니다. 그만큼 입력에 더 많은 전하를 공급해야 하는데, 전체 저항에서 channel이 차지하는 비중은 오히려 작아집니다. 5%와 10% 중 어느 한쪽만 봐서는 어느 공정이 더 나은지 알 수 없습니다.

<details markdown="1">
<summary>일곱 가지 값이 달라지는데, 네 가지만 골라도 되는 이유</summary>

여러 조건이 함께 바뀔 때 각각의 효과를 구별할 수 있도록 실험 조건을 정하는 일을 **design of experiments**(DOE)라고 합니다. 아래 표에서 한 행에 하나씩 고르면 16가지 조합이 나옵니다. 수치는 모두 가정한 값입니다. 특히 conductance와 전하량이 얼마나 달라지는지는 산화막 두께로 계산한 게 아니라 각 card에 주어진 값입니다.

| 선택할 조건 | 이 조건에 따라 달라지는 값 |
| --- | --- |
| CPP 48 또는 46 nm | 32 nm를 빼면 contact 폭은 16 또는 14 nm입니다. 단위 크기의 직렬 저항은 16을 이 폭의 nm 단위 값으로 나눈 값으로 둡니다. 저항 단위는 kΩ입니다. |
| Metal pitch 24 또는 22 nm | 6 track 중 간격과 여유 공간에 96 nm를 쓰고 나머지를 반으로 나누면 sheet 폭은 24 또는 18 nm입니다. 배선 길이와 두께를 고정하고 저항은 pitch에 반비례한다고 가정합니다. 배선 capacitance는 2 fF로 둡니다. |
| Sheet 3장 또는 4장 | 길이를 nm로 나타내고 기준 둘레 174 nm에 대한 비율 $g=2N(w+5)/174$를 구합니다. Channel conductance와 input capacitance에 각각 $g$를 곱합니다. |
| Card 0 또는 1 | Equivalent oxide thickness(EOT)는 1 또는 0.9 nm이고 threshold voltage의 크기는 0.30 또는 0.28 V입니다. 앞에서 가정한 conductance와 전하량 변화가 두 card의 차이입니다. |

CPP에 따라 contact 저항을 바꿔 놓고 이 저항을 한 번 더 바꾸면 두 효과를 구분하기 어렵습니다. Contact 자체를 비교하려면 형상을 고정한 채 비저항을 바꿔야 합니다. 두 card의 결과만으로 EOT만 바꿨을 때의 효과를 알 수 없는 것도 같은 이유입니다.

출력의 parasitic은 고정합니다. 비교할 값은 delay(ps), 0.8 V에서 두 출력 node를 한 번씩 충전하고 방전할 때 전원이 공급하는 에너지(fJ), 4개 column을 차지하는 cell의 면적(nm²)입니다. 고정된 capacitance는 $1+2+2+14=19$ fF이고 여기에 X2의 input capacitance를 더합니다. 이 에너지에는 leakage와 cell 내부의 switching이 빠져 있습니다. 면적도 배선을 마친 block 전체가 아니라 cell 하나의 면적입니다.

```python
from itertools import product
from math import log

# CPP, metal pitch (nm), sheet count, stack ID. 0 and 1 are paired cards.
def screen(cpp, pitch, n, card):
    w = 24 if pitch == 24 else 18
    if cpp == 46 and w == 24:
        return "pin blocked"  # assumed layout check
    if (cpp, pitch, n, card) == (46, 22, 4, 1):
        return "missing Q"    # repeat this run
    eot, vt, drive, charge = [(1, .30, 1, 1), (.9, .28, 1.05, 1.10)][card]
    g = 2*n*(w+5)/174
    r_ext = 16/(cpp-32)
    r = 3/(g*drive) + r_ext
    rw, cin = .6*24/pitch, 4*g*charge
    delay = log(2)*(r*(3+cin+8) + rw*(1+cin))
    if delay > 44:
        return "late"
    return delay, (19+cin)*.8**2, 4*cpp*6*pitch

def dominates(x, y):
    return x != y and all(a <= b for a, b in zip(x, y))

runs = {}
for key in product([48, 46], [24, 22], [3, 4], [0, 1]):
    result = screen(*key)
    print(key, result)
    if not isinstance(result, str):
        runs[key] = result
front = [k for k, y in runs.items()
         if not any(dominates(x, y) for x in runs.values())]
assert len(runs) == 6 and len(front) == 4
print("Front:", front)
```

가정한 layout 조건 때문에 네 가지는 배선할 수 없습니다. 한 가지는 전하량 계산 결과가 빠졌고, 다섯 가지는 timing을 만족하지 못했습니다. 나머지 여섯 가지 중 네 가지가 frontier에 남습니다. 예를 들어 CPP가 48 nm, metal pitch가 24 nm이고 sheet가 네 장일 때는 card 1을 쓰면 card 0에 비해 면적은 그대로인데 시간도 더 걸리고 에너지도 더 듭니다. 차이가 작다면 설계를 확정하기 전에 실제 파형으로 다시 확인해야 합니다. 전하량을 구하지 못한 경우도 성능이 나쁜 게 아니라 계산을 다시 해야 하는 경우입니다.

</details>

### 카메라에는 어느 쪽을 쓸까?

처음 쓴 card와 14 fF 조건으로 돌아갑시다. X2를 그대로 두고 배선만 바꿔도 45.055 ps에서 43.668 ps로 줄어듭니다. 이 상태에서 X3로 바꿔 더 줄일 수 있는 시간은 0.092 ps뿐입니다. 배선 양 끝의 전압을 따로 계산하면 각각 43.923, 43.847 ps가 나옵니다. 순위는 그대로지만 계산 방법을 바꿨을 때 달라지는 시간이 **두 크기 사이의 차이보다 큽니다**.

나머지 회로에 필요한 356 ps를 다시 더해 봅시다. 배선 양 끝의 전압을 따로 구한 결과를 쓰면 X2를 선택했을 때 이 단계에서 399.923 ps가 걸립니다. 여유가 0.077 ps밖에 없습니다. 그런데 다른 단계에서 이미 400 ps가 걸린다면 이쪽을 더 빠르게 만들어도 clock frequency를 높일 수는 없습니다. 이 단계에서만 여유가 조금 더 생깁니다. 그렇다면 앞에서 다섯 단짜리 ring oscillator로 계산한 주파수 개선율 $8.7\%$를 여기에 적용해도 될까요? Ring의 주기는 신호가 한 바퀴 돌아 반전되고 다시 한 바퀴 돌아 원래 값으로 돌아오는 데 걸리는 시간입니다. 카메라의 다른 단계가 여전히 400 ps를 쓴다면 카메라는 2.50 GHz보다 빨라질 수 없습니다.

**설계 문제.** 별도로 전력을 계산한 결과, 새 배선에 X2를 연결하면 필터 전체가 2.50 GHz에서 14.99 mW를 쓴다고 합시다. 제어 신호는 네 주기마다 low에서 high로 올라갔다가 다시 low로 돌아옵니다. 이런 회로 열 곳에서 모두 X3로 바꾸면 어떨까요? 배치할 공간은 충분하고, 0.8 V에서 늘어난 capacitance만큼만 에너지가 더 든다고 합시다.

<details markdown="1">
<summary>한 번 충전할 때 더 드는 에너지로 전체 소비 전력 구하기</summary>

한 곳에서 입력과 출력을 합쳐 3 fF가 늘어납니다. 신호가 한 번 왕복할 때마다 전원에서 1.92 fJ를 더 공급합니다. 두 번의 전환 중 전원에서 충전하는 건 한 번입니다.

$$
\begin{aligned}
\Delta P_{\text{one}}&=1.92\,\mathrm{fJ}\times\frac{2.50\,\mathrm{GHz}}{4}\\
&=1.20\,\mu\mathrm W.
\end{aligned}
$$

열 곳에서 12 µW가 더 필요합니다. 원래 여유는 10 µW뿐이었으니 합계가 15.002 mW가 돼서 한도를 넘깁니다. 이 계산대로라면 최대 여덟 곳만 바꿀 수 있습니다. 그중에서도 시간이 빠듯한 곳부터 바꾸는 편이 낫습니다. 한도와의 차이가 이렇게 작다면 cell 내부에서 쓰는 전력과 leakage까지 포함해 필터 전체의 전력을 다시 재야 합니다.

</details>

14.1 fF에서 배선 양 끝의 전압을 따로 계산한 결과를 보면 그 위치에서는 X3를 검토할 이유가 있습니다. 그렇다고 열 곳을 모두 바꿀 이유는 없습니다. Load가 바뀌었다면 기준 전력도 다시 확인해야 합니다.

14 fF라면 새 배선에 X2를 연결한 설계부터 검증해 봅시다. 실제 입력 slew와 load에서 두 cell의 특성을 구하고, 각각의 배선에서 parasitic을 추출해 [전체 netlist의 static timing](https://github.com/The-OpenROAD-Project/OpenSTA/blob/master/doc/Examples.md)을 다시 확인합니다. 같은 영상을 처리할 때 필터 전체가 쓰는 전력도 비교합니다. 그래도 X2가 timing을 만족한다면 나머지 회로에 전력과 공간을 더 쓸 수 있습니다.

그런데 대표적인 공정 조건에서 아무리 정밀하게 계산하더라도 아직 답할 수 없는 질문이 하나 있습니다. 설계할 때부터 시간 여유가 이렇게 적다면 실제로 만들어 낸 칩 중 몇 개나 제시간에 동작할까요?
