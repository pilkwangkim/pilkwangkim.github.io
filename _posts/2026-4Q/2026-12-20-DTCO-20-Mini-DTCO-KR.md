---
title: "DTCO 20 · 배선 저항을 낮추면 최적의 gate 크기도 달라질까?"
description: "배선 저항을 낮추자 더 큰 gate가 유리해졌습니다. 배선을 바꿔 줄인 시간과 gate를 키워 추가로 줄인 시간은 각각 얼마일까요?"
date: 2026-12-20 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, physical-design, gate-sizing, ppa]
topic: dtco
math: true
lang: ko
translation_key: dtco-20
series: dtco-from-scratch
series_order: 20
dtco_id: "20"
dtco_part: VI
image:
  path: /assets/img/posts/dtco/20-cover.png
  alt: "두 inverter 사이 배선 양 끝에 각각 1 fF가 있고 gate와 최종 load의 capacitor는 따로 표시했습니다."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/20-mobile-cover.png
  mobile_width: 1280
  mobile_height: 892
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

공정 개발팀에서 배선 저항을 40% 낮출 수 있다고 합니다. 회로 설계팀에는 gate 하나를 키울 만한 공간이 있습니다. 배선 저항이 낮아지면 설계팀이 선택할 gate 크기도 달라질까요?

큰 gate는 자기 출력에 연결된 load를 더 빨리 방전할 수 있습니다. 대신 앞단에서는 배선을 통해 더 큰 input capacitance를 충전해야 합니다. 배선 저항이 낮아지면 충전할 때 추가로 걸리는 시간도 짧아집니다. 어느 쪽 효과가 더 클까요? Inverter 두 개와 배선 하나로 계산할 수 있습니다.

{% include dtco/notebook.html %}

## 각 capacitance는 어느 모델에 넣어야 할까?

첫 번째 inverter는 단위 크기로 고정합니다. 두 번째 inverter의 크기는 $s=1,2,3,4$ 중에서 고릅니다. 이 예제에서 저항은 $R/s$, 자체 output capacitance는 $sC_p$, input capacitance는 $2s$ fF입니다. 배선의 capacitance는 저항 $R_w$ 양쪽에 절반씩 나눠 놓습니다. 회로 모양이 그리스 문자 π와 비슷해서 **π model**이라고 부릅니다. 마지막 출력에는 별도의 load인 $C_L$을 연결합니다.

{% include dtco/diagram.html %}

단위는 kΩ, fF, ps로 통일합니다. 단위 크기 driver의 유효 저항 $R$은 channel resistance 3 kΩ과 외부 직렬 저항 1 kΩ을 더한 값입니다. $C_p=1$, $R_w=1$이고 배선 전체의 capacitance는 2로 둡니다. 여기서 외부 직렬 저항은 cell 모델에 넣었으므로 배선 모델에서는 제외합니다. 실제 layout에서 [parasitic을 추출할 때](https://openroad.readthedocs.io/en/latest/main/openroad/rcx/README.html)도 이 경계를 정확히 정해야 합니다.

첫 번째 inverter의 입력 전압을 낮춰 봅시다. PMOS가 켜지면서 배선의 가까운 쪽 전압이 올라갑니다. 배선을 따라 전류가 흐르면 반대쪽 끝, 즉 두 번째 inverter의 **입력** 전압도 올라갑니다. 그러면 두 번째 inverter의 NMOS를 통해 마지막 load가 방전됩니다. 처음 입력과 마찬가지로 마지막 출력 전압도 내려가죠. 두 전압이 각각 공급 전압의 절반을 지나는 시각의 차이가 우리가 구하려는 delay입니다.

첫 번째 PMOS에서 나온 전류가 두 번째 gate oxide를 통과해 마지막 load로 가는 건 아닙니다. Gate 전압이 **별도의 전류 경로**를 제어합니다. 그래서 첫 단계에서는 두 번째 inverter의 입력까지만 capacitance를 더하고 출력에서는 새로 계산합니다. 여기서는 pull-up과 pull-down의 유효 저항이 같다고 가정해 두 경우에 같은 표를 씁니다.

## 네 가지 cell의 delay를 먼저 구한 뒤 회로로 연결하기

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

앞의 두 항은 [Elmore first moment](https://www.eecis.udel.edu/~vsaxena/courses/ece445/Handouts/Elmore%20Delay.pdf)를 time constant로 삼아 배선 끝의 전압을 지수함수 하나로 근사한 결과입니다. 실제로는 배선 양 끝에 전하가 따로 저장되므로 이 회로의 전압 변화에는 서로 다른 두 time constant가 나타납니다. 또 두 번째 driver는 입력 전압이 공급 전압의 절반에 도달하는 순간 바로 전환한다고 가정했습니다. 그러면 입력 slew에 따른 차이는 사라집니다. 계산은 간단해지지만 설계를 최종 검증하는 timing signoff에서 이런 근사식으로 실제 slew별 특성표를 대신하기는 어렵습니다.

$s=2$, $C_L=8$일 때 $\ln(2)$를 곱하기 전 세 항은 각각 28, 5, 20 ps입니다. 최종 delay는 36.74 ps입니다. 이 중 배선 저항에 직접 비례하는 항의 비중은 $5/53$에 불과합니다. 배선 저항을 40% 줄여도 path 전체의 delay는 약 3.77%만 줄어듭니다.

그림에서 왼쪽부터 직접 더해 볼까요? 배선 저항 앞에는 $1+1=2$ fF가, 뒤에는 $1+4=5$ fF가 있습니다. 첫 driver는 둘 다 충전하므로 $4(2+5)=28$ ps입니다. 배선 저항에는 뒤쪽으로 가는 전류만 흐르므로 $1\times 5=5$ ps를 더합니다. 두 번째 driver에는 자체 2 fF와 마지막 load 8 fF가 연결돼 있고 저항은 절반이니 $2(2+8)=20$ ps가 됩니다. 단위도 $\mathrm{k\Omega}\cdot\mathrm{fF}=\mathrm{ps}$로 바로 맞아떨어집니다.

## 같은 방법으로 다섯 가지 공정 변경안 비교하기

외부 직렬 저항을 20% 낮추는 경우, output parasitic을 10% 줄이는 경우, mobility를 10% 높이는 경우를 각각 계산해 봅니다. Mobility를 바꿀 때만 channel resistance가 mobility에 반비례한다고 가정합니다. 전기장이 강할 때의 전류는 일반적으로 이렇게 단순하게 비례하지 않습니다. 네 번째는 driver 저항이 낮아지는 대신 output capacitance가 커지는 경우이고, 마지막은 배선만 바꾸는 경우입니다.

코드에서 contact 변경안을 먼저 볼까요? 외부 저항 1 kΩ만 오분의 일 줄이므로 **전체 저항**은 $3+0.8=3.8$ kΩ이 됩니다. Driver 전체의 저항이 오분의 일 줄어드는 게 아닙니다. 모든 크기의 cell에 대해 delay를 다시 구해야 하지만 배선 저항 항은 그대로입니다. 반대로 배선만 바꾸는 경우에는 cell의 표를 통째로 재사용할 수 있습니다. 두 실험에서 바꾼 저항이 parasitic을 추출할 때 정해 둔 경계의 서로 다른 쪽에 있기 때문입니다.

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

크기 2, load 8 fF로 고정하면 앞의 세 가지 변경안에서 delay는 차례로 35.07, 36.18, 34.47 ps입니다. 저항과 capacitance가 함께 바뀌면 34.91 ps, 배선만 바뀌면 35.35 ps입니다. 모두 위 모델로 계산한 값입니다. 여기서는 표의 각 행에서 delay가 load에 따라 선형으로 변하므로 보간해도 오차가 없습니다. Transistor simulation으로 만든 표라면 표에 없는 중간값에서도 따로 확인해야 합니다.

<details markdown="1">
<summary>계산 결과가 39.51 ps라면 무엇을 두 번 더했을까요?</summary>

기준 공정에서 크기 2에 외부 load 8 fF를 연결했습니다. 그림의 마지막 node를 보고 표에서 $c=8+2=10$ fF에 해당하는 값을 읽었다고 합시다. 그 node에 연결된 capacitance의 합은 맞습니다. 그런데 표를 만들 때는 **외부** load를 입력받아 내부의 2 fF를 이미 더했죠. 이렇게 두 번 더해서 늘어난 delay가 $\ln(2)\times2\times2=2.77$ ps입니다. 이만큼 빼면 처음 구한 값으로 돌아옵니다.

모델의 복잡한 부분을 다시 검토하기 전에 외부 load가 없는 경우부터 표에서 확인해 보세요. 이때도 cell 자체의 출력을 전환하는 데 $\ln(2)RC_p$만큼 시간이 걸립니다.

</details>

## 어느 load부터 더 큰 gate가 유리할까?

{% include dtco/diagram.html panel="2" %}

Load를 14 fF로 올려 봅시다. 세로축은 X3의 delay에서 X2의 delay를 뺀 값입니다. 음수이면 큰 gate가 더 빠릅니다. 배선을 바꾸기 전에는 크기 2와 3의 delay가 각각 45.055, 45.517 ps입니다. 바꾸고 나면 43.668, 43.576 ps로 순위가 뒤집힙니다. 큰 cell이 더 빠르긴 해도 차이는 피코초의 십분의 일도 안 됩니다. 이 정도 차이를 보고 더 큰 cell을 써도 될까요?

{% include dtco/diagram.html panel="3" %}

X2를 X3로 바꾸면 배선 끝에 2 fF가 더 붙습니다. 따라서 첫 단계에서 $\ln(2)\,2(R+R_w)$만큼 시간이 더 걸립니다. 반대로 마지막 load를 방전하는 데 걸리는 시간은 $\ln(2)\,R C_L/6$만큼 줄어듭니다. $1/2-1/3=1/6$이기 때문입니다. Gate 크기에 비례해 자체 capacitance가 커지지만 저항은 크기에 반비례합니다. 둘의 곱은 일정하므로 gate 자체의 parasitic 때문에 생기는 delay는 그대로입니다.

14 fF라면 어느 배선을 쓰든 gate를 키우면 출력 쪽에서 6.47 ps를 줄입니다. 반면 입력 쪽에서 추가로 걸리는 시간은 배선 저항을 낮추면서 6.93에서 6.38 ps로 줄어듭니다. 양쪽에서 각각 몇 ps씩 차이가 나지만 서로 거의 상쇄되기 때문에 이 정도 변화로도 순위가 뒤집힙니다.

아래에서 load를 고정하고 배선 저항을 한 단계씩 바꿔 보세요. 두 delay의 차이가 영이 되는 지점은 슬라이더의 어느 두 눈금 사이에 있나요? 이번에는 배선 저항을 고정하고 load만 바꿔도 순위가 뒤집힐까요?

{% include dtco/experiment.html %}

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

가까운 쪽과 먼 쪽의 전압을 $v_n,v_f$라 하고 처음에는 둘 다 영으로 둡니다. 여기서 $v_{\rm in}$은 첫 inverter에 들어오는 하강 신호가 아니라 driver 저항의 전원 쪽에 가하는 상승 step 전압입니다. 저항을 거친 전류는 가까운 쪽 capacitor와 배선으로 나뉩니다. 배선을 지난 전류는 전부 먼 쪽 capacitor로 갑니다.

$$
\begin{aligned}
C_n\dot v_n&=\frac{v_{\rm in}-v_n}{R}-\frac{v_n-v_f}{R_w},\\
C_f\dot v_f&=\frac{v_n-v_f}{R_w}.
\end{aligned}
$$

초기 전압이 영이므로 Laplace transform을 취하면 시간 미분은 $z$를 곱하는 것으로 바뀝니다. 둘째 식으로 첫째 식에서 가까운 쪽 전압을 소거합니다.

단위 step을 가했을 때 가까운 쪽과 먼 쪽의 capacitance를 각각 $C_n=C_p+1$, $C_f=1+2s$라고 둡니다. 두 node에서 전류 보존식을 세우면 먼 쪽 전압의 transfer function은 $1/(1+az+bz^2)$입니다. 여기서 Laplace 변수는 $z$이고, $a=R(C_n+C_f)+R_wC_f$, $b=RR_wC_nC_f$입니다. 분모를 $(1+h z)(1+l z)$로 인수분해하면 시간 $t$에 최종 전압까지 남은 차이의 비율이 $(h e^{-t/h}-l e^{-t/l})/(h-l)$가 됩니다. 이 비율이 절반이 되는 시각을 이분법으로 찾습니다.

```python
from math import sqrt, exp

def two_pole(s, Rw):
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
    return t + log(2)*4*(1+14/s)

print([round(two_pole(s, .6), 3) for s in [2, 3]])
# [43.923, 43.847]
```

이렇게 계산해도 순위는 같습니다. 다만 입력 slew, transistor의 비선형성, 이웃 배선과의 coupling까지 반영한 결과는 아닙니다.

</details>

<details markdown="1">
<summary>연습: 0.8 V에서 더 빠른 gate를 선택하면 에너지와 면적은 얼마나 더 필요할까요?</summary>

크기 3을 선택하면 두 번째 gate의 입력에 2 fF, 출력에 1 fF가 추가됩니다. 각 node의 전압이 양쪽 전원 전압 사이를 한 번씩 왕복하면 전원에서 추가로 공급하는 에너지는 $3\,\mathrm{fF}\,(0.8\,\mathrm V)^2=1.92$ fJ입니다. 크기에 비례해 cell 폭이 늘어난다면 단위 폭만큼의 공간도 더 필요합니다. 크기 2로 이미 timing을 만족한다면 delay만 보고 큰 gate를 골랐다가 전력과 면적을 모두 낭비할 수 있습니다.

</details>

## 더 큰 gate를 써야 할까?

Load가 14 fF일 때 X2를 그대로 두고 배선만 바꾸면 계산한 delay가 45.055 ps에서 43.668 ps로 줄어듭니다. 새 배선에서 X3로 바꾸면 43.576 ps가 됩니다. **줄어든 시간의 대부분은 배선을 바꾼 덕분입니다.** X2로도 timing을 만족한다면 에너지와 면적을 더 쓰면서 gate를 키울 이유가 없습니다. X3만 통과한다면 두 값이 워낙 비슷하니 두 layout에서 각각 parasitic을 추출하고 같은 입력 파형으로 다시 확인해야 합니다.

전류를 더 많이 흘릴 수 있는 transistor를 쓰면 칩도 빨라질까요? 처음에 비교한 두 driver는 load가 2 fF일 때 순위가 바뀌었습니다. 이번에는 설계에 따라 그 load 자체가 달라졌습니다. Gate를 키우면 다음 단을 구동하기는 쉬워지지만 앞단이 감당할 load는 커집니다. 그 때문에 시간이 얼마나 더 걸릴지는 배선 저항에 따라 달라집니다.

바뀐 cell의 특성을 다시 구한 뒤 [실제 netlist에서 static timing을 확인합니다](https://github.com/The-OpenROAD-Project/OpenSTA/blob/master/doc/Examples.md). 한 path에서 줄인 시간 덕분에 **block 전체**에 필요한 최소 clock 주기가 짧아져야 동작 주파수를 높일 수 있습니다. 결국 공정 개발팀과 설계팀이 함께 답해야 할 질문은 이겁니다. 전력과 면적 한도 안에서 목표 주파수를 맞추려면 어떤 배선에 어떤 크기의 gate를 연결해야 할까요?
