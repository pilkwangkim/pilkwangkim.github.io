---
title: "DTCO 05 · Gate를 키웠는데 회로는 왜 더 느려질까?"
description: "두 inverter가 차례로 연결된 회로에서 마지막 inverter를 키우면 출력은 빨리 바뀌지만 앞단의 load도 커집니다. 전체 delay가 가장 짧아지는 크기는 어떻게 정할까요?"
date: 2026-12-05 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, gate-sizing]
topic: dtco
math: true
lang: ko
translation_key: dtco-05
series: dtco-from-scratch
series_order: 5
dtco_id: "05"
dtco_part: II
image:
  path: /assets/img/posts/dtco/05-cover.png
  alt: "두 inverter의 연결 구조와 두 번째 inverter의 크기에 따른 단계별 delay."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/05-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1012
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

한 줄로 늘어선 여러 스위치에 enable 신호를 전달해야 합니다. 스위치마다 gate를 충전해야 하니 마지막에 전류를 많이 공급할 수 있는 큰 transistor를 쓰면 좋을 것 같습니다.

신호가 inverter 두 개를 차례로 거쳐 스위치에 전달된다고 합시다. 신호를 두 번 뒤집으면 입력과 출력의 논리값이 같으니 이 회로는 **buffer**로 쓸 수 있습니다. 이제 두 번째 inverter의 NMOS와 PMOS 폭을 모두 두 배로 늘립니다. 스위치에 더 많은 전류를 공급할 수 있지만 첫 번째 inverter가 구동해야 하는 gate 면적도 두 배가 됩니다. 어느 쪽 영향이 더 클까요?

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## 앞단에서 보면 driver도 load입니다

MOSFET의 gate는 전극이고, logic gate는 그림의 삼각형처럼 논리 연산을 하는 회로입니다. 삼각형 끝의 작은 원은 논리값을 뒤집는다는 표시입니다. 입력이 low면 출력은 high, 입력이 high면 출력은 low입니다. Enable 신호가 low일 때는 두 inverter 사이의 배선은 high이고, 맨 끝의 스위치들은 모두 입력이 low입니다. Enable 신호가 high로 바뀌면 첫 번째 inverter의 NMOS가 중간 배선을 방전합니다. 그러면 두 번째 inverter의 PMOS가 켜지면서 **전원에서 직접** 전하를 받아 스위치의 입력을 충전합니다. 스위치에 필요한 전하를 첫 번째 inverter가 공급할 필요는 없습니다.

중간에 driver를 하나 더 넣어도 오히려 빨라질 수 있는 이유가 여기에 있습니다. 어느 단자가 어디에 연결됐는지 보면 각 단계에서 어떤 capacitance를 계산에 넣어야 할지도 알 수 있습니다. 중간 배선에는 첫 번째 inverter의 drain들과 두 번째 inverter의 gate 전극 두 개가 연결됩니다. 맨 끝 배선에는 두 번째 inverter의 drain들과 스위치의 입력이 연결됩니다. 스위치의 input capacitance를 첫 번째 inverter의 load에도 넣으면 첫 단계의 delay를 실제보다 훨씬 길게 잡게 됩니다.

입력을 low에서 high까지 바꾸는 데 필요한 전하량을 전원 전압으로 나누면 입력을 capacitor 하나로 근사할 수 있습니다. 기준 inverter의 input capacitance를 $C_0$, 전류가 흐르는 경로의 effective resistance를 $R_0$라고 합시다. 폭을 $s$배로 늘리면 각각 $sC_0$, $R_0/s$로 근사할 수 있습니다. 폭이 넓을수록 전류가 나란히 흐를 수 있는 경로가 늘지만 충전할 gate 면적도 커지기 때문입니다. 여기서는 폭을 연속적으로 바꿀 수 있고 contact resistance는 무시할 수 있다고 가정합니다.

## Delay 계산에 왜 자연로그가 들어갈까?

먼저 출력 전압이 내려가는 경우만 생각해 봅시다. 켜진 NMOS는 ground에 연결된 저항 $R$로 바꿔 놓고 PMOS는 꺼져 있다고 가정합니다. 출력에 연결된 capacitance는 모두 합쳐서 $C$라고 하겠습니다. 출력 전압이 $v$일 때 방전 전류는 $v/R$이고, capacitor에 남은 전하량은 $Cv$입니다. 전류가 밖으로 흘러나가는 만큼 전하량이 **줄어들기** 때문에 식에 마이너스 부호가 붙습니다.

$$
C\frac{dv}{dt}=-\frac{v}{R},
\qquad v(0)=V_{DD}.
$$

전압이 절반으로 내려가면 전류도 절반으로 줄어듭니다. 처음의 전류가 그대로 흐른다고 계산하면 실제보다 일찍 절반에 도달하겠죠. 미분방정식과 초기 조건을 모두 만족하는 해는 $v(t)=V_{DD}\exp[-t/(RC)]$입니다. 전압이 절반일 때 지수함수의 값이 $1/2$이므로 $t_{50}=RC\ln 2$가 됩니다. 충전할 때는 전원 전압까지 얼마나 남았는지, 즉 $V_{DD}-v$를 구하면 됩니다. 이때는 PMOS의 저항을 씁니다.

{% include dtco/diagram.html panel="2" %}

$R=2$ kΩ, $C=5$ fF이면 time constant는 $10$ ps입니다. 전압이 절반이 되는 시점은 $6.93$ ps로, $10$ ps보다 이릅니다. 저항은 그대로 두고 전체 capacitance만 두 배로 늘리면 $13.86$ ps가 걸립니다. 지금은 입력이 순간적으로 바뀐다고 가정했습니다. 입력이 서서히 바뀌면 두 소자가 동시에 켜질 수도 있습니다. 이때 propagation delay는 **입력이** 전원 전압의 절반을 지나는 시점부터 출력이 같은 전압을 지날 때까지 잽니다.

이제 출력에 연결된 capacitance를 외부 load $C_L$과 소자 자체의 drain capacitance $sC_p$로 나눠 봅시다. 두 값을 더하고 폭에 따라 달라지는 저항까지 대입하면 다음과 같습니다.

$$
t_{50}\approx(\ln 2)\frac{R_0}{s}(C_L+sC_p).
$$

Delay의 단위를 $\tau=(\ln 2)R_0C_0$로 잡고 양변을 이 값으로 나눠 보세요. 폭을 늘려도 첫째 항만 작아집니다.

$$
d=\frac{t_{50}}{\tau}\approx
\underbrace{\frac{C_L}{sC_0}}_{h}
+\underbrace{\frac{C_p}{C_0}}_{p}.
$$

**Electrical effort** $h$는 외부 load의 capacitance를 구동하는 gate의 input capacitance로 나눈 값입니다. 외부 load를 모두 빼도 남는 항이 **parasitic delay** $p$입니다. 폭을 두 배로 늘리면 저항은 절반이 되지만 소자 자체의 diffusion capacitance도 두 배가 되기 때문입니다.

**Fan-out**은 출력에 연결된 입력이 몇 개인지를 뜻하기도 합니다. 이 개수만으로는 $h$를 알기 어렵습니다. 예를 들어 inverter가 자신과 똑같은 inverter 네 개를 구동하는 FO4 실험에서 배선의 capacitance를 무시하면 $h=4$입니다. 네 배 크기의 inverter 하나만 연결해도 $h=4$가 됩니다. 두 회로의 배선 길이나 입력 파형까지 같을 이유는 없습니다. [FO4 benchmark](https://pages.hmc.edu/harris/research/FO4.pdf)에서는 비교 조건을 맞추기 위해 측정 대상 inverter에 어떤 회로로 입력을 줄지도 정합니다.

## 마지막 inverter는 얼마나 키워야 할까?

첫 번째 inverter는 기준 크기로 고정합니다. 맨 끝의 load는 $64C_0$이고, 중간에 갈라지는 배선이나 배선 자체의 load는 없다고 합시다. 두 단계 모두 $p=1$로 둡니다.

첫 번째 inverter가 구동하는 건 두 번째 inverter의 입력이므로 첫 단계의 electrical effort는 두 번째 inverter의 크기에 비례합니다. 반면 두 번째 inverter가 구동할 load는 고정되어 있으니 크기를 두 배로 늘리면 이 단계의 electrical effort는 절반이 됩니다.

기준 inverter의 pull-up과 pull-down 경로는 저항이 같다고 가정합니다. 또 입력 파형은 전원 전압의 절반을 지나는 시점에 순간적으로 바뀌는 계단 함수로 근사합니다. 그러면 첫 번째 inverter의 output slew가 두 번째 inverter의 delay에 미치는 영향은 무시하고 두 delay를 더할 수 있습니다. 전체 delay는 $\tau$ 단위로 다음과 같습니다.

$$
D(s)=(1+s)+(1+64/s).
$$

$s=4$일 때는 두 단계의 delay를 더하면 $5+17=22$입니다. $s=8$로 키우면 $9+9=18$로 줄어들지만 $s=16$까지 키우면 $17+5=22$로 다시 늘어납니다. 마지막 inverter만 보면 계속 빨라집니다. 그 입력에 oscilloscope의 trigger를 걸고 측정했다면 전체 경로가 더 느려졌는데도 성능이 좋아졌다고 판단했을 겁니다.

가능한 크기를 일일이 대입하지 않아도 최솟값을 찾을 수 있습니다. 전체 delay에서 $18$을 빼고 식을 정리해 보세요.

$$
\begin{aligned}
D(s)-18&=s+\frac{64}{s}-16\\
&=\frac{(s-8)^2}{s}.
\end{aligned}
$$

크기는 항상 양수이므로 우변은 음수가 될 수 없고, $s=8$에서만 영이 됩니다. $s=7$로 줄여도 늘어나는 시간은 기준 시간의 $1/7$에 불과합니다. 그만큼 늦어져도 timing 조건을 만족한다면 작은 gate를 써서 면적을 아끼는 편이 나을 수 있습니다.

Delay가 최소가 되는 지점 전후로 두 번째 inverter의 크기를 두 배씩 늘려 보세요. 맨 끝의 load를 바꾸면 두 단계의 electrical effort가 같아지는 크기도 달라집니다.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>크기를 등비수열로 정하면 왜 delay가 가장 짧을까?</summary>

$N$개의 inverter를 차례로 연결하고 크기를 $s_1=1,\ldots,s_N$으로 표시합니다. 마지막 load도 크기로 환산해 $s_{N+1}=H=C_L/C_0$로 둡니다. 이웃한 두 단계의 크기 비율 $h_i=s_{i+1}/s_i$를 모두 곱하면 중간 단계의 크기는 분모와 분자에서 약분되고 $H$만 남습니다. 곱이 일정할 때는 각 항이 같아야 합이 가장 작습니다. 산술평균과 기하평균의 관계를 적용하면 다음 식을 얻습니다.

$$
D_{\min}(N)=N\left(p+H^{1/N}\right).
$$

$H=64$일 때 inverter 하나로 구동하면 $65$만큼 걸립니다. 크기가 $1,4,16$인 inverter 세 개를 쓰면 $15$로 줄어듭니다. 두 경우 모두 출력은 입력을 반전한 값입니다. 다섯 개를 쓰면 크기를 최적으로 정해도 약 $16.49$가 됩니다. 단계가 늘수록 각 단계의 electrical effort는 줄지만 그때마다 parasitic delay가 추가되기 때문입니다. 입력과 출력의 논리값이 같아야 한다면 짝수 개를 쓰는 경우끼리 비교해야 합니다.

중간 배선에 capacitance가 있으면 다음 gate의 크기와 무관한 load가 추가됩니다. 배선이 갈라지면 경로 밖의 gate도 함께 구동해야 합니다. 이때는 각 단계의 electrical effort를 곱해도 앞에서처럼 간단히 약분되지 않습니다.

</details>

## 입력이 두 개인 NAND와 NOR는 앞단에 같은 load가 될까?

Reset 중에는 enable 신호가 들어와도 스위치를 켜지 않으려면 어떻게 해야 할까요? Enable 신호와 동작을 허용할지 알려 주는 신호를 함께 받아 처리하면 됩니다. 두 입력을 $A$와 $B$, high를 $1$, low를 $0$으로 표시합시다. AND는 둘 다 high일 때만, OR는 둘 중 하나라도 high일 때 출력이 high입니다. 각각의 출력을 뒤집으면 NAND와 NOR가 됩니다. [Static CMOS](https://computationstructures.org/lectures/cmos/cmos.html)에서는 전류가 흐를 수 있는 경로를 따라가 보면 어떤 연산을 하는 회로인지 알 수 있습니다.

{% include dtco/diagram.html panel="3" %}

$A=1$, $B=0$을 넣고 두 회로를 비교해 보세요. NAND에서는 NB가 꺼져 있어 직렬로 연결된 방전 경로로는 전류가 흐르지 못합니다. PB만 켜져도 출력이 전원에 연결됩니다. 반면 NOR에서는 NA 하나만 켜져도 출력이 ground에 연결되고, PA가 꺼져 있어서 전원 쪽에서는 충전할 수 없습니다. **똑같은 입력 전압**을 걸었는데 출력은 정반대입니다.

이번에는 $B=1$로 고정하고 $A$만 바꿔 봅시다. NAND는 inverter처럼 동작합니다. NOR는 입력 A를 충·방전해야 하지만 출력은 계속 low입니다. NOR에서 A가 바뀐 뒤 출력이 바뀔 때까지 시간을 재려면 $B=0$으로 고정해야 합니다. 앞의 예에서 reset 중에 B가 low가 되도록 하고 NAND 뒤에 inverter를 하나 연결해 봅시다. 전체 회로는 AND가 되므로 두 입력이 모두 high일 때만 스위치를 켤 수 있습니다. 이 회로에서 A부터 출력까지 delay를 재려면 먼저 reset을 해제해야 합니다. Gate의 입력 단자 수를 **fan-in**이라고 합니다. 두 회로의 fan-in은 같은데 A에 연결된 capacitance도 같을까요?

PMOS의 폭이 NMOS의 두 배일 때 구동 능력이 같다고 합시다. 충전할 때와 방전할 때 각각 전류가 가장 적게 흐르는 조건에서 기준 inverter와 구동 능력을 맞춰 봅시다. NAND에서는 PMOS 하나만으로 출력을 충전할 수 있어야 하니 각 PMOS의 폭은 그대로 둡니다. 반면 방전 경로에는 NMOS가 두 개 직렬로 연결됩니다. 각각 폭을 두 배로 늘려야 두 저항의 합이 기준 NMOS 하나의 저항과 같아집니다. 입력 하나에 연결된 transistor의 폭을 더하면 NAND는 $2+2=4$, inverter는 $1+2=3$입니다. NOR에서는 NMOS 하나로도 방전할 수 있도록 NMOS의 폭은 그대로 둡니다. 직렬로 연결된 PMOS 각각의 폭이 기준 NMOS의 네 배여야 하므로 합이 $1+4=5$가 됩니다.

**출력 구동 능력을 맞춘 상태에서** 기준 inverter에 비해 input capacitance가 몇 배인지를 **logical effort** $g$라고 합니다. 각 입력의 capacitance가 그 입력에 연결된 transistor의 폭의 합에 비례한다고 보면 NAND는 $g=4/3$, NOR는 $5/3$입니다. [Harris의 logical effort model](https://pages.hmc.edu/harris/class/e158/10/lect6.pdf)에서는 gate delay를 $d=gh+p$로 씁니다. 해당 gate와 구동 능력이 같은 inverter의 input capacitance는 그 gate의 $1/g$배면 충분하기 때문입니다. $p$ 역시 gate마다 다릅니다.

<details markdown="1">
<summary>Transistor를 직렬로 연결하거나 논리식을 조합하면 무엇이 달라질까?</summary>

Boolean 식에서 두 문자를 붙여 쓰면 AND, 더하기 기호는 OR, 윗줄은 논리값의 반전을 뜻합니다. 그래서 이 표기법으로는 $1+1=1$입니다.

출력이 $\overline{AB+C}$인 AND-OR-invert gate를 생각해 봅시다. $A,B$가 제어하는 NMOS 두 개를 직렬로 연결한 다음, 그 양 끝에 $C$가 제어하는 NMOS 하나를 병렬로 연결합니다. PMOS 쪽은 반대로 $A,B$를 병렬로 연결하고 여기에 $C$를 직렬로 연결합니다. OR-AND-invert 함수 $\overline{(A+B)C}$에서는 묶이는 순서가 바뀝니다. 같은 gate 안에서도 입력에 따라 logical effort가 달라질 수 있습니다.

직렬로 연결된 transistor 두 개가 모두 켜져 있어도 저항 두 개를 직렬로 연결한 것과는 다릅니다. 두 소자 사이의 node에 전하가 쌓이고 그 전압에 따라 각 소자의 bias가 달라집니다. 어느 입력이 마지막에 바뀌느냐에 따라 delay도 달라질 수 있습니다. 그래서 timing library에는 입력별로 출력까지의 delay가 따로 있습니다.

</details>

## 첫 번째 inverter의 크기를 고정하고 비교하기

Reset 신호가 없던 처음 회로로 돌아가 봅시다. 첫 번째 inverter의 크기를 고정하면 신호를 보내는 쪽에서 보는 load가 일정합니다. 아래 코드는 **단계 수를 먼저 정한 다음** 각 경우에 크기를 자유롭게 고를 수 있을 때의 최소 delay를 구합니다. 두 값을 한 쌍으로 비교하므로 delay가 가장 짧은 경우를 고르고, 같으면 단계 수가 적은 쪽을 고릅니다. 입력과 출력의 논리값이 같아야 할 때는 짝수 개 중 네 개가 가장 빠릅니다. 이때 이웃한 단계의 크기 비율은 $64^{1/4}\approx2.83$인데, 실제로는 이 비율에 딱 맞는 gate가 없을 수도 있습니다.

```python
def best_chain(load, inverting):
    # First gate fixed at one. Only compare equal output polarities.
    counts = range(1 if inverting else 2, 11, 2)
    return min((n * (1 + load**(1/n)), n) for n in counts)

delay, stages = best_chain(64, True)
assert stages == 3 and abs(delay - 15) < 1e-9
print(best_chain(64, False))
```

**설계 문제.** 입력과 출력의 논리값이 같은 두 단계 회로를 만듭니다. 사용할 수 있는 inverter 크기는 $1,2,4,8,16$이고 첫 번째 inverter는 기준 크기로 고정합니다. 맨 끝의 load가 $36C_0$라면 두 번째 inverter는 어떤 크기를 고르면 될까요? 첫 번째 inverter가 구동할 수 있는 load가 최대 $5C_0$라면 답이 달라질까요?

<details markdown="1">
<summary>계산으로 구한 최적값 양쪽의 크기를 비교해 보세요</summary>

크기를 자유롭게 고를 수 있다면 최적값은 $\sqrt{36}=6$입니다. 그 양쪽에서 실제로 쓸 수 있는 크기를 대입하면 $D(4)=15$, $D(8)=14.5$입니다. 따라서 여덟 배 크기가 유리합니다. 다만 첫 번째 inverter에 load 제한이 있다면 네 배 크기가 허용 범위에서 가장 크고 가장 빠릅니다. 최적값을 가까운 크기로 반올림하기 전에 앞단의 load 제한부터 확인해야 합니다.

</details>

Inverter를 홀수 개 연결하면 출력은 입력을 뒤집은 값입니다. 이 출력을 다시 첫 번째 inverter의 입력에 연결해 봅시다. 회로가 발진한다면 그 주파수로 inverter 하나의 delay를 얼마나 정확히 알 수 있을까요?
