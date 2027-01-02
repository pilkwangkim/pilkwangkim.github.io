---
title: "DTCO 02 - Buffer 크기를 정하는 기준: 속도와 소비 전력"
description: "Enable 신호를 제때 전달하려면 inverter를 얼마나 키워야 할까요? Ring oscillator로 측정한 값으로 delay를 다시 계산하고 펄스마다 필요한 에너지를 비교합니다."
date: 2026-11-22 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, gate-sizing, ring-oscillator, spice, low-power]
topic: dtco
math: true
lang: ko
translation_key: dtco-02
series: dtco-from-scratch
series_order: 2
dtco_id: "02"
dtco_units: ["05-Fanout-and-Sizing","06-Ring-Oscillator","07-Switching-Energy"]
image:
  path: /assets/img/posts/dtco/05-cover.png
  alt: "두 inverter의 연결 구조와 두 번째 inverter의 크기에 따른 단계별 delay."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/05-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1160
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

한 줄로 늘어선 스위치를 한꺼번에 켜고 끄는 회로를 설계해 봅시다. **Enable** 신호가 high이면 스위치를 켜고 low이면 끕니다. 스위치마다 MOSFET의 gate를 하나씩 충전해야 해서 제어 회로에 스위치를 다 연결하면 켜는 데 너무 오래 걸립니다. 중간에 inverter를 두 개 넣으면 어떨까요? 신호를 두 번 뒤집으니 논리값은 그대로이고, 스위치에 필요한 전류는 마지막 inverter가 공급합니다. 이렇게 신호를 전달하는 회로를 **buffer**라고 합니다.

조건이 하나 있습니다. 켤 때든 끌 때든 제어 신호가 바뀐 뒤 $120$ ps 이내에 스위치 쪽 배선의 전압이 바뀌어야 합니다. 두 전압이 각각 전원 전압의 절반을 지나는 시점을 기준으로 시간을 잽니다. 배선에 신호가 얼마나 빨리 전달되는지를 보는 기준입니다. 그 순간에 스위치가 완전히 켜지거나 꺼진다는 뜻은 아닙니다.

제어 회로가 직접 구동할 수 있는 건 기준 크기의 inverter 하나뿐이라 첫 번째 inverter는 더 키울 수 없습니다. 두 번째 inverter의 크기는 기준의 네 배, 여덟 배, 열여섯 배 중에서 고를 수 있습니다. 크기를 키울 때는 NMOS와 PMOS의 폭을 같은 비율로 늘립니다. 같은 스위치들을 켜고 끈다면 전류를 가장 많이 공급할 수 있는 가장 큰 inverter가 유리할 것 같습니다. 그런데 폭을 늘린 두 transistor의 gate는 첫 번째 inverter가 구동해야 합니다.

두 번째 단에서 아낀 시간만큼 첫 번째 단에서 더 오래 걸리지는 않을까요? 주어진 시간 안에 스위치를 켜고 끌 수 있는 후보 중에서 pulse 한 번에 드는 에너지가 가장 작은 크기를 찾아봅시다.

{% include dtco/notebook.html %}

## Enable 신호를 전달할 buffer 크기 정하기
{: #unit-05 }

{% include dtco/diagram.html unit="05" %}

### 어느 transistor가 어느 배선을 충전할까?

그림 위쪽에서 삼각형 끝에 작은 원이 붙은 기호가 inverter입니다. 원은 논리값을 뒤집는다는 표시입니다. Inverter처럼 논리 연산을 하는 회로를 *logic gate*라고 하는데, 이때의 gate와 MOSFET의 전극인 *gate*는 뜻이 다릅니다. 그림에서 첫 번째 inverter가 구동하는 logic gate는 두 번째 inverter 하나입니다. 하지만 중간 배선을 통해 충전해야 할 gate 전극은 NMOS와 PMOS에 하나씩, 모두 두 개입니다.

처음에 enable이 low이면 첫 번째 PMOS가 켜져 중간 배선의 전압이 high로 유지됩니다. 그러면 두 번째 NMOS가 켜져 스위치 쪽은 low가 됩니다. 이제 enable을 high로 바꿔 봅시다. 첫 번째 NMOS가 중간 배선을 방전합니다. 그 전압이 내려가면 두 번째 PMOS가 켜지면서 스위치 쪽 배선을 충전합니다. 이때 전류는 **두 번째 PMOS에 연결된 전원에서 바로** 공급됩니다. 첫 번째 inverter를 거쳐 갈 필요가 없습니다.

어느 배선에 어떤 단자가 연결돼 있는지 따져 보면 각각의 load를 구할 수 있습니다. 중간 배선에는 첫 번째 inverter의 drain과 두 번째 inverter의 gate가 연결됩니다. 맨 끝 배선에는 두 번째 inverter의 drain과 스위치의 입력이 연결됩니다. 두 번째 inverter를 키우면 맨 끝 배선은 빨리 충전할 수 있지만 중간 배선을 방전하는 데는 그만큼 더 오래 걸립니다. 그림 아래쪽 막대를 두 색으로 나눠 표시한 게 이 두 시간입니다.

입력을 low에서 high까지 바꾸는 데 필요한 전하량을 전원 전압으로 나누면 입력을 capacitor 하나로 근사할 수 있습니다. 기준 inverter의 input capacitance를 $C_0$, 전류가 흐르는 경로의 effective resistance를 $R_0$라고 합시다. 폭을 $s$배로 늘리면 각각 $sC_0$, $R_0/s$로 근사할 수 있습니다. 폭이 넓을수록 전류가 나란히 흐를 수 있는 경로가 늘지만 충전할 gate 면적도 커지기 때문입니다. 여기서는 폭을 연속적으로 바꿀 수 있고 contact resistance는 무시할 수 있다고 가정합니다.

### 방전 전류로 delay 구하기

먼저 출력 전압이 내려가는 경우만 생각해 봅시다. 켜진 NMOS는 ground에 연결된 저항 $R$로 바꿔 놓고 PMOS는 꺼져 있다고 가정합니다. 출력에 연결된 capacitance는 모두 합쳐서 $C$라고 하겠습니다. 출력 전압이 $v$일 때 방전 전류는 $v/R$이고, capacitor에 남은 전하량은 $Cv$입니다. 전류가 밖으로 흘러나가는 만큼 전하량이 **줄어들기** 때문에 식에 마이너스 부호가 붙습니다.

$$
C\frac{dv}{dt}=-\frac{v}{R},
\qquad v(0)=V_{DD}.
$$

전압이 절반으로 내려가면 전류도 절반으로 줄어듭니다. 처음의 전류가 그대로 흐른다고 계산하면 실제보다 일찍 절반에 도달하겠죠. 미분방정식과 초기 조건을 모두 만족하는 해는 $v(t)=V_{DD}\exp[-t/(RC)]$입니다. 전압이 절반일 때 지수함수의 값이 $1/2$이므로 $t_{50}=RC\ln 2$가 됩니다. 충전할 때는 전원 전압까지 얼마나 남았는지, 즉 $V_{DD}-v$를 구하면 됩니다. 이때는 PMOS의 저항을 씁니다.

{% include dtco/diagram.html unit="05" panel="2" %}

$R=2$ kΩ, $C=5$ fF이면 time constant는 $10$ ps입니다. 전압이 절반이 되는 시점은 $6.93$ ps로, $10$ ps보다 이릅니다. 저항은 그대로 두고 전체 capacitance만 두 배로 늘리면 $13.86$ ps가 걸립니다. 지금은 입력이 순간적으로 바뀐다고 가정했습니다. 입력이 서서히 바뀌면 두 소자가 동시에 켜질 수도 있습니다. 이때 propagation delay는 **입력이** 전원 전압의 절반을 지나는 시점부터 출력이 같은 전압을 지날 때까지 잽니다.

두 번째 inverter에서 스위치를 모두 떼어 내더라도 출력에 연결된 두 drain의 capacitance는 남습니다. 기준 크기의 inverter에서 이 둘을 합친 값을 $C_p$라고 합시다. 떼어 낸 스위치의 input capacitance를 모두 더한 값이 외부 load $C_L$입니다. Inverter의 크기가 $s$배가 되면 충방전해야 하는 capacitance는 $C_L$과 $sC_p$의 합이 되고, effective resistance는 원래 값의 $1/s$이 됩니다.

$$
t_{50}\approx(\ln 2)\frac{R_0}{s}(C_L+sC_p).
$$

아직 delay가 몇 ps인지 몰라도 세 후보의 속도를 비교할 수 있습니다. $\tau=(\ln 2)R_0C_0$를 시간의 단위로 정하고 양변을 이 값으로 나누면 다음과 같습니다.

$$
d=\frac{t_{50}}{\tau}\approx
\underbrace{\frac{C_L}{sC_0}}_{h}
+\underbrace{\frac{C_p}{C_0}}_{p}.
$$

**Electrical effort** $h$는 외부 load의 capacitance를 구동하는 gate의 input capacitance로 나눈 값입니다. 외부 load를 모두 빼도 남는 항이 **parasitic delay** $p$입니다. 폭을 두 배로 늘리면 저항은 절반이 되지만 소자 자체의 diffusion capacitance도 두 배가 되기 때문입니다.

**Fan-out**은 출력에 연결된 입력이 몇 개인지를 뜻하기도 합니다. 이 개수만으로는 $h$를 알기 어렵습니다. 예를 들어 inverter가 자신과 똑같은 inverter 네 개를 구동하는 FO4 실험에서 배선의 capacitance를 무시하면 $h=4$입니다. 네 배 크기의 inverter 하나만 연결해도 $h=4$가 됩니다. 두 회로의 배선 길이나 입력 파형까지 같을 이유는 없습니다. [FO4 benchmark](https://pages.hmc.edu/harris/research/FO4.pdf)에서는 비교 조건을 맞추기 위해 측정 대상 inverter에 어떤 회로로 입력을 줄지도 정합니다.

### 마지막 inverter는 얼마나 키워야 할까?

모든 스위치의 input capacitance를 더하면 $64C_0$라고 합시다. 스위치 개수가 아니라 capacitance의 합을 정한 겁니다. 두 배선 자체의 capacitance는 무시하고 중간에 다른 회로로 갈라지는 배선은 없다고 가정합니다. 두 단계 모두 $p=1$로 둡니다. 각 inverter에서 두 drain의 capacitance를 더하면 그 inverter의 input capacitance와 같다는 뜻입니다.

첫 번째 inverter의 외부 load는 두 번째 inverter의 input capacitance인 $sC_0$입니다. 이를 첫 번째 inverter의 input capacitance로 나누면 $h_1=s$입니다. 두 번째 inverter의 외부 load는 스위치 쪽에 있으므로 $h_2=64/s$가 됩니다.

입력, 중간 배선, 출력 순서로 전압이 전원 전압의 절반을 지나는 시각을 기록해 봅시다. 첫 단계의 delay를 잴 때는 중간 배선에서 측정을 끝내고, 두 번째 단계에서는 바로 그 시각부터 다시 시간을 잽니다. 따라서 두 delay를 더하면 입력부터 출력까지 걸린 시간이 정확히 나옵니다.

근사가 필요한 건 각 단계의 delay를 계산할 때입니다. 여기서는 각 inverter의 입력 전압이 중간값을 지나는 순간에 한꺼번에 바뀐다고 가정합니다. 실제로는 입력 전압이 정해진 구간을 지나는 데 시간이 걸립니다. 이 시간을 **slew**라고 합니다. 지금은 slew에 따라 다음 단계의 delay가 달라지는 효과는 무시합니다. 일단 충전할 때와 방전할 때의 effective resistance도 같다고 두면 $\tau$를 단위로 나타낸 전체 delay는 다음과 같습니다.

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

아래에서 load를 $64$로 놓고 세 크기를 차례로 선택해 보세요. 두 번째 inverter를 키울수록 첫 단계는 느려지고 두 번째 단계는 빨라집니다. 그래프 위의 점을 따라가며 전체 delay가 어떻게 바뀌는지 보세요. 이제 load를 $16$으로 줄이면 두 번째 단계만 빨라집니다. 어느 크기에서 두 단계의 delay가 같아질까요? 이번에는 $s=4$일 때입니다. 스위치 쪽 load가 작아서 두 번째 inverter를 더 키워도 절약되는 시간이 얼마 안 됩니다.

원래 load에서 가장 빠른 buffer의 delay는 $18\tau$입니다. 이 정도면 시간 조건을 만족할까요? $\tau=5$ ps라면 세 후보가 다 통과하지만 $\tau=6$ ps라면 가운데 크기만 통과합니다. 이제 $\tau$가 몇 ps인지 측정할 방법이 필요합니다. 충전과 방전에 걸리는 시간이 정말 같은지도 확인해야 합니다.

{% include dtco/experiment.html lab="05" %}

<details markdown="1">
<summary>크기를 등비수열로 정하면 왜 delay가 가장 짧을까?</summary>

$N$개의 inverter를 차례로 연결하고 크기를 $s_1=1,\ldots,s_N$으로 표시합니다. 마지막 load도 크기로 환산해 $s_{N+1}=H=C_L/C_0$로 둡니다. 이웃한 두 단계의 크기 비율 $h_i=s_{i+1}/s_i$를 모두 곱하면 중간 단계의 크기는 분모와 분자에서 약분되고 $H$만 남습니다. 곱이 일정할 때는 각 항이 같아야 합이 가장 작습니다. 산술평균과 기하평균의 관계를 적용하면 다음 식을 얻습니다.

$$
D_{\min}(N)=N\left(p+H^{1/N}\right).
$$

$H=64$일 때 inverter 하나로 구동하면 $65$만큼 걸립니다. 크기가 $1,4,16$인 inverter 세 개를 쓰면 $15$로 줄어듭니다. 두 경우 모두 출력은 입력을 반전한 값입니다. 다섯 개를 쓰면 크기를 최적으로 정해도 약 $16.49$가 됩니다. 단계가 늘수록 각 단계의 electrical effort는 줄지만 그때마다 parasitic delay가 추가되기 때문입니다. 입력과 출력의 논리값이 같아야 한다면 짝수 개를 쓰는 경우끼리 비교해야 합니다.

중간 배선에 capacitance가 있으면 다음 gate의 크기와 무관한 load가 추가됩니다. 배선이 갈라지면 경로 밖의 gate도 함께 구동해야 합니다. 이때는 각 단계의 electrical effort를 곱해도 앞에서처럼 간단히 약분되지 않습니다.

</details>

### Reset 기능을 추가하면 앞단의 load도 달라질까?

Reset 중에는 enable 신호가 들어와도 스위치를 켜지 않으려면 어떻게 해야 할까요? Enable 신호와 동작을 허용할지 알려 주는 신호를 함께 받아 처리하면 됩니다. 두 입력을 $A$와 $B$, high를 $1$, low를 $0$으로 표시합시다. AND는 둘 다 high일 때만, OR는 둘 중 하나라도 high일 때 출력이 high입니다. 각각의 출력을 뒤집으면 NAND와 NOR가 됩니다. [Static CMOS](https://computationstructures.org/lectures/cmos/cmos.html)에서는 전류가 흐를 수 있는 경로를 따라가 보면 어떤 연산을 하는 회로인지 알 수 있습니다.

{% include dtco/diagram.html unit="05" panel="3" %}

$A=1$, $B=0$을 넣고 두 회로를 비교해 보세요. NAND에서는 NB가 꺼져 있어 직렬로 연결된 방전 경로로는 전류가 흐르지 못합니다. PB만 켜져도 출력이 전원에 연결됩니다. 반면 NOR에서는 NA 하나만 켜져도 출력이 ground에 연결되고, PA가 꺼져 있어서 전원 쪽에서는 충전할 수 없습니다. **똑같은 입력 전압**을 걸었는데 출력은 정반대입니다.

이번에는 $B=1$로 고정하고 $A$만 바꿔 봅시다. NAND는 inverter처럼 동작합니다. NOR도 입력 A를 충방전해야 하지만 출력은 계속 low입니다. NOR에서 A가 바뀐 뒤 출력이 바뀔 때까지 시간을 재려면 $B=0$으로 고정해야 합니다.

Reset 중에는 B가 low가 되도록 하고 **첫 번째** inverter를 NAND로 바꿔 봅시다. NAND 뒤에 inverter가 있으니 전체 회로는 AND가 됩니다. Enable과 동작을 허용하는 신호가 모두 high여야 스위치가 켜집니다. Reset 중에는 출력이 바뀌지 않아 delay를 잴 수 없습니다. Reset을 해제하면 논리 동작은 원래대로 돌아오는데, delay까지 같을까요?

Logic gate의 입력 단자 수를 **fan-in**이라고 합니다. NAND와 NOR는 fan-in이 같습니다. 하지만 입력 A에 연결된 capacitance를 비교하려면 입력 단자 수보다 그 입력에 연결된 transistor의 폭을 봐야 합니다.

PMOS의 폭이 NMOS의 두 배일 때 구동 능력이 같다고 합시다. 충전할 때와 방전할 때 각각 전류가 가장 적게 흐르는 조건에서 기준 inverter와 구동 능력을 맞춰 봅시다. NAND에서는 PMOS 하나만으로 출력을 충전할 수 있어야 하니 각 PMOS의 폭은 그대로 둡니다. 반면 방전 경로에는 NMOS가 두 개 직렬로 연결됩니다. 각각 폭을 두 배로 늘려야 두 저항의 합이 기준 NMOS 하나의 저항과 같아집니다. 입력 하나에 연결된 transistor의 폭을 더하면 NAND는 $2+2=4$, inverter는 $1+2=3$입니다. NOR에서는 NMOS 하나로도 방전할 수 있도록 NMOS의 폭은 그대로 둡니다. 직렬로 연결된 PMOS 각각의 폭이 기준 NMOS의 네 배여야 하므로 합이 $1+4=5$가 됩니다.

**출력 구동 능력을 맞춘 상태에서** 기준 inverter에 비해 input capacitance가 몇 배인지를 **logical effort** $g$라고 합니다. 각 입력의 capacitance가 그 입력에 연결된 transistor의 폭의 합에 비례한다고 보면 NAND는 $g=4/3$, NOR는 $5/3$입니다. [Harris의 logical effort model](https://pages.hmc.edu/harris/class/e158/10/lect6.pdf)에서는 gate delay를 $d=gh+p$로 씁니다. 해당 gate와 구동 능력이 같은 inverter의 input capacitance는 그 gate의 $1/g$배면 충분하기 때문입니다. $p$ 역시 gate마다 다릅니다.

여기서 처음에 정했던 조건이 문제가 됩니다. 첫 번째 inverter와 구동 능력이 같은 NAND를 연결하면 제어 회로가 감당할 수 있는 load를 넘습니다. 입력 하나에 연결되는 transistor의 폭을 합해서 넷이던 걸 셋으로 줄이려면 모든 소자의 폭을 $3/4$로 줄여야 합니다. 그러면 NAND 내부에서 추가로 충방전할 capacitance를 빼고 보더라도 effective resistance가 $4/3$배가 됩니다. 논리 동작이 같다고 기존 delay 계산을 그대로 쓸 수는 없습니다.

<details markdown="1">
<summary>Transistor를 직렬로 연결하거나 논리식을 조합하면 무엇이 달라질까?</summary>

Boolean 식에서 두 문자를 붙여 쓰면 AND, 더하기 기호는 OR, 윗줄은 논리값의 반전을 뜻합니다. 그래서 이 표기법으로는 $1+1=1$입니다.

출력이 $\overline{AB+C}$인 AND-OR-invert gate를 생각해 봅시다. $A,B$가 제어하는 NMOS 두 개를 직렬로 연결한 다음, 그 양 끝에 $C$가 제어하는 NMOS 하나를 병렬로 연결합니다. PMOS 쪽은 반대로 $A,B$를 병렬로 연결하고 여기에 $C$를 직렬로 연결합니다. OR-AND-invert 함수 $\overline{(A+B)C}$에서는 묶이는 순서가 바뀝니다. 같은 gate 안에서도 입력에 따라 logical effort가 달라질 수 있습니다.

직렬로 연결된 transistor 두 개가 모두 켜져 있어도 저항 두 개를 직렬로 연결한 것과는 다릅니다. 두 소자 사이의 node에 전하가 쌓이고 그 전압에 따라 각 소자의 bias가 달라집니다. 어느 입력이 마지막에 바뀌느냐에 따라 delay도 달라질 수 있습니다. 그래서 timing library에는 입력별로 출력까지의 delay가 따로 있습니다.

</details>

<details markdown="1">
<summary>Inverter의 개수도 바꿀 수 있다면?</summary>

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

</details>

**설계 문제.** 입력과 출력의 논리값이 같은 두 단계 회로를 만듭니다. 사용할 수 있는 inverter 크기는 $1,2,4,8,16$이고 첫 번째 inverter는 기준 크기로 고정합니다. 맨 끝의 load가 $36C_0$라면 두 번째 inverter는 어떤 크기를 고르면 될까요? 첫 번째 inverter가 구동할 수 있는 load가 최대 $5C_0$라면 답이 달라질까요?

<details markdown="1">
<summary>계산으로 구한 최적값 양쪽의 크기를 비교해 보세요</summary>

크기를 자유롭게 고를 수 있다면 최적값은 $\sqrt{36}=6$입니다. 그 양쪽에서 실제로 쓸 수 있는 크기를 대입하면 $D(4)=15$, $D(8)=14.5$입니다. 따라서 여덟 배 크기가 유리합니다. 다만 첫 번째 inverter에 load 제한이 있다면 네 배 크기가 허용 범위에서 가장 크고 가장 빠릅니다. 최적값을 가까운 크기로 반올림하기 전에 앞단의 load 제한부터 확인해야 합니다.

</details>

이제 reset 기능이 없는 원래 회로로 돌아갑시다. 두 inverter의 delay를 더했을 때 어느 크기가 가장 빠른지는 알았습니다. 켤 때와 끌 때 모두 $120$ ps 안에 신호가 전달되는지 확인하려면 기준 크기의 inverter로 어떤 실험을 해 보면 좋을까요?

## Ring oscillator로 delay 측정하기
{: #unit-06 }

Inverter 하나의 delay가 $10$ ps 정도라면 입력과 출력에서 거의 동시에 나타나는 두 edge를 구분해서 시간을 재야 합니다. 같은 동작을 여러 번 반복해 그동안 걸린 시간을 한꺼번에 재면 어떨까요? 홀수 개의 inverter를 고리 모양으로 연결하면 외부에서 신호를 계속 넣지 않아도 회로가 스스로 이 동작을 반복할 수 있습니다. 이 회로가 **ring oscillator**입니다.

발진 주기가 일정해지면 한 node에서 정해진 시간 동안 rising edge가 몇 번 나타나는지 셉니다. 이 횟수를 측정 시간으로 나누면 주파수를 알 수 있습니다. 그런데 counter를 그 node에 직접 연결하면 load가 늘어 주파수 자체가 달라집니다. 그림처럼 중간에 buffer를 넣어 counter를 구동하면 ring에는 buffer의 입력만큼만 load가 추가됩니다. 주파수가 너무 높아 counter가 따라가지 못할 때는 정해진 주기 수마다 pulse를 하나씩 내보내는 **frequency divider**를 이용합니다.

{% include dtco/diagram.html unit="06" %}

### 어느 edge부터 어느 edge까지 재야 할까?

모든 배선에 high와 low 중 하나를 표시해 봅시다. Inverter의 양쪽은 서로 달라야 합니다. 그런데 A를 high로 두고 inverter를 지날 때마다 논리값을 뒤집다 보면 홀수 번 만에 다시 A로 돌아와서는 low라고 써야 합니다. 모든 node가 high 아니면 low로 유지되는 상태는 불가능합니다. 다만 각 node가 중간 전압에 머물 가능성까지 배제한 건 아닙니다. 일단은 이미 발진하고 있는 ring에서 시간을 재는 상황부터 생각해 봅시다.

실제로는 각 inverter에 delay가 있습니다. 회로가 일정한 주기로 발진하는 상태에서 **한 번의 신호 변화가 어떻게 전달되는지** 따라가 봅시다. Node A에서 전압이 올라가면 다음 출력은 내려가고 그다음 출력은 올라갑니다. 한 바퀴 돌아 A에 도착하면 이번엔 전압이 내려갑니다. A의 전압이 다시 올라가려면 한 바퀴를 더 돌아야 합니다.

$t_{pHL}$는 **출력이 high에서 low로 바뀔 때의 delay**, $t_{pLH}$는 출력이 low에서 high로 바뀔 때의 delay입니다. 각각 입력이 전원 전압의 절반을 지나는 시점부터 출력이 같은 전압을 지나는 시점까지 잽니다. 한 주기 동안 각 inverter의 출력은 한 번씩 올라가고 한 번씩 내려갑니다. Ring을 구성하는 inverter의 수를 N이라고 합시다. 각 단계가 동일하다면 다음 관계가 성립합니다.

$$
\begin{aligned}
T&=N(t_{pHL}+t_{pLH})\\
&=2Nt_d,\\
f_{\rm RO}&=1/T,
\end{aligned}
$$

여기서 $t_d$는 발진 중인 ring에서 두 delay를 평균한 값입니다. 단계마다 다르다면 각 단계의 두 delay를 모두 더하면 됩니다. [Ring oscillator의 주파수로 구한 delay](https://sums.gatech.edu/articles/TestRing)는 평균값입니다. 어느 쪽 edge가 더 느린지는 주파수만으로 알 수 없습니다.

일단 측정 회로가 추가하는 load는 무시합니다. 예를 들어 $N=5$이고 출력이 내려갈 때는 $8$ ps, 올라갈 때는 $12$ ps가 걸린다고 합시다. A의 rising edge부터 한 바퀴 도는 동안 출력이 세 번 내려가고 두 번 올라가므로 $48$ ps가 걸립니다. 그다음 한 바퀴는 $52$ ps가 걸립니다. 따라서 주기는 $100$ ps, 주파수는 $10$ GHz입니다. 한 주기 동안 rising edge와 falling edge의 개수가 같아도 high인 시간과 low인 시간이 같은 건 아닙니다.

{% include dtco/diagram.html unit="06" panel="2" %}

그림의 시간축에서 A와 B의 변화를 비교해 보세요. B의 전압이 처음 **내려가는** 시점은 $8$ ps입니다. 그런데 A에서 전압이 올라간 뒤 B에서 처음 전압이 **올라가는** 시점은 $60$ ps입니다. A에서 $48$ ps에 전압이 내려가야 B에서 전압이 올라가기 때문입니다. A의 rising edge로 B에 생긴 변화는 falling edge입니다. Rising edge끼리 시간을 재면 이 inverter의 delay를 구할 수 없습니다.

대신 rising edge끼리 비교하면 한 주기 안에서 두 신호가 얼마나 어긋나 있는지 알 수 있습니다. 한 주기를 원 한 바퀴, 즉 $360^\circ$로 보면 B의 rising edge는 A보다 $360^\circ\times60/100=216^\circ$ 늦게 나타납니다. 이렇게 특정 시점을 기준으로 두 신호의 **phase**를 비교할 수 있습니다. 두 신호의 pulse 폭이 다르면 어느 edge를 기준으로 삼느냐에 따라 결과도 달라질 수 있습니다.

스위치 구동 회로를 설계하려면 주파수 외에 한 가지를 더 기록해 두는 게 좋습니다. 한 주기 중 high인 시간의 비율을 **duty cycle**이라고 합니다. A에서는 $48\%$입니다. 주기로는 두 delay의 **합**을 구할 수 있습니다. 그렇다면 high인 시간에서 low인 시간을 빼면 무엇이 남을까요? 모든 단계의 특성이 같고 신호 변화가 하나만 순환하는 경우, 두 구간에서 같은 방향으로 전압이 바뀌는 데 걸린 시간은 서로 상쇄됩니다. 결국 **falling delay에서 rising delay를 뺀 값**이 남습니다. 주파수만으로 알 수 없던 두 delay의 차이까지 구한 셈입니다.

### NMOS 전류를 늘려도 주파수가 그대로일 수 있는 이유

충방전해야 하는 전하량과 PMOS의 특성은 그대로 두고 NMOS의 방전 전류만 $25\%$ 늘려 봅시다. 전류가 일정하다고 근사하면 출력이 내려갈 때의 delay만 $8/1.25=6.4$ ps로 줄어듭니다. 주기는 $92$ ps, 주파수는 약 $10.87$ GHz가 됩니다. 여기서 출력이 올라갈 때와 내려갈 때 **모두** 충방전해야 하는 load가 $10\%$ 커지면 주기는 $101.2$ ps가 됩니다. NMOS의 전류는 늘었지만 주파수는 오히려 처음보다 낮아졌습니다.

먼저 기준값에서 NMOS의 구동 능력만 높여 보세요. 한 주기가 끝나는 시점이 왼쪽으로 옮겨 갑니다. 세 번째 버튼을 누르면 구동 능력이 늘어난 비율만큼 load도 커집니다. 한 주기가 끝나는 시점이 왜 처음보다 **더 늦어질까요?** 출력이 내려가는 데 걸리는 시간은 처음과 같아졌지만 올라갈 때는 PMOS가 같은 전류로 더 큰 load를 충전해야 하기 때문입니다.

이제 구동 능력은 높인 채 load만 조절해서 주기를 처음과 비슷하게 맞춰 보세요. A가 high인 시간까지 원래대로 돌아왔나요? 아래 파형에서는 출력이 바뀌는 시점만 표시하고 그 사이의 전압 변화는 계단 모양으로 단순화했습니다.

{% include dtco/experiment.html lab="06" %}

실제로 NMOS의 폭을 바꾸면 다음 단계의 input slew도 달라집니다. 두 transistor가 동시에 켜지는 동안 PMOS가 공급하는 전류도 달라질 수 있습니다. 여기서는 전하량이 늘어나는 효과만 따로 볼 수 있도록 구동 능력과 load를 독립적으로 조절합니다.

예를 들어 구동 능력을 $1.25$배로 높였을 때 원래 주기를 정확히 맞추려면 load를 $100/92\approx1.087$배로 늘려야 합니다. 가장 가까운 값인 $1.09$배로 설정하면 주기는 $100.28$ ps가 됩니다. 그런데 high인 시간은 $(3\times6.4+2\times12)\times1.09=47.088$ ps입니다. 주기는 거의 원래대로 돌아왔는데 high인 시간은 여전히 짧습니다.

### 맨 처음에는 어떻게 발진할까?

주기를 구할 때는 A에서 전압이 올라가는 순간부터 시간을 쟀습니다. 그런데 애초에 그 전압이 왜 올라갔을까요? 완전히 같은 inverter로 만든 ring이라면 모든 node가 똑같은 중간 전압에 머물 수도 있습니다. 이때 각 inverter의 PMOS와 NMOS에는 같은 크기의 전류가 흐르고, 출력 전압이 바로 다음 inverter가 그 상태를 유지하는 데 필요한 입력 전압과 같습니다.

한 node의 전압이 살짝 올라가면 다음 inverter의 출력 전압은 내려갑니다. 이런 변화가 ring을 한 바퀴 돌고 나면 처음보다 작아질까요, 더 커질까요?

이번에는 똑같은 inverter **세 개**로 만든 ring에서 진동 성분만 따로 살펴봅시다. 처음에 한 node의 전압은 평형값보다 $1$ mV 높게, 나머지 두 node의 전압은 평형값보다 각각 $0.5$ mV 낮게 둡니다. 이렇게 시작하면 아래의 선형 모델에서는 세 전압의 평균이 계속 평형값에 머뭅니다.

{% include dtco/diagram.html unit="06" panel="3" %}

처음에 전압을 올린 node에서 두 파형을 비교해 보세요. 두 경우 모두 나머지 조건은 그대로 두고 평형점 부근에서 inverter의 입출력 곡선이 얼마나 가파른지만 바꿨습니다. 이때 기울기의 절댓값을 $A$라고 하면, $A=1.8$일 때는 진동이 잦아들고 $A=2.2$일 때는 오히려 진폭이 커집니다. 외부에서 clock을 공급하지 않아도 진동에 필요한 에너지는 전원에서 받습니다.

<details markdown="1">
<summary>작은 진동의 진폭이 커지는 조건은?</summary>

$V_{\rm out}=V_{\rm in}$인 평형점에서 입출력 곡선의 기울기는 $-A$입니다. 평형값을 기준으로 입력과 출력이 각각 $x$, $y$만큼 변했다고 하고, 세 inverter의 동작을 각각 하나의 time constant $\tau$로 근사합니다.

$$
\tau\,\frac{dy}{dt}+y=-Ax.
$$

입력을 바꾼 뒤 그대로 두면 출력의 변화량은 시간에 따라 지수함수 형태로 $-Ax$에 가까워집니다. 이제 ring 안에서 작은 전압 변화가 어떻게 전달되는지 알아보기 위해 변화량이 $e^{st}$에 비례한다고 놓습니다. 그러면 시간에 대해 미분하는 대신 $s$를 곱하면 됩니다. 실수부는 진폭이 커질지 작아질지를, 허수부는 각주파수를 정합니다.

이 지수함수 형태의 해에서 한 단계의 입력에 대한 출력의 복소 진폭 비는 $-A/(1+s\tau)$입니다. 세 단계를 모두 거치면 처음 node의 진폭과 같아야 하므로 이 비율을 세 번 곱하면 원래 진폭이 그대로 남아야 합니다.

$$
(1+s\tau)^3=-A^3.
$$

세제곱해서 $-1$이 되는 수는 $-1$과 $(1\pm i\sqrt{3})/2$입니다. 첫 번째 값을 대입하면 $s=-(1+A)/\tau$입니다. 세 node의 전압이 똑같이 변하다가 평형값으로 돌아오는 경우죠.

왜 그래프에는 이 성분이 없을까요? 세 inverter의 식을 더해 보면 됩니다. 한 inverter의 출력이 다음 inverter의 입력이므로 세 node의 전압 변화량을 평균한 값 $m$은 $\tau\,dm/dt=-(1+A)m$을 만족합니다. 앞에서 정한 초기 조건에서는 $m(0)=0$이므로 평균은 계속 영입니다. 처음에 한 node의 전압만 바꿨다면 이 성분도 나타났다가 서서히 사라집니다.

나머지 두 복소수 해를 조합하면 진동 성분이 나옵니다. 앞에서 정한 초기 조건을 대입하고 시간을 $u=t/\tau$로 나타내면 첫 번째 node의 전압 변화는 다음과 같습니다.

$$
\frac{y(t)}{y(0)}
=e^{(A/2-1)u}\cos\!\left(\tfrac{\sqrt{3}Au}{2}\right).
$$

$A>2$이면 진폭이 커집니다. 이 [single-pole model](https://people.engr.tamu.edu/spalermo/ecen689/lecture28_ee689_vcos.pdf)은 평형점 부근에서만 쓸 수 있습니다. 진폭이 커지면 입출력 곡선의 기울기도 달라지므로 선형 근사만으로는 최종 파형을 예측할 수 없습니다.

</details>

진폭이 커질 수 있는 조건을 갖춰도 처음에 작은 변화가 있어야 발진이 시작됩니다. 실제 회로에서는 잡음만으로도 충분할 수 있습니다. 반면 잡음이 없는 simulation에서 모든 node가 정확히 평형 전압에 놓여 있다면, 불안정한 평형이라도 외부에서 변화를 주기 전까지 그대로 유지될 수 있습니다.

### Ring의 측정값으로 스위치가 켜지는 시간 구하기

스위치를 구동하는 buffer에도 inverter가 두 개 들어갑니다. 각 단의 조건이 ring과 같다면 ring에서 잰 한 단계의 평균 delay를 두 배 하면 되겠지요. 그런데 이 시간에는 inverter가 자기 출력에 연결된 load를 충전하거나 방전하는 시간도 포함됩니다. Ring 안의 inverter는 무엇을 구동하고 있었을까요?

Unloaded는 각 단계에 load를 *일부러 더 달지 않았다*는 뜻입니다. 다음 단계의 입력과 연결 배선, driver 자체의 output capacitance는 여전히 충방전해야 합니다. 측정용 buffer를 달면 그 input capacitance도 추가됩니다. Ring이 짧을수록 이 load 하나가 역산한 평균 delay에 미치는 영향이 클 수 있습니다.

{% include dtco/diagram.html unit="06" panel="4" %}

다음 gate가 지금 신호를 보내는 gate와 같은 종류이고 크기도 같다면 입력 하나만 연결한 경우를 **FO1**이라고 합니다. Fan-out이 하나라는 뜻입니다. 일부러 load를 더 달지 않은 unloaded ring도 FO1일 수 있습니다. 이때도 실제로 충전하고 방전하는 capacitance는 입력 하나의 값보다 큽니다. Effective drive current가 같은 두 ring도 배선이나 출력 단자 자체의 capacitance가 다르면 주파수가 달라질 수 있습니다.

각 node에 다음 단계와 동일한 입력을 세 개씩 추가하면 원래 연결된 입력까지 합쳐 네 개를 구동하는 실험이 됩니다. 이때 input slew는 ring의 동작에 따라 결정됩니다. 반면 별도의 [FO4 inverter benchmark](https://pages.hmc.edu/harris/research/FO4.pdf)에서는 측정할 inverter 앞뒤에 어떤 회로를 연결할지 직접 정할 수 있습니다. 두 실험 모두 inverter로만 속도를 잽니다. 직렬로 연결된 transistor가 있는 NAND와 긴 배선을 거치는 신호도 같은 비율로 빨라지리라는 보장은 없습니다.

다시 다섯 단계 ring을 생각해 봅시다. 모든 단계가 FO1이고 배선과 측정 회로의 capacitance는 무시할 수 있다고 가정합니다. 스위치 구동 회로와 같은 기준 inverter를 쓰고, 전압과 온도도 맞춥니다. 앞에서처럼 $p=1$이라면 각 단계는 다음 inverter의 입력과 자기 출력의 drain을 충방전해야 합니다. 둘의 capacitance가 같으니 한 단계의 delay는 시간 단위의 **두 배**입니다.

주파수가 $10$ GHz이면 단계당 평균 delay는 $10$ ps이므로 시간 단위의 평균값은 $5$ ps입니다. 충전과 방전에 걸리는 시간이 같다고 하면 가장 작은 후보와 가장 큰 후보는 $22\times5=110$ ps, 중간 크기는 $18\times5=90$ ps가 나옵니다. 이렇게 보면 세 후보 모두 통과합니다. 그런데 duty cycle을 보면 충전과 방전에 걸리는 시간이 다릅니다. 가장 작은 후보를 예로 들면, 출력이 올라갈 때는 122 ps, 내려갈 때는 98 ps가 걸립니다. 평균값만 보면 한쪽이 제한 시간을 넘긴다는 사실을 놓칩니다.

<details markdown="1">
<summary>주기와 duty cycle로 켤 때와 끌 때의 delay를 따로 계산하기</summary>

입력이 순간적으로 바뀐다는 가정은 유지하되 방전과 충전에 서로 다른 시간 단위를 쓰면 됩니다. Ring에서 출력이 내려가는 데 $8$ ps가 걸렸으니 방전할 때는 $\tau_n=8/2=4$ ps입니다. 올라가는 데는 $12$ ps가 걸렸으니 충전할 때는 $\tau_p=12/2=6$ ps입니다. 여기서는 load가 달라져도 이 두 값을 그대로 쓸 수 있다고 가정합니다. 실제로 잰 건 FO1일 때뿐이니 다른 load에서도 잘 맞는지는 따로 확인해야 합니다.

Enable이 올라가면 중간 배선의 전압은 **내려가고**, 스위치 쪽 배선의 전압은 **올라갑니다**. Enable이 내려가면 반대입니다. 시간을 ps 단위로 계산하면 다음과 같습니다.

$$
\begin{aligned}
t_{\rm on}&=4(1+s)+6(1+64/s),\\
t_{\rm off}&=6(1+s)+4(1+64/s).
\end{aligned}
$$

$s=4$라면 켤 때는 $4\times5+6\times17=122$ ps, 끌 때는 $98$ ps가 걸립니다. 평균은 예상대로 $110$ ps입니다. 하지만 켤 때와 끌 때 각각 지켜야 하는 시간 조건을 평균값으로 판단할 수는 없습니다. $s=16$이면 두 값이 뒤바뀝니다. $s=8$일 때만 양쪽 모두 $90$ ps가 걸립니다.

</details>

두 단계의 load가 크게 다를수록 충전과 방전을 따로 계산하는 게 중요합니다. 가장 작은 후보에서는 스위치 쪽 배선을 충전하는 두 번째 PMOS 때문에 켜는 데 너무 오래 걸립니다. 가장 큰 후보에서는 중간 배선을 충전하는 첫 번째 PMOS 때문에 끄는 데 너무 오래 걸립니다. 이 계산에서 양쪽 조건을 모두 만족하는 건 중간 크기뿐입니다. 다만 기준을 근소하게 넘긴 후보라면 실제 입력 파형과 배선까지 고려해 다시 계산해 볼 만합니다.

<details markdown="1">
<summary>측정용 probe를 연결하면 결과가 얼마나 달라질까?</summary>

```python
def ring_period_ps(fall, rise):
    assert len(fall) == len(rise) and len(fall) % 2 == 1
    return sum(fall) + sum(rise)

# A probe doubles the delay of one stage, not of all five.
for extra in (1, 2):
    period = ring_period_ps([8]*4 + [8*extra], [12]*4 + [12*extra])
    print(period, "ps;", 1000/period, "GHz;", period/10, "ps per edge")
assert ring_period_ps([8]*5, [12]*5) == 100
```

위 코드에서는 probe가 연결된 한 단계의 delay만 두 배로 늘렸습니다. 주기는 $8+12$ ps만큼 늘어나 $120$ ps가 됩니다. 열 번의 전환에 걸린 시간이니 한 번에 평균 $12$ ps가 걸린 셈입니다. 하지만 실제로는 다섯 단계 중 네 단계의 속도는 그대로입니다.

</details>

<details markdown="1">
<summary>Counter에 표시된 값으로 gate delay 계산하기</summary>

Ring이 $100$주기를 돌 때마다 한 번씩 pulse를 내보내는 frequency divider를 연결했다고 합시다. Pulse를 $100$번 셌고 측정 시간이 $1$ µs였다면 그동안 ring은 $10\,000$주기를 돌았으므로 주파수는 $10$ GHz입니다. 다섯 단계라면 단계당 평균 delay는 $1/(2Nf_{\rm RO})=10$ ps입니다. 이때 pulse 하나를 더 세거나 덜 세면 주파수 계산값이 $1\%$ 달라집니다. 측정 시간을 늘리면 pulse 하나가 결과에 미치는 영향은 줄어들지만 A에 추가된 capacitance의 영향은 그대로 남습니다.

</details>

### Simulation에서도 ring이 스스로 발진할까?

지금까지는 출력이 바뀌는 데 걸리는 시간을 미리 정해 놓고 주기를 구했습니다. **SPICE** 같은 회로 simulator에는 대신 소자들이 어떻게 연결돼 있는지, transistor에 어떤 식을 쓸지를 알려 줍니다. 시간에 따라 각 node의 전압이 어떻게 변하는지 계산하고 나면 실제로 신호를 측정할 때처럼 파형에서 주기를 읽을 수 있습니다.

이번 실험에는 inverter 세 개를 연결한 별도의 ring을 씁니다. NMOS와 PMOS의 구동 능력을 같게 맞추고, long-channel MOSFET의 동작을 단순화한 Level 1 model을 사용합니다. 각 출력에는 같은 크기의 capacitor를 달았습니다. Inverter 한 곳에서만 입력과 출력이 모두 high가 되도록 초기 전압을 정하면 외부에서 clock을 넣지 않아도 그 inverter가 출력을 방전하기 시작합니다.

<details markdown="1">
<summary>ngspice에서 세 단계 ring 실행하기</summary>

```spice
DTCO three-stage ring
.temp 27
Vdd vdd 0 0.8
.model NM nmos level=1 vto=0.25 kp=200u lambda=0.05
.model PM pmos level=1 vto=-0.25 kp=100u lambda=0.05
.subckt inv in out vdd
Mn out in 0 0 NM W=1u L=0.2u
Mp out in vdd vdd PM W=2u L=0.2u
Cload out 0 5f
.ends inv
X1 c a vdd inv
X2 a b vdd inv
X3 b c vdd inv
.ic v(a)=0.8 v(b)=0 v(c)=0.8
.tran 0.1p 6n 0 0.1p uic
.measure tran ten trig v(a) val=0.4 rise=5 targ v(a) val=0.4 rise=15
.end
```

이렇게 회로 연결을 적은 파일을 **netlist**라고 합니다. `.subckt`와 `.ends` 사이에서 inverter 하나를 정의합니다. `X`로 시작하는 줄마다 이 회로를 하나씩 쓰는데, 입력과 출력, 전원 순으로 연결할 node를 적습니다. 예를 들어 `X1`은 C를 입력으로 받아 A를 구동합니다. 처음에는 C와 A가 모두 high입니다. 지정한 전압에서 출발할 수 있도록 `uic` 옵션을 써서 DC operating point 계산을 건너뜁니다. A에서 rising edge가 기준 전압을 지나는 5번째 시점부터 15번째 시점까지 재면 처음 몇 주기를 제외한 열 주기에 걸리는 시간을 알 수 있습니다.

</details>

ngspice 47에서 열 주기에 걸린 시간은 $1.49534$ ns(단계당 $5$ fF)와 $2.99067$ ns(단계당 $10$ fF)였습니다. 작은 load에서 최대 time step을 $0.1$ ps에서 $0.05$ ps로 줄여도 표시한 자릿수까지는 결과가 같았습니다.

반올림 오차를 감안하면 주기가 정확히 두 배입니다. 위의 Level 1 model에는 gate oxide, overlap, junction capacitance를 결정하는 parameter를 지정하지 않아 ngspice가 세 성분을 모두 영으로 둡니다. 따라서 각 출력에서 충방전되는 건 따로 연결한 capacitor뿐입니다. 각 단계의 전압을 모은 벡터를 $\mathbf V$, 출력 $i$로 들어오는 순전류를 $I_i$라고 하면 $C\,dV_i/dt=I_i(\mathbf V)$가 성립합니다. 같은 전압에서 흐르는 전류는 그대로이므로 모든 단계의 $C$를 두 배로 늘리면 같은 전압 변화를 거치는 데 두 배의 시간이 걸립니다. 실제 ring에는 소자와 배선의 capacitance도 있어서 외부 load만 두 배로 늘려서는 이런 비율을 기대하기 어렵습니다.

첫 번째 측정값을 열로 나누면 한 주기가 나옵니다. 세 단계의 출력이 한 번씩 올라갔다 내려오므로 한 주기를 다시 여섯으로 나누면 전환 한 번에 평균 $149.534/6\approx24.92$ ps가 걸립니다. Pulse generator로 inverter 하나를 구동한 결과와 비교할 때는 load뿐 아니라 **입력 파형도** 확인해야 합니다. Ring에서는 바로 앞 inverter의 출력이 입력 파형이 되기 때문입니다.

### 어느 쪽 transistor가 더 강해졌을까요?

3단 ring과 별도로 inverter를 하나 더 둡니다. 입력 하나의 capacitance가 $1.25$ fF라고 가정하고, **모든 출력**에 입력 네 개를 합친 만큼의 load를 답니다. FO4 조건에서 capacitance만 반영한 겁니다. Ring에서는 다음 단의 입력 하나와 추가로 연결한 입력 세 개에 해당합니다. 이 모델에서 gate 자체의 입력 capacitance는 0이므로 네 개를 모두 외부 load에 넣습니다. 별도로 둔 inverter의 입력은 올라갈 때도 내려갈 때도 $20$ ps가 걸리게 합니다.

온도는 $27$ °C입니다. 전원 전압은 $0.8$ V, 추가 배선 capacitance는 0, NMOS와 PMOS의 전류 계수는 각각 $200$과 $100$ µA/V²로 놓고 한 번에 한 조건만 바꿉니다. 앞의 두 열은 별도로 둔 inverter의 **출력**이 내려갈 때와 올라갈 때의 delay입니다. 마지막 열은 ngspice 47에서 ring이 열 번 진동하는 데 걸린 시간을 열로 나눈 값입니다.

| 기준에서 바꾼 조건 | 하강 delay (ps) | 상승 delay (ps) | 주기 (ps) |
|:--|--:|--:|--:|
| 없음 | 18.3958 | 18.3958 | 149.534 |
| `rail=0.7` | 22.6428 | 22.6428 | 197.845 |
| `wire=5f` | 31.3532 | 31.3532 | 299.067 |
| `kn=250u` | 15.8026 | 18.3993 | 134.139 |
| `kp=125u` | 18.3993 | 15.8026 | 134.139 |

마지막 두 줄의 **주기는 같습니다**. 그런데 NMOS를 강하게 한 쪽은 출력이 더 빨리 내려가고 PMOS를 강하게 한 쪽은 더 빨리 올라갑니다. 잠시 두 transistor가 함께 켜지기 때문에 반대 방향의 delay도 조금 달라집니다. NMOS의 전류 계수를 $25\%$ 늘리면 단일 inverter의 하강 delay는 약 $14.1\%$ 줄고, ring 주파수는 $149.534/134.139-1\approx11.5\%$ 올라갑니다. 각 단의 delay를 미리 정한 5단 ring에서 주파수가 $8.7\%$ 올라간 것과는 다른 결과입니다.

<details markdown="1">
<summary>두 회로를 함께 실행하고 기준 전압 확인하기</summary>

```spice
DTCO: four input loads on each output
.temp 27
.param rail=0.8 wire=0 kn=200u kp=100u
Vdd vdd 0 {rail}
.model NM nmos level=1 vto=0.25 kp={kn} lambda=0.05
.model PM pmos level=1 vto=-0.25 kp={kp} lambda=0.05
.subckt inv in out vdd
Mn out in 0 0 NM W=1u L=0.2u
Mp out in vdd vdd PM W=2u L=0.2u
Cload out 0 {4*1.25f+wire}
.ends inv
Vin in 0 PULSE(0 {rail} 50p 20p 20p 250p 600p)
Xtest in y vdd inv
X1 c a vdd inv
X2 a b vdd inv
X3 b c vdd inv
.ic v(y)={rail} v(a)={rail} v(b)=0 v(c)={rail}
.tran 0.05p 6n 0 0.05p uic
.measure tran tphl trig v(in) val={rail/2} rise=1 targ v(y) val={rail/2} fall=1
.measure tran tplh trig v(in) val={rail/2} fall=1 targ v(y) val={rail/2} rise=1
.measure tran ten trig v(a) val={rail/2} rise=5 targ v(a) val={rail/2} rise=15
.end
```

`sweep.cir`로 저장한 뒤 `ngspice -b sweep.cir`를 실행합니다. `.param`에서 한 항목만 바꾸고 다음 실험 전에 원래 값으로 되돌리세요. `kn`은 NMOS의 KP, `kp`는 PMOS의 KP입니다. `rail`을 바꾸면 전원 전압, 입력 pulse의 높이, 초기 high 전압이 함께 바뀝니다. 두 회로 모두 전원 전압의 절반을 기준으로 시간을 재므로 $0.7$ V에서는 기준 전압이 $0.35$ V로 내려갑니다. 초 단위의 `ten`에 $10^{12}/10$을 곱하면 한 주기가 몇 ps인지 알 수 있습니다. 두 곳의 `0.05p`를 모두 절반으로 줄여도 inverter의 delay와 ring 주기는 각각 $0.001$ ps 미만으로 달라졌습니다.

</details>

**측정 문제.** 다섯 단계로 만든 ring 두 개의 주파수가 모두 $10$ GHz입니다. 한쪽의 falling delay가 다른 쪽의 두 배일 수도 있을까요? 무엇을 더 측정하면 확인할 수 있을까요?

<details markdown="1">
<summary>주기 외에 high인 시간도 측정해 보세요</summary>

가능합니다. 예를 들어 falling delay와 rising delay가 ps 단위로 각각 $(6,14)$, $(12,8)$이면 둘의 합은 같습니다. 각 단계가 동일하다면 A가 high인 시간에서 low인 시간을 뺀 값은 $t_{pHL}-t_{pLH}$입니다. 첫 바퀴에는 falling edge가 하나 더 많고 다음 바퀴에는 rising edge가 하나 더 많기 때문입니다. 주기에서 두 delay의 합을 구하고 이 차이까지 알면 각각의 delay를 계산할 수 있습니다. 단계마다 load가 다르거나 측정용 buffer가 두 edge에 서로 다른 delay를 더하면 이 방법은 정확하지 않습니다.

</details>

Frequency counter로는 ring에서 신호가 얼마나 자주 바뀌는지 알 수 있습니다. 하지만 주기마다 전원에서 전하를 얼마나 공급하는지는 알 수 없습니다. 스위치 구동 회로로 돌아가 봅시다. 가장 작은 후보와 가장 큰 후보의 평균 delay는 같았습니다. Enable pulse 한 번에 드는 에너지도 같을까요?

## 펄스 하나에 필요한 에너지와 소비 전력
{: #unit-07 }

두 inverter를 같은 전원에 연결하고 그 전원에서 공급하는 에너지를 재 봅시다. Enable 신호를 만드는 제어 회로에는 별도의 전원을 씁니다. 스위치를 켤 때는 마지막 inverter가 전원에서 전하를 받아 스위치 쪽 배선을 충전합니다. 끌 때는 **첫 번째** inverter가 중간 배선을 다시 충전합니다. 마지막 inverter에서만 전류를 재면 이 두 번째 충전에 든 에너지를 놓칩니다.

두 번의 충전 중 한 번만 따로 계산해 봅시다. Inverter 하나가 $5$ fF의 load를 구동하고 전원 전압은 $0.8$ V입니다. 출력이 low에서 high로 올라갔다가 다시 low로 내려오면 capacitor에 저장된 전하량은 처음과 같습니다. 만약 전하가 들어온 길로 그대로 되돌아간다면 전원에서 나간 만큼 전원으로 다시 들어오겠지요. 그런데 inverter는 PMOS를 통해 충전하고 NMOS를 통해 ground로 방전합니다. 전원에 달아 둔 전류계에는 이 중 어느 쪽 전류가 잡힐까요?

{% include dtco/diagram.html unit="07" %}

### 전원에서 공급한 에너지의 절반만 capacitor에 저장되는 이유

전원 전류를 시간에 대해 적분하면 전원이 공급한 전하량이 나옵니다. 에너지를 구하려면 전하가 흐를 때의 전압을 곱하면 됩니다. 즉 $dE=V\,dq$입니다. 익숙한 전력 식 $P=VI$에 $I=dq/dt$를 대입해도 같은 식이 나옵니다. 전압이 일정하면 전류를 먼저 적분한 다음 전압을 곱해도 됩니다. 단위를 환산하면 $1$ fC와 $1$ V의 곱은 $1$ fJ입니다.

입력은 순간적으로 바뀌고 pull-up과 pull-down 경로가 동시에 켜지지 않는다고 합시다. Capacitance가 일정한 외부 load만 충방전하고 소자 내부의 전하량 변화는 무시합니다. 출력이 올라가는 동안 pull-up transistor를 통해 $Q=CV$만큼의 전하가 흐릅니다. 여기서 $V$는 **전원** 전압입니다. 전원이 전하를 공급할 때의 전압은 처음부터 끝까지 같으므로 공급한 에너지는 다음과 같습니다.

$$
E_{\rm supply}=\int_0^{CV} V\,dq=CV^2.
$$

반면 **capacitor** 양단의 전압은 처음에 영입니다. 전하가 $q$만큼 쌓였을 때 양단의 전압은 $q/C$입니다. 전하가 조금씩 늘어날 때마다 그 증가량에 그 순간의 전압을 곱하면 저장되는 에너지를 구할 수 있습니다. 따라서 충전이 끝났을 때 저장된 에너지는 다음과 같습니다.

$$
E_{\rm stored}=\int_0^{CV}\frac{q}{C}\,dq
=\frac{1}{2}CV^2.
$$

두 에너지의 차이는 충전 경로에서 열로 소모됩니다. 출력이 내려갈 때는 전원과 load 사이가 끊어지고 나머지 절반이 방전 경로에서 열로 소모됩니다. 앞의 예에서 전원이 공급한 에너지는 $3.2$ fJ이고 충전할 때와 방전할 때 각각 $1.6$ fJ씩 열로 소모됩니다. Pull-up을 더 빠르게 하면 전류 파형은 바뀌지만 capacitor가 같은 전압까지 충전되면 전류를 시간에 대해 적분한 값은 같습니다.

이 [CMOS 에너지 계산](https://transport.ece.illinois.edu/ECE340S16-Lectures/CMOSInverter-Notes.pdf)은 전원 전압이 일정하고 충전과 방전 과정에서 에너지가 열로 소모되는 일반적인 회로를 가정합니다. Transistor의 저항까지 일정할 필요는 없습니다.

<details markdown="1">
<summary>저항을 줄이면 열로 소모되는 에너지도 줄어들까?</summary>

전하가 없는 capacitor에 저항 $R$을 연결하고 일정한 전압을 걸어 봅시다. 저항에는 전원 전압과 capacitor 전압의 차이만큼 전압이 걸리므로 전류는 $i(t)=(V/R)e^{-t/(RC)}$입니다. 저항에서 열로 소모되는 전력을 적분하면 다음과 같습니다.

$$
\begin{aligned}
E_R&=\int_0^\infty R i^2\,dt\\
&=\frac{V^2}{R}\frac{RC}{2}\\
&=\frac12 CV^2.
\end{aligned}
$$

저항을 절반으로 줄이면 초기 전력은 두 배가 되지만 전력이 줄어드는 데 걸리는 시간은 절반이 됩니다. 결국 발생하는 열은 같습니다. 단, 전원 전압이 일정하고 충전이 끝날 때까지 기다렸을 때의 얘기입니다. 전압이 $v_p<V$까지만 올라간 상태에서 전원을 끊으면 전원이 공급한 에너지는 $VCv_p$이고, 그중 $Cv_p^2/2$만 capacitor에 남습니다. 나머지는 이미 열로 소모됐습니다. 충전이 끝나기 전에 pulse가 끝났다면 전원 전압과 capacitor의 최대 전압을 **구분해서** 계산해야 합니다.

</details>

### 스위치를 한 번 켰다 끄는 데 드는 에너지

다시 두 배선을 함께 봅시다. 앞에서처럼 $p=1$로 두고 $C_0=1$ fF라고 합시다. Delay 계산에 쓴 capacitance는 모두 배선과 ground 사이에 연결한 고정 capacitor로 근사합니다. 두 배선의 전압이 올라가는 시점은 서로 다르지만 스위치를 한 번 켰다 끄는 동안 각각 한 번씩 올라갑니다.

| 배선 | Drain | 다음 입력 | 합계 (fF) |
| --- | ---: | ---: | ---: |
| 중간 | $1$ | $s$ | $1+s$ |
| 스위치 쪽 | $s$ | $64$ | $s+64$ |

전원 전압이 $0.8$ V이면 두 단계에서 pulse 한 번에 쓰는 에너지는 $(65+2s)\times0.8^2$ fJ입니다. 상수항은 첫 번째 inverter의 drain과 스위치 쪽 load를 합한 값입니다. 두 번째 inverter를 키우면 gate와 drain의 capacitance가 모두 늘어서 식에 크기가 **두 번** 들어갑니다. 크기가 작을 때는 스위치 자체를 충전하는 데 대부분의 에너지를 씁니다.

| 크기 | 켤 때 (ps) | 끌 때 (ps) | 에너지 (fJ) |
| ---: | ---: | ---: | ---: |
| $4$ | $122$ | $98$ | $46.72$ |
| $8$ | $90$ | $90$ | $51.84$ |
| $16$ | $98$ | $122$ | $62.08$ |

가장 작은 후보와 가장 큰 후보는 평균 delay가 같습니다. 하지만 가장 큰 후보가 에너지를 $15.36$ fJ 더 씁니다. 저항이 작아져도 스위치를 충전하는 데 드는 에너지는 그대로인데 inverter 자체의 capacitance가 늘어났기 때문입니다. 처음에 정한 대로 켤 때와 끌 때 모두 $120$ ps 이내여야 한다면 중간 크기를 고르면 됩니다.

**조건을 바꿔 봅시다.** 새 제어 회로에서는 켤 때 $125$ ps까지 허용하지만 끌 때는 $100$ ps를 넘으면 안 됩니다. 에너지를 가장 적게 쓰려면 어떤 크기를 고르면 될까요? 두 시간 조건을 서로 바꾸면 답도 바뀔까요?

<details markdown="1">
<summary>시간 조건을 만족하는 후보끼리 에너지 비교하기</summary>

켤 때 시간이 더 걸려도 된다면 가장 작은 후보와 중간 후보가 통과합니다. 작은 쪽을 고르면 pulse마다 $51.84-46.72=5.12$ fJ을 아낄 수 있습니다. 두 조건을 바꾸면 중간 후보와 가장 큰 후보가 통과합니다. 이때는 중간 크기가 에너지도 적게 쓰고 켤 때도 끌 때도 더 빠릅니다. 큰 쪽이 마지막 inverter만 놓고 보면 더 빠르지만 제어 신호가 스위치에 전달되는 시간으로 비교하면 오히려 느립니다.

</details>

### 실제로는 몇 번이나 충전할까?

Pulse 한 번에 드는 에너지를 알아도 얼마나 자주 충전하는지 모르면 평균 전력을 구할 수 없습니다. **Clock**은 일정한 간격으로 반복되는 신호이고 그 한 주기가 cycle입니다. 제어 회로는 매 cycle마다 명령을 내릴 수도 있고 한동안 아무 명령도 내리지 않을 수도 있습니다. 이미 켜져 있는 스위치에 켜라는 명령을 다시 내려도 스위치를 충전할 필요는 없습니다.

한 배선의 논리값을 cycle마다 한 번씩 읽어 봅시다. 네 cycle 동안 초기값을 포함해 $0,1,1,0,1$이 나왔습니다. 값은 세 번 바뀌었지만 전원에서 충전한 횟수는 두 번입니다. 측정 사이에 다른 pulse가 없었다면 rising edge만 세는 기준으로 **activity factor**는 $\alpha_{01}=2/4$입니다.

$f$가 초당 clock cycle 수라면 $\alpha_{01}f$는 초당 충전 횟수입니다. 여러 node가 같은 전원을 쓸 때 load의 충전에 필요한 평균 전력은 다음과 같습니다.

$$
P_{\rm load} = f V^2\sum_i \alpha_{01,i} C_i.
$$

$1$ GHz에서 위와 같은 빈도로 $5$ fF의 node를 충전하면 평균 $1.6$ µW가 필요합니다. 출력이 올라갈 때와 내려갈 때를 **모두** 센 보고서라면 수치를 그대로 대입하면 안 됩니다. 오랜 시간 동안 rising edge와 falling edge가 비슷한 횟수로 나타났다면 전체 toggle 수의 절반 정도가 충전 횟수입니다. 하지만 위의 네 cycle만 보면 절반이 아닙니다. 매번 읽은 값이 같더라도 그 사이에 의도하지 않은 짧은 pulse인 **glitch**가 생기면 충방전 횟수가 늘어납니다.

{% include dtco/diagram.html unit="07" panel="2" %}

예를 들어 OR의 두 입력이 (high, low)에서 (low, high)로 바뀐다면 바뀌기 전에도, 바뀐 뒤에도 출력은 high입니다. 그런데 첫 번째 입력이 먼저 내려가고 두 번째 입력이 뒤늦게 올라가면 잠깐 둘 다 low일 수 있습니다. 이 시간이 충분히 길면 출력이 ground까지 내려갔다가 다시 충전됩니다. 아래쪽 파형이 그런 경우입니다. 여기서는 $1$ ns 간격으로 논리값을 읽습니다. Clock에 맞춰 읽은 값은 하나도 달라지지 않았지만 실제로는 세 번 충전했으니 전원이 공급한 에너지는 $9.6$ fJ입니다. 측정 시간이 $4$ ns이므로 평균 전력은 $2.4$ µW입니다.

Glitch가 없어도 이 구간에서 **전원이 공급한 에너지**와 **열로 소모된 에너지**는 다릅니다. 두 번 충전하는 데 $6.4$ fJ을 썼지만 마지막에 출력이 high이므로 capacitor에 $1.6$ fJ이 남아 있습니다. 따라서 열로 소모된 에너지는 $4.8$ fJ입니다. 맨 처음에 살펴본 pulse처럼 측정 시작과 끝에 capacitor의 충전 상태가 같으면 이 차이가 사라집니다.

<details markdown="1">
<summary>절반의 시간 동안 high인 신호라면 자주 바뀌는 걸까?</summary>

매 cycle마다 바뀌는 신호와 천 cycle 동안 low였다가 다음 천 cycle 동안 high인 신호를 비교해 봅시다. 둘 다 high인 시간은 절반인데 충전 횟수는 천 배 차이가 납니다. 매번 읽은 값이 서로 독립이고 high일 확률이 $p$라면, 이번에 low이고 **그다음에** high일 확률은 $(1-p)p$입니다. 중간에 다른 변화가 없다면 $p=1/2$일 때 cycle당 평균 충전 횟수는 $1/4$입니다. 값이 서로 독립이라는 건 데이터에 대한 가정이지 CMOS의 특성이 아닙니다. [Harris의 switching activity 강의](https://pages.hmc.edu/harris/class/e158/lect7-power.pdf)에서도 이 예를 다룹니다.

</details>

앞에서 본 ring oscillator는 데이터가 없어도 충전 횟수를 알 수 있습니다. 발진하는 동안 각 출력이 한 주기에 한 번씩 올라가기 때문입니다. 다섯 단계 각각에 $5$ fF의 load가 있고 전압이 $0.8$ V까지 올라간다면 한 주기에 load를 충전하는 데만 $5\times3.2=16$ fJ이 듭니다. 주파수가 $10$ GHz라면 전력은 $160$ µW입니다. Load를 늘려서 ring이 느려졌다면 전력을 비교할 때도 **바뀐 뒤의** 주파수를 넣어야 합니다. 예를 들어 load가 두 배가 되고 주파수가 절반으로 떨어지면 한 주기에 필요한 에너지는 두 배가 되지만 load를 충전하는 평균 전력은 그대로입니다.

### 전원 전류에는 충전 전류 외에 무엇이 더 있을까?

지금까지는 충전할 때와 방전할 때 한쪽으로만 전류가 흐른다고 가정했습니다. 실제 입력 전압은 순간적으로 바뀌지 않기 때문에 전압이 바뀌는 도중에 두 transistor가 동시에 켜질 수 있습니다. 이때 전원에서 ground까지 바로 흐르는 **short-circuit current**는 입력 전압이 변하는 속도뿐 아니라 그 순간의 출력 전압에도 좌우됩니다. 출력 전압이 더는 바뀌지 않아도 꺼져 있는 transistor에는 **leakage current**가 흐를 수 있습니다. 출력의 논리값이 그대로인 동안에도 gate 내부의 다른 node가 충전될 수 있고요.

{% include dtco/diagram.html unit="07" panel="3" %}

전원 전류를 보면 두 효과가 서로 다르게 나타납니다. 두 transistor가 동시에 켜지면 신호가 바뀔 때마다 전류가 더 흐릅니다. 반면 leakage는 신호가 한참 동안 그대로일 때도 흐릅니다. 첫 번째 효과만 따로 보려고 leakage를 무시할 수 있는 간단한 inverter에 앞과 같은 $5$ fF capacitor를 연결하고 입력의 rise time과 fall time만 바꿨습니다.

초기 동작이 끝난 뒤 한 주기 동안 전원이 공급한 전류를 적분해 전하량을 구하고 여기에 전원 전압을 곱합니다. ngspice 47에서 두 시간을 모두 $20$ ps로 두면 에너지는 $3.20370$ fJ입니다. 두 시간을 모두 $100$ ps로 늘리면 $3.26509$ fJ입니다. 두 경우 모두 외부 load를 한 번씩 충전했으니 각각 $3.2$ fJ을 빼 보세요. 입력 전압이 천천히 바뀌면 두 transistor가 동시에 켜져 있는 시간이 길어져 그동안 쓰는 에너지가 늘어납니다.

<details markdown="1">
<summary>같은 조건으로 에너지를 측정하고 전류의 부호 확인하기</summary>

```spice
DTCO: symmetric inverter, energy per cycle
.temp 27
Vdd vdd 0 0.8
Vin in 0 PULSE(0 0.8 50p 20p 20p 250p 600p)
Mn out in 0 0 NM W=1u L=0.2u
Mp out in vdd vdd PM W=2u L=0.2u
.model NM nmos level=1 vto=0.25 kp=200u lambda=0.05
.model PM pmos level=1 vto=-0.25 kp=100u lambda=0.05
Cload out 0 5f
.tran 0.05p 1220p 0 0.05p
.measure tran Qs INTEG i(Vdd) FROM=600p TO=1200p
.measure tran Es PARAM='-0.8*Qs'
.end
```

Voltage source의 양극으로 들어가는 전류를 양수로 정의합니다. 따라서 전원이 전하를 공급하면 적분값이 음수입니다. 첫 번째 계산에서는 $-4.00463$ fC입니다. 두 번째 계산에서는 pulse의 rise time과 fall time을 모두 $100$ ps로 바꿉니다. 두 경우 모두 다음 입력 변화 전에 출력이 최종 전압에 도달할 시간이 충분합니다.

위의 Level 1 model에서는 소자의 gate oxide, overlap, junction capacitance가 모두 영입니다. 충방전되는 건 외부에 연결한 $5$ fF의 load뿐입니다. 따라서 전원이 한 주기 동안 공급한 에너지에서 load를 충전하는 데 든 $CV^2$를 빼면 두 transistor가 동시에 켜지는 효과를 볼 수 있습니다. 전원에서 측정한 값에 load의 충전 에너지를 따로 더하면 중복입니다.

이 예제로 최신 소자의 leakage까지 예측할 수는 없습니다. 소자 내부의 전하량 변화까지 고려하는 model에서는 이 차이를 모두 short-circuit energy로 볼 수도 없습니다.

</details>

### 같은 연산을 한다면 전압을 낮출수록 유리할까?

Buffer 크기를 정했다면 이제 전원 전압을 낮춰 에너지를 아낄 수 있을까요? 충전할 때마다 필요한 에너지는 줄지만 구동 전류도 줄어듭니다. 회로가 느려져 clock 주파수를 낮춰야 한다면 같은 일을 끝낼 때까지 leakage가 흐르는 시간도 늘어납니다.

두 효과를 비교하려면 앞에서처럼 스위치를 켜고 끄는 시간을 정해 두는 대신 다른 조건이 필요합니다. 쉬지 않고 매 cycle마다 연산을 하나씩 끝내는 회로를 생각해 봅시다. 각 전압에서 가능한 최대 속도로 동작시킬 때 연산 한 번에 드는 에너지가 궁금합니다.

충방전하는 load를 $10$ fF짜리 하나로 대표하고 $\alpha_{01}=0.5$로 둡니다. 내부 node의 switching과 두 transistor가 동시에 켜지는 효과는 제외하고 leakage current는 $I_L=2$ µA로 일정하다고 가정합니다. Clock 주파수가 $f$이면 연산 한 번에 $1/f$초가 걸리므로 다음과 같이 쓸 수 있습니다.

$$
E_{\rm op}=\frac{P}{f}=\alpha_{01}CV^2+\frac{VI_L}{f}.
$$

둘째 항은 leakage로 **초당** 소모되는 에너지에 연산 한 번에 걸리는 시간을 곱한 값입니다. 전압과 clock 주파수가 일정하다면 load가 덜 자주 바뀌어도 이 항은 그대로입니다.

전원 전압에 따라 최대 동작 속도는 어떻게 달라질까요? 일정한 전류로 capacitor를 충전하는 데 걸리는 시간은 전하량을 전류로 나눈 값입니다. 구동 전류는 $(V-0.3)^2$에, 충전할 전하량은 $V$에 비례한다고 합시다. 그 시간의 역수를 취하면 전압에 따라 주파수가 어떻게 바뀌는지 추정할 수 있습니다. 전압을 V 단위의 수치로 넣었을 때 최대 주파수를 GHz 단위로 $f_{\max}=10(V-0.3)^2/V$라고 정하고 $0.4$ V에서 $1.0$ V까지만 비교합니다. 이 식은 앞의 ring 측정값에서 구한 게 아니라 연산 회로의 최대 속도를 가정한 겁니다.

$0.5$ V에서는 $0.8$ GHz로 동작하고 연산 한 번에 $2.5$ fJ이 듭니다. $0.4$ V에서는 주파수가 $0.25$ GHz로 떨어집니다. 이제는 연산 한 번을 끝낼 때까지 leakage로만 $3.2$ fJ이 소모됩니다.

{% include dtco/experiment.html lab="07" %}

먼저 leakage가 없을 때부터 비교해 보세요. 전압을 높일수록 에너지가 커지는 포물선만 남습니다. 다시 $2$ µA로 바꿔도 switching에 드는 에너지는 그대로입니다. 반면 전체 에너지는 특히 낮은 전압에서 크게 늘어납니다. 연산이 오래 걸리는 만큼 leakage가 흐르는 시간도 길어지기 때문입니다. 두 곡선의 높이 차이가 연산 한 번을 끝낼 때까지 leakage로 소모되는 에너지입니다. $0.5$ V에서는 우연히 두 항이 같습니다. Switching에 $1.25$ fJ, leakage에 $1.25$ fJ이 듭니다. 두 항이 같다고 해서 전체 에너지가 최소라는 뜻은 아닙니다. 아래 코드로 직접 선택할 수 있는 전압을 하나씩 대입해 보고 속도 조건을 추가해 보세요.

실제로는 전압과 온도, 회로의 논리 상태에 따라 leakage도 달라집니다. 여기서는 연산 시간이 길어질 때의 영향만 따로 보려고 leakage를 고정했습니다. 실제 동작점을 예측하려면 가정한 leakage current와 최대 주파수를 같은 설계에서 구한 [전력과 delay model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2001/ERL-01-13.pdf)로 바꿔 비교해 볼 수 있습니다.

```python
def operating_point(v, leak_uA=2):
    f_GHz = 10*(v - 0.3)**2/v
    e_fJ = 5*v*v + v*leak_uA/f_GHz
    return e_fJ, v, f_GHz

points = [operating_point(i/100) for i in range(40, 101)]
print("Lowest energy:", min(points))
print("At least 1.5 GHz:", min(p for p in points if p[2] >= 1.5))
assert abs(operating_point(0.4)[0] - 4) < 1e-10
```

**설계 문제.** $0.4$, $0.5$, $0.6$ V 중 평균 전력이 가장 낮은 전압을 고르세요. 연산당 에너지가 가장 적은 전압도 같을까요? 초당 십억 번 이상 연산해야 한다는 조건이 붙으면 어떤 선택이 가능할까요?

<details markdown="1">
<summary>초당 에너지와 연산당 에너지를 구분해 보세요</summary>

각 전압에서 가능한 최대 속도로 동작할 때 전력은 순서대로 $1$, $2$, $3.9$ µW입니다. 첫 번째가 가장 낮습니다. 연산당 에너지는 $4$, $2.5$, $2.6$ fJ이므로 두 번째가 가장 적습니다. 필요한 처리량을 만족하는 건 $1.5$ GHz로 동작하는 세 번째뿐입니다. 여기서는 연산이 끝나는 시점까지 비교했습니다. 관찰 시간을 고정하고 연산이 끝난 뒤의 대기 전력까지 포함하면 다른 문제가 됩니다.

</details>

스위치 구동 회로에서는 켤 때와 끌 때의 시간을 따로 재고 배선 두 곳에서 충전할 전하량을 모두 더해 buffer 크기를 골랐습니다. 그런데 가장 작은 후보가 마음에 걸립니다. 입력 전압이 순간적으로 바뀐다고 가정했을 때 기준을 넘긴 건 한쪽에서 겨우 $2$ ps였습니다. 매번 에너지를 더 쓰는 큰 소자를 고르기 전에 실제 입력 파형을 넣어 SPICE로 계산해 보면 어떨까요? Delay가 몇 ps 달라졌다면 회로에서 실제로 생긴 차이인지, 계산 과정에서 생긴 오차인지 어떻게 구별할 수 있을까요?
