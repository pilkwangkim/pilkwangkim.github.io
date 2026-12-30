---
title: "DTCO 07 · CMOS gate가 한 번 동작할 때 에너지는 어디에 쓰일까?"
description: "일정한 전압의 전원으로 capacitor를 완전히 충전하면 공급한 에너지 중 절반만 저장됩니다. 나머지 절반은 어디로 갈까요? 전압을 낮추면 연산 한 번에 드는 에너지도 항상 줄어들까요?"
date: 2026-12-07 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, cmos, low-power, spice]
topic: dtco
math: true
lang: ko
translation_key: dtco-07
series: dtco-from-scratch
series_order: 7
dtco_id: "07"
dtco_part: II
image:
  path: /assets/img/posts/dtco/07-cover.png
  alt: "전원이 공급한 에너지의 절반은 충전 과정에서 열로 소모되고 나머지 절반은 capacitor에 저장됐다가 방전할 때 열로 소모됩니다."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/07-mobile-cover.png
  mobile_width: 1280
  mobile_height: 980
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Inverter 하나가 $5$ fF의 load를 구동하고 전원 전압은 $0.8$ V입니다. 출력이 low에서 high로 올라갔다가 다시 low로 내려옵니다. 처음에도 마지막에도 capacitor에 남은 전하는 없습니다. 그러면 pulse 하나를 만드는 데 에너지가 얼마나 들었을까요?

어디서 측정하느냐에 따라 답이 달라집니다. 입력 신호를 만드는 회로에는 별도의 전원을 연결하고, inverter에 연결된 전원의 양극에서 측정해 봅시다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## 전원 전압은 일정하지만 capacitor 전압은 변합니다

전원 전류를 시간에 대해 적분하면 전원이 공급한 전하량이 나옵니다. 에너지를 구하려면 전하가 흐를 때의 전압을 곱하면 됩니다. 즉 $dE=V\,dq$입니다. 익숙한 전력 식 $P=VI$에 $I=dq/dt$를 대입해도 같은 식이 나옵니다. 전압이 일정하면 전류를 먼저 적분한 다음 전압을 곱해도 됩니다. 단위를 환산하면 $1$ fC와 $1$ V의 곱은 $1$ fJ입니다.

입력은 순간적으로 바뀌고 pull-up과 pull-down 경로가 동시에 켜지지 않는다고 합시다. Capacitance가 일정한 외부 load만 충·방전하고 소자 내부의 전하량 변화는 무시합니다. 출력이 올라가는 동안 pull-up transistor를 통해 $Q=CV$만큼의 전하가 흐릅니다. 여기서 $V$는 **전원** 전압입니다. 전원이 전하를 공급할 때의 전압은 처음부터 끝까지 같으므로 공급한 에너지는 다음과 같습니다.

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

## Clock 주파수만 알면 충전 횟수도 알 수 있을까?

일정한 주기로 반복되는 신호인 clock에 맞춰 한 주기(cycle)마다 한 번씩 node의 논리값을 읽어 봅시다. 네 cycle 동안 초기값을 포함해 $0,1,1,0,1$이 나왔습니다. 값은 세 번 바뀌었지만 전원에서 충전한 횟수는 두 번입니다. 측정 사이에 다른 pulse가 없었다면 rising edge만 세는 기준으로 **activity factor**는 $\alpha_{01}=2/4$입니다.

$f$가 초당 clock cycle 수라면 $\alpha_{01}f$는 초당 충전 횟수입니다. 여러 node가 같은 전원을 쓸 때 load의 충전에 필요한 평균 전력은 다음과 같습니다.

$$
P_{\rm load} = f V^2\sum_i \alpha_{01,i} C_i.
$$

$1$ GHz에서 위와 같은 빈도로 $5$ fF의 node를 충전하면 평균 $1.6$ µW가 필요합니다. 출력이 올라갈 때와 내려갈 때를 **모두** 센 보고서라면 수치를 그대로 대입하면 안 됩니다. 오랜 시간 동안 rising edge와 falling edge가 비슷한 횟수로 나타났다면 전체 toggle 수의 절반 정도가 충전 횟수입니다. 하지만 위의 네 cycle만 보면 절반이 아닙니다. 매번 읽은 값이 같더라도 그 사이에 의도하지 않은 짧은 pulse인 **glitch**가 생기면 충·방전 횟수가 늘어납니다.

{% include dtco/diagram.html panel="2" %}

예를 들어 OR의 두 입력이 high–low에서 low–high로 바뀐다면 바뀌기 전에도, 바뀐 뒤에도 출력은 high입니다. 그런데 첫 번째 입력이 먼저 내려가고 두 번째 입력이 뒤늦게 올라가면 잠깐 둘 다 low일 수 있습니다. 이 시간이 충분히 길면 출력이 ground까지 내려갔다가 다시 충전됩니다. 아래쪽 파형이 그런 경우입니다. 여기서는 $1$ ns 간격으로 논리값을 읽습니다. Clock에 맞춰 읽은 값은 하나도 달라지지 않았지만 실제로는 세 번 충전했으니 전원이 공급한 에너지는 $9.6$ fJ입니다. 측정 시간이 $4$ ns이므로 평균 전력은 $2.4$ µW입니다.

Glitch가 없어도 이 구간에서 **전원이 공급한 에너지**와 **열로 소모된 에너지**는 다릅니다. 두 번 충전하는 데 $6.4$ fJ을 썼지만 마지막에 출력이 high이므로 capacitor에 $1.6$ fJ이 남아 있습니다. 따라서 열로 소모된 에너지는 $4.8$ fJ입니다. 맨 처음에 살펴본 pulse처럼 측정 시작과 끝에 capacitor의 충전 상태가 같으면 이 차이가 사라집니다.

<details markdown="1">
<summary>절반의 시간 동안 high인 신호라면 자주 바뀌는 걸까?</summary>

매 cycle마다 바뀌는 신호와 천 cycle 동안 low였다가 다음 천 cycle 동안 high인 신호를 비교해 봅시다. 둘 다 high인 시간은 절반인데 충전 횟수는 천 배 차이가 납니다. 매번 읽은 값이 서로 독립이고 high일 확률이 $p$라면, 이번에 low이고 **그다음에** high일 확률은 $(1-p)p$입니다. 중간에 다른 변화가 없다면 $p=1/2$일 때 cycle당 평균 충전 횟수는 $1/4$입니다. 값이 서로 독립이라는 건 데이터에 대한 가정이지 CMOS의 특성이 아닙니다. [Harris의 switching activity 강의](https://pages.hmc.edu/harris/class/e158/lect7-power.pdf)에서도 이 예를 다룹니다.

</details>

앞에서 본 ring oscillator는 데이터가 없어도 충전 횟수를 알 수 있습니다. 발진하는 동안 각 출력이 한 주기에 한 번씩 올라가기 때문입니다. 다섯 단계 각각에 $5$ fF의 load가 있고 전압이 $0.8$ V까지 올라간다면 한 주기에 load를 충전하는 데만 $5\times3.2=16$ fJ이 듭니다. 주파수가 $10$ GHz라면 전력은 $160$ µW입니다. Load를 늘려서 ring이 느려졌다면 전력을 비교할 때도 **바뀐 뒤의** 주파수를 넣어야 합니다. 예를 들어 load가 두 배가 되고 주파수가 절반으로 떨어지면 한 주기에 필요한 에너지는 두 배가 되지만 load를 충전하는 평균 전력은 그대로입니다.

## Load만으로 계산할 수 없는 전력

실제 입력이 gate의 switching 구간을 지나려면 시간이 걸립니다. 그중 일부 구간에서는 두 transistor가 동시에 켜져 전원에서 ground까지 전류가 바로 흐를 수 있습니다. 이 **short-circuit current**는 입력 전압이 변하는 속도뿐 아니라 그동안 출력 전압이 어떻게 바뀌는지에도 좌우됩니다. 입력 전압이 일정해도 꺼져 있는 transistor에는 **leakage current**가 흐를 수 있습니다. 출력의 논리값이 그대로인 동안에도 gate 내부의 다른 node가 충전될 수 있습니다.

{% include dtco/diagram.html panel="3" %}

앞과 같은 $5$ fF load를 연결하고 입력 전압이 변하는 시간을 두 가지로 바꿔 봅시다. 초기 동작이 끝난 뒤 한 주기 동안 전원이 공급한 전류를 적분해 전하량을 구하고, 여기에 전원 전압을 곱합니다. ngspice 47에서 입력의 rise time과 fall time을 모두 $20$ ps로 두면 에너지는 $3.20370$ fJ입니다. 두 시간을 모두 $100$ ps로 늘리면 $3.26509$ fJ입니다. 두 경우 모두 외부 load를 한 번씩 충전했습니다. 전원에서 측정하면 이 차이가 보이지만 $CV^2$만으로 계산하면 보이지 않습니다.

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

위의 Level 1 model에서는 소자의 gate oxide, overlap, junction capacitance가 모두 0입니다. 충·방전되는 건 외부에 연결한 $5$ fF의 load뿐입니다. 따라서 전원이 한 주기 동안 공급한 에너지에서 load를 충전하는 데 든 $CV^2$를 빼면 두 transistor가 동시에 켜지는 효과를 볼 수 있습니다. 전원에서 측정한 값에 load의 충전 에너지를 따로 더하면 중복입니다.

이 예제로 최신 소자의 leakage까지 예측할 수는 없습니다. 소자 내부의 전하량 변화까지 고려하는 model에서는 이 차이를 모두 short-circuit energy로 볼 수도 없습니다.

</details>

## 같은 연산을 한다면 전압을 낮출수록 유리할까?

전원 전압을 낮추면 한 번 충전하는 데 드는 에너지는 줄어듭니다. 하지만 구동 전류도 줄어 회로의 동작 속도를 낮춰야 할 수 있습니다. 연산이 끝날 때까지 leakage로 에너지를 계속 쓴다면, 연산 한 번에 드는 에너지도 줄어들까요?

한 cycle에 연산을 한 번씩 처리하는 작은 회로가 있습니다. 대표적인 load 하나를 $10$ fF로 잡고 $\alpha_{01}=0.5$라고 합시다. 이번 비교에서는 내부 node의 switching과 두 transistor가 동시에 켜지는 효과를 제외합니다. 회로가 동작하는 동안 leakage current도 $I_L=2$ µA로 일정하다고 가정하면 연산 한 번에 필요한 에너지는 다음과 같습니다.

$$
E_{\rm op}=\frac{P}{f}=\alpha_{01}CV^2+\frac{VI_L}{f}.
$$

둘째 항은 leakage로 **초당** 소모되는 에너지에 연산 한 번에 걸리는 시간을 곱한 값입니다. 전압과 clock 주파수가 일정하다면 load가 덜 자주 바뀌어도 이 항은 그대로입니다.

최대 동작 주파수를 간단히 추정하기 위해 구동 전류는 $(V-0.3)^2$에, 충전할 전하량은 $V$에 비례한다고 가정합니다. 전류를 전하량으로 나누면 주파수의 단위가 됩니다. 전압을 V 단위의 수치로 넣었을 때 최대 주파수를 GHz 단위로 $f_{\max}=10(V-0.3)^2/V$라고 정하고 $0.4$ V에서 $1.0$ V까지만 비교합니다. 각 전압에서 가능한 최대 속도로 동작시킵니다. $0.5$ V에서는 $0.8$ GHz로 동작하고 연산 한 번에 $2.5$ fJ이 듭니다. $0.4$ V에서는 주파수가 $0.25$ GHz로 떨어집니다. 이제는 연산 한 번을 끝낼 때까지 leakage로만 $3.2$ fJ이 소모됩니다.

{% include dtco/experiment.html %}

먼저 leakage가 없을 때부터 비교해 보세요. 전압을 높일수록 에너지가 커지는 포물선만 남습니다. 다시 $2$ µA로 바꾸고 그래프 왼쪽을 보세요. 두 곡선의 높이 차이가 연산 한 번을 끝낼 때까지 leakage로 소모되는 에너지입니다. $0.5$ V에서는 우연히 두 항이 같습니다. Switching에 $1.25$ fJ, leakage에 $1.25$ fJ이 듭니다. 두 항이 같다고 해서 전체 에너지가 최소라는 뜻은 아닙니다. 아래 코드로 직접 선택할 수 있는 전압을 하나씩 대입해 보고 속도 조건을 추가해 보세요.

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

입력 전압이 변하는 속도를 달리했더니 같은 load를 같은 전압까지 충전하는데도 전원이 공급한 에너지가 달라졌습니다. 이 차이를 계산하려면 전압이 변하는 동안 전류가 얼마나 흐르는지 알아야 합니다. 그런데 그 전류에 따라 단자 전압이 바뀌고, 바뀐 전압에 따라 전류도 달라집니다. Simulator는 이 둘을 어떻게 구할까요?
