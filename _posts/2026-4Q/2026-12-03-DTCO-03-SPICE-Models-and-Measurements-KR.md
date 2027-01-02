---
title: "DTCO 03 - SPICE로 구한 delay는 어디까지 믿을 수 있을까?"
description: "출력 전압이 내려갈 때는 두 모델의 예측이 같습니다. 전압이 올라갈 때도 맞을까요? SPICE의 계산 과정과 소자 측정값으로 모델을 맞추는 과정을 하나씩 따져 봅니다."
date: 2026-11-26 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, circuit-simulation, spice, bsim-cmg, compact-modeling, tcad]
topic: dtco
math: true
lang: ko
translation_key: dtco-03
series: dtco-from-scratch
series_order: 3
dtco_id: "03"
dtco_units: ["08-SPICE-Solver","09-Compact-Models","10-Parameter-Extraction"]
image:
  path: /assets/img/posts/dtco/08-cover.png
  alt: "전압원과 저항, capacitor로 이루어진 회로의 전류 방향과 각 time step에서 쓰는 capacitor의 등가 회로."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/08-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1316
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

SPICE로 두 번 계산했더니 두 경우 모두 falling delay가 소수점 첫째 자리까지 $18.4$ ps로 같았습니다. 출력이 올라갈 때와 내려갈 때 모두 $20$ ps 이내여야 합니다. 두 계산은 모두 오류 없이 끝났습니다.

Inverter는 같은 출력 node를 충전하고 방전합니다. Load capacitance가 일정하고, 입력 전압이 올라갈 때와 내려갈 때의 파형이 서로 대칭이라고 합시다. 충전 전류와 방전 전류의 파형까지 대칭이라면 걸리는 시간도 같겠지요. 그런데 두 계산에서 falling delay가 같다는 사실만으로 충전과 방전이 대칭이라고 할 수 있을까요?

지금은 $120$ ps 안에 신호를 전달해야 하는 2단 row buffer와 달리 inverter 하나만 놓고 잽니다. 입력 전압이 전원 전압의 절반을 지난 순간부터 출력 전압이 반대 방향으로 같은 전압을 지날 때까지 시간을 잽니다. 이 계산을 검증하려면 두 가지를 구별해야 합니다. **주어진 식을 제대로 풀었는가?** 그리고 **그 식에 소자의 특성과 load를 제대로 반영했는가?**

첫 번째 질문에 답하려면 정확한 해를 아는 회로가 유용합니다. 켜진 PMOS를 저항으로 바꾸고 NMOS는 떼어 낸 뒤 일정한 전압으로 capacitor를 충전해 봅시다. 이 회로로 inverter의 실제 delay를 구할 수는 없습니다. 대신 회로에 흐르는 전류가 계산상으로는 모두 맞아떨어지는데도 왜 시간에는 오차가 생길 수 있는지 확인할 수 있습니다.

{% include dtco/notebook.html %}

## SPICE가 전압 파형을 계산하는 원리
{: #unit-08 }

{% include dtco/diagram.html unit="08" %}

### Capacitor에 전하가 쌓이는데 전류의 합이 왜 영일까?

그림 위쪽 회로에서 이상적인 도선으로 연결된 단자들은 모두 전압이 같습니다. 이렇게 연결된 부분을 하나의 **node**로 봅니다. 이 회로에는 ground와 전압원의 양극, capacitor의 위쪽 전극에 해당하는 세 node가 있습니다. Ground를 전압의 기준으로 삼고 나머지 두 곳의 전압을 각각 $u$와 $v$로 놓습니다.

각 node에서 전류가 나가는 방향을 양으로 정합니다. 저항의 conductance가 $G=1/R$이면 저항을 통해 왼쪽 node에서 나가는 전류는 $G(u-v)$, 오른쪽 node에서 나가는 전류는 $G(v-u)$입니다. 한쪽에서 나간 전류가 반대쪽으로 들어가므로 부호가 서로 반대입니다.

Kirchhoff의 전류 법칙에 따르면 한 node에서 각 경로로 나가는 전류를 부호까지 고려해 더하면 영입니다. 그런데 오른쪽 node에는 전하가 쌓이지 않나요? 이 회로에서 전하를 저장하는 건 capacitor입니다. 위쪽 전극에 전하가 쌓이는 만큼 **node에서 capacitor로 나가는 전류**가 있습니다. 저항과 capacitor를 잇는 이상적인 도선 자체에는 따로 전하가 쌓이지 않습니다. 이 연결점에 쌓이는 전하를 또 계산하면 같은 전하를 두 번 세게 됩니다.

전압원은 전압만 정해 줄 뿐 공급할 전류는 회로에 따라 달라집니다. 그래서 전압원의 양극으로 들어가는 전류를 별도의 미지수 $j$로 둡니다. 전원 전압이 $V_s$일 때 왼쪽과 오른쪽 node에 차례로 전류 법칙을 적용하고 전압원이 정하는 조건을 더하면 다음 세 식이 됩니다.

$$
\begin{aligned}
G(u-v)+j&=0,\\
G(v-u)+C\,dv/dt&=0,\\
u&=V_s.
\end{aligned}
$$

처음에 $v=0$이고 $u=0.8$ V라면 $R=2$ kΩ인 저항을 통해 capacitor로 $400$ µA가 흐릅니다. 따라서 $j=-400$ µA입니다. 앞에서 전원이 공급한 에너지를 계산할 때 전류의 부호를 뒤집은 이유입니다.

Node 전압 외에 $j$처럼 필요한 미지수를 추가하는 해석 방법을 [modified nodal analysis](https://faculty.sist.shanghaitech.edu.cn/faculty/zhoupq/Teaching/Fall16/Assignments/Ref2-MNA.pdf), 줄여서 **MNA**라고 합니다. 각 소자의 전류식을 해당 단자가 연결된 node의 식에 더하면 회로 전체의 연립방정식을 만들 수 있습니다. 한 소자의 전류식을 쓸 때 회로 전체가 어떻게 생겼는지 알 필요는 없습니다.

### 초기 전압과 time step을 따로 정하는 이유

입력이 일정할 때 회로의 전압이 더 이상 변하지 않는 상태를 **DC operating point**라고 합니다. 이 상태에서는 시간에 대한 미분값이 모두 영입니다. Capacitor에 전류가 흐르지 않고 $v=u$가 되므로 전원도 전류를 공급하지 않습니다. 여기서 전원 전압을 바꾸지 않고 계산을 시작하면 출력 전압은 계속 일정합니다. 전원 전압만 정해 놓고 충전 파형을 기대할 수는 없습니다.

처음에는 capacitor에 전하가 없다고 정해 봅시다. 이 초기 상태에서 시간이 흐르면서 전압과 전류가 어떻게 바뀌는지 구하는 게 **transient** 계산입니다. 시각 $t_n$까지 계산을 마쳐서 capacitor 전압 $v_n$을 알고 있다고 합시다. 이번에 계산할 시간 간격인 time step을 $h$로 정하면 다음 시각은 $t_{n+1}=t_n+h$입니다. 그동안 늘어난 전하량은 capacitance와 전압 변화량의 곱입니다. 이 값을 시간 간격으로 나눠 평균 전류를 구하고, 그 값으로 구간 끝에서의 전류를 근사합니다.

$$
i_C^{n+1}\approx \frac{C}{h}(v_{n+1}-v_n).
$$

이 방법이 **backward Euler**입니다. 그림 아래쪽에서 한쪽 경로를 따라 node에서 나가는 전류는 $(C/h)v_{n+1}$입니다. Conductance가 $C/h$인 저항을 연결한 셈입니다. 반대쪽 경로로 들어오는 전류 $(C/h)v_n$은 이미 아는 값입니다. 전압이 그대로라면 두 전류는 서로 상쇄됩니다.

그렇다고 회로에 실제로 저항과 전류원을 추가하는 건 아닙니다. 시간 간격을 절반으로 줄여서 다시 계산하면 conductance는 두 배가 되고, 직전 전압이 같을 때 공급해야 하는 전류도 두 배가 됩니다. 실제 capacitor는 그대로인데도 말입니다.

<details markdown="1">
<summary>한 단계에서 풀어야 할 식을 행렬로 쓰면</summary>

다음 시점에 구해야 할 두 node의 전압과 전압원에 흐르는 전류를 벡터 $\mathbf x_{n+1}$로 묶습니다. 각 식에서 이 세 미지수의 계수를 한 줄씩 적으면 행렬 $\mathbf A$가 됩니다. 우변의 $\mathbf b_n$에는 이미 아는 값만 들어갑니다. 직전 시점의 capacitor 전압과 전압원에 설정한 전압을 대입하면 됩니다.

$$
\begin{gathered}
\mathbf A\mathbf x_{n+1}=\mathbf b_n,\\[4pt]
\mathbf A=
\begin{bmatrix}
G & -G & 1\\
-G & G+C/h & 0\\
1 & 0 & 0
\end{bmatrix},\\[4pt]
\mathbf x_{n+1}=\begin{bmatrix}u\\v\\j\end{bmatrix}_{n+1},\\[4pt]
\mathbf b_n=\begin{bmatrix}
0\\(C/h)v_n\\V_s
\end{bmatrix}.
\end{gathered}
$$

저항 하나가 행렬의 대각 원소 두 곳에 $+G$를, 대각선 밖의 두 곳에 $-G$를 더합니다. 이렇게 소자 하나가 행렬에 더하는 일정한 패턴을 **stamp**라고 합니다. 큰 회로에서 임의의 두 node를 고르면 둘 사이에 직접 연결된 소자가 없는 경우가 대부분입니다. 그래서 행렬에 영이 많습니다. Solver는 이런 sparse matrix의 특성을 이용해 값이 영인 원소까지 모두 저장하지 않아도 됩니다.

</details>

*Backward*라고 부르는 이유는 새 시점을 기준으로 한 단계 전의 전압과 비교해서 미분값을 근사하기 때문입니다. 저항 전류도 **새 시점의** 전압으로 계산합니다. 저항에서 들어오는 전류와 capacitor로 나가는 전류를 같게 놓으면 다음과 같습니다.

$$
G(V_s-v_{n+1}) = \frac{C}{h}(v_{n+1}-v_n).
$$

좌변은 구간이 끝나는 순간에 저항을 통해 들어오는 전류입니다. 우변은 그동안 capacitor에 쌓인 전하량을 시간으로 나눈 평균 전류입니다. 이 둘이 같다고 근사한 셈입니다. 충전하는 동안 실제 전류는 계속 줄어드니까 마지막 순간의 전류가 평균값보다 작습니다. 따라서 한 번에 너무 긴 구간을 계산하면 전압이 실제보다 낮게 나올 겁니다.

$C=5$ fF라면 $RC=10$ ps입니다. 전압원의 조건 $u=V_s$를 반영한 위 식을 새 전압에 대해 풀면 다음 식이 나옵니다.

$$
v_{n+1}=\frac{v_n+(h/RC)V_s}{1+h/RC}.
$$

한 번에 $10$ ps 뒤의 전압을 계산하면 정확히 $0.4$ V가 나옵니다. 그런데 같은 시각에 정확한 해 $V_s(1-e^{-t/RC})$의 값은 이미 $0.506$ V입니다. 행렬로 쓴 연립방정식을 오차 없이 풀어도 시간 간격을 너무 크게 잡으면 파형은 부정확할 수 있습니다. Capacitor가 충전될수록 저항에 흐르는 전류는 줄어듭니다. 구간 끝에서 잰 전류가 처음부터 계속 흘렀다고 계산하면 그동안 쌓인 전하량을 실제보다 작게 잡게 됩니다.

실제로는 $10\ln 2\approx6.93$ ps에 전원 전압의 절반을 지납니다. 계산 결과는 이보다 3 ps 넘게 늦습니다. 회로는 그대로 두고 **time step**만 바꿔 보세요.

시간 간격을 줄이면서 첫 번째 그래프의 전압 파형이 정확한 해에 얼마나 가까워지는지 보세요. 두 번째 그래프에서 비교하는 값은 전압이 아니라 기준 전압을 지나는 시각입니다. 각 시점에서 계산한 전압을 직선으로 이어서 기준 전압과 만나는 시점을 구합니다. 이렇게 두 점 사이의 값을 직선으로 근사하는 방법이 **linear interpolation**입니다. 두 번째 그래프에서 곡선이 꺾이는 곳마다 보간에 쓰이는 두 점이 달라집니다. 시간 오차가 $0.5$ ps 이내가 되려면 어느 정도 간격으로 계산해야 할까요?

{% include dtco/experiment.html lab="08" %}

$h=5$ ps로 설정하면 $5$ ps에서 전압은 $0.2667$ V, $10$ ps에서는 $0.4444$ V입니다. 두 점을 이은 선분의 사분의 삼 지점에서 기준 전압과 만나므로 이때의 시각은 $5+0.75\times5=8.75$ ps입니다. 한 번에 계산할 때보다는 낫지만 정확한 값과는 여전히 $1$ ps 넘게 차이가 납니다. 보간을 해도 양 끝의 전압이 부정확한 건 그대로입니다.

$h=0.5$ ps로 줄이면 약 $7.105$ ps로, 정확한 값보다 $0.174$ ps 늦습니다. Transistor가 들어간 회로는 미리 정확한 해를 구해 두기 어렵습니다. 그래도 입력 파형은 그대로 놓고 시간 간격을 줄여 가며 **측정한 delay**를 비교할 수 있습니다. 화면에서 파형이 겹쳐 보일 정도로 작은 차이로도 시간 조건을 통과하느냐가 달라질 수 있습니다.

<details markdown="1">
<summary>매번 연립방정식은 정확히 풀었는데 왜 간격을 줄이면 결과가 더 정확해질까?</summary>

전원 전압까지 남은 차이를 $w_n=V_s-v_n$이라고 합시다. 위의 식을 정리하면 한 단계 지날 때마다 이 차이를 $1+h/(RC)$로 나눈다는 걸 알 수 있습니다. 방전된 상태에서 시작해서 똑같은 간격으로 $m$번 계산하되 마지막 시점은 $t=mh$로 고정합니다.

$$
\begin{aligned}
\frac{w_m}{V_s}&=\left(1+\frac{t}{mRC}\right)^{-m}\\
&\longrightarrow e^{-t/(RC)}.
\end{aligned}
$$

간격을 한없이 줄여야 정확한 지수함수가 나옵니다. $1+x<e^x$라는 부등식은 모든 양수 $x$에 대해 성립합니다. 따라서 간격이 유한하면 전원 전압까지 남은 차이가 실제보다 크게 계산됩니다. 이처럼 delay를 길게 예측하는 건 이 RC 회로에 backward Euler를 썼을 때의 결과입니다.

</details>

```python
from math import log

def crossing_ps(h, tau=10, vs=0.8):
    t, v = 0.0, 0.0
    while v < vs/2:
        old = v
        v = (old + (h/tau)*vs)/(1 + h/tau)
        if v >= vs/2:
            return t + h*(vs/2 - old)/(v - old)
        t += h

for step in (10, 5, 1, 0.1):
    print(step, crossing_ps(step), crossing_ps(step) - 10*log(2))
assert abs(crossing_ps(0.1) - 10*log(2)) < 0.05
```

<details markdown="1">
<summary>ngspice에서도 같은 초기 조건으로 확인하기</summary>

```spice
DTCO RC step
Vsrc in 0 0.8
R1 in out 2k
C1 out 0 5f IC=0
.tran 0.05p 50p 0 0.05p uic
.measure tran t50 WHEN v(out)=0.4 RISE=1
.end
```

Capacitor의 초기 전압을 지정하고 DC operating point 계산을 건너뛰면 capacitor가 방전된 상태에서 시작합니다. 최대 time step을 $0.05$ ps로 설정했을 때 ngspice 47의 결과는 $6.93149$ ps이고 정확한 해에서 구한 값은 $10\ln 2=6.93147$ ps입니다. 여기서는 위의 고정 간격 Euler 방법이 아니라 simulator의 기본 적분 설정을 썼습니다. [ngspice 매뉴얼](https://ngspice.sourceforge.io/docs.html)에서 결과를 출력하는 시간 간격과 내부 계산에 허용하는 최대 시간 간격, 적분 방법을 구분해서 확인할 수 있습니다.

</details>

### 구하려는 전압을 알아야 전류를 계산할 수 있다면?

앞에서는 저항 전류가 양단의 전압 차이에 비례해서 매 시점에 선형 연립방정식을 한 번만 풀면 됐습니다. MOSFET이라면 어떨까요? 지금 구하려는 drain 전압이 전류식에 들어가는데, 그 전류에 따라 다시 drain 전압이 달라집니다. 간단한 비선형 소자 하나만 연결해도 비슷한 문제가 생깁니다.

출력과 ground 사이에 소자를 하나 더 연결하고, 전압이 양수일 때 이 소자에 $kv^2$만큼의 전류가 흐른다고 합시다. 여기서는 $k=1.25$ mA/V²로 둡니다. MOSFET의 전류식이 아니라 계산 방법을 확인하기 위해 정한 load입니다. 시간 간격에 따른 오차는 잠시 빼고 **DC** 해부터 구합니다. 저항의 conductance는 $0.5$ mS입니다. $v$에 V 단위의 수치를 넣고 전류를 mA로 나타내면 두 경로로 나가는 전류의 합은 다음과 같습니다.

$$
F(v)=0.5(v-0.8)+1.25v^2=0.
$$

$F$는 일단 가정한 전압에서 node로 들어오고 나가는 전류가 얼마나 차이 나는지를 나타내는 **residual**입니다. $v=0.8$ V라고 가정하면 저항을 통해 들어오는 전류는 없는데 load로 $0.8$ mA가 나갑니다. 전압을 너무 높게 잡은 겁니다.

{% include dtco/diagram.html unit="08" panel="2" %}

전압을 일단 정하면 전류는 계산할 수 있습니다. 그럼 전압을 얼마나 바꿔야 할까요? 처음 정한 전압에서 곡선에 접선을 그어 봅시다. 접선 위에서는 전압 변화량에 기울기를 곱하면 전류 변화량이 됩니다. Residual을 없애려면 전류가 $-F$만큼 변해야 하니 이 값을 기울기로 나누면 전압을 얼마나 바꿔야 할지 알 수 있습니다. 이 과정을 반복하는 게 **Newton's method**입니다.

$$
v^{(r+1)}=v^{(r)}-\frac{F(v^{(r)})}{F'(v^{(r)})}.
$$

$0.8$ V에서 기울기가 $2.5$ mA/V이므로 다음 추정값은 $0.48$ V입니다. 한 번 더 계산하면 약 $0.405$ V가 나옵니다. $0.4$ V에서는 저항을 통해 들어오는 전류와 load로 나가는 전류가 각각 $0.2$ mA로 같습니다. 여기서 $r$은 한 operating point를 구하기 위해 추정값을 몇 번 보정했는지를 나타냅니다. 시간이 그만큼 지난 게 아닙니다.

이때 transistor model이 회로의 정답까지 알 필요는 없습니다. 추정 전압 $v_\star$에서 전류와 기울기를 알려 주면 됩니다. 예를 들어 위의 load에 흐르는 전류를 접선으로 근사하면 다음 식이 됩니다.

$$
kv^2\approx (2kv_\star)v-kv_\star^2.
$$

첫째 항에서 전압에 곱한 계수가 conductance입니다. 상수항은 전류원으로 나타냅니다. 추정 전압이 양수일 때 상수항이 음수이므로 전류원에서 node로 전류가 들어옵니다. 두 항을 더하면 추정 전압에서 소자의 전류와 기울기가 모두 정확히 일치합니다. 따라서 나머지 회로까지 포함해 앞에서 저항 회로를 계산할 때처럼 선형 연립방정식을 풀 수 있습니다. 이렇게 새로 구한 전압으로 model에서 다시 전류와 기울기를 구합니다.

### 전압을 다시 계산하는 동안 시각은 그대로인 이유

이제 비선형 load를 그대로 둔 채 capacitor의 충전 전류까지 포함해 봅시다. 처음처럼 방전된 상태에서 시작해 $10$ ps 뒤의 전압을 구합니다. 이때 $C/h=0.5$ mS입니다. 새 전압을 $v$라고 쓰면 다음 식을 풀어야 합니다.

$$
F_h(v)=F(v)+0.5(v-0)=0.
$$

{% include dtco/diagram.html unit="08" panel="3" %}

DC 해였던 $0.4$ V를 그대로 넣어 보면 왜 답이 달라져야 하는지 알 수 있습니다. 이 전압에서는 저항을 통해 들어온 전류가 전부 비선형 load로 나갑니다. 그런데 지금 식에서는 capacitor에만 $0.2$ mA가 더 필요합니다. 따라서 새 해는 이보다 낮은 전압에서 찾아야 합니다.

Newton 방법으로 전압을 처음에 영으로 두면 residual은 $-0.4$ mA, 기울기는 $1$ mS이므로 첫 번째 보정 결과는 $0.4$ V입니다. 두 번 더 보정하면 차례로 $0.3$ V, 약 $0.29286$ V가 나옵니다. 모두 **같은 시점**의 전압을 구하는 중입니다. 추정값을 고치는 동안 직전 시점의 capacitor 전압은 계속 영으로 둡니다.

여기에는 두 가지 반복 과정이 있습니다. **안쪽**에서는 계산하려는 시점을 그대로 두고, 들어오는 전류와 나가는 전류의 차이가 충분히 작아질 때까지 전압을 고쳐 갑니다. **바깥쪽**에서는 다음 시점으로 넘어갈지, 추정한 오차가 너무 커서 시간 간격을 줄여 다시 계산할지 결정합니다. 이번 계산을 받아들이기로 한 뒤에야 capacitor 전압을 새 값으로 바꿔 저장합니다. 간격을 줄여 다시 계산할 때는 방금 버린 결과가 아니라 마지막으로 확정한 전압에서 출발합니다.

그래서 시간 간격이 너무 커서 생긴 오차는 안쪽에서 전압을 아무리 여러 번 고쳐도 해결되지 않습니다. 앞의 RC 회로에서도 매 시점의 식은 정확히 풀었는데 기준 전압에 도달한 시각은 틀렸습니다.

Node가 여러 개면 전압 하나가 바뀌어도 여러 node의 전류가 달라질 수 있습니다. 전류 차이 $F_i$가 전압 $v_j$에 따라 얼마나 변하는지 편미분해서 행렬의 $i$행 $j$열에 넣습니다. 이렇게 만든 **Jacobian**이 Newton 방법에서 기울기에 해당합니다. 저항만 봐도 한쪽 단자의 전압을 올리면 그쪽에서 나가는 전류는 늘고 반대쪽 단자에서 나가는 전류는 줄어듭니다. 그래서 한 시점의 전압을 구하는 동안에도 한쪽 전압을 고치면 두 node의 전류를 모두 다시 계산해야 합니다.

**디버깅 문제.** 각 단계의 전류 residual은 매우 작습니다. 그런데 최대 time step을 절반으로 줄였더니 측정한 delay가 $8\%$나 달라졌습니다. Newton 방법의 반복 횟수를 더 늘리면 해결될까요?

<details markdown="1">
<summary>오차의 원인을 세 가지로 나눠 봅시다</summary>

꼭 그렇지는 않습니다. 우선 입력 파형과 적분, 기준 전압을 지나는 시점을 구할 때의 시간 간격이 충분히 작은지 확인합니다. 관심 있는 값이 거의 변하지 않을 때까지 간격을 줄여 가며 비교합니다. 반면 residual이 크다면 특정 시점의 연립방정식을 제대로 풀지 못했다는 뜻일 수 있습니다. 두 검사 모두 통과해도 소자의 전류식이나 전하식 자체가 부정확할 수 있습니다. 수치해가 수렴했다는 사실만으로 transistor model까지 검증할 수는 없습니다.

</details>

처음의 두 계산에서 시간 간격을 더 줄여도 $18.4$ ps라는 값이 달라지지 않는다고 합시다. 그래도 아직은 주어진 식을 잘 풀었는지만 확인한 셈입니다. 만약 소자 model이 측정한 DC 전류까지 모두 정확히 재현한다면 어떨까요? Inverter 두 개를 차례로 연결했을 때의 delay도 정확히 예측할 수 있을까요?

## DC 전류만으로는 알 수 없는 소자 특성
{: #unit-09 }

첫 번째 inverter의 출력을 두 번째 inverter의 입력에 연결합니다. 이제 두 번째 inverter를 전류표로 바꿔 봅시다. 단자에 어떤 전압을 걸더라도 DC에서 각 단자에 흐르는 전류를 정확하게 찾아낼 수 있는 표입니다. Newton 방법을 쓸 수 있도록 측정점 사이도 매끄럽게 보간했습니다. Gate oxide를 통과하는 leakage는 무시합니다. 이 표로 계산하면 첫 번째 inverter가 두 번째 inverter의 입력에 전류를 얼마나 공급해야 할까요?

전압이 일정할 때 gate 전류는 영입니다. 표에는 모든 전압에서 영이라고 적혀 있으니 이 표만으로 계산하면 전압을 바꾸는 도중에도 영이라고 나옵니다. 이대로라면 두 번째 inverter를 아예 떼어 내도 첫 번째 inverter의 출력 파형은 달라지지 않습니다.

실제로는 두 번째 inverter의 gate에 전하가 더 쌓이려면 첫 번째 inverter에서 배선을 따라 전류가 흘러야 합니다. 이때 전자가 oxide를 통과할 필요는 없습니다. DC 전류를 더 촘촘히 측정해도 이 전류를 구할 수는 없습니다. 표에 빠져 있는 건 **전압이 바뀔 때 단자의 전하량이 얼마나 달라지는지**입니다.

{% include dtco/diagram.html unit="09" %}

### 소자 내부의 물리량 중 회로 계산에 필요한 정보는?

Gate를 충전하는 데 필요한 전하량을 알려면 소자 내부의 전하 분포를 직접 구해 볼 수 있습니다. **Technology computer-aided design**(TCAD)에 쓰이는 소자 simulator는 반도체 내부를 작은 영역으로 나눠 계산합니다. Drift-diffusion 계산이라면 contact에 걸린 전압과 물질의 특성을 반영해 각 위치의 전위와 전자, hole이 이동하는 양을 구합니다. 소자 내부의 어느 부분에서 전압이 얼마나 떨어지는지도 확인할 수 있습니다.

소자 안의 여러 지점에서 전위나 전자 밀도 같은 미지수를 구하려면 계산할 위치와 이웃한 지점 사이의 연결 관계를 정해야 합니다. 이렇게 만든 격자가 **mesh**입니다. Poisson 방정식은 전하 분포와 전위의 관계를 나타냅니다. 이 전위에서 전자와 hole이 어떻게 이동하고 각 위치의 밀도가 어떻게 달라지는지는 transport 식과 continuity 방정식으로 계산합니다. Contact에 거는 전압을 바꾸면 전위와 전하 분포가 모두 바뀔 수 있습니다. [DEVSIM 예제](https://devsim.net/examples_short.html)에서 electrostatics만 풀면 되는 capacitor와 carrier transport까지 계산하는 diode를 비교해 볼 수 있습니다.

### 구조가 다른 두 소자에 같은 전류가 흐르는 경우

회로의 전류를 구할 때도 소자 내부의 전위 분포를 이렇게 자세히 알아야 할까요? 평행한 두 전극 사이에 서로 다른 절연막을 한 겹씩 쌓았습니다. 가장자리에서 전기장이 휘는 효과와 절연막에 갇힌 전하는 무시합니다. 두 막의 두께 $d$와 면적 $S$는 같고, 첫 번째 막의 permittivity는 두 번째 막의 두 배입니다. 한 겹씩 따로 떼어 두께 $d$인 capacitor를 만들면 각각의 capacitance는 $C_i=\epsilon_i S/d$입니다. 그 값이 각각 $6$ fF, $3$ fF가 되도록 치수를 정했다고 합시다.

{% include dtco/diagram.html unit="09" panel="2" %}

두 막의 경계에 free charge가 없으므로 경계에 수직인 electric displacement는 양쪽에서 같습니다. 양극의 전하량이 $Q$라면 각 막 안의 전기장 크기는 $Q/(\epsilon_i S)$입니다. 여기에 두께를 곱하면 각 막에 걸리는 전압을 구할 수 있습니다. 두 전압을 더하면 다음과 같습니다.

$$
\begin{aligned}
V&=\frac{Q}{C_1}+\frac{Q}{C_2},\\
C_{\rm eq}&=\frac{Q}{V}
=\frac{C_1 C_2}{C_1+C_2}.
\end{aligned}
$$

두 단자 사이에 $0.6$ V를 걸어 봅시다. 전체 capacitance는 $2$ fF이고 전하량은 $1.2$ fC입니다. 그런데 내부를 보면 각 막에 걸리는 전압은 $0.2$ V와 $0.4$ V입니다. 두 번째 막의 전기장 크기는 첫 번째 막의 두 배입니다. 이 둘을 전체 capacitance가 같은 균일한 절연막 하나로 바꾸면 전기장의 차이는 사라집니다. 그래도 충전 전류는 똑같습니다. 어느 구조에서든 단자 전압을 영에서 같은 최종값까지 $20$ ps 동안 일정한 속도로 올리려면 $60$ µA가 필요합니다.

두 막을 capacitor 하나로 바꿔도 충전 전류는 정확히 구할 수 있지만 어느 막에 더 강한 전기장이 걸리는지는 알 수 없습니다. 각 막의 전기장을 알아도 어느 쪽에서 먼저 절연 파괴가 일어날지는 단정할 수 없습니다. 물질에 따라 견딜 수 있는 전기장의 세기가 다르기 때문입니다.

### SPICE가 compact model에서 얻는 정보

SPICE에서 추정 전압을 고칠 때마다 소자 내부의 전위와 전하 분포를 처음부터 다시 구할 필요 없이, 단자에서 보이는 특성을 식으로 나타낸 게 **compact model**입니다. MOSFET이라면 capacitance 하나로는 부족합니다. Drain 전압의 변화가 gate 전류에도 영향을 줄 수 있고, 모든 단자의 전압이 일정할 때도 channel에는 전류가 흐를 수 있습니다.

각 단자의 전압을 모은 벡터를 $\mathbf V$, 소자 치수나 mobility 같은 parameter를 모은 벡터를 $\boldsymbol{\theta}$라고 합시다. 전류의 양의 방향은 단자 $i$를 통해 소자로 들어오는 쪽입니다. 온도를 고정하고 지금의 단자 전압을 충분히 오래 유지했을 때 전하량이 얼마일지 생각해 봅시다. 전압이 바뀌는 도중에도 매 순간 그 값만큼 전하가 쌓여 있다고 보는 게 **quasi-static** 근사입니다. 이때 단자 전류는 다음과 같습니다.

$$
I_i=I_{i,\rm cond}(\mathbf V;\boldsymbol{\theta})
+\frac{dQ_i(\mathbf V;\boldsymbol{\theta})}{dt}.
$$

첫째 항은 channel 전류나 model에 포함된 leakage처럼 단자 전압이 일정해도 흐를 수 있는 전류입니다. 둘째 항은 단자 전압이 바뀌면서 전하량도 달라질 때 그 단자로 드나드는 전류입니다. 앞에서 DC 전류표로는 설명할 수 없었던 gate의 충전 전류가 바로 이 항에 들어갑니다.

Backward Euler를 쓰면 둘째 항은 $(Q_i^{n+1}-Q_i^n)/h$입니다. 이때 추정 전압 $V_j$를 바꾸면 이 전류가 얼마나 변하는지 나타내는 기울기는 $(\partial Q_i/\partial V_j)/h$입니다. 단자가 여러 개일 때는 이 값이 앞의 RC 회로에서 capacitor를 대신하던 conductance 역할을 합니다. Model에서 전하량이 불연속적으로 바뀌면 time step을 줄일수록 순간적으로 더 큰 전류가 나타납니다.

Bias가 너무 빨리 바뀌어 channel 전하량이 그 변화를 따라가지 못하면 지금의 전압만으로 전하량을 정할 수 없습니다. **Non-quasi-static** model은 시간에 따라 따로 변하는 내부 변수를 도입해 이런 효과를 반영할 수 있습니다.

<details markdown="1">
<summary>Gate 전압이 일정해도 drain 전압이 변하면 gate에 전류가 흐를까?</summary>

Gate와 drain 사이에 coupling capacitor $C_{gd}$ 하나만 있다고 합시다. Gate 쪽 전하량은 $Q_g=C_{gd}(V_g-V_d)$입니다. $C_{gd}=1$ fF일 때 gate 전압을 고정하고 drain 전압을 $0.6$ V 내리면 gate 쪽 전하량은 $0.6$ fC 늘어납니다. 이 변화가 $20$ ps 동안 일어났다면 gate 전압을 일정하게 유지하는 전원이 이 경로에 평균 $30$ µA를 공급한 셈입니다. 전자가 oxide를 통과할 필요는 없습니다.

단자가 여러 개일 때도 quasi-static 근사에서 전하량을 시간에 대해 미분하면 chain rule에 따라 다음 식이 나옵니다.

$$
\frac{dQ_i}{dt}=\sum_j
\frac{\partial Q_i}{\partial V_j}\frac{dV_j}{dt}.
$$

앞의 capacitor에서 gate 쪽 전하량을 각 단자 전압에 대해 편미분하면 $+C_{gd}$와 $-C_{gd}$입니다. 두 전압을 똑같이 올리면 전하량은 그대로입니다. Drain 쪽은 두 부호가 모두 반대여서 두 단자의 충전 전류를 더하면 영입니다. 앞에서는 전압의 기준을 바꿔도 결과가 같은지, 뒤에서는 전하가 보존되는지를 확인한 겁니다.

</details>

### FinFET의 gate 전압과 전하량은 어떻게 연결될까?

FinFET의 단면도를 보면 얇은 반도체를 세워 놓은 모양의 fin에 channel이 생깁니다. Gate 전극 하나가 fin의 양옆과 윗면을 모두 덮을 수 있습니다. **Common multi-gate**는 이 여러 면을 전기적으로 함께 제어한다는 뜻입니다. 회로에서 보면 여전히 gate 단자는 하나입니다.

[Berkeley의 BSIM-CMG](https://www.bsim.berkeley.edu/models/bsimcmg/)는 surface potential을 이용해 소자의 특성을 계산합니다. **Surface potential**은 gate dielectric과 반도체의 경계에서 반도체 쪽의 전위를 일정한 기준에 대해 나타낸 값입니다. Gate에 걸어 준 전압이 전부 반도체 안에 걸리지는 않습니다. Dielectric 양단에 걸리는 전압은 전하량에 따라 달라지고, 그 전하량은 다시 반도체 내부 전위에 따라 달라집니다.

이 model은 channel의 source 쪽 끝과 drain 쪽 끝에서 전위와 전하량의 관계를 해석식으로 구합니다. Body가 얇으면 inversion charge가 표면 부근에만 모이지 않고 반도체 안쪽까지 분포할 수 있습니다. BSIM-CMG는 이런 **volume inversion**도 고려합니다. 회로 계산에 쓰려면 한 가지 on-state bias뿐 아니라 weak inversion부터 strong inversion에 이르는 구간에서 전하량과 전류를 모두 설명할 수 있어야 합니다.

Gate를 가로지르는 단면에서 파란 점은 표면 전위 $\psi_s$를 읽을 수 있는 한 지점입니다. Source와 drain은 fin을 따라 **단면의 앞뒤**에 있습니다. 같은 단자 전압에서 drift-diffusion으로 계산하면 fin의 길이 방향과 단면 곳곳에서 전위 $\phi$와 전자, 정공 농도 $n,p$를 구할 수 있습니다. 반면 BSIM-CMG는 gate 전압과 channel 양 끝의 표면 전위가 어떻게 연결되는지 계산합니다. Channel을 따라 inversion charge가 어떻게 달라지는지에 따라 전도 전류가 달라집니다. 이 전하를 적분해 각 단자에 나누면 단자를 충전하는 데 필요한 전류도 구할 수 있습니다. 두 방법 모두 단자 전류와 전하량을 구할 수 있지만, 여기서 fin 내부의 전기장 분포까지 알 수 있는 건 공간을 격자로 나누어 푼 쪽입니다.

### Conductance가 같은데 충전 시간은 왜 다를까?

길이를 아는 channel에 일정한 전류가 흐르고, 전하의 drift 속력이 위치에 따라 거의 변하지 않는다고 합시다. 전하가 channel을 한 번 통과하는 동안 drain을 지난 전하량은 channel 안에서 이동 중인 전하량과 같습니다. 따라서 이동 속력을 알면 전류를 재서 전하량을 구할 수 있습니다. 반대로 전하량이 다른 두 소자에서 같은 전류가 흐를 수도 있을까요? Fin 구조는 잠시 접어 두고 평면 구조의 long-channel NMOS가 strong inversion 상태에 있다고 합시다. Mobility $\mu$는 일정하고, 단위 면적당 oxide capacitance는 $C_{\rm ox}$, channel 폭은 $W$, 길이는 $L$입니다. Source를 ground에 연결하고 overdrive를 $U=V_{GS}-V_T>0$로 정의합니다.

$V_{DS}$가 아주 작으면 단위 면적당 inversion charge의 크기는 channel 전체에서 거의 $C_{\rm ox}U$로 일정합니다. Channel을 따라 걸리는 전기장의 크기는 약 $V_{DS}/L$입니다. 여기에 mobility를 곱하면 drift 속력이 나옵니다. 단위 면적당 전하량에 이 속력과 폭을 곱하면 전류이고, 다시 작은 drain 전압으로 나누면 conductance를 구할 수 있습니다. 반면 **전하량**을 구할 때는 단위 면적당 전하량에 channel 면적을 곱하면 됩니다.

$$
\begin{aligned}
G_{\rm ch}=\left.\frac{\partial I_D}{\partial V_{DS}}\right|_{0}
&\approx \mu C_{\rm ox}\frac{W}{L}U=\beta U,\\
\lvert Q_{\rm ch}\rvert &\approx C_{\rm ox}WL\,U.
\end{aligned}
$$

$G_{\rm ch}$은 drain bias가 작을 때 전류가 얼마나 잘 흐르는지를 나타내는 conductance입니다. 둘째 줄은 channel 안에서 움직일 수 있는 전하의 총량입니다. 전하가 이동하는 속도를 정하는 mobility는 첫째 줄에만 들어가지만, 이동할 수 있는 전하량을 정하는 oxide capacitance는 두 식에 모두 들어갑니다. 위 식은 두 물리량을 비교하기 위한 charge-sheet 근사식으로, BSIM-CMG의 식 자체는 아닙니다.

$\beta=2$ mA/V²이고 $C_{\rm ox}WL=4$ fF라고 합시다. $U=0.5$ V일 때 channel conductance는 $1$ mS이고 mobile charge의 크기는 $2$ fC입니다. 아래 실험에서 기준값을 선택한 뒤 $C_{\rm ox}$만 $25\%$ 늘려 보세요. 두 그래프 모두 기울기가 커집니다. 이제 threshold는 그대로 두고 mobility만 원래 값의 $80\%$로 낮춰 보세요. $1.25\times0.8=1$이므로 conductance 곡선은 다시 겹칩니다. 하지만 channel의 전하량은 $2.5$ fC로 늘어난 채 그대로입니다. 이 근사에서 overdrive가 같다면 mobility에 따라 carrier의 drift 속력은 달라져도 inversion charge는 달라지지 않습니다.

{% include dtco/experiment.html lab="09" %}

그럼 충전 시간은 얼마나 달라질까요? Drain bias를 아주 작게 유지하면서 $U$를 $0.25$ V에서 $0.50$ V까지 올려 봅시다. 양 끝 모두 strong inversion이고, mobile charge가 변한 만큼 gate 쪽에 반대 부호의 전하가 쌓이며 나머지 전하량 변화는 무시할 수 있다고 가정합니다. 두 경우에 gate에 더 공급해야 하는 전하는 각각 $4\times0.25=1$ fC와 $5\times0.25=1.25$ fC입니다. Driver가 일정하게 $50$ µA를 공급하면 충전에 각각 $20$ ps와 $25$ ps가 걸립니다. 입력 전압이 이 구간을 지나는 데 걸리는 시간이지 inverter 전체의 delay는 아닙니다.

두 입력에 모두 배선의 capacitance가 $16$ fF씩 추가된다면 같은 만큼 전압을 올리는 데 각각 $4$ fC가 더 필요합니다. 충전 시간은 $100$ ps와 $105$ ps가 됩니다. 소자 자체의 capacitance가 $25\%$ 늘어도 전체 충전 시간은 이제 $5\%$만 늘어납니다. 배선 때문에 시간 차이가 비율로는 작아졌어도 conductance만으로 두 소자를 구별할 수 없다는 점은 그대로입니다. 실제로 dielectric을 바꾸면 threshold나 mobility, leakage도 달라질 수 있습니다.

<details markdown="1">
<summary>Drain bias가 작지 않을 때의 전류식도 구해 보면</summary>

Gradual-channel model에서 위치에 따른 channel 전압을 $V(x)$라고 합시다. Pinch-off가 일어나기 전에는 단위 면적당 전하량의 크기를 $C_{\rm ox}[U-V(x)]$로 근사합니다. Drift가 지배적이고 channel을 따라 전류가 일정하다면 다음 관계가 성립합니다.

$$
I_D\,dx=\mu W C_{\rm ox}[U-V(x)]\,dV.
$$

Source에서 drain까지 적분하면 $I_D=\beta(UV_{DS}-V_{DS}^2/2)$입니다. 이 식은 $0\le V_{DS}\le U$에서 적용할 수 있습니다. Drain 전압이 영일 때의 기울기가 앞에서 구한 conductance입니다. 이 이상적인 전류 곡선 전체를 알아도 두 물리량의 곱만 알 수 있다는 사실은 달라지지 않습니다. Short channel에서 나타나는 velocity saturation과 drain-induced barrier lowering을 설명하려면 다른 항도 필요합니다.

</details>

### Channel 전하량을 source와 drain에 어떻게 배분할까?

두 inverter 사이의 배선에는 두 번째 inverter의 gate뿐 아니라 첫 번째 inverter의 **drain**도 연결됩니다. 이 배선에 드나드는 전류를 계산하려면 transistor마다 전체 전하량이 얼마인지뿐 아니라 drain 쪽 전하량이 얼마나 바뀌었는지도 알아야 합니다.

전체 전하량은 같은데 한쪽은 source 부근에, 다른 쪽은 drain 부근에 전하가 몰려 있다고 합시다. 무조건 절반씩 나누면 이 차이가 사라집니다. $q(x)$를 부호까지 포함한 **단위 길이당** mobile charge로 놓고 source 쪽을 $x=0$으로 정합니다. [Ward-Dutton partition](https://docenti.ing.unipi.it/~a008309/mat_stud/PSM/Archive/2020/Optional_Material/articles/Dutton_Ward_JSSC_1978_charge_oriented_cap_model.pdf)에서는 위치에 따라 두 단자에 다음과 같은 가중치를 줍니다.

$$
\begin{aligned}
Q_D&=\int_0^L \frac{x}{L}q(x)\,dx,\\
Q_S&=\int_0^L\left(1-\frac{x}{L}\right)q(x)\,dx.
\end{aligned}
$$

{% include dtco/diagram.html unit="09" panel="3" %}

어느 위치에서나 두 가중치를 더하면 하나가 됩니다. 따라서 $Q_S+Q_D$는 전체 channel 전하량과 같습니다. 전하를 보존하는 intrinsic model에서는 이 전하와 합해서 영이 되도록 gate와 body에도 전하가 분포합니다. 위의 가중치는 단자별 전하량을 계산하기 위한 값입니다. 전자 하나가 어느 contact로 빠져나갈 확률을 뜻하지는 않습니다.

예를 들어 source에서 drain까지 거리의 사분의 일 지점에 있는 짧은 구간에 $-0.04$ fC가 있다고 합시다. 이 중 $-0.03$ fC를 source에, $-0.01$ fC를 drain에 배분합니다. 아래 코드는 channel을 잘게 나누고 각 구간의 중간 지점에서 전하 밀도를 구해 이 계산을 반복합니다. 앞의 strong inversion 예에서는 단위 면적당 전하량을 썼습니다. 여기에 폭을 곱하면 단위 길이당 전하량이 되고, 다시 각 구간의 길이를 곱하면 두 단자에 나눠 배분할 전하량이 됩니다.

```python
def partition(taper, n=1000):
    # Position in units of L; signed charge per unit fractional length in fC.
    qs = qd = 0.0
    for i in range(n):
        u = (i + 0.5)/n
        dq = -2*(1 - taper*u)/n
        qs += (1 - u)*dq
        qd += u*dq
    return qs, qd

for taper in (0, 1):
    qs, qd = partition(taper)
    assert abs(qs + qd + 2 - taper) < 1e-10
    print("Source, drain (fC):", qs, qd)
```

**코드를 검증해 봅시다.** 전하가 균일할 때와 drain 쪽으로 갈수록 줄어들 때는 전체 전하량부터 다릅니다. 각 경우에 **전체 전하 중 drain에 배정한 비율**은 얼마인가요? 두 단자의 전하를 더한 값이 분포를 적분한 결과와 같은지도 확인해 보세요. 합만 비교하면 무조건 절반씩 나누는 코드도 검사를 통과합니다.

<details markdown="1">
<summary>직접 적분한 값과 코드의 결과를 비교해 보세요</summary>

균일한 분포에서는 두 단자에 절반씩 배정합니다. 삼각형 분포에서는 source에 삼분의 이, drain에 나머지 삼분의 일을 배정합니다. 위치를 $u=x/L$로 정규화하면 source 쪽의 피적분 함수는 $(1-u)^2$, drain 쪽은 $u(1-u)$입니다. 적분값은 각각 $1/3$과 $1/6$입니다. 여기에 $-2$ fC를 곱하면 $-2/3$, $-1/3$ fC가 됩니다. 두 값을 더하면 부호까지 고려한 삼각형의 면적과 같습니다. 반복문 안의 검증식은 이 합을 확인합니다. 여기서는 코드를 검증하려고 삼각형 분포를 썼습니다. Saturation 영역에서 항상 이런 분포가 되는 건 아닙니다.

</details>

### SPICE에서 소자 하나만 바꾸려면 어디를 고쳐야 할까?

두 계산 결과가 다르면 mobility를 조절하기 전에 먼저 파일을 비교해 봅시다. 쓰는 식이 다를 수도 있고 그 식에 대입한 값이 다를 수도 있습니다. 회로 연결부터 다른 경우도 있습니다. 간단한 SPICE netlist에서는 이 정보가 몇 줄 안에 함께 들어 있는 경우가 많습니다.

소자의 전류와 전하량을 구하는 식은 **model implementation**에 들어 있습니다. Simulator에 내장돼 있기도 하고, analog 소자의 동작을 기술하는 언어인 Verilog-A로 구현하기도 합니다. **Model card**에는 어떤 옵션을 쓸지, 식에 어떤 수치를 넣을지 지정합니다. **Instance**는 회로에 연결된 개별 소자입니다. 여기서 각 단자를 어디에 연결할지, gate 길이나 fin 개수는 얼마로 할지 정합니다.

예를 들어 inverter netlist에서 `.model NM`으로 시작하는 줄은 NMOS model을 고르고 이 model을 쓰는 소자들이 공유할 parameter를 정합니다. `Mn out in 0 0 NM`으로 시작하는 줄은 그중 소자 하나를 나타냅니다. Drain은 출력에, gate는 입력에, source와 body는 ground에 연결합니다. 이 줄에서 폭을 바꾸면 이 transistor만 바뀝니다. 반면 여러 소자가 함께 쓰는 model을 수정하면 다른 소자까지 달라질 수 있습니다. Model card가 있어도 그 card와 호환되는 구현이 없으면 실행할 수 없습니다.

<details markdown="1">
<summary>공개된 sample card 읽어 보기</summary>

[BSIM-MG 105 NMOS 예제(ngspice 39.3에 포함)](https://sources.debian.org/src/ngspice/39.3%2Bds-1/examples/adms/bsimcmg/modelcard.nmos/)를 열어 보세요. 파일 첫머리에 model 구현을 시험하는 용도로만 쓰라고 명시되어 있습니다. 용도별로 나눠 읽어 보면 다음과 같습니다.

- HFIN과 EOT는 각각 fin 높이와 equivalent oxide thickness입니다. U0와 VSAT은 low-field mobility와 saturation velocity에 관련된 항목입니다.
- RDSW는 series resistance, CGSO와 CGDO는 overlap capacitance에 관련된 항목입니다. 소자 치수나 model 옵션을 확인하지 않은 채 각 값을 그대로 저항이나 capacitor 하나의 값으로 쓰면 안 됩니다.
- RTH0와 CTH0가 있지만 SHMOD는 영입니다. 파일에 열 관련 parameter가 있다고 해서 self-heating 계산을 켜 둔 건 아닙니다.

실행할 때는 [ngspice OSDI 예제](https://sourceforge.net/p/ngspice/ngspice/ci/master/tree/examples/osdi/bsimcmg/)를 참고해 구현 버전과 지원하는 옵션, 단자 순서를 확인하세요. 소자 바깥에 어떤 capacitance를 더할지 결정할 때도 [intrinsic charge model](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=43)과 [fringe capacitance 옵션](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=53)을 먼저 확인해야 합니다.

</details>

앞의 long-channel 예에서 소자 치수와 threshold를 알고, mobile charge가 변한 만큼 gate에 반대 부호의 전하가 쌓인다면 gate 전압에 따른 전하량 변화로 oxide capacitance를 구할 수 있습니다. 이제 **channel 자체의 conductance**를 알면 mobility도 구할 수 있습니다. 그런데 측정용 probe는 소자 바깥에 있습니다. 측정한 저항 중 channel이 차지하는 몫은 얼마일까요?

## 측정값에 맞춘 모델을 다른 조건에서 검증하기
{: #unit-10 }

Gate 전압을 고정하고 drain bias가 영에 가까운 곳에서 저항을 재니 $1.3$ kΩ이 나왔습니다. 공정을 바꿔서 channel 앞뒤의 access 영역에서 저항을 줄일 수 있다면 얼마나 효과가 있을까요? 같은 측정값을 설명하는 두 model을 비교해 봅시다.

| Model | Access | Channel | 합계 |
| --- | ---: | ---: | ---: |
| A | $0.3$ kΩ | $1.0$ kΩ | $1.3$ kΩ |
| B | $0.8$ kΩ | $0.5$ kΩ | $1.3$ kΩ |

A에서는 전체 저항의 대부분이 channel에서 생깁니다. B에서는 오히려 channel 밖의 저항이 더 큽니다. 두 model 모두 simulator에 넣어 계산할 수 있다면 어느 쪽의 예측을 믿어야 할까요?

{% include dtco/diagram.html unit="10" %}

### 두 model의 예측이 달라지는 조건 찾기

먼저 어떻게 잰 저항인지부터 확인해 봅시다. Gate와 body의 bias를 고정하고 drain 전압을 아주 조금 바꿉니다. 전압 변화량을 영에 가깝게 줄여 갈 때 $\Delta V_{DS}/\Delta I_D$가 접근하는 값이 incremental resistance입니다. 예를 들어 drain bias가 영에 가까운 곳에서 전압을 $1.3$ mV 바꿨더니 전류가 $1$ µA만큼 변했다고 합시다. 이 구간에서 전압과 전류가 선형 관계라면 저항은 $1.3$ kΩ입니다. 측정기로 알 수 있는 건 **두 probe 사이**에서 전압이 얼마나 떨어졌느냐입니다. 소자 안에서 channel이 시작되는 지점에 따로 probe를 댄 건 아닙니다.

Channel은 그대로 두고 access resistance만 $20\%$ 줄였다고 합시다. A로 계산하면 전체 저항이 $0.06$ kΩ 줄지만 B로 계산하면 $0.16$ kΩ 줄어듭니다. 지금 측정한 값은 똑같이 설명해도 공정을 바꿨을 때의 효과는 이렇게 다르게 예측합니다.

**Access resistance**는 외부의 source와 drain 단자에서 실제 channel까지 이어지는 두 경로의 저항입니다. Gate 전압을 바꿔도 두 저항의 합 $R_{\rm ext}$와 channel의 mobility가 모두 일정하다고 가정합니다. Drain bias가 영이면 channel에 DC 전류가 흐르지 않으므로 access 영역의 전압 강하도 없습니다. 이때 drain 전압을 아주 조금 바꾸면 두 access 영역과 channel에 같은 전류가 흐릅니다. 각 구간에서 전압이 떨어진 만큼을 더하면 전체 전압 변화량이 되므로 각 구간의 incremental resistance도 더할 수 있습니다.

Strong inversion 상태에서 channel conductance를 $G_{\rm ch}=\beta U$로 근사합니다. Overdrive는 $U=V_{GS}-V_T>0$이고 threshold는 알고 있다고 가정합니다. Channel 저항은 conductance의 역수입니다.

$$
R(U)=R_{\rm ext}+\frac{a}{U},
\qquad a=\frac{1}{\beta}.
$$

저항은 kΩ, overdrive는 V 단위로 계산합니다. $U=0.5$ V일 때 표에 있는 저항을 대입하면 $a$는 A에서 $0.50$, B에서 $0.25$ kΩ·V입니다. 이제 strong inversion이 유지된다고 가정하고 gate 전압을 낮춰 $U=0.25$ V로 맞춥니다. A의 예측값은 $2.3$ kΩ, B의 예측값은 $1.8$ kΩ입니다.

이 model에서는 overdrive를 절반으로 낮추면 channel 저항은 두 배가 되지만 access 영역의 저항은 그대로입니다. 그래서 같은 bias에서 아무리 정밀하게 다시 측정해도 알 수 없던 차이가 bias를 바꾸면 드러납니다.

### 측정값이 정확히 맞아도 모르는 것

표에는 두 가지 경우만 적었지만 같은 측정값을 설명하는 조합은 훨씬 많습니다. 전체 저항보다 작은 양수 중에서 access resistance $r$을 임의로 정하고 $a=(1.3-r)\times0.5$로 두면 첫 번째 측정값을 그대로 재현할 수 있습니다. 아래에서 access resistance를 조절할 때도 이 식에 따라 channel 저항을 정하는 계수가 자동으로 바뀝니다.

{% include dtco/diagram.html unit="10" panel="2" %}

이 그림의 두 축은 bias와 전류가 아니라 두 parameter입니다. 점 하나가 곧 하나의 model입니다. 첫 번째 bias에서 $r$을 $0.1$ kΩ 늘리는 대신 $a$를 $0.05$ kΩ·V 줄이면 전체 저항은 같습니다. 그런데 두 번째 bias에서 똑같이 바꾸면 전체 저항이 $0.1-0.05/0.25=-0.1$ kΩ만큼 달라집니다. 이번에는 두 효과가 서로 상쇄되지 않습니다.

$0.50$ V 버튼을 누르면 첫 번째와 같은 조건에서 한 번 더 재는 셈입니다. Access resistance를 바꾸면 첫 번째 측정값에 맞춰 channel 저항도 자동으로 바뀝니다. 그래프에서 곡선의 모양은 달라져도 측정점에서는 여전히 두 저항값의 차이가 영입니다. 이제 $0.48$ V와 $0.25$ V 버튼을 차례로 눌러 보세요. 두 버튼 모두 A와 B를 비교합니다. 두 곡선은 그대로인데 세로선이 움직이면서 어느 위치에서 두 저항값을 비교하는지가 달라집니다. 두 소자가 모두 strong inversion 상태라면 overdrive가 더 낮은 조건에서 측정해야 차이를 쉽게 확인할 수 있습니다.

{% include dtco/experiment.html lab="10" %}

두 조건 중 overdrive가 더 낮은 쪽에서 측정한 결과가 $2.3$ kΩ이라고 합시다. 저항 $R$을 세로축에, $1/U$를 가로축에 놓으면 기울기가 $a$이고 세로축 절편이 $R_{\rm ext}$인 직선이 나옵니다. 두 식을 빼면 $a=(2.3-1.3)/(4-2)=0.5$ kΩ·V입니다. 이를 원래 식에 넣으면 $R_{\rm ext}=0.3$ kΩ입니다. 세 번째 측정점인 $U=0.4$ V는 계산에 쓰지 않고 검증용으로 남겨 둡니다. 이때의 예측값은 $1.55$ kΩ입니다.

이렇게 model을 정해 놓고 관측값을 재현하는 parameter를 구하는 과정을 **parameter extraction**이라고 합니다. 주어진 관측값만으로 서로 다른 parameter 조합을 구분할 수 있는지는 **identifiability**의 문제입니다. 지금은 두 측정값을 가지고 세 번째 조건에서의 저항을 예측했을 뿐입니다. 맞는지 확인하려면 그 조건에서 따로 저항을 재야 합니다. 예측이 정확히 들어맞더라도 같은 결과가 나오는 물리적 이유가 하나뿐이라는 뜻은 아닙니다.

Threshold를 알고 mobility가 일정하다고 가정한 덕분에 access resistance와 channel 저항을 따로 구할 수 있었습니다. 하지만 channel 저항을 정하는 계수는 mobility와 oxide capacitance의 곱에 반비례합니다. 이 model에서는 gate 전압을 아무리 다양하게 바꿔도 저항만 재서는 **이 두 물리량**을 구분할 수 없습니다. 그래서 앞에서처럼 전하량도 따로 측정해야 합니다.

Mobility가 일정하다면 overdrive를 키울수록 channel 저항은 영에 가까워집니다. 그래서 가로축을 overdrive의 역수로 잡았을 때 세로축의 절편을 전부 access resistance로 해석했습니다. 세 번째 측정점까지 이 직선 위에 있다면 절편을 이렇게 해석해도 된다는 뜻일까요? 아니면 저항이 직선을 따라 변한다는 사실만 확인한 걸까요? Overdrive가 커질수록 mobility가 $\mu(U)=\mu_0/(1+\theta U)$로 낮아지는 소자를 생각해 봅시다. $\mu_0$를 기준으로 앞의 계수 $a$를 정하면 channel 저항은 다음과 같습니다.

$$
R_{\rm ch}(U)=\frac{a(1+\theta U)}{U}=\frac{a}{U}+a\theta.
$$

$a=0.5$ kΩ·V이고 $\theta=0.6$ V⁻¹이면 channel 저항에만 벌써 $0.3$ kΩ의 상수항이 생깁니다. Access resistance가 영이어도 앞의 세 값이 모두 나옵니다. 같은 소자에서 gate 전압을 더 촘촘히 바꿔 가며 측정해도 절편에서 두 저항의 몫을 구분할 수 없습니다. 이때는 길이가 다른 소자들을 비교하는 방법이 있습니다.

### 측정점을 두 곳으로 잡아도 간격이 너무 작으면?

다시 mobility가 일정한 model로 돌아갑시다. Parameter를 열벡터로 쓰면 측정 한 번에 행이 하나씩 생깁니다. 위와 같은 단위를 쓰면 처음 두 측정값으로 다음 식을 세울 수 있습니다.

$$
\begin{bmatrix}1&2\\1&4\end{bmatrix}
\begin{bmatrix}R_{\rm ext}\\a\end{bmatrix}
=\begin{bmatrix}1.3\\2.3\end{bmatrix}.
$$

아래 행에서 위 행을 빼면 상수 항이 없어집니다. 만약 두 번 모두 같은 bias에서 측정했다면 두 미지수가 **모두** 사라졌을 겁니다. 같은 측정을 반복하면 무작위 오차를 줄이는 데는 도움이 되지만, 없던 식이 하나 더 생기지는 않습니다. 아래 코드에서는 `rank`를 보고 독립적인 조건이 두 개 있는지 확인합니다. 측정 오차가 있어 여러 행을 동시에 만족할 수 없을 때 [NumPy의 least-squares solver](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)는 저항의 오차를 제곱해 더한 값이 가장 작아지도록 계수를 구합니다.

```python
import numpy as np

def extract(overdrive, resistance):
    u = np.asarray(overdrive, dtype=float)
    design = np.column_stack((np.ones_like(u), 1/u))
    coeff, _, rank, _ = np.linalg.lstsq(design, resistance, rcond=None)
    if rank < 2:
        raise ValueError("Cannot separate access and channel")
    return coeff

r, a = extract([0.5, 0.25], [1.3, 2.3])
print("Access (kΩ), slope (kΩ V):", r, a)
assert np.isclose(r + a/0.4, 1.55)
for second in (0.49, 0.25):
    # Add the same +0.01 kΩ error to the second observation.
    print(second, extract([0.5, second], [1.3, 0.3 + 0.5/second + 0.01]))
```

<details markdown="1">
<summary>서로 다른 두 점을 측정하고도 결과가 크게 틀릴 수 있는 이유</summary>

두 번째 저항을 실제보다 $0.01$ kΩ 높게 측정하면 기울기가 $0.01/(1/U_2-1/U_1)$만큼 달라집니다. 두 번째 overdrive로 $0.49$ V를 쓰는 경우와 $0.25$ V를 쓰는 경우를 비교해 보세요. 두 측정점이 가까워지면 기울기 오차가 $0.005$에서 $0.245$ kΩ·V로 커집니다. 두 점이 가까운 쪽에서는 계산한 access resistance가 음수로 나옵니다. 특이한 contact를 발견한 게 아니라 측정 조건을 재검토해야 한다는 뜻입니다.

코드에서 행렬의 두 열 $1$과 $1/U$는 두 parameter를 각각 바꿨을 때 $R$이 얼마나 변하는지를 나타냅니다. 아주 짧은 구간에서만 값을 얻으면 두 열이 거의 비례합니다. 비선형 model에서 이 역할을 하는 행렬은 **parameter**에 대한 Jacobian입니다. SPICE가 node 전압에 대해 구하는 Jacobian과는 다릅니다. 두 열이 독립이면 현재 추정값 부근에서는 두 효과를 구분하는 데 도움이 되지만, 다른 범위에 또 다른 해가 없다는 보장은 없습니다.

</details>

### Threshold도 모른다면?

앞에서 직선을 그릴 때 쓴 값은 gate 전압의 역수가 아니라 $1/U$였습니다. 이미 $V_T$를 알고 있다고 가정한 겁니다. 두 저항을 측정할 때 실제로 gate와 source 사이에 걸어 준 전압이 각각 $0.80$ V와 $0.55$ V였다고 합시다. $V_T=0.30$ V이면 앞에서 쓴 overdrive가 나옵니다. 대신 $V_T=0.35$ V를 쓰면 어떻게 될까요?

<details markdown="1">
<summary>두 측정값에 다시 맞춘 뒤 세 번째 값 예측하기</summary>

Overdrive는 $0.45$ V와 $0.20$ V가 됩니다. 두 조건 모두 앞의 low-field model을 쓸 수 있다고 합시다. 새 기울기는 $1/(1/0.20-1/0.45)=0.36$ kΩ·V이고 절편은 $1.3-0.36/0.45=0.50$ kΩ입니다. 두 측정값 모두 여전히 정확히 맞습니다.

$V_{GS}=0.70$ V에서 새 model의 예측값은 $0.50+0.36/0.35\approx1.529$ kΩ입니다. 앞에서 구한 $1.55$ kΩ과는 약 $21$ Ω 차이입니다. 별도로 측정한 값의 불확도가 이 차이와 비슷하다면 어느 쪽이 맞는지 판단하기 어려울 수 있습니다. Gate 전압을 더 넓은 범위에서 바꿔 보면 도움이 되지만, threshold에 가까워질수록 지금 쓰는 전류식이 잘 맞지 않을 수도 있습니다.

</details>

어떤 parameter를 이미 안다고 볼지, 어느 bias 범위까지 이 식을 믿고 쓸 수 있을지에 따라 필요한 실험이 달라집니다.

앞에서 본 mobility 예에서는 threshold 쪽으로 더 다가가지 않고도 두 설명을 구분할 수 있습니다. 폭은 고정하고 channel 길이를 두 배로 늘려 봅시다. Mobility와 threshold, overdrive, access 영역의 구조는 그대로라고 가정합니다. 그러면 channel 저항을 정하는 계수 $a$는 두 배가 되고 access resistance는 그대로입니다. $U=0.5$ V에서 A의 예측값은 $0.3+2\times1.0=2.3$ kΩ입니다. 반면 access resistance가 영이고 mobility가 낮아져서 원래와 같은 저항 곡선이 나왔다면 전체 저항이 $2\times1.3=2.6$ kΩ입니다. 원래 소자에서는 **gate 전압을 어떻게 바꿔도** 구분할 수 없던 두 경우가 이제 $0.3$ kΩ 차이가 납니다.

### TCAD 결과를 쓸 때는 무엇부터 확인해야 할까?

TCAD calibration을 할 때는 별도로 측정한 소자 특성을 재현하기 위해 interface charge나 형상, transport model 등을 조절할 수 있습니다. 반면 compact model을 추출할 때는 TCAD 결과 중 필요한 특성을 재현하도록 단자 전압과 전류, 전하량을 나타내는 식의 parameter를 조절합니다. 이 과정에서는 effective length나 저항의 오차를 mobility 계수가 보상할 수도 있습니다. 두 model 사이에 mobility 값만 그대로 옮겨서는 이런 영향을 반영할 수 없습니다.

Fitting 전에 어디까지를 소자에 포함할지부터 정합니다. TCAD의 단자 안쪽에 contact가 있고 추출한 series resistance에 그 저항까지 포함했다면, layout에서 저항을 구할 때 같은 contact를 더하면 중복입니다. Bias의 부호, 전류를 fin 하나 기준으로 표시했는지 소자 하나 기준으로 표시했는지, 온도와 형상, capacitance를 구한 주파수와 부호 규칙도 기록합니다.

앞서 gate 전압을 바꿔 두 저항을 구분했듯이, 원인에 따라 결과가 다르게 나타날 만한 조건을 골라 측정합니다.

1. **형상과 낮은 전기장에서의 특성을 확인합니다.** Drain bias를 낮게 유지한 채 긴 소자를 포함해 길이가 다른 소자들을 비교합니다. 여러 overdrive에서 각각 전체 저항을 effective channel length에 대해 그립니다. 소자 폭과 access 구조가 같고 길이에 따라 threshold와 mobility 특성이 달라지지 않는다면 $a/U$와 $a\theta$는 모두 길이에 비례합니다. 이때 $R_{\rm ext}$도 길이에 따라 달라지지 않는다면 각 직선의 절편에서 그 값을 추정할 수 있습니다. 일정한 전류가 흐르는 gate 전압과 threshold 위쪽에서의 기울기를 함께 확인합니다. Gate 전압을 충분히 넓게 바꿔 보면 곡선이 좌우로 이동하는 효과와 mobility가 바뀌는 효과가 다르게 나타날 수 있습니다.
2. **Drain bias와 소자 길이를 바꿉니다.** Drain 전압을 높였을 때 source 쪽의 barrier가 낮아지는 현상을 **drain-induced barrier lowering**(DIBL)이라고 합니다. 낮은 drain bias와 높은 drain bias에서 동일한 기준 전류로 threshold를 정하고 그때의 gate 전압을 비교합니다. On-current 하나만 맞추지 말고 전기장이 클 때의 전류와 출력 곡선의 기울기도 확인합니다.
3. **전하량을 별도로 측정합니다.** Bias에 따른 gate charge 또는 capacitance와 단자 간 coupling을 포함합니다. Fringe와 overlap 항은 어디에 포함했는지 명시합니다. 한 지점의 capacitance뿐 아니라 적분으로 구한 전하량 변화도 확인합니다.
4. **온도와 발열의 영향을 확인합니다.** 열이 빠져나가는 경계 조건을 알아야 비교할 수 있습니다. 발열이 충분히 진행된 정상 상태에서 얻은 곡선과 짧은 pulse로 얻은 곡선은 channel 온도부터 다를 수 있습니다.

BSIM-CMG 매뉴얼에는 [parameter 초깃값 설정](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=82), [여러 길이의 소자를 이용한 낮은 bias에서의 fitting](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=85), [발열과 leakage 관련 항](https://www.simetrix.co.uk/supplementary/Docs/BSIM-CMG/BSIM-CMG_111.0.0_Technical_Manual.pdf#page=92)에 관한 구체적인 예가 있습니다. 뒤에서 다른 parameter를 수정했다면 앞에서 맞춘 곡선도 다시 확인합니다. 소자가 짧아지면 access resistance가 gate 전압과 무관하다는 가정부터 성립하지 않을 수 있습니다.

<details markdown="1">
<summary>전류와 전하량, 곡선의 기울기를 한꺼번에 맞추려면?</summary>

각 관측값 $y_k$에 대해 같은 단위로 오차 기준 $s_k$를 정합니다. 이 값은 양수여야 합니다. Model의 예측 오차를 이 값으로 나누면 단위가 없는 residual $r_k$가 됩니다. 이들을 제곱해서 더한 값이 가장 작아지도록 물리적으로 가능한 범위 안에서 parameter $\boldsymbol{\theta}$를 조절합니다.

$$
\begin{aligned}
L(\boldsymbol{\theta})&=\sum_k r_k(\boldsymbol{\theta})^2,\\
r_k(\boldsymbol{\theta})&=\frac{y_k^{\rm model}(\boldsymbol{\theta})-y_k^{\rm target}}{s_k}.
\end{aligned}
$$

측정 오차가 서로 독립이고 표준편차를 안다면 그 값을 $s_k$로 쓰는 방법이 [inverse-variance weighting](https://itl.nist.gov/div898/handbook/pmd/section1/pmd143.htm)입니다. 설계에서 허용할 수 있는 오차를 기준으로 써도 됩니다. 그 경우에는 loss를 통계적 신뢰도의 척도로 해석해서는 안 됩니다.

전류 차이의 절댓값만 보면 leakage 오차의 영향이 거의 사라질 수 있습니다. 이때는 noise floor를 명시하고 그보다 큰 양의 전류 크기에 대해 로그값의 차이도 함께 쓸 수 있습니다. Residual은 bias, 형상, 온도별로 나눠서 확인해야 합니다. 합계만 보면 가장 짧은 소자에서 일관되게 틀리는 경우를 놓칠 수 있습니다.

예를 들어 전류 오차가 $2$ µA이고 허용 오차가 $1$ µA인 경우와 전하량 오차가 $0.1$ fC이고 허용 오차가 $0.05$ fC인 경우 모두 loss에 $4$씩 더합니다. 전하량의 단위를 쿨롱으로 바꿔도 분자와 분모가 함께 바뀌므로 결과는 같습니다. 그래도 전류를 비슷한 조건에서 백 번 측정하고 전하량을 한 번만 측정한다면 전류 쪽이 결과를 좌우할 수 있습니다. 물리량별 오차도 따로 확인해야 하는 이유입니다.

</details>

### 두 계산에서 똑같이 나온 18.4 ps의 의미

출력이 올라갈 때와 내려갈 때 모두 delay가 $20$ ps 이내여야 했던 inverter로 돌아갑시다. 기준 회로는 NMOS와 PMOS의 구동 능력을 같게 맞춘 Level 1 inverter입니다. 전압이 같을 때 NMOS에 흐르는 전류가 커지면 방전은 빨라집니다. 반면 capacitor를 키우면 방전에 더 오래 걸립니다. 출력이 내려갈 때 두 효과가 상쇄된다면 무엇을 더 확인하면 좋을까요?

여기서는 외부에 연결한 capacitor의 크기를 바꿔 load를 잘못 추정한 상황을 만들어 봅시다. PMOS는 그대로 두고 NMOS 전류를 결정하는 parameter인 KP만 $25\%$ 늘립니다. 그다음에는 원래 회로에서 capacitor만 $25\%$ 늘립니다. 마지막으로 두 값을 함께 늘려 봅니다. 두 효과를 따로 계산해서 비교하기 위한 실험입니다. 실제로 공정을 바꾸면 두 값이 함께 이렇게 변한다는 뜻은 아닙니다.

{% include dtco/diagram.html unit="10" panel="3" %}

원래 falling delay는 $18.3958$ ps이고 두 값을 함께 늘린 뒤에는 $18.3929$ ps입니다. 소수점 첫째 자리까지 나타내면 둘 다 처음에 본 값이 나옵니다. 그런데 출력이 올라갈 때는 PMOS의 구동 능력은 그대로인데 충전해야 하는 전하량만 늘었습니다. Rising delay가 $18.3958$ ps에서 $21.6371$ ps로 늘어납니다. 기준 회로는 양쪽 모두 통과하지만 수정한 회로는 출력이 올라갈 때 기준을 약 $1.64$ ps 넘깁니다.

그런데 출력이 내려갈 때도 왜 두 효과가 완전히 상쇄되지는 않을까요? 입력 전압이 바뀌는 동안에는 두 transistor가 동시에 켜질 수 있습니다. NMOS의 전류 계수와 capacitor를 같은 비율로 키워도 반대쪽에서 PMOS가 공급하는 전류까지 그만큼 늘어나지는 않습니다. 따라서 실제로 **방전에 쓰이는 전류**를 capacitance로 나눈 값이 달라질 수 있습니다.

<details markdown="1">
<summary>ngspice 47로 네 가지 경우를 직접 비교하기</summary>

```spice
DTCO: inverter cross-check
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
.end
```

NMOS의 KP는 $200$과 $250$ µA/V², load는 $5$와 $6.25$ fF로 두고 네 조합을 모두 실행합니다. Load를 고정하고 KP만 늘리면 falling delay는 $15.8026$ ps입니다. KP를 고정하고 load만 늘리면 $21.6342$ ps입니다.

</details>

**설계 검토.** Falling delay에 맞춰 parameter를 조정했습니다. 이 model을 쓰기 전에 한 가지만 더 확인할 수 있습니다. Falling delay를 다시 잴까요, 같은 load에서 rising delay를 잴까요? 아니면 simulation의 time step을 절반으로 줄여 볼까요? 전류와 전하량의 오차가 상쇄된 건지 확인하려면 어느 쪽이 좋을까요? 시간 간격을 바꿀 때마다 delay가 몇 ps씩 달라진다면 답도 달라질까요?

<details markdown="1">
<summary>판단하기 어려운 이유부터 구분해 보세요</summary>

시간 간격을 줄여도 결과가 거의 달라지지 않는다면 rising delay를 재는 게 좋습니다. 그대로 둔 PMOS가 더 큰 capacitance를 충전하는 데 걸리는 시간을 확인할 수 있습니다. Falling delay를 다시 재면 측정 잡음의 영향은 줄일 수 있어도 두 효과가 상쇄되는 문제는 그대로입니다. 시간 간격을 줄이는 건 소자의 parameter가 아니라 수치 계산을 검증하는 방법입니다. 간격을 바꿀 때마다 몇 ps씩 차이가 난다면 이 문제부터 해결해야 합니다. 시간 조건을 얼마나 여유 있게 만족하는지 판단하려는데 계산 오차가 그 여유보다 클 수 있기 때문입니다.

물론 rising delay가 예상보다 길다고 해서 반드시 capacitor를 잘못 추정했다고 단정할 수는 없습니다. PMOS의 구동 능력이 약해져도 같은 일이 일어납니다. 전하량과 PMOS의 전류 특성을 따로 측정하면 두 원인을 구분하는 데 도움이 됩니다.

</details>

**소자 길이를 바꾸면 어떨까요?** 네 가지 길이의 소자에 대한 데이터가 있습니다. 각 길이에서 gate 전압을 한 점씩 건너뛰며 fitting하고 남은 점으로 검증했습니다. 이 결과로 다섯 번째 길이의 소자도 정확하게 예측한다고 할 수 있을까요?

<details markdown="1">
<summary>예측하려는 조건을 fitting에서 제외해 보세요</summary>

검증한 건 이미 아는 길이에서 bias를 바꿨을 때의 보간 성능입니다. 길이에 따른 변화를 검증하려면 특정 길이에 해당하는 데이터 전체를 fitting 전에 따로 빼 두세요. 기존 범위 안에서 보간하는 경우와 범위를 벗어나 외삽하는 경우도 구분합니다. 여러 input slew와 load에서 inverter의 두 edge를 독립적인 기준값과 비교해야 합니다. 기준값이 TCAD 결과라면 일치하더라도 그 simulation을 잘 재현했다는 뜻이지 실제 소자와도 반드시 맞는다는 뜻은 아닙니다.

</details>

따라서 model card를 쓸 때는 버전과 함께 어떤 contact와 parasitic 성분이 이미 포함돼 있는지, bias와 소자 치수, 온도를 어느 범위에서 검증했는지 확인해야 합니다. 공정 조건, 전원 전압, 온도를 특정한 값으로 조합한 게 **corner**입니다. 몇 가지 corner에서 계산한 결과만으로는 각각의 조건이 실제로 얼마나 자주 나타날지 알 수 없습니다. 조건을 무작위로 바꿔 가며 simulation을 반복해 확률을 추정하려면 각 값이 얼마나 변하고 서로 어떤 상관관계가 있는지도 알아야 합니다.

### 전류 한 점으로 BSIM-CMG card를 고를 수 있을까요?

NMOS gate의 일함수인 `PHIG`만 다른 card 세 장이 있습니다. Gate 재료가 달라지면 같은 전류를 흘리는 데 필요한 gate 전압도 달라질 수 있습니다. 이때 일함수를 **fitting parameter**로 두고 다른 값은 모두 고정합니다. TCAD 결과로 card 전체를 추출하는 것보다 훨씬 단순한 문제입니다.

이번 실험은 별도로 전원 전압을 $0.7$ V, 온도를 $25$ °C로 둡니다. 각 transistor의 fin은 세 개이고 $L=21$ nm입니다. NMOS 하나의 drain은 $0.7$ V에 고정하고 source와 body는 접지한 채 gate 전압을 바꿉니다. **Gate 전압이 $0.35$ V일 때의 전류**만 보고 오차가 가장 작은 card를 고르세요. 기준값은 세 후보에 없는 `PHIG`를 넣어 한 번 더 계산한 결과입니다. 선택한 card가 쓸 만한지는 무엇으로 확인할까요?

Gate 전압이 $0.70$ V일 때의 전류와 gate 전압을 0에서 전원 전압까지 올릴 때의 전하 증가량을 검증용으로 남겨 둡니다. 전하량의 단위인 attocoulomb(aC)은 $10^{-18}$ C입니다. 별도의 inverter에서 입력 전압이 오르내리는 시간을 각각 $20$ ps로 놓고 외부 load를 $5$ fF로 고정해 양쪽 delay도 잽니다. 허용오차는 전류 $1$ µA, 전하량 $0.5$ aC, 각 방향의 delay $0.25$ ps로 정합니다.

| PHIG (eV) | 0.35 V (µA) | 0.70 V (µA) | ΔQ (aC) | 하강 (ps) | 상승 (ps) |
|:--|--:|--:|--:|--:|--:|
| 4.372 | 5.997 | 106.180 | 76.74 | 23.281 | 26.975 |
| 4.392 | 3.777 | 99.882 | 74.58 | 24.662 | 26.973 |
| 4.412 | 2.216 | 93.456 | 72.49 | 26.217 | 26.970 |
| 기준값 | 3.503 | 98.926 | 74.26 | 24.884 | 26.973 |

첫 번째 전류만 보면 $4.392$ eV가 가장 잘 맞습니다. 검증용으로 남겨 둔 네 값의 오차는 차례대로 약 $0.956$ µA, $0.318$ aC, $0.221$ ps, $0.001$ ps 미만입니다. 모두 통과합니다. 하지만 하강 delay의 허용오차를 $0.20$ ps로 바꾸면 같은 card가 탈락합니다. 전류 오차가 가장 작다는 사실은 그대로인데도 말입니다. 기준값도 같은 식으로 구했으니 이 실험으로 알 수 있는 건 주어진 후보 중에서 원래 parameter에 얼마나 가까운 값을 찾을 수 있는지입니다. 실제 소자와의 오차는 알 수 없습니다.

<details markdown="1">
<summary>모델을 컴파일하고 공개 card를 실습에 맞게 바꾸기</summary>

[BSIM-CMG 111.2.1 Verilog-A 디렉터리](https://github.com/dwarning/VA-Models/tree/11f5d3aec8e518b438de7276fbc7e24f712c95ad/code/bsimcmg/vacode)를 헤더 파일까지 모두 복사한 뒤 그 안에 [ASAP7 TT parameter 파일](https://raw.githubusercontent.com/The-OpenROAD-Project/asap7_pdk_r1p7/58d72c9d291e186a77468586ab0c43d8a21eda6a/models/hspice/7nm_TT_160803.pm)을 넣습니다. 원본 HSPICE 파일이 지정한 버전은 107입니다. 여기서는 계수들을 111.2.1 구현에 옮겨 씁니다. **원본과 같은 결과를 낸다고 볼 수는 없습니다.** 아래 명령은 모델 종류를 바꾸고 NMOS와 PMOS를 구분하는 값을 지정합니다. 기존 버전 번호와 이 구현에서 인식하지 못하는 `coremod`, `capmod`, `nseg`, `etaqm`은 제외합니다.

```sh
openvaf-r bsimcmg.va
sed -E '
  s/ nmos level = 72/ bsimcmg_va type=1/
  s/ pmos level = 72/ bsimcmg_va type=-1/
  s/(version|coremod|capmod|nseg|etaqm) *= *[0-9.]+//g
' 7nm_TT_160803.pm > rvt.lib
```

실험에는 [OpenVAF Reloaded v24.0.3mob](https://github.com/OpenVAF/OpenVAF-Reloaded/releases/tag/v24.0.3mob)와 ngspice 47을 썼습니다. 컴파일한 모델을 읽어 들이는 인터페이스가 [OSDI](https://ngspice.sourceforge.io/osdi.html)입니다. `bsimcmg.osdi`를 불러올 때 모델이나 parameter를 인식하지 못했다는 경고가 없는지 확인하세요. 일반 문턱전압(`rvt`) 소자 중 `type=1`이 NMOS, `type=-1`이 PMOS입니다. 전기 단자 네 개는 drain, gate, source, body 순입니다. 자체 발열과 non-quasi-static 계산은 꺼 두었고(`shmod=0`, `nqsmod=0`) 열 단자는 연결하지 않았습니다. 직렬 저항은 card에 들어 있는 모델을 그대로 쓰며 contact 저항을 따로 더하지 않습니다.

다음 내용을 컴파일한 모델과 같은 디렉터리에 `cmg.cir`로 저장하고 `ngspice -b cmg.cir`를 실행합니다. `rvt.lib`의 `.model nmos_rvt` 아래에서 `phig`만 $4.372$에서 나머지 후보 값으로 차례대로 바꿉니다. 마지막에는 기준값을 얻기 위해 $4.395$ eV로 바꿉니다. 값을 바꿀 때마다 시뮬레이터를 새로 실행하세요.

```spice
DTCO: one NMOS probe and an independent inverter
.temp 25
.include rvt.lib
Vdd vdd 0 0.7
Vin in 0 pulse(0 0.7 50p 20p 20p 250p 600p)
Nn out in 0 0 nmos_rvt L=21n NFIN=3
Np out in vdd vdd pmos_rvt L=21n NFIN=3
Cload out 0 5f
Vd d 0 0.7
Vg g 0 pulse(0 0.7 50p 20p 20p 250p 600p)
Nx d g 0 0 nmos_rvt L=21n NFIN=3
.control
pre_osdi ./bsimcmg.osdi
dc Vg 0 0.7 0.01
meas dc i1 find i(Vd) at=0.35
meas dc i2 find i(Vd) at=0.70
tran 0.05p 550p 0 0.05p
meas tran qu integ i(Vg) from=40p to=80p
meas tran qd integ i(Vg) from=310p to=350p
meas tran tphl trig v(in) val=0.35 rise=1 targ v(out) val=0.35 fall=1
meas tran tplh trig v(in) val=0.35 fall=1 targ v(out) val=0.35 rise=1
quit
.endc
.end
```

</details>

<details markdown="1">
<summary>전압을 올리고 내릴 때의 전류로 전하량을 구하고 원시 결과 검산하기</summary>

Drain에 연결한 전압원에서는 양극으로 들어오는 전류를 양수로 표시합니다. 부호를 바꾸면 NMOS로 들어가는 전류가 됩니다. Gate 전압원도 부호 규약이 같습니다. 이 모델은 gate tunneling을 포함하므로(`igcmod=1`) 전압이 한쪽으로 변할 때의 전류만 적분하면 leakage까지 함께 셉니다.

두 측정 구간은 각각 $40$ ps입니다. Drain 전압은 일정하고 gate 전압은 두 구간에서 같은 전압을 반대 순서로 거치며 각 전압에 머무는 시간도 같습니다. Quasi-static 모델에서는 두 구간의 leakage 적분값이 같지만 충방전 전류의 적분값은 부호가 반대입니다. 따라서 전압원 전류를 부호까지 고려해 적분한 `qd`와 `qu`로 $\Delta Q_g=(q_d-q_u)/2$를 구할 수 있습니다. $4.392$ eV에서 두 곳의 `0.05p`를 절반으로 줄였을 때 전하량 차이는 $0.01$ aC 미만, 각 방향의 delay 차이는 $0.001$ ps 미만이었습니다.

```python
# ngspice: PHIG in eV, Vd currents in A, Vg integrals in C, delays in s
def readings(i1, i2, qu, qd, fall, rise):
    return -i1*1e6, -i2*1e6, (qd-qu)*0.5e18, fall*1e12, rise*1e12

cards = {
    4.372: readings(-5.99674e-6, -1.06180e-4, -7.67466e-17, 7.67304e-17, 2.32813e-11, 2.69753e-11),
    4.392: readings(-3.77733e-6, -9.98824e-5, -7.45905e-17, 7.45744e-17, 2.46624e-11, 2.69729e-11),
    4.412: readings(-2.21646e-6, -9.34564e-5, -7.24949e-17, 7.24792e-17, 2.62171e-11, 2.69704e-11),
}
target = readings(-3.50300e-6, -9.89260e-5, -7.42722e-17, 7.42562e-17, 2.48837e-11, 2.69725e-11)
best = min(cards, key=lambda p: abs(cards[p][0] - target[0]))
errors = [abs(a-b) for a, b in zip(cards[best][1:], target[1:])]
print("PHIG (eV):", best, "errors (uA, aC, ps, ps):", errors)
assert best == 4.392
assert all(e <= limit for e, limit in zip(errors, (1, 0.5, 0.25, 0.25)))
```

</details>

기준값을 TCAD 결과로 바꿀 때는 두 모델에서 단자를 어디에 두었는지부터 맞춥니다. $C_{gg}$ 데이터가 있다면 **drain, source, body 전압을 같은 값에 고정한 조건**에서 gate 전압에 대해 적분하면 quasi-static gate 전하의 증가량을 얻습니다. DC 전류만으로는 inverter의 검증용 파형을 얻을 수 없습니다. 더 많은 parameter를 조정하기 전에 별도의 transient 결과와 다른 형상의 소자 데이터를 검증용으로 남겨 두세요.

### 작은 row buffer는 정말 기한을 넘겼을까요?

$20$ ps는 Level 1 inverter 하나의 기준이었습니다. Row buffer는 **두 단계**를 거칩니다. Enable에서 row까지 양쪽 방향 모두 $120$ ps 이내여야 합니다. $s=4$일 때 켜는 데 $122$ ps, 끄는 데 $98$ ps가 걸린다는 추정이 맞다면 켤 때만 $2$ ps 늦습니다. 앞의 단일 inverter 실험 두 가지로는 이 차이를 판정할 수 없습니다.

첫 번째 inverter는 단위 크기로 두고 row의 load는 $64C_0$로 유지합니다. 배선 두 개와 전원 전압, 온도도 그대로 둡니다. 모든 후보에 똑같이 실측한 enable pulse를 넣고 첫 번째 inverter의 출력을 두 번째 inverter에 그대로 전달합니다. Enable에서 row까지 양쪽 방향의 시간을 재고 time step을 줄였을 때 그 차이가 $2$ ps보다 충분히 작아지는지 확인합니다. 두 기한을 모두 지킨 후보끼리만 pulse당 에너지를 비교합니다. 실제 입력 파형과 검증된 부하 값이 없으니 가장 작은 buffer를 쓸 수 있을지는 아직 결정할 수 없습니다.

공정팀에서 contact 구조를 바꿨다면 그 저항을 어디에 반영했는지부터 확인합니다. 이미 card에 넣었다면 card를, cell 내부 배선에 넣었다면 그 저항을 고칩니다. 한 곳에만 변경을 반영한 뒤 영향받는 전이를 다시 계산합니다. **Cell과 cell 사이**의 배선만 바뀌었다면 기존 cell 특성표를 그대로 쓸 수 있어도 다음 gate에 도착하는 파형은 달라질 수 있습니다.

충분히 검증한 model card가 있어도 회로가 차지할 면적까지 알 수는 없습니다. 앞에서 reset 기능을 넣으려고 enable 신호를 전달하는 buffer의 첫 번째 inverter를 입력이 두 개인 NAND로 바꿨습니다. 이 gate에 필요한 transistor 수는 두 배가 되고 입력 배선도 하나 더 필요합니다. 차지하는 면적도 두 배가 될까요?
