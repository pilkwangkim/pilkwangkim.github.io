---
title: "DTCO 08 · SPICE는 회로의 전압과 전류를 어떻게 구할까?"
description: "SPICE는 한 시점의 전압을 여러 번 고쳐 가며 각 node의 전류 균형을 맞춥니다. 방정식을 정확히 풀고도 RC 회로의 충전 시간을 잘못 예측할 수 있는 이유는 무엇일까요?"
date: 2026-12-08 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, circuit-simulation, spice]
topic: dtco
math: true
lang: ko
translation_key: dtco-08
series: dtco-from-scratch
series_order: 8
dtco_id: "08"
dtco_part: III
image:
  path: /assets/img/posts/dtco/08-cover.png
  alt: "전압원과 저항, capacitor로 이루어진 회로의 전류 방향과 각 time step에서 쓰는 capacitor의 등가 회로."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/08-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1120
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Inverter의 출력 전압에 따라 drain 전류가 달라지고, 이 전류가 다시 출력 전압을 바꿉니다. SPICE는 두 값을 함께 구합니다. 새 시점의 전압을 일단 추정한 뒤 각 node에서 들어오는 전류와 나가는 전류의 차이가 충분히 작아질 때까지 전압을 보정합니다.

계산한 파형이 얼마나 정확한지는 어떻게 확인할까요? 켜진 transistor를 저항으로 바꾸고 출력의 capacitor는 그대로 둡니다. 일정한 전압의 전원으로 이 capacitor를 충전하면 앞에서 구한 RC 회로의 정확한 해와 계산값을 시점별로 비교할 수 있습니다.

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## 각 node에 들어오고 나가는 전류부터 맞춥니다

이상적인 도선으로 연결된 단자들은 모두 전압이 같습니다. 이렇게 연결된 부분을 하나의 **node**로 봅니다. Ground를 전압의 기준으로 삼고 이상적인 전압원의 양극 전압을 $u$, capacitor 전압을 $v$로 둡니다. 각 node에서 나가는 방향을 전류의 양의 방향으로 정합니다. Conductance가 $G=1/R$인 저항의 한쪽 끝에서는 $G(u-v)$, 다른 쪽 끝에서는 $G(v-u)$가 나갑니다.

Kirchhoff의 전류 법칙에 따르면 각 node에서 부호를 고려해 전류를 더한 값은 영입니다. 그런데 capacitor에 전하가 쌓이는데도 어떻게 전류의 합이 영일까요? 이 회로에서 출력에 쌓이는 전하는 모두 capacitor에 저장된다고 가정했습니다. 위쪽 전극에 전하가 쌓이는 만큼 이미 **capacitor 쪽으로 전류가 흐른다**고 계산한 겁니다. 저항과 capacitor를 잇는 이상적인 도선에는 별도로 전하가 쌓이지 않습니다. 이 연결점에서 전하가 늘어난 양까지 한 번 더 빼면 같은 전하를 두 번 세게 됩니다.

전압원의 전압은 알지만 전류는 모릅니다. 전압원의 양극으로 들어가는 전류를 별도의 미지수 $j$로 둡니다. 전원 전압이 $V_s$일 때 두 node에 Kirchhoff의 전류 법칙을 적용하고 전압원이 정하는 조건을 더하면 다음 세 식이 됩니다.

$$
\begin{aligned}
G(u-v)+j&=0,\\
G(v-u)+C\,dv/dt&=0,\\
u&=V_s.
\end{aligned}
$$

처음에 $v=0$이고 $u=0.8$ V라면 $R=2$ kΩ인 저항을 통해 capacitor로 $400$ µA가 흐릅니다. 따라서 $j=-400$ µA입니다. 앞에서 전원이 공급한 에너지를 계산할 때 전류의 부호를 뒤집은 이유입니다.

Node 전압 외에 $j$처럼 필요한 미지수를 추가하는 해석 방법을 [modified nodal analysis](https://faculty.sist.shanghaitech.edu.cn/faculty/zhoupq/Teaching/Fall16/Assignments/Ref2-MNA.pdf), 줄여서 **MNA**라고 합니다. 각 소자의 전류식을 해당 단자가 연결된 node의 식에 더하면 회로 전체의 연립방정식을 만들 수 있습니다. 한 소자의 전류식을 쓸 때 회로 전체가 어떻게 생겼는지 알 필요는 없습니다.

## 다음 시점의 전압을 구할 때 직전의 전압이 필요한 이유

DC operating point를 구할 때는 시간에 대한 미분을 영으로 둡니다. 그러면 이 회로에서 capacitor에 흐르는 전류가 없고 $v=u$가 되므로 전원도 전류를 공급하지 않습니다. 이 상태에서 전원 전압을 그대로 두고 simulation을 시작하면 전압은 계속 일정합니다.

이번에는 capacitor를 완전히 방전한 상태에서 시작합니다. 시각 $t_n$의 capacitor 전압 $v_n$을 알고 있다면 그다음 시각 $t_{n+1}=t_n+h$의 전류를 다음과 같이 근사할 수 있습니다.

$$
i_C^{n+1}\approx \frac{C}{h}(v_{n+1}-v_n).
$$

이 방법이 **backward Euler**입니다. 새 전압에 대한 식을 세워 보면 첫째 항은 해당 node와 ground 사이에 conductance가 $C/h$인 저항을 연결한 것과 같습니다. 둘째 항은 크기를 이미 아는 전류를 node에 공급하는 것과 같습니다. 그래서 첫 그림의 아래쪽 회로처럼 이번 time step에서만 capacitor를 저항과 전류원으로 바꿔 계산할 수 있습니다. 전압이 그대로라면 두 전류가 서로 상쇄되므로 DC에서처럼 capacitor 전류는 영입니다.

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

왜 *backward*라는 이름을 붙였을까요? 새 시점을 기준으로 한 단계 전의 전압과 비교해서 미분값을 근사하기 때문입니다. 저항에 흐르는 전류도 **새 시점의** 전압으로 계산합니다. 식을 정리하기 전에 양쪽 전류부터 비교해 봅시다.

$$
G(V_s-v_{n+1}) = \frac{C}{h}(v_{n+1}-v_n).
$$

좌변은 구간이 끝나는 순간에 저항을 통해 들어오는 전류입니다. 우변은 그동안 capacitor에 쌓인 전하량을 시간으로 나눈 평균 전류입니다. 이 둘이 같다고 근사한 셈입니다. 충전하는 동안 실제 전류는 계속 줄어드니까 마지막 순간의 전류가 평균값보다 작습니다. 따라서 한 번에 너무 긴 구간을 계산하면 전압이 실제보다 낮게 나올 겁니다.

$C=5$ fF라면 $RC=10$ ps입니다. 전압원의 조건 $u=V_s$를 반영한 위 식을 새 전압에 대해 풀면 다음 식이 나옵니다.

$$
v_{n+1}=\frac{v_n+(h/RC)V_s}{1+h/RC}.
$$

한 번에 $10$ ps 뒤의 전압을 계산하면 정확히 $0.4$ V가 나옵니다. 그런데 같은 시각에 정확한 해 $V_s(1-e^{-t/RC})$의 값은 이미 $0.506$ V입니다. 행렬로 쓴 연립방정식을 오차 없이 풀어도 시간 간격을 너무 크게 잡으면 파형은 부정확할 수 있습니다.

계산상으로는 이 시점에야 전압이 전원 전압의 절반에 도달했으니 delay를 실제보다 길게 예측한 셈입니다. 도달 시간의 오차가 $0.5$ ps 이내가 되도록 time step을 조절해 보세요. 그래프의 선분은 각 시점에 계산한 전압을 이은 것입니다. 두 시점 사이에서 기준 전압을 지나는 시간은 선형 보간으로 구합니다. 두 번째 그래프는 time step에 따라 이 추정값이 정확한 값보다 얼마나 늦어지는지 보여 줍니다. 중간중간 그래프가 꺾이는 곳에서는 보간에 쓰는 두 점이 달라집니다.

{% include dtco/experiment.html %}

$h=5$ ps로 설정해 보세요. $5$ ps에서 전압은 $0.2667$ V, $10$ ps에서는 $0.4444$ V입니다. 두 점을 이은 선분을 아래에서 위로 사분의 삼 정도 따라가면 목표 전압에 도달합니다. 따라서 도달 시점은 $5+0.75\times5=8.75$ ps로 추정할 수 있습니다. 한 번에 계산할 때보다는 낫지만 정확한 값과는 여전히 $1$ ps 넘게 차이가 납니다. 선형 보간을 해도 선분 양 끝의 전압이 부정확한 건 그대로입니다.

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

## Load에 흐르는 전류가 전압에 비례하지 않는다면?

지금까지의 RC 회로에서는 한 시점마다 선형 연립방정식을 한 번만 풀면 됐습니다. 전압을 두 배로 높였을 때 전류가 두 배보다 더 많이 늘어난다면 어떨까요? 출력과 ground 사이에 소자를 하나 더 연결하고, 전압이 양수일 때 이 소자에 $kv^2$만큼의 전류가 흐른다고 합시다. 여기서는 $k=1.25$ mA/V²로 둡니다. 먼저 **DC** 해를 구해 봅시다. $v$에 V 단위의 수치를 넣고 전류를 mA로 표시하면 다음과 같습니다.

$$
F(v)=0.5(v-0.8)+1.25v^2=0.
$$

$F$는 일단 가정한 전압에서 node로 들어오고 나가는 전류가 얼마나 차이 나는지를 나타내는 **residual**입니다. $v=0.8$ V라고 가정하면 저항을 통해 들어오는 전류는 없는데 load로 $0.8$ mA가 나갑니다. 전압을 너무 높게 잡은 겁니다.

{% include dtco/diagram.html panel="2" %}

처음 가정한 전압에서 곡선에 접선을 긋습니다. 접선과 가로축의 교점에서 새 전압을 읽고, 그 전압에서 다시 곡선에 접선을 긋습니다. 이 방법이 **Newton's method**입니다.

$$
v^{(r+1)}=v^{(r)}-\frac{F(v^{(r)})}{F'(v^{(r)})}.
$$

$0.8$ V에서 기울기가 $2.5$ mA/V이므로 다음 추정값은 $0.48$ V입니다. 한 번 더 계산하면 약 $0.405$ V가 나옵니다. $0.4$ V에서는 저항을 통해 들어오는 전류와 load로 나가는 전류가 각각 $0.2$ mA로 같습니다. 여기서 $r$은 한 operating point를 구하기 위해 추정값을 몇 번 보정했는지를 나타냅니다. 시간이 그만큼 지난 게 아닙니다.

이때 transistor model이 회로의 정답까지 알 필요는 없습니다. 추정 전압 $v_\star$에서 전류와 기울기를 알려 주면 됩니다. 예를 들어 위의 load에 흐르는 전류를 접선으로 근사하면 다음 식이 됩니다.

$$
kv^2\approx (2kv_\star)v-kv_\star^2.
$$

첫째 항은 conductance, 둘째 항은 전류원으로 나타낼 수 있습니다. 두 항을 더하면 추정 전압에서 소자의 전류와 기울기가 모두 정확히 일치합니다. 따라서 나머지 회로까지 포함해 앞에서 저항 회로를 계산할 때처럼 선형 연립방정식을 풀 수 있습니다. 이렇게 새로 구한 전압으로 model에서 다시 전류와 기울기를 구합니다.

## 한 시점의 전압을 여러 번 고쳐 가며 구합니다

이제 비선형 load를 그대로 둔 채 capacitor의 충전 전류까지 포함해 봅시다. 처음처럼 방전된 상태에서 시작해 $10$ ps 뒤의 전압을 구합니다. 이때 $C/h=0.5$ mS입니다. 새 전압을 $v$라고 쓰면 다음 식을 풀어야 합니다.

$$
F_h(v)=F(v)+0.5(v-0)=0.
$$

{% include dtco/diagram.html panel="3" %}

DC 해였던 $0.4$ V를 그대로 넣어 보면 왜 답이 달라져야 하는지 알 수 있습니다. 이 전압에서는 저항을 통해 들어온 전류가 전부 비선형 load로 나갑니다. 그런데 지금 식에서는 capacitor에만 $0.2$ mA가 더 필요합니다. 따라서 새 해는 이보다 낮은 전압에서 찾아야 합니다.

Newton 방법으로 전압을 처음에 영으로 두면 residual은 $-0.4$ mA, 기울기는 $1$ mS이므로 첫 번째 보정 결과는 $0.4$ V입니다. 두 번 더 보정하면 차례로 $0.3$ V, 약 $0.29286$ V가 나옵니다. 모두 **같은 시점**의 전압을 구하는 중입니다. 추정값을 고치는 동안 직전 시점의 capacitor 전압은 계속 영으로 둡니다.

추정값이 수렴해도 그 시간 간격으로 세운 방정식을 풀었다는 뜻일 뿐입니다. 실제 파형을 따라가기에 간격이 충분히 짧은지는 따로 판단합니다. 이번 계산을 확정한 뒤에야 capacitor의 전압을 새 값으로 바꿔 저장합니다. 간격을 줄여 다시 계산해야 하면 방금 기각한 결과가 아니라 마지막으로 확정한 전압에서 출발합니다.

Node가 여러 개면 전압 하나가 바뀌어도 여러 node의 전류가 달라질 수 있습니다. 전류 차이 $F_i$가 전압 $v_j$에 따라 얼마나 변하는지 편미분해서 행렬의 $i$행 $j$열에 넣습니다. 이렇게 만든 **Jacobian**이 앞의 Newton 방법에서 기울기에 해당합니다. 앞서 본 저항의 stamp가 한 예입니다. 한쪽 단자의 전압을 올리면 그쪽에서 나가는 전류는 늘고 반대쪽 단자에서 나가는 전류는 줄어듭니다.

**디버깅 문제.** 각 단계의 전류 residual은 매우 작습니다. 그런데 최대 time step을 절반으로 줄였더니 측정한 delay가 $8\%$나 달라졌습니다. Newton 방법의 반복 횟수를 더 늘리면 해결될까요?

<details markdown="1">
<summary>오차의 원인을 세 가지로 나눠 봅시다</summary>

꼭 그렇지는 않습니다. 우선 입력 파형과 적분, 기준 전압을 지나는 시점을 구할 때의 시간 간격이 충분히 작은지 확인합니다. 관심 있는 값이 거의 변하지 않을 때까지 간격을 줄여 가며 비교합니다. 반면 residual이 크다면 특정 시점의 연립방정식을 제대로 풀지 못했다는 뜻일 수 있습니다. 두 검사 모두 통과해도 소자의 전류식이나 전하식 자체가 부정확할 수 있습니다. 수치해가 수렴했다는 사실만으로 transistor model까지 검증할 수는 없습니다.

</details>

앞의 회로에서는 비선형 load가 전압에 따른 전류와 기울기를 결정하고 capacitor가 전하를 저장했습니다. Transistor는 두 역할을 모두 합니다. 게다가 drain 전압이 바뀌면 gate에도 전류가 흐를 수 있습니다. 이런 단자 사이의 관계를 SPICE에 어떻게 알려 줘야 할까요?
