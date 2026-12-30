---
title: "DTCO 10 · TCAD로 구한 소자 특성에서 SPICE model card 만들기"
description: "전체 저항이 같은 두 소자도 gate 전압을 바꿔 보면 channel과 access 영역의 저항이 각각 다르다는 걸 알 수 있습니다. 반면 inverter의 delay만으로는 전류와 전하량의 오차를 놓칠 수 있습니다."
date: 2026-12-10 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, compact-modeling, spice, tcad]
topic: dtco
math: true
lang: ko
translation_key: dtco-10
series: dtco-from-scratch
series_order: 10
dtco_id: "10"
dtco_part: III
image:
  path: /assets/img/posts/dtco/10-cover.png
  alt: "Access 저항과 channel 저항의 합이 0.50 V에서는 같고 0.25 V에서는 달라지는 두 경우."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/10-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1034
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

Gate 전압을 한 값으로 고정하고 drain bias가 영에 가까운 곳에서 transistor의 저항을 재니 $1.3$ kΩ이 나왔습니다. 한 엔지니어는 그중 source와 drain의 access 영역이 $0.3$ kΩ이고 channel이 $1.0$ kΩ이라고 봅니다. 다른 엔지니어는 access 영역이 $0.8$ kΩ이고 channel은 $0.5$ kΩ밖에 안 된다고 봅니다.

두 사람의 계산 모두 측정값과 일치합니다. 그런데 첫 번째 엔지니어는 mobility를 높이자고 하고 두 번째 엔지니어는 contact를 비롯해 channel 바깥의 전류 경로부터 점검하자고 합니다. 어느 쪽에 투자할지 정하기 전에 무엇을 더 측정하면 좋을까요?

{% include dtco/diagram.html %}

{% include dtco/notebook.html %}

## Gate 전압을 바꿔 보면 두 설명을 구분할 수 있습니다

먼저 어떻게 잰 저항인지부터 확인해 봅시다. Gate와 body의 bias를 고정하고 drain 전압을 아주 조금 바꿉니다. 전압 변화량을 영에 가깝게 줄여 갈 때 $\Delta V_{DS}/\Delta I_D$가 접근하는 값이 incremental resistance입니다. 예를 들어 drain bias가 영에 가까운 곳에서 전압을 $1.3$ mV 바꿨더니 전류가 $1$ µA만큼 변했다고 합시다. 이 구간에서 전압과 전류가 선형 관계라면 저항은 $1.3$ kΩ입니다. 측정기로 알 수 있는 건 **두 probe 사이**에서 전압이 얼마나 떨어졌느냐입니다. 소자 안에서 channel이 시작되는 지점에 따로 probe를 댄 건 아닙니다.

이 차이가 왜 중요할까요? Channel은 그대로 두고 access resistance만 $20\%$ 줄였다고 합시다. 첫 번째 엔지니어의 계산대로라면 전체 저항이 $0.06$ kΩ 줄지만 두 번째 계산대로라면 $0.16$ kΩ 줄어듭니다. 지금 측정한 값은 똑같이 설명해도 공정을 바꾸면 얼마나 개선될지에 대한 예측은 이렇게 달라집니다.

여기서 **access resistance**란 외부의 source 및 drain 단자에서 실제 channel까지 이어지는 두 경로의 저항입니다. 여기서는 gate 전압을 바꿔도 두 저항의 합 $R_{\rm ext}$와 channel의 mobility가 모두 일정하다고 가정합니다. Drain bias가 영이면 channel에 DC 전류가 흐르지 않으므로 access 영역의 전압 강하도 없습니다. 이 지점에서 전압을 아주 조금 바꿀 때 strong inversion 상태의 channel conductance는 앞에서 구한 $\beta U$입니다. Overdrive는 $U=V_{GS}-V_T>0$이고, 일단 threshold는 알고 있다고 가정합니다. Conductance의 역수를 취하면 channel 저항이 됩니다. 여기에 직렬로 연결된 두 access 영역의 저항을 더합니다.

$$
R(U)=R_{\rm ext}+\frac{a}{U},
\qquad a=\frac{1}{\beta}.
$$

저항은 kΩ, overdrive는 V 단위로 계산합니다. $U=0.5$ V일 때 두 사람이 제시한 저항을 대입하면 $a$는 각각 $0.50$과 $0.25$ kΩ·V입니다. 이제 strong inversion이 유지된다고 가정하고 gate 전압을 낮춰 $U=0.25$ V로 맞춥니다. 첫 번째 설명대로라면 $2.3$ kΩ, 두 번째 설명대로라면 $1.8$ kΩ이 나와야 합니다.

이 model에서는 gate 전압을 바꿔도 access 영역의 저항은 그대로이고 channel 저항만 달라집니다. 그래서 같은 bias에서 아무리 정밀하게 다시 측정해도 알 수 없던 차이가 bias를 바꾸면 드러납니다.

## 직선 위의 모든 점이 첫 측정값과 일치합니다

첫 번째 측정값으로 식을 거꾸로 풀어 봅시다. 영과 전체 저항 사이에서 access resistance $r$을 임의로 정합니다. 그런 다음 $a=(1.3-r)\times0.5$로 두면 측정값을 그대로 재현할 수 있습니다. 아래에서 access resistance를 조절할 때도 **첫 번째** 측정값은 항상 맞도록 channel 저항을 정하는 계수가 자동으로 바뀝니다.

{% include dtco/diagram.html panel="2" %}

이 그림의 두 축은 bias와 전류가 아니라 두 parameter입니다. 점 하나가 곧 하나의 model입니다. 첫 번째 bias에서 $r$을 $0.1$ kΩ 늘리는 대신 $a$를 $0.05$ kΩ·V 줄이면 전체 저항은 같습니다. 그런데 두 번째 bias에서 똑같이 바꾸면 전체 저항이 $0.1-0.05/0.25=-0.1$ kΩ만큼 달라집니다. 이번에는 두 효과가 서로 상쇄되지 않습니다.

두 번째 overdrive를 $0.50$ V로 놓고 access resistance를 바꿔 보세요. 어떤 곡선이든 측정점을 지납니다. 이제 access resistance는 그대로 두고 측정 위치를 표시하는 세로선만 $0.25$ V 쪽으로 옮겨 보세요. 이미 기준 model과 같은 값을 고른 경우가 아니라면 두 예측값이 점점 더 벌어집니다.

{% include dtco/experiment.html %}

두 번째 측정 결과가 $2.3$ kΩ이라고 합시다. 저항 $R$을 세로축에, $1/U$를 가로축에 놓으면 기울기가 $a$이고 세로축 절편이 $R_{\rm ext}$인 직선이 나옵니다. 두 식을 빼면 $a=(2.3-1.3)/(4-2)=0.5$ kΩ·V입니다. 이를 원래 식에 넣으면 $R_{\rm ext}=0.3$ kΩ입니다. 세 번째 측정점인 $U=0.4$ V는 계산에 쓰지 않고 검증용으로 남겨 둡니다. 이때의 예측값은 $1.55$ kΩ입니다.

이렇게 model을 정해 놓고 관측값을 재현하는 parameter를 구하는 과정을 **parameter extraction**이라고 합니다. 주어진 관측값만으로 서로 다른 parameter 조합을 구분할 수 있는지는 **identifiability**의 문제입니다.

Threshold를 알고 mobility가 일정하다고 가정한 덕분에 access resistance와 channel 저항을 따로 구할 수 있었습니다. 하지만 channel 저항을 정하는 계수는 mobility와 oxide capacitance의 곱에 반비례합니다. 이 model에서는 gate 전압을 아무리 다양하게 바꿔도 저항만 재서는 **이 두 물리량**을 구분할 수 없습니다. 그래서 앞에서처럼 전하량도 따로 측정해야 합니다.

그런데 세 번째 측정값도 예측과 일치하면 절편 전체가 access resistance라고 확신해도 될까요? Overdrive가 커질수록 mobility가 $\mu(U)=\mu_0/(1+\theta U)$로 낮아지는 소자를 생각해 봅시다. $\mu_0$를 기준으로 앞의 계수 $a$를 정하면 channel 저항은 다음과 같습니다.

$$
R_{\rm ch}(U)=\frac{a(1+\theta U)}{U}=\frac{a}{U}+a\theta.
$$

$a=0.5$ kΩ·V이고 $\theta=0.6$ V⁻¹이면 channel 저항에만 벌써 $0.3$ kΩ의 상수항이 생깁니다. Access resistance가 0이어도 앞의 세 값이 모두 나옵니다. 같은 소자에서 gate 전압을 더 촘촘히 바꿔 가며 측정해도 절편에서 두 저항의 몫을 구분할 수 없습니다. 이때는 길이가 다른 소자들을 비교하는 방법이 있습니다.

## 코드에서는 어떤 식을 풀까?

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

## Threshold도 모른다면?

앞에서 직선을 그릴 때 쓴 값은 gate 전압의 역수가 아니라 $1/U$였습니다. 이미 $V_T$를 알고 있다고 가정한 겁니다. 두 저항을 측정할 때 실제로 gate와 source 사이에 걸어 준 전압이 각각 $0.80$ V와 $0.55$ V였다고 합시다. $V_T=0.30$ V이면 앞에서 쓴 overdrive가 나옵니다. 대신 $V_T=0.35$ V를 쓰면 어떻게 될까요?

<details markdown="1">
<summary>두 측정값에 다시 맞춘 뒤 세 번째 값 예측하기</summary>

Overdrive는 $0.45$ V와 $0.20$ V가 됩니다. 두 조건 모두 앞의 low-field model을 쓸 수 있다고 합시다. 새 기울기는 $1/(1/0.20-1/0.45)=0.36$ kΩ·V이고 절편은 $1.3-0.36/0.45=0.50$ kΩ입니다. 두 측정값 모두 여전히 정확히 맞습니다.

$V_{GS}=0.70$ V에서 새 model의 예측값은 $0.50+0.36/0.35\approx1.529$ kΩ입니다. 앞에서 구한 $1.55$ kΩ과는 약 $21$ Ω 차이입니다. 별도로 측정한 값의 불확도가 이 차이와 비슷하다면 어느 쪽이 맞는지 판단하기 어려울 수 있습니다. Gate 전압을 더 넓은 범위에서 바꿔 보면 도움이 되지만, threshold에 가까워질수록 지금 쓰는 전류식이 잘 맞지 않을 수도 있습니다.

</details>

결국 두 가지를 먼저 정해야 합니다. 어떤 parameter를 이미 안다고 볼지, 어느 bias 범위까지 이 식을 믿고 쓸 수 있을지입니다. 어느 하나만 달라져도 필요한 실험이 달라집니다.

## TCAD 결과를 쓸 때는 무엇부터 확인해야 할까?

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

각 관측값 $y_k$에 대해 같은 단위로 오차 기준 $s_k$를 정합니다. 이 값은 양수여야 합니다. 모델의 예측 오차를 이 값으로 나누면 단위가 없는 residual $r_k$가 됩니다. 이들을 제곱해서 더한 값이 가장 작아지도록 물리적으로 가능한 범위 안에서 parameter $\boldsymbol{\theta}$를 조절합니다.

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

## 잘못된 model도 inverter 검증을 통과할 수 있을까?

Falling delay 하나만 보면 전류와 전하량이 둘 다 틀려도 알아채지 못할 수 있습니다. 방전 전류가 크면 출력이 빨리 내려가지만 방전할 전하량이 많으면 그만큼 오래 걸리기 때문입니다. 이 두 효과가 상쇄되는지 확인하기 위해 전하량 오차를 외부 capacitor의 크기로 조절해 봅시다. 대칭형 Level 1 inverter에서 먼저 NMOS 전류에 관련된 parameter인 KP만 $25\%$ 늘립니다. 그다음에는 원래 회로에서 출력 capacitor만 $25\%$ 늘립니다. 마지막으로 두 값을 함께 늘려 봅니다.

{% include dtco/diagram.html panel="3" %}

원래 falling delay는 $18.3958$ ps이고 두 값을 함께 늘린 뒤에는 $18.3929$ ps입니다. 방전 전류가 늘어나는 효과와 방전할 전하량이 늘어나는 효과가 거의 상쇄됐습니다. 그런데 rising delay는 $18.3958$ ps에서 $21.6371$ ps로 늘어났습니다. PMOS의 구동 능력은 그대로인데 충전해야 하는 전하량만 늘었기 때문입니다.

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

**검증 문제.** 네 가지 길이의 소자에 대한 데이터가 있습니다. 각 길이에서 gate 전압을 한 점씩 건너뛰며 fitting하고 남은 점으로 검증했습니다. 이 결과로 다섯 번째 길이의 소자도 정확하게 예측한다고 할 수 있을까요?

<details markdown="1">
<summary>예측하려는 조건을 fitting에서 제외해 보세요</summary>

검증한 건 이미 아는 길이에서 bias를 바꿨을 때의 보간 성능입니다. 길이에 따른 변화를 검증하려면 특정 길이에 해당하는 데이터 전체를 fitting 전에 따로 빼 두세요. 기존 범위 안에서 보간하는 경우와 범위를 벗어나 외삽하는 경우도 구분합니다. 여러 input slew와 load에서 inverter의 두 edge를 독립적인 기준값과 비교해야 합니다. 기준값이 TCAD 결과라면 일치하더라도 그 simulation을 잘 재현했다는 뜻이지 실제 소자와도 반드시 맞는다는 뜻은 아닙니다.

</details>

Model card를 전달할 때는 model 버전, 소자에 포함한 범위, 검증한 조건을 함께 명시합니다. Process, voltage, temperature의 **corner**는 선택한 동작 조건이지 확률분포가 아닙니다. Monte Carlo simulation을 하려면 설계상 동일한 개별 소자 사이의 차이까지 포함해 변동과 상관관계에 관한 자료가 더 필요합니다.

충분히 검증한 model card가 있어도 회로가 차지할 면적까지 알 수는 없습니다. 앞에서 reset 기능을 넣으려고 enable 신호를 전달하는 buffer의 첫 번째 inverter를 입력이 두 개인 NAND로 바꿨습니다. 이 gate에 필요한 transistor 수는 두 배가 되고 입력 배선도 하나 더 필요합니다. 차지하는 면적도 두 배가 될까요?
