---
title: "DTCO C · Simulation을 여덟 번만 할 수 있다면 어디부터 볼까?"
description: "같은 비용으로 grid search, random search, Gaussian process를 이용한 탐색을 비교합니다. 예측한 delay가 더 긴 곳을 먼저 평가하는 이유는 무엇일까요?"
date: 2026-12-23 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, bayesian-optimization, optimization, ppa]
topic: dtco
math: true
lang: ko
translation_key: dtco-23
series: dtco-from-scratch
series_order: 23
dtco_id: "23"
dtco_part: C
image:
  path: /assets/img/posts/dtco/23-cover.png
  alt: "41개 설정에서 저비용 모델은 매끄럽지만 정밀 모델에는 굴곡이 있습니다."
  width: 2400
  height: 1260
  mobile_path: /assets/img/posts/dtco/23-mobile-cover.png
  mobile_width: 1280
  mobile_height: 1056
  mobile_breakpoint: 575
  fit: contain
  hide_caption: true
pin: false
published: true
---

설계 검토 회의까지 쓸 수 있는 예산으로는 정밀 simulation을 여덟 번 더 돌릴 수 있습니다. Layout 변수 하나에 선택할 수 있는 값은 41가지입니다. 한 동료는 간격을 고르게 두고 여덟 곳을 고르자고 합니다. 다른 동료는 처음 몇 번의 결과로 곡선을 추정해 다음에 어디를 계산할지 정하자고 합니다. 대략적인 추세라면 훨씬 적은 비용으로 구할 수 있다는 동료도 있습니다.

누구의 방법으로 회의 자료를 준비할까요? 실행 전에 평가 기준부터 정합시다. 곡선에서 예측한 최솟값이 아니라 **비용이 큰 정밀 모델로 직접 계산한 delay 중 가장 짧은 값**을 비교합니다.

{% include dtco/notebook.html %}

## 탐색이 끝난 뒤 정답을 확인할 수 있는 예제

설정마다 0부터 40까지 번호를 매깁니다. 저비용 모델은 17에서 최솟값을 갖는 매끄러운 포물선입니다. 정밀 모델에는 작은 굴곡과 특정 구간에서 delay가 늘어나는 효과를 더했습니다. Gate 크기를 키우면 처음에는 유리하다가 나중에는 load가 커져 불리해지고, 중간에 배선 경로까지 바뀌면서 결과가 들쭉날쭉해지는 상황을 떠올리면 됩니다. 두 곡선 모두 예제로 만든 delay이고 단위는 ps입니다.

{% include dtco/diagram.html %}

이 예제에서는 모든 설정이 설계 제약을 만족합니다. 정밀 모델의 결과는 계산 비용을 지불한 설정에 한해 탐색에 쓸 수 있습니다. 아래 코드에서는 나중에 채점할 수 있도록 전체 곡선을 미리 계산해 두지만, 최적화 프로그램에는 그때까지 평가한 설정의 결과만 알려 줍니다. 채점 비용은 탐색 예산에 포함하지 않습니다.

## Delay 예측값을 얼마나 믿을 수 있을까?

정밀 계산을 한 번만 했다면 그 결과로 옆 설정의 delay도 어느 정도 짐작할 수 있을까요? 번호 순서대로 배선 길이를 조금씩 바꿨다면 가까운 번호끼리 결과도 비슷하리라고 기대할 수 있습니다. 반면 서로 무관한 layout에 임의로 번호를 붙였다면 번호가 가깝다는 사실만으로는 아무것도 알 수 없습니다.

계산 비용이 큰 모델의 결과를 적은 비용으로 예측하는 모델을 **surrogate**라고 합니다. Gaussian process(GP)는 가능한 곡선들에 확률분포를 부여합니다. 먼저 평균 곡선 $m_0(x)$를 정하고, 입력이 서로 다른 두 점에서 평균을 벗어나는 정도가 어떤 상관관계를 갖는지 정합니다. 이 예제에서는 설정값이 가까울수록 비슷하게 벗어난다고 가정합니다.

$$
k(x,z)=5^2\exp\left[-\frac{(x-z)^2}{2\cdot4^2}\right].
$$

데이터를 보기 전에 그럴듯한 곡선을 여러 개 그려 놓았다고 생각해 보세요. 설정 하나를 고르고 곡선마다 그 위치의 높이를 읽어 모으면 정규분포를 따릅니다. GP는 한 가지를 더 가정합니다. **모든 설정에서의 높이를 함께** 보면 결합정규분포를 따른다는 겁니다.

이제 설정 두 개를 고릅니다. 곡선마다 두 지점의 높이에서 각각 해당 지점의 평균을 빼고 두 편차를 곱합니다. 그 곱의 평균이 **공분산(covariance)**입니다. 두 지점에서 평균보다 함께 높거나 함께 낮으면 곱이 양수이고, 한쪽만 높고 다른 쪽은 낮으면 음수입니다. 이 곱을 평균했을 때 양수라면 두 값은 대체로 같은 방향으로 움직입니다. 이 공분산을 정하는 함수 $k$를 **kernel**이라고 합니다. 공분산을 두 표준편차의 곱으로 나누면 상관계수가 나옵니다.

데이터를 보기 전의 표준편차는 5 ps입니다. 네 칸 떨어진 설정끼리의 상관계수는 $e^{-1/2}$로 약 0.61입니다. 어디까지나 모델을 만들 때 정한 값입니다. 한 칸만 옮겨도 설계가 크게 달라진다면 곡선이 매끄럽다는 가정부터 맞지 않을 수 있습니다.

평가 전 평균이 70 ps이고 지금까지 계산한 결과는 설정 0에서 얻은 76.404 ps뿐이라고 합시다. 측정에 잡음이 없다고 가정하면 설정 4에서는 평균보다 $6.404 e^{-1/2}$ ps 더 걸릴 것으로 예측합니다. 관측한 곳에서 멀어질수록 평균에 더하는 값은 작아지고 표준편차는 다시 5 ps에 가까워집니다.

{% include dtco/diagram.html panel="2" %}

<details markdown="1">
<summary>한 곳만 확인했는데 왜 다른 곳의 불확실성도 줄어들까요?</summary>

서로 독립인 표준정규분포 난수 $U$와 $V$를 뽑아 두 설정의 delay를 다음과 같이 나타냅니다.

$$
\begin{aligned}
D_0 &= 70+5U,\\
D_4 &= 70+5cU\\
&\quad+5\sqrt{1-c^2}\,V,\\
c&=e^{-1/2}.
\end{aligned}
$$

첫 번째 난수는 두 delay에 모두 들어가고 두 번째 난수는 두 번째 delay에만 들어갑니다. 난수로 나타낸 건 곡선에 대한 예측의 불확실성입니다. 같은 설정으로 simulation을 다시 돌리면 결과는 그대로입니다. 두 delay의 분산은 각각 25이고 공분산은 $25c$입니다. 첫 번째 delay를 확인하면 이 모델에서는 $U=(76.404-70)/5$로 값이 정해집니다. 이제 $V$가 들어 있는 항만 모릅니다. 두 번째 설정에서 새로 구한 평균은 73.884 ps, 표준편차는 $5\sqrt{1-c^2}\approx3.975$ ps입니다.

예상보다 짧은 delay가 나왔다면 평균은 반대쪽으로 움직이지만 표준편차는 똑같습니다. Kernel과 관측 잡음의 크기가 정해져 있으면 여기서 계산하는 불확실성은 결과가 얼마나 의외였는지가 아니라 **어디를 확인했는지**에 따라 달라집니다.

</details>

결과가 하나 나올 때마다 평균 $m$과 표준편차 $\sigma$를 갱신합니다. **Bayesian optimization**에서는 이 예측을 바탕으로 다음에 평가할 곳을 정합니다. 아직 시도하지 않은 설정 중 아래 값이 가장 작은 곳을 고르는 방법이 있습니다.

$$
a(x)=m(x)-w\sigma(x).
$$

첫 항만 보면 delay가 짧을 것으로 예상되는 곳이 유리합니다. 여기서 불확실성에 비례하는 값을 빼 주면 아직 잘 모르는 곳도 선택할 가능성이 생깁니다. 이렇게 계산한 **lower confidence bound**는 탐색 순서를 정하기 위한 점수입니다. 다음 결과가 반드시 그 값보다 크다는 보장은 없습니다. $w=0$이면 불확실성을 고려하지 않습니다.

본 실험과는 별개로 두 후보만 비교해 볼까요? A의 예측값은 평균 64 ps에 표준편차 1 ps, B는 평균 68 ps에 표준편차 5 ps입니다. 평균만 보면 A가 낫습니다. 가중치를 2로 두면 점수는 각각 62 ps와 58 ps로 B가 더 낮아집니다. B를 **다음에 계산해 보기로** 한 겁니다. 설계 검토 때 B를 추천하기로 한 게 아니죠. 직접 계산해 보니 B가 73 ps였다면 그 차이가 분명해집니다.

{% include dtco/diagram.html panel="3" %}

좋은 결과가 예상되는 곳을 더 살펴볼지, 아직 잘 모르는 곳을 알아볼지 결정하는 문제를 흔히 **exploitation과 exploration 사이의 선택**이라고 합니다. [Snoek, Larochelle, Adams의 논문](https://www.cs.princeton.edu/~rpa/pubs/snoek2012practical.pdf)에서는 이때 쓸 만한 여러 방법을 다룹니다.

<details markdown="1">
<summary>GP를 갱신할 때 어떤 연립방정식을 풀까</summary>

이미 평가한 입력들의 인덱스를 $X$, 결과를 $y$라고 합시다. 모든 설정 쌍에 대해 구한 kernel 값을 모은 행렬을 $K$라고 합시다. 각 후보 $x$에 대해 다음 식에서 가중치 벡터를 구합니다.

$$
(K_{XX}+\epsilon I)v_x=K_{Xx}.
$$

그러면 관측값이 주어졌을 때 원래 함수의 조건부 평균과 분산은 다음과 같습니다.

$$
\begin{aligned}
m(x)&=m_0(x)\\
&\quad+(y-m_0(X))^T v_x,\\
\sigma^2(x)&=K_{xx}-K_{xX}v_x.
\end{aligned}
$$

아래 코드에서 대각선에 매우 작은 값을 더한 이유는 수치 계산을 안정적으로 하기 위해서입니다. 측정에 잡음이 있다면 그 영향도 모델에 반영합니다. [Rasmussen과 Williams의 책 2장](https://gaussianprocess.org/gpml/chapters/RW2.pdf)에서는 결합정규분포에 관측값이 주어졌을 때의 조건부분포를 구해 위 식을 유도합니다. 여기서 계산한 불확실성은 가정한 모델 안에서의 값입니다. 모델에서 빠진 물리 현상의 영향까지 알려 주지는 않습니다.

</details>

## 같은 예산으로 네 가지 방법 비교하기

Grid search와 random search, 기본 GP에는 정밀 모델을 여덟 번씩 쓸 수 있게 합니다. 기본 GP의 초기 평균은 모든 설정에서 70 ps입니다. 두 GP 모두 탐색 가중치는 2로 두고, 처음에 양 끝과 가운데를 계산하는 비용도 예산에 넣습니다. 네 번째 방법에서는 저비용 모델로 **모든** 설정을 계산하는 비용이 정밀 모델을 한 번 쓰는 비용과 같다고 가정합니다. 저비용 모델의 결과를 평균 곡선으로 쓰고 남은 일곱 번의 정밀 계산으로 오차를 학습합니다. 이렇게 정확도가 다른 두 모델을 함께 쓰는 데서 한발 더 나아가 [multi-fidelity optimization](https://proceedings.mlr.press/v70/kandasamy17a.html)에서는 매번 어느 정도로 정밀하게 계산할지도 정할 수 있습니다.

```python
import numpy as np

x = np.arange(41)
cheap = 63 + .036*(x-17)**2
truth = cheap + 3*np.cos(.60*x) + 4*np.exp(-.5*((x-20)/2)**2)
K = 25*np.exp(-.5*((x[:, None]-x[None, :])/4)**2)

def search(prior, calls, weight=2):
    seen = [0, 20, 40]
    while len(seen) < calls:
        # Columns of W contain the weights for all 41 predictions.
        A = K[np.ix_(seen, seen)] + 1e-8*np.eye(len(seen))
        W = np.linalg.solve(A, K[seen])
        mean = prior + (truth[seen]-prior[seen]) @ W
        var = K.diagonal() - (K[seen]*W).sum(axis=0)
        score = mean - weight*np.sqrt(np.maximum(0, var))
        score[seen] = np.inf
        seen.append(int(score.argmin()))
    return seen

def best(ids):
    return min(truth[ids])

grid = np.rint(np.linspace(0, 40, 8)).astype(int)
plain = search(np.full(41, 70.), 8)
mixed = search(cheap, 7)
rng = np.random.default_rng(23)
random_best = [best(rng.choice(41, 8, replace=False)) for _ in range(1000)]
for ids in (grid, plain, mixed):
    print(ids, round(best(ids), 3))
print(np.round(np.percentile(random_best, [25, 50, 75]), 3))
print(truth.argmin(), round(truth.min(), 3))
assert len(set(plain)) == 8 and len(set(mixed)) == 7
```

Grid search에서 얻은 최단 delay는 62.156 ps입니다. Random search를 독립적으로 1,000번 반복했을 때 각 탐색에서 얻은 최단 delay의 중앙값도 62.156 ps입니다. 가운데 절반은 60.623~63.201 ps에 분포합니다. 한 번의 탐색에 정밀 계산을 여덟 번씩 썼으니 1,000번 중 가장 운이 좋았을 때의 값을 가져와 여덟 번만 계산한 결과라고 하면 안 됩니다.

Random search는 모델을 만들지 않고도 확인할 수 있습니다. 서로 다른 설정 여덟 개를 무작위로 고르면 특정 설정이 포함될 확률은 $8/41\approx19.5\%$입니다. 최솟값이 한 곳에만 있으니 정답을 고를 확률도 같습니다. 한 번 놓쳤다고 해서 이상할 게 없죠. 실무에서는 timing 목표를 만족하는 설정을 하나라도 찾을 수 있을지가 더 중요할 수 있습니다. 목표를 만족하는 설정이 다섯 개라고 합시다. 그 다섯 개를 모두 놓치는 경우는 나머지 36개 중에서만 여덟 개를 뽑았을 때입니다.

$$
\Pr(\text{no success})=\frac{36}{41}\frac{35}{40}\cdots\frac{29}{34}.
$$

한 번씩 빗나갈 때마다 남은 후보 중에서 다시 빗나갈 확률을 차례로 곱합니다. 코드처럼 이미 고른 설정을 제외하고 나머지 중에서 같은 확률로 뽑으면 전부 놓칠 확률은 약 31.7%, 하나라도 찾을 확률은 약 68.3%입니다.

기본 GP에서는 63.201 ps, 두 모델을 함께 썼을 때는 63.965 ps가 나옵니다. 두 방법 모두 설정 15에 있는 최솟값 60.586 ps를 놓쳤습니다.

아래 실습에서 기본 GP가 설정 12를 평가한 직후에 멈추고 첫 그래프에서 15와 28을 비교해 보세요. 파란색 평균 곡선을 보면 15에서 delay가 더 짧을 것으로 예상되지만, 예측이 더 불확실한 곳은 28입니다. 불확실성까지 반영한 주황색 점수는 각각 약 61.40 ps와 60.30 ps입니다. 점수가 더 낮은 28을 다음에 평가하는 이유입니다. 아래 그래프를 보면 모델이 놓친 곳에서 실제로는 곡선이 움푹 들어가 있습니다. 탐색을 끝까지 진행하면 마지막으로 평가하는 설정은 25입니다.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>연습: 탐색 가중치를 1로 바꾸면 grid search보다 좋은 결과를 얻을까요?</summary>

이번에는 15를 선택해 최솟값을 찾습니다. 다만 결과를 본 다음 가장 유리한 가중치를 고르는 것도 시작할 때는 없었던 정보를 쓰는 셈입니다. 새로 비교할 때는 가중치와 탐색 방법을 미리 정해 두고 처음 보는 문제로 평가해야 합니다. 조정에 든 비용도 예산에 넣거나 별도로 밝혀야 합니다.

</details>

## 실제 칩 설계에서 자동화하려면

소자 변수를 연속적으로 바꾸는 sweep이라면 매끄러운 곡선을 가정한 GP가 잘 맞을 수 있습니다. 회로마다 연결 구조가 다르다면 설계 ID만으로는 부족합니다. 어떤 cell과 net이 어떻게 연결됐는지도 입력에 반영해야 합니다. 같은 sweep에서 이웃한 점을 잘 맞히는지만 보지 말고 학습에 쓰지 않은 설계에서도 확인해야 합니다. Compact model을 맞출 때도 여러 parameter 조합이 같은 전류 곡선을 재현할 수 있습니다. 이 경우에는 조합마다 예측이 달라지는 bias에서 전류를 다시 재거나 전하를 측정하는 편이 낫습니다. 데이터로 구별할 수 없는 parameter 조합은 최적화로도 하나를 확정할 수 없습니다.

Block 설계에서는 routing에 실패한 경우와 배선까지 마쳤지만 timing이 좋지 않은 경우부터 구분합니다. [Constrained search](https://proceedings.mlr.press/v32/gardner14.html)에서는 제약을 만족할 가능성이 높은 곳도 학습할 수 있습니다.

전력과 delay를 모두 줄여야 한다면 그래프에서 모든 설계보다 오른쪽 위에 기준점을 하나 잡습니다. 지금까지 제약을 만족한 각 점에서 기준점까지 직사각형을 그려 색칠합니다. 색칠한 영역 안의 어느 점을 골라도 이미 찾은 설계 중에 전력을 더 쓰지 않으면서 delay도 더 길지 않은 설계가 있습니다. 새 후보를 추가했을 때 색칠한 면적이 늘어나면 전력과 delay 사이에서 선택할 수 있는 최선의 조합, 즉 **Pareto frontier**가 달라집니다. 아직 평가하지 않은 후보의 결과는 불확실하므로 예측 분포에 따라 늘어날 면적의 평균을 구합니다. 이것이 [expected hypervolume improvement](https://arxiv.org/abs/2006.05078)입니다.

{% include dtco/diagram.html panel="4" %}

새 점은 7 mW, 80 ps입니다. 여기서 기준점까지 직사각형을 그리면 꽤 넓어 보이지만 기존 설계로 이미 색칠한 부분을 빼야 합니다. 전력 7에서 9 mW, delay 80에서 95 ps 사이만 새로 늘었습니다. 넓이는 $2\times15=30$ mW·ps입니다. 선택한 좌표에서 면적으로 매긴 점수이지, 실제 동작 중에 소비한 에너지를 측정한 값은 아닙니다.

자동화 agent에 설정을 제안하고 [OpenROAD AutoTuner](https://openroad-flow-scripts.readthedocs.io/en/latest/user/InstructionsForAutoTuner.html) 같은 도구를 실행하는 일을 맡길 수 있습니다. 대신 검증은 별도로 합니다. 실행한 작업의 ID, 도구와 library의 버전, 제약 조건, seed, 단위, 정상 종료 여부, 어느 단계의 report인지까지 대조해야 합니다. 실패한 작업도 비용과 함께 기록합니다. 어제 성공한 작업의 timing report가 남아 있다고 해서 오늘 routing에 실패한 설정이 최적 설계로 뽑혀서는 안 됩니다.

회의 전에 grid search를 선택했다면 17에서 얻은 62.156 ps를 제시할 수 있습니다. 처음 정한 가중치로 비교하면 두 GP가 찾은 값보다 짧습니다. 채점할 때는 더 짧은 delay를 발견했지만, 세 방법 모두 탐색 중에는 그 설정을 평가하지 못했습니다. 실제 설계 검토에서는 제약을 만족한다고 **직접 확인한** 후보 중 가장 좋은 조합을 추천하고, 같은 결과를 다시 얻을 수 있도록 실행 조건과 report도 함께 제시합니다.
