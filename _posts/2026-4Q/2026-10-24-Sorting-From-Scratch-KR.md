---
title: "정렬 알고리즘: 원리와 구현, 시간 복잡도 분석"
description: "Insertion sort에 binary search를 쓰면 왜 비교 횟수가 늘기도 할까요? 숫자 여덟 개가 든 배열 하나를 두 가지 방법으로 정렬하면서 몇 번 비교하고 배열에 몇 번 쓰는지 세어 봅니다. 숫자가 보이지 않는 카드 세 장도 두 번만 비교해서 정렬할 수 있을까요?"
date: 2026-10-10 09:00:00 +0900
categories: ["Data Structure & Algorithm"]
tags: [search-algorithms, algorithms, data-structures, python, sorting]
math: true
interactive_labs: [sorting]
pin: false
topic: search-algorithms
lang: ko
translation_key: sorting-from-scratch
image:
  path: /assets/img/posts/2026-10-24-sorting-from-scratch/cover-sorting.png
  alt: "여섯 record의 정렬 전후 위치를 선으로 연결하고 key가 4인 record를 강조했습니다."
  width: 1600
  height: 900
  fit: contain
  hide_caption: true
---

[Read in English]({{ site.baseurl }}/posts/Sorting-From-Scratch/) / [직접 실행하는 Python notebook]({{ site.baseurl }}/assets/notebooks/sorting-from-scratch-ko.ipynb) / [Python 구현 모음]({{ site.baseurl }}/assets/code/sorting-reference.py)

`[4, 1, 3, 2]`에서 왼쪽부터 이웃한 숫자를 비교해 볼까요? `4`와 `1`의 자리를 바꾸고, 그다음에는 `4`와 `3`의 자리를 바꾸면 `[1, 3, 4, 2]`가 됩니다. 앞의 세 숫자는 오름차순이지만, 맨 뒤의 `2`는 `4`와 `3`보다 작습니다. `2`를 어디까지 옮겨야 할까요?

이번에는 숫자 천 개가 이미 순서대로 놓여 있고, 맨 끝에 새로 추가한 숫자 하나가 맨 앞쪽에 들어가야 한다고 해 보죠. 가운데 값과 비교해서 왼쪽과 오른쪽 중 어디에 넣을지 정하는 과정을 반복하면 열 번 정도만 비교해도 자리를 찾을 수 있습니다. 그런데 **그 자리에 숫자를 넣으려면 뒤에 있는 숫자들은 어떻게 해야 할까요?** 들어갈 자리를 찾는 일과 실제로 자리를 만드는 일은 다릅니다.

숫자가 여덟 개뿐이어도 차이가 납니다. 어떤 배열은 binary search를 쓰면 비교 횟수가 28번에서 17번으로 줄지만 배열에 쓰는 횟수는 그대로입니다. 반대로 비교 횟수가 7번에서 13번으로 늘어나는 배열도 있습니다. 두 배열은 무엇이 다를까요?

## 1. 정렬의 조건과 stability <span class="sorting-section-anchor" id="1-정렬이-끝났다는-것은-무슨-뜻일까"></span>

길이가 $n$인 입력 $A$를 오름차순으로 정렬한 결과 $B$는 다음 두 조건을 만족해야 합니다.

$$
\begin{gathered}
B:\ \text{same records as }A,\\
k(B_i)\le k(B_{i+1}),\\
0\le i<n-1.
\end{gathered}
\tag{1}
$$

정렬할 때 함께 옮겨야 하는 데이터 한 건을 **record**라고 합니다. 예를 들어 학생을 점수순으로 정렬할 때는 이름과 학번도 점수를 따라가야 합니다. 이때 정렬 기준인 점수가 **key**이고, $k$는 각 학생의 정보에서 점수를 읽어 오는 함수입니다. 숫자만 정렬한다면 그 숫자 자체를 key로 쓸 수 있습니다.

동점인 학생이 둘이라고 해서 한 명이 사라져서는 안 되겠죠. 입력에 있던 record가 개수까지 그대로 남아 있어야 한다는 게 첫 번째 조건인 **permutation condition**입니다. `[1, 2, 3, 4]`는 오름차순이지만 `[4, 1, 1, 2]`를 정렬한 결과는 아닙니다.

`key` 함수는 정렬하는 동안 같은 record에 대해 항상 같은 값을 반환해야 하며, 데이터를 수정하는 등의 부수 효과가 없어야 합니다. 아래 구현에서는 같은 record의 `key`를 여러 번 구할 수 있습니다. 반면 Python의 built-in sort는 입력 record마다 한 번만 계산합니다. Key를 구하는 데 시간이 많이 걸린다면 이 차이도 성능에 영향을 줍니다.

유한한 숫자로 이루어진 배열이라면, 이웃한 값만 비교해 두 번째 조건을 확인할 수 있습니다.

```python
def is_sorted(a, key=lambda x: x):
    """Check adjacent keys without changing the input."""
    return all(key(a[i]) <= key(a[i + 1])
               for i in range(len(a) - 1))

assert is_sorted([1, 2, 2, 7])
assert not is_sorted([1, 7, 2])
assert is_sorted([])
```

왜 모든 쌍을 비교하지 않아도 될까요? $B_0\le B_1$이고 $B_1\le B_2$이면 transitivity에 의해 $B_0\le B_2$이기 때문입니다. 이를 반복해서 적용하면 멀리 떨어진 두 값의 순서도 확인할 수 있습니다. 다만 비교 규칙이 일관돼 있어야 합니다. Floating-point NaN처럼 일반적인 total order를 따르지 않는 값이 있다면, 정렬할 때 그 값을 어떻게 처리할지 먼저 정해야 합니다.

**Stable sort**는 key가 같은 record끼리 원래 순서를 유지합니다. 아래처럼 숫자에 a, b를 붙여서 같은 값의 두 record를 구별해 봅시다.

$$
[2_a,1_a,2_b]\ \longrightarrow\ [1_a,2_a,2_b]
\tag{2}
$$

입력에서 먼저 나온 `2a`가 정렬 후에도 `2b` 앞에 있습니다. 반면 `[1a, 2b, 2a]`는 숫자순으로는 맞지만 두 record의 순서가 바뀌었습니다. a, b는 record를 구별하는 label일 뿐 key에는 포함되지 않습니다. 접수 순서대로 쌓인 요청을 우선순위에 따라 정렬한다면, 우선순위가 같은 요청은 먼저 접수한 순서대로 처리할 수 있어야 합니다. 이럴 때 stability가 중요합니다.

**In-place**는 stability가 아니라 공간 사용에 관한 용어입니다. 입력 배열을 직접 수정한다는 것만으로 constant auxiliary space를 쓰는 것은 아닙니다. 길이 $n$짜리 buffer를 따로 만들 수도 있기 때문입니다. 여기서 **constant auxiliary space**는 주어진 입력 외에 $O(1)$개의 record slot과 고정된 수의 index만 쓴다는 뜻입니다. Recursion stack도 auxiliary space에 포함합니다.

**insertion**을 고르고 `4, 1, 3, 2`를 입력한 뒤 **입력 적용**을 누르세요. **한 단계**를 누르며 큰 숫자들을 오른쪽으로 옮기는 동안 삽입할 숫자는 어디에 있는지 확인해 보세요. 이번에는 **bubble**을 골라 같은 배열을 정렬해 보세요. 배열에 쓰는 횟수도 같을까요?

{% include interactive/article-lab.html id="sorting-playground" %}

화면에서는 **key를 비교한 횟수**와 **배열에 쓴 횟수**를 따로 셉니다. 서로 다른 두 칸의 값을 바꾸면 두 번입니다. 따로 보관한 값을 원래 칸에 다시 써도 한 번으로 셉니다. 임시 배열에 복사하는 작업도 포함합니다. Index를 검사하거나 화면을 그리는 작업은 세지 않습니다. 슬라이더를 움직이면 재생 속도만 달라집니다.

## 2. Cost model과 asymptotic bound <span class="sorting-section-anchor" id="2-big-o를-읽을-때-빠뜨리기-쉬운-조건"></span>

정렬 비용은 입력 크기만으로 결정되지 않습니다. 길이가 같은 배열이라도 얼마나 뒤섞여 있는지, key로 어떤 값을 허용하는지에 따라 작업량이 달라집니다.

| 기호 | 의미 |
| --- | --- |
| $n$ | Record 수. |
| $I$ | Inversion 수. 앞의 값이 뒤의 값보다 큰 index 쌍의 수입니다. |
| $K$ | 허용하는 정수 key 범위의 크기. |
| $b$ | Radix: 한 digit이 가질 수 있는 값의 수. |
| $d$ | Digit을 처리하는 pass 수. |
| $r$ | Run 수. Run은 이미 순서대로 놓인 연속 구간입니다. |
{: .sorting-compact-table }

**Unit-cost comparison model**에서는 두 key를 비교하거나 record reference 하나를 읽거나 쓰는 데 드는 비용을 $O(1)$로 봅니다. 크기가 제한된 index를 계산할 때도 마찬가지입니다. 실제 CPU에서 각 연산에 걸리는 시간은 다를 수 있습니다. 긴 문자열을 비교하려면 여러 글자를 읽어야 할 수 있고, 매우 큰 정수의 비교 비용은 bit 수에 따라 달라집니다.

같은 입력이 주어지면 항상 같은 과정을 거치는 알고리즘을 **deterministic algorithm**이라고 합니다. 입력 $A$를 처리하는 데 드는 작업량을 $T(A)$라고 합시다. 길이가 같은 입력끼리 비교했을 때 작업량이 가장 적은 경우가 best case이고, 가장 많은 경우가 worst case입니다.

$$
\begin{aligned}
T_{\mathrm{best}}(n)&=\min_{\operatorname{len}(A)=n}T(A),\\
T_{\mathrm{worst}}(n)&=\max_{\operatorname{len}(A)=n}T(A).
\end{aligned}
\tag{3}
$$

Average case를 분석하려면 먼저 어떤 입력이 어떤 확률로 주어지는지 정해야 합니다. 가령 서로 다른 key $n$개를 나열하는 모든 순서가 같은 확률로 나온다고 가정할 수 있습니다. 반면 randomized algorithm의 **expected time**은 입력을 고정하고 알고리즘이 무작위로 내리는 선택에 따라 걸리는 시간을 평균한 값일 수도 있습니다. 두 평균을 비교할 때는 무엇을 무작위로 뽑았는지부터 확인해야 합니다.

Asymptotic notation은 입력이 커질 때 연산량이 얼마나 빨리 증가하는지를 나타냅니다.

$$
\begin{array}{ccl}
O(g(n))&:&\text{upper bound},\\
\Omega(g(n))&:&\text{lower bound},\\
\Theta(g(n))&:&\text{tight bound}.
\end{array}
\tag{4}
$$

$O$는 upper bound, $\Omega$는 lower bound를 나타내며, $\Theta$는 같은 증가율에 대한 upper bound와 lower bound가 모두 성립한다는 뜻입니다. **Big O 자체가 worst case를 뜻하지는 않습니다.** “Insertion sort의 best case는 $\Theta(n)$, worst case는 $\Theta(n^2)$”라고 하면 입력 조건이 다른 두 경우를 각각 설명한 것입니다. $\Theta(n)$인 함수도 $O(n^2)$라고 쓸 수는 있지만, 이렇게 느슨한 bound로는 두 증가율의 차이를 제대로 드러낼 수 없습니다.

예를 들어 $n=1024$이면 $n^2=1{,}048{,}576$이지만 $n\log_2n=10{,}240$입니다. 이는 두 식의 증가율을 비교한 값이며, 실제 비교 횟수를 측정한 결과는 아닙니다. 작은 배열에서는 constant factor, branch, memory access, 함수 호출 비용이 증가율의 차이보다 더 크게 작용할 수 있습니다.

## 3. 정렬 알고리즘의 분류 <span class="sorting-section-anchor" id="3-정렬에는-서로-다른-계열이-있다"></span>

정렬 알고리즘은 어떤 정보를 이용해 record의 순서를 정하는지에 따라 나눌 수 있습니다.

- **Local update:** 최솟값을 고르거나, 순서가 뒤집힌 이웃을 바꾸거나, 정렬된 prefix에 하나씩 삽입합니다.
- **Merge:** 정렬된 두 run에서 맨 앞의 record를 비교해 작은 것부터 꺼냅니다.
- **Partition:** pivot과의 대소관계에 따라 record를 나눈 뒤 양쪽 구간을 정렬합니다.
- **Heap order:** 남은 값 중 최댓값이 root에 오도록 tree의 순서 조건을 유지합니다.
- **Key distribution:** 정수의 범위나 digit을 읽어 output 위치를 직접 정합니다.
- **Fixed comparator schedule:** 비교 대상과 순서를 미리 정하고, 서로 겹치지 않는 비교는 병렬로 실행합니다.

여러 방법을 조합하기도 합니다. Run-based sort는 입력에서 이미 정렬된 구간을 찾아 합칩니다. Introsort는 한 구간을 계속 나누다가 미리 정한 깊이에 이르면 남은 구간을 heapsort로 정렬합니다.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-01-families.svg" alt="이웃한 두 값의 swap, 두 run의 merge, pivot 3을 기준으로 한 partition, max-heap, key별 배치, 4-wire sorting network를 여섯 패널에서 숫자로 비교합니다." width="1536" height="1632"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-01-families-mobile.svg" alt="여섯 가지 정렬 방법을 세로로 나열하고, 숫자의 이동은 화살표로, heap과 comparator의 연결은 선으로 나타냈습니다." width="768" height="3072"></div>

*Figure 1. (a) Bubble sort에서 순서가 뒤집힌 이웃을 한 번 바꿉니다. 한 쌍의 순서를 바로잡아도 다른 곳에는 역순인 쌍이 남습니다. (b) 정렬된 두 run을 merge합니다. 색은 각 record가 어느 run에서 왔는지 나타냅니다. (c) Pivot 3보다 작은 값, 같은 값, 큰 값으로 나눕니다. 왼쪽 구간의 2와 1은 아직 정렬되지 않았습니다. (d) Max-heap은 parent와 child 사이의 순서만 보장하며, sibling끼리의 순서는 정하지 않습니다. (e) Key 값에 따라 목적지를 정합니다. (f) Bitonic network는 고정된 comparator 여섯 개로 [3, 1, 4, 2]를 정렬합니다. 왼쪽에서 오른쪽으로 진행하며, 각 화살표 끝으로 작은 값이 갑니다. 패널마다 별도의 예제를 사용합니다.*

‘이진 정렬’이라는 이름만으로는 알고리즘을 특정하기 어렵습니다. **Binary insertion sort**는 삽입 위치를 binary search로 찾고, **binary heapsort**는 binary heap을 씁니다. **Bitonic sort**는 비교 순서가 정해진 network를 이용합니다. 이름이 비슷해도 원리와 time complexity는 서로 다릅니다.

## 4. Brute force와 random search <span class="sorting-section-anchor" id="4-무작위로-섞기와-exhaustive-brute-force"></span>

### 4.1 Bogosort: 무작위 재시도와 expected cost <span class="sorting-section-anchor" id="41-bogosort-맞을-때까지-다시-섞는다면"></span>

배열을 무작위로 섞은 뒤 정렬됐는지 확인합니다. 정렬되지 않았다면 다시 섞습니다. 정렬 여부는 쉽게 알 수 있지만, 이 방법으로 정답을 얻으려면 얼마나 기다려야 할까요?

`[3, 1, 2]`를 나열하는 방법은 `[1,2,3]`, `[1,3,2]`, `[2,1,3]`, `[2,3,1]`, `[3,1,2]`, `[3,2,1]`의 여섯 가지입니다. 이 중 정렬된 것은 첫 번째뿐입니다. 다시 섞어도 앞서 확인한 순서가 나올 수 있습니다. 이미 검사한 후보를 기억해서 제외하는 방식이 아니기 때문입니다.

**Key가 모두 다른** record $n$개를 나열한다고 합시다. 첫 자리에 올 수 있는 record는 $n$개, 그다음 자리에 올 수 있는 record는 남은 $n-1$개입니다. 이런 식으로 곱하면 가능한 순서는 $n!$가지이고, 그중 오름차순은 하나뿐입니다. 매번 독립적으로 섞고 모든 순서가 같은 확률로 나온다면 한 번에 성공할 확률은 다음과 같습니다.

$$
p=\frac{1}{n!}.
\tag{5}
$$

처음에는 정렬되지 않은 배열에서 시작합니다. 처음으로 정렬에 성공할 때까지 섞은 횟수를 $X$라고 합시다. $X$가 $m$보다 크려면 앞의 $m$번을 전부 실패해야 합니다. 매번 실패할 확률은 $1-p$이고 각 시도는 서로 독립입니다. 이때 $X$는 **geometric distribution**을 따릅니다.

$$
\begin{aligned}
\Pr(X>m)&=(1-p)^m,\\
\mathbb E[X]&=\frac{1}{p}=n!.
\end{aligned}
\tag{6}
$$

왜 평균이 $1/p$일까요? 일단 한 번 섞습니다. 실패할 확률은 $1-p$이고, 실패했다면 처음과 똑같은 상황입니다. 앞으로 더 섞어야 할 횟수의 평균도 처음과 같으므로 $\mathbb E[X]=1+(1-p)\mathbb E[X]$입니다. 이 식을 정리하면 식 (6)의 기댓값을 얻습니다.

Fisher-Yates shuffle로 한 번 섞는 데는 $\Theta(n)$, 정렬됐는지 확인하는 데는 최대 $O(n)$이 걸립니다. 검사를 시작하자마자 순서가 틀린 곳을 찾더라도 이미 배열 전체를 섞은 뒤입니다. 따라서 처음에 정렬되지 않았고 key가 모두 다르면 평균적으로 $\Theta(n\,n!)$이 걸립니다. 처음부터 정렬돼 있었다면 한 번의 검사로 끝나므로 $\Theta(n)$입니다.

그럼 아무리 오래 걸려도 $n!$번이면 끝날까요? 몇 번을 시도하든 $(1-p)^m>0$이므로 $m$번 연속으로 실패할 가능성이 있습니다. 위 가정하에서 언젠가 성공할 확률은 1이지만, 반드시 몇 번 안에 끝난다고 보장할 수는 없습니다.

**같은 key가 여럿이면 어떨까요?** `[2a, 1, 2b]`를 섞으면 `[1, 2a, 2b]`와 `[1, 2b, 2a]`가 모두 숫자순입니다. 여섯 가지 중 두 가지가 정답이므로 성공 확률은 $2/6=1/3$입니다. Stability까지 요구하면 두 번째 결과는 정답에서 빠집니다.

아래 코드는 무한히 기다리지 않도록 shuffle 횟수를 제한합니다.

```python
# Requires is_sorted from Section 1.
import random

def bogo_sort_bounded(a, max_shuffles=2000, seed=0):
    """Return (sorted copy or None, shuffles used); never change a."""
    if max_shuffles < 0:
        raise ValueError("max_shuffles must be nonnegative")
    a = list(a)  # Keep the caller's input intact.
    rng = random.Random(seed)
    for attempts in range(max_shuffles + 1):
        if is_sorted(a):
            return a, attempts
        if attempts < max_shuffles:
            rng.shuffle(a)
    return None, max_shuffles

result, attempts = bogo_sort_bounded([3, 1, 2])
assert result is None or result == [1, 2, 3]
```

Seed를 고정하면 같은 실행 결과를 재현할 수 있습니다. 다만 pseudorandom generator로 유한 번 실행해 본 결과만으로는, 이론에서 가정한 shuffle의 independence와 uniform distribution을 증명할 수 없습니다.

{% include interactive/article-lab.html id="sorting-random" %}

$n$을 하나 늘려 보세요. 섞는 횟수의 기댓값은 이전의 $n+1$배가 됩니다. 실습에서는 정렬에 성공하면 바로 멈추고, 성공하지 못해도 2,000번까지만 섞습니다. 마지막 시도에서 성공할 수도 있습니다. **서로 다른 key 개수 n**을 6으로 맞추고 **Seed**에 `6625`를 입력한 뒤 **끝까지 보기**를 눌러 보세요.

### 4.2 Permutation sort: 모든 permutation 확인 <span class="sorting-section-anchor" id="42-모든-permutation을-빠짐없이-확인하면"></span>

같은 후보를 다시 뽑는 대신, 모든 permutation을 하나씩 확인하는 brute force도 가능합니다.

```python
# Requires is_sorted from Section 1.
from itertools import permutations

def permutation_sort(a):
    # Only use tiny inputs: every candidate is a complete ordering.
    for candidate in permutations(a):
        if is_sorted(candidate):
            return list(candidate)

assert permutation_sort([3, 1, 2]) == [1, 2, 3]
```

Key가 모두 다르면 $n!$개 후보 중 하나가 정답입니다. Worst case에서는 마지막 후보까지 확인해야 합니다. 이 구현은 길이 $n$인 후보를 하나 만들 때마다 $\Theta(n)$이 걸리므로 worst-case time이 $\Theta(n\,n!)$입니다. 언젠가는 답을 찾지만, 앞선 후보를 검사하며 알아낸 대소관계를 거의 재사용하지 못합니다.

Brute force는 특정 알고리즘의 이름이 아니라 문제를 푸는 방식을 가리킵니다. Selection sort도 brute force로 분류하곤 하지만, quadratic time은 모든 permutation을 확인하는 데 걸리는 시간보다 훨씬 짧습니다.

## 5. Selection sort: 최솟값 선택 <span class="sorting-section-anchor" id="5-selection-sort-한-자리씩-확정하기"></span>

Selection sort는 아직 정렬하지 않은 suffix에서 최솟값을 찾아 그 구간의 맨 앞에 놓습니다.

`[4, 1, 3, 2]`의 첫 scan에서는 index `0`의 `4`를 최솟값 후보로 정합니다. 다음 값 `1`이 `4`보다 작으므로 `smallest`를 index `1`로 바꿉니다. 이후 `3`과 `2`를 확인해도 현재 후보인 `1`보다 작지 않으므로 `smallest`는 그대로입니다. Scan하는 동안에는 record를 옮기지 않고 최솟값 후보의 index만 갱신합니다. Scan이 끝나면 한 번 swap해서 `1`을 맨 앞에 놓습니다.

아래에서 세로선 왼쪽은 위치가 확정된 prefix이고, 오른쪽은 최솟값을 더 찾아야 하는 suffix입니다.

```text
       fixed | remaining
start        | 4 1 3 2
left=0     1 | 4 3 2
left=1   1 2 | 3 4
left=2 1 2 3 | 4
```

Swap으로 오른쪽 suffix의 순서가 바뀌어도 왼쪽 prefix의 위치는 확정돼 있습니다. 다음 scan에서는 suffix만 확인하면 됩니다.

```python
def selection_sort(a, key=lambda x: x):
    """Sort a in place and return the same list; not stable."""
    for left in range(len(a) - 1):
        smallest = left
        for j in range(left + 1, len(a)):
            if key(a[j]) < key(a[smallest]):
                smallest = j
        # Everything before left is already final.
        if smallest != left:
            a[left], a[smallest] = a[smallest], a[left]
    return a

values = [4, 1, 3, 2]
result = selection_sort(values)
assert values == [1, 2, 3, 4]
assert result is values  # The caller sees the same modified list.
```

이 selection sort와 아래의 bubble sort, insertion sort는 전달받은 list 자체를 수정합니다. `return a`로 반환하는 것도 복사본이 아니라 같은 list입니다. `range(len(a) - 1)`은 `left = 0`부터 `n - 2`까지 실행됩니다. 마지막 한 칸의 위치는 자동으로 정해지므로 따로 탐색할 필요가 없습니다.

**Invariant**는 반복문의 각 단계에서 계속 유지되는 조건입니다. 여기서는 매 반복이 시작될 때, 전체 입력에서 가장 작은 `left`개의 key가 prefix에 오름차순으로 놓여 있어야 합니다. 처음에는 prefix가 비어 있으므로 이 조건을 만족합니다. 나머지 suffix에서 최솟값을 찾아 prefix 바로 뒤에 놓으면, 조건을 유지하면서 prefix를 한 칸 늘릴 수 있습니다. 이 과정을 반복해 값이 하나만 남으면 그 값이 마지막 자리에 들어갑니다.

각 scan의 key 비교 횟수는 차례로 $n-1,n-2,\ldots,1$입니다.

$$
\begin{aligned}
C(n)&=\sum_{j=1}^{n-1}j\\
&=\frac{n(n-1)}{2}\\
&=\Theta(n^2).
\end{aligned}
\tag{7}
$$

이미 정렬된 입력에서도 비교 횟수는 같습니다. Best case, average case, worst case 모두 비교 횟수가 배열 길이의 제곱에 비례합니다. 반면 swap은 최대 $n-1$번이므로, 역순 입력에서는 insertion sort보다 record를 적게 옮길 수 있습니다. Big O가 같아도 비교 횟수와 쓰기 횟수가 각각 같은 것은 아닙니다.

이처럼 swap하는 구현은 stable하지 않습니다. `[2a, 2b, 1]`에서 마지막 `1`과 `2a`를 바꾸면 `[1, 2b, 2a]`가 됩니다. `<`를 써서 최솟값이 같을 때 먼저 발견한 record를 고르더라도 stability를 보장할 수 없습니다. 멀리 떨어진 record를 swap하면서 같은 key끼리의 순서가 뒤집힐 수 있기 때문입니다.

## 6. Bubble sort: 이웃 비교와 swap <span class="sorting-section-anchor" id="6-bubble-sort-순서가-뒤집힌-이웃끼리-바꾸기"></span>

Bubble sort는 왼쪽부터 이웃한 값을 비교하고, 순서가 뒤집혀 있으면 swap합니다. 큰 값은 작은 이웃을 만날 때마다 오른쪽으로 이동합니다. 따라서 한 pass가 끝나면 남은 값 중 최댓값 하나가 맨 오른쪽에 놓입니다.

같은 입력 `[4, 1, 3, 2]`를 넣어 보겠습니다. Selection sort는 scan을 마칠 때까지 record를 옮기지 않았습니다. 반면 bubble sort는 순서가 뒤집힌 이웃을 발견할 때마다 바로 swap합니다.

```text
pass 1:
4 1 3 2
1 4 3 2   swap 4,1
1 3 4 2   swap 4,3
1 3 2 | 4 swap 4,2
pass 2:
1 2 | 3 4
pass 3:
1 2 3 4   no swap; stop
```

`j`와 `j + 1`의 비교가 끝나면, 그때까지 확인한 값 중 최댓값 하나가 `j + 1`에 놓입니다. 다음 단계에서는 그 최댓값을 오른쪽 이웃과 비교합니다. 이 과정을 반복하면 앞부분이 아직 뒤섞여 있더라도 맨 오른쪽에는 최댓값이 옵니다. 다음 pass에서는 `end`를 줄여 위치가 확정된 이 값을 비교 대상에서 제외합니다.

```python
def bubble_sort(a, key=lambda x: x):
    """Stably sort a in place and return the same list."""
    for end in range(len(a) - 1, 0, -1):
        changed = False
        for j in range(end):
            if key(a[j]) > key(a[j + 1]):
                a[j], a[j + 1] = a[j + 1], a[j]
                changed = True
        # A pass with no swaps proves all remaining neighbors are ordered.
        if not changed:
            break
    return a

assert bubble_sort([4, 1, 3, 2]) == [1, 2, 3, 4]
```

Pass마다 오른쪽의 확정된 suffix가 한 칸씩 늘어납니다. `changed`는 불필요한 pass를 막는 early-exit flag입니다. 이미 정렬된 입력에서는 한 pass 동안 $n-1$번 비교하고 한 번도 swap하지 않으므로 바로 끝납니다. Best-case time은 $\Theta(n)$입니다. 서로 다른 값이 역순으로 들어오면 모든 pass가 필요해 $\Theta(n^2)$이 걸립니다. 서로 다른 key의 모든 permutation이 같은 확률로 들어오면 평균 작업량도 배열 길이의 제곱에 비례합니다.

한 pass에서 한 번도 swap하지 않았다면 왜 멈춰도 될까요? 남은 prefix에서 모든 이웃을 비교했고 순서가 뒤집힌 곳이 없었으므로, 이 prefix는 정렬돼 있습니다. 오른쪽 suffix에는 이미 큰 값들이 오름차순으로 놓여 있습니다. 따라서 배열 전체의 정렬이 끝난 것입니다. 단순히 “거의 정렬돼 보인다”고 판단해서 멈추는 것이 아닙니다.

왼쪽 key가 오른쪽보다 클 때만 swap하므로, 같은 key의 두 record는 순서가 뒤집히지 않습니다. 따라서 이 구현은 stable합니다.

다만 아주 작은 값이 맨 오른쪽에 있다면 비효율적입니다. 왼쪽에서 오른쪽으로 진행하는 한 pass에서 이 값은 왼쪽으로 한 칸밖에 이동하지 못합니다. 나머지 값들이 거의 정렬돼 있더라도 여러 pass를 거쳐야 합니다. Insertion sort는 이런 입력을 훨씬 적은 비교로 처리할 수 있습니다.

## 7. Insertion sort: 정렬된 prefix에 삽입 <span class="sorting-section-anchor" id="7-insertion-sort-실제로-뒤집힌-쌍만큼-이동하기"></span>

Insertion sort는 배열 앞쪽에 정렬된 prefix를 유지합니다. 다음 record를 임시 변수에 보관하고, prefix에서 그보다 큰 record들을 오른쪽으로 한 칸씩 밀어 자리를 만든 뒤 삽입합니다.

`[4, 1, 3, 2]`에서는 다음과 같이 세 번 삽입합니다.

```text
sorted  | unprocessed
4       | 1 3 2
1 4     | 3 2   (shift 4)
1 3 4   | 2     (shift 4)
1 2 3 4 |       (shift 4,3)
```

`item = a[i]`는 record를 임시 변수에 보관할 뿐, Python list에서 삭제하거나 길이를 줄이지는 않습니다. 첫 삽입에서 `4`를 오른쪽으로 밀면 배열은 잠시 `[4, 4, 3, 2]`가 되지만, `1`은 `item`에 남아 있습니다. 이때 index `0`은 **hole**, 즉 다음에 채울 자리로 취급합니다. 그 칸의 기존 값은 무시하고 `item`을 써 넣으면 `[1, 4, 3, 2]`가 됩니다. 중간에 `4`가 두 번 보이더라도 record가 추가되거나 `1`이 사라진 것은 아닙니다. Hole을 제외한 배열과 `item`을 합쳐 보면 원래 record가 모두 보존돼 있습니다.

이번에는 `3`을 따로 보관하고 `4`를 다시 오른쪽으로 밉니다. 배열에는 `[1, 4, 4, 2]`가 남지만, 빈자리를 표시하면 `[1, _, 4, 2]`입니다. 이제 비교할 값은 1과 4가 아니라 **배열의 1과 따로 보관한 3**입니다. `1`은 그대로 두고 빈자리에 `3`을 넣으면 됩니다.

```python
def insertion_sort(a, key=lambda x: x):
    """Stably sort a in place and return the same list."""
    for i in range(1, len(a)):
        item = a[i]
        item_key = key(item)
        j = i - 1
        while j >= 0 and key(a[j]) > item_key:
            a[j + 1] = a[j]  # Shift right; the hole moves left.
            j -= 1
        a[j + 1] = item
    return a

assert insertion_sort([4, 1, 3, 2]) == [1, 2, 3, 4]
```

$i$번째 반복이 시작될 때 $0$부터 $i-1$까지의 prefix는 정렬돼 있습니다. 따라서 새 record보다 큰 값들은 prefix의 오른쪽 끝에 모여 있습니다. 이 값들만 오른쪽으로 한 칸씩 밀고 빈자리에 새 record를 넣으면 길이가 $i+1$인 정렬된 prefix가 됩니다. 같은 key의 record는 밀지 않으므로 stability도 유지됩니다.

### 7.1 Inversion과 이동 횟수 <span class="sorting-section-anchor" id="71-중첩-반복문보다-inversion을-세면-더-잘-보인다"></span>

**Inversion**은 앞쪽 key가 뒤쪽 key보다 큰 index pair를 뜻합니다.

$$
\begin{gathered}
I(A)=\#\{(i,j):\\
i<j,\ k(A_i)>k(A_j)\}.
\end{gathered}
\tag{8}
$$

`[3, 1, 2]`에서는 `3`과 `1`, `3`과 `2`가 역순입니다. Index 대신 해당 값을 써서 표시하면 `(3,1)`, `(3,2)`이고, $I=2$입니다. 정렬된 배열은 $I=0$입니다. 서로 다른 key가 역순으로 놓이면 모든 pair가 inversion이므로,

$$
I_{\max}=\binom n2=\frac{n(n-1)}2.
\tag{9}
$$

순서가 뒤집힌 **이웃**을 swap하면 inversion이 정확히 하나 줄어듭니다. 두 record 사이에는 다른 record가 없으므로, 다른 record들과 이루는 inversion의 수는 달라지지 않습니다. 따라서 이웃한 값의 swap만으로 정렬하려면 최소 $I$번의 swap이 필요합니다. Bubble sort는 정확히 $I$번 swap하지만, swap할 곳을 찾느라 비교는 더 많이 할 수 있습니다.

앞의 공통 예제에는 `(4,1)`, `(4,3)`, `(4,2)`, `(3,2)`의 inversion 네 개가 있습니다. Insertion trace에서도 shift는 $1+1+2=4$번 일어납니다. 같은 입력에서 selection sort는 key를 여섯 번 비교합니다. Selection sort의 비교 횟수는 배열 길이에 따라 정해지지만, insertion sort의 shift 횟수는 입력의 inversion 수에 따라 달라집니다.

Insertion sort의 shift 횟수는 정확히 $I$입니다. 한 번 shift할 때마다 앞에 있던 큰 record 하나가 삽입할 record의 뒤로 옮겨지고, 두 record 사이의 inversion이 없어집니다. 여기에 반복문 제어와 각 record의 최종 삽입에 필요한 $O(n)$ 작업을 더하면 다음과 같습니다.

$$
T(A)=\Theta(n+I(A)).
\tag{10}
$$

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-02-inversions.svg" alt="순서가 뒤집힌 이웃을 한 번 swap할 때마다 inversion이 하나씩 줄어듭니다." width="1536" height="976"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-02-inversions-mobile.svg" alt="이웃한 값을 차례로 swap하면 inversion이 두 개에서 한 개, 다시 0개로 줄어듭니다." width="768" height="1256"></div>

*Figure 2. 순서가 뒤집힌 이웃을 swap하면 inversion이 정확히 하나 줄어듭니다. Insertion sort도 큰 record를 삽입할 record의 뒤로 shift할 때마다 inversion 하나를 없앱니다.*

서로 다른 key의 모든 permutation이 같은 확률로 들어온다면, 각 pair가 inversion일 확률은 $1/2$입니다. Linearity of expectation을 적용하면 다음과 같습니다.

$$
\mathbb E[I]
=\frac12\binom n2
=\frac{n(n-1)}4.
\tag{11}
$$

이 계산에는 서로 다른 pair 사이의 independence가 필요하지 않습니다. 따라서 average-case time은 quadratic하지만, $I=O(n)$인 입력은 linear time에 정렬할 수 있습니다. Insertion sort가 작은 배열이나 조금만 뒤섞인 구간을 처리할 때 유용한 이유입니다.

{% include interactive/article-lab.html id="sorting-inversions" %}

**중복 key 포함**을 고르고 `1 ↔ 2`를 누른 뒤 `0 ↔ 1`을 눌러 보세요. 두 번째에는 `2a`와 `2b`의 자리가 바뀌는데도 inversion 수가 그대로입니다. 왜 그럴까요? 왼쪽 key가 오른쪽 key보다 **클 때만** inversion으로 셉니다. 두 record를 구별하려고 붙인 글자는 비교하지 않습니다.

이제 이 배열로 insertion trace를 끝까지 실행해 보세요. 배열이 비어 있지 않고 길이가 $n$이면 총 $I+(n-1)$번 씁니다. 여기서 삽입할 때마다 따로 보관한 값을 빈칸에 쓰는 $n-1$번을 빼면 shift 횟수만 남습니다. 이 횟수가 실행 직전 배열의 inversion 수 $I$와 정확히 같습니다.

## 8. Binary insertion sort: 탐색 비용과 이동 비용 <span class="sorting-section-anchor" id="8-binary-insertion-자리는-빨리-찾아도-옮기는-일은-남는다"></span>

정렬된 prefix에서는 binary search로 삽입 위치를 찾을 수 있습니다. 비교할 때마다 후보 구간이 절반으로 줄어드므로, $i+1$개의 삽입 위치 중 하나를 찾는 데 $O(\log(i+1))$번 비교하면 됩니다.

Stability를 유지하려면 key가 같은 record들 **뒤**에 넣어야 합니다. 이를 위해 새 key보다 큰 record가 처음 나타나는 위치를 찾습니다. 그런 record가 없으면 prefix의 끝에 넣습니다. 이 위치를 찾는 것이 **upper bound** search입니다. 여기서 upper bound는 binary search의 삽입 위치를 뜻하며, Big O에서 쓰는 upper bound와는 다릅니다.

정렬된 prefix `[1, 2a, 2b, 4]`에 새 record `2c`를 넣는다고 합시다. `a`, `b`, `c`는 같은 key를 가진 record를 구별하는 표시입니다. 기존 순서를 지키려면 index `1`이나 `2`가 아니라 index `3`에 넣어야 합니다.

```text
lo hi mid test      update
 0  4   2 2b <= 2c  lo=3
 3  4   3 4 > 2c    hi=3
 3  3     stop: insert at 3
```

비교에는 숫자 key만 씁니다. 탐색 구간 `[lo, hi)`에 record index `hi`는 포함되지 않지만, 삽입 위치로는 `hi`도 가능합니다. `lo` 앞의 key들은 새 key 이하이고, `hi`부터 prefix 끝까지의 key들은 새 key보다 큽니다. `lo = mid + 1` 또는 `hi = mid`로 갱신하면 `mid`를 다시 확인할 필요가 없어집니다. 이렇게 확인할 record가 줄어들다가 결국 `lo == hi`가 됩니다. 그 위치가 삽입할 자리입니다. 이 예에서는 `4`만 한 칸 밀면 `[1, 2a, 2b, 2c, 4]`가 됩니다. Binary search로 위치를 찾더라도, 그 자리를 비우려면 별도의 shift가 필요합니다.

```python
def binary_insertion_sort(a, key=lambda x: x):
    """Stably sort a in place using upper-bound insertion positions."""
    for i in range(1, len(a)):
        item = a[i]
        item_key = key(item)
        lo, hi = 0, i  # Search the half-open prefix [0, i).
        while lo < hi:
            mid = (lo + hi) // 2
            if key(a[mid]) <= item_key:
                lo = mid + 1  # Equal records stay before the new record.
            else:
                hi = mid
        # Finding lo did not create an empty slot: records must move.
        for j in range(i, lo, -1):
            a[j] = a[j - 1]
        a[lo] = item
    return a

records = [(2, "a"), (1, "a"), (2, "b")]
assert binary_insertion_sort(records, key=lambda x: x[0]) == [
    (1, "a"), (2, "a"), (2, "b")
]
```

각 단계에서 binary search에 필요한 비교 횟수를 모두 더하면 $O(n\log n)$입니다. Record를 하나씩 확인하는 대신 비교할 때마다 남은 후보의 절반을 건너뛰니, 정렬 시간도 크게 줄어들 것 같습니다. 그런데 그렇게 찾은 자리가 맨 앞이라면 어떨까요? 위치를 찾을 때 건너뛴 record도 빈자리를 만들 때는 하나도 빠짐없이 뒤로 밀어야 합니다. 역순 입력에서 이렇게 옮기는 횟수는 다음과 같습니다.

$$
\begin{gathered}
1+2+\cdots+(n-1)\\
=\frac{n(n-1)}2\\
=\Theta(n^2).
\end{gathered}
\tag{12}
$$

위 코드의 time complexity는 $\Theta(n\log n+I)$입니다. 새로 읽은 값이 앞의 모든 값보다 커도 매번 binary search를 끝까지 합니다. 정렬된 구간의 마지막 값과 먼저 비교하도록 바꾸면 이미 정렬된 배열은 linear time에 처리할 수 있지만, 위 코드에는 그 검사가 없습니다.

**어느 쪽이 비교를 덜 할까요?** `[1, 2, 3, 4, 5, 6, 7]`에 `8`을 넣는다고 합시다. 일반 insertion sort는 오른쪽 끝부터 하나씩 비교하는 **linear search**를 씁니다. 이 예에서는 `7`과 한 번만 비교하면 끝납니다. **Binary search**는 `4`, `6`, `7`과 차례로 비교합니다. 두 방법 모두 앞의 숫자는 옮기지 않고, 따로 보관한 `8`만 원래 칸에 한 번 씁니다.

지금까지 센 것은 마지막 삽입 한 번에 필요한 작업입니다. 아래 표는 숫자 여덟 개를 정렬할 때 일곱 번의 삽입에 걸쳐 비교하고 쓴 횟수를 모두 더한 결과입니다. 큰 값을 한 칸씩 밀 때마다 한 번, 각 삽입을 마칠 때 따로 보관한 값을 빈칸에 넣으면서 한 번 씁니다.

| 입력 | 탐색 방법 | Key 비교 | Shift | 쓰기 |
| --- | --- | ---: | ---: | ---: |
| 1부터 8까지 | Linear | 7 | 0 | 7 |
| 1부터 8까지 | Binary | 13 | 0 | 7 |
| 8부터 1까지 | Linear | 28 | 28 | 35 |
| 8부터 1까지 | Binary | 17 | 28 | 35 |
{: .article-example-table }

역순 입력에서는 매번 새 값을 맨 앞에 넣어야 합니다. Binary search를 쓰면 비교 횟수는 11번 줄지만, **두 방법 모두 큰 값을 28번 밀고 따로 보관한 값을 맨 앞 칸에 7번 씁니다.** Key를 비교하는 비용이 크고 reference를 옮기는 비용이 작다면 binary search가 유리할 수 있습니다. 그래도 삽입할 위치를 찾는 방법만 바꿔서는 전체 정렬 시간을 $O(n\log n)$으로 보장할 수 없습니다.

<details markdown="1">
<summary>비교 횟수 13번과 17번은 어떻게 나왔을까?</summary>

정렬된 구간의 길이가 1에서 7까지 늘어날 때, 매번 가장 큰 값을 새로 넣으면 binary search의 비교 횟수는 차례로 `1, 1, 2, 2, 2, 2, 3`입니다. 매번 가장 작은 값을 넣으면 `1, 2, 2, 3, 3, 3, 3`입니다. 구간 길이가 짝수일 때는 가운데 두 원소 중 오른쪽을 `mid`로 고르기 때문에 왼쪽과 오른쪽을 탐색하는 횟수가 다를 수 있습니다.

길이가 8인 정렬된 prefix `[2, 4, 6, 8, 10, 12, 14, 16]`에 새 key를 하나 넣어 봅시다. `mid`가 가리키는 값과 오른쪽으로 한 칸씩 밀어야 하는 record 수를 따로 세면 다음과 같습니다.

| 새 key | 비교 순서 | Shift 횟수 |
|---:|---|---:|
| 1 | 10 → 6 → 4 → 2 | 8 |
| 9 | 10 → 6 → 8 | 4 |
| 17 | 10 → 14 → 16 | 0 |
{: .article-example-table }

9와 17을 넣을 때 비교 횟수는 같습니다. 그래도 9를 넣으려면 10부터 16까지 네 값을 한 칸씩 밀어야 합니다.

</details>

그렇다면 같은 값을 여러 번 밀지 않고 정렬할 수는 없을까요? 정렬된 배열에 숫자를 하나씩 끼워 넣는 대신, **정렬된 두 배열**에서 숫자를 꺼내 새 배열에 앞에서부터 채워 봅시다.

## 9. Merge sort: 분할과 stable merge <span class="sorting-section-anchor" id="9-merge-sort-한-level에서-n개-level은-log-n개"></span>

이미 정렬된 두 list는 앞에서부터 읽으며 합칠 수 있습니다. 각 list에서 아직 읽지 않은 값 중 최솟값은 맨 앞에 있습니다. 이 두 값만 비교해 작은 쪽을 output에 넣고, 그 값을 꺼낸 쪽에서만 다음 record를 읽으면 됩니다.

`[1, 4, 8]`과 `[2, 3, 9]`라면 차례로 `1, 2, 3, 4, 8`을 고른 뒤 남은 `9`를 붙입니다. 각 record는 output에 한 번씩 들어갑니다. 길이가 $p$, $q$인 비어 있지 않은 두 list를 합치는 데 key 비교는 최대 $p+q-1$번입니다.

왜 맨 앞의 두 값만 보면 될까요? 그 값들이 `4`와 `2`라고 합시다. 첫 list에 남은 값은 모두 `4` 이상이고, 둘째 list에 남은 값은 모두 `2` 이상입니다. 따라서 두 list에 남은 값 전체에서 최솟값은 `2`입니다. 뒤쪽을 더 찾아봐도 이보다 작은 값은 없습니다. 각 list가 이미 정렬돼 있으므로, 비교 한 번으로 output에 넣을 다음 record를 정할 수 있습니다.

1절 실습에서 **Merge 예시**를 누르면 `3, 4, 1, 2`를 정렬하는 과정의 **19/24** 단계로 바로 이동합니다. 정렬된 두 구간 `[3, 4]`와 `[1, 2]`를 임시 배열인 **buffer**에 복사한 뒤, 마지막으로 두 구간을 합치는 중입니다. `3`과 `1`을 비교해 더 작은 `1`을 첫 칸에 썼더니 원래 배열은 `[1, 4, 1, 2]`가 됐습니다. 첫 칸에 있던 `3`은 어디로 갔을까요?

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-03-merge-buffer.svg" alt="원래 배열의 앞 두 칸에 1과 2를 쓰고, buffer에 남은 3과 4를 뒤 두 칸에 복사합니다." width="1536" height="656"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-03-merge-buffer-mobile.svg" alt="먼저 1을 쓰고, buffer의 3과 2를 비교해 2를 쓴 뒤 남은 3과 4를 복사합니다." width="768" height="1392"></div>

*Figure 3a. 화살표는 buffer에서 값을 읽은 칸과 원래 배열에 값을 쓴 칸을 잇습니다. 점선으로 표시한 칸은 더 이상 읽지 않습니다. 첫 칸에 `1`을 쓴 뒤에도 buffer에는 `3`이 남아 있습니다. 다음에 비교할 값은 두 구간에서 아직 꺼내지 않은 첫 값인 `3`과 `2`입니다.*

**한 단계**를 누르면 둘째 칸에 `2`를 써서 배열이 `[1, 2, 1, 2]`가 됩니다. 이제 오른쪽 구간에서 꺼낼 값은 없습니다. 더 비교할 필요 없이 왼쪽에 남은 `3, 4`를 차례로 복사하면 됩니다. 아래 Python 코드는 원래 배열에 덮어쓰는 대신 두 list에서 값을 꺼내 새 list에 넣습니다. 어느 쪽이든 아직 읽지 않은 두 구간의 맨 앞을 비교하는 원리는 같습니다.

두 구간은 언제 정렬됐을까요? 배열을 반으로 나눈 다음 각 부분에 같은 정렬 함수를 다시 호출합니다. Record 네 개가 든 배열을 나누고 합치는 과정은 다음과 같습니다.

```text
split:  [7, 2a, 5, 2b]
        [7, 2a]       [5, 2b]
        [7] [2a]      [5] [2b]
merge:  [2a, 7]       [2b, 5]
        [2a, 2b, 5, 7]
```

여기서 `a`, `b`는 key가 `2`로 같은 record 둘을 구별하는 label이며, 비교에는 쓰지 않습니다. `len(a) <= 1`이 될 때까지 recursive call을 반복합니다. 그다음 각 호출이 정렬된 결과를 반환하면, 상위 호출이 두 결과를 merge합니다. 마지막 merge에서는 `left = [2a, 7]`, `right = [2b, 5]`입니다. `i = j = 0`에서 시작해 `2a`를 고르면 `i`가 하나 늘고, 다음에 `2b`와 `5`를 고를 때마다 `j`가 1씩 증가합니다. 이제 `right`를 모두 읽었으므로 `out.extend(left[i:])`로 남은 `7`을 붙입니다. 다른 `extend`에는 붙일 값이 없습니다. `i`, `j`는 각 list에서 다음에 읽을 위치입니다. 이미 읽은 record를 다시 확인할 필요가 없으므로 두 index는 앞으로만 이동합니다.

```python
def merge_sort(a, key=lambda x: x):
    """Return a stable sorted copy; leave a unchanged."""
    if len(a) <= 1:
        return list(a)
    mid = len(a) // 2
    left = merge_sort(a[:mid], key)
    right = merge_sort(a[mid:], key)
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            out.append(left[i])  # Left wins ties: preserve stability.
            i += 1
        else:
            out.append(right[j])
            j += 1
    # Only one tail can be nonempty; its records are already sorted.
    out.extend(left[i:])
    out.extend(right[j:])
    return out

records = [(7, "a"), (2, "a"), (5, "a"), (2, "b")]
ordered = merge_sort(records, key=lambda record: record[0])
assert ordered == [(2, "a"), (2, "b"), (5, "a"), (7, "a")]
assert records == [(7, "a"), (2, "a"), (5, "a"), (2, "b")]
assert ordered is not records  # A new list; the input is unchanged.
```

Merge가 진행되는 동안 `out`에는 두 list를 통틀어 가장 작은 record부터 차례로 쌓입니다. 이 invariant가 유지되는 이유는 각 list의 남은 부분에서 맨 앞의 record가 가장 작기 때문입니다. 두 곳의 맨 앞만 비교하면 다음에 꺼낼 record를 정할 수 있습니다. 한쪽이 비면 다른 쪽에 남은 record를 순서대로 붙이면 됩니다.

전체 알고리즘의 정확성은 입력 길이에 대한 induction으로 증명할 수 있습니다. 길이가 0이나 1이면 이미 정렬돼 있습니다. 더 짧은 두 입력을 올바르게 정렬했다고 가정하면, 이를 merge한 결과도 원래 record들을 빠짐없이 담은 정렬 결과입니다. Key가 같을 때 왼쪽을 먼저 고르면 원래 앞쪽 구간에 있던 record가 먼저 나옵니다. 각 구간 안에서도 recursive call이 같은 key의 순서를 유지하므로, 전체 결과도 stable합니다.

### 9.1 Recurrence와 n log n 분석 <span class="sorting-section-anchor" id="91-log-n은-어디서-나올까"></span>

$n=2^m$이면 절반으로 나누는 일을 $m=\log_2n$번 반복했을 때 record 하나씩 남습니다. 한 level에 여러 subproblem이 있지만, 그 길이를 모두 더하면 $n$입니다.

Record가 8개라면 처음에는 2개씩 네 번, 다음에는 4개씩 두 번, 마지막에는 8개를 한 번 합칩니다. 각 level에서 여덟 칸씩 채우므로 세 level에 걸쳐 정렬 결과를 총 24번 씁니다. 입력을 16개로 늘려도 level은 하나만 늘어납니다. 이렇게 입력 크기가 두 배가 될 때마다 level이 하나씩 늘어나기 때문에 logarithm이 나옵니다. 마지막으로 합치는 단계부터 두 개씩 짝짓는 단계까지 거꾸로 따라가면 각 level의 작업량은 다음과 같습니다.

$$
\begin{aligned}
1\times\Theta(n)&=\Theta(n),\\
2\times\Theta(n/2)&=\Theta(n),\\
4\times\Theta(n/4)&=\Theta(n).
\end{aligned}
\tag{13}
$$

각 줄의 작업량은 모두 $\Theta(n)$입니다. 이런 level이 $\log_2n$개 있으므로 전체는 $\Theta(n\log n)$입니다. 이를 recurrence로 쓰면,

$$
\begin{gathered}
T(n)=2T(n/2)+\Theta(n),\\
T(n)=\Theta(n\log n).
\end{gathered}
\tag{14}
$$

입니다. 길이가 2의 거듭제곱이 아니어도 반으로 나눈 두 부분의 길이는 최대 1 차이입니다. Recursion depth는 $\lceil\log_2n\rceil$ 이내이므로 같은 asymptotic bound가 성립합니다.

$T(n)$ 식처럼 한 호출의 비용을 더 작은 입력에 대한 호출 비용으로 나타낸 식이 **recurrence**입니다. 앞의 `2`는 recursive call이 두 번이라는 뜻이지, 원래 배열 전체를 두 번 정렬한다는 뜻이 아닙니다. 뒤에 더하는 linear term은 현재 호출에서 배열을 나누고 합치는 비용입니다. Recursion tree에서 level별 작업량을 더하면 이 recurrence의 전체 비용을 구할 수 있습니다.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-03-merge-levels.svg" alt="한 칸짜리 구간 여덟 개가 두 칸씩 네 구간, 네 칸씩 두 구간을 거쳐 여덟 칸짜리 한 구간으로 합쳐집니다." width="1536" height="992"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-03-merge-levels-mobile.svg" alt="한 단계마다 정렬된 구간 수는 절반이 되고 각 구간의 길이는 두 배가 됩니다." width="768" height="1184"></div>

*Figure 3b. 상자 하나가 정렬된 구간 하나입니다. 선으로 연결한 파란색과 주황색 구간을 합치면 다음 줄의 한 구간이 됩니다. Level 2에서 왼쪽 네 칸을 채우는 과정이 바로 Figure 3a입니다. 각 level에서 정렬 결과를 여덟 칸에 씁니다. 실습에서는 level마다 buffer에 복사하는 여덟 번도 포함하므로 전체 쓰기 횟수는 48번입니다.*

Python의 slice도 record reference를 복사하므로 비용이 듭니다. 다만 이 복사 비용 역시 level당 $\Theta(n)$이며, recurrence의 linear term에 이미 포함돼 있습니다. 별도의 logarithm을 더 곱할 필요는 없습니다. 이 구현은 입력이 이미 정렬돼 있어도 나누고 복사하고 합치는 과정을 생략하지 않으므로 $\Theta(n\log n)$이 걸립니다.

동시에 필요한 auxiliary storage는 최대 $\Theta(n)$이며, output list와 임시 slice가 여기에 포함됩니다. Recursion stack은 $O(\log n)$입니다. 실행하는 동안 **할당한 공간을 누적해서 더하면** $\Theta(n\log n)$이지만, 그 공간을 한꺼번에 쓰지는 않습니다. Peak memory와 cumulative allocation이 다른 이유입니다. Stable array merge의 time complexity와 space complexity는 [Princeton의 merge-sort reference](https://algs4.cs.princeton.edu/code/javadoc/edu/princeton/cs/algs4/Merge.html)에서도 확인할 수 있습니다.

이미 정렬된 연속 구간을 **run**이라고 부릅니다. 아래 예제에서는 두 run을 합치면서 output에 넣을 다음 record를 직접 고를 수 있습니다.

{% include interactive/article-lab.html id="sorting-merge" %}

오른쪽의 `2b`부터 골라 보세요. 그래도 오름차순으로 정렬할 수 있을까요? 다음에 `2a`를 넣으면 숫자 순서는 맞습니다. 그런데 이미 `2b`를 넣었으니, 이제 어떤 값을 골라도 `2a`를 그 앞에 넣을 수는 없습니다. 화면의 두 표시는 지금까지 고른 값을 그대로 둔 채 **오름차순으로 정렬할 수 있는지**, **같은 key끼리 원래 순서를 지킬 수 있는지**를 각각 알려 줍니다. **선택 되돌리기**로 처음 상태로 돌아가서 이번에는 `2a`부터 골라 보세요.

## 10. Quicksort: random pivot과 3-way partition <span class="sorting-section-anchor" id="10-quicksort-먼저-나누면-합칠-일이-줄어든다"></span>

Merge sort는 배열의 위치를 기준으로 나누고, 각 부분을 정렬한 뒤 합칩니다. Quicksort는 **key의 값**을 기준으로 나눕니다. Pivot을 하나 골라 그보다 key가 작은 record, 같은 record, 큰 record를 각각 모읍니다. Pivot과 key가 같은 구간은 더 정렬할 필요가 없습니다.

### 10.1 Partition invariant와 pointer 갱신 <span class="sorting-section-anchor" id="101-세-구간과-아직-확인하지-않은-구간"></span>

3-way partition에서는 pivot과 비교를 마친 record와 아직 확인하지 않은 record를 구간별로 나눠 관리합니다.

`[4, 2, 3, 1, 5, 3]`에서 pivot을 `3`으로 정해 보겠습니다. 이 예제에서는 pivot을 직접 지정했으므로, 아래 함수를 기본 random seed로 실행한 결과와는 다를 수 있습니다. 처음에는 `lt = i = 0`, `gt = 5`입니다. 각 행은 해당 동작을 **마친 뒤**의 상태입니다.

```text
test   array          lt i gt
start  [4,2,3,1,5,3]   0 0 5
4 > 3  [3,2,3,1,5,4]   0 0 4
3 = 3  [3,2,3,1,5,4]   0 1 4
2 < 3  [2,3,3,1,5,4]   1 2 4
3 = 3  [2,3,3,1,5,4]   1 3 4
1 < 3  [2,1,3,3,5,4]   2 4 4
5 > 3  [2,1,3,3,5,4]   2 4 3
```

첫 swap 뒤에는 index `0`에 새로운 값 `3`이 들어옵니다. `i = 0`을 유지해야 다음 반복에서 이 값을 확인할 수 있습니다. 바로 `i`를 늘리면 아직 확인하지 않은 record를 건너뛰게 됩니다. 반면 `1`을 `lt` 위치와 바꿀 때 그 자리에서 넘어오는 `3`은 equal 구간에 있던 값입니다. 이 값은 이미 확인했으므로 두 pointer를 함께 늘려도 됩니다. 마지막 swap은 같은 자리끼리 바꾸므로 배열은 그대로지만, 그 한 칸도 확인을 마쳤으므로 unknown 구간에서는 제외합니다.

Partition이 끝나면 `[2, 1]`은 pivot보다 작고, `[3, 3]`은 같고, `[5, 4]`는 큽니다. 양옆 구간 안에서는 **아직 정렬이 끝나지 않았습니다**. `sort(0, 1)`과 `sort(4, 5)`가 이 두 구간을 각각 정렬합니다. 각 구간에 속할 record는 이미 정해졌으므로, equal 구간을 넘어 다른 쪽으로 옮길 필요는 없습니다.

각 구간은 매 단계에서 다음 조건을 만족합니다. `[lo, lt)`처럼 쓰는 half-open interval은 `lo`를 포함하고 `lt`는 제외합니다. 두 끝점이 같으면 빈 구간입니다.

$$
\begin{array}{ccl}
[\mathrm{lo},\mathrm{lt})&:&k(x)<p,\\
[\mathrm{lt},i)&:&k(x)=p,\\
[i,\mathrm{gt}]&:&\text{unknown},\\
(\mathrm{gt},\mathrm{hi}]&:&k(x)>p.
\end{array}
\tag{15}
$$

현재 record의 key가 pivot보다 작으면 왼쪽 구간으로 swap하고 `lt`와 `i`를 함께 늘립니다. 같으면 `i`만 늘려 가운데 구간에 포함합니다. 크면 오른쪽 구간으로 swap하고 `gt`만 줄입니다. 마지막 경우에는 `i`를 옮기면 안 됩니다. 오른쪽에서 새로 가져온 record를 아직 확인하지 않았기 때문입니다.

```python
import random


def quick_sort_3way(a, key=lambda x: x, seed=0):
    """Sort a in place with random-pivot partitioning; return a."""
    rng = random.Random(seed)

    def sort(lo, hi):
        if lo >= hi:
            return
        # Choose a pivot from the inclusive interval [lo, hi].
        pivot = key(a[rng.randrange(lo, hi + 1)])
        lt, i, gt = lo, lo, hi
        while i <= gt:
            current = key(a[i])
            if current < pivot:
                a[lt], a[i] = a[i], a[lt]
                lt += 1
                i += 1
            elif current > pivot:
                a[i], a[gt] = a[gt], a[i]
                gt -= 1  # Recheck the incoming record at i.
            else:
                i += 1
        # The equal region is final. Only the two sides need sorting.
        sort(lo, lt - 1)
        sort(gt + 1, hi)

    sort(0, len(a) - 1)
    return a

assert quick_sort_3way([4, 2, 4, 1, 4, 3]) == [1, 2, 3, 4, 4, 4]
```

반복할 때마다 아직 확인하지 않은 구간이 한 칸씩 줄어듭니다. 따라서 record $m$개의 partition에는 $\Theta(m)$이 걸립니다. 이후 pivot보다 key가 작은 구간과 큰 구간에만 recursive call을 적용합니다. 이 두 구간의 내부 정렬이 끝나면 전체도 작은 값, 같은 값, 큰 값 순서가 됩니다. 별도의 merge는 필요 없습니다. [Princeton의 quicksort 설명](https://algs4.cs.princeton.edu/23quicksort/index.php)도 이 3-way invariant를 사용합니다.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-04-partition.svg" alt="Pivot보다 작은 값, 같은 값, 아직 확인하지 않은 값, 큰 값을 담는 네 구간의 경계입니다." width="1536" height="1296"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-04-partition-mobile.svg" alt="3-way partition의 invariant에 따라 pivot보다 작은 값, 같은 값, 아직 확인하지 않은 값, 큰 값의 구간 경계를 표시했습니다." width="768" height="1648"></div>

*Figure 4. (a) 앞의 예와 달리 pivot은 4입니다. 왼쪽 구간 `[2, 1, 3]`은 아직 정렬되지 않았고, 오른쪽 구간에는 `5` 하나만 있습니다. (b) Key가 0/1/2이고 pivot이 1인 Dutch flag의 구간별 조건. 아직 확인하지 않은 구간은 `mid`부터 `high`까지이며 양 끝을 포함합니다. `high+1`부터는 값이 2인 record만 있습니다. 여기서 `low`, `mid`, `high`는 식 (15)의 `lt`, `i`, `gt`에 각각 해당합니다.*

### 10.2 분할의 균형과 expected time <span class="sorting-section-anchor" id="102-균형-잡힌-partition과-random-pivot"></span>

Key가 모두 다르고 pivot이 매번 구간을 거의 반으로 나눈다고 합시다. 첫 partition에서 다루는 record는 $n$개입니다. Pivot 하나가 제자리를 찾았으니 그다음 두 구간에 남은 record는 합쳐서 $n-1$개입니다. 같은 깊이에 있는 구간끼리는 겹치지 않으므로 한 level에서 하는 일은 많아야 $O(n)$입니다. 한쪽 구간을 따라가 보면 $\Theta(\log n)$번 만에 남은 record가 하나 이하가 됩니다. 따라서 전체 시간은 $O(n\log n)$입니다.

실제로 그만큼의 시간이 필요할까요? 구간이 충분히 클 때마다 양쪽에 각각 일정 비율 이상 남는다면, 가장 짧은 경로도 끝까지 가려면 $\Theta(\log n)$번 나눠야 합니다. 그 절반쯤까지는 제자리를 찾은 pivot이 얼마 안 돼서 거의 모든 record가 여전히 partition 대상입니다. 이때는 한 level에 $\Theta(n)$씩, $\Theta(\log n)$개 level에서 작업하므로 전체 시간은 $\Theta(n\log n)$입니다.

반대로 pivot이 계속 남은 값의 최솟값이면 한쪽은 비고 다른 쪽의 길이는 $n-1$입니다.

$$
\begin{aligned}
T(n)&=T(n-1)+\Theta(n),\\
T(n)&=\Theta\left(\sum_{m=1}^n m\right)\\
&=\Theta(n^2).
\end{aligned}
\tag{16}
$$

각 record를 같은 확률로 pivot으로 고르면 입력 순서가 나쁘다는 이유만으로 매번 이런 partition이 생기지는 않습니다. 물론 우연히 나쁜 pivot만 연달아 고를 가능성은 남습니다. **Key가 모두 다른 입력 하나를 고정해 두어도**, 각 호출의 pivot을 uniform distribution에 따라 서로 독립적으로 선택할 때의 expected time은 $\Theta(n\log n)$입니다. 하지만 가장 나쁜 pivot sequence에서는 여전히 $\Theta(n^2)$입니다.

서로 다른 record 8개에서 pivot을 계속 최솟값이나 최댓값으로 고르면 처리할 구간의 길이가 `8, 7, 6, ...`으로 줄어듭니다. 아직 정렬되지 않은 같은 record들을 거듭 읽어야 합니다. 반대로 중간에 가까운 pivot을 고르면 양쪽 구간이 대략 절반 크기로 줄고, 다음 level에서 각각 다시 작아집니다. Random selection이 매번 중간값을 보장하지는 않습니다. 다만 특정 입력 순서 때문에 극단적인 pivot이 반복해서 선택되는 문제를 피할 수 있습니다.

Key가 모두 다르고, 각 구간에서 pivot을 나머지 key와 한 번씩 비교한다고 합시다. Pivot으로 뽑힌 key는 다음 구간에 들어가지 않습니다. 그러니 두 key를 직접 비교하는 일은 많아야 한 번입니다. 각 쌍이 직접 비교될 확률을 모두 더하면 전체 비교 횟수의 기댓값을 구할 수 있습니다. 정렬했을 때의 순위가 $i<j$인 두 key를 생각해 보겠습니다. 표준 randomized quicksort에서 두 key를 비교하는 것은 순위 $i,\ldots,j$ 중 가장 먼저 pivot으로 뽑힌 key가 양 끝 중 하나일 때뿐입니다.

Pivot이 두 key보다 모두 작거나 모두 크면, 두 key는 같은 쪽에 남습니다. 반대로 두 key 사이에서 pivot을 고르면 둘은 서로 다른 구간으로 갈라져 다시는 만날 일이 없습니다. 범위 안에서 맨 먼저 뽑힌 pivot이 양 끝 중 하나라면 그때 다른 끝의 key와 직접 비교합니다. 이 범위 안에서는 어느 순위든 가장 먼저 뽑힐 확률이 같으므로, 양 끝 중 하나가 먼저 뽑힐 확률은 $2/(j-i+1)$입니다. 모든 쌍에 대해 이 확률을 더하면 다음과 같습니다.

$$
\begin{aligned}
\mathbb E[C_n]
&=\sum_{1\le i<j\le n}\frac{2}{j-i+1}\\
&=2(n+1)H_n-4n\\
&=\Theta(n\log n),
\end{aligned}
\tag{17}
$$

여기서 $H_n=\sum_{j=1}^n1/j=\Theta(\log n)$입니다. 위 3-way Python 코드는 pivot으로 고른 record도 검사하고, record 하나를 분류할 때 두 번 비교하기도 합니다. 그래서 상수 계수는 다르지만 비교 횟수의 기댓값이 증가하는 비율은 같습니다.

예를 들어 정렬 순위가 `2`와 `5`인 두 record를 보겠습니다. 양 끝을 포함해 `2, 3, 4, 5` 중 어느 순위가 먼저 pivot이 되는지 살펴봅시다. 이 중 `3`이나 `4`가 먼저 pivot이 되면 두 record는 서로 다른 recursive call로 넘어가므로 이후에 직접 비교될 일이 없습니다. `2`나 `5`가 먼저 pivot이 되면 다른 끝점과 비교합니다. 네 순위가 먼저 pivot으로 뽑힐 확률은 같으므로, 이 두 record를 비교할 확률은 $2/4$입니다. 위 식은 이 확률을 모든 pair에 대해 더한 것입니다. 덕분에 가능한 recursion tree를 하나씩 나열하지 않고도 expected comparison count를 구할 수 있습니다.

미적분을 쓰지 않고도 $H_n$이 왜 $\log n$에 비례해 커지는지 알 수 있습니다. 분모가 2-3, 4-7, 8-15인 항끼리 묶어 보세요. 분모가 4부터 7까지인 네 항은 각각 $1/8$ 이상이고 $1/4$ 이하이므로 네 항의 합은 $1/2$과 $1$ 사이입니다. 분모가 $m$부터 $2m-1$까지인 묶음도 마찬가지입니다. $1/(2m)$ 이상이고 $1/m$ 이하인 항이 $m$개 있으니까요. $n$이 두 배가 될 때마다 이런 묶음이 하나씩 늘어납니다. 묶음은 모두 $\Theta(\log n)$개이고, 마지막에 남은 항의 합도 1을 넘지 않습니다.

모든 key가 같으면 3-way partition 한 번으로 처리가 끝나고, 양쪽 recursive call에 남는 record가 없습니다. 따라서 중복을 허용한 입력 전체에서 best case는 $\Theta(n)$입니다. Key가 모두 다른 입력만 고려할 때의 best case인 $\Theta(n\log n)$과는 구분해야 합니다.

이 코드는 입력 배열 안에서 정렬하지만 recursion stack은 필요합니다. Key가 모두 다를 때 expected recursion depth는 $O(\log n)$이고 worst case는 $O(n)$입니다. 큰 입력에서 partition이 계속 한쪽으로 치우치면 정렬을 마치기 전에 Python recursion limit에 걸릴 수도 있습니다. 작은 쪽에만 recursive call을 적용하고 큰 쪽은 반복문으로 처리하면 stack depth를 제한할 수 있습니다. 또 멀리 떨어진 record끼리 swap하므로 이 구현은 stable하지 않습니다.

Dutch national flag 문제에서는 pivot을 `1`로 고정하고 `0`, `1`, `2`를 같은 방식으로 분류합니다. `2`를 오른쪽으로 보낸 직후, 그 자리에 어떤 값이 들어오는지 확인해 보세요. 그 값이 어느 구간에 속하는지 이미 알고 있나요? 20절의 코딩 문제에서도 같은 invariant를 사용합니다.

{% include interactive/article-lab.html id="sorting-partition" %}

첫 playground에서는 **첫 record를 pivot으로 고정**합니다. 입력 순서를 바꿔 보면 partition이 얼마나 한쪽으로 치우칠 수 있는지 드러납니다. 위 Python 함수는 매번 pivot을 뽑지만, 예제를 재현할 수 있도록 기본값을 `seed=0`으로 정했습니다. 같은 입력에서 같은 난수열을 쓰므로 이 설정에서는 실행 과정이 매번 같습니다. 난수열을 미리 알고 매번 가장 작은 key가 pivot으로 뽑히도록 입력을 구성하면 $\Theta(n^2)$이 걸립니다. 앞에서 구한 기댓값은 입력을 고정하고 각 구간의 pivot을 균등하게 무작위로 뽑는다고 가정한 값입니다. 호출할 때마다 입력과 무관하게 새 seed를 얻으려면 `seed=None`을 넘기세요. Playground에서 중복이 많은 입력을 고르면 equal 구간을 따로 처리하는 효과도 볼 수 있습니다.

## 11. Heapsort: heap 구성과 최댓값 추출 <span class="sorting-section-anchor" id="11-heapsort-다음-최댓값을-빨리-꺼낼-수-있을-만큼만-정리하기"></span>

Selection sort에서는 남은 record를 전부 훑어 최솟값을 맨 앞에 놓고, 다음 차례가 오면 그다음 자리부터 끝까지 다시 훑었습니다. 반대로 최댓값을 골라 맨 뒤에 놓아도 정렬이 됩니다. 이때 앞서 비교한 두 값 중 어느 쪽이 컸는지 기억해 둔다면 다음 최댓값을 찾을 때도 전부 다시 비교해야 할까요?

**Max-heap**에서는 모든 parent의 key가 각 child의 key 이상이어야 합니다. 이 조건만으로 root가 최댓값임을 알 수 있습니다. 나머지 record 사이의 대소관계까지 모두 정해지지는 않습니다.

배열의 첫 index가 0이면 index $i$에 있는 node의 child는 $2i+1$, $2i+2$에 있습니다. 두 index 중 heap 범위를 벗어나는 쪽에는 child가 없습니다. Heap의 모양은 complete binary tree입니다. 마지막 level을 제외한 모든 level이 가득 차 있고, 마지막 level도 왼쪽부터 빈틈없이 채웁니다. 높이는 $\Theta(\log n)$입니다.

`[3, 1, 6, 5, 2, 4, 7]`에서는 index `0`의 값 `3`이 root입니다. 그 child는 index `1, 2`에 있는 값 `1, 6`입니다. Index `1`의 child는 index `3, 4`의 값 `5, 2`이고, index `2`의 child는 index `5, 6`의 값 `4, 7`입니다. 별도의 node object나 link 없이 배열의 index만으로 tree 구조를 표현할 수 있습니다.

Index `3`부터 `6`까지는 child가 없는 leaf이므로 이미 heap 조건을 만족합니다. Bottom-up repair는 `n // 2 - 1 = 2`에서 시작합니다.

```text
start:  [3,1,6,5,2,4,7]
root 2: [3,1,7,5,2,4,6]
root 1: [3,5,7,1,2,4,6]
root 0: [7,5,6,1,2,4,3]
```

마지막 repair에서는 `3`을 더 큰 child인 `7`과 바꾸고, 아래로 내려간 `3`을 다시 `6`과 바꿉니다. 반드시 **더 큰 child**를 골라야 합니다. 처음에 `5`와 바꾸면 새 parent `5`보다 다른 child `7`이 더 크므로 heap 조건을 만족하지 못합니다. 두 child는 각각 자기 subtree의 최댓값입니다. 따라서 둘 중 큰 값을 parent 자리로 올리면 적어도 그 자리에서는 heap 조건이 맞습니다.

최댓값을 꺼낼 때는 root `7`과 현재 heap의 마지막 값을 바꿉니다. 그러면 `[3, 5, 6, 1, 2, 4 | 7]`이 됩니다. 세로선 왼쪽은 정렬할 값이 남아 있는 heap 구간이고, 오른쪽은 정렬이 끝난 suffix입니다. Heap 조건을 복구하려면 `3`을 `6`과 바꾸고, 다시 `4`와 바꿔 아래의 첫 상태를 만듭니다. 최댓값을 꺼내고 heap을 복구하는 과정을 반복하면 전체가 정렬됩니다.

```text
[6, 5, 4, 1, 2, 3 | 7]
[5, 3, 4, 1, 2 | 6, 7]
[4, 3, 2, 1 | 5, 6, 7]
[3, 1, 2 | 4, 5, 6, 7]
[2, 1 | 3, 4, 5, 6, 7]
[1 | 2, 3, 4, 5, 6, 7]
```

`sift_down(root, end)`에서 `end`는 heap 구간에 포함되지 않습니다. 정렬을 마친 suffix는 더 이상 바꾸면 안 되기 때문입니다. Heap 조건만 유지하면 남은 구간 전체를 정렬하지 않고도 다음 최댓값을 알 수 있습니다. 예를 들어 `5`와 `4`가 서로 다른 branch에 있다면, root를 복구하는 데 둘의 대소관계가 필요해질 때만 직접 비교하면 됩니다.

```python
def heap_sort(a, key=lambda x: x):
    """Sort a in place using a max-heap and return a; not stable."""
    def sift_down(root, end):
        # [0, end) is the active heap. Children are already heaps.
        while 2 * root + 1 < end:
            child = 2 * root + 1
            if child + 1 < end and key(a[child]) < key(a[child + 1]):
                child += 1
            if key(a[root]) >= key(a[child]):
                break
            a[root], a[child] = a[child], a[root]
            root = child

    n = len(a)
    # Leaves need no repair. Build valid subheaps from bottom to top.
    for root in range(n // 2 - 1, -1, -1):
        sift_down(root, n)
    for end in range(n - 1, 0, -1):
        # Put the maximum into its final slot, outside the smaller heap.
        a[0], a[end] = a[end], a[0]
        sift_down(0, end)
    return a

assert heap_sort([3, 1, 6, 5, 2, 4, 7]) == [1, 2, 3, 4, 5, 6, 7]
```

Sift를 시작할 때 root는 heap 조건을 어길 수 있지만, 두 child subtree는 이미 heap입니다. 더 큰 child와 바꾸면 parent 자리에서는 조건을 만족하고, 아래로 내려간 record의 새 자리만 다시 확인하면 됩니다. 이 과정을 반복하면 subtree 전체가 heap 조건을 만족합니다. Bottom-up build는 아래쪽 subtree부터 heap으로 만든 뒤, 이를 이용해 위쪽 parent를 차례로 처리합니다.

### 11.1 Bottom-up heap 구성: 왜 linear time인가 <span class="sorting-section-anchor" id="111-heap을-만드는-비용은-왜-linear일까"></span>

“Node가 $n$개이고 높이가 $\log n$이니 $n\log n$”이라는 계산도 upper bound로는 맞습니다. 하지만 모든 node가 root만큼 내려갈 수 있다고 세기 때문에 실제 비용보다 크게 잡습니다. 대략 절반은 leaf라서 이동할 필요가 없고, 4분의 1은 높이 1, 8분의 1은 높이 2입니다. 높이가 $h$인 node 수는 최대 $n/2^{h+1}+1$개입니다. 각 node가 내려갈 수 있는 횟수를 높이별로 더하면,

$$
\begin{gathered}
T_{\mathrm{build}}(n)\\
=O\left(n\sum_{h\ge0}\frac{h+1}{2^{h+1}}\right)\\
=O(n).
\end{gathered}
\tag{18}
$$

입니다. Node 수를 정수로 세면서 생기는 추가 항을 모두 더해도 $O(\log^2n)$이고, 이 역시 $O(n)$에 포함됩니다. Build loop 자체도 $\Theta(n)$번 반복하므로 build time은 $\Theta(n)$입니다. 빈 heap에 record를 하나씩 삽입하는 방식과는 다릅니다. 하나씩 삽입해서 구성할 때의 worst-case time은 $O(n\log n)$입니다.

Heap을 만든 뒤에는 root를 $n-1$번 꺼냅니다. Heap 조건을 한 번 복구하는 데 최대 $O(\log n)$이 걸리므로 heapsort의 worst-case time은 $O(n\log n)$입니다. 이 bound는 tight합니다. Auxiliary record storage는 $O(1)$이며 recursion은 쓰지 않습니다.

위의 sift는 heap 조건을 만족하면 즉시 멈춥니다. 따라서 모든 key가 같으면 전체 정렬이 linear time에 끝납니다. Key가 모두 다른 입력만 고려하면 표준 binary heapsort의 best case와 worst case는 모두 $\Theta(n\log n)$입니다. Bottom-up build의 비용과 중복 key에 따른 차이는 [Princeton의 heap reference](https://algs4.cs.princeton.edu/24pq/)에도 설명돼 있습니다. Root와 마지막 record를 swap하므로 stability는 유지되지 않습니다.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-07-heap-network.svg" alt="Array와 binary heap의 대응 관계를 표시하고, 고정된 comparison network를 따로 그렸습니다." width="1536" height="2000"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-07-heap-network-mobile.svg" alt="Max-heap을 위에서부터 한 층씩 읽은 배열과 세 stage로 구성된 bitonic network입니다." width="768" height="1936"></div>

*Figure 5. (a) 이번 예는 root가 9인 max-heap입니다. 위에서부터 한 층씩 왼쪽에서 오른쪽으로 읽으면 아래 배열과 같은 순서가 됩니다. Parent의 key는 각 child의 key 이상입니다. (b) Comparator 여섯 개를 세 stage에 배치한 4-wire bitonic network. 화살표는 작은 값이 나오는 쪽을 가리키며, 같은 stage의 comparator들은 wire를 공유하지 않습니다.*

## 12. Comparison sort의 lower bound <span class="sorting-section-anchor" id="12-비교만으로는-왜-항상-n-log-n보다-빠를-수-없을까"></span>

Merge sort와 heapsort는 정렬하는 방식이 전혀 다른데도 worst case에서 필요한 비교 횟수는 둘 다 $n\log n$에 비례합니다. 비교할 대상을 더 잘 고르면 이보다 적은 횟수로도 정렬할 수 있을까요?

카드 `a`, `b`, `c`의 뒷면에 **서로 다른 숫자**가 하나씩 쓰여 있습니다. 카드를 뒤집어 숫자를 볼 수는 없지만, 두 장을 골라 어느 쪽 숫자가 더 작은지는 물어볼 수 있습니다. 작은 순서대로 나열한 답은 `abc`, `acb`, `bac`, `bca`, `cab`, `cba` 중 하나입니다. 예를 들어 `acb`는 `a < c < b`라는 뜻입니다.

우선 `a < b`인지 물어보세요. 맞다면 `b`가 `a`보다 앞에 오는 순서는 모두 지울 수 있습니다. 남은 세 가지 중에서 `a < c`인지 물어보면 몇 가지를 더 지울 수 있을까요? 두 번째 질문을 `b < c`로 바꾸면 어떨까요? **한 단계 취소**를 누르면 카드 순서는 그대로 두고 두 번째 질문만 바꿀 수 있습니다.

{% include interactive/article-lab.html id="sorting-decisions" %}

**두 번만 물어봐도 답이 나올 때가 있습니다.** `a < b`이고 `b < c`라면 `a < c`는 굳이 물어볼 필요가 없습니다. 반면 `a < b`이고 `a < c`라는 사실만 알면 `abc`와 `acb`가 모두 가능합니다. 가장 작은 값이 `a`라는 건 알아냈지만 `b`와 `c` 중 어느 쪽이 더 작은지는 아직 모릅니다.

질문마다 ‘예’와 ‘아니요’ 두 갈래로 나눠 그리면 **binary decision tree**가 됩니다. 한 번의 실행 결과만이 아니라, 어떤 답이 나오면 다음에 무엇을 물을지까지 한눈에 볼 수 있습니다. 더는 질문하지 않는 지점인 **leaf**에서는 순서를 확정해야 합니다. 처음부터 leaf까지 가장 많이 비교한 횟수가 이 tree의 높이입니다.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-05-lower-bound.svg" alt="Comparison decision tree에서 서로 다른 key 세 개로 만들 수 있는 여섯 가지 순서를 구별합니다." width="1536" height="1280"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-05-lower-bound-mobile.svg" alt="Key 세 개를 나열하는 여섯 가지 순서가 decision tree에서 서로 다른 leaf에 대응합니다." width="768" height="1824"></div>

*Figure 6. `a = 9`, `b = 2`, `c = 5`라면 no, no, yes 순서로 따라가 보세요. `b < c < a`, 즉 `[2, 5, 9]`가 나옵니다. 그림에서 짧은 두 경로는 두 번만 비교하고 끝납니다.*

**두 번의 비교만으로 여섯 가지 순서를 모두 구별할 수는 없습니다.** 첫 번째 답에 따라 두 번째 질문을 바꿔도 답의 조합은 예/예, 예/아니요, 아니요/예, 아니요/아니요로 최대 네 가지입니다. 여섯 가지 순서를 구별하려면 leaf도 여섯 개가 필요하므로 적어도 한 경로에서는 세 번째 질문을 해야 합니다.

서로 다른 key가 $n$개라면 필요한 leaf는 $n!$개입니다. 서로 다른 두 순서가 같은 leaf에 도달하면 두 입력을 똑같은 방식으로 재배열하므로, 적어도 하나는 틀릴 수밖에 없습니다. 질문을 한 번 더 할 때마다 leaf의 수는 많아야 두 배로 늘어납니다. 따라서 tree의 높이 $h$는 다음 조건을 만족합니다.

$$
\begin{gathered}
2^h\ge n!,\\
h\ge\lceil\log_2(n!)\rceil.
\end{gathered}
\tag{19}
$$

이 값이 얼마나 빠르게 증가하는지는 Stirling formula 없이도 구할 수 있습니다. 곱하는 각 수가 모두 $n$ 이하이므로,

$$
\log_2(n!)\le n\log_2n.
\tag{20}
$$

한편 $n$이 짝수이면 곱의 뒤쪽 $n/2$개 수는 각각 $n/2$ 이상입니다.

$$
\begin{aligned}
n!&\ge(n/2)^{n/2},\\
\log_2(n!)&\ge\frac n2\log_2\frac n2.
\end{aligned}
\tag{21}
$$

홀수일 때도 정수로 맞추는 부분만 달라질 뿐 결과는 같습니다. 두 bound를 합하면 $\log_2(n!)=\Theta(n\log n)$입니다. 따라서 **worst-case comparison lower bound**는 $\Omega(n\log n)$입니다. Merge sort와 heapsort가 이 증가율로 정렬하므로 bound는 tight합니다. [MIT의 정렬 강의](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/resources/lecture-7-counting-sort-radix-sort-lower-bounds-for-sorting/)도 이 comparison model과 적용 범위를 다룹니다.

이 하한은 가장 긴 경로의 비교 횟수에 적용됩니다. 모든 경로에서 그만큼 비교해야 한다는 뜻은 아닙니다. 이미 정렬된 입력이라면 linear time에 순서를 확인할 수도 있습니다. 그렇다면 pivot을 무작위로 고르면 이 한계를 피할 수 있을까요?

<details markdown="1">
<summary>무작위로 비교 대상을 고르더라도 모든 입력에서 더 빨라질 수 없는 이유</summary>

항상 올바른 답을 내는 정렬 알고리즘에서 무작위로 결정하는 부분을 전부 미리 정해 놓으면 하나의 decision tree가 남습니다. $k=\lfloor\log_2(n!)\rfloor-1$이라고 합시다. 깊이가 $k$ 이하인 leaf는 최대 $2^k$개입니다. 더 짧은 경로까지 깊이 $k$가 될 때까지 두 갈래로 계속 나눠도 이 수를 넘지 않습니다. 따라서 $n!$가지 순서 중 적어도 절반은 $k$번보다 많이 비교해야 합니다. 모든 순서가 같은 확률로 주어진다면 평균 비교 횟수도 $\Omega(n\log n)$입니다.

무작위로 결정할 값을 어떻게 정해도 이 결론은 같습니다. 그러니 무작위 선택까지 포함해서 평균을 내도 이보다 작아질 수는 없습니다. 적어도 한 입력에서는 비교 횟수의 기댓값이 이만큼 크다는 뜻입니다.

</details>

이번에는 **카드를 뒤집어 숫자를 볼 수 있다면** 어떨까요? 숫자가 0, 1, 2 중 하나라면 다른 카드와 비교할 필요 없이 같은 숫자끼리 세 곳에 나눠 놓으면 됩니다. 이제는 비교를 통해서만 정보를 얻는다는 가정이 성립하지 않습니다.

## 13. Counting sort: histogram과 prefix sum <span class="sorting-section-anchor" id="13-counting-sort-key의-범위를-알면-비교를-건너뛸-수-있다"></span>

Key가 $\lbrace 0,\ldots,K-1\rbrace$ 범위의 정수라면 길이가 $K$인 배열을 만들고 key를 그대로 index로 쓸 수 있습니다. Record를 하나씩 읽으면서 해당 칸의 값을 1씩 늘리면 각 key의 개수를 나타내는 **histogram**이 됩니다.

예를 들어 `[2, 1, 2, 0, 1]`의 개수를 세면 `[1, 2, 2]`입니다. 0은 하나뿐이므로 정렬하면 첫 칸인 index 0에 들어갑니다. 1 두 개는 index 1과 2, 나머지 2 두 개는 index 3과 4에 들어갑니다. 따라서 각 key가 처음 나오는 위치는 `[0, 1, 3]`입니다.

Count는 각 key가 **몇 개 있는지**, offset은 그 key를 넣을 구간이 **어디서 시작하는지**를 나타냅니다. Key `2`의 첫 위치를 구하려면 `0`과 `1`의 개수를 더하면 됩니다. 이 record들이 모두 `2`보다 앞에 와야 하기 때문입니다. 여기에 `2`의 개수까지 더하면 시작 위치가 아니라 해당 구간 바로 다음의 index가 나옵니다.

Figure 7처럼 label을 붙이면 각 record가 어디로 이동하는지 확인할 수 있습니다. `2a`는 key가 `2`이고 identity가 `a`인 record입니다. Identity는 record와 함께 옮기지만 비교에는 쓰지 않습니다.

```text
input: [2a,1a,2b,0a,1b]
count: [1,2,2]
start: [0,1,3]

2a -> 3: [ ·, ·, ·,2a, ·]
1a -> 1: [ ·,1a, ·,2a, ·]
2b -> 4: [ ·,1a, ·,2a,2b]
0a -> 0: [0a,1a, ·,2a,2b]
1b -> 2: [0a,1a,1b,2a,2b]
```

Record 하나를 배치하면 그 key의 cursor만 다음 빈자리로 옮깁니다. `2a`를 넣으면 key `2`의 cursor는 `3`에서 `4`로 바뀌고, 나중에 읽은 `2b`는 바로 그 자리에 들어갑니다. 아래 코드의 `next_slot`은 처음에는 시작 offset을 담습니다. 이후에는 key별로 다음에 쓸 output 위치를 가리키므로, 실행이 끝났을 때의 값은 원래 시작 위치와 다릅니다.

```python
def counting_sort(a, K, key=lambda x: x):
    """Return a stable sorted copy for integer keys in [0, K)."""
    if K < 0:
        raise ValueError("K must be nonnegative")
    count = [0] * K
    for item in a:
        value = key(item)
        if not isinstance(value, int) or not 0 <= value < K:
            raise ValueError("keys must be integers in [0, K)")
        count[value] += 1

    # Exclusive prefix sums: each key begins after all smaller keys.
    next_slot = [0] * K
    for value in range(1, K):
        next_slot[value] = next_slot[value - 1] + count[value - 1]
    out = [None] * len(a)
    for item in a:
        value = key(item)
        out[next_slot[value]] = item
        next_slot[value] += 1  # Advance this key's next free slot.
    return out

records = [(2, "a"), (1, "a"), (2, "b"), (0, "a"), (1, "b")]
assert counting_sort(records, 3, key=lambda record: record[0]) == [
    (0, "a"), (1, "a"), (1, "b"), (2, "a"), (2, "b")
]
```

Key $v$의 첫 위치는 다음과 같습니다.

$$
s_v=\sum_{u=0}^{v-1}\operatorname{count}[u].
\tag{22}
$$

Key가 $v$보다 작은 record가 정확히 $s_v$개이므로, key가 $v$인 record들은 그 위치부터 넣어야 합니다. 입력을 왼쪽부터 읽으며 해당 구간을 앞에서부터 채우면 같은 key의 record가 원래 순서대로 들어갑니다. 모든 record가 key에 맞는 자리에 한 번씩 들어가고, 같은 key의 순서도 유지되므로 sortedness, permutation condition, stability를 모두 만족합니다.

현재 key의 개수는 합계에서 제외하므로 **exclusive prefix sum**이라고 합니다. 위 예제의 시작 위치는 `[0, 1, 3]`입니다. 반면 현재 key의 개수까지 포함한 inclusive cumulative count는 `[1, 3, 5]`입니다. 어느 쪽도 counting sort에 쓸 수 있지만, record를 배치하는 규칙이 그에 맞아야 합니다. 흔히 쓰는 다른 구현은 inclusive count를 해당 구간 바로 다음의 index로 씁니다. 그리고 입력을 오른쪽부터 읽으면서 해당 count를 하나 줄인 뒤 그 자리에 record를 넣습니다. 이 끝 위치를 시작 offset으로 쓰고 cursor를 늘리면 가장 큰 key를 처음 만났을 때 배열 범위를 벗어난 `out[n]`에 쓰려고 합니다. 끝 위치를 먼저 하나씩 줄여도 입력을 왼쪽부터 읽으면 또 다른 문제가 생깁니다. Key는 정렬되지만 같은 key를 가진 record의 순서가 뒤집혀 stability를 잃습니다.

입력 $n$개를 두 번 읽고, 길이 $K$인 array를 초기화하고 prefix sum을 계산합니다.

$$
\begin{gathered}
T(n,K)=\Theta(n+K),\\
S(n,K)=\Theta(n+K).
\end{gathered}
\tag{23}
$$

Counting sort가 입력 크기 $n$에 대해 linear time에 끝나려면 key 범위 $K$가 $K=O(n)$을 만족해야 합니다. ID가 다섯 개뿐이어도 값이 0부터 백만까지 흩어져 있으면 위 구현에는 histogram slot이 1,000,001개나 필요합니다. Key가 넓은 범위에 드문드문 있으면 대부분의 공간이 비게 되지요.

음수가 있어도 최솟값 $m$을 알고 있으면 모든 key에서 이 값을 빼면 됩니다. `key(item) - m`을 index로 쓰고, 범위는 $K=\max k-\min k+1$로 잡습니다. Array index만 바뀔 뿐 key 사이의 대소관계는 유지됩니다. 숫자만 정렬한다면 histogram의 count만큼 각 숫자를 output에 써도 됩니다. 하지만 record 전체와 stability를 유지하려면 위처럼 각 record를 제자리에 넣는 scatter가 필요합니다. Prefix count와 scatter는 [Princeton의 key-indexed counting과 radix 자료](https://www.cs.princeton.edu/courses/archive/fall12/cos226/lectures/51StringSorts-2x2.pdf)에서도 핵심 연산입니다.

## 14. LSD radix sort: digit별 stable 정렬 <span class="sorting-section-anchor" id="14-lsd-radix-sort-한-자리씩-맞춘-순서를-다음-pass까지-유지하기"></span>

Counting sort는 **전체 key**의 가능한 값마다 histogram slot이 필요합니다. Radix sort는 key 전체가 아니라 digit별로 나눠 처리합니다. Base $b$에서 nonnegative integer $x$의 digit $j$는

$$
\operatorname{digit}_j(x)
=\left\lfloor\frac{x}{b^j}\right\rfloor\bmod b.
\tag{24}
$$

입니다. **LSD**는 least significant digit부터 처리한다는 뜻입니다. 일의 자리, 십의 자리, 백의 자리 순으로 정렬하되, 매 pass가 stable해야 합니다. 자릿수가 짧은 숫자는 앞에 0을 붙여 자릿수를 맞춘 것처럼 처리합니다.

자릿수가 같은 두 수를 비교할 때는 보통 맨 왼쪽부터 봅니다. 그런데 여기서는 왜 일의 자리부터 정렬할까요? 매번 **배열 전체**를 다시 정렬하니, 마지막에 사용한 자릿수가 전체 순서를 결정합니다. 그래서 더 중요한 자릿수를 나중에 씁니다. 그 자릿수가 같을 때는 stable sort 덕분에 앞에서 정한 순서가 그대로 남습니다.

`x = 237`, `place = 10`, `base = 10`이라면 먼저 `237 // 10 == 23`으로 일의 자리를 버립니다. 여기에 `23 % 10`을 적용하면 오른쪽 끝의 숫자 `3`, 즉 원래 숫자의 십의 자리만 남습니다. `place = 1`이면 `7`, `place = 100`이면 `2`가 나옵니다. 매번 `place`에 `base`를 곱하면 문자열로 바꾸지 않고도 한 자리씩 왼쪽으로 이동할 수 있습니다.

```python
# Requires the stable counting_sort from Section 13.
def radix_sort_nonnegative(a, base=10):
    """Return a sorted copy of nonnegative integers, one digit per pass."""
    if not isinstance(base, int) or base < 2:
        raise ValueError("base must be an integer of at least 2")
    # Read the input once, even if it is a single-use iterator.
    out = list(a)
    if any(not isinstance(x, int) or x < 0 for x in out):
        raise ValueError("expected nonnegative integers")
    if not out:
        return out
    # Zero has one digit, so even [0, 0] gets a units pass.
    maximum = max(1, max(out))
    place = 1
    while place <= maximum:
        out = counting_sort(
            out, base, key=lambda x: (x // place) % base
        )
        place *= base
    return out

assert radix_sort_nonnegative([170, 45, 75, 90, 802, 24, 2, 66]) == [
    2, 24, 45, 66, 75, 90, 170, 802
]
assert radix_sort_nonnegative(iter([13, 2, 1])) == [1, 2, 13]
```

### 14.1 Stability와 digit 순서의 보존 <span class="sorting-section-anchor" id="141-왜-매-pass가-stable해야-할까"></span>

Figure 7의 tagged record 네 개를 정렬하면 다음과 같습니다.

```text
input:       [21a, 13a, 21b, 12a]
units keys:  [  1,   3,   1,   2]
after units: [21a, 21b, 12a, 13a]
tens keys:   [  2,   2,   1,   1]
after tens:  [12a, 13a, 21a, 21b]
```

일의 자리 pass가 끝나도 `21`은 `12`보다 앞에 있습니다. 이 단계에서는 전체 숫자가 아니라 일의 자리만 기준으로 정렬했기 때문입니다. 다음 십의 자리 pass에서 `12a`와 `13a`는 모두 십의 자리가 `1`인 그룹으로 들어갑니다. 이 pass가 stable하면 앞서 맞춰 둔 `12a` → `13a` 순서가 유지됩니다. 결과적으로 십의 자리가 먼저 순서를 결정하고, 십의 자리가 같을 때 일의 자리 순서를 따르게 됩니다. 전체 key가 같은 `21a`와 `21b`도 원래 순서를 유지합니다.

첫 pass가 끝나면 가장 낮은 digit을 기준으로 정렬됩니다. $j$번의 pass를 마친 뒤 낮은 쪽 $j$개 digit을 기준으로 정렬돼 있다고 가정해 보겠습니다. 다음 pass에서는 digit $j$의 값이 작은 record부터 모읍니다. Digit $j$의 값이 다르면 이 자리가 이전에 처리한 자리들보다 높으므로 새 순서가 맞습니다. Digit $j$의 값이 같으면 stability 덕분에 낮은 쪽 $j$개 digit의 기존 순서가 유지됩니다. 따라서 낮은 쪽 $j+1$개 digit을 기준으로 정렬됩니다. 이 induction을 모든 digit에 적용하면 전체 숫자도 올바른 순서가 됩니다.

예를 들어 `[12, 11]`은 일의 자리 pass 뒤에 `[11, 12]`가 됩니다. 두 숫자의 십의 자리는 모두 `1`입니다. 십의 자리 pass가 unstable해서 둘을 다시 바꾸면 `[12, 11]`이 되어, 앞서 맞춘 일의 자리 순서가 뒤집힙니다. 따라서 지금 비교하는 자릿값이 같을 때는 앞서 낮은 자리부터 정렬해 둔 순서를 유지해야 합니다.

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-06-counting-radix.svg" alt="Counting sort에서 key별 시작 위치를 계산하고, radix sort에서 십의 자리가 같은 숫자끼리는 일의 자리로 정한 순서를 유지합니다." width="1536" height="1680"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-06-counting-radix-mobile.svg" alt="Stable counting scatter와 LSD의 두 digit pass를 세로로 배치했습니다." width="768" height="1872"></div>

*Figure 7. (a) Count와 exclusive prefix sum으로 각 key가 들어갈 구간을 정합니다. (b) 십의 자리로 정렬하면 `12a`와 `13a`가 두 `21`보다 앞으로 이동합니다. 십의 자리가 같은 `12a`와 `13a`끼리는 일의 자리로 정한 순서를 유지합니다. 전체 key가 같은 `21a`와 `21b`의 순서도 바뀌지 않습니다.*

입력을 처음 읽고 복사하는 데 $\Theta(n)$이 걸립니다. 한 자리씩 처리할 때마다 record $n$개를 훑고 크기가 $b$인 표를 쓰므로, $d$자리를 모두 처리하는 데 걸리는 시간은 처음 복사하는 시간까지 합쳐 $\Theta(n+d(n+b))$입니다. 최댓값 $M$이 양수이면 $d=\lfloor\log_b M\rfloor+1$입니다. 빈 배열이면 바로 반환합니다. 값이 모두 0이라면 Python 코드와 실습 모두 일의 자리를 한 번 처리합니다. 입력이 비어 있지 않으면 필요한 추가 공간은 $\Theta(n+b)$이고, 적어도 한 번은 자릿수를 확인하므로 시간의 upper bound를 다음처럼 간단히 쓸 수 있습니다.

$$
\begin{gathered}
T(n,b,d)=O(d(n+b)),\\
d\ge1.
\end{gathered}
\tag{25}
$$

Fixed-width machine integer를 쓰고 digit width도 고정하면 $d$, $b$를 상수로 볼 수 있으므로 $n$에 대해 linear time입니다. 정수의 길이에 제한이 없다면 digit 수와 정수 연산의 bit cost까지 고려해야 합니다. Radix를 키우면 pass는 줄지만 histogram은 커집니다. 따라서 실제로 사용할 radix를 고를 때는 memory와 cache의 영향도 고려합니다.

Signed integer도 값의 범위를 알면 모든 key에서 같은 최솟값을 빼 nonnegative key로 바꿀 수 있습니다. Fixed-width 구현에서는 sign bit를 처리해 올바른 순서로 변환하는 방법도 씁니다. 이런 처리 없이 two's-complement bit pattern을 unsigned magnitude로 읽으면 음수가 잘못된 위치에 놓입니다.

{% include interactive/article-lab.html id="sorting-distribution" %}

Figure 7(a)와 비교하려면 **Stable counting bucket**을 고르고 `2, 1, 2, 0, 1`을 입력하세요. (b)는 **Stable LSD radix**와 **Base 10**을 고른 뒤 `21, 13, 21, 12`를 입력하면 됩니다. 숫자를 바꿀 때마다 **입력 적용**을 누르세요. 그림에서는 모든 숫자에 글자를 붙였지만, 실습에서는 같은 값이 여러 번 나올 때만 글자를 붙입니다. 두 `21`의 순서가 바뀌는 순간이 있는지 살펴보세요. 실습에서는 각 bucket에 들어온 순서대로 record를 꺼냅니다. 반면 Python 코드에서는 count와 offset을 구해 해당 위치에 바로 씁니다. 두 방법 모두 같은 값끼리 순서를 유지하지만 쓰기 횟수는 다를 수 있습니다.

**끝까지 보기**를 눌러 보세요. **Base 10**에서는 마지막에 `12, 13`이 bucket 1에, 두 `21`이 bucket 2에 들어갑니다. **Base 2**로만 바꾸고 다시 끝까지 실행해 보세요. 마지막에는 16의 자리를 확인하므로 같은 두 그룹이 각각 bucket 0과 1에 들어갑니다. 한 자리를 처리할 때마다 bucket에 네 번, 원래 배열에 네 번 씁니다. 그래서 두 자리를 처리하는 10진수에서는 총 16번, 다섯 자리를 처리하는 2진수에서는 총 40번 씁니다. Counting은 key 전체를 쓰므로 base를 선택할 수 없습니다.

## 15. Bucket sort: 구간을 나누는 방법과 input distribution <span class="sorting-section-anchor" id="15-bucket-sort-어떤-입력에서-평균적으로-빠른가"></span>

Bucket sort는 key의 범위를 여러 구간으로 나누고, 각 값을 해당 bucket에 담습니다. 그런 다음 bucket 안을 각각 정렬하고, 작은 구간의 bucket부터 차례로 이어 붙입니다. Counting sort와 달리 하나의 bucket에 서로 다른 key가 들어갈 수 있으므로, bucket 안을 정렬하는 알고리즘도 필요합니다.

예를 들어 `[0.78, 0.17, 0.39, 0.26, 0.72]`를 bucket 네 개에 나누어 보겠습니다. 각 구간은 `[0, 0.25)`, `[0.25, 0.50)`, `[0.50, 0.75)`, `[0.75, 1)`입니다. Key에 4를 곱한 뒤 소수점 아래를 버리면 bucket 번호가 나옵니다. `0.39`는 `floor(4 * 0.39) = 1`이므로 bucket `1`에 넣습니다.

```text
after distribution:
bucket 0: [0.17]
bucket 1: [0.39, 0.26]
bucket 2: [0.72]
bucket 3: [0.78]

sort within bucket 1: [0.26, 0.39]
concatenate:
[0.17,0.26,0.39,0.72,0.78]
```

나누어 담기만 해서는 같은 bucket에 들어간 `0.39`와 `0.26`의 순서가 맞지 않습니다. 이 예에서는 insertion sort로 두 값의 순서를 바로잡습니다. 하지만 이 값들을 `0.72`, `0.78`과 비교할 필요는 없습니다. 어느 bucket에 들어갔는지만 봐도 어느 쪽이 작은지 알 수 있기 때문입니다.

$[0,1)$의 값을 같은 폭의 bucket $k$개로 나누면 bucket index는 $\lfloor kx\rfloor$입니다.

```python
# Requires insertion_sort from Section 7 for each local bucket.
def bucket_sort_unit(a, bucket_count=None):
    """Return a sorted copy of values in [0, 1)."""
    n = len(a)
    if bucket_count is None:
        bucket_count = max(1, n)
    if bucket_count < 1:
        raise ValueError("bucket_count must be positive")
    buckets = [[] for _ in range(bucket_count)]
    for x in a:
        if not 0 <= x < 1:
            raise ValueError("expected keys in [0, 1)")
        buckets[int(bucket_count * x)].append(x)
    out = []
    for bucket in buckets:
        insertion_sort(bucket)
        out.extend(bucket)
    return out

assert bucket_sort_unit([0.78, 0.17, 0.39, 0.26, 0.72], 4) == [
    0.17, 0.26, 0.39, 0.72, 0.78
]
```

앞쪽 bucket의 값은 모두 뒤쪽 bucket의 값보다 작습니다. 따라서 각 bucket 안을 정렬한 뒤 이어 붙이면 전체 배열도 정렬됩니다. 위 구현은 입력 순서대로 append하고 stable한 insertion sort를 쓰므로 같은 값의 순서도 보존합니다. 일반적인 record를 처리하도록 확장할 때는 bucket을 정할 때와 bucket 안을 정렬할 때 같은 key를 써야 합니다.

Record가 골고루 나뉘면 각 bucket에서는 짧은 배열만 정렬하면 됩니다. 이제 크기가 같은 두 bucket의 record를 한쪽에만 몰아넣어 봅시다. 역순으로 들어왔다면 record 수가 두 배일 때 옮기는 횟수는 대략 네 배가 됩니다. Bucket당 평균 record 수는 그대로인데도 전체 정렬 비용은 늘어나는 셈입니다. 평균 실행 시간을 구하려면 이렇게 각 bucket의 크기가 정렬 비용에 미치는 영향까지 따져야 합니다.

Bucket $j$에 들어간 record 수를 $n_j$라고 합시다. Bucket 안에서 수행하는 insertion sort의 총비용은 $\sum_j n_j^2$에 일정한 constant factor를 곱한 값 이내이고, bucket에 나눠 담고 이어 붙이는 데 $O(n+k)$가 듭니다. 각 record의 bucket index가 서로 **independent**하고 **uniform distribution**을 따른다면 다음 식이 성립합니다.

$$
\begin{gathered}
\mathbb E\left[\sum_{j=0}^{k-1}n_j^2\right]\\
=n+\frac{n(n-1)}{k}.
\end{gathered}
\tag{26}
$$

제곱을 풀어 쓰면, record 하나당 1을 더하고 같은 bucket에 들어간 서로 다른 record의 ordered pair마다 1을 더하는 셈입니다. 각 pair가 같은 bucket에 들어갈 확률은 $1/k$이므로 위 식을 얻습니다. 따라서 expected time은 다음과 같습니다.

$$
O\left(n+k+\frac{n^2}{k}\right).
\tag{27}
$$

$k=\Theta(n)$이고 위 가정이 성립하면 expected time은 $\Theta(n)$입니다. Bucket을 사용한다고 언제나 linear time에 끝나지는 않습니다. 모든 값이 하나의 bucket에 역순으로 몰리면 그 안의 insertion sort에 $\Theta(n^2)$이 걸립니다. 각 record의 bucket index가 uniform distribution을 따르더라도, record 사이에 dependence가 있으면 두 record가 같은 bucket에 들어갈 확률을 앞에서처럼 계산할 수 없습니다.

Bucket 크기의 제곱을 보면 input distribution이 왜 중요한지 알 수 있습니다. Record 여덟 개가 각각 다른 bucket에 들어가면 합은 `8 * 1² = 8`입니다. 네 개씩 두 bucket에 들어가면 `2 * 4² = 32`, 여덟 개가 하나에 몰리면 `8² = 64`가 됩니다. 이 숫자는 정확한 비교 횟수가 아니라 비용의 upper bound에 들어가는 항입니다. Uniform random input이라고 모든 bucket에 하나씩 들어가는 것은 아닙니다. 식 (26)이 보장하는 것은, bucket 수를 record 수에 비례하게 잡으면 이 제곱합의 expected value가 linear하게 증가한다는 것입니다.

세 가지 distribution-based sort는 서로 다른 정보를 이용합니다. **Counting sort**는 key 값마다 별도의 구간을 배정합니다. **Bucket sort**는 일정 범위의 key를 같은 bucket에 모은 뒤 그 안에서 정렬합니다. **Radix sort**는 digit 하나를 기준으로 배치하는 작업을 반복하고, 앞선 digit으로 정한 순서는 stability로 보존합니다. 비교 연산이 적다고 해서 모두 linear time인 것은 아닙니다. 각 알고리즘이 어떤 key 구조와 입력 조건을 이용하는지 확인해야 합니다.

## 16. Hybrid sort: 여러 알고리즘을 함께 쓰는 이유 <span class="sorting-section-anchor" id="16-실제-정렬-구현은-여러-방법을-조합한다"></span>

### 16.1 Python sort: run, Timsort, Powersort <span class="sorting-section-anchor" id="161-python-sort-stability와-이미-정렬된-run-활용하기"></span>
{: id="161-python-sort-runtimsortpowersort-"}

일반적인 Python 프로그램에서는 `sorted(records, key=...)`나 `records.sort(key=...)`를 쓰면 됩니다. `sorted`는 새 list를 반환하고, `list.sort()`는 원래 list를 바꾼 뒤 `None`을 반환합니다. Python은 record마다 key function을 한 번만 호출하며 stable sort를 보장합니다. 앞선 예제 중에도 stable sort가 있지만, 같은 record의 key를 여러 번 구하는 구현도 있습니다. [Python Sorting HOWTO](https://docs.python.org/3/howto/sorting.html).

```python
students = [
    {"name": "Mina", "score": 90},
    {"name": "Joon", "score": 75},
    {"name": "Ara", "score": 90},
]
ordered = sorted(students, key=lambda student: student["score"])
assert [student["name"] for student in ordered] == ["Joon", "Mina", "Ara"]
```

**Run**은 배열에서 이미 순서대로 놓여 있는 연속 구간입니다. Adaptive merge sort는 이런 run을 찾고, 너무 짧으면 insertion 방식으로 길이를 늘린 뒤 merge합니다. 이미 맞춰진 순서를 처음부터 다시 정렬할 필요가 없는 것입니다. 입력 전체가 하나의 run이면 배열을 한 번 scan하는 linear time만으로 끝납니다. Comparison sort에서도 best case는 linear time이면서 worst case는 $O(n\log n)$일 수 있습니다.

예를 들어 `[1, 4, 7, 2, 3, 8, 6, 5]`에서 앞의 `[1, 4, 7]`, `[2, 3, 8]`은 ascending run이고, 마지막 `[6, 5]`는 descending run입니다. 마지막 run을 뒤집으면 `[5, 6]`이 됩니다. 앞의 두 run을 merge해 `[1, 2, 3, 4, 7, 8]`을 만들고, 여기에 `[5, 6]`을 merge하면 끝납니다. Record 하나짜리 구간부터 merge하지 않고, 각 run 안에서 이미 맞춰진 순서를 활용한 것입니다. 이 예시는 run-based 정렬의 원리를 보여 줍니다. 특정 Python 버전이 이 여덟 record에 적용하는 run 확장 길이나 merge 순서를 그대로 재현한 것은 아닙니다.

**짧은 run의 길이를 늘린다**는 것은 바로 뒤에 있는 record를 기존 run의 알맞은 위치에 삽입하는 작업입니다. 정해 둔 최소 run 길이에 도달하거나 입력이 끝날 때까지 반복합니다. 가짜 key를 추가하는 padding과는 다릅니다. Insertion에 비용이 들지만 작은 구간에서만 수행합니다. 대신 나중에 지나치게 짧은 run을 여러 번 merge하는 비용을 줄일 수 있습니다.

Descending run을 뒤집을 때도 stability를 지켜야 합니다. `[3a, 3b, 2a]`를 그대로 뒤집으면 `[2a, 3b, 3a]`가 되어 같은 key `3`의 순서가 바뀝니다. 간단하게 구현하려면 **strictly descending**인 run만 뒤집으면 됩니다. CPython 3.14는 같은 key가 연속된 구간을 먼저 뒤집은 다음 전체 run을 뒤집습니다. 이렇게 하면 descending run에 같은 key가 있어도 원래 순서를 복원할 수 있습니다. 두 방식 모두 같은 key의 순서가 뒤집히는 문제를 해결하지만, 실제 구현은 더 다양한 run을 처리할 수 있도록 최적화돼 있습니다. [CPython의 run 처리](https://github.com/python/cpython/blob/3.14/Objects/listsort.txt).

Python 문서는 정렬 알고리즘을 Timsort라고 부릅니다. CPython 3.14의 정렬 구현은 이미 정렬된 run을 활용하고 같은 key의 순서를 유지하는 adaptive merge sort입니다. Run을 어떤 순서로 합칠지 정하는 **merge policy**로는 **Powersort**를 씁니다. 최초 Timsort의 merge policy를 그대로 쓰는 것은 아닙니다. Merge 과정에서 galloping 같은 기법도 사용합니다. 또 `list.sort()`가 원래 list를 수정한다고 해서 constant space만 쓰는 것은 아닙니다. Worst case에는 $O(n)$의 auxiliary space가 필요합니다. [CPython 3.14 sorting design](https://github.com/python/cpython/blob/3.14/Objects/listsort.txt).

비어 있지 않은 입력이라면 run 수 $r$로도 adaptivity를 설명할 수 있습니다. 길이가 같은 run $r$개를 balanced tree 형태로 merge하면 merge level은 최대 $\lceil\log_2r\rceil$개이고, level당 작업량은 $O(n)$입니다. 처음 run을 찾는 scan까지 포함하면 이런 이상적인 merge 순서의 time complexity는 $\Theta(n+n\log r)$입니다. Run 길이가 서로 다를 때는 어떤 두 run부터 합치느냐도 중요합니다. Run 수를 아는 것만으로 효율적인 merge 순서까지 정해지는 것은 아닙니다.

### 16.2 Introsort: quicksort의 worst case 보완 <span class="sorting-section-anchor" id="162-introsort-partition이-계속-나빠지면-다른-방법으로-바꾸기"></span>

**Introsort**는 quicksort의 partition으로 시작하되 recursion depth를 계속 확인합니다. Partition tree가 지나치게 깊어지면 해당 subproblem은 heapsort로 처리합니다. 작은 구간에는 insertion sort를 쓸 수 있습니다. 이 방법을 처음 제안한 내용은 [David Musser의 자료](https://www.cs.rpi.edu/~musser/gp/index_1.html)에 설명돼 있습니다.

Depth budget은 실행 시간을 재는 timer가 아닙니다. 한 branch에서 partition을 몇 번까지 허용할지 정한 한도입니다. 예를 들어 budget이 4라고 합시다. 크기 8인 subproblem에서 큰 쪽의 크기가 `7`, `6`, `5`, `4`로만 줄었다면, 구간이 충분히 작아지기 전에 budget을 모두 쓴 것입니다. 이때는 같은 방식의 partition을 더 반복하지 않고 남은 네 개를 heapsort로 처리합니다. 실제 threshold는 항상 4로 고정하는 것이 아니라, 보통 원래 입력 크기에 따라 정합니다.

Depth threshold는 $\log n$에 비례하도록 정합니다. Heapsort로 전환하기 전 partition level은 $O(\log n)$개로 제한되고, level마다 전체 작업량은 $O(n)$ 이내입니다. Heapsort로 처리할 남은 구간들은 서로 겹치지 않으므로 그 비용을 모두 더해도 $O(n\log n)$입니다. 따라서 quicksort의 partition을 활용하면서도 worst-case time을 보장할 수 있습니다. 구체적인 threshold와 구현 방식은 library마다 다릅니다.

같은 depth에 있는 subarray는 서로 겹치지 않으므로 길이를 전부 더해도 $n$을 넘지 않습니다. Recursive call이 여러 개여도 level당 partition 비용이 linear한 이유입니다. Heapsort로 넘긴 구간의 길이를 $m_1,m_2,\ldots$라고 하면 각 $m_i\le n$이고, 이 길이들의 합도 $n$ 이하입니다. 따라서 각 $m_i\log m_i$의 upper bound를 $m_i\log n$으로 잡으면, fallback으로 수행하는 정렬을 모두 합쳐도 $O(n\log n)$입니다. 좋은 pivot이 나올 때까지 기다리는 것이 아니라, partition level 수와 fallback 비용을 직접 제한해서 worst-case time을 보장합니다.

실제 입력을 처리하다 보면 작은 partition, 중복 key, 이미 정렬된 run, 비교 비용이 큰 key 등 여러 조건을 만나게 됩니다. 하나의 알고리즘만 고집하기보다 구간의 크기와 특성에 맞는 방법을 조합하는 편이 유리할 수 있습니다.

## 17. Sorting network, gap sequence와 cost model <span class="sorting-section-anchor" id="17-조금-색다른-정렬-무엇을-줄이고-있는-걸까"></span>
{: id="17-sorting-networkgap-sequence와-cost-model-"}

<details markdown="1">
<summary>Bitonic network, Shell sort, stooge sort, sleep sort</summary>

### 17.1 Bitonic sort: parallel depth와 total work <span class="sorting-section-anchor" id="bitonic-sort-parallel-depth---"></span>

**Comparator**는 두 값을 받아 작은 값은 한 wire로, 큰 값은 다른 wire로 내보냅니다. Sorting network에서는 모든 comparator의 위치와 실행 순서를 미리 정해 둡니다. 입력값이 달라져도 비교할 위치는 그대로입니다. 같은 stage에서 wire가 겹치지 않는 comparator는 동시에 실행할 수 있습니다.

Bitonic sequence는 값이 증가하다가 감소하는 sequence, 또는 이를 cyclic rotation한 sequence입니다. Bitonic merge는 block 길이의 절반만큼 떨어진 record끼리 비교한 뒤, 둘로 나눈 각 구간에서 recursive call로 같은 과정을 반복합니다. 전체 network에서는 bitonic sequence를 만들고 merge하는 작업을 반복합니다. [NIST의 bitonic-sort 설명](https://xlinux.nist.gov/dads/HTML/bitonicSort.html)에서 이 parallel 구조를 확인할 수 있습니다.

Figure 5의 wire 네 개짜리 network는 세 stage로 동작합니다. Wire index `0`부터 `3`은 고정돼 있고, record가 wire 사이를 이동합니다. Ascending comparator는 작은 값을 작은 index로 보내고, descending comparator는 큰 값을 작은 index로 보냅니다. 아래 trace에서 `up`은 ascending, `down`은 descending을 뜻합니다.

```text
input: [3,1,4,2]
stage 1: (0,1) up; (2,3) down
         [1,3,4,2]  bitonic
stage 2: (0,2) up; (1,3) up
         [1,2 | 4,3]
stage 3: (0,1) up; (2,3) up
         [1,2,3,4]
```

Stage 1에서는 두 pair를 서로 반대 방향으로 정렬합니다. Stage 2에서는 block 길이의 절반만큼 떨어진 위치끼리 비교해 작은 값을 앞쪽 구간으로 보냅니다. 입력이 **bitonic sequence이면**, 이 연산 후에는 앞쪽 구간의 모든 값이 뒤쪽 구간의 모든 값보다 작거나 같아집니다. 두 구간은 각각 다시 bitonic sequence가 되므로 recursive call로 같은 과정을 반복할 수 있습니다. 임의의 입력에서 떨어진 위치끼리 비교한다고 이런 관계가 성립하는 것은 아닙니다. 먼저 bitonic sequence를 만들어야 합니다. Record가 네 개인 위 예시에서는 마지막 stage의 pair별 비교 한 번씩으로 각 구간의 정렬까지 끝납니다.

```python
def bitonic_four(values):
    """Return a sorted copy using the fixed six-comparator network."""
    if len(values) != 4:
        raise ValueError("this network has exactly four wires")
    a = list(values)
    stages = [
        [(0, 1, True), (2, 3, False)],  # Build opposite-order pairs.
        [(0, 2, True), (1, 3, True)],   # Split the bitonic block.
        [(0, 1, True), (2, 3, True)],   # Finish each half.
    ]
    for stage in stages:
        for i, j, ascending in stage:
            if (ascending and a[i] > a[j]) or (not ascending and a[i] < a[j]):
                a[i], a[j] = a[j], a[i]
    return a

assert bitonic_four([3, 1, 4, 2]) == [1, 2, 3, 4]
assert bitonic_four([2, 1, 2, 1]) == [1, 1, 2, 2]
```

위 Python 코드는 comparator 여섯 개를 차례로 실행합니다. 반면 독립된 비교 장치가 충분한 hardware에서는 같은 stage에 있는 두 comparator를 동시에 실행할 수 있습니다. 비교 횟수는 여섯 번으로 같지만 순서대로 거쳐야 하는 stage는 세 개입니다.

$n=2^q$일 때 표준 bitonic network의 stage 수는 다음과 같습니다.

$$
\begin{aligned}
D(n)&=1+2+\cdots+q\\
&=\frac{q(q+1)}2\\
&=\Theta(\log^2n).
\end{aligned}
\tag{28}
$$

Stage마다 comparator가 $n/2$개이므로 total work는 다음과 같습니다.

$$
\begin{aligned}
W(n)&=\frac n2D(n)\\
&=\Theta(n\log^2n).
\end{aligned}
\tag{29}
$$

Processor가 충분하고 가정한 통신 조건을 만족하면 $\Theta(\log^2n)$개의 stage로 실행할 수 있습니다. 하지만 sequential machine에서는 모든 comparator를 하나씩 실행해야 합니다. **Parallel depth**라는 조건 없이 bitonic sort를 “$O(\log^2n)$ 정렬”이라고만 하면 전체 작업량도 그만큼 적다고 오해하기 쉽습니다. Sequential comparison 수는 merge sort보다 많지만, 규칙적인 배선 구조는 hardware나 일부 GPU workload에 적합할 수 있습니다. 길이가 2의 거듭제곱이 아니면 해당 길이에 맞는 network를 쓰거나 안전하게 padding해야 합니다.

### 17.2 Shell sort: gap 기반 insertion <span class="sorting-section-anchor" id="shell-sort----insertion-"></span>

Shell sort는 gap $g$만큼 떨어진 record끼리 insertion sort를 합니다. Gap을 점점 줄이고 마지막에는 1로 만듭니다. Gap이 클 때는 한 번에 record를 멀리 옮길 수 있습니다. 이웃한 위치로 조금씩 옮기는 일반적인 insertion sort와 다른 점입니다.

길이가 8이고 gap이 `4`라면 index `(0,4)`, `(1,5)`, `(2,6)`, `(3,7)`의 record가 각각 하나의 subsequence를 이룹니다. 각 subsequence를 작은 배열처럼 정렬하되, record를 한곳에 모으지는 않습니다. 원래의 index 사이에서만 위치를 바꿉니다.

```text
input: [8,7,6,5,4,3,2,1]
gap 4: [4,3,2,1,8,7,6,5]
gap 2: [2,1,4,3,6,5,8,7]
gap 1: [1,2,3,4,5,6,7,8]
```

Gap `2`를 처리하면 짝수 index에는 `[2, 4, 6, 8]`, 홀수 index에는 `[1, 3, 5, 7]`이 놓입니다. 이를 **2-sorted** 상태라고 합니다. 아직 전체 배열이 정렬된 것은 아니므로 마지막에 gap이 1인 pass가 필요합니다. 이 예시에서는 순서가 뒤집힌 pair가 이미 한 칸 차이로 가까워졌습니다. 앞선 pass 덕분에 마지막 insertion에서 record를 멀리 옮기는 작업이 줄어든 것입니다.

```python
def shell_sort_halving(a, key=lambda x: x):
    """Sort a in place with halving gaps and return a; not stable."""
    gap = len(a) // 2
    while gap > 0:
        for i in range(gap, len(a)):
            item = a[i]
            item_key = key(item)
            j = i
            # Insertion sort, but neighbors are gap positions apart.
            while j >= gap and key(a[j - gap]) > item_key:
                a[j] = a[j - gap]
                j -= gap
            a[j] = item
        gap //= 2
    return a

assert shell_sort_halving([8, 7, 6, 5, 4, 3, 2, 1]) == list(range(1, 9))
assert shell_sort_halving([]) == []
tagged = [(2, "a"), (2, "b"), (1, "a"), (3, "a")]
assert shell_sort_halving(tagged, key=lambda record: record[0]) == [
    (1, "a"), (2, "b"), (2, "a"), (3, "a")
]
```

마지막 assertion에서는 stability가 깨집니다. Gap이 `2`일 때 `1a`가 `2a`를 index `0`에서 `2`로 밀어내면, `2a`는 index `1`의 `2b`를 지나칩니다. 마지막에 gap이 1인 insertion을 수행해도 같은 key끼리는 순서를 바꾸지 않으므로 `2b` → `2a`가 그대로 남습니다. Strict comparison으로 각 subsequence 안의 순서는 보존할 수 있지만, 서로 다른 subsequence에 있던 같은 key의 순서까지 보장할 수는 없습니다.

마지막 gap이 1이면 일반적인 insertion sort가 되므로 최종 결과는 정렬됩니다. 다만 성능은 **gap sequence**에 크게 좌우됩니다. Shell sort라는 이름이 같다고 모든 구현에 같은 tight bound를 적용할 수는 없습니다. Gap 1만 쓰면 insertion sort와 같고, 적절한 sequence를 쓰면 큰 gap에서 먼저 순서를 조정해 마지막 pass의 작업을 줄일 수 있습니다. 같은 key가 서로 다른 subsequence를 거치며 앞뒤로 이동할 수 있어 일반적으로 unstable합니다. [Princeton의 elementary sorting 자료](https://algs4.cs.princeton.edu/21elementary/)에서도 gap을 이용하는 정렬을 다룹니다.

위 코드처럼 gap을 절반씩 줄이는 halving sequence는 구현하기 쉽지만, $n\log n$ worst-case time을 보장하지 않습니다. Pass가 $\Theta(\log n)$번이라는 것만으로는 부족합니다. 각 pass 안에 insertion loop가 있고, 아직 순서가 얼마나 뒤섞여 있는지에 따라 비용이 달라지기 때문입니다. 이미 정렬된 입력도 모든 gap에서 배열을 훑으므로 이 구현에는 $\Theta(n\log n)$이 걸립니다. 같은 입력을 일반적인 insertion sort로 처리하면 $\Theta(n)$이면 됩니다. Gap의 개수뿐 아니라 각 pass 안에서 하는 작업까지 세어야 합니다.

Upper bound를 구해 보겠습니다. Gap-$g$ pass는 길이가 대략 $n/g$인 subsequence $g$개를 정렬합니다. 각 subsequence의 insertion 비용을 quadratic으로 잡으면 한 pass의 총비용은 $O(n+n^2/g)$입니다. Halving sequence의 gap을 마지막부터 거꾸로 읽으면 적어도 두 배씩 커지므로, 역수의 합은 입력 크기와 무관한 constant로 제한됩니다. 따라서 전체 비용의 upper bound는 $O(n\log n+n^2)=O(n^2)$이며, 이 계산으로 $O(n\log n)$을 보장할 수는 없습니다. 다른 gap sequence에서 더 나은 bound를 얻으려면 그에 맞는 분석이 필요합니다. Record를 멀리 옮길 수 있다는 사실만으로 time complexity가 정해지는 것은 아닙니다.

<details markdown="1">
<summary>마지막 pass 하나에만 시간이 얼마나 걸릴까요?</summary>

이번에는 `[5, 1, 6, 2, 7, 3, 8, 4]`를 정렬해 봅시다. 각 pass가 끝났을 때의 배열입니다.

```text
gap 4: [5, 1, 6, 2, 7, 3, 8, 4]
gap 2: [5, 1, 6, 2, 7, 3, 8, 4]
gap 1: [1, 2, 3, 4, 5, 6, 7, 8]
```

짝수 index에는 `5, 6, 7, 8`이, 홀수 index에는 `1, 2, 3, 4`가 이미 순서대로 놓여 있습니다. Gap이 짝수인 동안에는 홀수 index와 짝수 index에 있는 값이 서로 만날 일이 없습니다. 결국 gap이 1이 되어서야 `1`을 넣으려고 한 개, `2`를 넣으려고 두 개, 이런 식으로 모두 열 개를 뒤로 밉니다.

배열의 길이 $n=2m$이 2의 거듭제곱이라고 합시다. 큰 숫자 절반과 작은 숫자 절반을 각각 오름차순으로 놓고 $m+1,1,m+2,2,\ldots,2m,m$처럼 번갈아 하나씩 꺼내 배열을 만듭니다. 이때도 마지막 1을 제외하면 gap은 모두 짝수입니다. 마지막 pass에서 작은 쪽 숫자 $j$를 넣을 때마다 그보다 큰 값 $j$개를 밀어야 합니다. 총횟수는 $1+2+\cdots+m=m(m+1)/2$이므로 마지막 pass에만 $\Theta(n^2)$이 걸립니다. 앞에서 구한 upper bound까지 고려하면 이 구현의 worst-case time은 $\Theta(n^2)$입니다.

</details>

### 17.3 Stooge sort: 서로 겹치는 subproblem <span class="sorting-section-anchor" id="stooge-sort-recursion-----"></span>

Stooge sort는 양 끝의 값을 비교한 뒤, 앞쪽 3분의 2, 뒤쪽 3분의 2, 다시 앞쪽 3분의 2를 같은 방식으로 정렬합니다. 서로 겹치는 구간을 반복해서 처리하는 구조라 정렬은 되지만 비용이 큽니다.

Record가 세 개라면 recursive call로 정렬하는 구간은 index `(0,1)`, `(1,2)`, 다시 `(0,1)`입니다. `[3, 1, 2]`에서 시작하면 양 끝을 비교해 먼저 `[2, 1, 3]`이 됩니다. 첫 두 record를 정렬하면 `[1, 2, 3]`이고, 나머지 두 번은 순서를 바꾸지 않습니다. 더 큰 입력에서는 두 번째 recursive call이 작은 record를 겹치는 구간으로 옮길 수 있으므로 앞쪽 구간을 다시 정렬해야 합니다. 세 번째 호출은 불필요한 중복이 아니라 두 번째 호출로 흐트러질 수 있는 순서를 바로잡는 데 필요합니다. 다만 이 반복 작업 때문에 비용이 커집니다.

$$
\begin{aligned}
T(n)&=3T(2n/3)+O(1),\\
T(n)&=\Theta\left(n^{\log_{3/2}3}\right),\\
\log_{3/2}3&\approx2.710.
\end{aligned}
\tag{30}
$$

실제 subproblem의 길이는 정수여야 하므로 ceiling을 적용하지만 exponent는 변하지 않습니다. Recursion depth가 $\ell$이면 크기가 대략 $n(2/3)^\ell$인 호출이 $3^\ell$개 있습니다. 각 구간이 일정한 크기까지 줄어들려면 $\log_{3/2}n$ level이 필요합니다. 따라서 leaf 수는 $3^{\log_{3/2}n}=n^{\log_{3/2}3}$입니다. 전체 호출 수는 level별 호출 수의 geometric sum이며, 증가율은 leaf 수와 같습니다.

Quadratic time보다도 느립니다. Recursion을 사용한다고 항상 효율적인 divide-and-conquer가 되는 것은 아닙니다. Subproblem의 개수와 크기, 그리고 서로 얼마나 겹치는지가 전체 비용을 결정합니다.

### 17.4 Sleep sort: timer, scheduling, key의 크기 <span class="sorting-section-anchor" id="sleep-sort--scheduling--"></span>
{: id="sleep-sort-timerschedulingkey--"}

숫자마다 task를 하나 만들고, 그 값에 비례하는 시간만큼 sleep한 뒤 출력하게 하는 방법도 있습니다. Sleep sort라는 이름의 장난스러운 아이디어입니다. 값의 순서를 결정하는 일을 timer, scheduler, output synchronization에 맡긴 셈입니다. 값이 서로 가까우면 task가 깨어나는 순서가 뒤집힐 수 있습니다. 음수와 큰 값을 어떻게 처리할지, timer resolution과 thread 생성 비용은 어떻게 고려할지도 정해야 합니다.

`[3, 1, 2]`에서 값 1당 1초를 기다리게 한다고 합시다. 모든 task가 정확히 동시에 시작하고 제시간에 깨어난다면 1초 뒤에 `1`, 2초 뒤에 `2`, 3초 뒤에 `3`이 출력됩니다. 최댓값만 10억으로 바꾸면 record는 여전히 세 개지만 약 32년을 기다려야 합니다. 즉, 대기 시간은 입력 개수뿐 아니라 key의 크기에도 좌우됩니다. 반대로 값 1당 delay를 줄이면 key 차이로 생기는 시간차가 작아져 scheduler와 timer의 오차에 더 쉽게 영향을 받습니다.

따라서 일반적인 comparison sort를 대체하는 linear-time 알고리즘은 아닙니다. Machine model 자체가 다르고, 걸리는 시간도 $n$뿐 아니라 key의 크기에 따라 늘어납니다. Timer와 parallel resource가 처리하는 작업과 비용까지 포함해서 비교해야 합니다.

</details>

## 18. 성능 비교와 알고리즘 선택 기준 <span class="sorting-section-anchor" id="18-이름보다-실제-구현과-조건을-비교하자"></span>

비교 횟수가 적은 쪽이 배열에도 더 적게 쓸까요? **Insertion vs Binary insertion**과 **오름차순**을 고르세요. 두 방법의 비교 횟수와 쓰기 횟수를 예상한 뒤 **끝까지 보기**를 눌러 보세요. 이번에는 입력 순서만 **내림차순**으로 바꿔 실행한 뒤 8절의 표와 비교해 보세요.

{% include interactive/article-lab.html id="sorting-race" %}

숫자 여덟 개를 같은 순서로 놓고 두 알고리즘으로 각각 정렬합니다. 나머지 다섯 조합에서도 입력 조건을 하나씩 바꿔 가며 결과를 비교해 보세요.

- **Bubble vs Insertion:** **내림차순**에서는 두 방법 모두 inversion 28개를 없애야 합니다. Bubble은 swap할 때마다 두 칸에 쓰므로 총 56번 씁니다. Insertion은 큰 값을 28번 밀고 따로 보관한 값을 일곱 번 써서 총 35번 씁니다. **오름차순**으로 바꾸면 어느 쪽이 한 번도 쓰지 않고 끝날까요?
- **Merge vs Quick (3-way):** **오름차순**과 **내림차순**을 비교해 보세요. Merge는 어느 쪽이든 48번 씁니다. Quicksort의 재귀 깊이는 어떻게 달라지나요? 두 번째 pivot을 눈여겨보세요. 오름차순에서는 첫 pivot보다 큰 값을 오른쪽 끝과 맞바꾸다 보니 다음 구간의 맨 앞에 `2`가 아니라 `3`이 옵니다. 내림차순에서는 다음에도 가장 큰 값이 맨 앞에 남습니다. 그래서 최대 깊이가 각각 4와 7입니다.
- **Quick (2-way) vs Quick (3-way):** **모두 같은 값**을 골라 보세요. 여기서 2-way는 pivot보다 작은 값만 왼쪽에 놓으므로 호출할 때마다 pivot 하나의 위치만 확정합니다. 반면 3-way는 partition 한 번에 끝납니다. 서로 다른 숫자가 들어 있는 **오름차순**으로 바꾸면 결과가 어떻게 달라질까요?
- **Heap vs Merge:** 두 방법 모두 key를 비교하지만, 둘 중 하나만 buffer를 씁니다. **추가 공간(칸)**을 비교해 보세요.
- **Merge vs Counting:** Counting은 key를 bucket의 index로 쓰므로 key끼리 비교하지 않습니다. 그런데도 16번 쓰는 이유는 무엇일까요? 각 record를 bucket에 한 번, 원래 배열에 한 번 씁니다.

<details markdown="1">
<summary>화면의 숫자는 무엇을 센 결과일까? Python 코드와 다른 점</summary>

**한 단계**를 누르면 아직 끝나지 않은 알고리즘은 각각 다음 동작을 하나씩 수행합니다. 비교, 복사, swap에 걸리는 시간은 다를 수 있으므로 재생 시간보다 실행을 마쳤을 때의 횟수를 비교하세요. 실습의 두 quicksort는 각 구간의 첫 번째 값을 pivot으로 고르지만 Python 코드는 무작위로 고릅니다.

3-way quicksort는 먼저 key가 pivot보다 작은지 검사하고, 작지 않으면 큰지도 검사합니다. 값 여덟 개가 모두 같다면 실습에서는 pivot을 제외한 일곱 개를 두 번씩 비교하므로 총 14번입니다. 반면 Python 코드는 `i = lo`에서 시작해 pivot으로 고른 record까지 여덟 개를 모두 검사하므로 총 16번 비교합니다.

추가 공간은 임시 배열이나 queue에 한꺼번에 저장하는 record의 최대 개수입니다. 개별 변수, index, 화면 표시용 데이터는 제외합니다. Merge는 여덟 칸짜리 buffer를 재사용합니다. Counting은 0부터 8까지의 key에 해당하는 queue에 record 여덟 개를 나눠 담습니다. 이와 별개로 bucket 아홉 개를 관리할 공간도 필요합니다. Depth는 길이가 2 이상인 구간을 처리하는 recursive call이 최대 몇 겹까지 쌓이는지 나타냅니다. 재귀 호출이 없으면 0입니다. 어느 쪽도 실제 메모리 사용량을 byte로 측정한 값은 아닙니다.

</details>

아래 표는 앞서 작성한 **각 구현**을 unit-cost key model로 비교합니다. Random distinct는 서로 다른 key로 만든 모든 permutation을 같은 확률로 뽑는다는 뜻입니다. 정수 정렬의 비용에는 key 범위와 digit 수 같은 parameter도 포함합니다. Extra space에는 반환할 output과 recursion stack을 포함하지만, 주어진 입력이 차지하는 공간은 제외합니다.

| Method | Best time | Random distinct / expectation | Worst time | Extra space | Stable? |
| --- | --- | --- | --- | --- | --- |
| Selection | $\Theta(n^2)$ | $\Theta(n^2)$ | $\Theta(n^2)$ | $O(1)$ | No |
| Early-exit bubble | $\Theta(n)$ | $\Theta(n^2)$ | $\Theta(n^2)$ | $O(1)$ | Yes |
| Insertion | $\Theta(n)$ | $\Theta(n^2)$ | $\Theta(n^2)$ | $O(1)$ | Yes |
| Binary insertion | $\Theta(n\log n)$ | $\Theta(n^2)$ | $\Theta(n^2)$ | $O(1)$ | Yes |
| Slicing merge | $\Theta(n\log n)$ | $\Theta(n\log n)$ | $\Theta(n\log n)$ | $\Theta(n)$ | Yes |
| Random-pivot three-way quick | 모든 key가 같으면 $\Theta(n)$ | 서로 다른 key의 입력을 고정했을 때, random pivot에 따른 expected time $\Theta(n\log n)$ | $\Theta(n^2)$ | Expected $O(\log n)$ stack; worst $O(n)$ | No |
| Binary heap, early-stop sift | 모든 key가 같으면 $\Theta(n)$ | $\Theta(n\log n)$ | $\Theta(n\log n)$ | $O(1)$ | No |
| Stable counting | $\Theta(n+K)$ | Parameter 값이 같으면 왼쪽과 동일 | $\Theta(n+K)$ | $\Theta(n+K)$ | Yes |
| LSD radix | $\Theta(n+d(n+b))$ | $d,b$를 고정하면 왼쪽과 동일 | Parameter 값이 같으면 왼쪽과 동일 | $O(n+b)$ | Yes |
| Insertion-bucket | 각 bucket 안이 정렬돼 있으면 $\Theta(n+k)$ | Bucket index가 independent/uniform이고 $k=\Theta(n)$이면 expected time $\Theta(n)$ | $\Theta(n^2+k)$ | $\Theta(n+k)$ | Yes |
{: .sorting-summary-table }

표에서 quicksort의 expected time은 입력을 무작위로 뽑아 구한 평균이 아닙니다. 입력은 고정하고, random pivot을 고르는 과정에 대해 구한 값입니다. Quicksort와 heapsort의 입력을 서로 다른 key로 제한하면 best-case time도 $\Theta(n\log n)$입니다. Bucket sort의 $k$는 key function이 아니라 bucket 수이고, counting sort의 $K$는 가능한 정수 key의 수입니다. 길이가 0이나 1인 입력은 별도로 처리하는 boundary case이지, 다른 asymptotic bound를 뜻하지 않습니다.

알고리즘을 고를 때는 입력에서 어떤 정보를 이용할 수 있는지 먼저 확인합니다. Python에서 일반적인 record를 정렬할 때는 같은 key의 순서를 보존하는 built-in sort가 좋은 출발점입니다. 정수 범위가 작으면 counting sort로 비교 횟수를 줄일 수 있고, fixed-width integer에는 radix sort가 적합할 수 있습니다. 데이터가 memory에 한꺼번에 들어가지 않는다면 sequential stream을 merge하는 방식이 유리합니다. 비교보다 데이터 전송에 더 큰 비용이 들 수 있기 때문입니다. 가장 큰 값 몇 개만 필요하다면 전체를 정렬하는 대신 heap을 유지해도 됩니다.

평균 비교 횟수의 작은 차이보다 stability, 메모리 사용량, worst-case guarantee, 비교 한 번의 비용이 더 중요할 때도 있습니다. Benchmark에서는 record와 key, input distribution, 출력 조건을 맞춰야 합니다. 작은 정수 배열 하나에서 빨랐던 구현이 모든 입력에서 더 빠르다고 단정할 수는 없습니다.

## 19. 연습문제: stability, time complexity, invariant <span class="sorting-section-anchor" id="19-그림으로-풀어-보는-다섯-문제"></span>
{: id="19-연습문제-stabilitytime-complexityinvariant-"}

다섯 문제에서 정렬 결과가 지켜야 할 조건, 필요한 최소 작업량, partition 후의 구간, key 범위에 대한 가정, loop invariant를 확인해 보세요. 각 문제의 입력 그림과 조건을 보고 판단해야 합니다. 숫자의 순서만 맞아도 stability나 one-pass classification 조건은 어길 수 있습니다.

답을 고르면 **선택한 보기**가 맞거나 틀린 이유가 나옵니다. **힌트**를 누르면 어떤 조건을 확인해야 하는지 알 수 있습니다. 다른 문제로 이동해도 선택한 답은 그대로 남습니다. 실습을 초기화하면 답도 지워집니다. 종이에 풀려면 Figure 8에 모아 둔 다섯 문제의 입력을 이용하세요.
{: .sorting-browser-only }

{% include interactive/article-lab.html id="sorting-quiz" %}

<details markdown="1">
<summary>연습문제 입력 그림 모아 보기</summary>

<div class="sorting-figure-desktop"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-08-exercises.svg" alt="다섯 문제의 입력에서 같은 key의 label, 역순 입력, pivot과 같은 값, 넓은 key 범위, Dutch national flag의 unknown 구간을 확인할 수 있습니다." width="1536" height="2320"></div>
<div class="sorting-figure-mobile"><img src="{{ site.baseurl }}/assets/img/posts/2026-10-24-sorting-from-scratch/fig-08-exercises-mobile.svg" alt="정렬 연습문제 다섯 개의 입력을 세로로 배치했습니다." width="768" height="2384"></div>

*Figure 8. Record label과 구간 경계를 함께 보면 숫자의 최종 순서만으로는 확인할 수 없는 오류를 찾을 수 있습니다. Interactive 문제에도 같은 입력을 사용합니다.*

</details>

## 20. Coding test: Dutch national flag 구현 <span class="sorting-section-anchor" id="20-coding-test-세-가지-값을-한-pass에-정렬하기"></span>

`0`, `1`, `2`만 들어 있는 배열을 오름차순으로 정렬합니다. **In-place**로 처리하고, $O(1)$의 auxiliary space와 한 번의 classification pass만 사용해야 합니다. 정렬 함수는 호출하면 안 됩니다. 개수를 센 뒤 다시 쓰는 방법도 linear time의 올바른 two-pass solution입니다. 다만 이 문제에서는 한 번의 classification pass로 끝내도록 partition invariant를 구현해야 합니다.

예를 들어 `[2, 0, 2, 1, 1, 0]`을 `[0, 0, 1, 1, 2, 2]`로 바꿔야 합니다. 빈 배열, 한 가지 값만 있는 배열, 중복이 많은 배열도 입력할 수 있습니다. Stability는 요구하지 않습니다. 함수는 **원래 list 자체를 수정하고 같은 list를 반환**해야 합니다. 새 list를 만들어 반환하면 이 API 조건에 맞지 않습니다.

**Dutch national flag**는 pivot을 `1`로 고정한 3-way partition입니다. 배열을 0, 1, unknown, 2의 네 구간으로 나누고 다음 invariant를 유지합니다.

$$
\begin{array}{ccl}
[0,\mathrm{low})&:&0,\\
[\mathrm{low},\mathrm{mid})&:&1,\\
[\mathrm{mid},\mathrm{high}]&:&\text{unknown},\\
(\mathrm{high},n)&:&2.
\end{array}
\tag{31}
$$

한 번 반복할 때마다 **정확히 하나씩** 분류해야 합니다. `mid == high`이면 아직 확인할 값이 남아 있을까요? 0을 왼쪽으로 보내거나 2를 오른쪽으로 보낸 직후 `mid`에 있는 값은 어디서 왔을까요? 이미 무슨 색인지 아는 값인지 생각해 보고, 다음 칸으로 넘어가도 될지 정해 보세요.

{% include interactive/article-lab.html id="sorting-code" %}

처음 설정 그대로 **여덟 case 실행**을 누르고 **all-twos**를 펼쳐 보세요. 입력은 `[2, 2, 2, 2]`입니다.
{: .sorting-browser-only }

`[2, 2, 2, 2]`는 **실행하기 전부터** 정렬돼 있습니다. 그런데 starter에서 첫 번째 swap 뒤에 아직 확인하지 않은 구간의 양 끝을 동시에 한 칸씩 옮기면, 남은 칸 수가 4에서 2로, 다시 0으로 줄어듭니다. 두 번 만에 pointer가 엇갈렸다고 해서 네 칸을 모두 확인한 건 아닙니다. 한 번에 하나씩 분류했다면 `4 → 3 → 2 → 1 → 0`이 돼야 합니다.

여덟 가지 입력에서 **결과**가 정렬됐는지와 **과정**이 올바른지를 따로 검사합니다. 분류를 마친 구간에는 해당 색만 있어야 하고, 반복할 때마다 아직 확인하지 않은 구간이 정확히 한 칸 줄어야 합니다. 수정 전 starter에서는 빈 배열만 두 조건을 모두 만족합니다. 잘못된 선택으로 무한히 반복하지 않도록 실행 횟수에도 제한을 뒀습니다.

[Python starter]({{ site.baseurl }}/assets/code/sorting-code-test.py)나 notebook에서 TODO 1-3을 확인해 보세요. Notebook에서 코드를 수정했다면 `sort_colors`를 정의한 셀부터 다시 실행한 뒤 테스트 셀을 실행하세요. 여덟 가지 입력을 모두 통과했다면, 다른 입력에서도 항상 맞는 이유를 어떻게 설명할 수 있을까요?

<details markdown="1">
<summary>Reference solution과 termination proof</summary>

```python
def sort_colors(a):
    """Sort 0/1/2 in place in one classification pass; return a."""
    low = mid = 0
    high = len(a) - 1
    while mid <= high:
        if a[mid] == 0:
            a[low], a[mid] = a[mid], a[low]
            low += 1
            mid += 1
        elif a[mid] == 1:
            mid += 1
        elif a[mid] == 2:
            a[mid], a[high] = a[high], a[mid]
            high -= 1  # The incoming value at mid is still unknown.
        else:
            raise ValueError("colors must be 0, 1, or 2")
    return a

assert sort_colors([2, 0, 2, 1, 1, 0]) == [0, 0, 1, 1, 2, 2]
assert sort_colors([]) == []
assert sort_colors([2, 2, 0]) == [0, 2, 2]
```

0을 `a[low]`와 swap할 때, `low < mid`이면 `mid`로 들어오는 값은 이미 1로 분류된 값입니다. 두 index가 같다면 0을 자기 자신과 바꾼 것이므로 확인할 새 값이 없습니다. 어느 쪽이든 `low`와 `mid`를 함께 옮겨도 됩니다.

2를 `a[high]`와 바꿀 때는 `high`만 줄입니다. 바꾸기 전에 `mid < high`였다면 `mid`에 새로 들어온 값을 다음 반복에서 확인해야 합니다. `mid == high`였다면 마지막 한 칸에 있던 2를 자기 자신과 바꾼 셈이므로 `high`만 줄여도 미분류 구간이 비게 됩니다.

아직 분류하지 않은 record의 수를 다음과 같이 둡니다.

$$
U=\mathrm{high}-\mathrm{mid}+1.
\tag{32}
$$

처음에는 $U=n$입니다. 세 branch 중 어느 것을 실행해도 네 구간의 invariant는 유지되고 $U$는 정확히 하나 줄어듭니다. 따라서 classification을 정확히 $n$번 수행하면 $U=0$이 되어 loop가 끝납니다. 이때 배열은 0, 1, 2 순서로 나뉘며, swap만 했으므로 record가 빠지거나 추가되지도 않습니다. 따라서 time complexity는 $\Theta(n)$이고 auxiliary space는 $O(1)$입니다.

Linear time에 끝나는 이유는 각 record를 정해진 세 종류 중 하나로 분류하기 때문입니다. 이는 임의의 서로 다른 key를 정렬할 때의 comparison lower bound와 모순되지 않습니다. 이 문제에서는 그 lower bound를 구할 때 고려한 $n!$가지 상대 순서를 구별할 필요가 없습니다.

</details>

순서가 뒤집힌 이웃을 swap하면 inversion 하나가 줄어듭니다. Merge는 이미 정렬된 두 구간을 이용하므로 한 level의 모든 record를 linear time에 처리합니다. Partition은 서로 다른 구간 사이의 순서를 먼저 확정합니다. Heap은 다음 최댓값을 꺼내는 데 필요한 순서만 유지합니다. Counting sort와 radix sort는 비교 결과뿐 아니라 key의 표현도 이용합니다. 이처럼 활용하는 정보와 입력 조건이 다르기 때문에 time complexity에도 차이가 생깁니다.

## 참고문헌

- [Sedgewick과 Wayne, elementary sorting methods](https://algs4.cs.princeton.edu/21elementary/): selection, insertion, Shell sort와 구현 조건.
- [Princeton Merge API](https://algs4.cs.princeton.edu/code/javadoc/edu/princeton/cs/algs4/Merge.html): stable merge의 time/space complexity.
- [Sedgewick과 Wayne, quicksort](https://algs4.cs.princeton.edu/23quicksort/index.php): partition과 같은 key의 처리.
- [Sedgewick과 Wayne, priority queues](https://algs4.cs.princeton.edu/24pq/): binary heap, bottom-up build, heapsort.
- [MIT 6.006, lower bounds and linear-time sorting](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/resources/lecture-7-counting-sort-radix-sort-lower-bounds-for-sorting/): comparison model, counting, radix.
- [Princeton string-sorting lecture](https://www.cs.princeton.edu/courses/archive/fall12/cos226/lectures/51StringSorts-2x2.pdf): key-indexed counting과 LSD radix.
- [Python Sorting HOWTO](https://docs.python.org/3/howto/sorting.html): stability, key function, Python API.
- [CPython 3.14 sorting design](https://github.com/python/cpython/blob/3.14/Objects/listsort.txt): adaptive run, merge policy, memory 사용.
- [David Musser, generic algorithms](https://www.cs.rpi.edu/~musser/gp/index_1.html): introspective sorting을 처음 제안한 자료.
- [NIST Dictionary of Algorithms and Data Structures, bitonic sort](https://xlinux.nist.gov/dads/HTML/bitonicSort.html): sorting network와 parallel 용어.
