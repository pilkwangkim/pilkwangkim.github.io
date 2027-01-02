---
title: "Error-correcting codes: 선형대수로 이해하는 오류 복구"
description: "원본을 모르는 수신자가 뒤집힌 bit를 어떻게 찾을까요? Repetition과 parity에서 출발해 Hamming distance가 정하는 오류 복구의 한계와 syndrome으로 오류 위치를 찾는 원리를 설명합니다."
date: 2026-10-05 09:00:00 +0900
categories: [Information Theory]
tags: [search-algorithms, error-correcting-codes, coding-theory, hamming-code, information-theory, linear-algebra, python]
math: true
interactive_labs: [ecc]
pin: false
topic: search-algorithms
lang: ko
translation_key: error-correcting-codes-from-scratch
image:
  path: /assets/img/posts/2026-11-05-error-correcting-codes/cover.png
  alt: "Hamming code에서 세 parity check의 결과를 조합해 일곱 bit 중 5번 위치의 오류를 찾습니다."
  width: 1600
  height: 1000
  mobile_path: /assets/img/posts/2026-11-05-error-correcting-codes/cover-mobile.png
  mobile_width: 960
  mobile_height: 1300
  fit: contain
  hide_caption: true
---

[Read in English]({{ site.baseurl }}/posts/Error-Correcting-Codes-From-Scratch/) / [Python 구현]({{ site.baseurl }}/assets/code/error-correcting-codes.py) / [실행용 notebook]({{ site.baseurl }}/assets/notebooks/error-correcting-codes-ko.ipynb)

네 bit로 표현할 수 있는 **message**는 열여섯 가지입니다. 송신자가 그중 하나를 골라 아무 정보도 덧붙이지 않고 보냈습니다. 수신자가 받은 값은 `1001`입니다. 처음부터 `1001`을 보낸 걸까요? 아니면 `1011`을 보냈는데 왼쪽에서 세 번째 bit가 1에서 0으로 바뀌었을까요? 두 경우 모두 가능하고, 다른 원본도 있을 수 있습니다.

전송 중 어느 위치에서 몇 bit가 바뀔지 아무런 제한이 없다면 열여섯 message 모두 `1001`로 바뀔 수 있습니다. 이 조건에서는 전송 길이를 고정한 채 bit를 더 붙여도 언제나 원본을 복구할 수는 없습니다. 전송 도중에 여러 bit가 뒤집히면 서로 다른 두 message를 보냈어도 수신값이 같아질 수 있기 때문입니다. 따라서 오류 복구를 설계할 때는 **어떤 오류까지 반드시 고칠 것인지**부터 정해야 합니다.

먼저 **오류가 없거나 bit 하나만 뒤집힌 모든 경우에 원래 message를 복구하는 것**을 목표로 삼겠습니다. 이것이 “최대 한 bit 오류를 고친다”는 뜻입니다. 실제 channel에서 두 bit 오류가 절대 생기지 않는다거나 수신자가 오류 개수를 이미 안다고 가정하지는 않습니다. 설계한 code가 이 범위의 오류를 모두 고칠 수 있는지는 따로 증명해야 합니다.

네 bit를 그대로 전송하면 이 목표조차 달성할 수 없습니다. 받은 값이 `1001`이고 오류가 0개 또는 1개라면 원본으로 가능한 값을 **전부** 다음과 같이 나열할 수 있습니다. 위치는 왼쪽부터 셉니다.

| 가능한 원본 | 전송 중 변화 | 받은 값 |
| :---: | :--- | :---: |
| `1001` | 변화 없음 | `1001` |
| `0001` | 1번 bit가 0에서 1로 바뀜 | `1001` |
| `1101` | 2번 bit가 1에서 0으로 바뀜 | `1001` |
| `1011` | 3번 bit가 1에서 0으로 바뀜 | `1001` |
| `1000` | 4번 bit가 0에서 1로 바뀜 | `1001` |
{: .ecc-comparison-table }

“최대 하나”에는 첫 행처럼 오류가 없는 경우도 포함됩니다. “정확히 하나”라고 했다면 첫 행을 제외한 네 개가 후보가 됩니다. 어느 경우든 수신자는 서로 다른 원본에서 똑같은 값을 받습니다. 후보 하나를 고르면 다른 전송에서는 틀리므로, **받은 네 bit만으로 원본을 항상 맞히는 방법은 없습니다.**

복구하려면 원래 message에 오류를 판별할 단서를 더해 보내야 합니다. 송신자는 각 message를 더 긴 bit string인 **codeword**로 바꿉니다. 이렇게 하면 열여섯 message를 모두 표현하면서도 실제로 보낼 수 있는 bit string의 종류를 제한할 수 있습니다. 수신자도 이 변환 규칙을 알지만, 이번에 어떤 message를 보냈는지는 모릅니다.

**유효한 codeword**는 이 변환 규칙으로 만들 수 있는 bit string입니다. 유효하지 않은 값을 받으면 오류가 있다는 사실은 곧바로 알 수 있습니다. 반대로 유효한 값을 받아도 원본과 같다고 단정할 수는 없습니다. 복구하려면 한 가지 조건이 더 필요합니다. **서로 다른 codeword에서 오류가 0개 또는 1개 생길 때 나올 수 있는 수신값이 서로 겹치지 않아야 합니다.** 이 조건을 만족하도록 codeword를 고르려면 bit를 얼마나 더 보내야 할까요?

## 1. Bit를 vector로 표현하기: 덧셈은 modulo 2로
{: id="1-비트를-벡터로-다루되-덧셈-규칙을-바꾼다" }

Bit가 뒤집힌다는 것은 0이 1로, 또는 1이 0으로 바뀐다는 뜻입니다. 이 변화를 계산하려면 message와 codeword를 bit로 이루어진 vector로 나타내면 편리합니다. **Bit**의 값은 0 또는 1이며, 덧셈을 다음과 같이 정합니다. 보통 덧셈과 달리 $1+1$의 결과가 0입니다.

$$
\begin{aligned}
0+0&=0,&\qquad0+1&=1,\\
1+0&=1,&\qquad1+1&=0.
\end{aligned}
\tag{1}
$$

이 덧셈을 **modulo 2** 덧셈 또는 **XOR**라고 하며, $a\oplus b$로도 씁니다. 곱셈은 0과 1의 보통 곱셈과 같습니다. 두 원소 0, 1에 이 연산을 적용하는 수 체계가 field $\mathbb F_2$입니다. **Field**는 덧셈과 곱셈의 기본 법칙이 성립하고, 0이 아닌 모든 원소로 나눌 수 있는 수 체계를 말합니다. $\mathbb F_2$에서 0이 아닌 원소는 1뿐이고, 그 역수도 1입니다.

덧셈만 이 규칙으로 바꾸면 익숙한 vector와 matrix 연산을 $\mathbb F_2$에서도 할 수 있습니다. 예를 들어

$$
\begin{pmatrix}1&1&0\\0&1&1\end{pmatrix}
\begin{pmatrix}1\\1\\0\end{pmatrix}
=\begin{pmatrix}0\\1\end{pmatrix}.
\tag{2}
$$

첫 번째 성분을 구하는 식은 $1\cdot1+1\cdot1+0\cdot0$입니다. Modulo 2로 계산하므로 결과는 2가 아니라 0입니다. Python에서는 bit 값에 `a ^ b`를 적용하면 XOR을 계산합니다. 여러 bit를 모두 XOR한 값은 `sum(values) % 2`로도 구할 수 있습니다.

송신한 codeword를 $c$, 수신한 vector를 $r$, 오류 위치를 표시하는 **error vector**를 $e$라고 합시다. $e$의 $i$번째 성분은 수신한 $i$번 bit가 보낸 bit와 다를 때 1이고, 같으면 0입니다. 그러면

$$
r=c+e,\qquad c=r+e.
\tag{3}
$$

$1+1=0$이므로 덧셈과 뺄셈이 같습니다. 오류 위치만 알면 해당 bit를 한 번 더 뒤집어서 원래 값으로 돌릴 수 있습니다. 어려운 것은 이 연산이 아니라, **어느 위치의 값이 달라졌는지, 즉 $e$가 무엇인지 알아내는 일**입니다. 여기서 오류 개수는 최종 수신값에서 원본과 다른 위치의 개수입니다. Interactive 예시에서 bit를 누른 횟수와는 다릅니다. 같은 bit를 두 번 뒤집으면 원래 값으로 돌아오므로 그 위치는 오류에 포함되지 않습니다.

**Block code**는 $k$ bit message를 $n$ bit codeword로 바꿉니다. 서로 다른 message는 서로 다른 codeword로 바뀌어야 합니다. 그렇지 않으면 오류가 전혀 없어도 원래 message를 구별할 수 없습니다. **Rate** $R=k/n$은 원래 message 길이를 전송하는 codeword 길이로 나눈 값입니다. 추가한 길이 $n-k$가 **redundancy**입니다. 여기서 가정하는 channel에서는 bit 값만 바뀝니다. Bit가 삽입되거나 삭제되거나 순서가 뒤바뀌는 오류는 다른 방식으로 다뤄야 합니다. [MIT 6.02][mit]

송신자의 **encoder**는 message를 codeword로 바꿉니다. 수신자의 **decoder**는 오류가 섞였을 수 있는 수신값에서 원래 message를 찾습니다. 양쪽은 어떤 code를 쓸지, bit를 어떤 순서로 배치할지 미리 알고 있습니다. 다만 수신자는 실제로 어떤 message를 보냈는지 모릅니다. 길이 $n$의 bit string을 **word**라고 하며, 그중 code의 조건을 만족하는 것만 codeword입니다.

## 2. Repetition code: 같은 bit를 여러 번 보내기
{: id="2-같은-비트를-여러-번-보내면-오류를-고칠-수-있다" }

먼저 message bit 하나만 보내 봅시다. 0이나 1을 한 번만 보냈는데 수신자가 1을 받았다면, 0이 전송 중에 뒤집혔는지 아니면 처음부터 1을 보냈는지 알 수 없습니다. 같은 값을 두 번 보내면 두 값이 다를 때 오류가 생겼다는 건 알 수 있습니다. 하지만 어느 쪽이 잘못됐을까요? 같은 값을 한 번 더 보내 봅시다.

같은 값을 세 번 보내는 **repetition code**를 쓰면 bit 하나가 바뀌어도 나머지 두 bit가 일치하므로 원래 값을 알 수 있습니다. 가능한 codeword는 두 개입니다.

$$
0\longmapsto000,\qquad 1\longmapsto111.
\tag{4}
$$

수신자는 **majority vote**, 즉 더 많이 받은 값을 고르는 방식으로 원래 bit를 결정합니다. `000`이 `010`으로 바뀌어도 0이 두 개이므로 원래 값 0을 복구합니다. 뒤집힌 위치가 어디든 마찬가지입니다. 하지만 `000`이 `110`으로 바뀌면 1을 고르므로 원래 값을 복구하지 못합니다.

**실제로 오류가 없거나 한 bit만 뒤집혔다면**, 적어도 두 bit는 보낸 값과 같습니다. 따라서 더 많이 받은 값을 고르면 반드시 원래 bit를 복구합니다. Decoder는 오류 개수를 알아낼 필요 없이 받은 값에 바로 majority vote를 적용합니다. 두 bit나 세 bit가 뒤집히면 오히려 항상 반대 값을 고르지요. 이 code의 rate는 $1/3$에 불과합니다. 네 bit message를 이 방식으로 보호하려면 열두 bit를 보내야 합니다.

어떤 오류를 반드시 고치는지와, 실제로 얼마나 자주 틀리는지는 서로 다른 질문입니다. 실패 확률까지 구하려면 오류가 생기는 방식을 확률로 정해야 합니다. **Binary symmetric channel**, 줄여서 **BSC**는 각 bit가 같은 확률 $p$로, 서로 독립적으로 뒤집히는 model입니다. 세 bit를 보내면 오류가 0개, 1개, 2개, 3개인 경우가 모두 생길 수 있습니다. Code와 decoder는 바꾸지 않습니다. 같은 majority vote가 오류 0개나 1개일 때는 맞고, 2개나 3개일 때는 틀린다는 결과를 이용합니다.

확률의 덧셈과 곱셈에는 modulo 2가 아니라 보통의 산술 연산을 씁니다. 특정 두 위치만 뒤집힐 확률은 각 bit의 오류가 독립이므로 $p\cdot p\cdot(1-p)$입니다. 그 두 위치를 고르는 방법은 $\binom32=3$가지입니다. **Binomial coefficient** $\binom nj$는 $n$개 위치 중 $j$개를 고르는 경우의 수를 뜻합니다. 세 bit가 모두 뒤집힐 확률은 $p^3$입니다. 이 경우들은 동시에 일어나지 않으므로, 각각의 확률을 더하면 decoder가 틀릴 확률을 얻습니다.

$$
\begin{aligned}
P_{\mathrm{fail},3}
&=\binom32p^2(1-p)+p^3\\
&=3p^2-2p^3.
\end{aligned}
\tag{5}
$$

$p=0.1$이면 decoder가 원래 bit를 잘못 판단할 확률은 $0.028$로, 보호 없이 보낼 때의 $0.1$보다 작습니다. 이 값은 **전송 block에 오류가 하나라도 생길 확률**과는 다릅니다. 예를 들어 `000`이 `010`으로 바뀌었다면 전송 오류는 생겼지만, majority vote는 원래 message bit인 0을 정확히 반환합니다. 식 (5)는 이렇게 고칠 수 있는 오류까지 모두 세는 것이 아니라, decoder가 틀린 값을 반환하는 경우의 확률입니다. [IBM의 classical repetition code 설명][ibm]

<details markdown="1">
<summary>p가 1/2보다 작을 때 majority vote가 오류 확률을 줄이는 이유</summary>

Majority vote가 틀릴 확률에서, 보호 없이 보냈을 때의 오류 확률을 빼 보겠습니다.

$$
P_{\mathrm{fail},3}-p
=p(1-p)(2p-1).
\tag{6}
$$

$0<p<1/2$에서는 이 차이가 음수이므로 majority vote를 쓰는 편이 낫습니다. $p=0,1/2,1$에서는 차이가 없고, $1/2<p<1$에서는 오히려 오류 확률이 커집니다. 다만 이는 받은 값에 그대로 majority vote를 적용했을 때의 결과입니다. BSC에서 $p>1/2$라는 사실을 알고 있다면, 받은 bit를 전부 뒤집은 뒤 처리할 수 있습니다. 이렇게 하면 오류 확률이 $1-p$인 channel과 같아집니다.

홀수 $n$에 대해서도, 과반수의 bit가 뒤집히는 모든 경우의 확률을 더하면 됩니다.

$$
P_{\mathrm{fail},n}
=\sum_{j=(n+1)/2}^{n}
\binom nj p^j(1-p)^{n-j}.
\tag{7}
$$

각 항에서는 뒤집힐 $j$개 위치를 고른 뒤, 그 위치들만 뒤집히고 나머지 $n-j$개는 그대로일 확률을 곱합니다. 반면 **burst error**는 짧은 연속 구간에 오류가 몰리는 경우입니다. 이런 오류에는 독립적인 flip을 가정한 식을 그대로 적용할 수 없습니다. 모든 복사본이 함께 뒤집히면 majority vote로도 고칠 수 없습니다.

</details>

다음 코드는 반복 횟수를 양의 홀수 $n$으로 바꾼 경우도 계산합니다. Majority vote가 틀리려면 적어도 `n//2 + 1`개가 뒤집혀야 합니다. `//`는 정수 나눗셈이고, `comb(n, j)`는 뒤집힐 $j$개 위치를 고르는 경우의 수입니다. 함수는 과반수가 되는 최소 오류 수부터 $n$까지 각 경우의 확률을 더합니다.

Python 예제는 standard library만 사용합니다. 앞서 정의한 encoder와 check 함수를 뒤에서도 사용하므로 위에서부터 차례로 실행하면 됩니다. 다운로드용 모듈은 진단 결과를 더 자세히 반환하도록 따로 구현했습니다. 따라서 본문의 함수와 API가 완전히 같지는 않습니다.

```python
from math import comb

def repetition_failure(n, p):
    """Exact information-bit error probability for odd n on a BSC."""
    if n < 1 or n % 2 == 0 or not 0 <= p <= 1:
        raise ValueError("Use a positive odd n and 0 <= p <= 1")
    # Sum the probabilities of all patterns with a wrong majority.
    return sum(comb(n, j) * p**j * (1 - p)**(n - j)
               for j in range(n // 2 + 1, n + 1))

assert abs(repetition_failure(3, 0.1) - 0.028) < 1e-12
```

받은 bit를 하나만 뒤집었을 때와 두 개 뒤집었을 때의 결과를 비교해 보세요. 반복 횟수를 바꾸면서 BSC에서 decoder가 틀릴 확률과 rate도 확인하세요. Bit를 직접 눌렀을 때 보이는 결과는 선택한 error pattern 하나에 해당합니다. 그래프는 BSC에서 가능한 모든 pattern의 발생 확률을 반영해 계산한 결과입니다.

{% include interactive/article-lab.html id="ecc-repetition" %}

## 3. Parity bit 하나로 검출할 수 있는 오류와 위치 정보의 한계
{: id="3-parity-bit-하나로-오류를-발견할-수는-있지만-위치는-모른다" }

네 bit message의 각 bit를 세 번씩 보내면 열두 bit가 필요합니다. 추가로 보낼 수 있는 bit가 하나뿐이라면 어디까지 가능할까요? Message bit 전체를 XOR한 값 하나를 뒤에 붙이면 모든 codeword에서 1의 개수가 짝수가 됩니다. 이 조건이 **even parity**입니다. 이때의 목표는 오류 검출입니다. 앞의 repetition code와 같은 범위의 오류를 복구할 수 있는 것은 아닙니다.

Message가 `1011`이면 $1\oplus0\oplus1\oplus1=1$을 붙여 `10111`을 보냅니다. 수신자는 받은 다섯 bit를 모두 XOR합니다. 결과가 1이면 받은 값이 정상적인 codeword가 아니라는 뜻입니다.

네 bit message를 다섯 bit로 보내므로 rate는 $4/5$입니다. 각 bit를 따로 반복하지 않고, message 전체를 check bit 하나로 검사하는 셈입니다.

전송하는 다섯 bit를 모두 XOR하면 0입니다. Bit 하나가 뒤집힐 때마다 이 XOR 결과도 바뀝니다. 따라서 뒤집힌 bit 수가 홀수이면 1, 짝수이면 0입니다. Parity bit 하나로 **홀수 개 bit가 뒤집힌 오류는 모두 찾지만, 두 개나 네 개처럼 짝수 개가 뒤집힌 오류는 모두 놓칩니다.** [University of Michigan EECS 373][michigan]

예를 들어 message `1011`을 encoding한 `10111`에서 2번과 4번 bit가 뒤집히면 `11101`이 됩니다. 한편 message `1110`을 encoding한 값도 `11101`입니다. 이 값을 오류 없이 받은 경우와 앞의 두 bit 오류가 생긴 경우를 비교하면, 수신값이 똑같습니다. 둘 다 even parity를 만족하므로, 오류가 최대 두 개까지 날 수 있다면 이 parity check로는 두 경우를 구별할 수 없습니다.

오류가 하나뿐이라고 해도 이 check만으로는 위치를 찾지 못합니다. 다섯 bit 중 어느 것이 뒤집혀도 결과가 똑같이 1이기 때문입니다. 오류 위치를 구별하려면 check가 여러 개 있어야 하고, **뒤집힌 위치마다 check 결과의 조합이 달라야 합니다.**

Parity bit만 뒤집은 경우와 message bit 두 개를 뒤집은 경우를 비교해 보세요. simulation에서는 처음 보낸 값과 오류를 넣은 위치를 모두 볼 수 있습니다. 실제 수신자가 아는 정보는 받은 값과 check 결과뿐입니다.

{% include interactive/article-lab.html id="ecc-parity" %}

## 4. Hamming distance에 따른 오류 검출과 복구의 한계
{: id="4-오류-검출과-복구의-한계는-hamming-distance로-정해진다" }

Repetition과 parity는 왜 서로 다른 오류에 실패할까요? 한 codeword가 다른 codeword로 바뀌려면 몇 bit가 뒤집혀야 하는지 세어 보면 두 방법을 같은 기준으로 비교할 수 있습니다.

**Hamming distance** $d_H(u,v)$는 길이가 같은 두 bit string에서 값이 다른 위치의 개수입니다. **Weight** $w(u)$는 $u$에 들어 있는 1의 개수입니다. 두 문자열을 XOR하면 값이 다른 위치에만 1이 남으므로

$$
d_H(u,v)=w(u+v).
\tag{8}
$$

예를 들어 `1001`과 `1011`은 3번 bit만 다르므로 거리가 1입니다. `000`과 `111`의 거리는 3입니다. 여기서 거리는 한 문자열을 다른 문자열로 바꾸는 데 필요한 **최소 bit 변경 횟수**입니다. 그림에서 자로 잰 선의 길이가 아닙니다.

가능한 codeword를 모은 집합을 **codebook** $C$라고 합시다. Codeword가 두 개 이상일 때 **minimum distance**를 다음과 같이 정의합니다.

$$
d_{\min}=\min_{u\ne v,\ u,v\in C}d_H(u,v).
\tag{9}
$$

오류가 생기면 받은 값은 전송한 codeword와 달라집니다. 이를 다른 message의 codeword와 혼동하지 않으려면 codeword 사이의 거리가 충분히 커야 합니다. 이 거리가 block code로 오류를 어디까지 찾고 고칠 수 있는지 결정합니다. 이제 검출이나 복구를 보장하려는 최대 오류 수를 0 이상의 정수 $t$로 나타냅니다. 한 bit 오류 복구 목표라면 $t=1$이고, $t$가 커지면 더 많은 오류를 처리하도록 요구하는 것입니다. $t$는 받은 값에서 알아낸 오류 개수가 아니라 **설계할 때 정하는 보장 범위**입니다. [Hamming, 1950][hamming] [MIT 6.02][mit]

### 최대 t개 오류 검출 조건과 minimum distance의 하한 t + 1
{: id="최대-t개의-오류를-모두-검출하려면-minimum-distance가-t--1-이상이어야-한다" }

수신자는 $r$이 codebook $C$에 들어 있는지 검사합니다. $1\le w(e)\le t<d_{\min}$이라면, 오류가 섞인 값이 다른 codeword와 같아질 수는 없습니다. 만약 같아진다면 두 codeword 사이의 거리가 $d_{\min}$보다 작다는 뜻이 되어 minimum distance의 정의에 어긋납니다. 따라서 이 범위의 오류는 모두 찾아낼 수 있습니다.

반대로 $d_{\min}\le t$라고 합시다. 가장 가까운 두 codeword를 고르고, 서로 다른 위치를 모두 뒤집으면 한쪽이 다른 쪽으로 바뀝니다. 필요한 flip은 $t$번 이하입니다. 받은 값이 다른 정상적인 codeword이므로, codeword인지 검사하는 것만으로는 오류를 알 수 없습니다. 따라서

$$
\begin{gathered}
\text{detect up to }t\text{ flips}\\
\Longleftrightarrow\quad d_{\min}\ge t+1.
\end{gathered}
\tag{10}
$$

### 최대 t개 오류 복구 조건과 minimum distance의 하한 2t + 1
{: id="최대-t개의-오류를-모두-복구하려면-minimum-distance가-2t--1-이상이어야-한다" }

오류를 찾는 것만으로는 복구할 수 없습니다. 원래 어떤 codeword를 보냈는지까지 알아내야 합니다. 한 codeword에서 거리가 $t$ 이하인 모든 word를 모은 집합을 반지름 $t$의 **Hamming ball**이라고 합시다.

서로 다른 두 codeword $u,v$에서 모두 거리가 $t$ 이하인 수신값 $r$이 있다고 가정해 보겠습니다. Triangle inequality에 따라

$$
\begin{aligned}
d_H(u,v)&\le d_H(u,r)+d_H(r,v)\\
&\le2t.
\end{aligned}
\tag{11}
$$

$d_{\min}>2t$라면 이 부등식은 성립할 수 없습니다. 따라서 서로 다른 codeword를 중심으로 한 ball은 겹치지 않습니다. 실제 오류가 최대 $t$개라면, 보낸 codeword는 수신값에서 거리가 $t$ 이하이므로 반드시 후보에 들어갑니다. Ball이 겹치지 않으므로 같은 조건을 만족하는 다른 codeword는 없습니다. 즉, 후보가 하나는 존재하고 둘 이상일 수는 없습니다. 수신자는 이 유일한 codeword를 고르면 됩니다.

반대로 두 codeword가 $d\le2t$개 위치에서 다르다고 합시다. 두 codeword의 bit가 같은 위치는 그대로 두고, 다른 위치 중 대략 절반은 한쪽 codeword에서, 나머지는 다른 쪽에서 골라 $r$을 만들 수 있습니다. $r$에서 두 codeword까지의 거리는 각각 $\lfloor d/2\rfloor$와 $\lceil d/2\rceil$이며, 둘 다 $t$ 이하입니다. 두 기호는 각각 정수로 내림과 올림을 뜻합니다. 예를 들어 $d=3$이면 두 거리는 1과 2입니다. 두 codeword 모두 최대 $t$번의 flip으로 $r$이 될 수 있으므로, 어떤 decoder를 쓰더라도 항상 둘을 구분할 수는 없습니다. 따라서

$$
\begin{gathered}
\text{correct up to }t\text{ flips}\\
\Longleftrightarrow\quad d_{\min}\ge2t+1.
\end{gathered}
\tag{12}
$$

식 (12)는 **이 범위의 오류를 모두 고칠 수 있는 decoder가 존재한다**는 뜻입니다. 모든 decoding 알고리즘이 이 성능을 보장하지는 않습니다. 예를 들어 받은 값에서 거리가 $t$ 이하인 유일한 codeword를 찾아 반환하고, 그런 codeword가 없을 때는 복구 실패를 알리는 방식으로 구현할 수 있습니다.

앞의 두 code를 비교해 보겠습니다. 세 bit repetition code는 $d_{\min}=3$입니다. `000`과 `111`이 세 위치에서 다르므로 한 bit가 뒤집혀도 원래 어느 codeword였는지 구별할 수 있습니다. 반면 parity bit 하나를 붙인 code는 $d_{\min}=2$입니다. 한 bit만 뒤집히면 오류를 찾지만, 어느 위치를 고쳐야 하는지는 알 수 없습니다. 서로 다른 두 bit를 뒤집으면 다른 정상적인 codeword가 됩니다.

<figure class="ecc-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-05-error-correcting-codes/fig-02-distance-mobile.svg' %}" width="480" height="595">
<img src="/assets/img/posts/2026-11-05-error-correcting-codes/fig-02-distance.svg" width="960" height="650" alt="세 bit로 만들 수 있는 여덟 word를 cube의 꼭짓점에 놓았습니다. 000에서 거리가 1 이하인 word와 111에서 거리가 1 이하인 word는 서로 겹치지 않습니다.">
</picture>
<figcaption markdown="span">그림 1. Edge 하나를 따라가면 bit 하나가 바뀝니다. `000`에서 거리가 1 이하인 word와 `111`에서 거리가 1 이하인 word는 서로 겹치지 않습니다. 하지만 두 bit까지 뒤집힐 수 있다면, 일부 수신값은 두 codeword 중 어느 쪽에서도 나올 수 있습니다.</figcaption>
</figure>

Repetition codeword는 `000`과 `111`로 고정하고, 받은 word를 `001`로 정해 보세요. 한 bit 오류까지 고치려는 목표에서는 거리 1 이내의 후보가 `000`뿐입니다. 같은 code로 두 bit 오류까지 고치려고 하면 `111`도 후보가 됩니다. 1번과 2번 bit가 뒤집히면 `001`이 되기 때문입니다. 이 code는 첫 번째 목표는 달성하지만 두 번째 목표는 달성할 수 없습니다. Interactive 예시에서 $t$를 바꾸며, 복구하려는 오류 범위를 넓힐 때 원본 후보가 어떻게 달라지는지 확인해 보세요.

{% include interactive/article-lab.html id="ecc-distance" %}

<details markdown="1">
<summary>Bit 문자열에서도 triangle inequality가 성립하는 이유</summary>

$u$와 $v$의 값이 다른 위치에서는 $r$이 두 값과 동시에 같을 수 없습니다. 따라서 그 위치는 $d_H(u,r)+d_H(r,v)$에서 적어도 한 번은 셉니다. 이를 모든 위치에 대해 더하면 식 (11)을 얻습니다. Euclidean geometry나 제곱근 없이도 bit가 다른 위치를 세는 것만으로 증명할 수 있습니다.

</details>

## 5. 한 bit 오류를 찾는 데 필요한 check bit 수
{: id="5-오류-위치-하나를-찾으려면-check-bit가-몇-개-필요할까" }

네 bit message에서 한 bit 오류까지 복구한다는 원래 목표로 돌아가겠습니다. Repetition은 열두 bit로 이 목표를 달성합니다. Parity bit 하나를 붙이면 다섯 bit만 보내면 되지만, 오류 위치는 찾지 못합니다. 여러 check를 message 전체에 걸쳐 사용하면, 각 bit를 세 번씩 반복하지 않고도 오류 위치를 찾을 수 있을까요?

Check bit까지 합쳐 한 block이 $n$ bit라고 합시다. 정상적인 codeword는 모두 check를 통과하도록 만듭니다. 그리고 check 결과만으로 오류가 없는 경우 하나와, $n$개 위치 각각에서 bit 하나가 뒤집힌 경우를 구분하려 합니다. 이렇게 구분할 경우가 총 $n+1$가지입니다. 이는 message의 가짓수가 아니라 **오류가 없는 경우와 오류 위치의 가짓수**입니다. 어떤 message를 보냈든 같은 방식으로 구별할 수 있어야 합니다.

Binary check가 $a$개이면 결과 pattern은 최대 $2^a$개입니다. 따라서

$$
2^a\ge n+1.
\tag{13}
$$

Check bit도 같은 channel을 지나므로 뒤집힐 수 있습니다. 따라서 check bit에 생긴 오류도 복구 대상에 포함해야 합니다.

Message bit가 네 개이고 check bit가 $a$개라면 전체 길이는 $n=4+a$입니다. Check bit가 두 개면 block은 여섯 bit입니다. 구분할 경우는 일곱 가지인데 check 결과는 네 가지뿐이므로 부족합니다. 적어도 check bit가 세 개는 있어야 합니다.

Message bit 네 개에 check bit 세 개를 붙이면 $n=7$이고 $2^3=8=n+1$입니다. 구분해야 할 경우의 수와 가능한 check 결과의 수가 정확히 맞습니다. 이제 각 위치의 오류가 서로 다른 결과를 내도록 check를 설계해야 합니다.

Check를 어떻게 만들지 정하지 않아도 codeword 수만으로 같은 한계를 구할 수 있습니다. Codeword가 $M$개라면, 각 codeword를 중심으로 반지름 1인 ball을 그립니다. Ball 하나에는 중심 codeword와 한 bit만 다른 word들을 합쳐 $1+n$개의 word가 들어 있습니다. 이 ball들이 겹치지 않으면서 가능한 수신값 $2^n$개 안에 모두 들어가야 하므로

$$
M(1+n)\le2^n.
\tag{14}
$$

네 bit로 만들 수 있는 모든 message를 표현하려면 $M=2^4=16$입니다. $n=6$이면 message 하나당 오류가 없는 수신값 하나와 한 bit 오류가 난 수신값 여섯 개를 구별해야 합니다. 열여섯 message를 모두 구별하려면 이 $16\cdot7=112$개 수신값이 서로 달라야 하지만, 여섯 bit로 만들 수 있는 값은 64개뿐입니다. 반드시 겹치는 경우가 생기므로 모든 single-bit 오류를 고칠 수는 없습니다. $n=7$에서는 $16\cdot8=128=2^7$입니다. Hamming code는 이 한계를 달성합니다. [Hamming, 1950][hamming]

<details markdown="1">
<summary>일반적인 Hamming bound와 erasure의 차이</summary>

반지름 $t$인 ball에는 $\sum_{j=0}^t\binom nj$개의 word가 들어 있습니다. Weight가 $j$인 error vector는 $n$개 위치 중 뒤집힐 $j$개를 고르면 정해집니다. 따라서 원래 codeword를 하나로 정해 복구하려면

$$
M\sum_{j=0}^{t}\binom nj\le2^n.
\tag{15}
$$

이 식은 **necessary condition**입니다. 반드시 만족해야 하지만, 식을 만족한다는 이유만으로 그 크기의 code를 항상 만들 수 있는 것은 아닙니다.

**Erasure**는 flip과 다릅니다. `01?0`처럼 수신자가 **어느 위치의 값을 모르는지**는 아는 경우입니다. 먼저 `?`로 표시한 위치만 지워졌고, 나머지 bit는 모두 정확한 경우를 생각해 보겠습니다. Codeword가 `000`과 `111`인 repetition code에서 `0??`를 받았다면 원본은 `000`입니다. 지워진 위치를 알고 있으므로 두 bit가 없어도 남은 0 하나로 구별할 수 있습니다.

일반적으로 값을 모르는 위치가 최대 $v<d_{\min}$개라면, 서로 다른 두 codeword가 나머지 위치에서 모두 같을 수 없습니다. 같다면 둘은 최대 $v$개 위치에서만 다르다는 뜻이므로 minimum distance의 정의에 어긋납니다. 따라서 erasure는 최대 $d_{\min}-1$개까지 복구할 수 있습니다.

이제 값이 남아 있는 위치에서도 최대 $t$개의 bit가 뒤집힐 수 있다고 합시다. 서로 다른 두 codeword가 같은 수신값을 설명할 수 있다면, 두 codeword는 값이 남아 있는 위치에서 최대 $2t$개, 지워진 위치에서 최대 $v$개가 다를 수 있습니다. 둘 사이의 전체 거리는 최대 $2t+v$입니다. 따라서 $2t+v<d_{\min}$이면 두 후보가 생길 수 없으므로 원본을 복구할 수 있습니다. Flip 하나를 고칠 때는 거리 2만큼, 위치를 아는 erasure 하나를 고칠 때는 거리 1만큼의 여유가 필요한 이유입니다.

</details>

## 6. 위치 번호의 binary 표현으로 check 만들기
{: id="6-위치-번호의-이진-표현으로-check를-만든다" }

전체 bit의 parity를 여러 번 검사해 볼까요? 어느 위치에서든 bit 하나가 뒤집히면 모든 check에서 똑같이 오류를 보고합니다. 검사를 반복해도 위치는 알 수 없지요. 어떤 두 위치의 오류를 구별하려면 적어도 한 check에서는 둘 중 한쪽만 검사해야 합니다. Bit 하나가 뒤집히면 그 bit를 포함한 check의 결과만 바뀌니까요.

세 check의 결과를 위치 번호의 binary 표현과 같게 만들면, 그 결과에서 뒤집힌 위치를 바로 읽을 수 있습니다. 0은 오류가 없는 경우에 쓰고, 1부터 7까지를 일곱 위치의 오류에 대응시키는 것입니다. 각 bit의 위치에 1부터 7까지 번호를 붙입니다. Check bit는 1, 2, 4번에, message bit 네 개는 나머지 위치에 놓습니다.

$$
c=(p_1,p_2,d_1,p_4,d_2,d_3,d_4)^T.
\tag{16}
$$

위 첨자 $T$는 transpose를 뜻합니다. 식에서는 가로로 나열했지만 실제로는 column vector입니다. $p_4$의 4는 네 번째 check bit가 아니라 **4번 위치의 check bit**를 뜻합니다.

위치 번호를 binary로 썼을 때 1의 자리가 1인 위치들을 첫 번째 check에 넣습니다. 두 번째 check는 2의 자리, 세 번째 check는 4의 자리가 1인 위치들을 사용합니다. 세 check의 결과를 각각 $s_1,s_2,s_4$라고 씁니다. 아래 첨자는 첫 번째, 두 번째, 네 번째 check라는 뜻이 아니라, binary의 자릿값 1, 2, 4를 뜻합니다. 전송할 codeword에서는 세 check의 결과가 모두 0이 되도록 합니다.

| Check | 검사할 위치 | XOR 결과 |
| :--- | :--- | :---: |
| $s_1$ | 1, 3, 5, 7 | 0 |
| $s_2$ | 2, 3, 6, 7 | 0 |
| $s_4$ | 4, 5, 6, 7 | 0 |
{: .ecc-checks-table }

5의 binary 표현 `101`은 $1\cdot4+0\cdot2+1\cdot1=5$라는 뜻입니다. 따라서 5번 bit는 check 1과 4에 들어가고 check 2에는 들어가지 않습니다. 3번 bit는 check 1과 2에 들어갑니다. 이렇게 하면 어느 위치든 적어도 하나의 check에 들어가며, 위치마다 check의 조합도 달라집니다. 앞서 요구한 조건을 만족하는 것입니다.

1, 2, 4를 binary로 쓰면 각각 `001`, `010`, `100`입니다. 따라서 이 세 위치는 각각 check 하나에만 들어갑니다. 여기에 parity bit를 놓으면 다른 두 check의 결과를 바꾸지 않으면서, 해당 check의 XOR 결과가 0이 되도록 값을 정할 수 있습니다.

예를 들어 첫 check의 조건은 $p_1+d_1+d_2+d_4=0$입니다. Message bit에 해당하는 항을 반대편으로 옮겨도 modulo 2에서는 덧셈과 뺄셈이 같으므로 부호를 바꿀 필요가 없습니다. 같은 방식으로 parity bit를 각각 구하면

$$
\begin{aligned}
p_1&=d_1+d_2+d_4,\\
p_2&=d_1+d_3+d_4,\\
p_4&=d_2+d_3+d_4.
\end{aligned}
\tag{17}
$$

Parity 식의 덧셈은 modulo 2입니다. 3, 5, 6, 7번 위치에 넣을 네 message bit는 자유롭게 고를 수 있습니다. 이 네 값이 정해지면 나머지 세 parity bit는 식 (17)에 따라 정해집니다. 세 parity bit를 따로 골라서 새로운 message 정보를 더 넣는 것은 아닙니다.

Message가 $m=(1,0,1,1)^T$이면 $p_1=0$, $p_2=1$, $p_4=0$이므로 codeword는 `0110011`입니다.

이처럼 정해진 위치에서 원래 message bit를 그대로 읽을 수 있는 code를 **systematic code**라고 합니다. Message bit를 한곳에 모을 필요는 없습니다. Check bit와 사이사이에 섞여 있어도 원래 값이 그대로 들어 있으면 됩니다. 여기서는 이 배치가 편리하지만, block code나 rate를 정의할 때부터 원래 bit가 그대로 보여야 하는 것은 아닙니다. 위치 번호로 check를 정하는 이 방법이 표준적인 Hamming construction입니다. [MIT 6.02, §6.4][mit]

코드에서 `as_bits`는 입력의 길이와 값을 검사하고, 문자열이나 sequence를 정수 bit로 이루어진 tuple로 바꿉니다. Encoding 계산은 `encode_hamming`의 세 XOR 식이며, 마지막에는 식 (16)의 순서로 bit를 배치합니다.

```python
def as_bits(values, length):
    """Validate a bit sequence; strings such as '1011' are accepted."""
    values = tuple(values)
    if len(values) != length or any(
        not ((type(x) is int and x in (0, 1))
             or (type(x) is str and x in ("0", "1"))) for x in values
    ):
        raise ValueError(f"Expected {length} bits")
    return tuple(int(x) for x in values)

def encode_hamming(message):
    d1, d2, d3, d4 = as_bits(message, 4)
    # Each parity bit makes one overlapping check sum to zero.
    p1 = d1 ^ d2 ^ d4
    p2 = d1 ^ d3 ^ d4
    p4 = d2 ^ d3 ^ d4
    return (p1, p2, d1, p4, d2, d3, d4)

assert encode_hamming("1011") == (0, 1, 1, 0, 0, 1, 1)
```

## 7. Parity-check matrix로 검사 조건 묶기
{: id="7-parity-check-matrix로-조건을-한꺼번에-쓴다" }

앞서 정한 세 check 식을 matrix 방정식 하나로 묶을 수 있습니다. 표현만 달라질 뿐 encoding 규칙은 그대로입니다.

$$
\begin{gathered}
H=\begin{pmatrix}
1&0&1&0&1&0&1\\
0&1&1&0&0&1&1\\
0&0&0&1&1&1&1
\end{pmatrix},\\
Hc=0.
\end{gathered}
\tag{18}
$$

$H$를 **parity-check matrix**라고 합니다. $i$행 $j$열이 1이면 $i$번째 check에 $j$번 bit가 들어간다는 뜻입니다. $H$를 곱하면 각 행에서 지정한 bit들을 XOR합니다. **행을 보면 어떤 bit를 함께 검사하는지, 열을 보면 그 위치의 오류가 어떤 check에 영향을 주는지 알 수 있습니다.**

이 code에서는 세 check를 모두 통과하는 일곱 bit string을 codeword로 정합니다. 이 조건이 바로 $Hc=0$이므로, codeword를 모두 모은 집합은 $H$의 **kernel**, 또는 **null space**입니다.

$$
\begin{aligned}
C&=\ker H\\
&=\lbrace c\in\mathbb F_2^7:Hc=0\rbrace.
\end{aligned}
\tag{19}
$$

여기서 $\mathbb F_2^7$은 가능한 모든 일곱 bit column vector의 집합입니다. Kernel은 matrix를 곱했을 때 zero vector가 되는 모든 입력을 말합니다. Matrix 곱셈은 linear map이므로 두 codeword를 더해도 codeword입니다. $H(u+v)=Hu+Hv=0$이기 때문입니다. 이처럼 vector space를 이루는 codebook을 **linear code**라고 합니다. [MIT MAS 160/510 강의 자료][matrix-notes]

$H$의 1, 2, 4번 열을 모으면 $3\times3$ identity matrix입니다. 따라서 세 행은 linearly independent하고 $\operatorname{rank}H=3$입니다. Rank-nullity 관계를 적용하면

$$
\begin{gathered}
\dim C=7-3=4,\\
|C|=2^4=16.
\end{gathered}
\tag{20}
$$

$\lvert C\rvert$는 $C$에 들어 있는 codeword의 개수입니다. 자유롭게 고르는 네 좌표는 3, 5, 6, 7번 위치의 message bit이고, 나머지 세 bit는 check 조건으로 정해집니다. 각 message bit에 0 또는 1을 넣을 수 있으므로 codeword는 열여섯 개입니다. 앞서 message를 직접 세어 얻은 결과와 같습니다. Dimension이 4라고 해도, 실수에서처럼 vector가 무한히 많은 것은 아닙니다.

Encoder의 각 출력 bit는 정해진 message bit들을 XOR한 값이므로, encoder도 linear map으로 쓸 수 있습니다. 네 message bit를 column vector $m=(d_1,d_2,d_3,d_4)^T$로 나타냅니다. **Generator matrix**의 각 행을 보면 출력 bit 하나를 계산할 때 어떤 입력 bit들을 더해야 하는지 알 수 있습니다. 예를 들어 행 $(1,1,0,1)$은 $p_1=d_1+d_2+d_4$를 계산하고, 행 $(1,0,0,0)$은 $d_1$을 그대로 복사합니다. Message를 **column vector**로 놓았으므로 입력 네 bit를 출력 일곱 bit로 바꾸는 matrix의 크기는 $7\times4$입니다.

$$
\begin{gathered}
G=\begin{pmatrix}
1&1&0&1\\
1&0&1&1\\
1&0&0&0\\
0&1&1&1\\
0&1&0&0\\
0&0&1&0\\
0&0&0&1
\end{pmatrix},\\
c=Gm.
\end{gathered}
\tag{21}
$$

$G$의 각 열은 standard basis인 message `1000`, `0100`, `0010`, `0001`을 각각 encoding한 결과입니다. 각 행은 식 (17)의 parity 식을 계산하거나 message bit를 그대로 복사합니다. Matrix 크기를 보면 역할도 분명합니다. $7\times4$인 $G$는 네 좌표를 일곱 좌표로 바꾸고, $3\times7$인 $H$는 그렇게 만든 일곱 좌표를 검사합니다.

Message가 `1011`이면 $m$의 첫 번째, 세 번째, 네 번째 성분이 1입니다. 따라서 $Gm$은 $G$의 해당 세 열을 XOR한 값입니다. 결과는 앞의 `encode_hamming` 함수와 같은 `0110011`입니다. Matrix 곱셈과 Python 함수가 같은 encoding을 계산한다는 것을 확인할 수 있습니다.

<details markdown="1">
<summary>G와 H가 정확히 같은 열여섯 codeword를 나타내는 이유</summary>

각 check 식에 따라 $HG=0$이므로 $G$로 만든 모든 vector는 $\ker H$에 들어갑니다. $G$의 3, 5, 6, 7번 행을 모으면 identity matrix입니다. 따라서 서로 다른 message는 서로 다른 codeword로 바뀌며, $G$의 rank는 4입니다. $G$의 **image**는 message를 바꾸어 가며 만들 수 있는 모든 출력 $Gm$을 모은 집합이며, $G$의 column space라고도 합니다. 이 집합은 $H$의 4차원 kernel에 포함된 4차원 subspace이므로 두 공간은 같습니다.

Message를 row vector로 놓는 교재도 있습니다. 그 경우에는 앞의 $G$를 transpose한 $4\times7$ generator matrix를 쓰고, $c=mG$로 표현합니다. 둘 다 같은 encoding입니다. 다만 하나의 계산 안에서는 row vector와 column vector를 사용하는 규칙을 섞으면 안 됩니다.

</details>

## 8. Syndrome으로 오류 위치 찾기
{: id="8-syndrome으로-오류-위치를-찾는다" }

수신자는 원래 codeword $c$를 모르므로, 받은 값 $r$에 $H$를 곱합니다. 이 결과를 **syndrome** $s$라고 합니다.

$$
\begin{aligned}
s&=Hr\\
 &=H(c+e)\\
 &=Hc+He=He.
\end{aligned}
\tag{22}
$$

$Hc=0$이므로 원래 codeword에 해당하는 항은 계산에서 사라집니다. 어떤 codeword를 보냈든 이 조건은 같으므로, syndrome은 error vector에 의해서만 정해집니다. 그렇다고 세 bit짜리 syndrome으로 일곱 성분의 error vector를 아무 조건 없이 알아낼 수 있는 것은 아닙니다. 서로 다른 error vector가 같은 syndrome을 만들 수도 있습니다.

**한 bit 오류 복구 목표를 증명하려면** $e$의 여덟 가지 경우를 확인하면 됩니다. 오류가 없는 zero vector 하나와, 성분 하나만 1인 일곱 vector입니다. 다른 오류도 생길 수 있지만, 지금 복구를 보장하려는 범위에는 포함되지 않습니다. 세 방정식으로 미지수 일곱 개를 자유롭게 푸는 것이 아니라, 이 여덟 경우가 서로 다른 세 bit짜리 결과를 내는지 확인하는 문제입니다.

$j$번 bit만 뒤집혔다면 $e$의 $j$번째 성분만 1이고 나머지는 0입니다. 이 single-error vector를 $e_j$라고 씁니다. 예를 들어 $e_5=(0,0,0,0,1,0,0)^T$입니다. $e_j$에 $H$를 곱하면 $H$의 $j$번째 열만 남습니다.

$$
s=h_j,
\tag{23}
$$

$h_j$는 $H$의 $j$번째 열입니다. 일곱 열은 모두 서로 다르고 그중에 zero vector는 없습니다. 따라서 한 bit 오류 일곱 가지는 모두 다른 syndrome을 만들고, 오류가 없을 때의 zero vector와도 구별됩니다. **실제로 오류가 없거나 한 bit만 뒤집혔다면** syndrome에서 $e$를 유일하게 결정할 수 있습니다. 이 범위를 벗어나면 서로 다른 error vector가 같은 syndrome을 만들 수 있습니다. [MIT MAS 160/510 강의 자료][matrix-notes]

<figure class="ecc-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-05-error-correcting-codes/fig-03-parity-checks-mobile.svg' %}" width="480" height="725">
<img src="/assets/img/posts/2026-11-05-error-correcting-codes/fig-03-parity-checks.svg" width="960" height="585" alt="Bit 위치마다 서로 다른 parity check 조합을 사용합니다. 5번 bit는 check 1과 4에 들어갑니다.">
</picture>
<figcaption markdown="span">그림 2. Bit 하나가 뒤집히면 그 bit를 검사하는 check의 결과만 바뀝니다. 따라서 5번 bit가 뒤집히면 syndrome은 (1, 0, 1)입니다.</figcaption>
</figure>

Message `1011`을 codeword `0110011`로 바꾸어 보내고, decoder를 시험하기 위해 5번 bit를 뒤집어 보겠습니다. 받은 값은 `0110111`입니다. 세 check를 계산하면

$$
\begin{aligned}
s_1&=0+1+1+1=1,\\
s_2&=1+1+1+1=0,\\
s_4&=0+1+1+1=1.
\end{aligned}
\tag{24}
$$

Syndrome의 성분을 $(s_1,s_2,s_4)$ 순서의 tuple로 적습니다. 성분들은 bit이지만, 이를 위치 번호로 바꿀 때는 **modulo 2가 아니라 보통의 정수 연산**을 씁니다. Binary 자릿값에 맞춰 더하면

$$
j=s_1+2s_2+4s_4.
\tag{25}
$$

결과는 $j=1+2\cdot0+4\cdot1=5$입니다. 이 값을 다시 modulo 2로 줄이지 않습니다. Tuple의 순서는 보통 binary 수를 적는 순서와 다르다는 점에 주의하세요. $j$를 binary로 쓸 때는 높은 자리부터 $s_4s_2s_1$ 순서로 적습니다. 예를 들어 syndrome $(1,1,0)$은 3번 위치를 뜻하지만, 3을 binary로 쓰면 `011`입니다.

5번 bit를 다시 뒤집으면 `0110011`이 됩니다. Message bit가 있는 3, 5, 6, 7번 위치를 읽으면 원래 message `1011`을 얻습니다.

<figure class="ecc-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-05-error-correcting-codes/fig-01-channel-mobile.svg' %}" width="480" height="820">
<img src="/assets/img/posts/2026-11-05-error-correcting-codes/fig-01-channel.svg" width="960" height="530" alt="Message 1011을 codeword 0110011로 바꾸어 보냅니다. 5번 bit가 뒤집혀 0110111을 받더라도 check 결과로 오류 위치를 찾아 message를 복구합니다.">
</picture>
<figcaption markdown="span">그림 3. Encoder는 codeword가 세 parity check를 모두 만족하도록 bit를 덧붙입니다. Decoder는 오류가 최대 하나라고 가정하고 check 결과만으로 뒤집힌 위치를 찾습니다. 원본을 별도로 받을 필요는 없습니다.</figcaption>
</figure>

아래 함수는 어떤 수신값이 들어오든 같은 규칙을 적용합니다. 함수 이름 `decode_assuming_one_error`는 복구를 보장하는 조건을 나타냅니다. 함수가 실제 오류 개수를 검사했다는 뜻은 아닙니다. 함수에는 비교할 원본도 전달하지 않습니다.

```python
H = (
    (1, 0, 1, 0, 1, 0, 1),
    (0, 1, 1, 0, 0, 1, 1),
    (0, 0, 0, 1, 1, 1, 1),
)

def syndrome(received):
    r = as_bits(received, 7)
    # A dot product over F2: multiply entries, then reduce the sum mod 2.
    return tuple(sum(a * b for a, b in zip(row, r)) % 2 for row in H)

def decode_assuming_one_error(received):
    r = list(as_bits(received, 7))
    s1, s2, s4 = syndrome(r)
    j = s1 + 2 * s2 + 4 * s4
    if j:
        r[j - 1] ^= 1       # Position labels are 1-based; lists are 0-based.
    # Return information bits, not the parity bits or the entire codeword.
    return tuple(r[i] for i in (2, 4, 5, 6))

assert syndrome("0110111") == (1, 0, 1)
assert decode_assuming_one_error("0110111") == (1, 0, 1, 1)
```

Hamming mode에서 parity bit를 포함한 일곱 위치의 bit를 하나씩 뒤집어 보세요. 이어서 두 bit와 세 bit를 뒤집는 preset도 선택해 보세요. 화면에는 오류를 넣은 위치가 표시되지만 decoder에는 받은 값만 전달됩니다.

먼저 decoder에서 **Hamming (7,4)**를 선택하세요. **Extended (8,4)**는 전체 parity를 검사하는 bit를 하나 더 붙인 mode입니다. 이 차이가 SECDED에서 중요한 역할을 합니다.

{% include interactive/article-lab.html id="ecc-hamming" %}

## 9. Hamming code의 minimum distance가 3인 이유
{: id="9-minimum-distance가-정확히-3임을-증명한다" }

지금까지는 bit 하나가 뒤집혔을 때 어느 위치에서 오류가 났는지 check 결과로 알아냈습니다. 어느 위치에서든 bit 하나가 뒤집히면 고칠 수 있다는 사실을 이번에는 거리로 확인해 봅시다. 가장 가까운 두 codeword 사이의 거리를 구하면 됩니다. 여기서는 모든 쌍을 비교할 수도 있지만, linear code에서는 모든 bit가 0인 codeword를 기준으로 다른 codeword까지의 거리만 재면 됩니다.

Linear code에서 서로 다른 두 codeword $u,v$를 고르면, $c=u+v$도 codeword이며 0이 아닙니다. 식 (8)에 따라 두 codeword 사이의 거리는 이 $c$의 weight와 같습니다. 반대로 0이 아닌 codeword $c$는 codeword 쌍 $c,0$의 합으로 얻을 수 있고, 이 둘 사이의 거리도 $c$의 weight입니다. 따라서 두 codeword 사이의 최소 거리를 찾는 것은 0이 아닌 codeword의 최소 weight를 찾는 것과 같습니다.

$$
d_{\min}=\min_{c\in C,\ c\ne0}w(c).
\tag{26}
$$

모든 codeword 쌍의 거리를 직접 재지 않아도 $H$의 열에서 답을 찾을 수 있습니다.

1. Weight가 1인 vector는 codeword일 수 없습니다. Syndrome이 $H$의 열 하나와 같은데, 모든 열이 zero vector가 아니기 때문입니다.
2. Weight가 2인 vector도 codeword일 수 없습니다. Syndrome은 $H$의 서로 다른 두 열의 합입니다. 이 합이 0이라면 양쪽에 한 열을 더했을 때 두 열이 같다는 결론이 나오므로 모순입니다.
3. Weight가 3인 codeword는 실제로 있습니다. $H$의 1, 2, 3번 열을 더하면 0이므로 `1110000`은 $Hc=0$을 만족합니다.

따라서 $d_{\min}=3$입니다. **$[7,4,3]$**은 길이가 7이고 dimension이 4이며 minimum distance가 3이라는 표기입니다. 이 code로는 모든 single-bit 오류를 고칠 수 있습니다. 또한 받은 word $r$을 고치지 않고 $Hr$만 검사하면, 두 bit가 뒤집힌 경우에도 결과가 0이 아니므로 오류가 있다는 사실을 알 수 있습니다. 하지만 **$Hr\ne0$이라는 결과만으로 한 bit 오류와 두 bit 오류를 구별할 수는 없습니다.** 이 결과를 보고 어느 bit를 바꿀지 정하는 일은 오류를 발견하는 것과 별개의 단계입니다.

열여섯 codeword를 각각 중심으로 한 반지름 1의 ball은 서로 겹치지 않으며, 각각 여덟 word를 포함합니다. 이 ball들이 가능한 일곱 bit word 128개를 빠짐없이 포함하므로, 모든 word는 정확히 하나의 ball에 들어갑니다. 이런 code를 **perfect code**라고 합니다. 따라서 어떤 수신값이 들어오더라도 표준 single-error decoder는 거리 1 이내에서 codeword 하나를 찾습니다. 두 bit가 뒤집혀도 decoder가 볼 때는 한 bit만 고치면 되는 상황과 구별되지 않습니다.

Perfect는 모든 오류를 고친다는 뜻이 아닙니다. 수신값이 원래 보낸 codeword와 두 자리 이상 다르면 반지름 1인 원래의 ball을 벗어납니다. 이 code에서는 ball들이 모든 word를 빠짐없이 덮으므로 수신값은 **반드시 다른 codeword의 ball에 들어갑니다.** Decoder는 그 ball의 중심을 원래 보낸 codeword로 잘못 판단합니다.

## 10. 두 bit 오류를 잘못 고쳐 다른 message가 나오는 이유
{: id="10-두-비트-오류를-고치려다가-다른-메시지를-내놓을-수-있다" }

지금까지는 오류가 없거나 한 bit만 뒤집혔을 때 올바르게 동작한다는 것을 증명했습니다. 같은 decoder에 두 bit 오류가 생긴 값을 넣으면 어떻게 될까요? `0110011`을 보내고 3번과 5번 bit를 뒤집어 보겠습니다. 받은 값은 `0100111`입니다. Error vector가 $e_3+e_5$이므로, linearity에 따라 syndrome은 $H$의 해당 두 열을 더한 값입니다.

$$
s=h_3+h_5=h_6.
\tag{27}
$$

받은 값 $r=$ `0100111`의 syndrome은 $(0,1,1)$입니다. 0이 아니므로 **어떤 bit를 수정하기 전에도 오류가 있다는 사실은 알 수 있습니다.** Single-error decoder는 이를 6번 bit 하나의 오류라고 판단하고, 그 bit를 뒤집어 수정 후보 $c'=$ `0100101`을 만듭니다. 이제 $Hc'=0$이지만, 이 식은 후보가 codeword라는 것만 확인합니다. 실제 송신한 $c=$ `0110011`과 같다는 뜻은 아닙니다. 후보에서 message bit를 읽으면 `0101`이므로 원래 message `1011`과 다릅니다.

수신값만 보면 다른 설명도 가능합니다. `0100101`을 보냈는데 6번 bit 하나만 뒤집혀 `0100111`을 받았을 수도 있지요. 수신자는 이 경우와 실제로 일어난 두 bit 오류를 구분할 수 없습니다. Decoder는 오류가 0개 또는 1개일 때 복구를 보장하는 규칙을 따를 뿐, 오류가 몇 개였는지는 모릅니다. 이번에는 실제 오류가 이 범위를 벗어났고, 복구한 결과도 원본과 달랐습니다.

<figure class="ecc-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-05-error-correcting-codes/fig-04-miscorrection-mobile.svg' %}" width="480" height="890">
<img src="/assets/img/posts/2026-11-05-error-correcting-codes/fig-04-miscorrection.svg" width="960" height="585" alt="Channel에서 3번과 5번 bit가 뒤집히면 받은 값은 다른 codeword에 더 가까워집니다. Decoder가 6번 bit를 뒤집으면 원본이 아닌 다른 codeword가 됩니다.">
</picture>
<figcaption markdown="span">그림 4. 앞의 두 빨간 flip은 channel에서 생긴 오류입니다. 받은 값 `0100111`은 check를 통과하지 못합니다. 마지막으로 decoder가 bit 하나를 더 뒤집습니다. 이렇게 얻은 후보 `0100101`은 모든 check를 통과합니다. 하지만 후보에서 읽은 message는 원본과 다릅니다.</figcaption>
</figure>

이번에는 수신값을 고정하고, 어떤 전송 과정이 그 값을 만들었는지 거꾸로 짚어 보겠습니다.

| 보낸 codeword | 뒤집힌 위치 | 받은 값 |
|---|---|---|
| `0110011` | 3, 5 | `0100111` |
| `0100101` | 6 | `0100111` |
{: .article-example-table }

수신자가 보는 마지막 열은 같습니다. 오류가 최대 한 개라는 조건이 있어야 첫째 줄을 배제할 수 있습니다.

이렇게 잘못 고치는 경우를 **miscorrection**이라고 합니다. Syndrome 계산 자체는 맞습니다. 어떤 check가 실패했는지도 정확히 알려줍니다. 오류가 한 bit에서만 생겼다고 가정한 순간, 잘못된 위치를 고르게 됩니다. 여러 bit가 뒤집혀도 같은 syndrome이 나올 수 있기 때문입니다.

Syndrome이 0이어도 알 수 있는 것은 $r$이 codeword라는 사실뿐입니다. `0110011`의 3, 5, 6번 bit를 뒤집으면 `0100101`이 되고, 모든 check를 통과합니다. 따라서 이 결과는 “오류를 찾지 못했다”는 뜻이지 반드시 “오류가 없다”는 뜻은 아닙니다. 오류가 최대 몇 개 생겼는지 모르는 상태에서는 둘을 같은 말로 쓸 수 없습니다.

```python
def flip_positions(word, *positions):
    result = list(word)
    for j in positions:
        if not 1 <= j <= len(result):
            raise ValueError("Position outside the word")
        result[j - 1] ^= 1
    return tuple(result)

sent = encode_hamming("1011")
two_errors = flip_positions(sent, 3, 5)
assert two_errors == tuple(map(int, "0100111"))
assert syndrome(two_errors) == (0, 1, 1)  # 0 + 2 + 4 = 6
assert decode_assuming_one_error(two_errors) == (0, 1, 0, 1)
assert syndrome(flip_positions(sent, 3, 5, 6)) == (0, 0, 0)
```

## 11. Parity bit를 하나 더 붙여 한 bit 오류와 두 bit 오류 구분하기
{: id="11-parity-bit-하나를-더-붙여-한-비트-오류와-두-비트-오류를-구분한다" }

앞의 예에서는 syndrome이 가리킨 bit를 뒤집었더니 원래와 다른 message가 나왔는데도 모든 검사를 통과했습니다. 같은 검사를 반복해도 이 실수를 잡아낼 수 없습니다. **받은 값을 고치기 전에** 기존의 검사로는 알 수 없던 정보를 하나 더 확인해야 합니다.

이번에는 **bit 하나가 뒤집히면 고치고, 정확히 두 bit가 뒤집히면 잘못 고치는 대신 복구 실패를 알리는 것**을 목표로 삼겠습니다. 두 bit 오류까지 고치려면 4절의 조건에 따라 minimum distance가 적어도 5여야 합니다. 반면 두 경우를 구별하는 데는 전체 parity가 유용합니다. 한 bit가 뒤집히면 전체 parity도 바뀌지만 두 bit가 뒤집히면 그대로이기 때문입니다.

일곱 bit Hamming codeword 뒤에 전체 parity bit $q$를 붙입니다.

$$
\begin{gathered}
q=c_1+c_2+\cdots+c_7,\\
\widetilde c=(c_1,\ldots,c_7,q)^T.
\end{gathered}
\tag{28}
$$

예를 들어 `0110011`은 weight가 4이므로 $q=0$을 붙여 `01100110`을 보냅니다. 반면 message `1000`의 codeword `1110000`은 weight가 3이므로 $q=1$을 붙여 `11100001`을 보냅니다. 이처럼 $q$는 codeword마다 달라지지만, **완성한 여덟 bit의 XOR은 언제나 0**입니다. 수신자는 원래 message를 몰라도 오류가 없다면 전체 XOR이 0이어야 한다는 것을 압니다.

새 minimum distance는 4입니다. 원래 codeword 두 개 사이의 거리를 $d\ge3$이라고 합시다. 둘을 XOR하면 서로 다른 $d$개 위치에만 1이 남으므로, 덧붙이는 두 parity bit의 XOR은 $d\bmod2$입니다. 즉, $d$가 짝수이면 parity bit가 같고 홀수이면 다릅니다. 짝수일 때는 같은 bit를 덧붙여도 거리가 그대로 $d\ge4$입니다. 홀수일 때는 서로 다른 bit를 덧붙이므로 거리가 $d+1\ge4$가 됩니다. 원래 거리가 3인 codeword 쌍도 있으므로, 확장한 뒤 거리가 정확히 4인 쌍도 있습니다. 이렇게 만든 code가 **extended Hamming $[8,4,4]$ code**입니다. Hamming의 원 논문에서도 single-error correction과 double-error detection을 결합하는 방법을 다룹니다. [Hamming, 1950][hamming]

수신자는 앞의 일곱 bit로 syndrome $s$를 계산하고, **받은 여덟 bit 전체**를 XOR해 $z$도 구합니다. 전송할 때 전체 XOR은 0이고, bit 하나가 뒤집힐 때마다 결과가 바뀝니다. 따라서 $z$는 오류 개수가 홀수인지 짝수인지를, $s$는 1-7번에서 어떤 check가 실패했는지를 알려 줍니다. 둘을 함께 쓰면 **오류가 0개, 1개, 2개인 모든 경우**에 다음과 같이 처리할 수 있습니다. 표에서 해석한 오류 개수는 이 범위 안에서 보장됩니다. Check 결과만으로 세 bit 이상의 오류가 불가능하다고 알아낸 것은 아닙니다.

| $s$ | $z$ | 의미와 처리 |
| :---: | :---: | :--- |
| $s=0$ | 0 | 오류가 없습니다. 그대로 둡니다. |
| $s\ne0$ | 1 | 1-7번 중 bit 하나가 뒤집혔습니다. $s$가 가리키는 위치를 고칩니다. |
| $s=0$ | 1 | 8번 bit만 뒤집혔습니다. 전체 parity bit를 고칩니다. |
| $s\ne0$ | 0 | 두 bit가 뒤집혔습니다. 복구 불가를 알리고, message는 반환하지 않습니다. |
{: .ecc-decision-table }

두 bit 오류에서는 왜 마지막 행의 결과가 나올까요? 1-7번 중 서로 다른 두 bit가 뒤집히면 syndrome은 $H$의 서로 다른 두 열의 합이므로 0이 아닙니다. 두 오류 중 하나가 8번에 있다면, 나머지 bit 하나가 뒤집힌 결과만 syndrome에 반영되므로 역시 0이 아닙니다. 어느 경우든 두 bit가 뒤집혔으므로 전체 parity는 짝수인 채로 유지되고, $s$는 0이 아닙니다.

<details markdown="1">
<summary>같은 수신값을 만드는 네 개의 원본</summary>

받은 값 `01001110`에서 거리가 2 이하인 extended codeword를 모두 찾으면 정확히 네 개입니다. 다음 네 전송은 모두 같은 수신값을 만듭니다.

| 보낸 codeword | 뒤집힌 위치 | 원래 message |
| :--- | :--- | :--- |
| `01001011` | 6, 8 | `0101` |
| `11001100` | 1, 7 | `0110` |
| `00011110` | 2, 4 | `0111` |
| `01100110` | 3, 5 | `1011` |
{: .ecc-history-table }

네 codeword 모두 extended encoder로 만들 수 있고, 네 경우 모두 정확히 두 bit가 뒤집혔습니다. 받은 값이 같으므로 check 결과도 $s=(0,1,1)$, $z=0$으로 같습니다. 설령 외부에서 “오류가 최대 두 개”라는 조건을 알려 주더라도 가능한 원본 message가 네 개 남습니다. 따라서 SECDED 규칙은 어느 bit를 되돌릴지 추측하는 대신 오류를 알립니다.

</details>

이 처리 방식을 **SECDED**, 즉 single-error correction, double-error detection이라고 합니다. 한 bit 오류는 고치고, 두 bit 오류는 발견했다고 알리는 방식입니다. 두 bit까지 고치는 방식은 아닙니다. Minimum distance가 4인 code를 **codeword인지 검사하는 용도로만 쓰면** 한 개부터 세 개까지의 모든 bit 오류를 찾을 수 있습니다. 하지만 오류 수정까지 하는 SECDED decoder는 모든 three-bit 오류를 single-bit 오류와 구별할 수 없습니다. 한 bit가 뒤집혀도, 세 bit가 뒤집혀도 전체 parity가 바뀌어 $z=1$이 되기 때문입니다. **Codeword인지 검사해서 찾을 수 있는 오류의 범위와, 오류 수정까지 하는 decoder의 보장 범위는 구분해야 합니다.**

예를 들어 `01100110`을 보낸 뒤 3, 5, 6번 bit가 뒤집히면 수신값은 `01001010`입니다. 앞의 일곱 bit로 구한 syndrome은 0이고, 전체 parity를 검사하면 $z=1$입니다. 그런데 유효한 codeword `01001011`에서 8번 bit 하나만 뒤집혀도 똑같이 `01001010`을 받습니다. 받은 bit만으로는 두 경우를 구별할 수 없습니다. Decoder는 한 bit 오류를 고치는 규칙에 따라 8번 bit를 수정하므로, 세 bit 오류가 생긴 첫 번째 전송에서는 잘못된 message를 내놓습니다.

[Hamming 실습](#lab-ecc-hamming)에서 **Extended (8,4)**를 선택하세요. 5번만 뒤집었을 때, 8번만 뒤집었을 때, 3번과 5번을 함께 뒤집었을 때를 비교해 보세요. 이번에는 세 bit를 뒤집습니다. 오류가 세 개 이상이면 위 표의 규칙으로 잘못 판단할 수 있습니다.

<details markdown="1">
<summary>간단한 SECDED 구현</summary>

```python
def encode_extended(message):
    c = encode_hamming(message)
    return c + (sum(c) % 2,)

def decode_extended(received):
    """Classification is guaranteed for at most two flips in eight bits."""
    r = list(as_bits(received, 8))
    s1, s2, s4 = syndrome(r[:7])
    j = s1 + 2 * s2 + 4 * s4
    z = sum(r) % 2
    if j and not z:
        return None, "detected double error"  # Refuse to guess.
    if z:
        r[(j - 1) if j else 7] ^= 1
        status = "corrected code bit" if j else "corrected overall parity"
    else:
        status = "no error detected"
    return tuple(r[i] for i in (2, 4, 5, 6)), status

extended = encode_extended("1011")
assert extended == tuple(map(int, "01100110"))
assert decode_extended(flip_positions(extended, 5))[0] == (1, 0, 1, 1)
assert decode_extended(flip_positions(extended, 8))[1] == "corrected overall parity"
assert decode_extended(flip_positions(extended, 3, 5))[0] is None
```

</details>

## 12. 정해 둔 오류 범위에서 모든 경우 테스트하기
{: id="12-작은-문제라면-허용한-모든-경우를-검사할-수-있다" }

네 bit로 만들 수 있는 message는 열여섯 개뿐입니다. 각 message에 대해 오류가 없는 경우와, 일곱 위치 각각에서 bit 하나가 뒤집힌 경우를 모두 테스트합니다. 총 $16(1+7)=128$가지입니다. 일부를 무작위로 골라 확인하는 대신, 정해 둔 입력과 오류 조건에 해당하는 모든 경우를 확인할 수 있습니다.

코드에서 `product((0, 1), repeat=4)`는 네 bit message tuple 열여섯 개를 전부 만들고, `combinations(codebook, 2)`는 서로 다른 codeword 쌍을 중복 없이 만듭니다. 빈 tuple `()`은 뒤집을 위치가 없는 경우이고, `(j,)`는 $j$번 한 곳만 뒤집는 경우입니다. `assert`는 조건이 틀리면 테스트를 중단합니다.

```python
from itertools import product, combinations

messages = list(product((0, 1), repeat=4))
codebook = [encode_hamming(m) for m in messages]
assert len(set(codebook)) == 16
assert all(syndrome(c) == (0, 0, 0) for c in codebook)

def distance(a, b):
    return sum(x != y for x, y in zip(a, b))

assert min(distance(a, b) for a, b in combinations(codebook, 2)) == 3

tested = 0
for m in messages:
    c = encode_hamming(m)
    for positions in [()] + [(j,) for j in range(1, 8)]:
        r = flip_positions(c, *positions)
        assert decode_assuming_one_error(r) == m
        tested += 1
assert tested == 128
print("Verified:", tested, "clean or single-flip cases")
```

SECDED에서는 여덟 위치 중 0개, 1개, 2개를 뒤집는 모든 경우를 검사하면 됩니다. $16(1+8+\binom82)=592$가지입니다. [다운로드용 구현과 실행 예제]({{ site.baseurl }}/assets/code/error-correcting-codes.py)도 같은 bit 배치와 matrix를 사용합니다. 이 구현은 “한 bit 오류라고 가정하고 수정을 시도했다”는 것과 “원래 message를 반드시 복구한다”는 것을 구분합니다. 저장소의 테스트에는 Hamming code의 two-bit 오류 336가지도 포함되어 있습니다. 표준 single-error decoder는 이 모든 경우를 잘못 수정합니다.

이 테스트로 정해 둔 모든 입력과 error pattern에서 구현이 맞는지 확인할 수 있습니다. 다만 왜 이 code가 오류를 고치는지, 더 긴 code에서도 무엇이 성립하는지는 distance와 syndrome에 대한 증명으로 설명해야 합니다. 테스트가 그 증명을 대신하지는 않습니다.

## 13. 연습문제: 수신값으로 알아낼 수 있는 정보
{: id="13-연습문제-수신자는-무엇을-알-수-있을까" }

### A. 두 번 반복하는 것만으로 부족한 이유
{: id="a-두-번-반복하는-것만으로는-왜-부족할까" }

0을 `00`으로, 1을 `11`로 encoding합니다. 이 문제에서는 전송 중 최대 한 bit만 바뀌었다는 조건을 주며, 받은 값은 `01`입니다. 원래 보낸 codeword로 가능한 값을 모두 적어 보세요. 0과 1의 개수가 같을 때 항상 한쪽을 고르는 규칙을 정하면, 어느 message를 보냈더라도 항상 맞힐 수 있을까요?

<details markdown="1">
<summary>풀이</summary>

`00`과 `11` 모두 가능합니다. `00`의 2번 bit가 뒤집혔을 수도, `11`의 1번 bit가 뒤집혔을 수도 있습니다. 항상 0을 고르면 두 번째 경우에 틀리고, 항상 1을 고르면 첫 번째 경우에 틀립니다. Minimum distance가 2라서 한 bit 오류를 복구하는 데 필요한 3보다 작습니다. 같은 수일 때 어느 쪽을 고를지 정해도, 원래 무엇을 보냈는지 알 수 있는 정보가 늘어나지는 않습니다.

</details>

### B. Syndrome의 순서를 지켜 오류 찾기
{: id="b-syndrome의-순서를-지켜-오류를-찾아보자" }

받은 값이 `0010011`입니다. 최대 한 bit가 뒤집혔다고 가정하고, $(s_1,s_2,s_4)$를 계산해 오류 위치와 원래 message의 네 bit를 구해 보세요. 앞의 예제와 눈으로 비교하기보다 그림 2의 parity check를 사용합니다.

<details markdown="1">
<summary>풀이</summary>

Syndrome은 $(0,1,0)$이므로 $j=2$입니다. 2번 bit를 뒤집으면 `0110011`이 되고, message bit가 있는 3, 5, 6, 7번 위치를 읽으면 `1011`을 얻습니다. Parity bit에 생긴 오류도 같은 규칙으로 고칠 수 있습니다.

</details>

### C. 정상적인 codeword와 올바른 복구의 차이
{: id="c-정상적인-codeword가-나왔으면-복구도-성공한-걸까" }

그림 4에서는 decoder가 `0100111`의 bit 하나를 뒤집어 `0100101`을 만들었습니다. 결과는 모든 check를 통과합니다. 이것만으로 원래 message를 복구했다고 판단해도 될까요? 한 bit 오류 복구를 보장하는 조건을 적고, 그림의 전송이 그 조건을 만족하는지 설명해 보세요.

<details markdown="1">
<summary>풀이</summary>

앞에서 증명한 복구 조건은 channel에서 뒤집힌 bit가 최대 하나일 때 성립합니다. 후보가 check를 통과해도 알 수 있는 것은 codeword라는 사실뿐입니다. 그림에서는 두 bit가 뒤집혔으므로 복구 조건을 적용할 수 없고, 실제 결과도 원본과 다릅니다. 같은 세 parity check로는 “오류가 최대 하나”라는 가정까지 확인할 수 없습니다.

</details>

### D. SECDED가 수정을 거부하는 이유
{: id="d-secded는-왜-수정을-거부할까" }

Extended mode에서 `01100110`을 보냈는데 3번과 5번 bit가 뒤집혔습니다. $s$와 $z$는 각각 얼마인가요? Hamming mode에서처럼 syndrome이 가리키는 위치를 수정하면 왜 안 될까요?

<details markdown="1">
<summary>풀이</summary>

$s=(0,1,1)$이고 $z=0$입니다. 한 bit 오류라고 해석하면 syndrome은 6번 위치를 가리킵니다. 하지만 전체 parity가 짝수이므로 정확히 한 bit가 뒤집힌 경우는 아닙니다. 오류가 최대 두 개라는 가정 아래에서는 두 bit가 뒤집힌 경우만 남습니다. SECDED는 이를 발견하면 수정을 시도하지 않고 message도 반환하지 않습니다.

</details>

아래 퀴즈에서는 **정확히 한 bit가 뒤집혔다**고 가정합니다. 오류 위치를 찾아 원래 message를 복구해 보세요. 막히면 정답을 확인하기 전에 parity check 힌트를 열어 보세요. 오류가 하나라는 것은 문제에서 주어진 조건입니다. Syndrome이 0이 아니라는 사실만으로는 오류 개수까지 알 수 없습니다.

{% include interactive/article-lab.html id="ecc-quiz" %}

## 14. Coding exercise: 열여섯 codeword를 나열하지 않고 복구하기

`decode_single(received)`를 구현합니다. 입력은 $(p_1,p_2,d_1,p_4,d_2,d_3,d_4)$ 순서의 일곱 bit tuple입니다. 앞의 encoder가 만든 codeword에서 **최대 한 bit가 뒤집혔습니다.** 원래 message의 네 bit를 tuple로 반환하면 됩니다. 오류가 없는 block도 처리해야 합니다.

세 parity check를 직접 계산해도 되고, 위치 번호를 XOR하는 방법을 써도 됩니다. 열여섯 codeword를 전부 나열해 비교하지 마세요. 이 code의 길이는 일곱으로 고정되어 있습니다. 받은 bit를 한 번씩 확인하고 일정한 크기의 추가 공간만 사용하면 풀 수 있습니다.

```python
def decode_single(received):
    # Exercise starter. Preserve the original input.
    # 1. Find the syndrome's position label.
    # 2. Correct one bit if the label is nonzero.
    # 3. Extract positions 3, 5, 6, and 7.
    raise NotImplementedError("Complete the decoder")
```

함수를 완성했으면 아래 `check_decoder`에 전달해 보세요. Parity bit에 생긴 오류까지 포함해 128가지 경우를 모두 검사합니다.

```python
def check_decoder(candidate):
    total = 0
    for m in product((0, 1), repeat=4):
        c = encode_hamming(m)
        for positions in [()] + [(j,) for j in range(1, 8)]:
            r = flip_positions(c, *positions)
            before = tuple(r)
            assert candidate(r) == m, (m, positions, r)
            assert r == before, "Do not mutate the input"
            total += 1
    return total

# After filling in the starter:
# assert check_decoder(decode_single) == 128
```

<details markdown="1">
<summary>힌트: 값이 1인 bit의 위치 번호를 XOR하기</summary>

Syndrome은 받은 bit 중 값이 1인 위치에 해당하는 $H$의 열들을 더한 것입니다. $j$번째 열에는 위치 번호 $j$를 세 bit로 표현한 값이 들어 있습니다. 따라서 이 열들을 $\mathbb F_2$에서 더하는 것은 위치 번호를 정수로 놓고 **bitwise XOR**하는 것과 같습니다. Python의 `label ^= j`는 binary 표현의 세 자리를 한꺼번에 XOR합니다. 위치 번호를 보통 덧셈으로 더하는 것이 아닙니다.

</details>

<details markdown="1">
<summary>예시 풀이와 증명</summary>

```python
def decode_single_reference(received):
    r = list(as_bits(received, 7))
    label = 0
    for j, bit in enumerate(r, start=1):
        if bit:
            label ^= j       # XOR labels, not bits or arithmetic positions.
    if label:
        r[label - 1] ^= 1
    return tuple(r[i] for i in (2, 4, 5, 6))

assert check_decoder(decode_single_reference) == 128
```

정상적인 codeword는 $Hc=0$이므로, 값이 1인 bit의 위치 번호를 모두 XOR하면 0입니다. $j$번 bit가 뒤집히면 이 결과에 $j$가 한 번 더 XOR됩니다. Bit가 0에서 1이 되든 1에서 0이 되든 마찬가지입니다. 같은 번호를 두 번 XOR하면 0이 되기 때문입니다. 따라서 XOR 계산 결과는 오류가 없으면 0, 한 bit가 뒤집혔으면 그 위치 번호입니다. 해당 bit를 고친 뒤 message bit를 읽으면 원래 message를 복구할 수 있습니다.

예시 풀이의 함수 이름은 연습용 함수와 다릅니다. 따라서 실행해도 작성 중인 풀이를 덮어쓰지 않습니다.

</details>

## 15. 더 큰 시스템에서 달라지는 점
{: id="15-더-큰-시스템에서는-무엇이-달라질까" }

Code를 설계할 때는 어떤 오류를 고쳐야 하는지, bit를 얼마나 더 보낼 수 있는지, 원본을 판단할 정보가 부족하면 decoder가 어떻게 처리할지 정해야 합니다. 앞의 작은 code에서도 이 세 가지 선택을 확인할 수 있습니다.

**더 긴 Hamming code.** Parity check가 $a$개라고 합시다. 서로 다르고 zero vector가 아닌 모든 $a$ bit column을 모으면 열이 $n=2^a-1$개인 parity-check matrix가 됩니다. Identity matrix를 이루는 열들도 포함하므로 rank는 $a$이고, message의 dimension은 $k=n-a$입니다. 9절과 같은 열의 성질을 이용하면 $a\ge2$에서 minimum distance가 3이므로, parameter는 $[2^a-1,\,2^a-1-a,\,3]$입니다. 예를 들어 check가 네 개면 $[15,11,3]$ code가 되어 message 열한 bit를 열다섯 bit로 보냅니다. block이 길어지면 rate는 1에 가까워지지만, 반드시 복구할 수 있는 오류는 여전히 block당 하나입니다. Rate가 높아진다고 더 많은 오류를 고칠 수 있는 것은 아닙니다.

**Burst와 interleaving.** **Burst**는 전송 중 짧은 연속 구간에 오류가 몰리는 경우입니다. **Interleaver**는 여러 codeword의 bit를 섞어 보내고, 수신자는 받은 뒤 원래 묶음으로 되돌립니다. 예를 들어 일곱 bit codeword 세 개 $A,B,C$의 bit를 $A_1,B_1,C_1$, $A_2,B_2,C_2$, $\ldots$, $A_7,B_7,C_7$ 순서로 보냅니다. 다른 오류 없이 연속된 세 위치 안에서만 bit가 뒤집히면, 각 codeword에는 최대 한 bit씩만 오류가 남습니다. 원래 묶음으로 되돌리면 각 block의 single-error decoder로 고칠 수 있습니다. Interleaver 자체가 오류를 고치는 것은 아니며, 얼마나 효과가 있는지는 burst의 형태와 함께 사용하는 code에 달려 있습니다. [MIT 6.02][mit]

**Reed-Solomon code.** Bit 하나를 symbol로 사용하는 대신, 더 큰 finite field의 원소를 **symbol**로 씁니다. Finite field는 원소 수가 유한한 field입니다. 예를 들어 symbol 하나가 여덟 bit를 묶은 한 byte를 나타낼 수 있습니다. 같은 byte 안에서 여러 bit가 바뀌어도 symbol 오류는 하나로 세고, 두 byte의 값이 바뀌면 symbol 오류 두 개로 셉니다. QR code 개발사 DENSO WAVE에 따르면 QR code도 Reed-Solomon redundancy를 사용합니다. 다만 문서의 복구 수준은 codeword 기준입니다. 인쇄된 QR code에서 같은 비율의 면적을 아무 곳이나 훼손해도 복구된다는 뜻은 아닙니다. [DENSO WAVE][qr]

<details markdown="1">
<summary>Polynomial로 symbol을 보호하는 원리</summary>

서로 다른 두 직선은 한 점에서 만날 수 있지만 두 점을 함께 지나지는 못합니다. 서로 다른 여러 지점에서 직선의 높이를 재서 보냈다고 합시다. 높이 하나가 바뀌어도 두 지점 이상에서 원래 높이가 그대로 남아 있다면 그 두 점을 지나는 직선은 원래 직선뿐입니다. 따라서 바뀐 값을 포함해 모든 점을 지나는 직선은 없습니다. 직선 대신 더 높은 차수의 polynomial을 쓰면 같은 원리로 더 긴 message를 보호할 수 있습니다.

Polynomial의 **degree**는 계수가 0이 아닌 항 중 가장 큰 지수입니다. 예를 들어 $a_0+a_1x+a_2x^2$에서 $a_2\ne0$이면 degree는 2입니다. **Root**는 polynomial의 값이 0이 되는 입력입니다. Degree가 $k$보다 작은 polynomial의 계수 $k$개를 message로 보고, 서로 다른 field 원소 $n$개를 대입한 값을 전송합니다. 여기서 $1\le k\le n$이며, 서로 다른 대입값을 골라야 하므로 field의 원소 수는 적어도 $n$개여야 합니다.

작은 예로 symbol $0,1,2,3,4$를 사용하고, 덧셈과 곱셈을 modulo 2가 아니라 modulo 5로 계산합니다. 0이 아닌 원소 $1,2,3,4$의 inverse가 각각 $1,3,2,4$이므로 이 연산도 field를 이룹니다. Message $(1,2)$를 polynomial $p(x)=1+2x$의 계수로 삼고, $x=0,1,2,3$을 대입하면 codeword는 $(1,3,0,2)$입니다. 마지막 두 값은 $5\bmod5=0$, $7\bmod5=2$로 계산합니다. Message symbol 두 개를 symbol 네 개로 바꾸어 보낸 셈입니다. 가능한 계수 쌍 25개는 서로 다른 codeword 25개를 만듭니다. 예를 들어 값이 항상 1인 polynomial은 $(1,1,1,1)$을 만듭니다.

여기서 distance는 서로 다른 bit 수가 아니라 **서로 다른 symbol 위치 수**입니다. 4절에서 위치를 세어 원본의 유일성을 증명한 방법은 그대로 쓸 수 있습니다. 서로 다른 두 polynomial을 빼면 0이 아니고 degree가 최대 $k-1$인 polynomial이 됩니다. Field에서는 그 값이 0인 서로 다른 root가 최대 $k-1$개이므로, 두 polynomial의 계산 결과가 같을 수 있는 위치도 최대 $k-1$개입니다. 따라서 전송하는 두 vector는 적어도 $n-k+1$개 위치에서 다릅니다. 서로 다른 $k$개 지점의 값을 알면 polynomial을 하나로 정할 수 있는 이유도 같습니다. 두 후보가 그 지점에서 모두 같다면 둘의 차이에 root가 너무 많아지기 때문입니다.

Minimum distance는 정확히 $n-k+1$입니다. 선택한 대입값 중 $k-1$개에 대해 $(x-a)$를 곱하면, 그 지점들을 root로 갖는 degree $k-1$의 polynomial을 만들 수 있습니다. $k=1$이면 상수 1을 쓰면 됩니다. 이를 값이 항상 0인 polynomial과 비교하면 그 거리를 얻습니다. 따라서 위치를 모르는 symbol 오류는 최대 $\lfloor(n-k)/2\rfloor$개, erasure는 최대 $n-k$개까지 복구할 수 있습니다. 예제에서는 $n=4$, $k=2$이므로 minimum distance는 3이고 symbol 오류 하나를 고칠 수 있습니다. 위의 두 codeword도 정확히 세 위치에서 달라서 이 거리를 실제로 얻습니다.

0이 아닌 polynomial의 root가 degree보다 많을 수 없는 이유도 확인해 보겠습니다. Polynomial을 $(x-a)$로 나누면 나머지는 상수이고, root인 $a$를 대입하면 그 나머지가 0임을 알 수 있습니다. 따라서 원래 polynomial은 $(x-a)$와 다른 polynomial의 곱으로 쓸 수 있으며, 남은 polynomial의 degree는 하나 작습니다. 다른 root $b\ne a$에서는 $b-a$가 0이 아니므로 field에서 나눌 수 있습니다. 따라서 $b$는 남은 polynomial의 root이기도 합니다. 이 과정을 반복하면 서로 다른 root 하나마다 degree가 하나씩 줄어듭니다.

실제 byte 기반 encoder에는 finite-field 연산이 필요합니다. 일반적인 정수 연산을 modulo 256으로 계산한다고 field가 되는 것은 **아닙니다.** 예를 들어 정수 $x$에 대해 $2x$는 항상 짝수이므로 modulo 256으로 계산해도 1이 될 수 없습니다. 따라서 0이 아닌 원소 2의 inverse가 없고, field에서처럼 2로 나눌 수 없습니다. Modulo 5 예제는 같은 계산 원리를 작은 수로 확인하기 위해 더 작은 field를 쓴 것입니다. 여러 지점에서 구한 polynomial 값을 전송하는 방법은 Reed와 Solomon의 원 논문에 제시되어 있습니다. [Reed and Solomon, 1960][rs]

</details>

**오류를 찾는 것과 송신자를 확인하는 것은 다릅니다.** Error-correcting code는 정해 둔 error pattern에서 데이터를 보호합니다. 하지만 공개된 code 조건만으로는 공격자가 다른 정상적인 codeword로 값을 바꾸는 일을 막을 수 없습니다. 데이터가 권한 있는 송신자에게서 왔는지, 허가 없이 변경되지는 않았는지 확인하는 **cryptographic authentication**은 별도의 문제입니다. Parity check를 통과했다는 사실만으로는 이를 확인할 수 없습니다.

## 16. Redundancy가 오류 복구를 가능하게 하는 이유
{: id="16-중복된-정보로-오류를-구분한다" }

네 bit를 그대로 보낼 때는 오류가 없거나 한 bit만 바뀌었다고 해도 수신값 `1001`의 원본 후보가 다섯 개였습니다. Hamming encoding은 열여섯 message를 일곱 bit로 표현할 수 있는 word 128개 중 열여섯 codeword에 하나씩 대응시킵니다. 이들 사이의 minimum distance는 3입니다. 따라서 **실제로 뒤집힌 bit가 최대 하나라면** 받은 값에서 거리 1 이내에 있는 codeword가 정확히 하나로 정해집니다. 처음 목표대로 이 범위에서 원래 message를 항상 복구할 수 있습니다. 더 큰 오류가 생기지 않는다고 가정할 필요는 없습니다.

Parity check는 이 codeword들이 만족할 조건을 linear equation으로 표현합니다. 받은 값에 $H$를 곱하면 원래 codeword에 해당하는 항 $Hc$는 0이 되고, syndrome에는 error vector에 따른 결과 $He$만 남습니다.

Hamming decoder가 bit 하나를 고칠 수 있는 것은 원본을 알고 있어서가 아닙니다. **오류가 없을 때와 각 위치에서 bit 하나가 뒤집혔을 때 syndrome이 모두 다르기 때문**입니다. 하지만 두 bit 이상 뒤집힐 수 있다면 서로 다른 전송이 같은 수신값을 만들 수 있습니다. 이런 경우에는 받은 값과 check 결과만으로 실제 전송을 하나로 정할 수 없습니다. SECDED가 두 bit 오류를 발견했을 때 message를 추측하지 않고 복구 불가를 알리는 이유도 이 때문입니다.

## 참고자료와 실행 코드

1. **R. W. Hamming (1950), “Error Detecting and Error Correcting Codes.”** *Bell System Technical Journal* 29(2), 147-160. [DOI][hamming] / [논문 스캔][hamming-pdf]. Distance, redundancy, single-error correction 구성을 제시한 원 논문.
2. **MIT 6.02, Chapter 6, “Coping with Bit Errors using Error Correction Codes.”** [강의 자료][mit]. Repetition, distance, parity check, Hamming construction, burst error를 다룹니다.
3. **MIT MAS 160/510, “Additional Notes: Error-Correcting Codes.”** [Matrix를 이용한 유도][matrix-notes]. Linear encoding, parity-check matrix, syndrome decoding을 설명합니다. Row vector를 쓰는지 column vector를 쓰는지는 본문과 다를 수 있습니다.
4. **IBM Quantum Learning, “Repetition codes”의 classical 부분.** [강의][ibm]. 독립적인 bit flip에서 majority vote로 decoding하는 방법과 오류 확률을 설명합니다. Quantum 부분에서는 그 밖의 오류 유형도 다룹니다.
5. **University of Michigan EECS 373, “Error detecting and correcting codes.”** [강의 자료][michigan]. Parity와 오류 검출과 복구의 차이를 설명합니다.
6. **DENSO WAVE, “Error Correction Feature.”** [QR code 문서][qr]. Reed-Solomon의 사용과 복원 수준의 의미를 설명합니다.
7. **I. S. Reed and G. Solomon (1960), “Polynomial Codes Over Certain Finite Fields.”** *Journal of the Society for Industrial and Applied Mathematics* 8(2), 300-304. [DOI](https://doi.org/10.1137/0108018) / [논문 스캔][rs]. Polynomial 값을 이용한 encoding을 제시한 원 논문.
8. **본문과 함께 사용하는 구현.** [Python standard library만 사용한 구현]({{ site.baseurl }}/assets/code/error-correcting-codes.py) / [실행 결과가 포함된 notebook]({{ site.baseurl }}/assets/notebooks/error-correcting-codes-ko.ipynb) / [소스 저장소](https://github.com/pilkwangkim/pilkwangkim.github.io). 저장소의 `tools/test_error_correcting_codes.py`가 matrix, distance, decoder의 복구 조건과 실패 사례를 검사합니다.

[hamming]: https://doi.org/10.1002/j.1538-7305.1950.tb00463.x
[hamming-pdf]: https://zoo.cs.yale.edu/classes/cs323/doc/Hamming.pdf
[mit]: https://web.mit.edu/6.02/www/f2011/handouts/6.pdf
[matrix-notes]: https://courses.media.mit.edu/2007fall/mas160/error.pdf
[ibm]: https://quantum.cloud.ibm.com/learning/en/courses/foundations-of-quantum-error-correction/correcting-quantum-errors/repetition-codes
[michigan]: https://www.eecs.umich.edu/courses/eecs373.w05/lecture/errorcode.html
[qr]: https://www.qrcode.com/en/about/error_correction.html
[rs]: https://sites.math.rutgers.edu/~zeilberg/akherim/ReedS1960.pdf
