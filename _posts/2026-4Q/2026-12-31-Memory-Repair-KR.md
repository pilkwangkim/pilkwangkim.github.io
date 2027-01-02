---
title: "Memory Repair - 불량 bit가 있어도 메모리를 사용할 수 있는 이유"
description: "두 메모리 모두 불량이 네 곳입니다. Spare row와 spare column이 하나씩 있는데 왜 한쪽만 수리할 수 있을까요? 다른 쪽도 ECC를 쓰면 살릴 수 있을까요?"
date: 2026-12-29 09:00:00 +0900
published: true
categories: [Engineering, VLSI]
tags: [dtco, sram, algorithms, ecc, graph-theory, memory-repair, redundancy, reliability, yield]
topic: dtco
lang: ko
translation_key: memory-repair
math: true
interactive: memory-repair
pin: false
image:
  path: /assets/img/posts/memory-repair/cover.webp
  alt: "두 메모리에서 첫 번째 row와 첫 번째 column을 교체했습니다. 왼쪽은 불량 네 곳을 모두 피했지만 오른쪽은 한 곳이 남았습니다."
  width: 2160
  height: 1215
  fit: contain
  hide_caption: true
---

카메라 영상에서 가로 방향의 윤곽선을 더 선명하게 만들려면 어떻게 해야 할까요? 한 가지 방법은 각 pixel과 바로 위 pixel의 밝기 차이를 키우는 겁니다.

그런데 영상은 한 줄씩 들어옵니다. 지금 줄을 처리할 때쯤이면 비교할 윗줄은 이미 지나갔죠. 그래서 윗줄의 pixel 값을 작은 메모리에 잠시 저장해 둡니다. 이 메모리를 **line buffer**라고 합니다.

공장에서 이 메모리를 검사하던 중에 이상한 점을 발견했습니다. 분명 0을 썼는데 읽어 보니 1입니다. 몇 번을 다시 써 봐도 같은 자리에서만 값이 다릅니다.

Line buffer에는 매번 같은 자리에 새 줄의 pixel 값을 씁니다. 이 자리가 항상 1로 읽힌다면 1을 써야 하는 pixel에서는 문제가 드러나지 않습니다. 하지만 다음 줄에서 0을 써야 한다면 그 pixel의 밝기가 달라집니다.

이 bit 하나 때문에 카메라 칩을 통째로 버려야 할까요?

메모리 안에는 한 bit씩 저장하는 **cell**이 바둑판 모양으로 배열돼 있습니다. 이렇게 cell을 모아 놓은 전체를 **array**라고 합니다. 가로 한 줄을 **row**, 세로 한 줄을 **column**이라고 합니다.

칩을 설계할 때 여분의 row를 하나 넣어 두고, 필요할 때 그쪽으로 연결을 바꿀 수 있게 해 뒀다면 어떨까요? 카메라는 원래 주소로 데이터를 읽고 쓰지만, 메모리 안에서는 불량이 있는 row 대신 여분의 row를 씁니다. 고장 난 cell은 칩에 그대로 남아 있어도 더는 사용하지 않습니다.

이번엔 표지에 있는 두 메모리를 비교해 보세요. 둘 다 불량이 **네 곳**이고, 여분으로 쓸 수 있는 건 **spare row 하나와 spare column 하나**뿐입니다. 파란색 가로줄과 주황색 세로줄을 교체하면 왼쪽은 불량 네 곳을 모두 피할 수 있지만 오른쪽은 한 곳이 남습니다. 오른쪽도 교체할 줄을 달리 고르면 살릴 수 있을까요?

## I. 수리가 필요한 메모리는 얼마나 될까?

### 1. 백만 bit당 평균 한 곳이 불량이라면

실제로 이런 메모리가 얼마나 자주 나올까요? [카메라의 line buffer](/posts/DTCO-07-Yield-SRAM-and-Design-Search-KR/#unit-22)에 SRAM을 쓴다고 합시다. SRAM은 전원이 공급되는 동안 저장한 값을 그대로 유지합니다. 값을 유지하기 위해 주기적으로 데이터를 다시 쓰는 **refresh**가 필요 없습니다. 용량은 **1 Mibit**, 즉 $N=2^{20}=1{,}048{,}576$ bit로 잡겠습니다.

제조 검사에서 각 cell이 불량으로 판정될 확률은 $p=10^{-6}$이고, 한 cell의 불량 여부는 다른 cell의 불량 여부와 무관하다고 가정합니다. 나머지 회로는 모두 정상입니다. ‘백만 bit당 하나’는 어디까지나 **평균**입니다. 메모리마다 꼭 한 곳씩 불량이 생긴다는 뜻은 아닙니다.

Cell 하나가 검사를 통과할 확률은 $1-p$입니다. 수리할 수도 없고 읽을 때 오류를 바로잡을 수도 없다면, 모든 cell이 정상이어야 array가 검사를 통과합니다. 각 cell의 불량 여부가 서로 독립이므로 개별 cell의 통과 확률을 모두 곱하면 됩니다.

$$
Y_0=(1-p)^N \approx 0.350436.
$$

즉, 생산한 메모리 중 약 **35%**가 검사를 통과합니다. 이처럼 전체 array 중 검사를 통과한 비율을 **array yield**라고 합니다. 메모리 하나에서 데이터를 읽을 때마다 35% 확률로 맞는 값이 나온다는 뜻이 아닙니다. 고장 난 cell을 계속 쓰는 카메라라면 매 프레임 같은 위치에서 pixel 값이 틀릴 수도 있습니다.

그럼 나머지 65%는 전부 버려야 할까요? 그중에서 불량이 딱 한 곳뿐인 메모리라면 spare row 하나로 살릴 수 있습니다. 그런 메모리가 얼마나 되는지부터 따져 봅시다.

### 2. 불량이 한 곳뿐인 메모리는 얼마나 많을까?

메모리 하나에서 불량으로 판정된 cell 수를 $K$라고 합시다. 우선 맨 왼쪽 위의 cell만 불량이고 나머지는 모두 정상일 확률을 구하면 $p(1-p)^{N-1}$입니다. 불량이 어느 한 곳에만 생기는 경우는 모두 $N$가지이고 확률은 똑같습니다. 따라서 딱 한 곳만 불량일 확률은 $Np(1-p)^{N-1}$, 약 36.75%입니다. **불량이 전혀 없는 메모리보다 한 곳만 불량인 메모리가 오히려 더 많습니다.**

![1 Mibit 메모리에서 불량 cell이 없을 확률과 한 개, 두 개, 세 개 이상일 확률을 비교한 막대그래프](/assets/img/posts/memory-repair/01.svg)
_메모리 1,000개를 만들면 불량이 없는 메모리는 약 350개입니다. 불량이 한 곳인 메모리는 약 367개, 두 곳은 193개, 세 곳 이상은 89개입니다. 각 항목의 예상 개수를 따로 반올림했습니다._

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="1" lang="ko"></div>

위 실습에서 작은 네모 하나는 cell이 아니라 메모리 한 개를 뜻합니다. 불량 확률은 백만분의 일(1 ppm)로 둔 채 용량만 두 배로 늘려 보세요. 원래 크기의 메모리 두 개를 붙인 셈이죠. 양쪽 모두 정상이어야 하므로 array yield는 약 35%에서 $0.35^2\approx12\%$로 떨어집니다. ‘다시 뽑기’를 누르면 같은 조건으로도 매번 조금씩 다른 결과가 나옵니다.

<details markdown="1">
<summary>평균적으로 한 곳씩 불량이 생긴다는데, 왜 멀쩡한 메모리도 많을까?</summary>

$\binom Nk$는 불량이 생길 $k$곳을 전체 $N$곳 중에서 고르는 경우의 수입니다. 불량 위치를 정했으면 그 자리에만 불량이 생길 확률을 계산합니다. 불량인 자리마다 $p$를, 정상인 자리마다 $1-p$를 곱하면 됩니다. 불량 위치가 다른 경우는 서로 겹치지 않으므로 각각의 확률을 더합니다. 이렇게 얻은 분포가 binomial distribution입니다.

$$
P(K=k)=\binom Nk p^k(1-p)^{N-k}.
$$

각 bit가 불량일 확률이 $p$이므로 메모리 한 개당 불량 cell은 평균 $Np=1.048576$개입니다. $p$가 작을 때는 $\ln(1-p)\approx-p$이므로 $Y_0\approx e^{-Np}$입니다. 더 일반적으로 $N$을 늘리고 $p$를 줄이되 $\lambda=Np$를 일정하게 유지하면, 앞에서 구한 확률은 $e^{-\lambda}\lambda^k/k!$에 가까워집니다. 이때의 분포가 Poisson distribution입니다.

```python
from math import exp, log1p

N, p = 2**20, 1e-6
p0 = exp(N * log1p(-p))         # log1p(x) evaluates log(1+x)
p1 = p0 * N * p / (1 - p)
p2 = p1 * (N - 1) * p / (2 * (1 - p))
print(p0, p1, p2, 1 - p0 - p1 - p2)
```

</details>

여기서는 교체할 row와 column을 array 안에서 자유롭게 고를 수 있다고 가정합니다. 두 spare가 만나는 곳을 포함해 여분의 cell은 모두 정상입니다. 불량이 한 곳뿐이면 어디에 있든 spare row 하나로 해결할 수 있습니다. Spare column도 하나 있다면 **두 곳까지는 위치와 상관없이** 수리할 수 있습니다. 첫 번째 불량이 있는 row와 두 번째 불량이 있는 column을 교체하면 되니까요. 두 곳이 같은 줄에 있다면 그 줄만 바꿔도 됩니다.

앞의 그래프에서 처음 세 막대의 확률을 더하면 $P(K\le2)\approx91.06\%$입니다. Spare row와 spare column을 하나씩 넣으면 **적어도 이만큼은 검사를 통과합니다.** 한 줄에 불량이 네 곳이나 몰려 있어도 수리할 수 있는데, 이런 경우는 아직 계산에 넣지 않았습니다.

불량이 한 bit뿐인데 한 줄을 통째로 바꾸면 멀쩡한 cell까지 못 쓰게 됩니다. 여분의 cell 하나만 넣어 두면 훨씬 경제적일 것 같습니다. 그런데 읽고 쓸 때마다 그 한 자리만 골라서 여분의 cell에 연결하려면 어떤 회로가 필요할까요?

## II. 메모리를 수리하면 회로에서 무엇이 바뀔까?

### 3. 한 번에 한 row만 선택하는 이유

SRAM cell은 평소에는 저장한 값을 유지해야 합니다. 필요할 때는 외부 회로가 그 값을 읽거나 새 값을 쓸 수 있어야 합니다. 우선 전원이 들어와 있는 동안 어떻게 값을 유지하는지부터 볼까요?

**Inverter**는 입력이 high이면 low를, 입력이 low이면 high를 출력하는 회로입니다. 그림에서 끝에 작은 동그라미가 붙은 삼각형이 inverter입니다.

두 inverter의 출력을 서로의 입력에 연결해 봅시다. 한쪽 출력인 $Q$가 high이면 다른 쪽 출력인 $\overline Q$는 low입니다. 이 low가 첫 번째 inverter의 입력으로 되돌아가서 $Q$는 계속 high로 유지됩니다. 이처럼 출력이 다시 입력에 영향을 주는 것을 **feedback**이라고 합니다. 반대로 Q가 low이고 다른 쪽이 high인 상태도 같은 원리로 유지됩니다. 이렇게 두 가지 상태 중 하나를 유지할 수 있으니 한 bit를 저장할 수 있습니다.

값을 저장하는 두 지점, 즉 두 inverter의 출력을 **storage node**라고 합니다. 각 storage node와 **bitline** 사이에는 **access transistor**가 하나씩 있습니다. Inverter 두 개에 쓰인 transistor 네 개까지 합쳐 모두 여섯 개라서 **6T SRAM cell**이라고 부릅니다.

두 access transistor의 gate는 하나의 **wordline**(WL)에 연결됩니다. WL이 high이면 이 cell이 선택되고, low이면 두 storage node가 bitline에서 분리됩니다.

그림에서는 $\overline Q$를 QB라고 씁니다. 왼쪽의 BL은 Q에, 오른쪽의 BLB는 QB에 연결됩니다. QB와 BLB의 마지막 B는 bar를 뜻합니다. 데이터를 쓸 때는 한쪽 bitline을 high로, 다른 쪽을 low로 맞춥니다. 읽기 전에는 두 bitline을 모두 high까지 미리 충전합니다. 이 과정을 **precharge**라고 합니다.

처음에는 Q가 high입니다. **Write 0**을 누른 뒤 **Read**를 눌러 보세요. 이번에는 **Write 1**을 누르고 다시 읽어 보세요. 읽을 때마다 어느 쪽 bitline의 전압이 조금 내려가나요? 위쪽 버튼을 누르면 한 번의 read 또는 write가 끝까지 진행됩니다. 아래쪽 버튼으로는 저장된 값을 바꾸지 않고 방금 끝난 동작을 단계별로 볼 수 있습니다.

![서로의 입력과 출력이 맞물린 두 inverter와 같은 WL로 제어하는 access transistor 두 개](/assets/img/posts/memory-repair/02.svg)
_$Q=1$인 cell에서 값을 읽는 과정입니다. 두 bitline을 모두 precharge한 뒤 WL을 high로 바꿉니다. 오른쪽 BLB는 low인 QB에 연결돼 전압이 조금 내려가고, 왼쪽 BL은 high를 유지합니다._

<div class="mr-lab tex2jax_ignore" data-local-editor-skip id="repair-sram" lang="ko" hidden></div>

실습에서는 supply voltage를 $V_{\rm DD}=1.0\,\mathrm{V}$로, ground를 $0\,\mathrm{V}$로 설정했습니다. Q와 QB는 각 순간의 전압이 아니라 **논리값**을 표시합니다.

**Read.** Q가 low일 때부터 볼까요? Precharge 회로를 끄고 WL을 high로 바꾸면 BL에서 ground까지 전류가 흐를 수 있습니다. BL과 Q 사이의 access transistor, 그리고 Q를 low로 유지하던 inverter의 **pull-down transistor**를 차례로 거치는 경로입니다. 그래서 BL의 전압은 조금 내려가고 BLB는 high를 유지합니다. Q가 high이면 반대로 **BLB**의 전압이 내려갑니다. **Sense amplifier**는 두 전압을 비교해 저장된 값을 판별합니다.

그런데 high로 충전한 BL에 Q를 연결하면 Q까지 high로 바뀌지 않을까요? 실제로 Q의 전압은 잠깐 올라갈 수 있습니다. 다만 pull-down transistor가 access transistor에 비해 충분히 강하면 두 inverter의 상태가 뒤바뀔 만큼 올라가지는 않습니다.

**Write.** 이번에는 high인 Q를 low로 바꿔 봅시다. WL을 올리기 전에 **write driver**가 BL을 low로, BLB를 high로 맞춥니다. WL을 올리면 Q에서 access transistor를 거쳐 BL로 전류가 흐릅니다. 반대편에서는 inverter의 **pull-up transistor**가 Q를 high로 유지하려고 전류를 공급합니다. Q에서 빠져나가는 전류가 들어오는 전류보다 크면 Q의 전압이 내려갑니다. Q의 전압이 충분히 내려가면 feedback으로 두 inverter의 상태가 뒤바뀝니다. 이제 WL을 내려도 새 값이 유지됩니다. [SRAM의 읽기와 쓰기 회로](https://pages.hmc.edu/harris/class/e158/01/lect11.pdf)

같은 row에 있는 cell은 하나의 wordline에 연결돼 있어 한꺼번에 선택됩니다. 그래도 cell마다 서로 다른 bitline 쌍을 쓰기 때문에 각 bit를 따로 읽을 수 있습니다.

반면 같은 column에 있는 cell은 한 쌍의 bitline을 공유합니다. 서로 다른 값을 저장한 두 cell을 동시에 연결하면 어느 cell에 어떤 값이 들어 있는지 구별할 수 없겠죠. 이 array에서 한 번에 하나의 row만 선택하는 이유입니다.

![주소 01을 입력하면 R2의 wordline이 켜지고, 다섯 번째 column인 C5를 통해 D5를 읽습니다.](/assets/img/posts/memory-repair/03.svg)
_$4\times8$ array에서 주소 `00`, `01`, `10`, `11`은 각각 R1, R2, R3, R4에 해당합니다. 세로선 한 쌍에서 한 bit씩 읽습니다._

두 bit로 된 주소를 받아 해당 wordline 하나만 켜는 회로가 **row decoder**입니다. 주소가 `01`이면 R2에서 여덟 bit를 한꺼번에 읽습니다. 이처럼 한 번에 읽고 쓰는 데이터 단위를 **word**라고 합니다. 이 word의 다섯 번째 bit인 D5는 (R2, C5)에 저장돼 있습니다.

(R2, C5)에 있는 cell이 고장 났다고 합시다. C5는 어느 row를 읽든 D5의 값을 전달합니다. 또 R2의 wordline을 켜면 이 row에 있는 여덟 cell이 모두 각자의 bitline 쌍에 연결됩니다. 고장 난 cell 하나만 피하려면 R2에서 D5를 읽고 쓸 때만 예외로 처리해야 합니다. 대신 여러 cell이 함께 쓰는 배선을 바꾸면 어떨까요? R2를 통째로 교체하거나, 어느 row를 읽고 쓰든 다섯 번째 bit에는 C5 대신 다른 column을 쓰는 겁니다.

### 4. 주소는 그대로 두고 다른 cell에 저장하는 방법

**Row repair.** 불량이 있는 row의 주소 `01`을 따로 기록해 둡니다. 메모리에 읽기나 쓰기 요청이 들어올 때마다 요청 주소를 이 값과 비교합니다. 두 주소가 같으면 R2 대신 **spare row**를 선택합니다. 나머지 주소에서는 원래의 row를 그대로 씁니다.

![주소가 01이면 R2의 wordline은 끄고 같은 column에 연결된 spare row의 wordline을 켭니다.](/assets/img/posts/memory-repair/04.svg)
_같은 bitline을 쓰지만, 주소 `01`로 접근할 때는 정상이던 일곱 bit까지 모두 다른 cell에 저장합니다._

**Column repair.** 이번에는 row decoder를 그대로 두고 **spare column**을 하나 추가합니다. Bitline 한 쌍을 더 마련하고, 여기에 연결할 cell을 각 row에 하나씩 넣습니다. 여러 입력 중 하나를 선택하는 **multiplexer**(mux)를 이용하면 D5를 C5 대신 spare column에서 읽을 수 있습니다. 물론 쓸 때도 D5를 같은 곳에 써야 합니다. 읽는 쪽만 바꾸면 엉뚱한 cell에서 값을 읽어 오게 됩니다.

![D5를 읽을 때와 쓸 때 모두 C5 대신 spare column을 쓰도록 연결한 회로](/assets/img/posts/memory-repair/05.svg)
_C5의 cell에도 이전과 똑같이 WL 신호가 들어갑니다. 달라지는 건 column I/O 쪽입니다. 어느 주소에서든 D5를 읽고 쓸 때는 C5 대신 spare column인 SC를 씁니다. 사다리꼴은 read mux와 쓸 곳을 정하는 write selector를 합쳐 그린 겁니다. 여기서는 C5 주변만 보여 주려고 SC를 바로 옆에 그렸고, 아래 실습에서는 맨 오른쪽에 그렸습니다._

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="2" lang="ko"></div>

실습을 시작하면 `01100110`을 주소 `01`에 씁니다. 다시 읽어 보면 다섯 번째 bit만 1로 잘못 나옵니다. 이번엔 쓸 데이터의 다섯 번째 bit를 눌러 1로 바꿔 보세요. 수리한 게 없는데도 쓴 값과 읽은 값이 일치하죠. 다시 0으로 바꾸고 두 가지 수리 방법을 하나씩 시험해 보세요. 주소를 `00`으로 바꿔도 여전히 spare를 쓰는 쪽은 어느 쪽인가요?

Row를 교체했다면 주소가 `01`일 때만 spare row를 씁니다. 반면 column을 교체했다면 주소에 관계없이 spare column을 씁니다. 다시 주소를 `01`로 놓고 이번에는 **row와 column을 모두 교체해 보세요.** 다섯 번째 bit는 두 spare가 만나는 오른쪽 아래 모서리에 저장됩니다.

실습에서는 설정을 바꿀 때마다 **데이터를 새로 쓴 뒤 다시 읽습니다.** 실제 회로에서는 연결만 바꾼다고 기존 데이터가 spare에 복사되지는 않습니다. 사용 중인 메모리를 수리하려면 필요한 데이터를 미리 다른 곳에 저장해 두거나 수리 후에 복구해야 합니다.

여기서는 한 row에 한 word를 저장합니다. 두 spare가 만나는 곳을 포함해 여분의 cell은 모두 정상이고, 교체할 row와 column은 하나씩 자유롭게 고를 수 있다고 가정합니다.

실제 메모리에서는 한 번에 한 row의 일부만 읽기도 합니다. 수리할 때도 설계에 따라 여러 column을 묶어서 교체하거나, I/O path 하나를 통째로 바꾸기도 합니다. 특정 array 안에서만 쓸 수 있는 spare도 있습니다. [I/O 단위로 교체하는 예](https://blogs.sw.siemens.com/eda-support/2026/08/04/abracadabra-using-tessent-magic-to-repair-non-repairable-memories/)

### 5. 불량이 있는 주소는 어떻게 찾을까?

앞의 실습에서 봤듯이 어떤 값을 쓰느냐에 따라 고장 난 cell도 검사를 통과할 수 있습니다. 예를 들어 **stuck-at-1**인 cell은 무슨 값을 써도 1로 읽힙니다. 그러니 0을 써 봐야 고장을 알아낼 수 있습니다.

출하 전에는 아직 보존해야 할 사용자 데이터가 없으니 두 값을 모두 써 볼 수 있습니다. 먼저 0을 쓰고(`w0`), 다시 읽어 0이 맞는지 확인합니다(`r0`). 이어서 1도 같은 방법으로 검사합니다(`w1`, `r1`).

![Stuck-at-1인 cell에 0을 쓰면 읽을 때 값이 달라집니다. 불량이 있는 row를 찾아 교체한 뒤 다시 검사합니다.](/assets/img/posts/memory-repair/06.svg)
_그림에는 fail map에서 R2, C5 주변만 표시했습니다. 첫 검사에서 불량 위치를 찾은 뒤 R2를 교체합니다. 새로 연결한 cell에도 두 값을 각각 써 보고 쓴 대로 읽히는지 확인합니다._

칩 안에서 이 검사를 맡는 게 **memory built-in self-test**(MBIST) 회로입니다. 각 주소에 정해진 값을 쓴 다음 읽어 보고, 쓴 값과 읽은 값이 다른 위치를 표시합니다. 이렇게 만든 표가 **fail map**입니다. 여러 cell이 공유하는 선 하나만 고장 나도 fail map에는 여러 곳이 불량으로 표시될 수 있습니다. 표시가 많다고 해서 그만큼 많은 부품이 고장 났다는 뜻은 아닙니다.

Fail map을 보고 어느 줄을 교체할지 결정하는 과정을 **redundancy analysis**라고 합니다. 이 작업을 칩 안에서 처리하는 회로가 BIRA(built-in redundancy analysis)입니다. BISR(built-in self-repair) 시스템은 그 결과에 따라 연결을 바꿉니다.

전원을 껐다 켜도 같은 곳으로 연결하려면 교체 정보를 어딘가에 남겨 둬야 합니다. 예를 들어 fuse에 기록해 두고 전원을 켤 때마다 읽어 오는 방식이 있습니다. 출하 전에는 교체한 메모리를 다시 검사합니다. [Tessent MemoryBIST](https://static.sw.cdn.siemens.com/siemens-disw-assets/public/81225/en-US/Siemens-SW-Embedded-memory-self-test-repair-and-debug-Tessent-MemoryBIST-FS-81225-C1)

<details markdown="1">
<summary>전부 0으로 한 번, 전부 1로 한 번 검사하면 충분하지 않을까?</summary>

**Transition fault**가 있으면 값을 바꿀 때 한쪽 방향으로만 문제가 생길 수 있습니다. **Coupling fault**가 있으면 한 주소에 데이터를 쓸 때 다른 주소에 저장된 값까지 바뀔 수 있습니다. 그 값을 읽어 보기도 전에 새 값으로 덮어쓰면 고장을 알아내기 어렵습니다.

그래서 March test에서는 주소를 어떤 순서로 검사할지, 각 주소에서 어떤 값을 어떤 순서로 읽고 쓸지까지 정해 둡니다. 예를 들어 메모리를 전부 0으로 채운 뒤, 낮은 주소부터 차례로 0이 읽히는지 확인하고 그 자리에 1을 씁니다. 첫 주소에 쓰면서 바로 다음 주소의 값까지 바뀌었다면 다음 주소를 읽을 때 곧바로 드러납니다. 반대로 높은 주소에 쓸 때 낮은 주소의 값이 바뀐다면 다시 처음 상태로 되돌린 뒤 높은 주소부터 같은 검사를 해 봅니다.

실제 검사에는 이 밖에도 여러 단계가 필요합니다. 한 word 안에서 bit끼리 서로 영향을 주는 경우도 따로 확인해야 합니다. [March C-minus의 검사 순서와 fault model](https://onlinedocs.microchip.com/oxy/GUID-D1946615-13DB-429F-8835-9FD61AEECC58-en-US-1/GUID-58171B11-CBE8-45BA-9D76-C57C942F4352.html)

검사할 때는 규격에 명시된 supply voltage, temperature, timing 조건도 고려해야 합니다. 예를 들어 VDD를 낮춰야만 문제가 드러나는 cell도 있습니다. 따라서 fail map에 표시된 cell에 모두 stuck-at fault가 있다고 볼 수는 없습니다.

</details>

## III. 불량은 네 곳, spare는 두 개

### 6. 두 메모리 모두 살릴 수 있을까?

표지의 두 메모리 A와 B에는 각각 spare row와 spare column이 하나씩 있습니다. 불량 네 곳 중 세 곳은 (R1, C1), (R1, C5), (R2, C1)로 같습니다. 나머지 한 곳만 A에서는 (R1, C6), B에서는 (R2, C5)로 다릅니다.

![A는 R1에 세 곳, C1에 두 곳이 불량이고 그중 한 곳은 두 줄이 만나는 자리입니다. B는 직사각형의 네 꼭짓점이 불량입니다.](/assets/img/posts/memory-repair/07.svg)
_둘 다 R1과 C1을 바꿨습니다. B만 (R2, C5)에 불량이 남습니다._

A에서 R1을 교체하면 불량 세 곳을 한꺼번에 피할 수 있습니다. C1에도 불량이 두 곳 있는데, 그중 (R1, C1)은 R1을 교체하면서 이미 처리했습니다. 따라서 C1까지 교체하면 나머지 한 곳인 (R2, C1)도 더는 쓰지 않습니다.

우선 **Spare만 사용**을 선택하세요. 데이터를 읽을 때 오류를 고쳐 주는 기능은 잠시 꺼 두는 겁니다. **Map A**에서 R1과 C1을 누른 다음 **Map B**로 바꿔 보세요. 교체할 줄은 그대로인데 어디에 불량이 남나요? 다른 조합으로도 시도해 보고 **해답 보기**를 누르세요. 아무리 잘 골라도 불량이 몇 곳이나 남는지 알 수 있습니다. 칸을 직접 눌러 불량 위치를 바꿔 봐도 좋습니다.

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="3" lang="ko"></div>

B에서는 R1과 R2에 모두 불량이 있습니다. Spare row가 하나뿐이니 둘 중 적어도 한 줄은 그대로 써야 합니다. 그런데 어느 쪽을 남겨도 **C1과 C5가 모두 불량**입니다. Spare column 하나로는 두 곳을 다 피할 수 없습니다.

이번에는 spare column 없이 spare row만 두 개로 설정해 보세요. R1과 R2를 모두 교체할 수 있습니다. 반대로 spare column만 두 개 있어도 C1과 C5를 교체하면 됩니다. B를 수리할 수 없었던 건 spare의 총개수가 아니라 row와 column을 하나씩만 쓸 수 있다는 제약 때문이었습니다.

### 7. 불량이 가장 많은 row부터 바꾸면 안 될까?

B는 spare row와 spare column이 하나씩뿐이라면 어떤 줄을 골라도 수리할 수 없었습니다. 반대로 수리할 방법이 있는데도 **첫 줄을 잘못 골라서** 불량이 남을 때가 있습니다. 이 둘을 어떻게 구별할 수 있을까요?

이번에는 불량이 일곱 곳이고, spare row 하나와 spare column 세 개를 쓸 수 있습니다. Spare 하나로 여러 불량을 한꺼번에 피할 수 있으니, 우선 불량이 가장 많은 줄부터 바꾸면 남은 spare로 처리할 불량 수가 가장 적어집니다. 매번 이렇게 고르는 방법을 **greedy** 방식이라고 합니다. R1에는 불량이 세 곳, 다른 줄에는 많아야 두 곳이니 가장 먼저 고를 줄은 R1입니다.

![R1을 교체하면 네 column 모두에 불량이 남습니다. R2를 교체하면 C1, C2, C3에만 남습니다.](/assets/img/posts/memory-repair/08.svg)
_왼쪽은 R1을 바꿔서 불량 세 곳을 한꺼번에 피했습니다. 오른쪽은 두 곳뿐인 R2를 바꿨는데, 덕분에 C4는 그대로 쓸 수 있습니다._

R1을 바꾸고 나면 spare row는 더 없습니다. R2에 남은 불량을 피하려면 C1과 C4를, R3에 남은 불량을 피하려면 C2와 C3를 바꿔야 합니다. 필요한 column은 네 개인데 spare는 세 개뿐입니다.

반대로 R2를 먼저 바꾸면 어떨까요? R1 때문에 C1, C2, C3를 교체해야 합니다. 그런데 R3의 불량도 마침 C2와 C3에 있습니다. 이 세 column만 바꾸면 R3까지 해결됩니다.

그렇다면 처음부터 **어떤 조합을 고르든 반드시 들어가는 줄**을 찾을 수는 없을까요? 앞의 A에서 R1에는 불량이 세 곳이었습니다. R1을 그대로 쓰려면 column 세 개를 바꿔야 하는데 spare column은 하나뿐입니다. 그래서 R1은 꼭 교체해야 합니다.

이처럼 한 row에서 불량이 남아 있는 column 수가 지금 쓸 수 있는 spare column 수보다 **많으면** 그 row를 반드시 교체해야 합니다. 이런 줄을 **must-repair row**라고 합니다. Row와 column을 바꿔 생각하면 반드시 교체해야 할 column도 찾을 수 있습니다. 한 줄을 바꿀 때마다 남은 불량과 spare를 다시 세면 됩니다. [Must-repair 조건과 교체 후 다시 확인하는 이유](https://www.iti.uni-stuttgart.de/fileadmin/rami/files/publications/2007/ETS_OehleHW2007.pdf#page=2)

그럼 불량이 일곱 곳인 예에서는 어떨까요? R1의 불량은 세 곳이고 spare column도 **세 개**입니다. 개수가 같으니 R1에 있는 불량만으로는 R1을 꼭 바꿔야 한다고 판단할 수 없습니다. 오히려 이 예에서는 R1을 바꾸면 수리에 실패하죠.

스도쿠를 풀 때 “여기에 이 숫자를 넣으면 저쪽 빈칸에는 뭘 넣지?” 하고 따져 보다가 모순을 발견한 적이 있을 겁니다. 이번엔 같은 식으로 **C1을 교체하지 않는다고 가정해 보세요.**

그러면 (R1, C1)과 (R2, C1)의 불량을 피하려고 R1과 R2를 둘 다 바꿔야 합니다. 그런데 spare row는 하나뿐입니다. 결국 C1은 불량이 가장 많은 줄은 아니지만, 반드시 교체해야 하는 줄입니다.

### 8. Fail map을 graph로 바꾸면 무엇이 보일까?

(R1, C5)에 있는 불량을 피하려면 R1과 C5 중 적어도 하나를 교체해야 합니다. 이 관계를 한눈에 볼 수 있도록 왼쪽에 R1, 오른쪽에 C5를 적고 둘을 선으로 이어 보세요. 나머지 불량도 같은 방식으로 표시하면 **불량 한 곳이 선 하나**로 바뀝니다.

이렇게 만든 graph에서 row나 column 하나를 나타내는 점이 **vertex**, 두 점을 잇는 선이 **edge**입니다. 모든 edge가 왼쪽의 row와 오른쪽의 column을 잇습니다. 같은 쪽에 있는 점끼리는 연결되지 않습니다. 이런 graph를 **bipartite graph**라고 합니다.

아래 그림은 A의 fail map을 graph로 옮긴 결과입니다. 불량이 없는 줄은 생략했습니다. Column은 순서만 바꿨고 번호는 원래대로입니다.

![A의 불량 네 곳을 edge 네 개로 옮기면 모든 edge의 한쪽 끝이 R1 또는 C1에 닿습니다.](/assets/img/posts/memory-repair/09.svg)
_왼쪽에서 동그라미로 표시한 (R1, C5)가 오른쪽의 보라색 선에 해당합니다. 원은 row, 사각형은 column입니다. 어느 선을 따라가 봐도 적어도 한쪽 끝에는 색을 채운 R1이나 C1이 있습니다._

줄 하나를 교체하는 건 graph에서 vertex 하나를 고르는 것과 같습니다. 불량을 모두 피하려면 각 edge의 두 끝점 중 적어도 하나는 선택해야 합니다. 이렇게 고른 vertex의 집합을 **vertex cover**라고 합니다. 메모리 수리에서는 한 가지 조건이 더 붙습니다. 왼쪽에서 고른 수는 spare row 수를, 오른쪽에서 고른 수는 spare column 수를 넘을 수 없습니다.

Lab 04에서는 7절에서 본 불량 일곱 곳을 다시 수리해 봅시다. Spare row는 하나, spare column은 세 개입니다. **Greedy**로 마지막 단계까지 진행한 뒤 **Exact**로 바꿔 보세요. 두 방법 모두 spare를 똑같이 썼는데, 왜 한쪽에서만 빨간 선이 남을까요?

이번에는 **조건으로 풀기**를 선택하고 R1과 C1을 차례로 눌러 보세요. 아직 줄을 교체한 건 아닙니다. 주황색 선을 따라가면 **지금 고른 줄을 그대로 쓸 때 대신 바꿔야 할 줄**이 보입니다. 이 모드에서는 그 줄들을 바꿀 spare가 모자랄 때만 지금 고른 줄을 교체할 수 있습니다. 이렇게 꼭 필요한 줄만 골라서 끝까지 풀 수 있을까요?

<div class="mr-lab tex2jax_ignore" data-local-editor-skip id="repair-deduction" data-mr="4" lang="ko"></div>

<details markdown="1">
<summary>왜 마지막에는 R2를 교체할 수밖에 없을까?</summary>

C1을 그대로 쓰려면 R1과 R2를 모두 교체해야 합니다. C2와 C3은 각각 R1과 R3에 불량이 있으니 어느 쪽을 그대로 쓰더라도 spare row가 두 개 필요합니다. Spare row는 하나뿐이므로 C1, C2, C3를 모두 교체해야 합니다.

그러고 나면 불량은 (R2, C4) 한 곳뿐입니다. R2와 C4 중 어느 쪽을 바꿔도 되지만 spare column은 이미 다 썼습니다. 이제는 R2를 바꾸는 수밖에 없습니다.

교체 순서는 달라도 됩니다. 중요한 건 한 줄을 교체할 때마다 남은 불량과 spare 수를 다시 세는 겁니다. 처음엔 R2를 그대로 둘 수 있을 것 같았지만, spare column을 다 쓰고 나니 선택의 여지가 없었죠.

반대로 이 방법으로 다음 수를 찾지 못했다고 해서 수리할 방법이 없다는 뜻은 아닙니다. 불량이 한 곳이고 spare가 종류별로 하나씩 있다면 꼭 바꿔야 하는 줄은 없습니다. Row와 column 중 어느 쪽을 바꿔도 되니까요.

</details>

<details markdown="1">
<summary>수리에 필요한 조건을 식 세 개로 정리하면</summary>

Row $i$와 column $j$의 교체 여부를 각각 $x_i$와 $y_j$로 표시합니다. 교체하면 1, 그대로 쓰면 0입니다. 불량 위치를 모은 집합을 $F$, spare row와 spare column의 개수를 각각 $s_R,s_C$라고 합시다.

$$
x_i+y_j\ge 1\qquad ((i,j)\in F)
$$

$$
\sum_i x_i\le s_R,\qquad \sum_j y_j\le s_C.
$$

첫 번째 식은 불량이 있는 cell마다 해당 row와 column 중 적어도 하나는 교체해야 한다는 뜻입니다. 둘 다 바꿔도 됩니다. 아래 두 식은 row와 column에 각각 몇 개까지 spare를 쓸 수 있는지 나타냅니다. 여러 줄을 묶어서 한꺼번에 교체하는 구조라면 그 묶음 하나를 vertex 하나로 보면 됩니다.

</details>

### 9. Matching으로 필요한 spare 수를 어떻게 알아낼까?

수리할 수 있다는 걸 증명하려면 불량을 모두 피할 수 있는 조합을 하나만 찾으면 됩니다. 반대로 **어떤 조합으로도 수리할 수 없다**는 건 어떻게 증명할까요?

Fail map에서 row도 다르고 column도 다른 불량 두 곳을 골라 보세요. 어떤 줄을 교체해도 이 두 곳을 한꺼번에 피할 수는 없습니다. 적어도 두 줄은 바꿔야 하죠.

Graph에서는 이렇게 끝점을 공유하지 않는 edge를 모은 집합을 **matching**이라고 합니다. [Hungarian algorithm](/posts/Hungarian-Algorithm-KR/)에서는 한 사람에게 한 가지 일만 맡기도록 사람과 일을 짝지었습니다. 여기서는 row와 column을 짝지어 **spare가 최소 몇 개 필요한지** 알아냅니다. 어느 줄을 교체할지까지 정한 건 아닙니다.

Row도 column도 겹치지 않는 불량을 세 곳 찾았다면 spare 두 개로는 수리할 수 없습니다. 표지의 A와 B에는 모두 (R1, C5)와 (R2, C1)에 불량이 있습니다. 이 둘과 row도 column도 겹치지 않는 불량을 한 곳 더 찾을 수 있을까요?

![A와 B 모두 R1과 C5, R2와 C1을 각각 짝지을 수 있습니다. A는 R1과 C1, B는 R1과 R2가 모든 edge를 포함하는 vertex cover입니다.](/assets/img/posts/memory-repair/10.svg)
_굵은 초록색 선 두 개가 matching이고, 색을 채운 두 점이 vertex cover입니다. 불량이 있는 row는 두 개뿐이고 둘 다 이미 짝이 있으니, 끝점이 겹치지 않는 선을 더 고를 수는 없습니다._

초록색 선 두 개를 보면 적어도 두 줄을 바꿔야 한다는 걸 알 수 있습니다. 색을 채운 점 두 개를 보면 실제로 두 줄이면 충분하다는 것도 알 수 있습니다. 이처럼 **maximum matching의 edge 수와 minimum vertex cover의 vertex 수는 같습니다.** 모든 bipartite graph에서 이 관계가 성립한다는 게 **Kőnig's theorem**입니다.

다만 이 정리로 알 수 있는 건 교체해야 할 줄의 **최소 개수**입니다. 그중 몇 개가 row이고 몇 개가 column인지는 알 수 없습니다. A는 R1과 C1을 하나씩 바꾸면 되지만 B는 R1과 R2를 모두 바꾸거나 C1과 C5를 모두 바꿔야 합니다. Row와 column을 하나씩 교체하는 방법으로는 안 됩니다.

<details markdown="1">
<summary>Spare의 종류를 따지지 않을 때, 왜 maximum matching의 크기만큼만 교체하면 될까?</summary>

끝점이 서로 겹치지 않도록 edge를 최대한 많이 고른 **maximum matching**을 하나 택합니다. 짝이 없는 row를 모두 출발점으로 삼습니다. Row에서 column으로 갈 때는 matching에 없는 선만, column에서 row로 돌아올 때는 matching에 있는 선만 따라갑니다. 더 갈 곳이 없을 때까지 번갈아 이동하면서 출발점과 거쳐 간 점을 모두 표시합니다.

이렇게 표시한 column에는 반드시 짝이 있습니다. 왜 그럴까요? 짝이 없는 column까지 갈 수 있다고 해 봅시다. 경로의 양 끝에는 짝이 없고, 그 사이에는 matching에 넣지 않은 선과 넣은 선이 번갈아 나타납니다.

이 경로에서만 선택을 뒤집어 보세요. 골랐던 선은 빼고 나머지를 넣으면, 중간에 있는 점은 짝이 바뀔 뿐 여전히 짝이 하나씩 있습니다. 여기에 양 끝점까지 새로 짝을 얻습니다. 처음보다 한 쌍이 늘어나니 처음에 고른 게 maximum matching이라는 가정과 모순입니다.

이제 **표시하지 않은 row**와 **표시한 column**을 고릅니다. 표시하지 않은 row에 연결된 선은 이미 한쪽 끝을 골랐습니다. 그럼 표시한 row에 연결된 선은 어떨까요? Matching에 없는 선이라면 그 선을 따라 반대편 column까지 갈 수 있습니다. Matching에 있는 선이라면 그 column에서 이 row로 올 때 지나온 선입니다. 어느 쪽이든 반대편 column에 표시가 있습니다. 따라서 모든 선에서 적어도 한쪽 끝을 골랐습니다.

Matching에 들어 있는 한 쌍을 보면 두 점 모두 표시가 있거나 둘 다 표시가 없습니다. 둘 다 표시돼 있으면 column만 고르고, 둘 다 표시가 없으면 row만 고릅니다. 어느 쪽이든 한 쌍에서 딱 한 점만 고르는 셈입니다. 짝이 없는 row는 출발점이라 모두 표시가 있고, 짝이 없는 column에는 표시가 없으니 어느 쪽도 고르지 않습니다. 이렇게 만든 vertex cover의 크기는 maximum matching의 크기와 같고, 이보다 적은 수로는 모든 선을 처리할 수 없습니다. [MIT의 matching 강의 노트](https://math.mit.edu/~goemans/18433S07/matching-notes.pdf)

</details>

### 10. 교체할 row를 먼저 고르면 나머지는 간단하다

실제로 쓸 수 있는 spare가 row와 column 하나씩이라면 어떤 조합이 가능한지 어떻게 찾을까요? **교체할 row를 정하고 나면 불량이 남은 column은 모두 바꿔야 합니다.** 이때 중요한 건 불량이 몇 곳이냐가 아니라 몇 개의 column에 걸쳐 있느냐입니다.

A와 B에서 불량이 있는 row는 R1과 R2뿐입니다. 따라서 row를 교체하지 않는 경우, R1만 교체하는 경우, R2만 교체하는 경우를 차례로 확인하면 됩니다. 처음부터 spare row를 꼭 써야 하는 건 아닙니다. 어떤 fail map은 column 하나로도 수리할 수 있으니까요.

![B에서는 row를 안 바꿔도, R1이나 R2를 골라도 C1과 C5가 필요합니다. A는 R1을 바꾸면 C1만 남습니다.](/assets/img/posts/memory-repair/row-choices.svg)
_파란색은 교체한 row, 주황색은 아직 불량이 남아 있어 바꿔야 하는 column입니다. A에서는 R1을 고르면 C1만 교체하면 되므로 여기서 탐색을 끝냅니다. B에서는 어느 경우든 column 두 개가 필요합니다._

코드에서 `take`는 교체할 row의 집합입니다. `need`에는 아직 불량이 남은 column 번호를 담습니다. 집합을 쓰면 같은 column에 불량이 여러 곳 있어도 한 번만 셉니다. 쓸 수 있는 spare row와 spare column의 개수는 각각 `sr`와 `sc`입니다. 함수는 두 조건을 모두 만족하는 조합을 찾는 즉시 그 조합을 반환합니다. 끝까지 찾지 못하면 `None`을 반환합니다.

```python
from itertools import combinations

def repair(faults, sr, sc):
    faults = set(faults)
    rows = sorted({r for r, c in faults})
    for k in range(min(sr, len(rows)) + 1):
        for choice in combinations(rows, k):
            take = set(choice)
            need = {c for r, c in faults if r not in take}
            if len(need) <= sc:
                return take, need
    return None

A = {(1, 1), (1, 5), (1, 6), (2, 1)}
B = A - {(1, 6)} | {(2, 5)}
assert repair(A, 1, 1) == ({1}, {1})
assert repair(B, 1, 1) is None
```

혹시 코드가 수리할 방법을 놓칠 수도 있을까요? 이 예에서는 정상인 row를 교체해도 불량이 줄지 않습니다. 불량이 있는 row 중에서 고를 수 있는 조합은 반복문이 모두 확인합니다. 어느 조합에서든 `need`에 든 column을 하나라도 빼면 불량이 남고, 전부 바꾸면 수리가 끝납니다. 따라서 이 코드로 방법을 찾지 못했다면 주어진 spare만으로는 수리할 수 없습니다.

<details markdown="1">
<summary>불량 한 곳을 골라 row를 바꿀 때와 column을 바꿀 때로 나눠 보면?</summary>

불량이 있는 row가 $m$개라면 최대 $\sum_{k=0}^{\min(m,s_R)}\binom{m}{k}$개의 조합을 검사합니다. Hash set을 쓰면 각 조합을 확인하는 데 평균 $O(1+\lvert F\rvert)$의 시간이 듭니다. Spare row가 하나라면 정상 cell이 백만 개 더 있어도 불량 목록은 $m+1$번만 훑으면 됩니다.

다른 방법도 있습니다. 아직 처리하지 않은 edge 하나를 골라서, 연결된 row를 바꾸는 경우와 column을 바꾸는 경우로 나눕니다. 어느 쪽이든 spare 하나를 쓰고 교체한 줄에 연결된 edge를 모두 지웁니다. 필요한 spare가 떨어진 쪽은 더 살펴볼 필요가 없습니다.

한 번에 하나씩 쓰므로 많아야 $s_R+s_C$번 선택합니다. 매번 두 갈래로 나뉘어도 끝까지 확인할 경우의 수는 최대 $2^{s_R+s_C}$개입니다. Must-repair 조건에 해당하는 줄부터 처리하고, matching의 크기가 남은 spare의 총개수보다 크면 그 조합은 더 살펴보지 않아도 됩니다. 남은 불량 위치와 spare 구성이 같다면 이전 계산 결과를 다시 쓸 수도 있습니다.

![R1을 골라도 column 두 개가 필요하고 C1을 골라도 row 두 개가 필요합니다.](/assets/img/posts/memory-repair/11.svg)
_(R1, C1)을 피하려면 두 방법 중 적어도 하나는 써야 합니다. 어느 쪽이든 spare가 모자라니 B는 row와 column 하나씩으로는 수리할 수 없습니다._

Spare row와 spare column의 개수를 미리 고정하지 않고 입력으로 받는다면, 수리 가능 여부를 판정하는 문제는 [NP-complete](https://web.eecs.umich.edu/~mazum/PAPERS-MAZUM/BISR-mem-layout.pdf)입니다. 교체할 줄이 주어졌을 때 그 조합으로 수리할 수 있는지 확인하기는 쉽습니다. 반면 어떤 입력이 들어와도 수리 가능 여부를 polynomial time 안에 판정하는 알고리즘은 아직 알려져 있지 않습니다. 앞에서처럼 spare가 몇 개 안 될 때는 계산이 한결 간단해집니다.

실제 칩에서는 불량 주소를 몇 개까지 기록할 수 있는지, 검사에 시간을 얼마나 쓸 수 있는지도 중요합니다. **제한 시간 안에 수리 방법을 찾지 못한 것과 수리가 불가능하다는 걸 증명한 것은 다릅니다.**

</details>

[Python notebook](/assets/notebooks/memory-repair.ipynb)에서는 가능한 fail map 512가지를 모두 만듭니다. $3\times3$ array에서 각 배치마다 spare 개수를 16가지 조합으로 바꿔 가며 두 방법의 판정이 brute force로 구한 결과와 같은지 확인합니다.

처음에 세운 검사 기준은 **어느 주소에서든 오류를 고치기 전에 읽은 값이 쓴 값과 같아야 한다**는 것이었습니다. B는 이 기준을 통과하지 못합니다. 그런데 잘못 읽은 bit가 있어도 카메라에 전달하기 전에 바로잡을 수 있다면 어떨까요?

## IV. 교체하지 못한 cell도 쓸 수 있을까?

### 11. 고장 난 cell에서 값을 제대로 읽었다면?

B에서 R1과 C1을 교체하면 (R2, C5)에만 불량이 남습니다. 이 cell은 항상 1로 읽힌다고 합시다. 공장에서는 미리 정해 둔 값을 썼으니 읽은 값이 맞는지 바로 확인할 수 있었습니다. **그런데 카메라가 윗줄을 읽을 때는 비교할 원본이 없습니다.**

![같은 row의 다섯 번째 자리에 1을 쓰면 맞게 읽히고 0을 쓰면 1로 잘못 읽힙니다.](/assets/img/posts/memory-repair/12.svg)
_같은 cell이 고장 나 있어도 어떤 값을 쓰느냐에 따라 읽을 때 오류가 생기기도 하고 생기지 않기도 합니다._

메모리에 `01100110`을 쓰고 다시 읽었더니 `01101110`이 나왔습니다. 카메라가 읽은 값만 보고 오류가 생겼다는 걸 알아낼 수 있을까요?

알 수 없습니다. 처음부터 `01101110`을 썼어도 **읽어 온 값이 똑같기 때문입니다.** 고장 난 위치를 알아도 원래 그 자리에 어떤 값을 쓰려고 했는지까지 알 수는 없습니다.

문제는 여덟 bit로 만들 수 있는 조합을 하나도 빠짐없이 데이터로 쓴다는 데 있습니다. 만약 처음부터 일부 조합은 쓰지 않기로 약속한다면 어떨까요? 쓰지 않기로 한 값이 읽히면 적어도 오류가 생겼다는 건 알 수 있겠죠.

### 12. Parity 검사 세 가지로 오류 위치를 찾는 법

먼저 한 자리를 **parity bit**로 정합니다. 이 자리까지 포함해서 1의 개수가 항상 짝수가 되도록 값을 정하는 겁니다. 어느 한 bit가 뒤집히면 결과는 늘 홀수입니다. 그래서 **오류가 생긴 건 알아도 어디서 틀렸는지는 모릅니다.**

이번에는 검사할 bit를 여러 묶음으로 나누되, **한 bit가 여러 묶음에 들어갈 수 있게** 해 봅시다. 각 자리가 어떤 검사에 참여하는지 그 조합을 모두 다르게 정하면, 한 bit가 틀렸을 때 어느 검사에서 걸렸는지만 보고도 위치를 알아낼 수 있습니다. [Hamming code](/posts/Error-Correcting-Codes-From-Scratch-KR/)가 이 원리를 이용합니다.

여덟 cell 중 네 개에만 데이터를 저장하고, 나머지 네 개는 오류를 확인하는 데 쓸 **check bit**로 남겨 둡니다. 이처럼 오류가 나더라도 원래 데이터를 복구할 수 있게 만든 코드를 **error-correcting code**(ECC)라고 합니다. Data bit와 check bit를 합친 한 묶음이 **codeword**입니다.

이 예에서는 같은 메모리에 저장할 수 있는 데이터가 절반으로 줄어듭니다. 카메라가 처리하는 pixel 수와 pixel당 bit 수를 예전과 똑같이 유지하려면 저장 공간이 두 배 필요합니다.

왼쪽부터 번호를 매기고 `1011`을 3, 5, 6, 7번 자리에 차례로 넣습니다. 처음 일곱 자리는 자리 번호를 이진수로 써 보면 어떤 검사에 포함되는지 알 수 있습니다. 예를 들어 $5=101_2$입니다. 따라서 5번 bit는 1번과 4번 검사에 들어가고 2번 검사에서는 빠집니다.

**왜 하필 1, 2, 4번을 check bit로 남겨 뒀을까요?** 이진수로 쓰면 각각 `001`, `010`, `100`입니다. 셋 다 한 가지 검사에만 들어갑니다. 그래서 1번 bit를 바꿔 첫 번째 묶음의 parity를 맞춰도 2번과 4번 검사에는 영향을 주지 않습니다. 나머지 두 묶음도 같은 식으로 parity를 맞춘 뒤, 마지막으로 8번 bit를 정해 전체 parity까지 맞춥니다.

아래 그림에서 맨 아래 줄을 가리고, 각 열에 점이 어디에 찍혀 있는지 비교해 보세요. 점의 위치가 똑같은 열은 없습니다.

![검사에 포함된 자리마다 점을 찍은 그림입니다. 5번은 1번과 4번 검사, 그리고 전체 parity 검사에 포함됩니다.](/assets/img/posts/memory-repair/13.svg)
_가로로 읽으면 각 검사에 어떤 bit가 들어가는지 알 수 있습니다. 세로로 읽으면 특정 bit가 뒤집혔을 때 어느 검사 결과가 달라지는지 보입니다. 맨 아래 줄은 모든 bit를 검사합니다._

**데이터를 쓸 때**는 그림을 가로로 한 줄씩 읽으면서 각 묶음의 parity를 짝수로 맞춥니다. 1번 검사에는 1, 3, 5, 7번 bit가 들어갑니다. 뒤의 세 자리는 `101`이니 이미 1이 두 개입니다. 따라서 1번 자리에는 0을 넣습니다.

2번과 4번 검사에 들어가는 data bit는 각각 `111`과 `011`이므로 check bit는 차례로 1과 0입니다. 이제 전체를 세어 봐도 짝수이므로 마지막 자리에는 0을 넣습니다. 완성된 codeword는 `01100110`입니다.

**데이터를 읽을 때** ECC decoder가 받는 건 여덟 bit뿐입니다. 공장에서 만든 fail map도 원본 데이터도 없습니다. `01101110`을 읽으면 1번과 4번 검사에서 홀수가 나옵니다. 두 검사 번호를 더하면 $1+4=5$입니다. 이렇게 계산한 값을 **syndrome**이라고 합니다. 전체 parity는 이 합에 넣지 않고 따로 확인합니다.

5번 bit 하나만 뒤집히면 1번과 4번 검사에서 홀수가 나오고 전체 parity도 홀수로 바뀝니다. 그런데 거꾸로 검사 결과가 이렇다고 해서 5번 bit 하나만 틀렸다고 단정할 수 있을까요? 이 decoder는 한 codeword에서 **한 bit가 틀리면 고칠 수 있고 두 bit가 틀리면 오류를 검출할 수 있습니다.** 이건 decoder가 보장하는 성능이지, 실제로 오류가 두 곳까지만 생긴다는 뜻은 아닙니다.

일단 틀린 곳이 많아야 두 곳이라고 가정합시다. 오류가 없거나 두 곳이면 전체 parity는 짝수입니다. 그런데 지금은 홀수이니 한 곳만 틀렸습니다. 이때는 syndrome이 가리키는 5번 bit를 출력에서 뒤집으면 `1011`을 복구할 수 있습니다. 고장 난 cell 자체는 여전히 1로 읽힙니다.

_앞의 회로도에서 D5는 다섯 번째 I/O 선을 가리켰습니다. 아래 ECC 실습에서는 **data bit** 네 개에 D1부터 D4까지 번호를 붙였습니다. 이 중 D2를 다섯 번째 자리인 C5에 저장합니다._

<details markdown="1">
<summary>세 가지 검사로 일곱 자리를 어떻게 구별할까?</summary>

처음 일곱 자리의 번호를 이진수로 써 보세요. 맨 오른쪽 자릿수가 1이면 1번 검사에 포함됩니다. 2번과 4번 검사도 각각 해당 자릿수를 보면 됩니다. 한 bit가 뒤집히면 그 위치를 이진수로 썼을 때 1이 있는 자릿수에 해당하는 검사에서만 결과가 달라집니다. 여덟 번째 bit는 전체 parity 검사에만 들어갑니다.

```python
def syndrome(bits):
    s = 0
    for i, b in enumerate(bits[:7], 1):
        if b == "1":
            s ^= i  # XOR adds binary digits without a carry
    return s, bits.count("1") % 2

assert syndrome("01100110") == (0, 0)
assert syndrome("01101110") == (5, 1)
assert syndrome("01001110") == (6, 0)
```

XOR 결과를 이진수로 보면 각 자릿수는 해당 묶음에 1이 홀수 개 있을 때만 1입니다. 여덟 번째 bit는 세 가지 묶음에 모두 들어가지 않으므로 자리 번호를 0으로 간주합니다. 서로 다른 두 자리는 번호가 다르니 XOR 결과도 반드시 0이 아닙니다. 오류가 한 곳인지 두 곳인지는 전체 parity로 구별합니다.

</details>

### 13. 같은 codeword에서 한 bit가 더 뒤집히면?

5번은 여전히 고장 난 상태입니다. 데이터를 읽기 직전에 3번 bit까지 뒤집혔다고 합시다. 이제 `01001110`이 읽힙니다. 두 bit가 모두 첫 번째 묶음에 들어가므로 이 묶음의 parity는 다시 짝수가 됩니다. 나머지 두 묶음에서만 홀수가 나옵니다. 이번에는 syndrome이 $5\mathbin{\oplus}3=6$입니다. 동그라미 안의 더하기 기호는 XOR입니다. 각 묶음에 두 bit 중 하나만 들어 있을 때 검사 결과가 달라진다는 뜻입니다.

여기서 **6번 bit를 뒤집으면 안 됩니다.** 전체 parity는 짝수인데 syndrome은 0이 아닙니다. 오류가 많아야 두 곳이라면, 정확히 두 곳이 틀렸다는 뜻입니다.

그런데 읽어 온 `01001110`에서 3번과 5번을 뒤집으면 `01100110`이 되고, 2번과 4번을 뒤집으면 `00011110`이 됩니다. 둘 다 올바른 codeword인데 담고 있는 데이터는 서로 다릅니다. Fail map을 받지 않는 decoder로는 둘 중 어느 쪽이 원본인지 알 수 없습니다.

R2를 미리 교체해 뒀다면 3번 bit가 뒤집혀도 원래 값을 알아낼 수 있었을까요? 처음에 있던 spare row는 이미 R1에 썼으니, 이번에는 **spare row를 하나 더 넣은 설계**와 비교해 봅시다. R1과 C1은 교체한 상태로 두고, 두 번째 spare row로 R2까지 교체합니다. 같은 데이터를 새로 쓴 뒤 앞에서처럼 3번 bit를 뒤집습니다.

![R1과 C1을 이미 교체한 상태에서 3번이 뒤집힙니다. 원래 R2에서는 두 곳이 틀리지만 두 번째 spare row에서는 한 곳만 틀립니다.](/assets/img/posts/memory-repair/14.svg)
_위에서는 3번과 5번이 모두 틀립니다. 아래에서는 5번이 정상이라서 3번만 고치면 됩니다. Output은 고친 codeword 전체입니다. 이 중 data bit 네 개를 뽑아 카메라에 `1011`을 전달합니다._

이처럼 한 bit 오류는 고치고 두 bit 오류는 검출하는 방식을 **SECDED**(single-error correction, double-error detection)라고 합니다. 한 bit만 틀렸는데 전체 parity 검사에서만 오류가 나왔다면 마지막 bit가 뒤집힌 겁니다. 읽는 순간 한 codeword에서 틀린 곳이 두 곳 이하라면 다음 네 가지 경우로 구분할 수 있습니다.

| Syndrome | 전체 parity | 처리 방법 |
|:--|:--|:--|
| 0 | 짝수 | 그대로 사용 |
| 0 아님 | 홀수 | 해당 자리 반전 |
| 0 | 홀수 | 8번 반전 |
| 0 아님 | 짝수 | 두 bit 오류 보고 |

우선 R2를 교체하지 않은 채로 `1011`을 저장하고 decoder를 껐다 켜 보세요. 메모리에 저장하는 여덟 bit는 똑같아도 카메라가 받는 값은 다릅니다. 이제 SECDED를 켜고 **추가 오류**에서 3번 bit를 뒤집어 보세요. 어느 검사 결과가 달라졌나요?

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="5" lang="ko"></div>

추가 오류는 그대로 두고 두 번째 data bit만 1로 바꿔서 `1111`을 만들어 보세요. 이제 5번에 쓰려는 값과 고장 난 cell에서 읽히는 값이 일치합니다. 3번만 고치면 되죠. 다시 `1011`을 넣으면 두 곳이 틀립니다.

마지막으로 **두 번째 spare row**를 선택하세요. 같은 데이터를 다시 쓰고 같은 위치의 bit를 뒤집어도 이번에는 원래 값을 복구할 수 있습니다. **어떤 데이터를 저장하든 한 bit가 뒤집히면 그 자리를 찾아 고칠 수 있습니다.**

처음부터 spare row가 두 개였다면 R1과 R2만 바꿔도 충분합니다. 여기서는 R2를 교체한 효과만 비교하려고 C1은 양쪽 모두 교체한 상태로 뒀습니다.

<details markdown="1">
<summary>Decoder도 5번이 불량이라는 걸 안다면?</summary>

공장에서는 이미 불량 위치를 알아냈습니다. 이 정보를 decoder에도 알려 주면 5번은 건너뛰고 나머지 일곱 bit만 비교할 수 있습니다. 이처럼 어떤 값이 들어가야 할지는 모르지만 어느 자리를 빼고 보면 되는지는 아는 경우를 **erasure**라고 합니다.

5번을 빼고 비교하면 읽어 온 `01001110`과 원래 값 `01100110`은 3번만 다릅니다. 반면 다른 후보인 `00011110`과는 여전히 2번과 4번이 다릅니다. 혹시 한 곳만 다른 후보가 또 있을까요?

이 예에서 서로 다른 두 codeword를 비교하면 적어도 네 자리가 다릅니다. 한 곳이나 세 곳만 다르면 전체 parity가 달라지고, 두 곳만 다르면 세 가지 묶음별 검사 중 적어도 하나는 결과가 달라지기 때문입니다.

따라서 한 자리를 빼고 비교해도 적어도 세 곳은 다릅니다. 그런데 두 후보가 모두 읽은 값과 한 곳에서만 다르다면, 두 후보끼리 비교했을 때 다른 자리는 많아야 두 곳입니다. 적어도 세 곳은 달라야 하니 두 후보가 동시에 남을 수 없습니다. 나머지 일곱 자리 중 틀린 곳이 많아야 한 곳이라면 이렇게 원본을 하나로 정할 수 있습니다. [Notebook](/assets/notebooks/memory-repair.ipynb)에서 가능한 모든 데이터를 넣어 확인할 수 있습니다.

반면 실습처럼 **불량 위치를 모르는 decoder**는 세 곳에서 오류가 나도 한 곳만 틀렸다고 판단할 수 있습니다. 정상 codeword에서 1, 2, 3번만 뒤집히면 syndrome은 0이고 전체 parity는 홀수입니다. Decoder는 8번을 뒤집고 한 bit 오류를 고쳤다고 판단하지만, 실제로 내보내는 데이터는 틀립니다. Controller의 [single-error flag](https://onlinedocs.microchip.com/oxy/GUID-8EEC42D5-8494-4492-9C61-54942C8844FE-en-US-1/GUID-CC19C7AB-09BD-40CD-A522-FDB43CCCCA4B.html)도 decoder의 판정 결과를 알려 줄 뿐, 실제로 몇 bit가 뒤집혔는지 따로 세어 본 결과는 아닙니다. 네 곳이 바뀌면 아예 다른 정상 codeword가 되기도 합니다.

같은 위치에서 계속 오류가 보고되면 남겨 둔 spare를 나중에 배정하는 설계도 있습니다. [Su, Yeh, Wu의 연구](https://researchoutput.ncku.edu.tw/en/publications/an-integrated-ecc-and-redundancy-repair-scheme-for-memory-reliabi/)가 한 예입니다. 지금 읽어 온 값을 고치는 일과 다음 오류까지 고칠 수 있도록 메모리를 수리하는 일은 다릅니다.

</details>

#### 딱 한 줄만 교체한다면 어디를 고를까?

**Map B에 spare row와 spare column이 하나씩** 있던 처음 조건으로 돌아가 봅시다. 둘 중 하나만 쓸 수 있다면 어느 쪽을 고르시겠어요? R1과 C1 중 어느 쪽을 바꿔도 불량 두 곳을 피할 수 있습니다. 그렇다면 카메라에 전달되는 값도 똑같을까요?

한 row에 여덟 bit짜리 codeword 하나를 저장합니다. Check bit를 포함해 불량으로 표시된 cell은 각각 특정한 값으로 고정돼 있고 서로 영향을 주지 않는다고 가정합니다. 이번에 따져 볼 건 **추가 오류가 없을 때 어떤 데이터든 복구할 수 있느냐**입니다. 지금 읽는 pixel 값은 우연히 맞았어도 다음 값은 틀릴 수 있으니까요.

![Map B에서 R1만 교체하면 R2에 불량이 두 곳 남습니다. C1만 교체하면 R1과 R2에 한 곳씩 남습니다.](/assets/img/posts/memory-repair/map-ecc.svg)
_불량이 있는 두 row만 그렸습니다. 빨간 원은 교체하지 못한 불량입니다. 아래쪽에서만 두 불량이 서로 다른 codeword에 하나씩 들어갑니다._

R1만 교체하면 R2의 C1과 C5는 여전히 불량입니다. 두 자리 모두 항상 1로 읽힌다고 합시다. 앞에서 쓴 `01100110`은 두 자리가 모두 0이어야 하는데, 읽어 보면 `11101110`입니다. 두 bit가 틀렸으니 이 decoder로는 고칠 수 없습니다. 가능한 데이터 16가지를 모두 써 보면 R2에서는 12가지만 복구할 수 있습니다.

반대로 C1만 교체하면 두 row 모두 C5에서만 오류가 날 수 있습니다. 이번에는 **어느 row에 쓰든 16가지 모두** 복구할 수 있습니다. Notebook에서 두 경우를 직접 비교해 보세요.

<details markdown="1">
<summary>R2에서 복구할 수 없는 데이터 네 가지는 무엇일까?</summary>

두 자리에서 모두 잘못된 값을 읽으려면 C1과 C5에 쓸 값이 둘 다 0이어야 합니다. C5에는 D2가 들어가므로 D2는 0입니다. C1은 D1, D2, D4의 parity를 맞추는 check bit입니다. D2가 0일 때 C1도 0이 되려면 D1과 D4가 같아야 합니다. 둘 다 0이거나 둘 다 1이면 되고, D3는 어느 쪽이든 상관없습니다. 이 조건에 맞는 데이터는 `0000`, `0010`, `1001`, `1011`입니다.

</details>

<div class="mr-lab tex2jax_ignore" data-local-editor-skip id="repair-ecc" data-mr="3" data-ecc="true" lang="ko"></div>

먼저 **Spare + ECC**에서 **추가 오류 없음**을 선택하세요. 처음에 선택돼 있는 R1을 다시 눌러 취소하고 C1을 누르세요. 불량은 여전히 두 곳이지만 이번에는 서로 다른 row에 하나씩 남습니다. C1 대신 C5를 골라도 R1과 R2에 불량이 한 곳씩 남습니다.

**C1을 바꿔도, C5를 바꿔도 spare 하나면 충분합니다.** C1을 바꾸면 불량이 남는 자리가 data bit이고, C5를 바꾸면 check bit라는 차이만 있습니다. 어느 쪽이든 한 bit만 틀리면 SECDED로 고칠 수 있습니다. **해답 보기**에서 C1을 보여 주는 건 두 방법 중 C1을 먼저 찾았기 때문입니다.

#### 사용 중에 한 bit가 더 뒤집혀도 복구할 수 있을까?

C1을 교체한 뒤에는 남은 불량 cell에서 잘못된 값을 읽어도 decoder가 바로잡아 줬습니다. 그런데 이때 이미 한 bit가 틀렸습니다. 같은 word를 읽는 동안 다른 자리까지 하나 더 틀려도 원래 데이터를 복구할 수 있을까요?

**해답 보기**를 눌러 C1을 교체한 상태에서, 이번에는 **추가 오류 없음**을 **추가 오류 하나까지**로 바꿔 보세요. 불량 위치는 그대로인데 R1과 R2의 막대가 한 칸씩 늘어나면서 세로선을 넘어갑니다.

막대는 **각 word에서 틀릴 수 있는 bit 수의 상한**을 나타냅니다. 불량이 남은 자리는 전부 세지만, 쓰려던 값과 같아서 실제로는 오류가 나지 않는 자리도 있을 수 있습니다. R1과 R2에서 동시에 오류가 난다는 뜻은 아닙니다. R1에서 한 bit가 더 틀리는 경우와 R2에서 한 bit가 더 틀리는 경우를 따로 따져 보는 겁니다. 둘 중 한 경우라도 복구를 보장할 수 없으면 이 조건을 통과하지 못합니다.

교체 후 $i$번째 codeword에 남은 불량 수를 $f_i$라고 합시다. 같은 word에서 이와 별개로 정상인 자리도 최대 $e$곳까지 틀릴 수 있다고 가정합니다. 다음 조건을 만족하면 어떤 데이터를 쓰더라도 실습에서 쓴 SECDED decoder로 원본을 복구할 수 있습니다.

$$
\max_i f_i + e \le 1.
$$

직접 불량을 표시하다 보면 한 줄이 전부 불량일 수도 있습니다. 추가 오류는 정상인 자리에서만 생긴다고 했으니 이때는 더 뒤집힐 자리가 없습니다. 그래서 막대의 길이는 $\min(8,f_i+e)$로 표시합니다. 여덟 칸에서 멈춰도 한 bit까지 고칠 수 있다는 판정 기준은 그대로입니다.

추가 오류가 없다면($e=0$) C1을 교체했을 때 한 word에 남는 불량은 많아야 한 곳이므로 **PASS**입니다.

한 곳이 더 틀릴 수 있다면($e=1$) 어떨까요? 고장 난 cell에서 이미 잘못된 값을 읽었는데 같은 word에서 다른 bit까지 뒤집히면 두 곳이 틀립니다. 오류를 검출할 수는 있어도 원래 pixel 값은 알아낼 수 없습니다. 그래서 **FAIL**입니다. 매번 잘못 읽는다는 뜻이 아니라, 어떤 경우에도 원래 값을 복구할 수 있어야 한다는 조건을 만족하지 못한 겁니다.

$e=1$인 상태에서 **해답 보기**를 눌러 보세요. 이제는 **Spare만 사용**할 때처럼 불량이 한 곳도 남지 않아야 합니다. B에서는 row와 column을 하나씩 어떻게 골라도 불량이 남습니다.

**Spare rows**를 2로 바꾸고 다시 풀어 보세요. 불량이 있는 두 row를 모두 교체하고 나면 어느 word에서 한 bit가 뒤집혀도 고칠 수 있습니다. **Lab 03 불러오기**를 누르면 앞에서 직접 만든 fail map으로도 같은 비교를 해 볼 수 있습니다. [Manufacturing yield와 soft error에 대한 보호 성능의 관계](https://www.cs.cmu.edu/~nikos.hardavellas/papers/2007_2DCoding_MICRO.pdf#page=3)

<details markdown="1">
<summary>ECC를 쓰면 교체할 줄을 고르는 방법도 달라질까?</summary>

이번엔 교체할 column을 먼저 고르고 각 row에 불량이 몇 곳씩 남았는지 셉니다. ECC를 쓰지 않는다면 불량이 하나라도 남은 row는 전부 바꿔야 합니다. 다른 row를 바꿔 봐야 이 row의 불량은 그대로이기 때문입니다.

ECC를 쓰고 추가 오류가 없다면 불량이 두 곳 이상 남은 row만 바꾸면 됩니다. 하지만 $e=1$이면 각 row에 남겨 둘 수 있는 불량 수는 다시 0이 됩니다.

`faults`는 불량 좌표의 집합이고, `cols`는 쓸 수 있는 spare 개수 안에서 교체하기로 한 column의 집합입니다. 한 row에 남겨도 되는 불량 수 `allowed`를 0 또는 1로 정합니다. 아래 코드는 10절의 B에서 C1을 교체한 뒤 어느 row를 추가로 바꿔야 하는지 알려 줍니다.

```python
from collections import Counter

def required_rows(faults, cols, allowed):
    counts = Counter(r for r, c in faults if c not in cols)
    return {r for r, n in counts.items() if n > allowed}

B = {(1, 1), (1, 5), (2, 1), (2, 5)}
assert required_rows(B, {1}, 0) == {1, 2}
assert required_rows(B, {1}, 1) == set()
```

여기서는 한 row에 한 codeword가 들어가니 row별로 불량을 세면 됩니다. 그런데 바로 옆에 있는 두 cell에 서로 다른 codeword의 bit를 저장하면 어떻게 될까요?

</details>

## V. 이웃한 두 cell에서 동시에 오류가 난다면

### 14. 입자가 지나간 뒤에도 왜 잘못된 값이 남을까?

지금까지는 고장 난 cell 말고도 다른 곳에서 bit가 하나 더 뒤집힐 수 있다고 가정했습니다. 멀쩡하던 cell에서 어떻게 오류가 날까요?

먼저 앞에서 본 stuck-at-1을 떠올려 보세요. 0을 몇 번이고 다시 써도 소용이 없습니다. 이렇게 고장이 지속되는 경우를 **permanent fault**라고 합니다. 꼭 값이 하나로 고정돼야만 하는 건 아닙니다. 한 cell에 값을 쓸 때마다 옆 cell의 값까지 바뀌는 현상도 permanent fault일 수 있습니다.

Cell 자체는 멀쩡한데 저장된 값만 바뀌는 경우도 있습니다. 예를 들어 고에너지 입자가 silicon을 지나가면서 **electron-hole pair**가 생길 수 있습니다. 이런 **particle strike**로 생긴 전하 중 일부가 한쪽 storage node에 모이는 현상을 **charge collection**이라고 합니다. 그 결과로 해당 node의 전압이 달라질 수 있습니다. 이때 두 inverter가 원래 상태로 돌아오면 문제가 없습니다. 반대로 Q와 QB가 뒤바뀐 상태로 안정되면 입자가 지나간 뒤에도 feedback 때문에 잘못된 값이 그대로 남습니다. 이렇게 cell이 손상되지 않고 데이터만 바뀌는 오류를 **soft error**라고 합니다. [TI의 SRAM 오류 설명](https://www.ti.com/lit/an/spracc0a/spracc0a.pdf)

![처음 읽을 때는 stuck-at 불량이 있는 cell과 soft error가 난 cell 모두 값이 틀립니다. 같은 값을 다시 쓰면 정상인 cell에만 원래 값이 저장됩니다.](/assets/img/posts/memory-repair/15.svg)
_그림에서는 data bit 하나만 따라갑니다. 같은 codeword의 나머지 bit는 모두 정상입니다. ECC로 전체를 검사해서 고치면 두 경우 모두 올바른 값이 나옵니다. 이 값을 다시 써 보면 정상인 cell에만 제대로 저장됩니다._

그렇다면 ECC로 고친 값을 메모리에 다시 써 두면 어떨까요? 저장된 word를 검사해서 고칠 수 있는 오류는 고친 뒤 다시 쓰는 작업을 **scrubbing**이라고 합니다. 첫 번째 오류가 남아 있는 시간이 짧아지니 같은 word에 오류가 두 개 쌓일 가능성도 작아집니다. 다만 cell 자체가 고장 났다면 다시 써도 소용이 없습니다. 읽는 도중에 오류를 고쳤을 때 자동으로 다시 써 주는지는 controller에 따라 다릅니다. [오류 정정 후 write-back을 지원하는 예](https://onlinedocs.microchip.com/oxy/GUID-8EEC42D5-8494-4492-9C61-54942C8844FE-en-US-1/GUID-CC19C7AB-09BD-40CD-A522-FDB43CCCCA4B.html)

ECC로 오류를 하나 고쳤다고 해서 원인까지 알 수 있는 건 아닙니다. 특정 VDD나 온도에서만 문제가 생기는 cell이라면 같은 조건에서 다시 오류가 날 수 있습니다. 시간이 지나면서 transistor 특성이 변하는 **aging** 때문에 cell의 **operating margin**이 줄어들기도 합니다. 예를 들어 예전에는 잘 읽히던 VDD에서 이제는 값을 제대로 읽지 못할 수도 있습니다.

### 15. 이웃한 cell에 서로 다른 codeword를 나눠 담는 이유

이번에는 불량이 없는 메모리에 여덟 bit짜리 codeword 두 개를 올바르게 저장했다고 합시다. 여기서 A와 B는 앞에서 본 fail map의 이름이 아니라 **두 codeword의 이름**입니다. A3은 A의 세 번째 bit를 뜻합니다.

한 번의 particle strike로 이웃한 두 cell의 값이 동시에 뒤집혔다고 합시다. 이처럼 한 번에 여러 cell의 값이 바뀌는 현상을 **multiple-cell upset**(MCU)이라고 합니다. 그중 두 bit 이상이 같은 word에 속하면 그 word에는 **multiple-bit upset**(MBU)이 생깁니다. 그런데 바로 옆에 있는 두 bit를 꼭 같은 word에 넣어야 할까요?

![가로 여덟 칸, 세로 두 줄에 A와 B를 한 줄씩 저장하거나 번갈아 저장합니다. 윗줄 세 번째와 네 번째 cell이 동시에 뒤집힙니다.](/assets/img/posts/memory-repair/16.svg)
_두 그림에서 오류가 난 위치는 같습니다. 위에서는 A3과 A4가 함께 바뀌지만 아래에서는 A2와 B2가 하나씩 바뀝니다._

SECDED는 codeword별로 오류를 검사합니다. A에서 두 bit가 틀리면 오류를 검출할 수만 있고 고칠 수는 없습니다. 그런데 이웃한 cell에 A와 B의 bit를 번갈아 저장해 두면 어떨까요? 읽을 때 A와 B를 따로 모아 보면 각각 한 bit씩만 틀립니다. 그러면 둘 다 고칠 수 있습니다. 이렇게 서로 다른 word의 bit를 섞어 배치하는 방법을 **bit interleaving**이라고 합니다.

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="6" lang="ko"></div>

**가로로 두 개**를 선택하고 A와 B의 배치를 바꿔 보세요. 이번에는 **세로로 두 개**를 선택해 C3에서 위아래로 붙어 있는 두 cell의 값을 뒤집어 봅시다. A와 B를 번갈아 배치하면 오히려 A2와 A6이 함께 틀립니다. 반대로 한 row에 한 word씩 저장하면 오류가 A와 B에 하나씩 생깁니다. 정사각형 모양으로 네 칸을 고르면 어떻게 될까요? 어느 쪽으로 배치해도 A와 B에서 두 bit씩 틀립니다.

#### 그래도 한 번에 한 word를 읽을 수 있을까?

A와 B를 번갈아 배치한 그림에서 A만 따라가 보세요. A1부터 A4까지는 첫 번째 row에, A5부터 A8까지는 두 번째 row에 있습니다. 3절의 회로는 한 번에 한 row만 선택하므로 **A 하나를 읽는 데 두 번 접근해야 합니다.** 매 cycle마다 pixel 하나를 처리해야 하는 카메라라면 속도가 문제가 될 수 있습니다.

그럼 column 수를 두 배로 늘려서 두 word를 **같은 row에** 넣으면 어떨까요? A와 B의 bit를 번갈아 저장하고, 이웃한 두 column마다 mux 하나를 연결합니다. 여덟 mux가 모두 같은 신호에 따라 왼쪽을 고르면 A가, 오른쪽을 고르면 B가 한 번에 나옵니다.

![한 row에 있는 16개 cell을 두 개씩 묶어 여덟 mux에 연결합니다. 그림에는 1, 2, 8번 쌍만 표시했습니다. 공통 신호 S로 홀수 또는 짝수 column을 선택합니다.](/assets/img/posts/memory-repair/column-mux.svg)
_`S=0`이면 홀수 column에서 A를, `S=1`이면 짝수 column에서 B를 읽습니다. Mux로 들어가는 선 하나는 한 column의 read path입니다. 어느 쪽을 읽든 켜는 wordline은 같습니다._

이제 wordline을 한 번만 켜도 한 word를 읽을 수 있습니다. 대신 wordline이 길어지고 신호가 mux를 지나는 시간인 **mux delay**도 추가됩니다. 어느 쪽이 유리한지는 어떤 위치에서 오류가 함께 나는지, 한 word를 얼마나 빨리 읽어야 하는지에 따라 달라집니다. [SRAM cache의 physical interleaving, 2.2절](https://www.cs.cmu.edu/~nikos.hardavellas/papers/2007_2DCoding_MICRO.pdf)

같은 wordline에 연결된 cell 여러 개에 제조 불량이 있다면 spare row 하나로 모두 교체할 수 있습니다. 반면 SECDED로 여러 곳에서 생긴 오류를 모두 고치려면 codeword마다 틀린 bit가 하나 이하여야 합니다. Spare row를 쓸 때는 불량이 어느 row에 있는지가, ECC로 고칠 때는 오류가 어느 codeword에 있는지가 중요합니다.

방금 본 soft error는 메모리를 사용하는 동안 언제든 생길 수 있습니다. 공장에서 만든 fail map에 표시되는 건 **제조 검사에서 불량으로 판정된 위치**입니다. 이 정보만으로는 사용 중에 어디서 얼마나 자주 soft error가 날지 알 수 없습니다. 그럼 공장에서 확인한 불량만 놓고 보면 spare 덕분에 검사를 통과하는 메모리가 얼마나 늘어날까요?

## VI. Spare를 몇 개 넣는 게 좋을까?

### 16. Spare row 하나로 메모리를 얼마나 더 살릴 수 있을까?

처음에 봤던 1 Mibit 메모리로 돌아가 봅시다. 크기는 $R=C=1024$이고 각 cell의 불량 여부는 서로 독립입니다. Spare는 모두 정상이라고 가정하고, ECC 없이 spare만으로 수리했을 때의 array yield를 구해 보겠습니다.

우선 row만 교체할 수 있다고 합시다. 불량이 네 곳이라도 한 줄에 몰려 있으면 spare row 하나면 됩니다. 반면 불량이 전부 다른 줄에 있으면 네 개가 필요합니다. 그러니 이번에 셀 건 불량 cell이 몇 개인지가 아니라 **불량이 있는 row가 몇 개인지**입니다.

한 row에 있는 $C$개 cell이 모두 정상일 확률은 $q=(1-p)^C$입니다. 따라서 그 row를 교체해야 할 확률은 $1-q$입니다. Spare row만 $s$개 있을 때의 yield를 $Y_{s,0}$로 쓰겠습니다. 아래 첨자는 순서대로 spare row와 spare column의 개수입니다.

불량이 있는 row가 정확히 $k$개라면 어느 줄에 불량이 있는지를 고르는 방법은 $\binom Rk$가지입니다. 고른 줄에는 각각 한 곳 이상 불량이 있어야 하고 나머지는 모두 정상이어야 합니다. 각 row는 서로 다른 cell로 이뤄져 있고 각 cell의 불량 여부가 서로 독립이므로 줄마다 구한 확률을 곱할 수 있습니다. 그중 spare로 수리할 수 있는 경우의 확률을 모두 더하면 yield가 나옵니다.

$$
Y_{s,0}=\sum_{k=0}^{s}\binom Rk (1-q)^k q^{R-k}.
$$

그럼 spare row를 처음 하나 넣었을 때 새로 통과하는 건 어떤 메모리일까요? 딱 한 줄에만 불량이 있는 메모리입니다. 그 한 줄에 불량이 열두 곳 있어도 상관없습니다. 어느 줄에 불량이 생겨도 되므로 yield는 $R(1-q)q^{R-1}$만큼 오릅니다.

![Spare row 수에 따른 array yield와 row, column을 하나씩 교체할 때의 array yield 비교](/assets/img/posts/memory-repair/17.svg)
_불량 확률이 백만분의 일이면 첫 번째 spare row로 yield가 약 37%p 오르고 두 번째로 약 19%p 더 오릅니다. 아래쪽 눈금에서는 두 줄을 교체할 수 있는 설계끼리 yield 차이만 확대해 보여 줍니다._

| Spare | 추가 cell 수 | Array yield |
|:--|--:|--:|
| 없음 | 0 | 35.04% |
| Row 하나 | 1,024 | 71.81% |
| Row 둘 | 2,048 | 91.07% |
| Row와 column 하나씩 | 2,049 | 91.09% |
| Row 셋 | 3,072 | 97.80% |

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="7" lang="ko"></div>

앞에서는 row와 column을 하나씩 교체할 수 있으면 yield가 적어도 **91.06%**라고 했습니다. 그런데 표에는 **91.09%**라고 나와 있네요. 처음에는 불량이 두 곳 이하인 메모리만 셌기 때문입니다. 이번에는 Map A처럼 불량이 더 많아도 두 줄만 바꾸면 되는 경우까지 포함했습니다.

그렇다면 spare row를 두 개 넣었을 때와는 얼마나 차이가 날까요? 불량 확률이 백만분의 일이면 약 **0.02%p**에 불과합니다. 불량이 두 곳까지라면 어느 쪽이든 수리할 수 있으니, 차이가 나려면 적어도 세 곳은 불량이어야 합니다. 게다가 이렇게 큰 array에서 무작위로 세 곳을 고르면 그중 두 곳이 같은 row나 column에 있을 확률도 낮습니다. 실습에서 불량 확률을 바꿔 가며 아래 그래프가 어떻게 달라지는지 확인해 보세요.

<details markdown="1">
<summary>Row와 column을 하나씩 바꿔서 수리할 수 있는 경우를 빠짐없이 세려면?</summary>

한 변의 길이가 $n$인 정사각형 array에서 row와 column을 하나씩 고르면 십자 모양이 됩니다. 이 십자 안에 불량이 모두 들어오도록 두 줄을 고를 수 있으면 수리에 성공합니다.

계산을 간단히 하려고 각 fail map이 나올 확률을 불량이 하나도 없을 확률 $Y_0$로 나누겠습니다. 정상인 한 곳을 불량으로 바꿀 때마다 확률을 계산하는 식에서 $1-p$가 $p$로 바뀝니다. 따라서 불량이 $k$곳인 특정 fail map의 상대 확률은 $t^k$입니다. 여기서 $t=p/(1-p)$입니다. 어떤 자리가 정상이든 불량이든 상관없다면 두 경우를 더해 $1+t$를 곱하면 됩니다.

먼저 불량이 없거나 한 곳뿐인 경우를 셉니다. 다음은 불량이 두 곳 이상이고 모두 한 줄에 있는 경우입니다. 한 줄을 골라 그 안에서 가능한 경우를 모두 더한 뒤, 앞에서 이미 센 경우를 빼면 됩니다. 여기까지의 합은 다음과 같습니다.

$$
L=1+n^2t+2n\big[(1+t)^n-1-nt\big].
$$

불량이 한 줄에 다 들어가지 않으면 십자의 중심부터 고릅니다. 중심을 뺀 가로줄과 세로줄에 각각 불량이 적어도 한 곳은 있어야 합니다. 중심은 정상이든 불량이든 상관없습니다. $u=(1+t)^{n-1}-1$로 두면 이 경우의 합은 다음과 같습니다.

$$
D=n^2(1+t)u^2.
$$

그런데 불량 두 곳이 서로 다른 row와 column에 있으면 같은 배치를 두 번 세게 됩니다. 두 곳이 직사각형의 대각선 양 끝에 있다고 생각해 보세요. 나머지 두 꼭짓점 중 어디를 중심으로 잡아도 십자가 두 불량을 모두 지납니다.

세 곳 이상일 때도 그럴까요? 두 십자가 row도 column도 공유하지 않으면 두 십자가 만나는 곳은 딱 두 곳입니다. 한 줄을 공유한다면 겹치는 부분은 그 한 줄뿐이고, 그 줄에만 불량이 있는 경우는 이미 $L$에서 셌습니다. 그래서 $D$에서는 불량이 세 곳 이상인 배치를 중복해서 셀 일이 없습니다.

![대각선에 불량 두 곳이 있으면 십자를 두 가지로 그릴 수 있지만, 한쪽 중심에 불량을 추가하면 한 가지만 남습니다.](/assets/img/posts/memory-repair/18.svg)
_Row와 column을 두 개씩 고르면 직사각형 하나가 정해집니다. 대각선이 두 개이므로 중복해서 센 두 경우를 빼 줍니다._

$$
Y_{1,1}=Y_0\left[L+D-2\binom n2^2 t^2\right].
$$

$3\times3$ array에서 $p=1/2$이면 512가지 배치가 나올 확률이 모두 같습니다. 위 식에 따르면 이 중 178가지가 검사를 통과합니다. Notebook에서는 모든 배치를 하나씩 수리해 보고 같은 결과가 나오는지 확인합니다.

</details>

### 17. 남는 spare를 다른 bank에서 쓸 수 있을까?

지금까지는 spare row로 어느 줄이든 교체할 수 있었습니다. 이번에는 메모리를 두 블록으로 나눠 따로 읽고 쓸 수 있게 만들어 봅시다. 이런 블록을 **bank**라고 합니다. 각 bank에는 그 안에서만 쓸 수 있는 spare row를 하나씩 둡니다.

검사해 보니 bank A의 두 row에 불량이 네 곳 있고 bank B는 모두 정상입니다. 교체해야 할 줄도 두 개, spare도 두 개입니다. 그런데 A에서 한 줄을 교체하고 나면 남는 spare는 B에 있습니다. 이걸로는 A의 나머지 한 줄을 교체할 수 없습니다.

![Bank A에서 두 row를 교체해야 하지만 자체 spare는 하나뿐입니다. 두 bank가 spare를 공유하면 모두 교체할 수 있습니다.](/assets/img/posts/memory-repair/19.svg)
_✓는 교체한 덕분에 피한 불량이고 ×는 아직 남은 불량입니다. 두 spare를 모두 A에서 쓰려면 A의 주소로 두 번째 spare에도 데이터를 읽고 쓸 수 있어야 합니다._

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="8" lang="ko"></div>

**Bank당 한 row씩**을 선택해 보세요. 교체할 줄은 여전히 두 개지만 이번에는 bank마다 자기 spare를 쓰면 됩니다. **A의 한 row**와 **A의 한 column**도 비교해 보세요. 불량이 네 곳으로 같아도 같은 wordline에 몰려 있으면 한 줄만 교체하면 됩니다. 반면 같은 column을 따라 네 row에 걸쳐 있으면 spare 두 개를 공유해도 모자랍니다. Spare를 공유하려면 두 bank 중 어느 쪽에서도 spare를 선택할 수 있도록 selector와 data path를 설계해야 합니다.

#### Spare를 공유하면 array yield가 얼마나 오를까?

앞의 $1024\times1024$ 메모리를 $512\times1024$ 크기의 bank 두 개로 나눕니다. Bank마다 spare row를 하나씩 두는 설계와 두 bank가 spare row 두 개를 공유하는 설계를 비교해 봅시다. 추가되는 cell은 어느 쪽이든 **2,048개**입니다. 처음처럼 $p=10^{-6}$이고 각 cell의 불량 여부는 서로 독립입니다. Spare는 모두 정상이고 ECC는 쓰지 않습니다.

Bank A와 B에서 교체해야 할 **row 수**를 각각 세어 $(a,b)$로 표시합시다. Bank마다 spare를 따로 쓰면 $a\le1$이고 $b\le1$이어야 합니다. 두 bank가 spare를 공유하면 $a+b\le2$이기만 하면 됩니다. 아래 그림에서 두 설계의 합격 여부가 달라지는 칸은 어디일까요?

![Bank A에서 불량이 있는 row 수를 세로축에, B에서 불량이 있는 row 수를 가로축에 표시했습니다. Spare를 공유하면 (2, 0)과 (0, 2)도 통과합니다.](/assets/img/posts/memory-repair/bank-yield.svg)
_파란 칸은 두 설계 모두 통과합니다. 빗금 친 칸은 spare를 공유할 때만 통과합니다. 각 칸의 숫자는 전체 메모리 중 그 경우가 차지하는 비율을 따로 반올림한 값입니다. 한 bank에서 세 줄 이상 교체해야 하면 두 설계 모두 불합격이므로 그림에서 뺐습니다._

**Bank 하나**에서 정확히 $k$개의 row를 교체해야 할 확률을 $P_k$라고 합시다. Spare를 따로 쓰는 경우 각 bank에서 교체할 줄이 없거나 한 줄뿐이어야 합니다. 한쪽 bank의 합격 여부는 다른 쪽에 영향을 주지 않으므로 두 bank가 모두 통과할 확률은 다음과 같습니다.

$$
Y_{\rm local}=(P_0+P_1)^2\approx81.45\%.
$$

한 bank에서 두 줄을 교체해야 하는데 **다른 bank에는 불량이 없다면** 어떨까요? Spare를 공유하면 남는 spare까지 써서 두 줄 모두 교체할 수 있습니다. 두 줄을 교체할 곳은 A일 수도 있고 B일 수도 있습니다. 이 두 경우가 그림에서 빗금을 친 두 칸입니다. 각각의 확률은 $P_2P_0$로 약 4.81%입니다.

$$
Y_{\rm shared}=Y_{\rm local}+2P_2P_0
$$

Spare를 공유할 때의 array yield는 **91.07%**입니다. 어느 row든 두 줄까지 교체할 수 있으니 16절과 같은 결과입니다. 두 설계의 yield 차이는 **9.62%p**로, 메모리 1,000개를 만들면 약 96개가 더 통과하는 셈입니다. Cell 수는 같아도 spare를 공유하는 쪽은 회로와 배선이 더 필요합니다.

<details markdown="1">
<summary>두 설계의 yield를 직접 계산해 보려면?</summary>

Bank를 나눠도 한 줄에 들어가는 cell 수는 그대로입니다. 한 row에 불량이 없을 확률도 여전히 $q=(1-p)^{1024}$입니다. Bank 하나에는 row가 $m=512$개 있으므로 앞서 전체 array를 계산할 때와 같은 방법을 쓰면 됩니다.

$$
P_k=\binom{m}{k}(1-q)^k q^{m-k}.
$$

여기에 $k=0,1,2$를 차례로 대입합니다. 두 설계의 yield 차이만 구하려면 두 bank 중 한쪽을 고르고 그 안에서 두 줄을 고르면 됩니다. 두 줄에는 각각 불량이 적어도 한 곳 있어야 하고 두 bank의 나머지 줄은 모두 정상이어야 합니다.

$$
2P_2P_0=2\binom{m}{2}(1-q)^2 q^{2m-2}.
$$

```python
from math import comb, log1p, exp, expm1

m, p = 512, 1e-6
log_q = 1024 * log1p(-p)
bad = -expm1(log_q)  # 1 - q, even for small p
P0, P1, P2 = [comb(m, k) * bad**k * exp((m-k)*log_q)
              for k in range(3)]
local = (P0 + P1)**2
shared = local + 2 * P2 * P0
print(f"{local:.2%}, {shared:.2%}")
```

</details>

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-mr="9" lang="ko"></div>

불량이 늘어날수록 한 bank에서 두 번째 spare까지 필요한 경우도 늘어날 것 같습니다. 그렇다면 공유할 때와 공유하지 않을 때의 yield 차이도 계속 커질까요? 불량 확률을 0 ppm에서 1 ppm으로, 다시 5 ppm까지 올리면서 **다른 bank에는 불량이 없어야 한다**는 조건에 주목해 보세요. 처음에는 한 bank에서 spare가 두 개나 필요한 경우가 드뭅니다. 불량 확률이 올라가면 한쪽에서만 두 줄을 교체해야 하는 경우도 늘어납니다. 그런데 더 올라가면 두 bank를 합쳐 **세 줄 이상 교체해야 하는** 메모리가 많아집니다. 그때는 spare를 공유해도 소용이 없습니다.

앞서 불량 확률이 1 ppm일 때 spare row 두 개 중 하나를 spare column으로 바꿔 설계해도 yield는 **0.02%p**밖에 달라지지 않았습니다. 이 예에서는 어떤 종류의 spare를 넣느냐보다 어느 bank에서 쓸 수 있느냐가 훨씬 중요했던 셈입니다. 불량이 주로 어디에 생기느냐에 따라 결과는 달라질 수 있습니다.

그래서 실제로 설계를 비교할 때는 제조 검사에서 얻은 fail map에 수리 알고리즘을 적용해 봅니다. 이때는 bank가 어디서 나뉘는지, 회로에서 한 번에 어디까지 교체할 수 있는지도 반영해야 합니다. Spare 자체가 고장 났다면 쓸 수 있는 목록에서 뺍니다.

예를 들어 sense amplifier가 고장 났다면 해당 I/O path를 통째로 교체해서 해결할 수도 있습니다. 하지만 같은 sense amplifier에 연결된 row만 바꿔 봐야 소용이 없습니다. 여러 row와 column이 함께 쓰는 control logic이 고장 났다면 어떤 spare로도 수리하지 못할 수 있습니다. 불량 확률이 백만분의 일이라는 숫자만으로는 이런 차이를 알 수 없습니다.

### 18. Spare를 넣으면 면적과 비용이 얼마나 늘어날까?

먼저 cell 수부터 세어 봅시다. Row가 $R$개, column이 $C$개인 메모리에 spare row $s_R$개와 spare column $s_C$개를 추가합니다. 두 spare가 만나는 자리까지 채운 뒤 원래 cell 수를 빼면 다음과 같습니다.

$$
\Delta N=(R+s_R)(C+s_C)-RC
$$

$$
=s_R C+s_C R+s_Rs_C.
$$

![가로 여덟 칸 세로 네 줄인 메모리에 row로 여덟 칸, column으로 네 칸, 모서리에 한 칸이 더 생깁니다.](/assets/img/posts/memory-repair/20.svg)
_Spare row에 여덟 개, spare column에 네 개, 두 줄이 만나는 모서리에 한 개가 더 필요합니다. 같은 bit의 row와 column을 모두 교체하면 모서리에 있는 cell을 씁니다._

앞의 정사각형 array에 spare row 하나를 추가하면 **cell 수**가 0.0977% 늘어납니다. Row 두 개면 0.1953%, row와 column을 하나씩 넣으면 0.1954%입니다.

그렇다고 메모리 전체 면적도 이 비율만큼 늘어나는 건 아닙니다. 주소를 비교하는 **address comparator**, 원래 쓸 곳과 spare 중 하나를 고르는 **selector**, 교체 정보를 저장할 공간이 필요합니다. Test logic과 배선도 면적을 차지합니다. 회로를 추가하면 load가 커질 수 있고, selector를 거치는 데도 시간이 걸립니다. 이런 **selection delay**까지 감안해도 카메라가 매 cycle마다 새 pixel을 받을 수 있는지 확인해야 합니다.

#### 교체하는 줄 수가 적을수록 비용도 적게 들까?

Spare를 **설계에 몇 개 넣을지**와 수리할 때 **그중 몇 개를 쓸지**는 다른 문제입니다. 칩을 만들 때는 실제로 쓰지 않을 spare도 미리 넣어 둡니다. 두 spare가 만나는 자리를 빼고도 row 하나에 $C$개, column 하나에 $R$개의 cell이 필요하고 selector의 구조도 서로 다릅니다. 일단 칩을 만들고 나면 어느 spare를 쓰든 면적은 달라지지 않습니다.

수리할 때는 어떤 spare를 남겨 둘지가 더 중요할 수 있습니다. 나중을 위해 spare row를 아껴 두고 싶다면 row를 교체하는 비용을 더 높게 잡으면 됩니다. 뒤에 나오는 퍼즐 3에서는 row 하나에 3점, column 하나에 2점을 매깁니다. Row 세 개를 교체하면 9점인데 column 네 개를 교체하면 8점입니다. 한 줄 더 교체하는 쪽이 오히려 비용이 적게 듭니다. 그럼 두 종류를 섞어 쓰면 더 아낄 수 있을까요?

<details markdown="1">
<summary>가능한 수리 방법 중에서 비용이 가장 적게 드는 조합을 찾으려면?</summary>

8절에서처럼 교체할 줄에 해당하는 $x_i,y_j$만 1로 둡니다. 불량을 모두 피하면서 두 종류의 spare를 각각 주어진 개수 안에서 써야 합니다. Row와 column 하나를 교체하는 비용을 각각 양수 $c_R,c_C$로 두면 이 조건을 만족하는 조합 중 아래 값이 가장 작은 조합을 찾으면 됩니다.

$$
\min_{x,y} \left(c_R\sum_i x_i+c_C\sum_j y_j\right).
$$

두 비용이 모두 1이면 교체하는 줄이 가장 적은 조합을 찾는 문제와 같습니다. 10절의 코드에서 수리할 방법을 하나 찾자마자 멈추지 말고, 지금까지 찾은 조합 중 비용이 가장 적게 드는 조합을 기록해 두면 됩니다. 교체할 row를 고른 뒤에도 불량이 남은 column은 전부 바꿔야 합니다. 그 외의 column을 더 바꾸면 비용만 늘어납니다. [Notebook](/assets/notebooks/memory-repair.ipynb)에서 두 종류를 섞어 쓰는 경우까지 확인할 수 있습니다.

</details>

ECC를 쓰면 spare와는 별도로 **check bit를 저장할 공간**이 필요합니다. 앞의 예에서는 data bit 네 개에 check bit도 네 개나 필요했습니다. 일반적인 extended Hamming code로 64 bit를 보호할 때는 오류 위치를 찾는 check bit 일곱 개에 전체 parity bit 하나를 더합니다. 저장 공간이 12.5% 더 필요한 셈입니다.

Check bit를 저장하는 cell에도 불량이 생길 수 있고, encoding과 decoding에는 시간과 에너지가 듭니다. 카메라에 넣을 수 있는 cell 수가 정해져 있다면 check bit가 차지하는 만큼 저장할 수 있는 pixel 수도 줄어듭니다.

<details markdown="1">
<summary>데이터 64 bit에 왜 Hamming check bit가 일곱 개 필요할까?</summary>

Data bit가 $b$개, Hamming check bit가 $h$개라면 $b+h$개 자리 중 한 곳이 틀린 경우와 어느 곳도 틀리지 않은 경우를 구별해야 합니다. 그래서 $2^h\ge b+h+1$이어야 합니다. 데이터가 64 bit라면 $2^6=64$로는 부족합니다. 하지만 $2^7=128$이면 구별해야 할 72가지 경우에 서로 다른 번호를 붙일 수 있습니다. 여기에 전체 parity bit까지 포함하면 실제로 저장하는 길이는 72 bit입니다.

</details>

<details markdown="1">

<summary>칩 면적이 커져도 양품 한 개당 원가가 내려갈 수 있을까?</summary>

Silicon wafer 한 장에 칩을 여러 개 만듭니다. 이때 칩 하나를 **die**라고 합니다. 용량과 속도, reliability 조건이 같은 두 설계를 비교해 봅시다. 한 장당 평균 몇 개의 die가 검사를 통과할까요? Wafer 한 장을 만드는 비용을 이 개수로 나누면 양품 한 개당 제조 원가를 추정할 수 있습니다.

$$
C_{\rm good}\approx\frac{C_{\rm wafer}}{D\,Y_{\rm die}}.
$$

$D$는 wafer 한 장에서 나오는 전체 die 수이고, $Y_{\rm die}$는 그중 **칩 검사를 모두** 통과하는 비율인 **die yield**입니다. Spare를 추가하면서 칩 면적이 커져 wafer 한 장에서 나오는 die가 980개로 줄었다고 합시다. 원래는 한 장에서 1,000개가 나왔고 그중 80%가 양품이었습니다.

Wafer 한 장을 만드는 비용이 같다면 예전보다 양품이 더 많이 나와야 개당 원가가 내려갑니다. 즉, 새 설계의 die yield가 $800/980\approx81.63\%$를 넘어야 합니다. Test time이나 packaging 비용까지 고려하면 결과가 달라질 수 있습니다. 또 메모리가 정상이어도 다른 회로가 고장 나면 칩 전체는 불량이므로 앞에서 구한 array yield를 die yield 자리에 그대로 넣을 수는 없습니다.

</details>

이제 처음 질문으로 돌아가 봅시다. 불량이 한 곳이라도 있었던 65%는 전부 버려야 할까요?

처음에 가정한 조건으로 메모리 **1,000개**를 만들면 약 350개는 수리하지 않아도 검사를 통과합니다. Spare row와 spare column을 하나씩 넣으면 **약 561개를 더 살릴 수 있습니다.** 수리해도 처음 검사 기준을 통과하지 못하는 건 약 89개입니다.

처음에 본 카메라처럼 한 곳만 고장 났다면 그 줄을 spare row로 교체하고 다시 검사하면 됩니다. 다른 검사까지 통과했다면 그 bit 하나 때문에 칩을 버릴 이유는 없습니다.

그럼 Map B는 어떨까요? 앞에서 가정한 stuck-at 불량 외에 다른 오류가 없다면 C1만 바꾸고 SECDED를 써도 됩니다. 하지만 사용 중에 한 bit가 더 뒤집혀도 복구할 수 있어야 한다면 답이 달라집니다. 같은 word에서 고장 난 자리와 새로 뒤집힌 자리가 모두 틀리면 **읽은 값만으로는** 이 decoder가 원래 데이터를 알아낼 수 없습니다. Spare row와 spare column이 하나씩뿐인 B는 이 조건을 통과하지 못합니다. 지금 카메라 화면에 pixel 하나가 제대로 보인다고 해서 다음번에도 올바른 값이 나올 거라고 보장할 수는 없는 겁니다.

## 메모리 수리 퍼즐 다섯 문제
{: #repair-puzzles }

스도쿠를 풀 때 어떤 칸에 들어갈 수 있는 숫자가 하나뿐이라면 그 칸부터 채우면 됩니다. 메모리를 수리할 때도 꼭 바꿔야 하는 줄부터 찾으면 한결 쉽습니다. **이 row를 그냥 두면 어느 column을 대신 바꿔야 할까요?**

첫 번째 문제에서는 **spare row 하나와 spare column 두 개**를 쓸 수 있습니다. 줄을 고르기 전에 R1을 그대로 쓰려면 column을 몇 개나 교체해야 할지 세어 보세요. R3을 그대로 쓴다면 어떨까요? 둘 중 한쪽은 spare column 두 개로는 부족합니다.

교체할 줄의 번호를 누르세요. 다시 누르면 선택이 취소됩니다. ✓는 교체한 덕분에 피한 불량이고 ×는 아직 남은 불량입니다. 막히면 **힌트**를 눌러 보세요. 지금까지 고른 줄에 따라 질문이 달라집니다. **다음 힌트**를 누르면 한 단계 더 자세한 설명이 나옵니다.

첫 두 문제는 [Lab 04](#repair-deduction)처럼 꼭 교체해야 하는 줄부터 찾아보세요. 세 번째 문제에서는 일단 수리에 성공한 뒤 다른 조합으로 비용을 더 줄일 수 있는지 따져 보세요.

네 번째 문제를 다 풀었다면 교체한 줄은 그대로 두고 같은 word에서 한 bit가 더 틀려도 되는지 확인해 보세요. 마지막 문제에서는 두 bank가 **교체할 column 번호만** 공유합니다. 번호 하나를 고를 때마다 양쪽에서 어느 불량이 사라지는지 살펴보세요.

<div class="mr-lab tex2jax_ignore" data-local-editor-skip data-repair-puzzle lang="ko"></div>

<details markdown="1">
<summary>마지막 두 문제는 왜 풀이가 다를까?</summary>

첫 문제에서 R1을 그대로 쓰려면 R1에 불량이 있는 column을 모두 바꿔야 합니다. 반면 네 번째 문제에서는 추가 오류가 없다고 가정하므로 각 word에 불량이 한 곳씩 남아도 됩니다. 값을 잘못 읽어도 ECC로 고칠 수 있으니까요. 그러니 불량이 가장 많은 column부터 찾을 필요는 없습니다. **R4와 R5에 모두 불량이 있는 column**을 바꾸면 두 row에 불량이 한 곳씩만 남습니다.

17절에서 spare를 공유하면 한 bank에 남는 spare row를 다른 bank에서 쓸 수 있었습니다. 마지막 퍼즐에서는 **spare column은 각자 쓰되, 교체할 column 번호는 같아야 합니다.** 이 번호를 저장하는 작은 회로를 register라고 합니다. 각 bank의 column selector가 같은 register에서 교체할 column 번호를 읽습니다.

예를 들어 C2를 고르면 A는 A의 spare column으로, B는 B의 spare column으로 각자의 C2를 교체합니다. 데이터를 다른 bank로 보내지는 않습니다. Row는 bank마다 따로 고를 수 있습니다.
</details>

## 연습문제

<details markdown="1">
<summary>1. 처음 검사에서 탈락한 메모리 중 불량이 딱 한 곳인 메모리는 얼마나 될까요?</summary>

불량이 정확히 한 곳일 확률을 적어도 한 곳이 불량일 확률로 나누면 $P(K=1)/(1-Y_0)\approx56.57\%$입니다. 전체 메모리 중에서가 아니라 처음 검사에서 탈락한 메모리 중에서 구한 비율입니다.

</details>

<details markdown="1">
<summary>2. R2와 C5를 모두 교체했습니다. 주소 00을 읽을 때 어느 spare를 쓸까요?</summary>

R1의 wordline을 그대로 켜고 D5에만 spare column을 씁니다. 반면 주소가 `01`이면 두 spare가 만나는 자리에서 다섯 번째 bit를 읽습니다.

</details>

<details markdown="1">
<summary>3. Map B의 네 불량 중 아무거나 한 곳을 지우면 row와 column 하나씩으로 수리할 수 있을까요?</summary>

네. 우선 불량이 두 곳 남은 row를 교체합니다. 다른 row에는 불량이 한 곳뿐이니 그 자리를 지나는 column을 교체하면 됩니다.

</details>

<details markdown="1">
<summary>4. 7절의 예제와 퍼즐 2에서 똑같이 R3부터 교체하면 둘 다 수리할 수 있을까요?</summary>

7절에서는 안 됩니다. 하나뿐인 spare row를 R3에 쓰고 나면 네 column에 모두 불량이 남는데 spare column은 세 개뿐입니다. 반면 퍼즐 2에서는 spare row가 세 개이고 spare column이 하나입니다. R3을 교체한 뒤 R1, R2와 C3까지 바꾸면 수리할 수 있습니다.

퍼즐 2에서 불량이 없는 C1을 가리고 보세요. 7절의 fail map에서 가로와 세로를 맞바꾼 모양입니다. 원래 세 row가 퍼즐에서는 차례로 C2, C3, C4에 해당합니다. Spare row와 spare column의 개수도 맞바뀌었습니다. 따라서 원래 불량이 가장 많았던 R1에 해당하는 건 퍼즐의 R3이 아니라 **C2**입니다.

</details>

<details markdown="1">
<summary>5. Syndrome이 0이고 전체 parity가 홀수입니다. 마지막 bit를 바꿔도 될까요?</summary>

틀린 곳이 많아야 두 곳이라고 가정할 수 있을 때는 바꿔도 됩니다. 그렇지 않으면 전체 parity bit 하나만 틀렸는지, 1, 2, 3번이 한꺼번에 틀렸는지 구별할 수 없습니다.

</details>

<details markdown="1">
<summary>6. Lab 06에서 정사각형 모양으로 네 bit가 뒤집혔습니다. A와 B를 번갈아 배치하면 모두 고칠 수 있을까요?</summary>

아닙니다. 위아래 두 row에서 각각 A와 B가 한 bit씩 틀립니다. Codeword별로 모아 보면 A도 두 bit, B도 두 bit가 틀렸으니 양쪽 모두 오류를 검출할 수만 있고 고칠 수는 없습니다.

</details>

<details markdown="1">
<summary>7. 두 줄을 더 넣을 수 있다면 spare row만 두 개 넣을까요, row와 column을 하나씩 넣을까요?</summary>

같은 column에서 네 row에 걸쳐 불량이 생기면 column을 교체할 수 있는 쪽이 유리합니다. Map B라면 row 두 개가 낫습니다. 실제 설계에서는 어떤 불량이 얼마나 자주 나오는지, 교체 회로에 면적이 얼마나 필요한지, 용량이 같을 때 수리를 마친 뒤에도 timing 조건을 만족하는지 비교해야 합니다.

</details>

<details markdown="1">
<summary>8. 17절에서 bank A에 불량 cell이 두 곳이고 B는 정상이라면 spare row 두 개를 공유하는 게 유리할까요?</summary>

A의 두 불량이 서로 다른 row에 있을 때만 유리합니다. 같은 row에 있으면 bank마다 spare를 하나씩만 둬도 수리할 수 있습니다. 반면 서로 다른 row에 있으면 $(2,0)$에 해당하므로 두 bank가 spare를 공유해야 수리할 수 있습니다.

</details>

**코딩 문제.** [Notebook](/assets/notebooks/memory-repair.ipynb)에서 먼저 교체할 줄을 찾아 주는 함수를 만들어 보세요. 수리할 방법이 없을 때는 불가능하다고 알려 줘야 합니다.

다음은 비용입니다. Row 하나를 교체하는 비용은 3, column 하나는 2입니다. 두 종류의 spare를 각각 두 개씩 쓸 수 있다면 Map A를 수리하는 최소 비용은 얼마일까요?

마지막으로 실습의 ECC 판정 조건을 구현해 보세요. 추가 오류가 없을 때 Map B에서 spare column 하나면 충분하지만 spare row 하나로는 부족하다는 걸 코드로 확인할 수 있나요? 더 큰 array에 적용하기 전에 예시 풀이와 결과를 비교해 보세요.
