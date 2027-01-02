---
title: "BTE에서 MS-BTE로: Confinement, Subband, 전류 계산"
description: "좁은 wire에서는 transverse confinement로 subband가 생깁니다. MS-BTE로 각 subband의 occupation이 이동과 scattering에 따라 어떻게 달라지는지 계산하고, 그 분포에서 density와 전류를 구합니다."
date: 2026-11-08 09:00:00 +0900
categories: [Physics, Quantum Transport]
tags: [quantum-transport, boltzmann-equation, nanowire, numerical-methods, python, semiconductor, subband]
topic: quantum-transport
lang: ko
translation_key: multi-subband-boltzmann-transport-from-scratch
math: true
interactive_labs: [msbte]
pin: false
image:
  path: /assets/img/posts/2026-11-06-multi-subband-bte/cover.png
  alt: "MS-BTE의 주요 식. Subband energy와 occupation의 변화를 구하고, 양방향 occupation의 차이로 전류를 계산합니다."
  width: 1600
  height: 1000
  mobile_path: /assets/img/posts/2026-11-06-multi-subband-bte/cover-mobile.png
  mobile_width: 960
  mobile_height: 1320
  fit: contain
  hide_caption: true
---

[Read in English]({{ site.baseurl }}/posts/Multi-Subband-Boltzmann-Transport-From-Scratch/) / [Python reference]({{ site.baseurl }}/assets/code/multi-subband-bte.py) / [Executable notebook]({{ site.baseurl }}/assets/notebooks/multi-subband-bte-ko.ipynb)

도선의 한 단면을 지나는 전자를 세어 봅시다. 1초 동안 오른쪽으로 지나간 전자 수와 왼쪽으로 지나간 전자 수가 같으면 전류는 0입니다. 이제 오른쪽 contact는 그대로 두고 왼쪽 contact에서 오른쪽으로 움직이는 전자를 더 많이 주입합니다. 도선 안의 potential을 일정하게 유지하면 전자가 가질 수 있는 에너지는 그대로입니다. 그런데도 오른쪽으로 지나가는 전자가 더 많아지면 전류가 흐릅니다.

전자가 가질 수 있는 에너지를 안다고 해서 어느 state에 전자가 있는지까지 알 수는 없습니다. Spin까지 지정한 state 하나에 전자가 있을 확률을 **occupation**이라고 합니다. 도선의 짧은 구간에서 오른쪽으로 움직이는 전자를 생각해 볼까요? 특정 state에서 이 구간으로 들어오는 전자가 나가는 전자보다 많으면 그 state의 occupation이 커집니다. 반면 collision으로 전자가 왼쪽으로 방향을 바꾸면 오른쪽으로 가는 state의 occupation은 줄고 왼쪽으로 가는 state의 occupation은 늘어납니다. 이 두 효과를 함께 나타내는 식이 **Boltzmann transport equation (BTE)**입니다.

시료가 충분히 크면 보통 3차원 공간에서의 위치와 wavevector로 전자의 운동을 나타냅니다. 그런데 아주 가느다란 wire에서는 단면을 가로지르는 방향의 운동을 다르게 생각해 볼 수 있습니다. 양자역학에서 배운 ‘상자 속 입자’를 떠올려 보세요. 벽에서 wavefunction이 0이어야 한다면 벽 사이에 들어갈 수 있는 standing wave의 모양은 정해져 있습니다. 단면에서 이런 모양 하나하나를 **transverse mode**라고 합니다. 한 mode 안에서도 전자가 wire를 따라 얼마나 빠르게 움직이느냐에 따라 총에너지는 달라집니다. 한 mode에서 전자가 가질 수 있는 에너지 범위를 **subband**라고 합니다.

단면의 모양과 potential이 길이 방향으로 일정하다면 어느 단면에서나 같은 mode를 쓸 수 있습니다. 각 mode의 모양도 한 번만 구하면 됩니다. 같은 폭에 반파장이 더 많이 들어가려면 파장이 짧아져야 하고, 그만큼 운동 에너지도 커집니다. 그래서 contact에서 들어오는 전자의 에너지가 낮으면 처음 몇 개의 mode에 전자가 몰릴 수 있습니다.

가령 에너지가 가장 낮은 두 mode만 남겨도 충분하다고 합시다. 그러면 wire를 따라 위치를 한 곳 고르고 길이 방향의 wavevector와 spin을 정할 때마다 저장할 occupation은 두 개뿐입니다. 이처럼 각 subband의 occupation에 대해 BTE를 쓴 식이 **multi-subband Boltzmann transport equation (MS-BTE)**입니다. [Noei et al., Sec. 2][noei]

같은 mode 안에서도 오른쪽으로 움직이는 전자가 왼쪽으로 움직이는 전자보다 많을 수 있습니다. 이런 차이가 어떻게 생기는지 알아보기 위해 우선 wire를 따라 움직이는 방향만 생각해 봅시다.

## 1. 이동과 collision을 함께 계산하는 BTE

우선 전자가 $x$축을 따라 움직이는 경우만 생각합니다. 시간 $t$에 위치 $x$, wavevector $k$ 부근의 local state가 얼마나 채워져 있는지를 **spin 하나당** $f(x,k,t)$로 나타냅니다. 이 값에는 단위가 없으며, fermion의 경우 $0\le f\le1$입니다. Occupation이 0.3이면 같은 조건에서 측정을 반복할 때 그 state에 전자가 있을 확률이 30%라는 뜻입니다. 소자 안의 전자 중 30%가 그곳에 모여 있다는 뜻은 아니지요. 모든 state의 occupation을 더하면 평균 전자 수를 얻습니다. 따라서 이 합이 1이 되도록 정규화하지 않습니다.

위치와 momentum을 좌표로 쓰는 공간을 **phase space**라고 합니다. 여기서 momentum 변수는 $\hbar k$입니다. 각 좌표는 특정 위치와 momentum 부근에 모인 wavepacket이나 state 집합을 나타냅니다. 두 물리량의 정확한 eigenvalue를 동시에 정한다는 뜻은 아닙니다. **Semiclassical description**에서는 에너지와 scattering 확률은 quantum mechanics로 구하고, collision 사이의 이동은 wavepacket 중심의 근사적인 운동식으로 계산합니다. 이 근사를 쓰려면 packet의 폭이 충분히 좁아서 그 안에서 potential이 거의 변하지 않아야 합니다. 동시에 위치와 momentum의 분포 폭은 uncertainty relation을 만족해야 합니다. [Xiao, Chang, and Niu, Secs. IV-V][wavepacket]

Packet의 velocity가 $v$이고 force $F$가 작용하면 $\dot x=v$, $\hbar\dot k=F$입니다. 가장 간단한 1차원 BTE는 다음과 같습니다.

$$
\partial_t f + v\partial_x f
+\frac{F}{\hbar}\partial_k f=C[f].
\tag{1}
$$

왼쪽 첫 항은 위치 $x$와 wavevector $k$를 고정하고 본 occupation의 시간 변화율입니다. 두 번째 항은 packet이 속도 $v$로 이동하는 효과를, 세 번째 항은 force 때문에 wavevector가 $F/\hbar$의 비율로 변하는 효과를 나타냅니다. 오른쪽은 collision에 따른 occupation의 변화율입니다. 네 항 모두 단위는 시간의 역수입니다.

에너지가 같고 각각 전자 한 개를 수용할 수 있는 두 state를 생각해 보세요. 전자가 한 state에서 다른 state로 옮겨 가도 에너지는 바뀌지 않습니다(**elastic exchange**). 도착할 state가 비어 있는지 따지기 전의 transition-rate coefficient가 양방향 모두 $r$로 같다고 가정합니다(**reciprocal exchange**). 이때 첫 번째 state의 occupation 변화율은 $r(f_2-f_1)$입니다. 이 값이 음수라면 첫 번째 state에서 줄어든 만큼 두 번째 state의 occupation이 늘어납니다. 도착할 state가 비어 있어야 한다는 조건까지 반영하면 왜 이렇게 간단한 식이 나오는지는 9절에서 확인할 수 있습니다.

식의 왼쪽은 packet의 **trajectory를 따라 occupation이 변하는 속도**를 편미분으로 풀어 쓴 것입니다. 위치와 wavevector $x,k$를 독립변수로 두고, 각 편미분에서는 미분하는 변수를 제외한 나머지를 고정합니다. Collision이 없을 때 packet을 따라가며 관찰하면 occupation은 일정합니다. 한 위치에서 지켜보면 profile의 다른 부분이 차례로 지나가므로 occupation이 바뀔 수 있지요. **Stationary** solution에서는 $\partial_t f=0$입니다. 각 위치에서 분포가 시간에 따라 변하지 않는다는 뜻이지, electron의 velocity나 전류까지 0이라는 뜻은 아닙니다.

<details markdown="1">
<summary>이동을 나타내는 미분 항이 두 개 생기는 이유</summary>

Collision이 없으면 electron의 trajectory를 따라 occupation이 일정하게 유지됩니다. 짧은 시간 $dt$ 동안의 변위를 1차까지 쓰면 $(\dot x\,dt,\dot k\,dt)$이므로

$$
\begin{aligned}
&f(x+\dot x\,dt,k+\dot k\,dt,t+dt)\\
&\quad=f(x,k,t)+\mathcal O(dt^2).
\end{aligned}
\tag{2}
$$

왼쪽에 1차 Taylor expansion을 적용한 뒤 $f(x,k,t)$를 빼고 $dt$로 나눕니다. 여기서 $dt\to0$으로 보내면 $\partial_t f+\dot x\,\partial_x f+\dot k\,\partial_k f=0$을 얻습니다. Collision이 있을 때 오른쪽에 그로 인한 occupation 변화율을 넣으면 식 (1)이 됩니다. 왼쪽의 미분 항들은 chain rule에서 나온 것이며, electron을 새로 생성하는 항이 아닙니다.

</details>

BTE는 정확한 quantum dynamics의 변수만 바꾼 식이 아닙니다. 선택한 state, semiclassical 운동식, collision 근사에 따라 적용 범위가 달라집니다. 수치 오차를 줄여도 모델에서 생략한 quantum 정보가 복원되지는 않습니다. 또한 BTE에서 bulk plane-wave state만 써야 하는 것도 아닙니다. Quantum confinement를 포함한 state에서 에너지와 transition rate를 구한 뒤 kinetic equation을 구성할 수 있습니다. [Milovanović, Sec. 4.2][kinetics]

## 2. 손으로 확인할 수 있는 두 가지 BTE 해

코드를 직접 수정해 실행하려면 Python 3.9+와 NumPy가 필요합니다. Python 환경에서 `python3 -m pip install numpy`로 NumPy를 설치한 뒤 본문의 코드를 순서대로 실행하거나, executable notebook을 사용하면 됩니다. Browser 실습에는 Python 설치가 필요 없습니다.

### Free flight: 모양을 유지한 채 이동하는 profile

$F=0$, $C=0$으로 두고, 하나의 $k$를 고정해 그때의 occupation profile을 보겠습니다. 이때 velocity도 일정합니다. 초기 profile이 $g(x)$라면

$$
\begin{aligned}
f(x,k,t)&=g(x-vt),\\
\partial_t f&=-v g'(x-vt),\\
v\partial_x f&=v g'(x-vt).
\end{aligned}
\tag{3}
$$

두 미분 항은 상쇄됩니다. 여기서 이동하는 것은 **occupation profile**입니다. 전자 하나의 wavefunction에 절댓값을 취한 뒤 제곱한 것과는 다릅니다. $x$의 단위를 nanometre로 두고 $v=20\,\mathrm{nm/ps}$, $g(x)=0.1+0.8\exp[-(x+30)^2/(2\times12^2)]$를 사용합니다. Picosecond는 $10^{-12}$초입니다. Peak의 위치는 $t=0,1,2\,\mathrm{ps}$일 때 각각 $-30$, $-10$, $10\,\mathrm{nm}$이고, 높이는 0.9로 일정합니다. 이 free-flight 문제에는 contact나 wall이 없습니다.

### Directional relaxation: spatial gradient 없이 변하는 occupation

이번에는 에너지와 속력이 같고 진행 방향만 반대인 두 state를 생각해 보세요. 각 state의 occupation은 위치에 따라 달라지지 않고, 외부에서 작용하는 force도 없습니다. 따라서 식 (1)에서 위치와 wavevector에 대한 미분 항은 모두 0입니다. Elastic collision으로 진행 방향이 바뀔 때, 도착할 state가 비어 있는지 따지기 전의 rate coefficient가 양방향 모두 $r$이면

$$
\begin{aligned}
\frac{df_+}{dt}&=r(f_--f_+),\\
\frac{df_-}{dt}&=r(f_+-f_-),\\
\frac{d(f_++f_-)}{dt}&=0,\\
\frac{d(f_+-f_-)}{dt}&=-2r(f_+-f_-).
\end{aligned}
\tag{4}
$$

입니다. 두 occupation의 합은 보존되지만, 진행 방향에 따른 차이는 줄어듭니다. $f_+(0)=0.8$, $f_-(0)=0.2$이면

$$
f_\pm(t)=0.5\pm0.3e^{-2rt}.
\tag{5}
$$

$r=0.4\,\mathrm{ps}^{-1}$이면 occupation 차이는 $1/(2r)=1.25\,\mathrm{ps}$가 지날 때마다 $e^{-1}$배로 줄어듭니다. 합이 1인 것은 선택한 초기값 때문이지, 모든 distribution을 그렇게 정규화해야 해서가 아닙니다. 두 state의 weight가 같으므로 이 합이 보존되면 electron 수도 보존됩니다. 앞의 free flight와 이 relaxation은 **초기 조건과 방정식이 서로 다른 두 문제**입니다. 첫 번째 예제에서는 이동만으로, 두 번째 예제에서는 collision만으로 occupation이 어떻게 달라지는지 알 수 있습니다.

```python
import numpy as np

def packet_occupation(x_nm, t_ps):
    # Fixed-k slice: streaming shifts the centre, not the occupation amplitude.
    centre_nm = -30.0 + 20.0 * t_ps
    return 0.1 + 0.8 * np.exp(-(np.asarray(x_nm) - centre_nm)**2 / (2 * 12.0**2))

def relaxing_pair(t_ps, rate_per_ps=0.4):
    # Uniform equal-speed branches: no streaming term or contact boundary data.
    imbalance = 0.6 * np.exp(-2 * rate_per_ps * np.asarray(t_ps))
    return 0.5 + imbalance / 2, 0.5 - imbalance / 2

assert np.isclose(packet_occupation(10.0, 2.0), 0.9)
t = np.linspace(0, 4, 41)
fp, fm = relaxing_pair(t)
assert np.allclose(fp + fm, 1.0)
assert np.allclose(fp - fm, 0.6 * np.exp(-0.8 * t))
print("At 1.25 ps:", np.round(relaxing_pair(1.25), 4))
```

<figure class="msbte-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-06-multi-subband-bte/fig-06-bte-streaming-mobile.svg' %}" width="600" height="1330">
<img src="/assets/img/posts/2026-11-06-multi-subband-bte/fig-06-bte-streaming.svg" alt="서로 다른 두 BTE 문제의 해. (a)는 occupation profile이 일정한 velocity로 이동하는 경우입니다. (b)는 위치에 따른 차이가 없고 두 occupation의 차이만 줄어드는 경우입니다." width="1200" height="725">
</picture>
<figcaption markdown="span">그림 1. (a)에서는 peak의 높이가 그대로인 채 1 ps마다 20 nm씩 이동합니다. (b)에서는 위치에 따른 차이가 없습니다. Collision이 일어나면서 두 occupation의 차이는 줄지만 평균은 0.5로 일정합니다. 두 패널은 서로 다른 조건에서 구한 해입니다.</figcaption>
</figure>

{% include interactive/article-lab.html id="msbte-basics" %}

Free-flight mode에서는 시간을 바꾸며 peak를 따라가 보세요. Relaxation mode에서는 collision rate가 0일 때와 0이 아닐 때를 비교해 보세요. 두 예제에서 각각 어떤 양이 일정하게 유지될까요?

## 3. BTE를 직접 계산할 때 연산량이 커지는 이유

앞의 free-flight 예제에서는 직선 위를 따라 움직이는 peak 하나를 관찰했습니다. 실제로는 같은 위치에도 서로 다른 방향과 속력으로 움직이는 전자가 있습니다. 각 위치에서 전자들이 어떻게 움직이는지 알려면 그 위치에서 가능한 wavevector마다 occupation을 따로 구해야 합니다. 예를 들어 위치를 한 곳 더 추가하면 그 한 곳에 대해서도 모든 wavevector의 occupation을 저장해야 합니다.

3차원 bulk model의 distribution은 $f_b(\mathbf r,\mathbf k,t)$입니다. 위치 좌표 세 개, wavevector 좌표 세 개, 시간, band 번호 $b$가 필요합니다. **Band**는 wavevector에 따라 달라지는 에너지 곡선이나 곡면 하나를 뜻합니다. 같은 wavevector에서도 서로 다른 band의 state는 에너지가 다를 수 있습니다. 이 **one-particle distribution**은 phase-space 변수 여섯 개와 시간에 의존합니다. Electron $N$개의 위치를 하나씩 나열한 $3N$개 좌표를 사용하는 것은 아닙니다. Band 하나에 대한 방정식은 다음과 같습니다.

$$
\begin{aligned}
&\partial_t f_b+\mathbf v_b\cdot\nabla_{\mathbf r}f_b\\
&\quad+\frac{\mathbf F_b}{\hbar}\cdot\nabla_{\mathbf k}f_b=C_b[\lbrace f_{b'}\rbrace].
\end{aligned}
\tag{6}
$$

중괄호는 collision이 일어나면 다른 band나 momentum의 occupation도 이 collision 항에 영향을 준다는 뜻입니다. **같은 BTE도 여러 basis와 solver로 풀 수 있습니다.** Deterministic solver에서는 distribution 값이나 basis에 대한 전개 계수를 직접 구합니다. Monte Carlo solver에서는 trajectory와 scattering event를 표본으로 뽑아 distribution을 추정합니다. 둘 다 Boltzmann model을 푸는 방법입니다. [Rupp, Grasser, and Jüngel][bulk]

한 시점에 band 하나의 occupation을 Cartesian grid 전체에 저장하려면 값이 몇 개나 필요할까요? 여섯 축에 놓은 점의 개수를 모두 곱하면 됩니다.

$$
N_{\rm full}=N_xN_yN_zN_{k_x}N_{k_y}N_{k_z}.
\tag{7}
$$

각 축에 점을 100개씩 두면 값이 $10^{12}$개입니다. 저장 용량을 십진 단위로 나타내면 float64 array 하나에만 $8\,\mathrm{TB}$가 필요합니다. Boundary data와 collision coefficient를 저장하고, linear system과 electrostatics를 계산하는 데는 메모리와 연산이 더 필요합니다. 모든 BTE solver가 이 grid를 통째로 저장하는 것은 아닙니다. Sampling, symmetry, adaptive resolution, angular expansion을 활용하면 거대한 grid를 직접 구성하지 않아도 됩니다. Collision operator가 각 위치의 분포에만 의존하면 서로 다른 모든 공간 grid point를 연결할 필요도 없습니다. [Rupp et al.][bulk]

어디에 이렇게 많은 메모리가 필요할까요? Wire를 따라 한 지점을 정하고 길이 방향의 wavevector도 하나만 골라 봅시다. 그래도 단면 위의 위치 두 좌표와 단면 방향의 wavevector 두 성분이 남습니다. 네 축에 각각 100개씩 점을 찍으면 이 한 경우에만 1억 개의 값이 필요합니다.

이번에는 단면에서 가능한 파동의 모양을 미리 구해 두고, 그중 10개 mode의 occupation만 알아도 충분하다고 가정해 봅시다. 같은 위치와 같은 길이 방향 wavevector에 대해 저장할 값은 이제 10개입니다. 길이 방향으로 위치를 $N_x$개, wavevector를 $N_k$개 잡고 mode를 $N_s$개 남기면 전체 occupation은 $N_xN_kN_s$개입니다. $N_x=N_k=100$, $N_s=10$이면 값이 $10^5$개이므로 $0.8\,\mathrm{MB}$입니다.

```python
full_values = 100**6
subband_values = 100 * 100 * 10
print(f"Direct tensor-grid storage: {8 * full_values / 1e12:.1f} TB")
print(f"Ten-mode occupation storage: {8 * subband_values / 1e6:.1f} MB")
```

두 배열은 담고 있는 정보가 다릅니다. 따라서 이 메모리 차이를 **같은 문제를 같은 정확도로 풀었을 때의 속도 차이**로 해석할 수는 없습니다. 작은 배열을 쓰려면 두 가지를 확인해야 합니다. 파동의 phase를 몰라도 mode별 occupation만 알면 원하는 물리량을 구할 수 있을까요? 그렇다면 mode는 10개면 충분할까요? 먼저 단면의 크기가 전자가 들어갈 수 있는 mode의 수에 어떤 영향을 주는지 살펴봅시다.

## 4. Transverse energy level에서 subband가 생기는 과정
{: id="1-transverse-energy-level에서-subband가-생기는-과정" }

공이 벽에 부딪혀 튕겨 나오듯이 전자도 벽에 닿으면 벽에 수직인 속도 성분의 부호만 바뀐다고 생각해 봅시다. 이렇게 해도 전자는 wire 밖으로 나가지 못합니다. 다만 벽에 수직인 방향의 속력은 여전히 연속적으로 달라질 수 있습니다. Bulk BTE의 grid를 더 촘촘히 잡아도 연속적인 속력을 더 세밀하게 구분할 수 있을 뿐입니다.

반면 전자의 wavefunction은 **양쪽 벽의 경계조건을 동시에** 만족해야 합니다. Hard wall 사이에는 반파장이 정수 개만큼 들어가는 standing wave만 생깁니다. 파동의 모양이 달라지면 그 모양을 만드는 데 필요한 최소 에너지도 달라집니다. 전자가 주어진 에너지로 어떤 mode를 따라 이동할 수 있을지 알려면 이 최소 에너지부터 구해야 합니다.

큰 electron reservoir 두 개에 연결된 직사각형 단면의 wire를 생각해 보겠습니다. Transport 방향은 $x$, 단면의 좌표는 $y,z$, 두 contact 사이의 거리는 $L$입니다. 수치 예제에서는 단면과 potential energy를 미리 정하고, 둘 다 $x$에 따라 변하지 않는다고 가정합니다. Electron 분포가 바뀌어도 potential은 다시 계산하지 않습니다. 각 state의 occupation은 contact에서 들어오는 electron과 wire 내부의 scattering에 따라 달라질 수 있습니다.

이 예제에서는 세 방향의 **effective mass**를 모두 $m^*=0.19m_0$로 둡니다. $m_0$는 진공에서의 electron 질량입니다. 두 spin state는 **에너지와 occupation이 같고**, spin splitting, spin에 따른 주입 차이, spin flip은 없다고 가정합니다. 따라서 spin factor 2를 곱할 수 있습니다. Conduction band에 최저점이 하나뿐이고 그 주변의 dispersion이 모든 방향에서 같은 포물선이라고 가정합니다.

[변형이 없는 bulk silicon](https://www.iue.tuwien.ac.at/phd/ungersboeck/node28.html)에는 conduction band에서 에너지가 최소가 되는 지점인 valley가 여섯 개 있습니다. 여섯 valley의 최저 에너지는 같습니다. Effective mass는 각 valley의 축에 수직인 방향으로 약 $0.19m_0$, 평행한 방향으로 약 $0.92m_0$입니다. 여기서 방향을 정하는 기준은 wire가 아니라 각 valley의 축입니다. 따라서 아래에서 계산한 subband edge와 전류를 그대로 silicon wire에 적용할 수는 없습니다.

**Effective-mass model**에서는 원자 단위의 potential을 직접 계산하는 대신, 그 효과를 energy-momentum 관계와 $m^{\ast}$에 반영합니다. 아래 wavefunction이 나타내는 것은 원자 간격 규모의 빠른 진동이 아니라, 그 진동을 감싸는 완만한 **envelope**입니다. 세 방향에 같은 $m^{\ast}$를 사용하는 것이 isotropic approximation입니다. $y=0,W$와 $z=0,H$에 hard wall이 있는 균일한 wire 안에서는 다음 effective Hamiltonian을 사용합니다.

$$
\widehat H=-\frac{\hbar^2}{2m^*}
\left(\partial_x^2+\partial_y^2+\partial_z^2\right)+U_0.
\tag{8}
$$

$U_0$는 모든 state에 공통으로 더해지는 potential energy입니다. Hard wall에서는 경계의 wavefunction이 0입니다. Wire 바깥의 물질을 무한히 높은 barrier로 근사한 셈입니다. Wavefunction $\Psi_{n,k}(x,y,z)$를 transverse standing wave와 longitudinal plane wave의 곱으로 쓰면

$$
\begin{aligned}
\Psi_{n,k}&=\phi_n(y,z)\frac{e^{ikx}}{\sqrt{\mathcal L}},\\
\phi_n&=\frac{2}{\sqrt{WH}}\sin\!\frac{n_y\pi y}{W}\sin\!\frac{n_z\pi z}{H},\\
n_y,n_z&=1,2,\ldots .
\end{aligned}
\tag{9}
$$

가 됩니다. $n=(n_y,n_z)$는 transverse mode를 구분하는 번호입니다. Normalization length $\mathcal L$은 길이 방향의 state 수를 세기 위해 도입한 값으로, 두 contact 사이의 거리 $L$과는 다릅니다. Transverse wavefunction은 $\int_0^W\int_0^H\lvert\phi_n\rvert^2\,dz\,dy=1$을 만족합니다.

이를 Schrödinger equation에 대입하면 다음을 얻습니다.

$$
\begin{aligned}
\epsilon_n&=U_0+\frac{\hbar^2\pi^2}{2m^*}
\left(\frac{n_y^2}{W^2}+\frac{n_z^2}{H^2}\right),\\
E_n(k)&=\epsilon_n+\frac{\hbar^2 k^2}{2m^*}.
\end{aligned}
\tag{10}
$$

**Subband edge** $\epsilon_n$은 해당 subband에서 가능한 가장 낮은 에너지이며, $k=0$일 때의 값입니다. Transverse energy level이 하나 정해져도 길이 방향의 운동에는 여러 에너지가 가능합니다. 둘을 더한 총에너지를 $k$에 대해 그리면 포물선 하나가 됩니다. 이것이 transverse level 하나에서 subband가 생기는 이유입니다. 총에너지가 $E>\epsilon_n$으로 주어지면 길이 방향의 state는 두 개이며, 하나는 $k>0$, 다른 하나는 $k<0$입니다.

이 균일한 effective Hamiltonian에서는 separation of variables가 정확히 성립합니다. Transverse kinetic-energy operator가 $\phi_n$에 작용할 때의 eigenvalue는 $\epsilon_n-U_0$이고, longitudinal operator가 $e^{ikx}$에 작용할 때는 $\hbar^2k^2/(2m^*)$입니다. 두 값에 $U_0$를 더하면 식 (10)을 얻습니다. 여기까지는 가능한 state를 구했을 뿐, 각 state에 electron이 얼마나 들어 있는지는 아직 정하지 않았습니다.

<details markdown="1">
<summary>Effective mass에는 crystal의 어떤 정보가 들어 있을까요?</summary>

Crystal에서 electron이 가질 수 있는 에너지 범위를 **band**라고 합니다. 이 모델은 conduction band의 state를 사용해 electron의 이동을 계산합니다. 에너지가 crystal wavevector에 따라 어떻게 달라지는지 나타낸 관계를 **dispersion relation**이라고 합니다. 매끄러운 최저점 $k_0$ 근처에서 1차원 Taylor expansion을 하면

$$
\begin{gathered}
E_{\rm crystal}(k_0+\delta k)-E_c\\
\simeq\frac12 E_{\rm crystal}''(k_0)(\delta k)^2,\\[3pt]
\frac{1}{m^*}=\frac{E_{\rm crystal}''(k_0)}{\hbar^2}.
\end{gathered}
$$

입니다. $E_c$는 최저점의 에너지이고, $\delta k$는 최저점에서 wavevector가 얼마나 벗어났는지를 나타냅니다. 최저점에서는 1차 미분이 0입니다. 곡률에 맞춰 effective mass를 정하면 자유입자 식과 같은 형태의 kinetic energy를 얻습니다. 이 parabolic approximation은 최저점 근처에서 유용하지만, band 전체에서도 잘 맞는다고 보장할 수는 없습니다. [Purdue NEMO: dispersion relations][dispersion]

식 (9), (10), (15)의 $k$는 선택한 longitudinal minimum을 기준으로 잰 값입니다. 에너지의 기준점은 임의로 정할 수 있지만, subband edge와 reservoir 에너지는 같은 기준을 써야 합니다. $x,y,z$ 방향의 effective mass를 같게 두고 band minimum 하나만 남기는 것은 별도의 모델 가정이지, hard-wall boundary condition에서 따라오는 결과가 아닙니다.

</details>

$W=10\,\mathrm{nm}$, $H=8\,\mathrm{nm}$, $U_0=0$일 때 낮은 세 edge는 약 $50.7$, $110.1$, $143.5\,\mathrm{meV}$이고, 각각 $(1,1)$, $(2,1)$, $(1,2)$ mode에 해당합니다. $1\,\mathrm{nm}$는 $10^{-9}\,\mathrm m$, $1\,\mathrm{meV}$는 $10^{-3}\,\mathrm{eV}$입니다. SI 단위로는 $1\,\mathrm{eV}=1.602176634\times10^{-19}\,\mathrm J$입니다. 양의 elementary charge는 $e=1.602176634\times10^{-19}\,\mathrm C$이며, electron의 전하는 $-e$입니다.

```python
import numpy as np

HPLANCK = 6.62607015e-34  # J s; exact SI value
HBAR = HPLANCK / (2 * np.pi)
E_CHARGE = 1.602176634e-19  # positive; the electron charge is -e
M0 = 9.1093837139e-31
KB_EV = 8.617333262e-5  # eV/K

def edge_eV(ny, nz, width_nm=10.0, height_nm=8.0, mass=0.19):
    # The two terms are the y and z confinement energies, not x kinetic energy.
    W, H = width_nm * 1e-9, height_nm * 1e-9
    energy_J = HBAR**2 * np.pi**2 / (2 * mass * M0) * (
        ny**2 / W**2 + nz**2 / H**2
    )
    return energy_J / E_CHARGE

edges = np.array([edge_eV(1, 1), edge_eV(2, 1), edge_eV(1, 2)])
print(np.round(1000 * edges, 2), "meV")
assert np.isclose(edge_eV(1, 1, 20, 16), edges[0] / 4)
```

총에너지가 130 meV인 전자를 예로 들어 봅시다. 첫 번째와 두 번째 mode에서는 단면 방향의 운동에 필요한 에너지를 빼고도 길이 방향으로 움직일 에너지가 남습니다. 반면 세 번째 mode는 최소한 143.5 meV가 필요합니다. 단면에서 파동의 모양을 계산할 때 격자점을 수천 개 썼더라도, **이 에너지에서** 전자가 wire를 따라 진행할 수 있는 mode는 두 개뿐입니다. 처음에 예로 든 두 mode가 바로 이런 경우입니다. 실제 contact에서는 여러 에너지의 전자가 들어오므로 전류를 구할 때 필요한 mode 수는 이보다 많을 수 있습니다.

단면의 두 길이를 **모두** 두 배로 늘리면 confinement energy는 각각 1/4이 됩니다. $W$만 두 배로 늘렸다면 $y$ 방향 항만 줄어들고, $z$ 방향 항은 그대로입니다.

<figure class="msbte-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-06-multi-subband-bte/fig-01-confinement-mobile.svg' %}" width="600" height="1280">
<img src="/assets/img/posts/2026-11-06-multi-subband-bte/fig-01-confinement.svg" alt="직사각형 단면에서 구한 각 transverse mode의 normalized probability density와, mode별 longitudinal energy-wavevector 관계." width="1200" height="760">
</picture>
<figcaption markdown="span">그림 2. 각 transverse eigenstate의 eigenenergy가 subband edge입니다. 여기에 길이 방향의 kinetic energy를 더하면 총에너지를 얻습니다. Transverse mode 번호와 longitudinal momentum의 부호는 서로 다른 정보를 나타냅니다.</figcaption>
</figure>

{% include interactive/article-lab.html id="msbte-confinement" %}

Mode 1을 고르고 wire의 폭을 10 nm에서 6 nm로 줄여 보세요. 그래프의 축 범위는 고정되어 있습니다. Subband edge가 올라가고 y 방향 분포는 좁아지면서 peak가 높아집니다. 한 좌표에 따른 분포만 남기려면 다른 좌표에 대해 probability density를 적분합니다. 이렇게 얻은 값이 **marginal probability density**입니다. y 방향 그래프는 z에 대해 적분한 값이고, z 방향 그래프는 y에 대해 적분한 값입니다. 각 곡선 아래의 면적은 1입니다. Wire 단면의 높이는 바꾸지 않았으므로 transverse index가 같다면 z 방향 분포도 그대로입니다. 이번에는 폭을 8 nm로 두고 Mode 2와 3을 번갈아 선택해 보세요. 에너지는 같지만 y와 z 방향 분포는 다릅니다. 에너지가 낮은 순서로 mode 번호를 붙이므로 폭을 바꾸면 같은 번호에 해당하는 transverse index 쌍이 달라질 수 있습니다.

## 5. Quantum mode에서 MS-BTE로: 서로 다른 세 단계

130 meV에서는 두 mode만 전자를 전달할 수 있었습니다. 그렇다면 단면 위의 격자점마다 wavefunction을 구하는 대신 mode별 계수를 구하면 계산할 값이 곧바로 두 개가 될까요? 답은 무엇을 계산하려는지에 따라 다릅니다. 단면에서 임의의 파동을 표현하는 문제와 특정 에너지에서 전류를 구하는 문제를 구분해 봅시다.

### 완전한 basis change는 quantum state를 그대로 보존한다

단면의 격자점 100곳에서 구한 복소수 100개로 파동을 표현한다고 합시다. 각 점에서의 값을 서로 독립적으로 정할 수 있다면, 가능한 모든 파동을 표현하는 데 mode도 100개가 필요합니다. 각 점에서의 값 100개 대신 mode별 계수 100개를 구하는 셈입니다. 다만 어떤 파동은 이 중 처음 두 계수만으로도 원래 모양에 가깝게 표현할 수 있습니다.

각 $x$에서 $\phi_n(x;y,z)$가 transverse problem의 **완전한** orthonormal basis를 이룬다고 가정합니다. 그러면 wavefunction $\Psi(x,y,z,t)$는

$$
\Psi=\sum_{n=1}^{\infty}\chi_n(x,t)\phi_n(x;y,z).
\tag{11}
$$

로 전개됩니다. $\chi_n$은 phase까지 포함한 길이 방향의 quantum amplitude입니다. 모든 mode와 그 사이의 coupling 항을 유지하면 원래 quantum 문제의 정보를 잃지 않습니다. 표현만 달라졌으므로 아직 Boltzmann equation을 얻은 것은 아닙니다. 균일하고 separation of variables가 가능한 wire에서는 transverse basis가 $x$에 의존하지 않아 식 (10)처럼 Hamiltonian을 분리할 수 있습니다. Basis가 $x$에 따라 바뀐다면 식 (11)을 미분할 때 $\phi_n$도 함께 미분해야 합니다. 그 결과 생기는 mode-coupling 항을 없애려면 별도의 근거가 필요합니다.

Symmetry가 있으면 transverse eigenproblem을 더 쉽게 풀 수 있습니다. 그렇다고 symmetry가 있어야만 transverse mode를 쓸 수 있는 것은 아닙니다. 단면이 비대칭이거나 불규칙해도 transverse eigenstate는 구할 수 있습니다. 적은 수의 mode로 충분한지는 confinement의 세기와 계산할 에너지 범위에 달려 있습니다. Transverse motion은 quantum state로 유지하고 longitudinal motion에만 semiclassical limit을 적용하면 kinetic equation으로 이어집니다. Collisionless case에서 이를 엄밀하게 유도한 예가 [Ben Abdallah and Méhats][limit]입니다. 다만 이 유도가 소자 모델의 모든 scattering approximation까지 정해 주지는 않습니다.

### Population만 남기고 coherence를 버리는 것은 물리적 근사다

전류를 구하려면 각 mode에 전자가 얼마나 있는지 알아야 합니다. 그렇다면 amplitude의 절댓값을 제곱해서 확률만 남겨도 될 것 같습니다. 그런데 나중에 두 mode가 섞여 간섭을 일으킨다면 어떨까요? 두 확률은 그대로여도 상대 phase가 다르면 간섭 결과가 달라집니다. Matrix로 나타내면 확률만 남길 때 어떤 정보가 사라지는지 볼 수 있습니다.

세 개의 basis state로 표현한 **electron 하나의** 예제를 보겠습니다. 정규화한 amplitude vector를 $c$로 쓰면 **density matrix**는 $\rho=cc^\dagger$입니다. Diagonal entry는 이 basis로 측정했을 때 각 state가 나올 확률이고, off-diagonal entry에는 서로 다른 state 사이의 relative-phase 정보가 들어 있습니다. Dagger는 complex-conjugate transpose를 뜻합니다. $U^\dagger U=I$를 만족하는 unitary matrix $U$로 basis를 바꾸면

$$
\begin{aligned}
M&=U^\dagger\rho U,\\
\operatorname{Tr}M&=\operatorname{Tr}\rho=1,\\
\operatorname{Tr}M^2&=\operatorname{Tr}\rho^2=1.
\end{aligned}
\tag{12}
$$

**Trace**는 diagonal entry의 합이며, 여기서는 전체 확률입니다. $\operatorname{Tr}\rho^2$를 **purity**라고 합니다. 정규화한 amplitude vector 하나로 나타낼 수 있는 state에서는 이 값이 1입니다. 올바른 unitary basis change라면 trace와 purity가 모두 보존되어야 합니다. 두 값을 비교해 기본 조건을 확인할 수 있지만, 이것만으로 변환 전체가 맞다고 보장되지는 않습니다.

반면 $M$을 diagonal 부분만 남긴 $D$로 바꾸면 off-diagonal 정보가 사라집니다. 그 순간의 population은 그대로지만 state는 일반적으로 달라집니다. 이후의 dynamics도 달라질 수 있습니다. 이는 단순한 “basis change”가 아니라 물리적 근사입니다.

Population kinetic model을 쓰려면 density나 전류처럼 계산하려는 물리량, 즉 **observable**에 coherence가 미치는 영향이 충분히 작아야 합니다. Coherent coupling이 약해서 새로운 coherence가 거의 생기지 않더라도, initial state에 있거나 contact에서 주입된 coherence까지 저절로 사라지는 것은 아닙니다. 따라서 초기 조건과 contact에서의 주입도 population만으로 표현해도 되는지 확인해야 합니다. 예를 들어 dephasing으로 relative phase 정보가 충분히 빨리 사라지는지, 관측하는 시간이나 길이 범위에서 미세한 phase 변화를 평균 내도 되는지 확인합니다.

각 subband의 에너지를 얼마나 뚜렷하게 구분할 수 있는지도 중요합니다. Scattering으로 single-particle lifetime $\tau_q$가 짧아지면 level broadening은 대략 $\hbar/\tau_q$만큼 커집니다. 이 폭이 관련 subband 사이의 에너지 간격에 비해 작을 때 각 subband를 구분하기 쉽습니다. 특히 subband edge 근처에서는 이 폭이 longitudinal kinetic energy와 비슷해질 수 있습니다. 이때는 식 (25)처럼 에너지가 정확히 정해진 state 사이의 transition rate를 써도 되는지 다시 확인해야 합니다.

Transition-rate model은 보통 scattering의 memory도 무시합니다. **Markov approximation**에서는 현재의 distribution만 알면 변화율을 구할 수 있다고 가정하며, 과거의 전체 이력은 따로 추적하지 않습니다. Confinement만으로 이 조건까지 보장되지는 않습니다. [Milovanović, Sec. 4.2.1][kinetics]; [Fischetti et al., Sec. II][closure]

### 유한한 mode만 남기는 것은 별도의 truncation이다

첫 두 state만 남기고 세 번째는 제외한다고 가정합니다. 이 toy model의 projection matrix는 $P=\operatorname{diag}(1,1,0)$입니다. Population만 남긴 matrix에 적용하면 $R=PDP$를 얻습니다. 이 matrix의 trace는 남겨 둔 두 state의 확률을 더한 값입니다. **여기서 다시 정규화해 합을 1로 맞추면, 얼마만큼의 확률을 제외했는지 알 수 없게 됩니다.** Transport 계산에서는 mode 수를 늘려 보면서 density, 전류, 관련 transition이 얼마나 달라지는지 확인해야 합니다.

```python
# A three-state algebra example; the rotation is not a physical subband model.
c = np.sqrt(np.array([0.6, 0.3, 0.1]))
rho = np.outer(c, c.conj())
theta = np.pi / 6
U = np.array([[np.cos(theta), -np.sin(theta), 0.0],
              [np.sin(theta),  np.cos(theta), 0.0],
              [0.0,            0.0,           1.0]])
M = U.conj().T @ rho @ U                # Same state in a different basis.
D = np.diag(np.diag(M))                # Discard coherence in that new basis.
P = np.diag([1.0, 1.0, 0.0])
R = P @ D @ P                          # Omit state 3 without renormalizing.
assert np.allclose(U.conj().T @ U, np.eye(3))
assert np.isclose(np.trace(M @ M), 1.0)
assert np.isclose(np.trace(D), 1.0) and np.trace(D @ D) < 1.0
assert np.isclose(np.trace(R), 0.9)
for name, matrix in (("rho", rho), ("M", M), ("D", D), ("R", R)):
    print(name, "trace =", round(float(np.trace(matrix)), 6),
          "Tr(matrix^2) =", round(float(np.trace(matrix @ matrix)), 6))
```

<figure class="msbte-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-06-multi-subband-bte/fig-07-reduction-mobile.svg' %}" width="600" height="1540">
<img src="/assets/img/posts/2026-11-06-multi-subband-bte/fig-07-reduction.svg" alt="Electron 하나를 세 basis state로 표현한 density matrix와, basis rotation, coherence 제거, projection을 각각 적용한 결과." width="1200" height="690">
</picture>
<figcaption markdown="span">그림 3. Unitary rotation으로 basis를 바꿔도 같은 quantum state를 나타냅니다. 반면 off-diagonal entry를 지우거나 일부 state를 제외하면 원래 state와 달라집니다. Matrix entry는 소수 셋째 자리까지 표시했고, trace와 purity는 반올림 전 값으로 계산했습니다. 이 예제에서는 처음 두 state만 섞이므로 세 번째 state의 weight는 0.1로 유지됩니다. 전자 하나의 state를 정규화한 예이므로 소자 안의 모든 occupation을 더해 1로 맞출 필요는 없습니다. 확률의 10%를 제외해도 전류 오차가 꼭 10%인 것은 아닙니다.</figcaption>
</figure>

### 이렇게 얻은 transport equation도 BTE에 속한다

Mode별 kinetic model에서 $f_n(x,k,t)$는 subband $n$의 spin 하나당 local occupation입니다. **Population closure**는 amplitude나 correlation의 별도 방정식 없이도 occupation의 변화율을 계산할 수 있게 하는 가정입니다. 여기에 $x$ 방향의 quantum amplitude를 local phase-space distribution으로 바꾸는 **longitudinal semiclassical approximation**도 필요합니다. Transverse mode 사이의 off-diagonal entry를 지우는 것과는 다른 단계입니다. Subband energy가 $E_n(x,k)$일 때 scalar MS-BTE는 다음과 같습니다.

$$
\begin{aligned}
&\partial_t f_n+\frac{\partial_k E_n}{\hbar}\partial_x f_n\\
&\quad-\frac{\partial_x E_n}{\hbar}\partial_k f_n
=C_n[\lbrace f_m\rbrace].
\end{aligned}
\tag{13}
$$

왼쪽 항들은 각 subband에서 electron이 이동하고 force를 받으면서 occupation이 어떻게 변하는지 나타냅니다. 오른쪽 collision 항에는 다른 subband로 옮겨 가거나 다른 subband에서 들어오는 electron의 영향도 포함됩니다. 따라서 계산 차원을 줄여도 각 subband의 occupation을 서로 독립적으로 구할 수 있는 것은 아닙니다. Parabolic model에서는 $\partial_xE_n=\partial_x\epsilon_n$입니다. [Noei et al., Eq. (3)][noei]

Transverse quantum state를 mode별로 전개하는 단계에서는 basis만 바뀝니다. Longitudinal semiclassical kinetics와 population/rate description을 도입할 때는 scalar $f_n$만으로 표현할 수 없는 quantum 정보를 생략합니다. 마지막으로 유한한 $N_s$개의 mode만 남기는 단계가 truncation입니다. 앞의 근사가 타당한지는 물리 조건으로 판단하고, mode 수가 충분한지는 numerical convergence test로 확인합니다. Mode basis를 쓰면서도 coherence를 유지한 채 quantum transport를 계산할 수 있습니다.

<details markdown="1">
<summary>길이 방향의 quantum 정보는 어느 단계에서 생략할까요?</summary>

$x$에 의존하지 않는 transverse basis에서 quantum one-particle density matrix의 원소를 $\rho_{nm}(x_1,x_2,t)$로 씁니다. 소자에서 이 matrix의 trace는 spin 하나당 electron 수를 나타내므로, 앞의 electron 하나짜리 toy model처럼 1일 필요는 없습니다. 서로 다른 두 위치 $x_1,x_2$를 사용하면 mode $n,m$ 사이의 coherence뿐 아니라 위치 사이의 coherence도 남길 수 있습니다. 두 위치의 중점을 $x=(x_1+x_2)/2$, 상대 좌표를 $\xi=x_1-x_2$로 두고 $\xi$에 대해 Fourier transform을 취해 $F_{nm}(x,k,t)$를 구합니다.

$$
\begin{aligned}
x_\pm&=x\pm\xi/2,\\
F_{nm}&=\int d\xi\,e^{-ik\xi}\rho_{nm}(x_+,x_-,t),\\
\int\frac{dk}{2\pi}F_{nm}&=\rho_{nm}(x,x,t).
\end{aligned}
\tag{14}
$$

이 **partial Wigner transform**은 정보를 버리지 않고 표현만 바꿉니다. 그 결과를 곧바로 음이 아닌 classical distribution으로 해석할 수는 없습니다. $F_{nn}$도 음수가 될 수 있고, 정확한 evolution equation에는 nonlocal quantum term이 들어갈 수 있습니다. $n\ne m$인 원소를 제외해도 길이 방향으로는 이런 양자 효과가 그대로 남습니다. **Coarse-graining**은 공간이나 momentum의 미세한 변화를 일정한 범위에서 평균내는 과정입니다. Local $f_n$을 식 (13)의 occupation으로 해석하려면 semiclassical gradient/coarse-graining approximation, 적절한 population closure, collision model이 필요합니다. Transverse basis가 $x$에 의존하면 derivative coupling도 추가됩니다. “Wavefunction을 확률로 바꾼다”는 연산 하나로 이 모든 단계를 대신할 수는 없습니다.

</details>

<details markdown="1">
<summary>Brillouin-zone folding과 다른 이유</summary>

Transverse confinement에서는 경계조건을 만족하는 state만 허용되므로 운동이 양자화됩니다. 반면 **Brillouin-zone folding**은 periodic unit cell을 크게 잡아 reciprocal-space cell이 작아질 때 crystal wavevector의 표기를 바꾸는 방법입니다. 두 경우 모두 band plot에 여러 곡선이 나타날 수 있지만, 곡선을 얻는 과정은 다릅니다. Hard-wall wire에는 zone folding을 사용하지 않아도 subband가 생깁니다. 특정 material의 band structure를 계산할 때 folding 기법을 별도로 사용할 수는 있습니다. [ABINIT: fold2bloch][folding]

</details>

## 6. Velocity와 force를 하나의 에너지 함수에서 구하기
{: id="2-velocity와-force를-하나의-에너지-함수에서-구하기" }

Plane wave 하나는 공간 전체에 퍼져 있으므로 electron이 어느 위치에 모여 있는지 정할 수 없습니다. 서로 가까운 $k$ 값의 state를 합치면 한곳에 모인 **wavepacket**을 만들 수 있습니다. Semiclassical description에서는 이 packet의 중심을 추적합니다. 중심 wavevector $k$에서의 dispersion으로 packet의 운동을 근사하려면 momentum의 분포 폭이 충분히 좁아야 합니다. 동시에 packet 안에서 potential이 거의 변하지 않을 만큼 공간적 크기도 작아야 합니다. 이 두 조건을 함께 만족할 수 있어야 semiclassical 근사를 쓸 수 있습니다. Plane wave 자체를 위치와 momentum이 정확히 정해진 점입자로 취급하는 것은 아닙니다. [Xiao, Chang, and Niu, Secs. IV-V][wavepacket]

균일하지 않은 wire에서는 단면이나 potential의 변화 때문에 edge가 $\epsilon_n(x)$처럼 위치에 따라 달라질 수 있습니다. 균일한 예제는 edge가 일정한 특수한 경우입니다. Scalar parabolic model에서 packet 중심의 운동식은 다음과 같습니다.

$$
\begin{aligned}
E_n(x,k)&=\epsilon_n(x)+\frac{\hbar^2 k^2}{2m^*},\\
\dot x=v_n(k)&=\frac{1}{\hbar}\partial_k E_n
=\frac{\hbar k}{m^*},\\
\hbar\dot k=F_n(x)&=-\partial_x\epsilon_n(x).
\end{aligned}
\tag{15}
$$

여기서 $k$는 band의 최저점을 기준으로 잰 wavevector입니다. 따라서 $\hbar k$는 최저점에 비해 longitudinal crystal momentum이 얼마나 달라졌는지를 나타냅니다. Group velocity는 dispersion의 기울기를 $\hbar$로 나눈 값입니다. 오른쪽으로 갈수록 subband edge가 높아지면 force는 왼쪽으로 작용합니다.

Electrostatic potential이 $\varphi(x)$일 때 electron의 potential energy는 $-e\varphi$입니다. $\epsilon_n$에 이 항을 이미 포함했다면, $-\partial_x\epsilon_n$ 안에 electric force도 들어 있습니다. 여기에 $-e\mathcal E$를 따로 더하면 같은 force를 두 번 세게 됩니다. $\mathcal E=-\partial_x\varphi$를 사용하면 부호도 일치합니다. 즉, $-\partial_x(-e\varphi)=-e\mathcal E$입니다.

Wire의 폭이 점점 줄어드는 쪽으로 전자가 움직인다고 해 보세요. Confinement가 강해지면서 $\epsilon_n(x)$가 올라가므로 길이 방향으로 electric field를 따로 가하지 않아도 전자의 속력이 줄어들 수 있습니다. 에너지 함수가 시간에 따라 변하지 않는다면 다음 collision이 일어날 때까지 식 (15)에 따라 총에너지 $E_n$은 보존됩니다.

$$
\frac{dE_n}{dt}
=\partial_xE_n\,\dot x+\partial_kE_n\,\dot k=0.
\tag{16}
$$

<details markdown="1">
<summary>Subband edge가 올라갈 때 electron의 속력 변화</summary>

<figure class="msbte-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-06-multi-subband-bte/fig-05-force-mobile.svg' %}" width="600" height="1200">
<img src="/assets/img/posts/2026-11-06-multi-subband-bte/fig-05-force.svg" alt="Subband edge가 올라가면 총에너지를 유지한 채 오른쪽으로 움직이는 electron의 longitudinal kinetic energy와 momentum이 줄어듭니다." width="1200" height="750">
</picture>
<figcaption markdown="span">총에너지는 170 meV로 일정하고, subband edge는 50 meV에서 120 meV로 올라갑니다. 그만큼 longitudinal kinetic energy가 120 meV에서 50 meV로 줄어들어 오른쪽으로 움직이는 electron이 느려집니다. Kinetic energy가 0이 되는 turning point에는 도달하지 않습니다. Momentum 그래프는 position-momentum space에서 wavepacket 중심이 이동하는 경로를 나타냅니다. Wavefunction의 진동을 그린 그래프는 아닙니다.</figcaption>
</figure>

</details>

<details markdown="1">
<summary>모양이 변하는 wire에서도 같은 transverse mode를 따라갈 수 있을까요?</summary>

각 $x$에서 transverse eigenproblem $\widehat H_\perp(x)\phi_n(x;y,z)=\epsilon_n(x)\phi_n(x;y,z)$를 풀 수 있습니다. 전체 wavefunction을 이 local basis로 전개하면 $\partial_x\phi_n$, $\partial_x^2\phi_n$을 포함하는 항이 나타납니다. 이 항들 때문에 서로 다른 mode 사이에 coherent coupling이 생길 수 있습니다.

Mode별 occupation만 따로 추적하려면 이러한 coherent coupling을 무시할 수 있어야 합니다. 단면이 완만하게 변하고 mode 사이의 에너지 차이가 충분히 클 때는 이 근사가 잘 맞을 수 있습니다. 하지만 wire의 모양이 매끄럽다는 것만으로 오차가 작다고 단정할 수는 없습니다. Mode 사이의 에너지 차이가 작거나 점점 줄어드는 구간에서는 근사가 유효한지 따로 확인해야 합니다. 급격히 좁아지는 구간에서 생기는 quantum reflection과 coherent mode conversion도 단순한 population model만으로는 계산하지 못합니다.

균일한 wire에서는 transverse basis가 $x$에 의존하지 않으므로 이 derivative coupling이 사라집니다. 그렇더라도 occupation만 추적하는 BTE가 길이 방향의 phase interference까지 계산하는 것은 아닙니다.

</details>

## 7. Occupation으로 density와 전류 구하기
{: id="3-occupation과-wavefunction은-다르다" }

Subband energy로 가능한 state를 구했다면, $f_n(x,k,t)$로 각 state의 occupation을 정합니다. Density와 전류를 계산하려면 occupation 하나가 몇 개의 state를 대표하는지도 알아야 합니다. 서로 다른 state가 여러 개 있고 각각의 평균 occupation이 0.8이어도 됩니다. 합을 1로 맞추는 대신, 각 state의 기여를 더해 평균 electron 수를 구합니다.

$0\le f_n\le1$은 spin을 하나로 고정한 state에 대한 **Pauli exclusion**입니다. 그렇다고 $f_n$이 $\lvert\Psi\rvert^2$ 같은 position probability density가 되는 것은 아닙니다. Local 좌표는 coarse-graining을 거친 packet의 중심을 나타냅니다. Packet의 분포 폭은 여전히 $\Delta x\,\Delta k\ge1/2$를 만족해야 합니다. 이 uncertainty bound만으로 coherence를 무시할 수는 없습니다. 다음 예제에서도 population과 coherence의 차이가 드러납니다.

<details markdown="1">
<summary>같은 population에서 서로 다른 interference pattern이 나타나는 이유</summary>

Spin과 transverse mode가 정해진 electron 하나를 생각해 보겠습니다. 길이 방향의 state를 $\psi_\pm(x)=e^{\pm ikx}/\sqrt{\mathcal L}$로 두고, 허용되는 $k$ 값 중 0이 아닌 값을 고릅니다. 이 electron을 다음 두 가지 방식으로 준비해 보겠습니다.

- Coherent superposition $\psi=(\psi_++\psi_-)/\sqrt2$에서는 두 amplitude 사이의 relative phase가 일정합니다.
- Statistical mixture에서는 $\psi_+$와 $\psi_-$ 중 하나를 확률 $1/2$로 고릅니다. 매번 두 amplitude를 더하는 것은 아닙니다.

두 경우 모두 각 momentum state의 population은 $1/2$이고 net current는 0입니다. 하지만 길이 방향의 position probability density는 다릅니다.

$$
\begin{aligned}
p_{\rm coherent}(x)&=\frac{1+\cos(2kx)}{\mathcal L},\\
p_{\rm mixture}(x)&=\frac{1}{\mathcal L}.
\end{aligned}
$$

Cosine 항은 두 amplitude를 더한 뒤 절댓값을 제곱할 때 생기는 cross term입니다. Population만으로는 relative phase를 알 수 없으므로 이 항을 복원할 수 없습니다. 따라서 transverse mode로 separation of variables를 했다는 이유만으로 interference까지 무시해도 되는 것은 아닙니다. 무엇을 계산하려는지, 실제 coherence가 어느 길이와 시간 척도까지 유지되는지를 함께 고려해야 합니다. Collision이 없는 BTE도 여전히 population model입니다. Scattering이 없다고 이미 버린 phase 정보를 되찾을 수는 없습니다.

</details>

State 수를 세기 위해 길이가 $\mathcal L$인 큰 normalization box를 두고, 여기에 잠시 periodic boundary condition을 적용합니다. $e^{ik\mathcal L}=1$에서 $k_j=2\pi j/\mathcal L$를 얻으므로, 간격은 $\Delta k=2\pi/\mathcal L$입니다. Box가 충분히 크면 폭이 $dk$인 구간에는 spin 하나당 약 $\mathcal L\,dk/(2\pi)$개의 state가 있습니다.

이 periodic box는 **state 수를 세기 위한 장치**입니다. 실제 contact에도 periodic boundary condition을 적용한다는 뜻은 아닙니다. State 수를 길이로 나누면 $\mathcal L$은 사라집니다. Contact에 연결된 실제 wire에는 식 (21)의 incoming distribution을 적용합니다. 같은 위치 $x$와 시각 $t$에서 $k$에 대해 적분하고 spin degeneracy $g_s=2$까지 포함하면

$$
\begin{aligned}
N_n&=\frac{g_s}{2\pi}\int_{-\infty}^{\infty} f_n\,dk,\\
N&=\sum_n N_n,\\
\Phi&=\frac{g_s}{2\pi}\sum_n\int_{-\infty}^{\infty} v_n f_n\,dk.
\end{aligned}
\tag{17}
$$

가 됩니다. $N_n$과 $N$은 길이 1 metre당 electron 수인 **line density**입니다. $\Phi$는 방향의 부호를 포함한 electron number flux이며, 단위는 초당 electron 수입니다. $\Phi>0$이면 전체적으로 왼쪽에서 오른쪽으로 더 많은 electron이 이동합니다. 같은 좌표 방향으로 정의한 conventional charge current는 다음과 같습니다.

$$
\begin{aligned}
I_{\rm charge}&=-e\Phi,\\
I_e&=e\Phi=-I_{\rm charge}.
\end{aligned}
\tag{18}
$$

전류 예제에서는 electron flow를 나타내는 $I_e$를 사용하고, injection 실습에서는 $I_{\rm charge}=-I_e$도 함께 표시합니다. $I_e>0$은 electron이 전체적으로 왼쪽에서 오른쪽으로 흐른다는 뜻이며, conventional charge current가 양수라는 뜻은 아닙니다.

Occupation에서 실제 개수를 구하려면 state 수를 알아야 합니다. 길이 $1\,\mu\mathrm m$인 normalization box의 어떤 $k$ 구간에 spin 하나당 state가 20개 있고, 각각의 occupation이 0.25라고 가정합니다. 평균 electron 수는 0.25가 아니라 $2\times20\times0.25=10$이고, line density는 $10\,\mu\mathrm m^{-1}$입니다. 오른쪽으로 움직이는 electron들의 line density에 speed를 곱하면 초당 단면을 통과하는 electron 수가 됩니다. 짧은 시간 $dt$ 동안 단면을 통과하는 electron들은 처음에 그 왼쪽의 길이 $v\,dt$ 구간 안에 있던 electron들이기 때문입니다. 그래서 식 (17)에서는 각 state의 density에 velocity를 곱한 뒤 더해 flux를 구합니다.

이 모델에서 $f_n(k)=f_n(-k)$이면 density가 아무리 커도 전류는 0입니다. 반대 방향으로 같은 속력으로 움직이는 전자들이 만드는 전류가 서로 상쇄되기 때문입니다. 전류를 결정하는 것은 단순히 전자가 몇 개 있느냐가 아니라 **단면을 어느 쪽으로 몇 개나 더 통과하느냐**입니다.

모든 전자의 속력은 $v$로 같고 방향만 다르다고 해 보세요. 오른쪽으로 움직이는 전자와 왼쪽으로 움직이는 전자의 line density를 각각 $N_+$와 $N_-$로 표시하면 전체 line density는 두 값을 더한 $N=N_++N_-$입니다. 반면 net flux는 두 값의 차이에 따라 달라집니다. 두 방향에서 속력이 같으므로 $\Phi/v=N_+-N_-$입니다.

| $N_+$ | $N_-$ | $N$ | $\Phi/v$ |
|---:|---:|---:|---:|
| 5 | 5 | 10 | 0 |
| 6 | 4 | 10 | 2 |
| 4 | 6 | 10 | −2 |
{: .article-example-table }

표의 단위는 모두 $\mu\mathrm m^{-1}$입니다. 첫째 줄에서 둘째 줄로 바뀔 때는 왼쪽으로 가던 electron이 길이 $1\,\mu\mathrm m$당 한 개씩 오른쪽으로 돌아섭니다. 왼쪽에서 하나 줄고 오른쪽에서 하나 늘기 때문에 두 집단의 차이는 2만큼 커집니다.

<details markdown="1">
<summary>Line density로부터 단위 부피당 전자 수는 어떻게 구할까요?</summary>

각 subband의 electron이 단면의 어디에 분포하는지는 transverse mode가 정합니다. 단위 부피당 전자 수 $n_{3D}(x,y,z,t)$는 다음과 같습니다.

$$
n_{3D}=\sum_n N_n(x,t)\lvert\phi_n(x;y,z)\rvert^2.
\tag{19}
$$

$\lvert\phi_n\rvert^2$의 단위는 $\mathrm{m}^{-2}$이므로 $N_n\lvert\phi_n\rvert^2$는 $\mathrm{m}^{-3}$ 단위의 density입니다. 식 (19)를 단면 전체에 적분하면 $N$을 얻습니다. 여기서도 population model과 마찬가지로 서로 다른 transverse mode 사이의 off-diagonal coherence를 무시합니다.

</details>

## 8. Contact의 boundary condition과 incoming occupation
{: id="4-contact에서는-들어오는-전자만-지정한다" }

**Reservoir**는 wire와 electron을 주고받아도 thermal equilibrium을 유지할 만큼 큰 contact입니다. Wire에서 빠져나간 electron은 reservoir에 흡수된 뒤 그 안에서 다시 equilibrium에 도달합니다. Electron을 막는 hard wall과는 역할이 다릅니다. 온도 $T$에 따라 occupation이 에너지에 대해 얼마나 완만하게 변하는지가 달라집니다. **Chemical potential** $\mu$는 state가 대부분 채워진 에너지 영역과 대부분 비어 있는 영역을 나누는 기준입니다. Transport에서는 reservoir의 이 값을 **electrochemical potential** 또는 Fermi level이라고도 부릅니다. Electrostatic contribution까지 포함한 값이며, 총에너지 $E$와 같은 기준으로 잽니다. 모든 electron이 $\mu$라는 에너지를 가진다는 뜻은 아닙니다.

서로 독립적인 fermionic state의 equilibrium occupation은 **Fermi-Dirac distribution**으로 주어집니다.

$$
\begin{aligned}
u&=\frac{E-\mu}{k_BT},\\
f_{\rm FD}(E;\mu,T)&=\frac{1}{1+\exp(u)}.
\end{aligned}
\tag{20}
$$

$k_B$는 온도를 에너지 척도 $k_BT$로 바꾸는 Boltzmann constant입니다. $T>0$일 때 $E=\mu$에서 occupation은 $1/2$입니다. $\mu$보다 훨씬 낮은 에너지에서는 1에, 훨씬 높은 에너지에서는 0에 가까워집니다. $T\to0$이면 계단 모양이 됩니다. $300\,\mathrm K$에서 $k_BT\simeq25.85\,\mathrm{meV}$입니다. Fermi-Dirac statistics와 chemical potential의 자세한 설명은 [MIT statistical-mechanics 강의 노트][fermi]에서 볼 수 있습니다.

Single-particle Hamiltonian만으로는 electron이 thermal equilibrium에 있는지 알 수 없습니다. Reservoir가 thermal equilibrium을 유지한다고 별도로 가정해야 합니다. Spin을 하나로 고정한 state가 비어 있을 때와 electron 하나로 채워져 있을 때의 equilibrium statistical weight를 각각 $w_0=1$, $w_1=\exp[-(E-\mu)/(k_BT)]$로 둡니다. 이를 정규화하면 $f=w_1/(w_0+w_1)$이 되어 식 (20)을 얻습니다. 예를 들어 $E-\mu=k_BT\ln3$이면 $w_1=1/3$이고 occupation은 $1/4$입니다. 에너지 차이의 부호를 바꾸면 $w_1=3$이고 occupation은 $3/4$가 됩니다.

Occupation의 에너지 의존성은 차이 $E-\mu$로 정해집니다. 따라서 양쪽 contact의 chemical potential을 포함해 모든 에너지에 같은 상수를 더해도 occupation은 바뀌지 않습니다. 두 reservoir가 각각 equilibrium에 있더라도 wire 전체가 equilibrium인 것은 아닙니다. 양쪽 contact의 조건이 다르면 진행 방향에 따른 occupation 차이가 생기고, 계속 유지될 수 있습니다.

$x=0$에서는 왼쪽 reservoir의 electron이 오른쪽으로 들어옵니다. $x=L$에서는 오른쪽 reservoir의 electron이 왼쪽으로 들어옵니다. 각 reservoir의 occupation을 $f_L(E)=f_{\rm FD}(E;\mu_L,T_L)$와 $f_R(E)=f_{\rm FD}(E;\mu_R,T_R)$로 쓰면 boundary condition은

$$
\begin{aligned}
f_n(0,k>0)&=f_L(E_n(0,k)),\\
f_n(L,k<0)&=f_R(E_n(L,k)).
\end{aligned}
\tag{21}
$$

입니다. 나가는 쪽은 어떻게 정할까요? 반사도 collision도 없는 균일한 wire에서 오른쪽 끝에 도달한 전자를 거꾸로 따라가 보면 출발점은 왼쪽 contact입니다. 이 전자가 오른쪽 끝에 왔다는 이유로 오른쪽 reservoir의 occupation을 적용하면, 두 contact 사이의 주입량 차이 때문에 생기는 전류를 제대로 구할 수 없습니다. Scattering이 있으면 도중에 되돌아가는 전자도 있습니다.

그래서 양쪽 contact에서는 **들어오는 방향의 occupation만 지정하고 나가는 쪽은 transport equation을 풀어 구합니다.** [Noei et al.][noei]에서도 이런 thermal-bath boundary condition을 씁니다.

균일하고 collision이 없으며 electron을 반사하는 barrier도 없는 wire에서는 들어온 occupation이 trajectory를 따라 그대로 유지됩니다.

$$
f_n(x,k)=
\begin{cases}
f_L(E_n(k)),&k>0,\\
f_R(E_n(k)),&k<0.
\end{cases}
\tag{22}
$$

이 모델에서는 channel의 potential energy가 길이 방향으로 일정하므로 내부에 longitudinal field가 없습니다. 그래도 양쪽 reservoir의 occupation이 다르면 들어오는 flux에 차이가 생겨 전류가 흐를 수 있습니다. 실제 소자에서 전압이 어디에 걸리고 potential이 어떻게 형성되는지는 이 조건만으로 정해지지 않습니다.

```python
def fermi(E_eV, mu_eV, temperature_K):
    if temperature_K <= 0:
        raise ValueError("Use positive temperature in this example")
    z = (np.asarray(E_eV) - mu_eV) / (KB_EV * temperature_K)
    # logaddexp prevents overflow in the exponential far above mu.
    return np.exp(-np.logaddexp(0.0, z))

energy = 0.130  # eV, the same TOTAL energy for every open subband
print(fermi(energy, 0.150, 300), fermi(energy, 0.100, 300))
assert np.isclose(fermi(0.150, 0.150, 300), 0.5)
```

<figure class="msbte-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-06-multi-subband-bte/fig-02-contacts-mobile.svg' %}" width="600" height="895">
<img src="/assets/img/posts/2026-11-06-multi-subband-bte/fig-02-contacts.svg" alt="각 contact에서 wire 안으로 들어오는 electron의 occupation만 지정합니다. Wire에서 contact로 나가는 electron의 occupation은 계산으로 구합니다." width="1200" height="570">
</picture>
<figcaption markdown="span">그림 4. 실선 화살표는 미리 지정하는 inflow를, 점선 화살표는 계산으로 구하는 outgoing occupation을 나타냅니다. 각 contact로 나가는 electron의 occupation은 wire 안의 scattering에 따라 달라지므로, 이 값까지 독립적으로 고정하면 안 됩니다.</figcaption>
</figure>

다시 단면이 $10\times8\,\mathrm{nm}^2$인 wire에서 총에너지 $130\,\mathrm{meV}$인 state를 찾아봅시다. 이 에너지는 mode 1과 2의 edge보다는 높고 mode 3의 edge보다는 낮습니다. 두 contact의 온도가 $300\,\mathrm K$이고 $\mu_L=150\,\mathrm{meV}$, $\mu_R=100\,\mathrm{meV}$라면 식 (20)에서 $f_L\simeq0.6843$, $f_R\simeq0.2386$이 나옵니다. **두 mode 모두** 오른쪽으로 움직이는 state에 전자가 있을 확률이 더 높습니다. 두 값은 서로 다른 state의 occupation이므로 합이 1일 필요는 없습니다.

{% include interactive/article-lab.html id="msbte-inflow" %}

에너지는 130 meV로 두고 **두 reservoir를 같게** 버튼을 눌러 보세요. 양쪽 방향으로 움직이는 전자는 여전히 있지만, 두 방향의 전류가 서로 상쇄됩니다. 이번에는 초기화한 뒤 **양쪽 contact 바꾸기**를 눌러 보세요. 오른쪽으로 움직이는 전자의 occupation은 여전히 왼쪽 reservoir가 정합니다. 다만 이번에는 왼쪽 reservoir의 곡선이 더 낮습니다.

두 mode에서 오른쪽으로 움직이는 전자 수가 단위 길이당 같다고 합시다. 그중 한쪽이 두 배 빠르면 1초 동안 단면을 지나는 전자 수도 두 배입니다. 그러니 더 빠른 mode가 전류에 더 많이 기여할 것 같습니다. 그런데 두 mode에 대해 contact가 똑같이 정해 준 건 **state 하나에 전자가 있을 확률**입니다. 같은 에너지 구간에 들어 있는 전자 수도 같을까요? 이 값을 비교하려면 우선 그 구간에 mode별로 state가 몇 개씩 있는지 알아야 합니다.

<span id="5-trajectory를-따라-occupation의-변화를-계산하는-boltzmann-equation"></span>

<details markdown="1">
<summary>위치에 따라 달라지는 static potential에서도 equilibrium을 만족할까요?</summary>

공통된 $\mu,T$에 대해 $f_n^{\rm eq}(x,k)=f_{\rm FD}(E_n(x,k);\mu,T)$라고 가정합니다. $f'_{\rm FD}$를 에너지에 대한 미분으로 쓰면 두 streaming 항이 상쇄됩니다.

$$
f'_{\rm FD}\partial_x\epsilon_n\left(v_n-\frac{\partial_k E_n}{\hbar}\right)=0.
\tag{23}
$$

따라서 equilibrium occupation이 위치에 따라 바뀐다는 이유만으로 전류가 생기는 것은 아닙니다. 수치 계산에서도 이 equilibrium을 보존하려면 force가 wavevector를 바꾸는 항과 전자가 이동하는 항이 grid 위에서도 서로 상쇄되도록 해야 합니다. 아래의 균일한 wire solver는 $\partial_x\epsilon_n=0$으로 두므로 이 추가적인 수치 문제를 다루지 않습니다. 완전한 equilibrium이 되려면 $C[f^{\rm eq}]=0$도 만족해야 합니다. 이 collision 조건은 뒤의 detailed balance에서 확인합니다.

</details>

## 9. Collision에 따른 state 사이의 이동
{: id="6-scattering은-state-사이에서-전자를-옮긴다" }

반사도 collision도 없다면 오른쪽 끝으로 빠져나가는 전자는 모두 왼쪽 contact에서 출발했습니다. 하지만 도중에 한 번이라도 방향을 바꾸면 왼쪽에서 들어온 전자가 오른쪽 끝에 도달하기 전에 왼쪽으로 되돌아갈 수 있습니다. 이때 오른쪽으로 진행하는 state에서 전자가 하나 줄어든 만큼 왼쪽으로 진행하는 state에는 전자가 하나 늘어납니다.

**Intra-subband** collision에서는 같은 subband 안에서 state가 바뀌고, **inter-subband** collision에서는 subband 번호 $n$도 바뀝니다. 어느 경우든 진행 방향이 바뀔 수 있습니다.

Electron 수를 정확히 세기 위해, 먼저 spin 하나에 대해 box normalization을 적용한 discrete state $a=(n,k_j)$를 사용합니다. 한 위치에서 일어나는 collision을 계산하므로 position과 time 표기는 생략합니다. $W_{a\to b}$는 특정 final state $b$로 옮겨갈 때의 **unblocked transition-rate coefficient**입니다. 충분히 짧은 $dt$ 동안 Pauli blocking을 적용하기 전의 transition probability는 약 $W_{a\to b}dt$입니다. Rate의 단위는 $\mathrm{s}^{-1}$입니다. 확률 자체가 아니라 시간당 발생 빈도를 나타내므로, 그 수치는 1보다 클 수도 있습니다. 단위 시간당 $a$에서 $b$로 전자가 옮겨 가는 평균 횟수를 $G_{a\to b}$로 쓰겠습니다. 각 state에서 들어오는 양과 나가는 양의 차이를 구하면

$$
\begin{aligned}
G_{b\to a}&=W_{b\to a}f_b(1-f_a),\\
G_{a\to b}&=W_{a\to b}f_a(1-f_b),\\
C_a[f]&=\sum_b(G_{b\to a}-G_{a\to b}).
\end{aligned}
\tag{24}
$$

입니다. Gain 항에서는 출발 state $b$가 채워져 있고 도착 state $a$가 비어 있어야 합니다. Loss 항은 그 반대입니다. $1-f$는 **Pauli blocking**을 나타냅니다. 이미 채워진 single-particle state에는 같은 spin의 electron이 하나 더 들어갈 수 없다는 뜻입니다. 이 모델은 미리 정한 scatterer나 bath가 일으키는 one-electron transition을 다루며, occupation들이 서로 독립적이라고 가정합니다. 가장 일반적인 BTE collision integral은 아닙니다. Electron-electron scattering에는 two-particle transition kernel과 추가 occupation factor가 필요합니다. Continuum limit에서는 state 수를 세는 가중치를 반영해 합을 적분으로 바꿉니다.

예를 들어 $f_a=0.8$, $f_b=0.2$이고, 두 방향의 rate가 $W_{a\to b}=W_{b\to a}=1000\,\mathrm{s}^{-1}$로 같다고 가정합니다. $a$로 들어오는 gain은 $1000(0.2)(0.2)=40\,\mathrm{s}^{-1}$, 빠져나가는 loss는 $1000(0.8)(0.8)=640\,\mathrm{s}^{-1}$입니다. 따라서 $C_a=-600\,\mathrm{s}^{-1}$, $C_b=+600\,\mathrm{s}^{-1}$입니다. State 하나의 occupation이 줄어든 만큼 다른 state에서 늘어납니다. 미분값이 음수라고 electron이 없어진 것은 아닙니다.

Transition rate는 어디서 구할까요? Perturbation $V$가 약하고 시간에 따라 변하지 않으며 final state가 연속적으로 분포한다면, **Fermi's golden rule**로 다음 elastic transition-rate kernel을 얻습니다.

$$
\begin{aligned}
V_{ba}&=\langle b\vert V\vert a\rangle,\\
W_{a\to b}&=\frac{2\pi}{\hbar}
\lvert V_{ba}\rvert^2\delta(E_b-E_a).
\end{aligned}
\tag{25}
$$

Final state에 대해 적분하면 delta function에 의해 energy conservation을 만족하는 state만 남습니다. $\delta(0)$에 유한한 숫자를 넣어 계산하는 것이 아닙니다. Matrix element는 initial wavefunction에 perturbation을 작용시킨 뒤 final wavefunction과의 overlap을 구한 값입니다. 따라서 inter-subband rate를 구하려면 subband energy뿐 아니라 transverse wavefunction도 알아야 합니다. Time-dependent perturbation theory에서 긴 시간의 극한을 취해 transition rate를 얻는 과정은 [MIT quantum-theory 강의 노트][golden]에 정리되어 있습니다.

<details markdown="1">
<summary>Subband 사이의 scattering에는 에너지 조건만 맞으면 될까요?</summary>

균일한 wire에서 perturbation matrix element의 transverse 부분은

$$
\begin{aligned}
V_{mn}(x)&=\int dy\,dz\,\phi_m^*(y,z)\\
&\quad{}\times V(x,y,z)\phi_n(y,z).
\end{aligned}
$$

입니다. Perturbation이 단면 전체에서 일정해 $V(x,y,z)=V(x)$라면, orthonormality로부터 $V_{mn}(x)=V(x)\delta_{mn}$을 얻습니다. 여기서 $\delta_{mn}$은 같은 mode이면 1, 다른 mode이면 0입니다. 이처럼 separation of variables가 성립할 때는 단면 전체에 일정한 perturbation으로 서로 다른 transverse mode를 섞을 수 없습니다. 반면 perturbation이 단면 안의 위치에 따라 달라지면 off-diagonal matrix element가 0이 아닐 수 있습니다. Energy conservation을 만족하는 final state가 있더라도, 실제 transition rate가 0이 아닌지는 overlap과 perturbation을 확인해야 알 수 있습니다.

</details>

Lattice vibration에 의한 scattering에서는 electron이 **phonon**과 $\hbar\omega$의 에너지를 주고받습니다. Phonon을 흡수하면 $E_b=E_a+\hbar\omega$, 방출하면 $E_b=E_a-\hbar\omega$입니다. 각 rate에는 phonon occupation에 따른 인자도 들어갑니다. Lattice는 electron과 에너지를 주고받으면서 일정한 온도를 유지하는 큰 환경, 즉 **thermal bath**로 작용할 수 있습니다. Electron만의 에너지는 보존되지 않을 수 있지만, electron과 bath를 합친 전체 에너지는 보존됩니다. Contact reservoir는 들어오는 electron의 occupation을 정하고, phonon bath는 흡수와 방출 rate를 정합니다. 실제 material 모델에서는 모든 event에 같은 rate를 넣지 않고 scattering mechanism별로 구분합니다.

### 전류가 0이어도 equilibrium이 아닐 수 있는 이유
{: id="전류가-0인-것만으로-equilibrium을-확인할-수는-없다" }

8절에서 양쪽 reservoir의 조건을 같게 맞추자 전류가 0이 됐습니다. 그러면 반대로 전류가 0인 걸 보고 equilibrium이라고 판단해도 될까요?

각 에너지에서 오른쪽과 왼쪽으로 움직이는 전자 수는 같지만 높은 에너지의 state는 가득 차 있고 낮은 에너지의 state는 비어 있다고 해 봅시다. 양쪽으로 흐르는 전류는 상쇄됩니다. 하지만 전자가 lattice에 에너지를 넘겨주고 낮은 에너지의 빈자리로 옮겨 갈 수 있다면 전류가 0인 순간에도 occupation은 변하고 있습니다.

전류를 볼 때는 **진행 방향**에 따라 두 흐름을 비교했습니다. 이번에는 state 두 개를 골라 한쪽에서 다른 쪽으로 옮겨 가는 전자 수와 그 반대 방향으로 옮겨 가는 전자 수를 비교해 봅시다.

Fermi function은 $f_a/(1-f_a)=\exp[-(E_a-\mu)/(k_BT)]$를 만족합니다. Transition이 가능하고 양방향 rate가 모두 0이 아닌 pair에 다음 조건을 적용하면 식 (24)의 gain과 loss가 상쇄됩니다.

$$
\frac{W_{a\to b}}{W_{b\to a}}
=\exp\!\left[-\frac{E_b-E_a}{k_BT}\right].
\tag{26}
$$

Equilibrium에서는 두 state 사이에서 단위 시간당 이동하는 평균 electron 수가 양방향에서 같습니다. 각 pair에서 성립하는 이 관계를 **detailed balance**라고 합니다. 여기서는 온도 $T$인 thermal bath와 결합된 transition rate에 이 조건을 적용합니다. 전류가 0이어도 에너지 분포는 계속 변할 수 있으므로, $I=0$이라고 $C[f]=0$인 것은 아닙니다.

같아야 하는 것은 rate 자체가 아니라 **occupation과 Pauli blocking을 반영해 단위 시간당 옮겨가는 평균 electron 수**입니다. 예를 들어 $E_a=\mu$, $E_b=\mu+k_BT$이면 $f_a=1/2$, $f_b=1/[1+\exp(1)]$이고 $W_{a\to b}=\exp(-1)W_{b\to a}$입니다. Equilibrium에서는 Pauli blocking까지 반영한 값이 두 방향 모두 $W_{b\to a}/[2(1+\exp(1))]$가 됩니다. 금지된 transition이라 두 rate가 모두 0이면 옮겨가는 electron 수도 이미 0이므로, rate의 비를 계산할 필요가 없습니다.

Elastic reciprocal scattering에서는 $E_a=E_b$이고 microscopic forward rate와 reverse rate가 같습니다. 이때

$$
\begin{aligned}
&f_b(1-f_a)-f_a(1-f_b)\\
&\quad=f_b-f_a.
\end{aligned}
\tag{27}
$$

이므로 $f\ll1$을 가정하지 않아도 elastic collision operator가 $f$에 대해 선형일 수 있습니다. 다만 이 상쇄를 근거로 일반적인 inelastic 계산에서도 Pauli blocking을 생략해서는 안 됩니다.

## 10. Particle conservation으로 계산을 검증하기
{: id="7-particle-conservation으로-계산을-검증하기" }

식 (24)를 모든 state $a$에 대해 더합니다. Electron 하나가 출발 state를 떠나면 도착 state의 electron 수는 하나 늘어납니다. 합에서 index $a,b$를 서로 바꾸면 gain과 loss가 상쇄되어 $\sum_a C_a=0$을 얻습니다. Continuum 표기로는 다음과 같습니다.

$$
\sum_n\frac{g_s}{2\pi}\int C_n[f]\,dk=0.
\tag{28}
$$

각 subband의 population이 따로 보존될 필요는 없습니다. Inter-subband exchange가 있으면 개별 population은 변할 수 있습니다. 결합된 모든 subband의 변화량을 더했을 때 교환 항이 상쇄되어야 합니다.

이제 식 (13)을 $k$에 대해 적분하고 모든 $n$에 대해 더하면

$$
\partial_tN+\partial_x\Phi=0.
\tag{29}
$$

을 얻습니다. 여기서는 질량이 일정하고 $\lvert k\rvert$가 충분히 커지면 distribution이 0으로 가므로, force 항의 적분은 0입니다. 식 (29)는 **continuity equation**입니다. 구간 안의 electron 수는 들어온 수에서 나간 수를 뺀 만큼 변한다는 뜻입니다. Stationary state에서는 $\partial_x\Phi=0$입니다. Electron을 생성하거나 없애는 항이 없는 wire에서 전류가 위치에 따라 계속 줄어든다면, 이를 단순히 scattering 때문이라고 설명할 수는 없습니다. 수치 계산이나 모델이 입자 수를 보존하는지 확인해야 합니다.

각 항을 따로 적분해 확인할 수도 있습니다. $\int\partial_kf_n\,dk=f_n(+\infty)-f_n(-\infty)=0$이고, collision의 합은 식 (28)에 따라 0입니다. 질량이 일정한 dispersion에서는 $v_n(k)$가 $x$에 의존하지 않으므로, spatial streaming 항을 적분하면 $\partial_x\Phi$가 됩니다. Stationary state에서 일정해야 하는 것은 **net flux**입니다. 각 방향의 flux 크기는 위치에 따라 달라질 수 있지만, 둘의 차이는 일정해야 합니다. Backscattering은 electron을 없애는 대신 진행 방향을 바꿉니다.

<details markdown="1">
<summary>단순한 relaxation-time 항이 particle conservation을 어길 수 있는 이유</summary>

가장 단순한 **relaxation-time approximation**, 줄여서 **RTA**에서는 모든 state에 같은 상수 relaxation time을 사용해 $C_n=-(f_n-f_n^{\rm target})/\tau$로 둡니다. Distribution이 시간 척도 $\tau$에 걸쳐 정해진 target에 가까워지게 합니다.

Target의 local density가 현재 density와 다르면, $C$를 적분한 값은 $(N^{\rm target}-N)/\tau$가 됩니다. 즉, 모델 안에서 electron이 생기거나 사라집니다. 여기처럼 relaxation time이 모든 state에서 같으면 target의 density를 현재 density에 맞춰 이 문제를 피할 수 있습니다. Relaxation time이 state마다 다르면 그 역수를 weight로 넣은 적분이 상쇄되어야 하므로, density만 같게 맞추는 것으로는 충분하지 않습니다. 다른 conservation law도 만족하는지, scattering mechanism을 적절히 나타내는지도 따로 확인해야 합니다. Equilibrium target을 고정하는 방식이 적절한 open-system relaxation model도 있습니다. 이를 channel 내부의 particle-conserving collision에 사용하려면 local density와 conservation law를 확인해야 합니다.

Elastic scattering에서는 총에너지를 유지한 채 방향이나 subband가 바뀝니다. 어떤 에너지에 전자가 몇 개씩 있는지는 그대로이므로 처음부터 에너지 분포가 Fermi function과 맞지 않았다면 elastic scattering만으로는 thermal equilibrium에 도달할 수 없습니다. 분포가 $f(k)=f(-k)$를 만족하더라도 local thermal distribution인 것은 아닙니다. Elastic BTE의 analytic solution을 해석할 때도 이 둘을 구분해야 합니다. [Baccarani et al.][elastic]

</details>

## 11. Elastic scattering과 총에너지 보존
{: id="8-elastic-inter-subband-scattering에서는-longitudinal-kinetic-energy가-달라진다" }

포물선 모양의 subband 하나만 생각하면, elastic scattering으로 전자의 진행 방향이 바뀌어도 속력은 그대로입니다. 에너지가 보존되니 다른 subband로 옮겨 갈 때도 속력이 같을 것 같습니다. 그런데 더 높은 mode로 옮겨 가면 단면 방향의 운동에 필요한 에너지가 늘어납니다. 그러면 wire를 따라 움직이는 데 쓸 수 있는 에너지는 얼마나 남을까요?

주어진 총에너지 $E$가 subband edge보다 높아 전자가 그 subband에서 길이 방향으로 진행할 수 있다면

$$
\begin{aligned}
K_n(E)&=E-\epsilon_n>0,\\
k_{n,\pm}(E)&=\pm\frac{\sqrt{2m^*(E-\epsilon_n)}}{\hbar},\\
v_n(E)&=\sqrt{\frac{2(E-\epsilon_n)}{m^*}}>0.
\end{aligned}
\tag{30}
$$

입니다. 여기서 $v_n(E)$는 velocity의 크기인 **speed**입니다. 방향 $s=\pm1$인 state의 velocity는 $s v_n(E)$입니다. $E<\epsilon_n$이면 해당 subband에는 그 에너지에서 길이 방향으로 진행할 수 있는 state가 없습니다.

$10\times8\,\mathrm{nm}^2$ wire에서 $E=130\,\mathrm{meV}$인 electron을 생각해 보겠습니다. 이 에너지에서 electron이 진행할 수 있는 state는 낮은 두 subband에 있습니다. Mode 1에서 mode 2로 elastic transition을 하면 longitudinal kinetic energy는 약 $79.3\,\mathrm{meV}$에서 $19.9\,\mathrm{meV}$로 줄어듭니다. 그만큼 transverse energy가 늘었으므로 총에너지는 $130\,\mathrm{meV}$ 그대로입니다. 세 번째 mode는 edge가 이 에너지보다 높아 electron이 진행할 state가 없습니다. 질량이 같고 edge가 다른 두 mode 사이에서 $k$를 유지한 채 mode 번호만 바꾸면 energy conservation을 어기게 됩니다.

<figure class="msbte-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-06-multi-subband-bte/fig-03-elastic-mobile.svg' %}" width="600" height="1270">
<img src="/assets/img/posts/2026-11-06-multi-subband-bte/fig-03-elastic.svg" alt="같은 총에너지를 나타내는 수평선이 두 subband parabola와 서로 다른 momentum에서 만나며, elastic inter-subband transition이 가능한 state를 보여 줍니다." width="1200" height="760">
</picture>
<figcaption markdown="span">그림 5. Elastic collision을 겪은 electron은 총에너지가 같은 state로 옮겨 갑니다. Longitudinal kinetic energy까지 같아야 하는 것은 아닙니다. Mode 2는 mode 1보다 subband edge가 높으므로, 같은 총에너지에서 longitudinal kinetic energy와 momentum의 크기가 더 작습니다. 청록색 화살표는 momentum이 양수인 두 state 사이의 transition을 나타냅니다. 이 경우 electron은 오른쪽으로 계속 움직이면서 느려집니다. 화살표는 real space에서 electron이 이동한 경로가 아닙니다. Energy stack에는 subband edge와 longitudinal kinetic energy를 따로 표시했습니다. 둘을 더하면 어느 mode에서나 130 meV입니다. 점선으로 표시한 세 번째 subband는 edge가 이 에너지보다 높아 진행할 state가 없습니다.</figcaption>
</figure>

### 1차원 density of states
{: id="1차원-density-of-states" }

7절에서 state 수를 셀 때는 wavevector가 일정한 간격으로 떨어져 있었습니다. Dispersion curve의 기울기가 크면 같은 에너지 구간에 들어가는 wavevector의 범위가 작아서 state가 몇 개 안 됩니다. 기울기가 작으면 반대로 더 많은 state가 들어갑니다. 이 기울기가 velocity에 비례하므로, 8절에서 속력이 서로 달랐던 두 mode에 대해 state 수도 비교할 수 있습니다.

위치 $x$를 고정하고 $f_{n,s}(x,E)=f_n(x,k_{n,s}(E))$로 씁니다. Occupation은 그대로 두고 state를 표시하는 변수만 바꾼 것입니다. 에너지에 대해 정규화한 새 distribution을 도입한 것은 아닙니다. 어느 방향이든 $\lvert dE/dk\rvert=\hbar v_n$이므로 $\lvert dk/dE\rvert=1/(\hbar v_n)$입니다. 따라서 폭이 작은 에너지 구간에서 단위 길이당 평균 전자 수는

$$
\begin{aligned}
dN_{n,s}&=\frac{g_s}{2\pi}f_{n,s}\left\lvert\frac{dk}{dE}\right\rvert dE\\
&=\frac{g_s}{h v_n}f_{n,s}\,dE.
\end{aligned}
$$

입니다. 여기서 **density of states**는 단위 에너지 구간에 가능한 state 수를 나타내며, 지금은 wire의 단위 길이당 값으로 정의합니다. 그러면

$$
\begin{aligned}
w_{n,s}&=\frac{g_s}{h v_n},\\
N_n&=\int_{\epsilon_n}^{\infty} w_{n,+}(f_{n,+}+f_{n,-})\,dE,\\
\Phi_n&=\frac{g_s}{h}\int_{\epsilon_n}^{\infty}
(f_{n,+}-f_{n,-})\,dE,\\
\Phi&=\sum_n\Phi_n .
\end{aligned}
\tag{31}
$$

입니다. 여기서 occupation은 위치 $x$, 에너지 $E$에서의 값이며 $\Phi_n$은 mode $n$의 flux입니다. $h=2\pi\hbar$이며, $w_{n,s}$는 한 방향에 대해 단위 길이당, 단위 에너지당 가능한 state 수입니다. Spin도 포함합니다. $h$와 velocity에 SI 단위를 사용했다면, 이 적분의 에너지는 joule 단위여야 합니다.

Density에 곱해지는 weight는 edge 근처에서 $1/\sqrt{E-\epsilon_n}$로 발산합니다. 적분값 자체는 유한하지만, threshold에 직접 값을 대입하는 수치 적분은 문제가 됩니다. **Quadrature**는 여러 지점의 함수값에 weight를 곱해 더하는 수치 적분 방법입니다. 함수값이 발산하는 지점을 그대로 사용해서는 안 됩니다. 반면 flux에서는 speed가 상쇄되어 $v_n w_{n,s}=g_s/h$가 됩니다. 느린 branch에는 같은 에너지 구간에 더 많은 state가 있지만, 각 electron의 speed는 작기 때문입니다. 이런 threshold singularity는 energy-space nanowire BTE의 discretization을 어렵게 하는 요인입니다. [Noei et al.][noei]

예제 wire의 $130\,\mathrm{meV}$에서 두 mode의 speed는 약 $3.83\times10^5$, $1.92\times10^5\,\mathrm{m/s}$입니다. 이 에너지 주변의 좁은 $1\,\mathrm{meV}$ 구간에서 DOS가 일정하다고 근사합니다. Spin을 포함해 **한 방향에서** 가능한 state 수는 길이 1 micrometre당 각각 약 1.26개와 2.52개입니다. 느린 mode의 density weight가 약 두 배 크지만, flux를 구할 때 각 weight에 speed를 곱하면 이 차이가 상쇄됩니다.

그렇다면 8절의 예제에서 더 빠른 mode 1이 전류에 더 많이 기여할까요? 두 mode의 incoming occupation이 방향별로 같고 반사가 없다면 **같은 에너지 구간에서 두 mode가 만드는 전류는 같습니다.** Mode 2는 전자의 속력이 절반 정도지만 같은 에너지 구간에 전자가 두 배쯤 더 많아 두 효과가 상쇄됩니다. 다만 모든 에너지에 대해 적분하면 결과가 달라집니다. Mode 1은 mode 2보다 더 낮은 에너지부터 전류에 기여하기 때문입니다.

## 12. Particle conservation을 만족하는 collision model
{: id="9-particle-conservation을-만족하는-작은-coupled-collision-model" }

균일한 wire에서 elastic scattering만 일어나면 총에너지마다 문제를 따로 풀 수 있습니다. 여기서는 subband와 진행 방향의 조합 하나를 **branch**라고 부릅니다. $130\,\mathrm{meV}$에서 electron이 진행할 수 있는 네 branch를 $a=(1,+),(1,-),(2,+),(2,-)$ 순서로 놓습니다. $f_a(x)$는 각 branch의 occupation입니다.

9절에서는 한 state에서 줄어든 만큼 다른 state에서 occupation이 늘어났습니다. 두 branch 사이에서도 그렇게 계산하면 될까요? 130 meV 부근에서 같은 폭의 에너지 구간을 잡으면 느린 쪽의 state 수가 빠른 쪽의 두 배쯤 됩니다. 빠른 쪽에서 빠져나간 전자가 모두 느린 쪽으로 옮겨 갔다면, 느린 쪽의 occupation은 빠른 쪽에서 줄어든 값의 절반 정도만 늘어나야 합니다.

State 수가 속력에 반비례하니 occupation의 변화율은 속력에 비례하도록 정하면 두 효과가 상쇄됩니다. 이처럼 특정 물질의 scattering 과정에서 rate를 직접 유도하는 대신, 전자 수 보존 같은 조건을 만족하도록 계수를 정하는 방식을 **phenomenological model**이라고 합니다. 계수 $\kappa_{ab}=\kappa_{ba}$는 음이 아니고 inverse length 단위를 가지며, $\kappa_{aa}=0$으로 둡니다.

$$
\begin{aligned}
C_a[f]&=v_a\sum_b\kappa_{ab}(f_b-f_a),\\
s_a\frac{df_a}{dx}&=\sum_b\kappa_{ab}(f_b-f_a).
\end{aligned}
\tag{32}
$$

두 번째 줄은 stationary BTE $s_av_a\partial_xf_a=C_a$를 speed로 나눈 식입니다. $\kappa_{ab}$ **자체는 초당 rate가 아니며, 단위는 inverse length입니다.** Loss-rate coefficient는 $v_a\kappa_{ab}$입니다. 즉, 이 예제에서는 loss rate가 speed에 비례하도록 정했습니다. 실제 microscopic scattering에서는 rate가 에너지와 subband에 따라 달라지는 방식이 일반적으로 더 복잡합니다.

이제 각 branch의 $C_a$에 density weight를 곱해 더하면 전체 전자 수가 보존되는지 확인할 수 있습니다.

$$
\begin{aligned}
\sum_a w_a C_a
&=\frac{g_s}{h}\sum_{a,b}\kappa_{ab}(f_b-f_a)\\
&=0.
\end{aligned}
\tag{33}
$$

으로 각 pair의 항이 상쇄됩니다. 모든 branch의 occupation이 $f_a=f_0(E)$로 같을 때도 collision에 의한 변화는 없습니다. 따라서 이 모델에서는 에너지별 electron 수가 보존되며, 모든 branch에 같은 Fermi occupation을 넣으면 그 값이 유지됩니다. Electron은 다른 branch로 옮겨 갈 수 있지만, 총에너지가 변하는 energy relaxation은 일어나지 않습니다.

같은 subband에서 방향이 바뀌는 $+\leftrightarrow-$ transition에는 계수 $\beta_n$을 사용합니다. 다른 subband로 옮겨 가는 transition에는 네 가지 방향 조합마다 $\gamma/2$를 사용합니다. 출발 branch 하나에서 다른 subband의 두 방향으로 갈 수 있으므로, 이 두 inverse-length 계수를 더하면 $\gamma$가 됩니다. 2로 나눈 것은 두 final direction에 계수를 똑같이 나눠 주기 위해서입니다. Phonon selection rule에서 유도한 값은 아닙니다. 앞에서 정한 네 branch의 순서로 쓰면

$$
\kappa=\begin{pmatrix}
0&\beta_1&\gamma/2&\gamma/2\\
\beta_1&0&\gamma/2&\gamma/2\\
\gamma/2&\gamma/2&0&\beta_2\\
\gamma/2&\gamma/2&\beta_2&0
\end{pmatrix}.
$$

입니다. 같은 방향을 유지한 mode conversion도, 방향이 뒤집히는 transition도 가능합니다. 코드에서는 이 matrix를 `K`라고 부릅니다. 식 (30)의 longitudinal kinetic energy $K_n$과는 다릅니다.

서로 다른 subband의 branch 한 쌍으로 DOS weight가 왜 필요한지 확인해 보겠습니다. 길이와 시간의 단위를 맞춰 $v_a=2$, $v_b=1$, $\kappa_{ab}=0.1$, $f_a=0.8$, $f_b=0.2$라고 가정합니다. 이 pair에서는 $C_a=-0.12$, $C_b=+0.06$입니다. 두 occupation 변화율의 합은 0이 아니지만 $C_a/v_a+C_b/v_b=-0.06+0.06=0$입니다. 느린 branch에는 단위 에너지당 state가 두 배 많기 때문입니다. 각 branch의 occupation 변화율과 electron 수의 변화율을 혼동하면 안 됩니다.

```python
def coupling_matrix(n_modes, beta=0.02, gamma=0.01):
    # Order: (mode 1,+), (mode 1,-), (mode 2,+), (mode 2,-), ...
    # beta and gamma are in nm^-1 because the solver uses x in nm.
    K = np.zeros((2 * n_modes, 2 * n_modes))
    for n in range(n_modes):
        K[2*n, 2*n+1] = K[2*n+1, 2*n] = beta
    for n in range(n_modes):
        for m in range(n + 1, n_modes):
            K[2*n:2*n+2, 2*m:2*m+2] = gamma / 2
            K[2*m:2*m+2, 2*n:2*n+2] = gamma / 2
    return K

def collision_rhs(f, speeds, K):
    # Occupations, not particle counts, are the inputs.
    # Multiplication by speed converts inverse length into inverse time.
    return speeds * (K @ f - K.sum(axis=1) * f)

speed_units = np.array([2., 2., 1., 1.])
K_demo = coupling_matrix(2)
C_demo = collision_rhs(np.array([.9, .1, .3, .3]), speed_units, K_demo)
assert abs(np.sum(C_demo / speed_units)) < 1e-14
assert np.allclose(collision_rhs(np.full(4, .4), speed_units, K_demo), 0)
```

이 예제에서는 길이와 시간의 단위를 맞춰 임의의 speed를 넣고, weight를 곱한 collision 항의 합이 상쇄되는지 확인합니다. 실제 rate를 계산할 때도 metre와 $\mathrm{m}^{-1}$ 또는 nanometre와 $\mathrm{nm}^{-1}$처럼 단위를 맞춰야 합니다.

<details markdown="1">
<summary>Branch마다 speed가 달라도 Pauli factor가 상쇄되는 이유</summary>

Branch $a$에서 $b$로 갈 때 Pauli blocking을 적용하기 전의 transition-rate coefficient는 $r_{a\to b}=v_a\kappa_{ab}$입니다. Branch $a$에서 단위 길이당, 단위 에너지당 평균 전자 수는 $w_af_a$입니다. 여기에 rate와 도착할 state가 비어 있을 확률을 곱한 뒤, 반대 방향으로 옮겨 가는 양을 빼면 다음과 같습니다.

$$
\begin{aligned}
&w_ar_{a\to b}f_a(1-f_b)\\
&\quad-w_br_{b\to a}f_b(1-f_a).
\end{aligned}
\tag{34}
$$

대칭성에 의해 $w_ar_{a\to b}=w_br_{b\to a}=g_s\kappa_{ab}/h$입니다. 식 (34)는 branch $a$에서 나가는 양에서 들어오는 양을 뺀 값입니다. 따라서 부호를 바꾼 뒤 $w_a$로 나누면 식 (27)처럼 Pauli factor가 상쇄되어 식 (32)를 얻습니다. Equilibrium에서는 occupation이 같아야 합니다. $v_a\ne v_b$일 때 branch별 particle density까지 같아야 하는 것은 아닙니다.

</details>

## 13. Subband 하나의 analytic solution으로 solver 검증하기
{: id="10-한-subband의-해석해로-solver-검증하기" }

주어진 에너지에서 electron이 진행할 수 있는 subband가 하나뿐이라고 가정합니다. $\kappa_{+-}=\beta$로 두고, 그 에너지에서 $f_+(0)=f_L$, $f_-(L)=f_R$를 지정하면 식 (32)는 다음과 같이 간단해집니다.

$$
\begin{aligned}
\frac{df_+}{dx}&=-\beta(f_+-f_-),\\
\frac{df_-}{dx}&=-\beta(f_+-f_-).
\end{aligned}
\tag{35}
$$

좌표 $x$는 왼쪽 contact를 원점으로 잡고 오른쪽으로 갈수록 증가하도록 정의합니다. 두 식을 미분할 때 모두 오른쪽을 양의 방향으로 잡습니다. 왼쪽으로 움직인다는 정보는 velocity의 음의 부호에 이미 들어 있으므로, 그래프의 축을 따로 뒤집지 않습니다. 진행 방향이 반대여도 두 profile의 기울기는 같을 수 있습니다.

두 식을 빼면 $\Delta=f_+-f_-$가 일정함을 알 수 있습니다. 첫 번째 식은 왼쪽에서, 두 번째 식은 오른쪽에서 적분하면

$$
\begin{aligned}
\Delta&=\frac{f_L-f_R}{1+\beta L},\\
f_+(x)&=f_L-\beta x\Delta,\\
f_-(x)&=f_R+\beta(L-x)\Delta.
\end{aligned}
\tag{36}
$$

분모에 $\beta L$이 들어가는 이유는 왼쪽 contact에서 두 occupation을 비교하면 알 수 있습니다. 왼쪽으로 나가는 전자의 occupation은 $f_R$가 아니라 $f_R+\beta L\Delta$입니다. 오른쪽으로 들어오는 전자의 occupation $f_L$에서 이 값을 뺀 결과가 $\Delta$이므로, 정리하면 $f_L-f_R=\Delta+\beta L\Delta$입니다. 즉, 두 contact가 서로 다르게 주입하면 backscattering 때문에 wire 안에서의 occupation 차이는 양쪽에서 주입한 occupation 차이보다 작아집니다.

$\beta=0$이면 모든 위치에서 $f_+=f_L$, $f_-=f_R$입니다. $\beta L\gg1$이면 두 occupation의 차이는 작아집니다. 그래도 양쪽 inflow가 다르면 두 값이 완전히 같아지지는 않으므로 전류는 여전히 흐릅니다. Ballistic occupation 차이 $f_L-f_R$에 곱해지는 계수를 transmission factor로 정의하면

$$
\mathcal T(E)=\frac{1}{1+\beta(E)L}.
\tag{37}
$$

입니다. $f_L=f_R$이면 식 (36)에서 $f_+=f_-=f_L$이고, $\beta$에 관계없이 전류는 0입니다. 식 (37)의 계수는 이때도 정의되므로, 값이 모두 0인 두 전류를 나눌 필요는 없습니다. $f_L=0.9$, $f_R=0.2$, $\beta L=2$이면 일정한 occupation 차이는 $0.7/3$입니다. 이때 $f_-(0)\simeq0.667$, $f_+(L)\simeq0.433$입니다. 양쪽 contact에서 나가는 electron의 occupation은 그쪽 reservoir의 occupation과 다릅니다. Scattering으로 wire를 빠져나오는 electron의 distribution이 바뀌어도, wire 안의 net flux는 위치에 따라 변하지 않습니다.

<figure class="msbte-figure">
<picture class="rsna-results-figure">
<source media="(max-width: 560px)" srcset="{% include media-url.html src='/assets/img/posts/2026-11-06-multi-subband-bte/fig-04-profiles-mobile.svg' %}" width="600" height="1310">
<img src="/assets/img/posts/2026-11-06-multi-subband-bte/fig-04-profiles.svg" alt="Ballistic occupation은 방향별로 일정합니다. Elastic backscattering이 있으면 두 profile이 같은 기울기로 변하고, 양방향 occupation의 차이는 ballistic일 때보다 작습니다." width="1200" height="745">
</picture>
<figcaption markdown="span">그림 6. 두 경우 모두 들어오는 occupation은 0.9와 0.2입니다. Scattering이 있으면 각 방향의 occupation은 위치에 따라 변하지만 둘의 차이는 일정합니다. Net current는 ballistic일 때보다 작지만 wire의 어느 위치에서나 같습니다. Electron이 이동할수록 전류가 계속 줄어드는 것은 아닙니다.</figcaption>
</figure>

<details markdown="1">
<summary>방향이 바뀔 때까지 이동한 거리와 momentum relaxation을 기준으로 구한 거리는 왜 두 배 차이 날까요?</summary>

균일한 one-subband system에서 Pauli blocking을 적용하기 전의 reversal-rate coefficient는 $r=v\beta$입니다. Final state가 거의 비어 있는 dilute limit에서는 reversal을 **Poisson process**, 즉 일정한 rate로 event가 서로 독립적으로 일어나는 과정으로 다룰 수 있습니다. 이때 event 사이의 평균 이동 거리는 $v/r=1/\beta$입니다. Occupation이 커지면 Pauli blocking에 따라 실제로 허용되는 event의 rate가 달라집니다. 이때는 $1/\beta$를 곧바로 event 사이의 평균 거리라고 해석할 수 없습니다.

반면 streaming이 없을 때 두 방향의 occupation 차이는 Pauli factor의 elastic cancellation에 의해 여전히 $d(f_+-f_-)/dt=-2r(f_+-f_-)$를 따릅니다. 따라서 momentum-relaxation time은 $1/r$이 아니라 $\tau_m=1/(2r)$입니다.

즉, $v\tau_m=1/(2\beta)$인 반면 식 (37)에 나타나는 길이는 $1/\beta$입니다. 정의가 다른 scattering length를 같은 값처럼 사용하면 안 됩니다. 아래 실습에서 조절하는 $\beta$와 $\gamma$도 그 자체로 일반적인 mean free path를 뜻하지는 않습니다.

</details>

## 14. Finite-volume method로 particle-conserving solver 만들기
{: id="11-finite-volume-method로-particle-conserving-solver-만들기" }

주어진 에너지에서 두 subband에 모두 진행할 state가 있다면, 양방향을 포함해 구해야 할 occupation 함수가 네 개입니다. Collision으로 electron이 다른 branch로 옮겨 갈 수 있으므로 네 함수를 함께 풀어야 합니다. **Finite-volume method**에서는 wire를 길이가 $\Delta x=L/N_x$인 cell $N_x$개로 나누고, 각 cell에 branch별 occupation을 저장합니다. 두 cell 사이의 경계면을 face라고 합니다.

오른쪽으로 가는 electron의 upstream 값은 왼쪽 cell에서 가져옵니다. 왼쪽으로 가는 electron이라면 오른쪽 cell에서 가져옵니다. 이러한 **upwind** 방식은 정보가 전달되는 방향에 맞춰 값을 선택합니다. Cell $i$의 branch $a$에 대해

$$
f_{i,a}-f_{\rm up,a}=
\Delta x\sum_b\kappa_{ab}(f_{i,b}-f_{i,a}).
\tag{38}
$$

입니다. $s_a=-1$에서는 velocity가 음수인 동시에, upstream에 맞춰 spatial difference의 방향도 바뀌므로 두 부호가 상쇄됩니다. 그래서 식의 왼쪽은 두 진행 방향에서 같은 형태가 됩니다. 양 끝의 inflow face에서는 $f_{\rm up}$에 reservoir occupation을 넣습니다. Outgoing boundary value는 지정하지 않습니다.

아래 구현은 모든 미지수를 하나의 dense linear system으로 묶습니다. Matrix의 0인 원소까지 저장하는 대신 식의 구조를 이용하면 더 효율적으로 풀 수 있습니다. 다운로드할 수 있는 reference implementation은 cell별 matrix 묶음을 순서대로 제거하는 block elimination을 사용합니다. Branch 수가 일정하면 공간 방향의 linear system을 푸는 계산량은 cell 수에 비례합니다.

식 (38)의 양변을 $\Delta x$로 나눈 뒤 미지수를 포함한 항을 모두 왼쪽으로 옮기면 diagonal coefficient는 $1/\Delta x+\sum_b\kappa_{ab}$가 됩니다. 같은 cell에서 다른 branch와 연결되는 collision off-diagonal coefficient는 $-\kappa_{ab}$이고, upstream coefficient는 $-1/\Delta x$입니다. 이미 값이 정해진 reservoir inflow는 오른쪽으로 옮깁니다. 코드의 `laplacian`은 `diag(K.sum(axis=1)) - K`이며, collision의 loss에서 gain을 뺀 matrix입니다.

```python
def solve_shell_demo(length_nm, K, f_left, f_right, cells=24):
    branches = K.shape[0]
    assert branches % 2 == 0 and np.allclose(K, K.T)
    assert np.all(K >= 0) and np.allclose(np.diag(K), 0)
    dx = length_nm / cells
    laplacian = np.diag(K.sum(axis=1)) - K
    A = np.zeros((cells * branches, cells * branches))
    rhs = np.zeros(cells * branches)
    plus = np.arange(branches) % 2 == 0
    for i in range(cells):
        block = slice(i * branches, (i + 1) * branches)
        A[block, block] = np.eye(branches) / dx + laplacian
        for a in range(branches):
            row = i * branches + a
            upstream = i - 1 if plus[a] else i + 1
            if 0 <= upstream < cells:
                A[row, upstream * branches + a] -= 1 / dx
            else:
                rhs[row] += (f_left if plus[a] else f_right) / dx
    f = np.linalg.solve(A, rhs).reshape(cells, branches)
    # Each face uses upwind values from DIFFERENT neighboring cells.
    fp = np.vstack([np.full((1, branches // 2), f_left), f[:, plus]])
    fm = np.vstack([f[:, ~plus], np.full((1, branches // 2), f_right)])
    face_flux = np.sum(fp - fm, axis=1)  # dimensionless spectral flux
    return (np.arange(cells) + .5) * dx, f, face_flux

x_nm, f, q_faces = solve_shell_demo(100, coupling_matrix(2), .9, .2)
print("occupation range:", f.min(), f.max())
print("face-flux variation:", np.ptp(q_faces))
assert f.min() >= .2 - 1e-12 and f.max() <= .9 + 1e-12
assert np.ptp(q_faces) < 1e-11
```

`face_flux`는 $q=\sum_n(f_{n,+}^{\rm face}-f_{n,-}^{\rm face})$입니다. 여기에 $g_s/h$를 곱하면 단위 에너지당 electron flux를 SI 단위로 구할 수 있습니다. 내부 face에서 $+$ occupation은 왼쪽 cell, $-$ occupation은 오른쪽 cell의 값을 사용합니다.

식 (38)을 모든 branch에 대해 더하면 collision 항이 상쇄되어 각 cell의 왼쪽 face와 오른쪽 face에서 net flux가 같아집니다. 이 conservation law는 discrete equation에서도 정확히 성립합니다. 반면 같은 cell 안의 값으로 계산한 $\sum_{n,s}s f_{i,n,s}$는 face flux의 근사일 뿐입니다. Grid 간격이 유한하면 위치에 따라 달라질 수 있습니다.

### Flux 보존과 별개로 남는 grid 오차
{: id="conservation이-정확해도-continuum-solution과는-오차가-남는다" }

어느 cell의 face에서 계산해도 net flux가 같으니 전자 수는 보존됩니다. 그렇다면 flux의 크기도 정확할까요? 13절에서 양쪽의 incoming occupation이 0.9와 0.2이고 $\beta L=2$인 경우, 해석적으로 구한 무차원 flux는 $q=0.7/3\simeq0.233$입니다. 같은 wire를 cell 하나로 계산하면 왼쪽 face에서도 0.42, 오른쪽 face에서도 0.42가 나옵니다. **양쪽 값은 정확히 일치하지만 둘 다 정확한 값보다 큽니다.**

First-order upwind에는 discretization error가 있습니다. Profile이 실제 해보다 퍼지게 만드는 오차를 **numerical diffusion**이라고 부릅니다. Subband가 하나일 때 위 scheme의 discrete contact transmission을 정확히 구하면

$$
\begin{aligned}
\mathcal T_{N_x}&=\frac{1+\beta\Delta x}{1+\beta L+\beta\Delta x},\\
\lim_{N_x\to\infty}\mathcal T_{N_x}&=\frac{1}{1+\beta L}.
\end{aligned}
\tag{39}
$$

입니다. 어떤 grid에서도 face flux는 보존하지만, grid를 세분화해 $\Delta x\to0$으로 보낼 때 continuum solution에 수렴합니다. Conservation을 확인했다고 convergence까지 확인한 것은 아닙니다.

<details markdown="1">
<summary>Cell 하나를 손으로 풀고 finite-grid transmission 유도하기</summary>

Subband 하나, 길이 $100\,\mathrm{nm}$인 cell 하나에 $\beta=0.02\,\mathrm{nm}^{-1}$, incoming occupation 0.9와 0.2를 넣습니다. 식 (38)의 양변을 $\Delta x$로 나누면

$$
\begin{pmatrix}0.03&-0.02\\-0.02&0.03\end{pmatrix}
\begin{pmatrix}f_+\\f_-\end{pmatrix}
=\begin{pmatrix}0.009\\0.002\end{pmatrix}.
$$

가 됩니다. Matrix의 계수와 오른쪽 vector의 단위는 $\mathrm{nm}^{-1}$입니다. 해는 $f_+=0.62$, $f_-=0.48$입니다. 왼쪽 face에서는 $q_L=0.9-0.48=0.42$, 오른쪽에서는 $q_R=0.62-0.2=0.42$입니다. 하지만 **cell 내부**의 두 값을 빼면 0.14밖에 되지 않습니다. 하나의 face를 지나는 두 방향의 population은 서로 반대쪽에서 옵니다. 따라서 같은 cell의 값만 빼면 discrete current를 잘못 계산하게 됩니다.

길이가 같은 cell $N_x$개에 1부터 번호를 붙이고 $d_i=f_{i,+}-f_{i,-}$로 둡니다. Cell $i$와 다음 cell 사이의 face에서 식 (38)을 이용해 flux를 구해 봅시다. 왼쪽 cell에서 왼쪽으로 가는 branch의 식을 쓰면 $q=(1+\beta\Delta x)d_i$입니다. 오른쪽 cell에서 오른쪽으로 가는 branch의 식을 쓰면 같은 식에서 $d_i$가 $d_{i+1}$로 바뀝니다. 두 값이 같으므로 모든 cell에서 $d_i=d$로 일정합니다. 오른쪽으로 진행하는 branch의 occupation은 cell 하나를 지날 때마다 $-\beta\Delta x\,d$만큼 변합니다. 왼쪽 끝에서 오른쪽 끝까지 이 변화량을 모두 더하면 $f_L-f_R=\beta Ld+q$이므로

$$
\begin{aligned}
f_L-f_R&=(1+\beta L+\beta\Delta x)d,\\
q&=(1+\beta\Delta x)d.
\end{aligned}
$$

입니다. $q/(f_L-f_R)$를 계산하면 식 (39)를 얻습니다. Finite-grid 식은 주어진 grid에서 solver가 내야 하는 값을 알려줍니다. Continuum 식은 grid 간격을 0으로 보낼 때 수렴해야 하는 값을 알려줍니다. 두 식은 검증하는 대상이 다릅니다.

</details>

```python
beta, length_nm = 0.02, 100.0
exact = 1 / (1 + beta * length_nm)
errors = []
for nx in (12, 24, 48):
    _, _, q = solve_shell_demo(length_nm, coupling_matrix(1, beta), .9, .2, nx)
    transmission = q[0] / (.9 - .2)
    dx = length_nm / nx
    discrete = (1 + beta * dx) / (1 + beta * length_nm + beta * dx)
    assert np.isclose(transmission, discrete)
    errors.append(abs(transmission - exact))
    print(nx, round(transmission, 6), round(abs(transmission - exact), 6))
assert errors[2] < errors[1] < errors[0]
```

{% include interactive/article-lab.html id="msbte-scattering" %}

총에너지를 두 번째 subband edge보다 낮게 두었다가 그 위로 올려 보세요. 세 번째 그래프에서 수평선이 두 번째 포물선과도 만나기 시작합니다. 새로 생긴 두 교점은 각각 왼쪽과 오른쪽으로 움직이는 state입니다.

여기서 에너지를 조금 더 높이면 교점은 움직이는데 첫 번째 그래프의 occupation은 그대로입니다. 왜 그럴까요? 이 실습에서는 들어오는 occupation을 직접 지정합니다. 진행할 수 있는 branch가 그대로라면 에너지가 바뀌어도 scattering 계수는 같고, 식 (32)에서 speed는 약분됩니다. 반면 8절처럼 thermal reservoir가 전자를 주입하면 $f_L(E)$와 $f_R(E)$ 자체가 에너지에 따라 달라지므로 같은 두 subband에 전자가 들어와도 occupation이 달라질 수 있습니다.

Scattering이 전혀 없을 때, 같은 subband 안에서만 방향이 바뀔 때, 다른 subband로도 이동할 수 있을 때를 비교해 보세요. Occupation 곡선 위의 점은 전자 하나가 아니라 cell 중심에서 구한 값입니다. 두 번째 그래프에서 mode별 flux는 위치에 따라 달라져도 합은 일정해야 합니다. 두 번째 subband에서 전자가 진행할 수 없는 에너지에서는 해당 조작 항목이 비활성화됩니다. 에너지를 다시 올리면 이전 설정을 그대로 쓸 수 있습니다. 양쪽에서 주입하는 모든 occupation에 같은 값을 더해도 두 방향의 차이가 그대로라면 net flux는 바뀌지 않습니다.

각 contact에서 두 mode에 같은 occupation을 주입하면 첫 번째 그래프에서 같은 방향의 두 곡선이 겹칩니다. 두 mode에 같은 scattering 계수를 썼기 때문입니다. 두 곡선을 따로 보려면 **왼쪽에서 mode별로 다르게 주입 (nonthermal)**을 켜 보세요. Mode 1은 기본값인 0.9로 두고 mode 2는 0.3으로 설정하거나, 반대로 mode 2의 값을 더 크게 줄 수도 있습니다. 이 설정은 equilibrium reservoir 대신 mode별로 서로 다른 분포를 지정하는 것이지, 실제 filter의 성능을 계산하는 것은 아닙니다.

세 가지 조건을 비교해 보세요. 모두 길이가 $100\,\mathrm{nm}$인 wire에서 총에너지는 $130\,\mathrm{meV}$로 고정합니다. 이때 전자는 두 mode 모두에서 길이 방향으로 움직일 수 있습니다.

- **Mode 사이의 재분배**: 왼쪽에서 mode 1과 2에 각각 0.9와 0.1을, 오른쪽에서는 두 mode에 모두 0.5를 주입합니다. 두 mode의 flux는 방향이 반대입니다. 주입 조건과 $\beta$는 그대로 두고 $\gamma=0$으로 계산한 회색 선과 비교해 보세요. Mode별 flux가 달라져도 두 값을 더하면 0입니다.
- **Grid 수렴 비교하기**: $\beta=\gamma=0.04\,\mathrm{nm}^{-1}$일 때 cell 수를 12개에서 24개, 36개로 늘려 보세요. 두 번째 그래프에서 전체 flux는 언제나 수평선이지만 그 높이는 달라집니다. 네 번째 그래프에서 빨간 세로선은 선택한 cell 수를 나타냅니다. Continuum 해를 기준으로 한 transmission의 상대 오차는 **40.00%, 20.69%, 13.95%**로 줄어듭니다. Cell이 12개뿐이어도 전자 수는 정확히 보존되지만, 전류는 세 경우 중 가장 부정확합니다.
- **주입량이 다를 때**: scattering 계수는 그대로 두고 왼쪽에서 각각 0.9와 0.3을, 오른쪽에서는 모두 0.2를 주입합니다. 이제 두 mode의 occupation이 위치에 따라 서로 다르게 변합니다. 그래도 전체 flux를 손으로 계산해 볼 수 있을까요?

**두 mode의 계수가 이 예제처럼 대칭이면 가능합니다.** 식 (32)에서 오른쪽으로 움직이는 두 mode의 식을 더해 보세요. 진행 방향을 유지한 채 mode만 바뀌는 항은 한쪽에서 빠진 만큼 다른 쪽에 더해져 상쇄됩니다. 반면 방향이 바뀌는 경우는 두 가지입니다. 같은 mode 안에서 방향을 바꾸는 계수가 $\beta$, 다른 mode로 옮겨 가면서 방향까지 바꾸는 계수가 $\gamma/2$입니다. 따라서 두 occupation을 **더한 값**은 식 (35)에서 $\beta$ 대신 $\alpha=\beta+\gamma/2$를 넣은 식을 따릅니다. 왼쪽으로 가는 두 mode의 식을 더해도, cell별로 나눈 식 (38)을 더해도 마찬가지입니다.

마지막 예제에서 양쪽에서 주입한 occupation 합의 차이는 $D=(0.9+0.3)-(0.2+0.2)=0.8$입니다. 식 (37)과 (39)에 $\alpha=0.06\,\mathrm{nm}^{-1}$를 넣고 각각의 transmission에 $D$를 곱하면 전체 flux가 나옵니다. 공간을 cell로 나누기 전에는 $q=0.8/7\simeq0.114286$인데, 12개로 나눠 계산하면 $q=0.8\times0.20=0.16$입니다. **40%나 크게 나온 셈입니다.** 이렇게 검증할 수 있는 건 mode별 flux가 아니라 전체 flux입니다.

실습에서는 $D=0$일 때도 **transmission의 오차**를 표시합니다. 이때 전체 flux는 두 계산 모두 0이어서 flux의 상대 오차는 정의할 수 없습니다. 두 mode에서 방향이 바뀌는 계수 $\beta$가 서로 다르면 일반적으로 이런 방식으로 식을 합칠 수 없습니다.

## 15. Ballistic 전류를 에너지 적분으로 구하기
{: id="12-에너지를-적분해-전류-구하기-ballistic-benchmark" }

130 meV 부근의 작은 에너지 구간에서는 두 mode가 전류에 똑같이 기여했습니다. 하지만 전류계로 측정할 때는 모든 에너지에서 오는 전류가 합쳐집니다. 첫 번째와 두 번째 subband edge 사이에서는 첫 번째 mode만 전류에 기여하고, 세 번째 edge보다 높은 에너지에서는 적어도 세 개의 mode로 전자가 이동할 수 있습니다. 이 차이가 전체 전류에 얼마나 영향을 주는지 보려고 다시 scattering이 없는 경우부터 계산해 봅시다.

균일한 ballistic wire에서 두 방향의 occupation은 식 (22)로 구했습니다. 이제 그 차이를 식 (31)에 넣어 전류를 구해 봅시다. Mode $n$의 edge부터 위로 두 occupation의 차이를 에너지에 대해 적분한 값을 $J_n$이라고 하면, 단위는 에너지입니다. 여기에 $g_se/h$를 곱하면 mode 하나의 전류가 됩니다. 이를 모두 더하면

$$
\begin{aligned}
I_e&=\frac{g_se}{h}\sum_n J_n,\\
J_n&=\int_{\epsilon_n}^{\infty}[f_L(E)-f_R(E)]\,dE.
\end{aligned}
\tag{40}
$$

입니다. 같은 ideal channel과 reservoir를 사용하는 **Landauer expression**에서 transmission을 1로 둔 결과와 같습니다. 두 결과를 비교하면 state counting, spin factor, 단위, boundary condition을 올바르게 적용했는지 확인할 수 있습니다. 다만 이 일치만으로 population BTE가 임의의 barrier를 통과하는 coherent transmission까지 계산할 수 있는 것은 아닙니다.

양쪽 온도가 같고 $T>0$이면 적분을 해석적으로 계산할 수 있습니다.

$$
\begin{aligned}
z_{j,n}&=\frac{\mu_j-\epsilon_n}{k_BT},\quad j=L,R,\\
\ell(z)&=\ln(1+e^z),\\
J_n&=k_BT\big[\ell(z_{L,n})-\ell(z_{R,n})\big].
\end{aligned}
\tag{41}
$$

적분을 확인하려면 $A_\mu(a)=\int_a^\infty f_{\rm FD}(E;\mu,T)\,dE$로 둡니다. $u=(E-\mu)/(k_BT)$로 치환하면 $A_\mu(a)=k_BT\ln[1+\exp((\mu-a)/(k_BT))]$를 얻습니다. 이를 $a$로 미분하면 $-f_{\rm FD}(a)$이고, $a\to\infty$에서 0으로 갑니다. $A_{\mu_L}(\epsilon_n)$에서 $A_{\mu_R}(\epsilon_n)$를 빼면 식 (41)입니다.

식 (41)의 에너지는 모두 같은 단위로 맞춰야 합니다. 아래 코드는 logarithm 안에서는 eV를 쓰고, 앞에 곱하는 에너지는 joule로 바꿉니다.

```python
def ballistic_current_A(edge_values_eV, mu_left_eV, mu_right_eV, T=300.0):
    thermal_eV = KB_EV * T
    a = (np.asarray(edge_values_eV) - mu_left_eV) / thermal_eV
    b = (np.asarray(edge_values_eV) - mu_right_eV) / thermal_eV
    integral_eV = thermal_eV * np.sum(
        np.logaddexp(0.0, -a) - np.logaddexp(0.0, -b)
    )
    return 2 * E_CHARGE / HPLANCK * (E_CHARGE * integral_eV)

print("three-mode I_e:", 1e6 * ballistic_current_A(edges, .150, .100), "uA")
assert ballistic_current_A(edges, .150, .150) == 0
assert np.isclose(ballistic_current_A(edges, .150, .100),
                  -ballistic_current_A(edges, .100, .150), atol=0)
```

두 $e$는 역할이 다릅니다. 하나는 electron flux를 ampere로 바꾸고, 다른 하나는 eV로 계산한 에너지 적분을 joule로 바꿉니다. 어느 하나라도 빠뜨리면 단위 변환이 맞지 않아 전류 값이 크게 달라집니다.

8절의 주입 조건에서 낮은 세 mode가 각각 **3.63910, 2.44465, 1.31498 μA**씩 기여합니다. 반올림하기 전에 더하면 $I_e\simeq7.39872\,\mu\mathrm A$이고, 전하의 부호를 반영한 전류는 $I_{\rm charge}\simeq-7.39872\,\mu\mathrm A$입니다. 130 meV에서는 전류에 전혀 기여하지 않던 세 번째 mode가 어떻게 1 μA 넘게 기여할까요? 이 mode의 edge인 143.5 meV보다 높은 에너지에서도 양쪽 reservoir가 전자를 주입하기 때문입니다.

{% include interactive/article-lab.html id="msbte-injection" %}

**세 mode 예제**를 누르면 위 코드와 같은 주입 조건에 같은 세 mode를 적용합니다. Mode 수에 따른 차이를 더 크게 보려면 **높은 mode까지 채우기**를 누른 뒤 2개, 4개, 8개 순으로 바꿔 보세요. 전류 spectrum에 계단이 하나씩 생기는 곳이 각 subband의 edge입니다. 이 곡선을 부호까지 반영해 적분한 값이 누적 전류입니다. 점선은 같은 주입 조건에서 mode 여덟 개를 모두 포함한 결과입니다. 여덟 개는 비교 기준일 뿐 전류가 수렴하기에 충분하다고 단정할 수는 없습니다. 표시된 전류는 식 (41)을 이용해 그래프 오른쪽 끝을 넘어 무한대까지 적분한 값입니다.

$T\to0$에서 두 chemical potential이 모두 edge보다 높으면, 이 ballistic model에서 spin degeneracy가 있는 channel 하나의 전류는 $I_e=(2e/h)(\mu_L-\mu_R)$입니다. $\mu_L-\mu_R=eV$로 energy-equivalent bias를 정의하면 small-signal conductance는 $2e^2/h\simeq77.48\,\mu\mathrm S$입니다. [NIST conductance quantum][nist]

총에너지가 같은 branch를 모두 묶어 **energy shell**이라고 합니다. Elastic scattering에서는 전자의 총에너지가 바뀌지 않으므로 각 shell에서 transport equation을 따로 풀 수 있습니다. 위치에 따라 일정한 $q(E)$를 이렇게 에너지마다 구한 뒤 적분합니다. Phonon을 흡수하거나 방출하면 서로 다른 에너지의 occupation이 연결되므로, 이때는 각 shell을 따로 계산할 수 없습니다.

폭이 $\Delta E$인 좁은 energy bin의 전류 기여는 약 $\Delta I_e=(g_se/h)q(E)\Delta E$입니다. Spin factor가 2일 때 $1\,\mathrm{meV}$ 폭의 bin에서 $q=0.2$라면 약 $15.50\,\mathrm{nA}$가 됩니다. 이 변환을 적용하면 solver가 반환하는 dimensionless face flux에서 ampere 단위의 전류를 얻습니다.

<details markdown="1">
<summary>실행 예제: scattering이 있는 경우의 전류 적분</summary>

이 예제의 계수는 에너지에 의존하지 않습니다. 따라서 인접한 subband edge 사이에서는 electron이 진행할 수 있는 mode의 집합과 collision matrix가 바뀌지 않습니다. 방정식도 incoming occupation에 대해 선형입니다. 왼쪽 inflow가 1이고 오른쪽 inflow가 0인 해를 $u$로 씁니다. 그러면 $f_R\mathbf1+(f_L-f_R)u$가 원하는 reservoir 값을 만족합니다. $\mathbf1$은 모든 branch와 cell의 occupation이 1인 상수 vector입니다. 양방향에 똑같이 더한 상수는 net current를 만들지 않으므로 $q(E)=(f_L(E)-f_R(E))q_{\rm unit}$입니다.

이 linearity는 small-voltage approximation에서 나온 것이 아닙니다. $\mu_L-\mu_R$가 작다고 가정하지 않았기 때문입니다. 아래 코드는 electron이 진행할 수 있는 mode의 집합이 같은 에너지 구간마다 solver를 한 번 실행합니다. 그다음 각 bin의 midpoint에서 Fermi occupation을 계산해 적분합니다. 앞의 `edges`에 지정한 transverse mode 세 개를 사용합니다.

```python
def current_from_shells_A(edge_values_eV, mu_left_eV, mu_right_eV,
                          T=300.0, beta=.02, gamma=.01,
                          length_nm=100.0, cells=24, bins=128):
    thermal_eV = KB_EV * T
    upper = max(max(edge_values_eV), mu_left_eV, mu_right_eV) + 24 * thermal_eV
    boundaries = np.unique(np.r_[edge_values_eV, upper])
    integral_eV = 0.0
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        n_open = np.count_nonzero(np.asarray(edge_values_eV) < (lo + hi) / 2)
        K = coupling_matrix(n_open, beta, gamma)
        _, _, unit_flux = solve_shell_demo(length_nm, K, 1.0, 0.0, cells)
        dE = (hi - lo) / bins
        energy = lo + (np.arange(bins) + .5) * dE
        injection = (fermi(energy, mu_left_eV, T)
                     - fermi(energy, mu_right_eV, T))
        integral_eV += unit_flux[0] * np.sum(injection) * dE
    return 2 * E_CHARGE**2 / HPLANCK * integral_eV

ballistic_exact = ballistic_current_A(edges, .150, .100)
ballistic_grid = current_from_shells_A(edges, .150, .100, beta=0, gamma=0)
scattered_grid = current_from_shells_A(edges, .150, .100)
print("I_e, ballistic / elastic model (uA):",
      1e6 * ballistic_grid, 1e6 * scattered_grid)
# At microampere scale the default atol=1e-8 A would dominate the relative tolerance.
assert np.isclose(ballistic_grid, ballistic_exact, rtol=3e-4, atol=0)
assert 0 < scattered_grid < ballistic_grid
```

`bins`를 늘려 전류 값이 어떻게 달라지는지 보면 energy bin 폭에 따른 오차를 확인할 수 있습니다. 공간 방향의 오차는 `cells`를 늘려 따로 확인합니다. 낮은 온도에서는 Fermi step이 $k_BT$ 정도의 좁은 에너지 범위에서 변하므로, subband threshold뿐 아니라 이 범위도 충분히 촘촘한 energy grid로 계산해야 합니다. 실온에서 충분했던 coarse grid가 1 K에서도 충분한 것은 아닙니다.

위의 three-mode elastic 예제를 기본 설정으로 계산하면 midpoint integral에서 $I_e\approx2.18745\,\mu\mathrm A$를 얻습니다. *같은 24-cell 해*의 에너지 적분을 해석적으로 계산하면 $2.18773\,\mu\mathrm A$이므로, midpoint 적분 오차는 약 $-0.013\%$입니다. 하지만 이 대칭적인 모델의 spatial continuum 해는 $2.02991\,\mu\mathrm A$입니다. 공간을 24개 cell로 나누어 근사한 오차 때문에 전류가 약 7.8% 크게 나옵니다. Flux 보존 오차나 energy 적분 오차가 작아도 spatial convergence는 따로 확인해야 합니다.

다운로드한 Python 파일을 그대로 실행하면 같은 조건에서 계산한 전류를 두 가지 부호 기준으로 모두 표시합니다. Notebook의 midpoint 적분값과 비교할 때는 **cell 24개**로 계산한 뒤 에너지에 대해 해석적으로 적분한 값을 사용하세요. Cell 수를 무한대로 늘렸을 때의 값과는 다릅니다.

Reference module은 계수가 일정하다는 점을 이용해 기본 설정에서 각 구간을 수치 적분 없이 계산합니다. 즉, $\int_a^b(f_L-f_R)\,dE=A_{\mu_L}(a)-A_{\mu_L}(b)-A_{\mu_R}(a)+A_{\mu_R}(b)$라는 analytic integral을 사용합니다. `integration="gauss"`를 선택하면 각 chemical potential 주변의 구간을 thermal energy에 맞춰 더 잘게 나누고 수치 적분합니다. Scattering 계수가 에너지에 따라 달라지는 물리 모델이라면 $q_{\rm unit}$도 에너지마다 다시 구해야 합니다. 그때는 한 구간에서 solver를 한 번만 실행하는 방법을 사용할 수 없습니다. Reference의 `current_a`는 부호를 포함한 conventional charge current이므로, electron-flow current는 `-result["current_a"]`입니다.

</details>

<details markdown="1">
<summary>Energy grid, threshold weight, mode truncation 확인하기</summary>

전류를 적분할 때는 모든 subband edge를 경계로 에너지 구간을 나눕니다. Quadrature node는 각 구간 안쪽에 두고 threshold 자체에는 두지 않습니다. 수치 적분을 할 때는 $\mu_L,\mu_R$ 부근도 구간을 잘게 나누어, contact occupation이 $k_BT$ 정도의 에너지 범위에서 변하는 모습을 구분할 수 있어야 합니다. Reference의 Gauss-Legendre 옵션은 구간을 먼저 나눈 뒤 quadrature node를 배치합니다. Node 수를 늘리면서 적분값이 수렴하는지 확인합니다. 기본 설정인 analytic integral에는 quadrature error가 없지만, 유한한 upper cutoff와 spatial grid, 계산에 포함한 mode 수에 따른 오차는 여전히 남습니다.

Density를 구할 때는 $1/v$ weight도 처리해야 합니다. Edge $\epsilon_n$ 근처에서 $E=\epsilon_n+u^2$로 치환하면 $dE=2u\,du$가 $1/u$ singularity를 상쇄합니다. State-counting weight가 발산하지 않도록 $k$를 변수로 적분하는 방법도 있습니다.

유한한 upper cutoff 때문에 빠지는 기여도 확인해야 합니다. 양의 온도에서 reservoir의 high-energy occupation은 지수적으로 감소합니다. Cutoff를 높여 결과가 얼마나 달라지는지 확인합니다. 가장 큰 chemical potential보다 thermal energy의 20배만큼 높은 값을 시작점으로 삼아 볼 수는 있습니다. 다만 inelastic scattering이 있는 임의의 nonequilibrium distribution에서도 이 기준으로 오차가 작다고 보장할 수는 없습니다.

마지막으로 edge가 $\mu$보다 높다는 이유만으로 그 mode를 무시할 수는 없습니다. 유한한 온도에서는 그 위에도 occupation의 tail이 남습니다. 계산에 포함하는 transverse mode를 늘리면서 density와 전류가 모두 수렴하는지 확인해야 합니다. 위의 three-mode 코드는 지정한 mode 세 개만 계산합니다. 전체 wire의 전류를 구하기에 mode 수가 충분한지까지 자동으로 확인하는 코드는 아닙니다.

</details>

## 16. 계산 결과를 믿기 전에 확인할 항목
{: id="13-계산-결과를-믿기-전에-확인할-항목" }

물리 모델이 맞는지와 수치 계산이 정확한지는 따로 확인해야 합니다. 각 검증에서 확인할 항목은 다음과 같습니다.

| 검증 항목 | 만족해야 할 결과 | 확인할 수 있는 오류 |
| :--- | :--- | :--- |
| Confinement scaling | 단면의 두 길이를 모두 2배로 늘리면 confinement energy는 1/4 | Geometry, 단위 오류 |
| 같은 contact 조건 | 같은 총에너지에서 공통 Fermi occupation, net current 0 | 잘못된 inflow나 collision balance |
| Elastic exchange | DOS weight를 곱한 collision 변화의 합이 0 | Occupation과 particle count의 혼동 |
| Subband 하나 | Grid를 세분화하면 식 (36), (37)로 수렴 | Conservation은 만족하지만 값은 부정확한 경우 |
| 모든 cell face | Stationary state에서 전체 electron flux가 일정 | 인위적인 particle source와 sink |
| Occupation 범위 | 이 elastic 모델에서는 같은 총에너지의 inflow occupation 중 최솟값과 최댓값 사이에 있어야 합니다. Inelastic scattering이 있으면 일반적으로 $0\le f\le 1$인지 확인합니다. | 부호, matrix 구성 오류 |
| Ballistic energy integral | 식 (41)과 일치 | Spin, eV/J 변환, energy quadrature 오류 |
| Cell 수, energy grid, mode 수 | 더 세밀하게 계산해도 observable의 차이가 허용오차 이내 | 공간, 에너지, mode 중 하나만 수렴을 확인한 경우 |
{: .msbte-table }

[Reference Python file]({{ site.baseurl }}/assets/code/multi-subband-bte.py)의 `solve_shell`은 cell별 occupation, mode별 face flux와 최대 절대 residual을 반환합니다. 한 subband에서 두 inflow가 다를 때는 face flux를 $f_L-f_R$로 나눈 transmission을 식 (39)와 비교합니다. Grid를 세분화하면 face flux는 `single_mode_exact`가 계산한 continuum 값에 가까워집니다. **Residual**은 계산한 값을 discretized equation에 대입했을 때 좌변과 우변 사이에 남는 차이입니다. Residual, flux continuity, analytic solution과의 비교는 각각 확인하는 대상이 다릅니다. Linear-system residual이 작다고 물리 모델까지 맞는 것은 아닙니다.

Notebook에서는 본문의 코드를 Python 3.9+와 NumPy로 순서대로 실행합니다. Browser 실습은 입력 범위가 정해진 작은 모델을 실행합니다. 코드를 직접 수정하려면 notebook이나 다운로드한 module을 사용하면 됩니다.

## 17. Electron 분포와 electrostatic potential의 self-consistent 계산
{: id="14-전자의-분포와-electrostatic-potential을-함께-구하려면" }

지금까지는 wire의 geometry와 subband edge를 미리 지정했습니다. Transistor에서는 electron의 charge가 electrostatic potential을 바꾸고, 바뀐 potential이 다시 subband와 occupation에 영향을 줍니다. Electron 분포로부터 potential을 구한 뒤, 그 potential로 다시 계산한 electron 분포가 처음 분포와 일치해야 합니다. 이것이 **self-consistency**입니다.

Lattice에 고정된 양전하를 생각해 보겠습니다. Electron을 하나 내놓고 양전하로 남은 ionized donor가 한 예입니다. Ionized donor의 number density를 $N_D^+$로 쓰고, donor 하나의 전하를 $+e$로 둡니다. 이동하는 전하는 electron뿐이라고 가정하면 Poisson equation은

$$
\begin{aligned}
\nabla\cdot(\varepsilon\nabla\varphi)&=-\rho\\
&=e(n_{3D}-N_D^+).
\end{aligned}
\tag{42}
$$

$\varepsilon$은 이동하는 electron을 제외한 배경 물질의 polarization을 나타내는 permittivity입니다. $\rho=e(N_D^+-n_{3D})$는 charge density, $\varphi$는 electric potential입니다. 이동하는 electron의 전하는 이미 density 항에 직접 넣었으므로, 그 응답을 배경 permittivity에 또 포함하지 않습니다. Poisson equation은 전하 분포와 potential의 공간 변화를 연결합니다. 오른쪽의 electron 항이 양수인 것은 식에 $-\rho$가 들어가기 때문이지, electron의 전하가 양수여서가 아닙니다.

Potential $\varphi$를 임시로 정하면 transverse Hamiltonian에 conduction-band confinement profile과 $-e\varphi$가 들어갑니다. 이 Hamiltonian을 길이 방향의 각 단면에서 풀어 $\epsilon_n(x)$와 $\phi_n(x;y,z)$를 얻습니다. 이어서 MS-BTE로 $N_n(x)$를 계산하고, 식 (19)로 단위 부피당 전자 수 $n_{3D}$를 구합니다. 여기에 전자 한 개의 전하 $-e$를 곱하고 donor의 charge density를 더한 값이 Poisson equation에 넣을 전체 charge density입니다. 이 값으로 potential을 다시 구합니다. Potential, density, terminal current가 각각 허용오차 안으로 수렴할 때까지 반복합니다. 이때 새 potential과 이전 potential을 섞는 mixing으로 반복 계산을 안정시킬 수 있습니다.

간단한 mixing에서는 이전 potential과 방금 구한 potential을 weighted average로 섞어 다음 계산에 사용합니다. Gate와 contact의 electrostatic boundary condition도 지정해야 합니다. Poisson equation만 있고 boundary condition이 없으면 소자의 potential을 하나로 정할 수 없습니다. 또 line density를 volume charge로 바꾸려면 각 단면의 transverse wavefunction을 정규화해야 합니다.

Schrödinger equation, Poisson equation, subband transport equation을 이렇게 결합한 소자 모델은 [Ben Abdallah et al.][abdallah]에서 다룹니다. 실제 material을 다루는 multi-valley 구현에서는 material model과 transverse state를 바탕으로 scattering도 계산합니다. [Caruso et al.][caruso]

위의 solver는 subband edge를 고정합니다. 따라서 gate에 따른 channel charge의 변화, source/drain depletion, self-consistent transistor $I$-$V$ curve는 계산하지 않습니다. 이런 결과를 구하려면 Poisson equation뿐 아니라 서로 맞는 geometry, contact condition, material parameter도 갖춰야 합니다.

<details markdown="1">
<summary>Scalar effective mass에서 valley와 nonparabolic band로 확장하기</summary>

**Valley**는 crystal의 conduction-band dispersion에서 서로 떨어져 있는 최저점을 말합니다. Valley마다 방향별 effective mass와 confinement energy가 다를 수 있습니다. Multi-valley model에서는 subband index에 valley 번호를 추가하고, 허용되는 inter-valley transition도 포함합니다.

**Nonparabolicity**는 dispersion이 더 이상 $k$에 대한 정확한 이차함수가 아니라는 뜻입니다. 이때도 group velocity는 $v=\partial_kE/\hbar$에서 구해야 합니다. 습관적으로 $\hbar k/m^*$를 그대로 쓰면 안 됩니다. State-counting weight, transition threshold, 에너지와 momentum의 변환도 함께 바뀌어야 합니다. 복잡한 band model을 사용하려면 그에 맞는 parameter와 scattering model도 필요합니다.

</details>

## 18. 계산량을 줄이는 조건과 transport model의 선택
{: id="15-ms-bte로-계산할-수-있는-것과-다른-모델이-필요한-것" }

### Mode reduction은 언제 실제로 계산량을 줄일까?

130 meV에서 전자가 진행할 수 있는 mode는 두 개였습니다. 하지만 15절에서 모든 에너지에 대해 이 두 개만 남겼다면 세 번째 mode가 만드는 전류 1.31 μA를 빠뜨렸을 겁니다. 3절에서 예상한 만큼 메모리를 아낄 수 있을지 알아보려면, mode를 하나씩 더 포함하면서 계산 결과가 얼마나 달라지는지 확인해야 합니다.

Occupation을 $N_xN_kN_s$개 저장하는 방식이 유리하려면, 작은 $N_s$로도 관심 있는 observable을 충분히 정확하게 구할 수 있어야 합니다. 온도, injection energy, bias가 높아져 필요한 mode 수가 늘면 이점이 줄어듭니다. 급격한 geometry 변화나 occupation이 작은 mode를 거치는 coupling을 표현하기 위해서도 mode를 더 남겨야 할 수 있습니다. Edge가 높다는 이유 하나만으로 mode를 제외해서는 안 됩니다.

Occupation array의 크기만으로 전체 계산량을 알 수는 없습니다. 길이 방향의 각 단면에서 transverse eigenproblem을 풀고, scattering overlap과 electrostatics를 계산하고, transport equation도 풀어야 합니다. 출발 mode와 도착 mode를 구분해서 세면 가능한 조합은 최대 $N_s^2$개입니다. 하지만 이는 **pair의 개수**일 뿐, 일반적인 time complexity를 뜻하지는 않습니다. 실제 collision 계산량은 elasticity, 허용되는 momentum transfer, material의 selection rule, sparsity, quadrature, numerical algorithm에 따라 달라집니다. Scalar population은 mode index 하나로 나타내지만, full mode-coherence matrix를 유지하려면 두 mode index가 필요합니다.

Mode 수를 늘릴 때는 마지막으로 포함한 mode의 occupation만 보지 말고 density, 전류, transition 경로를 확인해야 합니다. Quantum 계산에서는 occupation이 작은 mode뿐 아니라 주어진 에너지에서 진행할 state가 없는 mode도 virtual coupling을 통해 propagation에 영향을 줄 수 있습니다. Kinetic model에서는 mode를 추가하면서 가능한 scattering 경로가 늘어날 수 있습니다. Mode 수를 늘리거나 grid를 촘촘하게 해서 결과가 수렴하더라도, coherence를 무시할 수 있는지는 따로 판단해야 합니다. Real-space NEGF와 유한한 mode를 사용하는 NEGF를 비교할 때도 전류의 수렴으로 mode truncation을 평가합니다. [Martinez et al.][modespace]

### 다른 표현 방식과 계산 방법

**Physical model**, **state representation**, **numerical solver**는 서로 다른 선택입니다.

| 선택 | 달라지는 부분 | 별도로 확인해야 하는 부분 |
| :--- | :--- | :--- |
| Grid / basis BTE | Distribution을 이산화하거나 basis function으로 전개 | State와 에너지에 quantum confinement가 반영되어야 함 |
| Monte Carlo BTE 또는 MS-BTE | 모든 distribution 값을 저장하는 대신 trajectory와 collision event를 sampling | 모델에서 생략한 coherence는 sampling을 늘려도 복원되지 않음. 통계 오차는 별도로 확인 |
| Moment 또는 drift-diffusion model | Closure assumption을 적용해 density, mean energy 같은 양만 유지 | 강한 nonthermal distribution을 몇 개의 moment만으로 구분하지 못할 수 있음 |
| Real-space quantum transport | NEGF 등으로 공간상의 quantum amplitude와 correlation을 유지 | 더 자세한 계산에서도 적절한 Hamiltonian과 scattering model이 필요함 |
| Coupled mode-space quantum transport | Quantum equation을 transverse mode로 전개하고 coherent coupling을 유지 | Mode를 사용한다고 Boltzmann이나 diagonal-population approximation이 필요한 것은 아님 |
{: .msbte-table }

Bulk BTE의 **spherical-harmonics expansion**은 momentum space의 각도 의존성을 알려진 angular function의 전개 계수로 나타냅니다. Expansion order를 높이면서 각도 의존성에 대한 근사가 수렴하는지 확인할 수 있습니다. Monte Carlo, 이러한 함수 전개, adaptive grid를 사용하면 거대한 tensor grid를 직접 구성하지 않아도 됩니다. 이런 방법이 필요하다고 해서 BTE 자체를 풀 수 없다는 뜻은 아닙니다. [Rupp et al.][bulk]

Confinement와 함께 longitudinal interference나 tunneling이 중요하다면 quantum transport가 필요할 수 있습니다. **NEGF**는 open quantum system의 propagation과 occupation을 담은 Green function과 correlation function을 사용합니다. Real space나 coupled mode space로 구현할 수 있고 scattering approximation도 포함할 수 있습니다. Mode-space NEGF는 “subband를 사용하는 것”과 “quantum coherence를 버리는 것”이 서로 다른 선택임을 보여 줍니다. [Martinez et al.][modespace] [NEGF tutorial]({{ site.baseurl }}/posts/From-Closed-to-Open-Quantum-Transport-with-NEGF/)에서는 Hamiltonian과 contact를 기술하는 식을 유도합니다.

**Ballistic** channel에서는 electron이 channel을 통과하는 동안 scattering을 무시할 수 있습니다. Ballistic이라는 말 자체가 coherent나 incoherent를 뜻하지는 않습니다. Collisionless scalar BTE와 coherent ballistic NEGF가 남기는 정보는 서로 다릅니다. 여기서 사용하는 local longitudinal semiclassical model은 일반적인 under-barrier tunneling, interference fringe, mode 사이의 coherent conversion을 계산하지 않습니다. 그렇다고 어떤 basis를 쓰든 population equation에서는 tunneling 효과가 전부 사라진다는 뜻은 아닙니다. Quantum eigenstate 자체에 이미 barrier penetration과 spatial hybridization이 들어 있을 수 있기 때문입니다. Population model에서 생략하는 것은 선택한 state들 사이의 coherence입니다. [Milovanović, Sec. 4.2][kinetics]

**Elastic**은 electron의 총에너지가 보존된다는 뜻이지 phase가 사라진다는 뜻이 아닙니다. Static disorder에서도 coherent scattering이 일어날 수 있습니다. Amplitude 대신 transition rate를 사용하면서 interference를 생략한 것은 모델의 근사입니다. $\beta$를 크게 한다는 이유만으로 이 근사가 정당해지지는 않습니다. Phase coherence가 유지되는 긴 disordered wire에서는 interference에 의한 **localization**으로 transport가 크게 억제될 수 있습니다. 이 rate model에는 그 효과가 없습니다. [Beenakker][localization]

Confinement를 quantum state에 반영하면서 여러 collision의 효과를 rate로 계산할 때 MS-BTE가 유용합니다. 관건은 구하려는 observable이 longitudinal phase coherence에 얼마나 민감한가입니다. MS-BTE에서는 full quantum transport의 정보가 일부 사라지고, confinement가 있는 계를 다루는 다른 방법도 있습니다. 근사가 유효하고 mode와 grid를 늘려 결과가 수렴하는지 확인한 범위에서 계산량을 줄일 수 있습니다.

## 19. 연습문제: 근사와 전류, collision 계산 확인하기
{: id="16-연습문제-state-conservation-간단한-coding-test" }

{% include interactive/article-lab.html id="msbte-quiz" %}

<details markdown="1">
<summary>준비 문제: 이동, 근사, truncation 구분하기</summary>

1. Free-flight 예제에서는 고정된 $x$의 occupation이 바뀝니다. 이것만으로 collision이 일어났다고 할 수 있을까요? 이동하는 peak를 따라가면 어떤 양이 변하지 않을까요?
2. 그림 3의 $\rho\to U^\dagger\rho U$, $M\to D$, $D\to PDP$를 비교해 보세요. 표현만 바꾸는 연산, coherence를 버리는 연산, state를 제외하는 연산은 각각 무엇일까요? $PDP$를 다시 정규화하면 왜 제외한 state의 weight를 알기 어려워질까요?
3. 모든 transverse mode를 남기되 scalar population만 계산하는 프로그램은 full quantum transport를 복원한 것일까요? 반대로 mode basis를 사용하면 NEGF 대신 반드시 BTE를 풀어야 할까요?

**정답.** **1.** 아닙니다. Streaming만으로도 profile이 이동합니다. Peak의 occupation은 0.9로 유지됩니다. **2.** 완전한 unitary rotation은 state를 보존합니다. Diagonal만 남기면 해당 basis의 coherence를 버리고, projection은 state 하나를 제외합니다. Trace가 0.9라는 데서 버린 확률을 알 수 있습니다. **3.** 둘 다 아닙니다. Mode를 늘려도 버린 coherence가 되살아나지는 않으며, mode-space quantum equation에서는 coherent coupling을 유지할 수 있습니다.

</details>

### 1. Phonon 흡수와 다른 subband로의 이동
{: id="1-phonon을-흡수하면-다른-subband로-갈-수-있을까" }

그림 5의 wire에서 subband 1에 있는 electron의 총에너지가 $100\,\mathrm{meV}$라고 가정합니다. 시간에 따라 변하지 않는 elastic perturbation만으로 edge가 약 $110\,\mathrm{meV}$인 subband 2로 옮겨갈 수 있을까요? 그렇다면 $20\,\mathrm{meV}$ phonon을 흡수하면서 곧바로 subband 2로 옮겨갈 수 있을까요?

<details markdown="1">
<summary>정답</summary>

$100\,\mathrm{meV}$에서는 subband 2의 longitudinal kinetic energy가 음수가 되어야 하므로 진행할 수 있는 final state가 없습니다. $20\,\mathrm{meV}$ phonon을 흡수하면 총에너지가 $120\,\mathrm{meV}$가 됩니다. 그러면 longitudinal kinetic energy가 약 $10\,\mathrm{meV}$인 subband 2의 final state로 옮겨갈 에너지 조건은 충족합니다. 다만 에너지가 맞는다고 transition이 반드시 일어나는 것은 아닙니다. Rate는 transition matrix element와 phonon population에 따라 달라지고, 실제로 옮겨 가려면 도착할 state도 비어 있어야 합니다.

</details>

### 2. Speed가 다를 때 density 비교하기
{: id="2-속력이-다를-때-density-비교하기" }

같은 총에너지에서 $v_1=2v_2$이고 네 branch의 occupation이 모두 0.4라고 가정합니다. 폭이 같은 작은 에너지 구간을 잡고, 각 subband에 있는 단위 길이당 평균 electron 수를 비교해 보세요. Net current는 얼마일까요?

<details markdown="1">
<summary>정답</summary>

각 subband의 단위 길이당 평균 electron 수는 $(f_++f_-)/v_n$에 비례하므로, 이 구간에서 subband 2의 electron 수가 subband 1의 두 배입니다. 각 mode에서 두 진행 방향의 occupation이 같으므로 전류는 0입니다. Occupation이 같다고 density도 같은 것은 아니고, electron이 많다고 전류가 큰 것도 아닙니다.

</details>

### 3. Coarse grid에서의 전류 보존과 해의 정확도
{: id="3-coarse-grid에서도-전류가-일정하면-정확한-해일까" }

$\beta L=2$, $N_x=10$일 때 식 (39)를 계산하고 식 (37)과 비교해 보세요. Face flux가 정확히 보존되는데도 왜 두 값에 차이가 날까요?

<details markdown="1">
<summary>정답</summary>

$\beta\Delta x=0.2$이므로 $\mathcal T_{10}=1.2/3.2=0.375$입니다. Continuum 값은 $1/3\simeq0.3333$입니다. 전류가 정확히 보존되는데도 finite grid의 transmission은 continuum 값보다 12.5% 큽니다. 이 오차를 줄이려면 spatial grid를 세분화해야 합니다. Linear system을 더 작은 허용오차로 푸는 것만으로는 해결되지 않습니다.

</details>

### 4. Coding test: particle-conserving collision update 구현하기
{: id="4-coding-test-particle-conserving-collision-update-구현하기" }

**입력.** 1차원 NumPy array `f`에는 occupation이, array `v`에는 양의 speed가 들어 있습니다. Matrix `K`는 대칭이며, 모든 원소가 음이 아니고 diagonal 원소는 0입니다. 각 state는 같은 에너지의 branch를 나타냅니다. `K`의 단위는 inverse length이며, `v`는 이에 맞는 길이/시간 단위를 사용합니다.

**출력.** 식 (32)에 따라 occupation의 시간 변화율을 계산한 array `C`를 반환합니다. `f`의 합이 1이 되도록 정규화하면 안 됩니다. `K`의 각 행도 정규화하지 않습니다. 그런 연산은 주어진 물리 모델을 바꿔 버립니다.

`f=[0.8,0.2]`, `v=[2,2]`, `K=[[0,0.1],[0.1,0]]`이면 정답은 `[-0.12,0.12]`입니다. Speed가 다를 때 0이어야 하는 값은 `sum(C)`가 아니라 **weight를 포함한** `sum(C/v)`입니다.

```python
def elastic_collision(f, v, K):
    # Return a new array. Do not mutate any input.
    raise NotImplementedError("Implement the gain-minus-loss occupation change")

def check_collision(candidate):
    K = coupling_matrix(2, beta=.03, gamma=.02)
    v = np.array([2., 2., 1., 1.])
    for f0 in (np.array([.9, .1, .3, .3]),
               np.array([0., 1., .2, .8]), np.full(4, .37)):
        original_f, original_v, original_K = f0.copy(), v.copy(), K.copy()
        expected = original_v * np.sum(
            original_K * (original_f[None, :] - original_f[:, None]), axis=1)
        C = np.asarray(candidate(f0, v, K))
        assert np.array_equal(f0, original_f), "f was mutated"
        assert np.array_equal(v, original_v), "v was mutated"
        assert np.array_equal(K, original_K), "K was mutated"
        assert not any(np.shares_memory(C, a) for a in (f0, v, K)), "Return a new array"
        assert C.shape == original_f.shape and np.allclose(C, expected)
        assert abs(np.sum(C / original_v)) < 1e-12
        # A sufficiently small explicit step remains an occupation in [0,1].
        rate = np.max(original_v * original_K.sum(axis=1))
        updated = original_f + (0.5 / rate) * C
        assert np.all(updated >= -1e-12) and np.all(updated <= 1 + 1e-12)
    return "3 cases passed"

# After implementing your function, uncomment:
# print(check_collision(elastic_collision))
```

<details markdown="1">
<summary>Reference solution: time step을 작게 잡아야 하는 이유</summary>

```python
def elastic_collision_reference(f, v, K):
    gain = K @ f
    loss = K.sum(axis=1) * f
    return v * (gain - loss)

print(check_collision(elastic_collision_reference))
```

Continuous collision equation에서는 $0\le f\le1$이 유지됩니다. $f_a=0$일 때 미분값은 음수가 아니고, $f_a=1$일 때는 양수가 아니므로 이 범위 밖으로 벗어나지 않습니다. **Explicit Euler update**로 $f^{\rm new}=f+\Delta t\,C[f]$를 계산할 때는 $\Delta t$를 충분히 작게 잡아야 합니다. 모든 branch에서 $\Delta t\,v_a\sum_b\kappa_{ab}\le1$이면 새 occupation은 이전 occupation들의 **convex combination**이 됩니다. 즉, 이전 값에 음이 아닌 계수를 곱해 더하고 그 계수의 합이 1이므로, 새 값은 이전 값들의 범위 안에 있습니다. Collision 식이 맞아도 time step을 너무 크게 잡으면 occupation이 0-1 범위를 벗어날 수 있습니다.

이 test는 collision operator를 검증합니다. 소자 solver 전체를 검증하는 것은 아닙니다. Contact, streaming, energy integration, material 모델의 타당성은 각각 따로 확인해야 합니다.

</details>

처음 예제로 돌아가 봅시다. Wire에서 허용되는 에너지는 그대로 두고도 왼쪽 contact의 주입량을 늘리면 오른쪽으로 움직이는 전자가 더 많아져 전류가 흐릅니다. 이때 빠른 mode가 전류에 더 많이 기여하리라는 보장은 없습니다. 같은 에너지 구간에 느린 mode의 state가 더 많아서 속력 차이가 상쇄될 수 있기 때문입니다. Scattering이 일어나면 각 state의 occupation은 달라져도 steady state에서 전체 flux는 wire 어디에서나 같아야 합니다. 이렇게 구한 전류를 믿으려면 coherence를 무시해도 되는지 먼저 따져 보고, mode 수를 늘리거나 grid를 더 촘촘히 해도 결과가 거의 달라지지 않는지 따로 확인해야 합니다.

## References

- K. Rupp, T. Grasser, and A. Jüngel, [“Deterministic Numerical Solution of the Boltzmann Transport Equation”][bulk]. 6차원 phase space, Monte Carlo와 deterministic angular expansion의 비교, 메모리 사용량 감소. 본문의 저장량은 예시로 계산한 값이며, 이 논문에서 측정한 benchmark가 아닙니다.
- N. Ben Abdallah and F. Méhats, [“Semiclassical analysis of the Schrödinger equation with a partially confining potential”][limit], *Journal de Mathématiques Pures et Appliquées* **84**, 580-614 (2005). DOI: 10.1016/j.matpur.2004.10.004. 구속되지 않은 방향의 partial semiclassical limit. Collisionless transport를 다루며, 모든 소자 scattering model을 유도한 것은 아닙니다.
- G. Milovanović, [*Numerical Modeling of Quantum Cascade Lasers*, Sec. 4.2][kinetics], TU Wien doctoral thesis (2011). Subband kinetics와 Markov, diagonal approximation을 다룹니다. Eigenstate 자체에 포함된 quantum structure와 state 사이의 coherence를 구분합니다.
- M. V. Fischetti, S. E. Laux, and A. Kumar, [“Simulation of Quantum Transport in Small Semiconductor Devices”][closure], *SISPAD 2005*, pp. 19-22, Sec. II. Initial/injected state와 diagonal closure의 관계. Markov와 mean-field assumption은 별도 단계로 다룹니다.
- A. Martinez, A. R. Brown, A. Asenov, and N. Seoane, [“A comparison between a fully-3D real-space versus coupled mode-space NEGF in the study of variability in gate-all-around Si nanowire MOSFET”][modespace], *SISPAD 2009*, pp. 194-197. Mode-space quantum transport, 유한한 mode 수에 따른 정확도, 전류를 기준으로 한 convergence 비교.
- ABINIT documentation, [“fold2bloch”][folding]. Supercell 표현에 따른 Brillouin-zone folding. Hard-wall transverse quantization과는 다른 과정입니다.
- N. Ben Abdallah, M. J. Cáceres, J. A. Carrillo, and F. Vecil, [“A deterministic solver for a hybrid quantum-classical transport model in nanoMOSFETs”][abdallah], *Journal of Computational Physics* **228**, 6553-6571 (2009). DOI: 10.1016/j.jcp.2009.06.001. Transverse Schrödinger-Poisson과 longitudinal subband transport를 결합한 모델 및 deterministic numerical method.
- M. Noei, T. Linn, and C. Jungemann, [“A numerical approach to quasi-ballistic transport and plasma oscillations in junctionless nanowire transistors”][noei], *Journal of Computational Electronics* **19**, 975-986 (2020). DOI: 10.1007/s10825-020-01488-4. Wire MS-BTE, contact treatment, phase-space discretization을 다루는 open-access 논문. 논문에서 선택한 statistics, scattering approximation이 위의 모든 모델과 같지는 않습니다.
- E. Caruso et al., [“Modeling Nanoscale III-V Channel MOSFETs with the Self-Consistent Multi-Valley/Multi-Subband Monte Carlo Approach”][caruso], *Electronics* **10**, 2472 (2021). DOI: 10.3390/electronics10202472. 실제 material 모델로의 확장, material scattering, 별도로 추가하는 longitudinal quantum correction.
- G. Baccarani, E. Gnani, A. Gnudi, and S. Reggiani, [“Quasi-Ballistic Transport in Nanowire Field-Effect Transistors”][elastic], *SISPAD 2008*, pp. 5-8. Elastic 1D BTE의 analytic solution. Electron의 진행 방향이 바뀌는 것과 energy relaxation의 차이.
- MIT, [8.321 Quantum Theory I, Lecture 26][golden] (2017). Time-dependent perturbation theory에서 transition rate를 얻는 과정.
- MIT, [8.333 Statistical Mechanics I, Fermi-Dirac statistics notes][fermi] (2025). Equilibrium occupation과 chemical potential.
- NIST, [CODATA conductance quantum][nist]. $2e^2/h$의 값.
- Purdue University, [NEMO: Realistic Dispersion Relationships][dispersion]. Parabolic effective-mass approximation과 적용 범위.
- D. Xiao, M.-C. Chang, and Q. Niu, [“Berry phase effects on electronic properties”][wavepacket], *Reviews of Modern Physics* **82**, 1959-2007 (2010), Secs. IV-V. Wavepacket의 구성과 semiclassical 근사에 필요한 길이와 시간 척도 조건. 여기서는 scalar parabolic limit만 사용합니다.
- C. W. J. Beenakker, [“Random-matrix theory of quantum transport”][localization], *Reviews of Modern Physics* **69**, 731-808 (1997). Phase-coherent disordered wire, phase breaking, localization.

[abdallah]: https://doi.org/10.1016/j.jcp.2009.06.001
[noei]: https://link.springer.com/article/10.1007/s10825-020-01488-4
[caruso]: https://doi.org/10.3390/electronics10202472
[elastic]: https://in4.iue.tuwien.ac.at/pdfs/sispad2008/pdfs/4648223.pdf
[golden]: https://ocw.mit.edu/courses/8-321-quantum-theory-i-fall-2017/81f6e90a6cdd311ca5f3afb32e9da1f2_MIT8_321F17_lec26.pdf
[fermi]: https://www.mit.edu/~jgt/Content-Web/Teaching/8333/8333%202025%20Lecture%2028.pdf
[nist]: https://physics.nist.gov/cuu/Constants/Table/allascii.txt
[closure]: https://in4.iue.tuwien.ac.at/pdfs/sispad2005/1562014.pdf
[dispersion]: https://engineering.purdue.edu/gekcogrp/software-projects/nemo/dispersion.php
[wavepacket]: https://doi.org/10.1103/RevModPhys.82.1959
[localization]: https://doi.org/10.1103/RevModPhys.69.731
[bulk]: https://www.tuwien.at/index.php?eID=dumpFile&f=188079&t=f&token=6586920cc396bb0eb87fb022535f080d25e57282
[limit]: https://doi.org/10.1016/j.matpur.2004.10.004
[kinetics]: https://www.iue.tuwien.ac.at/phd/milovanovic/diss_htmlse9.html
[modespace]: https://eprints.gla.ac.uk/41426/
[folding]: https://docs.abinit.org/tutorial/fold2bloch/
