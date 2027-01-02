---
title: "Hamiltonian에서 전류까지: NEGF의 원리와 계산"
date: 2026-07-22 09:00:00 +0900
categories: [Physics, Quantum Transport]
tags: [quantum-transport, physics, green-functions, kaggle, landauer, negf, open-quantum-systems, python, resonant-tunneling, self-energy, tight-binding]
math: true
interactive: negf-barrier
interactive_labs: [negf, negfndr]
pin: false
topic: quantum-transport
lang: ko
translation_key: quantum-transport-negf
image:
  path: /assets/img/posts/2026-07-22-negf-from-scratch/cover-exact-lead-elimination.png
  alt: "Semi-infinite lead의 변수를 소거하고 그 영향을 device 경계의 energy-dependent self-energy로 나타내는 과정."
  hide_caption: true
  fit: contain
  width: 1400
  height: 1040
---

- 실행 가능한 notebook: [From Closed to Open: Quantum Transport with NEGF, From Scratch](https://www.kaggle.com/code/pilkwang/from-closed-to-open-quantum-transport-with-negf)
- 소스 notebook: [negf_from_scratch.ipynb](https://github.com/pilkwangkim/Physics/blob/master/negf_from_scratch.ipynb)
- 영문판: [From Closed to Open Quantum Transport with NEGF: A Derivation from Scratch]({{ site.baseurl }}/posts/From-Closed-to-Open-Quantum-Transport-with-NEGF/)

양 끝이 막힌 짧은 wire에서는 standing wave가 생깁니다. 이번에는 양 끝에 **lead**라고 부르는 긴 도선을 연결합니다. 왼쪽에서 들어온 electron은 도중에 barrier를 만나면 반사될 수도 있고, barrier를 통과해 오른쪽으로 빠져나갈 수도 있습니다. 왼쪽에서 들어온 electron 중 몇 퍼센트가 오른쪽까지 도달할까요? 오른쪽에서도 electron이 들어온다면 양쪽의 기여를 모두 합쳤을 때 전류는 얼마나 흐를까요?

첫 번째 질문에 답하려면 입사한 wave 중 얼마나 반사되고 얼마나 barrier를 통과하는지 계산해야 합니다. 두 번째 질문에는 양쪽에서 어떤 에너지의 electron이 얼마나 들어오는지도 알아야 합니다. 이 분포를 정하는 곳이 양 끝에 연결된 reservoir입니다. 고립된 wire의 Hamiltonian을 대각화하는 것만으로는 두 질문에 답할 수 없습니다.

먼저 lead를 충분히 길게 잡고 끝을 막아 계산해 봅시다. Device에서 빠져나간 wave packet이 막힌 끝에서 반사돼 돌아오기까지는 시간이 걸립니다. 짧은 시간 동안의 변화만 궁금하다면 그 전에 계산을 끝내면 됩니다. 하지만 steady state에서는 관측 시간을 이렇게 제한할 수 없습니다. 아무리 멀리 있어도 끝에 벽이 있으면 반사된 wave까지 계산에 들어갑니다.

> 끝없이 이어지는 lead를 따라 wave가 그대로 빠져나가게 하려면 유한한 행렬에 어떤 조건을 넣어야 할까요?

**Nonequilibrium Green’s function (NEGF)**에서는 먼저 device 안에 놓인 source에 대한 응답을 구합니다. 이때 lead의 amplitude를 device의 amplitude로 나타낸 뒤 device 쪽 방정식에 대입합니다. 그러면 lead가 device에 미치는 영향이 경계에 한 항으로 남습니다. 이 항을 lead self-energy라고 합니다. 주어진 single-particle Hamiltonian에서 이 과정에는 근사가 들어가지 않습니다. 양쪽에서 들어오는 state의 occupation은 각 reservoir가 정합니다.

계산에는 다음 조건을 사용합니다.

- Effective mass가 일정한 electron을 균일한 grid에서 다루는 1차원 model
- nearest-neighbor hopping과 spin degeneracy 2
- coherent, elastic single-particle transport
- 균일한 semi-infinite lead
- Poisson equation을 self-consistent하게 푼 결과 대신 외부에서 정한 bias profile

**Single-particle**은 주어진 potential 안에서 각 electron의 운동을 독립적으로 계산한다는 뜻입니다. Device 안에 electron이 하나만 있어야 하는 것은 아닙니다. **Elastic**은 시간에 따라 변하지 않는 device에서 electron이 통과하거나 반사될 때 에너지가 보존된다는 뜻입니다. **Coherent**는 여러 wave 성분 사이의 phase 관계가 유지된다는 뜻입니다. 그래서 여러 번 반사된 wave 사이에도 interference가 생길 수 있지요. 두 spin state에는 같은 방정식을 적용하므로 electron 수나 전류를 합산할 때 2를 곱합니다.

여기서는 potential을 미리 정해 둡니다. Self-consistent 계산에서는 electron density를 구하고 Poisson equation을 풀어 electrostatic potential을 얻은 뒤 Hamiltonian을 갱신합니다. 해가 수렴할 때까지 이 과정을 반복합니다. Lead를 소거하는 방법 자체는 voltage drop의 모양을 제한하지 않습니다.

---

## 0. 전체 계산 순서

<div class="negf-workflow-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-00-negf-workflow.svg" alt="NEGF 계산 흐름도. Device Hamiltonian과 lead self-energy로 retarded Green's function과 spectral function 및 transmission을 구하고, 별도로 주어진 reservoir의 Fermi function을 결합해 occupation, density, bond current와 Landauer current를 계산합니다." width="2280" height="2360">
</div>
<div class="negf-workflow-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-00-negf-workflow-mobile.svg" alt="NEGF 계산 흐름도의 세로 배치. Device와 lead 정보를 결합해 spectrum과 transmission을 계산하고, 각 reservoir의 occupation을 반영해 density와 current를 구합니다." width="1000" height="3856">
</div>

*계산 흐름도.* Device Hamiltonian과 lead self-energy로 spectrum과 transmission을 계산합니다. 각 reservoir의 chemical potential과 온도는 그쪽에서 입사하는 state의 occupation을 정합니다. Contact별 $A_\alpha$에 $f_\alpha$를 곱해 더하면 $G^n$을 얻고, 여기서 density와 bond current를 구합니다. $T(E)$에 $f_L-f_R$를 곱해 적분하면 Landauer current를 얻습니다. $\alpha=L,R$이며 그림의 식들은 coherent contact continuum에서 $\eta\to0^+$ 극한을 취한 관계입니다.

Lead와 reservoir는 역할이 다릅니다.

1. **Lead**는 device 끝에서 한쪽으로 무한히 이어지는 도선입니다. 어떤 wave가 전파될 수 있는지는 lead Hamiltonian에 따라 달라집니다. Device에 source를 두면 그곳에서 멀어지는 방향으로 진행하거나 감쇠하는 해를 선택합니다. 이것이 retarded boundary condition입니다.
2. **Reservoir**는 thermal equilibrium을 유지하는 큰 electron 집단입니다. Chemical potential보다 에너지가 낮은 state는 대체로 차 있고, 높은 state는 대체로 비어 있습니다. 온도가 높아질수록 두 영역 사이에서 occupation이 완만하게 변합니다. Device를 떠난 electron은 충분히 멀리 떨어진 reservoir에서 equilibrium에 도달하고, device로 들어오는 electron의 분포는 일정하게 유지된다고 가정합니다.
3. 실제 **contact**는 두 기능을 함께 맡습니다. NEGF에서는 retarded self-energy로 electron이 lead를 따라 전파하고 device를 빠져나가는 효과를 반영합니다. Reservoir에서 들어오는 state의 occupation은 Fermi function으로 따로 지정합니다.

주어진 에너지에서 **channel**은 특정 방향으로 진행하는 독립적인 lead mode 하나를 뜻합니다. 지금의 single-orbital chain에서는 band 안의 각 에너지에 대해 각 lead에 spin별로 incoming channel이 하나씩 있습니다. **Scattering state**는 한 mode가 입사할 때 생기는 reflected wave와 transmitted wave를 모두 포함한 stationary state입니다. 한곳에 갇힌 bound state와는 다릅니다.

$E+i\eta$의 작은 양수 $\eta$는 retarded response에 필요한 outgoing boundary condition을 선택하기 위해 넣습니다. $\eta$는 에너지 단위의 수치적 broadening입니다. Resonance의 물리적 linewidth나 lifetime을 정하는 값은 아닙니다. Contact로 빠져나가는 효과는 complex self-energy에 반영됩니다.

<div id="01-앞으로-사용할-기호" style="scroll-margin-top: 5rem" aria-hidden="true"></div>

### 0.1 기호와 물리량

- $H_D$: lead를 연결하지 않은 유한 device의 single-particle Hamiltonian
- $g_\alpha^R$: device와 연결하지 않은 **isolated lead** $\alpha$의 Green's function
- $\Sigma_\alpha^R$: lead $\alpha$를 소거한 뒤 device 경계에 남는 energy-dependent self-energy
- $G^R$: lead를 연결한 **open device**의 retarded Green's function
- $\Gamma_\alpha$: contact $\alpha$를 통한 escape coupling의 세기를 나타내는 행렬
- $A_\alpha$: contact $\alpha$에서 들어오는 scattering state가 device 안에 만드는 spectral weight
- $f_\alpha$: reservoir $\alpha$가 incident state를 채우는 비율
- $G^n$: 실제로 채워진 spectral weight를 나타내는 electron correlation function
- $T(E)$: incident flux 가운데 반대편 lead까지 전달되는 비율
- $I$: transmission에 양쪽 reservoir의 occupation 차이를 곱하고 에너지에 대해 적분해 구하는 net current

$\Gamma_\alpha$는 device에 작용하는 행렬이고, $\gamma_\alpha$는 lead와 맞닿은 끝점의 diagonal element입니다. 이 single-channel model에서는 나머지 원소가 모두 0입니다. Lead의 band 밖에서는 $\gamma_\alpha$도 0이 됩니다. $T(E)$는 transmission, $T_\alpha$는 reservoir의 온도, $k_BT_\alpha$는 그 온도에 해당하는 에너지 척도입니다.

---

<div id="1-schrödinger-방정식을-tight-binding-행렬로-옮기기" style="scroll-margin-top: 5rem" aria-hidden="true"></div>

## 1. Schrödinger equation을 tight-binding 행렬로 쓰기

Wire의 짧은 구간에만 barrier를 놓으면 그 구간에서만 potential energy가 바뀝니다. 한 위치에서의 potential energy는 바로 그 위치에서의 wavefunction에 곱해집니다. 따라서 위치마다 행과 열을 하나씩 배정하면 barrier가 있는 위치의 대각 성분만 수정하면 됩니다. 이런 행렬을 만들기 위해 1차원 effective-mass Schrödinger equation부터 써 보겠습니다.

$$
-\frac{\hbar^2}{2m^*}\frac{d^2\psi}{dx^2}+U(x)\psi(x)=E\psi(x).
$$

여기서 $U$는 potential **energy**입니다. Band minimum 부근에서 dispersion을 포물선으로 근사하면 free-electron mass 대신 일정한 effective mass $m^*$를 쓸 수 있습니다. 아래에서 $m_0$는 free-electron mass를 뜻합니다.

$x_j=ja$에 grid point를 놓고 2차 미분을 central finite difference로 바꾸면 다음 식을 얻습니다.

$$
\left.\frac{d^2\psi}{dx^2}\right\rvert_{x_j}
\approx
\frac{\psi(x_{j+1})-2\psi(x_j)+\psi(x_{j-1})}{a^2}.
$$

이웃 site 사이의 coupling 크기를 정하는 에너지 척도는 다음과 같습니다.

$$
t_0\equiv\frac{\hbar^2}{2m^*a^2}
$$

$U_j=U(x_j)$로 쓰고, 각 grid point의 wavefunction에 같은 정규화 상수를 곱한 값을 $\psi_j$로 두면 다음 식을 얻습니다.

$$
\begin{aligned}
&-t_0\psi_{j-1}+(2t_0+U_j)\psi_j\\[2pt]
&\quad -t_0\psi_{j+1}=E\psi_j.
\end{aligned}
\tag{1}
$$

식 (1)은 nearest-neighbor tight-binding model과 같은 형태입니다. 여기서 $t_0$는 경험적으로 정한 hopping parameter가 아닙니다. Continuum의 kinetic energy를 finite difference로 근사하면 이웃 site 사이의 coupling이 자연스럽게 $-t_0$로 정해집니다.

Site basis에서 Hamiltonian의 matrix element는 다음과 같습니다.

$$
\begin{gathered}
H_{jj}=2t_0+U_j,\\[2pt]
H_{j,j+1}=H_{j+1,j}=-t_0
\end{gathered}
$$

Site state가 orthonormal basis를 이룬다고 가정합니다. 즉 $\langle i\vert j\rangle=\delta_{ij}$이며, $\delta_{ij}$는 $i=j$이면 1, 다르면 0입니다. 이 basis에서 $U_j=U(x_j)$이고 $\psi_j=\langle j\vert\psi\rangle$입니다. 공간 적분으로 정규화한 continuum wavefunction과의 관계는 다음과 같습니다.

$$
\begin{gathered}
\psi_j\simeq\sqrt{a}\,\psi(x_j),
\\
\sum_j\lvert\psi_j\rvert^2\simeq\int dx\,\lvert\psi(x)\rvert^2
\end{gathered}
$$

상수 $\sqrt a$는 식 (1)의 양변에서 상쇄됩니다. 하지만 확률을 구하려고 절댓값을 제곱하면 길이 $a$가 곱해집니다. 따라서 site 하나의 occupation은 길이가 $a$인 구간에 들어 있는 평균 electron 수입니다. 단위 길이당 electron 수를 구하려면 이 값을 $a$로 나눕니다.

여기서 $U_j$와 $H_{jj}$를 구분해야 합니다. Potential energy는 $U_j$이고, Hamiltonian의 diagonal element에는 kinetic-energy operator를 이산화하면서 생기는 $2t_0$도 들어갑니다.

Notebook에서 사용한 $m^*=0.067m_0$, $a=1\ \mathrm{nm}$를 대입하면 다음 값을 얻습니다.

$$
t_0=0.5687\ \mathrm{eV},
\qquad
4t_0=2.2746\ \mathrm{eV}
$$

코드에서는 NumPy를 `np`로 import해 사용합니다. 각 site의 방정식에 들어가는 계수들을 Hamiltonian의 해당 행에 넣습니다.

```python
def device_hamiltonian(N, t0, U):
    """N개 격자점으로 이루어진 finite-difference Hamiltonian."""
    H = np.zeros((N, N), dtype=complex)
    for j in range(N):
        H[j, j] = 2.0 * t0 + U[j]
    for j in range(N - 1):
        H[j, j + 1] = -t0
        H[j + 1, j] = -t0
    return H
```

배열의 dtype을 complex로 지정해도 이 closed-system Hamiltonian은 여전히 Hermitian입니다. 나중에 complex self-energy를 더할 때도 같은 dtype을 쓸 수 있습니다.

Grid 간격 $a$를 바꾸면 finite-difference Hamiltonian도 달라집니다. $t_0\propto a^{-2}$이므로 $a$에 따라 lattice bandwidth와 $U/t_0$ 같은 dimensionless ratio가 바뀝니다. 여기서 $a$는 continuum model을 근사하기 위한 grid 간격이며, 실제 material의 lattice constant와는 구분해야 합니다.

Grid convergence를 확인하려면 device의 **실제 길이와 barrier의 실제 폭**을 고정해야 합니다. 더 촘촘한 grid에 맞춰 $U_j$를 다시 만들고, 구하려는 observable이 충분히 수렴하는지 확인합니다. Site 수를 그대로 둔 채 $a$만 절반으로 줄이면 grid 간격과 함께 device의 실제 길이도 절반으로 줄어듭니다.

### 1.1 lattice band와 continuum limit

Potential이 일정한 곳에서 plane wave의 kinetic energy는 wave number의 제곱에 비례합니다. 연속적인 공간을 site로 나눈 뒤에도 이 관계가 잘 맞는지 확인해 보겠습니다. $U_j=0$인 균일한 무한 chain에 Bloch wave

$$
\psi_j=e^{ikja}
$$

를 넣으면 다음 dispersion relation을 얻습니다.

$$
\begin{aligned}
E(k)&=2t_0-t_0e^{ika}-t_0e^{-ika}\\[2pt]
&=2t_0(1-\cos ka).
\end{aligned}
\tag{2}
$$

이 band에서 가능한 에너지는 0부터 $4t_0$까지입니다. $\lvert ka\rvert\ll1$에서는

$$
1-\cos ka\simeq\frac{(ka)^2}{2}
$$

이므로

$$
E(k)\simeq t_0(ka)^2=\frac{\hbar^2k^2}{2m^*}
$$

가 되어 continuum limit의 parabolic dispersion과 일치합니다.

이 dispersion은 $k$가 $2\pi/a$만큼 바뀌면 반복됩니다. 따라서 $-\pi/a\le k<\pi/a$처럼 중복 없이 한 주기를 나타내는 구간을 **Brillouin zone**이라고 합니다. Lattice dispersion이 continuum의 포물선과 일치하는 것은 $\lvert ka\rvert\ll1$일 때입니다. Brillouin zone 끝에서 포물선과 달라지는 것은 실제 물질의 nonparabolicity가 아니라 finite-difference lattice의 dispersion error입니다. 관심 에너지 범위에서 이 오차가 충분히 작아지는지 $a$를 줄여 가며 확인해야 합니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-01-lattice-dispersion.svg" alt="finite-difference lattice의 dispersion relation과 hard-wall 유한 chain의 discrete spectrum" width="2160" height="1320">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-01-lattice-dispersion-mobile.svg" alt="finite-difference lattice의 dispersion relation과 hard-wall 유한 chain의 discrete spectrum" width="1000" height="2280">
</div>

*그림 1.* $k=0$ 부근에서는 lattice dispersion과 continuum의 포물선이 일치합니다. 그러나 lattice band의 폭은 $4t_0$로 유한합니다. 유한한 chain의 양 끝에 hard wall을 두면 boundary condition을 만족하는 discrete wavevector만 허용됩니다.

---

## 2. 닫힌 chain에서 알 수 있는 것과 없는 것

$U_j=0$인 균일 chain의 물리적 grid point에 $j=1,\ldots,N$이라는 번호를 붙입니다. 그 바깥에 ghost site를 하나씩 두고

$$
\psi_0=\psi_{N+1}=0
$$

라는 hard-wall boundary condition을 적용합니다. 왼쪽 벽에서 wavefunction이 0이 되려면 반대 방향으로 진행하는 두 wave가 그 자리에서 서로 상쇄되어야 합니다. 두 wave를 이렇게 겹치면 $\sin(kja)$에 비례하는 standing wave가 생깁니다. 오른쪽 벽에서도 0이 되려면 두 벽 사이의 거리 $(N+1)a$가 반파장의 정수배여야 합니다. 이 조건을 만족하는 mode를 정규화하면 다음과 같습니다.

$$
\begin{gathered}
k_na=\frac{n\pi}{N+1},\\[2pt]
\psi_n(j)=\sqrt{\frac{2}{N+1}}
\sin\!\left(\frac{n\pi j}{N+1}\right)
\end{gathered}
$$

$$
E_n=2t_0\left[1-\cos\!\left(\frac{n\pi}{N+1}\right)\right]
$$

여기서 $n=1,\ldots,N$입니다. Notebook에서 Hamiltonian을 직접 대각화한 결과도 analytic solution과 일치합니다. Analytic eigenvalue와 numerical eigenvalue의 최대 차이는 $1.33\times10^{-15}\ \mathrm{eV}$이고, eigenvector residual은 $\lVert H\psi_n-E_n\psi_n\rVert<5.5\times10^{-16}\ \mathrm{eV}$입니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-02-closed-chain-eigenstates.svg" alt="hard-wall 유한 tight-binding chain의 처음 다섯 eigenstate를 각 eigenenergy 주변에 표시한 그림" width="2160" height="1840">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-02-closed-chain-eigenstates-mobile.svg" alt="hard-wall 유한 tight-binding chain의 처음 다섯 eigenstate를 각 eigenenergy 주변에 표시한 그림" width="1000" height="2160">
</div>

*그림 2.* 각 eigenfunction을 해당 eigenenergy 높이로 옮겨 그렸습니다. 곡선이 기준 에너지에서 위아래로 벗어나는 정도는 eigenfunction의 부호와 크기를 보여 줍니다. Energy uncertainty나 probability density를 나타내지는 않습니다. 두 hard-wall boundary 사이의 실제 potential은 $U_j=0$입니다.

Mode 번호를 2로 두고 site 수를 늘려 보세요. 두 벽 사이가 멀어져도 그 사이에 들어가는 반파장의 개수는 같습니다. 그래서 파장은 길어지고 에너지는 낮아집니다. 이번에는 site 수를 9로 고정하고 mode 1과 2를 번갈아 선택해 보세요. 두 번째 energy level은 그래프에 그대로 있지만, 5번 site에서 이 mode의 amplitude는 0입니다. 한가운데서 측정할 때와 한 칸 옆에서 측정할 때 보이는 peak가 다를 수 있다는 뜻입니다.

{% include interactive/article-lab.html id="negf-chain" %}

Standing wave를 이루는 두 traveling wave는 크기가 같은 flux를 서로 반대 방향으로 운반합니다. 그래서 어느 한 곳에 electron이 있을 확률이 아무리 높아도 순전류는 0입니다. 양 끝이 막혀 있으니 어느 쪽으로도 electron이 빠져나갈 수 없습니다.

반면 양 끝에 reservoir를 연결하면 왼쪽에서 들어오는 electron과 오른쪽에서 들어오는 electron의 수가 다를 수 있습니다. 전류를 계산하려면 양 끝에서 electron이 드나들 수 있도록 **boundary condition**을 바꾸고, 각 contact에서 들어온 wave가 device 안의 각 site에서 어떤 amplitude를 갖는지 구해야 합니다.

---

## 3. Green's function은 source에 대한 응답을 나타낸다

양 끝이 막힌 chain에서는 벽의 위치를 정해 놓고 허용되는 에너지를 구했습니다. 이번에는 lead에서 들어오는 wave의 에너지가 먼저 주어집니다. 그 에너지가 닫힌 chain의 두 energy level 사이에 있더라도, 왼쪽에서 들어온 wave가 오른쪽 끝에 얼마나 도달하는지 알고 싶습니다.

이렇게 두 energy level 사이에서 에너지를 하나 골라 닫힌 chain의 eigenvalue equation에 넣으면 모든 site에서 amplitude가 0인 해밖에 나오지 않습니다. 대신 첫 번째 site에 세기가 정해진 source를 놓아 봅시다. 이제 각 site의 amplitude를 미지수로 하는 연립방정식을 풀 수 있습니다. 일반적인 source에 대해 쓰면 다음과 같습니다.

$$
\big[(E+i\eta)I-H\big]\lvert\psi\rangle=\lvert s\rangle,
\qquad \eta>0.
$$

$\lvert s\rangle$는 응답을 정의하기 위해 도입한 수학적 source입니다. Reservoir가 실제로 state를 채우는 과정을 뜻하지는 않습니다. 이 방정식의 해는 retarded Green's function을 사용해

$$
\begin{gathered}
\lvert\psi\rangle=G^R(E)\lvert s\rangle,\\[2pt]
G^R(E)=\big[(E+i\eta)I-H\big]^{-1}
\end{gathered}
\tag{3}
$$

로 쓸 수 있습니다. $G^R_{ab}$는 $b$에 단위 크기의 source를 가했을 때 $a$에서 얻는 amplitude입니다. 역행렬을 취하기 전 operator의 단위가 에너지이므로 $G^R$의 단위는 $\mathrm{eV}^{-1}$입니다.

닫힌계의 Hamiltonian을 eigenstate basis로 나타내면 식 (3)에서 역행렬을 구할 대상은 diagonal matrix가 됩니다. 대각 원소는 $E-E_n+i\eta$입니다. 각 원소의 역수를 취한 뒤 원래 basis로 돌아오면 다음 spectral representation을 얻습니다.

$$
G^R(E)=\sum_n\frac{\lvert n\rangle\langle n\rvert}{E-E_n+i\eta}
\tag{4}
$$

식 (4)에서 $E$가 $E_n$에 가까워지면 분모가 작아집니다. 이때 큰 응답을 얻으려면 source를 둔 곳과 측정하는 곳 모두에서 해당 mode의 amplitude가 충분히 커야 합니다. 앞에서 본 5번 site처럼 amplitude가 0이면 이 mode의 기여도 0입니다.

각 site에서 어떤 energy level이 얼마나 뚜렷이 보이는지 알고 싶다면 source를 둔 바로 그 자리에서 측정하면 됩니다. 그러면 분자는 그 site에서의 확률이 되고, 분모의 역수에서 허수부를 취한 뒤 부호를 바꾸면 양의 peak가 나옵니다. 이를 행렬로 나타내기 위해 **spectral function**을

$$
A(E)=i(G^R-G^A),
\qquad G^A=G^{R\dagger}
$$

으로 정의합니다. 여기서 $G^A$는 advanced Green's function입니다. Spin 하나당 local density of states(LDOS)는

$$
\rho_j(E)=\frac{A_{jj}(E)}{2\pi}
$$

입니다. LDOS는 **site $j$에서 에너지 단위 구간마다 state의 weight가 얼마나 되는지** 나타냅니다. 실제로 electron이 얼마나 들어 있는지를 나타내는 양은 아닙니다. 식 (4)를 대입하면 다음과 같습니다.

$$
\begin{gathered}
A_{jj}(E)=
\sum_n\lvert\psi_n(j)\rvert^2
\frac{2\eta}{(E-E_n)^2+\eta^2},
\\
\psi_n(j)=\langle j\vert n\rangle
\end{gathered}
$$

Lorentzian kernel $2\eta/[(E-E_n)^2+\eta^2]$의 전체 면적은 $2\pi$입니다. 따라서 $\rho_j$의 $n$번째 항을 모든 에너지에 대해 적분하면 eigenstate가 site $j$에 갖는 probability weight $\lvert\psi_n(j)\rvert^2$를 얻습니다. Peak들이 충분히 떨어져 있다면 peak 하나의 면적이 이 weight에 해당합니다. 모든 항을 합해 적분하면 각 site에서 spin별로 state 하나에 해당하는 weight를 얻습니다. $N$개 site의 기여를 더하면 $N$개 state가 됩니다. 그래서 에너지에 대해 적분한 값이 state 수가 되도록 $1/(2\pi)$를 곱합니다. 실제 electron 분포를 구하려면 여기에 occupation을 따로 반영해야 합니다.

Eigenvalue만 나열하면 각 state의 공간 분포는 알 수 없습니다. 반면 spectral representation에는 eigenstate마다 다음 projector가 함께 들어 있습니다.

$$
P_n=\lvert n\rangle\langle n\rvert
$$

Site $b$에 source를 두고 site $a$에서 응답을 구하면 식 (4)의 분자는 $\psi_n(a)\psi_n^*(b)$입니다. 두 곳 중 한 곳에서라도 이 mode의 amplitude가 0이면 분모가 아무리 작아져도 이 mode는 응답에 기여하지 않습니다.

Site가 9개인 chain에서 두 번째 mode는 중앙에 node가 있습니다. 중앙의 LDOS에는 두 번째 mode의 기여가 전혀 없습니다. 같은 에너지에서 다른 peak의 꼬리 부분이 보일 수는 있습니다. 왼쪽으로 한 칸 옮겨 보세요. Eigenvalue는 그대로인데 두 번째 peak가 나타납니다. 이번에는 $\eta$를 키워 보세요. Peak가 넓어져도 해당 mode의 기여를 모든 에너지에 대해 적분한 값은 그대로입니다.

{% include interactive/article-lab.html id="negf-ldos" %}

닫힌계의 level과 lead의 propagating state가 결합하면 대체로 폭이 있는 resonance가 생깁니다. 이 폭은 수치적으로 넣은 것이 아니라 contact로 빠져나가는 효과에서 생깁니다. Device와 lead를 모두 포함한 Hamiltonian은 여전히 Hermitian입니다. Decay를 설명할 때 쓰는 complex energy는 전체 Hamiltonian의 complex eigenvalue가 아니라 device 영역의 응답을 기술하는 값입니다.

<details markdown="1">
<summary>Pole과 peak, complex resonance energy의 차이</summary>

응답을 complex energy의 함수로 쓸 때 그 함수가 발산하는 지점이 pole입니다. Device 영역에 투영한 Green's function을 lead continuum 너머의 complex plane까지 연장하면 real axis 아래쪽에 resonance pole이 나타날 수 있습니다. 그 실수부는 resonance 위치를 정하고 음의 허수부는 decay와 관련됩니다.

Pole과 peak는 같은 개념이 아닙니다. Pole은 $G^R$의 analytic continuation으로 정의하지만, peak는 유한한 해상도로 실수 에너지축을 scan했을 때 관찰되는 극댓값입니다.

Resonance가 서로 충분히 떨어져 있고 그 주변에서 self-energy가 천천히 변한다면 peak 위치는 complex pole의 실수부와 거의 일치합니다. Resonance가 겹치거나 band threshold가 가깝거나 self-energy가 빠르게 변할 때는 두 값이 달라질 수 있습니다.

</details>

고립된 유한계의 spectrum은 $\eta\to0^+$ 극한에서 delta peak의 합이 됩니다. 그림에서는 유한한 $\eta$를 쓰기 때문에 peak에 폭이 생기지만, 이는 수치적으로 넣은 폭일 뿐 물리적 lifetime과는 관계가 없습니다.

닫힌 chain의 eigenvalue에서 역행렬을 구할 수 있게 하는 게 목적이라면 $E+i\eta$와 $E-i\eta$ 중 어느 쪽을 써도 됩니다. 그런데 두 부호는 source를 켠 시점과 응답이 나타나는 시점의 관계를 다르게 정합니다. $E+i\eta$를 쓰면 source를 가한 뒤에만 응답이 나타납니다. 이를 **retarded** response라고 합니다. Device 안에 source를 두면 wave는 lead를 따라 바깥으로 진행하거나 device에서 멀어질수록 감쇠합니다. 반대로 reservoir에서 wave가 들어올 때는 그쪽에 source가 있고, 이때도 $G^R$로 그 source에 대한 응답을 구합니다.

<details markdown="1">
<summary>에너지에 양의 imaginary part를 더하는 이유</summary>

시간에 따른 phase를 $e^{-iEt/\hbar}$로 쓰면 resolvent를 다음과 같이 나타낼 수 있습니다.

$$
G^R(E)=-\frac{i}{\hbar}\int_0^\infty dt\,
e^{i(E+i\eta)t/\hbar}e^{-iHt/\hbar}
$$

Source를 가한 시점부터 그 이후의 시간만 적분하며, $e^{-\eta t/\hbar}$ 때문에 적분이 수렴합니다. $H$의 eigenstate에서 이 적분을 계산하면 식 (4)에 들어간 $1/(E-E_n+i\eta)$를 얻습니다. $i0^+$는 이 boundary condition을 선택한 뒤 $\eta$를 **양수 쪽에서** 0으로 보낸다는 뜻입니다.

</details>

---

<div id="4-lead-자유도를-정확히-소거해-열린계를-만든다" style="scroll-margin-top: 5rem" aria-hidden="true"></div>

## 4. Lead를 소거해도 그 영향은 self-energy로 남는다

Device 안의 amplitude만 필요하다고 해서 Hamiltonian에서 lead를 통째로 지우면 contact를 가로지르는 hopping까지 사라집니다. 기껏 열어 둔 양 끝이 다시 막히는 셈입니다. 그래서 hopping은 남겨 두고 lead 쪽 미지수만 없앱니다. 연립방정식을 풀 때처럼 lead 쪽 식을 먼저 풀어 device 쪽 식에 대입하면 됩니다. Device $D$와 한쪽 lead $L$로 basis를 나누면 다음과 같습니다.

$$
\begin{gathered}
H_{\mathrm{tot}}=
\begin{pmatrix}
H_D & \tau\\
\tau^\dagger & H_L
\end{pmatrix},\\[2pt]
\lvert\psi\rangle=
\begin{pmatrix}
\lvert\psi_D\rangle\\
\lvert\psi_L\rangle
\end{pmatrix}.
\end{gathered}
\tag{5}
$$

Coupling 행렬과 isolated-lead Green's function은 다음과 같이 정의합니다.

- $\tau=H_{DL}$은 lead의 amplitude에 곱해지는 coupling 행렬이며, 그 결과인 $\tau\psi_L$가 device 방정식에 들어갑니다.
- $\tau^\dagger=H_{LD}$는 device의 amplitude에 곱해지는 coupling 행렬이며, 그 결과인 $\tau^\dagger\psi_D$가 lead 방정식에 들어갑니다.
- $g_L^R=[(E+i\eta)I_L-H_L]^{-1}$는 device에 연결하기 전 **isolated lead**의 Green's function입니다.

Device를 연결한 뒤의 $G_{LL}^R$에는 device를 거쳐 lead로 돌아오는 과정도 포함됩니다. 따라서 연결하기 전의 $g_L^R$ 대신 $G_{LL}^R$를 쓰면 같은 coupling을 중복해서 반영하게 됩니다. Device와 lead의 orbital 수를 각각 $N_D$, $N_L$이라고 합시다. Lead가 아무리 길어도 $\tau g_L^R\tau^\dagger$는 device에만 작용하는 행렬입니다.

$$
\begin{gathered}
(N_D\!\times\!N_L)\,
(N_L\!\times\!N_L)\,
(N_L\!\times\!N_D)\\[2pt]
\longrightarrow  N_D\!\times\!N_D
\end{gathered}
$$

단위도 $(\mathrm{eV})(\mathrm{eV}^{-1})(\mathrm{eV})=\mathrm{eV}$로 맞습니다. 따라서 이 행렬은 $H_D$와 크기도 같고 단위도 같습니다.

각 영역의 identity matrix를 $I_D,I_L$로 쓰고 $a_D=(E+i\eta)I_D-H_D$, $a_L=(E+i\eta)I_L-H_L$로 둡니다. Device에만 source $s_D$를 둔 채 식 (5)를 3절의 source 방정식에 대입합니다. Hamiltonian을 빼는 식이므로 coupling 앞에는 마이너스 부호가 붙습니다.

$$
\begin{gathered}
a_D\psi_D-\tau\psi_L=s_D,\\[2pt]
-\tau^\dagger\psi_D+a_L\psi_L=0.
\end{gathered}
\tag{6}
$$

둘째 줄의 우변이 0인 이유는 lead에 별도의 source를 두지 않았기 때문입니다. Lead의 amplitude가 0이라는 뜻은 아닙니다. $\eta$가 양수이면 $E$가 lead band 안에 있어도 $a_L$의 역행렬이 존재합니다. 이 역행렬이 바로 $g_L^R$입니다.

둘째 줄을 $\psi_L$에 대해 풀면 다음 식을 얻습니다.

$$
\psi_L=g_L^R\tau^\dagger\psi_D.
\tag{7}
$$

이를 첫째 줄에 대입하면

$$
\begin{gathered}
\big[a_D-\underbrace{\tau g_L^R\tau^\dagger}_{\Sigma_L^R(E)}\big]\psi_D=s_D.
\end{gathered}
\tag{8}
$$

가 됩니다. 따라서 lead self-energy를

$$
\boxed{\Sigma_L^R(E)=\tau g_L^R(E)\tau^\dagger}
\tag{9}
$$

로 정의합니다. 행렬곱은 오른쪽부터 읽습니다. Device amplitude에 $\tau^\dagger$를 적용한 $\tau^\dagger\psi_D$는 lead 방정식의 source term입니다. 여기에 $g_L^R$를 곱하면 lead amplitude를 얻고, 다시 $\tau$를 곱하면 device 방정식에 들어갈 항을 얻습니다. “Device에서 나가 lead를 거쳐 돌아온다”는 설명은 이 operator 관계를 뜻합니다. 빠져나간 electron이 실제로 모두 되돌아온다는 뜻은 아닙니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-03-exact-lead-elimination.svg" alt="Lead의 변수를 소거해 contact site의 self-energy를 구하는 과정과 surface site를 떼어 내도 반복되는 semi-infinite chain의 구조" width="2160" height="2920">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-03-exact-lead-elimination-mobile.svg" alt="Lead의 변수를 소거해 contact site의 self-energy를 구하는 과정과 surface site를 떼어 내도 반복되는 semi-infinite chain의 구조" width="1000" height="3140">
</div>

*그림 3.* (a)에서는 device와 lead의 amplitude를 모두 미지수로 포함합니다. (b)에서는 lead의 amplitude를 소거하고 그 영향을 $\Sigma_L^R$로 나타냅니다. (c)에서 surface site 하나를 떼어 내면 원래와 같은 semi-infinite chain이 남습니다. 이 구조가 반복되므로 surface Green's function의 recursion relation을 세울 수 있습니다.

식 (8)에서 대괄호 안의 행렬을 lead block에 대한 **Schur complement**라고 합니다. 이 행렬의 역행렬이 전체 Green's function의 device block과 정확히 일치합니다. 이때 device의 effective Hamiltonian은 $H_D+\Sigma_L^R(E)$입니다. 전체 Hamiltonian은 여전히 Hermitian이지만, device만 보면 lead로 확률이 빠져나갈 수 있으므로 이 effective Hamiltonian은 non-Hermitian일 수 있습니다.

같은 결과를 device와 lead 사이를 여러 번 왕복하는 과정으로도 해석할 수 있습니다. Lead를 연결하기 전 device의 resolvent를

$$
g_D^R=[(E+i0^+)I_D-H_D]^{-1}
$$

라고 하고, 모든 lead의 self-energy를

$$
\Sigma^R\equiv\Sigma_L^R+\Sigma_R^R
$$

로 묶습니다. 두 lead가 device를 거치지 않고 직접 연결되지는 않는다고 가정합니다. 이때 device 방정식은 $[(g_D^R)^{-1}-\Sigma^R]G^R=I_D$입니다. 양변에 왼쪽에서 $g_D^R$를 곱해 정리하면 다음 Dyson equation을 얻습니다.

$$
G^R=g_D^R+g_D^R\Sigma^RG^R
$$

우변에 있는 $G^R$에 같은 식을 반복해서 대입하면 다음과 같이 전개할 수 있습니다.

$$
\begin{aligned}
G^R&=g_D^R+g_D^R\Sigma^Rg_D^R\\[2pt]
&\quad+g_D^R\Sigma^Rg_D^R\Sigma^Rg_D^R+\cdots.
\end{aligned}
$$

$\Sigma^R$가 한 번 더 들어갈 때마다 device에서 lead로 나갔다 돌아오는 과정이 한 번 추가됩니다. Lead amplitude를 미지수에서 제외해도 이 모든 과정은 계산에 포함됩니다.

양쪽 lead를 모두 소거하고 나면 실제로 역행렬을 구할 대상은 다음 device 크기의 행렬뿐입니다.

$$
\begin{aligned}
\mathcal A(E)&=(E+i0^+)I_D-H_D\\[2pt]
&\quad-\Sigma_L^R(E)-\Sigma_R^R(E),\\[2pt]
G^R(E)&=\mathcal A(E)^{-1}.
\end{aligned}
\tag{10}
$$

같은 $G^R$로 lead의 injection에 대한 응답도 구할 수 있습니다. Lead에 source $s_L$를 두면 둘째 줄의 해는 $\psi_L=g_L^R(\tau^\dagger\psi_D+s_L)$가 되고, device에 작용하는 source는 $s_D+\tau g_L^Rs_L$가 됩니다. 식 (10)의 응답 operator는 그대로입니다. Lead의 incident wave를 정하면 그에 맞는 injection source가 device 경계에 추가됩니다. 이때도 $G^R$를 incoming Green's function으로 바꾸지는 않습니다. 이 source-response 관계를 single-particle Schrödinger equation에서 유도하는 과정은 [Camsari, Chowdhury와 Datta의 2-3절](https://arxiv.org/html/2008.01275v2)에도 정리되어 있습니다.

Notebook에서는 유한 lead까지 포함한 전체 행렬의 역행렬을 직접 구한 뒤, 그 device block을 Schur complement 결과와 비교합니다. 두 값의 최대 차이는 $3.48\times10^{-15}\ \mathrm{eV}^{-1}$입니다.

<details markdown="1">
<summary>코드: 유한 lead로 Schur complement를 직접 검증하기</summary>

여기서 $z=E+i\eta$이고 $N_D,N_L$는 각각 device와 검증용 lead의 orbital 수입니다. 이 finite-lead 계산으로 확인하는 것은 block elimination의 대수 관계입니다. Lead 끝에서 반사되어 돌아오는 wave가 없다는 성질을 검증하는 것은 아닙니다.

```python
g_L = np.linalg.inv(z * np.eye(N_L) - H_L)
Sigma_L = tau @ g_L @ tau.conj().T

G_D_schur = np.linalg.inv(
    z * np.eye(N_D) - H_D - Sigma_L
)

H_full = np.block([
    [H_D,          tau],
    [tau.conj().T, H_L],
])
G_full = np.linalg.inv(z * np.eye(N_D + N_L) - H_full)
G_D_projected = G_full[:N_D, :N_D]

print(np.max(np.abs(G_D_projected - G_D_schur)))
```

</details>

---

<div id="5-무한한-lead를-surface-greens-function-하나로-나타낼-수-있는-이유" style="scroll-margin-top: 5rem" aria-hidden="true"></div>

## 5. Surface Green's function으로 무한 lead의 영향 계산하기

식 (10)에서 역행렬을 구할 때는 device에 있는 orbital 수만큼만 행과 열이 필요합니다. 그런데 식 (9)에는 여전히 무한히 큰 lead 행렬의 역행렬이 들어 있습니다. 이 중 실제로 필요한 성분을 찾아봅시다. Single-orbital contact에서는 device 끝의 site $\lvert d_0\rangle$와 lead 표면의 site $\lvert\ell_0\rangle$만 서로 연결됩니다.

$$
\tau=-t_0\lvert d_0\rangle\langle\ell_0\rvert.
$$

이를 self-energy 식에 대입하면 device에 작용하는 다음 연산자가 나옵니다.

$$
\Sigma_L^R
=t_0^2\lvert d_0\rangle
\underbrace{\langle\ell_0\rvert g_L^R\lvert\ell_0\rangle}_{g_s^R(E)}
\langle d_0\rvert
$$

처음에는 무한 행렬 $g_L^R$를 통째로 알아야 할 것처럼 보입니다. 하지만 $\tau$는 device와 lead의 표면 site만 연결하므로, $\tau g_L^R\tau^\dagger$에 실제로 들어가는 값은

$$
g_s^R(E)=\langle\ell_0\rvert g_L^R(E)\lvert\ell_0\rangle
$$

하나뿐입니다. Lead 안쪽의 degrees of freedom은 모두 이 surface-to-surface matrix element에 반영되어 있습니다.

이제 lead를 site energy가 $\varepsilon$이고 nearest-neighbor hopping이 $-t_0$인 균일한 semi-infinite chain으로 둡니다. 지금 쓰는 finite-difference Hamiltonian에서는 $\varepsilon=2t_0+U_{\mathrm{lead}}$입니다. 따라서 $U_{\mathrm{lead}}=0$인 균일한 lead의 band는 1절에서 구한 것처럼 $[0,4t_0]$입니다.

필요한 성분이 하나라고 해서 surface site 하나만 떼어 놓고 계산할 수는 없습니다. 이 site에 도달한 wave가 lead 안쪽으로도 퍼져 나가기 때문입니다. 이번에는 surface site 하나를 device로 보고 4절과 똑같은 방법을 적용해 봅시다. Lead를 surface site $\ell_0$와 $\ell_1$에서 시작하는 나머지 chain으로 나눕니다. 나머지 부분은 site 번호만 하나 옮겨졌을 뿐 원래 lead와 완전히 같은 semi-infinite chain입니다. 그러므로 $\ell_1$에서 본 surface Green's function 역시 $g_s^R$입니다.

$\ell_1$부터 이어지는 부분을 정확히 소거하면 $\ell_0$에는 $t_0^2g_s^R$라는 self-energy가 생깁니다. 따라서 $g_s^R$는 다음 self-consistency equation을 만족합니다.

$$
\begin{gathered}
b=E+i0^+-\varepsilon,\\[2pt]
g_s^R(E)=\frac{1}{b-t_0^2g_s^R(E)}.
\end{gathered}
\tag{11}
$$

이 관계를 계속 대입하면 다음 continued fraction을 얻습니다. 분모 안에 같은 형태의 분수가 반복됩니다.

$$
g_s^R=
\cfrac{1}{E^+-\varepsilon-
\cfrac{t_0^2}{E^+-\varepsilon-
\cfrac{t_0^2}{\ddots}}}.
$$

여기서 $E^+=E+i0^+$입니다. **Semi-infinite**는 한쪽 끝은 있지만 반대쪽으로는 무한히 이어진다는 뜻입니다. 따라서 끝점 하나를 제거해도 원래와 같은 semi-infinite chain을 다시 얻습니다. Site가 하나 줄어든 finite chain과는 다릅니다.

식 (11)을 정리하면 $g_s^R$에 대한 quadratic equation이 나옵니다.

$$
t_0^2(g_s^R)^2-
(E+i0^+-\varepsilon)g_s^R+1=0
$$

그 두 root는 다음과 같습니다.

$$
\begin{gathered}
b=E+i0^+-\varepsilon,\\[2pt]
g_\pm(E)=\frac{b\pm\sqrt{b^2-4t_0^2}}{2t_0^2}.
\end{gathered}
\tag{12}
$$

두 해 중 retarded boundary condition을 만족하는 해를 $g_s^R$로 선택합니다. 수치 계산에서 제곱근 앞의 부호를 한쪽으로 고정하면 에너지에 따라 다른 branch로 넘어갈 수 있습니다. 우리가 구하려는 해의 특징은 다음과 같습니다.

1. Complex-energy plane의 upper half-plane에서 analytic이어야 합니다. 이 영역에서 real axis로 접근한 극한에서는 $\operatorname{Im}g_s^R\le0$이어야 합니다.
2. $\lvert E\rvert\to\infty$에서는 resolvent의 일반적인 점근형인 $g_s^R\sim1/E$로 가야 합니다.
3. Band 밖에서는 lead 안쪽으로 갈수록 감쇠하는 해를 택해야 합니다. 멀어질수록 커지는 해는 물리적인 semi-infinite lead의 boundary condition을 만족하지 않습니다.

Band 안의 에너지를

$$
E=\varepsilon-2t_0\cos ka,
\qquad 0<ka<\pi
$$

로 두면 $b=-2t_0\cos ka+i0^+$입니다. 따라서 식 (12)의 두 해는 $(-\cos ka\pm i\sin ka)/t_0$로 수렴합니다. 여기서는 $\sin ka>0$이므로 허수부가 음수인 해를 고르면 다음과 같습니다.

$$
g_s^R(E)=-\frac{e^{ika}}{t_0}
\tag{13}
$$

이 복소수가 wave의 진행 방향과 어떻게 연결될까요? 양쪽 lead 모두 device와 맞닿은 site를 0번으로 두고, device에서 멀어질수록 번호 $n=0,1,\ldots$가 커지도록 정합니다. Source가 device에만 있으면 $n+1$번부터 이어지는 chain은 $n$번 site와의 coupling을 통해서만 영향을 받습니다. 따라서 $\psi_{n+1}=g_s^R(-t_0)\psi_n$입니다. 식 (13)을 대입하면 바깥쪽으로 한 칸 갈 때마다 phase가 $ka$만큼 증가합니다. 오른쪽을 양의 방향으로 잡은 공통 좌표계에서 보면 오른쪽 lead에서는 $+k$, 왼쪽 lead에서는 $-k$인 outgoing wave입니다.

$q=-t_0g_s^R$로 놓으면 $\eta\to0^+$에서 $q=e^{ika}$입니다. 에너지를 band의 아래쪽 끝에서 위쪽 끝까지 높이면 $q$의 값은 복소평면의 단위원 위쪽 반원을 따라 변합니다. Band edge에서는 두 root가 만나므로 실수축에서 연속이라는 조건만으로는 branch가 정해지지 않습니다. 조건 1에 따라 $\operatorname{Im}E>0$인 영역을 거쳐 band 밖까지 해석적으로 연장하면 $\lvert q\rvert<1$이 되어 해가 lead 안쪽으로 갈수록 감쇠합니다. 다른 root에 해당하는 값은 $q^{-1}$이므로, 그 root로 만든 해는 band 밖에서 lead 안쪽으로 갈수록 커집니다.

```python
def surface_green_scalar(E, t0, eps_lead, eta=1e-9):
    b = (E + 1j * eta) - eps_lead
    disc = np.sqrt(b * b - 4.0 * t0 * t0 + 0j)
    roots = ((b + disc) / (2.0 * t0**2),
             (b - disc) / (2.0 * t0**2))

    # propagating band 안에서는 Im(g_s)<0인 retarded root를 선택한다.
    for g in roots:
        if g.imag < 0:
            return g

    # eta=0인 band 밖에서는 공간적으로 감쇠하고 1/E로 가는 root를 선택한다.
    return min(roots, key=lambda g: abs(t0 * g))

def lead_self_energy_scalar(E, t0, eps_lead, eta=1e-9):
    """matched contact 끝점의 self-energy: sigma^R = t0^2 g_s^R."""
    return t0**2 * surface_green_scalar(E, t0, eps_lead, eta)
```

Contact hopping도 $\tau=-t_0$로 맞추면 surface self-energy를 real shift와 broadening으로 나누어 쓸 수 있습니다.

$$
\begin{aligned}
\sigma^R&=t_0^2 g_s^R=-t_0e^{ika}\\[2pt]
&=\lambda(E)-i\gamma(E)/2,\\[2pt]
\lambda(E)&=-t_0\cos ka,\\[2pt]
\gamma(E)&=2t_0\sin ka.
\end{aligned}
\tag{14}
$$

실수부 $\lambda=\operatorname{Re}\sigma^R$는 resonance energy를 이동시킵니다. Contact broadening은

$$
\gamma=-2\operatorname{Im}\sigma^R
$$

로 정의하며, propagating lead channel을 통해 device의 입자가 빠져나갈 수 있는 coupling의 세기를 나타냅니다. 여러 orbital이 contact에 연결되는 경우에는 broadening matrix를 다음과 같이 정의합니다.

$$
\Gamma_\alpha
=i\left(\Sigma_\alpha^R-\Sigma_\alpha^A\right)
\succeq0
\tag{15}
$$

$\succeq0$는 positive semidefinite를 뜻합니다. 즉 임의의 device vector $u$에 대해 $u^\dagger\Gamma_\alpha u\ge0$여야 합니다. 이상적인 passive lead는 device의 amplitude를 밖으로 전달할 수 있지만 증폭시키지는 않습니다. $\Gamma_\alpha$의 단위는 에너지이므로 그 자체가 escape rate는 아닙니다. 다른 peak와 잘 분리된 resonance에서 확률이 시간에 따라 지수적으로 감소한다면, 그 resonance의 linewidth를 $\hbar$로 나눠 decay rate를 구할 수 있습니다. Contact의 broadening matrix 원소 하나가 곧 그 linewidth인 것은 아닙니다.

여기서 $\Sigma_\alpha^A=\Sigma_\alpha^{R\dagger}$입니다. 행렬의 “허수부”는 원소별로 scalar imaginary part를 취하는 대신 다음과 같이 정의합니다. 이 정의로 얻은 행렬 자체는 Hermitian입니다.

$$
\begin{gathered}
\operatorname{Im}_{H}X=\frac{X-X^\dagger}{2i},\\[2pt]
\Gamma_\alpha=-2\operatorname{Im}_{H}\Sigma_\alpha^R
\end{gathered}
$$

일반적인 complex matrix에서는 두 연산이 서로 다릅니다. 다만 이 글처럼 contact마다 scalar $\sigma^R$ 하나만 있는 경우에는 같은 값을 얻습니다.

Contact hopping이 임의의 $t_c$일 때에는 다음 관계가 성립합니다.

$$
\gamma=2\pi\lvert t_c\rvert^2\rho_s,
\qquad
\rho_s=-\frac{1}{\pi}\operatorname{Im}g_s^R
$$

여기서 $\rho_s$는 **surface DOS**이며 bulk DOS와는 다릅니다. $\gamma=\hbar\lvert v\rvert/a$까지 쓸 수 있는 것은 이 글에서처럼 $t_c=t_0$인 matched contact에 한정됩니다.

균일한 chain에서는 hopping이 어디서나 같으니 contact에도 무한한 wire의 bulk DOS를 써도 될 것 같습니다. 그런데 device를 연결하기 전의 lead를 보면 끝에 있는 site만 이웃이 하나입니다. 식 (13)으로 구한 lead 끝점의 spectral density는 band 안에서

$$
\rho_s(E)=\frac{\sin ka}{\pi t_0}
$$

이고, 양쪽 band edge에서 0으로 갑니다. 반면 translationally invariant infinite chain의 site당 bulk DOS는

$$
\rho_{\mathrm{bulk}}(E)
=\frac{1}{2\pi t_0\lvert\sin ka\rvert}
$$

이므로 band edge에서 발산합니다. 두 결과는 서로 모순되지 않습니다. Bulk DOS는 단위 에너지 구간에 들어가는 $k$-state 수로 정해집니다. Surface DOS를 구할 때는 각 mode가 끝점 orbital에서 갖는 weight도 반영해야 합니다. Semi-infinite chain의 band-edge mode는 끝점에서 amplitude가 작습니다. 이 boundary weight를 반영하면 bulk DOS의 van Hove divergence가 상쇄됩니다.

Scalar matched contact에서 wavevector $k$ 근처에 분포하는 wavepacket을 생각해 보겠습니다. 그 중심이 이동하는 속도인 **group velocity**는

$$
v(k)=\frac{1}{\hbar}\frac{dE}{dk}
=\frac{2t_0a}{\hbar}\sin ka
$$

입니다. 이를 이용하면 $\gamma=2t_0\sin ka=\hbar\lvert v\rvert/a$를 얻습니다. $\sin ka$가 band edge에서 0이 되므로 contact broadening과 group velocity도 함께 0으로 갑니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-04-surface-green-function.svg" alt="닫힌 chain과 열린 chain의 spectral response, contact self-energy의 실수부와 허수부, 복소평면에서의 retarded surface root" width="2160" height="3900">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-04-surface-green-function-mobile.svg" alt="닫힌 chain과 열린 chain의 spectral response, contact self-energy의 실수부와 허수부, 복소평면에서의 retarded surface root" width="1000" height="4040">
</div>

*그림 4.* (a) 같은 균일 chain이라도 hard-wall로 닫으면 discrete level이, lead에 맞춰 연결하면 continuum이 나타납니다. 닫힌 chain의 peak에는 그래프에서 보이도록 임의로 폭을 주었습니다. 이 폭으로 escape lifetime을 추정할 수는 없습니다. (b) 음영으로 표시한 band 안에서는 propagating mode로 빠져나갈 수 있어 broadening이 생깁니다. Band 밖에서도 self-energy의 실수부는 남을 수 있습니다. (c) 실선 branch는 band 안에서 outgoing wave를, 밖에서 $\lvert q\rvert<1$인 감쇠 해를 줍니다. 점선의 reciprocal root를 고르면 입사하거나 커지는 해가 나옵니다.

Band 밖에서 broadening이 0이 되어도 contact의 영향까지 모두 없어지는 것은 아닙니다. 이 에너지에서는 electron이 propagating wave로 lead를 따라 빠져나갈 수 없습니다. 그래도 real self-energy와 evanescent response를 통한 contact의 영향은 남을 수 있습니다.

또한 양쪽 lead continuum과 완전히 분리된 bound state가 있다면, 그 state의 occupation은 두 contact의 Fermi function만으로 정해지지 않습니다.

닫힌 chain에서 그래프를 그릴 때 $\eta$를 키우면 각 eigenstate에 해당하는 peak의 중심은 그대로이고 폭만 커졌습니다. 실제 lead를 연결하면 peak의 위치도 달라질 수 있습니다. 두 효과를 따로 살펴보기 위해 에너지가 $\varepsilon_0=1.25t_0$인 orbital 하나에 lead 하나를 연결합니다. 접촉부의 hopping을 $\tau$라고 쓰면 그 크기는 앞에서 쓴 $\lvert t_c\rvert$입니다. Device에 orbital이 하나뿐이므로 행렬의 역행렬 대신 수의 역수를 구하면 됩니다.

$$
\begin{aligned}
\Sigma^R&=|\tau|^2 g_s^R,\\
G^R&=(E-\varepsilon_0-\Sigma^R)^{-1},\\
\rho&=-\operatorname{Im}G^R/\pi .
\end{aligned}
$$

세로 점선은 원래 orbital의 에너지입니다. 이 에너지에서 surface Green's function의 실수부는 음수입니다. Coupling을 키우면 peak가 넓어질 뿐 아니라 에너지가 낮은 쪽으로 이동합니다. 3절에서 그래프를 그리려고 넣었던 폭과 달리, 여기서는 $\eta$를 0으로 보내도 폭이 남습니다. 아직 lead가 하나뿐이라 두 단자 사이의 transmission을 측정할 수는 없습니다.

{% include interactive/article-lab.html id="negf-contact" %}

---

## 6. open-device Green's function으로 transmission 구하기

Contact가 하나일 때는 device 안에 어떤 에너지의 state가 있는지 살펴봤습니다. 양쪽에 contact를 연결하면 한쪽에서 들어온 flux 중 얼마나 반대편으로 빠져나가는지도 구할 수 있습니다. 두 계산 모두 같은 open-device Green's function에서 출발합니다.

1. 왼쪽과 오른쪽 lead의 surface Green's function을 구합니다.
2. 그 값으로 각 contact의 self-energy를 구하고, device의 접점 orbital에 해당하는 matrix element에 넣습니다.
3. self-energy에서 $\Gamma_L$과 $\Gamma_R$를 계산합니다.
4. 유한한 device 행렬의 역행렬을 구해 $G^R$를 얻습니다.
5. $G^R$에서 spectral function과 transmission을 계산합니다.

Device의 전체 spectral weight는 spectral function

$$
A(E)=i(G^R-G^A)
\tag{16}
$$

으로 나타냅니다. Contact와 결합한 continuum에서 $\eta\to0^+$ limit을 취하면 이를

$$
\begin{gathered}
A=A_L+A_R,\\[2pt]
A_\alpha=G^R\Gamma_\alpha G^A
\end{gathered}
\tag{17}
$$

처럼 contact별로 나눌 수 있습니다. $A_L$은 왼쪽 contact에서 입사한 scattering state가 device 안에서 만드는 spectral weight이고, $A_R$은 오른쪽에서 입사한 state에 해당합니다. 여기에는 아직 Fermi function이 들어 있지 않습니다. 즉 $A_L$과 $A_R$에는 state의 공간 분포만 있고, **실제 occupation**에 관한 정보는 없습니다.

수치 계산에서 $\eta$를 유한하게 두었다면 식 (17)에 한 항이 더 생깁니다. 이때 정확한 항등식은

$$
i(G^R-G^A)
=G^R\big(\Gamma_L+\Gamma_R+2\eta I\big)G^A
$$

입니다. $2\eta I$는 세 번째 contact가 아닙니다. 보통의 scattering state에서는 $\eta\to0^+$ 극한에서 이 항의 기여가 사라집니다. 단, bound state의 에너지에서는 양옆의 Green's function이 발산할 수 있습니다. 3절에서 본 것처럼 peak의 폭이 0으로 가도 **적분한 면적**은 남을 수 있습니다. 두 contact와 모두 분리된 bound state의 occupation은 따로 정해야 합니다.

이 spectral decomposition은 다음 inverse-matrix identity에서 직접 나옵니다.

$$
G^R-G^A
=G^R\big[(G^A)^{-1}-(G^R)^{-1}\big]G^A
$$

양변에 i를 곱하고 식 (10)을 대입하면 앞의 spectral-function 항등식을 얻습니다. 그 broadening 항을 왼쪽과 오른쪽 contact의 기여로 나누면 식 (17)이 됩니다. 따라서 $A_L,A_R$는 전체 spectral weight를 injection contact에 따라 나눈 결과입니다.

### 6.1 Caroli 식이 transmission을 나타내는 이유

왼쪽에서 들어온 wave의 spectral weight $A_L$이 device 안에서 크더라도 오른쪽 끝에는 거의 도달하지 못할 수 있습니다. 오른쪽으로 빠져나가는 양을 구하려면 오른쪽 끝에서의 weight와 그곳에서 lead로 이어지는 coupling을 함께 봐야 합니다. 여기서는 양쪽의 transmission이 같으므로 반대로 오른쪽에서 들어와 왼쪽으로 나가는 양을 계산해도 됩니다. 이때 coherent transmission은 Caroli formula

$$
\boxed{
T(E)=\operatorname{Tr}
\left[\Gamma_LG^R\Gamma_RG^A\right]
}
\tag{18}
$$

로 계산합니다. Trace는 행렬의 diagonal element를 모두 더한 값입니다. Transmission이 amplitude와 어떻게 연결되는지 보려면 다음 행렬을 정의하면 됩니다.

$$
X=\Gamma_L^{1/2}G^R\Gamma_R^{1/2}
$$

$\Gamma_\alpha$의 positive matrix square root는 eigenvector를 그대로 두고, 0 이상인 각 eigenvalue를 그 제곱근으로 바꾼 행렬입니다. 행렬곱의 순서를 순환해서 바꾸어도 trace가 같다는 성질을 이용하면

$$
T=\operatorname{Tr}(XX^\dagger)\ge0
$$

를 얻습니다. 따라서 $T$는 contact coupling을 반영한 propagation amplitude의 절댓값 제곱을 channel에 대해 더한 값입니다. 이 계산은 $T\ge0$를 보이지만, probability의 상한까지 보이는 것은 아닙니다. 상한을 정하려면 flux conservation과 incident mode의 flux normalization이 추가로 필요합니다. Incoming channel이 여러 개이면 전체 $T$는 각 channel의 transmission probability를 더한 값이므로 1보다 클 수 있습니다. 여기서 다루는 single-channel $T$는 1을 넘을 수 없습니다.

$X$에서 입사 방향을 확인하려면 오른쪽부터 읽으면 됩니다. $\Gamma_R^{1/2}$는 오른쪽에서 들어오는 amplitude에, $\Gamma_L^{1/2}$는 왼쪽으로 나가는 amplitude에 각각 contact의 특성을 반영합니다. 그 사이의 $G^R$가 device 안에서의 전파를 나타냅니다. 지금의 chain에서는 방향을 반대로 바꿔도 transmission이 같습니다.

현재의 single-channel chain에서는

$$
\Gamma_L=\gamma_L\lvert1\rangle\langle1\rvert,
\qquad
\Gamma_R=\gamma_R\lvert N\rangle\langle N\rvert
$$

이므로 식 (18)은

$$
T(E)=\gamma_L\gamma_R\lvert G^R_{1N}\rvert^2
\tag{19}
$$

로 간단해집니다. $G^R_{1N}$은 $N$번 site에 source를 두었을 때 1번 site에서의 응답입니다. 왼쪽에서 입사할 때는 반대로 $G^R_{N1}$을 씁니다. 이 model에서는 hopping이 실수이고 contact 항이 대각선에만 들어갑니다. 그래서 $G^R$는 복소 행렬이지만 전치해도 같은 symmetric matrix이고, 두 원소의 값이 같습니다. $G^R$의 단위는 $\mathrm{eV}^{-1}$, $\gamma$의 단위는 eV이므로 $T$에는 단위가 없습니다.

<details markdown="1">
<summary>Single channel에서 transmission이 1을 넘지 않는 이유</summary>

Hopping이 실수이고 device가 Hermitian이며 양쪽 lead에 propagating state가 있는 $\eta\to0^+$ 극한을 생각해 보겠습니다. 경계에서 wavefunction을 맞추면 flux-normalized reflection/transmission amplitude를 다음과 같이 쓸 수 있습니다. Channel phase를 어떻게 정하느냐에 따라 amplitude의 phase는 달라질 수 있습니다.

$$
\begin{gathered}
r_L=1-i\gamma_LG^R_{11},
\\
t_{RL}=-i\sqrt{\gamma_R\gamma_L}\,G^R_{N1}
\end{gathered}
$$

이는 [Fisher-Lee의 Green's function-scattering matrix 관계](https://doi.org/10.1103/PhysRevB.23.6851)를 single channel에 적용한 식입니다. 실수 hopping에서는 reciprocity에 의해 $G^R_{N1}=G^R_{1N}$입니다. 식 (17)의 $11$ 원소는

$$
A_{11}=\gamma_L\lvert G^R_{11}\rvert^2+\gamma_R\lvert G^R_{1N}\rvert^2
$$

이므로

$$
\begin{aligned}
\lvert r_L\rvert^2
&=1-\gamma_L A_{11}+\gamma_L^2\lvert G^R_{11}\rvert^2\\
&=1-\gamma_L\gamma_R\lvert G^R_{1N}\rvert^2\\
&=1-T.
\end{aligned}
$$

를 얻습니다. Outgoing flux는 reflection과 transmission의 합이므로 $0\le T\le1$입니다. Absorber나 active medium이 있거나 outgoing channel을 빠뜨렸다면 이 논증을 그대로 적용할 수 없습니다.

</details>

```python
def retarded_greens_function(E, H, Sigma_L, Sigma_R, eta=1e-9):
    I = np.eye(H.shape[0], dtype=complex)
    return np.linalg.inv(
        (E + 1j * eta) * I - H - Sigma_L - Sigma_R
    )

def broadening(Sigma):
    return 1j * (Sigma - Sigma.conj().T)

def transmission(Gamma_L, GR, Gamma_R):
    GA = GR.conj().T
    return np.trace(Gamma_L @ GR @ Gamma_R @ GA).real
```

### 6.2 potential profile과 Hamiltonian을 함께 읽는 법

Wire 중간에 barrier를 넣으면 계산에서 무엇이 달라질까요? Barrier가 없는 wire와 6개 site에 걸쳐 높이 $V_b=0.60\ \mathrm{eV}$인 barrier를 놓은 wire를 비교합니다. 그림 5에 표시한 행렬은 $H_D$입니다. 코드에서 역행렬을 구하는 대상은 $H_D$ 자체가 아니라 양쪽 contact의 self-energy까지 포함한 식 (10)의 행렬입니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-05-potential-and-hamiltonian.svg" alt="Single barrier의 potential energy 분포와 그에 대응하는 tridiagonal Hamiltonian" width="2160" height="1500">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-05-potential-and-hamiltonian-mobile.svg" alt="Single barrier의 potential energy 분포와 그에 대응하는 tridiagonal Hamiltonian" width="1000" height="2520">
</div>

*그림 5.* Potential barrier를 넣으면 해당 구간의 diagonal element가 $2t_0$에서 $2t_0+V_b$로 올라가고, off-diagonal hopping $-t_0$는 바뀌지 않습니다. 파란색 dash-dot 선으로 표시한 $E_{\mathrm{probe}}=0.400\ \mathrm{eV}$는 barrier 구간의 local band lower edge보다 낮습니다. 이 에너지에서는 barrier 안에 evanescent wave가 생깁니다.

Potential energy가 $U$로 일정한 구간에서는 dispersion relation이

$$
E=U+2t_0(1-\cos ka)
$$

이고, $k$가 실수인 에너지 범위는

$$
U\le E\le U+4t_0
$$

입니다. 따라서 barrier 안에서 $E<V_b$이면 wavevector $k$가 복소수가 되고 evanescent wave가 생깁니다. 그렇다고 barrier 안의 wavefunction이 0이 되는 것은 아닙니다. Barrier의 폭이 유한하면 양쪽 경계에서 evanescent solution과 바깥의 propagating wave를 이어 붙일 수 있습니다.

$E<U$인 sub-barrier 영역에서 $k=i\kappa$로 놓으면

$$
\cosh(\kappa a)=1+\frac{U-E}{2t_0}
$$

가 됩니다. 유한 barrier 안의 정확한 해에는 감쇠하는 성분과 증가하는 성분이 모두 들어가며, 두 성분의 비율은 양쪽 경계에서 wavefunction을 맞추어 정합니다. 두 성분이 섞이므로 로그 축에서 기울기가 일정할 필요는 없습니다. 그래도 오른쪽에 outgoing wave만 있는 이 single barrier에서는 **왼쪽 입사 partial LDOS가 장벽 안에서 단조 감소합니다.**

Barrier의 출구에서 입구 쪽으로 한 칸씩 거슬러 가면 이유를 알 수 있습니다. Barrier 바로 오른쪽의 첫 site에서 왼쪽과 오른쪽으로의 hopping은 같습니다. 오른쪽에는 outgoing wave만 있습니다. 이 site에서 식 (1)을 풀어 barrier의 마지막 site 값을 구하면, 오른쪽의 plane wave를 왼쪽으로 한 칸 연장한 값과 일치합니다. 따라서 두 site에서 amplitude의 절댓값은 같습니다. 이제 barrier 안에서 식 (1)에 삼각부등식을 적용하면 다음 관계를 얻습니다.

$$
\lvert\psi_{j-1}\rvert \ge
2\cosh(\kappa a)\lvert\psi_j\rvert-\lvert\psi_{j+1}\rvert.
$$

$E<U$이므로 $2\cosh(\kappa a)>2$입니다. 따라서 $\lvert\psi_{j+1}\rvert\le\lvert\psi_j\rvert$이면 왼쪽으로 한 칸 옮길 때 진폭의 크기가 커집니다. 두 번째 장벽에서 반사파가 돌아오거나 양쪽 입사를 합친 total LDOS를 볼 때는 이 결론을 그대로 적용할 수 없습니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-06-clean-wire-and-barrier-transport.svg" alt="Matched wire와 single barrier의 transmission, 왼쪽 contact에서 입사한 state의 partial LDOS" width="2160" height="1500">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-06-clean-wire-and-barrier-transport-mobile.svg" alt="Matched wire와 single barrier의 transmission, 왼쪽 contact에서 입사한 state의 partial LDOS" width="1000" height="2520">
</div>

*그림 6.* Device와 lead의 Hamiltonian이 완전히 같으면 반사를 일으킬 경계가 없으므로 band 내부에서 $T(E)=1$입니다. Barrier를 넣으면 반사가 생겨 transmission이 에너지에 따라 달라지고, **왼쪽 contact에서 입사한 state의 partial LDOS** $[A_L]_{jj}/(2\pi)$도 위치에 따라 변합니다. 이 값은 $f_L$을 곱하기 전의 available spectral weight이며, occupation까지 반영한 전체 electron density는 아닙니다.

Barrier가 없는 matched wire에서 transmission이 1이 나오는지 확인하면 contact 구현을 점검할 수 있습니다. Notebook의 sweep 함수는 $\eta=10^{-12}\ \mathrm{eV}$를 사용해 band 내부의 표본에서 $0.999999997\le T\le1.000000000$을 얻었습니다. 유한한 $\eta$에서는 $1-T\simeq 2\eta N/\gamma$만큼의 차이가 생깁니다. 위 함수의 기본값 $\eta=10^{-9}\ \mathrm{eV}$로 60개 site에서 같은 표본을 계산하면 $1-T$는 약 $1.1\times10^{-7}$에서 $2.5\times10^{-6}$입니다. 이보다 큰 차이가 나면 self-energy의 부호와 contact 위치를 확인합니다. 정확한 band edge에서는 group velocity와 $\gamma$가 0으로 가므로 그 극한을 따로 다루어야 합니다.

<div id="63-장벽-안의-tunneling-state와-flux" style="scroll-margin-top: 5rem" aria-hidden="true"></div>

### 6.3 barrier 안의 tunneling state와 flux

균일한 wire를 따라 한 방향으로 진행하는 wave 하나의 flux는 확률밀도와 속도의 곱입니다. 속도가 같다면 amplitude가 작을수록 flux도 작습니다. 그런데 barrier 안에서는 한 방향으로 진행하는 wave 하나만으로 상태를 나타낼 수 없습니다. Amplitude가 급격히 줄어들더라도 손실이 없는 steady state에서는 barrier로 들어온 net flux만큼 반대편으로 빠져나가야 합니다.

왼쪽에서 입사한 scattering state 하나를 생각합니다. 여기서 아래첨자 $L$은 4절에서 소거한 lead 영역이 아니라 **어느 쪽에서 입사했는지**를 나타냅니다. Device 안에서 이 state의 amplitude를 다음과 같이 씁니다.

$$
\lvert\psi_L\rangle
=G^R\sqrt{\gamma_L}\lvert1\rangle
\tag{20}
$$

Device 안에 있을 확률을 1로 맞추는 대신 입사 spectral flux를 1로 맞춥니다. Matched contact에서 propagating wave가 존재하는 band 내부의 에너지를 택하고 $\eta\to0^+$로 둡니다. 왼쪽 lead에서 device로부터 멀어지는 방향으로 site 번호 $n$을 붙이면 incident wave는 $a_{\rm in}e^{-ikna}$입니다. 입사 spectral flux의 크기는 $\gamma_L\lvert a_{\rm in}\rvert^2$이므로 $\lvert a_{\rm in}\rvert=1/\sqrt{\gamma_L}$로 두면 됩니다. 경계에서 wavefunction을 맞추면 이 입사 성분이 $\gamma_L\lvert a_{\rm in}\rvert=\sqrt{\gamma_L}$ 크기의 source로 들어갑니다. Source 전체에 붙는 phase는 아래의 물리량에 영향을 주지 않습니다.

이렇게 구한 amplitude의 단위는 $\mathrm{eV}^{-1/2}$이며, partial spectral function은 다음처럼 쓸 수 있습니다.

$$
A_L=\lvert\psi_L\rangle\langle\psi_L\rvert
$$

따라서

$$
\rho_{L,j}(E)=\frac{\lvert\psi_{L,j}(E)\rvert^2}{2\pi}
$$

는 왼쪽 contact에서 입사한 state의 spin 하나당 partial LDOS입니다. 같은 state에 대해 $j\to j+1$ 방향으로 bond를 지나는 spectral flux를 다음과 같이 정의합니다.

$$
\begin{gathered}
\mathcal J_{j\to j+1}^{(L)}(E)\\[2pt]
=-2\operatorname{Im}\!\left[H_{j,j+1}\psi_{L,j+1}\psi_{L,j}^*\right].
\end{gathered}
\tag{21}
$$

내부 site에서 식 (1)의 양변에 $\psi_{L,j}^*$를 곱하고 허수부만 취해 봅시다. 그 site 자체의 에너지와 관련된 항은 실수라서 사라지고, 양옆 site에서 오는 두 항의 허수부는 서로 상쇄됩니다. 식 (21)로 읽으면 왼쪽 bond로 들어오는 flux와 오른쪽 bond로 나가는 flux가 같다는 뜻입니다.

$\eta\to0^+$인 coherent steady state에서는 이 값이 모든 내부 bond에서 같습니다. 오른쪽 contact에서는 $\gamma_R\lvert\psi_{L,N}\rvert^2=\gamma_L\gamma_R\lvert G^R_{N1}\rvert^2$이며, reciprocity가 성립하는 현재 model에서는 $T$와 같습니다. 즉 real-space wave로 계산한 flux와 식 (19)의 transmission이 일치합니다.

여기서 $\psi_L$의 단위가 $\mathrm{eV}^{-1/2}$이므로 $\mathcal J^{(L)}(E)$는 **dimensionless**입니다. Spin 하나를 기준으로 에너지 단위 구간당 particle-number flux를 나타내는 양은 $\mathcal J^{(L)}(E)/h$입니다. 여기에 $f_L(E)$를 곱해 에너지에 대해 적분하면 왼쪽에서 입사한 electron들이 만드는 particle flow를 얻습니다. LDOS와 current는 서로 다른 양입니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-07-sub-barrier-scattering-state.svg" alt="유한한 barrier에서 tunneling이 일어날 때의 partial LDOS와 보존되는 spectral flux" width="2160" height="1500">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-07-sub-barrier-scattering-state-mobile.svg" alt="유한한 barrier에서 tunneling이 일어날 때의 partial LDOS와 보존되는 spectral flux" width="1000" height="2520">
</div>

*그림 7.* $E_{\mathrm{probe}}=0.400\ \mathrm{eV}$에서 partial LDOS는 barrier 구간에서 크게 줄어들지만, barrier 오른쪽에도 작은 transmitted component가 남습니다. 위치에 따라 spectral weight가 이처럼 달라져도 spectral flux는 모든 bond에서 $T=2.8572\times10^{-3}$으로 같습니다.

Barrier 안에 감쇠하는 exponential 하나만 있다면, 전체에 어떤 phase를 곱해도 flux는 0입니다. 폭이 유한할 때는 양쪽 경계에서 wavefunction을 맞추면서 감쇠하는 성분과 커지는 성분이 함께 생깁니다. $\psi_{L,j}=B_-e^{-\kappa ja}+B_+e^{\kappa ja}$를 식 (21)에 대입하면, barrier 내부의 bond에서

$$
\mathcal J^{(L)}
=4t_0\sinh(\kappa a)\operatorname{Im}(B_+ B_-^*)
$$

를 얻습니다. 각 성분의 절댓값 제곱이 들어 있는 항은 실수라서 flux에 기여하지 않습니다. 두 성분의 상대 phase가 들어 있는 cross term만 남고, 이 항에서는 위치에 따른 exponential이 서로 상쇄됩니다. 그래서 그림 7의 partial LDOS는 barrier 안에서 크게 줄어들어도 flux는 일정합니다.

Equilibrium에서는 오른쪽에서 입사한 state가 반대 방향으로 같은 크기의 flux를 만들므로 두 기여가 상쇄됩니다. 전류가 흐르려면 두 방향에서 입사하는 state의 occupation이 달라야 합니다.

**Barrier를 하나 더 놓으면** 통과하기가 훨씬 어려워 보입니다. 두 barrier를 단번에 통과하는 경우만 따지면 작은 확률 두 개를 곱해야 하니까요. 그런데 두 번째 barrier에서 반사된 wave는 첫 번째 barrier에서 다시 반사돼 두 번째 barrier에 또 도달할 수 있습니다. 오른쪽으로 곧장 빠져나간 wave와 well 안을 여러 번 왕복하고 빠져나간 wave의 amplitude를 모두 더한 뒤 절댓값을 제곱해야 합니다.

특정 에너지에서는 오른쪽으로 빠져나온 wave들의 phase가 일치해 서로 보강하므로 transmission에 peak가 나타납니다. Barrier를 높여 보고, 이번에는 well을 넓혀 보세요. 두 경우 모두 첫 peak의 위치와 폭이 어떻게 달라지는지 비교해 보세요. 아래 확대 그래프는 폭을 비교할 수 있도록 peak 중심을 맞춰 놓았습니다. 실제 에너지는 위의 전체 spectrum에서 확인할 수 있습니다.

{% include interactive/negf-barrier.html %}

초기 설정에서 첫 peak는 약 0.0161265 eV에 있고, 높이가 절반이 되는 두 지점 사이의 폭(FWHM)은 약 61.3 µeV입니다. 입사 에너지 slider를 한 칸 움직이면 100 µeV나 바뀝니다. 그래서 0.0161 eV에 맞추면 $T\approx0.57$이지만, peak 버튼으로 반올림 전 에너지를 선택하면 $T\approx1$이 됩니다. 확대 그래프에서 ΔE 버튼을 눌러 peak 중심에서 0.1 µeV씩 벗어날 때 transmission이 어떻게 달라지는지 확인해 보세요. 이렇게 계산한 값은 특정 에너지에서의 투과 확률입니다. 전류를 구하려면 양쪽에서 어떤 에너지의 electron이 얼마나 들어오는지도 알아야 합니다.

---

## 7. nonequilibrium에서는 spectrum과 occupation을 따로 계산한다

$T$가 1에 가깝다면 그 에너지로 입사한 전자는 거의 모두 반대편으로 넘어갑니다. 그렇다면 전류도 클까요? 왼쪽에서 오른쪽으로 넘어가는 전자 수와 반대로 넘어가는 전자 수가 같으면 순전류는 0입니다. 전류를 구하려면 어느 쪽에서 어떤 에너지의 전자가 얼마나 들어오는지도 알아야 합니다.

Hamiltonian과 두 contact의 retarded self-energy를 그대로 두면 reservoir의 occupation을 바꿔도 $G^R$, $A_L$, $A_R$, $T$는 달라지지 않습니다. 달라지는 건 각 에너지에서 입사하는 state가 실제로 얼마나 채워져 있느냐입니다.

Pauli principle에 따르면 spin까지 지정한 single-particle state 하나에는 전자가 한 개까지만 들어갈 수 있습니다. Reservoir $\alpha$에서 에너지가 $E$인 입사 state에 전자가 있을 확률은 **Fermi function**

$$
\begin{gathered}
x_\alpha=\frac{E-\mu_\alpha}{k_BT_\alpha},\\[2pt]
f_\alpha(E)=\frac{1}{1+e^{x_\alpha}}.
\end{gathered}
\tag{22}
$$

으로 정합니다. $\mu_\alpha$는 reservoir의 chemical potential입니다. Electric potential까지 포함할 때에는 더 정확히 electrochemical potential이라고 부릅니다. $k_B$는 Boltzmann constant입니다. Zero temperature에서는 $\mu_\alpha$ 아래의 state는 채워지고 위의 state는 비어 있습니다. 온도가 0보다 높으면 $f_\alpha(\mu_\alpha)=1/2$이며, $k_BT_\alpha$ 정도의 에너지 범위에 걸쳐 occupation이 완만하게 바뀝니다. Chemical potential이 모든 electron의 에너지라는 뜻은 아닙니다.

Equilibrium에서는 $f_L=f_R=f$이므로 양쪽 contact continuum이 같은 분포로 채워집니다. Nonequilibrium에서는 일반적으로 device 전체를 하나의 Fermi function으로 나타낼 수 없습니다.

두 reservoir에서 나오는 wave는 서로 독립입니다. 두 amplitude를 더한 뒤 절댓값을 제곱하면 두 wave의 상대 phase에 따라 달라지는 항이 생깁니다. 그런데 이 상대 phase는 매번 달라서 평균을 내면 그 항은 사라집니다. 그래서 각 state 벡터에 자신의 conjugate transpose를 곱한 **outer product**를 구하고, 여기에 각각의 occupation을 곱해 더합니다. 식 (20)에서 구한 왼쪽 입사 state와 같은 방법으로 구한 오른쪽 입사 state를 쓰면

$$
G^n
=f_L\lvert\psi_L\rangle\langle\psi_L\rvert
+f_R\lvert\psi_R\rangle\langle\psi_R\rvert
$$

가 됩니다. 반면 왼쪽에서 들어온 wave와 그 일부가 반사되어 돌아온 wave는 같은 source에서 나왔습니다. 두 성분 사이의 phase 차이는 평균을 내도 사라지지 않으므로 여전히 간섭이 일어납니다. 양쪽에서 들어온 wave를 각각 Green's function으로 표현하면 다음과 같은 in-scattering self-energy를 얻습니다.

$$
\Sigma^{\mathrm{in}}
=\Gamma_Lf_L+\Gamma_Rf_R
\tag{23}
$$

이 injection으로 채워진 spectrum을 나타내는 electron correlation function은 다음과 같습니다.

$$
\begin{aligned}
G^n(E)
&=G^R\Sigma^{\mathrm{in}}G^A\\
&=A_Lf_L+A_Rf_R.
\end{aligned}
\tag{24}
$$

여기서 **in-scattering**은 contact에서 electron이 들어오는 injection을 뜻합니다. Device 내부에 phonon collision을 추가했다는 뜻은 아닙니다. 같은 $\Gamma_\alpha$가 contact를 통한 escape와 incident mode의 spectral strength를 함께 나타냅니다. Incident state가 실제로 채워져 있을 확률은 $f_\alpha$로 정합니다.

$G^n(E)/(2\pi)$는 spin 하나를 기준으로 **occupied one-particle density matrix를 에너지별로 나타낸 양**입니다. 이를 에너지에 대해 적분한 행렬을

$$
C_{ij}=\int\frac{dE}{2\pi}\,G^n_{ij}(E)
$$

로 씁니다. Pure state 하나의 density matrix는 $\psi_i\psi_j^*$입니다. 여러 state가 독립적으로 채워져 있다면 각 outer product에 occupation을 곱해 더합니다. 따라서 $C_{jj}$는 site $j$에서 spin 하나당 평균 occupation이고, off-diagonal element에는 site 사이의 phase 정보가 남습니다. 입자가 정확히 하나인 density matrix는 trace가 1이지만, 여기서는 $\operatorname{Tr}C$가 해당 spin의 평균 electron 수입니다. Scattering state에서 density를 구하는 이 방법은 [Waintal 등의 7.1절](https://arxiv.org/html/2407.16257v2)에도 정리되어 있습니다.

<details markdown="1">
<summary>Orbital 하나로 보는 resonance와 occupation의 관계</summary>

Device에 에너지가 $\epsilon_d$인 orbital 하나만 있다고 가정합니다. Resonance 부근에서 두 contact의 self-energy를 상수로 근사합니다.

$$
\begin{gathered}
\sigma_\alpha^R=\lambda_\alpha-i\gamma_\alpha/2,
\\
\tilde\epsilon_d=\epsilon_d+\lambda_L+\lambda_R,
\\
\gamma=\gamma_L+\gamma_R>0
\end{gathered}
$$

Orbital이 하나뿐이므로 모든 행렬 계산을 scalar 계산으로 줄일 수 있습니다.

$$
\begin{gathered}
G^R=\frac{1}{E-\tilde\epsilon_d+i\gamma/2},
\\
A=\frac{\gamma}{(E-\tilde\epsilon_d)^2+(\gamma/2)^2}
\end{gathered}
$$

Occupation을 반영한 correlation function은

$$
\begin{gathered}
G^n=A\,f_{\mathrm{eff}},
\\
f_{\mathrm{eff}}=
\frac{\gamma_Lf_L+\gamma_Rf_R}{\gamma_L+\gamma_R}
\end{gathered}
$$

입니다. 좌우 coupling이 같고 좁은 peak 전체에서 $f_L\simeq1,\ f_R\simeq0$이면 $G^n\simeq A/2$입니다. 즉 spin별 평균 occupation이 절반 정도이며, 두 spin을 합하면 평균적으로 electron이 약 하나 들어 있습니다. Equilibrium에서는 $f_L=f_R$입니다. 두 reservoir의 공통 chemical potential이 이 peak보다 충분히 높으면 orbital은 spin별로 거의 완전히 채워지고 net current는 0입니다. 어느 경우에도 $A$의 resonance 위치나 모양을 바꿀 필요는 없습니다.

지금처럼 orbital이 하나뿐이고 두 contact의 self-energy가 일정하면 transmission과 spectral weight가 모두 같은 에너지에서 최대가 됩니다. 그럼 peak의 높이로 occupation도 짐작할 수 있지 않을까요? 한쪽에서 다른 쪽으로 통과하려면 양쪽 contact가 모두 필요하지만, 오른쪽으로 거의 빠져나가지 못해도 왼쪽에서 계속 들어오면 level이 채워질 수 있습니다.

Peak 부근에서 $f_L=1$, $f_R=0$으로 놓고, $\tilde\epsilon_d$와 $\gamma$를 고정한 채 두 contact의 coupling만 서로 바꿔 보세요. Caroli 식에서 분자는 두 coupling의 곱이므로 $T(E)$는 그대로입니다. 특히 $\gamma_L:\gamma_R$가 $3:1$이든 $1:3$이든 peak에서는 다음 값이 나옵니다.

$$
T(\tilde\epsilon_d)
=\frac{4\gamma_L\gamma_R}{(\gamma_L+\gamma_R)^2}
=\frac{3}{4}.
$$

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-single-level-contact-swap.svg" alt="좌우 coupling을 맞바꿔도 transmission peak는 0.75로 같지만, 채워진 spectrum의 높이는 전체의 0.75에서 0.25로 줄어듭니다." width="1880" height="730">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-single-level-contact-swap-mobile.svg" alt="좌우 coupling을 맞바꿔도 transmission peak는 0.75로 같지만, 채워진 spectrum의 높이는 전체의 0.75에서 0.25로 줄어듭니다." width="860" height="1360">
</div>

*그림 7a.* $A_{\max}$는 spectral function의 최댓값입니다. Electron을 공급하는 왼쪽 contact의 비중이 줄면 $G^n/A=f_{\mathrm{eff}}$가 $3/4$에서 $1/4$로 줄어듭니다. 같은 transmission을 보이는 두 device라도 내부에 머무는 전하량은 다를 수 있습니다.

Contact band가 resonance 폭에 비해 충분히 넓고 self-energy의 변화가 작을 때는 이처럼 peak 근처에서 self-energy를 상수로 근사할 수 있습니다. 유한한 band의 edge까지 정확하게 기술하는 식은 아닙니다.

</details>

<details markdown="1">
<summary>Source correlation과 lesser Green's function 표기</summary>

식 (20)의 spectral normalization을 사용합니다. Source $\lvert s\rangle$에 대한 응답이 $\lvert\psi\rangle=G^R\lvert s\rangle$이고 source correlation이 $\langle ss^\dagger\rangle=\Sigma^{\mathrm{in}}$이면, 평균한 outer product는

$$
\langle\psi\psi^\dagger\rangle
=G^R\Sigma^{\mathrm{in}}G^A
$$

가 됩니다. 여기서 평균은 서로 독립적으로 채워진 incident source에 대해 취합니다. 이렇게 평균하더라도 device 안의 coherent propagation이 고전적인 입자 궤적으로 바뀌는 것은 아닙니다. 이 식은 [Camsari, Chowdhury와 Datta의 3절](https://arxiv.org/html/2008.01275v2)에 나오는 contact-only steady-state Keldysh relation입니다.

통상적인 **lesser Green's function** $G^<$는 서로 다른 두 시간의 electron correlation을 나타냅니다. Stationary state에서 이를 에너지로 표현하면 occupied spectrum을 얻습니다. 이 계산에 쓰는 convention은

$$
G^n=-iG^<
$$

입니다. 이는 표기를 바꾸는 관계이며 occupation에 새로운 가정을 추가하는 식이 아닙니다.

</details>

세 양의 차이를 정리하면 다음과 같습니다.

```text
A_alpha(E): contact alpha가 공급할 수 있는 state의 device 내 공간 분포
f_alpha(E): reservoir alpha가 그 state를 채우는 비율
G^n(E):     occupation을 반영한 spectral weight
```

```python
def in_scattering(Gamma_L, Gamma_R, f_L, f_R):
    return Gamma_L * f_L + Gamma_R * f_R

def electron_correlation(GR, Sigma_in):
    return GR @ Sigma_in @ GR.conj().T

def bond_current_integrand(H, Gn, i):
    return -2.0 * np.imag(H[i, i + 1] * Gn[i + 1, i])
```

Spin degeneracy 2까지 포함하면 site $j$의 occupation은

$$
n_j=2\int\frac{dE}{2\pi}[G^n(E)]_{jj}
\tag{25}
$$

입니다. 즉 $n_j=2C_{jj}$는 grid cell 하나에 들어 있는 평균 electron 수입니다. 이 1차원 model에서 $n_j/a$는 단위 길이당 electron 수인 line density이며, 3차원 volume density로 바꾸려면 transverse geometry가 필요합니다.

Site 번호가 커지는 쪽으로 전자가 이동할 때 전류를 양수로 표시하겠습니다. 음전하가 움직이므로 conventional current의 부호는 이와 반대입니다. 이웃한 두 site를 잇는 bond에서 전류는

$$
\begin{gathered}
\mathcal J_j(E)=-2\operatorname{Im}[H_{j,j+1}G^n_{j+1,j}(E)],\\[2pt]
I_{j\to j+1}=\frac{2e}{h}\int\mathcal J_j(E)\,dE.
\end{gathered}
\tag{26}
$$

으로 계산합니다. 왜 off-diagonal element가 필요할까요? 정규화한 wavefunction에 대해 $i\hbar\dot\psi_j=\sum_kH_{jk}\psi_k$를 이용해 $\lvert\psi_j\rvert^2$를 시간으로 미분하면 답을 알 수 있습니다. 실수인 on-site 항은 상쇄되고, 양옆 site와 연결된 hopping 항만 site $j$의 probability를 바꾸기 때문입니다. 각 state의 occupation까지 반영하면 spin 하나당 particle-number flow는

$$
\begin{gathered}
J^{\mathrm{part}}_{j\to j+1}
=-\frac{2}{\hbar}\operatorname{Im}
\left[H_{j,j+1}C_{j+1,j}\right],\\
\frac{dC_{jj}}{dt}
+J^{\mathrm{part}}_{j\to j+1}
-J^{\mathrm{part}}_{j-1\to j}=0.
\end{gathered}
$$

가 됩니다. $J^{\mathrm{part}}$의 단위는 초당 입자수입니다. 식 (21)의 dimensionless spectral flux $\mathcal J(E)$와 구분해야 합니다. 여기에 $C=\int G^n\,dE/(2\pi)$를 대입하고 $h=2\pi\hbar$를 사용합니다. 두 spin의 기여를 포함하고, 앞에서 정한 electron-flow 방향의 전류로 환산하기 위해 $2e$를 곱하면 식 (26)을 얻습니다.

Hopping이 실수 $-t_0$일 때 real standing wave는 허수부가 0이므로 흐름도 0입니다. 반면 right-moving wave $\psi_j\propto e^{ikja}$, $0<ka<\pi$는 $\sin ka$에 비례하는 양의 흐름을 만듭니다. Diagonal population의 크기만으로는 current를 알 수 없습니다. 이웃 site 사이의 phase 관계가 중요합니다. Site의 전하량이 필요하면 $n_j$에 electron 전하 $-e$를 곱합니다.

<details markdown="1">
<summary>같은 occupation matrix를 operator로 표현하면</summary>

Spin 하나를 지정했을 때 $c_j^\dagger$는 site $j$에 electron을 하나 추가하는 operator이고 $c_j$는 하나 제거하는 operator입니다. Occupation operator는 $\hat n_j=c_j^\dagger c_j$이며, $C_{ij}=\langle c_j^\dagger c_i\rangle$입니다. $\hat n_j$에 Heisenberg equation을 적용해도 같은 continuity equation을 얻습니다. Site $j$와 연결된 hopping 항만 commutator에 기여하기 때문입니다. 이는 같은 관계를 다른 방식으로 유도한 것이며, model에 새로운 가정을 추가한 것은 아닙니다.

</details>

$\eta\to0^+$인 coherent steady state에서는 device 안의 어느 site에도 입자가 계속 쌓이지 않습니다. 따라서 continuity equation의 시간 변화 항은 0이고, 에너지에 대해 적분한 전류는 모든 내부 bond에서 같아야 합니다.

수치 계산에서 $\eta$를 유한하게 두면 device 전체에 약한 absorber가 있는 것처럼 전류가 조금씩 달라질 수 있습니다. Bond마다 전류가 다르면 먼저 $\eta$를 줄여 보세요. 그다음 hopping의 방향과 index, 빠뜨린 source나 sink, 수치 오차를 확인합니다. 지금처럼 에너지 교환이 없는 coherent transport에서는 $\eta\to0^+$일 때 **에너지마다** 전류가 보존됩니다. 모든 bond에 같은 성긴 grid를 쓰면 전류값이 틀려도 서로 일치할 수 있습니다.

식 (26)에 2가 두 번 나옵니다. $2e/h$의 2는 spin이 두 가지라서 붙습니다. 반면 $\mathcal J_j$의 2는 continuity equation에서 hopping 항과 그 Hermitian conjugate를 합칠 때 생깁니다. 한 가지 spin에 대해서만 전류를 구하려면 $2e/h$를 $e/h$로 바꾸고 $\mathcal J_j$는 그대로 두면 됩니다.

### 7.1 $G^n$에서 Landauer 식을 얻는 과정

Bond 하나를 고르고 electron이 오른쪽으로 지나갈 때를 양의 방향으로 둡니다. 식 (21)에서 왼쪽에서 입사한 경우의 spectral flux를 구했습니다. 오른쪽에서 입사하면 방향은 반대지만, 여기서는 reciprocity가 성립하므로 투과 확률은 같습니다. 두 reservoir에서 들어오는 wave는 서로 독립입니다. 그래서 식 (24)에서 두 correlation matrix에 각각 $f_L$과 $f_R$를 곱해 더했습니다. 식 (26)의 bond current는 $G^n$에 대해 선형이므로 flux도 같은 방식으로 더할 수 있습니다.

$$
\begin{aligned}
\mathcal J_L(E)&=+T(E),\\
\mathcal J_R(E)&=-T(E),\\
\mathcal J_{\rm net}(E)
&= f_L\mathcal J_L+f_R\mathcal J_R\\
&= T(E)[f_L(E)-f_R(E)] .
\end{aligned}
$$

이제 식 (26)과 같은 부호로 두 spin의 기여를 더하고 에너지에 대해 적분하면 Landauer 식을 얻습니다.

$$
\begin{gathered}
\Delta f(E)=f_L(E)-f_R(E),\\[2pt]
I=\frac{2e}{h}\int T(E)\,\Delta f(E)\,dE.
\end{gathered}
\tag{27}
$$

평형에서는 transmission이 1이어도 양쪽에서 들어오는 양이 같아 순전류는 0입니다. Hamiltonian은 그대로 두고 두 reservoir의 조건만 맞바꾸면 전류의 방향이 바뀝니다.

<details markdown="1">
<summary>왼쪽 contact에서 계산해도 결과가 같을까요?</summary>

왼쪽 contact에서 device로 들어오는 양에서 같은 contact로 되돌아가는 양을 뺍니다. 두 단자 사이에서 coherent transport가 일어날 때 [terminal current 식](https://arxiv.org/html/2008.01275v2)은 다음과 같습니다.

$$
\begin{aligned}
S_{\rm in}&=\Sigma_L^{\rm in}(A_L+A_R),\\
S_{\rm out}&=\Gamma_L G^n,\\
I_L&=\frac{2e}{h}\int dE\,\mathrm{Tr}
  [S_{\rm in}-S_{\rm out}] .
\end{aligned}
$$

여기에 $\Sigma_L^{\rm in}=\Gamma_L f_L$과 식 (24)를 대입하면 $A_L f_L$이 들어간 두 항이 상쇄됩니다. 남은 항에서 $A_R=G^R\Gamma_R G^A$를 대입하면 6절의 Caroli 식이 나옵니다.

$$
\begin{aligned}
\operatorname{Tr}[S_{\rm in}-S_{\rm out}]
&=(f_L-f_R)\operatorname{Tr}[\Gamma_L A_R]\\
&=(f_L-f_R)T(E).
\end{aligned}
$$

</details>

Notebook의 energy grid에는 eV를 쓰지만 $h$는 joule·second 단위입니다. 따라서 실제 수치 계산의 prefactor에는

$$
\begin{gathered}
\frac{2e}{h}J_{\mathrm{per\,eV}},\\[2pt]
J_{\mathrm{per\,eV}}=1.602176634\times10^{-19}\ \mathrm{J/eV}
\end{gathered}
$$

가 들어갑니다. 여기서 $e>0$는 elementary charge의 크기입니다. Notebook에서는 $f_L>f_R$일 때 왼쪽에서 오른쪽으로 향하는 **electron 흐름**을 양의 $I$로 정했습니다. Electron의 전하가 $-e$이므로 conventional current는 electron이 이동하는 방향과 반대입니다.

계수 $1/h$는 어디서 나왔을까요? 이상적인 lead에서 길이 $L$인 구간을 잡고, state 수를 셀 때만 periodic boundary condition을 적용합니다. 실제 device의 양 끝을 이어 붙인다는 뜻은 아닙니다. 이때 허용되는 wavevector의 간격은 $2\pi/L$입니다. 한 가지 spin에 대해 오른쪽으로 진행하는 branch만 세면, 폭이 $dk$인 구간에 $(L/2\pi)\,dk$개의 state가 있습니다.

정규화한 plane wave 하나의 단위 길이당 확률은 어디서나 $1/L$입니다. 따라서 이 state에 전자가 있으면 한 단면을 지나는 particle flux는 $v/L$입니다. 단위 에너지당 state 수에 이 값을 곱하면

$$
\frac{L}{2\pi}\frac{dk}{dE}\frac{v}{L}
=\frac{1}{2\pi\hbar}=\frac1h
$$

를 얻습니다. 여기서 $v=(1/\hbar)dE/dk$를 사용했습니다. 느린 mode일수록 DOS는 크지만 단면을 통과하는 rate는 작아서, 두 효과가 정확히 상쇄됩니다. 이 incident flux에 transmission을 곱하고 반대쪽 reservoir의 기여를 뺍니다. 여기에 두 spin과 전하의 크기를 반영하면 prefactor $2e/h$가 나옵니다.

같은 수의 electron이 입사할 때 반사가 줄어들면 반대편으로 통과하는 electron은 늘어납니다. 저항이 오직 반사 때문에 생긴다면, 반사가 전혀 없는 도선의 저항은 0일 것 같습니다. 그런데 우리가 조절하는 건 두 reservoir 사이의 전압입니다. 전압을 조금 올리면 한쪽에서 1초 동안 들어오는 electron 수가 반대쪽보다 얼마나 많아질까요?

모든 electron이 통과해도 양쪽에서 같은 수만큼 들어오면 순전류는 0입니다. 전압을 조금 걸었을 때 두 reservoir의 occupation에 눈에 띄는 차이가 생기는 곳은 Fermi level 부근뿐입니다. 이 에너지 구간에서 한 방향으로 얼마나 더 많은 electron이 지나갈 수 있는지는 바로 위에서 구한 단위 에너지당 flux로 계산할 수 있습니다.

**Conductance**는 작은 voltage 변화에 대한 current 변화의 비율 $\mathcal G=dI/dV$입니다. Transmission probability인 $T$와는 다른 양입니다. 두 reservoir의 온도가 같고 electrochemical potential 차이 $\Delta\mu=e\,\Delta V$가 작으면 Fermi function의 차이는

$$
f_L(E)-f_R(E)
\simeq-\frac{\partial f}{\partial E}\,\Delta\mu
$$

로 선형화됩니다. Zero temperature에서는 $f$가 equilibrium Fermi energy $E_F=\mu$에서 바뀌는 step function이므로, $-\partial f/\partial E$가 $\delta(E-E_F)$가 됩니다. Delta function의 면적은 1이며, 적분하면 함수의 $E_F$에서의 값만 남습니다. 따라서 식 (27)을 선형화하면

$$
\mathcal G
=\left.\frac{dI}{dV}\right\rvert_{V=0}
=\frac{2e^2}{h}T(E_F)
$$

를 얻습니다. $E_F$가 band 내부에 있는 matched wire에서는 $T(E_F)=1$이므로

$$
\begin{gathered}
\mathcal G_0=\frac{2e^2}{h}=77.4809\ \mu\mathrm{S},\\[2pt]
R_0=12.9064\ \mathrm{k}\Omega
\end{gathered}
$$

입니다. $R_0$는 $\mathcal G_0$의 역수이며 contact까지 포함한 two-terminal resistance입니다. Electron이 반사 없이 통과하는 device 내부에 dissipative collision이 있다는 뜻은 아닙니다. Conductance quantum은 occupation 차이와 mode flux에서 나옵니다. 계산한 transmission을 임의의 상수로 나누어 맞춘 값이 아닙니다.

---

## 8. 예제 A: Hamiltonian은 그대로 두고 reservoir occupation만 바꾸기

Matched wire와 double barrier 모두 특정 에너지에서는 거의 100%의 transmission을 보일 수 있습니다. 차이는 그 범위입니다. Matched wire에서는 band 전체에 걸쳐 잘 통과하지만 double barrier에서는 resonance 부근에서만 잘 통과합니다. Peak 하나가 bias window 안에 들어올 때 전류가 얼마나 흐르는지 계산해 봅시다.

100개 site로 이루어진 device에 높이 $0.40\ \mathrm{eV}$, 두께 3 site인 barrier가 두 개 있고, 그 사이의 well은 16개 site로 이루어져 있습니다. Device Hamiltonian과 두 lead band, retarded self-energy는 고정하고 $\mu_L$과 $\mu_R$만 하나의 resonance 양쪽에 둡니다. Reservoir의 chemical potential만 바꾸므로 available spectrum은 그대로지만 occupation과 전류는 달라집니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-08-example-a-double-barrier.svg" alt="spectrum을 고정한 resonant-tunneling 예제의 이중 barrier potential energy 분포" width="2160" height="800">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-08-example-a-double-barrier-mobile.svg" alt="spectrum을 고정한 resonant-tunneling 예제의 이중 barrier potential energy 분포" width="1000" height="1100">
</div>

*그림 8.* 그림의 선은 potential energy $U_j$이며 $H_{jj}$ 자체가 아닙니다. Hamiltonian의 diagonal element는 $2t_0+U_j$입니다. 양쪽 끝의 contact self-energy가 open boundary condition을 구현하므로 device 안에 임의의 complex potential을 더할 필요가 없습니다.

### 8.1 닫힌 well의 bound level이 resonance가 되는 과정

두 barrier의 높이가 무한하면 well 안에는 discrete bound levels가 생깁니다. Barrier가 유한하면 각 mode의 wavefunction이 barrier 바깥까지 이어지고, 그 결과 양쪽 lead continuum과 결합합니다.

이웃한 peak와 충분히 떨어진 resonance $r$의 mode를 $\lvert\phi_r\rangle$라고 두겠습니다. Device 영역에서 norm이 1이 되도록 이 mode를 정규화합니다. 주로 well 안에 분포하지만, 유한한 barrier를 지나 contact 끝점까지 tail이 이어집니다. Contact self-energy가 resonance width에 해당하는 에너지 구간에서 천천히 변한다면, contact별 partial broadening은

$$
\Gamma_{\alpha,r}\simeq
\langle\phi_r\rvert\Gamma_\alpha(E_r)\lvert\phi_r\rangle,
\qquad \alpha=L,R
$$

로 근사할 수 있습니다. 같은 isolated-resonance approximation을 적용하면, device Green's function을 complex energy로 analytic continuation했을 때의 pole은 대략

$$
\mathcal E_r\simeq E_r-\frac{i}{2}\Gamma_r,
\qquad
\Gamma_r\simeq\Gamma_{L,r}+\Gamma_{R,r}
$$

가 됩니다. $E_r$는 contact self-energy의 실수부까지 반영한 resonance energy입니다. 이 complex pole은 device와 lead를 모두 포함한 Hermitian Hamiltonian의 eigenvalue가 아닙니다. 전체 Hamiltonian의 eigenvalue는 여전히 실수입니다. Complex pole은 device 영역에 투영한 Green's function의 analytic continuation에서 나타나는 singularity입니다.

self-energy가 resonance 부근에서 빠르게 변하거나 여러 resonance가 겹치면 이 단순한 projection approximation은 더 이상 정확하지 않습니다.

서로 잘 분리된 resonance 하나의 근방에서는 transmission이 Breit-Wigner form

$$
T(E)\approx
\frac{\Gamma_{L,r}\Gamma_{R,r}}
{(E-E_r)^2+(\Gamma_r/2)^2}
\tag{28}
$$

으로 근사됩니다. Green's function에서 mode 하나만 남기면

$$
G^R(E)\simeq
\frac{\lvert\phi_r\rangle\langle\phi_r\rvert}
{E-E_r+i\Gamma_r/2}
$$

가 됩니다. 이를 Caroli trace에 대입하면 분자의 contact projection이 각각 $\Gamma_{L,r}$와 $\Gamma_{R,r}$가 되어 식 (28)을 얻습니다. 이 근사를 적용하려면 인접한 resonance와 nonresonant transmission background의 기여를 무시할 수 있어야 합니다.

Resonance 중심에서의 transmission은

$$
T(E_r)=
\frac{4\Gamma_{L,r}\Gamma_{R,r}}
{(\Gamma_{L,r}+\Gamma_{R,r})^2}
$$

입니다. 좌우 coupling이 같으면 $T(E_r)=1$이 될 수 있습니다. $E_r\approx0.141\ \mathrm{eV}$에서 barrier가 하나뿐이라면 transmission은 약 0.07에 불과합니다. 그런데 같은 barrier를 하나 더 두면 오히려 거의 모든 전자가 통과할 수 있습니다. Resonance에서는 well 안에서 여러 번 반사된 뒤 오른쪽으로 빠져나오는 wave들이 같은 phase로 겹치기 때문입니다. Fabry-Pérot cavity에서 빛이 여러 번 반사되며 resonance를 만드는 원리와 같습니다.

Electron이 이 mode에 남아 있을 확률이 감소하는 시간 척도를 lifetime이라고 합니다. 같은 근사에서 lifetime은

$$
t_{\mathrm{life},r}\simeq\frac{\hbar}{\Gamma_r}
$$

입니다. $\Gamma_r$는 energy linewidth이며, escape rate는 $\Gamma_r/\hbar$입니다. Lifetime은 $t_{\mathrm{life},r}$로 쓰며, contact coupling matrix $\tau$와 구별합니다. Peak 높이의 절반에서 잰 전체 energy 폭을 **full width at half maximum(FWHM)**이라고 합니다.

Amplitude와 probability의 decay rate가 두 배 차이 나는 이유는 time evolution에서 확인할 수 있습니다.

$$
\begin{gathered}
e^{-i(E_r-i\Gamma_r/2)t/\hbar}
\\
=e^{-iE_rt/\hbar}e^{-\Gamma_rt/(2\hbar)}
\end{gathered}
$$

이 amplitude의 절댓값을 제곱하면 **probability**는 $e^{-\Gamma_rt/\hbar}$로 감소합니다. 같은 Lorentzian 근사에서 half-height point는 $E_r\pm\Gamma_r/2$이므로 FWHM은 $\Gamma_r$입니다. 좌우 coupling이 대칭이면 coupling이 약해져도 resonance peak의 높이는 1을 유지할 수 있습니다. 하지만 폭과 적분 면적은 줄어듭니다. 따라서 transmission peak가 높다고 해서 전류까지 큰 것은 아닙니다.

위 계산기에서 resonance peak를 찾고 위치를 정밀하게 계산한 결과는 다음과 같습니다.

$$
\begin{aligned}
E_r\approx{}&0.01613,\ 0.06387,\ 0.14131,\\
            &0.24526,\ 0.37135,\ 0.51460\ \mathrm{eV}
\end{aligned}
$$

이 값은 격자 간격을 $a=1\ \mathrm{nm}$로 고정해 구했습니다. Barrier와 well의 실제 폭은 그대로 두고 $a$를 $0.25\ \mathrm{nm}$로 바꾸면 첫 resonance의 FWHM은 약 $61.3$에서 $49.5\ \mu\mathrm{eV}$로 줄고, 여섯 번째 resonance는 $0.515$에서 $0.548\ \mathrm{eV}$로 이동합니다. 8.2절에서 energy grid와 $\eta$를 바꾸는 검사는 이 공간 이산화 오차를 측정하지 않습니다.

이 목록은 위 계산기의 refinement로 확인한 $0.001$-$0.600\ \mathrm{eV}$ 구간의 resonance입니다. 원래 notebook의 peak 검출 목록에서는 $0.01613\ \mathrm{eV}$ 부근의 좁은 첫 resonance를 놓쳤습니다. 여기서는 $0.14131\ \mathrm{eV}$ 부근의 resonance를 택해

$$
\begin{gathered}
E_{\mathrm{res}}=0.1413\ \mathrm{eV},\\
\mu_L=0.201\ \mathrm{eV},\\
\mu_R=0.081\ \mathrm{eV},\\
k_BT=0.005\ \mathrm{eV}=5\ \mathrm{meV}
\end{gathered}
$$

로 둡니다. 표시한 에너지는 반올림한 값이며, 실제 계산에서는 refinement로 구한 $E_{\mathrm{res}}=0.14131276097\ \mathrm{eV}$와 $\mu_L=E_{\mathrm{res}}+0.06\ \mathrm{eV}$, $\mu_R=E_{\mathrm{res}}-0.06\ \mathrm{eV}$를 사용합니다. $k_BT=5\ \mathrm{meV}$는 약 $58\ \mathrm{K}$에 해당합니다.

<div id="82-available-spectrum과-실제-occupation" style="scroll-margin-top: 5rem" aria-hidden="true"></div>

### 8.2 Available spectrum 중 실제로 채워지는 부분

두 partial spectral function을 well 영역 $W$에 투영하면

$$
\begin{gathered}
\rho_{W,L}(E)=\frac{1}{2\pi}\sum_{j\in W}[A_L(E)]_{jj},\\[2pt]
\rho_{W,R}(E)=\frac{1}{2\pi}\sum_{j\in W}[A_R(E)]_{jj}
\end{gathered}
$$

를 얻습니다. $\rho_{W,L}$과 $\rho_{W,R}$은 각각 왼쪽과 오른쪽 contact에서 입사한 state가 well 안에 갖는 **available spectral weight**입니다. 각 항에 해당 reservoir의 Fermi function을 곱하면 실제 occupied spectrum은 다음과 같습니다.

$$
f_L\rho_{W,L}+f_R\rho_{W,R}
$$

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-09-example-a-spectral-bookkeeping.svg" alt="contact별로 나눈 available well spectrum과 실제 occupied well spectrum" width="1944" height="1301">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-09-example-a-spectral-bookkeeping-mobile.svg" alt="contact별로 나눈 available well spectrum과 실제 occupied well spectrum" width="919" height="2270">
</div>

*그림 9.* 양쪽 contact 모두 같은 resonance에 state를 공급할 수 있습니다. 이 예제에서 chemical potential을 바꾸어도 resonance의 모양은 변하지 않습니다. 달라지는 것은 두 reservoir가 그 resonance를 채우는 비율이며, 두 기여를 합한 결과가 $G^n=A_Lf_L+A_Rf_R$입니다. 세로축은 spin 하나당 spectral density이며, occupied spectrum을 적분한 뒤 spin degeneracy 2를 곱하면 well의 전체 occupation이 됩니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-10-example-a-transport-summary.svg" alt="고정 spectrum resonant-tunneling 예제의 transmission, LDOS, contact별 occupation, spectral current" width="1944" height="2183">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-10-example-a-transport-summary-mobile.svg" alt="고정 spectrum resonant-tunneling 예제의 transmission, LDOS, contact별 occupation, spectral current" width="906" height="4221">
</div>

*그림 10.* (a)에는 가장 낮은 에너지의 좁은 resonance까지 확인할 수 있도록 세밀하게 계산한 transmission spectrum과 주요 occupation window를 표시했습니다. (b)의 LDOS에서는 well 안에 주로 분포하는 quasi-bound mode를 확인할 수 있습니다. (c)는 에너지에 대해 적분한 site occupation을 두 contact의 기여로 나눈 결과입니다. (d)에서 전류를 정하는 양은 transmission peak의 높이가 아니라 $dI/dE$를 적분한 **면적**입니다. (c)와 (d)는 아래의 resonance-local grid와 같은 적분 설정으로 다시 계산했습니다.

그림 8의 구조는 그대로 두고 두 chemical potential만 바꿔 보세요. Slider의 기준점은 세 번째 peak의 에너지 $E_3$입니다. **같은 chemical potential**을 누르면 transmission peak는 남아 있지만 두 Fermi 곡선이 겹치면서 전류는 모든 에너지에서 0이 됩니다.

**예제 A**를 눌러 처음 상태로 돌아간 뒤 **두 contact 교환**을 눌러 보세요. 두 contact의 chemical potential만 맞바꾸므로 transmission은 그대로입니다. 두 Fermi 곡선은 서로 자리를 바꾸고, 전류 그래프는 0을 기준으로 위아래가 뒤집힙니다. **세 번째 peak 아래**를 누르면 양쪽 chemical potential이 모두 세 번째 peak보다 낮아져 이 peak가 전류에 기여하는 양이 크게 줄어듭니다.

{% include interactive/article-lab.html id="negf-window" %}

이 면적을 정확히 적분하려면 좁은 resonance 부근에 energy point를 충분히 촘촘하게 배치해야 합니다. Uniform grid에서는 linewidth보다 점 사이의 간격이 크면 peak 자체를 건너뛸 수 있습니다. 반대로 점 하나가 peak 꼭대기에 걸리면 넓은 구간에 그 높이를 적용해 면적을 과대평가할 수 있습니다. 1차원 band edge처럼 적분값은 유한하지만 함수가 급격히 변하는 구간도 충분히 세분화해야 합니다.

<details markdown="1">
<summary>좁은 resonance를 정확히 적분하는 energy grid와 코드</summary>

원래 notebook에서는 emitter band edge 근처에 geometric grid를 두고, 여기에 occupation이 있는 에너지 구간의 linear grid를 합칩니다. 하지만 peak의 위치를 정밀하게 찾는 것과 peak의 면적을 정확히 적분하는 것은 별개의 문제입니다. 첫 resonance의 FWHM은 약 $61.3\ \mu\mathrm{eV}$인데, 기존 3,000-point linear grid의 간격은 약 $83.5\ \mu\mathrm{eV}$입니다. 이 grid로는 well occupation이 수렴하지 않습니다.

아래 재계산에서는 전체 구간의 grid에 각 resonance의 linewidth를 기준으로 한 local grid를 추가합니다. 각 peak의 양쪽 $20\,\mathrm{FWHM}$ 범위에 점을 더 놓고, 그 안의 간격은 $\mathrm{FWHM}/(100r)$로 정합니다. Fermi tail도 포함하도록 적분 상한을 $E_{\max}=\mu_L+18k_BT$까지 늘립니다. 수렴 검증에서는 grid 해상도를 정하는 $r$, 적분 상한, 수치적 $\eta$를 각각 바꾸어 봅니다.

간격이 일정하지 않은 grid $E_0<\cdots<E_{M-1}$에서 trapezoidal rule을 $\int dE\,F(E)\simeq\sum_iw_iF(E_i)$로 쓰면 각 점의 weight는

$$
\begin{gathered}
w_0=\frac{E_1-E_0}{2},\\[2pt]
w_i=\frac{E_{i+1}-E_{i-1}}{2},\\[2pt]
w_{M-1}=\frac{E_{M-1}-E_{M-2}}{2}
\end{gathered}
$$

로 정해집니다. 점 사이의 간격이 다르므로 각 함수값을 단순히 더해서는 안 됩니다. 코드에서 $w_i$를 곱하면 각 점이 대표하는 에너지 구간의 폭이 적분에 반영됩니다.

```python
E_res = 0.141312760965677
mu_L, mu_R, kT = E_res + 0.06, E_res - 0.06, 0.005

# (peak center, FWHM), eV 단위. 적분 구간 안의 네 resonance를 모두 분해한다.
peak_data = [
    (0.016126494083, 6.12837580566e-5),
    (0.063869428566, 5.35092219254e-4),
    (0.141312760935, 2.09218053569e-3),
    (0.245260414529, 6.10631008345e-3),
]
r = 16                       # r=8과 비교해 적분값의 수렴을 확인
E_max = mu_L + 18 * kT        # occupation window 밖의 Fermi tail도 포함
parts = [
    np.geomspace(1e-10, 1e-3, 400 * r, endpoint=False),
    np.linspace(1e-3, E_max, 3000 * r + 1),
]
for center, width in peak_data:
    local = center + width * np.linspace(-20, 20, 4000 * r + 1)
    parts += [local[(local > 1e-10) & (local < E_max)], np.array([center])]
E = np.unique(np.concatenate(parts))

# 비균일 grid의 각 점이 대표하는 에너지 구간을 weight에 반영한다.
w = np.empty_like(E)
w[0], w[-1] = 0.5 * (E[1] - E[0]), 0.5 * (E[-1] - E[-2])
w[1:-1] = 0.5 * (E[2:] - E[:-2])

# 각 에너지에서 Gn을 구하는 기존 loop 안의 density 누적 항:
n_per_spin += w[iE] * np.diag(Gn).real / (2.0 * np.pi)

# loop가 끝난 뒤: T_E는 같은 E grid에서 계산한 transmission 배열이다.
n_site = 2.0 * n_per_spin                 # spin degeneracy는 한 번만 적용
f_L_E = 1.0 / (1.0 + np.exp((E - mu_L) / kT))
f_R_E = 1.0 / (1.0 + np.exp((E - mu_R) / kT))
I = current_prefactor_A_per_eV * np.sum(w * T_E * (f_L_E - f_R_E))
```

`current_prefactor_A_per_eV`에는 spin factor와 eV-joule 변환 계수가 이미 포함되어 있으므로 2를 다시 곱하면 안 됩니다. density, bond current, terminal current에는 모두 같은 energy grid와 quadrature weight를 사용합니다. 그래야 서로 다른 적분 규칙 때문에 생긴 차이를 물리적 불일치로 오해하지 않습니다.

</details>

$\eta=10^{-9}\ \mathrm{eV}$에서 이 grid로 다시 계산한 Landauer current는

$$
I_{\mathrm{Landauer}}\approx263.0911\ \mathrm{nA}
$$

입니다. 평균 bond current는 $263.0919\ \mathrm{nA}$, bond 사이의 상대 편차는 $5.30\times10^{-5}$입니다. Occupied well spectrum을 적분하거나 well site의 occupation을 더해 구한 평균 electron 수는 모두 **약 $4.87203$**이며, 두 계산의 차이는 electron $10^{-14}$개보다 작습니다. 원래의 coarse grid에서 얻은 평균 electron 수 약 $4.88246$은 적분이 수렴하기 전의 값입니다. 전류가 기존 값보다 조금 커진 것은 적분 상한을 $\mu_L+10k_BT$에서 $\mu_L+18k_BT$로 늘려 남아 있던 Fermi tail까지 포함했기 때문입니다.

같은 grid에서 두 계산이 일치해도 grid를 더 촘촘히 잡으면 결과가 달라질 수 있습니다. $r=8$에서 $16$으로 늘리면 well occupation은 electron $3.88\times10^{-7}$개만큼 변합니다. 적분 상한을 $\mu_L+18k_BT$에서 $\mu_L+22k_BT$로 늘렸을 때의 변화는 electron $1.82\times10^{-8}$개입니다. 두 경우 모두 Landauer current의 변화는 $10^{-7}\ \mathrm{nA}$보다 작습니다.

수치적으로 넣은 $\eta$의 영향도 따로 확인할 수 있습니다. 같은 refined grid에서 $\eta\to0^+$ 극한을 취하면 well occupation은 electron 약 $4.87211$개, current는 약 $263.0914\ \mathrm{nA}$로 수렴합니다. 두 방식으로 구한 bond current와 Landauer current는 수치 정밀도 안에서 일치합니다. 유한한 $\eta$에서 남았던 작은 차이는 앞서 설명한 수치적 absorption 때문입니다.

예제 A에서는 $H_D$와 두 lead의 retarded self-energy를 고정했기 때문에 $G^R$도 그대로였습니다. Transmission이 정해진 상태에서 순전류에 영향을 주는 것은 $f_L$과 $f_R$의 차이였습니다. 온도와 $\mu_L$을 고정하고 $\mu_R$만 낮춰 봅시다. 어느 에너지에서든 $f_L-f_R$은 커지거나 그대로입니다. $T(E)$는 음수가 아니므로 transmission이 그대로라면 이렇게 bias window를 넓힐 때 전류가 줄어들 수는 없습니다.

그런데 전압을 걸면 well 안의 potential도 달라질 수 있습니다. Bias window가 넓어지는 동안 resonance도 움직인다면 전류는 어떻게 달라질까요?

---

## 9. 예제 B: bias에 따라 움직이는 resonance와 NDR

Bias를 주면 두 reservoir의 occupation뿐 아니라 device의 potential energy와 contact band도 달라질 수 있습니다. 예제 B에서는 electrostatic potential $\phi$가 device를 따라 선형으로 변한다고 가정합니다. 그에 따른 electron potential energy $U=-e\phi$를 Hamiltonian에 직접 넣습니다. 이 profile은 Poisson equation을 self-consistent하게 풀어 얻은 결과가 아닙니다.

이 예제의 양의 bias에서는 왼쪽 contact가 주로 electron을 공급하므로 **emitter**, 오른쪽 contact는 **collector**라고 부릅니다. Contact의 역할을 구분하는 이름이며 device 안에 새로운 영역을 추가한 것은 아닙니다.

이번에는 90개 site 중 높이 $0.45\ \mathrm{eV}$, 두께 3 site인 두 barrier 사이에 8개 site로 이루어진 well을 두었습니다.

Zero bias에서 확인되는 resonance energy는 다음과 같습니다.

$$
E_r(0)\approx0.0504,\ 0.1946,\ 0.4109\ \mathrm{eV}
$$

Operating point는 다음과 같이 정했습니다.

$$
\begin{aligned}
E_F&=E_1(0)-0.015\ \mathrm{eV}\\[2pt]
&=0.0354\ \mathrm{eV},\\[2pt]
k_BT&=0.003\ \mathrm{eV}\\[2pt]
T&\approx35\ \mathrm{K}.
\end{aligned}
$$

가장 낮은 resonance는 처음에 emitter Fermi level보다 $15\ \mathrm{meV}$ 높습니다. 이 온도에서는 emitter에서 그 에너지에 해당하는 state가 대부분 비어 있습니다. Resonance가 Fermi level 아래로 내려오면 해당 state의 occupation이 커져 더 많은 electron이 입사할 수 있습니다. 하지만 더 내려가면 emitter의 band 아래쪽 끝에 가까워집니다. 그보다 낮은 에너지에서는 emitter에서 들어올 수 있는 propagating state 자체가 없습니다.

이 bias profile을 코드의 배열로 만들 때에는 앞의 endpoint 식에서 쓴 $1,\ldots,N$ 대신 Python의 zero-based site 번호 $j=0,\ldots,N-1$을 사용합니다. 왼쪽 끝에는 추가 potential energy가 없고 오른쪽 끝은 $-eV$만큼 내려갑니다. 선형 profile은

$$
U_j^{\mathrm{bias}}(V)
=-eV\frac{j}{N-1}
$$

로 둡니다. 배열의 에너지 단위가 eV이면 코드에 들어가는 수치는

$$
U_j^{\mathrm{bias}}[\mathrm{eV}]
=-V[\mathrm{V}]\frac{j}{N-1}
\tag{29}
$$

입니다. $e\times1\ \mathrm{V}=1\ \mathrm{eV}$이므로 eV 단위 배열에 SI 단위의 기본전하를 다시 곱하면 안 됩니다. 물리적인 관계는 $\varepsilon_R(V)=\varepsilon_L-eV$, $\mu_R(V)=E_F-eV$입니다. 에너지를 eV로, bias를 volt의 수치로 쓰면

$$
\begin{gathered}
\varepsilon_R[\mathrm{eV}]=\varepsilon_L[\mathrm{eV}]-V[\mathrm{V}],\\
\mu_R[\mathrm{eV}]=E_F[\mathrm{eV}]-V[\mathrm{V}],\\
\mu_L[\mathrm{eV}]=E_F[\mathrm{eV}]
\end{gathered}
\tag{30}
$$

가 됩니다. $\mu_R$과 오른쪽 lead의 band edge가 같은 양만큼 내려가므로 둘 사이의 에너지 차이는 변하지 않습니다. Bias를 두 번 적용한 것이 아닙니다. $\varepsilon_R$은 collector band의 에너지 범위를 정하고, $\mu_R$은 그 band를 어디까지 채울지 정합니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-11-example-b-bias-profile.svg" alt="zero bias와 finite bias에서의 이중 barrier potential energy 분포와 이동한 contact 기준" width="1944" height="832">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-11-example-b-bias-profile-mobile.svg" alt="zero bias와 finite bias에서의 이중 barrier potential energy 분포와 이동한 contact 기준" width="900" height="1139">
</div>

*그림 11.* 그림의 선형 경사는 계산에 직접 넣은 bias profile입니다. 여기서는 Poisson equation을 따로 풀지 않았습니다. 이 profile에 따라 well과 barrier의 potential energy에 선형 경사가 생기고, collector의 에너지 기준도 내려갑니다.

<div id="91-삼중대각-구조를-이용한-on-계산" style="scroll-margin-top: 5rem" aria-hidden="true"></div>

### 9.1 Tridiagonal matrix를 이용한 $O(N)$ 계산

$T(E,V)$ map을 만들려면 여러 energy와 bias에서 Green's function을 반복해서 계산해야 합니다. 매번 dense matrix의 역행렬 전체를 구하면 모든 site 쌍에 대한 응답을 계산하므로 $O(N^3)$의 연산이 필요합니다. 하지만 양 끝에만 contact를 연결한 경우 식 (19)에 필요한 값은 $G^R_{1N}$ 하나뿐입니다. 이때 행렬

$$
\begin{aligned}
\mathcal A(E,V)&=(E+i0^+)I-H_D(V)\\[2pt]
&\quad-\Sigma_L^R-\Sigma_R^R.
\end{aligned}
$$

는 tridiagonal matrix입니다. 역행렬에 마지막 site만 1이고 나머지는 0인 벡터 $\mathbf e_N$을 곱하면 마지막 열만 얻습니다. 따라서 역행렬을 직접 구하는 대신

$$
\mathcal A\mathbf x=\mathbf e_N
$$

을 풀면 $x_1=G^R_{1N}$입니다. 따라서 tridiagonal solver를 사용하면 각 $(E,V)$ 조합의 계산량을 $O(N)$으로 줄일 수 있습니다.

<details markdown="1">
<summary>코드: tridiagonal linear system으로 endpoint transmission 구하기</summary>

```python
from scipy.linalg import solve_banded

def transmission_fast(E, N, t0, U, eps_L, eps_R, eta=1e-9):
    sigma_L = lead_self_energy_scalar(E, t0, eps_L, eta)
    sigma_R = lead_self_energy_scalar(E, t0, eps_R, eta)

    diag = ((E + 1j * eta) - (2.0 * t0 + U)).astype(complex)
    diag[0]  -= sigma_L
    diag[-1] -= sigma_R

    # H의 비대각이 -t0이므로 A의 비대각은 +t0이다.
    ab = np.zeros((3, N), dtype=complex)
    ab[0, 1:] = t0
    ab[1, :] = diag
    ab[2, :-1] = t0

    rhs = np.zeros(N, dtype=complex)
    rhs[-1] = 1.0
    last_column = solve_banded((1, 1), ab, rhs)

    gamma_L = -2.0 * sigma_L.imag
    gamma_R = -2.0 * sigma_R.imag
    return (gamma_L * gamma_R * abs(last_column[0])**2).real
```

</details>

$E=0.09\ \mathrm{eV}$에서 이 방법과 전체 dense matrix를 사용해 구한 transmission의 차이는 $4.61\times10^{-19}$입니다.

### 9.2 bias를 높였는데 current가 줄어드는 이유

각 bias의 current는 Landauer 식

$$
\begin{gathered}
\Delta f=f_L(E)-f_R(E),\\[2pt]
I(V)=\frac{2e}{h}\int T(E,V)\,\Delta f\,dE.
\end{gathered}
\tag{31}
$$

으로 계산합니다. 전압을 올릴 때 달라지는 것부터 구분해 보겠습니다. 우선 $T$를 고정한 채 두 reservoir의 occupation만 바꾼다고 가정합니다. $V$를 높여도 $f_L$과 온도는 그대로이고 $\mu_R$은 낮아집니다. 따라서 어느 에너지에서든 $f_R$은 줄거나 그대로입니다. $T\ge0$이므로 이 효과만으로는 전류가 줄어들 수 없습니다.

실제로는 전압을 올리면 device 안의 potential과 collector의 band도 달라집니다. 두 효과를 따로 보려면 적분 안의 곱을 전압에 대해 미분하면 됩니다.

$$
\begin{aligned}
\frac{dI}{dV} &= S_{\rm occ}+S_T,\\
S_{\rm occ}&=\frac{2e}{h}\int dE\,T\,\partial_V(f_L-f_R),\\
S_T&=\frac{2e}{h}\int dE\,(\partial_V T)(f_L-f_R).
\end{aligned}
$$

그림 12(b)의 점선은 각 bias의 transmission을 사용해 구한 occupation 항 $S_{\rm occ}$입니다. 다른 device의 전류를 미분한 곡선이 아닙니다. Occupation 항은 음수가 되지 않습니다. Transmission 변화로 전류가 줄어드는 효과가 이 증가분을 넘을 때에만 전체 기울기가 음수가 됩니다. 상수 prefactor를 빼면 전류 적분에 들어가는 양은

$$
\begin{gathered}
\text{current integrand}\\[2pt]
=T(E,V)\,[f_L(E)-f_R(E)].
\end{gathered}
$$

입니다. Current는 이 함수의 특정 에너지에서의 값이 아니라 에너지에 대해 적분한 면적으로 정해집니다. Lead $\alpha$의 propagating band bottom을 $E_{c,\alpha}=\varepsilon_\alpha-2t_0$로 씁니다. On-site matrix element $\varepsilon_\alpha$와 달리, 이 값은 해당 lead에 propagating mode가 존재할 수 있는 최저 에너지입니다. Zero temperature이고 $\mu_L\ge\mu_R$인 $\eta\to0^+$ 극한에서, 전류에 기여하려면 에너지가 다음 세 구간에 모두 속해야 합니다.

$$
\begin{gathered}
[\mu_R,\mu_L]\\[2pt]
\cap [E_{c,L},E_{c,L}+4t_0]\\[2pt]
\cap [E_{c,R},E_{c,R}+4t_0]
\end{gathered}
$$

첫 번째는 두 reservoir 사이의 occupation window이고, 나머지 두 구간은 각 contact의 propagating band입니다. Zero temperature에서는 이 교집합 밖의 에너지에서 current integrand가 0입니다. Peak 중심이 교집합 밖에 있더라도 tail 일부가 교집합 안에 있으면 그 부분은 전류에 기여할 수 있습니다. 온도가 0보다 높으면 occupation은 window의 경계에서 완만하게 바뀌지만, 양쪽 lead에 propagating state가 있어야 한다는 조건은 그대로입니다.

세 구간을 따로 표시하면 current가 줄어든 원인도 구분할 수 있습니다. Resonance가 occupation window를 벗어났는지, emitter band 또는 collector band와 겹치지 않는지를 각각 확인하면 됩니다.

가장 낮은 resonance가 occupation window 안에 있고, 같은 에너지의 propagating state가 emitter에도 있으면 current가 커질 수 있습니다. Bias를 더 높이면 resonance가 전류에 기여할 수 있는 구간에서 벗어납니다. 또한 resonance가 고정된 emitter band edge에 가까워지면 contact broadening이 작아져 injection도 약해집니다. 이 예제에서는 $E_{c,L}=0$이므로 band edge 근처에서

$$
\gamma_L(E)\simeq2\sqrt{t_0E}
$$

처럼 $\gamma_L$이 작아집니다. Emitter band의 아래쪽 끝이 0이 아니면 $E$ 대신 $E-E_{c,L}$를 씁니다. 따라서 resonance가 band 아래로 완전히 내려가기 전부터 injection이 약해질 수 있습니다. Occupation window는 넓어졌는데도 $T(E,V)[f_L-f_R]$의 적분값은 오히려 감소하는 것입니다.

Current가 감소하는 bias 구간에서는

$$
\frac{dI}{dV}<0
$$

이고, 이를 negative differential resistance (NDR)라고 합니다. NDR은 $I/V$가 음수라는 뜻이 아니라 differential conductance $dI/dV$가 음수라는 뜻입니다.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-12-example-b-ndr-summary.svg" alt="NDR 예제의 전류-전압 곡선, differential conductance, resonance-transmission map, peak와 valley의 spectral current" width="1944" height="3050">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-12-example-b-ndr-summary-mobile.svg" alt="NDR 예제의 전류-전압 곡선, differential conductance, resonance-transmission map, peak와 valley의 spectral current" width="928" height="5031">
</div>

*그림 12.* (a) $0.085\ \mathrm{V}$의 첫 전류 peak와 $0.149\ \mathrm{V}$의 valley로 첫 구간의 peak-to-valley current ratio(PVCR)를 구합니다. (b) Occupation 항은 음수가 아니지만 전체 기울기는 음수가 됩니다. (c) 첫 transmission ridge가 고정된 emitter band edge에 가까워집니다. (d) 두 곡선을 같은 축에 그렸으며, 색을 채운 면적이 peak와 valley의 전류입니다. (e) 약 $0.4\ \mathrm{V}$ 부근의 NDR은 다른 resonance에서 생깁니다.

아래에 명시한 energy, voltage grid에서 첫 번째 peak와 그 뒤 valley의 값은

$$
\begin{gathered}
I_{\mathrm{peak}}=57.3122\ \mathrm{nA},\\[2pt]
I_{\mathrm{valley}}=0.6519\ \mathrm{nA},\\[2pt]
\mathrm{PVCR}
=\frac{I_{\mathrm{peak}}}{I_{\mathrm{valley}}}
=87.92
\end{gathered}
$$

입니다. 이 값은 아래의 촘촘한 integration grid에서 직접 계산했습니다. 반면 heatmap은 resonance ridge가 이동하는 모습을 보여 주기 위해 비교적 성긴 grid로 그렸습니다. 이 전류도 격자 간격에 따라 달라집니다. 두께와 폭을 물리 단위로 유지하고 $a=0.25\ \mathrm{nm}$에서 같은 방식으로 $E_F$를 다시 정하면 첫 peak 전류는 약 $50.3\ \mathrm{nA}$입니다.

정량적인 current를 구할 때에는 energy 간격을 $dE=0.05\ \mathrm{meV}$로 줄이고, 첫 peak와 valley 부근에서는 bias 간격도 $1\ \mathrm{mV}$로 줄입니다. 각 bias point마다 device potential, collector band reference, collector chemical potential을 새로 계산합니다. 앞에서 정의한 `lead_self_energy_scalar`와 `transmission_fast`를 사용합니다. 첫 공명 에너지는 원래 notebook과 같은 3,000개 지점에서 찾습니다.

**전압을 올리면서 첫 번째 resonance를 따라가 보세요.** 0 mV에서는 두 Fermi function이 같습니다. 85 mV에서는 첫 resonance를 통해 전류가 많이 흐릅니다. 100 mV가 되면 이 grid에서 얻은 peak의 위치는 emitter band edge보다 불과 0.35 meV 위입니다. 전류는 26.0412 nA로 줄었습니다. 149 mV까지 올린 뒤, 85 mV의 점선과 비교해 보세요. 전류를 결정하는 건 peak의 높이가 아니라 전류 spectrum 아래의 면적입니다. 이후에 전류가 다시 늘어나는 건 다른 resonance가 기여하기 때문입니다.

{% include interactive/article-lab.html id="negf-ndr" %}

```python
import numpy as np

# Same constants and units as the reference notebook.
hbar, m0 = 1.054571817e-34, 9.1093837015e-31
e, J_per_eV = 1.602176634e-19, 1.602176634e-19
t0 = hbar**2 / (2 * 0.067 * m0 * (1e-9)**2) / J_per_eV
eps_L = 2 * t0
current_prefactor_A_per_eV = 2 * e * J_per_eV / (2 * np.pi * hbar)

def electron_potential_ramp_eV(n, bias):
    return -bias * np.arange(n) / (n - 1)

def fermi(E, mu, kT):
    return 1 / (1 + np.exp((E - mu) / kT))

dE = 5.0e-5                              # eV = 0.05 meV
N, kT = 90, 0.003                        # sites, eV
U0 = np.zeros(N)
U0[38:41] = U0[49:52] = 0.45            # eV
# Use the first resolved zero-bias peak on the notebook's scan grid.
E_scan = np.linspace(0.001, 0.45, 3000)
T_scan = np.array([transmission_fast(E, N, t0, U0, eps_L, eps_L)
                   for E in E_scan])
peaks = 1 + np.flatnonzero((T_scan[1:-1] > T_scan[:-2]) &
                           (T_scan[1:-1] > T_scan[2:]) &
                           (T_scan[1:-1] > 0.3))
E_F = E_scan[peaks[0]] - 0.015
V_coarse = np.linspace(0.0, 0.55, 111)
E_max_B = min(4*t0 - V_coarse.max(), E_F + 15*kT)
E_current = np.arange(0.0, E_max_B + 0.5*dE, dE)
V_current = np.unique(np.round(
    np.r_[V_coarse, np.arange(0.04, 0.2001, 0.001)], 12
))
current = np.empty(V_current.size)

for iV, V in enumerate(V_current):
    U_V = U0 + electron_potential_ramp_eV(N, V)
    T_E = np.fromiter(
        (transmission_fast(E, N, t0, U_V, eps_L, eps_L - V)
         for E in E_current),
        dtype=float, count=E_current.size,
    )
    f_diff = fermi(E_current, E_F, kT) - fermi(E_current, E_F - V, kT)
    # NumPy >= 2.0 (use np.trapz on NumPy 1.x)
    current[iV] = current_prefactor_A_per_eV * np.trapezoid(
        T_E * f_diff, E_current
    )
```

Heatmap이 매끄럽다는 사실만으로 linewidth가 좁은 resonance의 적분 면적까지 수렴했다고 판단할 수는 없습니다. 그래서 plotting grid와 integration grid를 따로 둡니다. Notebook에서는 더 촘촘한 integration grid로 계산한 current data를 미분하고, peak-prominence 조건으로 작은 수치 요동을 제거한 뒤 첫 peak와 그 뒤의 valley를 찾습니다.

(d)에서는 peak와 valley의 두 곡선을 같은 $dI/dE$ 축 범위에 그렸습니다. 녹색 valley 곡선이 거의 보이지 않는 것은 실제 적분 면적이 훨씬 작기 때문입니다. 각 곡선을 따로 정규화해서 생긴 차이가 아닙니다.

이 예제에서는 bias가 커지면서 resonance가 전류에 기여할 수 있는 에너지 구간에서 벗어나고, emitter band edge 부근에서는 contact broadening이 작아져 injection도 약해집니다. 두 효과가 함께 NDR에 기여합니다. 이는 외부에서 정한 선형 potential ramp와 1차원 single band를 사용한 현재 model의 결과입니다. 모든 resonant-tunneling diode에서 같은 microscopic mechanism으로 NDR이 생긴다고 일반화할 수는 없습니다.

실제 device에서는 charge redistribution, self-consistent electric field, scattering, transverse mode, nonparabolic band, hysteresis도 중요할 수 있습니다.

---

## 10. 수치 검증으로 구현 확인하기

NEGF 코드에서 부호나 index를 잘못 써도 실행 중에 오류가 나지 않을 수 있습니다. 그래서 notebook에서는 계산 단계마다 결과가 항등식을 만족하는지, 알려진 limiting case를 재현하는지 확인합니다.

- **closed-chain spectrum:** analytic solution과 diagonalization 결과가 $1.33\times10^{-15}\ \mathrm{eV}$까지 일치합니다.
- **closed-chain eigenstate:** $\lVert H\psi_n-E_n\psi_n\rVert<5.5\times10^{-16}\ \mathrm{eV}$입니다.
- **exact lead elimination:** Schur complement와 전체 역행렬의 device block 차이가 $3.48\times10^{-15}\ \mathrm{eV}^{-1}$입니다.
- **surface recursion:** quadratic-equation residual이 $2.22\times10^{-16}$입니다.
- **retarded root:** $\operatorname{Im}g_s^R<0$이고 $q$의 기준점이 $1,i,-1$이며 band 밖에서 감쇠합니다.
- **matched wire:** propagating band 안에서 $T(E)=1$입니다.
- **single barrier:** $\operatorname{Tr}(\Gamma_RA_L)$, endpoint transmission formula, bond flux가 일치합니다.
- **spectral identity:** 유한 $\eta$의 $2\eta G^RG^A$ 항까지 포함하면 상대오차 $1.77\times10^{-16}$입니다.
- **equilibrium:** contact continuum에서 $G^n=f(A_L+A_R)$를 확인한 상대오차는 $7.26\times10^{-17}$입니다.
- **terminal current:** terminal formula가 Landauer integrand로 줄어드는 상대오차가 $1.67\times10^{-16}$입니다.
- **예제 A:** bond별 current는 유한한 $\eta$로 예상되는 편차 안에서 거의 일정하며, 독립적으로 계산한 Landauer integral과 일치합니다.
- **fast solver:** $O(N)$ endpoint calculation이 dense-matrix trace와 일치합니다.
- **NDR integration:** peak와 valley의 $dI/dE$ 면적을 적분하면 표시한 current가 그대로 나옵니다.

**전류 보존과 적분 오차.** 99개 bond에서 전류가 모두 같으면 어느 site에도 전하가 쌓이지 않으니 계산이 잘된 것 같습니다. 그런데 모든 bond에 같은 energy grid를 쓰면 어느 한 곳에서 놓친 peak는 다른 곳에서도 똑같이 놓칩니다.

예제 A에서 유한한 흡수항을 넣지 않고 retarded Green's function의 실수축 극한을 씁니다. 모든 bond에 같은 grid를 적용하고 $10^{-10}$ eV부터 $\mu_L+18k_BT$까지 적분합니다. 균일한 간격으로 100개 점을 찍으면 **322.33 nA**, 각 peak 부근에서 간격을 더 촘촘하게 잡으면 **263.09 nA**가 나옵니다. 두 경우 모두 bond 사이의 상대 편차는 $10^{-12}$보다 작습니다.

{% include interactive/article-lab.html id="negf-mesh" %}

점이 100개일 때는 한 점이 세 번째 peak의 꼭대기 가까이에 놓입니다. 200개로 늘리면 이번에는 전류가 기준값보다 **작게** 나옵니다. 적분 결과가 수렴했는지 확인하려면 점 사이의 간격과 적분 상한을 따로 바꿔 봐야 합니다.

- **Bond마다 전류가 다르면** $G^n$의 index와 bond 방향, $\eta$의 크기, 빠뜨린 source나 sink가 있는지 확인합니다.
- **모든 전류가 일정한 배수만큼 다르면** 에너지 단위와 spin을 몇 번 셌는지 확인하고, conductance를 이미 아는 예제로 검증합니다.
- **Spectrum부터 다르면** 균일한 wire에서 contact matching과 부호를 확인하고, Schur complement로 구한 값과 전체 행렬을 직접 풀어 얻은 값을 비교합니다.

---

<div id="11-현재-모형에서-포함하지-않은-물리" style="scroll-margin-top: 5rem" aria-hidden="true"></div>

## 11. 현재 model에 포함하지 않은 물리

Lead elimination과 균일 lead의 surface Green's function은 지금 정한 single-particle lattice Hamiltonian에 대해 정확합니다. 반면 continuum discretization, isolated-resonance projection, 외부에서 정한 bias profile은 근사이며, 앞의 정확한 대수 관계와 구분해야 합니다. 각각의 수렴 조건이나 적용 조건도 따로 확인해야 합니다. 현재 model의 범위와 가정은 다음과 같습니다.

- electron-electron 또는 electron-phonon interaction을 나타내는 self-energy를 포함하지 않습니다. Single-particle 또는 mean-field 수준에서 기술합니다.
- phase coherence가 유지되는 elastic transport만 다룹니다.
- lead는 균일하고 single-channel이며 semi-infinite입니다.
- effective mass는 일정하고 lattice는 1차원입니다.
- spin은 degeneracy factor 2로만 반영하며 spin-orbit coupling이나 magnetic structure는 다루지 않습니다.
- 예제 B는 NEGF-Poisson을 self-consistent하게 풀지 않고 선형 potential-energy drop을 가정합니다.
- 두 lead continuum과 분리된 bound state의 occupation을 정하려면 초기 상태를 따로 지정하거나 relaxation mechanism을 추가해야 합니다.

이 제한들은 NEGF formalism 자체의 한계가 아닙니다. Multi-orbital contact에서는 surface self-energy가 scalar가 아니라 matrix가 됩니다. Scattering을 포함하려면 retarded self-energy와 in-scattering self-energy를 추가합니다. Electric field까지 self-consistent하게 구할 때에는 $G^n$에서 density를 계산하고, 그 density로 $H_D$를 갱신합니다. 세부 model이 달라져도 retarded propagation과 occupation을 분리하는 계산 구조는 그대로 유지됩니다.

어떤 model을 쓸지는 전류를 좌우하는 물리에 따라 달라집니다. Barrier 사이의 phase interference가 중요하면 subband별 occupation만으로는 부족합니다. 반대로 transverse confinement는 중요하지만 길이 방향의 phase를 버려도 된다면, [MS-BTE]({{ site.baseurl }}/posts/Multi-Subband-Boltzmann-Transport-From-Scratch-KR/)로 subband별 occupation과 subband 사이의 transition을 계산할 수 있습니다. 공간적으로 균일하고 equilibrium에 가까운 상태에서 momentum relaxation이 주된 효과라면, [Drude model]({{ site.baseurl }}/posts/Drude-Model-From-Scratch-KR/)은 전체 분포 대신 drift velocity를 구합니다. 이 두 근사만으로는 예제 A의 좁은 coherent resonance를 재현할 수 없습니다.

---

## 12. 노트북으로 직접 계산하기

기본 NEGF 구현과 두 transport 예제는 아래 notebook에서 실행할 수 있습니다. 이 글의 예제 A 수치는 8.2절에 제시한 refined energy grid로 다시 계산했으므로, 원래 notebook의 coarse-grid 출력과는 차이가 있습니다.

- [Kaggle에서 노트북 실행하기](https://www.kaggle.com/code/pilkwang/from-closed-to-open-quantum-transport-with-negf)
- [GitHub에서 소스 노트북 읽기](https://github.com/pilkwangkim/Physics/blob/master/negf_from_scratch.ipynb)

본문에 나온 순서대로 notebook cell을 실행하면 각 식과 수치 결과를 함께 확인할 수 있습니다. 그다음에는 grid 간격, barrier 모양, contact hopping, reservoir chemical potential, bias profile 가운데 한 번에 하나만 바꾸고 같은 검증을 반복해 보세요. 이렇게 하면 parameter를 바꾸어 생긴 물리적 변화와 부호, 단위, index 오류를 구분할 수 있습니다.

### 참고문헌

- K. Y. Camsari, S. Chowdhury와 S. Datta, [*The Non-Equilibrium Green Function (NEGF) Method*](https://arxiv.org/html/2008.01275v2), 2-4절: single-particle equation에서 contact self-energy, source correlation, current를 유도합니다.
- D. S. Fisher와 P. A. Lee, [*Relation between conductivity and transmission matrix*](https://doi.org/10.1103/PhysRevB.23.6851), *Physical Review B* **23**, 6851 (1981): Green's function과 flux-normalized scattering amplitude의 관계를 다룹니다.
- X. Waintal 등, [*Computational quantum transport: a scattering approach perspective*](https://arxiv.org/html/2407.16257v2), 5절, 7절, 8절: lead elimination, occupied scattering state, NEGF와 scattering formulation의 관계를 설명합니다.
