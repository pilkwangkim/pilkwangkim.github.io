---
title: "From Closed to Open Quantum Transport with NEGF: A Derivation from Scratch"
date: 2026-07-22 09:00:00 +0900
categories: [Physics, Quantum Transport]
tags: [quantum-transport, physics, green-functions, kaggle, landauer, negf, open-quantum-systems, python, resonant-tunneling, self-energy, tight-binding]
math: true
interactive: negf-barrier
interactive_labs: [negf, negfndr]
pin: false
topic: quantum-transport
lang: en
translation_key: quantum-transport-negf
image:
  path: /assets/img/posts/2026-07-22-negf-from-scratch/cover-exact-lead-elimination.png
  alt: "Exact lead elimination replaces explicit semi-infinite lead coordinates with energy-dependent self-energy on the finite device."
  hide_caption: true
  fit: contain
  width: 1400
  height: 1040
---

- Executable notebook: [From Closed to Open: Quantum Transport with NEGF, From Scratch](https://www.kaggle.com/code/pilkwang/from-closed-to-open-quantum-transport-with-negf)
- Source notebook: [negf_from_scratch.ipynb](https://github.com/pilkwangkim/Physics/blob/master/negf_from_scratch.ipynb)
- Korean version: [Hamiltonian에서 전류까지: NEGF의 원리와 계산]({{ site.baseurl }}/posts/From-Closed-to-Open-Quantum-Transport-with-NEGF-KR/)

A finite wire with hard walls has standing waves. Now connect both ends to long, uniform wires called **leads**. An electron incident from the left can reflect from a barrier or pass through it and travel away to the right. How much of the incident flux gets through? And if electrons also arrive from the right, what is the net current?

The first question concerns propagation. The second also requires the occupation of the incoming states, set by the large electron reservoirs at the two ends. Diagonalizing the isolated wire alone answers neither question.

A natural way to model a long lead is to keep a large piece of it. A wave packet that leaves the device then takes a long time to reach the cut and return. For a short experiment we can stop the calculation before that happens. In a steady-state calculation there is no such cutoff in time. Even a distant reflecting wall changes the boundary condition.

> How can a finite calculation describe a lead with no far end to reflect the wave?

In the **nonequilibrium Green's function (NEGF)** method we first calculate the response to a source inside the device. We express the lead amplitudes in terms of the device amplitudes, then substitute the result back into the device equation. This elimination is **exact** for the specified single-particle Hamiltonian. The term it leaves at the boundary is called the lead self-energy. The reservoirs still determine which incoming states are occupied.

The model has the following assumptions:

- a one-dimensional effective-mass electron discretized on a uniform grid,
- nearest-neighbor hopping and spin degeneracy two,
- coherent, elastic, single-particle transport,
- clean semi-infinite leads,
- and an imposed bias profile rather than a self-consistent Poisson solution.

Here **single-particle** means that electrons move independently in a specified potential, not that the device contains only one electron. **Elastic** means that an electron keeps its energy while crossing the static device; reflection from a barrier is still allowed. **Coherent** means that the relative phases of its wave amplitudes are retained, so reflected paths can interfere. The two spin states obey identical equations and are counted separately by a factor of two.

The potential is prescribed rather than calculated from the resulting electron density. A self-consistent calculation would repeatedly compute that density, solve Poisson's equation for the electrostatic potential, and update the Hamiltonian until the two agree. Lead elimination itself does not require assuming a particular voltage-drop shape.

---

## 0. The logical map

<div class="negf-workflow-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-00-negf-workflow.svg" alt="NEGF calculation workflow. The device Hamiltonian and lead self-energies determine the retarded Green's function, spectral functions and transmission. Independent reservoir Fermi functions then determine occupation, density, bond current and Landauer current." width="2280" height="2360">
</div>
<div class="negf-workflow-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-00-negf-workflow-mobile.svg" alt="Vertical NEGF workflow. Device and lead inputs determine the spectrum and transmission; independent reservoir occupations then determine density and current." width="1000" height="3856">
</div>

*Calculation workflow.* The device and leads determine the available states and propagation; reservoir chemical potentials and temperatures determine occupation. Combining $A_\alpha$ with $f_\alpha$ gives $G^n$, density and bond current. Integrating $T(E)[f_L-f_R]$ gives the Landauer current. Here $\alpha=L,R$, and the displayed identities apply to the coherent contact continuum as $\eta\to0^+$.

Lead, reservoir and contact play different roles.

1. A **lead** extends from the device indefinitely in one direction. Its Hamiltonian determines which waves it supports. For a source in the device, the retarded boundary condition selects waves traveling away from the source or decaying into the lead.
2. A **reservoir** is a large electron population maintained in thermal equilibrium. Its chemical potential sets the energy around which states change from mostly occupied to mostly empty; temperature smooths that change. Particles leaving the device equilibrate far away, while the incoming population remains fixed.
3. A physical **contact** combines both roles, but the mathematics treats them in different objects: the retarded self-energy describes propagation and escape, while the Fermi function describes occupation.

At a fixed energy, a **channel** is an independent propagating lead mode with a specified direction. This one-orbital chain has one incoming channel per lead per spin inside its band. A **scattering state** is the stationary wave with a chosen incident mode plus its reflected and transmitted components; it is not a localized bound state.

The tiny positive number $\eta$ in $E+i\eta$ selects the retarded, outgoing boundary condition, defined in section 3. This numerical broadening has units of energy. It sets neither the physical linewidth nor the lifetime of a resonance. Physical escape will instead appear in the complex contact self-energy.

### 0.1 A notation compass

The symbols will recur often, so it is worth assigning each one a single question.

- $H_D$: what one-particle dynamics would the finite device have before attaching the leads?
- $g_\alpha^R$: how does the **isolated** lead $\alpha$ respond at a chosen energy?
- $\Sigma_\alpha^R$: what energy-dependent feedback does that eliminated lead exert on the device boundary?
- $G^R$: how does the **connected open device** propagate a source?
- $\Gamma_\alpha$: how strongly can amplitude escape through contact $\alpha$ at that energy?
- $A_\alpha$: where do scattering states supplied by contact $\alpha$ have spectral weight inside the device?
- $f_\alpha$: how strongly does reservoir $\alpha$ occupy those incoming states?
- $G^n$: where is the resulting occupied spectral weight?
- $T(E)$: what fraction of a flux-normalized incident channel reaches the other lead?
- $I$: what net flow remains after the two incident populations are subtracted and integrated over energy?

Uppercase $\Gamma_\alpha$ is a matrix on the device; lowercase $\gamma_\alpha$ is its endpoint entry. In this one-channel model all other entries are zero. Even $\gamma_\alpha$ vanishes outside the lead band. $T(E)$ denotes transmission, $T_\alpha$ the reservoir temperature and $k_BT_\alpha$ the corresponding thermal energy scale.

---

## 1. From the Schrödinger equation to a tight-binding matrix

A barrier changes the potential energy only over a short stretch of the wire. The potential at each position multiplies the wavefunction at that same position. If we use one row and one column per position, we can insert the barrier by changing just the diagonal entries in that region. To construct that matrix, start with the one-dimensional effective-mass equation

$$
-\frac{\hbar^2}{2m^*}\frac{d^2\psi}{dx^2}+U(x)\psi(x)=E\psi(x).
$$

Here $U$ is potential **energy**, and $m^*$ is a constant parameter describing the approximately parabolic electron band near its minimum. It replaces the free-electron mass in this effective description; $m_0$ below denotes the free-electron mass.

Place grid points at $x_j=ja$ and approximate the second derivative by the centered difference

$$
\left.\frac{d^2\psi}{dx^2}\right\rvert_{x_j}
\approx
\frac{\psi(x_{j+1})-2\psi(x_j)+\psi(x_{j-1})}{a^2}.
$$

Define the positive kinetic scale

$$
t_0\equiv\frac{\hbar^2}{2m^*a^2}.
$$

Write $U_j=U(x_j)$ and let $\psi_j$ denote the sampled amplitude with the same normalization factor at every site. The equation at site $j$ becomes

$$
\begin{aligned}
&-t_0\psi_{j-1}+(2t_0+U_j)\psi_j\\[2pt]
&\quad -t_0\psi_{j+1}=E\psi_j.
\end{aligned}
\tag{1}
$$

This is a nearest-neighbor tight-binding equation, but here the parameters were not guessed from an atomic orbital model. They came directly from a finite-difference approximation to the continuum kinetic energy. In the site basis,

$$
\begin{gathered}
H_{jj}=2t_0+U_j,\\[2pt]
H_{j,j+1}=H_{j+1,j}=-t_0.
\end{gathered}
$$

The site states are orthonormal: $\langle i\vert j\rangle=\delta_{ij}$, with $\delta_{ij}=1$ for $i=j$ and zero otherwise. In this basis $U_j=U(x_j)$ and $\psi_j=\langle j\vert\psi\rangle$. To compare with a continuum wavefunction normalized by an integral, use

$$
\begin{gathered}
\psi_j\simeq\sqrt{a}\,\psi(x_j),
\\
\sum_j\lvert\psi_j\rvert^2\simeq\int dx\,\lvert\psi(x)\rvert^2.
\end{gathered}
$$

The constant $\sqrt a$ cancels from eq. (1). Its square, $a$, is the cell length in the integral above. To convert the mean electron count on one site to a linear density, divide by $a$.

The distinction between $U_j$ and $H_{jj}$ is important. $U_j$ is the physical potential-energy profile. The Hamiltonian diagonal contains the additional uniform kinetic offset $2t_0$.

For the notebook parameters $m^*=0.067m_0$ and $a=1\ \mathrm{nm}$,

$$
t_0=0.5687\ \mathrm{eV},
\qquad
4t_0=2.2746\ \mathrm{eV}.
$$

The code uses NumPy, imported as `np`. Each row stores the equation at one site:

```python
def device_hamiltonian(N, t0, U):
    """Finite-difference Hamiltonian in the N-site basis."""
    H = np.zeros((N, N), dtype=complex)
    for j in range(N):
        H[j, j] = 2.0 * t0 + U[j]
    for j in range(N - 1):
        H[j, j + 1] = -t0
        H[j + 1, j] = -t0
    return H
```

The complex dtype does not make this closed Hamiltonian non-Hermitian. It merely allows us to add complex contact self-energies later without changing array types.

The grid spacing is part of the finite-difference approximation, not just a plotting preference. Since $t_0\propto a^{-2}$, changing $a$ changes the lattice bandwidth and dimensionless ratios involving the hopping, such as $U/t_0$. Here it is a numerical grid spacing for the continuum model, not the material's atomic lattice constant.

A convergence study should therefore keep the *physical* device length and barrier dimensions fixed while increasing the number of sites, rebuild $U_j$ on the finer grid, and confirm that the observables of interest stop moving. Simply halving $a$ while leaving the site counts unchanged describes a physically shorter device.

### 1.1 The lattice band and its continuum limit

The continuum equation has a simple test case: in a region of constant potential, a plane wave has a kinetic energy proportional to the square of its wave number. To see how well the grid reproduces that result, take a uniform infinite chain with $U_j=0$ and insert the Bloch form

$$
\psi_j=e^{ikja}
$$

into eq. (1). Dividing out the common phase gives

$$
\begin{aligned}
E(k)&=2t_0-t_0e^{ika}-t_0e^{-ika}\\[2pt]
&=2t_0(1-\cos ka).
\end{aligned}
\tag{2}
$$

This band runs from $0$ to $4t_0$. Near its bottom,

$$
1-\cos ka\simeq\frac{(ka)^2}{2}
$$

and therefore

$$
E(k)\simeq t_0(ka)^2=\frac{\hbar^2k^2}{2m^*}.
$$

The dispersion repeats when $k$ changes by $2\pi/a$; a nonredundant interval such as $-\pi/a\le k<\pi/a$ is called a **Brillouin zone**. The finite-difference lattice recovers the continuum parabola only for $\lvert ka\rvert\ll1$. The flattening near the zone edge is a discretization effect, not a prediction that a real parabolic band suddenly becomes nonparabolic. Convergence means reducing $a$ until the energies of interest lie safely in the parabolic part.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-01-lattice-dispersion.svg" alt="Finite-difference lattice dispersion and the discrete spectrum of a finite hard-wall chain" width="2160" height="1320">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-01-lattice-dispersion-mobile.svg" alt="Finite-difference lattice dispersion and the discrete spectrum of a finite hard-wall chain" width="1000" height="2280">
</div>

*Figure 1.* The lattice dispersion agrees with the continuum parabola near $k=0$ and has a finite bandwidth $4t_0$. A finite hard-wall chain does not create a different band; it samples that band at quantized wave numbers.

---

## 2. What a closed chain teaches us - and what it cannot teach us
{: id="2-what-a-closed-chain-teaches-usand-what-it-cannot-teach-us"}

Keep $U_j=0$, take physical sites $j=1,\ldots,N$, and impose hard-wall conditions at two ghost points,

$$
\psi_0=\psi_{N+1}=0.
$$

At the left wall the two traveling waves with opposite wave numbers must cancel. Their difference is proportional to $\sin(kja)$. For that standing wave to vanish at the right wall too, the distance between the walls, $(N+1)a$, must fit an integer number of half wavelengths. The normalized modes are

$$
\begin{gathered}
k_na=\frac{n\pi}{N+1},\\[2pt]
\psi_n(j)=\sqrt{\frac{2}{N+1}}
\sin\!\left(\frac{n\pi j}{N+1}\right),
\end{gathered}
$$

with $n=1,\ldots,N$ and energies

$$
E_n=2t_0\left[1-\cos\!\left(\frac{n\pi}{N+1}\right)\right].
$$

Direct diagonalization in the notebook agrees with this formula to $1.33\times10^{-15}\ \mathrm{eV}$, and the analytic eigenvectors satisfy $\lVert H\psi_n-E_n\psi_n\rVert<5.5\times10^{-16}\ \mathrm{eV}$.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-02-closed-chain-eigenstates.svg" alt="First five eigenstates of a finite hard-wall tight-binding chain plotted around their eigenenergies" width="2160" height="1840">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-02-closed-chain-eigenstates-mobile.svg" alt="First five eigenstates of a finite hard-wall tight-binding chain plotted around their eigenenergies" width="1000" height="2160">
</div>

*Figure 2.* The vertical offset is only a display device: each signed eigenfunction is drawn around its own energy. The physical potential is $U_j=0$ between the two hard walls.

Fix the mode number at 2 and lengthen the chain. The wave fits the same number of half wavelengths into a longer interval, so its wave number and energy fall. Then keep nine sites and switch between modes 1 and 2. The energy plot still shows the second level, but its wavefunction vanishes at site 5. A probe at the center and a probe one site away need not see the same peaks.

{% include interactive/article-lab.html id="negf-chain" %}

The two traveling waves that form each standing wave carry equal and opposite fluxes. The density can be large at a crest while the net current is zero. That is exactly what hard walls require: no probability can leave through either end.

In a wire connected to reservoirs, the incident waves come from two different places. There is no reason for their populations to be equal. To compute a current we need **open boundary conditions** and a way to follow each incident wave from the contact to any site in the device.

---

## 3. A Green's function is an energy-resolved response operator

In the closed-chain eigenvalue problem we chose the walls and solved for the allowed energies. In a scattering experiment the lead supplies a wave of a **given** energy. We want the amplitude it produces at the far end, even if that energy lies between two closed-chain levels.

For a trial energy between levels, the homogeneous equation of the closed chain has only the zero solution. Put a source on the first site instead. Its strength is known, and the amplitude on every site is now an unknown in an ordinary linear system. For a general source, write

$$
\big[(E+i\eta)I-H\big]\lvert\psi\rangle=\lvert s\rangle,
\qquad \eta>0.
$$

The source vector $\lvert s\rangle$ is a mathematical probe, not a reservoir occupation. The solution is

$$
\begin{gathered}
\lvert\psi\rangle=G^R(E)\lvert s\rangle,\\[2pt]
G^R(E)=\big[(E+i\eta)I-H\big]^{-1}.
\end{gathered}
\tag{3}
$$

Thus $G^R_{ab}$ is the amplitude observed at basis state $a$ in response to a unit source at basis state $b$. Because the matrix being inverted has units of energy, $G^R$ has units of inverse energy.

For a closed Hermitian Hamiltonian, work in the eigenbasis $\lvert n\rangle$. The matrix in eq. (3) is diagonal there, with entries $E-E_n+i\eta$. Inverting each diagonal entry and transforming back gives

$$
G^R(E)=\sum_n\frac{\lvert n\rangle\langle n\rvert}{E-E_n+i\eta}.
\tag{4}
$$

Equation (4) predicts a large response near $E_n$ wherever the source and probe both overlap that mode. To measure how strongly a site participates in each level, put the source and probe on the same site. The numerator is then a probability, and the negative imaginary part of the denominator's reciprocal gives a positive peak. The matrix that collects this information is the **spectral function**

$$
A(E)=i\big(G^R-G^A\big),
\qquad G^A=G^{R\dagger},
$$

where $G^A$ is the advanced Green's function. Its combination with $G^R$ above gives the local density of states per spin via

$$
\rho_j(E)=\frac{A_{jj}(E)}{2\pi}.
$$

LDOS means **available state weight per unit energy at site $j$**. It is not yet an electron population. Equation (4) makes the definition explicit:

$$
\begin{gathered}
A_{jj}(E)=
\sum_n\lvert\psi_n(j)\rvert^2
\frac{2\eta}{(E-E_n)^2+\eta^2},
\\
\psi_n(j)=\langle j\vert n\rangle.
\end{gathered}
$$

The Lorentzian factor $2\eta/[(E-E_n)^2+\eta^2]$ has area $2\pi$. The energy integral of the $n$th contribution to $\rho_j$ is therefore $\lvert\psi_n(j)\rvert^2$, the weight of that eigenstate on site $j$. For well-separated peaks, this is the area of an individual LDOS peak. Integrating the full $\rho_j$ over all energies gives one state per site per spin, and summing over all $N$ sites gives $N$ states. This state-counting normalization explains the factor $1/(2\pi)$. Multiplying available weight by an occupation probability is a separate step.

The spectral representation explains why a Green's function contains more information than a list of eigenvalues. It retains one projector for every eigenstate:

$$
P_n=\lvert n\rangle\langle n\rvert.
$$

For a source at $b$ and observation at $a$, the numerator in eq. (4) is $\psi_n(a)\psi_n^*(b)$. If either site is a node, that mode contributes nothing to this response, no matter how small the denominator becomes.

In the nine-site chain the second mode has a node at the center. Its contribution to the LDOS there is exactly zero, although tails from other levels can remain. Move one site to the left: the missing peak reappears without changing a single eigenvalue. Increase $\eta$ and the peak spreads out, but the integral of its contribution over all energies stays fixed.

{% include interactive/article-lab.html id="negf-ldos" %}

Connecting a closed level to propagating lead states generally produces a resonance with a physical width. The full device-plus-leads Hamiltonian remains Hermitian; the complex energies used to describe decay belong to the projected response, not to complex eigenvalues of that full Hamiltonian.

<details markdown="1">
<summary>Poles, measured peaks and complex resonance energies</summary>

A pole is an energy where the response diverges when considered as a function of complex energy. Continuing the projected Green's function through the lead continuum can produce resonance poles below the real axis. Their real parts set resonance positions and their negative imaginary parts describe decay.

There is also a useful distinction between a pole and a peak. A pole belongs to the analytic continuation of $G^R$ into the complex plane. A peak is a feature seen on a real, finite-resolution energy scan.

Well-separated, weakly energy-dependent resonances make the two notions nearly interchangeable; overlapping resonances, thresholds, or rapidly varying self-energies do not.

</details>

For an isolated finite system, the exact $\eta\to0^+$ spectrum is a set of delta peaks. A finite plotting $\eta$ merely draws those peaks with visible width. It must not be confused with a physical lifetime.

Either sign of the small imaginary shift would keep the inverse finite at a closed-chain eigenvalue. The signs differ in what they say about time. The plus sign in $E+i\eta$ selects the **retarded** response: an applied source affects later times, not earlier ones. In a lead this response travels outward or decays away from the device. A wave coming in from a reservoir has a different source; $G^R$ describes the response to that injection too.

<details markdown="1">
<summary>Why a positive imaginary energy gives a retarded response</summary>

With time dependence $e^{-iEt/\hbar}$, the resolvent can be written

$$
G^R(E)=-\frac{i}{\hbar}\int_0^\infty dt\,
e^{i(E+i\eta)t/\hbar}e^{-iHt/\hbar}.
$$

Only positive propagation times occur, and $e^{-\eta t/\hbar}$ makes the integral converge. Evaluating it in an eigenstate of $H$ gives $1/(E-E_n+i\eta)$, exactly the denominator in eq. (4). The notation $i0^+$ means taking $\eta$ to zero **from positive values** after selecting this boundary condition.

</details>

---

## 4. Opening the system by eliminating a lead exactly

Deleting the lead from the Hamiltonian would break the hopping across the contact and put a wall back where we wanted an exit. Instead keep that hopping and eliminate only the unknowns in the lead. As in any pair of coupled linear equations, we can solve one equation for the unwanted variables and substitute into the other. Split the basis into the device $D$ and one lead $L$:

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

Our convention is worth stating explicitly:

- $\tau=H_{DL}$ maps a lead amplitude into the device equation;
- $\tau^\dagger=H_{LD}$ maps a device amplitude into the lead equation;
- $g_L^R=[(E+i\eta)I_L-H_L]^{-1}$ is the Green's function of the **isolated** lead.

The $G_{LL}^R$ block of the coupled system also includes propagation through the device. Using it instead of $g_L^R$ would count that coupling again. To check the matrix products, denote the numbers of device and lead orbitals by $N_D$ and $N_L$ respectively. Even for a very long lead the product $\tau g_L^R\tau^\dagger$ acts only on the device:

$$
\begin{gathered}
(N_D\!\times\!N_L)\,
(N_L\!\times\!N_L)\,
(N_L\!\times\!N_D)\\[2pt]
\longrightarrow  N_D\!\times\!N_D,
\end{gathered}
$$

and $(\mathrm{eV})(\mathrm{eV}^{-1})(\mathrm{eV})=\mathrm{eV}$, as required for a term added to $H_D$.

Write $a_D=(E+i\eta)I_D-H_D$ and $a_L=(E+i\eta)I_L-H_L$, where $I_D$ and $I_L$ are the identity matrices on each region. Substitute eq. (5) into the source equation of §3 with a source $s_D$ only on the device. The minus signs on the couplings come from subtracting the Hamiltonian:

$$
\begin{gathered}
a_D\psi_D-\tau\psi_L=s_D,\\[2pt]
-\tau^\dagger\psi_D+a_L\psi_L=0.
\end{gathered}
\tag{6}
$$

The zero on the right means there is no independent source in the lead, not that the lead amplitude vanishes. For positive $\eta$ the inverse of $a_L$ exists even when $E$ lies in the lead band. That inverse is precisely $g_L^R$.

The second row can be solved without approximation:

$$
\psi_L=g_L^R\tau^\dagger\psi_D.
\tag{7}
$$

Substitute this expression into the first row:

$$
\begin{gathered}
\big[a_D-\underbrace{\tau g_L^R\tau^\dagger}_{\Sigma_L^R(E)}\big]\psi_D=s_D.
\end{gathered}
\tag{8}
$$

The lead self-energy is therefore

$$
\boxed{\Sigma_L^R(E)=\tau g_L^R(E)\tau^\dagger}.
\tag{9}
$$

Read the product from right to left. The device amplitude produces a source $\tau^\dagger\psi_D$ in the lead equation. Applying $g_L^R$ gives the lead amplitude, and applying $\tau$ gives its contribution back to the device equation. This is the meaning of the leave-propagate-return description; it is an operator relation, not a claim that every escaping electron physically returns.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-03-exact-lead-elimination.svg" alt="Schematic of exact lead elimination, energy-dependent feedback at the contacted device site, and surface self-similarity" width="2160" height="2920">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-03-exact-lead-elimination-mobile.svg" alt="Schematic of exact lead elimination, energy-dependent feedback at the contacted device site, and surface self-similarity" width="1000" height="3140">
</div>

*Figure 3.* Panel (a) shows the explicit device-plus-lead coordinates. Panel (b) retains only the device but preserves the exact feedback $\Sigma_L^R$. Panel (c) previews why a uniform semi-infinite lead has a recursive surface response.

The matrix in brackets in eq. (8) is the **Schur complement** of the lead block. Its inverse gives exactly the device block of the full Green's function. The effective device Hamiltonian $H_D+\Sigma_L^R(E)$ depends on energy and can be non-Hermitian: outgoing waves can carry probability away from the device, even though the full Hamiltonian remains Hermitian.

Another way to read the same result is through repeated excursions. Let

$$
g_D^R=[(E+i0^+)I_D-H_D]^{-1}
$$

be the disconnected-device resolvent. Define the total lead self-energy by

$$
\Sigma^R\equiv\Sigma_L^R+\Sigma_R^R,
$$

for two leads with no direct coupling to each other. The device equation is now $[(g_D^R)^{-1}-\Sigma^R]G^R=I_D$. Multiplying from the left by $g_D^R$ and rearranging gives the Dyson equation

$$
G^R=g_D^R+g_D^R\Sigma^RG^R,
$$

which can be iterated formally:

$$
\begin{aligned}
G^R&=g_D^R+g_D^R\Sigma^Rg_D^R\\[2pt]
&\quad+g_D^R\Sigma^Rg_D^R\Sigma^Rg_D^R+\cdots.
\end{aligned}
$$

Each $\Sigma^R$ represents one complete leave-propagate-return event; the inverse in eq. (10) resums any number of such events. Thus, “eliminating the lead” does not mean allowing the electron to visit it only once. It means summing the lead's linear response to all orders without retaining its coordinates explicitly.

With both contacts eliminated, the finite matrix we actually invert is

$$
\begin{aligned}
\mathcal A(E)&=(E+i0^+)I_D-H_D\\[2pt]
&\quad-\Sigma_L^R(E)-\Sigma_R^R(E),\\[2pt]
G^R(E)&=\mathcal A(E)^{-1}.
\end{aligned}
\tag{10}
$$

The same $G^R$ also responds to injection from a lead. With a lead source $s_L$, the eliminated second row becomes $\psi_L=g_L^R(\tau^\dagger\psi_D+s_L)$ and the effective device source is $s_D+\tau g_L^Rs_L$. The response operator in eq. (10) stays the same. Specifying an incident lead wave likewise supplies boundary injection; it does not require changing $G^R$ to an incoming Green's function. This source-and-response construction is derived from the single-particle Schrödinger equation in [Camsari, Chowdhury and Datta, sections 2-3](https://arxiv.org/html/2008.01275v2).

The notebook tests the Schur-complement identity by comparing eq. (10) against the device block of a direct device-plus-finite-lead inverse. The maximum difference is $3.48\times10^{-15}\ \mathrm{eV}^{-1}$.

<details markdown="1">
<summary>Code: the finite-lead Schur-complement check</summary>

Here $z=E+i\eta$, and $N_D,N_L$ are the numbers of retained device and test-lead orbitals. This finite-lead check tests block elimination, not the absence of reflection from a semi-infinite lead.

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

## 5. Why one surface Green's function contains an infinite lead

Equation (10) is small enough to invert, but eq. (9) still contains the inverse of an infinite lead matrix. Which entries of that inverse do we actually use? In a one-orbital contact, the device boundary $\lvert d_0\rangle$ touches only the lead surface site $\lvert\ell_0\rangle$:

$$
\tau=-t_0\lvert d_0\rangle\langle\ell_0\rvert.
$$

Substituting this sparse coupling into eq. (9) gives

$$
\Sigma_L^R
=t_0^2\lvert d_0\rangle
\underbrace{\langle\ell_0\rvert g_L^R\lvert\ell_0\rangle}_{g_s^R(E)}
\langle d_0\rvert.
$$

Although $g_L^R$ is an infinite matrix, multiplication by $\tau$ on both sides selects only one surface-to-surface element:

$$
g_s^R(E)=\langle\ell_0\rvert g_L^R(E)\lvert\ell_0\rangle.
$$

Suppose the lead is uniform, semi-infinite, has on-site energy $\varepsilon$, and nearest-neighbor hopping $-t_0$. In the finite-difference wire of section 1, $\varepsilon=2t_0+U_{\mathrm{lead}}$; a clean lead with $U_{\mathrm{lead}}=0$ therefore still has the band $[0,4t_0]$.

One matrix element is still not the same as one isolated site. Amplitude on the surface can propagate into the rest of the lead, so the rest must enter its response. Apply the split of §4 again, this time treating the surface site $\ell_0$ as the entire device. The remaining chain beginning at $\ell_1$ is identical to the original lead after relabeling. Its own surface Green's function is therefore the same $g_s^R$.

Applying the same elimination once gives the fixed-point equation

$$
\begin{gathered}
b=E+i0^+-\varepsilon,\\[2pt]
g_s^R(E)=\frac{1}{b-t_0^2g_s^R(E)}.
\end{gathered}
\tag{11}
$$

The same self-similarity appears as an infinite continued fraction:

$$
g_s^R=
\cfrac{1}{E^+-\varepsilon-
\cfrac{t_0^2}{E^+-\varepsilon-
\cfrac{t_0^2}{\ddots}}}.
$$

Here $E^+=E+i0^+$. “Semi-infinite” means that the chain has one endpoint but continues indefinitely in the other direction; removing its endpoint therefore leaves the same boundary problem, not a finite chain of a different length.

Multiplication produces a quadratic,

$$
t_0^2(g_s^R)^2-
(E+i0^+-\varepsilon)g_s^R+1=0,
$$

with algebraic roots

$$
\begin{gathered}
b=E+i0^+-\varepsilon,\\[2pt]
g_\pm(E)=\frac{b\pm\sqrt{b^2-4t_0^2}}{2t_0^2}.
\end{gathered}
\tag{12}
$$

Only one branch gives the retarded response. Choosing the same sign in front of a numerical square root at every energy can switch branches. The physical solution $g_s^R$ has the following properties:

1. It is analytic when $\operatorname{Im}E>0$ and has $\operatorname{Im}g_s^R\le0$ on the real axis.
2. It behaves as $g_s^R\sim1/E$ far from the band.
3. Outside the band, the corresponding spatial solution decays into the lead rather than growing toward infinity.

Inside the lead band, parameterize energy as

$$
E=\varepsilon-2t_0\cos ka,
\qquad 0<ka<\pi.
$$

Then $b=-2t_0\cos ka+i0^+$. The roots approach $(-\cos ka\pm i\sin ka)/t_0$. Since $\sin ka>0$, the root with negative imaginary part is

$$
g_s^R(E)=-\frac{e^{ika}}{t_0}.
\tag{13}
$$

What does this complex number tell us about wave propagation? Number sites $n=0,1,\ldots$ **away from the device** on each lead. For a source in the device, eliminate the chain beyond site $n$. Its first site responds to the coupling from $n$ as $\psi_{n+1}=g_s^R(-t_0)\psi_n$. Equation (13) thus gives an outward phase advance of $ka$ per step. In a global coordinate increasing to the right, the wave number is $+k$ on the right lead and $-k$ on the left.

It is useful to define $q=-t_0g_s^R$. Then $q=e^{ika}$ lies on the upper unit semicircle in the ideal $\eta\to0^+$ limit. Outside the band the physical continuation has $\lvert q\rvert<1$; the reciprocal quadratic root has $\lvert q\rvert>1$ and grows into the lead.

```python
def surface_green_scalar(E, t0, eps_lead, eta=1e-9):
    b = (E + 1j * eta) - eps_lead
    disc = np.sqrt(b * b - 4.0 * t0 * t0 + 0j)
    roots = ((b + disc) / (2.0 * t0**2),
             (b - disc) / (2.0 * t0**2))

    # In the propagating band, the retarded root has Im(g_s) < 0.
    for g in roots:
        if g.imag < 0:
            return g

    # At eta=0 outside the band, choose the decaying/asymptotic root.
    return min(roots, key=lambda g: abs(t0 * g))

def lead_self_energy_scalar(E, t0, eps_lead, eta=1e-9):
    """Matched endpoint: sigma^R = t0^2 g_s^R."""
    return t0**2 * surface_green_scalar(E, t0, eps_lead, eta)
```

For a matched interface hopping $\tau=-t_0$, the scalar endpoint self-energy is

$$
\begin{aligned}
\sigma^R&=t_0^2 g_s^R=-t_0e^{ika}\\[2pt]
&=\lambda(E)-i\gamma(E)/2,\\[2pt]
\lambda(E)&=-t_0\cos ka,\\[2pt]
\gamma(E)&=2t_0\sin ka.
\end{aligned}
\tag{14}
$$

The real part $\lambda=\operatorname{Re}\sigma^R$ shifts the boundary resonance condition. The positive broadening

$$
\gamma=-2\operatorname{Im}\sigma^R
$$

measures coupling to propagating escape channels. In matrix form,

$$
\Gamma_\alpha
=i\left(\Sigma_\alpha^R-\Sigma_\alpha^A\right)
\succeq0.
\tag{15}
$$

The notation $\succeq0$ means positive semidefinite: $u^\dagger\Gamma_\alpha u\ge0$ for every device vector $u$. An ideal passive lead can remove amplitude from the device; it cannot amplify it. $\Gamma_\alpha$ has units of energy, not inverse time. For an isolated resonance with exponential decay, its energy linewidth divided by $\hbar$ gives the probability decay rate. A contact matrix entry alone need not equal that linewidth.

Here $\Sigma_\alpha^A=\Sigma_\alpha^{R\dagger}$. For a matrix, the relevant “imaginary part” is defined below. The resulting matrix is Hermitian.

$$
\begin{gathered}
\operatorname{Im}_{H}X=\frac{X-X^\dagger}{2i},\\[2pt]
\Gamma_\alpha=-2\operatorname{Im}_{H}\Sigma_\alpha^R.
\end{gathered}
$$

This is not generally the same as taking the ordinary scalar imaginary part element by element. For the single scalar endpoint $\sigma^R$ used here, the two notions coincide.

For a general interface hopping $t_c$, the robust statement is

$$
\gamma=2\pi\lvert t_c\rvert^2\rho_s,
\qquad
\rho_s=-\frac{1}{\pi}\operatorname{Im}g_s^R,
$$

where $\rho_s$ is the **surface**, not bulk, density of states. The additional identity $\gamma=\hbar\lvert v\rvert/a$ holds for the matched contact $t_c=t_0$ used here; it should not be promoted to a universal formula for arbitrary interfaces.

A uniform chain has the same hopping everywhere, so it is tempting to use the DOS of an infinite wire at the contact. But the end site has only one neighbor in the isolated lead. From eq. (13), its spectral density inside the band is

$$
\rho_s(E)=\frac{\sin ka}{\pi t_0}.
$$

It vanishes at the band edges. By contrast, the translationally invariant bulk density of states per site is

$$
\rho_{\mathrm{bulk}}(E)
=\frac{1}{2\pi t_0\lvert\sin ka\rvert},
$$

and diverges there. There is no contradiction. The bulk DOS counts how densely the allowed wave numbers crowd in energy, whereas the surface DOS also contains the weight of those modes on the endpoint orbital. Open-chain eigenmodes have small endpoint amplitude near a band edge, and that boundary weight cancels the bulk van Hove divergence.

A wave packet concentrated near wave number $k$ has **group velocity**

$$
v(k)=\frac{1}{\hbar}\frac{dE}{dk}
=\frac{2t_0a}{\hbar}\sin ka
$$

For the matched contact and $0<ka<\pi$, this gives $\gamma=2t_0\sin ka=\hbar\lvert v\rvert/a$. Both the broadening and the group velocity vanish at the band edges.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-04-surface-green-function.svg" alt="Closed and open spectral response, real and imaginary parts of the contact self-energy, and the retarded surface root in the complex plane" width="2160" height="3900">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-04-surface-green-function-mobile.svg" alt="Closed and open spectral response, real and imaginary parts of the contact self-energy, and the retarded surface root in the complex plane" width="1000" height="4040">
</div>

*Figure 4.* (a) The same uniform chain has discrete hard-wall levels when isolated and a continuum when matched to the leads. The isolated peaks have a plotting width, not an escape lifetime. (b) The shaded band is where the endpoints can radiate into propagating modes: the broadening is nonzero there, while the real shift can persist outside. (c) The solid branch is outgoing in the band and has $\lvert q\rvert<1$ outside. The dashed reciprocal root would be incoming or growing.

Notice what does **not** happen outside the band. The broadening vanishes because there is no propagating escape channel, but the real self-energy generally remains nonzero because the lead still supports an evanescent boundary response.

A separate device may also host a true bound state outside both lead continua; its occupation is not determined by the two contact Fermi functions alone.

Increasing the plotting parameter $\eta$ in the closed chain broadened the contribution of each eigenstate without moving its center. A real lead contributes a real energy shift as well as a width. We can separate the two effects with a single level.

Keep one orbital at $\varepsilon_0=1.25t_0$ and attach it to one lead. Write the hopping as $\tau$, with magnitude $\lvert t_c\rvert$. The matrix inverse is now just a reciprocal:

$$
\begin{aligned}
\Sigma^R&=|\tau|^2 g_s^R,\\
G^R&=(E-\varepsilon_0-\Sigma^R)^{-1},\\
\rho&=-\operatorname{Im}G^R/\pi .
\end{aligned}
$$

The vertical guide marks the isolated energy. At this energy the real part of the surface response is negative. As coupling grows, the peak moves toward lower energy as well as broadening. Unlike the plotting width in §3, this width survives as $\eta\to0^+$. There is still no second terminal through which to measure a DC transmission.

{% include interactive/article-lab.html id="negf-contact" %}

---

## 6. From the open-device Green's function to transmission

With a single contact, we could ask where an electron might be found in the device. With two contacts we can also ask what fraction of the incident flux reaches the opposite end. Both calculations begin with the same open-device Green's function. At each energy:

1. compute the two lead surface Green's functions;
2. embed their self-energies on the contacted device orbitals;
3. form $\Gamma_L$ and $\Gamma_R$;
4. invert the finite open-device operator to obtain $G^R$;
5. construct spectral functions and transmission.

The available device spectral weight is

$$
A(E)=i(G^R-G^A).
\tag{16}
$$

Within the continuum generated by the contacts and in the $\eta\to0^+$ limit,

$$
\begin{gathered}
A=A_L+A_R,\\[2pt]
A_\alpha=G^R\Gamma_\alpha G^A.
\end{gathered}
\tag{17}
$$

$A_L$ is the device spectral weight associated with scattering states supplied from the left contact; $A_R$ is the analogous right-contact contribution. Neither contains a Fermi function yet. They answer **where states are available**, not **whether those states are occupied**.

The qualification in the previous paragraph matters. At finite numerical $\eta$,

$$
i(G^R-G^A)
=G^R\big(\Gamma_L+\Gamma_R+2\eta I\big)G^A.
$$

The $2\eta I$ term is a regulator, not a third contact. On the ordinary scattering continuum its contribution vanishes as $\eta\to0^+$. At a bound-state pole, however, the two Green's functions on either side can make this term retain a finite **integrated** weight, just as in §3. A state decoupled from both contacts needs a separate occupation rule.

The decomposition follows directly from the inverse-matrix identity

$$
G^R-G^A
=G^R\big[(G^A)^{-1}-(G^R)^{-1}\big]G^A.
$$

Substitution of eq. (10) gives the total broadening in the middle. Splitting that sum into its left and right terms gives eq. (17). Thus $A_L$ and $A_R$ are not extra postulates about the device; they resolve its spectral weight by the injecting contact.

### 6.1 Why the Caroli trace is a probability

The left-injected spectral weight $A_L$ can be large inside the device even when the wave barely reaches the far end. To count what gets out, we need its weight at the right contact and the coupling there to outgoing states. For the reciprocal device considered here, we can equally start from the right and count escape on the left. This gives the following **Caroli formula** for coherent transmission:

$$
\boxed{
T(E)=\operatorname{Tr}
\left[\Gamma_LG^R\Gamma_RG^A\right]
}.
\tag{18}
$$

The trace is the sum of a matrix's diagonal entries. To expose the absolute-square structure, define

$$
X=\Gamma_L^{1/2}G^R\Gamma_R^{1/2}.
$$

The positive matrix square root keeps the eigenvectors of $\Gamma_\alpha$ and replaces each nonnegative eigenvalue by its square root.

Cyclicity of the trace gives

$$
T=\operatorname{Tr}(XX^\dagger)\ge0.
$$

Thus $T$ is a sum of squared, contact-weighted propagation amplitudes between channels. This proves nonnegativity, not yet the upper bound of a probability. That bound additionally uses flux conservation and flux-normalized incident modes. With several incident channels, the total $T$ is a sum of their probabilities and can exceed one; the one-channel $T$ used here cannot.

To read the direction in $X$, start on the right: $\Gamma_R^{1/2}$ weights injection from the right, $G^R$ propagates that amplitude, and $\Gamma_L^{1/2}$ weights collection on the left. The reverse direction has the same transmission in this reciprocal chain.

For the present single-channel chain,

$$
\Gamma_L=\gamma_L\lvert1\rangle\langle1\rvert,
\qquad
\Gamma_R=\gamma_R\lvert N\rangle\langle N\rvert.
$$

Substituting those rank-one matrices into eq. (18) collapses the trace:

$$
T(E)=\gamma_L\gamma_R\lvert G^R_{1N}\rvert^2.
\tag{19}
$$

Here $G^R_{1N}$ is the response at site 1 to a source at site $N$. For injection from the left we would use $G^R_{N1}$. The two entries are equal because the real hopping and diagonal contact terms give a symmetric matrix, even though it is complex. Each $\gamma$ has units of eV and $G^R$ has units of $\mathrm{eV}^{-1}$, so $T$ is dimensionless.

<details markdown="1">
<summary>Checking the probability bound in the one-channel model</summary>

For real hopping, a Hermitian device, propagating leads and $\eta\to0^+$, boundary matching gives the flux-normalized reflection and transmission amplitudes, up to channel phase choices,

$$
\begin{gathered}
r_L=1-i\gamma_LG^R_{11},
\\
t_{RL}=-i\sqrt{\gamma_R\gamma_L}\,G^R_{N1}.
\end{gathered}
$$

This is the single-channel form of the [Green-function/scattering-matrix relation of Fisher and Lee](https://doi.org/10.1103/PhysRevB.23.6851). Real hopping also gives reciprocity, $G^R_{N1}=G^R_{1N}$. Taking the $11$ element of eq. (17) yields

$$
A_{11}=\gamma_L\lvert G^R_{11}\rvert^2+\gamma_R\lvert G^R_{1N}\rvert^2.
$$

Therefore

$$
\begin{aligned}
\lvert r_L\rvert^2
&=1-\gamma_L A_{11}+\gamma_L^2\lvert G^R_{11}\rvert^2\\
&=1-\gamma_L\gamma_R\lvert G^R_{1N}\rvert^2\\
&=1-T.
\end{aligned}
$$

Reflection and transmission exhaust the outgoing flux, so $0\le T\le1$. A finite absorber, an active medium, or omitted outgoing channels would change that argument.

</details>

The central implementation is short:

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

### 6.2 The potential and the Hamiltonian are related, but not identical

What changes in the calculation when a barrier is added? Compare a clean wire with one containing a six-site barrier of height $V_b=0.60\ \mathrm{eV}$. Figure 5 shows the potential and the corresponding $H_D$. The matrix inverted in the code is not $H_D$ itself, but the energy-dependent matrix in eq. (10).

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-05-potential-and-hamiltonian.svg" alt="Single-barrier potential profile and the corresponding tridiagonal transport Hamiltonian" width="2160" height="1500">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-05-potential-and-hamiltonian-mobile.svg" alt="Single-barrier potential profile and the corresponding tridiagonal transport Hamiltonian" width="1000" height="2520">
</div>

*Figure 5.* The barrier raises only the selected diagonal entries from $2t_0$ to $2t_0+V_b$. The off-diagonal hopping remains $-t_0$. The blue dash-dot line $E_{\mathrm{probe}}=0.400\ \mathrm{eV}$ lies below the local barrier bottom and is used later to visualize evanescent tunneling.

Within a locally uniform region of potential energy $U$, the lattice dispersion is

$$
E=U+2t_0(1-\cos ka).
$$

Real $k$ exists only for

$$
U\le E\le U+4t_0.
$$

Thus $E<V_b$ means the wave number inside this barrier is complex. It does **not** mean the wavefunction must be zero there. A finite evanescent segment can connect the propagating solutions on its two sides. Writing $k=i\kappa$ below the local band gives

$$
\cosh(\kappa a)=1+\frac{U-E}{2t_0}.
$$

The exact state inside a finite barrier is a boundary-matched combination of growing and decaying evanescent pieces, not a single exponential. The slope on a logarithmic plot can vary. Yet **the left-incident partial LDOS decreases monotonically inside this single barrier** when only an outgoing wave exists to the right.

Work back from the exit. At the first clean site to the right, the same hopping connects to both neighbors. With only an outgoing plane wave on the right, the equation at that site extends its phase progression one step back to the last barrier site. Those two sites therefore have equal amplitude magnitudes. Inside the barrier, the recurrence and the triangle inequality give

$$
\lvert\psi_{j-1}\rvert \ge
2\cosh(\kappa a)\lvert\psi_j\rvert-\lvert\psi_{j+1}\rvert.
$$

Since $E<U$, the coefficient $2\cosh(\kappa a)$ exceeds two. Whenever $\lvert\psi_{j+1}\rvert\le\lvert\psi_j\rvert$, the amplitude magnitude increases one step to the left. The argument does not extend to a returning wave from a second barrier or to the total LDOS summed over both incident directions.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-06-clean-wire-and-barrier-transport.svg" alt="Transmission and left-injected partial local density of states for a matched clean wire and a single barrier" width="2160" height="1500">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-06-clean-wire-and-barrier-transport-mobile.svg" alt="Transmission and left-injected partial local density of states for a matched clean wire and a single barrier" width="1000" height="2520">
</div>

*Figure 6.* A device identical to its leads has no interface and therefore $T(E)=1$ inside the open band, apart from the singular band-edge limit. The barrier produces reflection, energy-dependent transmission, and a spatially structured **left-injected partial LDOS** $[A_L]_{jj}/(2\pi)$. This is available spectral weight before multiplication by $f_L$; it is not the total occupied density.

The matched-wire result is an especially strong unit test. The notebook sweep uses $\eta=10^{-12}\ \mathrm{eV}$ and obtains $0.999999997\le T\le1.000000000$ across the sampled interior of the band. At finite $\eta$, the leading deficit is $1-T\simeq 2\eta N/\gamma$. Using the default $\eta=10^{-9}\ \mathrm{eV}$ above on 60 sites gives deficits of about $1.1\times10^{-7}$ to $2.5\times10^{-6}$ on the same samples. Larger deviations warrant checking the self-energy sign and endpoint indices. The exact band edge requires a separate limiting argument because the group velocity vanishes there.

### 6.3 What tunneling looks like in real space

For a single traveling wave in a uniform wire, flux is the density times the velocity. At fixed velocity, less amplitude means less flux. Inside the barrier the wave is no longer a single traveling wave. Its amplitude can fall sharply, but in a steady state with no loss, the net flux must be the same on both sides.

Consider one scattering state incident from the left. Here the subscript $L$ labels **where the wave came from**, not the lead coordinates eliminated in §4. Its amplitude on the device sites is

$$
\lvert\psi_L\rangle
=G^R\sqrt{\gamma_L}\lvert1\rangle.
\tag{20}
$$

This normalization is set by the incoming flux, not by requiring unit probability inside the device. Take an energy inside the propagating band of the matched left contact and let $\eta\to0^+$. In the lead coordinate $n$ increasing away from the device, the incoming wave is $a_{\rm in} e^{-ikna}$. Its incident spectral flux has magnitude $\gamma_L\lvert a_{\rm in}\rvert^2$, so unit incident spectral flux requires $\lvert a_{\rm in}\rvert=1/\sqrt{\gamma_L}$. Matching the endpoint converts that incident amplitude into a source of magnitude $\gamma_L\lvert a_{\rm in}\rvert=\sqrt{\gamma_L}$ (the phase does not affect any of the observables below).

The resulting amplitude has units $\mathrm{eV}^{-1/2}$ and factorizes the partial spectral function:

$$
A_L=\lvert\psi_L\rangle\langle\psi_L\rvert.
$$

Consequently,

$$
\rho_{L,j}(E)=\frac{\lvert\psi_{L,j}(E)\rvert^2}{2\pi}
$$

is the left-contact contribution to the LDOS per spin. The directed spectral flux on bond $j\to j+1$ is

$$
\begin{gathered}
\mathcal J_{j\to j+1}^{(L)}(E)\\[2pt]
=-2\operatorname{Im}\!\left[H_{j,j+1}\psi_{L,j+1}\psi_{L,j}^*\right].
\end{gathered}
\tag{21}
$$

To see why the flux is conserved, multiply the Schrödinger equation at an interior site by $\psi_{L,j}^*$ and take the imaginary part. The real on-site energy contributes nothing. The two neighbor terms must cancel: the flux entering the site equals the flux leaving it.

For coherent steady propagation with $\eta\to0^+$, this flux is independent of $j$. At the right contact its value is $\gamma_R\lvert\psi_{L,N}\rvert^2=\gamma_L\gamma_R\lvert G^R_{N1}\rvert^2=T$ in this reciprocal model. This also connects the real-space wave to eq. (19).

Because $\psi_L$ here has units $\mathrm{eV}^{-1/2}$, $\mathcal J^{(L)}(E)$ is **dimensionless**. The particle-number flux per unit energy per spin is $\mathcal J^{(L)}(E)/h$. Multiplying by $f_L(E)$ and integrating over energy gives the occupied left-injected particle flow; it does not turn the LDOS itself into a current.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-07-sub-barrier-scattering-state.svg" alt="Partial local density of states and conserved spectral flux for tunneling through a finite barrier" width="2160" height="1500">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-07-sub-barrier-scattering-state-mobile.svg" alt="Partial local density of states and conserved spectral flux for tunneling through a finite barrier" width="1000" height="2520">
</div>

*Figure 7.* At $E_{\mathrm{probe}}=0.400\ \mathrm{eV}$, the partial LDOS is strongly suppressed through the barrier, yet a nonzero transmitted component survives. The spatial weight changes dramatically while the directed flux stays constant at $T=2.8572\times10^{-3}$.

A single real exponential times a constant phase carries no flux. Inside the finite barrier, the matching conditions at both ends require a combination of the two evanescent solutions. For $\psi_{L,j}=B_-e^{-\kappa ja}+B_+e^{\kappa ja}$, eq. (21) on bonds entirely inside the barrier gives

$$
\mathcal J^{(L)}
=4t_0\sinh(\kappa a)\operatorname{Im}(B_+ B_-^*).
$$

The terms proportional to the squared magnitude of either component alone are real. The nonzero flux comes from their relative phase, and the exponentials cancel in the cross term. This explains the contrast between the two panels of Figure 7: the local weight drops strongly, but the flux does not decay along the barrier.

At equilibrium, an equal right-injected contribution cancels the left-injected flux. An electrical current appears only after the reservoirs occupy the two directions differently.

**Two barriers.** If a wave had just one chance to cross each barrier, we would multiply two small transmission probabilities and expect even less to get through. But part of the wave reflected by the second barrier reflects off the first and tries again. The contributions that reach the right lead after different numbers of round trips must be added as amplitudes before we take the absolute square.

At certain energies the outgoing contributions add in phase, producing a transmission peak. Raise the barriers, then try a wider well. Observe both the position and width of the first peak: either change can affect both. The lower plot aligns peak centers to compare widths; the full spectrum gives their actual energies.

{% include interactive/negf-barrier.html %}

At the default geometry the first peak is near 0.0161265 eV and its full width at half maximum (FWHM) is about 61.3 µeV. The coarse slider advances by 100 µeV. A probe at 0.0161 eV gives $T\approx0.57$, but the peak button selects the unrounded energy and gives $T\approx1$. Use the ΔE control to move away from the exact peak in 0.1 µeV steps. This calculation gives transmission at one energy. Current also depends on how the two reservoirs populate the incoming states.

---

## 7. Nonequilibrium requires occupation information

When $T$ is close to one, an electron arriving at that energy is likely to cross. It does not tell us how many electrons arrive, or from which side. For instance, if both reservoirs supply the same incident flux, even a perfectly transmitting channel carries no net current. At fixed Hamiltonian and retarded contact self-energies, $G^R$, $A_L$, $A_R$, and $T$ are unchanged when only the reservoir occupations change.

For electrons, the Pauli principle allows at most one electron in each one-particle state of a specified spin. The probability that an incoming state of energy $E$ is occupied in reservoir $\alpha$ is the **Fermi function**

$$
\begin{gathered}
x_\alpha=\frac{E-\mu_\alpha}{k_BT_\alpha},\\[2pt]
f_\alpha(E)=\frac{1}{1+e^{x_\alpha}}.
\end{gathered}
\tag{22}
$$

Here $\mu_\alpha$ is the reservoir's chemical potential, more precisely its electrochemical potential when electric potentials are included; $k_B$ is Boltzmann's constant. At zero temperature, states below $\mu_\alpha$ are occupied and states above it are empty. At positive temperature, $f_\alpha(\mu_\alpha)=1/2$, with the transition spread over an energy scale $k_BT_\alpha$. The chemical potential is not the energy of every electron.

At equilibrium $f_L=f_R=f$, so one Fermi function fills the contact-generated spectrum. Out of equilibrium, the device generally cannot be described by a single Fermi function.

The two reservoirs are independent. In a single realization the amplitudes would add, but the relative phase varies at random. The cross terms therefore vanish on averaging. What remains is a sum of **outer products**: multiply each incoming state vector by its conjugate transpose and weight the result by its occupation. For the one-channel state of eq. (20) and its right-injected counterpart,

$$
G^n
=f_L\lvert\psi_L\rangle\langle\psi_L\rvert
+f_R\lvert\psi_R\rangle\langle\psi_R\rvert.
$$

The incident and reflected parts of each wave still interfere. They come from the same source, so averaging over the two reservoirs does not erase their relative phase. Substituting the Green-function expressions for both waves gives the in-scattering self-energy

$$
\Sigma^{\mathrm{in}}
=\Gamma_Lf_L+\Gamma_Rf_R.
\tag{23}
$$

The occupied-state correlation function is

$$
\begin{aligned}
G^n(E)
&=G^R\Sigma^{\mathrm{in}}G^A\\
&=A_Lf_L+A_Rf_R.
\end{aligned}
\tag{24}
$$

“In-scattering” here means injection from a contact; no phonon collision inside the device has been added. The same $\Gamma_\alpha$ describes both escape through that contact and the spectral strength of its incident modes, with $f_\alpha$ selecting how much of that supply is occupied.

The matrix $G^n(E)/(2\pi)$ is the **occupied one-particle density matrix per unit energy, per spin**. Its integral is

$$
C_{ij}=\int\frac{dE}{2\pi}\,G^n_{ij}(E).
$$

For a pure state, the corresponding matrix is $\psi_i\psi_j^*$. For many independently occupied states, their outer products are summed with their occupations. Thus $C_{jj}$ is the expected occupation of site $j$ for one spin, while off-diagonal entries retain phase information between sites. Unlike a density matrix normalized for exactly one particle, $\operatorname{Tr}C$ is the expected number of electrons of that spin. This is the scattering-state construction of density used in [Waintal et al., section 7.1](https://arxiv.org/html/2407.16257v2).

<details markdown="1">
<summary>A one-orbital example: the same resonance can have different occupations</summary>

Let a device contain one orbital of energy $\epsilon_d$. Approximate its two contact self-energies as constants over the resonance,

$$
\begin{gathered}
\sigma_\alpha^R=\lambda_\alpha-i\gamma_\alpha/2,
\\
\tilde\epsilon_d=\epsilon_d+\lambda_L+\lambda_R,
\\
\gamma=\gamma_L+\gamma_R>0.
\end{gathered}
$$

All matrices are now scalars:

$$
\begin{gathered}
G^R=\frac{1}{E-\tilde\epsilon_d+i\gamma/2},
\\
A=\frac{\gamma}{(E-\tilde\epsilon_d)^2+(\gamma/2)^2},
\end{gathered}
$$

$$
\begin{gathered}
G^n=A\,f_{\mathrm{eff}},
\\
f_{\mathrm{eff}}=
\frac{\gamma_Lf_L+\gamma_Rf_R}{\gamma_L+\gamma_R}.
\end{gathered}
$$

With equal coupling and $f_L\simeq1,\ f_R\simeq0$ across a narrow peak, $G^n\simeq A/2$. The resonance is half occupied per spin, approximately one electron including both spins. At equilibrium, $f_L=f_R$; if their common chemical potential lies well above this peak, the orbital is nearly fully occupied per spin and the net current is zero. The resonance in $A$ did not have to move in either case.

In this single-level model with constant contact self-energies, transmission and spectral weight both peak at the shifted level energy. It is tempting to read the occupation off that same peak. But transfer requires both contacts, whereas a level can fill from the left even if it hardly drains to the right.

Set $f_L=1$ and $f_R=0$ across the peak. Swap the two contact couplings while holding $\tilde\epsilon_d$ and $\gamma$ fixed. The Caroli numerator depends on their product, so the entire $T(E)$ curve stays the same. In particular, both $\gamma_L:\gamma_R=3:1$ and $1:3$ give the same peak.

$$
T(\tilde\epsilon_d)
=\frac{4\gamma_L\gamma_R}{(\gamma_L+\gamma_R)^2}
=\frac{3}{4}.
$$

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-single-level-contact-swap.svg" alt="Swapping the contacts leaves the transmission peak at 0.75 but reduces the occupied fraction of the spectrum from 0.75 to 0.25." width="1880" height="730">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-single-level-contact-swap-mobile.svg" alt="Swapping the contacts leaves the transmission peak at 0.75 but reduces the occupied fraction of the spectrum from 0.75 to 0.25." width="860" height="1360">
</div>

*Figure 7a.* $A_{\max}$ is the maximum of the spectral function. As the injecting left contact takes a smaller share of the coupling, $G^n/A=f_{\mathrm{eff}}$ falls from $3/4$ to $1/4$. Devices with identical transmission can hold different amounts of charge.

The constant-self-energy form is a local approximation to a broad contact band, not an exact description across a finite band's edges.

</details>

<details markdown="1">
<summary>Source correlations and the lesser Green's-function notation</summary>

Using the spectral normalization of eq. (20), let $\lvert\psi\rangle=G^R\lvert s\rangle$ and $\langle ss^\dagger\rangle=\Sigma^{\mathrm{in}}$. Taking the averaged outer product gives

$$
\langle\psi\psi^\dagger\rangle
=G^R\Sigma^{\mathrm{in}}G^A.
$$

The brackets average independently populated incident sources; they do not turn coherent propagation inside the device into a classical trajectory model. This is the contact-only, steady-state form of the Keldysh relation in [Camsari, Chowdhury and Datta, section 3](https://arxiv.org/html/2008.01275v2).

The conventional **lesser Green's function** $G^<$ is a two-time electron correlation function, whose stationary energy representation records the occupied spectrum. The convention here is

$$
G^n=-iG^<.
$$

This relation translates notation; it does not introduce another occupation assumption.

</details>

The conceptual separation is now complete:

```text
A_alpha(E): where contact-alpha scattering states have spectral weight
f_alpha(E): whether contact alpha occupies those states
G^n(E):     the resulting occupied spectral weight inside the device
```

The corresponding code mirrors the algebra:

```python
def in_scattering(Gamma_L, Gamma_R, f_L, f_R):
    return Gamma_L * f_L + Gamma_R * f_R

def electron_correlation(GR, Sigma_in):
    return GR @ Sigma_in @ GR.conj().T

def bond_current_integrand(H, Gn, i):
    return -2.0 * np.imag(H[i, i + 1] * Gn[i + 1, i])
```

The site occupation, including twofold spin degeneracy, is

$$
n_j=2\int\frac{dE}{2\pi}[G^n(E)]_{jj}.
\tag{25}
$$

In other words, $n_j=2C_{jj}$ is the expected number of electrons in one site cell. In this one-dimensional discretization $n_j/a$ is a line density; a three-dimensional volume density would require a transverse geometry.

We report positive current in the direction of electron flow toward increasing site number. The current across a nearest-neighbor bond is

$$
\begin{gathered}
\mathcal J_j(E)=-2\operatorname{Im}[H_{j,j+1}G^n_{j+1,j}(E)],\\[2pt]
I_{j\to j+1}=\frac{2e}{h}\int\mathcal J_j(E)\,dE.
\end{gathered}
\tag{26}
$$

Why does an off-diagonal element appear? For a normalized wavefunction, differentiate $\lvert\psi_j\rvert^2$ using $i\hbar\dot\psi_j=\sum_kH_{jk}\psi_k$. The real on-site term cancels; only the two neighboring hopping terms change the probability at site $j$. Averaging this result over occupied states gives the particle-number flow per spin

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

$J^{\mathrm{part}}$ has units of particles per second, unlike the dimensionless spectral weight $\mathcal J(E)$ in eq. (21). Substituting $C=\int G^n\,dE/(2\pi)$, using $h=2\pi\hbar$, and multiplying by $2e$ for spin and the chosen electron-flow current convention gives eq. (26).

For real hopping $-t_0$, a real standing wave gives zero imaginary part and zero flow. A right-moving wave $\psi_j\propto e^{ikja}$ with $0<ka<\pi$ instead gives a positive flow proportional to $\sin ka$. The phase relation between neighboring sites (not the size of the diagonal population alone) determines the current. Multiplying $n_j$ by $-e$ gives the charge in its cell.

<details markdown="1">
<summary>The same occupation matrix in operator notation</summary>

The operator $c_j^\dagger$ creates an electron at site $j$, and $c_j$ removes one, for a specified spin. The occupation operator is $\hat n_j=c_j^\dagger c_j$, and $C_{ij}=\langle c_j^\dagger c_i\rangle$. The Heisenberg equation for $\hat n_j$ gives the same continuity equation: only hopping terms involving site $j$ contribute to its commutator. This is another derivation, not an additional model assumption.

</details>

In the exact $\eta\to0^+$ stationary coherent problem there is no accumulation in any interior site. The accumulation term in the continuity equation therefore vanishes, and every internal bond carries the same integrated current.

A finite $\eta$ can act as a weak absorber throughout the device. If the current varies between bonds, first check its dependence on $\eta$, the direction and indices of each hopping term, missing sources or sinks, and numerical accuracy. With $\eta\to0^+$ and elastic coherent transport, the cancellation holds **at each energy**. Using the same coarse quadrature on every bond can give the same wrong answer everywhere.

The two factors of two in eq. (26) have different origins. The factor in $2e/h$ counts the two spin states. The factor in $\mathcal J_j$ comes from combining a hopping term and its Hermitian conjugate in the continuity equation. For a single spin, replace $2e/h$ by $e/h$ and leave $\mathcal J_j$ unchanged.

### 7.1 Recovering Landauer from the correlation function

Take a bond and count electron flow to the right as positive. Equation (21) gives the spectral flux for injection from the left. Injection from the right reverses the sign and, by reciprocity here, has the same transmission probability. The two reservoirs are independent. Equation (24) adds their correlation matrices with weights $f_L$ and $f_R$. Since the bond current in eq. (26) is linear in $G^n$, we may add their fluxes with exactly those weights:

$$
\begin{aligned}
\mathcal J_L(E)&=+T(E),\\
\mathcal J_R(E)&=-T(E),\\
\mathcal J_{\rm net}(E)
&= f_L\mathcal J_L+f_R\mathcal J_R\\
&= T(E)[f_L(E)-f_R(E)] .
\end{aligned}
$$

Integrate over energy and include both spins, using the electron-flow convention of eq. (26):

$$
\begin{gathered}
\Delta f(E)=f_L(E)-f_R(E),\\[2pt]
I=\frac{2e}{h}\int T(E)\,\Delta f(E)\,dE.
\end{gathered}
\tag{27}
$$

This is the **Landauer current**. Even perfect transmission carries no net current at equilibrium. Exchanging the reservoirs while keeping the Hamiltonian fixed reverses the sign of the current.

<details markdown="1">
<summary>Check the same result at the left terminal</summary>

At the left contact, count injection into the device and subtract escape back into that contact. In the coherent two-terminal model the [terminal current formula](https://arxiv.org/html/2008.01275v2) reads

$$
\begin{aligned}
S_{\rm in}&=\Sigma_L^{\rm in}(A_L+A_R),\\
S_{\rm out}&=\Gamma_L G^n,\\
I_L&=\frac{2e}{h}\int dE\,\mathrm{Tr}
  [S_{\rm in}-S_{\rm out}] .
\end{aligned}
$$

Insert $\Sigma_L^{\rm in}=\Gamma_L f_L$ and eq. (24). The terms containing $A_L f_L$ cancel. The remaining trace is the Caroli expression because $A_R=G^R\Gamma_R G^A$.

$$
\begin{aligned}
\operatorname{Tr}[S_{\rm in}-S_{\rm out}]
&=(f_L-f_R)\operatorname{Tr}[\Gamma_L A_R]\\
&=(f_L-f_R)T(E).
\end{aligned}
$$

</details>

The notebook stores energy grids in eV while $h$ is in joule-seconds. Therefore the numerical prefactor is

$$
\begin{gathered}
\frac{2e}{h}J_{\mathrm{per\,eV}},\\[2pt]
J_{\mathrm{per\,eV}}=1.602176634\times10^{-19}\ \mathrm{J/eV}.
\end{gathered}
$$

The symbol $e>0$ denotes the magnitude of the elementary charge. The notebook calls $I>0$ the left-to-right **electron-flow** direction when $f_L>f_R$. Conventional signed charge current points oppositely because an electron carries charge $-e$.

Where does the factor $1/h$ come from? To count states, put a long segment of the ideal lead of length $L$ under periodic boundary conditions. This is a counting device, not a new boundary condition on the open system. The allowed wave numbers are spaced by $2\pi/L$. For one spin and one right-moving branch, there are $(L/2\pi)\,dk$ states in an interval $dk$. Each occupied plane wave has uniform probability per unit length $1/L$ and contributes a particle flux $v/L$. Multiplying the number of states per unit energy by that flux gives

$$
\frac{L}{2\pi}\frac{dk}{dE}\frac{v}{L}
=\frac{1}{2\pi\hbar}=\frac1h,
$$

because $v=(1/\hbar)dE/dk$. The large DOS of a slow mode is canceled by its small crossing rate. Transmission multiplies this incident flux, the opposite reservoir contributes the subtraction, and the two spins give the prefactor $2e/h$.

If we hold the incident flux fixed and reduce reflection, more electrons get through. If we think of resistance only as the result of reflection, a perfectly transmitting wire should have zero resistance. But the voltage we control is the difference between the two reservoirs. How much **additional** current can they supply when we increase it slightly?

Even a perfect channel can pass only the flux it receives. Equal incident fluxes from the two sides cancel, and a small voltage changes their balance appreciably only near the Fermi level. The state count above tells us how much extra flux is available in that energy interval.

**Conductance** is the small-change ratio of current to applied voltage, $\mathcal G=dI/dV$, rather than the probability $T$. At equal reservoir temperatures and a small electrochemical-potential difference $\Delta\mu=e\,\Delta V$,

$$
f_L(E)-f_R(E)
\simeq-\frac{\partial f}{\partial E}\,\Delta\mu.
$$

At zero temperature, $f$ is a step at the common equilibrium Fermi energy $E_F=\mu$, so $-\partial f/\partial E$ becomes $\delta(E-E_F)$. The delta function has unit area and selects the integrand at $E_F$. Linearizing eq. (27) therefore gives

$$
\mathcal G
=\left.\frac{dI}{dV}\right\rvert_{V=0}
=\frac{2e^2}{h}T(E_F).
$$

With $E_F$ inside the band, the matched wire's $T(E_F)=1$ gives

$$
\begin{gathered}
\mathcal G_0=\frac{2e^2}{h}=77.4809\ \mu\mathrm{S},\\[2pt]
R_0=\mathcal G_0^{-1}=12.9064\ \mathrm{k}\Omega.
\end{gathered}
$$

This is a two-terminal resistance, including the contacts; it does not imply dissipative collisions inside the perfectly transmitting device. The conductance quantum follows from the occupation imbalance and mode flux, not from dividing the calculated transmission by an arbitrary normalization.

---

## 8. Example A: a fixed spectrum filled by two reservoirs

A matched wire and a double barrier can both transmit nearly perfectly at one energy. The wire does so across a band, the double barrier only near a resonance. To see what that difference means for current, place a bias window around a single peak.

The 100-site device has two $0.40\ \mathrm{eV}$ barriers, each three sites thick, around a 16-site well. The device Hamiltonian, both lead bands, and all retarded self-energies remain fixed while $\mu_L$ and $\mu_R$ are placed on opposite sides of one resonance.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-08-example-a-double-barrier.svg" alt="Double-barrier potential-energy profile for the fixed-spectrum resonant-tunneling example" width="2160" height="800">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-08-example-a-double-barrier-mobile.svg" alt="Double-barrier potential-energy profile for the fixed-spectrum resonant-tunneling example" width="1000" height="1100">
</div>

*Figure 8.* The plotted line is $U_j$, not the Hamiltonian diagonal $2t_0+U_j$. Openness enters later through endpoint self-energies; it is not drawn as an imaginary potential in the device interior.

### 8.1 From a closed-well level to an open resonance

If the two barriers were infinitely high, the well would have discrete bound levels. Finite barriers couple those modes to left- and right-going continua.

For an isolated resonance $r$, let $\lvert\phi_r\rangle$ be the associated mode, normalized over the device region. It is concentrated in the well but has tails through the finite barriers to the contact endpoints. If the contact self-energies vary slowly across its width, the projected partial linewidths are approximately

$$
\Gamma_{\alpha,r}\simeq
\langle\phi_r\rvert\Gamma_\alpha(E_r)\lvert\phi_r\rangle,
\qquad \alpha=L,R.
$$

Under the same isolated-resonance approximation, the analytically continued device Green's function has a pole near

$$
\mathcal E_r\simeq E_r-\frac{i}{2}\Gamma_r,
\qquad
\Gamma_r\simeq\Gamma_{L,r}+\Gamma_{R,r}.
$$

Here $E_r$ is the contact-shifted resonance energy. This complex pole is not an extra complex eigenvalue of the full Hermitian device-plus-leads Hamiltonian; it belongs to the analytic continuation of the projected open-device response. Strongly energy-dependent or overlapping resonances require going beyond this simple projection.

Near an isolated resonance, the transmission has the Breit-Wigner form

$$
T(E)\approx
\frac{\Gamma_{L,r}\Gamma_{R,r}}
{(E-E_r)^2+(\Gamma_r/2)^2}.
\tag{28}
$$

This follows by keeping one mode in the Green's function,

$$
G^R(E)\simeq
\frac{\lvert\phi_r\rangle\langle\phi_r\rvert}
{E-E_r+i\Gamma_r/2},
$$

and inserting it into the Caroli trace. The contact projections in the numerator become $\Gamma_{L,r}$ and $\Gamma_{R,r}$. The approximation neglects neighboring resonances and any important nonresonant transmission background.

At the resonance energy,

$$
T(E_r)=
\frac{4\Gamma_{L,r}\Gamma_{R,r}}
{(\Gamma_{L,r}+\Gamma_{R,r})^2}.
$$

This reaches one for symmetric left and right coupling. At $E_r\approx0.141\ \mathrm{eV}$ a single barrier alone transmits only about 0.07 at that same energy. With both barriers present, repeated phase-coherent reflections in the well can add constructively, much like a Fabry-Pérot cavity.

The probability lifetime is approximately

$$
t_{\mathrm{life},r}\simeq\frac{\hbar}{\Gamma_r}.
$$

$\Gamma_r$ is an energy linewidth; the decay rate is $\Gamma_r/\hbar$. Using a distinct symbol $t_{\mathrm{life},r}$ avoids confusing the lifetime with the interface coupling matrix $\tau$. The full width at half maximum (FWHM) is the energy separation between the two points at half the peak height.

The factor of two is fixed by time evolution:

$$
\begin{gathered}
e^{-i(E_r-i\Gamma_r/2)t/\hbar}
\\
=e^{-iE_rt/\hbar}e^{-\Gamma_rt/(2\hbar)}.
\end{gathered}
$$

The **probability**, the squared magnitude, decays as $e^{-\Gamma_rt/\hbar}$. In the same Lorentzian approximation, the half-height points are $E_r\pm\Gamma_r/2$, so the FWHM is $\Gamma_r$. A symmetric resonance can remain unit height as coupling weakens, but its width and integrated area shrink. A tall transmission peak need not carry a large integrated current.

Refining the resonances over the calculator's $0.001$-$0.600\ \mathrm{eV}$ range gives

$$
\begin{aligned}
E_r\approx{}&0.01613,\ 0.06387,\ 0.14131,\\
            &0.24526,\ 0.37135,\ 0.51460\ \mathrm{eV}.
\end{aligned}
$$

These values use a fixed lattice spacing of $a=1\ \mathrm{nm}$. With the physical barrier and well widths held fixed, reducing $a$ to $0.25\ \mathrm{nm}$ changes the first FWHM from about $61.3$ to $49.5\ \mu\mathrm{eV}$ and the sixth resonance from $0.515$ to $0.548\ \mathrm{eV}$. The energy-mesh and $\eta$ checks in Section 8.2 do not measure this spatial discretization error.

The original notebook's peak-detection list missed the narrow first resonance near $0.01613\ \mathrm{eV}$. We select the resonance near $0.14131\ \mathrm{eV}$ and set

$$
\begin{gathered}
E_{\mathrm{res}}=0.1413\ \mathrm{eV},\\
\mu_L=0.201\ \mathrm{eV},\\
\mu_R=0.081\ \mathrm{eV},\\
k_BT=0.005\ \mathrm{eV}=5\ \mathrm{meV}.
\end{gathered}
$$

The displayed energies are rounded. The calculation uses the refined $E_{\mathrm{res}}=0.14131276097\ \mathrm{eV}$ with $\mu_L=E_{\mathrm{res}}+0.06\ \mathrm{eV}$ and $\mu_R=E_{\mathrm{res}}-0.06\ \mathrm{eV}$. The thermal energy $k_BT=5\ \mathrm{meV}$ corresponds to about $58\ \mathrm{K}$.

### 8.2 Available spectrum is not occupied spectrum

Project the two partial spectral functions onto the well region $W$:

$$
\begin{gathered}
\rho_{W,L}(E)=\frac{1}{2\pi}\sum_{j\in W}[A_L(E)]_{jj},\\[2pt]
\rho_{W,R}(E)=\frac{1}{2\pi}\sum_{j\in W}[A_R(E)]_{jj}.
\end{gathered}
$$

Those functions describe available left- and right-connected well states. Occupied spectral weight is instead

$$
f_L\rho_{W,L}+f_R\rho_{W,R}.
$$

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-09-example-a-spectral-bookkeeping.svg" alt="Available and occupied well spectral weight decomposed by the injecting contact" width="1944" height="1301">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-09-example-a-spectral-bookkeeping-mobile.svg" alt="Available and occupied well spectral weight decomposed by the injecting contact" width="919" height="2270">
</div>

*Figure 9.* The same fixed resonances are available to both contacts. The chemical potentials change only how the two reservoirs fill that spectrum, as in $G^n=A_Lf_L+A_Rf_R$. The vertical axis is a spectral density per spin; integrating the occupied spectrum and multiplying by the spin degeneracy of two gives the total well occupation.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-10-example-a-transport-summary.svg" alt="Transmission, LDOS, contact-resolved occupation, and spectral current for the fixed-spectrum resonant-tunneling example" width="1944" height="2183">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-10-example-a-transport-summary-mobile.svg" alt="Transmission, LDOS, contact-resolved occupation, and spectral current for the fixed-spectrum resonant-tunneling example" width="906" height="4221">
</div>

*Figure 10.* Panel (a) resolves the narrow first resonance as well as the higher transmission peaks and marks the main occupation window. Panel (b) shows the quasi-bound well modes in the LDOS. Panel (c) separates the energy-integrated site occupation into contributions from the two contacts. Panel (d) shows that current is the **area** of $dI/dE$. Panels (c) and (d) use the resonance-local integration grid described below.

Keep the geometry of Figure 8 fixed. Both sliders measure chemical potential from the third peak, $E_3$. Select **Equal reservoirs**. The transmission peaks remain, but the two Fermi curves coincide and the current spectrum vanishes. Restore **Example A**, then select **Exchange contacts**. Only the chemical potentials are exchanged: the Fermi curves trade places, and the signed current spectrum flips about zero. With **Below peak 3**, both chemical potentials lie below the third peak, so its contribution falls sharply.

{% include interactive/article-lab.html id="negf-window" %}

Two energy samples can straddle an entire narrow resonance and miss its area. A sample right at the peak can give the opposite error if we assign that height to a wide interval. The integrable but rapidly varying structure near a one-dimensional band edge also needs fine sampling.

<details markdown="1">
<summary>Resolving a narrow resonance: energy meshes, weights and cutoffs</summary>

The original notebook combines a geometric mesh near the emitter band bottom with a linear mesh over the occupied range. Refining a peak's position, however, does not ensure that its area is integrated accurately. The first resonance has a FWHM of about $61.3\ \mu\mathrm{eV}$, while the original 3,000-point linear mesh has a spacing of about $83.5\ \mu\mathrm{eV}$. That mesh does not converge the well occupation.

The recalculation below supplements the global mesh with linewidth-based local meshes. Each covers $20\,\mathrm{FWHM}$ on either side of a peak, with spacing $\mathrm{FWHM}/(100r)$. The upper limit is extended to $E_{\max}=\mu_L+18k_BT$ to include the Fermi tail. Grid resolution $r$, the upper cutoff, and the numerical $\eta$ are varied separately when checking convergence.

For a nonuniform mesh $E_0<\cdots<E_{M-1}$, the trapezoidal rule can be written as $\int dE\,F(E)\simeq\sum_iw_iF(E_i)$ with

$$
\begin{gathered}
w_0=\frac{E_1-E_0}{2},\\[2pt]
w_i=\frac{E_{i+1}-E_{i-1}}{2},\\[2pt]
w_{M-1}=\frac{E_{M-1}-E_{M-2}}{2}.
\end{gathered}
$$

Writing the weights explicitly makes it difficult to accidentally integrate an array as though its samples were equally spaced:

```python
E_res = 0.141312760965677
mu_L, mu_R, kT = E_res + 0.06, E_res - 0.06, 0.005

# (peak center, FWHM), in eV; resolve all four resonances in the integral.
peak_data = [
    (0.016126494083, 6.12837580566e-5),
    (0.063869428566, 5.35092219254e-4),
    (0.141312760935, 2.09218053569e-3),
    (0.245260414529, 6.10631008345e-3),
]
r = 16                       # compare with r=8 to check convergence
E_max = mu_L + 18 * kT        # include the Fermi tail beyond the main window
parts = [
    np.geomspace(1e-10, 1e-3, 400 * r, endpoint=False),
    np.linspace(1e-3, E_max, 3000 * r + 1),
]
for center, width in peak_data:
    local = center + width * np.linspace(-20, 20, 4000 * r + 1)
    parts += [local[(local > 1e-10) & (local < E_max)], np.array([center])]
E = np.unique(np.concatenate(parts))

# Each weight accounts for the unequal spacing of this nonuniform mesh.
w = np.empty_like(E)
w[0], w[-1] = 0.5 * (E[1] - E[0]), 0.5 * (E[-1] - E[-2])
w[1:-1] = 0.5 * (E[2:] - E[:-2])

# Density accumulation inside the existing energy loop that computes Gn:
n_per_spin += w[iE] * np.diag(Gn).real / (2.0 * np.pi)

# After that loop: T_E stores transmission on this same E grid.
n_site = 2.0 * n_per_spin                 # apply spin degeneracy once
f_L_E = 1.0 / (1.0 + np.exp((E - mu_L) / kT))
f_R_E = 1.0 / (1.0 + np.exp((E - mu_R) / kT))
I = current_prefactor_A_per_eV * np.sum(w * T_E * (f_L_E - f_R_E))
```

Here `current_prefactor_A_per_eV` already contains the spin factor and the eV-to-joule conversion; multiplying by another two would be an error. The same energy samples and the same weights are used for density, bond current, and terminal current, so discrepancies among them remain meaningful diagnostics rather than quadrature artifacts.

</details>

Using this grid with $\eta=10^{-9}\ \mathrm{eV}$ gives

$$
I_{\mathrm{Landauer}}\approx263.0911\ \mathrm{nA},
$$

with a mean bond current of $263.0919\ \mathrm{nA}$ and relative spatial spread $5.30\times10^{-5}$. Integrating the occupied well spectrum and summing the well-site occupations both give **about $4.87203$ electrons**; their difference is below $10^{-14}$ electrons. The original coarse-grid value of about $4.88246$ electrons was not quadrature-converged. The small increase in current comes from extending the cutoff from $\mu_L+10k_BT$ to $\mu_L+18k_BT$ and retaining the remaining Fermi tail.

Agreement between two calculations on the same mesh checks the algebra; mesh convergence needs a separate check. Increasing $r$ from 8 to 16 changes the well occupation by $3.88\times10^{-7}$ electrons. Extending the upper limit from $\mu_L+18k_BT$ to $\mu_L+22k_BT$ changes it by $1.82\times10^{-8}$ electrons. The Landauer current changes by less than $10^{-7}\ \mathrm{nA}$ in either check.

The regulator can be checked separately as well. On the same refined mesh, the $\eta\to0^+$ limit gives about $4.87211$ electrons and $263.0914\ \mathrm{nA}$, with bond and Landauer currents agreeing to numerical precision. The small discrepancy at finite $\eta$ comes from the numerical absorption discussed earlier.

Example A separates two questions. The fixed $H_D$ and retarded lead self-energies determine $G^R$. The difference between $f_L$ and $f_R$ determines how much of the transmission spectrum contributes to the net current. Hold $\mu_L$ and the temperature fixed and lower $\mu_R$. At every energy, $f_L-f_R$ can only increase or stay the same. With $T(E)$ fixed and nonnegative, widening the bias window this way cannot reduce the current.

In a real device the applied voltage can also change the potential in the well. What if the resonance moves as the window widens?

---

## 9. Example B: voltage-dependent resonances and NDR

A real voltage can also reshape the one-particle potential and shift a contact band. Example B represents that effect with an imposed electron potential-energy profile $U=-e\phi$ corresponding to an assumed linear electrostatic drop; it is not a self-consistent Poisson solution.

For positive bias in this example, the left contact supplies the dominant incident population and is called the **emitter**; the right contact is the **collector**. These are contact roles, not additional regions inside the device.

This is a separate, narrower-well device with 90 sites, two $0.45\ \mathrm{eV}$ barriers each three sites thick, and an 8-site well.

The resolved zero-bias resonances are

$$
E_r(0)\approx0.0504,\ 0.1946,\ 0.4109\ \mathrm{eV}.
$$

The operating point deliberately puts the Fermi level $15\ \mathrm{meV}$ below the lowest resonance:

$$
\begin{aligned}
E_F&=E_1(0)-0.015\ \mathrm{eV}\\[2pt]
&=0.0354\ \mathrm{eV},\\[2pt]
k_BT&=0.003\ \mathrm{eV}\\[2pt]
T&\approx35\ \mathrm{K}.
\end{aligned}
$$

Thus the lowest resonance begins $15\ \mathrm{meV}$ above the emitter Fermi level. Few incident electrons are available there at low temperature. Lowering the resonance brings it into the occupied part of the emitter band. Lower it far enough, however, and it approaches the bottom of that band. Below the band edge the emitter has no propagating states to inject.

For this bias array use Python's zero-based site labels $j=0,\ldots,N-1$, rather than the $1,\ldots,N$ labels used in the endpoint formulas. The left endpoint has no added potential energy and the right endpoint shifts by $-eV$. The profile is

$$
U_j^{\mathrm{bias}}(V)
=-eV\frac{j}{N-1}.
$$

Because the arrays store energy in eV, the numerical implementation is simply

$$
U_j^{\mathrm{bias}}[\mathrm{eV}]
=-V[\mathrm{V}]\frac{j}{N-1}.
\tag{29}
$$

Multiplying the eV array by the SI charge again would be a unit error. In physical energy units, the right lead and its reservoir move consistently as $\varepsilon_R(V)=\varepsilon_L-eV$ and $\mu_R(V)=E_F-eV$. When energies are recorded numerically in eV and $V$ in volts, this becomes

$$
\begin{gathered}
\varepsilon_R[\mathrm{eV}]=\varepsilon_L[\mathrm{eV}]-V[\mathrm{V}],\\
\mu_R[\mathrm{eV}]=E_F[\mathrm{eV}]-V[\mathrm{V}],\\
\mu_L[\mathrm{eV}]=E_F[\mathrm{eV}].
\end{gathered}
\tag{30}
$$

Thus $\mu_R$ remains at the same filling relative to the shifted right-lead band bottom. The voltage is not applied twice.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-11-example-b-bias-profile.svg" alt="Zero-bias and finite-bias double-barrier potential-energy profiles with shifted contact references" width="1944" height="832">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-11-example-b-bias-profile-mobile.svg" alt="Zero-bias and finite-bias double-barrier potential-energy profiles with shifted contact references" width="900" height="1139">
</div>

*Figure 11.* The linear ramp is an input assumption, not the output of a Poisson solver. It tilts the well and barriers while the collector energy reference shifts downward.

### 9.1 Why the sweep can be reduced from $O(N^3)$ to $O(N)$ per point

The voltage-energy map needs many evaluations of $T(E,V)$. Inverting a dense matrix at each point costs $O(N^3)$ and gives the response between every pair of sites. For endpoint contacts, eq. (19) needs only $G^R_{1N}$. The device operator

$$
\begin{aligned}
\mathcal A(E,V)&=(E+i0^+)I-H_D(V)\\[2pt]
&\quad-\Sigma_L^R-\Sigma_R^R.
\end{aligned}
$$

is tridiagonal. Multiplying its inverse by $\mathbf e_N$, the unit vector on the last site, picks out the last column. Instead of forming the inverse, solve

$$
\mathcal A\mathbf x=\mathbf e_N;
$$

then $x_1=G^R_{1N}$. A banded solve obtains this element in $O(N)$ work.

<details markdown="1">
<summary>Code: endpoint transmission with a tridiagonal solve</summary>

```python
from scipy.linalg import solve_banded

def transmission_fast(E, N, t0, U, eps_L, eps_R, eta=1e-9):
    sigma_L = lead_self_energy_scalar(E, t0, eps_L, eta)
    sigma_R = lead_self_energy_scalar(E, t0, eps_R, eta)

    diag = ((E + 1j * eta) - (2.0 * t0 + U)).astype(complex)
    diag[0]  -= sigma_L
    diag[-1] -= sigma_R

    # A has +t0 on both off-diagonals because H has -t0.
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

At $E=0.09\ \mathrm{eV}$, the fast and dense calculations differ by only $4.61\times10^{-19}$ in absolute transmission.

### 9.2 Why more voltage can produce less current

For each bias, the current is still

$$
\begin{gathered}
\Delta f=f_L(E)-f_R(E),\\[2pt]
I(V)=\frac{2e}{h}\int T(E,V)\,\Delta f\,dE.
\end{gathered}
\tag{31}
$$

The voltage changes both the reservoirs and the device. Separate the two effects by first holding $T$ fixed. As $V$ rises, $\mu_R$ falls while $f_L$ and the temperature stay fixed. At each energy, $f_R$ can only decrease or stay the same. Since $T\ge0$, this change alone cannot reduce the current. In the actual calculation the potential profile and the collector band also shift. Differentiating the product in the integral makes the two contributions explicit:

$$
\begin{aligned}
\frac{dI}{dV} &= S_{\rm occ}+S_T,\\
S_{\rm occ}&=\frac{2e}{h}\int dE\,T\,\partial_V(f_L-f_R),\\
S_T&=\frac{2e}{h}\int dE\,(\partial_V T)(f_L-f_R).
\end{aligned}
$$

The dashed curve in Figure 12(b) is $S_{\rm occ}$ evaluated with the transmission at each bias, not the slope of a second device. It never goes negative. The full slope turns negative only when the transmission term more than offsets this gain. The integrand itself is, apart from the constant prefactor,

$$
\begin{gathered}
\text{current integrand}\\[2pt]
=T(E,V)\,[f_L(E)-f_R(E)].
\end{gathered}
$$

The current is the energy area under this integrand, not the value of the integrand at one favorable point.

Let $E_{c,\alpha}=\varepsilon_\alpha-2t_0$ denote the bottom of lead $\alpha$'s propagating band. Unlike the on-site matrix element $\varepsilon_\alpha$, this is the lowest energy at which that lead has propagating modes. At zero temperature, with $\mu_L\ge\mu_R$ and $\eta\to0^+$, the energy integral is supported only on the intersection

$$
\begin{gathered}
[\mu_R,\mu_L]\\[2pt]
\cap [E_{c,L},E_{c,L}+4t_0]\\[2pt]
\cap [E_{c,R},E_{c,R}+4t_0].
\end{gathered}
$$

The first interval is the reservoir occupation window; the other two are the propagating bands of the contacts. At zero temperature, the current integrand vanishes at energies outside this intersection. Even if a peak's centre lies outside, any tail remaining inside can still contribute. At finite temperature the sharp occupation-window edges are rounded, but propagating states in both leads are still required.

This intersection distinguishes three different ways a resonance can stop carrying current: it can leave the occupation window, leave the emitter band, or leave the collector band.

When the lowest resonance enters the population-difference window and aligns with propagating emitter states, the current rises. As bias continues to increase, that resonance moves out of effective alignment and the emitter-side propagating supply is cut by the fixed emitter band bottom. In this example $E_{c,L}=0$, so near that band bottom

$$
\gamma_L(E)\simeq2\sqrt{t_0E},
$$

whereas the general expression contains $E-E_{c,L}$ in place of $E$. Injection therefore weakens even before the resonance has moved completely below the emitter band. The area under the current integrand collapses even though the voltage is larger.

That interval has

$$
\frac{dI}{dV}<0,
$$

which is negative differential resistance (NDR). It does not mean that $I/V$ must be negative.

<div class="negf-figure-desktop">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-12-example-b-ndr-summary.svg" alt="Current-voltage curve, differential conductance, transmission resonance map, and peak-versus-valley spectral current for the NDR example" width="1944" height="3050">
</div>
<div class="negf-figure-mobile">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-22-negf-from-scratch/fig-12-example-b-ndr-summary-mobile.svg" alt="Current-voltage curve, differential conductance, transmission resonance map, and peak-versus-valley spectral current for the NDR example" width="928" height="5031">
</div>

*Figure 12.* (a) The first current peak at $0.085\ \mathrm{V}$ and valley at $0.149\ \mathrm{V}$ set the first-cycle peak-to-valley current ratio (PVCR). (b) The full slope turns negative even though the occupation term is nonnegative. (c) The first transmission ridge moves toward the fixed emitter band edge. (d) The peak and valley curves are on the same scale; their shaded areas give the corresponding currents. (e) The later NDR near $0.4\ \mathrm{V}$ belongs to a different resonance.

On the energy and voltage grids specified below, the values are

$$
\begin{gathered}
I_{\mathrm{peak}}=57.3122\ \mathrm{nA},\\[2pt]
I_{\mathrm{valley}}=0.6519\ \mathrm{nA},
\end{gathered}
$$

and

$$
\mathrm{PVCR}
=\frac{I_{\mathrm{peak}}}{I_{\mathrm{valley}}}
=87.92.
$$

The heatmap uses a coarser mesh to show how the resonance moves; the current integrals use finer energy sampling. The current also depends on lattice spacing. Holding physical widths fixed and redetermining $E_F$ by the same rule at $a=0.25\ \mathrm{nm}$ gives a first peak of about $50.3\ \mathrm{nA}$.

The quantitative current uses $dE=0.05\ \mathrm{meV}$ and supplements the voltage sweep with $1\ \mathrm{mV}$ spacing around the first cycle. At every voltage the device ramp, collector band reference, and collector chemical potential are rebuilt together: The calculation uses `lead_self_energy_scalar` and `transmission_fast` from the earlier examples. The zero-bias scan uses the same 3,000 energies as the reference notebook.

**Follow one peak as the voltage rises.** At 0 mV the two Fermi functions coincide. At 85 mV a resonance carries substantial current. At 100 mV its maximum on this grid lies just 0.35 meV above the emitter band edge, and the current has fallen to 26.0412 nA. Advance to 149 mV. Compare the area under the current spectrum with the dashed 85 mV reference, not just the height of a peak. The later rise comes from a different resonance.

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

Separating a plotting grid from an integration grid is important. A smooth-looking color map is not evidence that the area under a very narrow resonance has converged. The notebook differentiates the current array evaluated on the finer integration grid and uses peak prominence to reject tiny numerical ripples before assigning the first peak and following valley.

Panel (d) uses the same absolute $dI/dE$ scale for peak and valley. The green valley curve is almost invisible because its integrated area is genuinely much smaller; it has not been independently normalized to look comparable.

Here NDR arises from the imposed potential ramp and the finite emitter band in a one-dimensional model. Real devices may require charge redistribution, self-consistent electrostatics, scattering, transverse modes, band nonparabolicity, and hysteretic effects.

---

## 10. Numerical checks are part of the derivation

NEGF formulas are compact enough that a code cell may run while implementing the wrong physics. The notebook therefore treats identities and limiting cases as part of the calculation, not as optional decoration.

The principal checks are:

- **Closed-chain spectrum:** analytic and diagonalized eigenvalues agree to $1.33\times10^{-15}\ \mathrm{eV}$.
- **Closed eigenstates:** $\lVert H\psi_n-E_n\psi_n\rVert<5.5\times10^{-16}\ \mathrm{eV}$.
- **Exact elimination:** the Schur-complement and projected full inverse agree to $3.48\times10^{-15}\ \mathrm{eV}^{-1}$.
- **Surface recursion:** the quadratic residual is $2.22\times10^{-16}$.
- **Retarded branch:** $\operatorname{Im}g_s^R<0$, the $q$ landmarks are $1,i,-1$, and the outside-band branch decays.
- **Matched wire:** $T(E)=1$ inside the propagating band.
- **Single-barrier state:** $\operatorname{Tr}(\Gamma_RA_L)$, endpoint transmission, and bond flux agree.
- **Spectral identity:** the finite-$\eta$ $2\eta G^RG^A$ term closes the equality to $1.77\times10^{-16}$ relative error.
- **Equilibrium:** $G^n=f(A_L+A_R)$ to $7.26\times10^{-17}$ relative error in the contact continuum.
- **Terminal current:** the terminal expression reduces to the Landauer integrand to $1.67\times10^{-16}$ relative error.
- **Example A:** bond current is nearly spatially constant, with the quoted finite-$\eta$ spread, and agrees with the independent Landauer integral.
- **Fast solver:** the $O(N)$ endpoint calculation agrees with the dense trace.
- **NDR quadrature:** the plotted peak and valley $dI/dE$ areas reproduce the quoted currents.

**Conservation and integration accuracy.** Getting the same current through all 99 bonds is reassuring: charge is not accumulating anywhere. Yet all the bonds use the same energy samples. Miss part of a resonance on one bond and we miss it on every other bond too.

Keep example A fixed, take the retarded boundary value without a finite absorber, and integrate from $10^{-10}$ eV to $\mu_L+18k_BT$ on the same grid for every bond. With 100 equally spaced samples the current is **322.33 nA**. Resolving each peak gives **263.09 nA**. In both calculations the relative spread across bonds is below $10^{-12}$.

{% include interactive/article-lab.html id="negf-mesh" %}

The 100-point grid happens to sample close to the third peak. With 200 points the current falls **below** the reference instead. Check convergence by varying the spacing and the upper cutoff separately.

- **Variation between bonds:** inspect $G^n$ indices, bond orientation, the regulator and source terms.
- **Common scale error:** check the energy units and spin counting against a known conductance.
- **Wrong spectrum:** check contact matching and signs with a uniform wire, then compare the Schur complement with direct inversion.

---

## 11. Where this toy model ends

Block elimination and the uniform-lead surface solution are exact for the specified single-particle lattice Hamiltonian. The continuum discretization, isolated-resonance projection and imposed bias profile are separate approximations, with separate convergence or validity conditions.

- It is a one-particle, mean-field-like description with no explicit electron-electron or electron-phonon self-energy.
- Transport is phase coherent and elastic.
- The leads are uniform, single-channel, and semi-infinite.
- The effective mass is constant and the grid is one-dimensional.
- Spin enters only as a factor of two; there is no spin-orbit coupling or magnetic structure.
- Example B imposes a linear potential-energy drop rather than solving NEGF and Poisson self-consistently.
- A true bound state disconnected from all continua needs an additional preparation or relaxation model to determine its occupation.

The framework itself extends far beyond these assumptions. Multi-orbital devices replace scalar endpoint quantities by matrices. Additional scattering mechanisms enter through further retarded and in-scattering self-energies. Self-consistent electrostatics updates $H_D$ from the density computed with $G^n$.

The right description depends on what determines the current. When phase interference across barriers matters, independent subband populations are not enough. When transverse confinement matters but longitudinal phases can be discarded, [MS-BTE]({{ site.baseurl }}/posts/Multi-Subband-Boltzmann-Transport-From-Scratch/) evolves subband occupations and accounts for transitions between them. For a spatially uniform, near-equilibrium response dominated by momentum relaxation, the [Drude model]({{ site.baseurl }}/posts/Drude-Model-From-Scratch/) replaces the full distribution with its drift velocity. Neither approximation alone reproduces the narrow coherent peaks of Example A.

---

## 12. Reproduce the calculation

The baseline NEGF implementation and both transport examples are executable in the notebook below. The Example A values in this article use the refined energy grid given in Section 8.2 and therefore differ from the original notebook's coarse-grid output.

- [Run the notebook on Kaggle](https://www.kaggle.com/code/pilkwang/from-closed-to-open-quantum-transport-with-negf)
- [Read or download the source notebook on GitHub](https://github.com/pilkwangkim/Physics/blob/master/negf_from_scratch.ipynb)

The best reading order is to keep this article open for the derivation and run the notebook section by section for the numerical evidence.

In particular, change one ingredient at a time: the grid spacing, barrier shape, interface hopping, reservoir chemical potentials, or bias profile. The checks above make it much easier to tell a new physical effect from a broken convention.

### References

- K. Y. Camsari, S. Chowdhury and S. Datta, [*The Non-Equilibrium Green Function (NEGF) Method*](https://arxiv.org/html/2008.01275v2), sections 2-4: contact self-energies, source correlations and current from single-particle equations.
- D. S. Fisher and P. A. Lee, [*Relation between conductivity and transmission matrix*](https://doi.org/10.1103/PhysRevB.23.6851), *Physical Review B* **23**, 6851 (1981): the relation between Green's functions and flux-normalized scattering amplitudes.
- X. Waintal et al., [*Computational quantum transport: a scattering approach perspective*](https://arxiv.org/html/2407.16257v2), sections 5, 7 and 8: lead elimination, occupied scattering states and the NEGF/scattering correspondence.
