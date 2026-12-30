---
title: "The Fast Fourier Transform: Why Compute Two Frequencies at Once?"
description: "A sensor records two vibrations as one trace. A rotating arrow separates them. Then a surprising coincidence between two frequencies lets us reuse the same sum again and again."
date: 2026-12-29 09:00:00 +0900
published: true
categories: ["Data Structure & Algorithm"]
tags: [search-algorithms, algorithms, divide-and-conquer, fft, fourier-transform, python, signal-processing]
topic: search-algorithms
lang: en
translation_key: fast-fourier-transform
math: true
interactive_labs: [fft]
pin: false
image:
  path: /assets/img/posts/2026-12-29-fft/cover.png
  alt: "A one-second record sampled at 32 Hz contains components at 3 Hz and 7 Hz."
  width: 1600
  height: 1000
  fit: contain
  hide_caption: true
---

Imagine two seismograms on the desk in front of you. One came from an earthquake. The other came from an underground explosion in the same region. Which is which?

After watching Veritasium's [*The Most Underrated Algorithm*](https://www.youtube.com/watch?v=nmgFG7PUHfo&t=1s), I kept coming back to a simpler version of that question. Before we decide what shook the ground, how do we even tell which vibrations are in that one wiggly line?

There is a real pair of records in the [CTBTO's comparison of a 2002 earthquake and the 2006 nuclear test](https://www.ctbto.org/our-work/international-data-centre/waveform-data-processing-and-analysis). At a station in South Korea the first arrivals, the faster P waves, are much stronger relative to the later S waves in the explosion record. The order and relative strengths matter. Neither the biggest wiggle nor a single frequency peak settles the question.

Let's make a trace where we know the answer. Then we can ask two separate questions. **What calculation finds the vibrations? And if we want to try thousands of frequencies, which parts of that calculation do we only need to do once?**

## 1. A second of shaking

Try a controlled experiment. A table moves back and forth three times a second. A second mechanism adds a vibration seven times a second with half the amplitude. Measure their sum at equally spaced instants, starting at the crest of both motions. The displacement unit is arbitrary.

A frequency of $3\,\mathrm{Hz}$ means three cycles per second. Each cycle is $2\pi$ radians. Sampling $32$ times per second puts sample $n$ at $t_n=n/32$ seconds. Take $n=0,\ldots,31$, stopping just before the next second begins:

$$
\begin{aligned}
x[n]&=\cos(2\pi\cdot 3n/32)\\
&\quad+0.5\cos(2\pi\cdot 7n/32).
\end{aligned}
$$

The sensor stores a list beginning $1.500,\ 0.929,\ -0.079,\ldots$ rather than two separate lists. The smooth curve below is the motion we prescribed. **Only the dots are measurements.** The bars show the amplitudes estimated from those dots.

{% include interactive/article-lab.html id="fft-record" %}

Leave the second frequency at $7\,\mathrm{Hz}$. Reduce its amplitude to zero. The fast ripples disappear, and the sensor now traces just three slow cycles. Bring the second vibration back. How can the computer get that same slow curve out of the sum when there is no switch to turn off the faster mechanism?

Change only the **phase**, the starting angle of the second vibration. The crests shift but neither bar changes height. Our detector should recognize a rhythm no matter where we start recording. Ideally it should remember the starting point, too.

Now reset and switch from $7$ to $25\,\mathrm{Hz}$. The curve changes dramatically. The dots don't move at all. Hold that puzzle for a moment.

## 2. A detector made of four arrows

Four readings, $[1,0,-1,0]$, are enough to expose the problem. They sample one cosine cycle. Add them and get zero, just as we would for silence. Why? Half a period later the motion has reversed. We'd like the minus sign on that third reading to **help** detect the cycle, instead of erasing the first reading.

One way is to multiply the four readings by $[1,0,-1,0]$ before adding. The two minus signs cancel, and the result is two. But delay the vibration by one sample, to $[0,1,0,-1]$, and we get zero again! This detector looks in the right places only if we know the starting angle.

We need two totals. The first compares the right and left samples. The other compares the up and down samples. Arrange the two totals as coordinates of a single arrow:

$$
\begin{aligned}
\text{right}&=x[0]-x[2],\\
\text{up}&=x[3]-x[1].
\end{aligned}
$$

Why that order? We chose to turn clockwise: right, down, left, up. A negative reading reverses an arrow. The original samples give $(2,0)$; the delayed ones give $(0,-2)$. The length is two either way, and the direction tells us which signal arrived. A constant $[1,1,1,1]$ now gives $(0,0)$.

![Four aligned steps add to four; four successive quarter turns form a closed square.](/assets/img/posts/2026-12-29-fft/wheel.svg)
_Use the same four ones. With a fixed direction the sum is four; with one turn per record it's zero._

To keep track of both coordinates write a horizontal step $a$ and a vertical step $b$ as $a+ib$, where $i^2=-1$. Multiplying by $i$ sends $(a,b)$ to $(-b,a)$, a quarter turn counterclockwise. Multiplying by $-i$ turns clockwise. For an arbitrary angle, a unit arrow has these coordinates:

$$
e^{-i\theta}=\cos\theta-i\sin\theta.
$$

You can read the left side as shorthand for the two coordinates on the right. Multiplying unit arrows adds their angles. This is why the four directions above are $1,-i,-1,i$.

<details markdown="1">
<summary>Check the four-sample detector with an arbitrary starting angle</summary>

For a unit cosine starting at $\phi$, the four samples are $\cos\phi,-\sin\phi,-\cos\phi,\sin\phi$. Substitute them above. The arrow is $(2\cos\phi,2\sin\phi)$. Its length is exactly two for **every** starting angle. The factor two will reappear as half the record length.

</details>

## 3. Build one detector for every whole number of turns

For $N$ samples, pick a whole number $k$ of clockwise turns per record. Advance the direction by $2\pi k/N$ radians per sample. Sample $n$ therefore gets angle $2\pi kn/N$. Add the scaled arrows:

$$
X[k]=\sum_{n=0}^{N-1}x[n]e^{-2\pi i kn/N}.
$$

One result $X[k]$ is a complex number. The list for $k=0,\ldots,N-1$ is the **Discrete Fourier Transform**, or DFT. Each index is a **bin**. Why stop at $N-1$? Adding $N$ to $k$ adds a whole turn between sample times, so every direction would repeat. At sampling rate $f_s$, the record covers $N/f_s$ seconds in the periodic extension, so bin spacing is $\Delta f=f_s/N$. Here it's one hertz. At $k=0$ the arrows don't rotate; dividing their sum by $N$ gives the mean.

In the original record, try probes $k=3,5,7$. Start with a few terms and extend the path to all $32$. A long excursion halfway through does not imply a large final sum.

{% include interactive/article-lab.html id="fft-wheel" %}

At the three probes the final sums are $16,0,8$, up to rounding. A probe at five turns sees plenty of motion along the way and reports zero. The important part is what lines up **after a full record**.

## 4. Why do the other bins cancel?

A cosine is the horizontal projection of a rotating unit arrow. Add an arrow rotating the other way and the vertical parts cancel. Divide by two:

$$
\cos\theta=\frac{e^{i\theta}+e^{-i\theta}}{2}.
$$

The $3\,\mathrm{Hz}$ cosine is really two half-length rotations in this description. The probe rotating at $-3$ turns per record freezes the $+3$ component. It adds the same half-length arrow $32$ times. The other component now makes $-6$ turns. The two rotations from the other cosine make $+4$ and $-10$ turns. All three sums vanish.

Here is the exact reason. A rotating sum with integer turn count $d$ has step $z=e^{2\pi i d/N}$. Multiply the sum by $z$ and subtract the shifted copy:

$$
\begin{aligned}
S&=1+z+\cdots+z^{N-1},\\
(1-z)S&=1-z^N=0.
\end{aligned}
$$

If $z\ne1$, then $S=0$. If $d$ is a multiple of $N$, every step looks stationary at the sample instants and $S=N$. This cancellation is called **orthogonality** of the DFT waves. It holds over the full record, which is why the path for bin five can wander so far before returning.

One rotating half of the first vibration contributed $16$ at bin $3$. Where did the other half go? The probe at bin $29$ makes $29$ clockwise turns per record. Compare it with a probe making $3$ counterclockwise turns. Their rotations differ by exactly one full turn per sample interval, so the probes point in the same direction at every sample. This freezes the $-3$ component, which also sums to $16$.

For real samples, $X[N-k]$ is the **complex conjugate** of $X[k]$ for $1\le k<N$. Reversing the probe direction keeps every horizontal coordinate and negates every vertical coordinate, so the two sums have the same length. On a **one-sided amplitude spectrum** we add the two lengths and divide by the number of samples. For $0 < k < N/2$ this gives:

$$
A_k=\frac{2\lvert X[k]\rvert}{N}.
$$

Here $\lvert X[k]\rvert$ means the arrow's length. Thus $2(16)/32=1$ and $2(8)/32=0.5$. Don't double the mean bin or, for even $N$, the **Nyquist** bin $N/2$: each is its own partner. The latter alternates signs at every sample. A sine at exactly that frequency starting at zero can go entirely unseen.

For the original problem we can now do more than draw a bar. Keep the pair at bins $3$ and $29$ and set all other bins to zero. At sample $n$, rotate each contribution back by undoing its probe rotation, then average over the record length:

$$
\begin{aligned}
\theta_n&=2\pi\cdot3n/32,\\
x_3[n]&=\frac{16e^{i\theta_n}+16e^{-i\theta_n}}{32}\\
&=\cos\theta_n.
\end{aligned}
$$

There's our slow vibration, sample for sample. We could separate it so cleanly because both vibrations fit whole cycles into this record. We'll see what changes when they don't.

<details markdown="1">
<summary>Does the complete list of arrows recover the samples?</summary>

Yes, if you keep both coordinates. Reverse the sign of the angle and divide by $N$:

$$
x[n]=\frac1N\sum_{k=0}^{N-1}X[k]e^{2\pi i kn/N}.
$$

Substitute the forward sum, calling its sample index $m$. Each $x[m]$ gets a multiplier

$$
\frac1N\sum_{k=0}^{N-1}e^{2\pi i k(n-m)/N}.
$$

This is the same rotating sum. It equals one if $m=n$ and zero otherwise. It recovers the samples, not a unique continuous motion between them. These are the [sign and scale conventions used by NumPy](https://numpy.org/doc/stable/reference/routines.fft.html).

</details>

## 5. Why compare bins 1 and 5, not 1 and 2?

Now we know what to compute. Here is the definition translated almost literally. Python uses `1j` for the imaginary unit.

```python
from cmath import exp
from math import cos, pi

def dft(x):
    N = len(x)
    return [sum(value * exp(-2j*pi*k*n/N)
                for n, value in enumerate(x))
            for k in range(N)]
```

One frequency costs $N$ terms. All frequencies cost $N^2$. If we wanted only one bin, the inner loop alone would be a fine answer. The **Fast Fourier Transform** saves work precisely because we want the results of many such loops together.

Take eight readings. Bin 1 and its neighbor 2 differ by one extra turn across the record. Their arrows line up at the start, but not at any of the seven remaining samples. We'd rather find a pair that agrees as often as possible. **What if they agree every other time?**

To be back in agreement after just two steps, the difference per step should be half a turn. On an eight-point circle that's four positions. So pair bin 1 with bin 5. A full turn makes no difference, and a half-turn reverses the arrow.

Call the even and odd contributions to the first bin $E$ and $Q$. Bin 1 gets $E+Q$ and bin 5 gets $E-Q$. Try to break that rule by changing one sample of $[1,2,3,0,0,0,0,0]$.

Set $\Delta x=2$ at $n=1$. The two points move in **opposite directions** from their original circles. Leave the change at two but move it to $n=2$. What do you predict?

{% include interactive/article-lab.html id="fft-reuse" %}

At $n=2$, both probes point down, so both sums move by $-2i$. Changing the input changed two answers, yet we calculated the change only once. This works for **any** eight values, even if there isn't a clean sinusoid anywhere in them.

![On an eight-point circle, positions 1 and 5 are opposite. Squaring maps both to position 1 on a four-point circle.](/assets/img/posts/2026-12-29-fft/split.svg)
_The numbers are clockwise indices. Squaring doubles the angle. The extra half-turn becomes a full turn._

So far we've saved roughly half the work by pairing the bins. That alone would still leave quadratic time. The real question is whether we can **pair the pairs**. What is the sequence of directions at just the even samples?

For bin 1 the original steps were eighths of a circle. Looking only at positions $0,2,4,6$, we see quarter turns: $1,-i,-1,i$. That's the very same four-sample detector we built earlier. At positions $1,3,5,7$ it is the same detector again, rotated by one eighth of a turn. Now we have something we can repeat.

## 6. One butterfly, then a whole FFT

Let $N$ be even and set $W_N=e^{-2\pi i/N}$, one clockwise step. We want the weight on sample $n$ in bin $k$, namely $W_N^{kn}$. Write even and odd sample indices as $2m$ and $2m+1$:

$$
\begin{aligned}
 W_N^{k(2m)}&=(W_N^2)^{km},\\
 W_N^{k(2m+1)}&=W_N^k(W_N^2)^{km}.
\end{aligned}
$$

Two steps on the big circle make one on a circle with half as many points: $W_N^2=W_{N/2}$. In the second line the extra factor is the same for every $m$. Pull it outside the sum. What remains is a pair of shorter DFTs:

$$
\begin{aligned}
E[k]&=\sum_{m=0}^{N/2-1} x[2m]W_{N/2}^{km},\\
O[k]&=\sum_{m=0}^{N/2-1} x[2m+1]W_{N/2}^{km}.
\end{aligned}
$$

These are ordinary DFTs of the even-indexed and odd-indexed lists. The $O$ list starts with $x[1]$ but treats it as index zero. Restore that one step by multiplying by $W_N^k$. This rotation is the **twiddle factor**. Write $Q=W_N^k O[k]$.

For $0\le k<N/2$, the two answers are

$$
\begin{aligned}
X[k]&=E[k]+Q,\\
X[k+N/2]&=E[k]-Q.
\end{aligned}
$$

Why exactly one minus sign? Changing $k$ to $k+N/2$ makes a whole extra turn for each step in the shorter lists, so both short sums stay unchanged. The extra rotation on the odd list picks up $W_N^{N/2}=-1$. This paired operation is a **butterfly**.

Try the smallest change to the previous example that removes the downward contribution: reset, choose $n=2$ and set $\Delta x=-3$. The remaining signal is $x=[1,2,0,0,0,0,0,0]$. Both halves have just one nonzero entry at their own index zero. Thus $E[k]=1$ and $O[k]=2$ for every short bin. At $k=1$,

$$
\begin{aligned}
Q&=2e^{-i\pi/4}=\sqrt2-i\sqrt2,\\
X[1]&=1+\sqrt2-i\sqrt2,\\
X[5]&=1-\sqrt2+i\sqrt2.
\end{aligned}
$$

![Adding and subtracting the rotated odd contribution puts two endpoints on opposite sides of E.](/assets/img/posts/2026-12-29-fft/butterfly.svg)
_The midpoint is always the even sum. The two endpoints are not generally mirror images across the real axis._

Change $k$ to rotate the pair. Change $x[1]$ to pull the two endpoints apart. Set it to zero and ask why the two answers coincide.

{% include interactive/article-lab.html id="fft-butterfly" %}

## 7. How much work does a full transform save?

Follow the blue and orange lines. The last butterfly for bins 1 and 5 needs one result from the even samples and one from the odd samples. Each of those results in turn uses two smaller ones.

![Eight samples flow through four butterflies at each of three stages. The two highlighted branches meet to produce bins 1 and 5.](/assets/img/posts/2026-12-29-fft/network.svg)
_The lines mark dependencies, not multipliers. A crossing without a node performs no arithmetic. Each stage doubles the length of the transforms._

Why are the inputs out of order? Splitting the even list $[0,2,4,6]$ by its own even and odd positions gives $[0,4]$ and $[2,6]$. The odd list yields $[1,5]$ and $[3,7]$. That's the order in which the recursive code below reaches the samples. Feed it the original list; **don't reorder it yourself**.

The simplest recursive version uses lengths $N=2^p$ so we can keep halving down to one sample. One sample transforms to itself. If the two shorter transforms are correct, the two identities above give every output of the longer one exactly once. That's also a proof by induction: start at one and apply the same argument at every doubling.

```python
def fft(x):
    N = len(x)
    if N == 0 or N & (N - 1):
        raise ValueError("length must be a power of two")
    if N == 1:
        return [complex(x[0])]

    even, odd = fft(x[::2]), fft(x[1::2])
    h = N // 2
    out = [0j] * N
    for k in range(h):
        q = exp(-2j*pi*k/N) * odd[k]
        out[k] = even[k] + q
        out[k+h] = even[k] - q
    return out
```

`x[::2]` takes every other sample starting at zero. `x[1::2]` starts at one. The bit test removes the lowest set bit from a positive integer; only powers of two have just one. The length restriction belongs to this **radix-2** routine, not to the DFT itself. [Cooley and Tukey's paper](https://web.stanford.edu/class/cme324/classics/cooley-tukey.pdf) describes a more general factorization.

For eight samples, count butterflies on the way back up. “Each” counts butterflies in one DFT:

| Length | DFTs | Each | Total |
|--:|--:|--:|--:|
| 2 | 4 | 1 | 4 |
| 4 | 2 | 2 | 4 |
| 8 | 1 | 4 | 4 |

At length $s$ there are $N/s$ transforms, each with $s/2$ butterflies. That's $N/2$ butterflies per level. Doubling from one to $N$ takes $\log_2 N$ levels. Equivalently,

$$
\begin{aligned}
T(N)&=2T(N/2)+\Theta(N)\\
&=\Theta(N\log_2 N).
\end{aligned}
$$

The split copies in this Python version also take linear time per level. For $N=1024$ we go from $1{,}048{,}576$ terms to $5{,}120$ butterflies. A butterfly includes a complex multiplication and two complex additions; those two counts aren't a measured speedup.

## 8. Check all the bins, not just the peaks

A sign error in the angle can swap positive and negative frequencies while leaving the displayed amplitudes looking perfect. Test the **complex** answers on a shifted signal too. [Run all examples in one Python file](/assets/code/fft.py).

```python
def inverse(X):
    # Conjugating before and after flips the rotation.
    y = fft([z.conjugate() for z in X])
    return [z.conjugate()/len(X) for z in y]

def record(phase):
    return [cos(2*pi*3*n/32) + 0.5*cos(2*pi*7*n/32 + phase)
            for n in range(32)]

for x in (record(0), record(pi/3), [1, 2] + [0]*6):
    X = fft(x)
    assert max(abs(a-b) for a, b in zip(X, dft(x))) < 1e-10
    assert max(abs(a-b) for a, b in zip(inverse(X), x)) < 1e-10

X = fft(record(0))
assert abs(X[3]-16) < 1e-10 and abs(X[7]-8) < 1e-10
```

The small tolerance allows for floating-point rounding. No samples were thrown away to make the transform faster.

## 9. Two ways to misread the bars

**Aliasing.** Return to the first experiment. With phase zero, frequencies $25$ and $7$ give identical samples because for integer $n$,

$$
\begin{aligned}
&\cos(2\pi\cdot25n/32)\\
&=\cos(2\pi n-2\pi\cdot7n/32)\\
&=\cos(2\pi\cdot7n/32).
\end{aligned}
$$

No algorithm can distinguish two motions from identical inputs alone. If frequencies up to $25\,\mathrm{Hz}$ matter, we could sample at $64\,\mathrm{Hz}$ and filter out unwanted frequencies at and above half that rate before sampling. Increasing the speed of our FFT would do nothing for the original dots.

**Spectral leakage.** Reset and choose $7.5\,\mathrm{Hz}$. This is below half the sampling rate, but a one-second record contains seven and a half cycles. No integer bin matches it. The cancellation proof used $z^N=1$; for a half-integer difference we get $-1$ instead. Several bars light up even though we added only one vibration.

Record two full seconds at the same rate. Now $N=64$, $\Delta f=0.5\,\mathrm{Hz}$, and the vibration lands on bin $15$. Both vibrations complete whole cycles. Appending zeros to the old record also produces a denser frequency grid, but it doesn't supply the missing second of motion.

<details markdown="1">
<summary>What if I cannot choose when a vibration ends?</summary>

Taking just a finite segment implicitly multiplies a longer signal by a rectangular window. A smoother **window** such as a periodic Hann window gives less weight near the cut:

$$
w[n]=\tfrac12(1-\cos(2\pi n/N)).
$$

Transform $w[n]x[n]$. Compared with the rectangle, the Hann window lowers distant sidelobes at the cost of a wider central peak. It changes amplitude scaling too. The simple amplitude rule above used the original unweighted samples. See [SciPy's spectral analysis guide](https://docs.scipy.org/doc/scipy/tutorial/signal.html#spectral-analysis).

</details>

## 10. Three experiments on paper and in Python

**A.** A record is $[0,1,0,0]$. Predict all four bins without recursion. Can its amplitude spectrum tell it apart from $[1,0,0,0]$?

<details markdown="1">
<summary>Answer: listen to the phase</summary>

Only sample index one contributes. Its four weights are $[1,-i,-1,i]$. A pulse at index zero gives $[1,1,1,1]$. Both have unit magnitude everywhere. The direction carries the timing.

</details>

**B.** Two butterfly outputs are $3+2i$ and $1-2i$, in that order. Recover the even sum and the **rotated** odd sum. Can you recover the unrotated one?

<details markdown="1">
<summary>Answer: use the midpoint</summary>

Half the sum gives $E=2$. Half the difference gives $Q=1+2i$. To get $O$, you also need the rotation: $O=Q/W_N^k$.

</details>

**C. Coding challenge.** Write a function returning one-sided amplitudes for a real input of even power-of-two length. Test a constant plus a sign-alternating sequence: neither endpoint should be doubled.

<details markdown="1">
<summary>Solution and a test that catches the common factor-of-two bug</summary>

```python
def amplitudes(x):
    N = len(x)
    if N < 2:
        raise ValueError("need at least two samples")
    X = fft(x)
    return [abs(X[k]) / N * (1 if k in (0, N//2) else 2)
            for k in range(N//2 + 1)]

a = amplitudes([3 + 2*(-1)**n for n in range(8)])
assert a == [3, 0, 0, 0, 2]
assert abs(amplitudes(record(0))[7] - 0.5) < 1e-10
```

These are amplitudes, not power or power per hertz.

</details>

## Back to the seismometer

A peak tells us about repetition over the record. It doesn't come with an arrival time. Shift a pulse and the bars in exercise A stay the same. To ask **when** a band of vibration appeared, we can slide a short window along the trace, run an FFT on each window and put the spectra side by side. That picture is a **spectrogram**. Short windows locate changes more precisely in time but fit fewer cycles for distinguishing nearby frequencies.

That's where the speed matters. We might want thousands of overlapping views of the same ground motion. Inside each one, two frequencies half a transform apart keep sharing the same arithmetic: add the rotated odd sum once, subtract it once.

Here are four seconds of deliberately simple motion. Record A switches from $3$ to $7\,\mathrm{Hz}$ halfway through. Record B plays the **samples** backward. For a real record, reversing the samples conjugates its DFT and multiplies each bin by a unit arrow. The magnitudes are identical. Which vibration arrived first?

![The two spectrograms swap the early and late frequency bands when the samples are reversed.](/assets/img/posts/2026-12-29-fft/arrival.svg)
_Each column uses 32 samples with a periodic Hann window. Move forward four samples per column, at 32 Hz. The same color means the same strength in both panels._

<details markdown="1">
<summary>Reproduce the two records and check the reversal</summary>

For $y[n]=x[N-1-n]$, substitute $m=N-1-n$ in the DFT. Pull out the constant rotation. Since $x$ is real, the sum left over is the complex conjugate:

$$
Y[k]=e^{2\pi i k/N}\overline{X[k]}.
$$

```python
a = [cos(2*pi*(3 if n < 64 else 7)*n/32)
     for n in range(128)]
b = a[::-1]
assert max(abs(abs(p)-abs(q))
           for p, q in zip(fft(a), fft(b))) < 1e-10

def peaks(x):
    w = [0.5 - 0.5*cos(2*pi*n/32) for n in range(32)]
    for start in range(0, len(x)-31, 4):
        y = fft([x[start+n]*w[n] for n in range(32)])
        yield max(range(17), key=lambda k: abs(y[k]))

assert list(peaks(a))[::24] == [3, 7]
assert list(peaks(b))[::24] == [7, 3]
```

</details>

Back at the seismic station, it would matter very much which part of the trace we measured. A whole-record magnitude plot could not even tell our deliberately reversed records apart. The short transforms did.

Two lessons from that little arrow: its **angle** preserves something that a bar chart loses, and its **symmetry** lets us compute two answers with one rotation. The first helps us read a signal. The second lets us do it again and again as the signal changes.
