---
title: "The Most Underrated Algorithm - Fast Fourier Transform"
description: "The experiment is over. We forgot to run the motors separately. Can we recover each vibration from just 32 readings of the table shaking with both motors on?"
date: 2026-12-24 09:00:00 +0900
published: true
categories: ["Data Structure & Algorithm"]
tags: [search-algorithms, algorithms, divide-and-conquer, fft, fourier-transform, python, signal-processing]
topic: search-algorithms
lang: en
translation_key: fast-fourier-transform
math: true
interactive_labs: [fft, fftmore]
pin: false
image:
  path: /assets/img/posts/2026-12-29-fft/cover.png
  alt: "A one-second record sampled at 32 Hz contains components at 3 Hz and 7 Hz."
  width: 1600
  height: 1000
  fit: contain
  hide_caption: true
---

One of these sketches represents a recording of an earthquake. The other represents an underground explosion in the same region. Can you tell which is which? Look at *when* the strongest shaking occurs.

![Two schematic traces. The earlier P arrival is smaller than the later S arrival in A. B reverses their relative strengths.](/assets/img/posts/2026-12-29-fft/arrivals-p-s.svg)
_Compare the two bursts within each trace. The sketch shows the contrast in [CTBTO’s seismograms recorded in South Korea](https://www.ctbto.org/our-work/international-data-centre/waveform-data-processing-and-analysis), not measured amplitudes or arrival times._

A represents the 2002 earthquake. In B, the 2006 nuclear test, the P wave was much stronger relative to the S wave. The P wave arrives first because it travels faster through the ground. That tells us nothing by itself about how many times the ground moves back and forth each second.

Watching Veritasium’s [*The Most Underrated Algorithm*](https://www.youtube.com/watch?v=nmgFG7PUHfo), I kept wondering about a step that comes before interpreting a recording. A sensor gives us just **one number at each instant**. If several things are shaking it at once, how can we tell what each contributed?

Consider a simpler experiment in which we know the answer and can check it. A **discrete Fourier transform (DFT)** measures the strength and phase of oscillations on a grid of frequencies. The **fast Fourier transform (FFT)** gives the same answers. Its advantage becomes apparent when we ask for the whole grid, again and again, over a long recording.

## 1. Two motors, one recording

Two motors shake a table along the same line. One drives it back and forth three times a second. The other does it seven times, but moves it only half as far. We can turn either motor off in the lab. Once we've gone home with the recording, all we have is their sum. Assume that each motor produces a sinusoidal displacement and that the displacements add without either motor changing the response to the other.

Call the amplitude of the slower motion one unit. Start the clock when both displacements are at their positive maximum. A frequency of $3\,\mathrm{Hz}$ means three complete cycles per second. One cycle is $2\pi$ radians, so at time $t$ seconds the first motor contributes $\cos(2\pi\cdot 3t)$.

We take $32$ equally spaced readings per second. Call each reading a **sample** and number them from zero. Sample $n$ is taken at $t_n=n/32$ seconds. For $n=0,\ldots,31$ the list is

$$
\begin{aligned}
x[n]&=\cos(2\pi\cdot 3n/32)\\
&\quad+0.5\cos(2\pi\cdot 7n/32).
\end{aligned}
$$

At the first instant the motors contribute $1+0.5=1.5$. One step later we get about $0.831+0.098=0.929$. By the third sample they pull in opposite directions: $0.383-0.462=-0.079$. The instrument stores only the sums.

In the top plot the curve is the motion we prescribed. **Only the dots go into the calculation.** The controls change the second motor’s frequency, amplitude and **phase** (its angle at the start). At the initial settings, the 7 Hz bar in the lower plot recovers its amplitude of 0.5. The readouts refer to the bars, not to the motor controls.

The frequency buttons leave your amplitude and phase alone. The separate **Cancellation** preset changes all three settings.

{% include interactive/article-lab.html id="fft-record" %}

Leave the frequency at $7\,\mathrm{Hz}$. Turn the second amplitude down to zero. The fast ripples and the second bar disappear together. Reset and change just the phase. Now the dots move, but neither bar changes height.

That last observation is a useful test. We want a calculation that recognizes the same vibration even when a recording begins halfway between a crest and a trough. Can it also tell us *where* in the cycle we started?

## 2. Why a single sum misses a perfectly good wave

With the motors off, shift the table slightly to the right. The average displacement tells us how far it moved. Now return the table to its original position and turn on a motor. Can the same average tell us how large the vibration is? Before we divide by the sample count, look at the sum.

Shrink the experiment to one motor and just four readings, one every quarter cycle. Starting at the crest gives $[1,0,-1,0]$. Add them up and we get zero, just as we would for silence. The third reading cancels the first precisely **because** there is a vibration.

Let's subtract instead. The first reading minus the third gives $1-(-1)=2$. Now delay the wave by a quarter cycle. We get $[0,1,0,-1]$. The first and third readings are both zero. This time all the action is in the second and fourth readings.

Keep **both** differences. Use one as the horizontal coordinate of an arrow and the other as its vertical coordinate. Count right and up as positive:

$$
\begin{aligned}
\text{right}&=x[0]-x[2],\\
\text{up}&=x[3]-x[1].
\end{aligned}
$$

At $0^\circ$ the arrow points right: $(2,0)$. Try $-90^\circ$, the quarter-cycle delay. The second difference is now $-1-1=-2$, so the arrow points down: $(0,-2)$. At $45^\circ$ neither difference alone is two. What happens to the length?

{% include interactive/article-lab.html id="fft-four" %}

The length stays at two. The angle follows the phase. We can now keep the information the bars threw away.

Why subtract the second sample from the fourth and not the other way around? Read the two subtractions as four steps. In sample order they point **right, down, left, up**. A negative reading reverses its step. We've chosen a clockwise turn, the usual forward DFT convention. Reversing it would flip the vertical coordinate, not the length.

What if all four readings are $[1,1,1,1]$? Both differences vanish. There is no **one-cycle component in these samples**. That doesn't tell us what happened between readings. A motor that completes a full turn between successive readings could bring the table back to the same position every time. To measure the constant part of the record, keep all four steps pointing in the same direction.

![Four aligned steps add to four; four successive quarter turns form a closed square.](/assets/img/posts/2026-12-29-fft/wheel.svg)
_Use the same four ones. With a fixed direction the sum is four; with one turn per record it's zero._

### A short way to write “turn, multiply, add”

To keep track of both coordinates write a horizontal step $a$ and a vertical step $b$ as $a+ib$, where $i^2=-1$. Multiplying by $i$ sends $(a,b)$ to $(-b,a)$, a quarter turn counterclockwise. Multiplying by $-i$ turns clockwise. For an arbitrary angle, a unit arrow has these coordinates:

$$
e^{-i\theta}=\cos\theta-i\sin\theta.
$$

The right side tells us exactly what to draw. At $\theta=\pi/2$ the step is $0-i$, straight down. Multiplying two unit arrows adds their angles, so we can turn by the same amount again and again. For the four samples the weights are $1,-i,-1,i$. Multiply each by its reading and add:

$$
\begin{aligned}
&x[0]-ix[1]-x[2]+ix[3]\\
&=(x[0]-x[2])+i(x[3]-x[1]).
\end{aligned}
$$

We still do both subtractions. The first difference is the real part of the result, the second its imaginary part. The $i$ lets us keep them together.

<details markdown="1">
<summary>Check the four-sample detector with an arbitrary starting angle</summary>

For a unit cosine starting at $\phi$, the four samples are $\cos\phi,-\sin\phi,-\cos\phi,\sin\phi$. Substitute them above. The arrow is $(2\cos\phi,2\sin\phi)$. Its length is exactly two for **every** starting angle. The factor two will reappear as half the record length.

</details>

## 3. From four readings to a frequency spectrum

Go back to the 32 dots. To test for three cycles, turn three times as fast as for one cycle. The step is $3/32$ of a turn. The first reading points right. The next gets a clockwise turn of $3/32$, the next $6/32$, and so on.

With $N$ readings, call the number of turns $k$. At sample $n$ the clockwise angle is $2\pi kn/N$ radians. Multiply each reading by its unit arrow and add. Write $x[n]$ for one **input sample** and $X[k]$ for one **output sum**:

$$
X[k]=\sum_{n=0}^{N-1}x[n]e^{-2\pi i kn/N}.
$$

Fix $k$ and run through all the values of $n$. That's one complex number, one **bin**. Repeat for $k=0,\ldots,N-1$ and we have the DFT. At $k=0$ the arrows don't turn. Divide that sum by $N$ and we have the mean. At $k=1$ we get our one-cycle detector. Adding $N$ to $k$ would give one extra full turn per sample interval and repeat the same directions.

We chose bin 3 to look for a motor running at 3 Hz. It is easy to read the bin number as a frequency in hertz. But the bin counts turns **over the whole record**, while hertz counts turns **per second**. At a sampling rate of $f_s$ readings per second, repeating this block would take $N/f_s$ seconds per copy. One extra cycle per copy means a frequency step of $\Delta f=f_s/N$. Our block lasts one second, so the steps are one hertz. With two seconds of data at the same rate, bin 3 would correspond to $1.5\,\mathrm{Hz}$.

This experiment always uses the original two motors. Choose $k=5$ and press **Play**. The newest arrow starts where the previous sum ended. At $m=9$ the tip stays put: sample 8 is zero. Where does the path end after 32 terms? Compare with $k=3$ and $k=7$.

{% include interactive/article-lab.html id="fft-wheel" %}

For bins 3, 5 and 7 the final sums are $16,0,8$, up to rounding. We put in amplitudes 1 and 0.5. **Why did both get multiplied by sixteen?** And how did five turns give exactly zero?

## 4. Why a unit vibration gives 16, not 32

A cosine is the horizontal projection of a rotating unit arrow. Add an arrow rotating the other way and the vertical parts cancel. Divide by two:

$$
\cos\theta=\frac{e^{i\theta}+e^{-i\theta}}{2}.
$$

Think of riding on a turntable alongside one of the arrows. If it keeps pace with you, it looks stationary. Multiplying by the probe does the same thing algebraically: it subtracts the probe's turn count from each component's turn count.

For the $3\,\mathrm{Hz}$ probe, count counterclockwise turns as positive. The slow motor supplies two arrows of length $1/2$ and the fast one two of length $1/4$. Here is what remains after multiplying by the probe:

| Turns | Turns − 3 | Sum |
|--:|--:|--:|
| +3 | 0 | 16 |
| −3 | −6 | 0 |
| +7 | +4 | 0 |
| −7 | −10 | 0 |

Only the first arrow stands still. Adding $32$ copies of that half-length arrow gives $16$. At seven turns the stationary arrow has length $1/4$, giving $8$. At five turns none stands still.

Why do the moving arrows add to zero? Imagine adding the same arrows starting one step later. After a whole number of turns, the last arrow wraps back to the first. We get the same sum, but the entire picture has rotated one step. **The only arrow that stays put under a nontrivial rotation is the zero arrow.**

In symbols, let $d$ be the integer number of turns left over. One step multiplies by $z=e^{2\pi i d/N}$. Take unit lengths for now. Subtract the rotated sum from the original:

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

### Turning off one motor after the experiment

The bar at 3 Hz gives us the amplitude. To reconstruct the motion, keep the **complex** sums in bins $3$ and $29$ and discard the rest. For sample $n$, undo the probe rotations, add, and divide by the number of samples. This is the inverse DFT applied to just that pair:

$$
\begin{aligned}
\theta_n&=2\pi\cdot3n/32,\\
x_3[n]&=\frac{16e^{i\theta_n}+16e^{-i\theta_n}}{32}\\
&=\cos\theta_n.
\end{aligned}
$$

That's the slow motor alone, sample for sample. Both vibrations fit whole cycles into the record, so the unwanted one canceled exactly.

{% include interactive/article-lab.html id="fft-reconstruct" %}

Start with just 3 Hz. The fine ripples in the original disappear. Keep both frequencies and the reconstruction passes through every recorded point. Now try 7 Hz alone and move its phase from 0° to 90°. The two coefficients change from $8,8$ to $8i,-8i$. Their lengths stay fixed, but the crests have moved. If we had saved only the bar heights, which curve would we draw?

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

assert abs(dft([1, 0, -1, 0])[1] - 2) < 1e-10
assert abs(dft([0, 1, 0, -1])[1] + 2j) < 1e-10
```

The two tests reproduce the arrows pointing right and down. The tolerance allows for rounding. Look at the two loops: the inner one reads $N$ samples, and the outer one asks for $N$ bins. That's $N^2$ terms. If we only needed one frequency, we could stop after one inner loop. The FFT gets its advantage by computing many bins **together**.

There's a tempting shortcut for real data: get the negative frequencies by conjugation. That saves about half the sums, but the work still grows quadratically. The trick we need next works even for complex inputs.

Take eight readings. Bin 1 and bin 7 are conjugate partners for real data. For complex input, that symmetry is no longer guaranteed. Can we find repeated multiplications inside the sums instead? If two bins point the same way at a sample, we can multiply that sample by its arrow once and use the product twice. We're looking for two bins that use the **same multipliers** on as many readings as possible.

Neighboring bins 1 and 2 have the smallest difference in rotation per step, so they look promising. But close directions are not enough for exact reuse. Their arrows agree at the start, but drift apart by an extra eighth of a turn with each step. They won't agree again until the record ends. Can we make them agree every *other* step?

Make the difference per step half a turn. On an eight-point circle that's four positions, so pair 1 with 5. At sample zero the arrows coincide. At sample one they point in opposite directions. At sample two the extra rotation is one whole turn: they coincide again.

This is the most agreement we can get. Two different bins cannot agree at two consecutive positions: dividing the second weight by the first would give the same rotation per step for both, making them the same bin. So at most four of eight positions can agree. A half-turn difference attains that bound.

For bin 1, do the multiplications but keep two subtotals: $E$ from even positions and $Q$ from odd ones. Bin 1 is $E+Q$. For bin 5 every even term is identical and every odd one changes sign. Its answer is $E-Q$.

In the next experiment each little arrow is a **multiplier**, before you scale it by the number above it. The original readings are $[1,2,3,0,0,0,0,0]$.

The initial settings are $k=1$, $n=1$, $\Delta x=2$, so the row above the arrows already shows 4 in place of 2 at index 1. **Compare each filled dot with the hollow circle for the original readings.** Now choose $n=2$. The first edit is undone and the same amount is added at the new position. Neither $k$ nor $\Delta x$ changes.

{% include interactive/article-lab.html id="fft-reuse" %}

At $n=1$ the two changes point in opposite directions. At $n=2$ both outputs change by $-2i$. Try another $k$: the direction can change, but an edit at an even index always adds the same amount to both outputs. At an odd index it adds opposite amounts.

Opposite changes need not push the dots farther apart. Go back to $k=1$, $n=1$ and set $\Delta x=-2$. The only nonzero odd sample, $x[1]$, drops from 2 to 0. Both outputs are now $1-3i$. All that remains is the sum they share.

![On an eight-point circle, positions 1 and 5 are opposite. Squaring maps both to position 1 on a four-point circle.](/assets/img/posts/2026-12-29-fft/split.svg)
_The numbers are clockwise indices. Squaring doubles the angle. The extra half-turn becomes a full turn._

Pairing the outputs once still leaves a quadratic amount of work. What makes the FFT fast is that we can **apply the same split inside each half**. The even subtotal is a shorter DFT coefficient. For the odd subtotal we need a shorter DFT coefficient and one extra rotation.

Take just positions $0,2,4,6$ of bin 1. Instead of eighth turns we get quarter turns: $1,-i,-1,i$. That's exactly the four-sample calculation we already know! For positions $1,3,5,7$ we have the same four directions, all turned an extra eighth of a turn clockwise.

Set the change to zero and split the original readings into two lists. Compute bin 1 of each list.

| Samples | Bin 1 |
|:--|:--|
| Even: 1, 3, 0, 0 | $1-3i$ |
| Odd: 2, 0, 0, 0 | $2$ |

So $E=1-3i$. The odd list gives $2$ **before** the extra rotation. Since the original list started that part at sample 1 rather than sample 0, rotate once to get $Q=2e^{-i\pi/4}$. Now we can compute both answers without a single eight-term sum.

## 6. One butterfly, then a whole FFT

The only new notation we need is a name for one clockwise step. For even $N$ write $W_N=e^{-2\pi i/N}$. Bin $k$ takes $k$ such steps per sample, so after $n$ intervals its multiplier is $W_N^{kn}$. Index the shorter lists by $m$: their original positions are $2m$ and $2m+1$.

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

These are ordinary DFTs of the even-indexed and odd-indexed lists. But the odd list treats $x[1]$ as its first entry, at index zero. Its original position is **one sample later**. How far does the arrow turn in one sample interval? At bin $k$ it moves $k$ steps clockwise around the $N$-point circle. For $N=8$, that's 45° at bin 1 but 90° at bin 2.

Every odd sample needs this same rotation, so we can apply it once to the whole sum. The multiplier $W_N^k$ is called a **twiddle factor**. Write $Q=W_N^k O[k]$.

For $0\le k<N/2$, the two answers are

$$
\begin{aligned}
X[k]&=E[k]+Q,\\
X[k+N/2]&=E[k]-Q.
\end{aligned}
$$

Why exactly one minus sign? Changing $k$ to $k+N/2$ makes a whole extra turn for each step in the shorter lists, so both short sums stay unchanged. The extra rotation on the odd list picks up $W_N^{N/2}=-1$. This paired operation is a **butterfly**.

![Bin 3 appears on all three rulers. Its partner is 7 in the motor experiment, 29 under conjugation and 19 in the last butterfly.](/assets/img/posts/2026-12-29-fft/bin-pairs.svg)
_The same 32 positions, three different questions. We chose motors at 3 and 7 Hz. To recover the 3 Hz cosine we kept 3 and $32-3=29$. To **compute** bin 3 the last butterfly also gives us $3+16=19$, even if the result there is zero._

Conjugate symmetry needs real input. The [radix-2 split](https://www.dsprelated.com/freebooks/mdft/Radix_2_FFT.html) uses the spacing of the weights and works for complex input too. In the eight-point example these two partners of bin 1 are 7 and 5, respectively.

To see the extra rotation by itself, [reset the previous experiment](#lab-fft-reuse), choose $n=2$ and set $\Delta x=-3$. The $-3i$ term disappears. We're left with $x=[1,2,0,0,0,0,0,0]$. Each shorter list has only its first entry nonzero. Hence $E[k]=1$ and $O[k]=2$ for every short bin. At $k=1$,

$$
\begin{aligned}
Q&=2e^{-i\pi/4}=\sqrt2-i\sqrt2,\\
X[1]&=1+\sqrt2-i\sqrt2,\\
X[5]&=1-\sqrt2+i\sqrt2.
\end{aligned}
$$

![Adding and subtracting the rotated odd contribution puts two endpoints on opposite sides of E.](/assets/img/posts/2026-12-29-fft/butterfly.svg)
_The midpoint is always the even sum. The two endpoints are not generally mirror images across the real axis._

The experiment below starts with those values. Change $k$ to rotate the pair around its midpoint. Reduce $x[1]$ to zero: there is no odd contribution left to add or subtract. The two answers must coincide.

{% include interactive/article-lab.html id="fft-butterfly" %}

## 7. How much work does a full transform save?

Follow the blue and orange lines. The last butterfly for bins 1 and 5 needs one result from the even samples and one from the odd samples. Each of those results in turn uses two smaller ones.

![Eight samples flow through four butterflies at each of three stages. The two highlighted branches meet to produce bins 1 and 5.](/assets/img/posts/2026-12-29-fft/network.svg)
_The lines mark dependencies, not multipliers. A crossing without a node performs no arithmetic. Each stage doubles the length of the transforms._

Why are the inputs out of order? Splitting the even list $[0,2,4,6]$ by its own even and odd positions gives $[0,4]$ and $[2,6]$. The odd list yields $[1,5]$ and $[3,7]$. That's the order in which the recursive code below reaches the samples. Feed it the original list; **don't reorder it yourself**.

For a list of length one the DFT just returns the sample. For length two the weights are $1,1$ in bin 0 and $1,-1$ in bin 1. So the smallest butterfly simply turns a pair into its **sum and difference**. In our eight-value example the first pair in the diagram is $[1,0]$, giving $[1,1]$.

Return to the input $[1,2,3,0,0,0,0,0]$. Trace just $X[1]$ through the network. Producing one output takes four additions or subtractions in the first stage, two in the next and one at the end. A direct sum also takes seven. **What does the next output cost?**

{% include interactive/article-lab.html id="fft-network" %}

Add $X[5]$. Both intermediate sums and the rotation are ready, so only the final subtraction is new. Ask for $X[2]$ alongside $X[1]$ instead: both paths start from the same samples but need different intermediate results. The count goes from 7 to 14, not 8. These are dependencies for the requested outputs; the Python function below computes the entire network.

If both half-length transforms are correct, the butterfly formulas give every output of the longer one exactly once. Starting at one and doubling proves the algorithm for every $N=2^p$. The code runs in the opposite direction first: split until the lists have length one, then combine as the calls return.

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

Read `x[::2]` as “every other sample starting at zero” and `x[1::2]` as “start at one.” Inside the loop, `q` is the rotated odd sum. With eight samples and `k = 1`, the two writes land at indices 1 and 5. The expensive part, both smaller transforms, happened **before** the loop.

<details markdown="1">
<summary>What does the length check do?</summary>

The bit test removes the lowest set bit from a positive integer; only powers of two have just one. The length restriction belongs to this **radix-2** routine, not to the DFT itself. [Cooley and Tukey's paper](https://web.stanford.edu/class/cme324/classics/cooley-tukey.pdf) describes a more general factorization.

</details>

For eight samples, count butterflies on the way back up. “Each” counts butterflies in one DFT:

| Length | DFTs | Each | Total |
|--:|--:|--:|--:|
| 2 | 4 | 1 | 4 |
| 4 | 2 | 2 | 4 |
| 8 | 1 | 4 | 4 |

Compare like with like. Count a complex sum or difference as one operation, ignoring multiplications, data movement and special values such as zeros.

- **Direct:** eight outputs, seven additions each: $8(8-1)=56$.
- **Split once:** two direct four-point DFTs plus eight final sums or differences: $2(4\times3)+8=32$.
- **Split at every level:** four butterflies per level, two outputs each, three levels: $4\times2\times3=24$.

At length $s$ there are $N/s$ transforms, each with $s/2$ butterflies. That's $N/2$ butterflies per level. Doubling from one to $N$ takes $\log_2 N$ levels. Equivalently,

$$
\begin{aligned}
T(N)&=2T(N/2)+\Theta(N)\\
&=\Theta(N\log_2 N).
\end{aligned}
$$

In general that is $N(N-1)$ complex additions for direct summation versus $N\log_2 N$ additions or subtractions for this FFT. Doubling the input nearly quadruples the first count; in the FFT it doubles the work at each level and adds one level. Even copying the slices in Python takes only linear work per level.

At $N=1024$, direct summation takes 1,047,552 complex additions. The FFT uses 5,120 butterflies, each with one addition and one subtraction, for 10,240 operations of these two kinds altogether. These counts omit multiplications and memory traffic, so their ratio is not a speedup measured in seconds.

## 8. Check all the bins, not just the peaks

What would go wrong if we used the opposite sign in `exp`? For $[0,1,0,-1]$ the bin 1 arrow that pointed down would point up. A bar chart would look perfect. Compare the **complex** answers on a signal with a phase shift, then run the inverse and check the samples too. [Run all examples in one Python file](/assets/code/fft.py).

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

Now try the original experiment without touching the motors. Keep just the two bins of the slow vibration:

```python
slow = [0j] * len(X)
slow[3], slow[29] = X[3], X[29]
recovered = inverse(slow)
for n, y in enumerate(recovered):
    assert abs(y - cos(2*pi*3*n/32)) < 1e-10
```

We recovered the slow component without a separate measurement of it. Could we always do that?

## 9. Two ways to misread the bars

**Aliasing.** When we changed a motor's speed, we expected its peak to move. We were assuming the sensor would see a different sequence of displacements. Try changing the speed without changing that sequence. [Reset the two motors](#lab-fft-record) and switch from $7$ to $25\,\mathrm{Hz}$. The smooth curve changes, but **none of the dots move**. The bars still report the slower of the two possibilities. With starting angle zero and integer $n$,

$$
\begin{aligned}
&\cos(2\pi\cdot25n/32)\\
&=\cos(2\pi n-2\pi\cdot7n/32)\\
&=\cos(2\pi\cdot7n/32).
\end{aligned}
$$

No algorithm can distinguish two motions from identical inputs alone. If frequencies up to $25\,\mathrm{Hz}$ matter, we could sample at $64\,\mathrm{Hz}$ and filter out unwanted frequencies at and above half that rate before sampling. Increasing the speed of our FFT would do nothing for the original dots.

Try the **Cancellation** preset: 29 Hz, amplitude 1, phase 180°. At the sample times the second cosine is the negative of the 3 Hz cosine. The table moves between readings, yet **every reading is zero**. This is why four equal readings in our first experiment could never prove the table was still.

**Spectral leakage.** For a different surprise, reset and choose $7.5\,\mathrm{Hz}$. This is below half the sampling rate, but a one-second record contains seven and a half cycles. No integer bin matches it. The cancellation proof used $z^N=1$; for a half-integer difference we get $-1$ instead. Several bars light up even though we added only one vibration.

Record two full seconds at the same rate. Now $N=64$, $\Delta f=0.5\,\mathrm{Hz}$, and the vibration lands on bin $15$. Both vibrations complete whole cycles. Appending zeros to the old record also produces a denser frequency grid, but it doesn't supply the missing second of motion.

![The same 7.5 Hz cosine, analysed with 32 samples, 32 samples plus 32 zeros, and 64 measured samples. Only the last spectrum is confined to one positive-frequency bin.](/assets/img/posts/2026-12-29-fft/padding.svg)
_Just the second motor, amplitude 0.5. Normalize by the number of actual readings. The middle plot samples the same broad peak more densely. In the last plot the neighboring 7 and 8 Hz bars vanish because we measured an additional second._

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

Only sample index one contributes. Its four weights are $[1,-i,-1,i]$. A pulse at index zero gives $[1,1,1,1]$. Both have unit magnitude everywhere. The direction carries the timing. These are raw DFT magnitudes. The one-sided amplitude plot would show $[0.25,0.5,0.25]$ for **both** signals: divide by four and double only the interior bin.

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

The inverse DFT gave us the original samples in the right order. We kept the direction of each arrow as well as its length. The bars show lengths alone. Can two vibrations arrive in opposite orders and still produce identical bars? Let’s test this on two artificial records, not the seismograms at the start.

Record A lasts four seconds. Halfway through, it switches from $3$ to $7\,\mathrm{Hz}$. Record B plays A's **samples** backward. Follow one original sample to its new position. The first sample is now last, the second is next to last, and so on. Visit the samples in A’s order but look up the arrows they get in B. The arrows start at the old last arrow and run backward. We can get them by reflecting the original arrows across the horizontal axis, then rotating them all to match the new starting angle. Because the samples are real, we can just as well reflect and rotate the sum once. Neither operation changes its length. The full-record magnitudes are identical.

Instead of one FFT of the entire recording, take one second of samples, compute the spectrum, and move forward by four samples. Draw each spectrum as a vertical strip, using color for strength. The strips side by side form a **spectrogram**. Read time across and frequency upward: which record starts with the faster vibration?

![The two spectrograms swap the early and late frequency bands when the samples are reversed.](/assets/img/posts/2026-12-29-fft/arrival.svg)
_Each column uses 32 samples with a periodic Hann window. Move forward four samples per column, at 32 Hz. The same color means the same strength in both panels._

{% include interactive/article-lab.html id="fft-window" %}

The static figure uses raw DFT magnitudes. The experiment estimates amplitude, correcting for the window. The 32 Hann weights sum to 16, so a magnitude of 8 at 3 or 7 Hz corresponds to $2\times8/16=1$ in the experiment.

Choose record A, set **Samples per FFT** to 32 and **Start sample** to 0. There's only one vibration in this second. Why do we see **three** bars? The Hann window reduces the weight of the samples near both ends of the interval. Multiplying the 3 Hz cosine by these weights produces the main peak at 3 Hz and two smaller peaks at 2 and 4 Hz. Those neighbors come from the window, not from two extra vibrations.

Keep the window at 32 samples. Move the start from 0 to 48 to 96 (0 s, 1.5 s and 3 s). Only the middle window straddles the change at 2 s. Watch the spectrum below the highlighted column. Return to 0 and switch to B. Which band comes first now?

Finally, start at sample 48 and compare 16 samples with 64. The short window ends just before the new vibration begins. The long one includes both. A longer window gives us finer frequency spacing but makes the instant of the switch harder to pin down.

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

In B the high band comes first. That distinction was invisible in the full-record magnitudes. A shorter window would locate the change more precisely in time but would leave fewer cycles for telling nearby frequencies apart. At a seismic station it matters which part of the trace we measure; the order of arrivals was one of our first clues.

With the original 32-sample window, the four-second record gives us 25 columns. For all 32 bins in each column, direct summation would take $25\times32\times31=24{,}800$ complex additions. The FFT uses $25\times32\times5=4{,}000$ additions or subtractions. Both produce the same picture.

That is what is easy to overlook about the FFT. You can see a new vibration arrive in a spectrogram. You cannot see the thousands of calculations that never had to run. Each butterfly shares two intermediate results, and the same idea works again inside each half.
