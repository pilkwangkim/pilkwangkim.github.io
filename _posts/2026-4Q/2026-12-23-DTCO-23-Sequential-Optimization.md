---
title: "DTCO C · Eight simulations left: where should the optimizer look?"
description: "A Gaussian process competes with a grid and random search. Count every expensive run, then ask why a confident model can still miss the best design."
date: 2026-12-23 09:00:00 +0900
categories: [Engineering, VLSI]
tags: [dtco, bayesian-optimization, optimization, ppa]
topic: dtco
math: true
lang: en
translation_key: dtco-23
series: dtco-from-scratch
series_order: 23
dtco_id: "23"
dtco_part: C
image:
  path: /assets/img/posts/dtco/23-cover.png
  alt: "A smooth cheap prediction and a more irregular evaluator for the same 41 settings."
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

The remaining budget before the design review will pay for eight high-fidelity simulations. There are 41 legal settings of a layout parameter. A colleague proposes eight roughly evenly spaced settings. Another suggests learning a curve from the first few runs and letting it choose the rest. A third has an inexpensive model of the broad trend.

Whose results would you take to the review? Before launching anything, agree on the score: the **smallest delay actually evaluated** by the expensive model, not the lowest point a fitted curve predicts.

{% include dtco/notebook.html %}

## A benchmark we can inspect afterwards

Number the settings from 0 to 40. Give the cheap model a smooth bowl with a minimum at 17. Add a ripple and a localized penalty to the expensive evaluator. Think of a layout that gets better as a gate grows until extra loading hurts, with additional irregularities when the routing changes. Both curves are synthetic delays in ps.

{% include dtco/diagram.html %}

All candidates pass the design constraints in this test. The search can use an expensive result only after paying for that setting. The code computes the full curve in advance so we can grade each search afterwards, but exposes only the queried results to the optimizer. That grading work is separate from the search budget.

## Predict a value and say how uncertain it is

Imagine covering the first graph with paper and punching a hole over one setting. You can see the answer there. To guess what happens next door, you have to decide how much one setting tells you about another. If the setting is a wire length, a nearby length might be informative. If it is an arbitrary row number in a list of unrelated layouts, the neighboring row could be meaningless.

A **surrogate** is a cheaper predictor of an expensive calculation. A Gaussian process (GP) describes a distribution over possible curves. Start with a mean curve $m_0(x)$ and a rule for how errors at different inputs tend to move together. Our rule assigns nearby settings similar deviations:

$$
k(x,z)=5^2\exp\left[-\frac{(x-z)^2}{2\cdot4^2}\right].
$$

Imagine drawing many plausible curves before seeing any data. At a given setting, the heights of these curves follow a normal distribution. A GP makes a stronger assumption: the heights at **all the settings together** have a joint normal distribution.

Pick two settings. On each curve, subtract the corresponding mean from each height and multiply the two deviations. The average product is the **covariance**. It is positive when products from deviations of the same sign outweigh those from opposite signs. The function $k$, called the **kernel**, specifies this covariance. Divide by the product of the two standard deviations to get the correlation.

Before seeing data, the standard deviation is 5 ps. Two settings four steps apart have correlation $e^{-1/2}$, about 0.61. This is a modeling choice. If one step forces an abrupt redesign, the assumed smoothness can be wrong.

Suppose the prior mean is 70 ps and our only observation at setting 0 is 76.404 ps. In the noiseless model the predicted offset at setting 4 is $6.404 e^{-1/2}$ ps. Far away, the offset fades toward zero and the uncertainty returns toward 5 ps.

{% include dtco/diagram.html panel="2" %}

<details markdown="1">
<summary>One observation: why does the uncertainty shrink?</summary>

Let $U$ and $V$ be independent standard normal draws. For the two settings, write their possible delays as

$$
\begin{aligned}
D_0 &= 70+5U,\\
D_4 &= 70+5cU\\
&\quad+5\sqrt{1-c^2}\,V,\\
c&=e^{-1/2}.
\end{aligned}
$$

The first random draw contributes to both delays. The second affects only the prediction at the other setting. These draws describe our uncertainty about the curve; rerunning this deterministic simulator would give the same answer. Each delay has variance 25 and the covariance is $25c$. Observing the first delay tells us $U=(76.404-70)/5$ exactly in this model. Only the term involving $V$ remains uncertain. The new mean at the second setting is 73.884 ps and its standard deviation is $5\sqrt{1-c^2}\approx3.975$ ps.

An unexpectedly low observation would shift the mean in the other direction, but leave exactly the same standard deviation. With the kernel and observation noise fixed, the uncertainty here depends on **where we looked**, not how surprising the answer was.

</details>

After each observation we update the mean $m$ and standard deviation $\sigma$. For **Bayesian optimization**, turn that prediction into a decision. Evaluate the untried setting minimizing

$$
a(x)=m(x)-w\sigma(x).
$$

The first term rewards a low predicted delay. Subtracting uncertainty also makes unexplored settings attractive. This **lower confidence bound** is a search score, not a promise that the next result lies above it. With $w=0$ the decision ignores uncertainty.

For a small decision separate from the benchmark, suppose A is predicted at 64 ps with a standard deviation of 1 ps. B is predicted at 68 ps with a standard deviation of 5 ps. With no uncertainty bonus A wins. With weight 2, the scores are 62 ps and 58 ps. B wins the **next simulation**, not the design review. The distinction matters if its measured delay comes back at 73 ps.

{% include dtco/diagram.html panel="3" %}

This choice between checking a promising result and learning about a poorly known region is often called **exploitation versus exploration**. The [practical guide by Snoek, Larochelle and Adams](https://www.cs.princeton.edu/~rpa/pubs/snoek2012practical.pdf) discusses several rules for making it.

<details markdown="1">
<summary>How the GP update becomes a linear solve</summary>

Let $X$ index the observed inputs, with results $y$. Let $K$ be the matrix of pairwise kernel values for the full grid. Solve for a column of weights at each candidate $x$:

$$
(K_{XX}+\epsilon I)v_x=K_{Xx}.
$$

Then the conditional mean and latent variance are

$$
\begin{aligned}
m(x)&=m_0(x)\\
&\quad+(y-m_0(X))^T v_x,\\
\sigma^2(x)&=K_{xx}-K_{xX}v_x.
\end{aligned}
$$

The tiny diagonal term below helps the numerical solve. For noisy runs one would also model observation noise. [Rasmussen and Williams, chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf) derives these equations by conditioning a joint normal distribution. They quantify uncertainty under the chosen model, not systematically missing physics.

</details>

## Spend the same budget three ways, then try a fourth

Give a grid, random search and the ordinary GP eight expensive calls each. The ordinary GP starts with a constant mean of 70 ps. Both GP searches use an exploration weight of 2 and pay for their initial endpoints and midpoint. For a fourth method, assume evaluating **all** cheap settings costs one expensive call. Use the cheap curve as the mean and learn its errors with seven expensive calls. This is a simple two-level strategy; [multi-fidelity optimization](https://proceedings.mlr.press/v70/kandasamy17a.html) can also choose which accuracy to request at each step.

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

The grid gets 62.156 ps. Across 1,000 independent random searches, the median best delay is 62.156 ps, with the middle half between 60.623 and 63.201 ps. Each random search gets eight calls; we do not report the luckiest of 1,000 as an eight-call result.

We can check the random baseline without fitting a model. With eight distinct draws each setting has probability $8/41\approx19.5\%$ of being visited. That is also the chance of hitting the unique optimum. Missing it once tells us little. To ask a more practical question, count how many settings meet a timing target. If five qualify, missing them all requires drawing eight times from the other 36 settings

$$
\Pr(\text{no success})=\frac{36}{41}\frac{35}{40}\cdots\frac{29}{34}.
$$

Each factor is the fraction of misses still available after the previous misses. This calculation assumes uniform sampling without replacement, exactly what the code requests. The product is about 31.7%, so the chance of finding at least one passing setting is about 68.3%.

The ordinary GP gets 63.201 ps and the two-level search 63.965 ps. Both miss setting 15, where the hidden minimum is 60.586 ps.

Pause after the ordinary GP evaluates setting 12. Look at 15 and 28 on the upper chart. The blue mean predicts a shorter delay at 15, but the model is more uncertain at 28. After the uncertainty bonus, the orange scores are about 61.40 ps and 60.30 ps, respectively. The lower score sends the next call to 28. On the lower chart we can see the dip the model missed. Advance the search to the last call: it goes to 25.

{% include dtco/experiment.html %}

<details markdown="1">
<summary>Exercise: try an exploration weight of 1. Did you beat the grid?</summary>

This run visits 15 and finds the minimum. Choosing the winning weight after inspecting the curve also uses information that was unavailable at launch. For a fair new comparison, freeze the policy and test it on unseen problems. Charge tuning or report its cost separately.

</details>

## What changes when the expensive job is a chip implementation?

A continuous device sweep may support a smooth GP. A circuit with a different connectivity graph needs inputs that describe cells and nets, not just a design ID. Test the predictor on held-out designs, not just neighboring points from the same sweep. When fitting a compact model, several parameter sets may match the same current trace. Ask for an additional bias or charge measurement where the fits disagree. An optimizer cannot infer a unique parameter from indistinguishable data.

For block design, first distinguish a routing failure from a completed design with poor timing. A [constrained search](https://proceedings.mlr.press/v32/gardner14.html) can learn where legal results are likely.

If lower power and shorter delay both matter, put a reference point above and to the right of every feasible result. Draw a rectangle from each verified result to that point. The shaded region covers power–delay combinations for which we already have a design at least as good on both counts. A candidate that adds area improves the set of available trade-offs, the **Pareto frontier**. [Expected hypervolume improvement](https://arxiv.org/abs/2006.05078) averages that possible gain over uncertain predictions.

{% include dtco/diagram.html panel="4" %}

Read the new point as 7 mW and 80 ps. From there to the reference is a large rectangle, but the old designs already cover much of it. Only the strip from 7 to 9 mW and 80 to 95 ps is new. Its area is $2\times15=30$ mW·ps. This is a geometric score in the chosen coordinates, not energy consumed during a measured operation.

An automated agent can propose settings and launch a flow such as the [OpenROAD AutoTuner](https://openroad-flow-scripts.readthedocs.io/en/latest/user/InstructionsForAutoTuner.html). Give a separate checker responsibility for matching the job ID, tool and library versions, constraints, seeds, units, completion status and report stage. Keep failed jobs and their costs. A stale timing report from yesterday's successful run must never turn today's failed route into the new optimum.

If we had chosen the grid before the review, we could recommend setting 17 at 62.156 ps. It beats both GP searches at the original weight. The lower minimum we uncovered while grading was not available to any of those three searches. On a real design, bring the best **verified** setting that meets the constraints, with the conditions and reports needed to reproduce it.
