---
title: "ROGII Working Note (Part 2): Error Anatomy of Target-Free TVT Geosteering"
date: 2026-07-03 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, rogii, error-anatomy, geosteering, stratigraphy, target-free-alignment, tvt, working-note]
math: true
interactive_labs: [rogii]
pin: false
topic: rogii
lang: en
translation_key: rogii-error-anatomy
series: rogii
series_order: 2
image:
  path: /assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-06-error-anatomy.png
  alt: "Three sources of hidden-tail TVT error: datum offset, stratigraphic-mode ambiguity, and shape or slope error."
  hide_caption: true
  fit: contain
  width: 1672
  height: 941
---

# ROGII Working Note (Part 2): Error Anatomy of Target-Free TVT Geosteering

Read Series 1:

- [ROGII: Leakage-Controlled TVT Recovery Through Target-Free Stratigraphic Alignment (EN)](https://pilkwangkim.github.io/posts/ROGII-Target-Free-Stratigraphic-Alignment-for-TVT/)
- [ROGII: Target-Free 지층 대비로 TVT 복원하기 - 데이터 누수 통제 설계 (KR)](https://pilkwangkim.github.io/posts/ROGII-Target-Free-Stratigraphic-Alignment-for-TVT-KR/)

Kaggle competition:  
[ROGII Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction)

Kaggle Working Note:  
[Working Note: Target-Free TVT Geosteering](https://www.kaggle.com/code/pilkwang/working-note-target-free-tvt-geosteering)

Korean version:  
[ROGII Working Note (2편): Target-Free TVT Geosteering의 오차 해부](https://pilkwangkim.github.io/posts/ROGII-Working-Note-2-Target-Free-TVT-Geosteering-KR/)

Critical reference:  
[Georgy Mamarin - Stop reforking: the best GR fit is the wrong depth](https://www.kaggle.com/code/georgymamarin/stop-reforking-the-best-gr-fit-is-the-wrong-depth)

This note owes a lot to the critical discussion in the notebook above. The key correction is simple but important: a low GR matching cost does not automatically mean that we have found the correct TVT depth. That observation helped move the discussion away from score reforking and toward a more useful decomposition of the remaining error.

---

## Competition Background: This Is Stratigraphic Coordinate Recovery

The Kaggle task statement says that we need to predict `TVT` for the evaluation zone of each horizontal well. That sounds simple, but it hides the real structure of the problem. Here, `TVT` is not just an absolute depth from the surface. It is closer to a stratigraphic coordinate: where the wellbore sits inside the formation column.

That is also how the domain workflow is naturally described. In geosteering, a lateral gamma log is correlated against one or more typewells, often with segmenting, stretching/squeezing, and faulting. In other words, the natural language is not "predict one row at a time." It is "place a horizontal trajectory inside a typewell coordinate system."

A row-wise regressor says:

$$
\hat T_{w,i}=f(MD_{w,i},X_{w,i},Y_{w,i},Z_{w,i},GR_{w,i}).
$$

A geosteering view starts from a well-level coordinate transform:

$$
s_i=\frac{MD_i-MD_{start}}{MD_{end}-MD_{start}},\qquad
\hat T_w(s_i)=\hat D_w+\hat\phi_w(s_i).
$$

Here $\hat D_w$ is the datum: where the well lands in the stratigraphic column. The term $\hat\phi_w$ describes how the tail drifts from that datum. Once this structure is accepted, a good model is no longer just a model with many row features. It is a model that treats **datum, mode, and shape as different kinds of evidence**.

Everything in this note sits on top of that view.

---

## 0. What Changed After Series 1

The main point of Series 1 was that **ROGII should not be treated as ordinary tabular regression. It is better understood as target-free stratigraphic alignment: recovering a TVT coordinate system without looking at the hidden TVT target.**

At that stage, the workflow looked roughly like this:

```text
visible trajectory + GR + typewell + prefix TVT_input
-> target-free pseudo-path
-> residual correction
-> leakage-controlled submission
```

That framing still holds. But after more public notebooks, discussions, refork experiments, and follow-up analysis, a sharper question emerged:

```text
If the target-free framing is correct,
where does the remaining error actually live?
```

If a sequence of peaks and troughs in the measured GR trace appears at just one depth in the typewell, aligning those features should locate the well. It is tempting to conclude that a closer fit always means a more accurate depth.

Georgy Mamarin's notebook provides an important correction: **the best GR fit is not always the correct TVT depth.** A gamma-ray curve behaves like a lithology barcode, but repeated stratigraphic motifs can create plausible matches at multiple depths. The problem is therefore not just choosing the lowest GR cost. It is separating datum error, mode ambiguity, and shape error.

This note revisits the EDA from Series 1 and adds three layers:

| Axis | Question | Current reading |
|---|---|---|
| datum | At what TVT level does the hidden tail sit? | Recoverable for many wells through prefix and heel calibration, but costly when missed. |
| mode | Which stratigraphic bundle are we in? | GR cost margin is often too weak for a hard decision; posterior-mean hedging is more natural. |
| shape | After datum is fixed, how do slope and curvature continue? | The share attributed to shape depends on the order of corrections. |

This is not another final submission recipe. It is almost the opposite: a note about stopping score reforks and asking which errors are recoverable, which ones should be hedged, and which ones should be left to a more structured model.

---

## 1. Why This Is Not Just Tabular Regression

The target column in ROGII is `TVT`. At first glance, one might feed row-level features such as `MD`, `X`, `Y`, `Z`, and `GR` into a row-wise regressor.

But each row is not an independent sample. It is a point along a horizontal well trajectory. The prediction target is not just a scalar per row; it is closer to the **entire hidden-tail TVT path** of a well.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-01-tabular-vs-geosteering.png" alt="Tabular regression versus target-free geosteering" width="94%">
</p>

A row model answers:

$$
\hat T_{w,i}=f(x_{w,i}).
$$

Target-free geosteering estimates a hidden-tail function at the well level:

$$
\hat T_w(s)=\hat D_w+\hat\phi_w(s),\qquad s\in[0,1].
$$

Here, $\hat D_w$ is the well-level datum and $\hat\phi_w(s)$ is the tail shape. The important point is that the evidence supporting these two terms is not the same.

| Component | Main evidence |
|---|---|
| datum | prefix `TVT_input`, heel calibration, contact or formation prior |
| mode | GR/typewell likelihood landscape, PF/beam path, competing minima |
| shape | trajectory, `Z`, formation surface, low-order projection, residual model |

So the model is not a single black-box regressor. It is a path-estimation system that combines several kinds of evidence. A row-wise model can still be useful, but it should be one component inside the larger path system.

---

## 2. The Information Boundary: Visible vs Hidden

The central issue in Series 1 was the leakage boundary. The same boundary remains the starting point here.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-02-data-contract.png" alt="ROGII data contract and prediction target" width="94%">
</p>

For each well $w$, the observed prefix and hidden tail can be written as:

$$
\mathcal P_w=\{i:T^{input}_{w,i}\ \text{is observed}\},\qquad
\mathcal H_w=\{i:T^{input}_{w,i}\ \text{is missing}\}.
$$

The submitted rows are the hidden-tail rows $\mathcal H_w$. A valid estimator may use:

$$
\hat T_{w,\mathcal H}
=F\left(
X_{w,\mathcal P\cup\mathcal H},
T^{input}_{w,\mathcal P},
\text{typewell}_w
\right).
$$

Here $X$ is the observed covariate trace, such as `MD/X/Y/Z/GR`. The full covariate trace is available in the Kaggle input, so it can be used in the batch setting. What is forbidden is the hidden target $T_{w,\mathcal H}$ itself, or statistics fitted from that hidden target.

This distinction matters:

| Signal | Usable? | Why |
|---|---:|---|
| full horizontal GR trace | yes | observed covariate in the test file |
| typewell GR-vs-TVT curve | yes | reference curve |
| prefix `TVT_input` | yes | visible anchor |
| hidden-tail `TVT` | no | target |
| hidden-tail target mean / fitted oracle shape | no | derived from target |
| train-side oracle ladder | analysis only | ceiling measurement, not an inference feature |

A better slogan is not "future GR is leakage." It is:

```text
Use future observed covariates if they are in the test file.
Do not use future target values, or summaries fitted from them.
```

In the notebook, this boundary is fixed early at code level. The visible prefix and hidden tail are separated first; the hidden target is used only for analysis or validation.

```python
is_prefix = horizontal["TVT_input"].notna()
prefix = horizontal.loc[is_prefix].copy()
tail = horizontal.loc[~is_prefix].copy()

safe_covariates = ["MD", "X", "Y", "Z", "GR"]
X_full = horizontal[safe_covariates]          # allowed: observed trace
T_prefix = prefix["TVT_input"]               # allowed: visible anchor
T_tail_true = tail["TVT"]                    # analysis / validation only
```

This small separation matters. Many leakage failures do not come from sophisticated modeling. They come from convenience features that blur this boundary.

---

## 3. Well-Level EDA: The Anchor Is Strong but Not Perfect

The hidden tail can be long. Even a small datum error is repeated over many rows, so row-wise RMSE can be dominated by a small number of difficult wells.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-03-well-summary.png" alt="Well-level prediction zone anatomy" width="94%">
</p>

The constant-anchor baseline is:

$$
\hat T_{w,i}^{const}=T^{input}_{w,L(w)},\qquad i\in\mathcal H_w.
$$

This simple baseline is surprisingly strong. A horizontal well is often drilled to stay within a target formation, so TVT can remain nearly flat for many wells. But the baseline breaks badly in two cases:

1. the hidden tail is long and true TVT drifts gradually;
2. the stratigraphic mode is shifted by one bundle.

Row-wise RMSE is especially sensitive to persistent errors in long tails:

$$
RMSE_{row}
=
\sqrt{
\frac{1}{\sum_w n_w}
\sum_w\sum_{i\in\mathcal H_w}e_{w,i}^2
}.
$$

So there is no contradiction between "80% of wells are roughly localized" and "tail-mean offsets account for a large share of MSE." A few hard wells can replicate a large offset over long tails, and squared error mass then concentrates there.

---

## 4. GR/Typewell Matching: Barcode, Not Label

GR is one of the strongest target-free signals in this competition. The typewell gives a `TVT -> GR` reference curve, while the horizontal well gives an `MD -> GR` trace. A natural idea is to align horizontal GR to typewell GR and read off TVT position.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-04-prefix-typewell-alignment.png" alt="Prefix typewell alignment" width="94%">
</p>

Because the prefix has true `TVT_input`, we can define a prefix consistency cost:

$$
C_w(\delta)
=
\left[
\frac{1}{|\mathcal P_w(\delta)|}
\sum_{i\in\mathcal P_w(\delta)}
\left(
GR^h_{w,i}
-
GR^{tw}_w(T^{input}_{w,i}+\delta)
\right)^2
\right]^{1/2}.
$$

$\mathcal P_w(\delta)$ includes only prefix rows with both GR values available and shifted TVT inside the typewell range. The notebook also clips residuals to [−75, 75] before squaring.

If the cost is low near $\delta=0$, the prefix GR is consistent with the typewell reference. But that is not the end of the problem, because the cost landscape can be multimodal.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-05-prefix-gr-shift-landscape.png" alt="Prefix GR shift landscape" width="94%">
</p>

On the prefix, the known alignment is $\delta=0$. The optimum fell within 2 ft of zero in 752 of 773 wells, and only 15 wells missed by more than 5 ft. This scan checks agreement between the horizontal GR and the typewell at known depths.

The tail can traverse a much shorter interval of TVT, giving us less pattern to match. To hedge across modes there, choose a base path $T^{base}\_{w,i}$ and compare observed tail GR against $GR^{tw}\_w(T^{base}\_{w,i}+\delta)$. Use the resulting **tail** cost $C\_w$ in the weighting rule below.

$$
q_w(\delta)
\propto
\exp\{-C_w(\delta)^2/\tau\}.
$$

This is where Georgy's "the best GR fit is the wrong depth" matters. A repeated lithology motif can create similar GR costs at different stratigraphic depths. The lowest cost does not guarantee the correct TVT datum.

So the useful task is not to keep reforking a single argmin rule. It is to read the structure of the landscape:

| Case | Interpretation | Action |
|---|---|---|
| one sharp minimum | high datum confidence | single path or strong correction |
| competing minima close together | mode ambiguity | posterior mean / hedge |
| minimum conflicts with prefix anchor | calibration or wrong mode suspected | guard / downweight |
| broad flat landscape | weak GR evidence | retreat to anchor or model stack |

---

{% include interactive/article-lab.html id="rogii-alignment" %}

### 4.1 Notebook Snippet: GR Shift Landscape

The claim that GR is a likelihood landscape rather than a label can be checked with a simple prefix-only shift scan. We try a grid of vertical shifts $\delta$ and compute the mismatch between horizontal GR and typewell GR over the visible prefix.

```python
SHIFT_GRID = np.linspace(-40.0, 40.0, 321)
tw = typewell[["TVT", "GR"]].dropna().sort_values("TVT")
pairs = prefix[["TVT_input", "GR"]].dropna()
if len(tw) < 8 or len(pairs) < 80:
    raise ValueError("Insufficient typewell or prefix data")
if len(pairs) > 1400:
    idx = np.linspace(0, len(pairs) - 1, 1400).round().astype(int)
    pairs = pairs.iloc[idx]

tvt = pairs["TVT_input"].to_numpy()
obs = pairs["GR"].to_numpy()
cost = np.full(len(SHIFT_GRID), np.inf)
for i, delta in enumerate(SHIFT_GRID):
    ref = np.interp(tvt + delta, tw["TVT"], tw["GR"],
                    left=np.nan, right=np.nan)
    valid = np.isfinite(obs) & np.isfinite(ref)
    if valid.sum() >= 80:
        residual = np.clip(obs[valid] - ref[valid], -75.0, 75.0)
        cost[i] = np.sqrt(np.mean(residual ** 2))

if not np.any(np.isfinite(cost)):
    raise ValueError("No shift has enough overlap")
best_delta = SHIFT_GRID[np.argmin(cost)]
```

The problem is that `best_delta` alone is not enough. The shape around the minimum carries the more important information:

$$
margin_w=C_{w,(2)}-C_{w,(1)},\qquad
q_w(\delta)\propto \exp\{-C_w(\delta)^2/\tau\}.
$$

$C_{w,(1)}$ is the global minimum. $C_{w,(2)}$ is the lowest local minimum at least 8 ft away. Without such a candidate the margin is undefined. Adjacent samples on the 0.25 ft grid can have nearly equal costs even for a single distinct minimum.

A small margin computed on the tail or high entropy in the tail weights $q_w$ warns against relying on a single shift.

---

## 5. Georgy's Correction: There Is Not One Floor

Georgy's notebook was important not merely because it was a strong public notebook. It was important because it questioned the public fork cluster itself.

The rough ladder is:

```text
carry-last baseline: around 15.9
public fork cluster: around 7.2
public heads: around 5.3-5.5
smooth oracle: around 3
```

These numbers do not indicate one wall. They indicate multiple layers of error mass.

| Interval | Meaning |
|---|---|
| 15.9 -> 9.0 | effect of matching the tail mean, including the mean component of drift |
| 9.0 -> 6-7 | effect of reading slope / dip |
| 6-7 -> 5.x | effect of wiggle, break, and piecewise structure |
| 5.x -> 3.x | remaining ceiling suggested by oracle-like smooth shape |

The initial intuition was close to "GR fit failure is the wall." The later reading is more precise:

1. datum is recoverable for many wells using legal evidence;
2. errors in the datum of a few long wells can dominate MSE;
3. mode ambiguity is hard to resolve from GR cost margin alone;
4. shape and slope remain important, but they are not the whole remaining MSE mass.

This correction is the backbone of the note.

---

## 6. Error Anatomy: Datum, Mode, Shape

The core idea is to stop treating error as one number.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-06-error-anatomy.png" alt="Error anatomy of hidden-tail TVT prediction" width="94%">
</p>

Conceptually:

$$
\begin{aligned}
T_w(s)-\hat T_w(s)
&=\underbrace{D_w^{(m)}-D_w^{(\hat m)}}_{\text{mode}}\\
&\quad+\underbrace{D_w^{(\hat m)}-\hat D_w}_{\text{within-mode datum}}\\
&\quad+\underbrace{\phi_w(s)-\hat\phi_w(s)}_{\text{shape}}.
\end{aligned}
$$

Here $m$ denotes the true bundle, $\hat m$ the chosen one and $D_w^{(k)}$ the datum for bundle $k$. Assuming a common shape across bundles, choosing the wrong mode shifts the entire tail by the difference in datums. The components need not be orthogonal, so their individual squared errors cannot simply be added.

| Error component | Failure mode | Response |
|---|---|---|
| datum | the entire tail shifts up or down | heel calibration, contact, formation prior |
| mode | the model chooses the wrong repeated GR motif | GR likelihood, PF/beam, hedge |
| shape | anchor is right, but slope or curvature is wrong | projection, path smoothing, residual model |

The important point is that these errors are not fixed by the same mechanism. Trying to fix datum error with a slope model can distort the whole tail. Treating mode ambiguity as a hard argmin can lock the estimator into the wrong bundle.

---

## 7. MSE Split: Shape Is Not the Only Thing Left

The baseline carries the last known TVT through the entire tail. Each oracle below uses the true tail to fit a simpler or richer approximation.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-07-shape-slope-decomposition.png" alt="Shape and slope decomposition" width="88%">
</p>

The main rungs are:

| Model | Pooled RMSE |
|---|---:|
| carry-last (`datum_only`) | 15.9018 |
| oracle constant | 9.0354 |
| prefix slope | 76.3878 |
| oracle slope through datum | 8.5008 |
| oracle quadratic through datum | 6.0717 |
| smooth shape oracle | 3.0458 |

The disastrous prefix-slope result is important. A legal signal is not automatically a robust signal. Extrapolating the local heel slope through the full tail can fail catastrophically on some wells.

In MSE terms:

$$
MSE_{\text{recoverable}}
=
RMSE_{\text{datum}}^2
-
RMSE_{\text{smooth}}^2.
$$

Split this into two pieces:

$$
MSE_{\text{tail-mean shift}}
=
RMSE_{\text{datum}}^2
-
RMSE_{\text{constant oracle}}^2,
$$

$$
MSE_{\text{remaining shape}}
=
RMSE_{\text{constant oracle}}^2
-
RMSE_{\text{smooth oracle}}^2.
$$

Squaring the reported RMSE values and taking successive differences gives about 171.23 for the tail-mean shift and 72.36 for the remaining shape. Dividing each by the total reduction of 243.59 gives the shares below.

| Component | Share of recoverable MSE |
|---|---:|
| tail-mean offset from the anchor | 70.3% |
| remaining shape after removing the mean | 29.7% |

The shares depend on this order of oracle corrections. They describe the gap between these reference predictors and do not guarantee the same gains from a deployable model. Consider a linear drift from a correct anchor, increasing uniformly from $0$ to $a$. Its mean square is $a^2/3$ and its squared mean is $a^2/4$. Subtracting the mean alone removes 75% of the error, leaving 25%.

In the actual table, fitting a line through the anchor first gives an RMSE of 8.5008 ft and accounts for 74.1% of the total reduction. The 70.3% share cannot establish how often the datum itself was wrong.

```text
The carry-last error includes both a mean shift and a trend.
Their shares depend on which oracle is fitted first.
```

The notebook computes this split directly from the RMSE ladder rather than hard-coding the percentages:

```python
rmse_datum = ladder.loc["datum_only", "pooled_rmse"]
rmse_const = ladder.loc["oracle_constant", "pooled_rmse"]
rmse_smooth = ladder.loc["smooth_shape_oracle", "pooled_rmse"]

recoverable_mse = rmse_datum**2 - rmse_smooth**2
datum_residual_mse = rmse_datum**2 - rmse_const**2
pure_shape_mse = rmse_const**2 - rmse_smooth**2

datum_share = datum_residual_mse / recoverable_mse
shape_share = pure_shape_mse / recoverable_mse
```

The calculation pools squared errors across rows. Long tails therefore carry more weight than short ones.

---

## 8. Tie Wells: Use Posterior Mean, Not Overconfident Decisions

For some wells, two datums $a$ and $b$ can both be plausible. Suppose:

$$
T\in\{a,b\},\qquad \Pr(T=a)=p.
$$

If we had to name the correct mode, picking the more probable one would maximize our chance of being right. But the submission is a depth, not a mode label. A wrong guess at one end of the interval misses by the full gap between the two depths. An intermediate prediction misses more often but can avoid that large squared penalty. The depth that minimizes expected squared loss is the posterior mean:

$$
\hat T = p a + (1-p)b.
$$

The conditional variance is:

$$
\operatorname{Var}(T\mid a,b,p)=p(1-p)(a-b)^2.
$$

If the two modes have similar prior probabilities and the observations barely distinguish them, $p\approx 1/2$ and a midpoint hedge is natural. In souldrive’s tie analysis, a cost-margin correlation of $r=+0.054$ offers little linear evidence for committing to one mode.

The nuance is:

```text
p is not a magic mode detector.
p is a confidence weight.
```

That is, $p$ does not always pick the correct mode. It prevents the estimator from betting everything on one mode when the evidence is ambiguous. A meaningful part of the small public fork differences probably lived in this zone.

The squared-loss reason is straightforward. If $p\ge 1/2$ and we always hard-commit to $a$, the expected loss is:

$$
R_{\text{hard}}=(1-p)(a-b)^2.
$$

If we use the posterior mean $\hat T=pa+(1-p)b$, the expected loss is:

$$
R_{\text{mean}}=p(1-p)(a-b)^2.
$$

The improvement is:

$$
R_{\text{hard}}-R_{\text{mean}}=(1-p)^2(a-b)^2\ge 0.
$$

So unless $p$ is already very close to 0 or 1, a hard decision is unnecessarily risky under squared loss. This is why hedging tie wells is not just a leaderboard trick; it matches the loss function.

---

{% include interactive/article-lab.html id="rogii-hedge" %}

## 9. Evidence-to-Architecture Ladder

The conclusion is not "use this feature." The better conclusion is that an observation should pass through a ladder before it becomes a submission component.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-08-evidence-architecture-ladder.png" alt="Evidence to architecture ladder" width="94%">
</p>

In one line:

$$
\text{observation}
\rightarrow
\text{estimator}
\rightarrow
\text{validation}
\rightarrow
\text{profile policy}.
$$

For example, a GR/typewell landscape should flow like:

```text
observed GR/typewell mismatch
-> likelihood surface
-> posterior-like mode weight
-> guarded estimator or hedge
-> profile-specific use
```

The reverse direction is dangerous:

```text
public score improves
-> therefore the signal is private-safe
```

That inference is too fast. A public-aggressive policy and a private-safe policy should be separated.

---

## 10. Three Operating Profiles

The final figure summarizes this policy distinction.

<p align="center">
  <img src="{{ site.baseurl }}/assets/img/posts/2026-07-03-rogii-working-note-target-free-tvt-geosteering/fig-09-operating-profiles.png" alt="Three operating profiles" width="94%">
</p>

The same evidence base can lead to three different profiles:

| Profile | Goal | Risk |
|---|---|---|
| public-aggressive | reproduce public LB behavior | may depend on overlap signal |
| hybrid | balance path and learned correction | even small overrides need validation |
| private-safe | unseen-well robustness | public score can be lower |

Conceptually:

$$
\hat T_i^{profile}
=
\hat T_i^{path}
+
g_i^{profile}\Delta_i^{model}
+
h_i^{profile}\Delta_i^{overlap}.
$$

For a private-safe profile, $h_i^{profile}=0$. A public-aggressive profile may allow $h_i^{profile}>0$, but then it should be described as public-overlap exploitation, not private-safe evidence.

Without this distinction, notebook discussions easily blur two different claims:

```text
This scores well on public LB.
```

and

```text
This generalizes to unseen wells.
```

These are not the same claim.

---

## 11. What "Stop Reforking" Really Means

The phrase I like most from this line of discussion is "stop reforking." This is not merely a moral claim about not copying public notebooks. It has a technical meaning:

```text
If the score difference is inside the stochastic refork band,
it is not yet evidence of a better method.
```

In ROGII, PF, beam search, selector logic, stochastic sampling, overlap between training and public test wells, and Kaggle execution variance all interact. The same code, or almost the same code, can move by a few hundredths. A difference between 7.20 and 7.25 is not always a strategy difference.

The better questions are:

| Weak question | Better question |
|---|---|
| Did this fork improve by 0.03? | Which component did it improve: datum, mode, or shape? |
| Where is the best GR argmin? | Is the cost landscape unimodal or bimodal? |
| Did public score improve? | Is this private-safe evidence or public-overlap policy? |
| Is CV RMSE lower? | Was the composed inference path evaluated end to end? |

That is the role of this note: not to keep tweaking leaderboard recipes, but to locate the error and decide what kind of experiment should come next.

---

## 12. Series 2 Takeaways

Series 1 reframed ROGII as target-free stratigraphic alignment. Series 2 asks the next question:

```text
Once we agree this is geosteering,
what exactly are we trying to recover?
```

The current answer is:

1. **Datum recovery is strong but not perfect.**  
   Heel calibration and typewell alignment recover the datum for many wells. Missed datum is copied through the tail and becomes expensive in MSE.

2. **GR argmin is not a label.**  
   Repeated stratigraphic motifs can make the best fit land at the wrong depth. GR should be read as a likelihood landscape.

3. **Tie wells should be hedged.**  
   When hard mode-selection evidence is weak, the squared-loss answer is the posterior mean.

4. **The order of corrections matters.**<br>
   The split between offset and slope depends on which is removed first. Measure the mean error and variance within each well on the current model’s own residuals.

5. **Validation must be composed.**  
   Measuring selector, projection, guard, correction, and postprocessing in isolation can be misleading. The complete inference path should be evaluated.

The next step is not more reforking. It is better decomposition:

```text
datum: recover when evidence is strong
mode: hedge when evidence is ambiguous
shape: model only after datum/mode are under control
policy: never confuse public-aggressive with private-safe
```

That is why I wanted to write this note.

---

## References

- [ROGII - Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction)
- [ROGII Geological Operations / StarSteer overview](https://rogii.com/solutions/geological-operations)
- mycarta, [ROGII Geosteering Toolkit](https://github.com/mycarta/rogii-geosteering-toolkit)
- Pilkwang Kim, [*Working Note: Target-Free TVT Geosteering*](https://www.kaggle.com/code/pilkwang/working-note-target-free-tvt-geosteering)
- Georgy Mamarin, [*Stop reforking: the best GR fit is the wrong depth*](https://www.kaggle.com/code/georgymamarin/stop-reforking-the-best-gr-fit-is-the-wrong-depth)
- Pilkwang Kim, [ROGII: Leakage-Controlled TVT Recovery Through Target-Free Stratigraphic Alignment](https://pilkwangkim.github.io/posts/ROGII-Target-Free-Stratigraphic-Alignment-for-TVT/)
- Pilkwang Kim, [ROGII: Target-Free 지층 대비로 TVT 복원하기 - 데이터 누수 통제 설계](https://pilkwangkim.github.io/posts/ROGII-Target-Free-Stratigraphic-Alignment-for-TVT-KR/)
