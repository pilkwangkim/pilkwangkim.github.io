---
title: "ARC-AGI-3 Part 2: Where a Mathematically Perfect Idea Went to Die"
date: 2026-08-04 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, arc-agi-3, ai-agents, arc-agi, benchmark, working-note, world-models]
math: true
pin: false
image:
  path: /assets/img/posts/2026-08-04-arc-agi-3-part-2/cover.png
  alt: "ARC-AGI-3 - an agent cycling through observe, hypothesize, act, feedback"
topic: arc-agi-3
lang: en
interactive_labs: [arc]
translation_key: arc-agi-3-part-2
series: arc-agi-3-main
series_order: 2
---

# ARC-AGI-3 Working Note 2: Where a Mathematically Perfect Idea Went to Die

> **This is a working note.** Part 1 drew a map of the competition; this is the record of six weeks spent actually walking it. Four submissions, two infrastructure accidents, and one idea that was mathematically flawless and died to a single line in the rules. The one-sentence conclusion, up front: **what moved my score the most over these six weeks was not an algorithm - it was re-reading where I measure and what the rules actually permit.** All numbers are as of August 4, 2026.

Part 1: [ARC-AGI-3: The Benchmark Nobody Has Solved Yet]({{ site.baseurl }}{% post_url 2026-2Q/2026-06-24-arc-agi-3-the-benchmark-nobody-has-solved %})

## 0. Four submissions, a suspiciously narrow band

I submitted four times over six weeks: 0.86 / 0.88 / 0.89 / 0.93.

Could a few lucky draws explain the 1.4-1.9 scores above me? Four submissions in a 0.07-wide band suggest modest variation, but the code changed between runs. These four scores cannot establish the variance.

Before that, two accidents worth recording, embarrassing as they are.

## 1. A silent fallback and a failed final save

**Accident ①.** My first submission (0.86) was not my agent. While creating the notebook in the Kaggle UI, the wrong dataset got attached (the **stock source bundle instead of my modified one.** My code was built as a ladder of failsafes: "if a dependency is missing, degrade quietly to stock behavior." The ladder worked exactly as designed. So, with no error anywhere, a stock agent carrying none of my modifications got submitted), and I sat there evaluating my ideas against its score.

The lesson is not "don't build failsafes." It is: **degradation may be allowed, but silent degradation must not be.** The commit stage now crashes immediately if the bundle lacks my modules, and the assembled agent's class name is verified in the log.

**Accident ②.** The next version ran flawlessly for seven hours and **died at the final save step.** The framework pickles the agent object at the end of a run, and a class I had created dynamically with `type()` at runtime has no module attribute for pickle to reference. The code I was extending used module-level classes for exactly that reason. Framework conventions usually have reasons, and those reasons hide not in comments but in invisible contracts like the **serialization path**.

The shared lesson: before testing your hypothesis, ask whether the **testing pipeline itself has been tested.**

## 2. A mathematically perfect idea, and the place it died

The first time through a puzzle I have to try moves to learn what they do. Once I know a solution, I can skip many of those experiments. The score rewards finishing in fewer actions, so a shorter second run should be worth more as long as the first has not already reached the score cap. Would the evaluator actually credit that shorter solution?

### 2.1 The idea: re-submit a won game, cheaper

As in Part 1, the score for a completed level is

$$
s_\ell = \min\!\left(\left(\frac{h_\ell}{a_\ell}\right)^{2},\ 1.15\right)
$$

Here $h_\ell$ is the human baseline and $a_\ell$ is the agent action count. Halving the count quadruples the score until the cap binds. A score of 0.25 becomes 1, whereas a score of 1 can rise only to 1.15. I found this line in the scoring engine bundled with the competition data.

```python
# scorecard: one game card's score
return max(run.score for run in self.runs)
```

A card's score is the **maximum over its plays**. The strategy then writes itself. Immediately after winning a game, open one more play of it and win again - this time without the waste. Not by naively replaying the winning trajectory, but by accumulating every observed transition $(s, a) \to s'$ into a graph and replaying the **shortest path**. The winning route is itself in the graph, so the shortest path can never be longer; verify every replayed step against the recorded frame, and abort on the first mismatch. Aborting is free, because the recorded win still owns the max. **A score-monotone device with exactly zero downside.**

I designed it, built it, and passed all nineteen unit tests. Locally, it was flawless.

### 2.2 Where it died: one line

Another file in the engine contained this:

```python
# api: competition mode
if scorecard.competition_mode and scorecard.has_environment(game_id):
    return None, False
```

**Competition mode refuses a second run of the same game id.** The second play you would take a max over cannot exist. `max(run.score for run in self.runs)` is true - but in competition, `self.runs` always has length one. The math was perfect; one premise was false.

A footnote: the public fork I build on ships its own win-then-replay machinery of the same family. Equally dormant in competition mode, forever. Hundreds of teams copy and run that fork; I wonder how many know. Everyone runs the same code and nobody reads it - hold that observation, because it pays off again later.

### 2.3 The autopsy found a second cause of death

Could I have reproduced the path if a second play were allowed? I checked all 760 (board, action) pairs observed more than once. **270 pairs (35.5%) led to different next states** across visits. The proportion ranged from 0% to 57% by game. Unobserved timers or animation phases could explain some of the variation. Identical frames need not encode identical internal states.

The denominator behind 35.5% is repeated pairs. This is neither a per-action failure probability nor an estimate of the fraction of games that cannot be replayed.

## 3. Luck or skill: a gap no lottery can close

With the idea buried, the original question remained. What is the gap between 0.9 and 1.5?

Consider repeated submissions of a fixed agent with temperature 0.6 and a random seed. As a sensitivity calculation, suppose the scores $S_i$ are independent normal draws with mean $\mu$ and standard deviation $\sigma$. The expected best of $N$ draws is then

$$
\mathbb{E}\!\left[\max_{i \le N} S_i\right] \approx \mu + \sigma\, a_N,
\qquad a_{10} \approx 1.5,\quad a_{24} \approx 1.9,\quad a_{60} \approx 2.3.
$$

The coefficient $a_N$ is the expected maximum of $N$ independent standard normal draws. With $\Phi$ the standard normal CDF, the probability that the maximum is at most $z$ is $\Phi(z)^N$. Taking the mean of that distribution gives $a_4\approx1.03$ and $a_{24}\approx1.95$.

One game gave me 0.583 / 0.444 / 0.015 on three attempts. The public score averages 55 games (Part 1). With independent, equal-variance fluctuations, the standard deviation of the mean over $n$ games scales as $1/\sqrt n$. In local simulations, clones of a game can move together. Moreover, the four submissions did not all use identical code. I use $\sigma\approx0.05$-$0.10$ as a range for sensitivity analysis, not as an estimate established by these four scores.

<details markdown="1">
<summary>Probability of a score range no wider than 0.07</summary>

Let $R_n$ denote the maximum minus the minimum. For each of the $n$ choices of which draw is smallest, all other $n-1$ draws must fall within $d$ above it. Writing $\phi$ for the standard normal density gives

$$
\Pr(R_n\le d)
=n\int_{-\infty}^{\infty}
\phi(z)\,[\Phi(z+d/\sigma)-\Phi(z)]^{n-1}\,dz.
$$

Numerical integration with $d=0.07$ and $\sigma=0.176$ gives about 4.27% for three scores and 0.78% for four. Both figures assume independent repetitions under the same conditions.

</details>

For $\mu = 0.89$ and $\sigma = 0.10$, **the expected best after 24 submissions is about 1.08**. The second-place team at the time had 1.69 after seven submissions. In this model the expected gain from four to 24 submissions is $\sigma(a_{24}-a_4)\approx0.05$-$0.09$ points. I decided to work on raising $\mu$ itself.

## 4. Measuring in the wrong place: discovering token starvation

To raise $\mu$ you need the bottleneck, and to see the bottleneck your measurement must be right. Which is where the most embarrassing discovery came from.

There are **110 hidden environments**. The local simulator repeats 25 public games under distinct IDs to reach 110 runs. Concurrency 28 and a 7,920-second cap per run are the settings used here to fit the nine-hour budget.

$$
\underbrace{\left\lceil \tfrac{110}{28} \right\rceil}_{4\ \text{waves}} \times 7{,}920\,\text{s} = 31{,}680\,\text{s} \approx 9\,\text{h},
\qquad 7{,}920 = \tfrac{32{,}400}{4} - 180.
$$

Dividing nine hours among four waves gives 8,100 seconds each. Reserving 180 seconds per wave for overhead leaves 7,920 seconds per run.

I measured aggregate throughput on a single GPU with 28 concurrent local clones and hidden baselines. Splitting that throughput equally gives this **token** budget per run.

$$
\text{tokens/run} \approx \frac{204\ \text{tok/s} \times 7{,}920\ \text{s}}{28} \approx 5.8 \times 10^{4},
$$

50-60k tokens per run - roughly **30 to 150 actions**. Meanwhile, I had been observing my agent in an offline 4-game commit run at ~190k tokens per run. An environment more than three times richer. The bottleneck I kept seeing there (900-action thrash on a single level) is a phenomenon that **doesn't even have time to occur** under this cap. At 204 tokens per second, nine hours divided equally among 110 runs sets a ceiling near 60k tokens per run. The number of waves changes in whole steps as concurrency changes.

In the local simulation, 13 of 28 runs (46%) clear level 1, often cheaply (8-38 actions) - and **no run cleared level 2.** The problem was never waste. It was depth.

After this, I replaced the commit pipeline with the competition simulator. If the place you measure differs from the place you are scored, every A/B built on top is noise.

{% include interactive/article-lab.html id="arc-token-budget" %}

## 5. v6: one gap the rules left open, one bug nobody saw

From the wreckage of the dead idea, two things were salvaged. They are what this week's submission (v6) contains.

### 5.1 Cross-clone transfer in the local simulator

Each game ID can be played once. In the local simulator, copies of the same game have distinct IDs, so a later copy can try an earlier one’s solution. We have no evidence that hidden games repeat. Without repeats this mechanism is inactive.

- The first clone of a family (the scout) publishes a waste-stripped action segment to a process-global store each time it clears a level.
- Sibling clones replay that segment on their own (single) run, **verifying every step**; the first divergence aborts back to the normal loop - so when hidden state changes the outcome (§2.3), it switches itself off early.
- A scheduler dispatches each family's scout ahead of its siblings.

The skeleton of this machinery already existed in the public fork I build on. **It just was never armed.** The observation from §2.2 returns here - hundreds of teams copy and run this code, and almost none has flipped the lever sleeping inside it. The cheaper copying is, the more the act of actually reading the code is worth.

### 5.2 Why earlier notes never reached the next turn
{: id="52-the-memory-mechanism-that-never-once-fired" }

The harness contains a designed long-term memory that survives context eviction: each turn, the model is asked to write labeled note lines (`World model:`, `Plan:`, …), which are harvested from the response and re-injected into later prompts as "the working world model carried from earlier turns." But the harvest reads only the response's `content` field - and a reasoning-parsing serving stack returns the model's entire output in `reasoning`, leaving `content` empty. In my logs, **465 out of 465 responses had zero content characters.** The memory mechanism could not have carried notes through that field in any of the logged responses.

The fix is a single patch point: at the one gateway every response passes through, if `content` is empty and the reasoning parses to labeled notes, surface just those lines. One trap, caught by an adversarial review after implementation: the label parser is greedy (unlabeled follow-on lines keep gluing onto the previous label), so the 1,709 characters of chain-of-thought following a `Plan:` line would have been harvested as "the plan," turning the bug fix into a machine that injects two kilobytes of noise into every prompt. It now carries a 280-character per-key cap.

On July 29, OpenAI reported **13.3%** on the public set with ARC Prize’s generic evaluation harness, which discarded reasoning after each move and truncated history. With the same GPT-5.6 Sol weights, OpenAI reported **38.3%** in its own setup with retained reasoning and compaction. Both settings changed together. Their individual effects and the benefit of repairing our own memory path require separate measurements.

## 6. Where to dig next: a plan derived, not felt

This section is the real reason I wrote this post. Eight weeks remain until Milestone #2 (September 30). Here is how I am allocating them - derived from the score's structure rather than from intuition.

### 6.1 The objective: μ, not σ

Under the assumptions in §3, increasing the number of submissions from four to at most 60 gives an expected gain of $\sigma(a_N - a_4) \le 0.15$ points. The gap to the top was 0.5-0.9. I decided to focus on raising the mean and reserve submissions for the last stage of testing a hypothesis.

### 6.2 Decompose the score and the priorities fall out

A game's score is a level-weighted average: in an $n$-level game, level $\ell$ carries weight $\ell / \sum_{k=1}^{n} k$. For a typical $n = 7$ the denominator is 28, so clearing level 1 **perfectly, at human efficiency** earns just $1/28 \approx 3.6\%$ of that game. Level 2 adds twice that: 7.1%.

In §4 the level 1 completion rate was 46% and the level 2 completion rate was 0%. Write $p_\ell$ for the probability of completing a level and $s_\ell$ for its mean score conditional on completion. Ignoring the game cap for this approximation gives

$$
S \approx 100 \times \mathbb{E}_{\text{games}}\!\left[ \frac{p_1 s_1 \cdot 1 + p_2 s_2 \cdot 2 + \cdots}{\sum_\ell \ell} \right].
$$

- **Scale check.** With $p_1 \approx 0.46$ and $p_2 \approx 0$, a seven-level game would yield about 0.9 points for $s_1$ near 0.55. This is an illustrative value inferred from the score.
- **Clear only L1, but on every game at human efficiency** ($p_1 = 1, s_1 = 1$): $1/\Sigma\ell \approx 3$-$5\%$ per game → total **~3.5**. Nearly double the current leader (1.86).
- **Clear L1 at human efficiency in every game and L2 in half of them.** In seven-level games, $s_2=0.5$ gives $100(1+2\times0.5\times0.5)/28\approx5.36$ points. With $s_2=1$ the result rises to about 7.14.

The frontier of this competition is not exotic technology. It is **"clear level 1 cheaply everywhere, sometimes clear level 2."** The marginal-gain ordering follows: ① L1 clear rate (from 46%), ② L1 efficiency, ③ L2 clear rate - and the fact that ③ carries double ①'s weight, combined with token starvation, produces the priority list below.

### 6.3 Three digs, and why in this order

Under a ~100-action-per-run budget, I see exactly three levers on those marginal gains.

**First, memory continuity.** If the model loses the rules it has discovered when old turns leave the context, it has to rediscover them with the remaining budget. The Sol comparison and our 465/465 observations motivated a harness repair and a comparison of eviction against compaction. I would check both the carried notes and the L1 completion rate in simulation.

**Second, cross-clone transfer.** Replaying a successful L1 path could free more of the 50-60k token budget for L2. Five of five recorded paths replayed successfully in fresh instances offline. If the fingerprint fails to identify a clone in the hidden set, transfer is inactive. I would track how often a path was published and adopted and how many runs cleared L2.

**Dig 3: token throughput (armed trigger, waiting).** In a token-starved regime, tokens per second is the amount of thinking a run gets to do. Blackwell-native 4-bit (NVFP4) weights for our model would raise it meaningfully - traded against quantization quality, so it does not move without measurement. The trigger (public weights appearing) is defined; until then, watch.

The logic of the ordering: **digs 1 and 2 are repairs and reallocations of things we already have - low cost, fast verification, and they multiply** (better memory means scouts clear more; scouts clearing more means more to transfer). Dig 3 is a multiplicative constant whose trigger is external.

### 6.4 What I am explicitly not doing, and why

| Discarded | Reason |
|---|---|
| Resubmission lotteries | $\sigma \approx 0.05$-$0.10$; expected gain capped at 0.15 (§6.1). |
| Anything replay-banking shaped | Competition mode refuses the second run (§2.2). Closed until the rules change. |
| Caching by frame and action alone | In 35.5% of repeated pairs, the next state varied (§2.3). The frame may omit information such as the phase of an animation. |
| Bigger context windows | The KV cache is already ~5× oversubscribed at 28 runs × 32k context. Growing it kills throughput. |
| Bigger models | Same reason. Under token starvation, parameters trade against throughput. |
| Tuning on the 4-game offline commit | An environment 3× richer than the scored one (§4). Noise, not measurement. |

### 6.5 Schedule (backwards from M2)

- **Now-week 1**: measure v6. From the simulator and the submission: transfer publish/adopt rates, the revived memory channel's actual contents, L1 clear rate and L2 clear-rate distributions. This commit already produced the first ten segment publishes ever observed.
- **Weeks 2-4**: deepen dig 1 (eviction → compaction); variant of dig 2 for families with substantial hidden state (transfer learned rules as text instead of actions). Every variant must pass a simulator A/B before it earns a submission.
- **Weeks 5-7**: converge on the measured winners; watch the NVFP4 trigger; start offline distillation of a small action prior from public-game trajectories.
- **Week 8**: freeze. No new ideas in the final approach to M2 - the same principle I wrote down in Part 1.

## 7. Three lines of lessons

Six weeks, compressed:

1. **Verify the pipeline first.** A silent fallback hid one error. The other surfaced at the final save.
2. **Math is only as good as premises, and the rules set the premises.** One line of the scoring engine voided a flawless design. Read the system, not the leaderboard.
3. **If the measurement point is wrong, everything above it is wrong.** Only after aligning where I measure with where I am scored (token starvation, 110 runs) did the real bottleneck become visible - depth, not waste.



---

### Resources

- [ARC Prize 2026 - ARC-AGI-3 on Kaggle](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
- [Scoring methodology](https://docs.arcprize.org/methodology) / [Milestone #1 official results](https://arcprize.org/blog/arc-prize-2026-milestone-1)
- [Duck harness code](https://github.com/Tufalabs/duck-harness)
- [Official GPT-5.6 Sol results](https://arcprize.org/results/openai-gpt-5-6-sol) and [how two settings tripled it (the-decoder)](https://the-decoder.com/openai-claims-gpt-5-6-sol-beats-opus-5-on-arc-agi-3-with-its-latest-api-and-two-additional-settings/)
- [Executable World Models for ARC-AGI-3](https://arxiv.org/abs/2605.05138) / [Tycho](https://arxiv.org/abs/2607.28287) / [Explore Before You Solve](https://arxiv.org/abs/2605.25931)
- [The Schema harness report](https://schema-harness.github.io/) - self-reported, not verified by ARC Prize
