---
title: "ARC-AGI-3 Research Note R1: The Unit Cost of Thinking, and Program-as-Policy"
date: 2026-08-05 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, arc-agi-3, ai-agents, arc-agi, program-synthesis, research-note, world-models]
math: true
pin: false
topic: arc-agi-3
lang: en
interactive_labs: [arc]
translation_key: arc-agi-3-research-r1
image:
  path: /assets/img/technical-covers/arc-agi-3-research-r1/cover.webp
  alt: "Conceptual grid-game agent workflow: observe, build a world model, verify predictions, and execute batched actions with a mismatch stop."
  hide_caption: true
---

# ARC-AGI-3 Research Note R1: The Unit Cost of Thinking, and Program-as-Policy - From Design to First Results

> **This is a research note.** The working notes (Parts 1-2) record submissions and measurements; the R series records the study, design and validation of ideas meant to change the game rather than tune it. This post follows one question end to end - *why do improvements inside the current paradigm stall, and how could an agent clear more levels on the same token budget?* It starts from measurements in our own logs, dissects the code and traces of the two systems that have effectively conquered the public set (EWM and Schema), writes a port design for our constraints (a local 27B, ~58k tokens per scored run), and ends with **the first pilot measurements (P0) of that design**. The August 5, 2026 record includes a measurement correction made on August 6.

Previous: [Working Note 2]({{ site.baseurl }}{% post_url 2026-3Q/2026-08-04-arc-agi-3-part-2-where-a-perfect-idea-died %})

## 0. Where tweaking tops out

In Part 2 I found that information was getting lost between turns. I restored that memory channel, added an experiment ledger and let clones share what they learned. All three changes worked as intended, but **the agent still called the LLM every turn**. Reading an observation and choosing an action cost hundreds of tokens each time.

In the compaction A/B comparison in the appendix, retaining more information did not produce a clear difference in the number of levels completed.

## 1. Measuring our agent's unit cost of thinking

A shorter prompt saves tokens each time we call the model. There is another way to save: if the model already knows the next few moves, it could specify them in one reply. That would matter little if most replies already produced long sequences. I analyzed all 2,982 LLM turns from a 56-run competition simulation. How many real actions does one LLM turn execute?

| Actions per turn | Share |
|---|---:|
| 0 (pure deliberation) | **28%** |
| 1 | 43% |
| 2-4 | 15% |
| 5-9 | 9% |
| 10+ | 4% |

The median was **1** action per turn and the mean was 2.06. The median run took 52 turns, and the median cost was **600 tokens per action**. The agent took at most one step in 71% of its turns. At 600 tokens a step, a budget of ~58k tokens buys roughly 100 steps. Even a reduction from 600 to 500 tokens per step leaves the same basic constraint. Could a single model call produce a longer sequence of useful actions?

## 2. Deep read ①: EWM - verification is the substance, the simulator is the shell
{: id="2-deep-read--ewm--verification-is-the-substance-the-simulator-is-the-shell"}

I read the full [public repository](https://github.com/astroseger/arc-3-agents-baseline1) of Executable World Models (58.12% public RHAE with GPT-5.5, 15/25 games solved). Four structural facts:

1. **No LLM in the controller.** A plain Python state machine reads the session log and picks a prompt protocol per situation. The explore→model→verify→plan cycle is specified by the prompt *inside one long agentic turn*.
2. **Four fixed interfaces** (engine `world_model_engine(state, action) → (new_state, status)`, initial-state reconstruction, renderer, planner) shipped as empty stubs the LLM must fill. No reward function anywhere.
3. **Verification is exact, full-history replay.** Every recorded step replays through the model; rendered frames must match observations exactly. The prompt tells the agent to resolve mismatches before moving on.
4. **Plans are proven inside the model before touching the game**, then executed in lockstep, halting on the first mismatch.

In the follow-up ablation, GPT-5.5 at high reasoning effort scored 58.85% with a textual model and 51.16% with an executable one. The variant combining simplification, fixed interfaces and replay verification scored 65.64%. At xhigh the same variant reached 74.78%, and v1.5 at xhigh reached 82.01%. Those comparisons change more than verification alone.

## 3. Deep read ②: Schema traces - what a 99% playthrough actually looks like
{: id="3-deep-read--schema-traces--what-a-99-playthrough-actually-looks-like"}

From Schema's released [trace dataset](https://huggingface.co/datasets/schema-harness/arc-agi-3-schema-traces) (25 games × 2 models; self-reported 98.98%/95.35%, with a bundled scorer we could re-run locally), I compared three trajectories.

- **A three-function contract**: `init_state` / `predict` / `is_goal`.
- **notes.md re-injected verbatim every turn** - external memory, not context, is the substrate of remembering.
- **`run_backtest`** replays every recorded transition through `predict`; agents verify "backtest 10/10 green" before committing long plans.
- **`commit_actions` submits a batch plan**; the harness executes step-by-step against predictions and **drops the plan tail on the first mismatch** - the surprise gate that makes long open-loop batches safe.

A harness turn can span several LLM calls. I counted distinct message IDs in the public session logs and summed the final `usage.output_tokens` entry for each ID. The content column estimates only the visible text.

| Trace | Harness turns | Actions | Actions/turn | Est. content tokens | Message IDs | Output tokens |
|---|---:|---:|---:|---:|---:|---:|
| ft09 (100%) | 15 | 78 | 5.2 | ~60k | 90 | 158,153 |
| sb26 (98.6%) | 12 | 135 | 11.25 | ~56k | 69 | 143,196 |
| dc22 (98.7%) | 218 | 1,205 | 5.53 | ~634k | 953 | 1,358,602 |

The games averaged roughly 5-11 actions per harness turn. For ft09 the visible text occupies about 60k tokens, but the recorded output is about 158k tokens, 2.7 times our 58k budget. The agent finished in few actions. The traces do not establish a lower token cost per action.

{% include interactive/article-lab.html id="arc-mismatch" %}

## 4. The port: D1 under our constraints

| Piece | Schema/EWM | Ours today | Work needed |
|---|---|---|---|
| Model-code persistence | file system | sandbox has no file IO | **harness-side world-model store**, injected per call |
| Transition record | event logs | `transitions` var already injected | none - backtest runs in-sandbox |
| Batch + surprise gate | commit_actions | `action(list)` + mixed-batch abort graft | near-isomorphic; protocol only |
| Search over the model | run_bfs tool | stdlib BFS in-sandbox | prompt only |
| State | deterministic given full state | **different next frames for 35.5% of repeated frame/action pairs** | settled-frame compare + tolerance + "sim-free" family flag |

The minimal port (v0): ① the harness keeps `{src, notes}` per game - implemented as parent-side code rewriting: any code cell containing `def predict(` is captured automatically, and every later cell gets it injected as the string `world_model_src` (restored via `exec(world_model_src)`); no sandbox protocol changes. ② The prompt switches to model-first discipline (probe sweep → write `predict` → **backtest all transitions** → search over predict → emit the plan in one batch). ③ Families whose mismatch rate stays above 20% get flagged "sim-free" and fall back to today's behavior. A different next frame in 35.5% of repeated frame/action pairs is compatible with deterministic transitions if hidden timers or counters differ.

Output reliability also resolved during research: our serving stack (the vLLM 0.19 line - the wheelhouse version got corrected along the way) supports **per-request structured outputs with no server flags**; following the literature (Tam et al. 2024 and the projection-tax follow-ups), **constrain the plan JSON, never the Python model** - code gets assistant prefill and a stop token, with an `ast.parse` repair loop.

## 5. The P0 pilot: design and first measurements

The design was implemented as grafts and piloted immediately. Four public games (two with consistent observed frame/action transitions (bp35, tn36) and two with divergent observations (m0r0, sk48)) under three conditions in one commit, agents tagged by game-id suffix:

| Arm | Contents |
|---|---|
| **baseline** | the current stack, untouched (control) |
| **protocol** | the MODEL-FIRST prompt only |
| **full** | protocol + the world-model store |

One caveat: 12 parallel runs is a richer token regime (~120k tokens/run) than the scored one (~58k). P0 asks *can it be done*; whether it pays at the scored operating point is P1's question.

### Results

> **Correction (2026-08-06).** The first version of this section reported "wrote predict 4/4, ran backtest 4/4" for the protocol/full arms. That was a measurement error: the protocol block itself is printed into the transcript every turn, so a substring search **mistook the prompt's echo for the model's behavior**. Re-measured with a line anchor (`^def predict(`), the number of runs in which the model actually wrote predict is zero across all of P0. Corrected numbers and interpretation below.

| Arm | L1 clears | Actions/turn (med / p90) | Tokens/action | Actually wrote predict (corrected) |
|---|---:|---:|---:|---:|
| baseline | 2/4 | 1 / 6 | 641 | 0/4 |
| protocol | 2/4 | **2 / 13** | **415** | **0/4** |
| full | **3/4** | 1 / 6 | 755 | **0/4** |

**Observation ① (corrected) - partial compliance.** We saw probe sweeps and batched actions. No P0 run implemented and tested a forward model with `predict`.

**Observation ② - costs moved in opposite directions.** Relative to 641 tokens/action at baseline, the protocol arm fell to 415 and its p90 actions per turn rose from 6 to 13. The full arm used the same protocol and rose to 755 tokens/action (+18%). Neither arm produced a `predict`. Four runs per arm give little evidence of a consistent saving.

**Observation ③ - the m0r0 clear is real, but its attribution is now uncertain.** It happened without a predict, so we cannot distinguish systematic-sweep benefit from noise (n=1).

L2 remains zero in every arm; n=4 per arm.

## 6. Appendix: the compaction A/B came back neutral

An A/B test (with vs without the eviction-repair layer: experiment ledger + cross-level carry) also finished. The machinery worked perfectly - the ledger appeared in all 56 transcripts in the enabled arm, 99 "repeatedly inert" warnings fired, the cross-level carry triggered 8 times. The outcomes:

| | Without | With |
|---|---|---|
| L1 (wave 1/2) | 46% / 57% | 50% / 61% |
| L2+ | 3+3 | 1+2 |
| Total levels cleared | 35 | 34 |

At 28 runs per wave the rates and totals imply 56 runs per arm. The enabled arm gained roughly four percentage points on L1 in each wave but cleared 34 levels overall versus 35 without compaction. The sample shows no clear gain.

## 7. Status of the other digs

- **D2 (offline distillation)**: feasibility resolved - LoRA on the bf16 base → merge → FP8 re-quantization (~28GB, loadable as-is); material = the Schema traces (~8-20M usable SFT tokens); compute is trivial (4-10 H100-hours). Pipeline and validation make it **a 2-4 week project**, booked for after the prompt-side plateaus.
- **D3 (zero-token probes)** - In “Explore Before You Solve”, $h_1$ is the first level’s human baseline. The probe budget $B_{\max}=\max(5,\min(30,0.4\,h_1))$ gives 12 probes at $h_1=30$ and reaches 30 only at $h_1\ge75$. The reported four single-click wins may reflect the library’s false-win issue discussed in the same paper. The link to those four games remains unconfirmed. D1 uses a fixed opening sweep of about ten actions.
- **D4 (observation compression)**: Schema's hex-row grid encoding (~1.3k tokens/frame) as the reference point; partially absorbed into D1.
- **D5 (clones × programs)**: promote what the scout publishes from action segments to **world-model source**, riding the verified transfer infrastructure. This helps in evaluation only if the hidden set repeats games.

## 8. P1 results, and the fork in the road

P1 (the 56-run competition sim at the scored regime, ~58k tokens/run, program mode fully on) is also complete. Compliance with the cheap parts of the discipline held, but **the cost difference was small** (562 → 544 tokens/action; actions-per-turn distribution unchanged), and outcomes were flat (L1 by wave 50/46% vs the control's 50/61%; total levels 30 vs 34). The model wrote predict in 1 of 56 runs.

Each percentage below is relative to the control in the same experiment.

| Experiment | Token budget per run | Tokens per action | Reduction |
|---|---:|---:|---:|
| P0 protocol | ~120k | 641 → 415 | 35.3% |
| P0 full | ~120k | 641 → 755 | −17.8% |
| P1 | ~58k | 562 → 544 | 3.2% |
{: .article-example-table }

For example, the P1 reduction is $(562-544)/562$. Concurrency and the sample composition also changed, so the gap between reductions cannot be attributed to the budget alone.

EWM specifies the phases by prompt. Its controller does not enforce their use. That leaves two experiments to try.

1. **Mechanical enforcement (P1b)** - Allow N free probing turns. Then open `action()` only if `predict` differs from the initial stub and a harness-run backtest reproduces, say, 80% of transitions where the frame changed. Continue probing if none changed. Fall back for sim-free games or after a fixed number of probing and repair attempts.
2. **Distillation (D2)** - behavior that prompting cannot elicit gets baked into the weights. The 2-4 week bet whose feasibility is already resolved (§7); prompt-resistance is exactly the kind of problem SFT fixes.

Either way, one methodological lesson from this series is now settled: **measure compliance separately from prompt echo.** A string appearing in the transcript and the model doing the thing are different propositions.

---

### Sources

- [EWM code](https://github.com/astroseger/arc-3-agents-baseline1) / [paper](https://arxiv.org/abs/2605.05138) / [ablation follow-up](https://arxiv.org/abs/2607.15439)
- [Schema trace dataset](https://huggingface.co/datasets/schema-harness/arc-agi-3-schema-traces) (self-reported, not ARC-verified)
- [Explore Before You Solve](https://arxiv.org/abs/2605.25931) / [Tycho](https://arxiv.org/abs/2607.28287) / [Tam et al.](https://arxiv.org/abs/2408.02442)
- Our measurements: 2,982 turns from the 56-run sim / the P0 12-run three-arm commit / the compaction A/B (56 runs per arm inferred from the table) (2026-08-05)
