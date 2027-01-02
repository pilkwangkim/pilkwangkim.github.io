---
title: "ARC-AGI-3 Research Note R1: 한 수에 드는 비용과 program-as-policy"
date: 2026-08-05 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, arc-agi-3, ai-agents, arc-agi, program-synthesis, research-note, world-models]
math: true
pin: false
topic: arc-agi-3
lang: ko
interactive_labs: [arc]
translation_key: arc-agi-3-research-r1
image:
  path: /assets/img/technical-covers/arc-agi-3-research-r1/cover.webp
  alt: "Agent는 게임 화면에서 world model을 만들고 예측을 검증합니다. 여러 행동을 실행하다가 예측과 다른 결과가 나오면 멈춥니다."
  hide_caption: true
---

# ARC-AGI-3 Research Note R1: 한 수에 드는 비용과 program-as-policy의 첫 측정
{: id="arc-agi-3-research-note-r1-한-수의-값-그리고-program-as-policy--설계에서-첫-실측까지" }

> **같은 token 예산으로 더 많은 level을 끝내려면 어떻게 해야 할까요?** Working Note 1편과 2편의 실행 기록을 분석하고, 공개 게임을 거의 모두 해결한 EWM과 Schema의 코드와 trace를 대조했습니다. 로컬 27B 모델과 실행당 약 5.8만 token이라는 제약을 염두에 두고 program-as-policy를 설계하고 **첫 예비 실험(P0)**을 진행했습니다. 8월 5일의 기록에 2026년 8월 6일 집계 오류를 정정한 결과도 반영했습니다.

이전 글: [워킹노트 2편]({{ site.baseurl }}{% post_url 2026-3Q/2026-08-04-arc-agi-3-part-2-where-a-perfect-idea-died-KR %})

## 0. 세부 설정을 조정하는 방식의 한계
{: id="0-잔손질의-상한은-어디였나" }

2편에서 지적한 문제를 고치면서 이전 턴의 정보가 다음 턴에도 전달되도록 했습니다. 실험 기록을 남기고 clone끼리 학습 결과도 공유하게 했습니다. 세 기능은 모두 의도대로 작동했지만 **여전히 매 턴 LLM을 호출해야 했습니다.** 관측값을 읽고 action을 고를 때마다 수백 token이 들었습니다.

부록의 compaction A/B 실험에서도 정보를 더 잘 보존한 쪽과 그렇지 않은 쪽이 완료한 level 수에는 뚜렷한 차이가 없었습니다.

## 1. Agent가 한 수에 쓰는 token 수
{: id="1-한-수의-값--우리-에이전트는-한-수에-얼마를-쓰나" }

Prompt를 짧게 쓰면 한 번 호출할 때 드는 token을 아낄 수 있습니다. 다음에 뭘 할지 몇 수 앞까지 안다면, 한 번에 여러 action을 받아서 호출 횟수도 줄일 수 있겠지요. 다만 이미 여러 action을 한꺼번에 처리하는 턴이 많다면 그 효과는 작을 겁니다.

실제로 한 번 호출할 때마다 action을 몇 개씩 실행했을까요? 대회 조건을 재현한 simulation을 56회 실행하고, 기록에 남은 2,982턴을 모두 확인했습니다.

| 턴당 실행 action | 비율 |
|---|---:|
| 0개 (생각만 하고 행동 없음) | **28%** |
| 1개 | 43% |
| 2-4개 | 15% |
| 5-9개 | 9% |
| 10개 이상 | 4% |

턴당 action 수의 중앙값은 **1**이고 평균은 2.06입니다. 한 번 실행할 때 턴 수의 중앙값은 52였고, action 하나에 쓴 token 수의 중앙값은 **600**이었습니다. 전체 턴의 71%에서 agent는 action을 한 번만 실행하거나 아예 실행하지 않았습니다. Action 하나에 600 token을 쓰면 실행당 약 5.8만 token으로 할 수 있는 행동은 약 100번입니다. 기록을 압축해 비용을 600에서 500으로 줄여도 한계가 있습니다. **한 번의 호출로 여러 action을 결정할 수 있는지** 시험한 이유입니다.

## 2. EWM에서 simulator와 검증 절차의 역할
{: id="2-정독-결과--ewm--검증이-본체-시뮬레이터는-껍데기" }

Executable World Models(EWM)는 GPT-5.5를 사용해 공개 게임 25개 중 15개를 끝냈고, 점수는 58.12%였습니다. [공개 저장소](https://github.com/astroseger/arc-3-agents-baseline1)에서 확인한 핵심 요소는 네 가지입니다.

1. **Controller는 LLM을 호출해 다음 단계를 판단하지 않습니다.** Python으로 만든 state machine이 세션 로그를 읽고 게임 종료, 새 레벨 진입, 진행 정체 여부에 따라 prompt를 고릅니다. 탐색, 모델 작성, 검증과 계획은 **한 번의 긴 agent 턴 안에서** prompt에 지정된 순서로 진행합니다.
2. **LLM이 구현할 interface는 4개입니다.** 엔진 `world_model_engine(state, action) → (new_state, status)`, 초기 상태를 복원하는 함수, renderer와 planner입니다. 함수의 뼈대만 주고 본문은 LLM이 채웁니다. 별도의 reward function은 없습니다.
3. **이전 시도의 모든 상태 전이를 다시 실행합니다.** Prompt는 모델이 그린 화면을 실제 관측과 대조하고 불일치가 있으면 원인을 찾도록 요구합니다.
4. **실행 전에 모델 안에서 계획을 검증합니다.** 실제 실행 중에도 매 action의 결과를 예측과 대조합니다. 어긋나는 순간 실행을 멈춥니다.

후속 ablation 연구에서 GPT-5.5 high의 점수는 텍스트 모델 58.85%, 실행형 모델 51.16%였습니다. 실행형 모델에 단순화 단계와 고정 interface, replay 검증을 함께 적용한 조건에서는 65.64%였습니다. 같은 조건에서 reasoning effort를 xhigh로 높이면 74.78%, xhigh에서 v1.5를 쓰면 82.01%였습니다. 이 차이를 검증 하나의 효과로 해석하기는 어렵습니다.

## 3. Schema trace에 남은 99% 성적의 플레이 기록
{: id="3-정독-결과--schema-트레이스--99짜리-플레이의-실물" }

Schema 팀이 공개한 [trace dataset](https://huggingface.co/datasets/schema-harness/arc-agi-3-schema-traces)에서 아래 세 궤적을 비교했습니다. 팀의 보고에 따르면 공개 게임 25개에서 두 모델은 각각 98.98%와 95.35%를 기록했습니다. 채점기가 함께 들어 있어 로컬에서도 다시 계산할 수 있었습니다.

- **모델이 구현할 함수는 3개입니다.** `init_state(entry_grid)`, `predict(state, grid, action, x, y) → (next_grid, info, next_state)`, `is_goal(grid)`입니다.
- **매 턴 notes.md 전체를 prompt에 넣습니다.** 이전 턴의 context가 사라져도 외부 파일에 기록한 정보는 남습니다.
- **`run_backtest`**는 기록된 전이를 모두 predict에 넣고 예측이 실제와 다른 지점을 찾습니다. Agent는 “backtest 10/10 green”을 확인한 뒤에야 긴 행동 계획을 제출했습니다.
- **`commit_actions`**로 여러 행동을 한꺼번에 제출합니다. Harness는 한 단계씩 실행하며 예측과 대조하고, 결과가 어긋나면 남은 계획을 버립니다. 이 검사 덕분에 긴 행동 묶음을 제출해도 중간에 멈출 수 있습니다.

한 번의 harness 턴에는 LLM 호출이 여러 번 들어갈 수 있습니다. 공개 세션 로그에서 중복된 message ID를 한 번씩만 세고, 각 ID의 마지막 `usage.output_tokens`를 더했습니다. Content 열은 본문 길이로 추산한 값입니다.

| 궤적 | harness 턴 | action | action/턴 | content token 추정 | message ID | output token |
|---|---:|---:|---:|---:|---:|---:|
| ft09 (100%) | 15 | 78 | 5.2 | ~60k | 90 | 158,153 |
| sb26 (98.6%) | 12 | 135 | 11.25 | ~56k | 69 | 143,196 |
| dc22 (98.7%) | 218 | 1,205 | 5.53 | ~634k | 953 | 1,358,602 |

세 게임은 harness 한 턴에 평균 5~11개 정도의 action을 실행했습니다. ft09의 본문은 약 6만 token이지만 전체 출력은 약 15.8만 token으로, 우리 agent의 실행당 예산 5.8만 token의 약 2.7배입니다. 이 기록은 적은 action으로 게임을 마칠 수 있음을 보여 줍니다. Action 하나에 드는 token이 적었다고 단정하기는 어렵습니다.

{% include interactive/article-lab.html id="arc-mismatch" %}

## 4. 실행 제약에 맞춘 D1 설계
{: id="4-이식-설계-우리-제약에서의-d1" }

| 구성 요소 | Schema/EWM | 현재 구현 | 필요한 변경 |
|---|---|---|---|
| 모델 코드 보존 | 파일 시스템 | Sandbox에 파일 I/O 없음 | **Harness에 world model을 저장**하고 호출할 때마다 전달 |
| 전이 기록 | 이벤트 로그 | `transitions` 변수 제공 | 변경 없이 sandbox에서 backtest 가능 |
| 행동 묶음과 예측 불일치 검사 | commit_actions | `action(list)`와 혼합 묶음 중단 기능 | Protocol 조정 |
| 모델 안에서 탐색 | run_bfs 도구 | Sandbox에서 standard library로 BFS 가능 | Prompt 조정 |
| 상태 표현 | 내부 상태가 주어지면 전이가 결정됨 | **반복한 화면, action 쌍의 35.5%에서 다음 화면 불일치** | Settled frame 비교, 오차 허용, simulation이 어려운 게임군 구분 |

최소 변경안(v0)에서는 harness가 게임별로 `{src, notes}`를 보관합니다. 상위 프로세스에서 `def predict(`가 들어 있는 코드 셀을 저장한 뒤, 이후 셀마다 앞에 `world_model_src` 문자열을 넣습니다. 모델은 `exec(world_model_src)`로 코드를 복원할 수 있으므로 sandbox의 protocol을 바꿀 필요가 없습니다.

Prompt에는 초기 탐색, predict 작성, **전체 전이 backtest**, 모델 안에서의 탐색, 계획한 행동의 일괄 제출 순서를 명시합니다. 불일치율이 20%를 넘는 게임군은 simulation이 어렵다고 표시하고 기존 방식으로 돌아갑니다. 같은 화면에서 같은 action을 반복한 쌍 중 35.5%는 다음 화면이 달랐습니다. 보이지 않는 timer나 counter가 다르면 내부 상태에 따라 전이가 결정되는 게임에서도 이런 차이가 생깁니다.

Wheelhouse의 버전 표기가 정정된 뒤 확인한 vLLM 0.19 계열에서는 서버 설정을 바꾸지 않고도 **요청마다 structured output을 지정**할 수 있습니다. 다만 형식 제약이 추론에 미치는 영향을 다룬 Tam et al. (2024)과 후속 projection-tax 연구를 고려해 **계획을 담은 JSON에만 schema 제약을 적용**합니다. Python world model은 assistant prefill과 stop token으로 코드의 시작과 끝만 지정하고, 구문 오류는 `ast.parse`로 찾아 수정합니다.

## 5. P0 파일럿: 설계와 실측

기존 agent에 이 기능을 추가하고 공개 게임 4개에서 시험했습니다. 같은 화면과 action에 다음 화면이 일치한 두 게임(bp35, tn36)과 차이가 관측된 두 게임(m0r0, sk48)을 세 조건에서 병렬로 실행했습니다. 총 12회 실행했으며 게임 ID의 접미사로 agent를 구분했습니다.

| 조건 | 내용 |
|---|---|
| **baseline** | 현행 스택 그대로 (대조군) |
| **protocol** | MODEL-FIRST prompt만 추가 |
| **full** | protocol + world-model 저장소 |

12개를 동시에 실행한 P0에서는 채점 환경의 28개 병렬 실행 때보다 쓸 수 있는 token이 약 두 배 많았습니다. 실행당 약 12만 token이므로 P0에서는 구현 가능성부터 확인했습니다.

### 결과

> **정정 (2026-08-06).** 처음에는 protocol과 full 조건에서 predict 작성 4/4, backtest 4/4로 집계했습니다. 매 턴 transcript에 protocol 원문이 들어가는데, 문자열을 검색하는 과정에서 **prompt에 적힌 지시까지 모델의 실행으로 잘못 셌습니다.** 행 시작 위치(`^def predict(`)를 기준으로 다시 세니 P0에서 모델이 predict를 작성한 경우는 0건이었습니다. 아래 수치와 해석에 이 정정을 반영했습니다.

| 조건 | L1 클리어 | action/턴 (med / p90) | token/action | predict 실제 작성 (정정) |
|---|---:|---:|---:|---:|
| baseline | 2/4 | 1 / 6 | 641 | 0/4 |
| protocol | 2/4 | **2 / 13** | **415** | **0/4** |
| full | **3/4** | 1 / 6 | 755 | **0/4** |

**관찰 ① (정정) - 모델은 절차의 일부만 따랐습니다.** 초기 탐색을 하고 여러 action을 묶어 보냈지만, P0에서 다음 상태를 예측하는 `predict`를 작성하고 검증한 경우는 없었습니다.

**관찰 ② - 조건에 따라 비용이 반대 방향으로 움직였습니다.** Baseline은 action당 641 token을 썼습니다. Protocol 조건은 415개로 줄고 턴당 action 수의 p90은 6에서 13으로 늘었습니다. 하지만 같은 지시를 적용한 full 조건은 755개로 약 18% 늘었습니다. 두 조건 모두 `predict`를 작성한 사례가 없었고, 조건당 4회만 실행해 일관된 절감 효과를 확인하기 어려웠습니다.

**관찰 ③ - m0r0을 완료했지만 원인은 불확실합니다.** predict를 작성하지 않고도 끝냈습니다. 관측이 한 번뿐이어서(n=1) 체계적인 초기 탐색 덕분인지 우연인지 구분하기 어렵습니다.

L2 완료 횟수는 모든 조건에서 0이었고, 표본 수는 조건당 n=4였습니다.

## 6. 부록 - compaction A/B에서 차이가 없었던 항목
{: id="6-부록-compaction-ab는-중립이었다" }

같은 기간에 진행한 A/B 실험에서는 압축을 하지 않는 조건과 오래된 내용을 버리는 대신 실험 기록과 레벨별 요약을 남기는 조건을 비교했습니다. 보존 조건에서는 56개 transcript 모두에 기록이 들어갔고 “repeatedly inert” 경고는 99회, 레벨 전환 시 요약은 8회 발생했습니다.

| | 무압축 | 압축 |
|---|---|---|
| L1 (웨이브1/2) | 46% / 57% | 50% / 61% |
| L2+ | 3+3 | 1+2 |
| 총 클리어 레벨 | 35 | 34 |

각 wave에 28회씩 배정하면 표의 완료율과 건수가 조건당 56회로 일치합니다. L1 완료율은 두 wave에서 각각 약 4%p 높았지만, 전체 완료 level은 보존 기능을 끈 경우 35개, 켠 경우 34개였습니다. 이 표본에서 뚜렷한 개선은 보이지 않았습니다.

## 7. 나머지 갈래의 상태

- **D2 (오프라인 distillation)** - BF16 기본 모델에 LoRA를 적용하고 병합한 뒤 FP8로 다시 양자화하면 약 28GB로 현재 환경에서 불러올 수 있습니다. Schema trace는 약 8-20M SFT token으로 추정했습니다. 계산 비용은 H100 기준 4-10시간, 수십 달러로 예상했지만, pipeline을 만들고 검증하는 데는 **2-4주**가 필요해 prompt 개선이 한계에 이른 뒤 검토하기로 했습니다.
- **D3 (token 0 초기 탐색)** - “Explore Before You Solve”에서 $h_1$은 첫 level의 human baseline입니다. 탐색 예산 $B_{\max}=\max(5,\min(30,0.4\,h_1))$은 $h_1=30$이면 12회이고, 30회 상한에는 $h_1\ge75$일 때만 닿습니다. 논문에서 클릭 한 번으로 성공했다고 보고한 네 게임은 같은 연구가 지적한 라이브러리의 승리 판정 오류가 영향을 줬을 수 있습니다. 해당 사례의 원인은 확인되지 않았습니다. D1에서는 미리 정한 순서로 약 10개 action을 시험합니다.
- **D4 (관측 압축)** - Schema의 hex 행 encoding(프레임당 약 1.3천 token)을 참고해 D1에 일부 반영했습니다.
- **D5 (clone 사이의 프로그램 공유)** - 탐색을 맡은 agent가 action 묶음 대신 **world model의 소스 코드**를 공유하는 구상입니다. D1에서 검증을 마친 상태 전이 기록을 활용하면 추가 작업이 적습니다. 실제 채점에서 이 방식이 효과를 내려면 hidden set에 같은 게임이 반복돼야 합니다.

## 8. P1 결과, 그리고 갈림길

P1에서는 대회 조건을 재현해 56회 실행했습니다. 실행당 약 5.8만 token을 주고 program mode를 켰습니다. 초기 탐색과 행동 묶음 제출은 이번에도 지켰지만 **대조군 대비 비용 차이는 작았습니다.** Token/action은 562에서 544로 바뀌었고 턴당 action 수의 분포는 같았습니다. L1의 두 차례 완료율은 50/46%로 대조군의 50/61%와 비교해 뚜렷한 개선이 없었습니다. 전체 완료 횟수는 30 대 34였습니다. 모델이 predict를 작성한 경우는 56회 중 1회였습니다.

같은 지표를 기준으로 두 실험을 비교하면 차이가 더 분명합니다. 각 실험의 대조군을 기준으로 절감률을 계산했습니다.

| 실험 | 실행당 token 예산 | action당 token 수 | 감소율 |
|---|---:|---:|---:|
| P0 protocol | 약 12만 | 641 → 415 | 35.3% |
| P0 full | 약 12만 | 641 → 755 | −17.8% |
| P1 | 약 5.8만 | 562 → 544 | 3.2% |
{: .article-example-table }

예를 들어 P1의 감소율은 $(562-544)/562$입니다. 두 실험은 병렬 실행 수와 표본 구성도 달라서 감소율의 차이를 예산 하나의 효과로 볼 수는 없습니다.

EWM에서는 prompt로 탐색과 검증의 순서를 지시합니다. Controller가 각 단계의 실행을 강제하지는 않습니다. 다음 두 가지를 따로 시험할 수 있습니다.

1. **Harness에서 절차를 확인하는 방식(P1b)** - 처음 N턴은 자유롭게 탐색합니다. 이후에는 `predict`가 초기 골격과 다르고, harness가 직접 실행한 backtest에서 화면이 바뀐 전이를 예컨대 80% 이상 재현해야 `action()`을 허용합니다. 비교할 전이가 없으면 탐색을 더 합니다. sim-free로 분류했거나 탐색과 수정 횟수가 정한 한도에 이르면 기존 방식으로 돌아갑니다.
2. **Distillation(D2)** - Prompt만으로 유도하기 어려운 행동을 가중치에 반영하는 방법입니다. 앞서 검토한 대로 2-4주가 필요한 실험(§7)이며, SFT로 이런 행동을 학습시킬 수 있는지 확인합니다.

두 방식 모두 **prompt에 적힌 지시와 모델이 실제로 수행한 행동을 구분해 측정해야 합니다.** Transcript에 함수 이름이 남았다는 사실만으로는 모델이 그 함수를 작성하거나 실행했다고 볼 수 없습니다.

---

### Sources

- [EWM 공개 코드](https://github.com/astroseger/arc-3-agents-baseline1) / [논문](https://arxiv.org/abs/2605.05138) / [ablation 후속](https://arxiv.org/abs/2607.15439)
- [Schema trace dataset](https://huggingface.co/datasets/schema-harness/arc-agi-3-schema-traces) (자가보고, ARC Prize 미검증)
- [Explore Before You Solve](https://arxiv.org/abs/2605.25931) / [Tycho](https://arxiv.org/abs/2607.28287) / [Tam et al.](https://arxiv.org/abs/2408.02442)
- 우리 측정: 56런 시뮬 transcript 2,982턴 / P0 12런 3암 commit / compaction A/B (표에서 계산한 조건당 56회) (2026-08-05)
