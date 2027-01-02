---
title: "BioHub Cell Tracking 작업 기록 7: 같은 코드로도 검증이 어긋나는 이유"
date: 2026-09-12 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, biohub, cell-tracking, deployment-regime, hand-labels, label-convention, leakage, lineage-reconstruction, logit-alignment, microscopy, oof, pseudo-labels, working-note]
math: true
last_modified_at: 2026-09-23
pin: false
hide: false
published: true
image:
  path: /assets/img/posts/2026-09-12-biohub-working-note-7/cover.png
  alt: "BioHub Cell Tracking 작업 기록 7: 같은 코드로도 검증이 어긋나는 이유"
topic: biohub
lang: ko
translation_key: biohub-07
series: biohub
series_order: 7
interactive_labs: [biohub]
---

<style>
/* Local to the BioHub manuscripts; labels follow each table's own headings. */
.content .table-wrapper:has(> table.biohub-table) {
  max-width: 100%;
  overflow-x: auto;
  container: biohub / inline-size;
}
.content .table-wrapper > table.biohub-table {
  table-layout: fixed;
  width: 100%;
  min-width: var(--table-min, 0);
  font-size: 0.92rem;
  line-height: 1.6;
  font-variant-numeric: tabular-nums;
}
.content table.biohub-table th,
.content table.biohub-table td {
  padding: 0.6rem 0.7rem;
  white-space: normal;
  overflow-wrap: anywhere;
  vertical-align: top;
}
.content table.biohub-table { word-break: keep-all; }
.content p { word-break: keep-all; overflow-wrap: break-word; }
.content table.biohub-table th:nth-child(1) { width: var(--c1); }
.content table.biohub-table th:nth-child(2) { width: var(--c2); }
.content table.biohub-table th:nth-child(3) { width: var(--c3); }
.content table.biohub-table th:nth-child(4) { width: var(--c4); }
.content table.biohub-table th:nth-child(5) { width: var(--c5); }
.content table.biohub-table th:nth-child(6) { width: var(--c6); }
@container biohub (max-width: 620px) {
  .content .table-wrapper > table.biohub-records {
    display: block;
    min-width: 0;
    border: 0;
  }
  .content table.biohub-records thead {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip-path: inset(50%);
  }
  .content table.biohub-records tbody { display: block; }
  .content table.biohub-records tr {
    display: block;
    margin-bottom: 0.9rem;
    border: 1px solid var(--tb-border-color, #9996);
    border-radius: 0.3rem;
  }
  .content table.biohub-records td {
    display: block;
    width: auto;
    border: 0;
    text-align: left !important;
    padding: 0.45rem 0.75rem;
  }
  .content table.biohub-records td:first-child {
    font-weight: 600;
    border-bottom: 1px solid var(--tb-border-color, #9996);
    padding-block: 0.65rem;
  }
  .content table.biohub-records td:last-child { padding-bottom: 0.75rem; }
  .content table.biohub-records td:not(:first-child)::before {
    display: block;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-muted-color, #6c757d);
    margin-bottom: 0.1rem;
  }
  .content table.biohub-records td:nth-child(2)::before { content: var(--label2); }
  .content table.biohub-records td:nth-child(3)::before { content: var(--label3); }
  .content table.biohub-records td:nth-child(4)::before { content: var(--label4); }
  .content table.biohub-records td:nth-child(5)::before { content: var(--label5); }
  .content table.biohub-records td:nth-child(6)::before { content: var(--label6); }
}

@container biohub (max-width: 575px) {
  .content table.biohub-numeric:has(th:nth-child(4))::before {
    content: "↔ 좌우로 움직이면 나머지 열을 볼 수 있습니다.";
    display: table-caption;
    text-align: left;
    font-size: 0.78rem;
    color: var(--text-muted-color, #6c757d);
    padding-bottom: 0.35rem;
  }
}
@container biohub (max-width: 703px) {
  .content table.biohub-numeric:has(th:nth-child(5))::before {
    content: "↔ 좌우로 움직이면 나머지 열을 볼 수 있습니다.";
    display: table-caption;
    text-align: left;
    font-size: 0.78rem;
    color: var(--text-muted-color, #6c757d);
    padding-bottom: 0.35rem;
  }
}
.content mjx-container {
  max-width: 100%;
  overflow-x: auto;
  overflow-y: hidden;
}
.content mjx-container[display="true"] { padding-block: 0.25rem; }
.content details { min-width: 0; }
.content summary { cursor: pointer; }
.content code { overflow-wrap: anywhere; }
</style>

<details markdown="1">
<summary>시리즈 안내와 참고 링크</summary>

- 대회: [BioHub - Cell Tracking During Development](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development)
- 공식 평가 지표: [RoyerLab kaggle-cell-tracking-competition metrics.md](https://github.com/royerlab/kaggle-cell-tracking-competition/blob/main/metrics.md)
- 이전 글:
  - [작업 기록 1: Lineage Graph 학습과 평가 지표에 맞춘 후처리]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs-KR/)
  - [작업 기록 2: Public 점수가 멈췄을 때 - OOF 기반 오류 분석]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-2-OOF-Structural-Diagnostics-KR/)
  - [작업 기록 3: OOF 검증으로 걸러낸 후보들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-3-What-the-OOF-Machine-Refused-KR/)
  - [작업 기록 4: Local 검증에서 놓친 세 가지 조건]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-4-Why-the-Largest-Local-Gain-Did-Not-Show-on-the-Board-KR/)
  - [작업 기록 5: Graph를 고정했을 때 검증할 수 없었던 것들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-5-A-Local-Optimum-Built-One-Step-at-a-Time-KR/)
  - [작업 기록 6: Local 검증과 제출 pipeline이 달랐던 이유]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-6-When-Local-Validation-Ran-a-Different-Pipeline-KR/)
- 영문판: [BioHub Cell Tracking Working Note 7: When the Same Code Was Not the Same Experiment]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-7-Deciding-by-Logic-and-What-Validation-Must-Reproduce/)
- 후속 글: [BioHub Cell Tracking 작업 기록 8: 최종 제출을 고를 때 고민한 것들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-8-What-Went-Into-Choosing-the-Final-Two-KR/)

</details>

<details markdown="1">
<summary>관련 공개 notebook</summary>

- [Biohub Cell Tracking: Data Model, EDA, Baseline](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-data-model-eda-baseline)
- [Biohub Cell Tracking: Learned Graph w Gap Recovery](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-learned-graph-w-gap-recovery)
- [Biohub Cell Tracking: Blend Preprocessings](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-blend-preprocessings)

</details>

> **시리즈 소개.** BioHub는 3D microscopy 영상에서 세포의 lineage graph를 복원하는 대회입니다. 학습용 label은 두 embryo에서 촬영한 영상 199편에 붙어 있습니다. Hidden test는 학습에 쓰지 않은 embryo로 구성하며, 그중 29%는 Public 점수에, 나머지 71%는 Private 점수에 반영합니다. 각 편은 당시 기록을 따르며 나중에 확인한 사실과 회고는 따로 표시했습니다.
{: .prompt-info }

6편에서 남은 질문은 제출 pipeline을 그대로 실행하면 hidden test에서의 효과까지 판단할 수 있느냐는 것이었습니다. 9월 5-12일에 hand label을 추가하자 영상 199편의 graph 점수는 $$+0.0048$$ 올랐지만 Public 점수는 $$0.005$$ 떨어졌습니다. Pseudo-label detector를 embryo-out primary와 섞은 구성에서는 $$+0.0423$$을 얻었지만, all-train 가중치로 제출한 v88의 점수는 $$0.924$$였습니다.

Hand label을 검토하면서 division precision이 annotation 기준에 따라 어떻게 달라지는지 살폈습니다. Detector에 실제 제출 가중치를 적용해 보니 정렬 과정에서 peak가 사라졌습니다. Teacher의 leakage를 제거한 대조 실험에서도 쓸 만한 pseudo-label 조합을 찾지 못했습니다. 비교 조건을 맞추려면 코드뿐 아니라 가중치, 후보 집단, label, teacher의 학습 과정도 확인해야 했습니다.

---

## 0. 출발점: 제출 pipeline 위에 다시 만든 local 검증
{: id="0-출발점-제출-파이프라인-위에-다시-만든-로컬-검증" }

pipeline은 6편과 같습니다.
detector가 3D frame의 모든 voxel에 점수를 매기고, 그 peak가 세포핵 후보가 됩니다. peak를 뽑기 전에 secondary detector의 검출 logit map을 primary에 맞춰 정렬해 섞습니다.
transformer가 frame 사이의 연결에 점수를 매기고, 정수 선형 계획(ILP)이 일관된 graph를 고릅니다. gradient boosting division verifier는 division 후보 중 무엇을 추가할지 정합니다. 이 division verifier는 label이 붙은 후보 테이블과 함께 제출되어 notebook 안에서 다시 학습합니다.
이 글에서 kernel은 Kaggle에 제출한 notebook을, hidden test는 leaderboard 점수를 계산하는 데 쓰는 비공개 영상을 뜻합니다.

학습 영상 $$199$$편은 embryo 두 개에서 나왔고, 각각 $$128$$편과 $$71$$편입니다(큰 embryo, 작은 embryo). embryo-out은 한 embryo로 학습하고 다른 embryo로 채점한다는 뜻입니다.
local 검증의 중심은 제출 pipeline replay(deployed-stack replay)이고, 프로젝트에서는 kernel-faithful이라고 불렀습니다. 실제로 제출하는 런타임 코드를 embryo-out 모델로 199편 전체에 돌리고, 공식 채점기로 채점해 embryo별로 따로 보고합니다.
label이 공개된 예시 영상 네 편은 학습 영상의 사본입니다. 제출 모델을 여기서 평가하면 이미 본 영상에서 성능을 재는 셈입니다(hold-in). 출력이 잘못됐는지 점검하는 데는 유용해도, 새 영상에서 성능이 좋을 후보를 고르는 근거로 쓰기는 어렵습니다.

2026-09-05 시점에 제출돼 있던 kernel은 v83이었습니다. 제출 pipeline replay $$0.7535$$, local division TP $$8$$개와 FP $$19$$개, Public $$0.944$$였습니다.

---

## 1. 첫 번째 아이디어: division verifier를 위한 hand label

6편에서는 division verifier가 정답 후보를 상위에 올리지 못해 점수가 정체됐습니다. 순위 모델은 label이 붙은 예시로 배우므로, 맞는 label을 더 주면 순위를 매길 근거도 늘어납니다.

### 1.1 직접 붙인 label의 local 평가 결과
{: id="11-라벨로-로컬에서-얻은-것" }

labeling은 학습 영상의 division 후보를 하나씩 보고 yes, no, skip 중 하나로 답하는 방식이었습니다. 표시 없이 섞어 둔 gold 문항은 정답 annotation으로 답이 이미 정해져 있어서, 제 판정이 정답 annotation과 얼마나 맞는지 잴 수 있었습니다.
첫 $$250$$문항에서 gold $$16$$개 중 $$14$$개를 맞혔고, 양성이 $$58$$개 늘어 모두 $$232$$개가 됐습니다.

영상 199편의 제출 pipeline replay에서 division verifier 학습 자료를 비교했습니다.

| 학습 자료와 threshold | 점수 | division TP / FP |
| --- | ---: | ---: |
| 기존 제출 테이블, threshold 0.75 | 0.7535 | 8 / 19 |
| 직접 붙인 양성 +58, threshold 0.75 | 0.7573 | 19 / 71 |
| 직접 붙인 양성 +58, threshold 0.65 | 0.7583 | 24 / 96 |
{: #biohub-table-1 .biohub-table .biohub-numeric style="--c1: 52%; --c2: 21%; --c3: 27%; --table-min: 0; --label1: '학습 자료와 threshold'; --label2: '점수'; --label3: 'division TP / FP'" }

두 설정 모두 두 embryo에서 점수가 올랐고(전체 $$+0.0038$$, $$+0.0048$$), 점수가 더 높은 threshold $$0.65$$ 설정을 v85 kernel로 제출했습니다.
FP는 $$19$$개에서 $$96$$개로 늘었습니다. local에서는 TP 증가의 이득이 이를 상쇄했지만, FP의 비용이 없었던 것은 아닙니다(1.3절).

### 1.2 Public sanity check

Public sanity check는 local 판단이 처음 보는 embryo에서도 유지되는지 확인하는 제출입니다. v85 결과를 해석할 기준은 점수가 나오기 전에 적어 두었습니다. $$0.947$$ 이상이면 label을 지지하는 결과, $$0.944$$~$$0.946$$이면 중립, $$0.944$$ 미만이면 직접 붙인 label이나 낮춘 threshold가 손해를 낸 것으로 읽습니다.
결과는 $$0.939$$로 $$0.005$$ 떨어졌고, 미리 정한 손실 기준선 아래였습니다. 9월 5-6일에 정리한 $$\pm0.002$$ 동점 범위도 벗어났습니다(3절). 이 범위는 점수 표시 단위와 별도로 프로젝트에서 정한 기준입니다.

division 주석이 세 건뿐인 예시 영상 네 편에서 v85의 edge 집계는 v83과 같았습니다. hidden division precision의 손실을 의심할 단서는 됐지만, hidden metric의 어느 항이 변했는지는 알 수 없었습니다.

### 1.3 잘못 예측한 division의 비용이 달라질 수 있는 이유
{: id="13-거짓-분열의-비용이-달라질-수-있는-이유" }

공식 점수는 node 수로 보정한 edge Jaccard에 division Jaccard를 가중치 $$0.1$$로 더한 값입니다. division 항은 전체 division event를 한데 모아 계산합니다. TP는 정답 annotation과 매칭된 division, FP는 채점 규칙에 따라 잘못된 것으로 집계된 예측 division, FN은 놓친 정답 division입니다. 매칭되지 않은 모든 예측이 FP인 것은 아닙니다.

$$
J_{\mathrm{div}}=\frac{TP}{TP+FP+FN}.
$$

기존 사건의 matching을 유지한 채 예측을 추가했다고 합시다. 이 중 일부는 놓쳤던 division을 맞히고 나머지는 FP로 집계됩니다. 이때 추가 후보의 precision이 $$J_{\mathrm{div}}/(1+J_{\mathrm{div}})$$보다 높으면 division 항이 오릅니다. 실제 분기 수정은 matching과 edge도 바꿀 수 있으므로, 이 조건만으로 전체 점수의 상승을 예측할 수는 없습니다. local에서는 이 항의 분모 대부분이 놓친 division(FN)입니다. event $$151$$개 중 v83은 $$143$$개를, v85는 $$127$$개를 놓쳤습니다. 추가 전 v83의 $$J_{\mathrm{div}}$$는 $$8/170\approx0.047$$이므로 손익분기 precision은 약 $$0.045$$입니다. 추가 후 v85에서는 $$J_{\mathrm{div}}=24/247\approx0.097$$이므로 다음에 추가할 후보의 손익분기 precision은 약 $$0.089$$로 올라갑니다.

이 기준을 유도하려면 분모가 어떻게 달라지는지 보면 됩니다. 기존 분모를 $D=TP+FP+FN$이라 하고, 새로 맞힌 건수를 $a$, 추가된 FP를 $b$라 합시다. 놓쳤던 $a$건은 FN에서 TP로 옮겨 가므로 분모는 $b$만큼만 늘어납니다.

$$
\frac{TP+a}{D+b}>\frac{TP}{D}
\iff aD>TP\,b.
$$

즉 $a>J_{\mathrm{div}}b$입니다. 양변을 새로 채점된 예측 수 $a+b>0$으로 나누고 정리하면 위의 precision 기준을 얻습니다.

6편의 단계 제거 실험으로 hidden division Jaccard를 약 $$0.32$$로 추정하려면 hidden edge 효과가 작다는 가정이 필요합니다. 이 가정 아래에서는 같은 precision으로 후보를 추가해도 결과가 달라집니다.

TP 32, FP 20, FN 48이면 $$J=0.32$$입니다. local에서 추가한 division의 precision은 $$p=16/(16+77)\approx0.172$$였습니다. 같은 precision으로 실제 division을 8개 더 찾는다면, 잘못 예측한 division은 약 $$8(1-p)/p=38.5$$개 늘어납니다. Jaccard는 $$40/(40+58.5+40)\approx0.289$$로 내려가며, edge가 그대로라면 최종 점수 변화는 약 $$-0.0031$$입니다. 손실이 $$-0.01$$에 가까워지려면 precision이 더 낮아야 합니다. 같은 TP 8개를 얻으며 FP가 80개 늘면 $$40/(40+100+40)\approx0.222$$가 됩니다.

![division Jaccard에 따른 손익분기 precision과 v85의 local 추가 division precision 0.172]({{ site.baseurl }}/assets/img/posts/2026-09-12-biohub-working-note-7/fig-01-division-breakeven.png)
_그림 1. 기존 matching을 그대로 유지한다고 가정했습니다. 추가로 예측한 division의 precision은 local Jaccard를 높이는 데 필요한 기준을 넘었지만, $$J=0.32$$를 가정하면 그 기준에 못 미칩니다._

각 후보에 붙인 label을 기준으로 계산해도 precision은 낮았습니다. v85가 추가한 division 대부분이 속한 점수 구간 $$0.65$$~$$0.85$$에서 후보가 실제 division인 비율은 $$13$$~$$29\%$$였습니다.

여기서 두 가지를 바꿨습니다.
division 설정을 **precision frontier**로 옮겼습니다. FP를 v83 수준 근처로 제한하고, 그 안에서 TP가 가장 많은 설정을 고르는 방식입니다.
6편에서는 division 관련 변경으로 얻은 이득이 hidden test에서도 줄지 않을 거라고 잠정적으로 봤습니다. 하지만 v85에서 처음으로 local 점수가 오른 반면 Public 점수는 떨어졌습니다. 그동안 몇 번의 관측을 토대로 한 예상이었을 뿐, 실제로 얼마나 자주 이득이 유지되는지 확인한 것은 아니어서 이 가정을 철회했습니다.

---

{% include interactive/article-lab.html id="biohub-division" %}

## 2. 실패 원인 추적 - Precision과 label의 정의
{: id="2-실패-원인-추적-precision부터-그다음은-라벨-자체" }

### 2.1 Precision frontier에서 다시 시험한 두 번째 배치

손실이 FP division에서 왔다면, 더 엄격한 threshold와 적용량 설정에서는 label이 여전히 도움이 될 수 있습니다.
두 번째 배치 $$500$$문항 중 양성 $$79$$개와 음성 $$186$$개를 학습에 썼습니다. 기존 양성 $$174$$개를 합치면 학습 테이블의 양성은 총 $$253$$개입니다. v86에서는 이 테이블로 학습한 모델에 threshold $$0.90$$을 적용했습니다. local 점수는 $$0.7591$$, division은 TP $$18$$개와 FP $$25$$개였습니다.
단순한 추정으로는 v86이 유리했습니다. 추가한 분기마다 해당 점수 구간에서 제가 붙인 label의 precision을 적용한 계산입니다(v86은 $$2{,}324$$개에 $$0.825$$, v83은 $$2{,}242$$개에 $$0.41$$). 하지만 이는 제가 판단한 후보의 precision이지, 채점기가 매칭한 사건의 precision이 아닙니다. 어느 분기가 실제 집계에 들어가는지 모르면 공식 Jaccard를 예측할 수 없습니다.
Public은 $$0.943$$으로, hand label이 없는 v83과 동점이었습니다. v85의 손실은 대부분 사라졌고, 이득은 보이지 않았습니다.
v85와 v86은 둘 다 label 테이블과 threshold를 함께 바꿨으므로, 어느 결과로도 각 변경의 효과를 나눌 수 없습니다(C16).

### 2.2 직접 붙인 label과 채점 기준의 차이
{: id="22-내-라벨을-채점기의-기준과-대조하기" }

정답이 있는 gold 문항을 다시 보니 정답 annotation에서 division으로 분류한 사례 중 약 $$15\%$$에 제가 no라고 답했습니다. 제가 분열 시점을 다르게 판단했는지 알아보려고, 정답으로 표시된 division $$151$$건에서 어느 frame의 어느 위치를 부모와 딸세포로 표시했는지 확인했습니다.
정답 annotation상의 부모 frame에서, 부모 위치 $$7\,\mu\mathrm{m}$$ 안에 검출이 정확히 하나인 경우가 $$75\%$$, 둘인 경우가 $$15\%$$, 없는 경우가 $$8\%$$였습니다. 정답 annotation은 부모가 아직 핵 하나일 때 division edge를 두고, 딸세포는 한 frame 뒤에 나타납니다. 딸세포 사이 거리의 중앙값은 정답 annotation이 $$10\,\mu\mathrm{m}$$, 제가 양성으로 답한 것이 $$8.7\,\mu\mathrm{m}$$였습니다.

제가 no라고 답한 gold division 일곱 개는 모두 후보로 고른 두 세포의 위치가 정답 annotation의 딸세포 위치와 일치했습니다.
no로 답한 문항 중 딸세포 거리가 $$9\,\mu\mathrm{m}$$ 이상인 것(두 배치에서 각각 $$99$$개, $$109$$개)을 정답 annotation의 기준으로 다시 판정했습니다.
60개가 no에서 skip으로 바뀌었고, yes가 된 것은 없었습니다. 다른 세포 뒤에서 나타나는 세포, z축 방향으로 일어나는 division 같은 경우였습니다. no label로 들어가 있던 이 문항들은 정답 annotation이 division으로 셀 수도 있는 후보를 거부하도록 division verifier를 학습시켰습니다.

두 배치를 합친 테이블의 local 점수는 두 번째 배치만 쓴 테이블보다 낮았습니다.
주석 기준의 차이가 v85와 v86의 Public 결과까지 설명하는지는 확인하지 못했습니다. 코드와 채점기는 맞췄지만, 제가 붙인 label의 뜻은 채점기의 사건 정의와 대조하지 않았던 것입니다. 그래서 C17에 label 기준을 먼저 확인하도록 적었습니다.

---

## 3. 변경 하나만 떼어 읽기: v87과 선택 규칙

v87은 한 가지만 바꿨습니다. v86의 테이블과 threshold를 그대로 두고 division verifier의 런타임 특징만 바꿨습니다.
새 특징 세 개는 제가 labeling할 때 보던 단서입니다. 한 frame 앞에서 딸세포 위치에 가장 가까운 검출까지의 거리, 그리고 두 frame에 걸친 그 위치의 밝기입니다.
local 점수는 $$0.7609$$, division은 TP $$23$$개와 FP $$40$$개였습니다. 결과를 읽는 기준은 돌리기 전에 적어 두었습니다.

v86 점수가 나오기 전에 그날 밤의 조건을 정해 두었습니다. v86이 $$0.945$$ 이상이면 v87을 제출하고, $$0.944$$ 이하면 제출하지 않습니다.
v86은 $$0.943$$으로, 전체 test 중 Public에 쓰이는 $$29\%$$에서 v83과 $$0.001$$ 차이였습니다. 조건대로라면 동점이 실험 여부를 정하게 됩니다. 게다가 v87의 질문은 v86의 점수 수준과 무관했습니다. v86은 전체 실험에서 유일하게 한 가지만 바꾼 비교의 대조군이었습니다.
v86 점수를 본 뒤에 그 조건을 따르지 않기로 하고 v87을 제출했습니다.

v87은 $$0.946$$이었습니다. v86보다 $$+0.003$$으로 프로젝트에서 Public 차이를 조사하기로 한 기준값에 해당하고, v83과는 동점입니다.
이 차이가 실제 개선이라면 두 버전 사이에서 유일하게 달라진 런타임 특징으로 설명할 수 있습니다. 직접 붙인 label을 빼고 기존 테이블로 비교하면 이 특징의 효과는 작았습니다. threshold를 $$0.75$$로 고정했을 때 특징을 추가하면 $$0.7536$$(TP $$8$$, FP $$18$$), 빼면 $$0.7535$$(TP $$8$$, FP $$19$$)였습니다. 특징을 추가한 상태에서 threshold를 v87과 같은 $$0.90$$으로 올리면 TP가 하나도 없어 분기 없는 base와 같은 $$0.7489$$였습니다.

2026-08-28에 적은 규칙은 오래 점수가 멈춘 데 대한 대응이었고, 직전 주의 선택이 모두 local에서 이뤄졌는데도 여전히 leaderboard를 목표로 적고 있었습니다.
2026-09-05와 2026-09-06에 걸쳐 이 규칙을 다시 썼습니다.

```text
선택은 누수 없는 로컬 근거로 한다: embryo-out, kernel-faithful,
  두 배아 모두 0 이상, 분열 operating point는 precision frontier 위
Public 차이가 0.002 이내면 동점이다
Public은 약 0.003 이상 크게 움직였을 때 반증 근거로만 인용한다
결과가 나오기 전에 적어 둔 가설만 제출한다
점수를 본 뒤에 규칙을 고쳐 쓰지 않는다
```

이 중 두 줄은 v87을 제출한 밤에서 나왔습니다. $$0.002$$ 이내의 Public 차이를 입력으로 받는 gate는 두지 않고, 적어 둔 gate는 점수를 본 뒤에 고쳐 쓰지 않습니다.
v87 이후 2026-09-10까지는 제출하지 않았습니다.

---

## 4. 제출 없이 local 검증으로 답한 세 가지 질문
{: id="4-제출-없이-로컬-검증으로-답한-세-가지-질문" }

2026-09-06에 실험 네 개로 된 계획을 세웠고, 각 실험의 gate는 첫 수치가 나오기 전에 적었습니다. graph 단계의 상수, division verifier용 다른 부모 후보의 정보, division을 고려한 association head fine-tuning, 그리고 우리 track으로 학습한 detector(5절)입니다.
앞의 세 실험은 replay로 직접 잴 수 있는 메커니즘을 다뤘고, 셋 다 각자의 gate에 따라 이틀 안에 끝냈습니다.

**Association head는 판별 성능 기준을 넘지 못했습니다.**
이웃 track에 연결된 세포가 실제로는 분기한 두 번째 딸세포인지, 이웃 세포가 이동해 온 것인지 구분했습니다. 두 association head의 점수 margin으로 구한 AUC는 각각 $$0.610$$과 $$0.683$$으로, gate $$0.70$$에 못 미쳤습니다. 실제 제브라피시 division 1만 개 이상으로 학습한 association head도 $$0.643$$으로 나아지지 않았습니다.
이 실험은 pilot을 돌리고 몇 시간 만에 중단했습니다.

**다른 부모 후보의 정보를 더해도 division verifier는 충분히 좋아지지 않았습니다.**
특징 세 개짜리 logistic 모델은 embryo-out AUC $$0.80$$으로 제대로 이어진 딸세포를 구분했습니다. 하지만 런타임에서 threshold $$0.90$$으로 돌린 division verifier는 $$0.7599$$(division TP $$21$$, FP $$39$$)로 기존 특징의 $$0.7605$$(TP $$23$$, FP $$47$$)에 못 미쳤고, 제출 기준과는 거리가 멀었습니다.
당시에는 이 결과를 기하와 외형 신호가 더 이상 도움이 되지 않는다는 뜻으로 읽고 upstream을 살폈습니다. 그러나 실제로 중단한 것은 시험한 특징과 ranker 구성입니다. division 정보를 표현하는 모든 방법의 한계를 확인한 것은 아니었습니다.

**시험한 graph 구성 상수 중 두 embryo 모두에서 요구한 이득을 낸 것은 없었습니다.**
replay에서 환경 변수 override가 조용히 무시되던 버그를 고친 뒤, 진단용 영상 12편에서 돌린 설정 14개 중 두 embryo 조건을 통과한 것은 없었습니다.
edge threshold를 $$0.50$$에서 $$0.35$$로 낮추면 작은 embryo에서 $$+0.0646$$, 큰 embryo의 영상 세 편에서 $$-0.0117$$이었고, 추정 세포 수 대비 node 수 비율은 $$1.056$$에서 $$1.146$$으로 올랐습니다. 이 threshold는 ILP 전에 edge를 잘라 내고, ILP는 연결이 끊긴 node를 지웁니다. threshold를 낮추자 작은 embryo에서는 실제 세포가, 큰 embryo에서는 과검출된 node가 살아남았습니다.
$$0.45$$에서는 199편 전체로 $$+0.0081$$과 $$+0.0008$$이었습니다. 규칙은 두 embryo 모두 $$+0.003$$ 이상이었으므로 이 실험을 끝냈습니다.

---

## 5. 두 번째 아이디어 - Annotation이 없는 세포핵에 positive label 부여
{: id="5-두-번째-아이디어-주석-없는-세포핵에-양성-라벨-주기" }

### 5.1 가설

9월의 detector 학습 코드는 annotation이 있는 핵을 양성, 나머지 voxel을 음성으로 두고 음성 손실에 $$0.01$$의 가중치를 적용했습니다. 주석은 추정 세포 수의 약 $$2.8\%$$였습니다. 대부분의 핵에는 약한 음성 목표만 있었으므로, pseudo-label로 양성 학습 신호를 더할 수 있다고 보았습니다.
pseudo-label은 모델이 만든 label입니다. 직접 만든 embryo-out track을 정답에 더하면 같은 domain의 label node가 $$36$$배가 됐습니다($$476$$만 개 대 $$13$$만 $$3$$천 개). track을 만든 모델이 teacher, 그 label로 학습한 detector가 student입니다. student가 늘린 peak는 ILP가 정리할 것으로 예상했습니다.

첫 수치가 나오기 전에 적은 leakage 논거는, student가 채점받는 embryo로는 학습하지 않는다는 것이었습니다.
그 옆에 주의 사항 하나와 이를 확인할 대조 실험 계획을 함께 적었습니다. student의 학습 embryo에 붙은 track은 student가 채점받는 embryo로 학습한 teacher가 만들었습니다. 따라서 이득의 일부는 그 embryo의 정답 annotation이 teacher를 거쳐 student로 흘러 들어간 것일 수 있습니다.

### 5.2 gate, 그리고 고쳐 쓴 조건 두 개
{: id="52-게이트-그리고-고쳐-쓴-조건-두-개" }

| student를 primary로 사용, embryo-out | tail: 평균 adjusted-edge Δ | 일반 영상: 평균 adjusted-edge Δ |
| --- | ---: | ---: |
| epoch 10, primary로 사용, 큰 embryo 영상 15편 | +0.1280 | +0.0307 |
| epoch 50, primary로 사용, 같은 영상 | +0.1358 | +0.0774 |
| 반대 방향 student, primary로 사용, 작은 embryo 영상 9편 | +0.1124 | +0.1033 |
{: #biohub-table-2 .biohub-table .biohub-records style="--c1: 56%; --c2: 22%; --c3: 22%; --table-min: 0; --label1: 'student를 primary로 사용, embryo-out'; --label2: 'tail: 평균 adjusted-edge Δ'; --label3: '일반 영상: 평균 adjusted-edge Δ'" }

tail 영상은 제출 pipeline의 점수가 가장 낮았던 영상, 일반 영상은 중앙값 근처의 영상입니다. 반대 방향 student는 학습과 평가 embryo를 뒤바꿔 학습했습니다.
첫 줄의 통과 기준은 미리 적어 둔 대로 일반 영상 $$-0.003$$ 이상, tail $$+0.03$$ 이상이었습니다. 이후 인용한 $$+0.031$$은 15편 primary detector 패널 중 일반 영상 8편의 평균 adjusted-edge 증가량 $$+0.0307$$을 반올림한 값입니다. 같은 구간의 평균 전체 점수 증가량은 $$+0.0293$$이었습니다. 6편에서 augmentation을 더한 detector가 손해를 봤던 일반 영상에서, 처음으로 detector 쪽 이득이 나왔습니다.

미리 적어 둔 조건 두 개가 충족되지 않았고, 둘 다 고쳤습니다.
반대 방향 student의 규칙은 합산 node 수 비율이 기준값보다 $$0.05$$ 넘게 오르지 않아야 한다는 것이었는데, 실제로는 $$1.027$$에서 $$1.201$$로 올랐습니다. 199편 결과가 나오기 전에 이 제한을 두 조건으로 바꿨습니다. 두 embryo 모두 점수 $$+0.003$$ 이상(이 점수에는 node 수 penalty가 이미 들어 있습니다), 그리고 embryo마다 영상별 node 수 비율의 중앙값 $$1.5$$ 이하.
나중에 구성 규칙을 하나 더 정했습니다. 작은 embryo에서 primary로 썼을 때 손실이 가장 컸던 영상 여섯 편을 골라, 이 영상들의 손실을 $$0.02$$ 이하로 제한했습니다. 실제 손실은 $$0.0257$$이었고, 결과를 본 뒤 이 조건을 적용하지 않고 199편 전체에 대해 미리 정한 기준으로 판단하기로 했습니다.
두 변경 모두 제출하는 쪽으로 gate를 느슨하게 했습니다. C2가 막으려는 방향이고, 두 변경 모두 기록에 남겨 두었습니다.

### 5.3 199편에서 kernel로
{: id="53-199편에서-커널로" }

이어서 가져간 구성은 student를 *secondary* detector로 쓰고, primary는 replay의 embryo-out 모델로 두는 것이었습니다.
199편 전체에서 공식 점수는 $$+0.042302511$$ 올랐고 두 embryo 모두에서 점수가 올랐습니다. 43편은 점수가 떨어졌고, 여기에는 작은 embryo의 고득점 영상(기준 점수 $$0.85$$ 이상) $$28$$편 중 $$17$$편이 들어 있습니다. 이 구간은 어떤 제출보다도 먼저 적어 둔 확인 대상이었습니다.

v88 kernel은 secondary 가중치를 학습 영상 전체로 학습한 all-train student로 바꿨습니다. checkpoint는 학습 영상 $$40$$편에서 잰 학습용 proxy로 epoch $$52$$ 무렵을 골랐습니다. 여기에 작은 유효성 수정 두 개를 함께 실었습니다. 추가된 division 때문에 한 세포가 자식을 셋 갖는 것을 막는 guard, 그리고 정수로 바꾼 출력 좌표를 volume 안에 두는 처리입니다.
v88이 불러온 all-train student는 어디에서도 채점된 적이 없습니다. 199편의 수치는 모두 embryo-out 모델 쌍에서 나왔습니다.
leakage 대조 실험은 아직 돌리지 않았습니다.
v88의 기준도 점수가 나오기 전에 적었습니다. $$0.943$$ 이하면 분명한 악화, $$0.949$$ 이상이면 지지로 읽습니다.

---

## 6. Sanity check 실패 - Local 검증에서 빠진 실제 제출 가중치
{: id="6-sanity-check-실패-로컬-검증은-제출-가중치를-돌린-적이-없었다" }

v88은 $$0.924$$로 v87보다 $$-0.022$$였습니다. 악화 기준선보다 한참 아래였고, local gate는 5.2절에서 고쳐 쓴 대로 모두 통과한 상태였습니다.

### 6.1 정렬 공식 하나

Detector는 voxel마다 logit을 출력합니다. 보통 배경으로 판단한 곳에서는 큰 음수, 세포핵으로 판단한 곳에서는 양수가 나옵니다.
두 detector가 같은 위치에서 peak를 찾더라도 한쪽의 logit 분포가 훨씬 넓으면, 두 출력을 같은 비율로 섞어도 그쪽이 결과를 좌우할 수 있습니다. 두 출력이 기준값과 배율만 다르다면 먼저 평균과 표준편차를 맞춰 볼 만합니다.

kernel은 secondary의 logit map을 primary에 맞춰 정렬한 뒤, peak를 뽑기 전에 둘을 섞습니다.

$$
A=\left(S-\mu_S\right)\operatorname{clip}\!\left(\frac{\sigma_P}{\sigma_S},\,0.5,\,2\right)+\mu_P,
\qquad
B=0.525\,P+0.475\,A,
$$

여기서 $$P$$는 primary의 logit map, $$S$$는 secondary의 logit map이고, $$\mu$$와 $$\sigma$$는 frame 전체에서 구합니다.

이 식은 두 detector의 frame 평균과 표준편차가 다른 이유를 calibration 차이로 봅니다. 하지만 촘촘한 pseudo-label로 학습한 모델은 세포핵으로 판단하는 영역의 크기부터 다를 수 있습니다. 이때 평균과 표준편차를 맞추면 배경의 logit뿐 아니라 실제 peak의 높이까지 달라집니다.
상대적으로 밝은 영상 한 편을 예로 들어 보겠습니다. 제출 kernel에서 primary로 쓴 기존 all-train 모델의 frame 평균은 $$-14.7$$입니다.
촘촘한 pseudo-label로 학습한 student는 voxel의 $$10$$~$$16\%$$에서 반응하고(primary는 $$3\%$$), 평균이 $$-5.0$$입니다. 두 맵의 frame 평균은 약 10 차이 납니다. 이 평균에는 배경과 세포 반응이 함께 들어 있으므로 배경 수준만의 차이는 아닙니다.
정렬하면 student의 평균은 약 10 낮아지고, 평균에서 벗어난 정도에는 $$\operatorname{clip}(\sigma_P/\sigma_S,0.5,2)$$가 곱해집니다. 그림 2의 frame에서는 이 비율이 약 $$0.869$$였고, 정렬한 student의 peak는 모두 threshold 아래로 내려갔습니다.

![한 frame의 peak 수: primary 281, 기존 secondary와 섞으면 253, student 644, 정렬한 student 0, primary와 student를 섞으면 25]({{ site.baseurl }}/assets/img/posts/2026-09-12-biohub-working-note-7/fig-02-alignment-peaks.png)
_그림 2. 밝은 영상의 한 frame을 실제 제출 코드로 처리했습니다. Frame 전체 통계로 정렬한 뒤 새 detector의 예측을 섞으니 peak가 $$25$$개만 남았습니다. Primary만 쓰면 $$281$$개입니다. 이 사례는 peak가 사라지는 과정을 보여 주며, recall을 따로 측정하지는 않았습니다._

{% include interactive/article-lab.html id="biohub-alignment" %}

### 6.2 local 검증이 이것을 보지 못한 이유
{: id="62-로컬-검증이-이것을-보지-못한-이유" }

제출 pipeline replay는 제출 코드를 embryo-out 가중치로 돌리고, 이 primary들의 평균 logit은 약 $$-6$$~$$-9$$입니다. 시험한 모델 조합에서는 정렬한 student가 recall을 높였습니다.
local에서 후보를 평가하는 과정은 제출용 primary를 쓴 적이 없어서, 실제로 제출한 구성(예전 all-train primary와 student)은 한 번도 측정되지 않았습니다.
두 환경은 영상 하나의 세포 수부터 달랐습니다. 추정 세포 수가 $$32{,}795$$개로 주어진 예시 영상에서 v87 kernel은 node $$18{,}423$$개(비율 $$0.56$$), replay는 $$47{,}740$$개(비율 $$1.46$$)를 만들었습니다.
이 영상에서는 v87이 세포를 적게 검출했지만, node 수에 민감한 변경을 평가할 때는 세포를 과도하게 검출한 graph를 썼습니다.

kernel의 snapshot, 실행 명령, 환경을 그대로 두고 유효성 수정만 빼서 다시 돌리자 node 몇 개 차이로 같은 출력이 나왔습니다. 유효성 수정 두 개를 빼도 붕괴가 재현됐으므로, 이 수정들이 있어야만 생기는 문제는 아니었습니다. student 단독은 오히려 과검출하고(그 영상에서 node $$61{,}553$$개), 둘을 섞었을 때만 무너집니다.
6편에서는 local 검증과 실제 제출에 서로 다른 코드를 썼습니다. 이번에는 코드가 일치해도 모델 가중치가 달랐습니다. kernel-faithful이라는 이름이 보장한 것은 코드의 일치뿐이었습니다.

### 6.3 kernel이 실제로 낸 출력
{: id="63-커널이-실제로-낸-출력" }

| 예시 영상 네 편, 제출 출력 | v87 | v88 |
| --- | ---: | ---: |
| 공식 점수 | 0.889473 | 0.857810 |
| 최종 예측 node 수 | 120,450 | 77,002 |
| label node recall | 0.994528 | 0.957592 |
| edge TP / FP / FN | 2027 / 156 / 100 | 1939 / 158 / 188 |
{: #biohub-table-3 .biohub-table .biohub-numeric style="--c1: 46%; --c2: 27%; --c3: 27%; --table-min: 0; --label1: '예시 영상 네 편, 제출 출력'; --label2: 'v87'; --label3: 'v88'" }

제출 전 검증은 ID, degree, 좌표가 volume 안에 있는지를 봤고 점수는 보지 않았습니다. 그래서 기반 kernel(v87)보다 node가 3분의 1 이상 빠진 파일이 구조 검사를 모두 통과했습니다.
릴리스 절차에는 기반 kernel과 점수를 비교하는 항목이 있었습니다. 하지만 자동 검증에 포함되지 않아 그 단계를 건너뛰었습니다.

### 6.4 바뀐 것: 실제 제출 가중치로 검증하기

2026-09-10에 정한 세 규칙을 C14로 묶었습니다.
첫째, 제출 전 예시 영상 네 편에서 후보의 실제 출력을 기반 kernel과 비교해 채점합니다. 예상하지 못한 recall이나 edge 손실이 있다면 원인을 확인합니다.
둘째, 검출이나 detector 구성을 바꾸면 두 환경에서 평가합니다. embryo-out replay는 backbone 학습에서 뺀 embryo에서의 효과를 봅니다. **kernel regime(KR)**은 실제 제출 가중치와 notebook 코드를 학습 영상에 그대로 적용해, 제출할 조합이 제대로 동작하는지 확인합니다. KR은 hold-in이므로 손해를 근거로 거부할 수 있지만 일반화 성능을 근거로 선택할 수는 없습니다. 두 환경이 엇갈리면 제출을 멈춥니다.
셋째, 실행 기록에 측정한 가중치와 제출할 가중치를 나란히 적습니다.

---

## 7. Public에서 두 변경 분리하기: v89와 v90

v88 점수가 나오기 전에 골라 둔 두 번째 변경 묶음 E는, edge 점수 모델이 읽기 전에 primary의 특징 map을 test-time view들에 걸쳐 평균합니다.
199편 전체에서 E는 대조군보다 $$+0.004523282$$ 높았고 두 embryo 모두 양수였지만, 손해도 있었습니다. 작은 embryo의 고득점 영상 $$28$$편 중 $$21$$편이 떨어졌고, division FP는 $$37$$개에서 $$41$$개로 늘었습니다.

v89는 E와 v88의 유효성 수정 두 개를 합쳤고, 계획에는 Public 결과 하나로는 이 둘을 분리할 수 없다고 미리 적었습니다.
결과는 $$0.943$$으로 v87보다 $$-0.003$$이었습니다. 예시 영상 네 편의 공식 점수는 $$+0.0028158874$$로 부호가 반대였습니다.
v90은 v89에서 E만 껐습니다. v89 점수를 본 뒤에 나머지 조건을 맞춰 만든 대조군이므로 독립적인 재현은 아닙니다.
v90의 예시 영상 네 편 점수는 v87과 정확히 같았고, Public도 $$0.946$$으로 v87과 같았습니다.

v89와 v90의 대조에서는 유효성 수정을 적용한 pipeline에서 E의 Public 효과가 음수였습니다. 차이는 프로젝트에서 조사 대상으로 삼은 0.003과 같았습니다. v87과 v90의 동점으로는 더 작은 유효성 수정 효과를 구분할 수 없습니다.
이 비교에서 얻은 교훈은 v87 때와 같습니다. 한 번에 조건 하나만 바꾸거나, 다른 조건이 같은 대조군을 함께 둡니다(C16).

---

## 8. Teacher leakage 제거와 정렬 규칙 변경
{: id="8-teacher-누수를-제거하고-정렬-규칙-변경을-시험하다" }

### 8.1 학습용 embryo로 제한한 teacher
{: id="81-teacher를-학습-배아-안으로-옮기다" }

대조 실험은 5.1절의 주의 사항에 적은 경로를 없앴습니다. teacher는 student 자신의 학습 embryo로만 학습했습니다(처음 적은 설계안처럼 teacher를 다른 fold에서 가져오면 그 경로가 다시 생깁니다).
pseudo-label student와 정답 annotation만 쓴 모델을 같은 seed, 같은 window, 고정된 $$60$$ epoch로 학습하고, 각각을 단독으로(자체 검출과 association만 쓰고 secondary와 division verifier는 끔) 예시 영상 네 편에서 양방향으로 돌렸습니다.

teacher 모델의 학습 경로를 바로잡은 대조 실험입니다. 예시 영상 4편에서 모델을 각각 단독으로 실행했습니다.

| 평가 범위 | 정답만 학습 | pseudo student | 차이 |
| --- | ---: | ---: | ---: |
| 네 편 전체 | 0.7459 | 0.7253 | -0.0206 |
| 큰 embryo 영상 | 0.7413 | 0.7215 | -0.0198 |
| 작은 embryo 영상 | 0.8474 | 0.8112 | -0.0362 |
{: #biohub-table-4 .biohub-table .biohub-numeric style="--c1: 40%; --c2: 20%; --c3: 20%; --c4: 20%; --table-min: 36rem; --label1: '평가 범위'; --label2: '정답만 학습'; --label3: 'pseudo student'; --label4: '차이'" }

6편의 augmentation 조합에서 봤던 것처럼, recall 상승과 node 수, edge 오류 증가가 함께 나타났습니다. label node recall은 $$0.936$$에서 $$0.971$$로 올랐지만, 최종 node는 $$24{,}712$$개 늘었고 edge는 TP가 $$83$$개, FP가 $$122$$개 늘었습니다. node 수 보정 항에서만 $$-0.0175$$가 나왔고, division은 그대로였습니다.
2026-09-06에 student의 늘어난 peak를 ILP가 정리한다고 적었던 예상은 철회합니다. leakage를 제거한 대조 실험에서는 그렇지 않았습니다.

대조 실험은 teacher를 바꾸고, 고정된 60 epoch의 모델을 영상 네 편에서 단독으로 실행했습니다. 앞선 15편 primary 패널이나 199편 secondary 혼합 구성을 그대로 다시 돌린 것은 아니므로, 이전 이득 중 leakage의 몫을 분리할 수는 없습니다. 빠진 비교는 유망했던 구성에서 teacher 경로만 바로잡은 대조군이었습니다. C15는 큰 이득에 기대기 전에 그 대조 실험을 먼저 하라는 요구입니다.

### 8.2 정렬 규칙 비교
{: id="82-다른-정렬-규칙을-시험하다" }

정렬 수정안은 frame 전체 평균에 맞추던 방식을 대체했습니다. 먼저 실제 all-train 가중치로 예시 영상 네 편을 평가했습니다(C14). 별도로 CPU에서 실행한 이 평가의 base 점수는 6.3절의 v87과 v90 notebook 출력($$0.889473$$)보다 약 $$0.0004$$ 높습니다. 이는 6.3절 집계에서 edge 한 건을 바꿨을 때와 비슷한 차이입니다. 아래 변화량은 같은 표 안의 base를 기준으로 계산했습니다.

| 구성 | 공식 점수 | 대조군 대비 변화 |
| --- | ---: | ---: |
| base: 제출 검출과 association | 0.8898631853 | - |
| A: 제출 검출, student association | 0.8905639836 | A−base +0.0007007983 |
| Q: A에 student를 검출에도 추가, quantile 정렬 | 0.8818274412 | Q−A -0.0087365423 |
| P: A에 student를 검출에도 추가, 확률 blend | 0.8736703501 | P−A -0.0168936334 |
{: #biohub-table-5 .biohub-table .biohub-records style="--c1: 46%; --c2: 24%; --c3: 30%; --table-min: 0; --label1: '구성'; --label2: '공식 점수'; --label3: '대조군 대비 변화'" }

Q와 P는 둘 다 작은 embryo에서 양수, 큰 embryo에서 음수였고, 둘 다 recall을 잃었습니다.
association만 바꾼 A는 같은 영상에서 embryo-out 모델로 돌리면 $$-0.003265956$$으로 두 embryo 모두 음수였습니다. 두 경로의 부호가 엇갈렸으므로 A도 제출하지 않았습니다.

---

## 마무리

v88의 실제 출력을 기반 kernel과 비교해 채점하자 예시 영상에서도 정렬 실패가 드러났습니다. 제출 전에 빠뜨린 점검이었습니다. hand label 실험에는 다른 불확실성이 남았습니다. 관련 Public 비교에서 label과 threshold를 함께 바꿨기 때문입니다.

시험한 pseudo detector 조합 중 local 근거와 제출 동작을 모두 만족한 것은 없었습니다. embryo-out과 KR의 결과가 엇갈릴 수 있다면, 남은 후보에서 최종 두 개를 어떤 기준으로 골라야 할까요?

<details markdown="1">
<summary>판단 기록, 기준의 변화, 남은 질문</summary>

아래 표는 당시의 결정과 그 근거를 정리한 것입니다. 각 조항은 근거가 뒷받침하는 범위로 읽으며, 앞선 모든 실험이 해당 조건을 충족했다는 뜻은 아닙니다.

## 9. 판단 기록

2026-09-06부터는 3절의 규칙을 적용했습니다. embryo-out, kernel-faithful local 근거로 고르고, 제출은 점수가 나오기 전에 읽는 법을 적어 둔 sanity check로만 합니다.
sanity check로 고른 것은 없습니다. v85와 v88은 적어 둔 기대와 반대로 움직였고, local 검증이 재현하지 못한 조건을 드러냈습니다.

| 판단 | 당시의 이유 | 결과 | 바뀐 것 |
| --- | --- | --- | --- |
| v85 제출: label로 학습한 첫 division verifier | local +0.0048, 두 embryo 모두 상승 | 0.939, -0.005 | 낮은 local Jaccard에서는 손익분기 precision도 낮음; precision frontier 도입 |
| precision frontier에서 v86 제출 | 진단한 메커니즘 시험 | 0.943, v83과 동점 | 두 축을 함께 바꾸면 읽을 수 없음(C16); labeler 측정(C17) |
| v86이 0.943으로 나온 뒤 v87 제출 | 한 축만 바꾼 대조; 동점에 gate를 걸면 noise를 판정으로 읽게 됨 | 0.946, v86보다 +0.003 | 유일한 한 축 비교, 프로젝트의 조사 기준값에 해당. 09-06 규칙 |
| 세 실험을 각자의 gate에서 중단 | 첫 수치 전에 적어 둔 중단 기준 | 모두 gate 미달 | 제출 없이 세 질문에 답함 |
| v88 제출: pseudo-label student를 secondary로 | local +0.042302511, 두 embryo 모두 상승; 악화 기준선을 미리 적음 | 0.924, -0.022 | KR 검증과 제출 전 점수 확인(C14) |
| v89 제출 후 대조군 v90 | E local +0.004523282; 추론 대신 대조 실험 | v90 0.946, v87과 동점 | 유효성 수정의 작은 효과는 미해결; E는 Public -0.003으로 채택하지 않음 |
| leakage 대조 실험: teacher를 학습 embryo 안으로 | +0.031에 다른 embryo로 학습한 teacher가 끼어 있었음 | -0.0206, 두 embryo 모두 음수 | 큰 이득을 믿기 전에 leakage 없는 대조 실험(C15) |
{: #biohub-table-6 .biohub-table .biohub-records style="--c1: 25%; --c2: 25%; --c3: 28%; --c4: 22%; --table-min: 36rem; --label1: '판단'; --label2: '당시의 이유'; --label3: '결과'; --label4: '바뀐 것'" }

### 이 기간이 끝났을 때의 선택 기준

| 조항 | 내용 | 도입 |
| --- | --- | --- |
| C1 | 학습, 보정, 평가의 의존 관계를 분리하고 graph 전체를 채점합니다. 영상만 나눠서는 embryo 간 독립성을 보장할 수 없습니다. | 2편 |
| C2 | 결과를 보기 전에 통과 기준을 정합니다. | 3편(07-15) |
| C3 | 규칙을 실제로 적용할 모집단에서 보정합니다. | 3편 |
| C4 | 구성 요소를 평가할 때는 자체 정확도보다 pipeline 전체를 재현해 만든 graph의 점수를 봅니다. | 3편 |
| C5 | 점수와 변화량 옆에 대조군을 기록합니다. 서로 다른 replay에서 얻은 변화량으로 우열을 가리지 않습니다. | 3편 |
| C6 | 후보는 hidden test에서 제한 시간 안에 실행을 마쳐야 합니다. | 3편 |
| C7 | Fold는 embryo 단위로 나눕니다(embryo-out). | 4편 |
| C8 | 제출 모델이 학습한 영상에서 잰 수치(hold-in)는 일반화의 근거로 삼지 않습니다. | 4편 |
| C9 | Public은 기대치를 미리 적어 둔 sanity check에만 씁니다. 근소한 차이가 나는 설정을 고르는 데 쓰지 않습니다. | 4편(08-10) |
| C10 | 후보가 도달할 수 있는 범위를 측정합니다. 미리 정한 범위를 모두 확인해야 상한이라고 부를 수 있습니다. | 5편 |
| C11 | 통과 기준은 결과에 따라 결론을 내릴 수 있게 정합니다. | 5편 |
| C12 | Local 검증에서는 실제 제출 pipeline을 그대로 재현합니다. | 6편 |
| C13 | 단계를 통째로 제거해 그 효과를 잽니다. Metric의 각 항에 미치는 영향을 분리하려면 추가 가정을 밝힙니다. | 6편 |
| C14 **(신규)** | Kernel regime(실제 제출 가중치, 코드)에서 검증하고, 제출 전에는 notebook의 출력을 이전 버전과 비교해 채점합니다. | 7편 |
| C15 **(신규)** | 개선 폭이 크면 leakage가 없는 대조 실험부터 실행합니다. | 7편 |
| C16 **(신규)** | 한 번에 한 가지만 바꿔 제출합니다. 여러 조건을 바꾼다면 조건을 맞춘 대조군도 함께 제출합니다. | 7편 |
| C17 **(신규)** | Label은 채점 기준을 따릅니다. 먼저 labeler의 판정을 정답과 대조합니다. | 7편 |
{: #biohub-table-7 .biohub-table .biohub-records style="--c1: 14%; --c2: 72%; --c3: 14%; --table-min: 0; --label1: '조항'; --label2: '내용'; --label3: '도입'" }

---

## 10. 이 기간에 확인된 것

### 확인된 사실

1. local에서 $$+0.0048$$, 두 embryo 모두 상승으로 평가된 hand label division verifier가 Public에서는 $$-0.005$$였습니다. 낮은 local division Jaccard에서는 양의 손익에 필요한 precision도 낮았습니다.
2. annotation이 있는 division의 $$75\%$$는 부모 frame에서 핵이 하나로 보이고, 제가 거부한 gold division 일곱 개는 모두 우리 후보 쌍 위에 있었습니다.
3. pseudo-label student는 제출 pipeline replay에서 $$+0.042302511$$을 얻었습니다. 그 all-train 버전을 실은 kernel은 $$0.924$$였고, 기반 kernel보다 node가 3분의 1 이상 빠진 채로 구조 검증을 통과했습니다.
4. E를 끈 v90은 v87과 동점이었고, E를 켠 v89는 $$0.003$$ 낮았습니다.
5. teacher를 student의 학습 embryo 안으로 제한하자, pseudo student는 네 편 단독 실행에서 $$0.0206$$을 잃었고 두 embryo 모두 음수였습니다. 대안으로 시험한 두 정렬 방식도 KR 평가에서 모두 음수였습니다.

### 근거는 있지만 아직 확정하지 못한 판단

1. hidden test에서 division precision이 낮았다면 v85의 손실을 설명할 수 있습니다. 직접 측정한 원인은 아닙니다.
2. label 기준의 불일치가 v85와 v86의 Public 결과를 설명합니다.
3. v86에서 v87로 오른 $$+0.003$$(프로젝트의 조사 기준값)은 런타임 특징 덕분입니다.
4. 유효성 수정을 적용한 pipeline에서 E가 Public 점수를 낮췄습니다.
5. 다른 embryo의 정답 annotation이 teacher를 거쳐 이전 이득에 영향을 주었을 가능성이 있습니다. 그 기여량은 조건을 맞춘 비교로 측정하지 않았습니다.

### 열린 질문

1. pseudo detector의 recall을 KR 평가에서 node 수 비용 없이 살릴 수 있는 구성이 있을까요?
2. detection map을 전혀 건드리지 않는 변경이라면, embryo-out 이득 중 얼마가 KR 평가에서도 남을까요?

</details>

시리즈:

- [1편: Lineage Graph 학습과 평가 지표에 맞춘 후처리]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs-KR/)
- [2편: Public 점수가 멈췄을 때 - OOF 기반 오류 분석]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-2-OOF-Structural-Diagnostics-KR/)
- [3편: OOF 검증으로 걸러낸 후보들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-3-What-the-OOF-Machine-Refused-KR/)
- [4편: Local 검증에서 놓친 세 가지 조건]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-4-Why-the-Largest-Local-Gain-Did-Not-Show-on-the-Board-KR/)
- [5편: Graph를 고정했을 때 검증할 수 없었던 것들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-5-A-Local-Optimum-Built-One-Step-at-a-Time-KR/)
- [6편: Local 검증과 제출 pipeline이 달랐던 이유]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-6-When-Local-Validation-Ran-a-Different-Pipeline-KR/)
- **7편: 같은 코드로도 검증이 어긋나는 이유**
