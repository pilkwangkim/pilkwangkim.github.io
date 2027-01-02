---
title: "BioHub Cell Tracking 작업 기록 3: OOF 검증으로 걸러낸 후보들"
date: 2026-07-31 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, biohub, cell-tracking, cross-fitting, deployment-constraints, division-recovery, lineage-reconstruction, microscopy, oof, working-note]
math: true
last_modified_at: 2026-09-23
pin: false
hide: false
published: true
image:
  path: /assets/img/posts/2026-07-31-biohub-working-note-3/cover.png
  alt: "BioHub Cell Tracking 작업 기록 3: OOF 검증으로 걸러낸 후보들"
topic: biohub
lang: ko
translation_key: biohub-03
series: biohub
series_order: 3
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
- 영문판: [BioHub Cell Tracking Working Note 3: What the OOF Machine Refused]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-3-What-the-OOF-Machine-Refused/)
- 후속 글: [BioHub Cell Tracking 작업 기록 4: Local 검증에서 놓친 세 가지 조건]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-4-Why-the-Largest-Local-Gain-Did-Not-Show-on-the-Board-KR/)

</details>

<details markdown="1">
<summary>관련 공개 notebook</summary>

- [Biohub Cell Tracking: Data Model, EDA, Baseline](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-data-model-eda-baseline)
- [Biohub Cell Tracking: Learned Graph w Gap Recovery](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-learned-graph-w-gap-recovery)
- [Biohub Cell Tracking: Blend Preprocessings](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-blend-preprocessings)

</details>

> **시리즈 소개.** BioHub는 3D microscopy 영상에서 세포의 lineage graph를 복원하는 대회입니다. 학습용 label은 두 embryo에서 촬영한 영상 199편에 붙어 있습니다. Hidden test는 학습에 쓰지 않은 embryo로 구성하며, 그중 29%는 Public 점수에, 나머지 71%는 Private 점수에 반영합니다. 각 편은 당시 기록을 따르며 나중에 확인한 사실과 회고는 따로 표시했습니다.
{: .prompt-info }

> **나중에 확인한 내용 - 2026-09-23.** Public 점수 차이가 ±0.002 이내면 동점으로 보는 기준은 9월 5-6일에 정했습니다. 이후 점검에서 backbone은 embryo별로 나눠 학습했지만, 일부 policy fold는 같은 embryo 안에서 영상만 나눴다는 사실도 확인했습니다. 7월에 실험 결과를 해석할 때는 이 차이를 충분히 고려하지 못했습니다.
{: .prompt-info }

7월 15-31일에는 2편에서 설계한 OOF 평가로 첫 결과를 얻었습니다. 예측을 만든 다음 graph 처리 단계를 다시 실행하고, 미리 정해 둔 기준에 따라 후보를 평가했습니다. 기존 처리 단계를 재현하자 모델이 직접 만든 graph보다 점수가 $$+0.052187$$ 올랐지만, 새 수정안 대부분은 기준을 넘지 못했습니다. 보정할 때와 실제로 적용할 때의 후보가 달랐고, 각 구성 요소의 정확도가 높아져도 최종 graph 점수는 오히려 낮아지곤 했습니다. 개선 폭을 잴 때 기준으로 삼은 graph도 제각각이었습니다.

네 가지 정책이 local 평가를 통과했습니다. Division ensemble과 단일 seed 대조군은 Public에서 모두 $$+0.004$$를 기록했고, node를 추가한 후보는 일곱 번 제출해도 점수가 나오지 않았습니다. Graph를 어떻게 고칠지 구체적으로 시험할 수 있게 됐지만, 기준 graph 일곱 개에서 따로 잰 개선 폭으로 후보의 우열을 가릴 수는 없었습니다.

---

## 0. 첫 결과 전에 적어 둔 통과 기준

7월 15일, 첫 결과가 나오기 전에 후보 채택 기준과 제출 예산을 적었습니다. 먼저 fold별 예측에서 복원 가능한 오류를 찾고, 작은 graph 수정 하나를 시험하기로 했습니다. 최종 graph가 전체적으로 좋아지고 두 embryo 모두에서 나빠지지 않으며, fold별 성능과 수정 개수 조건까지 만족하면 전체 자료로 다시 학습해 제출하는 순서였습니다. 제출 기회는 3+2로 배분했습니다. 기준점, 후보, ablation을 먼저 내고, 그 결과에 따라 후속 비교를 최대 두 번 더 합니다. 결과가 좋다는 이유로 채택 기준까지 바꾸지 않으려는 장치였습니다.

공식 점수는 adjusted edge Jaccard에 division Jaccard의 10분의 1을 더한 값입니다. adjusted edge Jaccard는 예측 node 수가 영상의 추정 세포 수보다 많으면 감점하고, edge와 division의 일치 여부는 주석이 있는 곳에서만 평가합니다. 다만 node 수를 보정할 때는 주석이 없는 곳도 포함해 영상 전체에서 예측한 node를 셉니다. operator $$R$$는 다음 조건을 모두 만족할 때만 채택했습니다.

$$
\Delta S(R)>\delta_{0}
\;\wedge\;
\min_{p\in\{A,B\}}\Delta S_{p}(R)\ge 0
\;\wedge\;
\min_{k}\Delta S^{(k)}(R)\ge 0
\;\wedge\;
\lvert R\rvert\le n_{\max},
$$

$$\Delta S$$는 결정론적 pipeline 전체를 replay한 뒤 잰 공식 합산 점수의 정확한 변화, $$p$$는 두 embryo prefix(영상 ID의 prefix가 embryo를 가리킵니다), $$k$$는 outer cross-fit fold, $$\lvert R\rvert$$은 수정 개수입니다. 각 조건을 따로 기록해 보니, 탈락한 후보는 대부분 뒤의 세 조건 중 하나를 충족하지 못했습니다.

2026-07-18에 주최 측이 division 평가 지표의 허점(exploit)을 고쳤고(leaderboard 전체 재채점 공지 2026-07-23), 2편에서 설명한 division 조건은 더 엄격하고 국소적으로 바뀌었습니다. 부모 쪽에 매칭된 node나 그 바로 다음 node에서 분기가 일어나야 합니다. 정답의 두 딸 lineage는 이 분기에서 갈라진 서로 다른 가지와 하나씩 매칭되어야 하고, 두 가지가 곧바로 합쳐져서도 안 됩니다. 예측한 분기와 정답 division도 일대일로 대응해야 합니다. leaderboard 최상위 점수가 대략 $$0.028$$ 내려갔으니, 2편에서 따졌던 격차의 일부는 예전 평가 지표에서 나온 것이었습니다. 변경 전후로 모두 채점된 제 제출은 없습니다. pipeline 구조로 보아 허점을 이용하지 않았다고 판단했고, 당시에는 7월 점수를 같은 척도로 읽었습니다. 다만 동일한 제출을 재채점한 기록이 없어 척도가 바뀌지 않았다고 확인할 수는 없습니다.

---

## 1. 처음 보는 영상에서 기존 graph 처리 단계의 효과
{: id="1-첫-번째-시험-기존-그래프-처리-단계는-처음-보는-영상에서-얼마의-가치가-있나" }

2편은 손으로 만든 graph 처리 단계가 방법의 일부인지, leaderboard에 맞춰진 보정인지를 남겨 두었습니다. 07-17에 이 단계들(ILP selection, motion reassignment, short-component pruning, one-frame gap recovery, safe division repair)을 제출한 그대로 epoch $$100$$ 2-fold OOF 예측 위에서 replay했습니다. ILP는 optimizer입니다. 후보 node와 edge 가운데 어떤 것으로 graph를 구성할지 고르는 정수 선형 계획(integer linear program)입니다.

| 항목 | 모델 원본 graph | replay 후 | 변화 |
| --- | ---: | ---: | ---: |
| 공식 점수 | 0.647453 | 0.699640 | +0.052187 |
| node recall | 0.916820 | 0.911433 | -0.005387 |
| 개선된 영상 | - | 199편 중 183편 | - |
{: #biohub-table-1 .biohub-table .biohub-numeric style="--c1: 34%; --c2: 22%; --c3: 22%; --c4: 22%; --table-min: 36rem; --label1: '항목'; --label2: '모델 원본 graph'; --label3: 'replay 후'; --label4: '변화'" }

이 held-out 예측에서는 처리 단계를 더한 점수가 약 $$+0.052$$ 높았습니다. 이를 기준 pipeline으로 유지할 근거는 됐지만, detector나 graph가 바뀌어도 효과가 같거나 더 개선할 여지가 없다는 뜻은 아닙니다. node recall은 줄면서 최종 점수는 올랐다는 점도 눈여겨볼 만했습니다.

남은 edge false negative(FN) 약 $$25{,}150$$개 가운데 $$11{,}020$$개는 **양 끝 node가 모두 매칭되지 않은** 경우였습니다.

```text
양 끝 노드가 매칭된 간선 FN은 association 오류다.
양 끝 노드가 모두 매칭되지 않은 간선 FN에는 검출을 놓쳤거나 나중에 노드를 지운 경우가 섞여 있다.
기존 매칭 노드에 한정된 ranker로는 두 번째 종류를 회수할 수 없다.
검출점이나 좌표를 바꾸거나 새 노드를 제안하거나 삭제된 노드를 복원해야 한다.
```

양 끝 node가 없는 edge가 많다는 사실은 검출 범위를 다시 살필 이유가 됐습니다. 하지만 당시 replay는 저장해 둔 검출 결과를 사용했기 때문에 node를 다시 만드는 변경은 시험할 수 없었습니다. 고정 node 위의 수정은 2절에서, 검출 변경은 이 기능이 없던 동안 어떻게 시험했는지 3절에서 다룹니다.

같은 리포트의 short-track rescue는 1편부터 갖고 있던 생각을 시험했습니다. 빠진 node를 되살리면 참 edge도 복원할 수 있으리라는 생각입니다. node recall은 진단 지표이지 공식 점수의 별도 항은 아닙니다. node $$14{,}917$$개를 되살리자 node recall은 $$+0.00186$$ 올랐지만 공식 점수는 $$0.000735$$ 떨어졌고, 영상 199편 중 $$156$$편이 나빠졌습니다. 참 edge 복원 없이 node만 늘면 node 수 보정에서 손해를 볼 수 있습니다. 잘못된 edge까지 추가되면 그 비용도 생깁니다.

---

## 2. 정책 학습, 보정, 평가를 나눠 내린 첫 판단
{: id="2-정책-학습보정평가를-나눠-내린-첫-판단"}

edge 교체 실험에서 검증한 가설은 간단했습니다. OOF로 학습한 순위 모델이 pipeline의 edge 중 바꿔야 할 것을 가려낼 수 있다면, 두 embryo 모두에서 처음 보는 영상의 점수가 올라야 합니다. 07-19에 고정된 $$200$$ epoch capture 위에서 nested 5-fold cross-fit을 마쳤습니다. 정책 학습, threshold 보정, 최종 평가를 서로 겹치지 않는 영상 집합에서 했고, threshold를 fold별 중앙값으로 고정해서 test 영상에 fold 구분이 필요 없습니다. 결과는 교체 $$1{,}447$$건으로 $$+0.0002706$$이었고, 두 embryo prefix 모두 양수였습니다. 영상 단위로 학습, 보정, 평가를 분리한 이 결과를 근거로 후보를 채택했습니다. 이 정도의 작은 이득으로는 뚜렷한 Public 변화를 기대하기 어려웠습니다.

---

## 3. 검출 변경을 local에서 평가하지 못하던 시기
{: id="3-검출-변경을-로컬에서-평가하지-못하던-시기" }

7월 셋째 주에 마련돼 있던 local replay는 저장된 검출 결과 위에서 연결만 바꿀 수 있었습니다. node를 다시 추출하는 기능을 만들기 전까지는 detection map 변경을 Public 제출로 시험했습니다(5절).

### 3.1 두 번째 seed가 association에 미치는 영향
{: id="31-두-번째-시드는-association에서-도움이-되는가" }

2편은 독립된 seed로 학습한 두 번째 모델이, 두 모델을 함께 보정한 혼합에서 쓸 만한 정보를 더하느냐는 질문도 남겼습니다. 07-20부터 07-23까지 17번 제출하면서 association 경로의 혼합 규칙을 바꿔 봤습니다. logit 혼합, margin-adaptive 혼합, consensus 조건, basin search 모두 제출 기록상 $$0.905$$에서 $$0.908$$ 사이였습니다(제 실험 기록에는 그중 하나가 $$0.909$$로 적혀 있습니다). 제 로그에서 가장 강한 single-seed graph는 07-19/20 무렵 약 $$0.909$$였고, 이 시리즈에 나중의 동점 기준을 적용하면 이보다 나은 변형은 없었습니다. 가장 약한 것은 $$0.003$$-$$0.004$$ 낮았습니다. 고정된 점 집합 위의 edge 가중치 조정은 $$10^{-4}$$ 단위까지 재는 OOF 검증에 맡겼습니다. 2편이 끝난 $$0.902$$-$$0.903$$ 구간에서 이 $$0.909$$까지 오른 약 $$+0.006$$은 이 기간의 어느 실험 덕분인지 특정할 수 없습니다.

### 3.2 두 모델의 detection map을 결합한 효과
{: id="32-두-모델의-검출맵을-섞으면-달라질까" }

07-24에 질문을 edge에서 점으로 옮겼습니다. 후보 하나는 정렬한 두 모델의 **검출 logit map을 peak 추출 전에 평균**했고, ablation과 양쪽 bracket을 같은 날 함께 제출해 leaderboard의 답이 어느 변경에서 왔는지 가를 수 있게 했습니다.

| 후보 | 변경 | Public |
| --- | --- | ---: |
| peak 추출 전 detection map 평균 | 균형 잡힌 detection map, dual-seed association 유지 | 0.911 |
| **균형 detection map, primary만 쓰는 association** | **ablation** | 0.910 |
| primary 가중 detection map | primary seed 쪽으로 기운 가중치 | 0.909 |
| secondary 가중 detection map | 두 번째 seed 쪽으로 기운 가중치 | 0.907 |
{: #biohub-table-2 .biohub-table .biohub-records style="--c1: 40%; --c2: 42%; --c3: 18%; --table-min: 0; --label1: '후보'; --label2: '변경'; --label3: 'Public'" }

dual-seed association을 빼도 균형 detection map은 나중의 동점 기준으로 같은 점수였습니다. 이 비교에서는 association의 기여를 구분하지 못했습니다. 앞선 탐색과 함께 detection map을 더 시험할 이유는 됐지만, 작은 association 효과나 다른 조합에서의 가능성까지 제외하지는 못했습니다.

07-25에는 primary 쪽으로 조금 기운 detection map(secondary detection 가중치 $$0.5$$ 대신 $$0.475$$, threshold는 동일)이 $$0.912$$로 균형 detection map과 같은 점수를 받았고, 이후 OOF replay 대부분의 고정 기준이 되었습니다. detection threshold를 양쪽으로 움직인 probe도 양쪽 점수가 같아서, 해당 탐색은 멈췄습니다. 표시된 점수가 같다는 사실이 실제 반응도 정확히 평평하다는 뜻은 아닙니다.

### 3.3 Leaderboard 활용 방식과 제출 예산
{: id="33-리더보드를-이렇게-쓰면서-제출-예산은-어떻게-되었나" }

07-15에 제출 횟수를 정할 때는 OOF 검증을 통과한 후보만 제출할 생각이었습니다. 하지만 local에서 detection map을 평가할 방법이 없어 leaderboard 점수로 대신했습니다. operator를 바꿀 때마다 채택 기준은 확인하면서도 제출 횟수는 따로 관리하지 않았습니다. 결국 한도를 공식적으로 바꾸지도, 지키지도 못했습니다. 그달 채점된 제출은 $$109$$건이었습니다.

---

## 4. 메커니즘 검증: 네 번의 기각과 각각 틀린 지점

어떤 세포를 엉뚱한 부모 세포에 연결했다가 바로잡았다고 합시다. 이 연결이 채점 대상이고 최종 graph에도 그대로 남는다면, 다른 조건이 같을 때 점수가 올라야 합니다. 하지만 채점 대상이 아닌 연결을 고쳤거나 뒤 단계에서 다시 다른 부모를 골랐다면 어떨까요? 실제로 기각한 후보 아홉 개 중 네 개는 해당 단계의 지표가 나아졌는데도 최종 graph의 점수는 오르지 않았습니다.

### 4.1 Selector를 보정한 후보와 실제 적용한 후보의 차이
{: id="41-라벨이-있는-곳에서-보정한-선택-모델이-라벨이-없는-곳에서-작동했다" }

**주장.** leakage 없는 선택 모델이 label이 달린 사례에서 두 번째 seed의 부모가 더 나은 경우를 학습한다면, 선택 모델이 작동하는 곳마다 도움이 되어야 합니다. 이 dual-seed association 선택 모델은 모델 단계에서 엄격하게 out-of-fold였고, 그 위에서 다시 cross-fit했으며, label이 달린 group(세포 하나의 부모 후보 묶음) 가운데 이로운 $$177$$개와 해로운 $$43$$개로 보정했습니다. leakage audit에서도 문제가 없었습니다.

**replay 결과.** 선택 모델은 label이 있는 곳에서 보정했지만, 배포하면 대부분 label이 없는 곳에서 작동합니다.

$$
\pi_{\mathrm{cal}}
=\frac{249}{122{,}007}
=0.204\%,
\qquad
\pi_{\mathrm{dep}}
=\frac{15{,}062}{276{,}077}
=5.456\%,
\qquad
\frac{\pi_{\mathrm{dep}}}{\pi_{\mathrm{cal}}}
\approx 26.7 .
$$

정확한 replay에서 점수는 $$0.000068190$$ 줄었고, 영상 199편 중 $$112$$편이 나빠졌습니다. 사후에 고른 fold 부분집합 중 baseline을 넘는 것은 없었고, test 영상에는 fold 구분이 없어서 어느 것도 배포할 수 없었습니다. 공식 edge 집계를 true positive(TP) $$+16$$, false positive(FP) $$+26$$, FN $$-16$$만큼 움직이려고 선택 모델은 node $$3{,}001$$개와 원본 edge $$3{,}450$$개를 바꿨습니다. 채점 대상인 정답 annotation 골격은 선택 모델이 다시 쓰는 graph의 얇은 단면입니다.

**확인한 것.** 이 선택 모델의 점검에서는 학습 자료 중복이 발견되지 않았지만, 보정에 쓴 후보와 실제 수정한 후보의 분포가 크게 달랐습니다. 작동 비율의 차이는 그 불일치를 조사할 단서였습니다. 비율이 몇 배 다르면 어떤 규칙이든 기각해야 한다는 보편적 기준은 아닙니다. 여기서 C3가 나왔습니다. 규칙을 보정할 때 실제 적용할 후보 집단을 반영합니다.

### 4.2 부모 예측 정확도와 graph 점수의 차이
{: id="42-부모를-더-자주-맞혀도-그래프는-좋아지지-않았다" }

**주장.** held-out 영상에서 올바른 부모를 더 자주 고르는 모델은 더 좋은 graph를 복원해야 합니다. 나흘 사이에 두 모델로 이를 시험했습니다.

| 모델 | 구성 요소 지표 | 정확한 graph replay |
| --- | --- | --- |
| temporal-flow gate (motion 모델이 고른 부모로 바꿔 줌) | parent top-1 0.867186 → 0.879198 (+0.012012), outer fold 5개 모두 0 이상 | -0.0007833, 개선 63편 / 악화 132편 |
| higher-order parent matcher (부모 후보들을 함께 비교) | parent top-1 0.867589 → 0.883202 (+0.015613) | +0.000482, outer fold 하나 -0.000788, prefix 하나 -0.000280 |
{: #biohub-table-3 .biohub-table .biohub-records style="--c1: 29%; --c2: 38%; --c3: 33%; --table-min: 0; --label1: '모델'; --label2: '구성 요소 지표'; --label3: '정확한 graph replay'" }

**replay 결과.** temporal-flow gate는 평가 대상을 바꾸자 개선 폭의 부호가 뒤집혔습니다. parent top-1은 모든 fold에서 좋아졌는데, 최종 graph는 영상 세 편 중 두 편에서 나빠졌습니다. higher-order matcher는 합산 점수가 양수였지만 한 fold와 한 embryo의 gate를 넘지 못했습니다. 부모를 더 잘 고르는 것만으로 graph 성능 조건까지 충족되지는 않았습니다.

**메커니즘.** node의 부모가 바뀌면 연결된 component도 달라집니다. 그에 따라 short-component pruning으로 지우는 부분과 gap recovery로 잇는 부분이 바뀝니다. 부모 하나를 올바르게 바꾼 뒤에도, 올바른 edge 여러 개를 담은 component가 잘릴 수 있습니다. parent top-1에는 이 후속 효과가 반영되지 않습니다. temporal-flow gate는 node recall을 $$+0.001145$$ 올리면서 최종 점수를 낮췄습니다. short-track rescue에서도 본 현상이었습니다.

**기각 검증.** higher-order matcher는 fold gate와 prefix gate를 통과하지 못해 승격하지 않았습니다. 근거가 엇갈려서(합산은 양수, fold 하나와 prefix 하나는 음수) 변형 세 개를 이 기각의 sanity check(local 판단을 처음 보는 embryo에서 확인하는 Public 제출)로 제출했습니다. 넓게 적용한 두 변형은 6절에서 다룰 $$0.916$$ division 설정보다 $$0.004$$ 낮았고, 기각과 방향이 같았습니다.

이 두 실험을 바탕으로 C4를 정했습니다. 구성 요소를 비교할 때는 각 요소의 정확도와 함께 전체 pipeline을 다시 실행한 뒤의 graph 점수를 확인합니다.

{% include interactive/article-lab.html id="biohub-graph-stages" %}

### 4.3 분류 성능을 개선한 뒤 추가한 node의 품질
{: id="43-분류를-더-잘하는-모델이-더-나쁜-노드를-넣었다" }

**주장.** candidate-proposal 모델은 detector가 놓친 세포를 제안합니다. 이 모델의 두 버전 가운데 분류를 더 잘하는 쪽이 더 좋은 node를 넣어야 합니다. 미리 정해 둔 ensemble은 제가 가진 offline 지표 모두에서 single 모델보다 나았습니다. known-label AP가 $$0.9999984$$ 대 $$0.9999973$$, 고정 graph가 놓친 node의 회수율이 $$0.53075$$ 대 $$0.52633$$이었습니다.

**replay 결과.** 완성된 graph에 끼워 넣으면 single 모델이 더 나았습니다. single 모델은 수정 $$842$$건으로 $$+0.0000506$$, ensemble은 $$845$$건으로 $$+0.0000435$$였습니다. 둘 다 승격하지 않았습니다. 실행 한 번에 차이가 $$7\times10^{-6}$$이므로 이 순서는 법칙이 아니라 경고입니다. 분류 품질과 개입 효용은 서로 다른 목표이고, C4를 다른 쪽에서 확인한 결과입니다.

양쪽 모두 기존 조각과 이어지는 자리에만 node를 넣는 two-sided bridge 수정은 후보 triple $$1{,}354$$개에서 한 건도 나오지 않았습니다. 여러 frame에 걸친 검출 누락은 한 가지 설명이었습니다. 후보 생성이나 통과 조건이 엄격해서 아무 수정도 선택되지 않았을 가능성도 남았습니다.

---

## 5. 남은 점수가 어디 있는지에 대한 네 가지 주장과 기각

다음으로는 점수를 더 올릴 수 있는 네 가지 가설을 검증했습니다. embryo별 detection 가중치, division precision, optimizer의 objective, 여러 graph 가설을 함께 유지하는 방식입니다. 아홉 번째 기각인 세 번째 division seed는 6절에서 다룹니다.

**embryo별 detector 설정은 fold가 바뀌면 유지되지 않았습니다.** 가중치마다 점을 다시 추출하는 전체 OOF detection grid에서, secondary detection 가중치를 낮출수록 한 embryo는 좋아지고 다른 embryo는 나빠졌습니다. embryo별로 설정을 달리하는 router가 유망해 보였습니다. embryo마다 그 안에서 nested cross-fit을 하자 $$-0.0003550114$$로 기각되었고(reciprocal cross-fit $$-0.0003884963$$), embryo별 변화도 둘 다 음수였습니다. development fold는 한 embryo에서 $$0.40$$을 두 번, baseline을 두 번 골랐고, 다른 embryo에서는 정반대 양 끝값인 $$0.25$$와 $$0.70$$을 골랐습니다. 모델의 두 fold가 두 embryo prefix와 그대로 겹쳐서, embryo의 차이와 fold의 차이를 구분할 수 없습니다. subgroup 효과는 현상으로는 있었지만 규칙으로 삼을 만큼 안정적이지 않았습니다.

**분기가 많아도 정답과 일치하는 division은 드물었습니다.** 고정된 OOF graph에는 두 갈래 분기가 이미 $$12{,}794$$개 있었고, 학습 데이터 전체에 주석된 division은 $$151$$개입니다. 그런데 division TP는 $$4$$개, FP는 $$720$$개였습니다. 모자란 것은 분기가 아니라 매칭된 부모에서 깨끗하게 갈라지는 분기였습니다. 순위가 낮은 분기에서 약한 쪽 딸 edge를 잘라 내는 cross-fit validator는 division FP를 $$720$$에서 $$317$$로 줄이고 $$+0.000328$$을 얻었지만, edge TP $$197$$개를 잃었고 outer fold 네 개 중 두 개가 음수였습니다. 가중치 1인 edge recall을 내주고 가중치 10분의 1인 division precision을 샀습니다.

**optimizer가 고른 분기는 늘었지만 채점 결과는 같았습니다.** ILP에 hyperedge 변수를 추가했습니다. 이 변수는 두 딸 edge가 모두 선택될 때만 켜지도록 제약을 걸고, OOF division rank score만큼 보상을 주었습니다. 보상을 $$1.00$$에서 $$2.00$$으로 올리자 optimizer가 고른 완전한 분기 사건은 $$7$$개에서 최대 $$43$$개까지 늘었지만, 수정된 평가 지표의 division 집계는 모든 보상에서 정확히 TP $$5$$ / FP $$507$$ / FN $$146$$이었습니다.

```text
solver는 분기를 더 많이 골랐다.
그 뒤의 그래프 필터가 그 분기를 하나도 남기지 않았다.
이 파이프라인에서 무엇이 분열로 남는지는 solver 다음 단계에서 정해진다.
```

solver가 더 고른 분기가 후속 필터를 통과하지 못했으므로, 이 hyperedge 구성을 중단했습니다.

**후보를 합친 구성은 정해 둔 예산을 넘었습니다.** 07-28의 제 조사(6절)는 이 아이디어를 1순위로 꼽았습니다. graph 가설 여러 개를 함께 살려 두고 joint optimizer가 판정하게 하는 방식입니다. 이틀 뒤 미리 적어 둔 gate가 이를 멈췄습니다. 고정 graph, 다른 detection blend 다섯 개, proposal 모델을 합친 union은 전체 영상을 합쳐 계산한 node recall을 $$0.943001$$에서 $$0.965008$$로 올렸지만, 고정 graph가 놓친 node 가운데 $$38.61\%$$만 회수해 gate $$40\%$$에 못 미쳤고, frame당 새 점이 $$25.98$$개 필요해 gate $$6$$개를 크게 넘었습니다.

union으로 회수할 수 있는 정답 edge는 $$1{,}704$$개였지만, 고정 graph 밖 후보 $$649{,}702$$개 사이에 섞여 있었습니다. 정답과 node matching을 고정하면 올바른 edge 하나를 더할 때 TP는 1 늘고 FN은 1 줄어들므로 Jaccard 분모는 바뀌지 않습니다. 거짓 edge는 FP와 분모를 1씩 늘립니다. 후보들이 서로 간섭하지 않는다고 가정하면 추가 후보의 precision $$p$$가 $$J/(1+J)$$를 넘어야 기대 이득이 생깁니다. 당시 $$J=0.731046$$에서 손익분기 precision은 $$0.422315$$였습니다. 한 제안 출처 조합은 두 embryo와 네 fold에서 모두 이 값을 넘어 $$0.526814$$를 기록했습니다. 다만 node 수와 후속 graph 효과가 빠진 대용 지표이므로 전체 replay가 필요했습니다. 새 tracklet을 넣는 고정 규칙 세 개는 희소 edge 대용 지표에서 양수였고 node recall도 올렸지만, 공식 점수는 각각 $$-0.003536$$, $$-0.002364$$, $$-0.006235$$였습니다. 서로 다른 수정에서 대용 지표와 최종 graph의 부호가 갈리는 패턴이 반복됐습니다.

---

## 6. 오류 예산을 따라 division 쪽으로, 그리고 leaderboard에서 확인하기
{: id="6-오류-예산을-따라-분열-쪽으로-그리고-리더보드에서-확인하기" }

후보 대부분이 기각된 07-28, 점수를 더 올릴 여지를 조사하면서 영상 $$199$$편 전체에 대해 고정 graph의 오류 예산을 계산했습니다.

| 항목 | 값 |
| --- | ---: |
| 공식 점수 | 0.725553 |
| edge TP / FP / FN | 109,363 / 20,715 / 19,520 |
| node recall (영상별 평균) | 0.9477 |
| division TP / FP / FN | 4 / 720 / 147 |
{: #biohub-table-4 .biohub-table .biohub-numeric style="--c1: 50%; --c2: 50%; --table-min: 0; --label1: '항목'; --label2: '값'" }

edge FN 가운데 $$5{,}455$$개($$27.9\%$$)는 여전히 양 끝이 모두 매칭되지 않았습니다. division 항이 점수에 보태는 값은 다음과 같습니다.

$$
0.1\cdot J_{\mathrm{div}}
=0.1\cdot\frac{4}{4+720+147}
=0.00046
$$

평가 지표가 division 항에 배정한 가중치 $$0.1$$ 가운데 이만큼만 쓰이고 있었습니다. 계산 자원은 대부분 edge 항에 들어가고 있었으므로, division 쪽으로 방향을 돌렸습니다.

같은 날 strict-division rank ensemble이 모든 gate를 통과했습니다. 주장은 이렇습니다. 서로 다른 seed로 학습한 division 사건 모델 두 개는 순위를 매길 때 부분적으로 다른 실수를 하므로, 두 순위를 합치면 어느 한쪽만 쓸 때보다 진짜 division이 더 위로 올라와야 합니다. 두 모델은 같은 가중치의 고정 percentile 규칙으로 합쳤고, 순위 상위의 작은 비율(action fraction)만 고정 graph 뒤에 추가했습니다.

| 구성 | outer cross-fit 변화 | fold |
| --- | ---: | --- |
| seed A 단독 (single-seed 대조군) | +0.000661 | - |
| seed B 단독 | +0.000834 | - |
| **2-seed percentile ensemble** | +0.000949 | 네 fold 모두 양수, 모든 fold에서 같은 action fraction(0.016) |
| 3-seed ensemble | +0.000697 | action fraction 0.064 / 0.032 / 0.032 / 0.024 |
{: #biohub-table-5 .biohub-table .biohub-records style="--c1: 36%; --c2: 22%; --c3: 42%; --table-min: 0; --label1: '구성'; --label2: 'outer cross-fit 변화'; --label3: 'fold'" }

이 ensemble은 edge Jaccard를 조금 잃는 대신 division TP 9개를 되찾았습니다.

**Public 확인.** division ensemble과 단일 seed 대조군을 함께 제출했습니다. 둘 다 $$0.916$$으로, 이전 $$0.912$$ 구성보다 $$0.004$$ 높았습니다. division 단계 변경은 나중에 정한 동점 범위를 넘는 차이를 냈지만 두 모델을 섞은 효과는 구분되지 않았습니다. local 이득은 $$0.001$$ 미만이었고, 비슷한 크기의 local 이득을 낸 edge 수정은 Public 표시 점수를 바꾸지 못했습니다(7절). division 실험을 더 해 볼 단서는 됐지만, 이 한 쌍으로 local에서 얻은 개선 폭이 Public에서 얼마나 재현될지 추정할 수는 없었습니다. 데이터 분포와 graph 상호작용, edge 항 변화의 영향도 분리하지 못했습니다.

비교 기준을 바꿔 보면 차이가 더 분명합니다. 기존 구성 대비 ensemble의 점수 차이는 0.916 − 0.912 = 0.004입니다. 반면 단일 seed 대비 ensemble의 차이는 표시된 점수로 0.916 − 0.916 = 0.000입니다. 두 번째 비교에서만 seed를 하나 더 쓴 효과를 따질 수 있습니다.

**세 번째 seed**는 다양성이 있었고(승격된 두 모델과의 OOF 점수 상관 약 $$0.69$$, $$0.84$$) 단독으로도 양수였지만, 3-seed ensemble은 2-seed보다 낮았습니다. fold마다 action fraction을 세 가지로 다르게 골랐고, 그 폭은 거의 세 배였습니다. 이는 선택한 규칙의 안정성을 점검할 이유였습니다.

---

## 7. Optimizer 적용 전후의 수정 효과
{: id="7-수정을-어디에-적용하느냐-최적화기-앞인가-뒤인가" }

4절과 5절에서는 수정 뒤의 후처리가 결과를 뒤집는 사례가 있었습니다. optimizer 앞에 넣은 첫 temporal-flow 정책은 adjusted-edge에서 $$+0.000365$$를 얻었지만, 실제 division 하나가 잘못 예측한 division으로 바뀌었습니다. 가중치를 적용한 division 손실 $$-0.000153$$이 edge 이득의 $$42\%$$를 상쇄했습니다. 그래서 수정 효과가 **pipeline의 적용 위치**에 따라 달라지는지 시험했습니다. optimizer를 $$\Pi$$라고 쓰면 다음과 같습니다.

$$
\Delta S\!\left(\Pi\circ R\right)
\ne
\Delta S\!\left(R\circ \Pi\right).
$$

candidate-proposal 모델의 같은 가중치에서 나온 제안을 두 위치에 넣었습니다. 완성된 graph에 넣으면 $$+0.0000506$$, optimizer 전에 점 집합에 추가하면 frame당 $$0.50$$개 예산에서 $$+0.0006748$$로 약 $$13$$배였습니다. 다만 두 구성의 예산이 달라 위치만의 인과 효과는 아닙니다. 예산을 0으로 두었을 때 기준 graph가 재현되고 edge 확률의 최대 차이가 $$5.96\times10^{-8}$$였다는 점은 구현의 일관성을 확인합니다. 예산 차이까지 통제해 주지는 않습니다.

예산을 늘리자 합산 이득은 커졌지만, 모든 fold가 함께 좋아지지는 않았습니다.

| 예산(frame당 node) | 변화 | fold |
| ---: | ---: | --- |
| 0.10 | +0.0000776 | 두 개 음수 |
| 0.25 | +0.0002702 | 한 개 음수 |
| 0.50 | +0.0006748 | 네 개 모두 양수 (승격) |
| 0.75 | +0.0011047 | 네 개 모두 0 이상 |
| 1.00 | +0.0012498 | 한 fold가 -0.0006285 |
{: #biohub-table-6 .biohub-table .biohub-numeric style="--c1: 24%; --c2: 26%; --c3: 50%; --table-min: 0; --label1: '예산(frame당 node)'; --label2: '변화'; --label3: 'fold'" }

예산을 늘릴 때마다 전체 점수가 올랐지만, 일부 fold에서는 오히려 떨어졌습니다. 세 번째 division seed를 추가했을 때도 비슷한 결과가 나왔습니다.

다른 적용 위치 비교에서는 기준 graph도 달랐습니다. track-fragment matcher는 optimizer 뒤에서 edge 교체 $$3{,}224$$건으로 $$+0.0006325$$를 얻어 모든 gate를 통과했고, hidden test에서 안전하게 돌도록 만든 버전의 sanity check는 matcher를 더하기 전 설정과 같은 $$0.912$$였습니다. 동점이고, 실패는 보이지 않았습니다. 같은 matcher를 optimizer 앞으로 옮기자 outer cross-fit은 $$+0.0000178$$로 0과 구분되지 않았습니다(두 수치는 node recall이 약 6포인트 다른 기준 graph에서 잰 것이라 비율로 비교할 수 없습니다). 5절의 division hyperedge는 앞으로 옮겨도 효과가 없었습니다.

optimizer 전에 node를 넣으면 optimizer가 고를 수 있는 후보가 늘어납니다. 이 점이 해당 구성을 시험한 이유였습니다. 그러나 edge와 division 실험은 기준 graph, 예산, 후속 필터가 서로 달랐으므로, 어느 적용 위치가 보편적으로 낫다고 정리할 수는 없습니다.

---

## 8. 구조적 승인을 hidden test에서 확인하기: 점수 없는 제출 일곱 번

pre-solver activation(optimizer가 돌기 전에 제안된 점을 추가하는 것)은 7절의 local 구성 평가를 통과했습니다. 다음 질문은 어느 정도의 예산을 써야 처음 보는 embryo에서도 효과가 있느냐였습니다. 후보 다섯 개가 모두 점수를 받지 못했습니다. 처음 두 개는 hidden test 데이터에서 처리되지 않은 오류로 실패했고, 나머지 세 개는 실행은 끝났지만 점수가 나오지 않았습니다.

점검해 보니 hidden test 데이터에서만 실행 오류를 일으킬 수 있는 코드 경로가 다섯 개 있었습니다. 처음 보는 embryo prefix에서 발생한 key error부터, 마지막으로 검출된 node로 영상 길이를 추정하는 코드까지였고, 학습 영상의 사본인 공개 예시 영상에서는 하나도 드러나지 않았습니다. 다섯 개를 모두 고치고 예산 두 개를 다시 제출했지만 둘 다 이번에도 실행만 끝나고 점수는 나오지 않았습니다. 7월 말까지 점수 없는 제출이 일곱 번이었습니다.

고친 버전의 출력은 제가 볼 수 있는 모든 영상에서 유효했으므로, 실행 시간을 남은 가설로 보았습니다. 공개 예시 영상 4편만 돌려도 약 $$65$$분이 걸렸고, 그중 약 $$30$$분이 4-fold proposal 추론이었습니다. 이 비용은 hidden test 영상 수가 늘수록 커집니다(산술로 한 추정이고, 따로 떼어 잰 값은 아닙니다). 다음 배포에서는 proposal 추론을 영상당 모델 하나로 줄일 계획입니다.

```text
OOF 검증이 묻는 것: 이 정책이 held-out 데이터에서 더 나은가?
hidden test가 함께 묻는 것: 처음 보는 배아에서 나온, 몇 편인지 모르는 영상을
12시간 안에 끝까지 처리할 수 있는가?
두 번째 질문에는 거부권이 있다.
```

여기서 C6가 나왔습니다. 후보는 hidden test에서 제한 시간 안에 실행을 마쳐야 합니다.

---

## 9. 통과한 후보별로 달랐던 비교 기준
{: id="9-승인을-비교하기-전에-각각-무엇을-기준으로-잰-값인가" }

통과한 후보 네 개의 우열을 가리려면 공통 기준이 필요합니다. 7월 말에는 영상 $$199$$편으로 만든 local 기준 graph 일곱 개를 한 번도 서로 맞춰 보지 않은 채 동시에 쓰고 있었습니다. $$0.6006730$$, $$0.6529429$$, $$0.6996400$$, $$0.7255533$$, $$0.7347169$$, $$0.7395609$$, $$0.7405959$$이고, 영상별로 구한 node recall의 평균은 대략 $$0.880$$에서 $$0.948$$까지 퍼져 있습니다. 이만큼 떨어진 graph에서는 같은 수정이라도 분모가 다릅니다. 또 약한 graph일수록 고칠 망가진 구조가 많아서, 그 위에서 잰 수정이 더 유리할 수 있습니다. 그러나 모든 수정에 그런 방향이 보장되는 것은 아닙니다.

| 승격한 정책 | 측정한 변화 | 측정에 쓴 기준 graph |
| --- | ---: | ---: |
| edge replacement, nested 5-fold | +0.0002706 | 0.6529429 |
| track-fragment matcher, optimizer 뒤 | +0.0006325 | 0.6006730 |
| strict-division rank ensemble | +0.000949 | 0.7255533 |
| pre-solver candidate activation, frame당 0.50 | +0.0006748 | 0.7405959 |
{: #biohub-table-7 .biohub-table .biohub-records style="--c1: 48%; --c2: 24%; --c3: 28%; --table-min: 0; --label1: '승격한 정책'; --label2: '측정한 변화'; --label3: '측정에 쓴 기준 graph'" }

![승격한 정책 네 개를, 각각을 측정한 영상 199편 local 기준 graph 일곱 개 위에 표시한 그림]({{ site.baseurl }}/assets/img/posts/2026-07-31-biohub-working-note-3/fig-01-four-baselines.png)
_그림 1. 아래쪽 점은 영상 199편에서 각 기준 graph가 받은 점수입니다. 위쪽 점 옆의 숫자는 그 기준에서 정책을 적용했을 때의 점수 변화입니다. 기준이 다르므로 변화량만으로 네 정책의 우열을 가리기는 어렵습니다._

fragment matcher의 수치만 가장 약한 graph에서 쟀고, 데이터로는 정책 품질과 기준 graph 선택의 효과를 가를 수 없습니다. 여기서 C5가 나왔습니다. 절대 점수와 변화량을 보고할 때 모두 비교 대상을 명시해야 합니다. 기준 graph와 개입이 다른 변화량으로 정책의 우열을 매길 수는 없습니다.

backbone 예측은 두 embryo를 나눠 만들었습니다. 반면 위 정책들의 평가는 영상 단위로 나눴고, 각 fold에 두 embryo의 영상이 모두 들어 있었습니다. 실행 시간 기록도 부족해서 다음 비교에 필요한 시간을 잡기 어려웠습니다.

---

## 마무리

7월에 얻은 것은 구체적인 실패 원인이었습니다. 학습 자료를 나눈 selector도 보정에 쓴 후보와 다른 집단에 적용되면 실패할 수 있었습니다. 부모를 더 잘 골라도 pruning과 recovery를 거치며 점수가 내려갔습니다. 최종 제출과 다른 기준 graph에서 측정한 이득은 그 기준에 의존했습니다.

가장 큰 비교 문제는 아직 하나로 맞추지 못한 기준 graph 일곱 개였습니다. Public에서는 division 변경을 제한적으로 확인했지만, 점수가 없는 일곱 제출로는 node 삽입 후보의 hidden test 성능을 알 수 없었습니다. 다음 배포에서는 proposal 추론을 영상당 모델 하나로 줄일 계획이었습니다. local 이득끼리 비교하려면 공통 replay 기준도 필요했습니다.

<details markdown="1">
<summary>판단 기록, 기준의 변화, 남은 질문</summary>

아래 표는 당시의 결정이며, 선택 기준은 이후 검토까지 반영해 정리했습니다. 각 결론의 범위는 시험한 구성에 한정됩니다. 구성 하나의 실패로 모델 계열 전체를 기각하지는 않습니다.

## 10. 판단 기록

후보는 07-15에 적은 규칙으로 판정했습니다. 정확한 점수 변화가 baseline을 넘을 것, 두 embryo와 모든 outer fold에서 음수가 아닐 것, 수정 개수가 제한 안에 있을 것, 학습, 보정, 평가를 서로 겹치지 않는 영상에서 할 것. 채점된 제출 $$109$$건에서 leaderboard는 OOF 검증이 아직 물을 수 없던 질문, 무엇보다 어떤 점이 존재하느냐에 답했고, local 판정의 sanity check 역할도 했습니다.

| 판단 | 당시의 이유 | 결과 | 바뀐 것 |
| --- | --- | --- | --- |
| 07-15: 결과가 나오기 전에 gate와 예산을 적어 둠 | 결과에 맞춘 사후 기준을 피하기 위해 | 미리 정한 근거로 아홉 번 기각, 예산은 관리되지 않음 | C2 |
| 07-17: graph 처리 단계를 OOF에서 그대로 replay | 변경 전 held-out 성능 확인 | +0.052187, 양 끝이 모두 매칭되지 않은 edge FN 11,020개 | 계획의 방향을 어떤 점이 존재하느냐로 돌림 |
| 07-20~07-25: 2-seed와 detection map 질문을 leaderboard에 물음 | OOF 검증은 점 집합을 고정해 둠, 2편에서 2-seed 질문이 남아 있었음 | 혼합 0.905-0.909, detection map 평균 0.911, ablation 0.910 | detection map은 당분간 leaderboard로, edge 가중치 조정은 OOF 검증으로 |
| 선택 모델, flow 조건, parent matcher, proposal ensemble 기각 | 실행 전에 적어 둔 gate | 작동 비율 26.7×, 부호 반전, parent 지표 개선과 graph 성능의 불일치, probe 0.004 낮음 | C3, C4 |
| 07-28: division ensemble을 single-seed 대조군과 함께 제출 | division 쪽 첫 승인(+0.000949, fold 4/4), sanity check | 둘 다 0.916, +0.004 | 관찰: 이 division 구성의 Public 변화가 local 변화보다 컸음 |
| 07-30/31: pre-solver activation을 여러 예산으로 제출 | 가장 강한 구조적 결과, sanity check | 제출 일곱 번, 점수 없음 | C6 |
| 변화량마다 기준 graph를 함께 기록 | 기준 graph에 따라 달라지는 개선 폭 | 기준 graph 일곱 개, 승인 간 순위 불가 | C5 |
{: #biohub-table-8 .biohub-table .biohub-records style="--c1: 25%; --c2: 25%; --c3: 28%; --c4: 22%; --table-min: 36rem; --label1: '판단'; --label2: '당시의 이유'; --label3: '결과'; --label4: '바뀐 것'" }

### 이 기간이 끝났을 때의 선택 기준

| 조항 | 내용 | 도입 |
| --- | --- | --- |
| C1 | 학습, 보정, 평가의 의존 관계를 분리하고 graph 전체를 채점합니다. 영상만 나눠서는 embryo 간 독립성을 보장할 수 없습니다. | 2편 |
| C2 **(신규)** | 결과를 보기 전에 통과 기준을 정합니다. | 3편(07-15) |
| C3 **(신규)** | 규칙을 실제로 적용할 모집단에서 보정합니다. | 3편 |
| C4 **(신규)** | 구성 요소를 평가할 때는 자체 정확도보다 pipeline 전체를 재현해 만든 graph의 점수를 봅니다. | 3편 |
| C5 **(신규)** | 점수와 변화량 옆에 대조군을 기록합니다. 서로 다른 replay에서 얻은 변화량으로 우열을 가리지 않습니다. | 3편 |
| C6 **(신규)** | 후보는 hidden test에서 제한 시간 안에 실행을 마쳐야 합니다. | 3편 |
{: #biohub-table-9 .biohub-table .biohub-records style="--c1: 14%; --c2: 72%; --c3: 14%; --table-min: 0; --label1: '조항'; --label2: '내용'; --label3: '도입'" }

---

## 11. 이 기간에 확인된 것

### 확인된 사실

1. 결정론적 graph 처리 단계를 held-out 예측 위에서 그대로 replay하면 모델 원본 graph보다 $$+0.052187$$ 높습니다.
2. 남은 edge FN 중 상당수는 association만으로 고칠 수 없습니다. 약 $$25{,}150$$개 가운데 $$11{,}020$$개는 양 끝이 모두 매칭되지 않았습니다.
3. 엄격하게 out-of-fold인 선택 모델도 모집단 때문에 실패할 수 있습니다. 작동 비율이 보정 모집단에서는 $$0.204\%$$, 배포 모집단에서는 $$5.456\%$$였습니다.
4. 구성 요소 지표와 graph 점수는 다를 수 있습니다. parent top-1 개선 뒤에 한 번은 graph 점수가 내려갔고, 다른 한 번은 전체 이득이 있어도 한 fold와 한 embryo가 손실이었습니다.
5. 시험한 node 복원 구성 세 개는 node recall을 올리면서 공식 점수를 낮췄습니다.
6. 시험한 hyperedge 구성에서는 optimizer가 선택한 분기가 늘어도 후속 필터를 거친 division 집계는 바뀌지 않았습니다.
7. division 항은 거의 쓰이지 않고 있습니다. 가중치 $$0.1$$ 가운데 $$0.00046$$만 채웠고, graph에는 주석된 division $$151$$개에 비해 분기가 $$12{,}794$$개나 있었습니다.
8. 시험한 optimizer 전 구성은 후 구성보다 약 $$13$$배 큰 이득을 냈지만, 예산도 달라 적용 위치만의 효과로 볼 수 없습니다.
9. 모든 gate를 통과해도 leaderboard 점수를 받지 못할 수 있습니다. 제출 일곱 번에 점수가 한 번도 나오지 않았습니다.

### 근거는 있지만 아직 확정하지 못한 판단

1. 이 기간에는 detection map이 다음 탐색 대상으로 더 유망해 보였습니다.
2. leaderboard는 division 쪽 변화를 잡았지만, local에서 비슷한 크기로 승격한 edge 쪽 변경은 잡지 못했습니다. ensemble과 대조군이 둘 다 $$0.916$$이었고, fragment matcher($$+0.0006325$$)는 바탕 설정과 같은 점수였습니다.
3. 분류 품질과 개입 효용은 다릅니다. 근거는 실행 한 번과 $$7\times10^{-6}$$의 차이입니다.
4. 평균 변화량과 함께 fold별 설정의 안정성을 살펴볼 수 있습니다. 어느 선택 기준이 더 우수한지는 이 기간에 검증하지 못했습니다.
5. matching을 고정한 edge 추가 계산의 손익분기 precision은 $$p^{*}=0.422315$$였습니다. node와 graph 구조까지 바꾸는 수정에는 추가 효과를 반영해야 합니다.

### 열린 질문

1. 모델 학습과 정책 학습, 보정에서 평가 embryo를 모두 제외해도 이득이 남나요?
2. local 기준 graph 일곱 개를 하나의 replay 환경으로 맞출 수 있나요?
3. local 변화량과 leaderboard 변화량은 경로별로 어떤 관계인가요? 점 하나가 아니라 여러 개로 확인할 수 있나요?
4. 양 끝이 모두 매칭되지 않은 잔여 오류는 detector를 바꿔서 줄일 수 있기는 한가요?
5. 정책을 제안하기 전에 그 정책의 추론 예산을 숫자로 말할 수 있나요?

</details>

시리즈:

- [1편: Lineage Graph 학습과 평가 지표에 맞춘 후처리]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs-KR/)
- [2편: Public 점수가 멈췄을 때 - OOF 기반 오류 분석]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-2-OOF-Structural-Diagnostics-KR/)
- **3편: OOF 검증으로 걸러낸 후보들**
