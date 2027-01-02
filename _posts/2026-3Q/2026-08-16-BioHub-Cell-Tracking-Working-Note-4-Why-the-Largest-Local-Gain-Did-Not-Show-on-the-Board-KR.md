---
title: "BioHub Cell Tracking 작업 기록 4: Local 검증에서 놓친 세 가지 조건"
date: 2026-08-16 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, biohub, cell-tracking, hold-in-vs-embryo-out, leakage, lineage-reconstruction, microscopy, oof, retraction, transfer, working-note]
math: true
last_modified_at: 2026-09-23
pin: false
hide: false
published: true
image:
  path: /assets/img/posts/2026-08-16-biohub-working-note-4/cover.png
  alt: "BioHub Cell Tracking 작업 기록 4: Local 검증에서 놓친 세 가지 조건"
topic: biohub
lang: ko
translation_key: biohub-04
series: biohub
series_order: 4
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
- 영문판: [BioHub Cell Tracking Working Note 4: Three Gaps in Local Validation]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-4-Why-the-Largest-Local-Gain-Did-Not-Show-on-the-Board/)
- 후속 글: [BioHub Cell Tracking 작업 기록 5: Graph를 고정했을 때 검증할 수 없었던 것들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-5-A-Local-Optimum-Built-One-Step-at-a-Time-KR/)

</details>

<details markdown="1">
<summary>관련 공개 notebook</summary>

- [Biohub Cell Tracking: Data Model, EDA, Baseline](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-data-model-eda-baseline)
- [Biohub Cell Tracking: Learned Graph w Gap Recovery](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-learned-graph-w-gap-recovery)
- [Biohub Cell Tracking: Blend Preprocessings](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-blend-preprocessings)

</details>

> **시리즈 소개.** BioHub는 3D microscopy 영상에서 세포의 lineage graph를 복원하는 대회입니다. 학습용 label은 두 embryo에서 촬영한 영상 199편에 붙어 있습니다. Hidden test는 학습에 쓰지 않은 embryo로 구성하며, 그중 29%는 Public 점수에, 나머지 71%는 Private 점수에 반영합니다. 각 편은 당시 기록을 따르며 나중에 확인한 사실과 회고는 따로 표시했습니다.
{: .prompt-info }

> **나중에 확인한 내용 - 2026-09-23.** +0.0144와 +0.0313은 두 embryo의 영상이 섞인 policy fold에서 얻은 결과입니다. 이 사실을 명시한 시점은 9월 2일 점검 때였습니다. 3절의 fold 구성은 그때 확인한 내용이며, 8월에 평가 규약을 바꾼 시점과는 구분해야 합니다. 9월 5-6일에 정한 기준에 따라 Public 점수 차이가 ±0.002 이내면 동점으로 보고, 약 0.003 이상이면 원인을 조사했습니다.
{: .prompt-info }

7월에는 기준 graph 일곱 개를 하나로 통일하지 못했습니다. 8월에는 local 검증에서 세 가지 문제가 드러났습니다. 역방향 association을 적용한 제출은 예상 점수 $$0.918$$에 못 미치는 $$0.913$$을 받았습니다. 다른 조합을 검증할 때는 모든 fold에 두 embryo의 영상이 섞여 있었습니다. Detector를 진단할 때는 제출 모델이 이미 학습한 영상을 사용했습니다. 다만 혼합 fold나 hold-in 진단만으로는 첫 제출의 Public 점수가 예상보다 낮았던 이유를 설명할 수 없었습니다.

이후에는 완성된 pipeline을 같은 조건에서 비교하고, 처음 보는 embryo를 대상으로 하는 test 조건에 맞춰 검증용 embryo의 영상을 모두 학습에서 빼기로 했습니다. 진단에 쓴 모델의 학습 이력도 확인해야 했습니다. 8월 초에 제출한 28건은 Public 점수를 판단에 활용하는 기준을 강화하기 전의 기록입니다.

---

## 0. local 수치가 재는 것과 Public을 읽는 방법
{: id="0-로컬-수치가-재는-것과-public을-읽는-방법" }

Local 평가 수치는 거의 모두 **research replay**에서 나옵니다. 학습 영상 199편을 예측하되, 각 영상에는 다른 embryo의 영상으로 학습한 fold 모델을 적용합니다. 이어서 graph 구성 과정 전체를 다시 돌린 다음, 7월에 수정된 공식 평가 지표로 채점합니다. 검출, association backbone의 학습은 embryo별로 나눴으며, 여기서는 이 분할을 **embryo-out**이라고 부릅니다. 3절에서는 그 분할과 후속 policy fold, gating 모델의 학습을 구분합니다. **movie-out**은 영상만 나누므로 같은 embryo의 다른 영상이 학습에 들어갑니다.

replay의 기준 점수는 $$0.74$$ 부근이고, 199편 전체로 학습한 제출 pipeline은 Public에서 $$0.9$$ 부근입니다. 3편의 기준 graph 일곱 개($$0.60$$~$$0.74$$)도 아직 하나로 정리되지 않았으므로, 비교는 한 환경 안의 변화량으로만 하고 환경이 다른 점수끼리 수준을 비교하지 않습니다.

**연결 score map**은 연속한 두 frame의 세포 사이에 놓일 수 있는 후보 edge마다 점수를 매깁니다. **분기(fork)**는 다음 frame의 후속 node가 두 개인 예측 세포이고, 채점기는 추가적인 matching, 구조 조건을 적용해 실제 division 또는 잘못 예측한 division으로 셀지를 정합니다. **분열 단계(division stage)**는 track이 어디서 두 딸세포로 갈라지는지 정하는 학습 모델로, 점수에서 가중치 $$0.1$$을 받는 division 항에 반영됩니다. **action budget**은 이 단계가 추가할 수 있는 division의 수나 비율을 제한합니다. 아래의 소수 값은 비율로 정한 action budget입니다.

08-01 시점의 기준 제출본은 정방향 association graph에 학습된 division 단계를 붙인 버전이었고, Public 점수는 $$0.916$$이었습니다. Public은 소수 셋째 자리까지 표시합니다. 이 회고에서는 9월에 도입한 판단 규칙을 적용해 $$\pm 0.002$$ 이내를 동점으로 봅니다. 이 범위는 표시 단위보다 넓으며, 통계적 동등성을 뜻하지 않습니다.

---

## 1. Public을 division 단계에 먼저 쓴 이유
{: id="1-public을-분열-단계에-먼저-쓴-이유" }

7월의 division ensemble은 local에서 $$+0.000949$$, Public에서 $$+0.004$$였습니다. 이를 근거로 division 단계의 비교를 더 해 보기로 했습니다. 다만 local 이득을 Public 이득으로 환산할 수 있는 결과는 아니었습니다. 8월 초에는 division 적용량과 두 모델의 가중치, 구성 방식을 바꿔 제출했습니다. 아래의 대조군 비교는 그 제출들이 무엇을 구분할 수 있었는지 보여 줍니다.

8월 첫 닷새 동안 제출은 28건이었습니다. 08-01(KST)에 낸 3건은 점수를 받지 못했고(6.1절), 25건은 portfolio 다섯 개로 나눠 냈습니다. 넷은 division 단계를 살폈고, 08-03의 하나는 처음부터 sanity check(local 판단을 처음 보는 embryo에서 확인하는 Public 제출)로 설계한 실험이었습니다(2절). 남은 11일 동안은 2건만 냈습니다.

| 날짜(UTC) | portfolio | Public |
| --- | --- | ---: |
| 08-01, 08-02 | division 단계 주변 변형, 구성 10개 | 0.910 ~ 0.916 |
| 08-03 | 연결 score map 대 division 단계, 구성 5개 | 0.917 / 0.913 / 0.912 / 0.919 / 0.920 |
| 08-04 | division 수정 개수 상한, 구성 5개 | 0.920 / 0.919 / 0.910 / 0.919 / 0.919 |
| 08-05 | division 순위 점수의 가중치와 구조 변경 구성 3개 | 0.921 / 0.918 / 0.920 / 0.919 / 0.919 |
{: #biohub-table-1 .biohub-table .biohub-records style="--c1: 20%; --c2: 38%; --c3: 42%; --table-min: 0; --label1: '날짜(UTC)'; --label2: '포트폴리오'; --label3: 'Public'" }

08-01과 08-02의 구성 중 기준 제출본보다 높게 나온 것은 없었고, 셋은 0.005~0.006 낮았습니다. 08-04에는 적용량을 가장 작게 잡은 구성이 $$0.910$$으로 떨어졌고, 나머지는 동점이었습니다. 08-05의 다섯 점수는 모두 직전 최고점 0.920과 비교하면 동점이었습니다. 그중 두 division 모델의 가중치를 조정한 $$0.921$$ 구성이, 미리 적어 둔 sweep에서 local 점수가 근소하게 앞서 새 기준 제출본이 됐습니다.

조건을 맞춘 비교에서는 division 단계를 더했을 때의 변화가 주변 설정을 바꿨을 때보다 컸습니다. 08-10에는 C9을 정했습니다. 후보는 fold-pure OOF 근거로 고르고, Public에서는 조건을 맞춘 후보를 미리 적어 둔 기대치와 비교합니다. 당시 규약의 표현대로, Public은 target-domain feedback이지 parameter optimizer가 아니었습니다.

---

## 2. 기대에 못 미친 역방향 association
{: id="2-역방향-association-제출은-기대치에-못-미쳤다" }

### 2.1 시간 역방향의 연결 점수도 함께 쓰기

association 모델은 후보 edge마다 한 세포에서 다음 frame의 후속 세포 쪽으로 정방향 점수를 매깁니다. 같은 네트워크로 역방향 점수도 낼 수 있습니다. 가설은 graph를 만들기 전에 두 방향의 점수를 조화 평균으로 합치면 한쪽 방향에서만 지지받는 edge가 불이익을 받는다는 것이었습니다. 199편 exact replay 전에 합성 방식 후보 네 개를 정해 뒀고, 네 개 모두 점수를 올렸습니다($$+0.0033659$$~$$+0.0073273$$). 아래 표는 label이 있는 영상에서 고른 네 후보 중 최고값입니다. 역방향 가중치 $$0.20$$의 조화 평균 합성으로, 16편 probe에서도 가장 강했습니다. 비교 대상은 학습된 division 단계가 없는 정방향 pipeline입니다.

| 항목 | 정방향 기준 | 조화 평균 역방향 합성 | 변화량 |
| --- | ---: | ---: | ---: |
| 공식 점수(수정판) | 0.7401015 | 0.7474288 | +0.0073273 |
| adjusted edge Jaccard | - | - | +0.0073683 |
| node recall | - | - | +0.0172533 |
| division Jaccard | - | - | -0.0004099 |
{: #biohub-table-2 .biohub-table .biohub-numeric style="--c1: 34%; --c2: 22%; --c3: 22%; --c4: 22%; --table-min: 36rem; --label1: '항목'; --label2: '정방향 기준'; --label3: '조화 평균 역방향 합성'; --label4: '변화량'" }

영상 119편이 좋아지고 80편이 나빠졌습니다. 두 embryo 모두 올랐고, 71편짜리 embryo는 $$+0.0194505$$, 128편짜리 embryo는 $$+0.0057244$$였습니다.

Edge 점수가 올랐으니 정방향 점수만 쓰던 자리에 두 방향의 점수를 합친 score map을 쓰면 될 것 같습니다. 그런데 한 세포를 다음 frame의 두 후보 중 어느 쪽에 연결하든 점수가 높으면 graph를 만들 때 두 연결이 다 남을 수 있습니다. 어느 쪽이 같은 세포인지 판단하기 어려웠을 뿐인데 최종 graph에는 세포가 둘로 분열했다고 기록되는 겁니다.

그래서 새 score map만 적용하는 안은 채택하지 않았습니다. 잘못된 분기는 $$24$$개 늘었는데($$563 \to 587$$) 실제 분열을 맞힌 건수는 그대로였습니다.

처음에는 graph를 완성한 다음 잘못된 분기만 골라 빼려고 했습니다. 하지만 역방향 점수를 반영한 graph에서 분기를 걸러 내자 division Jaccard가 0이 됐습니다. 이전 graph에서 어떤 연결을 고칠지 미리 정해 둔 것도 별 도움이 되지 않았습니다. graph가 바뀌면서 저장해 둔 수정안 $$999$$개 중 $$29$$개만 쓸 수 있었습니다.

다음 실험에서는 분기마다 가장 유력한 연결 하나만 남겼습니다. 두 번째 딸세포와의 연결은 3편의 division event 모델이 분열로 판단했을 때만 추가했습니다. 그 결과 division false positive는 $$587$$개에서 $$67$$개로 줄었고, edge 점수 상승분의 $$99.30\%$$를 유지했습니다.

이 조합은 정방향 기준보다 점수가 $$+0.0106431$$ 높아 채택했습니다. 연결 score map을 바꿔 $$+0.0073273$$, 분기를 추가하는 division 단계로 $$+0.0010142$$를 얻었습니다. 수정 횟수의 상한을 높이고 기존 분기를 교체하는 방식으로 바꾸자 약 $$+0.0023$$이 더 올랐습니다.

### 2.2 08-03의 sanity check

08-03에는 연결 score map을 바꾸면서 얻은 local 이득이 처음 보는 embryo에서도 유지되는지 확인했습니다. 각 score map에 대해 division 단계를 켠 경우와 끈 경우를 비교했습니다. 세 구성에는 기대치를 미리 적어 뒀습니다. 역방향 연결 score map 단독의 기대치는 $$0.918$$(구간 $$0.914$$~$$0.921$$)이었고, 결과가 이 구간보다 낮으면 고정한 배포 구성은 기각하되 이 계열에 대한 replay 근거는 기각하지 않기로 했습니다.

| 구성 | 연결 score map | 학습된 division 단계 | 기대치 | Public |
| --- | --- | --- | ---: | ---: |
| 정방향 대조군(7월) | 정방향 | 없음 | - | 0.912 |
| 기준 제출본 | 정방향 | 추가 방식 | - | 0.916 |
| 역방향 연결 score map 단독 | 역방향, 조화 평균 | 없음 | 0.918 | 0.913 |
| 선형 합성 단독 | 역방향, 선형 | 없음 | 0.917 | 0.912 |
| 역방향 연결 score map + division 단계 | 역방향, 조화 평균 | 추가 방식, 적용량 0.012 | 0.920 | 0.917 |
| 분기 접기 | 역방향, 조화 평균 | 분기 대체 방식, 적용량 0.024 | - | 0.919 |
| 분기 접기, 작은 적용량 | 역방향, 조화 평균 | 분기 대체 방식, 적용량 0.012 | - | 0.920 |
{: #biohub-table-3 .biohub-table .biohub-records style="--c1: 25%; --c2: 23%; --c3: 28%; --c4: 12%; --c5: 12%; --table-min: 44rem; --label1: '구성'; --label2: '연결 score map'; --label3: '학습된 division 단계'; --label4: '기대치'; --label5: 'Public'" }

세 구성의 실제 점수는 예상보다 0.003~0.005씩 낮았습니다. 역방향 연결 score map은 단독으로 약 0.006을 더할 것으로 예상했지만, 어느 pipeline에서든 0.001을 더했습니다. division 단계는 어느 연결 score map에서든 0.004를 더했고, replay에서 추정한 개선 폭은 0.001 정도였습니다. 같은 $$0.012$$ 적용량에서 division 단계를 분기 대체 방식으로 바꾸자 $$0.917$$이 $$0.920$$이 됐는데, 나중에 정한 Public 조사 기준에 걸친 차이입니다. 적용량을 두 배로 늘리면 $$0.919$$로 동점이었습니다.

![08-03 portfolio 구성 네 개의 Public 점수: division 단계를 붙이면 두 연결 score map 모두 0.004 올랐고, 역방향 연결 score map으로 바꾸면 0.001 움직였다]({{ site.baseurl }}/assets/img/posts/2026-08-16-biohub-working-note-4/fig-01-board-read-division.png)
_그림 1. 08-03에 비교한 네 구성의 Public 점수입니다. Division 단계를 더하자 두 연결 score map 모두 $$0.004$$ 올랐습니다. 반면 역방향 score map으로 바꿨을 때는 두 pipeline 모두 변화 폭이 $$0.001$$에 그쳤습니다. 9월 기준을 소급해 적용하면 동점입니다. Local 평가에서는 이득 대부분이 연결 score map에서 나왔습니다._

### 2.3 비교에서 확인한 것

이 비교에서는 역방향 association으로 바꾸는 것보다 division 단계를 추가했을 때 전체 점수가 더 많이 올랐습니다. Public 점수에는 edge와 division 항이 함께 들어가므로, 어느 항에서 그 차이가 생겼는지는 구분할 수 없었습니다.

local association 이득은 node recall이 약 $$0.90$$인 fold 모델의 graph에 의존했을 가능성이 있습니다. 두 embryo를 모두 학습한 제출 모델에는 같은 종류의 오류가 적어, 고칠 여지도 작았을 수 있습니다. 당시에는 가설로 남았습니다. 다음 절의 혼합 fold 문제는 이 비교와 다른 조합에서 나온 결과입니다.

### 2.4 합산 점수보다 edge 이득의 보존율을 우선한 기준
{: id="24-합산-점수보다-간선-이득의-보존율을-우선한-기준" }

08-04에는 joint association 모델 위에 분기 대체 방식 division 단계를 얹은 비슷한 조합이 199편에서 $$+0.010205$$를 기록했습니다. 하지만 실험 전에 정해 둔 채택 기준은 통과하지 못했습니다. 분기를 접으면 edge가 지워지므로, 합친 graph는 association 단계의 adjusted-edge 이득을 $$95\%$$ 이상 유지해야 했는데 $$91.82\%$$만 유지했습니다. 전체 점수가 얼마나 올랐는지가 아니라 한 항에서 얻은 이득을 얼마나 유지했는지로 판단하다 보니 총점이 오른 조합을 탈락시킨 겁니다. 3편에서 구성 요소에 대해 세운 조항 C4가 제가 만든 gate에도 적용된 경우입니다.

---

## 3. 두 embryo의 영상이 섞인 fold에서 얻은 개선 폭
{: id="3-별도-조합의-큰-수치는-두-배아가-섞인-폴드에서-나왔다" }

이 2주 동안 local 점수가 가장 많이 오른 실험은 다른 replay에서 나왔습니다. 이 구성은 Public에 제출하지 않았습니다. 개선 폭을 해석하려면 먼저 각 fold에 어느 embryo의 영상이 들어갔는지 확인해야 합니다.

### 3.1 08-05의 첫 경고

08-05의 오류 분석(4.1절)에서, label 없이 영상의 node 수를 예측하는 회귀 모델은 영상 단위 random 5-fold CV에서 $$R^2 = 0.471$$이었고, embryo 하나를 통째로 빼자 $$R^2$$가 $$0.125$$와 $$-0.269$$였습니다. 점검 기록은 이 차이를 within-embryo leakage라고 부르고 이렇게 결론지었습니다.

```text
이 대회에서 영상 단위로 섞은 random fold는 쓸 수 있는 검증 방식이 아니다.
```

### 3.2 이 기간의 가장 큰 local 수치
{: id="32-이-기간의-가장-큰-로컬-수치" }

08-06에는 여러 계열을 섞은 조합이 199편 exact replay를 마쳤습니다. 2-seed association anchor에 joint lineage-action 모델, 보조 center detector, appearance 특징을 섞고, 보조 모델들이 얼마나 개입할지는 authority weight $$a$$ 하나로 조절하는 구성입니다. $$a = 0.20$$에서 association 단계는 baseline $$0.7405959$$보다 $$+0.014446$$ 높았습니다. 위에 분기 대체 방식 division 단계를 얹고 sweep하면, 코드에서 막아 둔 최댓값인 $$a = 0.50$$에서 $$+0.031335$$, opt-in 플래그를 켠 $$a = 1.00$$에서는 $$+0.034692$$까지 올라갔습니다. 모든 조합이 모든 gate를 통과했고, outer fold 네 개와 두 embryo가 전부 양수였습니다. $$a = 0.20$$에서 71편짜리 embryo는 $$+0.018084$$, 128편짜리 embryo는 $$+0.013709$$ 올랐습니다.

이전 계열들에서 약한 쪽이던 71편짜리 embryo가 이번에는 더 강한 쪽이었고, 08-06에는 이를 믿을 만한 근거로 보고 이렇게 적었습니다. "학습 데이터와 테스트 데이터는 배아가 겹치지 않으므로, 한 배아에 기대지 않게 된 계열은 일반화의 근거로서 더 나쁜 게 아니라 더 좋다." 나흘 뒤 계획 문서는 이 조합을 측정된 이득으로 인용했고, 그 크기만큼 association 목표치를 잡았습니다.

### 3.3 실제 fold의 구성
{: id="33-실제-폴드의-구성" }

두 embryo의 모든 영상을 각각 $$D_A$$, $$D_B$$라고 합시다. 2-fold embryo-out은 $$D_A$$로 학습해 $$D_B$$를 평가한 뒤 두 역할을 바꿉니다. 일반적으로는 각 fold에서 학습과 평가에 등장하는 embryo 집합이 겹치지 않아야 합니다.

$$
\operatorname{embryos}(D_{\mathrm{train},k})
\cap \operatorname{embryos}(D_{\mathrm{eval},k})=\varnothing.
$$

평가 fold가 한 embryo의 일부 영상만 담는 것으로는 부족합니다. 같은 embryo의 다른 영상이 학습에 남아 있으면 처음 보는 embryo를 평가하는 조건이 아닙니다. 아래 식에서 $$D^{(p)}$$는 embryo $$p$$의 전체 영상을 뜻합니다.

$$+0.0144$$와 $$+0.0313$$은 다음처럼 prefix별 균형을 맞춘 policy fold에서 나온 결과입니다.

$$
D=\bigsqcup_k D_k,
\qquad
\forall k,\,p:\quad
\left|D_k\cap D^{(p)}\right|\approx\frac{\left|D^{(p)}\right|}{4}.
$$

모든 fold에 두 embryo의 영상이 섞였습니다. 이렇게 영상 단위로 분리한 검증(movie-out)으로는 처음 보는 embryo에서의 성능을 추정할 수 없습니다.

예를 들어 영상이 128편인 embryo에서 각 fold로 32편씩 보냈다고 합시다. 한 fold의 32편을 평가할 때 같은 embryo의 나머지 96편은 학습에 남습니다. 평가 영상 자체를 처음 보더라도 그 영상이 나온 embryo는 이미 본 셈입니다.

![prefix별로 균형을 맞춰 fold마다 두 embryo가 모두 들어 있는 4-fold와, embryo 하나씩을 빼는 embryo-out 2-fold를 비교한 모식도]({{ site.baseurl }}/assets/img/posts/2026-08-16-biohub-working-note-4/fig-03-fold-construction.png)
_그림 2. 이 기간에 가장 크게 개선된 4-fold replay에서는 각 fold에 두 embryo의 영상이 고르게 섞였습니다. 08-10에 확정한 평가 규약에서는 fold마다 embryo 하나의 영상을 전부 학습에서 제외합니다._

각 policy fold는 평가할 embryo의 다른 영상으로 학습했습니다. 두 prefix의 비율을 맞춰도 처음 보는 embryo에 대한 평가가 되지는 않습니다. 8월 6일의 설명은 backbone의 embryo-out 조건을 정책 분할까지 확인하지 않은 채 전체 조합에 적용한 셈이었습니다.

{% include interactive/article-lab.html id="biohub-folds" preset="embryo" %}

### 3.4 08-10 점검에서 확인한 leakage
{: id="34-08-10-점검과-거기서-찾은-누수" }

08-10에는 평가 프로토콜 전체를 점검했습니다. OOF라는 성질은 threshold, gate, 적용량 설정까지 포함한 조합 전체가 갖춰야 한다는 원칙에서 출발했습니다. 점검 결과 leakage가 확인됐습니다. 배포에 쓰던 gating 모델은 199편을 영상 단위 5-fold로 다시 나눠, 평가 embryo의 다른 영상으로 학습했습니다. pre-solver activation의 threshold와 적용량 설정은 두 embryo의 label을 모두 보면서 골랐습니다. lockbox는 문서에만 있었습니다. 이 점검으로 embryo-disjoint 2-fold 평가 규약을 고정했습니다. 개발용 영상 177편과, 한 번만 여는 lockbox 22편입니다.

새 기준을 적용하면서 4-fold 결과는 후보 선택의 근거에서 제외했습니다. 당시 문구는 “해당 실험의 기록으로는 유효하지만, 이 규약 아래에서는 근거가 아니다”였습니다. 8월 12일에는 과거 4-fold checkpoint에 embryo prefix가 섞였다고 기록했습니다.

### 3.5 embryo-disjoint 규약으로 다시 돌린 결과

08-12에는 multi-frame parent-or-null 계열을 새 규약 아래에서 다시 학습하고 replay했습니다. 다섯 frame 안에서 각 세포의 부모를 고르거나 부모가 없다고 판단하는 모델이고, 비교 기준은 177편 anchor($$0.7428367161$$)였습니다. 이 계열은 prefix별 균형 4-fold에서 $$+0.0133995$$를 냈고, 모든 fold와 두 embryo에서 양수였습니다. parent top-1은 올바른 부모를 받은 세포의 비율입니다.

| 구성 (embryo-disjoint 규약) | adjusted-edge 변화량 | 구성 요소 지표 |
| --- | ---: | --- |
| multi-frame parent-or-null | +0.0001347503 | parent top-1 +0.0101 |
| 2단계: parent-or-null을 먼저 판단한 뒤 부모 선택 | +0.0004766233 | parent top-1 -0.156 |
{: #biohub-table-4 .biohub-table .biohub-records style="--c1: 44%; --c2: 28%; --c3: 28%; --table-min: 0; --label1: '구성 (embryo-disjoint 규약)'; --label2: 'adjusted-edge 변화량'; --label3: '구성 요소 지표'" }

숫자는 100분의 1 정도로 줄었지만, 재실행에서 바뀐 것은 fold만이 아니었습니다. division guard를 켜고 돌려 division 변화량이 정확히 0이었고, $$+0.0133995$$는 guard 없이 나온 값으로 edge를 얻는 대신 division에서 $$-0.0046489$$를 잃었습니다. 예전 fold에서도 exact topology guard를 켜자 영상 11편에서 guard 없이 $$+0.0163060$$이던 값이 $$-0.0004684$$로 바뀌었습니다. 가망이 없어 중간에 멈춘 부분 실행이었습니다. 영상 수가 199편에서 177편으로 줄고 seed와 anchor도 달라졌으니, 이 두 결과로는 fold 때문에 얼마나 부풀었는지 잴 수 없습니다. fold가 문제라는 판단은 fold의 구성에 근거합니다. 두 구성 모두 gate를 통과하지 못해 이 구성의 후속 작업을 멈췄습니다.

$$+0.0144$$와 $$+0.0313$$ 조합은 새 규약으로 다시 평가하지 않았습니다. 따라서 두 embryo의 영상이 섞인 fold에서 얻은 과거 측정값으로만 남겨야 합니다. embryo를 통째로 제외했을 때의 효과는 아직 알 수 없었습니다.

### 3.6 Leakage가 있는 fold에서 얻은 결과의 한계
{: id="36-누수이-있는-폴드의-숫자가-남기는-문제" }

개선 폭을 과대평가하면 그다음 실험에도 영향이 이어집니다. 검증 조건이 정리되지 않은 수치를 “측정된 값”으로 부르고 다음 목표로 삼으면서, 그 숫자가 탐색 방향을 정했습니다. C7은 빠진 조건을 명시했습니다. 평가할 embryo는 모든 학습 단계에서 제외해야 합니다.

---

## 4. 학습에 쓴 영상으로 detector를 평가한 문제
{: id="4-검출-진단에-학습한-예시-영상을-사용했다" }

다음 실험을 정하려면 어느 단계에서 점수를 잃는지 알아야 합니다. detector가 찾지 못한 세포일 수도 있고, 찾은 세포들 사이의 연결일 수도 있습니다. 한 주 사이에 서로 다른 영상에서 잰 두 측정이 정반대 방향을 가리켰습니다.

### 4.1 Embryo-out replay에서 놓친 세포의 위치
{: id="41-embryo-out-replay에서-놓친-세포는-어디에-있었나" }

08-05에 199편 replay baseline을 대상으로 한 오류 해부에서 node recall은 $$0.8983$$이었습니다. label이 달린 세포 $$133{,}318$$개 중 $$119{,}759$$개가 $$7\,\mu\mathrm{m}$$ gate 안에서 예측 node와 매칭됐습니다. gate는 채점기가 예측과 정답을 짝짓는 반경입니다. 놓친 $$13{,}559$$개는 이렇게 나뉩니다.

| 구분 | 개수 | 비율 |
| --- | ---: | ---: |
| gate 안에 예측 node가 하나도 없음 | 13,457 | 99.25% |
| gate 안에 node가 있지만 할당 경쟁에서 밀림 | 102 | 0.75% |
{: #biohub-table-5 .biohub-table .biohub-numeric style="--c1: 64%; --c2: 18%; --c3: 18%; --table-min: 0; --label1: '구분'; --label2: '개수'; --label3: '비율'" }

거리를 살펴보니 matching 오류만으로는 누락을 설명하기 어려웠습니다. 정답과 짝을 이룬 예측 node는 정답 위치에서 중앙값 $$2.24\,\mu\mathrm{m}$$ 떨어져 있지만, 놓친 세포에서 가장 가까운 예측 node까지는 중앙값 $$9.60\,\mu\mathrm{m}$$입니다. 같은 frame에서 주석이 달린 세포끼리만 최근접 거리를 구하면 중앙값은 $$24.99\,\mu\mathrm{m}$$였습니다. 주석이 없는 이웃은 이 계산에서 빠집니다. 이 중앙값들만으로 가까운 node가 다른 세포인지, 놓친 세포를 멀리 검출한 것인지는 알 수 없습니다. 개별 matching을 살펴야 합니다.

![한 축 위에 놓은 중앙값 거리: 찾은 세포와 node 2.24 µm, gate 7 µm, 놓친 세포와 가장 가까운 node 9.60 µm, 주석이 있는 세포 간격 24.99 µm]({{ site.baseurl }}/assets/img/posts/2026-08-16-biohub-working-note-4/fig-02-missed-cell-distances.png)
_그림 3. 08-05에 replay baseline의 오류를 분석했습니다. 놓친 세포와 가장 가까운 예측 node 사이의 거리는 $$7\,\mu\mathrm{m}$$ gate를 벗어났고, 중앙값은 $$9.60\,\mu\mathrm{m}$$였습니다. 거리만으로는 이 node가 어느 세포인지 알 수 없습니다._

또 다른 설명은 세포가 빽빽한 곳에서 주로 놓친다는 것이었습니다. 주석이 달린 세포 사이의 거리가 가장 짧은 구간에서는 놓치는 비율이 $$23.0\%$$지만, 거기서 놓친 세포는 $$339$$개로 전체의 $$2.5\%$$에 그칩니다. 주석이 드문 만큼 이 결과만으로 실제 세포의 밀집도가 미치는 영향을 배제하기 어렵습니다. 대부분의 놓친 세포에는 matching 반경 안의 예측점이 없었습니다. edge만 다시 배정해서는 없는 matching 끝점을 만들 수 없습니다. 3편의 '어떤 점이 존재하는가'라는 질문에 숫자가 붙었습니다.

### 4.2 "검출은 병목이 아니다"와 그 철회

08-07에는 제출 pipeline 점수 중 얼마가 검출에 막혀 있는지 association oracle로 쟀습니다. 예측 node는 그대로 두고, edge만 공식 매처로 투영한 정답 topology로 바꿔 다시 채점합니다. 그래도 복원할 수 없는 edge는 적어도 한쪽 끝점이 검출되지 않은 경우입니다. 대회에서 함께 배포한 label 있는 예시 영상 네 편에서 배포 graph의 node recall은 $$0.983$$, 도달할 수 없는 정답 edge는 $$0.89\%$$였습니다. 검출은 병목이 아니고 detector 재학습은 계산 자원을 쓸 가치가 없어 보였으며, 이에 따라 일정을 바꿨습니다.

08-08에 이 영상들을 확인해 보니 배포 모델의 학습에 쓰인 영상의 사본이었습니다. $$0.89\%$$는 모델이 이미 fit한 데이터에서 잰 **hold-in** 수치입니다. 같은 검출 계열의 embryo-out 가중치를 쓴 research replay에서도 이 진단을 했습니다.

| 조건 | 영상 수 | 도달할 수 없는 정답 edge |
| --- | ---: | ---: |
| 배포 graph, hold-in | 4 | 0.89% |
| research replay, embryo-out | 같은 4편 | 8.79% |
| research replay, embryo-out | 199 | 12.10% |
{: #biohub-table-6 .biohub-table .biohub-records style="--c1: 52%; --c2: 18%; --c3: 30%; --table-min: 0; --label1: '조건'; --label2: '영상 수'; --label3: '도달할 수 없는 정답 edge'" }

embryo-out 199편에서 association이 완벽하면 replay 점수는 $$0.7346$$에서 $$0.9380$$으로 오릅니다. 이 고정 node 집합에서 정답을 이용한 edge 교체로 약 $$+0.20$$을 얻었고, 정답 edge 여덟 개 중 하나 정도는 적어도 한쪽 끝점이 매칭되지 않았습니다. 실제로 학습할 수 있는 association 모델이 그 이득을 달성했다는 뜻은 아닙니다. 앞의 주장은 철회했고 일정 변경도 되돌렸습니다. 해석은 "association이 가장 큰 레버이고, leaderboard 상위권 근처에서는 아마 검출이 병목"으로 고쳤습니다. 그렇다면 Public이 채점하는 점수의 일부는 association 이득으로는 더할 수 없는 점들에 달려 있습니다. 2.3절과 마찬가지로 이것도 추론입니다.

같은 네 편을 쓴 첫 두 행에서도 두 조건이 함께 바뀌었습니다. hold-in과 embryo-out이라는 학습 조건뿐 아니라, 제출 pipeline과 research replay도 달랐습니다. 이 기간에는 두 효과를 분리할 비교를 하지 못했습니다. 배포 notebook을 측정한 것은 맞았지만, 학습한 예시 영상을 일반화의 근거로 삼을 수는 없었습니다(C8).

### 4.3 ablation 결과를 요약한 두 문장

08-08의 같은 검토에서, 3절 조합을 영상 34편에서 특징 계열별로 ablation한 결과에서 내린 결론 두 가지도 철회했습니다. temporal 계열을 빼면 "이득의 $$1.2\%$$만 남는다"는 문장과, 보조 center detector만 쓰면 "$$-17.2\%$$로 없느니만 못하다"는 문장입니다. 둘 다 division 항이 만든 착시였습니다. 대조군의 division true positive가 $$TP = 2$$, false positive가 89개인 상황에서는 division 사건 하나가 가중치 $$0.1$$이 붙는 pooled division Jaccard $$TP/(TP+FP+FN)$$를 절반이나 움직여 edge 쪽 차이를 덮었습니다. edge만 보면 두 수치는 $$13.0\%$$와 $$-4.6\%$$이고, 순위는 그대로였습니다.

---

## 5. 최종 graph를 기준으로 한 평가
{: id="5-구성-요소가-아니라-그래프로-채점한다" }

공개된 pretrained cell-tracking representation을 parent 순위 모델로 바꾸고 embryo-out으로 측정했습니다. 한 embryo에서 fit하고 다른 embryo에서 평가하는 routing 정책이 세포마다 새 순위 모델과 기존 consensus 중 어느 쪽을 믿을지 정했습니다. parent top-1은 $$+0.008366$$($$0.874241 \to 0.882607$$) 올랐고 held-out embryo 두 개에서 모두 양수였습니다. 177편 exact graph replay는 $$-0.002687$$이었고, 좋아진 영상이 $$69$$편, 나빠진 영상이 $$107$$편이었습니다.

완성된 graph는 부모 결정이 아니라 $$\hat G = R_{\mathrm{gap}} \circ R_{\mathrm{prune}} \circ \Pi_{\mathrm{parent}}$$이고, short-component filter $$R_{\mathrm{prune}}$$은 $$\Pi_{\mathrm{parent}}$$가 만든 연결 구조 위에서 동작합니다. 부모를 바꾸자 잘려 나갈 만큼 짧은 component가 살아남았고, gap recovery가 이를 더 길게 이어 붙였습니다. graph에 예측 node가 $$9{,}357$$개 늘었고, 그중 정답 세포와 매칭된 것은 $$184$$개였습니다.

희소한 정답 parent label이 있는 교체 행에서 새 ranker는 기존 consensus보다 899건을 더 맞혔습니다. 부모 선택은 더 정확해졌지만, 후처리까지 거친 graph 점수는 낮아졌습니다.

8월 10일, 이 graph replay를 근거로 해당 적용 방식을 중단했습니다. parent 선택을 바꾸자 pruning과 gap recovery가 반응해 node 구성이 달라졌다는 경로를 확인한 것입니다. pretrained representation의 모든 활용법을 기각한 결과는 아니었습니다. 구성 요소의 정확도는 최종 graph에서 다시 확인해야 한다는 C4가 여기서도 적용됐습니다.

---

## 6. 후보를 끝까지 돌리는 일과 확인 절차의 크기

### 6.1 후보별 전체 pipeline 실행
{: id="61-후보는-끝까지-돌아야-한다" }

3편은 점수 없이 돌아온 pre-solver 제출 일곱 건으로 끝났습니다. 실행 시간을 남은 원인 후보로 보고, proposal 추론을 영상당 모델 하나로 줄이는 계획을 세워 뒀습니다. 08-01에 후보 세 개가 activation 예산을 세 가지로 달리해 이 계획을 시험했습니다. 셋 다 예시 영상 네 편에서는 문제없이 돌았지만, hidden test의 실행 시간 제한을 넘겨 점수가 나오지 않았습니다. 제안된 점을 끼워 넣으면 모든 영상에 association 모델을 한 번 더 통째로 돌려야 했습니다.

08-06에는 3편에서 필요하다고 했던 실행 시간 모델을 세웠습니다. 배포 구성은 $$F + m\,k \le 43{,}200$$ s를 만족해야 합니다. $$F$$는 고정 준비 시간, $$m$$은 예시 영상 네 편에서의 작업량, $$k$$는 이를 hidden test 규모로 늘리는 배율입니다. 예시 영상에는 평균적인 학습 영상보다 세포가 $$42\%$$ 많아서 $$k$$는 범위로만 정할 수 있었고, 제출 pipeline에 남은 여유는 $$0\%$$에서 $$+17.6\%$$ 사이였습니다. 가장 비관적인 쪽으로 계산해도 시간 안에 들어오는 후보에만 제출 슬롯을 쓰기로 했습니다. 08-08에 pre-solver 계열은 local 신호가 여전히 양수였지만 이 기록에 따라 배포 계획에서 빠졌습니다(C6).

### 6.2 notebook 실행 네 번, 실패 이유도 네 가지
{: id="62-노트북-실행-네-번-실패-이유도-네-가지" }

08-07과 08-08에 런타임 probe를 Kaggle notebook에서 네 번 연달아 돌렸지만 측정값은 한 번도 나오지 않았습니다. 실패 이유는 매번 local artifact만 봐도 진단할 수 있는 것이었습니다. 패키지가 잘못 첨부된 dataset에서 로드됐고, 배포 이미지에 mount 경로가 빠져 있었고, state-dict key가 틀렸고, Python 3.12는 거부하고 local의 3.11은 받아 주는 구문이 있었습니다. 매번 local 점검은 더 쉬운 환경이어서 통과했습니다. 첫 번째 실행은 필요한 출력을 모두 만들었지만, 실패 사실은 이후 단계 어디에서도 읽지 않는 필드에 적었습니다. 프로세스가 끝났다고 측정이 끝나지는 않습니다.

### 6.3 확인 비용이 질문보다 커질 때

08-10과 08-11에는 남은 몇 주를 위한 계획을 썼습니다. 결과 목표는 Public $$0.970$$(그날 점수는 $$0.921$$)이었고, GPU는 단계적으로 늘려 $$480$$시간을 쓰는 계획이었습니다. 목표를 Public 점수로 잡으면 Public 점수가 나올 때마다 진행 보고처럼 읽히고, 같은 계획의 C9과 부딪칩니다. 이 계획은 실행 승인 시스템도 들여왔습니다. exit code가 과학적 판단이 아니라는 6.2절의 발견에서 출발한 것으로, 실행할 때마다 선언 여덟 가지와 서로 독립적인 근거 확인 네 가지를 거치고 launch 기록에 해시를 남겼습니다.

| 날짜 | 이후 벌어진 일 |
| --- | --- |
| 08-13 | 계획한 204 pass를 완료했지만 3.5시간 제한을 0.6166초 초과해 runtime 실패로 분류 |
| 08-15 | capture 체인이 다섯 번 연속 실패했습니다. 마지막 실패는 범용 all-finite validator가, producer가 "매칭 없음"으로 정의해 둔 NaN을 거부해서였습니다(1,379.575초 과금) |
| 08-16 | 한 번의 commit에 실험 관리용 파일 1,193개, 646,428줄 추가 |
{: #biohub-table-7 .biohub-table .biohub-records style="--c1: 16%; --c2: 84%; --table-min: 0; --label1: '날짜'; --label2: '이후 벌어진 일'" }

이 사례들에는 피할 수 있었던 지연과 재작업이 드러납니다. 해당 확인 절차를 단순화할 이유는 충분했습니다. 다만 절차 전체의 비용과 그 절차가 막은 오류의 가치를 합산해 비교한 기록은 아닙니다.

---

## 마무리

역방향 단독 구성은 예상 $$0.918$$에 못 미친 $$0.913$$이었습니다. 8월 8일에는 연구 일정을 정하는 데 쓴 hold-in 검출 진단을 철회했습니다. 8월 10일 점검에서는 영상 단위 policy fold를 embryo 단위 규약으로 바꿨지만, $$+0.0144$$와 $$+0.0313$$ 조합은 새 규약으로 다시 평가하지 못했습니다.

새 규약 덕분에 비교 조건이 더 분명해졌습니다. 그래도 서로 독립적인 embryo는 두 개뿐이었습니다.

<details markdown="1">
<summary>판단 기록, 기준의 변화, 남은 질문</summary>

아래 표는 당시의 결정과 그 근거를 정리한 것입니다. 각 조항은 근거가 뒷받침하는 범위로 읽으며, 앞선 모든 실험이 해당 조건을 충족했다는 뜻은 아닙니다.

## 7. 판단 기록

처음 닷새 동안은 division 단계의 threshold와 적용량을 바꾸는 데 Public을 많이 썼습니다. 08-03 portfolio는 가장 큰 local association 이득을 확인하는 sanity check였습니다. 08-10 규약은 Public을 target-domain feedback으로 한정하고, 기대치를 미리 적어 둔 대조 실험에만 쓰도록 했습니다(C9).

| 결정 | 당시의 이유 | 돌아온 결과 | 바뀐 것 |
| --- | --- | --- | --- |
| 08-01: pre-solver 실행 3건, 영상당 proposal 모델 하나 | 7월에 실행 시간을 원인으로 본 판단을 시험 | 어느 예산에서도 점수 없음 | 실행 시간 모델 수립, 이 계열은 배포에서 제외(C6) |
| 08-01~08-05: division 단계 portfolio | 앞선 division 구성에서 Public 변화량이 local보다 컸음 | 이웃한 설정은 동점, 한 번 무너짐 | Public은 조건을 맞춘 sanity check에만 사용(C9) |
| 08-03: 연결 score map 대 division 단계, 기대치를 미리 적어 둠 | 무엇이 전이되는지 가려내기 | 연결 score map은 자기 대조군과 동점, division 단계는 +0.004 | 시험한 division 구성이 Public에서 상승 |
| 08-04: edge 이득 95% 유지 gate | association 이득 보호 | +0.010205가 91.82%에서 기각 | Gate에도 C4 적용 |
| 08-06: prefix 균형 4-fold에서 authority sweep | 층화했고, 모든 fold와 두 embryo가 양수 | movie-out fold였음. 한 계열을 guard를 켜고 embryo-out으로 다시 돌리자 약 100분의 1만 남음 | C7, 4-fold 수치 격하 |
| 08-07: 배포 graph에서 검출 상한 측정 | 실제 제출 pipeline 평가 | hold-in 0.89%, embryo-out 8.79% | 08-08 철회, C8 |
| pretrained parent 순위 모델을 graph로 평가 | embryo-out parent top-1 +0.008366 | graph -0.002687 | 08-10 중단, 메커니즘까지 확인한 C4 |
| 08-11: 실행 승인 시스템 | exit code는 과학적 판단이 아니다 | 완료된 실행이 0.6166초 때문에 실패로 분류 | 확인 절차는 질문 크기에 맞아야 합니다(미해결) |
{: #biohub-table-8 .biohub-table .biohub-records style="--c1: 25%; --c2: 25%; --c3: 28%; --c4: 22%; --table-min: 36rem; --label1: '결정'; --label2: '당시의 이유'; --label3: '돌아온 결과'; --label4: '바뀐 것'" }

### 이 기간이 끝났을 때의 선택 기준

| 조항 | 내용 | 도입 |
| --- | --- | --- |
| C1 | 학습, 보정, 평가의 의존 관계를 분리하고 graph 전체를 채점합니다. 영상만 나눠서는 embryo 간 독립성을 보장할 수 없습니다. | 2편 |
| C2 | 결과를 보기 전에 통과 기준을 정합니다. | 3편(07-15) |
| C3 | 규칙을 실제로 적용할 모집단에서 보정합니다. | 3편 |
| C4 | 구성 요소를 평가할 때는 자체 정확도보다 pipeline 전체를 재현해 만든 graph의 점수를 봅니다. | 3편 |
| C5 | 점수와 변화량 옆에 대조군을 기록합니다. 서로 다른 replay에서 얻은 변화량으로 우열을 가리지 않습니다. | 3편 |
| C6 | 후보는 hidden test에서 제한 시간 안에 실행을 마쳐야 합니다. | 3편 |
| C7 **(신규)** | Fold는 embryo 단위로 나눕니다(embryo-out). | 4편 |
| C8 **(신규)** | 제출 모델이 학습한 영상에서 잰 수치(hold-in)는 일반화의 근거로 삼지 않습니다. | 4편 |
| C9 **(신규)** | Public은 기대치를 미리 적어 둔 sanity check에만 씁니다. 근소한 차이가 나는 설정을 고르는 데 쓰지 않습니다. | 4편(08-10) |
{: #biohub-table-9 .biohub-table .biohub-records style="--c1: 14%; --c2: 72%; --c3: 14%; --table-min: 0; --label1: '조항'; --label2: '내용'; --label3: '도입'" }

---

## 8. 이 기간에 확인된 것

### 확인된 사실

1. 조화 평균 reverse-time association은 embryo-out 199편 replay를 $$+0.0073273$$ 올렸고, 두 embryo 모두에서 점수가 올랐습니다. 미리 정한 후보 네 개 중 최고값이며, 네 후보 모두 양수였습니다.
2. Public에서 연결 score map 단독은 미리 적어 둔 기대치 $$0.918$$에 대해 $$0.913$$으로 정방향 대조군($$0.912$$)과 동점이었고, division 단계가 붙은 경우에도 동점이었습니다($$0.916 \to 0.917$$).
3. 분기 대체 방식 division 단계 아래 모든 분기를 접자 division false positive가 $$587$$개에서 $$67$$개로 줄었고, edge 이득의 $$99.30\%$$를 유지하며 $$+0.0106431$$에 도달했습니다(Public에서는 같은 $$0.012$$ 예산 기준 $$0.920$$ 대 $$0.917$$로, 9월에 정한 조사 기준을 소급해 적용하면 baseline에 걸쳤고, 예산을 두 배로 하면 $$0.919$$로 동점).
4. division 단계는 어느 연결 score map에서든 Public을 0.004 움직였고, replay는 그 효과를 $$+0.0010142$$로 봤습니다. 표시 점수 두 쌍으로는 변화 방향만 알 수 있고, 비율을 추정하기는 어렵습니다.
5. division 단계의 이웃한 threshold와 적용량 설정은 Public에서 구분되지 않습니다. 08-04에는 동점 넷과 한 번의 붕괴, 08-05에는 다섯 점수 모두 직전 최고점 0.920과 동점이었습니다.
6. replay baseline에서 놓친 정답 세포 $$13{,}559$$개 중 $$99.25\%$$는 $$7\,\mu\mathrm{m}$$ gate 안에 예측 node가 없었습니다.
7. 배포 graph의 hold-in 검출 진단에서 도달 불가능한 정답 edge는 $$0.89\%$$였습니다. 같은 네 편의 embryo-out research replay에서는 $$8.79\%$$, 199편에서는 $$12.10\%$$였습니다. 학습 조건과 pipeline이 함께 바뀐 비교였으며, 원래 주장은 철회했습니다.
8. ablation 결과를 요약한 두 문장은 true positive가 $$2$$개인 division 항이 만든 착시였고, edge 기준으로는 순위가 그대로였습니다.
9. $$+0.014446$$과 $$+0.031335$$가 나온 outer fold 네 개는 embryo prefix별로 균형을 맞춘 movie-out fold였고, embryo-out이 아니었습니다.
10. multi-frame 계열은 그 fold에서 guard 없이 $$+0.0133995$$, embryo-out에서 division guard를 켜고 $$+0.0001347503$$이었습니다.
11. held-out parent top-1이 $$+0.008366$$ 오른 parent 순위 모델을 적용했을 때, 영상 177편의 최종 graph 점수 변화는 $$-0.002687$$였습니다(node $$9{,}357$$개 추가, $$184$$개 matching).

### 근거는 있지만 아직 확정하지 못한 판단

1. $$+0.0144$$와 $$+0.0313$$은 embryo를 완전히 분리하면 줄어들 수 있습니다. 혼합 fold로 일반화를 주장할 수는 없지만, 그 때문에 변화량이 얼마나 달라질지나 어느 방향일지 측정한 것은 아닙니다.
2. 연구용 graph와 배포 graph의 오류 분포 차이가 역방향 연결 score map의 작은 Public 효과를 설명할 가능성이 있습니다.
3. hold-in의 $$0.89\%$$를 hidden test embryo에도 가정할 수는 없습니다. 그렇다고 현재 비교로 hidden test embryo의 비율이 두 관측값 사이 어디에 놓일지 알 수 있는 것도 아닙니다.

### 열린 질문

1. 제출 pipeline의 검출 상한을 embryo-out으로 재면 얼마인가요?
2. $$+0.0144$$와 $$+0.0313$$의 개선 폭은 embryo를 완전히 분리해도 유지되나요? 그때의 개선 폭은 얼마인가요?
3. 이 규약 아래에서 Public이 보여 줄 수 있을 만큼 큰 association 이득이 하나라도 남나요? 이 기간에 이 규약으로 잰 association 후보는 모두 $$+0.0005$$ 미만이었습니다.
4. local 이득과 Public 사이에 안정적인 비율이 있기는 한가요? 남은 기간의 계획에는 $$0.14\times$$~$$0.9\times$$라고 적혀 있지만, 당시의 portfolio는 어느 한 구간에도 맞지 않습니다.
5. pipeline 어딘가에 아직 embryo 경계를 넘어 fit된 association head가 남아 있지는 않은가요?

</details>

시리즈:

- [1편: Lineage Graph 학습과 평가 지표에 맞춘 후처리]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs-KR/)
- [2편: Public 점수가 멈췄을 때 - OOF 기반 오류 분석]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-2-OOF-Structural-Diagnostics-KR/)
- [3편: OOF 검증으로 걸러낸 후보들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-3-What-the-OOF-Machine-Refused-KR/)
- **4편: Local 검증에서 놓친 세 가지 조건**
