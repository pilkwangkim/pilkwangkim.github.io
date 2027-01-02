---
title: "BioHub Cell Tracking 작업 기록 6: Local 검증과 제출 pipeline이 달랐던 이유"
date: 2026-09-06 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, biohub, cell-tracking, detector-augmentation, leakage, lineage-reconstruction, microscopy, oof, transfer-ratio, universe-mismatch, working-note]
math: true
last_modified_at: 2026-09-23
pin: false
hide: false
published: true
image:
  path: /assets/img/posts/2026-09-06-biohub-working-note-6/cover.png
  alt: "BioHub Cell Tracking 작업 기록 6: Local 검증과 제출 pipeline이 달랐던 이유"
topic: biohub
lang: ko
translation_key: biohub-06
series: biohub
series_order: 6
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
- 영문판: [BioHub Cell Tracking Working Note 6: When Local Validation Ran a Different Pipeline]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-6-When-Local-Validation-Ran-a-Different-Pipeline/)
- 후속 글: [BioHub Cell Tracking 작업 기록 7: 같은 코드로도 검증이 어긋나는 이유]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-7-Deciding-by-Logic-and-What-Validation-Must-Reproduce-KR/)

</details>

<details markdown="1">
<summary>관련 공개 notebook</summary>

- [Biohub Cell Tracking: Data Model, EDA, Baseline](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-data-model-eda-baseline)
- [Biohub Cell Tracking: Learned Graph w Gap Recovery](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-learned-graph-w-gap-recovery)
- [Biohub Cell Tracking: Blend Preprocessings](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-blend-preprocessings)

</details>

> **시리즈 소개.** BioHub는 3D microscopy 영상에서 세포의 lineage graph를 복원하는 대회입니다. 학습용 label은 두 embryo에서 촬영한 영상 199편에 붙어 있습니다. Hidden test는 학습에 쓰지 않은 embryo로 구성하며, 그중 29%는 Public 점수에, 나머지 71%는 Private 점수에 반영합니다. 각 편은 당시 기록을 따르며 나중에 확인한 사실과 회고는 따로 표시했습니다.
{: .prompt-info }

> **나중에 확인한 내용 - 2026-09-23.** 9월 4일까지 진행한 embryo-out replay에는 실제로 제출한 가중치를 쓰지 않았습니다. 이 가중치로 다시 평가한 결과는 7편에 있습니다. Public 점수 차이가 ±0.002 이내면 동점으로 보는 기준은 9월 5-6일에 정했습니다.
{: .prompt-info }

5편에서 division verifier를 적용했을 때 local replay 점수는 $$+0.0053$$ 올랐습니다. 그런데 8월 29일에 제출한 v79의 Public 점수는 직전의 $$0.921$$보다 $$0.014$$ 높은 $$0.935$$였습니다. 두 수치가 왜 이렇게 차이 나는지 알기 위해 local 검증에서 실제로 무엇을 측정했는지 다시 확인했습니다.

8월 29일-9월 4일에는 division 단계를 통째로 끈 채 제출해 이 단계가 Public 점수에 얼마나 기여하는지 확인했습니다. 더 큰 차이는 local 평가에서 드러났습니다. 제출 코드의 graph 처리 단계를 embryo-out 가중치로 재현하자 같은 영상 199편에서 점수가 기존 comparator보다 $$0.149$$ 높았습니다. 검증에 쓰는 코드와 후보 집단을 제출 조건에 맞추자 유망한 verifier 재학습 방법을 찾았고, 예전에 시험한 수정안의 우선순위도 달라졌습니다.

---

## 0. local 검증과 맞지 않았던 Public 결과
{: id="0-로컬-검증과-맞지-않았던-public-결과" }

제출한 Kaggle notebook(kernel)은 seed가 다른 detector 두 개의 검출 logit map을 섞어 세포 node를 만들고, transformer로 frame 사이 링크에 점수를 매기고, ILP(integer linear program)로 graph를 고른 뒤 후처리 단계를 거칩니다.
가장 최근에 붙인 후처리 단계가 division verifier입니다. 함께 제출한 후보 테이블로 notebook 안에서 다시 학습하는 gradient boosting 모델이고, 어떤 분기를 추가할지 정합니다.

대회가 제공하는 label 달린 예시 영상 네 편은 학습 영상의 사본입니다. 그래서 전체 학습 데이터로 학습한 배포 모델을 이 영상으로 채점하면 hold-in 확인이 됩니다. 망가진 것은 잡아내지만 후보를 고르는 데는 쓸 수 없습니다.
당시 프로젝트는 후보 선택에 embryo-out replay를 썼습니다. 학습 영상 199편은 embryo 두 개(71편, 128편)에서 나왔고, 두 fold가 각각 한 embryo를 다른 embryo로 학습한 모델로 채점합니다. 두 embryo 모두에서 변화량이 음수가 아니어야 한다는 규칙이었습니다. 여기서 embryo-out은 backbone의 학습 분할을 가리킵니다.

| 2026-08-29 시작 시점의 항목 | 값 |
| --- | ---: |
| comparator replay(5편의 OOF comparator), 영상 199편, 이전 division 단계를 그대로 둔 상태 | 0.6014 |
| 그 comparator에서 잰 배포 division verifier의 local 이득 | +0.0053 |
| 첫 division verifier 제출(v79)의 Public 점수 | 0.935 |
| 직전 제출본의 Public 점수 | 0.921 |
{: #biohub-table-1 .biohub-table .biohub-records style="--c1: 74%; --c2: 26%; --table-min: 0; --label1: '2026-08-29 시작 시점의 항목'; --label2: '값'" }

v79는 local 판단을 처음 보는 embryo에서 확인하는 sanity check였습니다. Public 상승은 local 이득보다 컸고, local 기준 점수 $$0.60$$과 Public $$0.94$$ 사이에도 큰 차이가 있었습니다. 먼저 학습 자료를 늘려 보고, Public에서 division 단계를 끈 다음, 같은 영상에서 local과 제출 pipeline을 비교했습니다.

8월 28일의 운영 규칙에는 여전히 Public이 objective로 적혀 있었습니다. 실제 후보 선택은 계속 local 근거로 했으며, 이 기간에는 두 규칙의 충돌을 정리하지 못했습니다.

---

## 1. 첫 가설 - Division verifier의 학습 데이터 부족
{: id="1-첫-해석-division-verifier의-데이터가-부족하다" }

$$0.935$$에 대한 첫 해석은 division verifier가 통하니 더 밀어붙이자는 것이었습니다.
division verifier의 이득은 정답을 이용한 진단의 $$+0.0557$$과 비교하면 약 10분의 1이었고, 양성 학습 사례는 약 $$80$$개였습니다. 대회 전체에서 annotation이 있는 division event는 $$151$$개였습니다. 그래서 첫 시도들은 데이터 부족을 겨냥했고, detector도 함께 시험했습니다.
여기서 division verifier의 성능은 comparator replay로 측정했습니다. 이 환경에서 점수가 올랐다고 해서 3절에서 비교 기준을 바꾼 뒤에도 같은 방향으로 움직이리라는 보장은 없습니다.

### 1.1 division verifier에 대한 네 가지 시도

| 시도 | 겨냥한 병목 | 결과 |
| --- | --- | --- |
| 후보 생성기의 범위 넓히기 | recall: 151개 중 75개에만 도달 | positive 80 → 110, 후보 집합은 거의 두 배; 적용 delta +0.0053 → +0.0021 |
| patch 세 장의 appearance를 보는 CNN, embryo가 섞이지 않게 학습 | 특징이 기하와 track 정보뿐 | training loss 1.42 → 0.075; 두 fold 모두 held-out 실제 division의 중앙값이 negative의 99번째 백분위수보다 낮음 |
| 공개 합성 dataset으로 pretrain한 순위 모델 | positive가 너무 적음 | positive 163,422개, holdout AUC 0.9988; 특징으로 넣으면 소수 넷째 자리까지 같은 점수 |
| 공개 zebrafish dataset의 실제 division 23,977개로 학습한 CNN | domain이 다름 | embryo가 바뀌어도 일반화됨; 추가 이득은 10⁻⁴ 미만 |
{: #biohub-table-2 .biohub-table .biohub-records style="--c1: 32%; --c2: 27%; --c3: 41%; --table-min: 0; --label1: '시도'; --label2: '겨냥한 병목'; --label3: '결과'" }

후보 집합을 넓히자 기존 설정이 통과시키는 후보도 바뀌었습니다. CNN의 학습 fold에는 positive가 $$61$$개와 $$19$$개뿐이었고, 학습 loss는 줄어도 held-out 순위는 낮아 overfitting을 의심했습니다. 합성 데이터에서 AUC가 높았던 ranker도 실제 데이터 구성에 이득을 더하지 못했습니다. 네 시도 모두 verifier를 적용한 점수를 개선하지 못했습니다.

### 1.2 detector에 대한 두 가지 시도
{: id="12-검출기에-대한-두-가지-시도" }

detector 쪽에서는 epoch만 늘리는 것과, 주최 측이 명시적으로 허용한 dense 외부 dataset을 시험했습니다.
recipe를 그대로 두고 epoch $$200$$에서 $$400$$까지 늘리자 embryo-out 검증 점수는 $$0.8151$$에서 epoch $$218$$에 $$0.8326$$까지 올랐다가 $$0.7907$$로 떨어졌습니다.
epoch $$400$$의 평가 결과가 epoch $$200$$과 바이트 단위까지 같아서 best checkpoint 저장의 resume 버그가 드러났고, 그래서 외부 데이터 fine-tuning에서는 epoch마다 같은 checkpoint에서 resume한 대조군을 짝지었습니다.
미리 적어 둔 gate $$+0.005$$에 대해 결과는 $$+0.0466$$으로, 프로젝트에서 나온 검증 이득 가운데 가장 컸습니다.
trainer의 검증 수치는 graph가 아니라 detector를 설명합니다. 그래서 fine-tuning 모델을 primary detector로 넣고, embryo-out 예시 영상 두 편에서 제출 pipeline을 끝까지 돌렸습니다.

전체 pipeline을 돌린 예시 영상 2편의 embryo-out 평가입니다.

| 구성 | 점수 | node recall | 고밀도 영상의 node 수 |
| --- | ---: | ---: | ---: |
| 대조군 쌍 | 0.8028 | 0.9662 | 64,477 |
| fine-tuning 모델을 primary로 | 0.7756 | 0.9625 | 66,122 |
{: #biohub-table-3 .biohub-table .biohub-numeric style="--c1: 42%; --c2: 18%; --c3: 18%; --c4: 22%; --table-min: 36rem; --label1: '구성'; --label2: '점수'; --label3: 'node recall'; --label4: '고밀도 영상의 node 수'" }

end-to-end 지표는 $$-0.0272$$ 움직였습니다. 예측 객체는 늘었는데 매칭된 node의 recall은 줄었습니다. 검출 범위나 peak 위치가 달라졌을 수 있지만, 이 집계만으로 위치 정확도를 원인으로 분리할 수는 없습니다.
두 번째 검출 logit map 빼기, threshold 옮기기, 두 detector의 역할 바꾸기는 모두 손해였습니다. single-detector base를 가정했을 때 약 $$+0.03$$으로 보이던 조건도 그 base를 실제로 돌려 보니 $$-0.0082$$였습니다.
영상 두 편의 결과로 이 fine-tuning 모델을 배포용 detector로 쓰는 안은 중단했습니다. 제출 pipeline 밖에서 계산한 검증 지표는 pipeline의 점수가 아닙니다.

---

## 2. Division 단계 전체가 Public 점수에 미치는 영향
{: id="2-분열-단계-전체의-public-효과를-재다" }

### 2.1 예시 영상 네 편으로 확인할 수 없었던 것

앞의 시도들은 hidden test에서 division 단계가 얼마인지 답하지 못했습니다.
예시 영상 네 편에서 배포된 division 단계는 graph를 $$45$$번 수정했지만 edge 점수 변화는 정확히 0이었습니다. 수정 $$45$$개가 모두 정답 annotation이 듬성듬성 달린 영역 밖에 있었습니다. 이 영상들에서는 수정의 이득을 잴 수 없었으므로, Public에서 다른 집단에 대한 단계 전체의 효과를 시험했습니다.

### 2.2 분해 제출

분해 제출(decomposition probe)은 정확히 한 단계만 다른 제출 두 개입니다. 두 점수의 차이로 local 대용 지표를 거치지 않고 hidden test에서 그 단계 전체의 효과를 잽니다.
2026-09-01에 제출 두 번을 여기에 썼습니다. v80은 배포 notebook에서 division 단계의 threshold와 적용량 설정만 sweep으로 고른 값으로 바꿨습니다. v81은 첫 division verifier 제출의 notebook(모델과 테이블 포함)에서 division verifier의 *apply* 단계(고른 분기를 graph에 써 넣는 함수)만 입력을 그대로 돌려주는 함수로 바꿨습니다.
모델 학습과 입력 테이블은 그대로 두고, 선택한 분기를 graph에 반영하는 함수만 껐습니다. 그 함수에 들어가기 전까지의 입력은 같지만, 이후 단계가 받는 graph는 달라질 수 있습니다. 분기를 적용하지 않으면 v79와 v80의 division verifier 설정도 출력에 영향을 주지 않으므로, v81을 둘 모두의 단계 제거 대조군으로 쓸 수 있었습니다.

| 구성 (Public split) | 내용 | Public |
| --- | --- | ---: |
| v79 | 첫 division verifier 제출 | 0.935 |
| v80 | sweep으로 고른 threshold와 적용량 설정, division verifier 작동 | 0.937 |
| v81 | v79 notebook에서 apply만 비활성화 | 0.903 |
{: #biohub-table-4 .biohub-table .biohub-records style="--c1: 16%; --c2: 68%; --c3: 16%; --table-min: 0; --label1: '구성 (Public split)'; --label2: '내용'; --label3: 'Public'" }

v79와 v80을 각각 v81과 비교하면 division 단계를 켰을 때 전체 점수가 얼마나 달라졌는지 알 수 있습니다.

$$
\Delta S = \Delta J_{\mathrm{edge}}^{\mathrm{adjusted}}
+0.1\,\Delta J_{\mathrm{division}}.
$$

v79 − v81은 $$+0.032$$, v80 − v81은 $$+0.034$$였습니다. v81에 분기가 없어 division 항은 0이지만, 분기를 추가하거나 부모를 바꾸는 과정은 edge 점수도 바꿉니다. 따라서 이 차이에는 edge 항의 변화도 포함될 수 있습니다. 직전 제출 대비 v79의 $$+0.014$$도 별도의 비교입니다.

**hidden test 데이터에서 보정 edge 점수 변화가 무시할 만큼 작다고 가정하면**, 전체 점수 차이를 $$0.1$$로 나눠 추정한 division Jaccard는 $$0.32$$~$$0.34$$ 부근이 됩니다. $$+0.032$$ 차이에 소수 셋째 자리까지 표시한 데 따른 오차만 반영하면 같은 가정 아래 약 $$0.31$$~$$0.33$$입니다. 예시 영상으로는 hidden test 데이터의 edge 변화를 알 수 없으므로, 이는 직접 측정값이 아닌 조건부 추정입니다. local division Jaccard는 $$0.062$$였습니다.

가령 전체 점수가 0.032 오를 때 그중 0.002가 edge 항에서 왔다면 division Jaccard의 변화는 (0.032 − 0.002) / 0.1 = 0.30입니다. 같은 Public 점수 차이로도 edge 항을 어떻게 가정하느냐에 따라 추정값이 달라집니다.

v80의 local 이득 $$+0.0007$$은 단독 변경에 요구한 $$+0.001$$에 못 미쳤고, $$0.937$$과 $$0.935$$는 이 시리즈에 나중의 해석 기준을 적용하면 동점입니다. C13은 단계 제거 실험으로 Public의 전체 효과를 재고, metric 항을 분리하려면 필요한 가정을 함께 밝히는 것으로 읽어야 합니다.

---

## 3. Local 검증과 제출 pipeline의 차이
{: id="3-단서-로컬-검증은-다른-파이프라인을-replay하고-있었다" }

### 3.1 Public과 local 차이에 대한 두 가지 해석
{: id="31-public과-로컬-차이에-대한-두-가지-해석" }

Division verifier를 썼을 때와 뺐을 때의 점수 차이는 local보다 Public에서 더 컸습니다. Public에서 v79 − v81은 $$+0.032$$였고, local의 comparator replay에서는 반올림한 점수로 계산해 약 $$0.6067-0.6005=+0.0062$$였습니다.

영상이 달라서 이런 차이가 났을 수도 있습니다. 숨겨진 영상에 복원할 수 있는 분열이 더 많다면 같은 verifier라도 점수를 더 많이 올릴 수 있습니다. 다만 영상 차이로 설명하려면 verifier가 받아 보는 graph를 양쪽에서 비슷한 방식으로 만들었다는 전제가 필요합니다.

그렇다면 영상은 그대로 두고 graph를 만드는 과정만 바꿔 보면 어떨까요? 숨겨진 영상은 볼 수 없지만, 같은 학습 영상에 local 검증용 pipeline과 실제 제출용 pipeline을 각각 돌려 어떤 graph가 나오는지는 비교할 수 있습니다.

여기서 다루는 division verifier와 순위 모델은 어떤 pipeline을 학습 영상에 돌려 만든 후보 테이블로 학습한 선택 모델입니다. 한 pipeline이 만드는 후보 graph 전체를 그 pipeline의 *환경*(universe)이라고 부르겠습니다.
문제가 되는 경우는 선택 모델 $$\phi^{*}$$를 local 검증이 replay하는 pipeline의 후보 $$\mathcal{C}(\mathcal{U}_{\mathrm{fit}})$$로 튜닝하고, notebook이 실제로 돌리는 pipeline의 후보 $$\mathcal{C}(\mathcal{U}_{\mathrm{run}})$$에 적용하는데, $$\mathcal{U}_{\mathrm{fit}} \ne \mathcal{U}_{\mathrm{run}}$$인 경우입니다.
후보 집단의 불일치는 leakage와 다른 문제이며, 학습 자료를 올바로 분리해도 생길 수 있습니다. 어느 한쪽 pipeline만 평가해서는 다른 쪽과 후보 분포가 같은지 알 수 없습니다.

### 3.2 제출 pipeline replay
{: id="32-제출-파이프라인-replay" }

제출 pipeline replay(deployed-stack replay)는 notebook의 pipeline을 학습 영상 199편 전체에 그대로 돌립니다. backbone의 gradient 학습에서 평가 embryo를 뺀 가중치로 각 영상을 처리하고, 결과는 공식 채점기로 채점합니다.
probe 결과가 나오자 2026-09-02에 이것부터 돌렸습니다.

두 replay는 같은 영상 199편과 공식 채점기를 사용하고, 기반 가중치는 embryo-out으로 학습했습니다.

| replay한 pipeline | 점수 | 최종 node recall |
| --- | ---: | ---: |
| comparator replay, 분기 제거: local 검증이 replay하던 pipeline으로, 최근의 local 선택은 모두 여기서 이루어짐 | 0.6005 | 0.8870 |
| 제출 graph 처리 단계의 local replay: 실제 제출 가중치 대신 embryo-out 가중치 사용 | 0.7499 | 0.9255 |
{: #biohub-table-5 .biohub-table .biohub-records style="--c1: 56%; --c2: 20%; --c3: 24%; --table-min: 0; --label1: 'replay한 pipeline'; --label2: '점수'; --label3: '최종 node recall'" }

![같은 영상 199편에서 잰 두 점수: comparator replay 0.6005와 제출 pipeline 0.7499, 차이 0.149]({{ site.baseurl }}/assets/img/posts/2026-09-06-biohub-working-note-6/fig-01-two-instruments.png)
_그림 1. 같은 영상 199편에 각각 embryo-out으로 학습한 가중치를 적용해 두 local replay를 비교했습니다. 제출 코드의 graph 처리 단계를 재현하자 점수가 $$0.6005$$에서 $$0.7499$$로 올랐습니다. 실제 제출 notebook은 all-train 가중치를 썼으므로 이 수치와 구분해야 합니다._

지난 몇 주 동안의 division verifier threshold, 삭제 규칙, association 설정은 모두 recall이 더 낮은 comparator replay의 graph에서 골랐습니다.
평가 집단을 바꾸기 전에도 두 local replay는 $$0.149$$ 차이가 났습니다. 낮은 local 점수를 처음 보는 embryo의 어려움만으로 설명할 수 없었던 이유입니다.

이 replay를 이후 비교의 공통 기준으로 삼았습니다. 3편부터 서로 다른 기준 graph 일곱 개를 쓰고 있었습니다. 0절의 $$0.6014$$는 이전 분기를 남겨 둔 comparator이고, 4편의 research replay(base 약 $$0.74$$)는 또 다른 graph 계열입니다.

여기서 notebook이 원래 만든 분기를 모두 접은 base는 $$0.7489$$이고, 아래의 division 수치는 모두 이 base 위에서 잰 것입니다.
이 replay가 만든 후보에 label oracle을 적용하면 점수는 $$0.8007$$, division Jaccard는 $$0.5097$$입니다(TP $$79$$개, FP $$4$$개, 놓친 division $$72$$개).
놓친 $$72$$개에는 후보 행이 아예 없습니다. 순위를 매기기 전부터 정답 division의 절반 가까이가 후보 목록에서 누락됐습니다. 그 원인은 아직 확인하지 못했습니다.

### 3.3 replay로도 설명되지 않은 것

이 replay의 graph에서 배포된 division verifier는 TP $$2$$개, FP $$3$$개를 냈습니다. local division Jaccard로 $$0.013$$ 부근이고, comparator replay의 $$0.062$$보다 낮습니다.
replay를 바로잡아도 local division 결과와 조건부 추정치 약 $$0.32$$의 차이는 설명되지 않았습니다. 모집단의 차이와 측정하지 못한 hidden edge 효과가 여전히 남았습니다.
대신 고칠 수 있는 문제가 하나 드러났습니다. division verifier는 예전 pipeline의 후보로 학습됐는데, 제출 pipeline의 후보에 적용되고 있었습니다.
이 결과로 C12를 정했습니다. local 검증에는 실제 제출할 pipeline을 그대로 사용합니다.

---

## 4. 제출 pipeline 위에서 다시 학습한 division verifier와 v83
{: id="4-제출-파이프라인-위에서-다시-학습한-division-verifier와-v83" }

학습 대상이 어긋났다면, 제출 pipeline 자체의 후보로 학습한 division verifier가 예전 후보로 학습한 division verifier보다 그 pipeline의 graph에서 더 잘해야 합니다.
시험에서는 그 graph를 고정하고 division verifier를 학습하는 후보만 바꿨습니다.

제출 pipeline replay의 영상 199편에서 비교했습니다. 순위 모델 학습은 embryo별로 분리했고, 분기 없는 기준 점수는 0.7489입니다.

| division verifier 학습 자료 | 기준 대비 변화 | division TP / FP |
| --- | ---: | ---: |
| 배포된 division verifier, comparator replay 후보로 학습 | +0.0013 | 2 / 3 |
| 제출 pipeline 후보로만 재학습 | +0.0030 | 5 / 13 |
| 두 테이블의 합집합으로 재학습 | +0.0065 | 17 / 90 |
{: #biohub-table-6 .biohub-table .biohub-numeric style="--c1: 56%; --c2: 23%; --c3: 21%; --table-min: 0; --label1: 'division verifier 학습 자료'; --label2: '기준 대비 변화'; --label3: 'division TP / FP'" }

제출 pipeline에서 얻은 후보로 다시 학습하자 local 점수가 올랐습니다.
배포된 선택 모델의 이득 $$+0.0013$$은 시험한 합집합 재학습의 $$+0.0065$$보다 작았고, 큰 embryo에서는 영상 $$128$$편 전체에서 분기를 하나도 만들지 않았습니다. 순위 모델 학습은 embryo별로 나눴지만, 학습 후보와 적용 후보를 만든 pipeline이 달랐습니다.

합집합 재학습을 골랐습니다. sweep에서 비슷한 점수가 넓은 구간에 걸쳐 나왔고, 최고점에서도 두 embryo가 모두 양수였습니다($$+0.0096$$, $$+0.0060$$).
런타임으로 옮기면서 embryo별 threshold를, 미리 정한 규칙으로 고른 flat threshold 하나로 바꿨습니다.
kernel은 예시 영상 네 편의 hold-in gate를 통과했고, edge 수치는 거의 같았지만 TP가 하나 늘고 FN이 하나 줄었습니다(edge TP/FP/놓친 수 $$2028/155/99$$, 이전 $$2027/155/100$$).

v83은 재학습의 sanity check였고, 결과를 어떻게 읽을지 제출 전에 적어 두었습니다.

```text
>= 0.940       refit 효과가 유지된다. 새 base로 삼는다
0.937 - 0.939  중립. refit 효과를 구분할 수 없다
< 0.937        flat threshold가 손해였다. 배아별 threshold로 되돌린다
```

결과는 $$0.944$$로, 구간의 기준인 v80의 $$0.937$$보다 $$+0.007$$ 높았고 재학습을 base로 삼는 구간 안이었습니다. 문제가 발견되지 않았으므로 재학습이 base가 됐습니다.

이 변화량들의 대조군은 다릅니다. local $$+0.0065$$(5절에서 바로잡은 값은 $$+0.0046$$)는 분기 없는 graph를 기준으로 하지만, Public $$+0.007$$은 이미 division verifier가 있던 v80과의 차이입니다. 그런데도 이후의 division 개선이 비슷하게 전이될 것이라 기대했습니다. 당시 몇 차례 제출에서 넓혀 잡은 추측이었습니다.

---

## 5. 제출 코드를 이용한 검증
{: id="5-제출-코드를-그대로-검증-도구로-쓰다" }

2026-09-03에는 division 단계를 같은 설정으로 실행해도 제출 kernel과 local에서 같은 결과가 나오는지 확인했습니다(parity check). 예시 영상 네 편에서 kernel은 division을 각각 $$50$$, $$23$$, $$3$$, $$50$$개 적용했고, local recipe는 하나도 적용하지 않았습니다.

원인은 flag 하나였습니다. label은 정답 annotation 영역에서만 나오므로, local에서 division 테이블을 다시 만들 때마다 annotation이 있는 source 주변에서만 후보를 생성했습니다.
예시 영상 한 편에서 이렇게 만들면 행이 $$7{,}519$$개입니다. 정답 annotation 위치를 모르는 제출 런타임은 $$358{,}000$$개를 만듭니다.
실제 제출 시점에 생성되는 후보 중 상당수가 local 탐색에서 빠져 있었습니다. 따라서 그곳에서 고른 threshold와 예산을 실제 런타임 graph에서 다시 평가하고, 추가 후보가 만드는 채점 대상 FP까지 집계해야 했습니다.

그래서 C12에 따라 후보 선택에는 제출 런타임 모듈을 그대로 쓰고, 다시 만든 테이블은 학습에만 사용했습니다.
미리 정한 교체 기준을 충족한 설정이 없어 배포 당시의 threshold와 cap을 유지했습니다. 분기가 없는 base $$0.7489$$ 대비 $$0.7535$$로 $$+0.0046$$이었고, 두 embryo 모두에서 점수가 올랐습니다. 설정을 바꾸려면 두 embryo에서 모두 점수가 떨어지지 않으면서 전체 점수가 배포 설정보다 $$0.001$$ 이상 높아야 했습니다.

추가한 분기 수와 채점되는 division 오류 수는 같지 않습니다. 희소한 annotation 아래에서 평가할 정답 맥락이 없는 정상 구조의 분기는 무시될 수 있습니다. 그러나 부모가 매칭되지 않았다는 이유만으로 FP에서 빠지는 것은 아닙니다. 수정된 채점기는 자식, 후손을 통해 판별한 cross-component 분기나 malformed 분기 같은 잘못된 구조도 FP로 셉니다.
전체 학습 데이터로 학습한 in-sample 실행은 division을 $$4{,}662$$개 적용했지만 FP는 $$71$$개, TP는 $$42$$개였습니다. embryo-out 조건에서는 영상당 cap을 네 배 범위로 바꿔도 점수가 $$0.7536$$, $$0.7535$$, $$0.7535$$였습니다. 이 실행들에서 추가로 고른 division 대부분은 채점 집계를 바꾸지 않았습니다.
local에서는 도달 가능한 division $$79$$개 중 $$8$$개만 복원했습니다. 다음 실험에서 후보 순위를 개선할 이유였습니다. 해당 후보들의 hidden test TP와 FP는 알 수 없었습니다.

---

## 6. 기존 개선책 세 가지를 제출 pipeline에서 다시 평가한 결과
{: id="6-예전-개선책-세-가지를-제출-파이프라인에서-다시-재다" }

### 6.1 joint lineage action과 fold 구성
{: id="61-joint-lineage-action과-폴드-구성" }

부모와 자식에 대한 결정을 한꺼번에 점수 매기는 조합(joint lineage action)은 배포하지 않은 이득 가운데 가장 자주 언급되던 것입니다. 제출 pipeline replay에서 $$+0.0187$$이었고, 두 embryo 모두에서 점수가 올랐습니다.
그런데 fold를 점검해 보니 association head가 fold 네 개로 학습돼 있었고, fold마다 두 embryo의 영상이 섞여 있었습니다. 4편에서 뜯어본 바로 그 결함입니다.

두 association head 구성을 같은 영상 199편의 제출 pipeline replay에서 비교했습니다.

| association head 학습 분할 | 합산 | 71편 embryo | 128편 embryo |
| --- | ---: | ---: | ---: |
| 두 embryo의 영상이 섞인 fold | +0.0187 | +0.0152 | +0.0191 |
| embryo가 겹치지 않는 fold | +0.0004 | +0.0150 | -0.0021 |
{: #biohub-table-7 .biohub-table .biohub-numeric style="--c1: 40%; --c2: 20%; --c3: 20%; --c4: 20%; --table-min: 36rem; --label1: 'association head 학습 분할'; --label2: '합산'; --label3: '71편 embryo'; --label4: '128편 embryo'" }

128편 embryo로 학습한 association head는 다른 embryo에서도 통하고, 71편 embryo로 학습한 association head는 통하지 않습니다.
세 번째 embryo가 없으니 영상 수가 적어서인지 일반화를 못 해서인지 구분할 수 없습니다.
두 embryo 모두에서 음수가 아니어야 한다는 규칙에 따라, 시험한 두 association head 구성은 여기서 중단했습니다.

### 6.2 line-fit smoothing, sub-voxel 좌표와 대회 규정

9월 1일에는 이전 local replay에 interior line-fit smoothing을 더해 $$0.6005$$에서 $$0.6192$$로, $$+0.0187$$을 얻었습니다. 6.1절의 joint lineage-action 이득과 우연히 같은 값이지만, 다른 comparator에서 수행한 별도 실험입니다. 배포 notebook에는 이미 line-fit smoothing이 들어 있어서 v82는 같은 처리를 두 번 적용했고, hold-in gate를 통과하지 못했습니다. 9월 3일 점검으로 이전 local 이득을 그 notebook에 더할 수 없었던 이유가 드러났습니다.

제출 pipeline의 replay에서 line-fit을 다시 재다가 다른 비용을 찾았습니다. kernel은 짧은 track 구간을 따라 위치를 smoothing한 뒤 정수 voxel 좌표로 저장합니다. 이때 위치 $$475$$만 개를 정수로 바꾸면 $$0.0050$$을 잃었고, 두 embryo 모두 음수였습니다($$-0.0005$$, $$-0.0057$$). 소수 셋째 자리까지 좌표를 쓰는 kernel도 실행은 끝났지만 제출하지 않았습니다. 대회 Evaluation 페이지는 centroid 좌표를 정수 voxel로 명시합니다.

hold-in 확인은 반대 방향이었습니다($$2028/155/99$$ 대비 $$2024/157/103$$). peak 위치 오차의 차이가 한 가지 설명일 수 있지만, 두 평가는 가중치와 대상 영상도 달랐습니다. 이 집계만으로 부호가 뒤집힌 원인을 특정할 수는 없었습니다.

### 6.3 pipeline이 바뀌자 부호가 바뀐 삭제 규칙
{: id="63-파이프라인이-바뀌자-부호가-바뀐-삭제-규칙" }

마지막으로 남은 가벼운 후처리 규칙은 연결된 edge의 확률이 모두 낮은 node를 지웁니다.
comparator replay에서는 $$+0.0009$$였지만 제출 pipeline replay에서는 같은 설정으로 $$-0.0106$$이었고, 가장 좋은 변형은 말 그대로 아무것도 하지 않는 설정이었습니다.
제출 pipeline에서는 두 detector의 점수를 다른 방식으로 합쳐 edge 확률을 만들고, 여러 단계에서 확률이 정확히 0인 edge를 추가합니다. 그래서 "연결된 간선의 확률이 모두 낮다"는 조건에 어려운 영역의 실제 세포도 걸릴 수 있습니다.

---

## 7. 새 검증에서 다시 본 detector tail
{: id="7-새-검증에서-다시-본-검출기-tail" }

### 7.1 낮은 recall의 영상을 살핀 이유
{: id="71-낮은-재현율의-영상을-살핀-이유" }

제출 pipeline replay에서 영상별 adjusted edge Jaccard와 node recall의 상관은 두 embryo에서 $$0.82$$, $$0.79$$입니다. 각 embryo에서 가장 나쁜 decile의 영상만 그 embryo의 중앙값까지 끌어올려도 $$+0.0277$$, $$+0.0233$$이 오릅니다. 점수가 낮은 일부 영상의 영향이 크다는 진단이었습니다. 중앙값으로 가정해 바꿔 본 계산이므로, 개선 가능한 오류가 그 10%에 전부 모였다는 뜻은 아닙니다.
가장 나쁜 영상 12편과 중앙값 근처 12편에서 놓친 세포의 비율은 각각 $$36.5\%$$와 $$4.6\%$$였습니다.

| 가장 나쁜 영상 12편, 3분위 | 낮음 / 중간 / 높음 |
| --- | --- |
| 정답 위치의 intensity 기준 놓친 비율 | 0.579 / 0.324 / 0.192 |
| 주변 예측 node 밀도 기준 놓친 비율 | 0.653 / 0.272 / 0.109 |
{: #biohub-table-8 .biohub-table .biohub-records style="--c1: 55%; --c2: 45%; --table-min: 0; --label1: '가장 나쁜 영상 12편, 3분위'; --label2: '낮음 / 중간 / 높음'" }

예측한 node가 드문 곳에 누락이 몰렸고 어두울수록 더 많이 놓쳤습니다. 세포를 놓치면 예측한 node의 밀도도 낮아집니다. 이 표만으로는 실제로 세포가 드문 곳인지, detector가 여러 세포를 한꺼번에 놓친 곳인지 구분할 수 없습니다.
가장 나쁜 12편에서는 놓친 세포의 $$48\%$$가 detector의 검출 logit map에서 아예 보이지 않습니다(정답 위치의 주변 최댓값 logit이 0 미만). 현재 검출 출력의 한계입니다. 중앙값 12편에서는 $$62\%$$가 threshold를 넘었지만 이웃 peak에 흡수됐습니다. 추론 단계의 성질입니다.
다른 embryo의 tail 영상은 detector 자체의 recall이 $$0.987$$이고, 세포를 그 뒤의 association과 optimizer 단계에서 잃습니다.

### 7.2 밝기 증강으로 높아진 하위 영상의 recall
{: id="72-밝기-증강-뒤-하위-영상의-재현율은-올랐다" }

trainer에는 intensity augmentation이 없었고, 밝기에 따라 누락률이 달라져 밝기 증강을 시험할 이유가 있었습니다. 이 관찰만으로 domain shift가 원인이라고 확인한 것은 아닙니다.
gamma, global gain, 완만하게 밝기를 낮추는 regional dimming field, 밝기 바닥값을 더하는 additive haze floor, voxel별 noise를 넣었습니다. 진행 조건은 후보가 나오기 전에 적어 두었습니다.

epoch 10에서 큰 embryo의 하위 영상 7편은 raw node recall이 $$0.7123$$에서 $$0.8884$$로 올랐습니다. 놓친 세포 중 detector 출력에서도 보이지 않는 비율은 $$0.706$$에서 $$0.198$$로 줄었습니다. 다만 추정 세포당 peak 수도 $$1.701$$에서 $$2.10$$으로 늘었습니다.

### 7.3 pipeline 안에서 재기
{: id="73-파이프라인-안에서-재기" }

이어서 이 detector를 제출 pipeline에 넣고 공식 평가 지표와 embryo-out으로 쟀습니다. 대상은 큰 embryo의 영상 $$15$$편, 가장 나쁜 7편과 중앙값 근처 8편입니다.

| 구성 | 하위 7편 변화 | 중앙값 8편 변화 | 중앙값 중 악화 |
| --- | ---: | ---: | ---: |
| primary detector, 배포 threshold | +0.1007 | -0.0198 | 5/8 |
| primary detector, 엄격한 threshold | +0.0583 | -0.0169 | 5/8 |
| detection 전용 세 번째 검출 logit map, 낮은 가중치 | +0.0124 | -0.0073 | 5/8 |
| 새 peak union, 엄격한 threshold | +0.0417 | -0.0306 | 8/8 |
| 빈 곳 채우기 union, 성긴 영역만 | +0.0448 | -0.0175 | 6/8 |
{: #biohub-table-9 .biohub-table .biohub-numeric style="--c1: 40%; --c2: 20%; --c3: 20%; --c4: 20%; --table-min: 36rem; --label1: '구성'; --label2: '하위 7편 변화'; --label3: '중앙값 8편 변화'; --label4: '중앙값 중 악화'" }

![detector 조합 다섯 가지를 가장 나쁜 영상 7편에서의 이득과 중앙값 근처 영상 8편에서의 손실로 비교한 그림]({{ site.baseurl }}/assets/img/posts/2026-09-06-biohub-working-note-6/fig-02-tail-versus-typical.png)
_그림 2. 어떤 조합을 쓰든 기존 점수가 가장 낮았던 영상 7편에서는 점수가 오르고, 중앙값에 가까웠던 8편에서는 떨어졌습니다. 영상 수를 기준으로 tail의 비중을 약 $$0.10$$으로 둔 단순 가중값은 모두 음수였습니다. 공식 점수에서는 edge와 division의 집계 방식이 다르므로 이 계산은 탐색에만 썼습니다._

같은 모양을 보인 조건이 네 개 더 있었습니다. 모든 조건에서 augmentation을 적용한 첫 번째 split 모델과 배포된 두 번째 split 모델을 짝지었습니다(augmentation을 적용한 쌍은 학습하지 않았습니다).
가장 나쁜 영상에서 공식 adjusted edge Jaccard는 $$0.248$$에서 $$0.487$$로 올랐지만, 시험한 구성은 모두 중앙값 근처 영상에서 손실을 냈습니다. tail 비중을 $$\pi \approx 0.10$$으로 놓고 영상 수로 가중한 값은 약 $$-0.005$$에서 $$-0.025$$ 사이였습니다.

이는 탐색용 보조 계산이었습니다. 공식 점수는 edge 분모와 division 집계를 별도로 합치므로, 부분집합의 점수 변화량을 영상 수 비율로 평균낸 값과 일반적으로 다릅니다. 선택한 영상들이 각 집단을 대표하고 hidden test에도 같은 tail 비중이 있다는 가정도 확인되지 않았습니다.

**객체 추가와 node 수 보정.** 평가 지표는 영상마다 edge Jaccard에 $$1-0.1\,r_i$$를 곱합니다. $$r_i$$는 함께 주어지는 대략적인 세포 수 추정치 대비 예측 node의 상대 초과량입니다. 추정치 바로 아래의 영상은 작은 보너스를, 바로 위의 영상은 페널티를 받습니다.
추정 세포 수가 $$5{,}257$$개인 중앙값 영상 하나에서 빈 곳 채우기 조건은 node 수를 $$5{,}047$$에서 $$5{,}439$$로 늘렸고, 점수는 $$0.7735$$에서 $$0.7050$$으로 떨어졌습니다. node recall은 $$0.9915$$에서 $$0.9957$$로 올랐을 뿐입니다. node를 $$392$$개 더했지만 annotation이 있는 세포 $$705$$개 중 매칭된 수는 $$699$$개에서 $$702$$개로 세 개 늘었습니다. edge Jaccard를 고정하고 시작 점수 전체를 edge 항으로 보아도, node 수 보정만의 손실은 약 $$0.0057$$입니다. 시작 점수에 양의 division 항이 들어 있다면 이 추정치는 더 작아집니다. 따라서 관측한 $$0.0685$$ 손실을 node 수 보정만으로 설명할 수는 없습니다. 추정 세포 수를 넘는 순간 점수가 불연속적으로 떨어지는 식도 아닙니다.

**node 수만으로는 설명되지 않는 손실.** 가장 약하게 섞은 조건에서도 한 영상은 node가 $$+0.2\%$$ 늘었을 뿐인데 점수가 $$0.767$$에서 $$0.722$$로 떨어졌습니다. 전체 node 수가 비슷해도 어떤 peak가 선택됐는지, 위치와 연결이 어떻게 바뀌었는지는 다를 수 있습니다. 이 관찰만으로 sub-voxel 위치 변화를 손실의 원인으로 확정할 수는 없습니다.
extraction threshold를 올리자 tail 이득은 절반으로 줄었고 중앙값 영상의 손실은 거의 그대로였습니다. 그 threshold 조정으로는 조합의 손실을 해결하지 못했습니다.
2026-09-04의 대조 실험에서 평범한 세 번째 seed를 detection 전용 역할로 넣자 같은 중앙값 8편에서 $$-0.0063$$이었고($$8$$편 중 $$6$$편 음수), augmentation 모델의 $$-0.0073$$과 비슷했습니다. 비슷한 손실은 세 번째 검출 logit map을 섞는 과정의 영향을 의심하게 했습니다. 다만 augmentation과 혼합의 원인을 각각 얼마라고 분해한 결과는 아닙니다.

{% include interactive/article-lab.html id="biohub-tail" %}

### 7.4 실험을 중단한 이유

특정 집단에서만 도움이 되는 수정은 test 시점에 그 집단을 가려낼 routing 신호가 있어야 쓸 수 있습니다. 시험한 frame contrast와 novel-peak fraction으로는 recall이 낮은 영상과 중앙값 근처 영상을 구분하지 못했습니다. 모든 조합이 중앙값 패널에서 손실을 냈으므로 이 실험을 중단했습니다. 더 넓은 router 탐색과 대표성 있는 전체 표본의 공식 합산 점수는 확인하지 못했습니다.

---

## 마무리

local 검증에는 두 불일치가 있었습니다. comparator는 제출 notebook과 다른 graph를 만들었고, verifier 탐색은 주석 주변에서만 후보를 생성했습니다. 제출 단계와 전체 런타임 후보를 replay하자 시도할 변경의 우선순위가 달라졌고, 새 후보로 재학습한 verifier가 v83이 됐습니다.

hidden test의 division 집계는 여전히 알 수 없었습니다. local에서는 올바른 후보가 있어도 verifier가 놓치는 division이 많아 직접 label을 붙이기 시작했습니다. 첫 $$69$$건 뒤 runtime replay는 $$0.7535$$에서 $$0.7547$$로 올랐습니다. 다음 질문은 제출 pipeline의 코드만 재현하면 hidden test에서의 효과도 판단할 수 있느냐는 것이었습니다.

<details markdown="1">
<summary>판단 기록, 기준의 변화, 남은 질문</summary>

아래 표는 당시의 결정과 그 근거를 정리한 것입니다. 각 조항은 근거가 뒷받침하는 범위로 읽으며, 앞선 모든 실험이 해당 조건을 충족했다는 뜻은 아닙니다.

## 8. 판단 기록

적용하던 규칙은 학습 영상 199편에 대한 2-fold embryo-disjoint OOF replay로, 두 embryo 모두 음수가 아니어야 했습니다. 이번 주에 그 대상이 comparator replay에서 제출 pipeline replay와 제출 런타임 모듈로 옮겨 갔습니다.
제출은 세 번 했습니다. v80은 local에서 고른 설정을 시험하며 예상 점수 $$0.937$$을 적었고, v81은 분기 적용을 꺼서 단계 전체의 효과를 쟀습니다(2절). v83은 local에서 고른 재학습안을 확인하는 제출이었습니다.

| 결정 | 당시의 이유 | 결과 | 바뀐 것 |
| --- | --- | --- | --- |
| 병목을 하나씩 정해 겨냥한 시도 여섯 가지 (1절) | 양성 약 80개로 얻은 이득이 정답 기반 진단의 약 10분의 1 | division verifier 이득 없음; detector는 trainer 기준 +0.0466, pipeline 기준 -0.0272 | 이 여섯 구성에서 후속 후보를 얻지 못함 |
| v80 설정 확인과 v81 단계 제거 (09-01) | local sweep 선택을 시험하고, 단계 제거로 hidden division 항을 추정하려 함 | Public 전체 효과 +0.032; hidden edge 변화가 작을 때만 division Jaccard 약 0.32; v80은 동점 | C13; 차이를 보면 문제는 local 측정 도구 쪽 |
| 제출 pipeline replay (09-02) | 조건부 division 추정; 확인한 적 없는 0.60 대 0.94 차이 | 같은 영상, 같은 채점기에서 0.7499 대 0.6005 | C12; 절대 점수의 기준을 하나로(C5) |
| 제출 pipeline 후보로 재학습, v83을 그 sanity check로 (09-03) | 다른 pipeline의 후보로 학습한 배포 division verifier가 TP 2개, FP 3개 | local +0.0065, 두 embryo 모두 양수; Public 0.944, "새 base로 삼는다" 구간 | 재학습이 base가 됨 |
| 제출 런타임을 선택 도구로 (09-03) | kernel은 division을 수십 개 적용하는데 local recipe는 하나도 적용하지 않음 | 교체 기준을 충족한 설정이 없어 배포 설정 유지(+0.0046). cap에 따른 점수 차이는 최대 0.0001 | 다시 만든 테이블은 학습 데이터로만 씀 |
| 예전 개선책 세 가지 다시 재기 | 셋 다 예전 측정에서 양수였음 | JLA는 embryo-disjoint에서 +0.0004; line-fit은 이미 배포됨(v82는 두 번 적용); 정수 변환 비용 0.0050이나 정수 출력 필수; 삭제 규칙 -0.0106 | 셋 다 제출 없이 중단 |
| detector tail 실험 (09-04) | 선택한 low-recall 영상에서 밝기와 누락이 관련됨 | tail recall 0.7123 → 0.8884; 모든 조합이 중앙값 영상에서 손해 | router가 없어 중단; division 후보를 직접 labeling하기 시작 |
{: #biohub-table-10 .biohub-table .biohub-records style="--c1: 25%; --c2: 25%; --c3: 28%; --c4: 22%; --table-min: 36rem; --label1: '결정'; --label2: '당시의 이유'; --label3: '결과'; --label4: '바뀐 것'" }

### 이 기간이 끝났을 때의 선택 기준

| 조항 | 내용 | 도입 |
| --- | --- | --- |
| C1 | 학습, 보정, 평가의 의존 관계를 분리하고 graph 전체를 채점합니다. 영상만 나눠서는 embryo 간 독립성을 보장할 수 없습니다. | 2편 |
| C2 | 결과를 보기 전에 통과 기준을 정합니다. | 3편(07-15) |
| C3 | 규칙을 실제로 적용할 모집단에서 보정합니다. | 3편 |
| C4 | 구성 요소를 평가할 때는 자체 정확도보다 pipeline 전체를 재현해 만든 graph의 점수를 봅니다. | 3편 |
| C5 | 점수와 변화량 옆에 대조군을 기록합니다. 서로 다른 replay에서 얻은 변화량으로 우열을 가리지 않습니다. 이때의 비교 기준은 제출 pipeline replay입니다. | 3편 |
| C6 | 후보는 hidden test에서 제한 시간 안에 실행을 마쳐야 합니다. | 3편 |
| C7 | Fold는 embryo 단위로 나눕니다(embryo-out). | 4편 |
| C8 | 제출 모델이 학습한 영상에서 잰 수치(hold-in)는 일반화의 근거로 삼지 않습니다. | 4편 |
| C9 | Public은 기대치를 미리 적어 둔 sanity check에만 씁니다. 근소한 차이가 나는 설정을 고르는 데 쓰지 않습니다. | 4편(08-10) |
| C10 | 후보가 도달할 수 있는 범위를 측정합니다. 미리 정한 범위를 모두 확인해야 상한이라고 부를 수 있습니다. | 5편 |
| C11 | 통과 기준은 결과에 따라 결론을 내릴 수 있게 정합니다. | 5편 |
| C12 **(신규)** | Local 검증에서는 실제 제출 pipeline을 그대로 재현합니다. | 6편 |
| C13 **(신규)** | 단계를 통째로 제거해 그 효과를 잽니다. Metric의 각 항에 미치는 영향을 분리하려면 추가 가정을 밝힙니다. | 6편 |
{: #biohub-table-11 .biohub-table .biohub-records style="--c1: 14%; --c2: 72%; --c3: 14%; --table-min: 0; --label1: '조항'; --label2: '내용'; --label3: '도입'" }

---

## 9. 이 기간에 확인된 것

### 확인된 사실

1. v79 − v81의 Public 전체 효과는 $$+0.032$$였습니다. division Jaccard 약 $$0.32$$라는 해석은 hidden edge 변화가 작다는 가정에 의존합니다. local 값은 $$0.062$$였습니다.
2. 같은 영상 199편과 같은 채점기에서 comparator replay는 $$0.6005$$(node recall $$0.8870$$), 제출 pipeline은 $$0.7499$$($$0.9255$$)였습니다.
3. 제출 pipeline이 만든 같은 graph에서 합집합 재학습은 배포된 선택 모델의 $$+0.0013$$보다 큰 $$+0.0065$$를 냈고, 제출 런타임으로는 $$+0.0046$$($$0.7489$$에서 $$0.7535$$)이었으며, 두 embryo 모두에서 점수가 올랐습니다.
4. 주석 맥락이 없는 정상 분기는 무시될 수 있지만, 부모가 매칭되지 않은 잘못된 분기까지 FP에서 제외되는 것은 아닙니다. local에서는 도달 가능한 79개 중 8개만 선택했고, hidden false-positive 비용은 측정하지 않았습니다.
5. 제출 pipeline에서는 annotation이 있는 division event $$151$$개 중 $$72$$개에 후보가 아예 없습니다.
6. 외부 데이터로 학습한 detector는 trainer 검증에서 $$+0.0466$$, 영상 두 편의 제출 pipeline에서 $$-0.0272$$였습니다.
7. joint lineage action의 이득은 두 embryo의 영상이 섞인 fold에서 $$+0.0187$$, embryo가 겹치지 않는 association head에서 $$+0.0004$$입니다.
8. intensity augmentation은 큰 embryo의 가장 나쁜 영상 7편에서 raw recall을 $$0.7123$$에서 $$0.8884$$로 올렸고, pipeline에서 잰 조합은 모두 보통 영상에서 손해였습니다.

### 근거는 있지만 아직 확정하지 못한 판단

1. 작은 embryo로 학습한 head의 전이가 약한 원인이 embryo의 난이도보다 학습 영상 수에 있다는 해석.
2. augmentation을 적용한 모델 쌍도 시험한 첫 번째 split과 비슷하게 동작하리라는 예상.

### 열린 질문

1. Public에서 division 단계를 껐을 때의 점수 차이에 division Jaccard와 adjusted-edge가 각각 얼마나 기여했나요?
2. 다음에 local에서 고른 division 변경도 조건을 맞춘 Public sanity check를 통과할까요?
3. 새 label 외의 신호로 주석 부모에서의 순위를 개선할 수 있을까요?
4. 살펴본 두 통계량 외에 test 시점에 쓸 router가 있을까요?
5. peak 위치를 보존하도록 학습하면 조합 손실을 피할 수 있을까요?

</details>

시리즈:

- [1편: Lineage Graph 학습과 평가 지표에 맞춘 후처리]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs-KR/)
- [2편: Public 점수가 멈췄을 때 - OOF 기반 오류 분석]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-2-OOF-Structural-Diagnostics-KR/)
- [3편: OOF 검증으로 걸러낸 후보들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-3-What-the-OOF-Machine-Refused-KR/)
- [4편: Local 검증에서 놓친 세 가지 조건]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-4-Why-the-Largest-Local-Gain-Did-Not-Show-on-the-Board-KR/)
- [5편: Graph를 고정했을 때 검증할 수 없었던 것들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-5-A-Local-Optimum-Built-One-Step-at-a-Time-KR/)
- **6편: Local 검증과 제출 pipeline이 달랐던 이유**
