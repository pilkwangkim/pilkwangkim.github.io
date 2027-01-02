---
title: "BioHub Cell Tracking 작업 기록 2: Public 점수가 멈췄을 때 - OOF 기반 오류 분석"
date: 2026-07-14 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, biohub, cell-tracking, error-anatomy, graph-repair, lineage-reconstruction, microscopy, model-calibration, oof, working-note]
math: true
last_modified_at: 2026-09-23
pin: false
image:
  path: /assets/img/posts/2026-07-14-biohub-working-note-2/cover.png
  alt: "BioHub Cell Tracking 작업 기록 2: Public 점수가 멈췄을 때 - OOF 기반 오류 분석"
published: true
topic: biohub
lang: ko
translation_key: biohub-02
series: biohub
series_order: 2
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
- 이전 글: [BioHub Cell Tracking 작업 기록 1: Lineage Graph 학습과 평가 지표에 맞춘 후처리]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs-KR/)
- 영문판: [BioHub Cell Tracking Working Note 2: From a Leaderboard Plateau to OOF Structural Diagnostics]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-2-OOF-Structural-Diagnostics/)
{% assign biohub_next = site.posts | where: "slug", "BioHub-Cell-Tracking-Working-Note-3-What-the-OOF-Machine-Refused-KR" | first %}
{% if biohub_next %}
- 후속 글: [BioHub Cell Tracking 작업 기록 3: OOF 검증으로 걸러낸 후보들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-3-What-the-OOF-Machine-Refused-KR/)
{% endif %}

</details>

<details markdown="1">
<summary>관련 공개 notebook</summary>

- [Biohub Cell Tracking: Data Model, EDA, Baseline](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-data-model-eda-baseline)
- [Biohub Cell Tracking: Learned Graph w Gap Recovery](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-learned-graph-w-gap-recovery)
- [Biohub Cell Tracking: Blend Preprocessings](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-blend-preprocessings)

</details>

> **시리즈 소개.** BioHub는 3D microscopy 영상에서 세포의 lineage graph를 복원하는 대회입니다. 학습용 label은 두 embryo에서 촬영한 영상 199편에 붙어 있습니다. Hidden test는 학습에 쓰지 않은 embryo로 구성하며, 그중 29%는 Public 점수에, 나머지 71%는 Private 점수에 반영합니다. 각 편은 당시 기록을 따르며 나중에 확인한 사실과 회고는 따로 표시했습니다.
{: .prompt-info }

> **나중에 확인한 내용 - 2026-09-23.** 7월 18일에 division metric이 바뀌었습니다. 이후 공개된 재채점 결과에서 Public 선두 점수는 약 0.970에서 0.942로 내려갔습니다. ±0.002 이내의 차이를 동점으로 보는 기준은 9월 5-6일에 정했습니다.
{: .prompt-info }

1편에서 풀지 못한 문제는 처음 보는 embryo에서도 어떤 구조적 오류를 고칠 수 있느냐였습니다. 다시 보정한 UNET400 anchor의 Public 점수는 약 $$0.902$$였습니다. 그 뒤로 checkpoint, threshold, 혼합 비율을 바꿔도 뚜렷한 차이가 없었습니다. 대부분 anchor의 후처리 설정을 그대로 썼기 때문에 모델들이 비슷한 오류를 냈는지, 각 조합에 맞게 보정하지 못했는지 구분하기 어려웠습니다.

Graph를 고치면 어떤 오류가 사라지고 어떤 오류가 새로 생길까요? 새로 생긴 오류까지 감안해도 학습에 쓰지 않은 embryo에서 점수가 오를까요? 이를 확인하려고 out-of-fold(OOF) 평가를 설계했습니다. 각 영상을 제외하고 학습한 모델로 해당 영상을 예측한 뒤, 그 graph에서 구조적 오류를 분석하는 방식입니다. 7월 14일에는 학습이 진행 중이었고 평가 결과는 아직 나오지 않았습니다.

---

## 0. 첫 번째 글 이후 달라진 것

첫 번째 글을 쓸 무렵에는 다음 순서로 graph를 복원했습니다.

```text
학습된 노드와 간선 점수
-> ILP 기반 기본 그래프
-> 운동 기반 재연결
-> 짧은 성분 제거
-> 보수적인 공백과 분열 복원
```

이후에는 같은 계열 안에서 checkpoint, 검출 threshold, TTA, Center 조건, 독립 seed 혼합을 탐색했습니다.
대표적인 Public 점수는 다음과 같습니다.

| 실험 계열 | 대표 점수 | 관측된 사실 |
| --- | ---: | --- |
| 보정된 UNET400 운동, division graph | 0.902 | 비교 기준인 anchor. 조건부 Center와 0.001 차이 |
| 애매한 공백만 확인하는 Center 조건 | 0.901 | 일부 후보에만 적용. anchor 대비 이득은 미확인 |
| 복원한 모든 공백에 Center를 적용한 경우 | 0.898 | 조건부 확인보다 0.003 낮았습니다. 유용한 복원을 거부했을 가능성 |
| 검출 threshold를 올리거나 내린 경우 | 0.899 | 시험한 threshold 범위에서는 anchor를 넘지 못했습니다. |
| 공유 검출점 기반 association TTA | 0.899-0.900 | 시험한 TTA 설정은 기존 graph 보정을 넘지 못했습니다. |
| 독립 seed 고정 비율 혼합 | 약 0.901 | 시험한 고정 비율은 anchor를 넘지 못했습니다. |
| 점수 차이가 작을 때만 쓰는 seed 합의 | 약 0.901 | 시험한 조건부 gate에서도 뚜렷한 상승은 없었습니다. |
{: #biohub-table-1 .biohub-table .biohub-records style="--c1: 36%; --c2: 18%; --c3: 46%; --table-min: 0; --label1: '실험 계열'; --label2: '대표 점수'; --label3: '관측된 사실'" }

Public 점수는 소수 셋째 자리까지 표시됩니다. 이 결과를 바탕으로 더 시험해 볼 설정을 추렸지만, 작은 점수 차이만으로 새로운 embryo에서의 우열을 정할 수는 없었습니다.

당시 상위권 점수는 $$0.970$$, $$0.968$$, $$0.941$$, $$0.938$$이었습니다. 탐색을 넓힐 이유는 됐지만, 점수만으로 검출, 연결, 채점 방식 중 무엇이 격차를 만들었는지는 알 수 없었습니다.

---

## 1. Checkpoint와 후처리의 결합 효과
{: id="1-checkpoint와-후처리는-하나의-모델이다" }

전체 제출 pipeline을 다음과 같이 씁니다.

$$
\hat G
=
P_{\theta}
\left(
M_W(X)
\right).
$$

여기서

- $$X$$는 3차원 시계열 영상,
- $$M_W$$는 가중치 $$W$$를 가진 Temporal UNet과 edge Transformer,
- $$P_{\theta}$$는 parameter $$\theta$$를 가진 ILP와 graph 후처리,
- $$\hat G$$는 최종 제출 graph입니다.

$$\theta$$에는 단일 threshold 하나가 아니라 다음 요소가 함께 들어갑니다.

$$
\theta=
\left[
\tau_{\mathrm{det}},
\tau_{\mathrm{edge}},
\lambda_{\mathrm{motion}},
\lambda_{\mathrm{ILP}},
L_{\min},
C_{\mathrm{gap}},
C_{\mathrm{division}},
\ldots
\right].
$$

두 checkpoint를 비교할 때는 보통 threshold를 비롯한 나머지 설정을 그대로 두고 가중치만 바꿉니다. 그래야 학습을 더 한 효과만 볼 수 있을 것 같기 때문입니다. 그런데 검출 후보의 순위가 그대로여도 점수가 전반적으로 오르면 예전에는 threshold에 못 미치던 후보까지 통과합니다.

학습을 더 하면 검출 logit과 edge logit의 분포가 모두 달라질 수 있습니다.
그러면 같은 threshold를 써도 후보 node 수나 순위가 달라지고, ILP가 고르는 연결이나 이후에 복원할 구간까지 바뀔 수 있습니다.
다음 두 구성을 비교할 때도 이 점을 고려해야 합니다.

```text
UNET300 + theta_300
UNET400 + theta_300
```

두 번째 구성에서도 보정값은 그대로입니다.
하지만 400ep까지 학습한 모델의 예측 분포에는 300ep에서 맞춘 보정값이 더 이상 맞지 않을 수 있습니다.

이는 checkpoint 변경 뒤 점수가 내려가고 250-400ep에서 후처리를 다시 맞춘 뒤 회복된 현상의 한 가지 설명입니다. 다만 기존 비교는 checkpoint의 성능과 보정 효과를 분리하지 못했습니다.
학습 loss가 줄어도 최종 graph 점수가 오르리라는 보장은 없습니다.

두 효과를 나눠 보려면 같은 400ep 예측을 두고 기존 보정값을 썼을 때와 새로 맞춘 보정값을 썼을 때의 점수를 비교할 수 있습니다. 이때 보정값을 고르는 영상과 점수를 재는 영상은 분리해야 합니다. 그래야 새 영상에서도 보정이 도움이 되는지 판단할 수 있습니다.

---

### 1.1 고정 비율로 섞은 실험의 한계
{: id="11-고정-혼합의-실패가-모델-혼합의-한계를-뜻하지는-않는다" }

anchor를 $$f_A$$, 보조 모델을 $$f_B$$, 두 모델의 조합을 $$g_\alpha$$, 전체 후처리 parameter를 $$\theta$$라고 합시다.
반복된 Public leaderboard 실험은 anchor에 맞는 한 점 $$\theta_A^*$$를 찾는 과정에 가까웠습니다.

실제로 시험한 다수의 모델 혼합은 다음 값을 측정했습니다.

$$
S_{\mathrm{LB}}
\left(
g_{\alpha_0}(f_A,f_B),
\theta_A^*
\right),
$$

또는 그 주변의 매우 작은 범위였습니다.
이 값이 anchor를 넘지 못했다고 해서 다음 부등식이 성립하는 것은 아닙니다.

$$
\max_{\alpha,\theta}
S\left(g_\alpha(f_A,f_B),\theta\right)
\le
\max_{\theta}
S\left(f_A,\theta\right).
$$

두 질문을 분리하면 차이가 더 분명해집니다.

$$
\Delta_{\mathrm{fixed}}
=
S_{\mathrm{OOF}}\left(g_{\alpha_0},\theta_A^*\right)
-
S_{\mathrm{OOF}}\left(f_A,\theta_A^*\right),
$$

$$
\Delta_{\mathrm{joint}}^*
=
\max_{\alpha,\theta}
S_{\mathrm{OOF}}\left(g_\alpha,\theta\right)
-
\max_{\theta}
S_{\mathrm{OOF}}\left(f_A,\theta\right).
$$

기존 제출은 Public 점수에서 $$\Delta_{\mathrm{fixed}}$$의 잡음 섞인 대리값을 본 셈입니다.
$$\Delta_{\mathrm{fixed}}\le0$$이어도 공동 보정 뒤의 추가 개선 여지를 뜻하는 $$\Delta_{\mathrm{joint}}^*$$가 0 이하라고 단정할 수는 없습니다.

모델을 혼합하면 다음 분포가 동시에 바뀝니다.

1. 검출 logit의 절대 크기
2. edge 후보의 상대 순위와 점수 차이
3. frame별 node 수
4. ILP에서 경쟁하는 edge의 비용
5. 운동 재연결의 입력 graph
6. 공백과 division 복원의 후보 모집단

따라서 혼합 모델의 최적점은 $$\theta_A^*$$가 아니라 별도의 $$\theta_{\mathrm{blend}}^*$$일 수 있습니다.

### 1.2 현재 점수만으로 구분할 수 없는 세 가설

고정 혼합이 $$0.902$$를 넘지 못한 결과는 적어도 세 가지 방식으로 설명할 수 있습니다.

| 가설 | 의미 |
| --- | --- |
| 높은 오류 상관 | 보조 모델도 anchor가 틀린 곳에서 함께 틀립니다. |
| 보정 불일치 | 보조 신호는 있지만 anchor용 $$\theta_A^*$$가 조합된 분포에 맞지 않습니다. |
| Public LB 적응 | $$\theta_A^*$$ 자체가 반복 제출을 통해 Public 부분집합에 과도하게 맞춰졌습니다. |
{: #biohub-table-2 .biohub-table .biohub-records style="--c1: 28%; --c2: 72%; --table-min: 0; --label1: '가설'; --label2: '의미'" }

현재의 Public 점수만으로 이 셋을 분리할 수 없습니다.
그러므로 정확한 결론은 다음과 같습니다.

```text
시험한 고정 혼합과 조건부 게이트는
기존 후처리 보정 아래에서 anchor를 넘지 못했다.

공동 보정한 혼합 모델의 최적점이 더 낮다는 사실은 검증되지 않았다.
```

다만 Public leaderboard에서 모델 혼합과 후처리를 다시 대규모로 공동 최적화하는 것도 해답은 아닙니다.
그렇게 얻은 추가 상승은 Public 부분집합 적응을 더 심하게 만들 수 있습니다.
공동 보정의 효과는 모델 학습에 쓰지 않은 영상에서 평가해야 합니다.

---

## 2. 공식 점수가 정의하는 오류

1편에서 본 점수 구조를 실제 오류 분석에 적용하려면 세 가지 규칙을 알아야 합니다. Annotation이 드문 상황에서 어떤 edge를 오답으로 세는지, node 수를 점수에 어떻게 반영하는지, 7월 14일 당시의 채점기가 division을 어떻게 판정하는지 확인했습니다.

### 2.1 희소한 annotation 아래의 edge Jaccard
{: id="21-희소-주석-아래의-간선-jaccard" }

예측 node와 정답 node는 같은 frame에서 최대 $$7\,\mu\mathrm{m}$$ 거리의 최적 이분 matching으로 짝을 이룹니다.
예측 edge의 양 끝이 짝지어진 정답 node이고, 그 정답 node 사이에 실제 edge가 있을 때 true positive입니다.

$$
J_{\mathrm{edge}}
=
\frac{TP}{TP+FP+FN}.
$$

Annotation이 드물기 때문에 정답과 짝을 찾지 못한 예측 edge를 모두 false positive로 세지는 않습니다.
정답 문맥 안에서 잘못된 연결로 판정할 수 있는 edge만 FP가 됩니다.
따라서 단순한 node 수나 edge 수만으로 오류를 판단하면 안 됩니다.

### 2.2 node 수 보정
{: id="22-노드-수-보정" }

sample $$i$$의 예측 node 수를 $$N_{\mathrm{pred},i}$$, 제공된 전체 세포 수 추정치를 $$N_{\mathrm{total},i}$$라 두면

$$
r_i
=
\frac{N_{\mathrm{pred},i}-N_{\mathrm{total},i}}
{N_{\mathrm{total},i}}
$$

이고, 보정된 edge 점수는

$$
J_{\mathrm{adj},i}
=
\max
\left(
0,
J_{\mathrm{edge},i}(1-0.1r_i)
\right).
$$

전체 edge 점수는 sample별 단순 평균이 아닙니다.
$$D_i=TP_i+FP_i+FN_i$$를 각 영상의 가중치로 사용합니다.

$$
J_{\mathrm{edge}}^{\mathrm{adjusted}}
=
\frac{\sum_iD_iJ_{\mathrm{adj},i}}
{\sum_iD_i}.
$$

$$r_i<0$$이면 보정 계수가 1보다 커질 수도 있습니다.
이는 무조건 node를 적게 내라는 뜻이 아닙니다.
node를 줄여 edge FN이 늘어나면 기본 Jaccard가 먼저 손상됩니다.
중요한 점은 **node 검출과 edge 최적화를 서로 독립적으로 다룰 수 없다는 것**입니다.

### 2.3 직접적인 부모-자식 연결 외의 division 판정 조건
{: id="23-분열은-직접적인-부모-두-자식-모양만-보지-않는다" }

이 절은 7월 14일 당시의 division 채점 규칙을 설명합니다.

최종 점수는 다음과 같습니다.

$$
S
=
J_{\mathrm{edge}}^{\mathrm{adjusted}}
+0.1J_{\mathrm{division}}.
$$

division Jaccard도 영상별 비율의 평균이 아니라 전체 사건을 합친 마이크로 평균입니다.

$$
J_{\mathrm{division}}
=
\frac{\sum_iTP_i^{\mathrm{div}}}
{\sum_i\left(TP_i^{\mathrm{div}}+FP_i^{\mathrm{div}}+FN_i^{\mathrm{div}}\right)}.
$$

공식 division 평가는 예상보다 구조적입니다.
정답 division 하나가 TP가 되려면 하나의 예측 약연결 성분이

1. division 전 단계의 짝지어진 node를 포함하고,
2. 두 딸세포 lineage를 각각 하나 이상 건드리며,
3. 그 node들을 하나의 성분으로 연결하고,
4. 성분 내부에 나가는 edge가 두 개인 예측 갈림점을 포함해야 합니다.

따라서 정답 부모와 정확히 같은 시점의 예측 node가 직접 두 딸에 연결될 필요는 없습니다.
정답과 짝지어지지 않은 중간 갈림점도 성분의 lineage 연결을 완성하면 유효할 수 있습니다.

이 사실은 division 복원을 단순한 다음 frame의 두 번째 edge 추가 문제에서 다음 문제로 바꿉니다.

```text
분열 전 단계와 두 딸세포 lineage를 덮는 연결 성분을 만들되,
간선 FP와 불필요한 노드를 얼마나 적게 추가할 수 있는가?
```

---

## 3. 실험이 알려준 범위

### 3.1 300ep와 400ep 비교가 알려준 것

같은 학습 영상 199개에 두 all-train 모델을 다시 적용한 오류 해부에서는 400ep가 300ep보다 나았습니다.

| 지표 | UNET300 | UNET400 | 변화량 |
| --- | ---: | ---: | ---: |
| edge TP | 121,669 | 122,151 | +482 |
| edge FP | 5,212 | 5,202 | -10 |
| edge FN | 7,214 | 6,732 | -482 |
| 전체 edge Jaccard 대리값 | 0.907334 | 0.910997 | +0.003663 |
| 평균 점수 대리값 | 0.902110 | 0.912574 | +0.010464 |
{: #biohub-table-3 .biohub-table .biohub-numeric style="--c1: 40%; --c2: 20%; --c3: 20%; --c4: 20%; --table-min: 36rem; --label1: '지표'; --label2: 'UNET300'; --label3: 'UNET400'; --label4: '변화량'" }

오류 이유별로도 400ep는 단순히 확률만 높인 모델이 아니었습니다.

| 오류 유형 | UNET300 | UNET400 | 해석 |
| --- | ---: | ---: | --- |
| 짝지어진 node 사이의 누락 edge | 5,535 | 5,384 | 연결 누락 감소 |
| 출발 node 미매칭 FN | 710 | 548 | node matching 개선 |
| 도착 node 미매칭 FN | 709 | 579 | node matching 개선 |
| 양 끝 모두 미매칭 FN | 260 | 221 | 희소 검출 실패 감소 |
{: #biohub-table-4 .biohub-table .biohub-records style="--c1: 38%; --c2: 16%; --c3: 16%; --c4: 30%; --table-min: 36rem; --label1: '오류 유형'; --label2: 'UNET300'; --label3: 'UNET400'; --label4: '해석'" }

이 수치는 all-train checkpoint를 바꾸면서 어떤 오류가 달라졌는지 보여 줬습니다. Public 비교로 고른 UNET400 anchor에서 수정 후보를 설계하는 데는 도움이 됐습니다. 새 정책을 채택하거나 checkpoint 선택을 독립적으로 검증하려면 held-out 예측이 필요했습니다.

---

### 3.2 추가 parameter 탐색을 멈춘 이유
{: id="32-왜-추가-파라미터-탐색을-멈췄는가" }

점수가 정체된 동안 다음 설정을 여러 차례 바꿔 봤습니다.

```text
detection threshold
minimum track length
gap distance and cap
division geometry
Center threshold
TTA aggregation
독립 시드 모델의 혼합 비율
low-margin consensus 게이트
```

설정마다 anchor에서 값을 조금씩 바꿔 보니 점수가 얼마나 달라지고 어느 쪽으로 바꾸면 나빠지는지 알 수 있었습니다.
그러나 비슷한 구성을 반복해서 제출할수록 새로 알 수 있는 사실은 줄었습니다.

예를 들어 고정 혼합이 $$0.901$$을 기록했을 때 다음 중 무엇이 원인인지 Public 점수 하나로는 알 수 없습니다.

1. 보조 모델에 고유한 참 edge가 거의 없습니다.
2. 고유한 참 edge는 있지만 평균 과정에서 희석됐습니다.
3. logit 보정이 달라 ILP가 엉뚱한 후보를 선택했습니다.
4. edge는 좋아졌지만 node 수 보정이나 division 점수가 나빠졌습니다.
5. 실제 차이가 너무 작아 표시된 점수에는 나타나지 않았습니다.

혼합 비율을 한 번 더 바꿔 제출해도 이 원인들을 구별하기는 어렵습니다.
Public 추가 제출 대신 OOF 오류표를 만들면 각 후보의 TP, FP, FN 변화와 영상별 안정성을 직접 볼 수 있습니다.

각 parameter에 최적의 값을 찾았다고 판단한 것은 아닙니다.
다만 **OOF에서 새 근거를 찾을 때까지는 설정을 하나씩 바꾸며 Public LB에 제출하는 실험을 멈추기로 했습니다.**

---

## 4. 엄격한 OOF 설계

![모델 학습, 정책 보정, 최종 graph 평가를 분리하는 검증 설계]({{ site.baseurl }}/assets/img/posts/2026-07-14-biohub-working-note-2/fig-01-validation-roles.svg)
_그림 1. 7월에 계획한 OOF 검증 절차입니다. Epoch를 미리 고정한 fold별 모델로 예측하고, 정책 학습, 보정, 평가에 서로 다른 자료를 써서 최종 graph를 비교합니다. 평가할 embryo는 학습과 모델 선택의 모든 단계에서 제외해야 합니다._

sample $$i$$에 대한 OOF 예측은 그 sample을 학습에 사용하지 않은 모델로 만들어야 합니다.

$$
\hat G_i^{\mathrm{OOF}}
=
P_{\theta_0}
\left(
M_{W_{-k(i)}}(X_i)
\right),
$$

여기서 $$W_{-k(i)}$$는 sample $$i$$가 속한 fold를 제외하고 학습한 가중치입니다.

두 embryo에서 나온 영상이 같은 fold에 섞이지 않도록, embryo별로 영상을 묶어 2-fold로 나눴습니다.
각 모델은 자신이 학습에 사용하지 않은 검증 fold만 예측하고, 전체 학습 영상은 OOF 결과에서 정확히 한 번 나타나야 합니다.

OOF 예측을 만들었다고 해서 정책 선택까지 자동으로 공정해지는 것은 아닙니다.
복원 규칙의 계수와 threshold를 고르는 자료와 최종 순이득을 보고하는 자료도 분리해야 합니다.

$$
\mathcal D_{\mathrm{fit}}\cap\mathcal D_{\mathrm{cal}}
=
\mathcal D_{\mathrm{fit}}\cap\mathcal D_{\mathrm{eval}}
=
\mathcal D_{\mathrm{cal}}\cap\mathcal D_{\mathrm{eval}}
=
\varnothing,
$$

$$
\phi^*
=
\arg\max_{\phi}
S\left(
\mathcal D_{\mathrm{cal}};
R_{\phi}(\hat G^{\mathrm{OOF}})
\right),
\qquad
\text{report }
S\left(
\mathcal D_{\mathrm{eval}};
R_{\phi^*}(\hat G^{\mathrm{OOF}})
\right).
$$

여기서 $$\mathcal D_{\mathrm{fit}}$$은 정책 자체를 학습하는 자료, $$\mathcal D_{\mathrm{cal}}$$은 threshold를 고르는 자료, $$\mathcal D_{\mathrm{eval}}$$은 최종 판정 자료입니다.
자료가 적으면 outer-training 안에서 정책 학습과 보정 역할을 cross-validation으로 나눌 수 있습니다. 그래도 독립적인 embryo는 둘뿐입니다. 아래의 고정 epoch 설계는 checkpoint 선택 문제를 다룹니다. 정책 개발과 평가까지 분리하려면 위에서 정한 자료의 역할도 지켜야 합니다.

<details markdown="1">
<summary>코드: OOF 대상이 빠짐없이 한 번씩 포함됐는지 확인</summary>

```python
from collections import Counter

coverage = Counter()

for fold in folds:
    train_ids = set(split[fold]["train"])
    holdout_ids = set(split[fold]["test"])

    assert train_ids.isdisjoint(holdout_ids)
    assert {embryo_of[m] for m in train_ids}.isdisjoint(
        {embryo_of[m] for m in holdout_ids}
    )

    predictions = predict(
        model=fold_models[fold],
        datasets=sorted(holdout_ids),
    )
    coverage.update(predictions.keys())

assert set(coverage) == set(all_training_ids)
assert all(count == 1 for count in coverage.values())
```

</details>

{% include interactive/article-lab.html id="biohub-folds" preset="roles" %}

### 4.1 외부 검증 fold를 이용한 epoch 선택과 leakage
{: id="41-외부-검증-폴드로-최적-학습-시점을-고르면-oof가-아니다" }

초기 수집 설계에는 중요한 문제가 있었습니다.
학습 중 외부 검증 fold 점수가 가장 좋을 때 저장한 `edge_predictor_best.pth`를 같은 fold의 OOF 예측에 쓰려고 했습니다.
이 경우 각 sample은 가중치 최적화에는 직접 쓰이지 않았지만, **학습 시점을 고르는 데는 사용됐습니다**.

이를 수식으로 쓰면

$$
e^*
=
\arg\max_e
S_{\mathrm{outer}}
\left(W_e\right)
$$

를 구한 뒤 같은 외부 검증 자료에서 $$S_{\mathrm{outer}}(W_{e^*})$$를 보고하는 셈입니다.
이는 고정된 OOF 추정치가 아닙니다.

현재 수집 규칙은 다음처럼 바뀌었습니다.

```text
사전에 100ep를 진단 시점으로 고정한다
각 fold의 checkpoint_last.pth@100을 사용한다
두 fold의 epoch와 split, method를 manifest에서 검증한다
외부 검증 폴드로 최적 checkpoint를 고르지 않는다
```

100ep는 최종 모델의 충분한 학습량을 주장하기 위한 숫자가 아닙니다.
정책 후보와 오류 유형을 보기 위한 **사전 고정 진단 시점**입니다.

### 4.2 200ep를 추가하려면

100ep 결과를 본 뒤 200ep가 좋아 보이는지 같은 외부 검증 fold로 다시 선택하면 다시 leakage가 생깁니다.
유효한 방법은 둘 중 하나입니다.

1. 해당 외부 검증 fold의 결과를 보기 전에 200ep를 고정 시점으로 정합니다.
2. 각 평가 embryo를 뺀 학습 fold 안에 내부 검증 자료를 만들고 epoch 선택은 그 자료에서만 합니다.

두 결과는 `ep_0100`, `ep_0200`처럼 분리 보존해야 합니다.
나중 시점이 앞선 진단을 덮어쓰면 실험의 선택 경로를 복원할 수 없습니다.

---

### 4.3 원시 OOF와 제출 graph OOF의 차이
{: id="43-원시-oof와-제출-그래프-oof는-다르다" }

Temporal UNet과 Transformer가 만든 원시 예측은 최종 제출 graph가 아닙니다.
현재 기준 notebook에는 다음 결정적 단계가 뒤따릅니다.

```text
raw model graph
-> ILP selection
-> motion reassignment
-> 짧은 연결 성분 가지치기
-> one-frame gap recovery
-> safe division repair
-> submission graph
```

원시 fold 예측의 점수는 모델의 검출과 연결 오류를 해부하는 데 유용합니다.
하지만 이를 곧바로 $$0.902$$ 기준 notebook의 OOF 점수라고 부를 수는 없습니다.
같은 운동 보정, 가지치기, 공백 복원, division 복원을 fold별 예측에 다시 실행해야 전체 pipeline을 평가할 수 있습니다. 단계를 맞추는 것만으로 충분하지는 않습니다. 편향 없는 추정을 위해서는 checkpoint와 정책을 고르는 과정도 평가 자료와 분리되어야 합니다.

어느 graph를 평가했는지가 달라지므로, 결과를 해석하기 전에 이 둘부터 구분해야 합니다.

### 4.4 고정한 추론 조건

원시 OOF 수집도 anchor와 다른 검출 분포를 만들지 않도록 다음 설정에 고정했습니다.

| 항목 | 값 |
| --- | --- |
| 검출 threshold | 0.9700 |
| 검출 TTA | XY D4 (8 views) |
| edge 특징 TTA | 원본 특징 맵 |
| pooling kernel | $$3.0\,\mu\mathrm{m}$$ |
| edge activation | softmax |
| edge threshold | 0.5 |
| ILP | 사용 |
| association learned-edge bonus | 1.0 |
{: #biohub-table-5 .biohub-table .biohub-numeric style="--c1: 42%; --c2: 58%; --table-min: 0; --label1: '항목'; --label2: '값'" }

이 표는 현재 replay의 기준 설정입니다. 1편에 기록한 6개 방향 대신 이번에는 XY 평면에서 회전과 반사로 얻는 D4의 8개 변환에 걸쳐 검출 logit을 평균합니다. Association bonus도 $$0.75\,\mu\mathrm{m}$$에서 $$1.0\,\mu\mathrm{m}$$로 바뀌었습니다. $$0.901$$ Center 구성과 $$0.902$$ anchor도 전체 구성이 다르므로, 표시 점수 차이를 이 bonus 하나의 효과로 볼 수는 없습니다.

각 결과에는 다음 값이 함께 기록되어야 합니다.

```text
fold id
train/holdout split hash
weight SHA256
checkpoint epoch
method name
inference profile
prediction dataset list
```

가중치 이름이나 폴더 이름만으로 모델을 식별하면, checkpoint가 늘어날수록 같은 실험을 재현하기 어렵습니다.

---

## 5. OOF 오류를 구조적 사건으로 분해하기

OOF 예측이 모이면 전체 점수와 함께 다음 항목을 차례로 살핍니다.

1. sample별 예측 node 비율
2. edge TP, FP, FN과 보정 전후 Jaccard
3. division TP, FP, FN
4. embryo 계열별 변화
5. 영상별 변화의 부호와 크기
6. 수정 후보별 반사실적 점수 변화

### 5.1 division FN의 구조적 분류
{: id="51-분열-fn의-구조적-분류" }

각 정답 division은 다음 중 하나로 분류할 수 있습니다.

| 분류 | 의미 | 적절한 개입 |
| --- | --- | --- |
| `connected_without_fork` | 세 단계가 같은 성분에 있지만 갈림점이 없습니다. | 제한된 두 번째 나가는 edge |
| `stages_disconnected` | 필요한 node는 있으나 lineage 단계가 끊겼습니다. | edge 하나로 갈림점까지 생기는지 먼저 확인 |
| `missing_pre_stage` | division 전 단계 검출이 없습니다. | 검출 모델 또는 Center 특징 |
| `missing_daughter_lineage` | 한 딸세포 lineage가 검출되지 않았습니다. | 검출 개선; graph만으로 억지 복원 금지 |
| `fork_assignment_conflict` | 갈림점은 있으나 다른 사건에 대응합니다. | 사건 단위 배정 모델 |
| `no_matched_nodes` | 안전하게 연결할 근거가 없습니다. | 개입하지 않음 |
{: #biohub-table-6 .biohub-table .biohub-records style="--c1: 34%; --c2: 36%; --c3: 30%; --table-min: 0; --label1: '분류'; --label2: '의미'; --label3: '적절한 개입'" }

이 분류가 중요한 이유는 모든 division FN을 같은 연산자로 고칠 수 없기 때문입니다.
예를 들어 `connected_without_fork`에는 edge 하나가 충분할 수 있지만, `missing_daughter_lineage`에 같은 연산을 적용하면 FP만 늘어납니다.

### 5.2 graph 수정 후보를 평가하는 objective
{: id="52-그래프-수정-후보를-평가하는-목적함수" }

복원 연산자 $$R$$의 가치는 추가한 참 edge 수만으로 정하지 않습니다.

$$
\Delta S_R
=
\Delta J_{\mathrm{edge}}^{\mathrm{adjusted}}
+0.1\Delta J_{\mathrm{division}}.
$$

division 하나를 살리면서 잘못된 edge를 여러 개 추가하거나 node 수 보정을 크게 손상하면 최종 점수는 내려갈 수 있습니다.
반대로 edge Jaccard 변화가 작더라도 정확한 갈림점 하나가 여러 단계의 division 조건을 완성할 수 있습니다.

또한 graph 수정의 효과는 일반적으로 더할 수 없습니다.

$$
\Delta S(R_1\cup R_2)
\ne
\Delta S(R_1)+\Delta S(R_2).
$$

두 수정이 같은 연결 성분, 같은 division 사건, 같은 Jaccard 분모를 함께 바꿀 수 있기 때문입니다.
따라서 개별 후보의 점수뿐 아니라 동시에 허용할 수정 집합의 순서와 상호작용도 공식 점수로 다시 계산해야 합니다.

---

## 6. OOF에서 검증할 graph 정책
{: id="6-oof에서-검증할-그래프-정책" }

### 6.1 보수적인 edge 교체
{: id="61-보수적인-간선-교체" }

현재 기준 graph의 모든 edge를 다시 만드는 모델은 위험합니다.
첫 번째 정책에서는 다음 frame으로 이어지는 기존 edge 가운데 일부만 골라 도착 node를 바꿨습니다.

출발 node $$i$$의 다음 frame 후보 집합을 $$G_i$$라 하고, 후보 $$j$$의 점수를 $$s_{ij}$$라 합시다.
그룹 단위 objective는

$$
\mathcal L_i
=
\log\sum_{j\in G_i}\exp(s_{ij})
-
\log\sum_{j\in G_i:y_{ij}=1}\exp(s_{ij})
$$

로 쓸 수 있습니다. 이 식은 정답 후보가 적어도 하나 있을 때만 정의됩니다($$\sum_{j\in G_i} y_{ij}\ge1$$). 주석이 없거나 정답을 알아도 후보에 포함되지 않은 그룹은 이 loss에서 제외합니다.

특징에는 원시 영상 전체 대신 현재 오류와 직접 관련된 값을 넣습니다.

$$
x_{ij}=
\left[
p_{ij},
d_{\mathrm{raw}},
d_{\mathrm{motion}},
\operatorname{rank}_{ij},
|G_i|,
\deg^+(i),
\deg^-(j),
\rho_i,
\rho_j,
t_{\mathrm{norm}},
\ldots
\right].
$$

기준 운동 배정 점수는 다음 비용의 음수로 볼 수 있습니다.

$$
A_{ij}
=
-\left(
d_{\mathrm{motion}}
+0.05d_{\mathrm{raw}}
-(1.0\,\mu\mathrm{m})p_{ij}
\right).
$$

순위 모델이 고른 도착 node $$r$$과 기준 도착 node $$a$$를 비교해

$$
\Delta s=s_{ir}-s_{ia},
$$

$$
\Delta A=\max(0,A_{ia}-A_{ir})
$$

를 계산합니다.
교체는 OOF에서 이득 precision, harmful-change rate, 영상별 안정성 조건을 모두 통과하고 적용량 상한도 지킬 때만 허용합니다.

<details markdown="1">
<summary>코드: 연쇄 변경을 막는 보수적 교체</summary>

```python
def can_replace(proposal, graph, frozen_claims, policy):
    source = proposal.source
    current = proposal.current_target
    alternative = proposal.alternative_target

    if graph.out_degree(source) != 1:
        return False
    if graph.in_degree(current) != 1:
        return False
    if alternative in frozen_claims:
        return False
    if proposal.rank_margin < policy.min_rank_margin:
        return False
    if proposal.anchor_penalty > policy.max_anchor_penalty:
        return False
    return True

def select_replacements(proposals, graph, frozen_claims, policy):
    reserved = set(frozen_claims)
    edited_sources = set()
    for p in sorted(proposals, key=lambda p: -p.rank_margin):
        if p.source in edited_sources or p.alternative_target in reserved:
            continue
        if can_replace(p, graph, frozen_claims, policy):
            reserved.add(p.alternative_target)
            edited_sources.add(p.source)
            yield p
```

</details>

중요한 제한은 다음과 같습니다.

- node를 추가하지 않습니다.
- division을 만들지 않습니다.
- 이미 점유된 도착 node를 빼앗지 않습니다.
- 교체 결과를 다음 교체의 입력으로 사용하지 않습니다.
- OOF 보정이 실패하면 정책은 `enabled=false`로 저장합니다.

마지막 조건은 의도적입니다.
제출 후보를 만들기 위해 실패한 OOF threshold를 손으로 완화하면 OOF를 만든 목적이 사라집니다.

---

### 6.2 division 사건 복원
{: id="62-분열-사건-복원" }

division 오류의 다수가 `connected_without_fork`라면 가장 작은 수정은 두 번째 나가는 edge 하나를 더하는 것입니다.
후보는 다음 조건으로 제한할 수 있습니다.

```text
같거나 인접한 분열 허용 시점
두 딸 후보의 충분한 공간 분리
부모 운동과 양립하는 이동량
각 딸의 후속 continuation
기존 in-degree와 out-degree 제약
영상별 및 그래프별 수정 상한
```

`stages_disconnected`라면 부모가 한쪽 딸과 이미 이어져 있는지부터 확인합니다. 다른 쪽 딸의 track에 부모가 없다면 edge 하나로 두 track을 잇고 갈림점도 만들 수 있습니다. 연결과 분기를 따로 복원해야 할 때는 잘못된 edge를 추가할 위험이 더 크므로 거리만으로 결정하기 어렵습니다.

필요하다면 사건 단위 점수기를 학습할 수 있습니다.

$$
z_{p,d_1,d_2}
=
\left[
q_{p,d_1},
q_{p,d_2},
r_{\mathrm{motion},1},
r_{\mathrm{motion},2},
d(d_1,d_2),
c_{d_1},
c_{d_2},
\rho_p,
t_{\mathrm{norm}}
\right].
$$

여기서 $$q$$는 학습된 edge 근거, $$r_{\mathrm{motion}}$$은 운동 잔차, $$d(d_1,d_2)$$는 딸 사이 거리, $$c$$는 필요한 경우에만 쓰는 OOF Center 근거입니다.

사건 점수는

$$
P(y_{p,d_1,d_2}=1\mid z)
=
\sigma(h_\phi(z))
$$

로 표현할 수 있습니다.
이 모델의 목표는 모든 division을 더 많이 만드는 것이 아니라, **edge 손실보다 division 이득이 큰 최소 graph 수정만 선택하는 것**입니다.

---

## 7. 보조 모델을 다시 쓸 조건
{: id="7-보조-모델을-언제-다시-사용할-것인가" }

### 7.1 Center 모델

Center 모델은 모든 검출 node를 합치는 용도나 일괄 거부 규칙으로는 안정적이지 않았습니다.
하지만 OOF 오류 해부에서 `missing_pre_stage`와 `missing_daughter_lineage`가 충분히 많다면 다시 중요한 특징이 됩니다.

그때 필요한 것은 all-train Center의 점수가 아니라, 해당 모델의 학습에서 제외된 영상에 대한 Center 점수입니다.
그 점수를 gap 또는 division 사건 모델의 한 특징으로 넣습니다.

```text
그래프와 운동 근거
+ 학습에서 제외한 영상의 Center 근거
-> 사건 단위 판정
```

Center가 낮다는 이유만으로 후보를 거부하지 않고, graph 근거가 약한 곳에서 높은 Center 점수를 추가 양성 증거로 쓰는 원칙은 유지합니다.

### 7.2 독립 seed와 모델 혼합
{: id="72-독립-시드와-모델-혼합" }

독립 seed의 가치는 평균 점수보다 **고유하게 맞힌 사건**에 있습니다.
두 모델 $$(A,B)$$의 상보성은 다음 표로 먼저 봅니다.

| anchor | 보조 모델 | 의미 |
| --- | --- | --- |
| 정답 | 정답 | 안전한 합의 |
| 정답 | 오답 | 모델 혼합이 anchor를 훼손할 수 있는 구간 |
| 오답 | 정답 | 보조 모델이 회수할 수 있는 핵심 구간 |
| 오답 | 오답 | 단순 ensemble로 해결하기 어려운 구간 |
{: #biohub-table-7 .biohub-table .biohub-records style="--c1: 20%; --c2: 20%; --c3: 60%; --table-min: 0; --label1: 'anchor'; --label2: '보조 모델'; --label3: '의미'" }

이상적인 선택기가 사건마다 둘 중 맞는 모델을 고른다고 가정해 보겠습니다.
이 선택기의 점수와 가장 좋은 단일 모델 점수의 차이를 **oracle gain(정답을 보고 선택했을 때의 이득)**이라고 부를 수 있습니다.

$$
U_{\mathrm{oracle}}
=
S_{\mathrm{oracle}(A,B)}
-
\max(S_A,S_B).
$$

이 oracle은 고정된 후보 집합 안에서 두 모델이 서로 다른 정답 사건을 제공하는지 보여 줍니다. 이득이 작으면 그 선택기로 성능을 더 높이기는 어렵습니다. 다른 혼합 방식도 마찬가지라고 단정할 수는 없습니다. 이득이 크면 선택기나 보정을 시험할 이유가 생깁니다. 그래도 학습한 모델이 oracle의 선택을 재현할 수 있는지는 별도 문제입니다.

따라서 OOF 이후의 모델 혼합 실험은 다음 최적화가 되어야 합니다.

$$
(\alpha^*,\theta^*)
=
\arg\max_{\alpha,\theta}
S_{\mathrm{OOF}}
\left(
g_\alpha(f_A,f_B),
\theta
\right),
$$

단, $$(\alpha,\theta)$$를 고른 자료와 최종 성능을 평가하는 자료를 다시 분리해야 합니다.

---

## 8. 확인된 사실과 남은 가설
{: id="8-무엇이-확인됐고-무엇이-아직-가설인가" }

### 8.1 확인된 사실

1. 현재 기준 보정 주변의 한 축 parameter 탐색은 큰 Public 점수 상승을 만들지 못했습니다.
2. 400ep all-train 모델은 300ep보다 표본 제 edge 오류 구조가 좋습니다.
3. 애매한 공백에만 Center 조건을 적용했을 때가 모든 공백에 거부 규칙을 적용했을 때보다 Public 점수가 높았습니다. 독립적인 자료에서 신뢰성을 추정한 결과는 아닙니다.
4. 시험한 고정 TTA와 독립 seed 혼합은 기존 anchor를 넘지 못했습니다.
5. 공식 점수에는 node 수, edge, division 연결 성분의 효과가 함께 반영됩니다.

### 8.2 다음 실험을 위한 가설

1. 단일 threshold 탐색 다음으로 새로운 graph 판단 규칙을 시험할 이유가 생겼습니다. 어느 쪽의 성공 가능성이 더 높은지는 아직 비교하지 못했습니다.
2. division 사건 단위 복원이나 보수적인 edge 교체는 현재 pipeline과 상보적일 수 있습니다.
3. 이미 시험한 전역 평균의 대안으로, 불확실한 사건을 가려내는 선택기에 보조 모델의 출력을 넣어 볼 수 있습니다.
4. 후처리까지 함께 보정한 모델 혼합은 아직 기각되지 않았습니다.

### 8.3 엄격한 OOF가 끝나야 답할 수 있는 질문

1. 기준 graph와 동등한 후처리를 재실행한 미사용 영상 점수는 얼마인가요?
2. division FN은 어떤 구조적 유형에 집중되어 있나요?
3. edge 교체 순위 모델이 두 embryo 계열에서 모두 순이득을 내나요?
4. Center는 graph와 운동 특징을 조건으로 둔 뒤에도 추가 정보를 주나요?
5. 독립 seed에는 oracle gain이 있나요?
6. 100ep fold 모델은 오류 유형을 안정적으로 보여 줄 만큼 충분히 학습됐나요?

이 세 범주를 섞지 않는 것이 중요합니다.
“가능성이 높다”는 문장을 “검증됐다”로 바꾸는 순간, 다음 실험은 다시 leaderboard 추측이 됩니다.

---

## 9. OOF 정책의 승격 조건

OOF에서 점수가 조금 올랐다는 이유만으로 바로 제출하지 않습니다.
graph 수정 정책은 다음 조건을 모두 통과해야 합니다.

1. 공식 구현으로 계산한 결합 점수 $$\Delta S$$가 양수입니다.
2. 두 embryo 계열 중 어느 쪽도 합산 점수가 내려가지 않습니다.
3. 개선이 한두 영상이 아니라 여러 영상에 분포합니다.
4. node 수 보정이 큰 보정 전 edge Jaccard 손실을 가리고 있지 않습니다.
5. 수정한 node와 edge의 절대 수 및 비율이 제한되어 있습니다.
6. 특징 생성과 제출 실행 코드의 좌표계, 물리 단위, 후보 조건이 같습니다.
7. 학습 시점 선택, 정책 학습, threshold 보정, 최종 평가는 서로 필요한 만큼 분리되어 있습니다.

영상 단위 재표본화는 이 평가 묶음 안의 안정성을 보는 보조 진단입니다. 아래 코드는 영상별 변화량의 단순 평균을 재표본화합니다. 공식 점수의 신뢰구간을 구하려면 매번 edge 분모, node 보정, 전체 division TP, FP, FN을 다시 집계해야 합니다. 어느 방식도 embryo가 둘뿐이라는 한계나 같은 자료로 후보를 거듭 선택한 편향을 없애 주지는 않습니다.

<details markdown="1">
<summary>코드: 공식 집계와 구분한 영상 평균 진단</summary>

```python
import numpy as np

def paired_bootstrap(delta_by_video, repeats=5000, seed=2026):
    values = np.asarray(delta_by_video, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(repeats, len(values)), replace=True)
    means = samples.mean(axis=1)
    return {
        "mean": float(values.mean()),
        "fraction_positive_draws": float((means > 0).mean()),
        "q025": float(np.quantile(means, 0.025)),
        "q975": float(np.quantile(means, 0.975)),
    }
```

</details>

---

## 10. 7월 14일의 실행 상태와 이후 계획

7월 14일 당시 OOF 학습은 다음 조건으로 진행 중이었습니다.

```text
방법: 2폴드 TemporalUNet3D + 연결 Transformer
난수 시드: 271828
분할: 배아 계열을 분리한 2폴드
첫 진단 시점: 100ep로 사전 고정
OOF 가중치: checkpoint_last.pth@100
외부 검증 폴드의 최고점 checkpoint: 사용하지 않음
```

수집 코드와 분석 코드는 학습 도중에 보강했지만, 학습 자료, 분할, 난수 seed, loss function, 최적화 방법, 데이터 증강, 목표 학습 횟수는 바꾸지 않았습니다.
변경된 부분은 학습 이후의 고정 시점 검증과 예측 수집입니다.
따라서 당시 진행 중이던 학습은 유지하고, 이후 예측 수집 단계부터 변경한 규칙을 적용하기로 했습니다.

두 fold가 끝나면 다음 순서로 진행합니다.

```text
1. 폴드별 고정 시점 checkpoint 검증
2. 검증 폴드 대상 범위와 가중치 해시 검증
3. 원시 OOF 예측 수집
4. 공식 간선, 분열 오류 구조 계산
5. 기준 노트북의 결정론적 그래프 처리 단계 재실행
6. 간선 교체와 분열 복원 후보 평가
7. 배아, 영상별 안정성 검증
8. 통과한 정책만 all-train 400ep anchor에 이식
```

100ep fold 모델은 오류를 분석하고 정책 후보를 추리는 용도였으며, 최종 예측에는 all-train 모델을 쓸 계획이었습니다. 그 사이의 이식도 검증해야 했습니다. 가중치가 바뀌면 logit, 선택되는 node, 복원 후보가 함께 달라질 수 있습니다.

$$
\text{OOF models}
\rightarrow
\text{policy selection},
$$

$$
\text{all-train model}
\rightarrow
\text{final prediction}.
$$

---

## 마무리

동점이 반복될수록 추가로 시험해 볼 만한 설정도 줄었습니다. 다음에는 고정 epoch의 fold 예측을 만들어 graph 전체를 비교해야 했습니다. 오류 유형과 comparator를 분명히 정하고, 학습, 보정, 평가에 쓰는 자료를 나누면 제안한 복원 중 무엇을 이어 갈 만한지 판단할 수 있을 것입니다.

시리즈:

- [1편: Lineage Graph 학습과 평가 지표에 맞춘 후처리]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs-KR/)
- **2편: Public 점수가 멈췄을 때 - OOF 기반 오류 분석**
{% assign biohub_series_item = site.posts | where: "slug", "BioHub-Cell-Tracking-Working-Note-3-What-the-OOF-Machine-Refused-KR" | first %}
{% if biohub_series_item %}
- [3편: OOF 검증으로 걸러낸 후보들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-3-What-the-OOF-Machine-Refused-KR/)
{% endif %}
{% assign biohub_series_item = site.posts | where: "slug", "BioHub-Cell-Tracking-Working-Note-4-Why-the-Largest-Local-Gain-Did-Not-Show-on-the-Board-KR" | first %}
{% if biohub_series_item %}
- [4편: Local 검증에서 놓친 세 가지 조건]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-4-Why-the-Largest-Local-Gain-Did-Not-Show-on-the-Board-KR/)
{% endif %}
{% assign biohub_series_item = site.posts | where: "slug", "BioHub-Cell-Tracking-Working-Note-5-A-Local-Optimum-Built-One-Step-at-a-Time-KR" | first %}
{% if biohub_series_item %}
- [5편: Graph를 고정했을 때 검증할 수 없었던 것들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-5-A-Local-Optimum-Built-One-Step-at-a-Time-KR/)
{% endif %}
{% assign biohub_series_item = site.posts | where: "slug", "BioHub-Cell-Tracking-Working-Note-6-When-Local-Validation-Ran-a-Different-Pipeline-KR" | first %}
{% if biohub_series_item %}
- [6편: Local 검증과 제출 pipeline이 달랐던 이유]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-6-When-Local-Validation-Ran-a-Different-Pipeline-KR/)
{% endif %}
{% assign biohub_series_item = site.posts | where: "slug", "BioHub-Cell-Tracking-Working-Note-7-Deciding-by-Logic-and-What-Validation-Must-Reproduce-KR" | first %}
{% if biohub_series_item %}
- [7편: 같은 코드로도 검증이 어긋나는 이유]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-7-Deciding-by-Logic-and-What-Validation-Must-Reproduce-KR/)
{% endif %}
{% assign biohub_series_item = site.posts | where: "slug", "BioHub-Cell-Tracking-Working-Note-8-What-Went-Into-Choosing-the-Final-Two-KR" | first %}
{% if biohub_series_item %}
- [8편: 최종 제출을 고를 때 고민한 것들]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-8-What-Went-Into-Choosing-the-Final-Two-KR/)
{% endif %}
