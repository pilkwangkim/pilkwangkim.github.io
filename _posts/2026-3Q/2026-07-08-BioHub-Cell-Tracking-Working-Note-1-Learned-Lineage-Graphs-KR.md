---
title: "BioHub Cell Tracking 작업 기록 1: Lineage Graph 학습과 평가 지표에 맞춘 후처리"
date: 2026-07-11 21:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, biohub, cell-tracking, graph-repair, ilp, lineage-reconstruction, microscopy, unet, working-note]
math: true
last_modified_at: 2026-09-23
pin: false
image:
  path: /assets/img/posts/2026-07-08-biohub-working-note-1/cover.png
  alt: "BioHub Cell Tracking 작업 기록 1: Lineage Graph 학습과 평가 지표에 맞춘 후처리"
published: true
topic: biohub
lang: ko
translation_key: biohub-01
series: biohub
series_order: 1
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
- 배경 기사: [Biohub Calls on AI Community to Transform 3D Cell Tracking](https://network.febs.org/posts/biohub-calls-on-ai-community-to-transform-3d-cell-tracking)
- 영문판: [BioHub Cell Tracking Working Note 1: Learned Lineage Graphs and Metric-Aware Repair]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-1-Learned-Lineage-Graphs/)
- 후속 글: [BioHub Cell Tracking 작업 기록 2: Public 점수가 멈췄을 때 - OOF 기반 오류 분석]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-2-OOF-Structural-Diagnostics-KR/)

</details>

<details markdown="1">
<summary>관련 공개 notebook</summary>

- [Biohub Cell Tracking: Data Model, EDA, Baseline](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-data-model-eda-baseline)
- [Biohub Cell Tracking: Learned Graph w Gap Recovery](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-learned-graph-w-gap-recovery)
- [Biohub Cell Tracking: Blend Preprocessings](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-blend-preprocessings)

</details>

> **시리즈 소개.** BioHub는 3D microscopy 영상에서 세포의 lineage graph를 복원하는 대회입니다. 학습용 label은 두 embryo에서 촬영한 영상 199편에 붙어 있습니다. Hidden test는 학습에 쓰지 않은 embryo로 구성하며, 그중 29%는 Public 점수에, 나머지 71%는 Private 점수에 반영합니다. 각 편은 당시 기록을 따르며 나중에 확인한 사실과 회고는 따로 표시했습니다.
{: .prompt-info }

> **나중에 확인한 내용 - 2026-09-23.** 7월 18일부터 division metric의 matching 조건이 더 엄격해졌습니다. Public 점수 차이가 ±0.002 이내면 동점으로 보는 기준은 9월 5-6일에 정했습니다. 7월에는 이 기준으로 제출을 고르지 않았습니다.
{: .prompt-info }

처음에는 영상에서 세포의 중심을 찾고 다음 시점의 가장 가까운 세포와 연결했습니다. 이후에는 모델이 예측한 lineage graph에서 근거가 충분한 연결만 복원했습니다. 7월 11일 무렵에는 모델을 평가할 기준이 분명해졌습니다. Detector나 edge의 점수가 올라도 후처리까지 마친 graph에서 제대로 추적한 세포가 늘어야 의미가 있었습니다.

Graph $$G=(V,E)$$에서 node는 한 시점에 검출한 세포이고, edge는 서로 다른 시점의 세포를 잇는 연결입니다. 세포가 분열하면 하나의 parent node에서 두 daughter node로 갈라집니다. Annotation이 드물어 영상에 뚜렷하게 보이는 세포에도 정답 표시가 없을 수 있습니다. 반대로 중간 시점의 세포 하나만 놓쳐도 lineage 전체가 끊어질 수 있지요. 학습 방법과 복원 규칙을 정할 때 두 조건을 함께 고려해야 합니다.

7월 11일까지는 이 pipeline으로 초기 Public 점수를 확인했습니다. 각 영상을 학습에서 제외한 뒤 예측하는 out-of-fold(OOF) 평가는 당시 설계 단계였고, 결과는 아직 나오지 않았습니다.

![중간 시점의 검출 누락과 두 딸세포로 갈라지는 division을 나타낸 lineage graph]({{ site.baseurl }}/assets/img/posts/2026-07-08-biohub-working-note-1/fig-01-lineage-repair.svg)
_그림 1. Gap repair는 빠진 node와 연결을 복원합니다. 그림 아래쪽의 division repair는 이미 검출한 딸세포의 track을 부모 세포와 다시 잇습니다._

---

## 1. 대회와 문제 설정

이 대회에서는 제브라피시 embryo의 3차원 형광 현미경 영상에서 세포를 추적합니다.
각 sample은 짧은 3차원 시계열 영상입니다. 알고리즘은 시점마다 세포를 검출하고, 여러 시점에 걸쳐 같은 세포를 연결하고, 세포가 둘로 갈라지는 division까지 lineage graph에 표시해야 합니다.

발생 과정을 이해하려면 세포의 위치뿐 아니라 이동과 division, 세대를 잇는 lineage를 함께 추적해야 합니다.
하지만 실제 3차원 현미경 영상은 세포가 조밀하고 잡음이 많으며, 축마다 해상도가 다릅니다. 세포의 외형도 서로 비슷합니다.
세포는 움직이며 모양이 바뀌고, 흐려지거나 다른 세포와 가까워졌다가 둘로 갈라집니다. 사람이 전 과정을 추적하기에는 금세 한계가 옵니다.

입력 영상의 배열 구조와 물리적 축척은 다음과 같습니다.

```text
sample.zarr/
  0/
    zarr.json
    c/{t}/0/0/0

shape: usually (T, Z, Y, X)
dtype: uint16
voxel scale:
  z = 1.62500 microns / voxel
  y = 0.40625 microns / voxel
  x = 0.40625 microns / voxel
```

학습 sample에는 GEFF 형식의 희소한 lineage 주석이 제공됩니다.

```text
sample.geff/
  nodes/ids
  nodes/props/t/values
  nodes/props/z/values
  nodes/props/y/values
  nodes/props/x/values
  edges/ids
```

학습 데이터에서 특히 주의할 점은 **annotation이 드물다**는 것입니다.
영상에 보이는 모든 세포가 모든 frame에 표시되어 있지는 않습니다.
따라서 일반적인 밀집 분할 검증만으로는 모델의 장단점을 제대로 판단하기 어렵습니다.
영상에서 실제 세포를 정확히 찾더라도 그 자리에 정답 node가 없으면 평가할 때 짝을 찾지 못합니다.
결국 평가는 graph 단위로 해야 하며, 후처리도 false positive를 억제하는 쪽으로 설계해야 합니다.

최종 제출물은 CSV 파일 하나입니다. 각 행은 node 또는 edge를 나타냅니다.

```text
id,dataset,row_type,node_id,t,z,y,x,source_id,target_id
0,44b6_xxxx,node,1,0,32,128,128,-1,-1
1,44b6_xxxx,node,2,1,33,130,125,-1,-1
2,44b6_xxxx,edge,-1,-1,-1,-1,-1,1,2
```

node 행은 세포 검출 결과를, edge 행은 시간축 연결을 나타냅니다.
평가기는 이 CSV를 하나의 graph로 해석합니다.

---

## 2. 평가 지표가 graph 설계에 미치는 영향
{: id="2-평가지표가-그래프-설계에-미치는-영향" }

평가기는 먼저 각 시점에서 예측 node와 정답 node를 중심점 사이의 물리적 거리로 짝짓습니다.
voxel의 축척이 방향마다 다르므로, 거리는 반드시 마이크로미터 단위로 계산해야 합니다.

$$
d_{\mu m}(i,j)
=
\sqrt{
(1.625\Delta z)^2
+
(0.40625\Delta y)^2
+
(0.40625\Delta x)^2
}.
$$

두 node의 거리가 다음 한계 안에 있을 때만 짝을 이룰 수 있습니다.

$$
d_{\mu m}(i,j) \le 7.0.
$$

이 반경 안에 들어온 쌍이 모두 정답이 되는 것은 아닙니다.
평가기는 frame $$t$$마다 허용 거리 안의 후보로 최적 이분 matching을 만들며, 한 node는 반대편의 node 하나와만 짝을 이룰 수 있습니다.

$$
m_{ij}\in\{0,1\},
\qquad
\sum_jm_{ij}\le1,
\qquad
\sum_im_{ij}\le1,
\qquad
m_{ij}=0\ \text{if}\ d_{\mu m}(i,j)>7.
$$

예측 edge의 양 끝 node가 모두 정답 node와 짝을 이루고, 대응된 두 정답 node 사이에 실제 edge가 있을 때만 true positive로 인정됩니다.
대응된 정답 edge를 놓치면 false negative가 됩니다.
false positive로 세는 경우는 두 가지입니다. 예측 edge의 도착 node가 정답과 일치하지만 정답에서는 다른 node에서 출발했거나, 출발 node가 정답과 일치하지만 정답에서는 다른 node에 도착한 경우입니다.
희소한 annotation 바깥의 예측 edge처럼 그 밖의 edge는 평가에서 무시합니다.
sample $$i$$의 기본 edge 점수는 Jaccard 지수입니다.

$$
J_{\text{edge},i}
=
\frac{TP_i}{TP_i+FP_i+FN_i}.
$$

node 수 보정도 sample별로 적용됩니다.
예측 node 수를 $$N_{\text{pred},i}$$, 주석되지 않은 세포까지 포함해 제공되는 전체 세포 수의 거친 추정치를 $$N_{\text{total},i}$$라 두면 상대 오차는 다음과 같습니다.

$$
r_i
=
\frac{N_{\text{pred},i}-N_{\text{total},i}}
{N_{\text{total},i}}.
$$

공식 설명의 계수 $$a=0.1$$을 적용한 sample별 보정 점수는

$$
J_{\text{adj},i}
=
\max\left(
0,
J_{\text{edge},i}(1-0.1r_i)
\right)
$$

입니다.
node를 많이 예측하면 $$r_i>0$$이므로 감점되고, 적게 예측하면 보정 계수가 1보다 커질 수 있습니다.
그렇다고 node를 줄이기만 하면 유리한 것은 아닙니다.
빠진 node는 연결 가능한 참 edge를 함께 없애 $$FN_i$$를 늘리기 때문입니다.

전체 edge 점수를 구할 때는 sample마다 가중치가 다릅니다.
각 sample의 edge Jaccard 분모

$$
D_i=TP_i+FP_i+FN_i
$$

로 가중합니다.

$$
J_{\text{edge}}^{\text{adjusted}}
=
\frac{\sum_i D_iJ_{\text{adj},i}}
{\sum_i D_i}.
$$

예를 들어 두 영상의 분모가 각각 90과 10이면 가중치는 9 대 1입니다. 보정 점수가 각각 0.8과 0.5라면 전체 점수는 (90 × 0.8 + 10 × 0.5) / 100 = 0.77입니다. 두 점수의 단순 평균인 0.65와 차이가 나는 이유는 첫 번째 영상이 전체 분모의 90%를 차지하기 때문입니다.

division 점수는 별도로 계산합니다. 아래는 7월 초에 적용하던 규칙입니다.
정답의 division은 lineage graph의 갈림점으로 나타납니다.
세포가 실제로 갈라져 보이는 시점에는 주관성이 있으므로, 공식 평가는 정답 시점 앞뒤 한 frame의 차이를 허용합니다.
예측 graph가 division 직전 구간과 두 딸세포 lineage를 모두 포착해야 division을 맞힌 것으로 봅니다.
구체적으로는 edge의 방향을 무시했을 때 하나로 이어지는 부분(weakly connected component) 안에 분열 전의 세포와 두 딸세포의 lineage가 모두 들어가야 합니다. 그 안에는 나가는 edge가 두 개인 갈림점도 있어야 합니다.
그 갈림점이 정답의 division node와 직접 짝지어질 필요는 없습니다.
division 항은 모든 sample의 사건 수를 먼저 합친 뒤 비율을 계산합니다(micro-average).

$$
J_{\text{division}}
=
\frac{\sum_i TP_i^{\text{div}}}
{\sum_i\left(TP_i^{\text{div}}+FP_i^{\text{div}}+FN_i^{\text{div}}\right)}.
$$

최종 점수는 두 항의 합입니다.

$$
S
=
J_{\text{edge}}^{\text{adjusted}}
+0.1J_{\text{division}}.
$$

이 수식에서 세 가지 설계 원칙을 바로 얻을 수 있습니다.

| 채점 기준 | 모델링에 미치는 영향 |
| --- | --- |
| 높은 edge Jaccard 비중 | 밝은 점의 수보다 연결의 정확도가 중요 |
| 과도한 node 예측에 대한 감점 | 고립된 잡음 node와 짧은 조각이 오히려 불리할 가능성 |
| 작지만 0보다 큰 division 가중치 | 올바르게 복원한 division의 이득이 잘못 추가한 division과 edge의 손실보다 커야 함 |
{: #biohub-table-1 .biohub-table .biohub-records style="--c1: 32%; --c2: 68%; --table-min: 0; --label1: '채점 기준'; --label2: '모델링에 미치는 영향'" }

따라서 제출 논리는 다음 방향으로 정리되었습니다.

```text
충분한 노드를 찾는다
간선을 정확히 고른다
기하학적 근거가 있는 그래프 오류만 복원한다
참 간선을 만들 가능성이 낮은 짧은 조각은 제거한다
```

---

{% include interactive/article-lab.html id="biohub-lineage" %}

## 3. 좌표계와 graph 표현
{: id="3-좌표계와-그래프-표현" }

구현에서 가장 중요한 원칙은 graph 연산에는 원본 voxel 좌표를 쓰되, 거리 비교 직전에만 마이크로미터로 변환하는 것입니다.

<details markdown="1">
<summary>코드: 물리 좌표계 변환</summary>

```python
import numpy as np

VOXEL_SCALE_UM = np.array([1.625, 0.40625, 0.40625], dtype=np.float32)

def distance_um(a_zyx, b_zyx):
    a = np.asarray(a_zyx, dtype=np.float32)
    b = np.asarray(b_zyx, dtype=np.float32)
    return float(np.linalg.norm((a - b) * VOXEL_SCALE_UM))

def within_match_gate(a_zyx, b_zyx, gate_um=7.0):
    return distance_um(a_zyx, b_zyx) <= gate_um
```

</details>

이 간단한 규칙만으로도 많은 오류를 막을 수 있습니다.
$$z$$ 축의 간격은 $$x,y$$ 축보다 약 네 배 큽니다.
voxel 인덱스에 유클리드 거리를 바로 적용하면 연결 허용 범위가 실제 공간에서 왜곡됩니다.

---

## 4. 첫 baseline: 고전적 중심점 검출과 최근접 연결
{: id="4-첫-기준선-고전적-중심점-검출과-최근접-연결" }

이 단계의 데이터 구조, 탐색적 분석, 고전적 baseline은 공개 notebook
[Biohub Cell Tracking: Data Model, EDA, Baseline](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-data-model-eda-baseline)에 정리했습니다.

첫 baseline은 의도적으로 단순하게 만들었습니다.

```text
3차원 프레임을 읽는다
-> 밝기 범위를 정규화한다
-> 밝은 국소 최댓값을 찾는다
-> 중심점을 보정한다
-> 물리 거리 기반 NMS로 중복을 제거한다
-> 이웃한 프레임을 Hungarian matching으로 연결한다
-> 노드와 간선을 기록한다
```

이 baseline의 목적은 높은 점수가 아니라 평가 지표의 성질을 확인하는 것이었습니다.
node 수가 급증하면 점수가 떨어졌고, 연결 허용 범위를 넓히면 거짓 edge가 쌓였습니다.
경계의 봉우리를 그대로 두면 한 frame짜리 잡음 성분이 많아졌습니다.

중요했던 보정 단계는 다음과 같습니다.

1. **밝기 가중 중심점 보정**

   거칠게 찾은 봉우리 주변의 국소 영역 $$W$$에서 중심 좌표를 다시 계산합니다.

   $$
   \hat{\mathbf r}
   =
   \frac{
   \sum_{\mathbf r\in W}
   \mathbf r
   \max(I(\mathbf r)-P_{20}(I_W),0)
   }{
   \sum_{\mathbf r\in W}
   \max(I(\mathbf r)-P_{20}(I_W),0)
   }.
   $$

2. **물리 거리 기반 NMS**

   중심점 보정 뒤 같은 세포 주변으로 모인 봉우리 중 가장 강한 하나만 남깁니다.

   $$
   d_{\mu m}(i,j) < r_{\text{nms}},
   \quad s_i\ge s_j
   \Longrightarrow
   j\text{를 제거한다}.
   $$

3. **frame별 후보 수 안정화**

   한 frame에서 threshold가 무너지면 거짓 node가 대량으로 생길 수 있습니다.
   이전 frame의 개수를 기준으로 남길 후보 수 $$K_t$$에 상한을 둡니다.

   $$
   K_t
   =
   \min
   \left(
   N_t,
   \left\lceil \alpha N_{t-1}+\beta \right\rceil
   \right).
   $$

   검출 강도가 높은 순서대로 $$K_t$$개만 유지합니다.

이 단계들은 graph를 만들기 전에 중복 검출과 좌표 오차를 줄이고, frame별 후보 수가 급변하지 않도록 합니다.

---

## 5. 학습 기반 graph: Temporal UNet, Transformer, ILP
{: id="5-학습-기반-그래프-temporal-unet-transformer-ilp" }

ILP(integer linear program)는 학습한 node와 edge 점수로부터 일관된 graph를 고릅니다. 아래에서 **anchor**는 변경 전후를 비교할 기준 구성을 뜻합니다.

다음 모델에서는 Temporal UNet과 node Transformer로 graph를 추정했습니다.
전체 흐름은 다음과 같습니다.

```text
3차원 영상
-> Temporal UNet 중심점 검출기
-> 세포 후보 노드
-> 노드 특징과 학습된 간선 점수
-> ILP 기반 그래프 선택
-> 그래프 복원
-> submission.csv
```

detector는 각 voxel에 세포 중심이 있을 확률장을 만듭니다.

$$
p_t(\mathbf r)
=
\sigma
\left(
f_\theta(X_{t-k:t+k})(\mathbf r)
\right),
$$

여기서 $$X_{t-k:t+k}$$는 frame $$t$$ 주변의 짧은 시간 문맥입니다.

검출된 node 쌍의 연결 logit은 다음과 같이 계산합니다.

$$
z_{ij}
=
g_\phi(h_i,h_j,\Delta t,\Delta \mathbf r).
$$

$$h_i$$와 $$h_j$$는 두 node의 학습된 표현입니다.
이 logit을 edge별로 독립 판정하지 않고, 뒤에서 설명할 정규화와 최적화 과정을 거쳐 최종 graph를 고릅니다.
lineage graph에서는 한 node에 여러 부모가 붙을 수 없고, division에 해당하는 갈림도 드물며 물리적으로 타당해야 하기 때문입니다.

### 5.1 학습된 edge 점수와 운동 기하의 결합
{: id="51-학습된-간선-점수와-운동-기하의-결합" }

후처리 연결에서는 모델의 edge 확률만 사용하지 않습니다.
출발 node $$i$$에 직전 frame의 부모 node $$\mathrm{parent}(i)$$가 있으면 두 위치의 차이로 다음 위치를 예측합니다.

$$
\hat p_i
=
p_i+\lambda(p_i-p_{\mathrm{parent}(i)}).
$$

도착 후보 $$j$$에 대한 배정 비용은 다음과 같습니다.

$$
C_{ij}
=
\|p_j-\hat p_i\|_2
+0.05\|p_j-p_i\|_2
-\beta q_{ij}.
$$

여기서 $$q_{ij}$$는 학습된 edge 확률입니다. $$\beta$$는 비슷한 기하 비용을 가진 후보들 사이에서 모델의 판단을 얼마나 강하게 반영할지 정합니다.
현재 기준 설정은 $$\lambda=0.5$$, $$\beta=0.75\,\mu\mathrm{m}$$입니다.
물리적 허용 범위를 벗어난 쌍에는 매우 큰 비용을 주고, Hungarian 알고리즘으로 일대일 대응을 고릅니다.

<details markdown="1">
<summary>코드: edge 확률을 반영한 운동 기반 배정</summary>

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def assignment_cost(source_pos, target_pos, previous_pos, edge_prob):
    predicted = source_pos
    if previous_pos is not None:
        predicted = source_pos + 0.5 * (source_pos - previous_pos)

    raw_distance = np.linalg.norm(target_pos - source_pos)
    motion_distance = np.linalg.norm(target_pos - predicted)
    return motion_distance + 0.05 * raw_distance - 0.75 * edge_prob

cost = np.full((len(source_ids), len(target_ids)), LARGE_COST)
for i, source_id in enumerate(source_ids):
    for j, target_id in enumerate(target_ids):
        if raw_distance_um(source_id, target_id) <= gate_um:
            cost[i, j] = assignment_cost(
                position_um[source_id],
                position_um[target_id],
                predecessor_position_um.get(source_id),
                learned_edge_prob(source_id, target_id),
            )

rows, cols = linear_sum_assignment(cost)
matches = [
    (source_ids[i], target_ids[j])
    for i, j in zip(rows, cols)
    if cost[i, j] < LARGE_COST
]
```

</details>

이 식은 parameter 민감도도 설명합니다.
$$\beta$$가 너무 작으면 모델을 거의 사용하지 않는 최근접 운동 추적기가 되고,
너무 크면 보정이 덜 된 edge 점수가 세포의 이동 경로에서 얻은 근거보다 더 큰 영향을 미칩니다.

---

## 6. graph 복원이 주된 개선축이 된 이유
{: id="6-그래프-복원이-주된-개선축이-된-이유" }

학습 기반 graph와 공백 복원 과정을 실행할 수 있는 공개본은
[Biohub Cell Tracking: Learned Graph w Gap Recovery](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-learned-graph-w-gap-recovery)에서 볼 수 있습니다.

Track이 중간에 끊겼다가 다시 이어진다면 detector가 잠시 세포를 놓쳤을 수 있습니다. 검출 threshold를 낮추면 놓친 세포를 찾을 수도 있습니다. 문제는 영상 전체에서 threshold를 낮추면 이미 잘 이어진 구간에서도 후보가 늘어난다는 점입니다. 새 후보 때문에 원래 맞았던 연결이 바뀔 수 있고, 채점 대상이 아닌 구간에서 추가한 node도 전체 node 수에는 포함됩니다.

그런데 track이 끊기기 직전과 다시 이어진 직후의 세포 위치를 안다면 어떨까요? 영상 전체를 뒤질 필요 없이 그 사이에서 빠진 세포를 찾아볼 수 있습니다.
실제로 가장 효과가 컸던 방법은 이렇게 graph를 직접 고치는 것이었습니다.

```text
짧은 잡음 성분을 제거한다
물리적으로 타당한 이동 단절만 다시 연결한다
중간 지점에 근거가 있을 때만 한 프레임의 공백을 복원한다
엄격한 기하 조건을 만족할 때만 분열 간선을 추가한다
합성 노드가 불필요하게 늘어나지 않도록 제한한다
```

가장 자주 활용한 복원 단계는 짧은 track을 솎아내는 규칙이었습니다.
node가 몇 개뿐인 연결 성분은 참 edge를 거의 만들지 못하면서 node 수와 거짓 edge 후보만 늘릴 수 있습니다.

규칙은 다음처럼 쓸 수 있습니다.

$$
\operatorname{keep}(C)
=
\mathbf 1
\left[
|V_C|\ge L_{\min}
\ \lor\
D_{\text{division}}(C)=1
\right].
$$

아래 코드는 기본값을 7로 둔 예시입니다. 9절의 $$0.900$$ anchor는 6을 썼으며, 이 값은 실험 구성마다 따로 정했습니다.

<details markdown="1">
<summary>코드: 짧은 연결 성분 제거</summary>

```python
def keep_component(component_nodes, component_edges, min_track_len=7):
    if len(component_nodes) >= min_track_len:
        return True

    # 타당한 분열 성분은 짧다는 이유만으로 제거하지 않는다.
    out_degree = {}
    for source_id, target_id in component_edges:
        out_degree[source_id] = out_degree.get(source_id, 0) + 1

    has_fork = any(deg >= 2 for deg in out_degree.values())
    return has_fork
```

</details>

당시 실험에서는 다음과 같은 경향이 보였습니다.

| 연결 성분의 최소 길이 | 당시 인상(짝지은 점수 없음) |
| ---: | --- |
| 4 | 유용하지만 짧은 잡음이 더 남습니다. |
| 6 | 당시 Public 비교에서 쓸 만한 설정이었습니다. |
| 7 | 당시 다른 실험에서도 경쟁력 있는 설정이었습니다. |
| 12 | 쓸모 있는 짧은 track까지 지우기 시작합니다. |
| 14 | 과도한 제거의 영향이 뚜렷합니다. |
{: #biohub-table-2 .biohub-table .biohub-numeric style="--c1: 30%; --c2: 70%; --table-min: 0; --label1: '연결 성분의 최소 길이'; --label2: '당시 인상(짝지은 점수 없음)'" }

이 숫자가 모든 checkpoint에 그대로 적용되는 상수라는 뜻은 아닙니다.
detector checkpoint와 hidden test 분포, 다른 복원 규칙에 따라 최적점은 달라집니다.
중간 정도의 길이 기준을 경험적 설정으로 유지했습니다. 그 기여는 조건을 맞춘 local 비교로 더 확인해야 했습니다.

---

## 7. 한 frame 공백과 세포 분열의 보수적 복원
{: id="7-한-프레임-공백과-세포-분열의-보수적-복원" }

한 frame 공백 복원은 다음과 같이 중간 시점의 검출이 빠진 경우를 다룹니다.

```text
시점 t의 노드
시점 t+1에서 누락되거나 약하게 검출된 노드
시점 t+2의 노드
```

중간 지점의 초기 후보는 다음과 같습니다.

$$
\mathbf m
=
\frac{\mathbf r_t+\mathbf r_{t+2}}{2}.
$$

두 끝점 사이의 이동 거리가 물리적으로 타당할 때만 연결을 검토합니다.

$$
d_{\mu m}(\mathbf r_t,\mathbf r_{t+2})
\le
2r_{\text{gap}}.
$$

$$\mathbf m$$ 근처에 기존 node가 있으면 새 node를 만들지 않고 재사용합니다.
없다면 합성 중간 node를 만든 뒤 영상의 국소 밝기로 중심을 보정합니다.
보정 위치가 초기 중간점에서 3.2 µm 넘게 벗어나면 초기 중간점을 그대로 씁니다. 보정값은 아래 조건을 만족할 때만 채택합니다.

$$
d_{\mu m}(\hat{\mathbf m},\mathbf m)
\le
r_{\text{shift}}.
$$

합성 node의 전체 개수에도 상한을 둡니다.

$$
N_{\text{synthetic}}
\le
\min
\left(
N_{\text{abs}},
\left\lfloor \rho |V| \right\rfloor
\right).
$$

복원 후보가 기각되면 graph를 수정 전 상태로 되돌려야 합니다.
edge는 지우고 합성 node만 남기면, 참 edge는 복원하지 못한 채 node 수 보정에서 손해를 볼 수 있기 때문입니다.

<details markdown="1">
<summary>코드: 실패 시 되돌리는 한 frame 공백 복원</summary>

```python
def commit_gap_repair(
    source_id,
    target_id,
    source_point,
    target_point,
    t,
    endpoint_distance_um,
    nodes,
    edges,
    state,
):
    midpoint = 0.5 * (source_point + target_point)
    middle_id = find_reusable_isolated_node(midpoint, frame=t + 1)
    middle_reused = middle_id is not None

    if middle_id is None:
        if state.synthetic_added >= state.synthetic_cap:
            return False
        middle_id = next_node_id()
        refined = refine_with_local_intensity(midpoint, frame=t + 1)
        nodes[middle_id] = {
            "t": t + 1,
            "z": refined[0],
            "y": refined[1],
            "x": refined[2],
            "gap_synthetic": 1,
        }
        state.synthetic_added += 1

    needs_center = endpoint_distance_um >= 8.0
    if needs_center and center_score(nodes[middle_id]) < 0.20:
        if not middle_reused:
            nodes.pop(middle_id)
            state.synthetic_added -= 1
        return False

    edges.append((source_id, middle_id))
    edges.append((middle_id, target_id))
    return True
```

</details>

division 복원은 이보다 더 보수적으로 처리합니다.
부모 $$p_t$$, 이미 연결된 첫째 자식 $$c^{(1)}_{t+1}$$, 둘째 자식 후보 $$c^{(2)}_{t+1}$$가 있을 때 다음 조건을 모두 만족해야 edge를 추가합니다.

$$
d_{\mu m}(p,c^{(2)})\le r_{\text{parent}},
$$

$$
d_{\mu m}(c^{(1)},c^{(2)})\le r_{\text{sister}},
$$

또한 둘째 자식 후보에는 기존 부모가 없어야 합니다.

잘못 예측한 division edge는 division 점수뿐 아니라 기본 edge 점수도 깎을 수 있습니다.
division을 추가하려면 참 구조를 복원하는 이득이 새 거짓 edge와 잘못 예측한 division의 비용을 넘어야 합니다. 필요한 precision은 현재 graph와 TP, FP, FN에 따라 달라집니다.

---

## 8. 희소한 label에 맞춘 학습 objective
{: id="8-희소-라벨에-맞춘-학습-목적함수" }

희소한 annotation에서는 표시되지 않은 밝은 세포를 배경이라고 단정할 수 없습니다. 검출과 연결 손실은 음성 label로 학습하는 범위를 제한하고, ILP는 graph의 구조적 일관성을 맡습니다. 아래 수식은 그 학습 objective를 설명합니다.

<details markdown="1">
<summary>학습 objective와 구현 세부</summary>

Temporal UNet과 node Transformer는 검출과 연결을 함께 학습합니다.
전체 objective는 두 항의 합입니다.

$$
\mathcal L
=
\mathcal L_{\text{edge}}
+
\lambda_{\text{det}}\mathcal L_{\text{det}}.
$$

### 8.1 검출 손실

정답 중심이 있는 voxel을 $$y(\mathbf r)=1$$, 나머지를 $$0$$으로 둡니다.
문제는 annotation이 희소하므로 $$y=0$$이 반드시 배경을 뜻하지는 않는다는 점입니다.
이를 완화하기 위해 양성과 음성 항을 각각 개수로 정규화하고, 음성 전체에는 작은 계수 $$\eta$$를 곱합니다.

$$
w_+=\frac{1}{N_+},
\qquad
w_-=\frac{\eta}{N_-},
$$

$$
\mathcal L_{\text{det}}
=
-\sum_{\mathbf r}
\left[
w_+y(\mathbf r)\log \sigma(s_{\mathbf r})
+
w_-(1-y(\mathbf r))\log(1-\sigma(s_{\mathbf r}))
\right].
$$

이렇게 하면 표시된 중심은 강하게 학습하면서도, 주석에 없다는 이유만으로 밝은 세포 후보를 강한 음성으로 몰아붙이지 않습니다.

### 8.2 edge 손실
{: id="section-1" }

연속한 두 frame의 정답 연결 행렬을 $$Y_{ij}$$라 합시다.
희소한 annotation의 영향을 줄이기 위해, 정답 edge에 참여한 행이나 열만 학습 mask $$\mathcal M$$에 넣습니다.

$$
\mathcal M_{ij}
=
\mathbf 1
\left[
\sum_kY_{ik}>0
\quad\lor\quad
\sum_kY_{kj}>0
\right].
$$

edge logit $$z_{ij}$$는 **출발 node 축**으로 softmax합니다.

$$
q_{ij}
=
\frac{\exp z_{ij}}
{\sum_k\exp z_{kj}}.
$$

따라서 각 도착 node는 하나의 부모를 선택하도록 경쟁하지만, 같은 출발 node가 두 도착 node에 높은 확률을 줄 수는 있습니다.
즉 merge는 억제하면서 세포 분열은 표현할 수 있습니다.

손실은 $$\gamma=2$$인 focal BCE 형태입니다.

$$
p^*_{ij}
=
Y_{ij}q_{ij}+(1-Y_{ij})(1-q_{ij}),
$$

아래 식은 주석이 있는 전이가 한 개 이상일 때 적용합니다. $$\mathcal M$$이 비어 있으면 이 loss를 0으로 둡니다.

$$
\mathcal L_{\text{edge}}
=
-\frac{1}{|\mathcal M|}
\sum_{(i,j)\in\mathcal M}
(1-p^*_{ij})^2
\left[
Y_{ij}\log q_{ij}
+
(1-Y_{ij})\log(1-q_{ij})
\right].
$$

<details markdown="1">
<summary>코드: 희소한 annotation을 반영한 edge 손실</summary>

```python
import torch
import torch.nn.functional as F

def sparse_edge_loss(logits, target):
    active_rows = target.sum(dim=1) > 0
    active_cols = target.sum(dim=0) > 0
    mask = active_rows[:, None] | active_cols[None, :]
    if not mask.any():
        return logits.sum() * 0.0

    probs = torch.softmax(logits, dim=0)
    bce = F.binary_cross_entropy(probs, target, reduction="none")
    p_t = probs * target + (1.0 - probs) * (1.0 - target)
    return (((1.0 - p_t) ** 2) * bce)[mask].mean()
```

</details>

### 8.3 ILP가 맡는 역할

신경망이 내놓은 $$q_{ij}$$는 국소적인 연결 가능성일 뿐, 그 자체로 유효한 lineage graph는 아닙니다.
추론에서는 이진 변수 $$x_{ij}$$로 edge 선택 여부를 나타내고, 출현, 소멸, division 비용을 더한 정수계획 문제를 풉니다.
단순화한 objective는 다음과 같습니다.

$$
\min_{x,y,a,d,b}
-\lambda_e\sum_{ij}q_{ij}x_{ij}
+\lambda_a\sum_j a_j
+\lambda_d\sum_i d_i
+\lambda_b\sum_i b_i.
$$

선택된 node에서 track이 시작하고 끝나는 조건을 식으로 쓰면 다음과 같습니다.

$$
\begin{aligned}
a_j+\sum_i x_{ij}&=y_j,\\
d_i+\sum_j x_{ij}&=y_i+b_i,\\
b_i+d_i&\le y_i,\qquad x,y,a,d,b\in\{0,1\}.
\end{aligned}
$$

$$y_i$$는 node의 선택 여부이고, $$a_j$$와 $$d_i$$는 각각 track의 시작과 끝을 표시합니다. 선택한 node에는 부모가 하나만 있거나 부모 없이 새로 나타나므로 merge가 생기지 않습니다. 보통은 자식 하나를 두거나 track이 끝납니다. 분열하면 자식이 둘이고 그 자리에서 track이 끝날 수 없습니다.
이 구조 덕분에 네트워크의 국소 점수와 lineage graph의 전역 제약을 분리해 다룰 수 있습니다.

### 8.4 보조 Center 모델의 positive-unlabeled 손실
{: id="center--positiveunlabeled-"}

별도로 학습한 DeepCenterUNet3D는 한 frame에서 중심점 heatmap만 예측합니다.
이 모델도 희소 label 문제를 피해야 합니다.
정답 중심 확률장을 $$h(\mathbf r)$$, 영상 밝기의 40번째 백분위수를 $$Q_{0.4}(I)$$라 하면 voxel별 가중치는 다음과 같습니다.

$$
w(\mathbf r)
=
\begin{cases}
12, & h(\mathbf r)>0.05,\\
1, & I(\mathbf r)<Q_{0.4}(I),\\
0.05, & \text{otherwise}.
\end{cases}
$$

어두운 배경은 정상적인 음성으로 학습하고, 밝지만 주석이 없는 영역은 거의 무시합니다.

$$
\mathcal L_{\text{center}}
=
\frac{
\sum_{\mathbf r}w(\mathbf r)
\operatorname{BCEWithLogits}(s_{\mathbf r},h(\mathbf r))
}{
\sum_{\mathbf r}w(\mathbf r)
}.
$$

<details markdown="1">
<summary>코드: positive-unlabeled 가중치</summary>

```python
import numpy as np
import torch
import torch.nn.functional as F

weight_map = np.full(target_heatmap.shape, 0.05, dtype=np.float32)
background_cutoff = np.quantile(image, 0.40)
weight_map[image < background_cutoff] = 1.0
weight_map[target_heatmap > 0.05] = 12.0

target = torch.from_numpy(target_heatmap).to(logits)
weights = torch.from_numpy(weight_map).to(logits)
loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
loss = (loss * weights).sum() / weights.sum().clamp(min=1.0)
```

</details>

이 Center 모델은 기본 graph를 대신하지 않습니다.
시간 모델이 제안한 애매한 복원 후보에 영상 근거를 보태는 역할로 시험했습니다.

</details>

---

## 9. 점수 변화에서 얻은 결론

아래 표는 7월 11일까지 제출한 전체 구성을 비교합니다. checkpoint와 복원 규칙을 함께 바꾼 경우도 있어, 점수 차이만으로 각 구성 요소의 기여를 나눌 수는 없습니다.

| 단계 | Public 점수 | 달라진 점 |
| --- | ---: | --- |
| 고전적 검출과 초기 lineage baseline | 0.68-0.75 | 제출 형식, 물리 거리, graph 출력을 검증했습니다. |
| 규칙 기반 기하 모델 | 0.82-0.86 | 학습 모델 없이도 보수적인 graph 구조가 강했습니다. |
| 학습 모델의 첫 재현 | 약 0.81 | 학습 모델을 재현하는 것만으로는 부족했습니다. |
| 학습 graph와 graph 복원 | 0.844-0.860 | 복원 규칙을 함께 적용한 구성의 Public 점수가 높아졌습니다. |
| checkpoint별 graph 보정 | 0.885-0.897 | checkpoint와 후처리를 하나의 시스템으로 맞췄습니다. |
| UNET400, 공간 TTA, 최소 track 길이 6 | 0.900 | 시험한 recall 확대 구성은 이 anchor를 넘지 못했습니다. |
| UNET400 + Center400 조건부 공백 확인 | **0.901** | anchor와 0.001 차이. 나중의 해석 규칙으로는 동점입니다. |
{: #biohub-table-3 .biohub-table .biohub-records style="--c1: 34%; --c2: 18%; --c3: 48%; --table-min: 0; --label1: '단계'; --label2: 'Public 점수'; --label3: '달라진 점'" }

### 9.1 학습 횟수만으로 성능을 판단하기 어려운 이유
{: id="91-학습-횟수는-독립적인-성능-축이-아니었다" }

125, 200, 250, 300, 400회 학습 결과를 비교하면서 얻은 가장 중요한 결론은,
학습을 오래 한다고 같은 후처리에서 점수가 자동으로 오르지는 않는다는 점이었습니다.
후기 checkpoint는 내부 손실이 더 낮더라도 검출 확률과 edge 확률의 보정 상태가 달라집니다.
따라서 checkpoint는 다음 요소와 한 묶음으로 봐야 합니다.

```text
모델 가중치
+ 검출 임계값
+ TTA 구성
+ 운동/간선 배정 비용
+ 복원 개수의 상한
+ 짧은 track 제거 기준
```

가중치만 따로 떼어 비교할 수 없다는 뜻입니다.
실제로 검출 threshold를 $$0.9700$$에서 $$0.9675$$, $$0.9725$$로 바꾼 두 제출은 모두 $$0.899$$였습니다.
이 좁은 범위의 threshold 탐색은 여기서 멈췄습니다. 두 값 모두 나중의 해석 규칙으로 anchor와 동점이므로, threshold의 우열은 가리지 못했습니다.

### 9.2 300ep와 400ep의 오류 구조 비교

같은 학습 영상 199편에서 300ep와 400ep의 예측을 비교한 결과는 다음과 같았습니다.

| 모델 | edge TP | edge FP | edge FN | 전체 edge Jaccard | 평균 대리 점수 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UNET300 | 121,669 | 5,212 | 7,214 | 0.907334 | 0.902110 |
| UNET400 | 122,151 | 5,202 | 6,732 | 0.910997 | 0.912574 |
{: #biohub-table-4 .biohub-table .biohub-numeric style="--c1: 18%; --c2: 13%; --c3: 13%; --c4: 13%; --c5: 21%; --c6: 22%; --table-min: 44rem; --label1: '모델'; --label2: 'edge TP'; --label3: 'edge FP'; --label4: 'edge FN'; --label5: '전체 edge Jaccard'; --label6: '평균 대리 점수'" }

400ep는 true positive를 482개 늘리고 false negative를 482개 줄였으며, false positive도 10개 줄였습니다.
영상별로는 101편에서 점수가 올랐고 86편에서는 떨어졌습니다.
학습을 더 하자 예측의 확신도뿐 아니라 실제로 선택된 edge도 바뀌었습니다.
학습 영상 전체에서 집계한 점수는 올랐지만 오류 분포도 달라졌습니다. 기존 threshold가 새 checkpoint에 맞지 않았을 가능성은 있습니다. 다만 이 비교만으로는 보정 차이가 점수에 미친 영향을 따로 알 수 없습니다.

여기서 주의할 점이 있습니다.
이 분석은 전체 학습 자료로 만든 checkpoint를 같은 자료에 다시 적용한 **표본 제 오류 분석**입니다.
평가할 영상을 학습에서 제외한 예측이 아니므로 OOF라고 부를 수 없습니다.
이 구분은 이후 graph 복원 정책을 학습할 때 중요해졌습니다.

---

## 10. 실패한 실험이 알려준 것

실패한 실험을 통해 각 모델의 신호를 어디까지 믿어야 하는지 알 수 있었습니다.

### 10.1 무리한 recall 확대와 과도한 TTA
{: id="101-무리한-재현율-확대와-과도한-tta" }

밝기 변환 TTA와 공격적인 검출 후보 확장은 node 수만 늘렸을 뿐 최고점 graph를 넘지 못했습니다.
한 밝기 TTA 계열은 $$0.894$$까지 떨어졌습니다.
공간 반전과 XY 회전을 이용한 6-view TTA는 유용했지만, 변환의 수를 늘린다고 항상 좋아지지는 않았습니다.

### 10.2 `edge_predictor`가 실제로 포함한 가중치
{: id="102-edge_predictor라는-이름과-실제-가중치의-범위는-달랐다" }

가장 큰 실패 중 하나는 별도의 `edge_predictor_best.pth`를 기존 graph에 단순히 끼워 넣은 실험이었습니다.
파일 이름만 보면 edge 점수기만 바뀔 것 같지만, checkpoint에는 Temporal UNet detector를 포함한 전체 모델 상태가 들어 있었습니다.

| 출력 | 보정된 UNET400 anchor | 보정 없이 교체한 checkpoint |
| --- | ---: | ---: |
| node 행 | 128,535 | 170,860 |
| edge 행 | 123,988 | 164,603 |
| Public 점수 | 약 0.900 | 0.861 |
{: #biohub-table-5 .biohub-table .biohub-numeric style="--c1: 28%; --c2: 36%; --c3: 36%; --table-min: 0; --label1: '출력'; --label2: '보정된 UNET400 anchor'; --label3: '보정 없이 교체한 checkpoint'" }

node와 edge가 약 33% 늘어났습니다.
새 checkpoint에 기존 검출 threshold $$0.97$$과 설정을 그대로 적용했기 때문입니다.
checkpoint를 바꾸면 전체 pipeline을 다시 평가해야 합니다. 12절에서는 독립적으로 학습한 모델을 비교하고 결합할 방법을 제안합니다.

### 10.3 작은 ILP 변경에도 별도 실험이 필요한 이유
{: id="103-작은-ilp-변경도-독립적인-실험이어야-한다" }

division 가중치를 $$1.0$$에서 $$0.7$$로 낮춘 변형은 $$0.897$$이었습니다.
같은 notebook에 `pool_kernel_um=2.0` 변경도 있었지만 예측이 끝난 뒤 실행되어 실제 제출에는 반영되지 않았습니다.
여러 변경을 한 셀에 몰아넣으면 실행 순서 때문에 무엇을 검증했는지조차 불분명해질 수 있습니다.

### 10.4 Center를 전체 영상에 적용했을 때의 한계
{: id="104-center를-전역-검출기로-쓰는-방식은-도움이-되지-않았다" }

DeepCenterUNet3D의 검출 결과를 무조건 합치거나, 모든 합성 node에 대한 강제 통과 조건으로 사용했을 때는 이득이 없었습니다.
모든 합성 공백 node에 Center 확률을 요구한 구성은 $$0.898$$이었습니다. anchor는 $$0.900$$, 조건부 확인 구성은 $$0.901$$이었습니다.
실제로 누락된 세포는 흐리거나 다른 세포에 가려졌을 가능성이 높습니다.
Temporal UNet이 놓친 frame에서 Center도 같은 세포를 놓칠 수 있습니다.

학습 횟수별 `best.pt`가 서로 다른 모델이라고 생각한 것도 함정이었습니다.
100-500ep 스냅숏의 `best.pt`는 모두 초기에 기록된 동일한 최적 checkpoint를 가리켰습니다.
특정 학습 시점의 Center를 비교하려면 각 시점의 마지막 checkpoint를 따로 평가해야 했습니다.

---

## 11. 보조 Center 모델의 적용 범위

조건부 확인에서는 UNET400 graph가 이미 제안한 **거리상 애매한 한 frame 공백**에만 Center의 거부권을 줬습니다. 공개 notebook [Biohub Cell Tracking: Blend Preprocessings](https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-blend-preprocessings)에서 이어진 실험입니다.

기본 공백 후보는 $$t$$에서 끝난 track과 $$t+2$$에서 시작한 track 사이의 중간점입니다.

$$
\tilde p_{t+1}=\frac{p_t+p_{t+2}}{2}.
$$

시험한 UNET400 + Center400 규칙은 다음과 같습니다.

$$
\operatorname{accept}(d,c)=
\begin{cases}
1, & d<8\ \mu\mathrm{m},\\
\mathbf{1}[c(\tilde p_{t+1})\ge0.20], & 8\le d\le12\ \mu\mathrm{m},\\
0, & d>12\ \mu\mathrm{m}.
\end{cases}
$$

여기서 $$d=\|p_{t+2}-p_t\|_2$$이고, $$c$$는 제안된 중간점 주변의 DeepCenter 확률입니다.
이 구성은 $$0.901$$을 기록했습니다.
반대로 모든 합성 공백 node에 $$c\ge0.15$$를 요구한 구성은 $$0.898$$이었습니다.

조건부 확인은 모든 공백에 적용한 veto보다 $$0.003$$ 높았습니다. anchor와는 나중에 정한 해석 기준으로 동점이었습니다.

이 비교를 바탕으로 다음과 같은 신호의 우선순위를 작업 가설로 세웠습니다.

```text
강한 시간 기하 > 약한 Center 음성 근거
애매한 시간 기하 + Center 양성 근거 > 시간 기하 단독
```

실제 세포도 어두우면 Center 점수가 낮을 수 있습니다. 반대로 운동 경로만으로 판단하기 어려운 곳에서는 높은 Center 점수가 추가 근거가 될 수 있습니다. 그래서 이런 공백을 확인할 때만 Center 점수를 참고했습니다.

<details markdown="1">
<summary>코드: 거리 조건부 Center 확인</summary>

```python
def accept_gap(span_um, center_prob):
    if span_um < 8.0:
        return True
    if span_um > 12.0:
        return False
    return center_prob >= 0.20
```

</details>

후속 제안은 세 가지였습니다. 거리에 따른 threshold, 정방향과 역방향 운동 예측의 일치 여부, 합성 node와 이미 관측된 고립 node의 구분입니다. 셋 다 아직 시험하지 않았습니다. 첫 번째는 다음 식으로 썼습니다.

$$
\tau_c(d)
=
0.12
+
\operatorname{clip}
\left(
\frac{d-8}{4},
0,
1
\right)
\cdot
(0.28-0.12).
$$

양방향 시간 문맥이 있으면 정방향과 역방향에서 예측한 중간점을 비교할 수 있습니다.

$$
\hat p_f=2p_t-p_{t-1},
\qquad
\hat p_b=2p_{t+2}-p_{t+3},
$$

$$
e_{\text{cons}}
=
\|\hat p_f-\hat p_b\|_2.
$$

두 끝점 사이의 거리가 8 µm 미만이면 그대로 받아들이고, 12 µm를 넘으면 기각합니다. 그 사이에서는 $$e_{\text{cons}}\le2.5\,\mu\mathrm{m}$$일 때만 Center 검사를 생략합니다.

<details markdown="1">
<summary>코드: 거리 적응형 Center 조건과 양방향 합의</summary>

```python
import numpy as np

def adaptive_center_threshold(span_um):
    fraction = np.clip((span_um - 8.0) / 4.0, 0.0, 1.0)
    return 0.12 + fraction * (0.28 - 0.12)

def linear_context(previous_id, source_id, target_id, following_id):
    return (
        previous_id is not None
        and following_id is not None
        and out_degree[previous_id] == 1
        and in_degree[following_id] == 1
        and nodes[previous_id]["t"] + 1 == nodes[source_id]["t"]
        and nodes[target_id]["t"] + 1 == nodes[following_id]["t"]
    )

if linear_context(previous_id, source_id, target_id, following_id):
    forward_mid = 2.0 * position_um[source_id] - position_um[previous_id]
    backward_mid = 2.0 * position_um[target_id] - position_um[following_id]
    consensus_error = np.linalg.norm(forward_mid - backward_mid)
else:
    consensus_error = np.inf

if endpoint_distance_um < 8.0:
    accept = True
elif endpoint_distance_um > 12.0:
    accept = False
elif consensus_error <= 2.5:
    accept = True
else:
    threshold = adaptive_center_threshold(endpoint_distance_um)
    accept = center_probability >= threshold
```

</details>

이 제안들은 불확실성의 종류에 따라 보조 모델이 관여하는 범위를 제한합니다.

---

## 12. 다음 단계로 계획한 모델 다양성과 엄격한 OOF

두 번째 모델을 만드는 목적은 하나가 아닙니다.
다른 seed로 학습한 all-train 모델은 test 시점의 ensemble과 모델 간 불일치를 측정하는 데 유용합니다.
하지만 같은 학습 sample에 대한 예측은 OOF가 아닙니다.
graph 복원 정책을 학습하려면 각 sample을 학습에서 제외한 fold별 모델이 따로 필요합니다.

```text
독립 시드의 all-train 모델
-> 테스트 시점의 합의와 불일치 특징

각 폴드의 학습에서 제외한 영상에 대한 예측
-> 진정한 OOF 그래프 수정과 복원 정책 레이블
```

<details markdown="1">
<summary>코드: 두 fold OOF 예측 수집</summary>

```python
from collections import Counter

oof_predictions = []
holdout_coverage = Counter()

for fold in (0, 1):
    train_movies = split_manifest[fold]["train"]
    holdout_movies = split_manifest[fold]["test"]

    assert set(train_movies).isdisjoint(holdout_movies)
    # embryo_of comes from the dataset manifest.
    assert {embryo_of[m] for m in train_movies}.isdisjoint(
        {embryo_of[m] for m in holdout_movies}
    )

    # 외부 검증 폴드를 보기 전에 epoch를 고정한다.
    fixed_epoch = 100
    weight = weights_root / f"split_{fold}" / "checkpoint_last.pth"
    assert checkpoint_metadata(weight)["epoch"] == fixed_epoch
    predictions = predict_graphs(
        movies=holdout_movies,
        weight_path=weight,
    )
    oof_predictions.extend(predictions)
    holdout_coverage.update(holdout_movies)

expected_movies = set(all_training_movies)
assert set(holdout_coverage) == expected_movies
assert all(count == 1 for count in holdout_coverage.values())
```

</details>

여기서 외부 검증 fold 점수가 가장 높았던 `edge_predictor_best.pth`를 같은 fold의 OOF 예측에 사용하면 epoch 선택 leakage가 생깁니다.
고정 epoch의 마지막 checkpoint를 쓰거나, 평가 embryo를 뺀 학습 fold 안에 별도의 내부 검증 자료를 두고 epoch를 선택해야 합니다.

두 모델의 확률을 섞는 방법은 다음처럼 쓸 수 있습니다.

$$
p_{\mathrm{blend}}
=
\alpha p_{\mathrm{anchor}}
+
(1-\alpha)p_{\mathrm{seed}},
\qquad
\alpha\in[0,1].
$$

모델을 섞으면 ILP, 가지치기, 공백 및 division 복원의 입력 분포도 달라집니다. 따라서 제안한 비교에서는 $$\alpha$$와 전체 후처리 parameter를 따로 떼어 둔 OOF 자료에서 함께 보정해야 합니다.

OOF 복원 학습표는 다음과 같이 구성할 수 있습니다.

| 수정 후보 | label을 정하는 기준 |
| --- | --- |
| 기존 edge | 짝지어진 정답 node 사이에 같은 edge가 있는지 |
| 한 frame 공백 연결 | 정답 graph에 길이 2의 경로가 있는지 |
| division edge | 정답 graph에 같은 갈림이 있는지 |
| 짧은 연결 성분의 유지/제거 | 해당 성분이 짝지어진 참 edge를 만드는지 |
{: #biohub-table-6 .biohub-table .biohub-records style="--c1: 34%; --c2: 66%; --table-min: 0; --label1: '수정 후보'; --label2: 'label을 정하는 기준'" }

각 edge나 복원 후보의 feature vector는 원본 영상을 그대로 넣기보다, 평가 지표와 직접 관련된 값으로 구성할 수 있습니다.

$$
x_{ij}
=
\left[
q_{ij},
d_{\text{raw}},
d_{\text{motion}},
\operatorname{rank}_{ij},
\deg^+(i),
\deg^-(j),
\rho_i,
\rho_j,
t_{\text{norm}},
c_{ij}
\right].
$$

여기서 $$c_{ij}$$는 필요할 때만 사용하는 Center 근거이고, $$\rho$$는 국소 세포 밀도입니다.
간단한 복원 classifier는 다음 확률을 출력합니다.

$$
P(y_{ij}=1\mid x_{ij})
=
\sigma(w^\top x_{ij}+b).
$$

<details markdown="1">
<summary>코드: 경량 복원 정책의 저장 형식</summary>

```python
FEATURE_COLUMNS = [
    "edge_prob",
    "edge_dist_um",
    "motion_dist_um",
    "candidate_rank_dist",
    "source_out_degree",
    "target_in_degree",
    "source_density_7um",
    "target_density_7um",
    "t_norm",
    "center_support",
]

policy = {
    "feature_columns": FEATURE_COLUMNS,
    "mean": feature_mean.tolist(),
    "scale": feature_scale.tolist(),
    "coef": classifier.coef_[0].tolist(),
    "intercept": float(classifier.intercept_[0]),
    "threshold": float(oof_optimal_threshold),
}
```

</details>

결국 풀어야 할 질문은 다음과 같습니다.

```text
기하 구조, 모델 간 불일치, 국소 영상 근거가 주어졌을 때
어떤 그래프 수정이 실제 평가지표를 높이는가?
```

향후 실험 방향은 다음과 같이 정리됩니다.

```text
보정된 UNET400 그래프를 기준으로 유지한다
Center는 애매한 복원 후보를 확인하는 데만 사용한다
독립 시드 모델로 예측 그래프의 불일치를 측정한다
두 폴드 모델로 진정한 OOF 복원 학습표를 만든다
```

---

## 마무리

평가 지표가 채점하는 단위는 최종 lineage graph입니다. 물리 좌표와 matching 규칙을 고정하고, 검출, edge 선택과 복원을 함께 평가해야 합니다.

다음 질문은 어떤 구조적 오류를, 어떤 근거로, 얼마의 비용으로 처음 보는 embryo에서도 고칠 수 있느냐는 것이었습니다. [작업 기록 2]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-2-OOF-Structural-Diagnostics-KR/)에서 그 검증 계획을 세웁니다.

시리즈:

- **1편: Lineage Graph 학습과 평가 지표에 맞춘 후처리**
- [2편: Public 점수가 멈췄을 때 - OOF 기반 오류 분석]({{ site.baseurl }}/posts/BioHub-Cell-Tracking-Working-Note-2-OOF-Structural-Diagnostics-KR/)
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
