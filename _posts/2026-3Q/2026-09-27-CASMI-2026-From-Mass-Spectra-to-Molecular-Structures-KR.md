---
title: "Enveda CASMI 2026: Mass spectrum으로 분자 구조를 추론하는 AI"
description: "같은 분자에서 측정한 여러 MS/MS spectrum으로 구조 후보의 순위를 매깁니다. 후보에 정답이 들어가는 빈도와 그 정답이 놓이는 순위가 MRR@25를 결정합니다. 분자별로 데이터를 나눠야 새 분자에서도 두 성능이 유지되는지 확인할 수 있습니다."
date: 2026-09-27 09:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, casmi-2026, cheminformatics, mass-spectrometry, metabolomics, molecular-identification, working-note]
math: true
interactive_labs: [casmi]
mermaid: false
image:
  path: /assets/img/casmi-2026-guide/hero.png?v=af0e6fe7c947
pin: false
published: true
permalink: /posts/CASMI-2026-From-Mass-Spectra-to-Molecular-Structures-KR/
topic: casmi-2026
lang: ko
translation_key: casmi-2026-molecular-structures
---

<style>
article .content table:not(.rouge-table) th,
article .content table:not(.rouge-table) td {
  white-space: normal;
  word-break: keep-all;
  overflow-wrap: anywhere;
}
article h1, article .content h2, article .content h3 {
  word-break: keep-all;
  overflow-wrap: break-word;
  text-wrap: balance;
}
article .content p, article .content li {
  word-break: keep-all;
  overflow-wrap: break-word;
}
article .content .mermaid, article .content .mermaid * {
  font-family: Arial, sans-serif !important;
}
article .content mjx-container[display="true"] {
  overflow-x: auto;
  overflow-y: hidden;
  padding-bottom: 0.25rem;
}
article .content .casmi-figure {
  margin: 2rem 0 2.2rem;
}
article .content .casmi-figure > a.img-link {
  display: block;
  width: 100%;
}
article .content .casmi-figure img {
  display: block;
  width: 100%;
  height: auto;
  background: #fff;
  border: 1px solid #d9dfe3;
  border-radius: 0;
}
article .content .casmi-figure figcaption {
  margin-top: 0.75rem;
  padding-left: 0.8rem;
  border-left: 2px solid #89969f;
  color: var(--text-muted-color);
  font-size: 0.9rem;
  line-height: 1.75;
  word-break: keep-all;
}
article .content .casmi-figure figcaption strong {
  color: var(--text-color);
}
article .content table:not(.rouge-table) {
  font-size: 0.93rem;
  line-height: 1.65;
  border-top: 2px solid #89969f;
  border-bottom: 1px solid #89969f;
}
article .content table:not(.rouge-table) th {
  background: rgba(105, 118, 128, 0.09);
  border-bottom: 1px solid #89969f;
}
article .content table:not(.rouge-table) th,
article .content table:not(.rouge-table) td {
  padding: 0.65rem 0.8rem;
  vertical-align: top;
}
article .content .casmi-note {
  color: var(--text-muted-color);
  font-size: 0.86rem;
  line-height: 1.65;
}
@media (max-width: 600px) {
  article .content .table-wrapper { overflow-x: auto; }
  article .content table:not(.rouge-table) { min-width: 580px; }
  article .content table:not(.rouge-table) th,
  article .content table:not(.rouge-table) td { min-width: 105px; }
}
</style>

[영문판 읽기]({{ site.baseurl }}/posts/CASMI-2026-From-Mass-Spectra-to-Molecular-Structures/)

## 분자 구조 후보의 순위와 제약 조건
{: id="시작하며-제약-조건이-있는-분자-구조-순위화-문제" }

[Enveda CASMI 2026][competition]에서는 tandem mass spectrum을 보고 원자들이 어떻게 연결됐는지 추론합니다. 각 미지 분자에 대해 SMILES를 최대 25개까지 정답일 가능성이 높은 순서로 제출합니다. Tautomer normalization을 거친 뒤 InChIKey14가 정답과 일치하는 첫 후보의 순위에 따라 점수가 정해집니다. 이 역문제가 어려운 이유는 세 가지입니다. 같은 분자도 측정 조건에 따라 관측값이 달라집니다. 서로 다른 구조에서 비슷한 fragment가 나올 수도 있습니다. 아예 후보 database에 정답 구조가 없는 경우도 있습니다.

실제로는 **후보를 검색하고, spectrum과 구조의 표현을 학습한 뒤, 후보의 순위를 정합니다. 필요하면 구조를 새로 생성하기도 합니다.** 2012년에 시작된 CASMI(*Critical Assessment of Small Molecule Identification*)는 참조 자료에서 정답을 그대로 찾을 수 없는 상황에서도 미지 분자를 어디까지 식별할 수 있는지 평가합니다. 참가자는 이 과정을 하나의 오프라인 notebook으로 구현해 정해진 시간 안에 미지 분자를 모두 처리해야 합니다. [대회 소개][competition] / [데이터][data]

공개된 **Caffeine** 실측 기록에는 한 분자를 여러 조건에서 측정한 결과가 담겨 있습니다. 반대로 **Eugenol/Isoeugenol**은 분자식이 같지만 원자의 연결 방식이 다릅니다. 전자는 같은 분자에서 얻은 여러 측정값을 한데 모아야 하는 이유를, 후자는 분자식을 알아도 구조를 하나로 정할 수 없는 이유를 보여 줍니다.

**모델이나 후보 자료, 관측값을 하나 더 쓰면 추가 추론 비용을 감수할 만큼 검증 분자에서 정답의 순위가 오를까요?** 단독 점수가 높은 모델도 ensemble에 이미 포함된 모델과 같은 분자를 맞힌다면 기여가 작을 수 있습니다. 반대로 단독 점수가 낮아도 다른 모델이 놓친 분자를 맞히면 도움이 됩니다. 다만 후보를 모으는 단계에서 정답을 제외했다면 아무리 좋은 모델도 그 정답의 순위를 높일 수 없습니다. 12절의 공개 현황과 프로젝트 진행 상황은 2026년 9월 27일 기준입니다. 이후의 실험 설계는 당시 계획한 비교입니다.

## 1. 실측 spectrum 세 개로 살펴보는 입력과 출력
{: id="1-입력과-출력-실측-스펙트럼-세-개를-따라가-보기" }

예측 단위는 **분자 하나**입니다. `molecule_id`가 같은 행을 모아 SMILES 후보의 순위를 매기고 목록 하나로 제출합니다. 공식 설명에 따르면 비공개 테스트 데이터에는 Bruker timsTOF로 측정한 약 400개 분자의 spectrum이 약 1,500개 들어 있습니다. 분자당 측정 횟수는 1-16회이며 중앙값은 3회입니다. [데이터 설명][data]

실제 숫자로 살펴보기 위해 MassBank에 공개된 Eawag의 **Caffeine** 측정 기록 **EA030309, EA030311, EA030312**를 사용합니다. LTQ Orbitrap XL에서 얻은 HCD 실측 spectrum이며, CASMI 관측값은 아닙니다. 세 기록 모두 선택 precursor가 **m/z 195.0877의 `[M+H]+`**이고, 연결 구조를 나타내는 키는 `RYYVLZVUVIJVGH`로 같습니다. [30% 기록][caffeine30] / [60% 기록][caffeine60] / [75% 기록][caffeine75]

<figure class="casmi-figure" id="casmi-fig-1">
  <img src="/assets/img/casmi-2026-guide/molecule-to-ranking.png?v=ed87fd1490cb" alt="Caffeine 실측 기록 EA030309, EA030311, EA030312를 한 답으로 묶은 예" width="1870" height="1354" loading="lazy">
  <figcaption><strong>그림 1.</strong> Eawag/MassBank에서 공개한 Caffeine 실측 기록 세 개로 출력 행 하나를 만드는 예입니다. peak와 기록 ID, 측정 조건은 실제 값입니다. 로컬 질의 ID와 출력 형식은 예시입니다. 명목 collision energy의 % 값은 eV를 뜻하지 않습니다.</figcaption>
</figure>

| MassBank 기록 | 원문 collision energy | 기재된 peak 수 | m/z 195.0877 부근 강도 | m/z 138.0662 부근 강도 | m/z 110.0713 부근 강도 |
|---|---|---:|---:|---:|---:|
| EA030309 | 명목값 30% | 2 | 1.0000 | 0.03693 | 미기재 |
| EA030311 | 명목값 60% | 9 | 0.40994 | 1.0000 | 0.08968 |
| EA030312 | 명목값 75% | 11 | 0.10565 | 1.0000 | 0.21480 |

위 강도는 원래 신호값에서 다시 계산해 각 spectrum의 최댓값을 1로 맞췄습니다. 표에서 ‘미기재’는 처리된 기록에 해당 peak가 없다는 뜻입니다. 실제 존재량이 0이었는지는 이 기록만으로 알 수 없습니다. 원본 기록, 전체 peak, 계산에 사용한 metadata는 [공용 예제 JSON](/assets/img/casmi-2026-guide/data/caffeine-massbank.json)에 담았습니다.

30%에서 측정한 **peak 두 개 전체**를 대회 형식에 맞춰 옮기면 다음과 같습니다. ID는 예제용입니다. 명목 설정값 30%를 Thermo의 normalized collision energy(NCE)로 보면 단일 전하에서 $30\times195.0877/500\approx11.7$ eV로 환산합니다. 대회 데이터의 `collision_energy_ev`는 이처럼 precursor m/z와 전하 보정 계수를 적용한 근삿값도 포함합니다. 장비와 조정 상태에 따라 실제 에너지는 달라집니다. 원래 값과 단위도 따로 남깁니다.

```python
example = {
    "molecule_id": "caffeine_demo",
    "spectrum_id": "EA030309",
    "precursor_mz": 195.0877,
    "adduct": "[M+H]+",
    "ionization_mode": "positive",
    "instrument_type": "LC-ESI-ITFT",
    "collision_energy_ev": [11.7],
    "collision_energy_orig": "30 % (nominal)",
    "collision_energy_orig_units": "NCE",
    "ms2_mzs": [138.0661, 195.0877],
    "ms2_normalized_intensities": [0.0369303417, 1.0],
}
```

EA030311과 EA030312에도 같은 `caffeine_demo`를 부여하되 각 기록의 peak 배열과 측정 조건은 유지합니다. 세 번의 측정 결과를 모아 **구조 후보**의 순위를 정합니다. spectrum마다 답을 따로 내는 것이 아닙니다. 이 설명에서는 Caffeine이라는 정답을 알고 있으므로 출력 형식을 다음처럼 보여줄 수 있습니다.

```csv
molecule_id,smiles
caffeine_demo,Cn1c(=O)c2c(ncn2C)n(C)c1=O
```

실제 예측에서는 두 번째 필드에 후보를 최대 25개까지 신뢰도순으로 쓰고 세미콜론으로 구분합니다. 위 예시에서는 세 기록이 같은 분자에 속하므로 출력도 한 행입니다.

| 정보 | 대회 열 | 예제에서의 의미 |
|---|---|---|
| 질의 그룹 | `molecule_id`, `spectrum_id` | Caffeine 기록 세 개를 한 답으로 묶되 각 측정값을 추적할 수 있게 합니다. |
| precursor | `precursor_mz`, `adduct` | 195.0877과 `[M+H]+`로부터 중성 질량 약 194.080424 Da를 얻습니다. |
| 조각 이온 | `ms2_mzs`, `ms2_normalized_intensities` | `[138.0661, 195.0877]`과 `[0.03693, 1.0]`이 같은 인덱스끼리 짝을 이룹니다. |
| 측정 조건 | `ionization_mode`, `instrument_type`, `collision_energy_ev` | 극성과 장비 정보를 유지하고 근거 없는 eV 변환을 하지 않습니다. |
| 학습 정답과 출처 | `normalized_smiles`, `inchikey`, `ingest_lib` | 학습 구조를 식별하고 어느 library에서 측정했는지 확인합니다. |

확인한 학습 파일에는 테스트용 ID 열이 없으므로 정규화한 구조로 학습 그룹을 만듭니다. 에너지 배열과 결측값도 실제 schema에서 확인해야 합니다. 정답 분자식이나 완전한 MS1 동위원소 분포가 테스트 입력에 일반적으로 주어지는 것은 아닙니다.

<p class="casmi-note">데이터 참고: 내려받을 수 있는 <code>test.parquet</code>은 학습 자료에서 만든 실행 확인용 파일입니다. 입출력, 실행 시간은 이 파일로 점검하고, 정확도는 별도의 분자 검증 집합에서 측정합니다. Kaggle 공개 점수는 숨은 평가 데이터에서 나옵니다. <a href="https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data">공식 데이터 설명</a> 참고.</p>

## 2. MRR@25에서 정답의 순위가 중요한 이유
{: id="2-mrr25-정답을-찾는-것과-앞에-놓는-것" }

평가 지표는 **Mean Reciprocal Rank**, 평균 역순위입니다. 각 분자의 후보 목록에서 정답이 처음 나타난 순위가 $$r$$이면 $$1/r$$점을 얻고, 25개 안에 정답이 없으면 0점입니다. 각 분자의 점수를 더해 전체 분자 수 $$U$$로 나눕니다. 기준은 [공식 평가 설명과 코드][metric]입니다.

$$
\begin{aligned}
\operatorname{MRR@25}&=\frac{1}{U}\sum_{u=1}^{U}\operatorname{RR}_u,\\
\operatorname{RR}_u&=\begin{cases}
1/r_u, & r_u\leq25,\\
0, & \text{otherwise}.
\end{cases}
\end{aligned}
$$

가령 분자 네 개 중 세 개는 정답이 각각 1위, 2위, 5위에 있고 마지막 분자는 목록에서 빠졌다고 합시다.

$$
\frac{1+0.5+0.2+0}{4}=0.425.
$$

네 분자 중 1위로 맞힌 것은 하나이므로 Top-1 정확도는 25%입니다. MRR은 2위와 5위로 맞힌 결과에도 점수를 줍니다.

<figure class="casmi-figure" id="casmi-fig-2">
  <img src="/assets/img/casmi-2026-guide/reciprocal-rank.png?v=2f32b3beb3a9" alt="정답 순위가 내려갈수록 빠르게 감소하는 역순위 점수" width="1745" height="1004" loading="lazy">
  <figcaption><strong>그림 2.</strong> 한 분자의 기여도는 정답이 1위일 때 1, 2위일 때 0.5, 25위일 때 0.04입니다. 한 분자의 순위만 달라지면 두 순위의 점수 차이를 평가 분자 수로 나눈 만큼 전체 점수가 바뀝니다.</figcaption>
</figure>

예를 들어 목록 밖에 있던 정답을 25위로 올리면 해당 분자에서 0.04점을 얻습니다. 이미 2위인 정답을 1위로 올리면 0.5점이 늘어납니다. 두 번째 변화가 전체 점수에 미치는 영향은 첫 번째의 12.5배입니다.

**후보에 정답이 있는지**와 **정답을 상위에 놓을 수 있는지**는 따로 측정해야 합니다.

| 지표 | 답하는 질문 |
|---|---|
| 후보 포함률(Recall@K) | ranker에 넘기는 K개 중 정답이 있나요? |
| 최종 정답 포함률(Hit@25) | 제출할 25개 안에 정답이 있나요? |
| 1순위 정확도(Top-1) | 가장 앞에 놓은 후보가 정답인가요? |
| MRR@25 | 정답을 얼마나 자주, 얼마나 앞에서 찾나요? |

K가 1,000인 검색 후보 pool과 최종 25개 목록은 서로 다른 단계의 결과입니다. 검색 단계에서 정답을 놓치면 이후 ranker가 아무리 좋아도 그 분자를 맞힐 수 없습니다. 반대로 Recall@1,000이 높아도 정답이 늘 50위에 머무르면 최종 점수는 낮습니다.

<figure class="casmi-figure" id="casmi-fig-3">
  <img src="/assets/img/casmi-2026-guide/candidate-diagnosis.png?v=189117638ef7" alt="Eugenol과 Isoeugenol 후보 목록의 reciprocal rank 계산" width="1630" height="914" loading="lazy">
  <figcaption><strong>그림 3.</strong> Eugenol을 정답으로 두고 만든 후보 목록. 정답이 빠지면 0, Isoeugenol 뒤에 있으면 0.5, 맨 앞이면 1입니다. 후보 포함 여부와 순서의 효과를 구분하는 계산 예제이며 모델 측정 결과가 아닙니다.</figcaption>
</figure>

{% include interactive/article-lab.html id="casmi-ranking" %}

### 같은 분자로 인정하는 기준
{: id="무엇을-같은-분자로-인정하는가" }

대회는 RDKit **2026.03.3**으로 tautomer를 정규화한 뒤, InChIKey의 앞 14자리를 비교합니다. **tautomer**는 수소의 위치와 결합 배치가 달라지는 서로 관련된 구조입니다. 이 절차를 거치면 대회가 동일한 것으로 취급하는 형태들을 같은 키로 묶을 수 있습니다. 2026년 10월에 갱신된 채점기 v14는 tautomer를 정규화하기 전에 입체화학 정보를 지웁니다. 입체중심이 표시돼 있으면 RDKit이 다른 canonical tautomer를 고를 수 있어 InChIKey의 앞부분만 비교하는 것으로는 충분하지 않습니다. [공식 평가 코드][metric]

분자식이 같아도 이 키는 다를 수 있습니다. Eugenol과 Isoeugenol은 앞의 예처럼 다른 키를 갖습니다. 반면 Isoeugenol의 E/Z 입체이성질체는 이 평가에서 같은 연결성으로 취급됩니다. 실험실에서 구조를 완전히 규명하려면 대회에서 정답으로 인정하는 연결성 외의 정보도 필요합니다.

<details markdown="1">
<summary>코드로 확인하기: 점수 계산용 키와 후보 중복 제거</summary>

다음은 정상적인 단일 분자 SMILES에 대해 핵심 정규화 규칙을 확인하는 작은 예제입니다. 전체 제출 형식 검사와 공식 채점기의 예외 처리를 대체하지는 않습니다.

```python
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

assert rdBase.rdkitVersion == "2026.03.3"
tautomers = rdMolStandardize.TautomerEnumerator()

def scoring_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    Chem.RemoveStereochemistry(mol)  # scorer v14
    canonical = tautomers.Canonicalize(mol)
    key = Chem.MolToInchiKey(canonical)
    if not key:
        raise ValueError("InChIKey conversion failed")
    return key[:14]

def unique_candidates(ranked_smiles, limit=25):
    seen, result = set(), []
    for smiles in ranked_smiles:
        key = scoring_key(smiles)
        if key in seen:
            continue
        seen.add(key)
        result.append(smiles)
        if len(result) == limit:
            break
    return result

assert scoring_key("C=C(C)C1CCC2CCC(=O)C=C2C1") == scoring_key("C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1")
assert scoring_key("COc1cc(CC=C)ccc1O") != scoring_key("COc1cc(C=CC)ccc1O")
assert scoring_key("C/C=C/c1ccc(O)c(OC)c1") == scoring_key("C/C=C\\c1ccc(O)c(OC)c1")
```

모델이 생성한 잘못된 SMILES를 처리할 때는 먼저 parsing 실패를 기록하고 후보에서 제외하는 별도의 단계를 둡니다. 최종 파일을 만드는 단계에서는 이런 입력이 남아 있지 않도록 확인합니다. 원본 후보 순서를 유지하며 중복을 제거해야 순위가 의도대로 보존됩니다.

</details>

### 후보 recall이 정하는 점수의 상한
{: id="후보-재현율은-점수의-상한을-정하지만-점수-자체는-아니다" }

최종 목록을 후보 pool $$C_u$$ 안에서만 만든다면 표본의 점수는 다음처럼 분해됩니다.

$$
\begin{aligned}
\operatorname{MRR@25}&=\widehat P(y_u\in C_u)\\
&\quad\times\widehat E\!\left[\frac{\mathbf1\{r_u\leq25\}}{r_u}\;\middle|\;y_u\in C_u\right].
\end{aligned}
$$

예를 들어 후보 recall이 80%이고 정답이 후보에 포함된 분자들의 평균 RR이 0.5라면 MRR은 0.40입니다. database를 넓혀 recall을 90%로 올려도 오답 후보가 함께 늘어 조건부 RR이 0.4로 떨어지면 MRR은 **0.36**으로 낮아집니다. 이처럼 후보를 늘린 효과는 실제로 순위를 다시 매긴 뒤에 평가해야 합니다. 이때 두 항 모두 새 후보 pool을 기준으로 계산합니다.


## 3. 세 가지 유형별로 달라지는 정보
{: id="3-세-가지-유형-사용할-수-있는-정보를-하나씩-없애-보기" }

주최 측은 질의에 포함된 측정값 외에 어떤 참조 정보를 얻을 수 있는지에 따라 미지 분자를 구분합니다. spectrum library에는 측정 peak와 알려진 구조가 짝으로 들어 있습니다. 반면 구조 database에는 측정 spectrum 없이 분자 그래프만 있을 수도 있습니다. [유형 구분 설명][metric-discussion]

| 유형 | 정답 구조의 참조 spectrum | 공개 database의 정답 구조 | 필요한 능력 |
|---|---|---|---|
| 유형 1 | 있음 | 알려져 있음 | 측정 조건이 달라도 같은 구조를 찾아냅니다. |
| 유형 2 | 없음 | 있음 | 해당 구조의 참조 spectrum 없이 알려진 후보의 순위를 정합니다. |
| 유형 3 | 없음 | PubChem과 COCONUT에 없음 | 두 database 밖의 구조를 제안합니다. |

### 참조 자료의 범위를 바꿔 보는 Caffeine 예제
{: id="caffeine으로-조건을-통제한-예제" }

**EA030312(명목 CE 75%)**를 질의로 고정합니다. 이 실측 spectrum은 그대로 두고 시스템이 사용할 수 있는 정보만 바꿀 수 있습니다.

| 통제 조건 | 시스템에 남겨 두는 정보 | 성공했을 때 확인하는 능력 |
|---|---|---|
| 유형 1에 가까운 조건 | 참조 library에 EA030309, EA030311을 두고 후보 pool에도 Caffeine을 유지합니다. | 에너지에 따른 peak 강도 변화에도 Caffeine을 검색합니다. |
| 유형 2에 가까운 조건 | **모든 Caffeine 참조 spectrum**과 지도학습 예제를 제외하되, 질량 조건에 맞는 후보 중에는 구조를 남깁니다. | 학습한 조각, 구조 정보나 유사 분자의 증거로 정답을 회수합니다. |
| 유형 3에 가까운 후보 제외 실험 | 모든 검색 후보 자료에서도 Caffeine을 제거합니다. | 그래프를 생성하고 중복 제거 후 충분히 높은 순위에 놓습니다. |

**Caffeine은 공개적으로 알려진 분자입니다. 따라서 세 번째 행은 조건을 통제한 대리 실험이며 실제 유형 3 테스트 분자의 예가 아닙니다.** 두 번째와 세 번째 조건을 제대로 구현하려면 관련 library와 학습 단계 전체에 제외 규칙이 적용되어야 합니다. MassBank 두 행만 지우고 다른 Caffeine 자료를 남겨 두면 안 됩니다.

이 차이는 실험의 결론을 바꿉니다. 정답이 전부 들어 있는 후보 pool에서 순위를 완벽히 맞혀도 생성 능력은 확인되지 않습니다. 반대로 유형 2 후보 pool에서 정답을 지우면 의도보다 어려운 과제를 평가합니다. 생성 모델이 분자식을 요구한다면 그 식도 실제 입력에서 추정해야 합니다. 정답인 `C8H10N4O2`를 직접 주는 실험은 정답 분자식을 아는 조건의 진단이지, 전체 식별 과정의 검증은 아닙니다.

## 4. 질량이 같은 분자를 구별하는 방법
{: id="4-같은-무게의-분자를-어떻게-구별할까" }

Eugenol과 Isoeugenol은 분자식 $$\mathrm{C}_{10}\mathrm{H}_{12}\mathrm{O}_{2}$$와 단일 동위원소 질량이 같지만 곁사슬의 결합 위치가 다른 구조 이성질체입니다. [PubChem의 Eugenol][eugenol]과 [Isoeugenol][isoeugenol] 항목에서 두 구조를 확인할 수 있습니다.

<figure class="casmi-figure" id="casmi-fig-4">
  <img src="/assets/img/casmi-2026-guide/isomers.png?v=dfebb3cde1f6" alt="같은 분자식과 정확질량을 갖지만 원자의 연결이 다른 Eugenol과 Isoeugenol" width="1785" height="1033" loading="lazy">
  <figcaption><strong>그림 4.</strong> 두 분자의 이중결합 위치가 다릅니다. 구조 그림과 질량은 아래 SMILES를 RDKit 2026.03.3으로 계산한 것입니다. 아래의 14자리 문자열은 대회와 같은 정규화 절차를 적용한 구조 식별 키입니다.</figcaption>
</figure>

두 분자는 고리에 붙은 세 탄소 사슬에서 이중결합의 위치가 다릅니다. 같은 재료를 다른 방식으로 연결한 **구조 이성질체**인 셈입니다. 따라서 “질량이 약 164.083730 Da다”라는 정보만으로는 둘 중 어느 것인지 정할 수 없습니다.

이때 두 분자가 분해되면서 생긴 조각들이 단서가 됩니다. 결합 위치가 달라지면 잘 끊어지는 부분, 전하가 남는 부분, 조각의 상대적인 양도 달라질 수 있습니다. MS/MS는 이런 차이를 관찰할 수 있게 해 줍니다. 다만 실제 구별이 얼마나 잘되는지는 측정 조건과 spectrum의 품질에 달려 있습니다. 구조가 다르다고 언제나 명확히 구분되는 spectrum을 얻는 것은 아닙니다.

### 컴퓨터로 분자 구조를 표현하는 방법
{: id="컴퓨터에는-구조를-어떻게-넣을까" }

**SMILES**는 분자 그래프를 한 줄의 문자열로 적는 표기법입니다. 원자는 글자로, 결합과 가지, 고리의 연결은 기호로 나타냅니다. 위 두 분자를 다음처럼 표현할 수 있습니다.

```text
Eugenol:     COc1cc(CC=C)ccc1O
Isoeugenol:  COc1cc(C=CC)ccc1O
```

소문자 `c`는 방향족 탄소, `=`는 이중결합, 괄호는 가지를 뜻합니다. 지금 모든 문법을 외울 필요는 없습니다. 대회에서 예측하는 대상은 이 문자열이 나타내는 **분자 구조**라는 점만 기억하면 됩니다.

같은 분자라도 어느 원자부터 읽느냐에 따라 SMILES 문자열은 달라질 수 있습니다. 그래서 예측 문자열과 정답 문자열을 그대로 비교하면 안 됩니다. 대회가 구조를 정규화한 뒤 비교하는 이유이며, 2절에서 살펴본 점수 키가 바로 이 역할을 합니다.

아래 코드는 두 분자의 분자식과 질량을 직접 계산합니다. RDKit은 분자 구조를 읽고 계산하는 데 널리 쓰이는 오픈소스 도구입니다.

```python
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

structures = {
    "eugenol": "COc1cc(CC=C)ccc1O",
    "isoeugenol": "COc1cc(C=CC)ccc1O",
}

for name, smiles in structures.items():
    mol = Chem.MolFromSmiles(smiles)
    print(name, rdMolDescriptors.CalcMolFormula(mol),
          f"{Descriptors.ExactMolWt(mol):.6f}")
```

```text
eugenol C10H12O2 164.083730
isoeugenol C10H12O2 164.083730
```

이 값은 일반적인 성분표의 평균 분자량과 구분해야 합니다. **정확질량(exact mass)**은 어떤 동위원소로 구성되었는지 지정하고 계산한 질량입니다. 여기서는 각 원소의 가장 풍부한 동위원소를 사용하는 **단일 동위원소 질량(monoisotopic mass)**을 계산했습니다. 고해상도 질량분석의 작은 질량 차이를 다룰 때 필요한 값입니다.

### 질량을 소수점 아래까지 계산하는 이유
{: id="왜-질량을-소수점-아래까지-계산할까" }

원자핵에 있는 양성자 수는 원소를 정하고, 중성자 수가 다른 원자는 같은 원소의 **동위원소**가 됩니다. 탄소의 대표적인 동위원소인 $$^{12}\mathrm C$$의 질량은 정확히 12 Da지만, $$^1\mathrm H$$와 $$^{16}\mathrm O$$의 질량은 각각 약 1.007825 Da, 15.994915 Da입니다. 원자의 질량을 단순히 정수로 더하면 이 차이가 사라집니다. 수치의 기준은 [NIST 탄소][nist-carbon], [수소][nist-hydrogen], [산소 동위원소 표][nist-oxygen]입니다.

특정 동위원소 조합에 대해 분자의 질량은 다음처럼 원자 질량의 합으로 계산합니다. 이 정밀도에서 화학 결합 에너지에 해당하는 극히 작은 질량 차이는 무시합니다.

$$
m_{\mathrm{exact}}=\sum_e n_e\,m_e.
$$

$$n_e$$는 해당 원자의 개수, $$m_e$$는 선택한 동위원소의 질량입니다. 따라서 Eugenol의 예는 다음과 같습니다.

$$
\begin{aligned}
m&=10(12)+12(1.007825032)\\
&\quad+2(15.994914620)\\
&\simeq164.083730\ \mathrm{Da}.
\end{aligned}
$$

원자의 개수가 다른 두 분자식이 정수 질량에서는 같아도 소수점 아래에서 갈라질 수 있습니다. 반대로 분자식까지 같은 Eugenol과 Isoeugenol은 질량을 아무리 정밀하게 재도 이 단계에서 구별되지 않습니다. **질량을 더 정확히 측정하면 가능한 분자식을 추릴 수 있지만, 질량만으로 원자의 연결 순서까지 알 수는 없습니다.**

동위원소는 mass spectrum의 추가 peak도 만듭니다. 예를 들어 탄소 하나가 $$^{12}\mathrm C$$에서 $$^{13}\mathrm C$$로 바뀌면 질량이 약 1.003355 Da 늘어납니다. 같은 전하수 $$z$$의 이온이라면 두 peak의 $$m/z$$ 간격은 다음과 같습니다.

$$
\Delta(m/z)\simeq\frac{1.003355}{|z|}.
$$

충분한 동위원소 패턴이 있으면 전하수와 원소 조성에 대한 단서가 됩니다. 그러나 **CASMI에서 내려받는 입력에는 전체 MS1 동위원소 포락선이 별도 배열로 제공되지 않습니다.** 일반 질량분석에서 유용한 정보라는 이유만으로, 대회 파일에도 그 정보가 있다고 가정해서는 안 됩니다. MS2 목록에 남아 있는 peak를 어떻게 활용할지는 실제 전처리 상태와 함께 확인해야 합니다.

### 분자식과 원자가로 계산하는 불포화도
{: id="분자식에서-알-수-있는-것-원자가와-불포화도" }

분자식을 후보로 생성할 때는 질량만 맞추면 되는 것도 아닙니다. 보통의 유기분자에서 탄소는 네 개, 산소는 두 개, 중성 질소는 세 개의 결합을 이루는 **원자가(valence)**를 기본으로 생각합니다. 이런 제약 때문에 아무 원자 개수의 조합이나 유효한 분자 그래프가 되지는 않습니다.

이를 이해하기 쉬운 예가 **불포화도**, 또는 DBE(double-bond equivalent)입니다. 중성, 닫힌껍질의 보통 원자가를 갖는 C/H/N/O/할로젠 분자에 한정하면 다음 식을 사용할 수 있습니다.

$$
\operatorname{DBE}=1+C-\frac{H+X}{2}+\frac{N}{2}.
$$

각 문자는 원자의 개수이고, $$X$$는 F, Cl, Br, I 같은 할로젠 원자 수의 합입니다. 산소는 두 결합으로 사슬 사이에 들어갈 수 있어 이 식에 직접 나타나지 않습니다. 포화된 비고리 탄화수소에서 수소가 두 개 줄어들면 고리 하나나 이중결합 하나에 해당하는 여지가 생깁니다. 삼중결합은 두 단위로 셉니다.

Eugenol의 분자식에서는 $$1+10-12/2=5$$입니다. 벤젠 고리 하나와 그 안의 이중결합 세 개를 합치면 4이고, 곁사슬의 이중결합이 1을 더합니다. Isoeugenol도 같은 값입니다. 따라서 DBE는 가능한 구조의 범위를 설명하지만, 두 이성질체의 순서를 정해 주지는 않습니다.

**대회에서는 이 지식을 분자식, 생성 후보의 점검에 사용할 수 있습니다.** 다만 이 간단한 식을 모든 이온과 원소에 대한 탈락 규칙으로 만들면 안 됩니다. 전하, 라디칼, 인과 황의 여러 원자가 상태가 개입하면 해석이 달라집니다. 이러한 한계는 분자식 필터를 연구한 [Kind와 Fiehn의 원 논문][golden-rules]에서도 다룹니다. 화학적 제약은 적용 범위를 명시하고, 정답 후보를 얼마나 잘못 제거하는지도 검증해야 합니다.

## 5. 실측 peak에서 물리적 모델로
{: id="5-실측-피크에서-물리적-모델로" }

LC로 혼합물을 분리하고 기체상 이온을 만든 뒤, 선택한 precursor를 분해해 생성 이온을 측정합니다. CASMI의 출발점은 원시 크로마토그램이 아니라 처리된 MS/MS peak 목록입니다. spectrum은 보정된 m/z와 검출 상대 강도를 짝지은 희소 배열로 표현됩니다.

<figure class="casmi-figure" id="casmi-fig-5">
  <img src="/assets/img/casmi-2026-guide/spectrum-anatomy.png?v=36e95a2ad426" alt="명목 collision energy 75%의 Caffeine HCD 실측 spectrum EA030312" width="1745" height="1048" loading="lazy">
  <figcaption><strong>그림 5.</strong> EA030312에 기재된 peak 11개 전체. 최대 peak는 m/z 138.0662이며 110.0713과 잔존 precursor 195.0878의 상대 강도는 각각 0.21480, 0.10565입니다. 출처: Stravs, Schymanski, Singer, Eawag/MassBank, CC BY.</figcaption>
</figure>

예를 들어 30% Caffeine 기록 전체는 `ms2_mzs = [138.0661, 195.0877]`, 정규화 강도 `[0.0369303417, 1.0]`이며, 그림 5의 75% 기록에는 peak가 11개 있습니다. 가장 강한 peak가 **base peak**입니다. 배열의 같은 위치가 질량과 강도를 연결하지만, peak 수나 최대 강도 1이라는 값이 식별 확신을 뜻하지는 않습니다. 이 표현에 어떤 정보가 남고 측정 조건이 무엇을 바꾸는지 물리적 원리와 연결해 보겠습니다.

### 질량 분석기의 측정 원리
{: id="장비는-분자의-질량을-어떻게-읽을까" }

대회에 등장하는 timsTOF는 이온 이동도 장치와 사중극자-비행시간 질량분석기를 결합한 계열입니다. 이 중 **TOF(time of flight)**의 기본 발상은 가속한 이온이 일정 거리를 날아가는 시간을 측정하는 것입니다. [Bruker의 장비 원리 안내][bruker-timstof]

초기 운동에너지를 무시하고 전압 차이 $$V$$로 이온을 가속하는 이상적인 모형에서는 에너지 보존으로 다음 관계를 얻습니다.

$$
\begin{aligned}
|z|eV&=\frac12m_{\mathrm{ion}}v^2,\\
t&=\frac Lv=L\sqrt{\frac{m_{\mathrm{ion}}}{2|z|eV}}.
\end{aligned}
$$

$$e$$는 기본 전하, $$v$$는 속도, $$L$$은 비행 거리입니다. **이 식의 질량은 kg, 전압은 V, 거리는 m인 SI 단위로 계산합니다.** 같은 전압과 경로에서는 비행 시간이 질량 대 전하 비의 제곱근에 비례합니다. 따라서 이온의 도착 시간을 보정된 $$m/z$$로 바꿀 수 있습니다. 실제 장비에는 이온의 에너지 분포와 비행 경로를 보정하는 더 복잡한 장치가 들어갑니다.

대회에서는 이 변환을 다시 수행할 필요 없이 이미 계산된 peak 위치를 받습니다. 또한 timsTOF에 이온 이동도 기능이 있다는 사실만으로 collision cross section(CCS)이나 이동 시간까지 대회 입력에 들어 있다고 가정하지 않습니다. **장비가 측정할 수 있는 것과 파일에 실제로 제공된 것은 구분해야 합니다.**

**물리량을 읽을 때 구분할 단위.** 기호가 비슷해도 아래 값은 서로 바꿔 쓸 수 없습니다.

| 물리량 | 뜻과 단위 | 이 글에서 구분할 점 |
|---|---|---|
| 중성 분자의 정확질량 | 동위원소 조성으로 계산한 질량, Da | ionization 전의 분자 질량 |
| 전하 수 `z` | 기본 전하의 정수배, 부호 포함 | m/z 계산에서는 크기 <code>&#124;z&#124;</code>로 나눔 |
| spectrum의 m/z | 이온 질량 대 전하 수의 비 | 이온 형태와 전하를 알아야 중성 질량으로 환산 가능 |
| collision energy | 이온의 충돌 조건, eV 등 | 장비 전압, NCE, 실제 내부 에너지와 구분 |
| 몰당 활성화 에너지 | 반응 장벽의 몰당 표현, kJ/mol 등 | 아레니우스 식의 `R`과 단위를 맞춰야 함 |
| 상대 세기 | spectrum 안의 정규화된 신호, 무차원 | 다른 spectrum 사이의 절대량 비가 아님 |

규모를 계산해 보면, 단일 전하를 가진 195 Da 이온을 5,000 V로 가속해 1 m 이동시키는 이상화된 조건에서 비행 시간은 약 **14.22 μs**입니다. 질량이 두 배면 시간은 √2배가 됩니다. 설명을 위해 고른 경로 길이와 전압이며 timsTOF의 실제 동작 사양은 아닙니다. CASMI에는 보정된 m/z가 이미 주어지므로 비행 시간 simulator보다 질량 오차를 적절히 다루는 처리가 필요합니다.

### precursor의 m/z와 중성 분자 질량의 차이
{: id="전구체의-mz는-중성-분자의-질량과-다르다" }

분석기는 전기장으로 이온을 움직이고 분리합니다. 따라서 중성 분자가 **어떤 형태의 이온으로 분석기에 들어오는지**가 중요합니다. LC-MS에서 흔히 쓰는 electrospray ionization(ESI)에서는 전하를 띤 액적에서 용매가 빠져나가면서 기체 상태의 이온이 만들어집니다. 비교적 온화한 조건에서 이온을 만들기 때문에 분자 전체를 보존한 이온을 관찰할 수 있습니다. 다만 이온이 생기는 효율과 형태는 분자마다 다릅니다. [Agilent의 LC/MS 원리 설명][agilent-lcms]

예를 들어 `[M+H]+`는 중성 분자 $$M$$에 양성자 하나가 붙은 이온입니다. `[M-H]-`는 양성자를 잃은 음이온, `[M+Na]+`는 나트륨 이온이 붙은 형태입니다. 대회에서는 이 구분을 **이온 형태(adduct)** 정보로 제공합니다. 용액의 산과 염기 성질, 분자의 작용기, 용매와 염 등이 어떤 형태를 관찰하기 쉬운지에 영향을 줍니다. [LC 조건과 ionization에 대한 기술 설명][agilent-ionization]

이온을 만들면서 더해지거나 빠지는 질량을 부호가 있는 값 $$\Delta m_{\mathrm{ion}}$$으로 묶으면 다음과 같이 쓸 수 있습니다. 아래 식에서는 질량을 Da 단위로 사용합니다.

$$
\begin{aligned}
(m/z)_{\mathrm{precursor}}
&=\frac{m(M)+\Delta m_{\mathrm{ion}}}{|z|},\\
m(M)&=|z|(m/z)_{\mathrm{precursor}}-\Delta m_{\mathrm{ion}}.
\end{aligned}
$$

단일 전하의 몇 가지 예를 쓰면 더 분명해집니다.

| 이온 형태 | 중성 분자에 대한 질량 변화 $$\Delta m_{\mathrm{ion}}$$ | 중성 질량을 구하는 계산 |
|---|---|---|
| `[M+H]+` | 약 +1.007276 Da | precursor 값에서 1.007276을 뺀다 |
| `[M-H]-` | 약 −1.007276 Da | precursor 값에 1.007276을 더합니다 |
| `[M+Na]+` | 약 +22.989221 Da | precursor 값에서 22.989221을 뺀다 |
| `[M-H2O+H]+` | 약 −17.003288 Da | precursor 값에 17.003288을 더합니다 |

앞서 본 Eugenol이 `[M+H]+`로 측정된다면 precursor는 약 165.091006입니다. 이 값을 중성 질량으로 잘못 사용하면 검색 단계에서 정답을 놓치게 됩니다. 또한 표의 1.007276은 **양성자 질량**입니다. 중성 수소 원자의 질량 1.007825와는 전자 하나의 질량만큼, 약 0.000549 Da 차이가 납니다. 164 Da 부근에서는 약 3.3 ppm에 해당하므로 작은 질량 창을 다룰 때 무시할 차이가 아닙니다. 여기의 수치는 질량 계산 관례에 대한 설명이지 측정 peak에 일괄 보정을 더하라는 뜻은 아닙니다.

따라서 “가까운 질량의 분자를 찾는다”는 첫 단계에도 이온 형태 해석이 들어갑니다. 대회는 [데이터 설명][data]에서 양이온, 음이온, 물 손실을 포함한 여러 이온 형태를 안내하고 있으며, 학습 자료의 물 손실 표기를 보완한 [업데이트 공지][train-update]도 제공했습니다.

Caffeine precursor로 직접 확인하면 **195.0877 − 1.0072764666 = 194.0804235334 Da**입니다. 원문에 반올림해 적힌 중성 정확질량 194.0804와 일치합니다. 여기서 5 ppm 창은 약 ±0.0009704 Da입니다. 이온 형태를 `[M+Na]+`로 잘못 읽으면 중성 질량이 약 22 Da 어긋납니다. 이런 범주 오류는 ppm 허용 폭을 조금 넓혀 해결할 수 없습니다.

{% include interactive/article-lab.html id="casmi-mass" %}

### 양성자가 붙는 위치에 따른 분해 경로의 차이
{: id="양성자가-어디에-붙었는지도-분해를-바꾼다" }

`[M+H]+`는 양성자가 하나 더 있다는 조성 정보이지, 그 양성자의 위치까지 지정한 구조식은 아닙니다. 질소와 산소를 여러 개 가진 분자에서는 서로 다른 위치가 양성자를 받을 수 있고, 분해 중 양성자가 이동할 수도 있습니다. 전하 위치가 달라지면 결합의 전자 분포와 접근하기 쉬운 분해 경로도 달라집니다. 소분자를 대상으로 이를 조사한 [CIDMD 연구][protonation-study]는 이런 차이가 spectrum 예측에 중요함을 보여 줍니다.

이때 유기화학의 **공명과 공액**도 등장합니다. 전하가 한 원자에만 집중되지 않고 여러 원자에 퍼질 수 있는 구조는 특정 조각 이온을 안정화할 수 있습니다. 하지만 안정한 조각이 존재한다는 사실과, 실험 시간 안에 그 조각을 많이 만드는 반응 경로가 있다는 사실은 서로 다릅니다.

이를 모델에 반영할 때는 측정 조건부터 구분해야 합니다. 같은 중성 구조라도 양이온인지 음이온인지와 구체적인 이온 형태를 무시한 채 하나의 정답 spectrum으로 취급하면 서로 다른 현상을 섞게 됩니다. 구조→spectrum 모델에는 가능한 측정 조건을 주고, 학습 자료에서 지원하지 않는 이온 형태에 대해서는 그 한계를 따로 확인해야 합니다. 용액에서의 산성도만으로 기체 이온의 양성자 위치를 확정하는 것도 적절하지 않습니다.

양성자가 붙는 위치가 다른 두 형태(protomer)가 함께 있으면 두 형태에서 나온 조각이 한 spectrum에 나타날 수 있습니다. Base peak로 정규화하기 전, precursor 이온 하나당 기대 신호는 다음과 같습니다.

$$
\bar s(m\mid c,\theta)=\sum_h \pi_h(c,\theta)\,s_h(m\mid c,\theta).
$$

$h$는 충돌 직전 양성자가 붙은 위치, $\pi_h$는 해당 형태의 이온 비율입니다. $s_h(m)$은 그 형태의 이온 하나가 m/z $m$에서 내는 평균 신호입니다. 두 상태가 서로 다른 조각을 강조한다면 임의의 한 위치만 선택하는 모델에는 체계적인 잔차가 생길 수 있습니다. 이는 모델링 관점의 해석이며 공개 FPNet이 실제로 protomer를 열거한다는 뜻은 아닙니다. 실무에서는 먼저 모델이 지원하는 양이온과 음이온 조건을 분리하고 검증 오류부터 비교하는 편이 좋습니다.

### collision energy와 개별 결합에 전달되는 에너지
{: id="충돌-에너지는-특정-결합에-직접-넣는-에너지가-아니다" }

collision-induced dissociation(CID)에서는 이온이 중성 기체와 충돌하며 **병진 운동에너지의 일부를 내부에너지로 바꾸고**, 그 결과 분해가 일어납니다. 내부에너지에는 분자의 진동 등이 포함됩니다. 이것이 [IUPAC의 CID 정의][iupac-cid]가 설명하는 과정입니다.

“collision energy가 30 eV이므로 결합 하나에 30 eV를 주었다”라고 해석하면 안 됩니다. 가장 단순한 경우로, 정지해 있는 기체 입자에 이온 하나가 충돌한다고 합시다. 실험실 좌표계의 이온 운동에너지 $$E_{\mathrm{lab}}$$와 질량중심 좌표계에서 상대 운동에 사용할 수 있는 에너지 $$E_{\mathrm{cm}}$$는 다음 관계를 갖습니다.

$$
E_{\mathrm{cm}}
=\frac{m_{\mathrm{gas}}}{m_{\mathrm{ion}}+m_{\mathrm{gas}}}
E_{\mathrm{lab}}.
$$

이 관계는 두 물체의 운동에너지에서 질량중심 전체의 이동에너지를 빼면 얻어집니다. **설명용 예**로 이온 질량 300 Da, 기체 입자 질량 28 Da, $$E_{\mathrm{lab}}=30$$ eV이면 $$E_{\mathrm{cm}}\simeq2.56$$ eV입니다. 이온이 1,000 Da라면 약 0.82 eV입니다. 그 에너지가 전부 이온의 내부에너지로 들어가는 것도 아닙니다. 실제 장비에서는 충돌 횟수, 기체, 체류 시간과 에너지 분포를 함께 고려해야 합니다. 에너지 전달과 반응 속도를 함께 다루는 [MassKinetics 연구][masskinetics]가 이 연결을 설명합니다.

여기서 $$E_{\mathrm{lab}}$$는 **이온 전체의 운동에너지**로 정의했습니다. 장비가 가속 전압이나 정규화된 collision energy를 표시한다면 먼저 그 정의를 확인해야 합니다. 대회의 `collision_energy_ev`를 이 식에 넣어 실제 내부에너지를 바로 복원할 수 있다는 뜻은 아닙니다.

두 장비 모두 20 eV로 표시되더라도 실제 측정 조건에는 차이가 있을 수 있습니다. collision energy는 유용한 모델 입력이지만 장비와 이온의 조건을 함께 봐야 합니다. 숫자가 없는 행을 에너지 0으로 채우는 것도 “측정값을 모른다”와 “에너지를 주지 않았다”를 혼동하게 만듭니다.

실측 예제에서는 단위 문제가 분명히 드러납니다. **30%, 60%, 75%는 원문에 기록된 명목 HCD 에너지 설정값**이며 30, 60, 75 eV가 아닙니다. 같은 장비의 시리즈 안에서는 비교할 수 있지만, 숫자가 같다는 이유로 숨은 timsTOF의 에너지 척도와 맞출 수는 없습니다. m/z로 환산해 비교해도 장비 간 차이는 남습니다. 조건 encoder에는 단위 관례와 결측 여부를 구분해 넣고, 필요한 정보를 받을 수 없는 checkpoint라면 문서에 명시된 전처리 규칙을 따라야 합니다.

### 조각의 생성량을 좌우하는 안정성과 반응 속도
{: id="어떤-조각이-많이-생기는가-안정성과-반응-속도" }

구조 그림의 결합을 모두 한 번씩 잘라 보면 실제 spectrum이 될까요? 그렇지 않습니다. 특정 조각이 생기려면 그 경로의 **활성화 장벽**을 넘어야 하고, 관측 시간 안에 반응이 일어나야 합니다. 수소 이동이나 구조 재배열을 거치는 경로도 있습니다. 중성 분자의 평균 결합 해리 에너지만으로 이온의 모든 분해 경로를 정렬하기 어려운 이유입니다.

<figure class="casmi-figure" id="casmi-fig-6">
  <img src="/assets/img/casmi-2026-guide/fragmentation-pathways.png?v=9d479ddc90a0" alt="경쟁하는 두 일차 반응의 precursor와 생성물 분율 계산" width="1787" height="1046" loading="lazy">
  <figcaption><strong>그림 6.</strong> P = 1에서 시작하고 kA = 3,000 s⁻¹, kB = 1,000 s⁻¹로 고정한 해석적 분율 계산. 생성물의 후속 반응은 없습니다. Caffeine이나 다른 실측 spectrum에 맞춘 결과가 아닙니다.</figcaption>
</figure>

이를 계산적으로 이해하는 가장 간단한 예는, 여기된 precursor 이온 $$P^{+*}$$에서 두 경로가 경쟁하는 모형입니다.

$$
P^{+*}\xrightarrow{k_A}A^++N_A,
\qquad
P^{+*}\xrightarrow{k_B}B^++N_B.
$$

$$N_A,N_B$$는 검출되지 않는 중성 생성물이고, $$k_A,k_B$$는 각 경로의 속도상수입니다. 두 반응만 있고, 속도상수가 일정하며, 생성물이 다시 분해되지 않는다고 가정하면 precursor에서 반응한 비율은 다음과 같습니다.

$$
f_{\mathrm{reacted}}(t)=1-e^{-(k_A+k_B)t}.
$$

생성된 이온 중 A와 B로 갈라지는 비율은 각각 $$k_A/(k_A+k_B)$$, $$k_B/(k_A+k_B)$$입니다. 가령 A의 속도가 B의 세 배라면, 이 단순 모형에서 생성된 이온의 비율은 3:1입니다. **측정 세기가 곧바로 3:1이라는 뜻은 아닙니다.** 이온의 전달, 검출 효율이 다르거나 생성물이 추가로 분해되면 비율이 달라집니다.

이 작은 모형만으로도 peak의 존재와 세기를 별도로 예측할 이유가 생깁니다. 어떤 조각이 가능한지 아는 것과 실제로 그 조각이 얼마나 생기고 살아남는지 아는 것은 다른 문제입니다. forward model에서 조각 생성과 세기 예측을 나누는 설계도 이런 관점에서 이해할 수 있습니다.

<details markdown="1">
<summary>조금 더 들어가기: 아레니우스 식과 RRKM 관점</summary>

화학 반응 속도를 처음 배울 때 자주 보는 식은 아레니우스(Arrhenius) 식입니다.

$$
k(T)=A\exp\!\left(-\frac{E_a}{RT}\right).
$$

$$E_a$$는 몰당 활성화 에너지, $$R$$은 기체상수, $$T$$는 온도입니다. 이 식은 장벽과 속도의 관계를 이해하는 데 도움이 됩니다. 그러나 질량분석의 collision energy 값을 그대로 $$RT$$에 대입해서는 안 됩니다. 기체 이온 집합의 내부에너지 분포와 열평형 온도는 같은 입력이 아닙니다.

고정된 내부에너지 $$E$$를 가진 이온의 단분자 반응을 통계적으로 다루는 대표적인 틀은 RRKM 이론입니다. 가장 기본적인 형태는 다음과 같습니다.

$$
k(E)=\frac{N^{\ddagger}(E-E_0)}{h\rho(E)}.
$$

$$E_0$$는 문턱 에너지, $$\rho(E)$$는 반응물의 상태 밀도, $$N^{\ddagger}$$는 그 에너지로 접근할 수 있는 전이상태의 상태 수, $$h$$는 플랑크 상수입니다. 통계적으로 에너지가 분포한다는 등의 가정이 필요하고, 모든 분해가 이 모형을 따르는 것도 아닙니다. 실제 적용 예는 [기체 이온의 분해 에너지를 추정한 연구][rrkm-study]에서 볼 수 있습니다.

여기서 중요한 점은 **분해 속도가 결합 하나의 에너지뿐 아니라 분자 전체의 상태 수와 내부에너지에 의존한다**는 것입니다. 따라서 조각의 질량이 맞는다는 사실만으로 peak의 세기를 결정할 수 없습니다.

</details>

두 경로 예제에 $$k_A=3{,}000\ \mathrm{s}^{-1}$$, $$k_B=1{,}000\ \mathrm{s}^{-1}$$를 넣어 보겠습니다. 100 μs 뒤 precursor는 초기 개체 수의 **0.6703**, A와 B는 각각 **0.2473, 0.08242**입니다. 1 ms 뒤에는 **0.01832, 0.7363, 0.2454**가 됩니다. A의 전달, 검출 계수가 0.5이고 B가 1이면 검출 비율은 생성 비율 3이 아니라 1.5입니다. 반응 속도를 고정하고 후속 반응을 없앤 해석적 계산이며 Caffeine에 맞춘 결과는 아닙니다. 강도 예측값을 해석할 때 장비 응답과 반응 시간이 함께 필요한 이유를 보여 줍니다.

### 질량 차이로 추론하는 neutral loss
{: id="중성-손실-보이지-않는-조각을-질량-차이로-읽는다" }

이온이 분해되어 한쪽은 전하를 유지하고 다른 쪽은 중성이 되면, 보통 검출되는 것은 전하를 가진 쪽입니다. precursor와 생성물의 질량 차이를 보면 검출되지 않은 **neutral loss(neutral loss)**에 대한 단서를 얻을 수 있습니다.

precursor와 생성물의 전하수가 모두 같은 단일 전하이고, 하나의 중성 분자가 빠지는 경로를 생각하면 다음 관계가 성립합니다.

$$
m_{\mathrm{loss}}
\simeq(m/z)_{\mathrm{precursor}}-(m/z)_{\mathrm{fragment}}.
$$

양쪽 전하수가 같아도 $$\lvert z\rvert>1$$이면 이 차이에 $$\lvert z\rvert$$를 곱해야 합니다. 전하수가 달라지거나 다른 반응이 섞이면 단순 뺄셈으로 같은 해석을 할 수 없습니다.

| 중성 분자의 예 | 단일 동위원소 질량 | 해석할 때의 질문 |
|---|---|---|
| 물, H₂O | 약 18.010565 Da | 탈수가 가능한 원자 조성과 경로가 있나요? |
| 암모니아, NH₃ | 약 17.026549 Da | 질소와 수소를 포함한 손실을 설명할 수 있나요? |
| 일산화탄소, CO | 약 27.994915 Da | 이 조성의 손실을 만들 수 있는 경로가 있나요? |
| 이산화탄소, CO₂ | 약 43.989829 Da | 탈탄산 등을 설명할 구조와 경로가 있나요? |

이 수치들은 중성 분자의 **조성에 대한 계산값**입니다. 약 18.010565 Da 차이의 peak가 있다고 곧바로 특정 위치에 OH기가 있다고 확정할 수는 없습니다. 물은 여러 원자에서 수소가 이동하고 재배열되는 과정으로 생길 수도 있습니다. 반대로 OH기가 있어도 해당 조건에서 물 손실이 충분히 관측되지 않을 수 있습니다.

대회에서는 원래의 조각 이온 $$m/z$$ 목록과 함께 neutral loss 목록을 비교하거나, 후보의 원자 조성으로 설명되는 조각 비율을 특징으로 만들 수 있습니다. 다만 강제 탈락 조건보다는 다른 증거와 합치는 점수로 먼저 검증할 만합니다. 원소의 질량 계산에는 앞의 NIST 표와 [질소 동위원소 표][nist-nitrogen]를 사용했습니다.

<figure class="casmi-figure" id="casmi-fig-7">
  <img src="/assets/img/casmi-2026-guide/ion-mass-balance.png?v=792453beb8e8" alt="Caffeine 실측 peak 차이와 중성 분자식 질량의 비교" width="1636" height="1027" loading="lazy">
  <figcaption><strong>그림 7.</strong> EA030312의 실측 peak 간격과 중성 조성의 계산 질량. 이온 분자식은 원문에 제시된 잠정 주석입니다. 조성의 일치만으로 연속 분해 경로나 떨어져 나간 원자의 위치가 확정되지는 않습니다.</figcaption>
</figure>

이제 **EA030312**의 실측 peak를 보겠습니다. 원문은 138.0662에 `C6H8N3O+`, 110.0713에 `C5H8N3+`를 잠정적으로 부여합니다. 차이는 **27.9949 Da**로, 계산한 CO 질량 **27.994915 Da**와 맞습니다. 잔존 precursor peak **195.0878**에서 138.0662를 빼면 **57.0216 Da**이며, 중성 `C2H3NO`의 **57.021464 Da** 및 원문의 잠정 이온 분자식과 부합합니다. 선택 precursor metadata는 195.0877이므로 그 값을 쓰면 57.0215가 됩니다. 무엇을 뺐는지 명시해야 합니다. [실측 기록과 잠정 주석][caffeine75]

이 일치는 원소 조성의 질량 수지를 제약합니다. 하지만 **195 → 138 → 110이라는 연속 반응 경로**, 빠져나간 원자의 위치, 재배열의 유무를 증명하지는 않습니다. 두 질량 차이의 잔차는 모델의 특징으로 쓸 수 있습니다. 반응 경로가 확인됐다고 해석하려면 별도의 근거가 필요합니다.

### 분해능과 질량 정확도의 차이
{: id="분해능과-질량-정확도는-다른-성질이다" }

서로 가까운 peak를 나누어 볼 수 있는 능력이 **질량 분해능**입니다. peak 폭을 반치전폭(FWHM), 즉 최대 높이의 절반에서 잰 폭으로 정하면 다음처럼 표현할 수 있습니다. [IUPAC 정의][iupac-resolution]

$$
R=\frac{m}{\Delta m_{\mathrm{FWHM}}}.
$$

반면 **질량 정확도**는 측정한 peak 중심이 실제 값에 얼마나 가까운지에 관한 성질입니다. peak가 좁더라도 전체가 한쪽으로 이동하면 질량 오차가 생깁니다. 따라서 분해능만 보고 검색 허용 오차를 지나치게 작게 설정하면 안 됩니다.

CASMI의 `ms2_mzs`는 peak 위치의 목록이며 peak마다 원시 파형과 FWHM이 함께 제공되는 형식은 아닙니다. 따라서 소수점 자릿수가 많다는 사실만으로 실측 분해능을 추정하지 않습니다. library를 비교할 때에는 보유한 정답 자료에서 precursor와 조각의 오차 분포를 구분해 확인하고, 그에 맞는 peak 대응 허용 오차를 정합니다.

m/z 200에서 $$R=30{,}000$$이면 FWHM은 **0.00667**이고, 중심값 오차 5 ppm은 **0.00100**입니다. 하나는 peak 폭, 다른 하나는 위치의 어긋남을 뜻합니다. 고정된 0.01 폭의 bin도 가까운 별개 peak를 합칠 수 있지만, 희소 peak 매칭은 정확한 위치를 유지할 수 있습니다. 소수점 자릿수를 장비 분해능으로 간주하지 말고 처리 목적과 실제 오차 분포에 맞춰 표현 해상도와 허용 오차를 정합니다.

### collision energy를 달리하면 무엇이 더 보일까요?
{: id="여러-충돌-에너지는-구조에-대한-여러-질문이다" }

같은 분자라도 낮은 에너지에서는 precursor나 큰 조각이 남고, 높은 에너지에서는 추가 분해된 작은 조각이 나타날 수 있습니다. 먼저 만들어진 조각이 다시 분해되면, 그 peak는 에너지를 올릴수록 증가하다가 감소할 수도 있습니다.

<figure class="casmi-figure" id="casmi-fig-8">
  <img src="/assets/img/casmi-2026-guide/collision-energy-series.png?v=aaebd6730dce" alt="명목 HCD 에너지 30%, 60%, 75%의 Caffeine 실측 spectrum" width="1840" height="1533" loading="lazy">
  <figcaption><strong>그림 8.</strong> 같은 LTQ Orbitrap XL 시리즈의 EA030309, EA030311, EA030312. 기록마다 따로 정규화했으므로 세로축은 상대적인 spectrum 형태를 비교하며 총 이온량을 비교하지 않습니다. Eawag/MassBank, CC BY.</figcaption>
</figure>

낮은 에너지에서 큰 조각을 잘 설명하는 후보와 높은 에너지에서 작은 조각을 잘 설명하는 후보가 다를 수 있습니다. 여러 조건이 같은 후보를 지지한다면 더 강한 증거가 됩니다. 다만 거의 같은 조건에서 얻은 중복 spectrum을 독립적인 증거 여러 개로 세면 확신을 과장할 수 있습니다.

이때 peak의 세기를 어떤 기준으로 정규화했는지도 중요합니다. 대회에서 쓰는 정규화 방식은 다음과 같습니다.

$$
\widetilde I_i=\frac{I_i}{\max_j I_j}.
$$

이렇게 변환하면 spectrum 안에서 peak 사이의 상대적인 강도는 유지되지만 절대 강도는 알 수 없게 됩니다. `base_peak_intensity`가 따로 주어져도 장비의 증폭률, ionization 효율, 주입량 등을 고려하지 않고는 그 값을 농도나 예측 신뢰도로 곧바로 해석할 수 없습니다. peak가 적든 많든 정규화한 최댓값은 1일 수 있습니다.

실측 시리즈에서 138 peak는 **0.03693 → 1.0000 → 1.0000**, 잔존 precursor는 **1.0000 → 0.40994 → 0.10565**, 110 peak는 **미기재 → 0.08968 → 0.21480**으로 변합니다. 각각 정규화한 상대 신호이며 이온 생성 수율이 아닙니다. 30% 기록은 주로 precursor 잔존과 조각 하나를 보여 주고, 75% 기록은 peak 11개로 더 많은 조각 정보를 줍니다. 에너지별 관찰을 남겨 두지 않고 spectrum을 병합하면 이 차이가 사라집니다.

관찰을 합칠 때는 spectrum별 평균과 측정 조건별 평균을 비교해 볼 수 있습니다. 한 조건에서 거의 같은 측정을 열 번 하고 다른 조건에서 한 번 했다면 단순 행 평균에서는 첫 조건의 영향이 열 배입니다. 이것이 독립적인 구조 증거 열 개를 뜻하는지, 단지 측정 빈도 차이인지는 구분해야 합니다.

{% include interactive/article-lab.html id="casmi-spectra" %}

### 측정 원리를 예측에 활용하는 방법
{: id="이-배경을-예측-문제로-옮기면" }

미지 구조를 $$c$$, 관찰 spectrum 묶음을 $$\mathcal S$$, 측정 조건들을 $$\Theta$$라고 쓰면 구조 동정은 다음과 같은 역문제로 생각할 수 있습니다.

$$
p(c\mid\mathcal S,\Theta)
\propto p(\mathcal S\mid c,\Theta)\,p(c\mid\Theta).
$$

오른쪽의 첫 항은 “이 구조라면 이런 측정이 나올 만한가”, 둘째 항은 “측정을 보기 전 이 구조에 얼마의 가능성을 줄 것인가”입니다. 이 식은 대회의 공식 채점식이 아니라, 이후에 나올 모델의 역할을 정리하는 틀입니다.

forward model은 후보 구조가 관측 spectrum을 얼마나 잘 설명하는지 평가하는 데 쓰입니다. 검색 library와 구조 database는 어떤 후보를 비교할지 정합니다. 학습 자료에서 흔한 구조에 주는 높은 점수에는 두 번째 항에 해당하는 편향도 섞일 수 있습니다. 따라서 **모델이 spectrum을 설명해서 맞혔는지, 단지 익숙한 후보를 선호해서 맞혔는지**를 구분하는 검증이 필요합니다.

Bayesian 관점에서도 구체적인 차이가 드러납니다. Eugenol과 Isoeugenol은 같은 정확질량 조건을 통과하므로 그 조건만으로 두 후보의 상대적인 가능성은 바뀌지 않습니다. 조각 패턴 점수는 우도비를 바꿀 수 있고, database에서 자주 나타난다는 특징은 사전확률과 비슷한 선호를 더합니다. 출처가 다른 자연물 검증 집합에서는 질량이 완벽히 맞아도 후자의 선호가 실패할 수 있습니다. **같은 후보를 유지한** 특징 제거 실험으로 비교하고, 같은 분자식의 어떤 구조 쌍에서 순서가 바뀌는지 확인합니다.

앞에서 살펴본 입력 열에는 측정 조건에 관한 단서가 담겨 있습니다. 학습 자료에 어떤 분자가 들어 있고 어떤 장비로 측정했는지 살펴보면, 후보를 검색하고 순위를 매길 때 이 단서를 어떻게 활용할지 알 수 있습니다.

## 6. 학습용 spectrum 250만 개의 구성
{: id="6-250만-개의-스펙트럼은-어떤-학습-자료인가" }

공식 안내는 약 250만 spectrum과 약 27만 5천 구조 규모의 학습 자료를 제공한다고 설명합니다. 여러 공개 library와 Enveda 자료가 합쳐져 있습니다. [대회 데이터][data]

로컬 학습 파일을 집계한 결과는 **2,539,608개 행**, 제공된 구조 키 기준 **275,810개 구조**였습니다. 채점할 때 쓰는 정규화를 다시 적용하면 고유 구조 수가 달라질 수 있습니다.

<figure class="casmi-figure" id="casmi-fig-9">
  <img src="/assets/img/casmi-2026-guide/training-sources.png?v=3d1d55cee9fd" alt="학습 spectrum 수를 원본 library별로 집계한 막대그래프" width="1876" height="1189" loading="lazy">
  <figcaption><strong>그림 9.</strong> 2026년 9월 27일 로컬 학습 파일의 <code>ingest_lib</code>를 집계한 결과. 막대는 분자 수가 아니라 spectrum 수입니다. 기타 자료(그림의 Other libraries)에는 SpectraVerse, MS-DIAL, drug_plus, 자연물 예제, Masaryk 자료를 합쳤습니다.</figcaption>
</figure>

학습 자료에서는 Enveda-180이 가장 큰 비중을 차지합니다. 약 115만 spectrum으로 전체의 약 45%를 차지합니다. [Enveda가 공개한 처리 코드][enveda180]는 이 자료의 구성과 처리 배경을 이해하는 데 도움이 됩니다.

하지만 행 수가 많다는 사실만으로 목표 분자에 대한 학습 정보가 충분하다고 말할 수는 없습니다. 같은 구조에서 여러 collision energy로 얻은 spectrum들이 있고, 출처마다 화학적 성격과 측정 장비가 다릅니다. spectrum 100개가 서로 다른 분자 100개에서 왔는지, 같은 분자 10개를 여러 번 측정한 것인지에 따라 학습의 의미가 달라집니다.

### 측정 장비와 화학적 분포를 따로 비교하는 이유
{: id="장비가-맞는-것과-화학적-분포가-맞는-것은-다르다" }

숨은 테스트가 timsTOF 측정이라는 점에서 Enveda 자료는 우선 살펴볼 만합니다. 다만 Enveda-180의 큰 축은 합성 화합물이고, 이번 대회가 관심을 두는 자연물과 그 유사체의 구조적 분포가 그대로 같지는 않습니다. 다른 library에는 다양한 자연물 정보가 있지만 장비와 collision energy 조건이 다를 수 있습니다.

따라서 두 종류의 차이를 함께 생각해야 합니다.

- **측정 조건의 차이:** 같은 분자라도 장비, 에너지, 이온 형태에 따라 spectrum이 바뀝니다.
- **화학 공간의 차이:** 같은 장비로 측정했더라도 학습하지 못한 골격과 부분구조가 등장할 수 있습니다.

특정 library의 행 수만큼 학습 가중치를 주면 큰 library가 학습을 지배하기 쉽습니다. 반대로 자연물 예제만 반복해서 사용하면 작은 집합에 overfitting할 수 있습니다. 분자와 출처를 고려한 sampling은 실험할 만한 선택이지만, 효과는 구조 단위 검증에서 확인해야 합니다.

학습 파일은 두 가지 역할을 합니다. 정답 구조가 붙은 측정 spectrum이므로 곧바로 검색의 참조 자료가 되고, 동시에 spectrum과 구조 사이의 관계를 배우는 학습 예제가 됩니다. 자료가 많은데도 먼저 검색부터 시작하는 이유가 여기에 있습니다.

### 평가 단위에 맞춘 학습 가중치
{: id="학습-가중치를-평가-단위에-맞춘다" }

어떤 분자는 spectrum 20개, 다른 분자는 2개를 제공한다고 합시다. 행 평균 손실에서는 첫 분자의 총가중치가 열 배지만 MRR에서는 두 분자를 한 번씩 셉니다. 다음은 이를 보정하는 한 가지 방법입니다.

$$
\mathcal L=\frac1U\sum_{u=1}^{U}\frac1{n_u}\sum_{i=1}^{n_u}\ell(s_{ui},y_u).
$$

분자별로 관측값마다 계산한 loss를 평균한 뒤 각 분자에 같은 가중치를 줍니다. 출처별로도 비중을 맞출지는 따로 정합니다. 분자마다 가중치가 같아도 화학 구조나 장비의 분포까지 같아지지는 않기 때문입니다. 같은 검증 집합에서 행 단위 sampling, 분자 단위 sampling, 출처별로 나눈 분자 단위 sampling을 비교합니다. 전체 MRR과 함께 timsTOF 측정값과 자연물에 해당하는 하위 집단의 결과도 살펴봅니다. 그림 9의 출처별 개수를 보면 어떤 자료가 학습에 큰 영향을 줄지 짐작할 수 있지만 최적 가중치까지 알 수는 없습니다.


## 7. 검색과 유사 구조를 활용한 후보 수집
{: id="7-검색과-유사-구조로-후보를-모은다" }

가장 이해하기 쉬운 출발점은 **library 검색**입니다. 정답을 아는 참조 spectrum들과 질의 spectrum을 비교하고, 닮은 측정값의 구조를 후보로 가져옵니다.

### peak를 대응시킨 뒤 유사도 계산하기
{: id="피크를-맞춘-뒤-유사도를-계산한다" }

먼저 $$m/z$$ 값이 가까운 peak끼리 짝지은 뒤 cosine similarity를 계산할 수 있습니다. 정렬된 세기 벡터를 $$x,y$$라고 하면 다음과 같습니다.

$$
\operatorname{cosine}(x,y)
=\frac{x\cdot y}{\lVert x\rVert_2\lVert y\rVert_2}.
$$

실제로는 두 spectrum의 peak 위치가 정확히 같지 않으므로 허용 오차 안에서 대응시키는 과정이 먼저 필요합니다. 세기에 제곱근을 취해 강한 peak의 지배를 줄이는 방법, precursor에서 조각까지의 질량 차이인 **neutral loss**을 함께 비교하는 방법도 있습니다. 구현의 출발점으로는 [Fast Spectral Cosine 기준 모델][cosine-notebook]과 [matchms][matchms]가 도움이 됩니다.

이 방법의 장점은 해석하기 쉽다는 것입니다. 왜 이 구조가 후보가 되었는지 참조 spectrum을 보여 줄 수 있습니다. 한계도 분명합니다. 정답 구조의 참조 spectrum이 없다면, 단순한 동일 구조 검색으로 정답을 가져올 수 없습니다.

### 질량으로 구조 후보 추리기

이때 [COCONUT][coconut]이나 [PubChem][pubchem]처럼 구조를 모아 둔 database를 사용합니다. 우선 precursor와 이온 형태로 중성 질량을 추정하고, 허용 오차 안에 있는 구조를 모읍니다.

질량 오차를 ppm(parts per million)으로 표현하면 다음과 같습니다.

$$
\operatorname{ppm\ error}
=10^6\frac{m_{\mathrm{measured}}-m_{\mathrm{candidate}}}{m_{\mathrm{candidate}}}.
$$

이 오차의 절댓값이 허용 범위 안에 있는 후보만 남깁니다. 164.083730 Da에서 ±10 ppm은 약 ±0.001641 Da입니다. 이 값은 허용 오차의 크기를 보여 주는 예시이며, 대회에 사용할 최적의 질량 창을 뜻하지 않습니다. 허용 오차를 너무 작게 잡으면 질량 측정이나 이온 형태 처리 과정에서 생긴 오차 때문에 정답이 후보에서 빠질 수 있습니다. 반대로 너무 크게 잡으면 후보 수와 계산량이 늘어납니다.

질량 창을 통과했다는 것은 후보가 될 자격을 얻었다는 뜻입니다. 구조가 맞다는 증거는 아직 아닙니다. Eugenol과 Isoeugenol처럼 같은 분자식의 구조들은 이 단계를 함께 통과합니다.

### 비슷한 분자의 spectrum을 활용하는 analog propagation
{: id="닮은-분자의-스펙트럼을-이용한다-유사-구조-전달" }

정답 자체의 측정값이 없어도 유사한 구조의 spectrum은 있을 수 있습니다. 질의 spectrum과 닮은 참조 분자를 먼저 찾고, 그 분자와 구조적으로 가까운 후보에 점수를 전달하는 방법이 **analog propagation(analog propagation)**입니다. [공개 기준 모델][analog-notebook]에서 이 접근의 실제 구현을 볼 수 있습니다.

아이디어를 단순화하면 다음 점수로 표현할 수 있습니다. 실제 공개 구현의 세부 수식과 동일하다는 뜻은 아닙니다.

$$
S_{\mathrm{analog}}(c\mid q)
=\sum_{a\in\mathcal N(q)}
w(q,a)\,T\!\left(f(c),f(a)\right).
$$

여기서 $$q$$는 질의 spectrum, $$a$$는 그와 비슷한 참조 분자, $$c$$는 평가할 구조 후보입니다. $$w$$는 spectrum 유사도에서 얻은 가중치입니다. $$f$$는 분자 구조를 비트 벡터로 표현한 **molecular fingerprint**, $$T$$는 두 fingerprint의 Tanimoto similarity입니다.

fingerprint는 “이 분자에 이런 국소 구조가 있는가”를 많은 비트로 요약합니다. 켜진 비트 집합을 $$A,B$$라고 할 때 Tanimoto similarity는 다음처럼 교집합을 합집합으로 나눈 값입니다.

$$
T(A,B)=\frac{|A\cap B|}{|A\cup B|}.
$$

이 방식은 측정 spectrum이 없는 구조도 점수를 받을 수 있게 합니다. 다만 질의와 가까운 spectrum이 반드시 구조적으로 가장 가까운 분자에서 왔다고 보장되지는 않습니다. 결국 검색 단서는 여러 점수 중 하나로 사용하는 편이 자연스럽습니다.

### 실측 검색 점수와 유사 구조 점수 계산 예제
{: id="실측-검색-점수와-유사-구조-점수를-계산해-본다" }

공개 Caffeine 기록의 모든 peak를 사용해 **10 ppm 안에서 일대일로 매칭**하고, 최댓값 1로 정규화한 강도에 제곱근을 취합니다. 매칭되지 않은 peak도 벡터의 norm에는 남깁니다. EA030312와 EA030311의 cosine은 **0.9268**, EA030312와 EA030309는 **0.3925**입니다. 이 작은 기록들에서는 매칭 후보가 중복되지 않습니다. 모두 **같은 분자**를 측정한 spectrum 사이의 재현 가능한 유사도이며 분류 성능이 아닙니다. 30%와 75% 사이의 낮은 유사도에는 강한 잔존 precursor의 차이도 작용합니다. precursor를 제거하면 검색 규칙이 달라지므로 별도로 비교해야 합니다.

Cosine은 계산을 직접 따라갈 수 있는 예제입니다. 재현한 엔진에는 entropy 기반 검색과 이온 형태에 따른 질량 이동을 고려한 검색 채널도 들어 있습니다. 주요 유사 구조 특징 중 하나는 앞의 설명용 합산식과 달리 spectrum 유사도의 세제곱과 Tanimoto의 곱을 **최댓값**으로 모읍니다. 두 참조의 `(스펙트럼 유사도, Tanimoto)`가 `(0.8, 0.6)`, `(0.7, 0.9)`라고 가정하면 지지 점수는 **0.3072, 0.3087**이고 최댓값은 0.3087입니다. 합산하면 0.6159가 되어 유사한 참조가 반복될 때 다른 효과가 납니다. 이 가정값은 집계 방식이 확률의 항등식이 아니라 모델 선택임을 보여 줍니다.

검색으로 후보를 모았다고 선택까지 끝난 것은 아닙니다. Eugenol과 Isoeugenol이 모두 남았다면, 다음에는 미지 spectrum이 어느 구조의 특징을 더 지지하는지 물을 수 있습니다.

{% include interactive/article-lab.html id="casmi-cosine" %}

## 8. 후보 구조의 특징 예측
{: id="8-각-후보를-뒷받침하는-구조-특징을-예측한다" }

구조 후보를 확보했다면, 질의 spectrum이 어떤 부분구조를 시사하는지 직접 학습할 수 있습니다. **spectrum→fingerprint 모델**은 각 비트가 켜질 가능성을 예측하고, 이를 후보 구조의 fingerprint와 비교합니다. [MIST][mist]는 이 방향을 이해하는 데 좋은 연구 구현입니다.

예를 들어 모델이 특정 방향족 부분구조와 산소를 포함한 부분구조를 강하게 예측했다면, 그런 특징을 갖는 후보에 높은 점수를 줄 수 있습니다. 출력은 분자 이름 한 개가 아니라 구조 특징에 대한 여러 확률입니다.

각 비트의 예측 확률을 $$p_j$$, 후보의 비트를 $$f_j(c)\in\lbrace 0,1\rbrace$$라고 하면, 독립적인 베르누이 비트를 가정한 점수는 다음처럼 쓸 수 있습니다.

$$
\begin{aligned}
S_{\mathrm{FP}}(c)&=\sum_j f_j(c)\log p_j\\
&\quad+\sum_j(1-f_j(c))\log(1-p_j).
\end{aligned}
$$

실제 fingerprint 비트들은 서로 독립적이지 않으므로 이것은 유용한 점수 모형이지 정확한 화학적 확률의 증명은 아닙니다. 확률 보정, 희귀 비트의 처리, 비슷한 이성질체를 구분하는 학습이 성능에 영향을 줍니다.

### spectrum 표현의 사전 학습
{: id="스펙트럼-표현을-먼저-배울-수도-있다" }

정답 구조가 달린 자료로 바로 학습하는 대신, 많은 spectrum에서 공통 패턴을 먼저 배우는 방법도 있습니다. [DreaMS][dreams]는 이런 사전학습된 spectrum 표현을 제공하는 연구입니다. 이를 검색용 embedding으로 쓰거나, fingerprint 예측 모델의 기반으로 사용할 수 있습니다.

하지만 좋은 표현을 배웠다는 사실만으로 현재의 후보 순위가 개선되지는 않습니다. “spectrum끼리 닮았는가”, “구조가 닮았는가”, “이 후보가 정확한 정답인가”는 다른 학습 목표입니다. 가져온 표현이 마지막 질문에 도움이 되는지는 현재 검증 후보들에서 확인해야 합니다.

### 여러 점수를 하나의 순위로 합치는 방법
{: id="여러-점수를-하나의-순위로-합친다" }

후보마다 다음과 같은 증거를 모을 수 있습니다.

| 점수와 특징 | 의미 |
|---|---|
| 직접 검색 유사도 | 이 구조의 실제 참조 spectrum과 닮았나요? |
| analog propagation 점수 | 질의와 닮은 참조 분자들이 이 후보를 지지하나요? |
| fingerprint 점수 | spectrum에서 예측한 부분구조와 맞나요? |
| 질량, 이온 형태 일관성 | precursor 정보와 양립하나요? |
| 여러 spectrum의 일치 | 다른 에너지와 ionization 조건에서도 지지가 유지되나요? |

여러 점수를 가중합으로 묶을 수도 있고, **ranker**에 입력해 후보의 순서를 학습할 수도 있습니다. ranker에는 정답과 함께 “질량은 맞지만 구조는 틀린” 어려운 오답을 보여 주어야 합니다. 무작위로 가져온 전혀 다른 질량의 오답만 학습하면 실제 후보 목록의 어려움을 배우기 힘듭니다.

[Two Rankers, One Engine][two-rankers] 같은 공개 notebook은 이런 신호들을 한 추론 경로에서 연결하는 참고 자료입니다. 여기서 살펴볼 것은 모델 이름의 개수보다, 어떤 후보가 만들어지고 어떤 특징이 최종 순서를 바꾸는지입니다.

### Bernoulli likelihood에서 logit 내적까지
{: id="bernoulli-우도에서-코드의-logit-내적으로-연결하기" }

후보에 따라 달라지는 항과 같은 질의에서 공통인 항을 나누면 다음과 같습니다.

$$
\begin{aligned}
S_{\mathrm{FP}}(c)&=\sum_j f_j(c)\log\frac{p_j}{1-p_j}\\
&\quad+\underbrace{\sum_j\log(1-p_j)}_{\mathrm{const.}}.
\end{aligned}
$$

따라서 이 점수 가정에서는 후보 fingerprint와 예측 logit의 내적만 계산해도 같은 순서를 얻습니다. 수치 안정성을 위해 확률을 적절히 제한하거나 유한한 logit을 직접 사용합니다. 재현한 엔진도 이런 내적을 ranker의 특징 하나로 사용합니다. 모든 구조에 대해 보정된 사후확률이라는 뜻은 아닙니다.

비트 네 개로 계산해 보겠습니다. $$p=[0.9,0.2,0.7,0.1]$$이고 후보 A가 `[1,0,1,0]`, B가 `[1,1,0,0]`이면 전체 로그 점수는 **−0.7905, −3.0241**입니다. 상대적인 증거는 서로 다른 두 비트에서 나오며 공통 비트는 비교에서 상쇄됩니다. 설명용 비트 벡터이며 Eugenol과 Isoeugenol의 화학적 주석이 아닙니다. 해시된 fingerprint에서는 한 비트가 항상 하나의 명명 가능한 작용기와 일대일로 대응하지 않으므로 비슷한 구조가 여전히 구분되지 않을 수 있습니다.

### ranker의 학습 목표 선택
{: id="순위-모델의-학습-목적도-선택해야-한다" }

공개 엔진의 pointwise 분류기는 MRR을 직접 최적화하지 않고 후보별 정답 여부를 학습합니다. 가능한 대안으로 정답 $$c^+$$와 질량 조건에 맞는 오답 $$c^-$$의 순서를 학습하는 pairwise loss을 생각할 수 있습니다.

$$
\ell_{\mathrm{pair}}=\log\!\left(1+\exp[-(s(c^+)-s(c^-))]\right).
$$

점수 차이가 +1이면 손실은 **0.3133**, −1이면 **1.3133**입니다. Eugenol과 Isoeugenol처럼 같은 분자식의 후보 쌍이 이 목적에서 구분해야 할 대상입니다. 무작위로 고른 500 Da 오답으로는 그 판단을 연습할 수 없습니다. 이 식은 대안적 학습 목적이며 현재 HGB 구현을 설명하는 식은 아닙니다. 정답이 후보 pool에 없는 질의는 별도의 후보 누락으로 집계해야 하고, pool 안에서 일반적인 정답-오답 쌍을 만들 수 없습니다.

fingerprint는 여러 구조 특징을 압축해서 보여 주지만, 닮은 후보가 비슷한 fingerprint 점수를 받을 수도 있습니다. 이때 질문의 방향을 바꿔 볼 수 있습니다. 각 후보가 정말 정답이라면 어떤 spectrum을 만들까요?

## 9. 후보 구조로 실측 spectrum을 설명할 수 있을까요?
{: id="9-후보가-관찰된-스펙트럼을-설명하는지-묻는다" }

지금까지는 관측한 spectrum으로 분자 구조를 추론했습니다. 반대 방향으로도 생각해 볼 수 있습니다. 어떤 후보가 정답이라면 그 구조에서 어떤 fragment가 나올까요? 예측한 spectrum을 실측값과 비교하면 후보가 관측 결과를 얼마나 잘 설명하는지 알 수 있습니다.

구조를 입력받아 spectrum을 예측하는 모델을 **forward model**이라고 합니다. [ICEBERG와 GLACIER][ms-pred]는 이 방법을 구현한 공개 연구 코드입니다. 후보 분자가 분해될 때 어떤 fragment가 생기고 각각의 신호가 얼마나 강할지 예측하면 후보의 순위를 정하는 데 활용할 수 있습니다.

$$
\begin{aligned}
\widehat{s}_c&=g(c,\theta),\\
S_{\mathrm{forward}}(c)&=\operatorname{sim}(s_{\mathrm{observed}},\widehat{s}_c).
\end{aligned}
$$

여기서 $$\theta$$는 이온 형태, collision energy, 장비 같은 측정 조건을 묶어 쓴 것입니다.

다시 Eugenol과 Isoeugenol을 생각해 보겠습니다. 질량만으로는 두 후보의 순서를 정할 수 없지만, 후보별로 예측한 조각 패턴이 관측값과 얼마나 맞는지는 추가 정보가 될 수 있습니다. 바로 이런 **같은 분자식 안의 순위 결정**이 forward model을 시험할 이유입니다.

그러나 예측 spectrum에도 오차가 있습니다. 학습한 장비, 이온 형태, 에너지가 목표 조건과 다르면 두 후보를 구별하는 핵심 peak를 잘못 예측할 수 있습니다. 따라서 기존 점수를 모두 버리고 예측 spectrum 유사도 하나로 교체하기보다, 추가 특징으로 넣었을 때 분자별 순위가 어떻게 달라지는지 비교하는 출발점이 합리적입니다.

<figure class="casmi-figure" id="casmi-fig-10">
  <img src="/assets/img/casmi-2026-guide/evidence-routes.png?v=75b1063f6c5d" alt="실측 spectrum 유사도와 fingerprint, 정방향 예측 계산 예제" width="1630" height="984" loading="lazy">
  <figcaption><strong>그림 10.</strong> 후보 증거를 숫자로 나타낸 세 경로. 직접 검색은 Caffeine 실측 기록을 사용하고, 비트 네 개의 예측과 정방향 강도는 설명을 위해 만든 값입니다. 학습 모델의 성능을 비교한 수치가 아닙니다.</figcaption>
</figure>

**각 방법으로 무엇을 알아낼 수 있고, 어디서 실패할 수 있을까요?** 앞의 세 방법에 analog를 활용하는 방법과 구조를 생성하는 방법을 더해 비교하면 각 실험의 목적이 분명해집니다.

| 접근 | 추가하는 증거 또는 후보 | 특히 확인할 실패 | 먼저 기록할 결과 |
|---|---|---|---|
| 직접 spectrum 검색 | 실제 참조 측정값과의 일치 | 정답 참조가 없거나 조건 차이가 큼 | 참조 유무별 순위와 peak 일치 |
| analog propagation | 유사 참조 구조가 지지하는 후보 | spectrum 유사성이 구조 유사성으로 이어지지 않음 | 후보 Recall@K와 오답의 구조 관계 |
| fingerprint 예측 | 관측값이 시사하는 부분구조 | 같은 분자식의 이성질체가 비슷한 특징을 가짐 | 같은 분자식 후보 사이의 순위 |
| 정방향 예측 | 후보가 관측 spectrum을 설명하는 정도 | 조건 불일치, 조각과 세기 예측 오차 | 분자별 순위 변화와 추가 시간 |
| 신규 구조 생성 | 고정 database 밖의 구조 | 유효한 SMILES가 정확한 정답은 아님 | 정답 키 생성률과 기존 정답의 순위 손실 |

이 표는 방법을 선택하기 위한 비교 기준입니다. 특정 모델의 성능이나 계산 비용을 측정해 우열을 정한 결과는 아닙니다.

### 계산 비용이 큰 모델을 적용할 후보 고르기
{: id="모든-후보에-무거운-계산을-할-필요는-없다" }

후보가 수십만 개라면 구조마다 spectrum을 예측하는 것은 비쌀 수 있습니다. 먼저 빠른 검색과 fingerprint 점수로 후보를 줄이고, 상위 K개에만 정밀 계산을 적용합니다.

가령 **설계 예시로** 400개 분자에 대해 각각 100개 후보, 3개 관찰 조건을 사용하면 최대 12만 개의 후보, 조건 비교가 생깁니다. 이것은 숨은 테스트의 정확한 작업량 예측이 아닙니다. 실제로는 분자별 spectrum 수가 다르고, 같은 후보, 조건을 cache할 수 있는지에 따라서도 비용이 바뀝니다.

MRR이 얼마나 늘었는지와 함께, 그 개선을 얻는 데 실행 시간과 메모리가 얼마나 더 들었는지도 봐야 합니다. 정확하지만 시간 제한을 넘기는 방법은 제출 경로에 그대로 넣을 수 없습니다.

### 실측 결과와 가상의 모델 출력 구분하기
{: id="실측-증거와-가정한-모델-출력을-구분한다" }

75% Caffeine 관측값의 `[138.0662, 110.0713, 195.0878]`에서 정규화 강도는 `[1.0000, 0.21480, 0.10565]`입니다. 어떤 후보의 조건부 모델 예측이 이 위치에서 `[1.0, 0.20, 0.10]`이고 다른 예측이 `[1.0, 0.02, 0.50]`이라고 합시다. 둘 다 최대 peak를 설명하지만, 두 번째는 110 조각을 과소 예측하고 precursor 잔존을 과대 예측합니다. 재점수가 무엇을 비교하는지 보여 주기 위해 **만든 예측값**이며 실제 checkpoint를 실행한 결과가 아닙니다. 실제 점수에는 세 peak 외에 누락, 과잉 예측된 peak도 포함해야 합니다.

공개 forward model을 시험하기 전에는 지원 이온 형태, eV, 정규화 에너지 중 무엇을 받는지, 장비 조건화, 질량 범위, 출력 bin, 학습 구조를 명시합니다. `[M+H]+`로 학습한 checkpoint가 음이온 재점수에도 그대로 유효하다고 볼 수는 없습니다. 분자식 조건부 모델 역시 분자식 추정 단계를 추가하지 않고 알 수 없는 테스트 정답 분자식을 입력받을 수는 없습니다.

이 경로들도 지금까지는 이미 제안된 구조를 평가합니다. database 어디에도 정답이 없다면 관찰값을 잘 설명하는 구조를 새로 제안하는 단계가 필요합니다.

## 10. database에 없는 분자의 구조 생성
{: id="10-데이터베이스-밖의-분자-신규-구조-생성의-역할" }

유형 3의 정답은 PubChem과 COCONUT에 없습니다. 우리가 만든 후보 pool에도 정답이 없다면 그 pool 바깥의 구조를 제안하는 경로가 필요합니다. 이처럼 새로운 분자 구조를 제안하는 방법을 **신규 구조 생성(de novo generation)**이라고 합니다. spectrum을 보고 SMILES를 생성하거나, 추정 분자식에 맞는 분자 그래프를 탐색하거나, 기존 후보의 일부를 변형할 수 있습니다.

[MassSpecGym][massspecgym]은 검색뿐 아니라 신규 구조 생성과 spectrum 예측을 구분된 과제로 제공합니다. [FOAM][foam]은 분자식 제약 아래에서 구조를 탐색하고 spectrum 예측 모델을 평가 함수로 사용하는 접근을 살펴볼 수 있는 자료입니다.

생성 모델의 결과는 다음 단계를 차례로 통과해야 합니다.

1. **문법적으로 읽을 수 있는가:** RDKit으로 parsing되는 SMILES인가요?
2. **질량과 분자식이 맞는가:** precursor 정보와 모순되지 않나요?
3. **화학적으로 그럴듯한가:** 비정상적인 결합이나 부적절한 구조가 아닌가요?
4. **관측 spectrum을 설명하는가:** 실제 조각 패턴이 생성 후보를 뒷받침하나요?
5. **정답 연결성인가:** 대회의 구조 식별 키가 정답과 같은가요?

첫 단계의 성공률이 높아도 마지막 단계의 성공률은 낮을 수 있습니다. 정답과 fingerprint가 아주 비슷한 구조를 생성했더라도, 대회는 정확한 키가 다르면 점수를 주지 않습니다.

### 생성한 후보의 순위 결정
{: id="생성-후보를-어디에-넣는지도-예측의-일부다" }

후보를 생성했다고 무조건 1위에 삽입하면 기존의 맞는 답을 뒤로 밀 수 있습니다. 원래 정답이 1위였는데 오답을 앞에 끼워 넣으면 그 분자의 점수는 1에서 0.5로 줄어듭니다.

목록 끝의 빈자리에 후보를 추가하면서 기존 순서를 그대로 유지한다면 그 앞의 정답 순위는 변하지 않습니다. 하지만 최종 25개를 넘기거나 중간에 후보를 삽입하면 효과가 달라집니다. 생성 모델은 후보의 품질뿐 아니라 **기존 후보를 대체할 만큼 신뢰할 수 있는지**까지 검증해야 합니다.

이 때문에 첫 실험에서 바로 대규모 생성 모델을 학습하기보다는, 검색 후보의 누락과 순위 오류 중 어느 쪽이 더 큰 문제인지 먼저 알아보려 합니다. 후보 안에 정답이 많은데 같은 분자식의 오답이 앞서는 경우라면, 생성보다 순위 개선이 직접적인 다음 단계가 됩니다.

### 분자 그래프를 바꾸는 예제와 한계
{: id="그래프를-실제로-바꾸는-예와-그-한계" }

Isoeugenol의 `COc1cc(C=CC)ccc1O`에서 곁사슬 이중결합 위치를 옮기면 Eugenol의 `COc1cc(CC=C)ccc1O`이 됩니다. `C10H12O2`, 정확질량, DBE = 5는 바뀌지 않습니다. 두 문자열은 모두 유효하지만 평가 키는 다릅니다. 빠진 후보를 그래프 편집으로 제안하는 구체적인 예이며, 어느 구조가 관측 spectrum에 맞는지까지 알려 주지는 않습니다. 알려진 구조 benchmark에서 Eugenol을 제외하면 생성의 대리 실험이 될 뿐, 새 분자를 발견한 것은 아닙니다.

분자식 제약 탐색이라면 분자식 후보 목록부터 평가합니다. 질의 100개 중 90개에서만 정답 분자식이 들어 있다면, 그 목록 안으로 제한한 탐색은 최대 90개까지만 회수할 수 있습니다. 그래프 유효율, 중복 제거 후 구조 수, 정답 키 recall, 결합 후 순위, 모델 호출 수를 따로 기록합니다. Beam을 문자열 100개에서 1,000개로 늘려도 중복만 주로 늘 수 있으므로 문자열 수보다 고유 구조와 정확한 정답 회수가 중요합니다.

검색, 예측, 생성을 결합하면 여러 단계를 거쳐 정답 정보가 검증에 섞일 수 있습니다. 새 분자에서 성능이 좋아진 것인지, 같은 분자의 정답을 이미 본 덕분인지 구분하려면 어느 단계에서 어떤 분자를 학습에 썼는지 알아야 합니다.

## 11. 분자 단위 OOF에서 학습에 쓰면 안 되는 데이터
{: id="11-분자-단위-oof-어디까지-학습에서-제외해야-하나" }

**OOF(out-of-fold) 예측**은 각 샘플이 포함된 fold를 학습에서 제외한 모델로 만든 예측입니다. 정답을 직접 학습한 효과를 줄인 상태에서 모델을 비교하고 ensemble 가중치를 정하는 데 씁니다. OOF는 예측을 만드는 절차입니다. 같은 구조들로 학습한 여러 seed의 모델을 평균했다고 OOF가 되지는 않습니다. [GroupKFold][groupkfold] / [stacking][stacking]

### pipeline 전체에 같은 분할을 적용하는 이유
{: id="하나의-분할이-전체-파이프라인을-따라가야-한다" }

같은 Caffeine이라도 collision energy가 다르면 spectrum의 모양이 달라질 수 있습니다. 한 조건에서 얻은 spectrum으로 학습하고 다른 조건에서 얻은 spectrum으로 검증한다고 해 봅시다. 입력은 처음 보는 spectrum이지만 정답인 분자 구조는 학습할 때 이미 봤습니다. 처음 보는 구조를 찾아내는 능력을 평가하려면 검증할 분자에서 얻은 spectrum을 모두 학습에서 빼야 합니다.

그래서 평가에 쓰는 정규화 구조 키가 같으면 한 그룹으로 묶습니다. 실측 예제의 Caffeine spectrum은 모두 `RYYVLZVUVIJVGH`에 해당하므로 collision energy나 출처가 달라도 같은 outer fold에 넣습니다. SMILES 표기나 tautomer가 달라도 정규화한 키가 같으면 마찬가지입니다.

<figure class="casmi-figure" id="casmi-fig-11">
  <img src="/assets/img/casmi-2026-guide/validation-design.png?v=b60ae0c98424" alt="유형 2 검증에서 Caffeine 질의, 참조 제외, 구조 후보 유지의 구분" width="1630" height="1023" loading="lazy">
  <figcaption><strong>그림 11.</strong> 같은 구조 키의 참조와 지도학습 예제를 모든 단계에서 함께 제외합니다. 질의 측정값은 예측 입력으로, 구조 그래프는 유형 2의 후보로 남깁니다. 알려진 기록을 이용한 분할 설계이며 완료된 검증 결과가 아닙니다.</figcaption>
</figure>

유형 2에 가까운 비교에서는 검증 분자가 세 가지 역할을 합니다. **질의 spectrum**은 예측에 사용하고, **참조 spectrum과 지도학습 정답**은 학습과 검색에서 제외하며, **구조 자체는 후보로 남겨 둡니다**. 세 역할을 한 테이블로 취급해 분자를 모두 지우면 후보 제외 실험으로 바뀝니다.

| 구성 요소 | 바깥 검증 fold의 Caffeine 처리 | 이유 |
|---|---|---|
| 참조 spectrum library | 모든 library에서 같은 정규화 키의 spectrum을 제거합니다. | 검증 구조의 참조 측정값을 직접 찾아 정답을 회수하지 못하게 합니다. |
| fingerprint encoder, spectrum 예측 모델 | 지도학습에서 해당 구조의 예제를 제외합니다. 고정된 사전학습 가중치는 따로 확인합니다. | 검색 자료에서 지웠다고 가중치의 학습 내용까지 사라지지는 않습니다. |
| 구조 후보 database | 유형 2에서는 Caffeine을 유지하고, 유형 3에 가까운 생성 검증에서는 제거합니다. | 정답 후보의 존재 여부가 평가할 과제를 결정합니다. |
| 순위 학습 행, 보정 모델, ensemble 가중치, 중단 임계값 | 바깥 검증 fold 없이 학습하고 선택합니다. | 이 단계의 정답과 선택도 pipeline 학습의 일부입니다. |
| 후보 구조에서 계산한 질량, fingerprint | 유형 2에서는 Caffeine의 후보 측 정보로 사용할 수 있습니다. | 구조에서 결정적으로 계산한 특징은 정답 spectrum의 관측값과 다릅니다. |

### base model의 OOF와 stacker의 독립 평가
{: id="기본-모델의-oof와-스태커의-독립-평가는-다르다" }

분자 $$u$$가 속한 fold를 $$f(u)$$라 하면, 후보 $$c$$에 대한 모델 계열 $$m$$의 OOF 출력은 다음처럼 쓸 수 있습니다.

$$
z_{u,c}^{(m)}=s_m^{(-f(u))}(\mathcal S_u,c).
$$

위 첨자는 해당 fold를 제외하고 학습했다는 뜻입니다. 후보별 표에는 **분자 키와 후보 키를 함께 인덱스**로 저장합니다. 어떤 모델의 0번 행인 후보 A가 다른 모델의 0번 행인 후보 B와 잘못 결합되면 안 됩니다. 후보 pool이 다르면 합집합을 명시적으로 만들고, 반환되지 않은 후보를 따로 표현합니다. 순위 기반 점수라면 미반환 후보에 지지 점수 0을 줄 수 있으며, 이를 1위로 취급해서는 안 됩니다.

구조 1,000개씩 5개 fold로 나눴다고 합시다. fingerprint 모델이 5,000개 전체에 OOF 예측을 만들었습니다. 그 표 전체로 ranker를 학습한 뒤 같은 표에서 점수를 보고하면, ranker는 평가 정답을 이미 본 것입니다. encoder 출력은 OOF였지만 pipeline 전체가 독립적으로 평가된 것은 아닙니다.

엄격하게 검증하려면 먼저 **분자 구조 단위로 outer fold를 나눠** pipeline 전체를 평가합니다. 검증용으로 남긴 outer fold를 제외한 학습 데이터에서 inner OOF 방식으로 encoder의 특징을 구하고, 이 특징으로 ranker와 보정 모델을 학습합니다. 이어서 학습 데이터 전체로 encoder를 다시 학습한 뒤 검증용 질의의 특징을 구합니다. 해당 질의의 정답을 본 적 없는 ranker가 이 특징으로 점수를 매깁니다. 각 outer fold에 대해 이 과정을 반복합니다. 이렇게 얻은 예측으로 ensemble 가중치까지 정한다면 최종 성능을 추정할 평가 집합을 따로 남겨 두거나, 모델 선택과 평가를 분리하는 단계를 하나 더 둬야 합니다. 추가 학습 비용이 부담스러운 소규모 실험에서는 처음부터 개발용, 선택용, 최종 점검용으로 데이터를 나눠 고정해도 됩니다.

전체 데이터로 미리 만든 encoder OOF 표를 다시 나눠 ranker를 교차검증하는 것만으로는 충분하지 않습니다. ranker의 학습 행을 만든 encoder가 바깥 평가 구조를 학습했을 수 있으므로, 특징 생성도 바깥 학습 집합 안에서 다시 해야 합니다. 순위 점수로 보정 모델이나 경로 선택 규칙을 학습한다면 ranker 자체의 cross-fitted 출력도 구분해 만듭니다. 바깥 평가 집합을 끝까지 보존한 경우에는 그 집합에서 전체 절차를 독립적으로 평가할 수 있습니다.

후보 생성도 같은 분할을 따라야 합니다. 실제 검색 경로의 후보 recall을 측정해야 합니다. 검증 후보 pool에 정답을 강제로 넣는 실험은 **정답 후보가 있다는 조건에서 ranker를 진단**할 때는 유용하지만, 전체 pipeline의 MRR로 보고할 수는 없습니다.

### 숫자로 살펴보는 ensemble의 효과
{: id="앙상블을-숫자로-읽어-보기" }

검증 분자 세 개를 놓고 계산한 예제입니다. 모델 A의 정답 순위가 `[1, 2, 25]`, 모델 B가 `[2, 1, 25]`, 후보 키를 맞춰 결합한 결과가 `[1, 1, 25]`라고 가정하면 MRR은 각각 **0.5133, 0.5133, 0.6800**입니다. 정답의 순위 세 개만으로 실제 결합 결과를 유도할 수는 없으며, 경쟁하는 모든 후보의 점수나 순위가 필요합니다.

반면 세 번째 모델이 A와 완전히 같은 순서를 반환한다면 단독 점수가 높더라도 새 순위 정보를 더하지 못합니다. 실제 OOF에서는 후보 점수 사이의 의존성과 **분자별 reciprocal rank 변화**를 함께 봅니다. Bootstrap에서도 분자 단위로 표본을 다시 뽑고 같은 분자에서 반복 측정한 spectrum은 함께 묶습니다. 후보 Recall@K, MRR, Top-1에 더해 이온 형태, 질량, 장비와 출처, 관찰 수별 결과를 남깁니다. 골격 단위 holdout은 더 먼 화학 구조로의 일반화를 보는 추가 점검이지, 원래 평가하려는 과제의 정의를 대신하지 않습니다.

공개 가중치를 사전 학습할 때 어떤 구조를 사용했는지 모르면 검증의 독립성을 확인하는 데 한계가 있습니다. 이후 단계에 GroupKFold를 적용해도 앞서 학습한 표현 모델에서 검증 분자를 제외했다고 보장할 수는 없습니다. 이때는 공개 모델을 고정한 상태에서 평가한 결과라고 기록합니다.

## 12. 공개된 실험 결과와 현재 진행 상황
{: id="12-공개-작업은-지금-어디까지-왔나" }

공개된 출발점은 이미 가장 비슷한 spectrum 하나를 찾는 수준을 넘어섰습니다. 측정 spectrum library, 학습 자료와 COCONUT에서 가져온 구조 후보, fingerprint 예측 모델, 여러 증거를 결합하는 ranker를 연결할 수 있습니다. 처음 참가하는 입장에서는 무엇을 먼저 재현하고, 그다음 어떤 오류를 조사할지 정하는 것이 중요합니다.

### 확인 시점에 따른 leaderboard 해석
{: id="리더보드는-확인-시각이-있는-측정값으로-읽는다" }

**2026년 9월 27일 02:59:30 UTC**에 내려받은 공개 leaderboard에는 **점수가 있는 팀 1,608개**가 들어 있었습니다. 아래 표는 그 파일을 집계한 결과이며 실시간 수치가 아닙니다. [공개 leaderboard][leaderboard]

| 당시 관찰한 항목 | 값 | 읽는 방법 |
|---|---:|---|
| 공개 MRR@25 최고점 | 0.425 | 공개 평가의 선두 수준입니다. 이 숫자만으로 사용한 방법은 알 수 없습니다. |
| 공개 점수 2위와 3위 | 0.421 / 0.412 | 여러 팀이 0.40을 넘었습니다. |
| 팀 점수의 중앙값 | 0.292 | 내려받은 팀 항목의 절반이 이 값 이하였습니다. |
| 0.335 이상 0.342 이하인 팀 수 | 263 | 공개 기준 방법과 가까운 좁은 구간에 많은 팀이 모여 있습니다. 같은 코드를 쓴다는 증거는 아닙니다. |

MRR 0.425는 **분자의 42.5%를 1위로 맞혔다는 뜻이 아닙니다**. 순위의 역수를 평균하므로, 1위 정답, 하위 순위 정답, 실패의 서로 다른 조합에서 같은 값이 나올 수 있습니다. 공개 순위만으로 비공개 최종 순위를 알 수도 없습니다. 공개 점수가 조금 달라졌다면 따로 남겨 둔 검증 분자에서 어느 정답의 순위가 바뀌었는지 확인해야 합니다.

2절의 네 분자 예시에서 정답 순위는 1위, 2위, 5위, 목록 밖이었습니다. 이를 2위, 2위, 2위, 5위로 바꿔도 MRR은 (0.5 + 0.5 + 0.5 + 0.2) / 4 = 0.425입니다. Top-1 정확도는 25%에서 0%로 떨어지고 Hit@25는 75%에서 100%로 오르지만 MRR은 그대로입니다.

### 공개 notebook에 새로 추가된 기능
{: id="공개-노트북은-무엇을-더했나" }

아래 점수는 같은 9월 27일 조사에서 notebook의 실제 점수 표시를 확인한 것입니다. 표시한 버전에 해당하며, 구성 요소 하나만 바꾼 통제 실험의 비교표는 아닙니다. 특히 notebook의 **최고점(Best Score)**은 화면에 현재 표시된 소스보다 이전 버전의 결과일 수 있습니다.

| 공개 notebook과 확인 버전 | 표시된 공개 점수 | 전체 흐름에서 읽을 부분 |
|---|---:|---|
| [Analog Propagation][analog-v10], 최고점 버전 V10 | 0.335 | 측정 spectrum 검색, 닮은 구조를 통한 증거 확장, 학습된 특징의 결합으로 이어지는 공통 기반입니다. 조사 당시 소스 화면은 V32였지만 0.335는 V10의 점수입니다. |
| [Fast Spectral Cosine baseline][cosine-v17], V17 | 0.339 | 단순 검색을 연상시키는 이름과 달리, 전처리 선택과 여러 점수 경로를 이어받아 발전한 pipeline을 볼 수 있습니다. |
| [Two Rankers, One Engine][two-rankers-v1], V1 | 0.337 | 공통 후보 엔진 안에서 서로 다른 순위와 그 결합을 명시적으로 다룹니다. |
| [Evgen Dvorkin의 Enveda CASMI notebook][evgen-notebook], V15 | 0.342 | 공개 two-ranker 변형으로, 실제로 재현하며 시작하기 좋은 기반입니다. |
| [Ahmed Beratozer의 v3 추론 notebook][ahmed-v3], V6 | 0.358 | 더 풍부한 엔진에 별도로 제어하는 PubChem 후보 경로를 더했습니다. 필요한 입력 일부는 비공개입니다. |
| [Ahmed Beratozer의 v4f 추론 notebook][ahmed-v4f], V1 | 0.362 | 더 많은 순위 증거와 ICEBERG 재평가가 포함됩니다. 비공개 입력 때문에 notebook만으로 독립 재현하기는 어렵습니다. |

이 사례들에서는 **이미 측정한 분자를 알아보기 → 참조 spectrum이 없는 알려진 구조로 확장하기 → 갈수록 비슷한 후보를 구별하기**라는 흐름을 읽을 수 있습니다. 그렇다고 추가된 구성 요소마다 인과적인 성능 향상이 입증된 것은 아닙니다. 점수가 높은 notebook은 학습 자료, 후보 집합, 특징, 모델을 함께 바꿨을 수 있습니다. 예를 들어 0.362는 그 제출 pipeline의 결과이지, 그 자체로 측정된 “ICEBERG의 개선 폭”은 아닙니다.

공개 코드를 보면 모델 이름만으로는 방법을 재현할 수 없다는 점도 드러납니다. notebook의 입력 탭에서 구조 목록은 가능한 답을 제공하고, fingerprint 가중치는 spectrum을 구조 증거로 바꾸며, 모의 순위 학습 자료는 후보의 순서를 가르칩니다. package 파일은 오프라인 실행을 가능하게 합니다. 이 조합을 재현하려면 입력 버전도 서로 맞아야 합니다. 비공개 가중치에 의존하는 코드에서도 아이디어는 배울 수 있지만, 곧바로 실행 가능한 기준 방법을 얻는 것은 아닙니다.

### 현재 성능을 제한하는 요인
{: id="지금-진전을-막는-것은-무엇으로-보이나" }

[약 30회 제출을 돌아본 참가자 글][thirty-submissions]은 정답 구조가 후보에 있어도 같은 분자식의 오답이 앞서는 경우를 자주 보고합니다. [점수 정체에 관한 논의][plateau]에서도 특징이나 모델을 추가했지만 개선이 작았던 사례를 볼 수 있습니다. 이는 각 참가자의 실험 조건에서 나온 관찰이며 숨은 데이터 전체를 측정한 결과는 아닙니다.

앞의 Eugenol과 Isoeugenol 예제가 이런 선택의 성격을 보여 줍니다. 질량 필터는 둘 다 통과시킬 수 있고, 대략적인 구조 특징도 둘 다 지지할 수 있습니다. 여기서 필요한 새 신호는 타당한 이유로 두 후보의 상대 순위를 바꾸는 정보입니다. 더 큰 database가 빠진 정답을 찾아 줄 수도 있지만, 비슷한 오답만 주로 늘린다면 ranker의 과제는 더 어려워집니다. 정답을 후보에 포함하는 능력과 그 후보를 앞에 놓는 능력을 따로 재야 합니다.

그래서 공개 점수가 0.34에 가까운 방법을 **작동 원리를 파악하기 위한 baseline**으로 삼으려 합니다. parameter를 반복해서 조정해 그 점수를 맞히는 것이 목표는 아닙니다. 선두 팀의 공개 점수를 보면 개선 여지가 있습니다. 다만 그 차이가 후보의 범위, 순위를 매기는 방법, 구조 생성, 상위 팀이 공개하지 않은 방법의 조합 중 어디에서 비롯됐는지는 점수만으로 알 수 없습니다.

### 이 프로젝트에서 확인한 결과와 남은 과제
{: id="이-프로젝트가-확보한-것과-아직-확인하지-못한-것" }

두 ranker를 결합한 공개 엔진을 재현해 제출한 결과는 **공개 MRR@25 0.342**였습니다. 프로젝트 제출 기록과 Kaggle의 완료 응답에서 확인한 baseline 점수입니다.

다음 과제는 로컬에서 믿고 비교할 수 있는 검증 환경을 만드는 일입니다. 특히 유형 2를 평가하려면 검증 분자의 정답 spectrum과 지도학습에 쓰이는 정답 정보를 제외하되, 정답 구조 자체는 후보 pool에 남겨야 합니다. 새 forward model이나 ranker, 생성 방법으로 성능이 개선되는지는 아직 독립적으로 검증하지 못했습니다. 다음 버전에 어떤 변경을 반영할지는 이 검증 결과를 보고 정하려 합니다.

### 다음 실험을 정할 때 참고할 자료
{: id="자료는-다음-판단에-필요한-순서로-읽는다" }

| 자료 | 먼저 볼 부분 | 이 프로젝트에서 답하려는 질문 |
|---|---|---|
| [Fast Spectral Cosine 기준 모델][cosine-notebook] | library 검색 부분의 peak 처리와 질량 인덱스 | 직접 검색을 어떻게 구현하나요? 전체 notebook 점수에는 다른 경로의 효과도 포함됩니다. |
| [analog propagation 기준 모델][analog-notebook] | 후보 pool, 유사 분자 전달, fingerprint 점수 | 측정값이 없는 구조에 어떻게 점수를 주나요? |
| [Two Rankers, One Engine][two-rankers] | 여러 점수의 결합과 분자별 출력 | 각 증거가 최종 순서에 어떻게 반영되나요? |
| [MassSpecGym][massspecgym] | 검색, 신규 구조 생성, spectrum 예측 과제와 분할 | 서로 다른 능력을 어떻게 나누어 평가하나요? |
| [MIST][mist] / [DreaMS][dreams] | spectrum 표현과 구조 특징 예측 | 검색에서 얻지 못한 정보를 학습할 수 있나요? |
| [ICEBERG, GLACIER][ms-pred] | 후보별 spectrum 예측과 조건 입력 | 같은 분자식의 후보를 더 잘 구별하나요? |
| [FOAM][foam] | 분자식 제약 탐색과 호출 예산 | 제한된 계산 안에서 새 구조를 만들 수 있나요? |

## 13. 효율적인 학습과 제출 예산에 맞는 ensemble 선택
{: id="13-효율적으로-학습하고-제출-예산에-맞는-앙상블을-고른다" }

Kaggle에서는 검증 데이터의 예측 결과를 보고 서로 보완하는 모델을 고릅니다. CASMI에서는 모델마다 후보 집합이 다르고, 연산 비용이 큰 중간 결과를 여러 모델이 공유할 수 있다는 점도 고려해야 합니다. 목표는 **시간과 메모리 한도 안에서 최종 후보 순위의 MRR을 높이는 것**입니다. 모델별 점수의 합만으로는 어느 조합이 가장 나은지 판단할 수 없습니다.

### 서로 다른 세 가지 시간 예산

| 예산 | 포함되는 작업 | 실제 의미 |
|---|---|---|
| 오프라인 개발 | 모델 학습, fold별 예측, 후보 구성, ranker 학습, ensemble 선택 | 추론 9시간 제한이 이전의 모든 학습을 합쳐 9시간 안에 끝내라는 뜻은 아닙니다. |
| Kaggle 개발용 GPU 할당량 | 개발 세션과 버전 실행에서 사용하는 계정의 GPU 시간 | 공식 안내는 주당 30시간 또는 자원, 수요에 따라 그 이상으로 설명합니다. 실제 할당량을 확인해야 합니다. |
| 제출 notebook 한 번의 실행 | 로딩, 전처리, 검색, 실행 중 학습, 추론, 결합, CSV 검사 | CPU와 GPU 모두 인터넷 없이 **9시간 이내**에 전체 과정을 마쳐야 합니다. |

세 제약은 따로 계산해야 합니다. 주최 측은 비공개 외부 클라우드에서 학습한 뒤 가중치를 Kaggle로 가져오는 방법을 명시적으로 허용했습니다. 대회 데이터를 공개해도 된다는 뜻은 아닙니다. [실행 조건][competition] / [Kaggle GPU 할당량][gpu-quota] / [주최 측 답변][external-training]

**예산 계산 예제**로, 모델 계열 3개 × fold 5개 × seed 2개 × 학습당 선택한 백엔드 할당량 2시간이면 벌써 **60 GPU시간**입니다. OOF 특징 생성과 최종 재학습 비용은 아직 더하지 않았습니다. 각 학습이 해당 백엔드 할당량을 두 시간씩 소비한다고 가정할 때, 주당 30시간이 주어진다면 두 주의 할당량 전체에 해당합니다. GPU를 병렬로 쓰면 경과 시간은 줄어도 GPU시간의 총비용이 사라지지는 않습니다. 따라서 새 표현 모델을 고정된 개발 집합에서 먼저 평가한 뒤 전체 fold와 여러 seed로 확장하는 편이 CSV 저장 몇 초를 줄이는 것보다 훨씬 큰 차이를 만들 수 있습니다.

### 재현한 ensemble의 구성
{: id="현재-재현한-엔진은-무엇을-앙상블하는가" }

현재 공개 코드 기반 엔진은 spectrum별 FPNet과 병합 spectrum용 FPNet 두 종류를 불러옵니다. 또 서로 다른 순위 학습 표에서 seed와 class 사전확률을 바꿔 **gradient-boosting 분류기 16개와 12개**를 학습합니다. 각각 31개와 51개 특징을 사용합니다. 집합 안에서는 확률을 평균하고, 두 집합은 주로 **분자 안에서 정규화한 순위를 0.88/0.12로 결합**합니다. 원시 확률을 이 비율로 더하는 방식은 아닙니다. 같은 학습 행을 공유하는 seed ensemble만으로 pipeline 전체의 OOF 검증이 성립하지도 않습니다. [공개 엔진의 계보][evgen-notebook]

현재는 notebook이 실행되는 동안 소형 분류기 28개를 학습하므로 학습 시간도 제출 실행 시간에 포함됩니다. 분류기를 미리 학습해 저장하면 이 시간을 줄일 수 있습니다. 다만 데이터와 package 버전, 수치 연산 결과, 최종 출력이 일치하는지 확인해야 합니다. 이 최적화 방안은 아직 프로젝트에서 검증하지 않았습니다.

### CPU와 GPU 작업이 섞인 구간의 실행 시간 측정
{: id="cpugpu-작업이-섞인-구간부터-계측한다" }

기존 실행 로그를 보면 규모를 구체적으로 가늠할 수 있습니다. 아래 두 실행은 모두 공개 예제 파일의 **spectrum 1,213개와 분자 400개**를 처리했습니다. 실행 측정값이며 숨은 테스트의 정확도나 소요 시간을 보장하는 수치는 아닙니다.

<figure class="casmi-figure" id="casmi-fig-12">
  <img src="/assets/img/casmi-2026-guide/runtime-breakdown.png?v=7bbf3f0f3f47" alt="기존 공개 예제 실행 로그의 T4와 CPU 구간별 시간" width="1782" height="1183" loading="lazy">
  <figcaption><strong>그림 12.</strong> spectrum 1,213개와 분자 400개를 처리한 기존 notebook 로그. 구간마다 여러 작업이 섞여 있으며 특히 MetFrag와 GBM 학습은 따로 계측되지 않았습니다. 준비 구간은 반올림한 전체 시간에서 나머지 구간을 뺀 값입니다. 공개 예제 실행 측정이며 숨은 테스트의 시간 예측이 아닙니다.</figcaption>
</figure>

| 로그 구간 | T4 실행, 분 | CPU 실행, 분 | 실제 포함된 작업 |
|---|---:|---:|---|
| 테스트 로드 완료 → MetFrag 시작 | 28.62 | 35.90 | spectrum 검색 채널과 FPNet. GPU 추론만의 시간이 아닙니다. |
| MetFrag 시작 → GBM 12개 학습 완료 | 9.66 | 13.59 | 조각 특징 계산과 **GBM 12개 학습**. |
| GBM 12개 학습 완료 → GBM 16개 학습 완료 | 3.08 | 3.83 | 해당 경로의 점수 계산과 **GBM 16개 학습**. |
| GBM 16개 학습 완료 → 제출 표 준비 완료 | 2.10 | 2.49 | 나머지 점수 계산, 중복 제거, 제출 표 구성. |
| CSV 구성까지 보고된 경과 시간 | **49.3** | **63.6** | Manifest에 기록된 시간. 이후 해시 계산, 플랫폼 종료는 제외합니다. |

더 빠른 가속기를 사용해도 CPU 검색, 로딩, ranker 학습은 없어지지 않습니다. 전체 시간을 spectrum 수의 비율로 단순 확대해서도 안 됩니다. 준비 작업은 대체로 고정 비용이고, spectrum 추론은 관찰 수에, 후보 점수 계산은 후보 수와 밀도에 따라 늘어납니다. 이 로그는 더 세분된 프로파일링의 출발점이지 특정 구성 요소의 속도 향상을 따로 입증한 결과는 아닙니다.

### 학습에 쓸 연산 자원의 배분
{: id="학습-계산량을-어디에-쓸-것인가" }

우선 서로 다른 오류를 고칠 가능성이 있는 **서로 다른 모델 계열**을 비교합니다. 예를 들어 spectrum encoder, forward model, 별도 증거를 쓰는 ranker입니다. 같은 그룹 분할과 데이터 예산에서 각 계열의 통제된 설정 하나부터 비교합니다. 학습비가 크다면 작은 고정 집합에서 선별하고, 유용한 설정만 전체 fold와 여러 seed로 확장합니다. 선별 점수는 모델 선택용이며, 선택된 시스템을 확인할 평가 집합은 따로 남깁니다.

모델, fold, 후보 구성 규칙을 고정한 뒤에는 후보 키를 맞춘 OOF 예측을 한 번 저장합니다. 가중치를 바꾸거나 가벼운 결합 모델을 비교할 때마다 encoder를 다시 학습할 필요는 없습니다. 원본 parsing이나 후보 구조에서 결정적으로 계산한 특징도 공유할 수 있습니다. 다만 학습되는 변환, 정답에서 만든 참조 library, 지도학습 특징에는 fold 경계가 적용됩니다. 전역 cache로 저장했다고 분할 사이에 공유해도 되는 것은 아닙니다.

학습 epoch와 조기 종료 기준에도 바깥 평가 정답을 쓰지 않습니다. 실패하거나 버린 학습까지 포함해 명시한 계산 예산에서 개선량을 비교합니다. seed 두 개를 더 돌려도 같은 분자를 틀리는데 새 표현 모델은 그 오류를 고친다면, 다음 학습 예산은 새 표현에 쓰는 편이 나을 수 있습니다. 판단 근거는 새로운 모델 이름이 아니라 같은 분자에서 비교한 순위 변화입니다.

### OOF를 만든 뒤 제출에 쓸 fold 모델 고르기
{: id="oof를-만들었다고-제출-때-모든-fold-모델을-써야-하는-것은-아니다" }

5-fold 학습을 마치면 checkpoint 다섯 개가 남습니다. 제출에서는 전부 쓰거나, 검증한 일부만 쓰거나, 허용된 전체 자료로 다시 학습한 모델 하나를 쓸 수 있습니다. 이때 추론 비용과 분산을 얼마나 줄일 수 있는지, 학습 자료를 얼마나 쓸 수 있는지 함께 고려합니다. 전체 자료 재학습은 점수 보정도 바꿀 수 있습니다. 하나의 fold 모델이 만든 OOF 특징으로 학습한 ranker에 다섯 모델의 평균 특징을 넣으면 입력 분포가 달라질 수 있으므로, checkpoint의 개수가 아니라 **실제로 배포할 구성**을 검증해야 합니다.

전체 자료를 다섯 fold로 나눠 학습했다고 합시다. 한 검증 분자에 대해 다섯 모델의 예측을 모두 평균한 값은 OOF 예측으로 쓸 수 없습니다. 그중 네 모델은 해당 분자를 학습했을 수 있습니다. 배포할 ensemble을 평가할 때는 기여하는 모든 모델에서 바깥 검증 분자를 제외해야 합니다.

예를 들어 분자 400개, 분자당 spectrum 3개, 각 입력 형태마다 fold 모델 5개라면 개별 spectrum과 병합 spectrum encoding은 대략 **5 × (1,200 + 400) = 8,000회**입니다. 후보 100개를 세 조건에서 평가하는 forward model은 최대 **5 × 400 × 100 × 3 = 600,000회**의 후보-조건 계산이 필요합니다. 한 번의 연산 크기가 다르므로 횟수 비율이 곧 속도 비율은 아닙니다. 배치 처리 효과까지 반영한 후보-조건당 실측 비용이 10 ms라고 가정하면 이 단계만 100분입니다. **10 ms는 설명을 위한 가정이며 여기서 측정한 값이 아닙니다.**

### 제약이 있는 조합 최적화로 모델 선택하기
{: id="모델-선택을-제약이-있는-조합-최적화로-본다" }

직렬 실행을 가정하면 비용을 다음처럼 나눌 수 있습니다.

$$
\begin{aligned}
T(\mathcal M,g)&=T_{\mathrm{load}}+T_{\mathrm{shared}}\\
&\quad+\sum_{m\in\mathcal M}T_m^{\mathrm{incremental}}(g)\\
&\quad+T_{\mathrm{runtime\ fit}}+T_{\mathrm{output}}.
\end{aligned}
$$

공유 후보 인덱스나 encoder 특징은 한 번만 셉니다. 추가 비용은 이미 선택한 모델과 경로 선택 규칙 $$g$$에 따라 달라집니다. 병렬 실행 시간은 개별 작업의 소요 시간을 더한 값과 다를 수 있으므로, 작업 간 의존성과 자원 경합도 함께 측정합니다.

모델 선택은 다음 문제로 정리할 수 있습니다.

$$
\begin{aligned}
\max_{\mathcal M,w,g}\quad &\widehat{\operatorname{MRR}}_{\mathrm{selection}}
\!\left(\operatorname{Fuse}_{w,g}(\mathcal M)\right)\\
\text{subject to}\quad &\widehat T_{\mathrm{stress}}(\mathcal M,g)+\Delta\leq9\ \mathrm{h},\\
&M_{\mathrm{peak}}\leq M_{\mathrm{available}}.
\end{aligned}
$$

$$w$$는 결합 parameter, $$\Delta$$는 측정에 근거해 남긴 여유 시간이고, 모자 기호는 추정값임을 뜻합니다. 새로운 입력의 작업량까지 보장하는 식은 아닙니다. 명시적인 작업량 상한과 전체 실행 점검이 여전히 필요합니다. 선택한 시스템의 최종 정확도는 11절에서 남겨 둔 독립 평가 집합으로 확인합니다.

다음은 **가상의 조합 비교**입니다. 공유 작업은 0.75시간, 추가 모델 비용은 A가 2.0시간, B가 1.5시간, C가 4.5시간이라고 합시다. MRR은 완전한 후보 목록을 실제로 결합했을 때 얻었다고 가정한 값이며 개별 모델 점수의 평균이 아닙니다.

| 선택 모델 | 가정한 선택 집합 MRR | 공유 작업을 포함한 총시간 | 예시로 정한 8시간 작업 예산 충족? |
|---|---:|---:|---|
| A | 0.340 | 2.75 | 예 |
| B | 0.330 | 2.25 | 예 |
| C | 0.350 | 5.25 | 예 |
| A + B | 0.360 | 4.25 | 예 |
| A + C | 0.365 | 7.25 | 예 |
| A + B + C | 0.367 | 8.75 | 아니요 |

여유 시간을 한 시간 남기기로 했다면, 세 모델을 모두 쓸 때 추정 MRR이 가장 높더라도 위 선택지 중에서는 A + C를 고릅니다. 한 시간 여유는 운영상 가정이지 Kaggle 규칙은 아닙니다. 작업량의 불확실성이 더 크다면 시간이 덜 드는 A + B가 나을 수도 있습니다. 추가 MRR을 추가 시간으로 나눈 값은 선별에 유용하지만, 모델 사이의 상호작용 때문에 탐욕적으로 고른 조합이 전체 최적이라고 보장할 수는 없습니다.

### 실행 시간이 긴 구간부터 줄이기
{: id="모델이-실제로-시간을-쓰는-곳에서-줄인다" }

fingerprint 모델은 관찰을 한 번 encoding한 뒤 후보 비트 벡터와 logits를 비교합니다. forward model은 **구조, 지원하는 측정 조건, 모델 버전**을 키로 예측을 재사용하고 후보를 배치로 처리합니다. 지원하지 않는 에너지나 이온 형태의 예측을 대신 쓰면 과제가 바뀝니다. 연산 비용이 낮은 첫 단계에서 K = 100으로 자르면 정답이 101위인 분자는 회수할 수 없으므로 이 상한을 쓰기 전에 Recall@K를 측정합니다.

저장 형식도 차이를 만듭니다. 711,705 × 6,930 이진 fingerprint 행렬은 부가 정보를 제외하고 **비트 단위 압축 시 약 0.574 GiB**, **uint8이면 4.59 GiB**, **float32이면 18.37 GiB**입니다. 후보 전체를 한 번에 풀면 압축의 이점이 사라지므로 점수 계산을 블록으로 나눠 작업 메모리를 제한합니다. 과도한 CPU 스레드 경쟁, 반복적인 가중치 로딩, 지나치게 작은 GPU 배치는 별도로 측정할 항목입니다.

계산 비용이 큰 forward model을 일부 분자에만 적용하려면 추론 시 얻을 수 있는 값으로 경로를 골라야 합니다. 두 ranker의 불일치나 좁은 점수 차이는 사용할 수 있지만, “정답이 현재 2위인 분자”라는 조건은 쓸 수 없습니다. 검증 예측으로 경로 선택 규칙을 정하고, 자신 있게 틀리는 분자까지 포함해 평가합니다. 후보가 많은 질의, 긴 peak 배열, 관찰 수가 많은 분자를 넣어 RAM과 VRAM 최대 사용량과 전체 실행 시간을 확인합니다.

실행 시간이 제한돼 있다면 먼저 **모든 분자**에 유효한 기본 답을 만든 뒤, 정한 범위 안에서만 계산 비용이 큰 재정렬을 수행할 수 있습니다. 후보 수, beam 크기, 중단 조건, 대체 경로는 평가할 모델 정책의 일부입니다. 시간 초과를 피하려고 분자마다 적용 모델을 임의로 바꾸면 정확도도 달라질 수 있습니다.

### 외부 자료와 재현성

코드 라이선스만으로 연결된 가중치의 라이선스와 학습 출처까지 확인되지는 않습니다. 정확한 checkpoint를 확인해야 합니다. 주최 측의 [사전학습 모델 설명][pretrained-rules]은 허용 자료와 제한된 데이터에서 파생된 모델을 구분합니다. [이전 CFM-ID 허용 답변][cfmid-general]은 이후의 [CFM-ID 4, METLIN 학습 출처 질문][cfmid-question]에 대한 답이 아니며, 후자는 이 글의 확인 시점까지 답변이 없었습니다.

대회 데이터에는 CC BY-NC 조건과 공유 제한이 적용됩니다. 이 글에 재현한 실측 spectrum은 별도의 공개 자료인 **Eawag/MassBank CC BY 기록 세 개**입니다. 그림 출처에 저자, 원본 파일, 변환 과정을 남겼으며, 대회 학습 자료에서는 출처별 집계값만 제시합니다. [규칙][rules] / [주최 측 공지][welcome]

## 14. 첫 실험 설계
{: id="14-첫-실험을-어떻게-시작할까" }

처음 참가한다면 읽고 이해하기 위한 작은 검색 예제와, 실제 비교를 위한 공개 엔진 재현을 구분하면 좋습니다. 앞의 예제로 입력과 점수를 익히고, 12절의 두 ranker를 결합한 공개 엔진을 고정된 기준점으로 삼습니다. 이 프로젝트는 이미 그 기준점의 제출까지 마쳤으므로, 다음 단계는 독립적인 검증과 실패 분석입니다.

### 1단계. 입력과 정답 기준 확인하기
{: id="1단계-입력과-정답-기준부터-확인한다" }

처음에는 전체 학습 자료를 메모리에 올리지 않아도 됩니다. Parquet는 열 단위로 저장하는 형식이므로 schema와 작은 배치를 먼저 읽을 수 있습니다. 아래 코드는 프로젝트의 `data/train.parquet`가 준비되어 있다고 가정합니다. Kaggle notebook에서는 연결된 입력 파일의 실제 경로로 바꾸면 됩니다.

```python
from pathlib import Path
import pyarrow.parquet as pq

path = Path("data/train.parquet")
pf = pq.ParquetFile(path)
print("rows:", pf.metadata.num_rows)
print("columns:", pf.schema_arrow.names)

columns = ["normalized_smiles", "precursor_mz", "adduct",
           "ms2_mzs", "ms2_normalized_intensities"]
batch = next(pf.iter_batches(batch_size=8, columns=columns))
sample = batch.to_pydict()
for mzs, intensities in zip(sample["ms2_mzs"],
                           sample["ms2_normalized_intensities"]):
    assert len(mzs) == len(intensities)
    print("peaks:", len(mzs), "base peak:", max(intensities))
```

여기서 확인할 것은 열 이름, 배열 길이, 결측값과 정규화 범위입니다. 학습 데이터에는 정답 구조가 들어 있지만 test에서는 그 구조를 예측해야 합니다. 이어서 2절의 점수 키가 기대대로 동작하는지 확인합니다.

package 준비와 함께 [학습 자료 수정 공지][train-update]도 확인합니다. 일부 샘플에 물 손실을 반영한 이온 형태가 추가되었습니다. 작은 데이터 갱신도 중성 질량 계산과 후보 필터에 영향을 줄 수 있다는 구체적인 사례입니다.

### 2단계. 검증 분자와 후보 pool 고정하기
{: id="2단계-검증-분자와-후보-풀을-고정한다" }

평가할 분자 목록과 분할 기준을 먼저 저장합니다. 유형 2에 가까운 검증 집합이라면 모든 library에서 정답 spectrum을 제외하고 구조 후보는 유지합니다. 자연물과 timsTOF 조건에 가까운 작은 검증 집합을 먼저 만들되, 그 검증 집합 하나만 계속 최적화하지 않도록 더 넓은 구조 집합에서도 결과를 확인합니다.

그다음 검색 후보의 Recall@K를 잽니다. 정답이 후보에 들어오지 않는다면 ranker를 바꾸기 전에 질량 창, 이온 형태 처리, database 범위, 정규화 오류부터 살펴봅니다.

### 3단계. 검색과 순위 결정의 baseline 만들기
{: id="3단계-검색과-순위화를-기준점으로-만든다" }

직접 검색, analog propagation 점수, fingerprint 점수를 연결한 기준 방법을 실행합니다. 각 점수를 하나씩 빼 보면서 무엇이 실제로 도움을 주는지도 확인합니다. 같은 후보와 같은 검증 분자에서 비교해야 그 차이를 해석하기 쉽습니다.

이 단계의 결과물은 평균 MRR뿐 아니라 분자별 정답 순위와 상위 오답입니다. 예를 들어 정답이 2위인 분자들을 모아 보면, 후보 생성보다 순위 특징을 개선해야 할 이유가 구체적으로 보일 수 있습니다.

### 4단계. 가설 하나 추가하기
{: id="4단계-한-가지-가설을-추가한다" }

다음 실험으로는 같은 분자식의 어려운 후보에 정방향 예측 점수를 추가하는 방법을 생각하고 있습니다. 비교는 “기존 순위”와 “같은 후보에 정방향 예측 특징을 추가한 순위”입니다. 후보 pool과 관찰 spectrum을 함께 바꾸면 무엇이 효과를 냈는지 알기 어려워집니다.

| 관찰한 실패 | 다음에 시험할 변화 | 함께 확인할 것 |
|---|---|---|
| 정답이 후보에 없습니다 | 후보 database, 질량 창, 이온 형태 처리 | Recall@K와 후보 수 |
| 정답은 있지만 같은 분자식 오답이 앞선다 | 정방향 예측 점수, 어려운 오답을 이용한 ranker 학습 | 분자별 순위 변화와 실행 시간 |
| 관찰 수가 적을 때 급격히 나빠집니다 | 여러 조건의 점수 결합과 학습 sampling | 1개, 소수, 전체 관찰에서의 성능 |
| 특정 ionization 조건에서만 나빠집니다 | 조건별 전처리, 모델 지원 범위 | 해당 조건에서의 후보 누락과 순위 오류 |
| 후보 pool에 정답 구조를 넣을 수 없습니다 | 제한된 신규 구조 생성 탐색 | 정확한 구조 키의 생성률과 기존 후보에 주는 손실 |

제안한 변화가 검증에서 도움이 되고 전체 실행 시간 안에 들어오면 그다음에 숨은 테스트 제출을 고려합니다. 현재 공개 예제 파일의 실행 성공은 이 과정의 형식 확인 단계에 해당합니다.

### 지금 우선할 접근법

현재의 출발점으로는 **검색을 중심에 두고 학습된 ranker와 선택적인 spectrum 예측을 결합하는 방식**을 생각하고 있습니다. 각 방법에 맡길 일이 분명합니다. 익숙한 분자는 직접 검색으로 찾고, 구조는 알려졌지만 측정값이 없는 분자에는 유사 구조와 fingerprint를 이용합니다. 그래도 닮은 후보들이 잘 구별되지 않는 구간에서 forward model의 도움을 시험합니다. 고정된 database로 다룰 수 없는 분자를 위한 구조 생성은 별도의 경로로 둡니다.

이는 12절의 공개 결과를 바탕으로 고른 출발점이지만, 우리 검증 분자에서도 효과가 있는지는 확인해야 합니다. 우선 재현한 공개 엔진을 비교 기준으로 보존하고, 믿을 만한 유형 2 검증 집합을 만든 뒤 상위 오답을 들여다보려 합니다. 같은 분자식의 순위 오류가 주된 문제라면 **후보 pool을 그대로 둔 채** forward model 특징을 추가합니다. 반대로 후보 누락이 주된 문제라면 database 범위와 후보 구성부터 손봅니다. 어디에 더 힘을 쓸지는 그 실험으로 정합니다.

첫 변화는 원인을 해석할 수 있을 만큼 작아야 합니다. 후보 pool 확대, 새 fingerprint 모델, ranker 교체, 구조 생성을 한꺼번에 적용하면 점수가 움직여도 이유를 설명하기 어렵습니다. 어떤 분자를 새로 맞혔고 어떤 분자를 놓쳤는지, 그 대가로 실행 시간이 얼마나 늘었는지를 함께 볼 수 있어야 합니다.

### 첫 주에 확인할 질문
{: id="첫-주에는-어떤-답을-얻으면-좋을까" }

아래는 단계별 목표의 제안입니다. 학습과 데이터 준비가 반드시 며칠 안에 끝난다는 일정표는 아닙니다.

| 단계별 목표 | 남겨 둘 구체적인 결과 | 답하려는 질문 |
|---|---|---|
| 분자 하나를 처음부터 끝까지 따라갑니다 | 측정 조건, spectrum, 구조 후보, 정규화 키, 최종 출력 행 | 무엇을 예측하는지 이해했나요? |
| 공개 기준 방법을 그대로 실행합니다 | 고정한 notebook, 입력 버전과 실행 기록 | 그 절차를 재현할 수 있나요? |
| 별도로 남겨 둔 분자에서 비교합니다 | 고정한 검증 분자, 분리한 spectrum과 구조 풀, 분자별 기준 순위 | 로컬 점수가 의도한 종류의 미지 분자를 평가하나요? |
| 실패를 들여다봅니다 | 후보 누락, 같은 분자식 오답, 특정 조건의 성능 저하 | 어느 단계부터 바꿔야 하나요? |
| 변화 하나를 시험합니다 | 분자별 순위 변화, MRR, 후보 recall, 전체 실행 시간 | 새 증거를 유지할 만큼 도움이 되나요? |

### 후보별 비교를 재현하기 위한 기록
{: id="다음-비교를-후보-단위로-재현-가능하게-만든다" }

첫 forward model 비교에서는 질의 그룹, 참조 제외 규칙, 기준 후보 pool, 기본 점수를 고정합니다. `(outer_fold, molecule_key, candidate_key, baseline_score, forward_score, is_correct)` 같은 행과 모델, 데이터 해시, 지원 측정 조건을 저장합니다. 정답은 평가 표에만 두고 추론 시 경로 선택에 사용하지 않습니다. 각 모델의 하위 후보를 결합 후 올릴 수 있도록 최종 25개보다 충분히 깊은 후보 목록을 남깁니다.

Fold 경계를 지켜 특징을 만들고, 개발, 내부 OOF 자료로 결합 모델을 학습한 뒤 선택 집합에서 구성을 고릅니다. 정해진 pipeline은 남겨 둔 최종 평가 집합에서 확인합니다. **분자별 ΔRR와 전체 ΔMRR, 후보 포함 여부 변화, 전체, 추가 실행 시간, 최대 메모리**를 보고합니다. 정방향 예측 경로가 2위 정답 열 개를 1위로 올리지만 다른 1위 정답 열 개를 2위로 내린다면, 다른 분자의 변화가 없을 때 순이득은 0입니다. 회수한 사례만 세면 이 손해를 놓칩니다.

OOF 예측을 저장해 두면 모델을 다시 학습하지 않고도 여러 조합을 비교할 수 있습니다. 각 조합의 실제 배포 비용도 함께 기록합니다. 새 경로를 유지할지, 검증한 선택 규칙으로 적용 범위를 줄일지, 제외하고 다음 학습 예산을 다른 곳에 쓸지 구체적으로 결정할 수 있습니다.


## 15. 앞으로의 대회 전망
{: id="15-앞으로-대회는-어떻게-전개될까" }

공개된 방법들은 이미 단순한 spectrum 검색을 넘어섰습니다. 후보를 늘리고 학습한 구조 특징과 여러 종류의 순위 점수를 활용할 수 있습니다. 앞으로는 방법을 추가할 때마다 **어떤 불확실성을 줄일 수 있는지**가 더 중요해질 것으로 봅니다. 아래 내용은 대회가 어떻게 전개될지에 관한 예상입니다. 비공개 상위 팀의 구현 방식은 확인하지 못했습니다.

### 공통 baseline에서 작은 변경의 효과를 가려내기 어려운 이유
{: id="공유-기준점이-널리-쓰일수록-작은-변형의-해석이-어려워진다" }

많은 notebook이 같은 후보 pool, fingerprint 가중치, 순위 특징을 물려받으면 seed나 혼합 가중치를 바꾸는 것만으로도 접전인 몇몇 후보의 순서는 달라질 수 있습니다. 다만 새로운 화학적 증거가 생긴 것은 아닐 수 있습니다. 이런 조정도 도움이 될 수 있지만, 공개 점수의 작은 상승만으로 비공개 평가에서도 개선이 유지될지 알기는 어렵습니다.

그다음에는 측정 횟수와 데이터 출처를 달리해도 어떤 검증 분자에서 정답 순위가 꾸준히 오르는지 확인해야 합니다. 참조 library나 검증 출처를 바꾸자 효과가 사라진다면 일반화가 다음 문제입니다. 여러 조건에서 효과가 유지된다면 최종 선택의 근거가 더 강해집니다. notebook이 계속 바뀌는 동안에도 이전 기준점을 분명히 남겨 두어야 하는 이유입니다.

### 비슷한 구조를 구별하는 능력의 중요성
{: id="비슷한-구조를-구별하는-능력의-가치가-커진다" }

정답이 이미 후보 pool에 있고 그 크기도 감당할 만하다면, 다음 과제는 정답과 구별하기 어려운 오답인 **hard negative**를 가려내는 일입니다. 예를 들어 질량과 분자식은 맞지만 원자의 연결 방식이 다른 구조가 여기에 해당합니다. 이런 후보를 상대로 학습하면 정답과 전혀 관계없는 분자를 구분할 때보다 실제 선택 문제에 가까워집니다.

측정 조건을 반영한 spectrum 예측, neutral loss의 더 나은 활용, 평가 구조가 학습에 섞이지 않은 fingerprint 모델 등이 새 증거를 줄 수 있습니다. 반대로 ranker가 이미 가진 정보를 되풀이할 수도 있습니다. 이 방향이 유효하다는 증거는 같은 분자식 후보의 정답 순위가 꾸준히 좋아지고, 계산 비용을 감당할 수 있으며, 확실한 참조 일치를 망가뜨리지 않는 것입니다. 12절의 참가자 보고는 이를 시험할 이유가 되지만, 특정 forward model을 붙이기만 하면 된다는 근거는 아닙니다.

### 기존 방법이 놓친 정답을 찾는 구조 생성 모델
{: id="생성은-다른-경로가-닿지-못하는-정답을-가져올-때-도움이-된다" }

유형 3의 정답이 PubChem과 COCONUT에 없다는 점에서 구조 생성이 맡을 역할은 분명합니다. 두 database로 만든 후보 pool이 제공하지 못하는 답을 제안하는 것입니다. 다만 경쟁력은 대회가 인정하는 정확한 구조를 만들고, 그 후보를 높은 순위에 놓아도 되는지 판단하며, 정해진 추론 시간 안에 탐색을 마치는 데 달려 있습니다. 화학적으로 유효한 문자열을 만들었다는 사실만으로 이 세 가지가 해결되지는 않습니다.

먼저 제한된 탐색 예산으로 시험하면서, 새로 찾은 정답과 생성 후보 때문에 뒤로 밀린 좋은 후보를 함께 비교하는 방식이 적절할 것으로 봅니다. 유형 3에 가까운 검증에서 정확한 구조 키를 회수하고 순위도 믿을 만하게 매긴다면 계산량을 더 배정할 이유가 있습니다. 그럴듯하지만 틀린 구조만 주로 만든다면, 검색과 순위화로 풀 수 있는 분자에서 성능을 높이는 쪽이 더 생산적입니다. 숨은 유형 비중을 충분히 알지 못하므로 이 배분을 미리 고정하기는 어렵습니다.

### 실험 계획을 바꿀 만한 결과
{: id="무엇이-이-계획을-바꿀-수-있을까" }

출처가 명확한 새 후보 자료는 정답을 포함하는 범위를 바꿀 수 있습니다. 필요한 측정 조건을 지원하는 허용된 checkpoint가 공개되면 spectrum 예측의 비용이 달라질 수 있습니다. 데이터 수정과 주최 측의 해석에 따라 사용할 입력이 달라질 수도 있습니다. 학습 데이터 갱신과 CFM-ID 특정 가중치에 관한 질문은 해당 변화가 생겼을 때 다시 확인해야 할 사례입니다. [학습 데이터 갱신][train-update] / [모델 사용 조건][pretrained-rules] / [CFM-ID 추가 질문][cfmid-question]

이런 일이 생기면 이전 비교 기준을 보존한 채 그 변화가 뜻하는 바를 따로 시험하면 됩니다. 지금은 **확실한 library 일치를 알아보고, 가까운 후보를 더 잘 구분하며, 해결되지 않은 분자에 무거운 계산을 쓰는 시스템**에 무게를 두고 있습니다. 검증에서 순위보다 후보 누락이나 구조 생성 쪽에 더 많은 개선 여지가 드러난다면 그 판단도 바꿀 것입니다.

### 추가 연산으로 얼마나 새로운 정보를 얻을 수 있을까요?
{: id="다음-병목은-계산량-대비-새로운-증거일-가능성이-크다" }

앞으로는 checkpoint를 몇 개 확보했는지보다 후보 키를 맞춘 뒤 OOF 예측을 결합해 실제로 점수를 얼마나 높일 수 있는지가 더 중요해질 것으로 봅니다. 새 encoder는 기존 표현 위에 더하는 이득을, forward model은 후보별, 조건별 비용을 쓰고도 이성질체를 구별하는 능력을, 생성 모델은 고정 풀에서 빠진 정답 키를 추가하는 능력을 보여 줘야 합니다. 가령 네 시간을 더 써서 MRR 0.002를 얻는 경로와 20분으로 0.010을 얻는 경로는 배포 선택에서 다르게 취급됩니다. 실제 방법 간 차이는 조건을 맞춰 측정해야 알 수 있습니다.

실행 시간 예산별로 독립 평가에서 확인한 최고 MRR과 후보 recall을 기록하고, 하위 집단별로 어떤 분자를 놓쳤는지 추적하려 합니다. 규정상 사용할 수 있는 checkpoint나 추론 비용을 낮춘 distillation 모델, 효과가 검증된 선택 실행 규칙이 있으면 같은 시간에 더 높은 점수를 낼 수도 있습니다. 다만 leaderboard만 보고 반복해서 조정하면 실제 성능이 좋아졌는지, 규모가 작은 공개 평가 집합에 더 잘 맞게 됐는지 구분하기 어렵습니다.


## 16. 일정과 첫 목표
{: id="16-일정과-첫-번째-이정표" }


공식 일정은 다음과 같습니다. 마감 시각은 모두 23:59 UTC이며, 한국 시각으로는 다음 날 오전입니다. [대회 일정][competition]

| 항목 | UTC | 한국 시각 |
|---|---|---|
| 참가 마감, 팀 병합 마감 | 2026년 12월 7일 23:59 | 12월 8일 08:59 |
| 최종 제출 마감 | 2026년 12월 14일 23:59 | 12월 15일 08:59 |

현재 규칙은 하루 제출 5회, 최종 선택 2개, 팀 최대 5명입니다. 총상금은 5만 달러입니다. 실제 참가와 최종 선택 전에는 [규칙 페이지][rules]와 일정 변경 공지를 다시 확인합니다.

첫 단계에서 만들고 싶은 것은 **어떤 분자는 검색으로 해결되고, 어떤 분자는 순위를 잘못 매기며, 어떤 분자는 후보 자체가 없는지 보여 주는 실험**입니다. 이 구분이 생기면 다음 모델을 고르는 이유도 분명해집니다. CASMI를 통해 배우려는 것은 spectrum을 입력받는 신경망 하나를 만드는 법에 더해, 불완전한 측정과 제한된 화학 지식을 연결하여 검증 가능한 구조 후보를 제안하는 방법입니다.

---

## 참고 자료와 이 글의 확인 범위

이 글의 구조, 질량 계산, 점수 키 예제와 가상 MRR 계산은 RDKit 2026.03.3 환경에서 확인했습니다. 동위원소 질량 합, 이온 형태와 neutral loss의 질량 차이, DBE, 질량중심 에너지의 수치 예도 별도로 계산했습니다. Parquet 예제는 로컬 학습 파일의 작은 배치로 확인했습니다.

Caffeine 그림은 Stravs M, Schymanski E, Singer H(Eawag 환경화학 부서, Copyright 2012 Eawag)의 MassBank 기록 EA030309, EA030311, EA030312를 재현했습니다. 세 원본의 라이선스 표기는 모두 **CC BY**이며 버전은 명시되어 있지 않습니다. 원래 최대 peak의 신호로 강도를 나눴고, 그림에는 원래의 명목 collision energy를 %로 표시했습니다. 원본 파일, 출처 commit, 해시, 변환 과정, 그림 코드는 [그림 출처 문서](/assets/img/casmi-2026-guide/README.md)에 남겼습니다. 반응 속도, 후보 순서, 비트 네 개의 예측, 정방향 출력, ensemble 조합은 계산과 가정 예제로 구분했습니다. 실행 시간 그림은 기존 프로젝트 로그에서 가져왔습니다. 본문 그림 12개는 영문판과 공유합니다. [30% 원본][caffeine30] / [60% 원본][caffeine60] / [75% 원본][caffeine75]

leaderboard 분포는 2026년 9월 27일 02:59:30 UTC에 내려받은 전체 공개 순위 파일에서 집계했습니다. 여섯 notebook의 점수와 버전은 같은 날 실제 점수 표시에서 확인했습니다. 팀 최고점을 개별 notebook의 결과로 대신하지 않았으며, 이 비교는 구성 요소별 효과를 분리한 실험이 아닙니다. 프로젝트의 0.342는 이번 글 수정 전에 완료된 기준 방법의 제출 결과입니다.

공개 연구 모델의 설명은 원 저자의 구현과 문서를 검토한 내용이며, 이 글을 위해 모델 학습이나 Kaggle 제출을 수행한 것은 아닙니다. 성능 수치로 제시한 가상 예제와 자료의 집계 통계는 구분해서 표시했습니다.

더 읽을 자료를 목적별로 모으면 다음과 같습니다.

- **대회 기준:** [개요, 평가, 일정][competition], [입력 데이터][data], [공식 평가 지표][metric], [규칙][rules].
- **물리화학의 기초:** [NIST 동위원소 질량표][nist-carbon], [LC/MS와 ionization][agilent-lcms], [CID 정의][iupac-cid], [질량 분해능 정의][iupac-resolution], [분자식 제약과 그 한계][golden-rules].
- **분해 경로를 더 이해하기:** [양성자 위치와 소분자 CID 예측][protonation-study], [에너지 전달, 반응 속도, 관측을 연결하는 MassKinetics][masskinetics], [RRKM의 실제 적용 예][rrkm-study].
- **데이터를 이해하기:** [Enveda-180 처리 코드][enveda180], [COCONUT][coconut], [PubChem][pubchem], [MassSpecGym][massspecgym].
- **검색과 구조 특징:** [analog propagation][analog-notebook], [Spectral Cosine][cosine-notebook], [matchms][matchms], [MIST][mist], [DreaMS][dreams].
- **정밀 순위화와 생성:** [ICEBERG, GLACIER][ms-pred], [FOAM][foam].
- **검증과 운영 논의:** [자연물 CV의 구조 중복][np-cv], [여러 변형의 성능 정체][plateau], [제출에서 얻은 순위화 교훈][thirty-submissions], [사전학습 자료의 허용 조건][pretrained-rules].

[competition]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview
[data]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data
[rules]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules
[metric]: https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank
[welcome]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359
[train-update]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741471
[metric-discussion]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742274
[pretrained-rules]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991
[cfmid-general]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741912
[cfmid-question]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743774
[np-cv]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741597
[plateau]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742055
[thirty-submissions]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254
[analog-notebook]: https://www.kaggle.com/code/prvsiyan/analog-propagation-casmi-2026-baseline
[cosine-notebook]: https://www.kaggle.com/code/haideptry/enveda-casmi-2026-fast-spectral-cosine-baseline
[two-rankers]: https://www.kaggle.com/code/megayak/casmi26-two-rankers-one-engine
[massspecgym]: https://github.com/pluskal-lab/MassSpecGym
[mist]: https://github.com/samgoldman97/mist
[dreams]: https://github.com/pluskal-lab/DreaMS
[ms-pred]: https://github.com/coleygroup/ms-pred
[foam]: https://github.com/coleygroup/foam
[matchms]: https://github.com/matchms/matchms
[enveda180]: https://github.com/enveda/enveda-180
[coconut]: https://coconut.naturalproducts.net/
[pubchem]: https://pubchem.ncbi.nlm.nih.gov/
[eugenol]: https://pubchem.ncbi.nlm.nih.gov/compound/Eugenol
[isoeugenol]: https://pubchem.ncbi.nlm.nih.gov/compound/Isoeugenol
[nist-carbon]: https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=C
[nist-hydrogen]: https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=H
[nist-oxygen]: https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=O
[nist-nitrogen]: https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=N
[agilent-lcms]: https://www.agilent.com/en/product/liquid-chromatography-mass-spectrometry-lc-ms/lcms-fundamentals/lcms-instrument-types
[agilent-ionization]: https://www.agilent.com/library/technicaloverviews/Public/5990--7413EN.pdf
[iupac-cid]: https://goldbook.iupac.org/terms/view/C01167/pdf
[iupac-resolution]: https://goldbook.iupac.org/terms/view/R05318
[golden-rules]: https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/
[protonation-study]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11492807/
[masskinetics]: https://pubmed.ncbi.nlm.nih.gov/11312517/
[rrkm-study]: https://pmc.ncbi.nlm.nih.gov/articles/PMC6031295/
[bruker-timstof]: https://www.bruker.com/en/products-and-solutions/mass-spectrometry/timstof.html

[leaderboard]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard
[analog-v10]: https://www.kaggle.com/code/prvsiyan/analog-propagation-casmi-2026-baseline?scriptVersionId=350420114
[cosine-v17]: https://www.kaggle.com/code/haideptry/enveda-casmi-2026-fast-spectral-cosine-baseline?scriptVersionId=350445229
[two-rankers-v1]: https://www.kaggle.com/code/megayak/casmi26-two-rankers-one-engine?scriptVersionId=350481278
[evgen-notebook]: https://www.kaggle.com/code/evgendvorkin/enveda-casmi-2026?scriptVersionId=352813968
[ahmed-v3]: https://www.kaggle.com/code/ahmedberatozer/casmi26-v3-inference?scriptVersionId=352190437
[ahmed-v4f]: https://www.kaggle.com/code/ahmedberatozer/casmi26-v4f-inference?scriptVersionId=352983958

[groupkfold]: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
[stacking]: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html
[gpu-quota]: https://www.kaggle.com/docs/efficient-gpu-usage
[external-training]: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741876#3525815
[caffeine30]: https://github.com/MassBank/MassBank-data/blob/befc8a1e2f2aef899747797c081a5d80fab12fe7/Eawag/MSBNK-Eawag-EA030309.txt
[caffeine60]: https://github.com/MassBank/MassBank-data/blob/befc8a1e2f2aef899747797c081a5d80fab12fe7/Eawag/MSBNK-Eawag-EA030311.txt
[caffeine75]: https://github.com/MassBank/MassBank-data/blob/befc8a1e2f2aef899747797c081a5d80fab12fe7/Eawag/MSBNK-Eawag-EA030312.txt
