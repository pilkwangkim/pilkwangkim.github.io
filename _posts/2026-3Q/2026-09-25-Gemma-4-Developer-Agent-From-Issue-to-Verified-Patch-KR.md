---
title: "Gemma 4 Developer Agent 1편: 버그 하나를 끝까지 고치는 AI 만들기"
description: "Gemma 4가 issue를 읽고 저장소에서 오류를 찾아 patch를 만듭니다. 대회 점수는 verifier를 통과한 과제의 비율입니다. 같은 모델을 써도 코드 탐색, 편집, 검증 절차와 시간 배분에 따라 해결률이 달라집니다."
date: 2026-09-25 06:00:00 +0900
categories: [AI, Kaggle]
tags: [kaggle, gemma-4, adk, coding-agents, evaluation, lora, software-engineering, working-note]
math: true
mermaid: true
image:
  path: /assets/img/posts/gemma-4-series/cover-1.webp
  alt: "1편 표지: issue에서 검증된 patch까지"
  width: 2200
  height: 1240
  fit: contain
  hide_caption: true
pin: false
published: true
topic: gemma-4
lang: ko
interactive_labs: [gemma, agent-challenges]
translation_key: gemma-4-developer-agent
series: gemma-4
series_order: 1
---

<style>
article.technical-article .content table.quick-summary {
  width: 100%;
  min-width: 0 !important;
  table-layout: fixed;
}
article.technical-article .content table.quick-summary th,
article.technical-article .content table.quick-summary td {
  min-width: 0 !important;
  vertical-align: top;
  white-space: normal;
  word-break: keep-all;
  overflow-wrap: anywhere;
}
article.technical-article .content table.quick-summary th:first-child,
article.technical-article .content table.quick-summary td:first-child { width: 32%; }
article.technical-article .content table.quick-summary code {
  white-space: normal;
  overflow-wrap: anywhere;
}
article.technical-article .content .gemma-functional-figure {
  margin: 1.7rem 0;
  border: 1px solid var(--btn-border-color, #cbd5df);
  border-radius: 0.5rem;
  overflow: hidden;
}
article.technical-article .content .gemma-functional-figure picture,
article.technical-article .content .gemma-functional-figure img {
  display: block;
  width: 100%;
  height: auto;
  margin: 0;
}
article.technical-article .content .gemma-functional-figure figcaption {
  padding: 0.8rem 1rem;
  border-top: 1px solid var(--btn-border-color, #cbd5df);
  color: var(--text-muted-color, #687787);
  background: var(--main-bg, #ffffff);
  font-size: 0.9rem;
  line-height: 1.65;
}

article.technical-article .content .gemma-functional-figure a.img-link {
  display: block;
  width: 100%;
  max-width: 100%;
}
article.technical-article .content .gemma-figure-wide { display: block; }
article.technical-article .content .gemma-figure-narrow { display: none; }
@media (max-width: 600px) {
  article.technical-article .content .gemma-figure-wide { display: none; }
  article.technical-article .content .gemma-figure-narrow { display: block; }
}
</style>


<style>
article .content table:not(.rouge-table) th,
article .content table:not(.rouge-table) td {
  white-space: normal;
  word-break: keep-all;
  overflow-wrap: anywhere;
}
article .content .mermaid,
article .content .mermaid * {
  font-family: Arial, sans-serif !important;
}
article h1,
article .content h2,
article .content h3 {
  word-break: keep-all;
  overflow-wrap: break-word;
  text-wrap: balance;
}
article .content p,
article .content li {
  word-break: keep-all;
  overflow-wrap: break-word;
}
@media (max-width: 600px) {
  article .content .table-wrapper { overflow-x: auto; }
  article .content table:not(.rouge-table, .article-example-table) { min-width: 600px; }
  article .content table:not(.rouge-table, .article-example-table) th,
  article .content table:not(.rouge-table, .article-example-table) td { min-width: 110px; }
}
</style>

[Read in English]({{ site.baseurl }}/posts/Gemma-4-Developer-Agent-From-Issue-to-Verified-Patch/)

{% assign gemma_part2 = site.posts | where: "translation_key", "gemma-4-developer-agent-02" | where: "lang", "ko" | first %}
> **2026년 10월 23일 기준 변경 사항.** 아래 코드는 9월 25일에 확인한 대회 조건을 따르며 당시 채점받지 않은 실습 예제입니다. 이후 허용 모델과 thinking 설정, 보호 파일 처리 방식, 실행 오류가 났을 때 patch를 수집하는 방식이 바뀌었습니다. 이후 실험의 비교 기준으로 쓴 공개 package도 이 예제와 다릅니다.{% if gemma_part2 %} [2편]({{ site.baseurl }}{{ gemma_part2.url }})에서 달라진 조건과 실험 결과를 비교할 수 있습니다.{% endif %}

## Developer agent가 풀어야 할 문제
{: id="개발-에이전트가-풀어야-할-문제" }

집의 면적과 위치로 가격을 예측하는 대회라면 모델이 내놓을 답은 숫자 하나입니다. 이번 Kaggle 대회에서 주어지는 입력은 **오류가 발생한 상황을 설명한 issue와 당시 저장소의 소스 코드**입니다. Agent가 오류의 원인을 찾아 코드를 고치면, 평가기는 그 변경을 담은 patch를 새 환경에 적용해 검증합니다.

[Google - Gemma 4 Developer Agent Competition][competition]의 9월 25일 규정에 따르면 모든 참가자가 지정된 Gemma base model을 사용합니다. 그렇다면 같은 모델을 쓰고도 왜 점수가 달라질까요? 어떤 파일을 먼저 읽고, 어디를 고치고, 수정한 뒤 무엇을 확인할지 결정하는 절차가 다르기 때문입니다. 첫 수정으로 해결하지 못했다면 다음에 무엇을 시도할지도 정해야 합니다. 참가자가 **이 절차를 갖춘 agent**를 제출하면 Kaggle은 비공개 과제를 맡겨 그 결과를 채점합니다.

**참고 자료**

평가 조건은 대회 공식 문서에서, agent가 코드를 찾고 고치는 방식은 구현 예제에서 확인할 수 있습니다.

- **대회 개요와 조건:** [Kaggle 개요와 평가 방식][competition], [데이터, harness 안내][data], [규칙][rules]. 무엇을 만들고 어떤 조건에서 평가받는지 확인할 때 기준이 되는 문서입니다.
- **Gemma의 배경:** Google의 [Gemma 4 발표 기사][gemma-launch]. open-weight 모델로 무엇을 하려는지 소개합니다. 대회에서는 이 제품군 중 특정 모델과 실행 환경을 사용합니다.
- **저장소 단위의 코딩 문제:** [SWE-bench 논문][swebench-paper]과 [GitHub][swebench-code]. 함수 하나를 작성하는 문제에서 기존 프로젝트를 고치는 문제로 평가 범위가 어떻게 넓어졌는지 설명합니다.
- **agent의 간단한 구현:** [mini-SWE-agent 문서][mini-docs]와 [GitHub][mini-code]. 모델이 도구를 요청하고 실행 결과를 받아 다음 행동을 정하는 과정을 살펴보기 좋습니다.
- **대회에서 쓰는 설정:** [공식 평가 package][wheelhouse]와 [ADK Agent Config 문서][adk]. 일반 ADK 예제를 참고하더라도, 제출할 때는 대회에서 지원하는 설정인지 확인해야 합니다.

### 예측 대회와 코드 수정 대회의 차이
{: id="예측값-대신-코드-수정을-만들어-내는-대회" }

| 비교 항목 | 일반적인 예측 대회 | 이번 개발 agent 대회 |
|---|---|---|
| 평가할 때 받는 입력 | 처음 보는 데이터 행, 이미지 등의 예제 | issue 설명과 저장소 snapshot |
| 만들어야 할 결과 | 각 예제에 대한 예측값 | 각 issue를 해결하는 코드 수정안 |
| 제출물 | 주로 예측 파일이나 추론 notebook | 실행하면 patch를 만드는 agent package인 `submission.zip` |
| 채점 기준 | 예측값과 정답을 비교하는 평가 지표 | 전체 과제 중 patch가 평가기의 검증을 통과한 비율 |

문제가 생긴 함수를 이미 알고 있다면 AI에게 그 코드와 증상을 함께 보여 주고 수정을 부탁할 수 있습니다. 하지만 이번 대회에서는 어떤 파일을 고쳐야 하는지부터 agent가 알아내야 합니다. 수정한 뒤에는 오류가 해결됐는지, 원래 잘되던 기능은 그대로 동작하는지도 확인해야 합니다.

예를 들어 목록을 조회하는 API에서 응답에 담을 항목 수를 `limit`이라는 parameter로 제한한다고 해 보겠습니다. `limit`을 생략하면 기본값인 열 개까지 반환하고, `limit=0`이면 아무 항목도 반환하지 않는 것이 이 API의 규칙입니다. 그런데 0을 지정해도 열 개가 나온다면, agent는 값을 생략한 경우와 0을 입력한 경우를 똑같이 처리하는 코드를 찾아야 합니다.

처음부터 원인을 알 수는 없습니다. 검색으로 파일을 찾고 그 안에서 의심스러운 함수를 발견하더라도, 테스트를 돌려 보면 다른 곳에 원인이 있을 수 있습니다. agent는 새로 알아낸 사실을 바탕으로 다음에 할 일을 정합니다. 모델과 도구를 반복해서 호출하는 이유입니다.

### 제출물과 채점 기준
{: id="무엇을-제출하고-무엇을-평가받을까" }

**저장소(repository)**에는 소스 코드와 테스트, 설정, 문서, 변경 이력이 들어 있습니다. **issue**에는 고치거나 추가해야 할 동작이 적혀 있습니다. 코드를 고친 뒤 그 변경 내용을 기록한 것이 **patch**이며, Git에서 이를 텍스트로 표현한 것이 **diff**입니다.

참가자는 설정과 prompt, 필요한 경우 학습한 adapter를 묶어 **agent package**로 제출합니다. Kaggle은 이 package를 실행해 문제마다 patch를 만들게 합니다. 이후 별도의 평가기가 원래 저장소에 patch를 적용하고 문제가 해결됐는지 검사합니다. 따라서 설정 파일을 정상적으로 읽었다거나 diff가 만들어졌다는 것만으로는 점수를 얻지 못합니다. 최종 검증까지 통과해야 해결한 문제로 집계됩니다.


### 같은 모델로 성능을 높이는 방법
{: id="같은-모델을-쓰는데-무엇을-개선할-수-있을까" }

모델은 다음 행동을 결정하고, 도구는 파일 읽기나 명령 실행처럼 실제 작업을 수행합니다. agent는 그 요청과 결과를 주고받으며 작업을 이어 갑니다. 주최 측의 harness는 작업 환경을 준비하고 실행 한도를 관리하며 최종 patch를 검증합니다. 같은 장비에서 실행되더라도 맡은 일은 서로 다릅니다.

| 용어 | 이 대회에서 하는 일 |
|---|---|
| **모델(Model)** | Gemma가 다음 행동을 결정하고 도구 호출 요청이나 응답을 생성합니다. |
| **agent** | 모델에 작업 지침과 도구를 제공하고, 현재 상태를 기록하며 다음 작업을 이어 가는 시스템입니다. |
| **도구(Tool)** | 파일 읽기, 명령 실행, 현재 변경 내용 제출 같은 작업을 수행합니다. |
| **Harness** | 주최 측이 제공하는 실행, 평가 소프트웨어입니다. agent를 불러오고 과제를 준비하며, 실행 한도를 관리하고 patch를 검증합니다. |
| **patch** | 준비된 기준 저장소에서 무엇을 바꿨는지 기록한 Git diff입니다. |
{: .quick-summary }

같은 모델이라도 어떤 정보를 보여 주고 어떤 순서로 작업하게 하느냐에 따라 결과가 달라질 수 있습니다. issue와 관련된 파일과 symbol을 찾는 **localization**이 정확하면 불필요한 코드를 읽는 시간이 줄어듭니다. 편집 도구를 제대로 쓰게 하면 올바른 수정안을 생각해 놓고도 파일에 반영하지 못하는 일이 줄어듭니다. 적절한 테스트를 고르면 잘못된 수정 방향을 일찍 알아채고 다시 시도할 시간도 생깁니다. 이를 위해 prompt, 도구 구성, 역할 분담, 실행 한도를 바꿔 볼 수 있습니다.

그 효과를 확인하려면 로컬 평가도 제대로 준비해야 합니다. 공식 채점 기준은 주최 측이 정하지만, 참가자는 그 동작을 로컬에서 재현하고 실패 원인을 조사할 수 있습니다. agent가 작업 중에 실행한 테스트와 최종 채점은 구분해야 합니다. 작업 중의 테스트는 다음 수정을 판단하기 위한 자료이고, 점수는 나중에 별도로 진행하는 검증으로 정해집니다. agent가 비공개 검증 테스트를 미리 돌려 보며 답을 고를 수는 없습니다.

추가 학습에는 **LoRA adapter**를 사용할 수 있습니다. 지정된 base model에 학습한 가중치 변화량을 더하는 방식입니다. 어떤 행동을 학습시킬지는 반복되는 실패를 보고 정합니다. agent를 더 두거나 검색과 학습을 추가하면 그만큼 자원도 필요합니다. 같은 평가 조건과 제한 시간 안에서 더 많은 문제를 해결하는지 비교해야 그 비용을 들일 이유가 생깁니다.

### 첫 실험에서 확인할 것

첫 실험에서는 issue 하나를 끝까지 실행하고 결과를 설명해 봅니다. 다음 세 가지를 확인하면 됩니다.

1. **평가 환경이 제대로 동작하나요?** 개발 과제 하나에서 수정 전 코드와 reference patch, 즉 제공된 기준 수정안을 적용한 코드를 각각 검사합니다. 예상대로 실패와 통과를 구별하지 못한다면 환경부터 조사해야 합니다.
2. **agent는 어디서 막히나요?** 검색, 파일 읽기, 편집, 테스트, 최종 patch와 소요 시간을 기록합니다. 이런 실행 과정을 **trajectory**라고 합니다. 코드를 잘못 이해한 경우와 편집 명령이 실패한 경우는 모두 0점일 수 있지만 해결 방법은 다릅니다.
3. **고친 agent가 다른 문제도 더 잘 푸나요?** 실패 원인을 보고 한 가지를 바꾼 뒤 baseline과 같은 조건에서 비교합니다. 개선에 사용하지 않은 문제에서도 확인하고, 남은 실패를 보며 추가 학습이나 역할 분담이 필요한지 판단합니다.

## 1. 한 줄을 고치기까지

목록 API에 조회할 항목이 열 개 이상 있다고 합시다. 이 API의 `limit`은 반환할 항목 수의 상한입니다. `GET /items`처럼 값을 생략하면 기본값인 열 개를, `GET /items?limit=0`이면 빈 목록을, `limit=5`이면 다섯 개를 반환해야 합니다. 여기서는 이 동작을 요구하는 가상의 API를 가정합니다. 다른 API에서 0의 의미가 같을 필요는 없습니다. 버그 보고는 다음과 같습니다.

> 제한값을 0으로 지정하면 기본값으로 되돌아갑니다. 값을 생략했을 때는 기본값을 사용하되, 직접 입력한 0은 그대로 처리해야 합니다.

요청을 읽는 코드는 생략한 값을 `None`, 직접 입력한 0을 정수 `0`으로 바꿔 다음 함수에 넘긴다고 합시다. 이 함수는 항목 목록이 아니라 **조회에 사용할 개수**를 반환합니다. 이후 조회 코드가 그 개수만큼 항목을 가져와 응답을 만듭니다.

```python
def normalize_limit(value, default=10):
    return value or default
```

Python에서 `None`과 `0`은 모두 이 조건식에서 거짓으로 평가됩니다. 따라서 값을 생략했을 때뿐 아니라 0을 입력했을 때도 함수가 10을 반환합니다. 조회 코드는 이 값을 받아 항목 열 개를 가져오게 됩니다. 생략한 경우만 기본값으로 바꾸려면 `None`인지 직접 확인해야 합니다.

```diff
 def normalize_limit(value, default=10):
-    return value or default
+    return default if value is None else value
```

diff에서 `-`는 삭제할 줄, `+`는 추가할 줄을 뜻합니다. 변경하지 않은 함수 선언도 함께 보여 주므로 어느 위치를 고친 것인지 알 수 있습니다. 이 수정이 맞는지는 입력을 넣어 실제 실행 결과와 기대한 값을 비교하는 테스트로 확인합니다.

여기까지 보면 간단한 Python 문제입니다. 하지만 실제로 agent가 받는 것은 이 함수가 아니라 issue 설명과 저장소입니다. 아래와 같은 프로젝트에서 어느 파일이 문제와 관련 있는지부터 찾아야 합니다.

```text
example_service/
├── api/routes.py          # Receives the request
├── settings.py            # Supplies configured defaults
├── query/options.py       # Converts request options
├── query/limits.py        # Normalizes the limit
└── tests/test_options.py  # Exercises the public behavior
```

`limit`을 검색하면 여러 파일이 나올 수 있습니다. 처음 눈에 띈 `routes.py`에 0을 처리하는 예외를 추가하면 웹 endpoint에서는 문제가 사라질지도 모릅니다. 하지만 명령줄 entry point에서도 같은 문제가 발생한다면 그쪽은 고쳐지지 않습니다. 두 경로가 함께 사용하는 `limits.py`까지 확인해야 하는 이유입니다. 공통 함수를 고칠 때는 각 호출부가 어떤 값을 넘기는지도 확인해야 합니다. 위의 diff도 앞서 가정한 대로 `None`이나 정수만 들어올 때 맞는 수정입니다. 빈 문자열까지 들어온다면 기존 코드는 10을 반환하지만 새 코드는 빈 문자열을 그대로 반환합니다.

사용자가 입력한 0은 어느 함수에 전달되고, 정확히 어디서 10으로 바뀔까요? 값을 생략한 경우와 0을 입력한 경우는 어디서 구분해야 할까요? 이 두 질문을 염두에 두고 입력값이 함수마다 어떻게 바뀌는지 따라가면 어디서 문제가 생겼는지 찾을 수 있습니다.

이번 issue에서 요구하는 동작은 다음과 같습니다.

| 요청을 읽어 함수에 넘긴 값 | 현재 반환하는 개수 | 요구하는 개수 |
|---|---:|---:|
| `None` | 10 | 10: 값을 생략했으므로 기본값을 사용합니다. |
| `0` | 10 | 0: 직접 입력한 값은 그대로 처리해야 합니다. |
| `5` | 5 | 5: 일반적인 입력도 계속 정상 처리해야 합니다. |

<figure class="gemma-functional-figure">
<div class="gemma-figure-wide">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig1-issue-to-fix.png" alt="목록 API의 limit=0 요청이 기본값 10으로 바뀌는 원인, None 조건으로 고친 코드, 세 입력의 수정 전후 결과" width="2240" height="1650" loading="lazy">
</div>
<div class="gemma-figure-narrow">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig1-issue-to-fix-mobile.png" alt="목록 API의 limit=0 요청이 기본값 10으로 바뀌는 원인, None 조건으로 고친 코드, 세 입력의 수정 전후 결과" width="780" height="3020" loading="lazy">
</div>
<figcaption markdown="1">

그림 1. 이 목록 API에서는 limit=0이면 빈 목록을 반환해야 합니다. 기존 helper는 0을 기본값 10으로 바꿨습니다. 값이 None일 때만 기본값을 쓰도록 고치면 생략/0/일반 입력을 구분할 수 있습니다.

</figcaption>
</figure>

세 입력을 확인하는 이유는 각각 다릅니다. 0은 보고된 버그를 재현합니다. `None`은 수정한 뒤에도 기본값을 사용하는지, 5는 일반적인 입력이 계속 정상 처리되는지 확인합니다. 다른 타입의 입력도 허용하는 프로젝트라면 그 동작은 별도로 알아봐야 합니다. 이 세 예에 나오지 않았다는 이유로 나머지 입력의 처리 방식을 임의로 정할 수는 없습니다.

테스트를 통과했다는 사실만으로는 충분하지 않습니다. 예를 들어 `normalize_limit(5)`는 수정 전에도 통과합니다. 기존 동작이 유지됐다는 확인에는 쓸 수 있지만, 0을 잘못 처리하던 문제를 고쳤다는 증거는 되지 못합니다. 그 문제를 확인하려면 0을 넣었을 때 수정 전에는 실패하고 수정 후에는 통과해야 합니다. 이렇게 확인한 동작을 테스트로 남겨 두면 이후 코드를 바꿀 때 같은 문제가 다시 생기는지도 알 수 있습니다. 이것이 **regression test**의 역할입니다.

작업을 마칠 때는 diff도 직접 확인해야 합니다. 의도한 함수가 실제로 바뀌었는지, 편집 명령이 실패해 원래 코드가 남아 있지는 않은지, 임시 파일까지 포함되지는 않았는지 살펴봅니다. agent가 “수정 완료”라고 응답했어도 평가기로 전달되는 patch가 잘못됐다면 문제를 해결한 것이 아닙니다.

실행을 조사할 때도 모델이 무엇을 요청했는지, 도구가 실제로 무엇을 했는지, 그 결과가 다음 호출에 전달됐는지를 구분합니다. 수정 방향이 맞았더라도 이 연결 중 한 곳에서 실패할 수 있기 때문입니다.

실행 중에 오간 메시지와 도구 호출, 반환된 결과를 순서대로 기록한 것이 **trajectory**입니다. 검색 한 번, 파일 읽기 두 번, 실패한 재현 시도, 코드 수정, 통과한 테스트 등이 담깁니다. 실패한 실행을 조사할 때는 이 기록을 읽으며 모델이 어느 시점부터 실제 코드와 다른 상황을 가정했는지 확인할 수 있습니다.

이 대회에서는 코드를 이해하는 능력과 그 이해를 실제 수정으로 옮기는 능력이 함께 필요합니다. 문제를 조사하고 고쳐 검증받는 전 과정을 얼마나 안정적으로 수행하는지 평가하기 때문입니다.

앞의 예에서 모델과 도구가 정보를 주고받는 과정을 짧게 적어 보았습니다. 이해를 돕기 위해 **만든 예시**이며, 실제 실행 기록이나 정확한 통신 형식은 아닙니다.

```text
Input to the agent: the zero-limit issue and the current repository context.
Model requests: read_file(filepath="query/options.py", start_line=1, end_line=40).
Harness: reads that file in the sandbox and returns its text.
Tool observation includes: return normalize_limit(raw_limit)
Model requests: read_file(filepath="query/limits.py", start_line=1, end_line=40).
Tool observation includes: return value or default
Next useful action: check that this expression reproduces the zero case.
Agent runs a permitted focused check: normalize_limit(0) returns 10.
Agent requests a precise edit replacing the faulty return expression.
Tool reports success; a subsequent file read confirms the saved replacement.
Agent checks the zero, omitted-value and ordinary-value cases.
Agent requests submit_patch(); the harness extracts the code changes.
Separate verifier: applies that patch to a fresh copy and checks the task.
Illustrative outcome: resolved, if those independent verification checks pass.
```

모델은 파일을 직접 읽는 대신 정해진 형식으로 요청을 보냅니다. harness가 요청을 해석해 도구를 실행하면 그 결과가 다음 모델 호출의 입력에 포함됩니다. 명령이 실패했을 때 받은 오류 메시지도 마찬가지입니다. agent가 이를 읽고 다음 시도를 바꿔야 하며, 성공한 것처럼 진행하면 이후 판단도 잘못된 전제 위에서 이루어집니다.

{% include interactive/article-lab.html id="gemma-bug" %}

{% include interactive/article-lab.html id="gemma-test-challenge" %}

## 2. Google이 open-weight developer agent를 만들려는 이유
{: id="2-google이-open-weight-개발-에이전트를-만들려는-이유" }

언어 모델이 학습한 내용은 **가중치(weights)**라고 부르는 수치, 즉 parameter에 반영됩니다. 모델이 지금 참고할 수 있는 입력은 **context**입니다. 작업 지침, issue 설명, 지금까지 읽어 온 코드와 실행 결과가 여기에 들어갑니다. 가중치와 context를 이용해 응답이나 다음 행동을 생성하는 과정이 **inference**입니다. 텍스트는 단어의 일부나 문장부호, 코드 식별자의 일부에 해당하는 token 단위로 처리합니다.

agent가 파일을 읽으면 다음 호출의 context가 달라집니다. 반면 **training**은 예제나 학습 신호로 parameter를 바꿉니다. 파일 내용을 알아낸 것과 모델을 학습시킨 것은 다릅니다. 도구를 여러 번 호출하며 문제를 조사하더라도 파일을 읽을 때마다 모델을 다시 학습시키는 것은 아닙니다.

| 개념 | 바뀌는 대상 또는 역할 |
|---|---|
| Weights | 학습으로 얻은 parameter. 여러 모델 호출에서 같은 값을 사용합니다. |
| Context | 해당 호출에서 참고할 입력. 읽어 온 파일과 도구 실행 결과가 추가될 수 있습니다. |
| Inference | 가중치와 현재 context로 다음 응답을 생성합니다. |
| Training | parameter를 바꿔 이후 호출에서 모델이 보일 행동을 학습시킵니다. |
{: .quick-summary }

prompt와 도구를 바꾸면 같은 가중치를 쓰면서도 더 적절한 정보를 찾아 판단하게 할 수 있습니다. training은 여러 상황에서 반복되는 판단이나 행동을 학습시키는 방법입니다. 어느 쪽이 필요한지는 실패 원인에 따라 다릅니다. **LoRA adapter**는 training으로 얻은 가중치 변화량을 작은 파일에 저장해 base model에 적용하는 방식입니다.

open-weight 모델은 학습된 parameter가 공개되어 있어 직접 실행하거나 추가로 학습시킬 수 있습니다. 호스팅 서비스에 요청을 보내는 데 그치지 않고 실행 환경도 직접 선택할 수 있습니다. Google은 2026년 4월 2일 [Gemma 4 발표][gemma-launch]에서 추론, 함수 호출, 구조화된 출력 등 agent에 필요한 기능을 갖춘 Apache 2.0 모델 제품군을 소개했습니다. 여러 크기가 있지만 9월 25일 대회 명세에서는 특정 31B 버전 하나를 사용합니다.

**31B**는 parameter가 대략 얼마나 많은지 나타내는 수치입니다. 읽을 수 있는 파일 수나 작업 단계 수를 뜻하지 않습니다. 모델을 설명할 때 자주 나오는 **instruction tuning**은 지시를 따르도록 학습시키는 과정입니다. 기본 모델의 초기 학습 이후에 하는 추가 학습을 통틀어 **post-training**이라고 하며, instruction tuning도 여기에 속합니다. 도구를 올바르게 호출하거나 디버깅을 잘하도록 가르칠 수도 있습니다. 다만 이런 학습을 거쳤다는 사실만으로 저장소 수정도 잘할 것이라고 단정할 수는 없습니다.

### 2.1 모델을 직접 실행하려는 이유

개발팀이 모델을 직접 실행하면 소스 코드를 처리할 장비를 정할 수 있고, 같은 모델 버전으로 작업을 다시 실행하기도 쉽습니다. 네트워크가 불안정한 곳에서 사용하거나 특정 업무에 맞게 시스템을 바꾸려는 경우에도 유용할 수 있습니다. 로컬 agent에 관심이 모이는 이유입니다. 물론 직접 실행한다고 개인정보 보호, 낮은 비용, 빠른 속도가 저절로 따라오지는 않습니다. 도구와 로그를 어떻게 구성하느냐에 따라 데이터가 이동하는 경로가 달라지고, 실행 속도는 하드웨어와 작업량에 따라 달라집니다.

Google의 [AI Edge 글][gemma-edge]에서는 작은 Gemma 모델을 기기에서 실행한 사례를 볼 수 있습니다. Google이 어떤 활용을 염두에 두고 있는지 참고할 만합니다. 다만 E2B/E4B를 사용한 그 사례를 이 대회의 31B 시스템에 대한 성능 측정으로 읽어서는 안 됩니다. [일반 모델 카드][gemma-card]도 대회 조건과 함께 확인해야 합니다. 모델 카드에는 31B 모델의 context가 256K로 나와 있지만, Kaggle에서 사용하는 한도는 32,768 token입니다. 실제 agent를 설계할 때 따라야 할 조건은 대회 명세에 있습니다.

운영진은 이번 대회를 통해 코드를 탐색하고 수정안을 만드는 공개 agent를 발전시키려 합니다. 소프트웨어의 아키텍처를 설계하고 변경을 검토하는 일은 사람이 계속 맡는다는 구상입니다. fine-tuning과 reinforcement learning을 장려하지만, **제출 형식에서 adapter는 선택 사항**입니다. 추가 학습 없이 시작해도 됩니다. 우선 지정된 모델만으로 어디까지 가능한지 알아야, 나중에 학습을 추가했을 때 얼마나 좋아졌는지 비교할 수 있습니다. [대회 개요와 모델 규칙][competition]

기본 모델이 정해져 있으므로 모델에 보여 주는 정보, 작업 순서, 규칙에서 허용하는 추가 학습을 바꿔 가며 실험할 수 있습니다. 같은 평가 자원과 제한 시간 안에서 더 많은 issue를 해결하는지가 비교 기준입니다. 팀마다 학습에 쓸 수 있는 자원까지 같아지는 것은 아니지만, 적어도 제출한 agent가 어떤 모델과 환경에서 실행될지는 정해져 있습니다.

### 2.2 patch 점수로 알 수 있는 것
{: id="22-패치-점수로-알-수-있는-것" }

benchmark 점수가 높아지면 실제 개발자도 더 빨리 일할 수 있을까요? benchmark에서는 정해진 문제를 자동으로 채점합니다. 실제 개발 업무에는 요구사항 해석과 변경 내용 검토, 동료와의 협의, 이후의 유지보수도 포함됩니다. 그래서 점수만으로 개발 속도가 얼마나 달라질지 판단하기는 어렵습니다.

METR의 [2025년 7월 연구][metr-2025]를 예로 보겠습니다. 숙련된 오픈소스 개발자 16명이 수행한 작업 246개를 대상으로 무작위 실험을 했는데, 2025년 초의 AI 도구를 사용할 수 있는 조건에서 작업 완료 시간이 19% 늘었습니다. 이 결과를 이해하려면 어떤 개발자가, 어떤 시기의 도구로, 어떤 일을 했는지를 함께 봐야 합니다. 앞으로 모든 AI 지원 도구를 쓸 때도 같은 결과가 나온다는 뜻은 아닙니다.

같은 연구팀의 [2026년 2월 후속 설명][metr-2026]에는 새 실험에서 생긴 선택 편향이 나옵니다. AI 사용을 금지하는 조건에 일부 개발자나 작업이 포함되지 않는 등의 문제가 있었습니다. 저자들도 새 추정치만으로는 당시 AI 도구의 생산성 효과를 신뢰성 있게 판단하기 어렵다고 설명했습니다. 어느 연구든 제목이나 대표 수치만으로 결론을 내리기 어려운 이유입니다.

이 대회에서는 평가 기준을 통과하는 patch를 얼마나 많이 만들었는지 측정합니다. 그 비율을 높이는 일은 더 믿고 쓸 수 있는 코딩 도우미를 만드는 데 도움이 될 수 있습니다. 실제 개발 업무에서 얼마나 유용한지는 별도로 확인할 문제입니다.

## 3. issue 하나를 받아 검증하기까지
{: id="3-이슈-하나를-받아-검증하기까지" }

공개 개발 과제에는 저장소와 `base_commit`이 지정돼 있습니다. `base_commit`은 reference patch, 즉 기준 수정안을 적용하기 직전의 버전입니다. 해결해야 할 문제는 `problem_statement`에 적혀 있고, 선택 항목인 `hints_text`에는 이해를 돕는 추가 설명이 들어갈 수 있습니다.

agent가 작업할 저장소는 `/workspace`에 준비됩니다. 코드를 조사하고 diff를 만드는 데 필요한 Git 상태는 남겨 두되, 이후 정답 수정이 들어간 commit은 제거합니다. 공개 개발 데이터에는 학습과 로컬 검증에 쓸 수 있도록 reference patch인 `patch`와 검증용 `test_patch`도 제공합니다. 그러나 **holdout의 성능을 측정할 때 이 자료를 agent에게 답으로 보여 주어서는 안 됩니다.** 비공개 평가에서도 agent는 reference patch와 검증 테스트를 볼 수 없습니다. [dataset 명세][data]

patch를 만드는 곳과 검증하는 곳도 분리돼 있습니다. 문서에 나온 구조를 그리면 다음과 같습니다.

<figure class="gemma-functional-figure">
<div class="gemma-figure-wide">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig2-agent-verifier.png" alt="모델 서버, harness, 수정 가능한 작업 sandbox와 새 검증 sandbox의 역할 및 Git diff 전달 경로" width="2240" height="1770" loading="lazy">
</div>
<div class="gemma-figure-narrow">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig2-agent-verifier-mobile.png" alt="모델 서버, harness, 수정 가능한 작업 sandbox와 새 검증 sandbox의 역할 및 Git diff 전달 경로" width="780" height="3180" loading="lazy">
</div>
<figcaption markdown="1">

그림 2. 모델 서버는 다음 도구 호출을 생성하고, harness는 작업용 sandbox에서 파일 읽기, 편집, 명령 실행을 처리합니다. 검증용 sandbox는 같은 기준 코드로 새로 준비하며, agent가 만든 diff를 적용한 뒤 평가기가 보유한 테스트를 실행합니다. 작업 중 시작한 프로세스나 메모리 상태는 이 새 환경으로 전달되지 않습니다.

</figcaption>
</figure>

작업 환경에서는 agent가 코드를 읽고, 원인을 추정하고, 수정과 검사를 반복합니다. 그다음 별도의 새 환경에서 verifier가 patch를 검사합니다. 작업 중 실행해 둔 프로세스나 임시 환경은 가져갈 수 없습니다. patch만 적용해도 수정한 동작을 재현할 수 있어야 합니다.

단계마다 입력과 결과가 다릅니다. 디버깅 중에는 작업 환경의 여러 상태를 이용할 수 있지만, 검증 환경으로 전달되는 것은 추출한 patch입니다.

| 단계 | 입력 → 결과 |
|---|---|
| agent 실행 | issue와 수정 가능한 저장소 → 파일 변경, 검사 결과, trajectory |
| patch 추출 | 준비된 기준 상태와 현재 파일의 차이 → Git diff |
| 새 환경에서 검증 | 기준 저장소, agent diff, 평가용 테스트 → 해결/미해결 판정 |
{: .quick-summary }

확인한 `swegemma 0.2.7`은 환경을 준비하면서 파일 상태를 기록한 기준 commit을 만들고, 그 버전에 `_swegemma_baseline`이라는 tag, 즉 이름표를 붙입니다. agent는 이후 `/workspace`의 파일을 수정합니다. 기존의 `query/limits.py`는 Git이 이미 추적하는 **tracked 파일**이므로 수정하면 diff에 나타납니다. 반면 새로 만든 `repro_limit.py`는 처음에는 **untracked 파일**이어서 일반적인 diff에는 나오지 않습니다. 공개된 `submit_patch()`는 이 차이를 다음 두 명령으로 처리합니다.

```bash
git add -N .
git diff --binary _swegemma_baseline
```

두 명령은 순서대로 실행되지만 역할이 다릅니다.

| 명령 | 하는 일 |
|---|---|
| `git add -N .` | Git에 새 파일의 경로를 알려 변경 비교 대상에 넣습니다. 파일 내용을 commit으로 저장하지는 않습니다. |
| `git diff --binary _swegemma_baseline` | 기준 버전과 현재 파일을 비교해 변경 내용을 patch 텍스트로 출력합니다. 앞에서 등록한 새 파일도 포함합니다. |
{: .quick-summary }

`-N`은 **intent-to-add** 옵션이며, 현재 디렉터리 아래에서 ignore 대상이 아닌 새 파일에 적용됩니다. `--binary`는 바이너리 변경도 patch에 담을 수 있게 합니다. 기준 tag를 찾지 못하면 도구는 `git diff --binary HEAD`로 다시 시도합니다. 이때 `HEAD`는 현재 commit을 가리킵니다.

따라서 `query/limits.py`를 고치고 `/workspace/repro_limit.py`를 남겨 두었다면, 두 번째 명령이 수집한 patch에는 수정한 함수와 새 재현 스크립트가 함께 들어갑니다. 스크립트를 commit했는지와는 관계없습니다. 임시 파일은 patch를 추출하기 전에 지우거나, 작업 규칙이 허용하면 처음부터 저장소 밖인 `/tmp` 등에 만듭니다. 실제 수정에 필요한 새 구현 파일은 남겨 두어야 합니다. [공개 patch 추출 소스][wheelhouse]

검증할 때는 새로 준비한 기준 저장소에 이 patch를 적용합니다. 이어 보호 대상 테스트와 실행 설정 파일의 복원을 시도하고, 평가기의 `test_patch`를 적용해 지정된 테스트를 실행합니다. 공개된 검증 코드에서는 test patch를 읽어 pytest 실행 대상을 찾습니다. 데이터 설명에는 reference patch를 선별할 때 전체 테스트를 확인한다고도 나와 있습니다. 이는 데이터를 선별하는 절차에 대한 설명이므로, 개별 과제를 채점할 때의 절차와 혼동하지 않아야 합니다. verifier는 실제 테스트 결과가 기록됐는지와 결과 형식도 확인합니다. 프로세스가 오류 없이 종료됐다는 이유만으로 통과시키지는 않습니다. [harness 안내][data] / [공개 검증 소스][wheelhouse]

그렇다면 agent는 작업 도중 수정 결과를 어떻게 확인할 수 있을까요? 우선 **저장소의 기존 테스트**를 읽으면 프로젝트가 어떤 동작을 기대하는지 알 수 있습니다. 해당 문제의 실행 규칙이 허용하면 직접 돌려 볼 수도 있습니다. 의심한 원인을 확인하는 **작은 검사**를 새로 만들어도 됩니다. 앞의 예에서는 명시적으로 입력한 0이 그대로 반환되는지 assertion으로 확인할 수 있습니다. 이런 검사 결과를 참고해 다음 수정을 결정합니다.

**평가기의 검증 테스트**는 용도가 다릅니다. 최종 patch를 채점하기 위해 harness가 별도의 새 환경에서 실행합니다. 비공개 문제를 푸는 agent가 후보 patch를 만들 때마다 이 판정을 받아 볼 수는 없습니다. 공개 개발 데이터에서 연습용으로 고른 문제는 제공된 수정안과 검증 자료를 읽으며 공부해도 됩니다. 다만 평가용으로 남겨 둔 문제에서는 그 자료를 agent 입력에 넣지 않습니다. agent가 직접 실행한 검사를 통과했더라도 최종 점수는 이후 verifier의 결과로 정해집니다.

테스트 파일의 복원에도 주의할 부분이 있습니다. 확인한 `swegemma 0.2.7`은 복원할 경로들을 `git checkout HEAD -- ...`에 한꺼번에 넘깁니다. 이때 기준 commit에 없는 경로 때문에 명령이 실패해도 검증은 계속됩니다. Git 2.54로 재현해 보니 checkout이 실패하면서 기존 테스트 파일의 수정이 그대로 남았습니다. 별도로 실행하는 clean은 목록에 있는 untracked 파일을 지웁니다. 따라서 “테스트 수정은 모두 제거된다”고 설명할 수는 없습니다. 어디까지나 확인한 로컬 소스의 동작이며, 비공개 채점기도 똑같이 동작하는지는 알 수 없습니다.

이 동작과 관계없이 agent가 고쳐야 할 것은 실제 구현입니다. 테스트의 기대값을 바꾸는 것으로 보고된 버그를 해결했다고 할 수는 없습니다. 또한 수정 결과는 추출한 patch만으로 재현돼야 합니다. 실행 중 메모리에서만 바꾼 값, 따로 설치한 package, 기록하지 않은 환경 설정에 의존하면 새 환경에서 같은 결과를 얻지 못할 수 있습니다.

{% include interactive/article-lab.html id="gemma-patch" %}

## 4. patch가 점수가 되는 조건
{: id="4-패치가-점수가-되는-조건" }

평가할 과제가 $N$개라고 합시다. 과제 $i$의 patch가 verifier 기준을 통과하면 $r_i=1$, 통과하지 못하면 $r_i=0$이라고 합시다. 점수는 전체 과제 중 해결한 과제의 비율로 계산합니다.

$$
\mathrm{Score}=\frac{1}{N}\sum_{i=1}^{N}r_i.
$$

모델이 버그의 원인을 정확히 설명해도 부분 점수는 없습니다. 지정된 테스트를 대부분 통과했더라도 과제의 검증 조건을 모두 만족해야 해결한 것으로 집계됩니다. 위 비율에 100을 곱하면 백분율로 표시할 수 있습니다. [평가 정의][competition]

예를 들어 과제 60개 중 9개를 해결했다고 가정하면 점수는 $9/60=0.15$입니다. 한 문제를 더 해결하면 약 0.0167 오릅니다. 운영진은 약 120개의 비공개 과제를 Public과 Private에 절반씩 나눈다고 설명합니다. 여기서 사용한 60개는 계산 예시이며 최종 평가 집합의 크기가 정확히 60개로 확정됐다는 뜻은 아닙니다.

이때 모델이 코드를 이해하고도 점수를 얻지 못하는 경우가 있습니다. 버그 위치를 정확히 찾았지만 편집 요청의 형식을 틀려 파일을 바꾸지 못했다면, 편집 절차를 고치는 것만으로도 해결률이 오를 수 있습니다. 전체 실행 시간에도 한도가 있으므로 한 문제를 지나치게 오래 조사하면 나머지 문제에 쓸 시간이 부족해질 수 있습니다.

로컬 실행 결과에서는 다음 세 가지를 나누어 기록하는 편이 좋습니다.

| 실행 결과 | 여기서 알 수 있는 것 |
|---|---|
| agent 세션이 종료됐습니다. | agent의 실행 루프가 멈췄습니다. |
| 변경 내용이 있는 patch를 추출했습니다. | 검증 단계에 전달할 코드 변경이 있습니다. |
| 검증을 통과했습니다. | 이 평가에서 해당 과제를 해결한 것으로 인정됐습니다. |

첫 두 행은 실행이 어디까지 진행됐는지를, 마지막 행은 과제를 해결했는지를 보여 줍니다. 세션이 시간 초과로 끝나도 로컬 harness가 이미 저장된 변경을 회수해 검증할 수 있습니다. 따라서 종료 상태만으로 성공과 실패를 판단하기는 어렵습니다.

Public leaderboard에는 비공개 평가 데이터의 대략 절반을 사용하며 나머지 절반으로 최종 순위를 정합니다. Public 점수만 보고 반복해서 고른 설정이 Private에서도 유리할지는 알 수 없습니다. 먼저 공개 개발 과제의 실행 기록에서 어떤 변경이 왜 도움이 됐는지 조사하면, 횟수가 제한된 제출을 단순한 설정 탐색 대신 다른 문제로의 일반화를 확인하는 데 쓸 수 있습니다.

### 4.1 단계별 성공률과 전체 성공률

관련 코드를 찾은 뒤에도 수정안을 정하고, 파일에 적용하고, 새 환경에서 검증을 통과해야 합니다. 단계마다 다섯 번 중 네 번을 성공한다면 처음부터 끝까지 성공할 확률은 얼마나 될까요?

<details markdown="1">
<summary>각 단계에서 80%씩 성공하면 마지막까지 남는 비율은 얼마일까요?</summary>

가상의 agent가 네 단계를 거친다고 합시다. 관련 코드를 찾고, 수정안을 정하고, 파일에 정확히 적용한 다음, 새 환경에서 검증을 통과하는 patch를 제출합니다. $A_j$를 단계 $j$의 성공, $S$를 네 단계 모두의 성공이라고 하면 다음과 같이 쓸 수 있습니다.

$$
\begin{aligned}
\Pr(S)={}&\Pr(A_1)\,\Pr(A_2\mid A_1)\\
&\times\Pr(A_3\mid A_1\cap A_2)\\
&\times\Pr(A_4\mid A_1\cap A_2\cap A_3).
\end{aligned}
$$

세로줄은 ‘앞의 조건이 성립했을 때’를 뜻합니다. 예를 들어 두 번째 항의 분모에는 관련 코드를 찾는 데 성공한 시도만 들어갑니다. 이처럼 **이전 단계까지 성공한 시도 중에서** 다음 단계도 성공할 확률을 곱하는 것이 확률의 연쇄 법칙입니다. 각 단계가 독립이라고 가정할 필요가 없습니다.

각 단계의 조건부 성공률이 0.8이면 전체 성공률은 $0.8^4=0.4096$, 약 41%입니다. 100번 시도할 때 단계별로 몇 번이나 다음 단계까지 갈 수 있는지 계산해 보겠습니다.

| 통과한 단계 | 누적 통과율 | 100회 중 예상 횟수 |
|---|---:|---:|
| 관련 코드 탐색 | 80% | 80 |
| 수정안 결정 | 64% | 64 |
| 파일 편집 | 51.2% | 약 51 |
| 새 환경에서 검증 | 40.96% | 약 41 |
{: .article-example-table }

세 번째 단계의 51.2%는 전체 시도에서 차지하는 비율입니다. 두 번째 단계까지 통과한 시도 중에서 보면 $51.2/64=0.8$입니다. 같은 결과도 분모에 따라 서로 다른 질문에 답합니다.

점수만 보면 어느 단계에서 가장 많은 시도를 잃었는지 알 수 없습니다. 실패한 trace를 읽어야 관련 코드를 못 찾았는지, 수정안을 적용하다가 오류가 났는지, 테스트 선택이나 종료 판단을 잘못했는지 구분할 수 있습니다.

</details>

평가에서는 수정한 코드의 **동작**을 확인합니다. reference patch와 byte 단위로 달라도 verifier의 조건을 만족하면 통과할 수 있습니다. 다만 자동 테스트가 모든 동작을 검사하지는 않습니다. 테스트에 없는 조건도 issue에 명시돼 있다면 구현에 반영해야 합니다.

여러 번 생성한 후보 중 하나를 고르는 실험도 해석에 주의해야 합니다. 로컬에서 patch 열 개를 만든 뒤 reference test로 통과한 답을 골랐다면, 대회 agent에게 없는 정보를 선택에 사용한 것입니다. 한 문제에서 여러 수정 방향을 시도하는 것 자체는 가능합니다. 다만 제한 시간 안에 끝내야 하고, 최종 patch도 agent가 볼 수 있는 정보만으로 골라야 합니다. 논문에서 여러 샘플을 생성해 얻은 성능을 이 agent의 예상 해결률로 그대로 사용할 수 없는 이유입니다.

## 5. 함수 작성에서 저장소 수정까지 이어진 연구
{: id="5-함수-작성에서-저장소-수정으로-참고할-연구들" }

저장소를 고치는 과정에는 여러 연구 문제가 겹쳐 있습니다. 생성한 코드가 맞는지 실행으로 확인해야 하고, 도구 결과를 보고 다음 행동을 골라야 하며, 낯선 코드에서 필요한 부분을 찾아야 합니다. 다음 연구들은 이 중 서로 다른 부분을 다룹니다. 모델과 데이터, 사용 자원이 다르므로 대표 점수를 이 대회의 예상 성능으로 비교하기보다 각 연구가 해결하려 한 설계 문제에 주목할 만합니다.

### 5.1 코드 실행을 통한 검증
{: id="51-코드는-실행해서-확인한다" }

Chen과 동료들의 *Evaluating Large Language Models Trained on Code* (2021)는 코드로 학습한 Codex 모델과 HumanEval을 소개했습니다. HumanEval에서는 Python 함수가 해야 할 일을 알려 주고, 모델이 작성한 코드를 테스트로 평가합니다. 확인하려는 것은 **functional correctness**, 즉 요구한 동작을 실제로 수행하는지입니다. 서로 다르게 생긴 코드가 같은 답을 계산할 수도 있고, 그럴듯하게 작성한 코드가 실행하면 실패할 수도 있습니다. [논문][humaneval-paper] / [HumanEval GitHub][humaneval-code]

논문에서는 답을 여러 번 sampling하는 경우도 다룹니다. 첫 번째 답이 맞는 것과 여러 후보 중에 맞는 답이 하나 있는 것은 구분해야 합니다. 앞 절의 재시도와 후보 선택 문제도 이와 관련됩니다. 다만 함수 완성 과제에서는 코드를 작성할 위치가 어느 정도 주어져 있습니다. 이번 대회의 버그 보고를 처리하려면 그보다 앞서 수정할 함수를 찾는 작업부터 해야 합니다.

### 5.2 실행 결과를 다음 시도에 반영하기
{: id="52-실행-결과를-보고-다음-시도를-바꾼다" }

*ReAct: Synergizing Reasoning and Acting in Language Models*는 2022년에 preprint로 공개됐고 ICLR 2023에서 발표됐습니다. 모델이 판단하고 도구를 실행한 뒤, 결과를 보고 다시 판단하는 과정을 반복합니다. 원 논문은 이 대회와 같은 저장소 수정 실험은 아니지만, 코딩 agent가 어떻게 작업을 이어 가는지 이해하는 데 도움이 됩니다. [논문][react-paper] / [저자들의 예시][react-project]

앞의 limit 예를 떠올려 보세요. 요청 처리 코드를 확인했더니 parsing 이후에도 값이 0으로 유지됐다면, 그다음에 값을 처리하는 코드를 조사해야 합니다. 그런데도 계속 parser를 고치고 있다면 방금 확인한 사실을 활용하지 못한 것입니다. 반복 실행의 장점은 이런 새 정보에 맞춰 조사 방향을 바꿀 수 있다는 데 있습니다. 명령 사이마다 긴 설명을 작성하는 것만으로는 같은 효과를 얻을 수 없습니다.

### 5.3 기존 프로젝트에서 문제를 찾아 고치기
{: id="53-기존-프로젝트에서-문제를-찾아-고친다" }

*SWE-bench: Can Language Models Resolve Real-World GitHub Issues?*는 2023년에 preprint로 공개됐고 ICLR 2024에서 발표됐습니다. issue, 해당 시점의 저장소, 사람이 수정한 내용을 묶어 과제를 구성하고 모델의 수정안을 실행해 평가합니다. 이미 만들어진 소프트웨어에서 관련 코드를 찾아 고쳐야 하며, 주변의 기존 동작도 유지해야 합니다. [논문][swebench-paper] / [benchmark GitHub][swebench-code]

Gemma 대회에 issue 설명, 저장소 snapshot, 검증 자료가 함께 있는 이유도 이해할 수 있습니다. issue를 읽더라도 어느 버전의 코드를 고칠지 알아야 하고, patch를 만든 뒤에는 맞게 고쳤는지 검사할 방법이 필요합니다. 대회에서는 SWE-bench와 비슷한 통과/실패 평가 방식을 명시하지만, 실제 과제와 검증 절차는 Kaggle 자체 명세를 따릅니다. 다른 SWE-bench 버전의 점수나 테스트 규칙을 그대로 가져오면 평가 조건이 달라집니다.

### 5.4 모델이 쓰기 쉬운 도구 설계
{: id="54-모델이-쓰기-쉬운-도구를-설계한다" }

*SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering* (2024)은 모델이 컴퓨터를 다루는 인터페이스를 연구합니다. 검색 결과를 어떻게 요약하는지, 파일 내용을 어디까지 보여 주는지, 수정 결과와 이전 작업 기록을 어떤 형태로 전달하는지가 성공 여부에 영향을 줍니다. 원인을 정확히 알아도 편집 요청을 잘못 보내면 파일을 고칠 수 없습니다. 필요한 검색 결과가 긴 출력에 묻혀 있어도 활용하기 어렵습니다. [논문][sweagent-paper] / [프로젝트 GitHub][sweagent-code]

Gemma에서도 같은 질문을 던져 볼 수 있습니다. 파일 전체를 보여 주는 편이 나을까요, 관련 부분만 보여 주는 편이 나을까요? 문자열을 찾아 조금씩 고치게 할까요, 큰 module을 통째로 다시 쓰게 할까요? 명령이 실패했을 때 어떤 정보를 돌려주면 다음 시도에 도움이 될까요? 이 논문만으로 Gemma에 가장 적합한 설정을 알 수는 없지만, 도구 사용 방식을 어떻게 바꿔 가며 실험할지 힌트를 얻을 수 있습니다.

### 5.5 명령 선택과 실행의 구분
{: id="55-명령-선택과-실제-실행을-구분한다" }

2024년에 처음 공개되고 ICLR 2025에 채택된 OpenHands 논문은 agent, runtime, 도구 실행과 결과 처리, skill, 다른 agent에 작업을 맡기는 기능을 갖춘 플랫폼을 설명합니다. 어떤 명령을 실행할지 결정하는 부분과 그 명령을 실제로 실행하는 부분을 나누어 볼 수 있습니다. [논문][openhands-paper] / [프로젝트 GitHub][openhands-code]

Gemma 대회는 OpenHands를 사용하지 않지만 이 구분은 실패 원인을 조사할 때 도움이 됩니다. 모델이 적절한 테스트를 골랐어도 실행 환경에서 package를 불러오지 못하면 검사가 진행되지 않습니다. 도구는 정상 작동했는데 모델이 엉뚱한 동작을 고쳤을 수도 있습니다. 전자는 환경을, 후자는 판단 과정을 조사해야 합니다. 또한 OpenHands의 다양한 브라우저, 개발 기능을 이 대회의 오프라인 sandbox에서 그대로 사용할 수 있다고 가정해서는 안 됩니다.

### 5.6 agent는 얼마나 복잡해야 할까요?
{: id="56-에이전트는-얼마나-복잡해야-할까" }

2025년에 공개된 mini-SWE-agent는 제어 루프를 작게 유지하고 내부 동작을 쉽게 읽을 수 있도록 만든 프로젝트입니다. 문서에서도 단순한 요청, 결과 처리 방식과 읽기 쉬운 trajectory를 강조합니다. 큰 프레임워크에서 모델의 입력과 실행 과정을 따라가기 어려웠다면 이 구현을 살펴보면 좋습니다. [문서][mini-docs] / [GitHub][mini-code]

*Agentless: Demystifying LLM-based Software Engineering Agents* (2024)에서는 다음 행동을 매번 모델이 자유롭게 정하도록 두는 대신, 수정 위치 탐색, 코드 수정, 검증의 순서를 미리 정하는 방법을 살펴봅니다. mini-SWE-agent와 설계는 다르지만 함께 읽으면 어떤 판단을 모델에게 맡기고 어떤 작업을 정해진 절차로 처리할지 고민하는 데 도움이 됩니다. [Agentless 논문][agentless-paper] / [GitHub][agentless-code]

이 프로젝트들을 그대로 Kaggle에 제출할 수 있는 것은 아닙니다. 설계 아이디어를 얻고 비교 대상을 정하는 데 참고하면 됩니다. 단순한 baseline이라도 변경의 효과를 확인하는 기준으로 쓸 수 있습니다. agent 수를 늘리거나 메모리, 검색, 학습을 추가하려면 실제로 더 많은 과제를 해결하는지 비교해 봐야 합니다.

## 6. 공개 개발 데이터 활용법
{: id="6-공개-개발-데이터는-어떻게-활용할까" }

대회에서 **public**이라는 말은 두 가지 의미로 쓰입니다. 공개 개발 데이터는 내려받아 내용을 살펴볼 수 있는 자료입니다. 반면 **Public leaderboard**에서는 점수가 공개될 뿐, 채점에 사용한 issue와 정답까지 개발용으로 제공하지는 않습니다.

| 구분 | 참가자가 확인할 수 있는 내용 | 용도 |
|---|---|---|
| 공개 개발 데이터 | 공개된 issue, 저장소 snapshot, 참조 자료 | agent 개발과 디버깅에 사용합니다. 설정을 조정하기 전에 로컬 평가용 과제를 따로 남겨 둡니다. |
| Public leaderboard 평가 집합 | 비공개 평가 중 일부의 점수. 해당 과제의 정답은 공개하지 않습니다. | 대회 중 제출 결과에 대한 제한적인 feedback을 받습니다. |
| Private leaderboard 평가 집합 | 최종 순위에 쓰이는 비공개 평가 집합으로, 과제 내용은 볼 수 없습니다. | 최종 채점용 과제에서 제출한 agent를 평가합니다. |

내려받은 개발 데이터는 처음부터 용도별로 나누어 두는 편이 좋습니다. 일부는 가중치 학습에, 일부는 prompt와 설정을 고르는 데 사용하고, 나머지는 나중에 평가할 **holdout**으로 남겨 둘 수 있습니다. 가중치를 학습하지 않더라도 특정 예제의 결과를 보며 prompt를 반복해서 고쳤다면 그 예제를 개발에 사용한 것입니다. holdout을 따로 두면 이렇게 설계를 고를 때 참고하지 않은 문제에서도 같은 방법이 통하는지 확인할 수 있습니다. 다만 holdout 결과까지 계속 보면서 설계를 바꾸면 독립적인 평가 자료로서의 의미는 점점 약해집니다.

공개된 과제 129개는 프로젝트를 이해하고 원인을 찾아 코드를 고친 뒤 결과를 확인하는 과정을 익힐 자료입니다. 비공개 평가에서는 그 방법으로 다른 문제를 풀어야 합니다. 따라서 개발 과제가 어떤 저장소와 문제 유형에 몰려 있는지 알아야, 개발 결과로 무엇을 판단할 수 있는지도 알 수 있습니다.

데이터 페이지에는 **공개 개발 과제 129개**, 파일 782개, 전체 크기 약 22.42 GB로 표시돼 있습니다. 과제는 FastAPI, Rich, Requests, HTTPX에서 가져왔습니다. 과제마다 특정 버전으로 고정한 저장소 snapshot이 있으며, 탐색에 사용할 코드 그래프와 노드 embedding도 제공합니다. [데이터 페이지][data]

내려받은 `tasks.jsonl`에서 저장소별 과제 수를 세면 다음과 같습니다.

| 저장소 | 프로젝트 설명 | 과제 수 | 비율 |
|---|---|---:|---:|
| `fastapi/fastapi` | [웹 API를 만드는 프레임워크][fastapi-docs] | 67 | 51.9% |
| `Textualize/rich` | [터미널에 텍스트와 표 등을 보기 좋게 출력하는 library][rich-code] | 48 | 37.2% |
| `psf/requests` | [Python에서 웹 요청을 보내는 HTTP 클라이언트][requests-docs] | 13 | 10.1% |
| `encode/httpx` | [동기/비동기 요청을 모두 지원하는 HTTP 클라이언트][httpx-docs] | 1 | 0.8% |
| **합계** | | **129** | **100.0%** |

FastAPI와 Rich가 129개 중 115개, 약 89%입니다. 이 두 저장소에서 성능이 좋아지면 전체 평균도 크게 오를 수 있습니다. 그러나 그 결과만으로 Requests나 HTTPX에서도 잘 작동한다고 판단하기는 어렵습니다. 특히 HTTPX는 문제가 하나뿐입니다. 저장소가 네 개 포함돼 있다는 것과 네 프로젝트에서 고르게 검증했다는 것은 다릅니다.

<figure class="gemma-functional-figure">
<div class="gemma-figure-wide">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig3-task-composition.png" alt="공개 개발 과제 수: FastAPI 67개, Rich 48개, Requests 13개, HTTPX 1개." width="2000" height="1040" loading="lazy">
</div>
<div class="gemma-figure-narrow">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig3-task-composition-mobile.png" alt="공개 개발 과제 수: FastAPI 67개, Rich 48개, Requests 13개, HTTPX 1개." width="919" height="1340" loading="lazy">
</div>
<figcaption markdown="1">

그림 3. FastAPI와 Rich가 공개 개발 과제 129개 중 115개(89.1%)를 차지합니다. 비공개 평가에서도 같은 비율을 사용한다는 뜻은 아닙니다. 출처: 2026년 9월 25일 확인한 공개 과제 목록. [dataset][data]

</figcaption>
</figure>

일반적인 Kaggle 예측 대회와는 데이터 한 행에 담긴 내용부터 다릅니다. 여기서는 issue 하나를 풀고 채점하려면 해당 시점의 프로그램과 의존성을 복원하고, 수정 결과를 판별할 테스트까지 준비해야 합니다. 입력 특성과 목표값만 저장하는 구조가 아닙니다. 과제가 129개인데도 전체 자료가 수십 GB인 이유입니다.

### 6.1 실제 개발 issue에서 문제가 된 두 parameter의 순서
{: id="61-실제-개발-이슈-두-매개변수의-순서" }

뒤의 실행 예제에 사용할 `fastapi_11194`를 살펴보겠습니다. 파일과 폼 필드를 함께 받는 endpoint에서 발생한 문제입니다. 웹 **endpoint**는 특정 요청을 처리하는 함수입니다. 예를 들어 이름은 폼 필드로 입력받고 문서는 파일로 업로드받을 수 있습니다.

과제 설명에 따르면 `Form` parameter를 `File`보다 먼저 선언하면 응답 코드 422의 validation 오류가 발생합니다. 파일을 먼저 선언하면 오류가 나지 않습니다. 여러 파일을 받는 경우까지 포함해 parameter 순서에 관계없이 동작해야 한다는 요구사항도 있습니다. [공개 pull request][fastapi-example]에서도 같은 내용을 확인할 수 있습니다. 다음은 이 과제에 적용할 조사 방법이며, 관찰된 agent의 실행 기록은 아닙니다.

유효한 업로드라면 parameter를 선언하는 순서에 따라 성공 여부가 달라져서는 안 됩니다. 순서가 영향을 미치는 지점을 찾으려면 요청 본문을 정의하는 단계, 필드를 추출하는 단계, 추출한 값을 검증하는 단계를 나눠서 살펴봅니다. 첫 번째 parameter를 처리할 때 정한 값이나 가정을 뒤의 parameter에도 잘못 적용하고 있는지 확인해 볼 만합니다.

먼저 파일과 폼 관련 기존 테스트와 endpoint의 parameter 선언을 실제 요청 처리에 연결하는 코드를 읽습니다. 입력은 그대로 두고 선언 순서만 바꾸면 작은 재현 예제를 만들 수 있습니다. validation 오류 메시지를 읽고 어느 처리 단계부터 확인할지 정합니다. reference patch로 정답 위치를 알아내는 대신 보고된 증상에서 검색 방향을 정하는 접근입니다.

`fastapi_11194`처럼 설명과 참조 자료를 분석해 설계에 활용한 문제는 개발용으로 분류합니다. 나중에 해결하더라도 처음 보는 holdout에서 얻은 성과로 집계하지 않습니다. 실행할 때는 dataset에 포함된 저장소 snapshot을 사용합니다. upstream 코드에는 그 시점 이후의 변경이 반영돼 있을 수 있기 때문입니다.

### 6.2 과제 묶음에 들어 있는 것들

| 파일/디렉터리 | 내용과 용도 |
|---|---|
| `tasks.jsonl` | issue 설명, 저장소 정보, 기준 commit, 기준 수정안, 검증용 patch가 들어 있습니다. |
| `snapshots/<instance_id>.tgz` | agent가 수정할 당시 버전의 코드를 복원합니다. |
| `graphs/` | 인덱싱된 코드 symbol 사이의 관계를 조회합니다. |
| `embeddings/` | 이미 인덱싱된 symbol과 비슷한 다른 symbol을 찾습니다. |
| `wheels/` | sandbox에서 네트워크 연결 없이 해당 시점의 의존 package를 설치합니다. |
| `docker/`와 `sandbox/` | 저장소의 코드를 실행할 환경을 준비합니다. |
| `sample_submission/` | 주최 측 예제로 agent 설정 방식을 살펴봅니다. |
| `HARNESS_README.md` | 실행 방식과 제출 규격을 확인합니다. |

`.jsonl`은 한 줄마다 JSON 객체 하나를 담는 형식입니다. 과제 하나의 데이터에도 용도가 다른 항목이 함께 들어 있으므로 먼저 구분해 둡니다.

| 정보의 종류 | 필드 예시 | 용도 |
|---|---|---|
| 과제 식별 정보와 입력 | `instance_id`, `repo`, `base_commit`, `problem_statement`, `hints_text` | 어떤 과제인지 식별하고 해결할 issue를 전달합니다. |
| 기준 수정안 | `patch` | 학습용으로 정한 데이터에서 답안을 분석하거나 학습에 사용합니다. |
| 검증 자료 | `test_patch` | 생성한 수정안이 과제를 해결했는지 검사합니다. |
| 부가 metadata | `created_at` | 시간 순서를 분석하고 개발 데이터를 나누는 데 참고합니다. |

reference patch는 학습과 실패 분석에 활용할 수 있습니다. holdout으로 쓸 과제는 patch나 trajectory를 보며 agent를 조정하기 전에 분리해 둡니다. 평가할 때 정답 자료는 평가기에서만 사용합니다. schema에는 힌트 항목이 있지만, 내려받은 공개 기록의 `hints_text`는 모두 비어 있습니다. baseline도 추가 댓글 없이 issue 설명과 저장소만으로 작업할 수 있어야 합니다.

개발 과제는 공개 프로젝트 네 개에서 가져왔지만 비공개 평가 과제는 **비공개 저장소**에서 선별했습니다. 공개 프로젝트의 디렉터리 구조를 전제로 prompt를 작성하면 다른 저장소에서 도움이 되지 않을 수 있습니다. 낯선 구조에서도 필요한 코드를 찾아낼 수 있어야 합니다.

이처럼 환경이 바뀌어도 익힌 방법이 계속 도움이 되는 것을 **일반화(generalization)**라고 합니다. “공통 함수를 고치기 전에 호출 경로를 따라 입력이 전달되는 과정을 확인한다”는 방법은 다른 프로젝트에서도 활용할 수 있습니다. 반면 “이 문제는 늘 이 파일을 고치면 된다”는 판단은 공개 저장소에 익숙해져서 가능한 것일 수 있습니다. 점수가 올랐다면 두 경우 중 어디에 가까운지도 살펴봐야 합니다. 다른 문제에서 기대할 수 있는 성능이 달라지기 때문입니다.

### 6.3 코드 그래프로 관련 함수 찾기

AST, 즉 추상 구문 트리는 코드의 문법 구조를 나타냅니다. 코드 그래프에는 함수와 class 사이의 관계도 담습니다. 이를 이용하면 소스 전체를 읽지 않고도 의심되는 함수에서 그 함수를 호출하는 코드로 따라갈 수 있습니다.

제공되는 그래프 도구는 `get_code_neighbors`, `get_code_subgraph`, `search_similar_code`입니다. 마지막 도구는 이름만 보고 자연어 검색이라고 생각하기 쉽지만, 구현을 보면 검색어를 embedding 파일의 **기존 symbol key 또는 그 끝부분**과 맞춰 찾습니다. issue 설명을 임의로 입력해 새 신경망 embedding을 만드는 방식이 아닙니다. `HTTPConnection`처럼 이미 인덱싱된 symbol에서 출발해 비슷한 함수나 class를 찾는 도구입니다.

앞의 limit 예에서는 `parse_options`와 `normalize_limit`의 연결을 확인하고, 같은 함수를 사용하는 다른 호출부도 찾아볼 수 있습니다. 공통 함수를 고치면 어디에 영향을 주는지 조사할 때 유용합니다. **embedding**은 인덱싱된 코드 항목을 숫자 벡터로 표현한 것이고, 유사도 검색에서는 서로 가까운 벡터를 찾습니다. 비슷한 코드가 반드시 버그의 원인인 것은 아니지만 다음에 읽어 볼 후보로 삼을 수는 있습니다.

텍스트 검색으로 인덱스에 있는 함수를 하나 찾았다고 합시다. 그 함수의 벡터 $\mathbf{q}$와 다른 symbol의 벡터 $\mathbf{z}_j$가 모두 영벡터가 아니면 cosine similarity를 다음과 같이 계산할 수 있습니다.

$$
s_j=\frac{\mathbf{q}^{\mathsf T}\mathbf{z}_j}
{\lVert\mathbf{q}\rVert\,\lVert\mathbf{z}_j\rVert}.
$$

값이 클수록 두 벡터의 방향이 비슷합니다. 해당 symbol에 버그가 있을 확률을 나타내는 값은 아닙니다. 또한 이 식은 이미 구한 벡터를 비교하는 식입니다. 임의의 issue 문장으로 검색하려면 기존 벡터와 호환되는 query embedding 방법부터 마련해야 합니다.

조사 중 어떤 질문을 하느냐에 따라 검색 방법도 달라집니다. 먼저 issue에 나온 이름으로 소스를 검색하고, 관련 코드나 인덱스에 있는 symbol을 찾았을 때 검색 범위를 넓히는 방식입니다.

| 조사할 내용 | 사용할 검색 방법 |
|---|---|
| API 이름, 오류 문구, 필드를 쓰는 위치 | 소스의 텍스트 검색. 그래프에 등록된 symbol이 없어도 됩니다. |
| 특정 symbol과 연결된 코드 | `get_code_neighbors`. 반환된 관계를 읽고 관련성을 판단합니다. |
| 이미 고른 symbol 사이의 연결 관계 | `get_code_subgraph`는 지정한 symbol과 그 사이의 edge만 반환합니다. 주변 코드도 보려면 먼저 `get_code_neighbors`로 이웃을 찾아 목록에 넣습니다. |
| 알고 있는 symbol과 비슷한 코드 | `search_similar_code`. 기존 embedding key 또는 suffix에서 시작합니다. |
{: .quick-summary }

조회 결과가 없으면 소스를 읽고 텍스트 검색을 이어 갑니다. 그래프에 없다는 이유만으로 구현이 없다고 판단할 수는 없습니다. 검색 방식을 복잡하게 결합하기 전에, 각 도구를 추가했을 때 제한 시간과 context 안에서 필요한 코드를 더 잘 찾는지 비교합니다.

정적으로 만든 그래프에는 실행 중의 관계가 빠질 수 있습니다. Python은 실행하면서 함수를 선택하거나 속성을 만들고, wrapper를 거쳐 호출 대상을 정하기도 합니다. 그래프만으로 이런 관계를 모두 알 수는 없으므로 소스를 읽고 필요한 부분을 실행해 확인해야 합니다.

9월 25일 대회 파일 목록에는 `graphs/`와 `embeddings/`에 각각 0byte 항목이 129개 있었습니다. 한 [참가자의 조사][graph-discussion]에서는 과제 이름과 commit 이름으로 된 hard link를 처리하면서 빈 복사본이 생겼다고 설명하고, async 함수 누락도 보고했습니다. 파일 목록과 직접 대조한 것은 0byte 크기이며, async 누락 범위는 그 참가자의 조사 결과입니다. 당시 운영진은 보고를 확인하고 조사 중이라고 밝혔습니다.

같은 참가자는 graph와 embedding 파일의 크기에 따라 그래프 도구가 빠질 수 있다고 보고했습니다. 공개된 v22의 `swegemma` 소스에서 확인되는 조건은 좀 더 구체적입니다. graph와 embedding 각각에서 100 byte를 넘는 파일을 하나 이상 찾아야 prompt에 그래프 도구 안내를 넣습니다. 이 조건만으로 실제 호출 가능한 도구 목록까지 알 수는 없습니다.

따라서 baseline에는 **그래프 조회가 실패하거나 예상한 symbol을 찾지 못해도 조사를 계속하는 방법**이 필요합니다. 파일을 직접 읽거나 텍스트 검색, Python 자체 AST parser를 사용할 수 있습니다. 데이터 문제를 조사하며 복구한 파일은 내려받은 원본과 분리해 둡니다. 그래야 비교 실험에서 어떤 자료를 사용했는지 나중에도 확인할 수 있습니다.

## 7. 실행 제약을 고려해 설계하기

9월 25일에 확인한 [대회 모델 명세][competition]에서 허용하는 모델은 다음 하나입니다.

```text
gemma-4-31b-it-qat-w4a16-ct
```

모델을 호출하는 모든 agent와 하위 agent에 이 모델을 사용해야 합니다. harness 레지스트리에 다른 모델 별칭이 등록돼 있더라도 대회에서 허용된다는 뜻은 아닙니다. 지정 모델은 4비트 가중치와 16비트 activation을 사용하며, Kaggle 평가에서는 주최 측이 base model을 제공합니다.

checkpoint 이름에서 `it`는 instruction tuning, `qat`는 quantization-aware training을 뜻합니다. `w4a16`은 가중치 4비트, activation 16비트, `ct`는 compressed-tensors 형식을 가리킵니다. **Quantization**은 일부 수치를 낮은 정밀도로 표현해 자원 사용량을 줄이는 방법입니다. 수치를 표현하는 방식을 바꿨다고 해서 다른 소형 모델로 대체해도 된다는 뜻은 아닙니다. adapter를 불러오거나 실험을 재현할 때도 정확히 같은 checkpoint인지 확인해야 합니다. [허용 모델 파일][model]

| 제약 조건 | 설계할 때 고려할 점 |
|---|---|
| L4 GPU 4대, 총 VRAM 96 GB | Kaggle은 정해진 GPU 환경에서 평가합니다. 다른 장비에서 측정한 실행 시간은 구분해서 해석해야 합니다. |
| context 32,768 token | 지침, 도구 실행 결과, 추론, 출력이 같은 context 한도를 사용합니다. 필요한 코드부터 골라 읽어야 합니다. |
| 제출물의 압축 해제 크기 3 GiB 미만 | 설정과 필요한 adapter를 담습니다. base model 전체를 포함하지 않습니다. |
| 네트워크가 차단된 과제 sandbox | 제공된 환경과 wheel을 사용해야 합니다. 과제를 푸는 도중 외부에서 package를 내려받아 설치할 수 없습니다. |
| Docker sandbox: RAM 4 GiB, vCPU 2개 | 전체 테스트나 큰 분석 작업이 sandbox 자원을 소진할 수 있습니다. 모델 추론에 쓰는 자원과는 별개입니다. |
| 허용 범위가 정해진 선언형 agent 설정 | 등록된 도구와 sandbox에서 실행하는 skill을 사용합니다. 호스트에서 임의의 Python 진입점을 실행하는 방식은 지원하지 않습니다. |
| 전체 patch 생성 시간 12시간 | 모든 과제의 sandbox 준비 시간까지 포함해 계획해야 합니다. 문서상 검증 시간은 이 한도에서 제외됩니다. |

위 조건은 9월 25일에 확인한 [harness 안내서][data]를 기준으로 합니다. 안내서의 일부 기본값은 여러 환경에서 재사용하는 로컬 library의 설정이며, Kaggle 채점 연동의 기본값과 다를 수 있습니다. 로컬에서 어떤 설정이 유효하다는 사실만으로 Kaggle에서도 같은 한도가 적용된다고 볼 수는 없습니다.

GPU 메모리와 저장소 sandbox의 RAM도 별개입니다. 모델 추론은 GPU 서버에서 처리하지만, package import나 pytest 명령은 저장소 환경에서 실행합니다. 이 테스트 프로세스에 적용되는 RAM 한도는 4 GiB입니다. 모델 서버의 GPU 메모리에 여유가 있어도 테스트 프로세스는 이 한도를 넘을 수 없습니다.

모델 서버에서는 가중치가 차지하는 메모리 외에 얼마나 더 필요할까요? 응답 생성에 사용하는 attention 상태를 보관하는 **KV cache** 등이 추가로 필요합니다. PagedAttention 논문은 이렇게 커지는 상태를 블록 단위로 관리해 메모리 낭비를 줄이는 방법을 설명합니다. vLLM은 이런 문제를 다루는 모델 서빙 시스템입니다. 가중치가 GPU에 들어간다는 이유만으로 대화 이력을 계속 늘리거나 요청을 여러 개 동시에 처리할 수 있다고 판단하면 안 됩니다. [PagedAttention 논문][pagedattention-paper]

지시문, issue 설명, 읽어 온 코드, 도구 실행 결과는 모두 context를 차지합니다. 다음 응답을 생성할 공간도 남겨야 합니다. 앞에서 파일 전체를 읽었다면 지금 필요하지 않은 내용까지 입력에 남아 있을 수 있습니다. 다음 판단에 필요한 호출 경로와 이미 배제한 가설 등을 중심으로 기록을 정리해야 합니다.

### 7.1 작업별 제한 시간과 전체 제한 시간

로컬 agent 세션의 시간은 작업 환경 준비가 끝난 뒤부터 잽니다. 반면 Kaggle의 12시간 제한에는 준비 시간도 포함됩니다. 작업별 timeout을 줄이더라도 환경 준비에 걸리는 시간은 별도로 고려해야 합니다.

[9월 25일에 확인한 주최 측 답변][runtime-discussion]에 따르면 비공개 작업은 순차 실행합니다. 당시에는 전체 제한 시간을 소진하면 제출 오류가 났습니다. 주최 측은 끝내지 못한 작업을 0점으로 처리하도록 바꿀 계획이라고 설명했지만, 그 답변만으로 변경이 적용됐다고 판단할 수는 없습니다.

순차적으로 patch를 생성하는 데 걸리는 시간을 다음과 같이 나눌 수 있습니다.

$$
\begin{aligned}
T_{\mathrm{gen}}&=h+\sum_{i=1}^{N}(s_i+a_i)\\
&\leq720\ \text{minutes}.
\end{aligned}
$$

오른쪽은 patch 생성에 허용된 12시간이고, 왼쪽은 그 안에 처리해야 할 작업들의 소요 시간입니다.

| 기호 | 의미 | 기록할 내용 |
|---|---|---|
| $N$ | 이번 실행에 포함한 과제 수 | 실패한 과제까지 포함한 고정 평가 목록 |
| $a_i$ | 과제 $i$의 실제 agent 세션 시간 | 세션 시작과 종료 시각과 설정한 timeout |
| $s_i$ | 과제 $i$의 환경 준비 등 전체 제한 시간에 포함되는 부가 작업 시간 | 준비, 정리 시간. 재시도가 있었다면 그 시간도 기록합니다. |
| $h$ | 개별 과제와 별도로 전체 제한 시간에 포함되는 공통 작업 시간 | 과제별 시간과 중복되지 않도록 한 번만 집계합니다. |
| $T_{\mathrm{gen}}$ | 제한 시간에 포함되는 patch 생성의 총 소요 시간 | 전체 실행 시간을 재고, 항목별 기록을 합한 값과 대조합니다. |

공통 작업 시간을 과제마다 더하면 같은 시간을 여러 번 세게 됩니다. 또 검증 시간은 patch 생성 제한에 포함되지 않으므로 합계에서 제외합니다.

운영진이 안내한 약 120개를 기준으로 계획해 보겠습니다. 12시간을 120개 작업에 고르게 나누면 **환경 준비를 포함해** 작업당 $720/120=6$분입니다. 이는 계획을 위한 평균이지 공식적인 작업별 허용 시간이 아닙니다. agent 제한을 3분으로 두면 120개 세션에 최대 360분을 사용하고, 계산상 나머지 360분을 환경 준비 등에 쓸 수 있습니다. 실제로 12시간 안에 끝나는지 알려면 기동, 재시도, 정리 시간, 최종 작업 수, timeout 적용 방식까지 확인해야 합니다.

<figure class="gemma-functional-figure">
<div class="gemma-figure-wide">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig4-generation-budget.png" alt="12시간 제한에서 작업 120개를 처리하는 계산 예시. agent가 작업당 1~6분을 쓰면 총 2~12시간이 필요합니다. 작업당 3분이면 환경 준비 등에 쓸 시간이 6시간 남습니다." width="2000" height="1120" loading="lazy">
</div>
<div class="gemma-figure-narrow">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig4-generation-budget-mobile.png" alt="12시간 제한에서 작업 120개를 처리하는 계산 예시. agent가 작업당 1~6분을 쓰면 총 2~12시간이 필요합니다. 작업당 3분이면 환경 준비 등에 쓸 시간이 6시간 남습니다." width="919" height="1440" loading="lazy">
</div>
<figcaption markdown="1">

그림 4. 작업 120개를 순차 실행하며 agent가 매번 허용 시간을 모두 쓴다고 가정했습니다. 작업당 3분이면 환경 준비 등 나머지 과정에 360분을 쓸 수 있고, 6분이면 남는 시간이 없습니다. 검증 시간은 제외했습니다. 측정 결과가 아니라 실행 계획을 위한 계산 예시입니다.

</figcaption>
</figure>

<details markdown="1">
<summary>더 살펴보기: 시간 배분을 수식으로 표현하기</summary>

시간을 더 들였을 때 해결 가능성이 얼마나 높아지는지 알 수 있다면, 어느 작업에 시간을 더 줄지 판단할 수 있습니다. $p_i(t_i)$를 작업 $i$에 $t_i$만큼 시간을 쓸 때 해결할 확률, $s_i$를 그 작업의 환경 준비 등에 드는 시간이라고 합시다. 제한 시간 안에서 기대 해결 수를 최대화하는 문제로 쓰면 다음과 같습니다.

$$
\begin{gathered}
\max_{t_1,\ldots,t_N}\quad \sum_i p_i(t_i)\\
\text{subject to}\\
h+\sum_i(s_i+t_i)\leq720\ \text{minutes}.
\end{gathered}
$$

여기서 $t_i$는 배정하려는 시간이며 앞의 $a_i$는 실제 측정 시간입니다. 해결 확률 곡선은 이슈뿐 아니라 agent와 환경에 따라서도 달라집니다. 처음부터 이 곡선을 알 수는 없으므로 적당한 제한값으로 baseline을 측정합니다. 추가 시도가 도움이 됐는지 실행 기록으로 조사한 뒤, 언제 더 시도하고 언제 멈출지 기준을 세울 수 있습니다.

</details>

실행 중에는 “1분을 더 쓰면 유용한 단서를 얻거나 수정안을 개선할 수 있을까”를 판단해야 합니다. 수정은 마쳤고 관련 테스트 하나만 남은 경우와, 이미 실패한 검색을 반복하는 경우라면 판단이 달라질 것입니다. 이 판단에도 agent가 볼 수 있는 정보만 사용해야 합니다. 참조 답안을 미리 보고 쉬운 문제를 골라 시간을 배분한 결과는 실제 실행 조건과 맞지 않습니다.

### 7.2 도구 출력도 필요한 만큼만 받기

서버는 응답을 생성하기 전에 입력 token 수와 **요청한 최대 출력 token 수**를 더해 context 한도를 확인합니다.

$$
C_{\mathrm{prompt}}+M_{\mathrm{requested}}\leq32768.
$$

$C_{\mathrm{prompt}}$에는 지침, issue 설명, tool schema, 읽어 온 내용, template overhead가 모두 포함됩니다. 출력 한도를 $M_{\mathrm{requested}}=8192$로 요청하면 입력에 사용할 수 있는 공간은 최대 24,576 token입니다. 실제 응답이 짧게 끝나더라도 요청 검사에는 지정한 최댓값을 사용합니다. 따라서 전체 context 한도까지 소스 코드를 채우지 말고 응답에 필요한 여유를 남겨야 합니다. [서버의 요청 검사][vllm-context]

안내서에는 명령 출력을 기본적으로 5,000자에서 자르고, `read_file`에는 150줄과 10,000자 제한을 둔다고 나와 있습니다. 저장소 전체를 한꺼번에 출력해도 모델에는 일부가 잘린 결과만 전달될 수 있습니다. 실행 시간은 쓰면서 필요한 내용을 놓칠 수 있는 셈입니다.

증상과 직접 관련된 코드부터 읽고, 단서가 부족할 때 검색 범위를 넓히는 편이 낫습니다. 중간 요약에는 파일 위치, 현재 가설, 수정한 내용, 수행한 검사를 남깁니다. 자동 context 압축을 사용하더라도 디버깅에 중요한 사실이 빠지지 않는지 확인해야 합니다.

## 8. 모델을 실행하기 전에 issue 하나부터 이해하기
{: id="8-모델을-실행하기-전에-이슈-하나부터-이해하기" }

모델 가중치를 불러오기 전에도 확인할 수 있는 일이 있습니다. 연습 issue를 직접 읽고, 수정 전후를 구별할 검사를 정한 뒤, 로컬 평가기가 그 차이를 판별하는지 확인합니다. 그래야 이후 실행이 실패했을 때 환경을 복원하지 못한 것인지, 모델이 문제를 풀지 못한 것인지 구분할 수 있습니다.

### 8.1 답안을 보기 전에 연습할 issue 고르기
{: id="81-답안을-보기-전에-연습할-이슈부터-정한다" }

우선 agent 설계와 연습에 쓸 개발 issue 몇 개를 고릅니다. 답안을 읽거나 그 문제에 맞춰 prompt를 반복 수정했다면 이후의 성공은 이미 익숙한 문제에서 얻은 결과로 봐야 합니다. 독립적인 평가에 사용할 문제는 별도의 **holdout**으로 남겨 둡니다. 평가할 agent를 정하기 전에는 그 문제의 답안이나 평가 결과를 참고해 설계를 바꾸지 않습니다.

연습 문제는 식별자와 공개된 설명을 보고 고릅니다. baseline을 돌린 뒤 성공한 것만 골라서는 안 됩니다. 필요한 snapshot과 의존성이 있는지도 함께 확인합니다. 예를 들어 이번 데이터에는 HTTPX 과제가 하나뿐이므로 저장소마다 세 개씩 뽑을 수는 없습니다. 실제 과제 목록을 기준으로 계획하고, 어떤 저장소가 포함됐는지 기록해 둡니다.

issue를 하나 골랐다면 reference patch를 열기 전에 설명부터 읽어 보세요. 현재 동작과 요구하는 동작은 어떻게 다르고, 어떤 검사로 둘을 구별할 수 있을까요? 이 차이를 직접 적어 보면 모델에 무엇을 요구할지 분명해집니다. 테스트에서 발생한 예외를 고치는 문제도 있지만 새로운 기능이나 API 변경을 요구하는 issue도 있습니다.

그다음 저장소의 최상위 구조, 의존성 metadata, 관련 테스트를 살펴봅니다. stack trace가 있으면 해당 코드를 따라가고, API 이름이 있으면 검색합니다. 출력 형식에 관한 요청이라면 렌더링 경로부터 찾아야 할 수도 있습니다. 관련 구현을 찾기까지 어떤 순서로 조사했는지 짧게 기록해 둡니다. 직접 해 보면 prompt를 쓰기 전에도 모델에 어떤 정보가 필요할지 감이 생깁니다.

### 8.2 수정 전 코드와 reference patch로 평가 환경 확인하기

평가 환경을 확인할 때는 실패해야 하는 경우와 통과해야 하는 경우를 모두 실행해 봐야 합니다. 선택한 개발 issue의 수정 전 저장소를 negative control, reference patch를 적용한 저장소를 positive control로 삼을 수 있습니다. 두 경우 모두 공식 검증 절차로 확인하며, 정답 자료는 채점하는 쪽에서만 사용합니다.

| 검사할 대상 | 기대하는 결과 | 예상과 다를 때 확인할 것 |
|---|---|---|
| 수정 전 저장소에 해당 issue의 검증 테스트 적용 | 미해결 | 테스트가 보고된 문제를 실제로 검사하는지, 올바른 snapshot을 불러왔는지 확인합니다. |
| 새로 준비한 저장소에 reference patch를 적용하고 같은 테스트 실행 | 해결 | 의존 package 버전, patch 적용 여부, 테스트 선택, 환경 복원 과정을 확인합니다. |
| 또 다른 새 저장소에 agent patch 적용 | 독립적인 검증으로 통과/실패 판정 | 실제 코드 변경과 verifier 출력을 확인합니다. |

표는 각 대조군에서 기대하는 결과입니다. 실제로는 공개 과제나 로컬 환경에 문제가 있어 다른 결과가 나올 수 있습니다. reference patch를 적용해도 실패한다면 기록을 남기고 원인부터 조사합니다. 수정 전 코드가 통과한다면 이후 agent의 통과가 실제 버그 수정 때문인지 다시 확인해야 합니다. 대조군으로 평가 문제를 모두 해결할 수는 없지만, 모델 성능을 비교하기 전에 조사할 부분을 찾을 수 있습니다.

직접 조사한 뒤에는 연습 issue의 reference patch를 열어 자신의 가설과 비교해 봅니다. 눈에 띄는 호출부보다 여러 곳에서 사용하는 공통 코드를 고치는 것이 적절했음을 알게 될 수도 있습니다. prompt에는 다른 문제에도 적용할 수 있는 이런 조사 방법을 반영합니다. 답안의 파일명을 그대로 넣으면 수정 위치를 미리 알려 준 상태로 연습하게 됩니다.

### 8.3 사용할 장비에 맞춰 세 단계로 준비하기

| 준비할 환경 | 확인할 내용 |
|---|---|
| 일반 CPU 컴퓨터 | 규칙, 과제 목록, 데이터 분할을 기록하고 agent 파일과 ZIP 구조를 확인합니다. |
| Docker와 과제 데이터 | 당시 저장소와 의존성을 복원합니다. 모델 추론 없이 수정 전 코드와 reference patch를 검증합니다. |
| 호환되는 GPU 호스트 | Gemma가 요청에 응답하며 agent, 도구, 검증이 끝까지 이어지는지 확인합니다. |
{: .quick-summary }

이 순서로 준비하면 GPU를 켠 뒤에야 snapshot이 없거나 의존성을 설치할 수 없다는 사실을 발견하는 일을 줄일 수 있습니다. GPU 네 대를 사용할 환경이 없어도 앞의 준비는 시작할 수 있습니다.

첫 GPU 실행은 issue 하나로 시작합니다. 도구 호출과 patch 추출이 정상 작동하는지, 각 단계에 얼마나 걸리는지 확인합니다. 이어 미리 정해 둔 개발 issue 두세 개로 늘리되 실행 기록을 모두 읽어 볼 수 있는 규모를 유지합니다. 전체 과정이 동작하면 약 8~12개에서 소요 시간과 실패 양상을 살펴보고 더 넓은 비교로 넘어갑니다. 이 숫자는 데이터 분할과 사용 가능한 자원을 고려한 실행 계획입니다. 통계적으로 충분한 평가 규모를 뜻하지 않습니다.

## 9. 동작을 확인하기 쉬운 baseline 만들기

baseline prompt에는 다음 작업 순서를 적습니다. 실제로 이 순서를 따르는지는 실행 기록으로 확인합니다.

1. issue에서 요구하는 동작을 구체적으로 정리합니다.
2. 관련 구현과 기존 테스트를 찾습니다.
3. 가능하면 해당 동작을 확인하는 작은 검사로 문제를 재현합니다.
4. 조사한 근거에 따라 필요한 부분을 수정합니다.
5. 바뀐 동작과 영향을 받을 수 있는 주변 기능을 테스트합니다.
6. diff를 검토하고 임시 파일을 정리한 뒤 patch를 제출합니다.

Google의 Agent Development Kit, 즉 **ADK**는 agent를 구성하는 기본 요소를 제공합니다. 대회의 설정 compiler도 ADK를 사용합니다. 모델을 호출하는 `LlmAgent` 하나로 위 과정을 구현할 수 있습니다. 하나로 시작하면 탐색, 추론, 편집, 테스트, 종료 판단 중 어디서 실패했는지 따라가기 쉽습니다. 여러 agent를 쓰는 구성은 이 baseline과 비교해 역할을 나눈 효과를 확인합니다.

아래 package에서는 adapter를 선언하지 않습니다. 공식 예제에는 여러 LoRA로 요청을 나누는 방식을 보여 주기 위해 adapter 이름이 지정돼 있습니다. 가중치 없이 그 설정만 복사하면 adapter 없는 baseline으로 실행되는 것이 아니므로 주의해야 합니다.

설정 파일마다 실행 과정에서 담당하는 부분이 다릅니다. **YAML**은 설정의 이름, 값, 계층 구조를 적는 텍스트 형식이며, harness는 이를 읽어 agent와 도구를 구성합니다. prompt 파일에는 모델에게 전달할 작업 지침을 적습니다. 이 파일들은 호스트에서 독립적으로 실행하는 프로그램이 아니라 harness가 읽어 사용하는 설정입니다.

| 설계할 내용 | 예제에서 설정하는 위치 | 실행 기록에서 확인할 것 |
|---|---|---|
| 수정 전에 근거를 확인하게 합니다. | `agent/prompts/system.md` | 재현하거나 코드에서 확인한 동작을 근거로 수정안을 정했나요? |
| 파일을 조사하고 수정할 도구를 제공합니다. | `agent/agent.yaml`에 등록한 도구 | 도구 호출이 성공했나요? 반환된 결과를 다음 판단에 활용했나요? |
| issue 하나에 사용할 시간과 호출 수를 제한합니다. | Kaggle에서는 `agent/eval_config.yaml`, 로컬 CLI에서는 명시적인 옵션 | 설정값뿐 아니라 실제 도구 호출 수와 소요 시간을 확인합니다. |
| 필요성이 확인되면 추가 학습을 시도합니다. | 선택 사항인 adapter 설정과 가중치 파일 | 같은 실행 환경에서 adapter 사용 여부만 바꿔 holdout 성능을 비교합니다. |

**baseline**은 앞으로 만든 agent의 성능을 비교할 기준 버전입니다. 동작을 이해할 수 있고 같은 조건으로 다시 실행할 수 있는 구성이어야 합니다. 처음부터 두 번째 agent, 그래프 도구, adapter를 모두 추가하면 결과가 달라져도 이유를 파악하기 어렵습니다. 아래의 작은 package로 시작하면 하나씩 바꾸며 효과를 확인하기 쉽습니다.

### 9.1 CPU만으로 제출 파일 만들기
{: id="91-cpu-컴퓨터에서-파일-만들기" }

여기서는 모델을 불러오지 않으므로 텍스트 편집기와 Python 3만 있으면 됩니다. 먼저 프로젝트 디렉터리를 만듭니다.

```bash
mkdir -p gemma4-start/agent/prompts gemma4-start/data gemma4-start/results
cd gemma4-start
```

이후 상대 경로의 기준은 이 프로젝트 디렉터리입니다. 완성할 구조는 다음과 같습니다.

```text
gemma4-start/
├── agent/
│   ├── agent.yaml
│   ├── eval_config.yaml
│   └── prompts/
│       └── system.md
├── build_submission.py
├── data/                 # Development data; keep outside the agent archive
└── results/              # Local evaluation results; keep outside the archive
```

다음 내용을 `agent/agent.yaml`로 저장합니다.

```yaml
name: repository_fixer
model: gemma-4-31b-it-qat-w4a16-ct
instruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
generate_content_config:
  temperature: 0.2
  max_output_tokens: 8192
  thinking_config:
    include_thoughts: false
```

YAML은 들여쓰기로 구조를 구분합니다. `instruction`의 `!include` 경로는 이 설정 파일을 기준으로 찾습니다. 여섯 도구는 작업 공간을 다루고 진행 상태와 종료를 관리하는 기본 도구입니다. 그래프 도구는 기본 실행을 확인한 뒤 추가해 효과를 비교할 수 있습니다.

| 도구 | baseline에서의 용도 |
|---|---|
| `run_command` | sandbox에서 shell 명령, 검색, 필요한 동작을 확인하는 테스트를 실행합니다. |
| `read_file` | 작업 공간의 파일에서 지정한 줄 범위를 읽습니다. |
| `edit_file` | 내용이 있는 기존 파일에서 일치하는 문자열을 찾아 바꿉니다. |
| `write_file` | 작업 공간에 파일을 새로 만들거나 덮어씁니다. |
| `get_status` | 사용한 시간, 호출 수와 남은 한도, patch 상태를 확인합니다. |
| `submit_patch` | diff를 수집하고 검증할 준비가 됐음을 알립니다. |

sampling 설정은 **baseline을 시작할 때 사용해 볼 예시 값**입니다. `temperature`를 낮추면 일반적으로 모델이 높은 확률을 부여한 출력을 더 자주 선택합니다. 출력 제한은 응답 한 번에 적용되며, 작업 전체에서 생성할 수 있는 token 수를 제한하는 값은 아닙니다.

thinking 설정은 이름만으로 동작을 판단하기 어렵습니다. 확인한 `adk-submission 0.2.11` 브리지는 `include_thoughts: false`를 채팅 템플릿의 `enable_thinking: false`로 전달합니다. 생각한 내용을 화면에서만 숨기는 것이 아니라 해당 요청의 별도 thinking 모드를 끕니다. 숫자로 지정하는 `thinking_budget`은 schema에서 허용하지만, 이 브리지와 확인한 `google-adk 1.36.1`의 completion parameter 전달 경로에서는 서버에 넘기지 않습니다. 따라서 실제 추론 token 상한으로 적용된다고 볼 수 없습니다. [배포된 생성 브리지와 ADK 소스][wheelhouse]

이 실습에서는 thinking 모드를 끈 상태를 대조군으로 삼습니다. 이후 `include_thoughts: true`로 켜고 해결한 issue 수, 출력이 잘리는 빈도, 실행 시간을 비교해 볼 수 있습니다. YAML 검증을 통과했다는 사실만으로 서버에 전달된 설정을 알 수는 없으므로 실제 요청도 확인합니다. 어느 모드가 더 나은지는 그 결과로 판단하면 됩니다.

다음 내용은 `agent/prompts/system.md`로 저장합니다.

```text
You are repairing a Python repository for the issue in the user message.

Work from the repository at /workspace and the supplied issue description.
Inspect the relevant implementation and nearby tests before editing.
State a short, concrete hypothesis about the cause, then check it with code
inspection or a focused reproduction.

Make a small implementation change that addresses the requested behavior.
Preserve unrelated behavior and follow the repository's existing conventions.
Use short, incremental edit requests. Read the result of each tool call and
respond to errors before building further changes on it.

Dependencies are prepared by the harness. Work offline. Follow the task's
execution rules. Run focused checks and relevant existing tests when permitted
and time allows. If pytest or unittest is disabled, use targeted inline Python
assertions instead. Use run_command to create and run scratch scripts in /tmp;
workspace file tools operate inside /workspace.
Do not change test expectations to make the issue appear resolved, and do not
alter harness-generated pytest.ini or conftest.py.

Check get_status during the task. Reserve time to review git diff, remove any
temporary files from the repository, and verify the final change. Do not commit
your edits. Call submit_patch when the patch is ready; treat it as the final
tool action. Keep your final message brief and factual.
```

prompt에는 어떤 근거를 보고 다음 작업을 정할지 적었습니다. 검사 방법은 해당 작업의 실행 규칙에 맞춰 고릅니다. 배포된 로컬 설정은 sandbox 테스트를 기본으로 허용하지만, 생성되는 작업 prompt는 pytest와 unittest를 금지하고 inline assertion을 요구하는 환경도 지원합니다. 따라서 agent가 받은 작업 prompt부터 확인해야 합니다. 작업 중 commit을 만들지 않으면 working tree의 diff를 검토하기 쉽습니다. 최종 patch는 앞서 설명한 harness의 기준 tag와 비교해 추출합니다.

### 9.2 Kaggle 평가의 작업별 제한을 명시하기

아래 내용을 `agent/eval_config.yaml`로 저장합니다.

```yaml
evaluation:
  timeout_seconds: 300
  max_tool_calls: 40
  max_time_minutes: 3
  max_turns: 80
```

**`evaluation:` 아래에 설정을 두는 구조는 공식 예제를 따릅니다.** 네 필드는 각각 명령 실행 시간, 도구 호출 수, agent 세션 시간(분), 모델 턴 수를 제한합니다. 숫자는 첫 실행에 사용할 제안값입니다. 공식 예제에는 가벼운 smoke test를 위한 더 작은 값이 들어 있습니다.

배포된 로컬 검증기는 마지막 pytest 실행에도 같은 명령 시간 제한을 적용합니다. 여기서는 최종 검사가 60초 만에 중단되는 일을 피하려고 300초를 사용했습니다. 이 값은 3분짜리 agent 세션 제한과 별개입니다. agent가 실행하는 명령은 세션의 남은 시간 안에 마쳐야 하지만, 새 환경에서의 검증은 세션이 끝난 뒤 진행합니다. 300초가 충분한지는 수정 전 코드와 reference patch 대조군에서 기대한 결과가 나오는지 확인해 판단합니다. verifier의 시간 초과는 모델의 추론 실패와 나누어 기록합니다. [배포된 평가기와 검증 소스][wheelhouse]

[주최 측 설명][runtime-discussion]에 따르면 Kaggle 채점기는 이 네 필드를 읽고, 생략한 제한은 무제한으로 처리합니다. 로컬 CLI의 동작은 다릅니다. 기본 시간 제한은 60분이며 `eval` 명령은 이 YAML을 읽지 않습니다. **로컬에서는 각 제한에 해당하는 CLI 옵션을 직접 넘겨야 합니다.**

### 9.3 ZIP 최상위 경로에 필요한 파일 넣기
{: id="93-필요한-파일을-zip-루트에-넣기" }

평가기에서 같은 agent를 구성할 수 있도록 설정과 관련 파일을 정해진 경로에 압축합니다. 아래 스크립트는 ZIP의 해시도 출력합니다. 실험 기록에 이 값을 남겨 두면 어떤 파일을 Kaggle에 보냈는지 나중에 정확히 확인할 수 있습니다.

<details markdown="1">
<summary>따라 하기: 파일 세 개로 제출 압축 파일을 만들고 확인하기</summary>

다음 스크립트를 프로젝트 디렉터리의 `build_submission.py`로 저장합니다. Python 표준 library만 사용합니다.

```python
from pathlib import Path
import hashlib
import stat
import zipfile

root = Path("agent")
expected = {
    "agent.yaml",
    "eval_config.yaml",
    "prompts/system.md",
}
paths = list(root.rglob("*"))
if any(p.is_symlink() for p in paths):
    raise SystemExit("Remove symlinks from the agent package.")
files = {p.relative_to(root).as_posix(): p for p in paths if p.is_file()}
if set(files) != expected:
    raise SystemExit(f"Unexpected package contents: {sorted(files)}")
if sum(p.stat().st_size for p in files.values()) >= 3 * 1024**3:
    raise SystemExit("The unpacked package must be below 3 GiB.")

archive = Path("submission.zip")
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for name in sorted(files):
        info = zipfile.ZipInfo(name, date_time=(2026, 9, 25, 0, 0, 0))
        info.create_system = 3
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, files[name].read_bytes())

with zipfile.ZipFile(archive) as z:
    if z.testzip() is not None or set(z.namelist()) != expected:
        raise SystemExit("Archive verification failed.")

print("Archive:", archive)
print("Files:", ", ".join(sorted(expected)))
print("SHA256:", hashlib.sha256(archive.read_bytes()).hexdigest())
```

`gemma4-start/`에서 실행합니다.

```bash
python3 build_submission.py
python3 -m zipfile -l submission.zip
```

목록에 `agent/agent.yaml`이 아니라 루트의 `agent.yaml`이 있어야 합니다. 타임스탬프를 고정했으므로 같은 빌드 환경에서 같은 파일을 압축하면 동일한 ZIP을 만들 수 있습니다. 출력된 SHA-256 해시를 실험마다 기록해 둡니다.

이 스크립트는 최소 예제의 세 파일만 포함하도록 작성했습니다. skill이나 adapter를 추가할 때는 허용 목록도 수정해야 합니다. 또한 ZIP 구조가 맞는 것과 harness에서 실제로 컴파일하고 실행할 수 있는 것은 별도 확인 사항입니다.

</details>

## 10. 로컬 평가에 필요한 환경 준비하기

로컬 평가에는 과제 데이터, 모델 서버, agent 실행을 관리할 harness가 필요합니다. harness는 도구를 실행할 저장소 sandbox와 별도의 검증용 sandbox도 준비합니다. `swegemma`를 설치하면 평가 소프트웨어가 생기지만, 데이터 다운로드와 모델 서버 기동까지 끝나는 것은 아닙니다.

agent package는 CPU 컴퓨터에서 작성할 수 있습니다. 아래 추론 명령은 CUDA와 Docker가 동작하는 **Linux NVIDIA GPU 장비**를 기준으로 합니다. 다른 장비에서 파일을 작성했다면 프로젝트 디렉터리를 GPU 호스트로 복사합니다. 9월 25일의 Kaggle 환경은 모델을 GPU 네 대에 나누어 올리는 tensor parallelism 4 구성을 사용합니다. 로컬 장비가 다르면 필요한 메모리와 서빙 구성을 별도로 확인해야 합니다. 아래 명령은 버전을 고정한 소스와 대조한 예제이며, GPU에서 끝까지 실행되는지는 사용할 호스트에서 검증해야 합니다.

여기서 “로컬 평가”는 참가자가 평가 환경을 직접 실행한다는 뜻입니다. 개인 notebook이 아니라 GPU 서버에서 실행해도 로컬 평가라고 부릅니다. 같은 호스트에서 동작하더라도 다음 구성 요소들의 역할과 실패 원인은 구분해야 합니다.

| 실행 구성 요소 | 역할 | 확인할 수 있어야 하는 결과 |
|---|---|---|
| GPU 호스트의 모델 서버 | Gemma를 불러오고 모델 요청에 응답합니다. | 지정한 모델 이름과 정상적인 요청과 응답 |
| 로컬 평가기 프로세스 | agent package를 불러오고 과제를 준비하며 도구 호출을 처리합니다. | 과제별 시도 기록, 전체 trace, patch |
| 저장소 sandbox | 과제의 코드를 보관하고 허용된 명령을 실행합니다. | 파일 변경, 명령 출력, 자원 부족, 시간 초과 오류 |
| 별도의 검증용 sandbox | 과제 환경을 새로 준비하고 추출한 patch를 검사합니다. | 검증 로그와 해결/미해결 판정 |

구성 요소는 의존하는 순서대로 준비합니다. 특히 수정 전 코드와 reference patch를 검증하는 대조군 검사는 모델을 호출하지 않고도 실행할 수 있습니다.

| 실행 순서 | 다음으로 넘어가기 전에 확인할 결과 |
|---|---|
| 과제 데이터 다운로드 | 과제 목록, 저장소 snapshot, 의존성 파일이 있습니다. |
| 호스트 package 설치 | 버전을 고정한 harness API가 agent 설정을 읽습니다. |
| Sandbox 빌드와 대조군 검사 | 수정 전 코드와 reference patch의 검증 결과를 로그로 설명할 수 있습니다. |
| 모델 서버 기동 | 지정한 endpoint가 의도한 모델 이름으로 요청에 응답합니다. |
| agent로 과제 하나 실행 | Trace, 추출한 patch, 검증 결과, 소요 시간을 함께 보관합니다. |
{: .quick-summary }

모델 가중치, 과제 데이터, 대조군 검사 스크립트, 결과 로그는 개발용 자료입니다. 제출 폴더 밖에 두고, agent 실행에 필요한 설정과 자원만 package에 포함합니다.

### 10.1 데이터를 받고 버전 기록 남기기

접근이 제한된 파일을 내려받으려면 Kaggle에서 대회에 참가하고 규칙에 동의해야 합니다. [공식 Kaggle CLI][kaggle-cli]의 최신 인증 안내에 따라 CLI를 설정하되 인증 정보는 프로젝트와 제출 파일 밖에 보관합니다.

작업 목록과 안내서부터 내려받습니다.

```bash
mkdir -p data
kaggle competitions download gemma-4-developer-agent \
  -f tasks.jsonl -p data
kaggle competitions download gemma-4-developer-agent \
  -f HARNESS_README.md -p data
```

ZIP으로 받았다면 `data/`에 압축을 풉니다. 전체 로컬 평가에는 저장소 snapshot, wheel package, sandbox 파일도 필요합니다. 다운로드 크기는 약 22.42 GB이며 압축 해제와 컨테이너 빌드에도 추가 공간이 필요합니다. 전체 환경을 준비하려면 다음 명령을 사용합니다.

```bash
mkdir -p downloads
kaggle competitions download gemma-4-developer-agent -p downloads
python3 -m zipfile -e downloads/gemma-4-developer-agent.zip data
```

내려받은 압축 파일은 원본으로 보관합니다. 그래프 파일 문제를 조사하거나 복구할 때는 별도의 복사본에서 작업합니다.

압축을 푼 뒤에는 다음 구조로 정리합니다.

```text
data/
├── tasks.jsonl
├── snapshots/
├── graphs/
├── embeddings/
├── wheels/
├── docker/
└── sandbox/
```

README의 일부 경로는 `published/`로 시작합니다. 실제로 `tasks.jsonl`이 있는 디렉터리를 찾아 사용하면 됩니다. 여기서는 그 위치를 `data/`로 정했습니다.

참조 답안은 출력하지 않고 과제 목록만 확인합니다.

```python
import json
from collections import Counter
from pathlib import Path

tasks = [json.loads(line) for line in Path("data/tasks.jsonl").read_text().splitlines()
         if line.strip()]
print("Tasks:", len(tasks))
print("Repositories:", dict(Counter(t["repo"] for t in tasks)))
first = tasks[0]
print("Example identity:", first["instance_id"], first["repo"], first["base_commit"])
```

다운로드 날짜와 package 버전도 남겨 둡니다. prompt가 같더라도 harness나 의존 package가 달라지면 실행 결과가 바뀔 수 있습니다.

### 10.2 배포된 평가 package 설치하기
{: id="102-배포된-평가-패키지-설치하기" }

9월 25일에 확인한 [공식 wheelhouse][wheelhouse]의 주요 package는 다음 버전입니다.

| package | 버전 |
|---|---:|
| `swegemma` | 0.2.7 |
| `adk-submission` | 0.2.11 |
| `adk-eval-core` | 0.1.0 |
| `google-adk` | 1.36.1 |
| `vllm` | 0.19.1 |

배포된 harness에는 Python 3.12 이상이 필요합니다. 이는 harness를 실행하는 호스트의 조건입니다. 저장소 sandbox에서는 별도로 Python 3.13을 사용합니다.

호스트용 wheelhouse를 내려받아 압축을 풉니다. 확인한 버전의 크기는 약 880.83 MB입니다.

```bash
mkdir -p wheelhouse
kaggle datasets download metric/gemma-4-developer-agent-wheelhouse/21 \
  -p wheelhouse --unzip
sha256sum wheelhouse/*.whl > results/wheelhouse.sha256
```

끝의 `/21`은 9월 25일 아침(한국 시간)에 공개돼 있던 버전입니다. 버전을 생략하면 최신 파일을 받습니다.
10월 8일(UTC)에 나온 v29부터는 `swegemma`가 0.2.10으로 올라가 아래에서 지정한 0.2.7을 설치할 수 없습니다.
같은 0.2.7로 표시된 wheel도 여러 차례 다시 빌드됐으므로 파일별 hash를 함께 기록합니다.

GPU 호스트에 새 환경을 만들고 호환되는 의존 package를 설치합니다. 일부 wheel은 특정 Python ABI와 Linux 아키텍처에서만 동작하므로 다운로드한 파일을 모두 설치하지는 않습니다. 필요한 주최 측 package를 지정하면 설치 도구가 호환되는 의존 package를 선택합니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --find-links wheelhouse \
  swegemma==0.2.7 adk-submission==0.2.11 adk-eval-core==0.1.0 \
  google-adk==1.36.1 vllm==0.19.1
swegemma eval --help
```

`--find-links`는 내려받은 wheel을 설치 후보에 추가합니다. package 인덱스를 차단하는 옵션이 아니므로 처음 호스트를 설정할 때는 인터넷이 필요할 수 있습니다. 이는 평가 중 네트워크가 차단되는 저장소 환경과 별개입니다. 설치를 마치면 `python -m pip freeze`로 실제 버전을 출력해 실행 기록과 함께 보관합니다.

모델을 불러오기 전에 배포 package의 API로 디렉터리 구조와 루트 설정을 검사할 수 있습니다. 다음을 `check_agent.py`로 저장하고 `python check_agent.py`로 실행합니다.

```python
from pathlib import Path
from adk_submission import validate_directory
from adk_submission.schema import SandboxedAgentConfig
from adk_submission.yaml_loader import load_yaml
from swegemma.config import build_submission_limits
from swegemma.models import validate_single_declared_model

root = Path("agent").resolve()
limits, _ = build_submission_limits()
layout = validate_directory(root, limits)
SandboxedAgentConfig.model_validate(
    load_yaml(layout.config_path, layout.root_dir, limits=limits)
)
assert validate_single_declared_model(root) == "gemma-4-31b-it-qat-w4a16-ct"
print("Directory and root schema checks passed.")
```

이 설정 검사에는 호스트 의존 package가 필요하지만 모델을 호출하지는 않습니다. schema 오류는 이 단계에서 고칩니다. 이후 평가를 실행하면 agent와 도구의 실제 등록, 실행 여부까지 확인할 수 있습니다.

### 10.3 저장소 sandbox를 만들고 두 대조군 검증하기

`Dockerfile.public`은 빌드 context에 `imp.py`, `telnetlib.py`, `wheels/`가 있다고 가정합니다. 앞에서 받은 데이터의 해당 파일들을 배치하고 sandbox 이미지를 만듭니다.

```bash
mkdir -p sandbox-build/wheels
cp data/docker/Dockerfile.public sandbox-build/Dockerfile
cp data/docker/imp.py data/docker/telnetlib.py sandbox-build/
cp -R data/wheels/. sandbox-build/wheels/
docker build -t swebench-sandbox:latest sandbox-build
```

이미지를 빌드하는 동안에는 네트워크로 필요한 package를 준비합니다. 이후 평가용 Docker 작업에서는 네트워크를 차단하므로, agent가 문제를 풀면서 외부 package를 임의로 내려받아 설치할 수는 없습니다. 준비 단계와 평가 단계의 조건이 다르다는 점을 기억합니다.

호스트 package, 데이터, Docker 이미지가 준비되면 모델 서버 없이 verifier를 실행할 수 있습니다. 아래 두 대조군은 `swegemma 0.2.7`의 검증 경로를 사용하며 연습 과제와 명령 시간 제한도 동일합니다. 환경을 복원하고 채점하는 과정이 동작하는지 확인하는 단계입니다.

<details markdown="1">
<summary>따라 하기: 모델 추론 없이 수정 전 저장소와 reference patch 검증하기</summary>

수정 전 코드는 `--skip-agent-patch`를 지정해 검사합니다. 모델 실행을 건너뛰고 빈 agent patch를 검증 단계에 전달합니다.

```bash
swegemma eval \
  --tasks data/tasks.jsonl \
  --snapshots-dir data/snapshots \
  --submission-dir agent \
  --results-dir results/control-unchanged-001 \
  --sandbox docker \
  --image swebench-sandbox:latest \
  --task-id fastapi_11194 \
  --skip-agent-patch \
  --timeout-seconds 300 \
  --concurrency 1 \
  --display quiet
```

CLI에 제출 디렉터리를 넘기고 모델 레지스트리를 구성하기는 하지만 이 경로에서 추론 요청은 보내지 않습니다. 결함이 남아 있으므로 미해결 결과가 나와야 합니다.

reference patch를 검사하려면 다음을 `check_reference.py`로 저장합니다. 위치는 `agent/` 내부가 아니라 **그 옆**입니다. 배포된 verifier를 직접 호출하는 스크립트로, 정답 자료는 평가하는 쪽에서만 사용합니다.

```python
import asyncio
import json
import time
from pathlib import Path

from adk_submission import ModelRegistry
from swegemma.config import EvalConfig
from swegemma.deduplication import resolve_task_snapshot_paths
from swegemma.harness.verification import verify_task
from swegemma.models import load_tasks
from swegemma.results import append_task_result
from swegemma.sandbox import ContainerConfig, ContainerManager

task_id = "fastapi_11194"
cfg = EvalConfig(
    tasks_path=Path("data/tasks.jsonl"),
    snapshots_dir=Path("data/snapshots"),
    submission_dir=Path("agent"),  # Required field; no agent is run.
    results_dir=Path("results/control-reference-001"),
    models=ModelRegistry(),       # Empty: no inference is needed.
    timeout_seconds=300,
)
task = next(t for t in load_tasks(cfg.tasks_path)
            if t.instance_id == task_id)
assert task.patch.strip() and task.test_patch.strip()

snapshot, base_snapshot, snapshot_patch = resolve_task_snapshot_paths(
    cfg.snapshots_dir, task.instance_id, task.repo
)
assert snapshot.is_file()

sandbox = ContainerManager(ContainerConfig(
    image=cfg.image,
    timeout_seconds=cfg.harness.command_timeout_seconds,
))
try:
    result = asyncio.run(verify_task(
        sandbox, cfg, task, snapshot,
        base_snapshot_path=base_snapshot,
        patch_path=snapshot_patch,
        agent_patch=task.patch,
        start_time=time.perf_counter(),
    ))
    append_task_result(result, cfg.results_dir, running_results=[result])
    print(json.dumps({
        "control": "reference",
        "instance_id": result.instance_id,
        "resolved": result.resolved,
        "test_exit_code": result.test_exit_code,
        "error": result.error,
    }, indent=2))
finally:
    sandbox.close()
```

```bash
python check_reference.py
```

이 대조군에서는 `resolved: true`를 기대합니다. 어느 쪽이든 예상과 다르면 테스트 로그부터 읽어 보겠습니다. 300초는 첫 실행에 사용할 제한값이며, 이 시간이 부족해서 실패했을 수도 있습니다. 제한을 바꿨다면 두 대조군을 모두 같은 새 조건으로 다시 실행합니다. agent의 `max_time_minutes`로 verifier 전체의 실행 시간을 제한할 수는 없습니다.

예제는 버전을 고정한 package의 내부 검증 API를 사용합니다. harness를 업데이트했다면 함수 시그니처를 다시 확인해야 합니다. 이 검사로 확인하는 범위는 로컬 환경 복원과 verifier 실행이며, Kaggle 채점기 전체의 동작은 아닙니다. reference patch와 검사 스크립트는 제출 agent나 평가 prompt에 넣지 않습니다.

</details>

### 10.4 모델 서버 시작하기

agent는 API로 모델 서버에 메시지를 보내고 텍스트 응답이나 도구 호출 요청을 받습니다. [vLLM][vllm-code]의 OpenAI 호환 인터페이스는 요청 형식이 호환된다는 의미입니다. 모델의 제공사나 실행 위치를 정하는 말이 아닙니다. 여기서는 GPU 호스트의 endpoint에서 Gemma를 서빙합니다. 모델이 도구 사용을 요청하면 harness가 저장소 sandbox에서 실행하고 결과를 다음 호출에 전달합니다.

배포 CLI는 endpoint에 연결할 뿐, 모델을 내려받거나 서버를 시작해 주지는 않습니다. [공식 모델 페이지][model]에서 허용된 variation을 선택하고 접근 조건을 충족한 뒤 **Download**로 파일을 받습니다. `models/` 등에 압축을 풀고 `config.json`과 가중치가 함께 있는 디렉터리를 찾아 아래 명령에 넣습니다. 9월 25일에는 Version 2, `model.safetensors`를 포함해 23.3 GB로 표시돼 있었습니다. variation 이름과 다운로드한 버전을 함께 기록합니다.

다음은 호환되는 GPU 4대에서 사용할 서빙 명령의 기본형입니다. 모델 이름, parser, tensor 병렬도, context 길이는 대회 문서에 맞췄습니다.

```bash
# Replace this with the directory containing the permitted model's config and weights.
GEMMA_MODEL_DIR=/absolute/path/to/gemma-4-31b-it-qat-w4a16-ct

vllm serve "$GEMMA_MODEL_DIR" \
  --host 127.0.0.1 --port 8000 \
  --served-model-name gemma-4-31b-it-qat-w4a16-ct \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4
```

별도 터미널에서 실행하고 서버 기동이 끝날 때까지 기다립니다. 그다음 두 번째 터미널에서 GPU 호스트의 같은 프로젝트 디렉터리로 이동해 환경을 활성화합니다.

```bash
cd /absolute/path/to/gemma4-start
source .venv/bin/activate
curl --fail http://127.0.0.1:8000/v1/models
```

`cd`에는 앞에서 만든 프로젝트의 경로를 넣습니다. 응답에 `agent.yaml`과 같은 `gemma-4-31b-it-qat-w4a16-ct`가 있는지 확인합니다. 가중치를 불러오는 중이라면 아직 agent를 시작할 수 없습니다. 위 명령은 adapter 없는 baseline용이므로 나중에 LoRA를 쓰려면 서버에도 adapter를 등록해야 합니다.

### 10.5 제한값을 명시해서 작업 하나 실행하기

두 번째 터미널에서 프로젝트 위치와 활성화한 호스트 환경을 확인합니다. 연결할 endpoint도 직접 지정합니다. 모델 레지스트리는 `MODEL_PROXY_URL`을 우선 사용하고 `.env`도 읽습니다. 환경 변수로 원하는 주소를 지정하면 기존 설정 때문에 다른 서버에 연결되는 일을 피할 수 있습니다.

```bash
export MODEL_PROXY_URL=http://127.0.0.1:8000/v1
export MODEL_PROXY_API_KEY=EMPTY

swegemma eval \
  --tasks data/tasks.jsonl \
  --snapshots-dir data/snapshots \
  --submission-dir agent \
  --results-dir results/baseline-smoke-001 \
  --sandbox docker \
  --task-id fastapi_11194 \
  --timeout-seconds 300 \
  --max-tool-calls 40 \
  --max-time-minutes 3 \
  --max-turns 80 \
  --concurrency 1 \
  --display single
```

`fastapi_11194`는 공개 데이터 문서의 예제입니다. 내려받은 목록에 이 과제가 있는지 확인하고, 다른 과제를 사용할 때는 해당 `instance_id`로 바꿉니다. 로컬 CLI에는 Kaggle용 YAML과 동일한 제한값을 다시 적었습니다. 두 환경이 서로 다른 값으로 실행되지 않도록 맞춘 것입니다.

첫 실행에서는 적은 문제로 전체 과정이 이어지는지 살펴봅니다. agent를 불러올 수 있는지, 지정 모델이 실행 가능한 도구 호출을 내는지, 저장소 초기화와 patch 추출이 되는지, 최종 검증 결과를 받는지 확인합니다. 문제를 해결하지 못했더라도 전 과정을 실행하고 실패 원인을 조사할 수 있었다면 환경을 점검하는 smoke test로서는 의미가 있습니다.

<details markdown="1">
<summary>버전 확인: 로컬 평가기와 Kaggle 채점기의 차이</summary>

안내서의 기능이 공개 wheel에 모두 들어 있는 것은 아닙니다. 확인한 `swegemma 0.2.7` wheel에는 README에서 설명하는 Kaggle용 `swegemma.metric` module이 없습니다. 로컬 CLI는 개발용 평가기로, Kaggle 채점 연동 전체를 그대로 제공하지는 않습니다. 두 환경의 차이를 조사할 때는 사용한 버전과 제공 범위도 함께 기록합니다.

</details>

## 11. agent를 바꾸기 전에 결과부터 읽기
{: id="11-에이전트를-바꾸기-전에-결과부터-읽기" }

harness는 결과 폴더에 채점 결과, patch, 검증 로그, 실행 기록을 저장합니다. 안내서에는 `summary.json`, `task_results.jsonl`, `patches/`, `test_outputs/`, `traces/`가 나와 있습니다. 설치한 버전에서 실제로 생성된 파일부터 확인합니다. 그다음 문제 하나를 골라 최종 결과를 보고, patch와 실행 기록을 거슬러 읽으면 됩니다.

한 과제의 기록을 읽을 때는 다음 다섯 가지를 확인합니다.

1. **시작:** 의도한 모델과 저장소 환경이 정상적으로 시작됐나요?
2. **탐색:** 어떤 코드를 읽었으며 그 파일을 선택한 이유는 무엇인가요?
3. **수정:** patch에 issue가 요구한 변경이 들어 있나요?
4. **검증:** patch가 적용됐나요? 통과하거나 실패한 테스트는 무엇인가요?
5. **실행 비용:** 환경 준비와 agent 실행에 각각 얼마나 걸렸고 도구를 얼마나 사용했나요?

이 순서로 보면 환경 설정 때문에 실행이 실패한 경우를 모델의 문제 해결 실패와 구분하기 쉽습니다. 반대로 실행이 오류 없이 끝났더라도 patch가 맞는지는 검증 결과에서 따로 확인해야 합니다.

| 실행 중 발생한 문제 | 먼저 확인할 것 |
|---|---|
| 연결이 거부되거나 모델을 찾지 못합니다. | 서버 기동이 끝났는지, endpoint가 맞는지, 서빙하는 모델 이름이 일치하는지 확인합니다. |
| 저장소 준비에 실패합니다. | snapshot 경로, 오프라인 wheel, 이미지 빌드 context, 의존 package 로그를 확인합니다. |
| 도구 오류가 반복됩니다. | 도구에 넘긴 인자와 오류 후 agent의 대응을 살펴봅니다. |
| patch가 없습니다. | 수정이 파일에 저장됐는지, patch 추출이 성공했는지, 세션이 너무 일찍 끝났는지 확인합니다. |
| patch를 적용하지 못합니다. | 실제 diff와 patch 생성에 사용한 기준 저장소를 확인합니다. |
| patch는 적용됐지만 테스트에 실패합니다. | 수정 방향이 맞았는지, 빠뜨린 경우나 기존 기능을 망가뜨린 부분이 있는지 살펴봅니다. |
| 주어진 시간이나 호출 한도를 모두 씁니다. | 검색 범위, 같은 판단의 반복, 지나치게 긴 출력, 테스트 소요 시간을 살펴봅니다. |
{: .quick-summary }

문제별로 ID, 저장소, 해결 여부, 오류 종류를 기록합니다. 확인할 수 있는 환경 준비 시간, agent 실행 시간, token, 도구 사용량도 남깁니다. patch와 검증 로그 경로를 함께 연결해 두면 결과를 다시 조사하기 쉽습니다. 실패 기록도 보관해야 합니다. 다음에 무엇을 바꿔 볼지 결정할 때 성공한 사례만으로는 알 수 없는 내용이 담겨 있습니다.

모델 요청 처리, 작업 환경 준비, patch 추출, 검증까지 끝났고 결과와 소요 시간을 남겼다면 smoke test를 마친 것입니다. 해결한 문제가 0개여도 이 단계의 목적은 달성할 수 있습니다. 우선 비교 실험을 끝까지 실행하고 결과를 조사할 수 있는지 확인하는 단계이기 때문입니다. 중간에 실행조차 되지 않은 부분이 있다면 prompt의 성능을 비교하기 전에 그 문제부터 고쳐야 합니다.

### 11.1 실행 기록에서 다음 실험의 단서 찾기

0을 기본값으로 잘못 바꾸던 가상의 issue로 돌아가 보겠습니다. agent가 `limit`을 검색해 `routes.py`를 읽고 0에 대한 예외 처리를 추가했습니다. 값 5로만 테스트한 뒤 제출했고 최종 검증에서는 실패했습니다. 이 기록에서 두 가지를 확인할 수 있습니다. 입력값이 공통 함수로 전달되는 경로를 읽지 않았고, 선택한 테스트로는 0을 처리하는 버그를 확인할 수 없었습니다. “모델이 Python을 못한다”는 평가보다 이렇게 놓친 코드와 검사를 적어 두는 편이 다음 실험을 정하는 데 도움이 됩니다.

새 prompt에는 호출부를 수정하기 전에 문제가 생기는 입력을 확인하고 공통 구현까지 읽도록 지시해 볼 수 있습니다. 다른 issue에서도 도움이 되는지는 다시 실행해 봐야 합니다. 그 지시 덕분에 새로 푼 문제뿐 아니라 코드를 더 읽다가 시간이 부족해진 문제도 함께 조사합니다.

다른 실패를 생각해 보겠습니다. 이번에는 `normalize_limit`을 찾고 수정 방향도 맞게 정했습니다. 그런데 파일에 없는 문자열을 바꾸라고 요청해 편집 도구가 실패했습니다. agent는 오류를 무시하고 원래 코드를 실행한 뒤 빈 diff를 제출했습니다. 이 경우에는 분야 지식을 더 학습시키기 전에 편집 오류에 대응하는 방식을 바꿔 볼 만합니다. 요청을 작은 범위로 나누고, 실패하면 파일을 다시 확인하도록 했을 때 실제로 저장하지 않은 수정을 완료했다고 여기는 일이 줄어드는지 비교합니다.

탐색과 수정은 타당했는데 전체 테스트를 돌리다 시간이 끝날 수도 있습니다. 이때는 테스트 선택과 시간 배분을 조사해야 합니다. 세 사례 모두 최종 결과는 “미해결”이지만 고쳐 볼 부분은 다릅니다. 첫 평가를 정리할 때 총 해결 건수와 함께 이런 실패 유형별 사례를 남겨 두면 좋습니다.

## 12. baseline과 비교할 실험 설계
{: id="12-baseline과-무엇을-비교할까" }

새 버전이 baseline보다 더 많은 문제를 풀었다고 해 봅시다. 두 버전을 서로 다른 저장소에서 평가했다면 새 버전에 쉬운 문제가 더 많이 배정됐을 뿐일 수도 있습니다. 그래서 같은 문제를 주고 실행 환경과 제한도 맞춥니다.

둘 다 풀었거나 둘 다 못 푼 문제는 두 버전의 해결률 차이에 기여하지 않습니다. 새 버전만 풀어낸 문제 수에서 baseline만 풀어낸 문제 수를 빼고, 그 차이를 전체 문제 수 $M$으로 나누면 됩니다.

$$
\Delta=\frac{1}{M}\sum_{i=1}^{M}
\left(r_i^{\mathrm{candidate}}-r_i^{\mathrm{baseline}}\right).
$$

전체 해결률과 함께 문제별 결과도 남겨야 합니다. 새 버전이 두 문제를 더 풀고 기존에 풀던 두 문제를 놓쳤다면 점수는 같아도 실패 양상은 달라진 것입니다. 실행 시간도 비교합니다. 로컬 해결률이 높아져도 Kaggle의 전체 시간 제한을 넘으면 제출에 사용할 수 없습니다.

두 agent에게 같은 문제 12개를 주고 다음 결과를 얻었다고 가정하겠습니다.

| 같은 문제에서 얻은 결과 | 문제 수 | 비교에 반영되는 차이 |
|---|---:|---|
| 두 agent 모두 해결 | 2 | 차이 없음 |
| baseline만 해결 | 2 | 새 버전에서 놓친 문제 두 개, $L=2$ |
| 새 버전만 해결 | 3 | 새로 해결한 문제 세 개, $G=3$ |
| 두 agent 모두 미해결 | 5 | 차이 없음 |

새 버전만 푼 문제를 $G$, baseline만 푼 문제를 $L$이라고 합시다. 두 버전이 모두 풀었거나 모두 실패한 문제에서는 차이가 0이므로 다음과 같이 계산할 수 있습니다.

$$
\Delta=\frac{G-L}{M}=\frac{3-2}{12}
\approx0.0833.
$$

baseline은 네 문제, 새 버전은 다섯 문제를 풀었습니다. 해결률은 각각 33.3%와 41.7%이고, 반올림 전 값으로 계산한 차이는 약 **8.33%p(퍼센트포인트)**입니다. 순증가분은 한 문제지만 다시 읽어야 할 기록은 다섯 문제에 걸쳐 있습니다. 새로 푼 세 문제와 이전에 풀었지만 이번에는 놓친 두 문제입니다.

테스트를 더 철저히 하라는 지시 덕분에 세 문제를 해결했지만 다른 두 문제에서는 테스트에 시간을 쓰다 종료됐을 수도 있습니다. 그렇다면 다음 실험에서는 언제 어떤 검사를 할지 조정해 볼 수 있습니다. 새 prompt가 모든 문제에서 더 낫다고 결론 내릴 상황은 아닙니다. 실제 비교에서는 같은 평가 목록(manifest)을 사용하고 실패한 시도까지 집계해야 합니다. 실패한 문제를 빼면 해결률의 분모가 달라집니다.

<figure class="gemma-functional-figure">
<div class="gemma-figure-wide">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig5-paired-outcomes.png" alt="같은 문제를 두 agent가 푼 가상의 결과: 둘 다 성공 2개, baseline만 성공 2개, 새 버전만 성공 3개, 둘 다 실패 5개. 전체 12개 중 각각 4개와 5개를 해결했습니다." width="2000" height="1200" loading="lazy">
</div>
<div class="gemma-figure-narrow">
<img src="{{ site.baseurl }}/assets/img/posts/gemma-4-series/part1-fig5-paired-outcomes-mobile.png" alt="같은 문제를 두 agent가 푼 가상의 결과: 둘 다 성공 2개, baseline만 성공 2개, 새 버전만 성공 3개, 둘 다 실패 5개. 전체 12개 중 각각 4개와 5개를 해결했습니다." width="919" height="1460" loading="lazy">
</div>
<figcaption markdown="1">

그림 5. 해결 건수는 하나 늘었지만 결과가 바뀐 문제는 다섯 개입니다. 파란 칸은 새 버전만 성공한 세 문제, 갈색 계열의 칸은 baseline만 성공한 두 문제입니다. 두 색의 칸을 모두 살펴봐야 어떤 유형의 문제에서 성능이 달라졌는지 알 수 있습니다.

</figcaption>
</figure>

우선 준비한 평가 집합에서 확인할 수 있는 질문을 고릅니다.

| 비교할 두 설정 | 확인하려는 내용 |
|---|---|
| 기본 prompt / 문제 재현 절차를 더 구체적으로 적은 prompt | 재현에 시간을 더 쓰는 만큼 최종 수정의 성공률이 높아지나요? |
| 작업 공간 도구만 사용 / 그래프 도구도 함께 사용 | 그래프가 불완전한 경우까지 포함해, 인덱스를 이용하면 필요한 코드를 더 빨리 찾나요? |
| thinking 모드 끄기 / 켜기 - 실제 요청도 확인 | 출력 잘림과 실행 시간을 고려해도 thinking 모드를 켰을 때 더 많은 과제를 해결하나요? |
| agent 하나 / 읽기 전용 조사 agent 추가 | 추가 추론 비용을 들이는 만큼 관련 코드를 더 잘 찾나요? |
| adapter 없음 / 학습한 LoRA 사용 | 같은 실행 시간 한도에서 holdout 과제를 더 많이 해결하나요? |

소수의 문제로 설정과 실행을 확인한 뒤 더 넓은 고정 평가 집합에서 비교합니다. 최종 로컬 holdout은 prompt 선택이나 학습에 사용하지 않습니다. sampling에 따른 변동으로 결론이 달라질 수 있다면 반복 실행도 필요합니다. 한 번 성공한 것만으로 전반적인 성능이 좋아졌다고 판단하기는 어렵습니다.

**Ablation**은 구성 요소 하나를 빼거나 바꿔서 그 효과를 확인하는 실험입니다. 예를 들어 prompt, base model, 과제 목록, 실행 제한을 고정하고 그래프 도구만 켜면 그래프의 효과를 비교할 수 있습니다. 비교하기 전에 과제별로 graph와 embedding 파일의 크기와 trace에 기록된 도구 목록을 확인합니다. 그래프를 쓰기로 한 조건에서 실제로 도구를 쓸 수 있었는지 알아야 합니다. 여러 조건을 한꺼번에 바꾸면 점수가 올라도 어떤 변경 때문인지 알기 어렵습니다. 실행 제한을 바꾸는 것이 실험 목적이라면 그 차이를 명시하고 해결률과 소요 시간의 trade-off를 함께 보고합니다.

{% include interactive/article-lab.html id="gemma-paired" %}

### 12.1 편집에 실패한 원인을 바탕으로 다음 실험 정하기
{: id="121-편집-실패를-보고-다음-실험을-정하는-과정" }

앞 절에서 가정한 편집 실패 사례를 다시 보겠습니다. 모델이 `normalize_limit`을 찾았지만 실제 파일과 다른 문자열로 편집을 요청했고, 도구가 실패를 알렸는데도 수정이 끝난 것처럼 진행했습니다. 이 상황만으로 코딩 지식이 부족하다고 결론 내릴 수는 없습니다. 대신 편집 실패 후에 할 일을 명확히 알려 주는 실험을 생각해 볼 수 있습니다. 저장되지 않은 수정을 전제로 작업을 계속하는 일이 줄어들 것이라는 가설입니다.

예를 들어 `agent/prompts/system.md`에 다음 지시만 추가합니다.

> 편집 도구가 실패하면 수정하려던 부분을 다시 읽습니다. 현재 파일에 맞춰 작은 범위부터 고치고, 변경이 저장됐는지 확인한 뒤 테스트합니다.

Base model, 도구, 과제 목록, 환경, sampling 설정, 시간 제한은 그대로 둡니다. 바꾸는 것은 prompt에 추가한 지시입니다. 편집 실패 뒤의 행동이 실제로 달라지는지는 실행 기록으로 확인합니다. 지시를 적었다는 사실만으로 복구에 성공했다고 볼 수는 없습니다.

먼저 편집 실패 뒤에 파일을 다시 읽었는지와 의도한 수정이 저장됐는지 확인합니다. 이어 완성한 patch가 검증을 통과했는지, 얼마나 걸렸는지를 봅니다. 편집 도구의 오류에 잘 대응해도 버그 자체를 잘못 이해했을 수 있습니다. 파일을 다시 읽었다는 기록은 지시를 따랐다는 근거이지 성능이 좋아졌다는 근거는 아닙니다. 오류 대응 과정과 최종 결과를 함께 봐야 합니다.

이렇게 바꾼 뒤 **앞서 가정한 12개 문제의 결과**가 나왔다고 해 보겠습니다. 새로 푼 세 문제에서는 편집 오류를 바로잡았지만, 놓친 두 문제에서는 파일을 다시 읽다가 시간이 다 됐다면 어떨까요? 오류를 복구하는 데는 도움이 됐지만 재시도에 너무 오래 매달리게 했을 수 있습니다. 다음에는 재시도 횟수를 제한해 비교해 볼 만합니다.

반대로 새로 성공한 기록에 기대했던 오류 복구 과정이 없다면 성공 원인을 더 조사해야 합니다. 두 버전의 환경 준비 조건이 달랐다면 우선 같은 조건으로 비교할 필요가 있습니다. 점수 변화가 같더라도 기록에서 확인한 내용에 따라 다음 실험은 달라집니다.

개발용 문제에서 가능성을 확인한 뒤에는 이 방법을 고안할 때 참고하지 않은 문제에서도 평가합니다. 개발 결과만으로 비공개 평가 성능을 알 수는 없습니다. **편집 실패에 대응하는 방식을 바꾸면 시간이 더 들더라도 검증을 통과하는 patch가 늘어날까요?** 그래프 도구, 추가 agent, 학습한 adapter도 같은 방식으로 비교할 수 있습니다.

### 12.2 같은 코드를 공유하는 문제끼리 묶어 데이터 나누기
{: id="122-같은-코드를-공유하는-문제는-묶어서-나누기" }

서로 다른 issue가 같은 저장소 snapshot을 사용하기도 합니다. 내려받은 과제 파일에는 `(repo, base_commit)` 조합이 127개 있습니다. `rich_3882`와 `rich_3894`, 그리고 `requests_6589`와 `requests_6629`는 각각 같은 그룹입니다. 행을 무작위로 나누면 밀접하게 연결된 코드가 개발용과 평가용에 동시에 들어갈 수 있습니다. 같은 snapshot의 문제는 한쪽에 함께 배정합니다. 내용이 비슷한 다른 issue도 독립적인 평가 사례로 봐도 되는지 살펴봐야 합니다.

저장소 하나를 통째로 holdout으로 남기면 다른 프로젝트에서도 방법이 통하는지 확인할 수 있습니다. 비공개 평가가 공개 개발 데이터와 다른 저장소를 사용한다는 점에서 시도할 만합니다. 다만 HTTPX는 문제가 하나뿐입니다. 그 결과는 개별 사례로 참고할 수 있지만 HTTPX 전반의 성능을 추정하기에는 부족합니다. 네 저장소의 해결률을 같은 비중으로 평균 내기보다 각 비율 옆에 평가한 문제 수도 적어 둡니다.

전체 해결률로는 선택한 목록에서 몇 문제를 풀었는지 확인하고, 저장소별 결과로는 개선이 특정 프로젝트에 몰려 있는지 확인합니다. 이렇게 나누어 살펴도 공개 데이터와 비공개 평가 대상이 다르다는 한계까지 없어지는 것은 아닙니다.

## 13. agent의 성능을 높이는 방법
{: id="13-무엇을-바꾸면-좋아질까" }

baseline을 실행하고 나면 바꿔 볼 부분이 여럿 보일 것입니다. 기능을 많이 추가하는 것보다 현재 실패를 줄이거나 해결 시간을 단축할 수 있는 변경부터 고르면 됩니다.

**관련 코드 찾기.** issue의 용어, API 이름, 관련 테스트, stack trace에서 검색을 시작합니다. 인덱스에 있는 symbol을 찾으면 그래프를 따라가고, 없으면 소스 검색을 이어 갑니다. 얼마나 많이 검색했는지보다 필요한 코드를 찾았는지, 그 코드가 올바른 수정에 도움이 됐는지를 확인합니다.

**도구 사용.** module 전체를 다시 쓰기보다 필요한 부분을 짧게 수정하면 출력이 중간에 잘릴 위험을 줄일 수 있습니다. 명령이 실패했다면 오류에 맞춰 다음 시도를 바꿉니다. 편집 후에는 파일이나 diff를 읽어 실제로 저장된 내용을 확인해야 합니다.

**테스트와 종료.** 의심하는 원인이 맞는지 가려낼 수 있는 검사를 고릅니다. 코드를 바꾸지도 않고 이미 통과한 테스트를 반복해 봐야 새로 알 수 있는 것은 적습니다. 수정과 관련 동작을 확인했다면 정리할 시간을 남겨 두고 `submit_patch()`를 호출합니다. harness가 마지막 patch를 회수할 수도 있지만, agent가 명시적으로 완료하면 기록에서 작업을 마친 시점을 확인하기 쉽습니다.

### 13.1 반복해서 쓸 작업 순서를 skill로 만들기

파일 읽기와 명령 실행이 도구라면, **skill**에는 이런 도구로 어떤 작업을 언제, 어떤 순서로 할지 적습니다. 참고 자료나 보조 스크립트도 함께 둘 수 있습니다. 저장소 탐색 skill이라면 package metadata를 읽고, 외부에서 호출하는 entry point를 찾아 호출 경로를 정리하는 순서를 담을 수 있습니다. symbol 목록을 뽑는 짧은 스크립트도 도움이 될 수 있습니다.

대회에서는 skill 하나를 폴더 하나로 구성합니다. `SKILL.md`에 `name: repo_navigation` 같은 YAML front matter를 쓰고, agent 설정에서 그 폴더를 지정합니다. 참고 자료는 skill 인터페이스로 읽으며, 허용된 스크립트는 `run_skill_script`로 해당 과제의 sandbox에서 실행합니다. 일반 명령과 같은 작업 공간, 시간, 자원을 사용합니다. harness 호스트에서 임의의 Python을 실행할 수 있게 되는 것은 아닙니다. [Skill 규격][data]

보조 스크립트의 허용 확장자는 `.py`입니다. 대회 개요에 shell 실행이 언급돼 있어도 제출 ZIP의 허용 목록에는 `.sh`가 없습니다. 첫 skill은 지원되는 Python 스크립트로 만들고 package 규격을 확인하는 편이 좋습니다. 실행 기록에서 반복할 필요가 있는 절차를 찾았을 때 추가하고, 모델이 실제로 사용했는지도 확인합니다.

### 13.2 두 번째 agent의 역할 정하기
{: id="132-두-번째-에이전트에는-구체적인-역할이-필요하다" }

대회 설정으로 agent를 순차, 병렬, 반복 실행할 수 있으며, 다른 agent를 도구처럼 부르는 `AgentTool`도 지원합니다. 처음 역할을 나눈다면 두 번째 agent에 읽기 전용 조사를 맡겨 볼 만합니다. 관련 파일과 호출 경로를 찾아 코드를 수정할 agent에게 짧게 전달하는 역할입니다.

주최 측 `sample_submission`에는 `skip_summarization: true`를 사용한 `AgentTool` 예제가 있습니다. `AgentTool`은 하위 agent를 별도 session에서 실행합니다. 조사 과정에서 주고받은 대화는 이 옵션과 관계없이 주 agent의 대화 이력에 쌓이지 않습니다. 도구는 마지막 응답을 돌려주고, 공유 상태의 변경 사항은 별도로 전달할 수 있습니다.

`skip_summarization: true`로 설정하면 도구 결과를 받은 뒤 주 모델을 다시 호출하지 않습니다. 표준 ADK 1.36.1에서는 이 결과를 최종 응답으로 처리해 주 agent의 실행이 여기서 끝날 수 있습니다. 조사 결과를 읽고 코드를 고치게 하려면 우선 `skip_summarization: false`를 명시하고, 실제로 편집까지 이어지는지 trace에서 확인합니다.

다만 조사를 맡기면 모델 호출이 늘고 조사 담당 agent도 문제를 오해할 수 있습니다. 조사에 필요한 도구와 대회에서 지정한 같은 모델을 사용하게 한 뒤, agent 하나로 실행한 결과와 비교합니다. 더 많은 역할을 나눌지는 그 결과를 보고 정하면 됩니다.

한 문제 안에서 `ParallelAgent`로 작업을 나누는 것과 여러 benchmark 문제를 동시에 푸는 것은 다릅니다. 비공개 과제는 순차 평가한다는 주최 측 설명이 여전히 적용됩니다.

### 13.3 LoRA로 학습할 행동 고르기
{: id="133-lora로-무엇을-학습시킬까" }

LoRA는 low-rank adaptation의 약자입니다. 선택한 가중치 행렬의 변화량을 적은 수의 parameter로 표현해 학습하는 방법입니다. 행이 $d_{\mathrm{out}}$개, 열이 $d_{\mathrm{in}}$개인 행렬 $W$를 생각해 보겠습니다. 기존 $W$는 고정하고, 각 원소의 변화량을 모두 별도로 학습하는 대신 한쪽 차원이 작은 두 행렬을 학습합니다.

$$
\begin{aligned}
W'&=W+\gamma BA,\\
B&\in\mathbb{R}^{d_{\mathrm{out}}\times r},\qquad
A\in\mathbb{R}^{r\times d_{\mathrm{in}}}.
\end{aligned}
$$

두 행렬에서 곱셈이 이루어지는 공통 차원 $r$이 **rank 설정값**입니다. 곱한 결과의 크기는 $W$와 같고 rank는 최대 $r$입니다. 계수 $\gamma$로 변화량의 크기를 조절하며 일반적인 LoRA에서는 흔히 $\gamma=\alpha/r$을 사용합니다. 이렇게 학습할 때는 원래 $W$를 유지하고 $A$와 $B$만 학습합니다. [LoRA 원 논문][lora-paper]

학습할 parameter 수는 각 행렬의 원소 수로 비교할 수 있습니다.

$$
\begin{aligned}
N_{\mathrm{full}}&=d_{\mathrm{out}}d_{\mathrm{in}},\\
N_{\mathrm{LoRA}}&=r(d_{\mathrm{out}}+d_{\mathrm{in}}),\\
\frac{N_{\mathrm{LoRA}}}{N_{\mathrm{full}}}
&=r\left(\frac{1}{d_{\mathrm{out}}}+\frac{1}{d_{\mathrm{in}}}\right).
\end{aligned}
$$

**가상의 예**로 $4096\times4096$ 행렬에 $r=16$을 적용하면 다음과 같습니다.

| 학습할 대상 | 행렬 크기 또는 계산식 | 학습할 parameter 수 |
|---|---|---:|
| 행렬 전체의 변화량 | $4096\times4096$ | 16,777,216 |
| LoRA 행렬 $A$ | $16\times4096$ | 65,536 |
| LoRA 행렬 $B$ | $4096\times16$ | 65,536 |
| 두 LoRA 행렬의 합계 | $16(4096+4096)$ | **131,072**, 전체 행렬을 학습할 때의 약 **0.78%** |

이는 행렬 하나의 parameter 수를 계산한 예시입니다. Gemma adapter의 파일 크기나 GPU 메모리 추정값은 아닙니다. 실제 자원 사용량은 적용할 layer, 저장 정밀도, metadata, activation, optimizer state 등에 따라 달라집니다. adapter 파일에는 base model 전체가 아니라 학습한 변화량을 저장합니다. 이 대회에서 adapter는 선택 사항이며, 같은 base model을 공유하는 여러 agent가 각각 다른 adapter를 사용할 수도 있습니다.

문서상 서버에 동시에 올릴 수 있는 LoRA는 최대 8개이고 rank는 최대 128입니다. 모든 adapter를 포함한 제출물의 압축 해제 크기는 3 GiB 미만이어야 합니다. 폴더에는 `adapter_config.json`과 `adapter_model.safetensors`를 넣고, agent 설정의 `adapter` 필드에서 사용할 폴더를 지정합니다. [adapter 규격][data]

학습에는 목표 행동과 feedback이 필요합니다. Supervised fine-tuning으로는 검증된 조사, 도구 호출, 편집 과정을 보여 줄 수 있습니다. Reinforcement learning은 실행 결과를 reward로 쓸 수 있지만, trajectory를 생성하고 검증하는 비용이 듭니다. 짧은 실행에 무조건 보상을 주면 일찍 포기하도록 학습될 수 있고, 잘못된 검증 결과를 쓰면 잘못된 행동을 강화할 수 있습니다. 따라서 최적화 방법만큼 평가기와 학습 예제도 중요합니다.

LoRA, supervised fine-tuning, reinforcement learning은 서로 다른 선택을 설명하므로 함께 사용할 수 있습니다.

| 선택 | 정해야 하는 내용 |
|---|---|
| LoRA | Base weights는 고정하고 어떤 작은 가중치 변화량을 학습할 것인가요? |
| Supervised fine-tuning(SFT) | 어떤 응답이나 행동을 정답 예시로 보여 줄 것인가요? |
| Reinforcement learning(RL) | 어떤 결과에 reward를 주고, 이를 얻도록 행동을 어떻게 학습시킬 것인가요? |
{: .quick-summary }

예를 들어 검증된 오류 복구 사례를 SFT로 학습해 LoRA adapter를 만들 수 있습니다. LoRA는 가중치를 바꾸는 형태를, supervised objective는 무엇을 보고 학습할지를 정합니다. [LoRA 원 논문][lora-paper]

SFT 예제는 모델이 본 상황과 그때 취할 행동을 짝지어 구성할 수 있습니다. 여기서 상황에는 issue, 읽은 코드, 도구 출력 등이 포함됩니다. 명령이 “file not found”를 반환했을 때 성공한 것처럼 넘어가는 대신 폴더를 확인하는 과정을 보여 주는 식입니다. “항상 검증하라”는 문장을 반복시키기보다 언제 무엇을 확인할지 구체적인 예로 가르칠 수 있습니다.

어떤 trajectory를 모으느냐에 따라 배울 수 있는 내용도 달라집니다. 모든 예제가 정답 파일을 찾은 상태에서 시작하면 파일을 찾는 방법은 배우기 어렵습니다. 오류 없이 성공한 예제만 있으면 도구 실패에 대응할 기회가 적습니다. 길고 반복적인 기록이 많으면 시간이 오래 걸리는 절차를 따라 할 수도 있습니다. 수천 개를 모으기 전에 어떤 반복 실패부터 줄일지 정해야 합니다.

관련 연구로 *Training Software Engineering Agents and Verifiers with SWE-Gym*(2024년 preprint, ICML 2025)을 참고할 수 있습니다. 실행 가능한 저장소 과제를 마련하고 그 환경에서 얻은 trajectory로 agent와 verifier를 학습합니다. 명령과 편집이 제대로 실행됐는지, 최종 patch가 올바른지 확인할 수 있는 환경이 왜 필요한지 보여 줍니다. 데이터를 모으기 전에 [논문][swegym-paper]과 [GitHub][swegym-code]를 읽어 보면 도움이 됩니다. 다만 모델과 과제 분포가 다르므로 해당 연구의 개선 폭을 Gemma에서도 그대로 기대할 수는 없습니다. 공개된 데이터라도 평가 과제와 겹치는지, 이용 조건에 맞는지 확인한 뒤 사용해야 합니다.

RL에서는 여러 번 검색하고 수정한 뒤에야 성공 여부가 드러나는 점도 어렵습니다. 그중 어느 선택이 도움이 됐고 어느 작업이 시간만 썼는지 구별해야 합니다. 이를 **credit-assignment problem**이라고 합니다. 중간 보상을 잘못 정하면 원하지 않는 행동을 학습할 수 있습니다. 빨리 끝낼수록 유리하게 만들면 일찍 포기할 수 있고, 테스트 프로세스의 정상 종료만 보상 기준으로 삼으면 유용한 테스트를 하나도 실행하지 않고도 보상을 받을 수 있습니다.

작은 학습 실험도 verifier 확인과 구체적인 실패 가설에서 시작해야 합니다. 예를 들어 검증된 오류 복구 사례를 조금 학습한 뒤, 개발에 사용하지 않은 issue에서 잘못된 편집 요청을 반복하는 일이 줄었는지 봅니다. 최종 해결률과 시간도 함께 확인합니다. **training loss**가 낮아졌다는 것은 학습 목표에 더 잘 맞췄다는 뜻이며, 새로운 issue를 더 잘 푸는지는 별도로 측정해야 합니다.

reference patch에는 최종 변경만 남아 있습니다. 어떤 파일을 읽고 어떤 도구를 사용해 그 답에 도달했는지는 알 수 없습니다. trajectory로 학습하려면 작업 과정을 실제로 실행해 기록하고 마지막 patch도 검증해야 합니다. 수집한 자료의 내용을 조사할 수 있도록 성공한 시도와 실패한 시도를 모두 보관합니다.

Adapter rank, 학습 데이터, 최적화 방법은 baseline에서 반복되는 실패를 보고 정합니다. adapter 형식이 맞고 학습이 끝났다는 것은 중간 결과입니다. 개발에 쓰지 않은 issue의 patch 해결률과 실행 시간으로 효과를 확인해야 합니다.

### 13.4 외부 teacher 사용에 관해 확인할 규정
{: id="134-외부-teacher-사용-여부는-아직-확인이-필요하다" }

[대회 규칙][rules]은 접근성 등 정해진 조건을 충족하는 외부 데이터를 허용합니다. 한편 [관련 논의][distillation-discussion]에는 proprietary API 모델로 만든 patch와 trajectory를 distillation에 써도 되는지에 대한 질문이 올라와 있습니다. API 이용약관과 수상자의 공개 의무가 충돌하지 않는지도 질문에 포함돼 있습니다. 9월 25일에 확인한 주최 측 답변에서는 아직 답을 준비 중이었습니다.

외부 teacher를 사용할 계획이라면 주최 측 답변과 데이터, API 이용 조건을 확인하고, 이후 무엇을 공개할 수 있을지 정한 뒤 데이터 제작에 투자하는 편이 좋습니다. 답변을 기다리는 동안에도 adapter 없는 agent를 만들고 평가하는 작업은 진행할 수 있습니다.

## 14. 대회 초반 조건에서 생각해 볼 연구 방향

9월 25일의 대회 조건에서 생각해 볼 연구 방향은 세 가지입니다. 작업 절차의 실패를 줄이는 방법, 반복해서 부족한 능력을 학습시키는 방법, 익숙하지 않은 저장소에서도 성능을 유지하는 방법입니다. 지정 모델, 실행으로 채점하는 과제, 적은 개발 데이터, 전체 시간 제한을 고려한 조건부 예상입니다.

### 14.1 모델보다 도구 사용과 작업 순서가 문제인 경우

모델에 필요한 능력이 있어도 관련 코드를 놓치거나 편집에 실패하거나 같은 검색을 반복하다 시간을 다 쓸 수 있습니다. 이런 실패가 많다면 가중치를 바꾸기 전에 도구와 작업 순서를 다듬는 것만으로 더 많은 문제를 풀 수 있습니다. 복잡한 구성보다 필요한 코드와 실행 결과를 잘 전달하고 검증까지 마칠 수 있는 구성이 유리할 수 있습니다.

같은 문제를 푼 두 버전의 기록을 보면 이 예상이 맞는지 확인할 수 있습니다. 필요한 코드를 더 자주 찾았는지, 이전에 중단했던 수정을 끝냈는지 조사합니다. 실행이 빨라진 것에 더해 여러 종류의 문제를 새로 풀었다면 더 설득력 있는 결과입니다. 반대로 빨라졌어도 같은 요구사항을 계속 오해한다면 작업 순서 외의 개선이 필요할 수 있습니다.

Adapter 없는 baseline도 개선하며 비교 대상으로 유지할 필요가 있습니다. 추가 학습의 효과는 처음 쓴 prompt가 아니라 학습 없이 개선한 가장 좋은 버전과 비교합니다. 인터페이스와 단순한 agent에 관한 연구는 이 방향을 뒷받침하지만, Gemma에서 어디까지 좋아질지는 직접 측정해야 합니다.

### 14.2 도구는 잘 쓰는데 특정 문제를 계속 틀리는 경우

필요한 코드도 찾고 도구도 정상적으로 사용하지만 판단을 반복해서 틀릴 수 있습니다. 비동기 코드의 실행 순서를 오해하거나, API contract를 지키지 못하거나, 수정에 실패한 뒤 다른 방법을 찾지 못하는 경우입니다. 지시를 다른 말로 반복하는 것만으로는 더 좋아지지 않을 수 있습니다.

이때는 틀리는 부분을 학습 예제로 만들어 볼 만합니다. 학습 결과를 제출 형식으로 묶고 실제 평가 환경에서 새로운 issue를 풀게 합니다. training loss가 낮아졌거나 설명이 매끄러워졌거나 adapter 로드에 성공한 것만으로는 충분하지 않습니다. 정답 위치와 reference patch 없이도 개선이 유지돼야 합니다.

어려운 부분의 분석만 맡을 agent를 따로 두는 방법도 있습니다. 그 부분에 필요한 context를 모아 주면 도움이 될 수 있지만, 같은 오해를 반복하면서 호출만 늘릴 수도 있습니다. 추가 시간과 추론 자원을 감안해 이득인지 비교해야 합니다. agent를 늘려도 전체 시간 제한은 같기 때문입니다.

### 14.3 로컬에서는 좋아졌지만 낯선 문제에서 실패하는 경우

prompt나 학습으로 로컬 점수가 실제로 올라도 익숙한 저장소에서만 잘하는 것일 수 있습니다. 비공개 과제의 코드 작성 방식이 다르면 같은 요령이 통하지 않을 수 있습니다. Public 점수의 작은 차이를 보고 선택한 설정이 Private에서는 불리할 가능성도 있습니다.

새로 푼 문제가 개발 데이터에서 비중이 큰 저장소에 몰려 있거나 저장소 holdout에서 성능이 떨어지면 더 조사해야 합니다. 반복해서 실험한 문제와 설정을 고르기 전에 남겨 둔 문제 사이에 차이가 큰지도 봅니다. 어느 검사도 비공개 평가를 그대로 대체하지는 못합니다. 그래도 이런 징후가 있다면 구조를 더 복잡하게 만들기 전에 다양한 문제에서 확인하는 편이 낫습니다.

최종 버전은 측정한 해결률, 낯선 문제의 결과, 전체 실행 시간을 함께 보고 고릅니다. 문제를 더 많이 풀더라도 12시간을 넘으면 사용할 수 없습니다. 반대로 빨리 끝난다고 항상 유리한 것은 아닙니다. 조금만 더 진행하면 해결할 가능성이 있는 수정까지 매번 중단하고 있을 수 있습니다.

### 14.4 주최 측 답변과 데이터 변경도 확인하기

대회 초반에는 실행 시간에 대한 설명, 그래프 문제 조사, 외부 모델을 이용한 distillation 허용 여부를 계속 확인할 필요가 있습니다. timeout 처리가 바뀌면 미완료 과제의 점수도 달라질 수 있습니다. 데이터가 갱신되면 가능한 그래프 실험이 달라지고, teacher 관련 답변에 따라 학습에 쓸 수 있는 trajectory도 달라질 수 있습니다. [실행 시간 논의][runtime-discussion] / [그래프 관련 논의][graph-discussion] / [distillation 관련 논의][distillation-discussion]

agent 버전, 과제 목록, 실행 환경을 기록해 두면 주최 측 조건이 바뀌어도 비교를 이어 갈 수 있습니다. 기존 결과를 보존하고, 새 공지가 실험의 어느 부분에 영향을 주는지 확인합니다. 그 조건을 다시 검사해야 환경 변화로 달라진 점수를 agent 개선 효과로 잘못 해석하지 않을 수 있습니다.

## 15. 제출한 ZIP과 점수를 함께 보관하기

로컬 검증을 마쳤다면 제출할 버전의 폴더에서 `submission.zip`을 다시 만듭니다. 해시, 설정, 모델, adapter 정보, package 버전, 평가 목록, 측정 결과를 함께 보관합니다. ZIP 생성 notebook이 있더라도 마지막에는 실제로 올릴 압축 파일을 열어 내용을 확인합니다.

9월 25일 확인한 제출 창에는 **File Upload**, **Notebook**, **MCP** 탭이 있었습니다. 파일을 직접 올릴 때는 다음 순서로 진행합니다.

1. 대회 페이지에서 **Submit Prediction**을 누릅니다.
2. **File Upload**에서 **Browse Files**를 선택합니다.
3. 이름이 **`submission.zip`**인 파일을 고릅니다.
4. 버전을 구별할 수 있는 설명을 적고 제출합니다.

ZIP에는 agent package를 넣습니다. Kaggle은 이를 비공개 문제에서 실행해 patch를 만들고 채점합니다. 평가받는 것은 공개 개발 문제의 수정 결과를 담은 표가 아니라, 새로운 문제를 풀도록 만든 실행 절차입니다.

제출하면 제출 기회를 한 번 사용하고 Kaggle 평가를 기다리게 됩니다. 최종 오류 메시지나 점수를 해당 ZIP과 연결해 기록합니다. 9월 25일에 확인한 규칙에서는 팀당 **하루 최대 한 번** 제출할 수 있고, **최종 제출물은 최대 두 개**를 고를 수 있습니다. [제출 횟수 제한][rules]

Kaggle 실행으로 로컬에서 발견하지 못한 호환성 문제나 평가 대상의 차이를 알게 될 수도 있습니다. 결과를 보고 조사할 내용을 정한 뒤 로컬에서 확인합니다. 작은 Public 점수 변화만 따라 여러 설정을 한꺼번에 바꾸면 어떤 변경이 도움이 됐는지 알기 어렵습니다.

## 16. 일정, Paper Track, 그리고 첫 번째 목표

본 대회는 2026년 9월 23일 시작했습니다. 공개된 마감 시각은 아래 날짜의 23:59 UTC입니다. 한국 시각은 UTC보다 9시간 빠릅니다.

| 마감 항목 | UTC | 한국 시각(KST) |
|---|---|---|
| Paper Track 논문 제출(선택 사항) | 2026년 11월 12일 23:59 | 2026년 11월 13일 08:59 |
| 본 대회 참가 신청, 팀 병합 | 2026년 11월 25일 23:59 | 2026년 11월 26일 08:59 |
| 본 대회 최종 제출 | 2026년 12월 2일 23:59 | 2026년 12월 3일 08:59 |

[본 대회][competition]의 총상금은 USD 65,000이며 상위 세 팀에 각각 USD 37,000, USD 18,000, USD 10,000을 수여합니다. 한 팀은 최대 다섯 명입니다. [별도 Paper Track][paper]은 총상금 USD 35,000으로, 최대 3,000단어의 연구 글을 받습니다. 독창성, 연구의 질, 주제 적합성, 검증 가능성, 명료성 등을 심사합니다. 본 대회의 예측 부문에 참가하지 않아도 Paper Track에 참여할 수 있습니다. 일정은 주최 측이 변경할 수 있습니다.

수상자는 재현 가능한 코드와 문서를 제공하고 규칙의 오픈소스 라이선스 조건을 지켜야 합니다. 학습 데이터의 출처, 의존 package, 환경, 평가 과정의 결정을 처음부터 기록해 두면 이후 연구 글을 쓰거나 코드를 공개할 때 수월합니다. [공식 규칙][rules]

Paper Track에서는 순위와 별개로 실험에서 얻은 결과를 정리할 수 있습니다. 기존 symbol에서 출발하는 그래프가 언제 탐색에 도움이 되는지, 도구 출력을 어떻게 줄여야 디버깅에 필요한 정보가 남는지, 테스트와 수정에 시간을 어떻게 나눌지 등이 연구 질문이 될 수 있습니다. 주최 측도 tuning, 코드 이해, 문제와 benchmark, 그래프 추론 등을 주제로 제안합니다. 최고 점수를 얻지 못했더라도 질문이 분명하고 다른 사람이 결과를 재현할 수 있다면 연구로 남길 가치가 있습니다.

논문 마감이 최종 제출 마감보다 이르므로 연구 질문을 몇 가지로 한정하고 결과를 분석할 시간도 확보해야 합니다. 비교 실험 하나라도 실패와 한계까지 근거를 들어 설명할 수 있어야 합니다. 평가 환경이 확실하지 않다면 agent의 전반적인 성능을 주장하기 어렵습니다.

### 16.1 첫 주 실험 목표
{: id="161-첫-주에는-어디까지-해-볼까" }

첫 주에는 아래 순서로 시작할 수 있습니다. 단계별 소요 기간은 GPU 사용 시간과 준비 상태에 따라 달라집니다. 다음 단계로 넘어갈 때는 표의 마지막 열에 적힌 기록이 남아 있는지 확인합니다.

| 진행 단계 | 확인할 내용 | 남겨 둘 결과물 |
|---|---|---|
| 대회 조건과 데이터 확인 | agent가 무엇을 입력받고 무엇을 만들어야 하나요? 사용할 수 있는 파일은 무엇인가요? | 과제 목록, 자료의 버전, agent에 제공할 정보와 평가기에만 둘 정보의 구분 |
| 개발용 issue 직접 조사 | 어떤 단서를 따라가면 수정할 코드를 찾을 수 있나요? | 짧은 조사 기록과 개발에 사용한 과제 목록 |
| 환경과 대조군 검사 | verifier가 수정 전 코드와 기준 수정안을 구별하나요? | 두 대조군의 patch 적용 기록과 테스트 로그 |
| 최소 구성의 agent 실행 | 지정 모델로 도구 호출, 편집, patch 추출과 검증까지 진행할 수 있나요? | 전체 trace, patch, 해결 여부, 환경 준비를 포함한 소요 시간 |
| 소규모 평가에서 모든 실패 읽기 | 탐색, 코드 이해, 편집, 테스트, 시간 배분 중 어디서 막혔나요? | 구체적인 실행 기록을 근거로 정리한 실패 유형 |
| 한 가지를 바꿔 비교하기 | 새로 해결한 문제가 오히려 놓친 문제보다 많은가요? | 같은 문제끼리 비교한 성공/실패 변화와 실제 실행 시간 |

큰 실험을 시작하기 전에는 실제 하드웨어에서 소규모로 실행해 시간을 재 봅니다. 지출 한도, 중단할 오류 조건, 중간에 멈췄을 때 완료한 결과를 보관할 방법도 정합니다. 설정 문제로 첫 과제조차 시작하지 못한다면 적은 문제로 원인부터 고쳐야 합니다. 같은 실행 실패를 전체 과제에서 반복해도 모델의 문제 해결 능력을 알 수는 없습니다.

첫 목표는 실행 과정과 결과를 조사할 수 있는 baseline입니다. 버전을 식별할 수 있는 package를 미리 고른 소수의 문제에서 끝까지 실행하고, 문제별 trace, patch, 테스트 로그, 시간을 남깁니다. 다음 목표는 한 가지를 바꾼 뒤, 그 변경을 고안할 때 참고하지 않은 문제에서도 결과가 좋아지는지 확인하는 것입니다.

**agent는 어디서 막힐까요? 같은 제한 시간 안에 더 많은 문제를 풀려면 무엇을 바꿔야 할까요?** 실행 기록에서 찾은 단서를 바탕으로 다음 실험을 정합니다.

## 더 읽을 자료와 출처 안내

baseline을 실행하기 전에 모든 논문을 읽을 필요는 없습니다. 지금 궁금한 내용에 맞춰 아래 자료를 골라 보면 됩니다. 처음 읽는 논문에서는 대표 점수보다 어떤 문제를 풀었고, 시스템을 어떻게 구성했으며, 어떤 조건에서 평가했는지부터 살펴보겠습니다. GitHub에서는 기능 목록보다 실행 루프와 실제 도구 요청과 응답 예제 하나를 읽는 편이 동작을 이해하는 데 도움이 될 수 있습니다.

| 궁금한 내용 | 먼저 읽을 자료 | 읽으면서 확인할 점 |
|---|---|---|
| 코드 생성 평가는 어떻게 저장소 수정 평가로 넓어졌을까요? | [HumanEval/Codex 논문][humaneval-paper] (2021), 이어서 [SWE-bench][swebench-paper] (2023/ICLR 2024) | 시스템의 입력과 출력, 실행 평가에서 실제로 검사하는 동작 |
| 모델에 무엇을 더해야 agent가 될까요? | [ReAct][react-paper] (2022/ICLR 2023), 이어서 [mini-SWE-agent 코드][mini-code] (2025년 공개) | 다음 행동을 정하는 반복 과정과 도구 실행 결과가 이후 입력에 반영되는 방식 |
| agent를 복잡하게 만들면 더 잘할까요? | [SWE-agent][sweagent-paper]와 [Agentless][agentless-paper] (2024) | 비교 실험에서 바꾼 인터페이스나 작업 절차 |
| 모델이 고른 행동은 어떻게 실제로 실행될까요? | [OpenHands][openhands-paper] (2024/ICLR 2025)와 [코드 저장소][openhands-code] | 행동 요청, 도구 반환값, 상태 관리, 실제 실행이 나뉘는 지점 |
| adapter를 학습하려면 무엇이 필요할까요? | [LoRA][lora-paper] (2021), 이어서 [SWE-Gym][swegym-paper] (2024/ICML 2025)과 [코드][swegym-code] | 가중치를 바꾸는 방식과 학습 신호의 차이, 명령과 편집을 실제로 실행할 수 있는 학습 환경이 필요한 이유 |
| Gemma를 직접 실행한다는 것은 구체적으로 무엇을 뜻할까요? | Google의 [발표 기사][gemma-launch], [모델 카드][gemma-card], [AI Edge 글][gemma-edge] (2026) | 사용한 모델의 크기, 형식, 하드웨어, 실제로 실행한 작업 |
| 가중치를 올리고도 추가 메모리가 필요한 이유는 무엇일까요? | [PagedAttention][pagedattention-paper] (2023)과 [vLLM][vllm-code] | 계속 유지되는 모델 가중치와 입력 시퀀스에 따라 달라지는 attention 상태의 차이 |
| benchmark 성능과 실제 개발 생산성은 어떤 관계일까요? | METR의 [2025년 연구][metr-2025]와 [2026년 후속 설명][metr-2026] | 연구 대상, 작업 시간의 측정 방식, 그 실험으로 판단할 수 있는 범위 |

위 자료는 배경을 이해하기 위한 것입니다. 구현 범위, 참가 자격, 제출 조건은 아래 대회 자료를 기준으로 확인합니다.

- [대회 개요, 평가 방식, 모델 규정, 일정][competition].
- [개발 데이터, starter 파일, `HARNESS_README.md`][data].
- [제출, 팀 구성, 외부 자원, 수상자 의무에 관한 규칙][rules].
- [대회에서 지정한 공식 Gemma 4 모델][model].
- [공식 평가용 wheelhouse][wheelhouse]. 9월 25일 확인한 소스 버전은 `swegemma 0.2.7`, `adk-submission 0.2.11`, `adk-eval-core 0.1.0`입니다.
- [과제의 순차 실행, evaluation 필드, 전체 시간 제한에 관한 주최 측 설명][runtime-discussion].
- [그래프, embedding 문제 보고와 주최 측 답변][graph-discussion].
- [외부 모델을 이용한 distillation 질문과 답변 대기 상태][distillation-discussion].
- [로컬 평가용 wheelhouse에 관한 공지][harness-discussion].
- [Google ADK Agent Config 문서][adk]. 대회에서는 제한된 compiler를 사용하므로 일반 ADK 예제도 지원 여부를 확인해야 합니다.
- [공식 Kaggle CLI 문서][kaggle-cli].
- [Gemma 4 Developer Agent Paper Track][paper].

[competition]: https://www.kaggle.com/competitions/gemma-4-developer-agent
[data]: https://www.kaggle.com/competitions/gemma-4-developer-agent/data
[rules]: https://www.kaggle.com/competitions/gemma-4-developer-agent/rules
[model]: https://www.kaggle.com/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct
[wheelhouse]: https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse/data
[runtime-discussion]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743063
[graph-discussion]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742911
[distillation-discussion]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742807
[harness-discussion]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742882
[adk]: https://adk.dev/agents/config/
[kaggle-cli]: https://github.com/Kaggle/kaggle-cli
[paper]: https://www.kaggle.com/competitions/gemma-4-developer-agent-paper
[humaneval-paper]: https://arxiv.org/abs/2107.03374
[humaneval-code]: https://github.com/openai/human-eval
[react-paper]: https://arxiv.org/abs/2210.03629
[react-project]: https://react-lm.github.io/
[swebench-paper]: https://arxiv.org/abs/2310.06770
[swebench-code]: https://github.com/SWE-bench/SWE-bench
[sweagent-paper]: https://arxiv.org/abs/2405.15793
[sweagent-code]: https://github.com/SWE-agent/SWE-agent
[openhands-paper]: https://arxiv.org/abs/2407.16741
[openhands-code]: https://github.com/All-Hands-AI/OpenHands
[mini-docs]: https://mini-swe-agent.com/latest/
[mini-code]: https://github.com/SWE-agent/mini-swe-agent
[agentless-paper]: https://arxiv.org/abs/2407.01489
[agentless-code]: https://github.com/OpenAutoCoder/Agentless
[gemma-launch]: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/
[gemma-card]: https://ai.google.dev/gemma/docs/core/model_card_4
[gemma-edge]: https://developers.googleblog.com/bring-state-of-the-art-agentic-skills-to-the-edge-with-gemma-4/
[lora-paper]: https://arxiv.org/abs/2106.09685
[pagedattention-paper]: https://arxiv.org/abs/2309.06180
[vllm-code]: https://github.com/vllm-project/vllm
[swegym-paper]: https://arxiv.org/abs/2412.21139
[swegym-code]: https://github.com/SWE-Gym/SWE-Gym
[metr-2025]: https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/
[metr-2026]: https://metr.org/blog/2026-02-24-uplift-update/
[fastapi-docs]: https://fastapi.tiangolo.com/
[rich-code]: https://github.com/Textualize/rich
[requests-docs]: https://requests.readthedocs.io/en/latest/
[httpx-docs]: https://www.python-httpx.org/
[fastapi-example]: https://github.com/fastapi/fastapi/pull/11194

[vllm-context]: https://docs.vllm.ai/en/v0.19.1/api/vllm/entrypoints/openai/engine/serving/
