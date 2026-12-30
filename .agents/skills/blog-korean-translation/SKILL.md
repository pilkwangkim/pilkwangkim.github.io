---
name: blog-korean-translation
description: Translate this Jekyll blog's English technical articles into Korean or review and polish their Korean versions. Use for 영한 기술 번역, 한글판 작성, 번역투 교정, 약존댓말, 영어 전문 용어, 한영 대조, 제목, 요약, 그림 설명 번역. Preserve evidence, math, code, and interactive labs. Exclude essays from batch technical work.
metadata:
  version: "1.1.0"
---

# 블로그 한국어 기술 번역

[작성 원칙](../../../docs/writing.md)과 [메타데이터 지침](../../../docs/post-metadata.md)을 먼저 읽는다. 검토 요청에는 근거가 있는 지적과 대안만 제시한다. 원고는 외부 번역기나 교정 서비스에 보내지 않는다.

## 대상과 기준본

- 파일 작업은 현재 변경 내역부터 확인한다. `translation_key`와 `lang`으로 대응하는 글을 찾고 버전과 시리즈 순번을 확인한다. 기술 글 일괄 작업에서 에세이와 다른 사람이 작성 중인 파일은 제외한다. 기존 번역 교정 중에 없는 언어판을 임의로 만들지 않는다.
- 기존 한국어판은 수정 **직전 작업본**을 임시 디렉터리에 복사한다. 영문은 의미를 대조할 때, 한국어 사본은 사용자의 수정과 글의 구조가 유지됐는지 확인할 때 쓴다. 새 번역은 영문을 기준본으로 쓴다.
- 같은 시리즈에서 주요 용어의 철자, 대소문자, 약어를 찾는다. 여러 편이면 원어와 채택한 표기를 짧게 기록해 공유한다. 같은 단어라도 물리량, 함수명, 일상 표현은 구별한다.

## 문장과 문단

1. 단락마다 무엇을 바꿨는지, 무엇과 비교했는지, 무엇을 관찰했는지 파악한다. 번역할 때는 독자가 이미 아는 조건부터 제시하고 새 정보가 앞 문장과 어떻게 이어지는지 드러낸다. 대명사가 가리키는 대상이 여럿이면 정확한 명사를 쓴다.
2. 약한 존댓말을 쓴다. 설명은 ‘합니다’, ‘입니다’를 기본으로 하고, 독자가 직접 조작하는 곳에서는 ‘바꿔 보세요’처럼 쓴다. 문장마다 독자에게 말을 걸거나 ‘보겠습니다’를 덧붙이지 않는다. 제목과 짧은 표 항목에는 종결어미를 억지로 붙이지 않는다.
3. 전문 용어는 영어로 유지한다. 처음에 설명이 필요하면 문맥에서 역할을 풀어 쓴다. 기계적인 한영 병기를 피한다. 일반 동작과 관계는 자연스러운 한국어로 쓰고 조사는 실제 발음을 따른다. ‘loss의 감소가 관찰되었습니다’보다는 ‘loss가 줄었습니다’가 자연스럽다.
4. 조건, 주체, 부정의 범위, 비교 방향, 가능성과 한계를 지킨다. 문장을 나누더라도 어떤 조건이 어느 결과에 적용되는지 남긴다. 의미가 불분명하거나 두 판본이 충돌하면 근거를 확인하고 해결되지 않은 차이를 알린다.
5. 제목과 요약은 글의 핵심을, 그림 설명은 독자가 그림에서 읽어야 할 관계를 전한다. 한국어판의 본문, 표, alt, caption을 함께 살피되 요청한 범위 안에서만 수정한다.
6. 원문의 나열 기호를 그대로 옮기지 않는다. [나열과 문장 부호](../../../docs/writing.md#나열과-문장-부호)에 따라 가운뎃점 대신 쉼표를 쓰고, 두 항목은 뜻에 맞게 ‘와/과’, ‘또는’으로 잇는다. 짧은 선택지에는 슬래시를 쓸 수 있다. 긴 줄표는 문장을 나누거나 괄호로 풀고, 제목과 범위에는 짧은 하이픈을 쓴다.

### 표현을 고를 때

- “Of the 64 candidates, only 3 meet both constraints.” → “후보 64개 중 두 조건을 모두 만족하는 건 3개뿐입니다.”
- “A lower validation loss need not imply better calibration.” → “validation loss가 더 낮다고 해서 calibration이 더 좋다는 뜻은 아닙니다.”
- “Increase the batch size without changing the learning rate.” → “learning rate는 그대로 두고 batch size를 늘려 보세요.” 화면의 조작 항목을 가리킬 때는 실제로 표시된 이름을 쓴다.

## 원고 보호와 검수

나열에 쓴 가운뎃점만 정리한다. 곱셈, 내적, 복합 단위와 함수의 인수 자리에 쓰인 점은 수식 밖에 있어도 그대로 둔다. 음수 부호도 하이픈으로 바꾸지 않는다.

- 수식 안의 기호와 공백, 코드와 주석, 인용 원문, 링크 목적지, 명시한 앵커, Liquid 구문, 표 구조와 실험 ID를 보존한다. 새 한국어판의 언어 전환 링크는 영어판으로 연결한다. 제목에서 자동으로 생기는 앵커를 참조하는 링크도 확인한다.
- 긴 글은 절별로 원문과 대조한다. 빠진 조건, 예시, 각주가 없는지 보고 수치마다 단위와 대상, 기준값, 증감 방향을 짝지어 확인한다. 이어서 영문을 가리고 한국어만 읽으며 직역투와 주어 반복, 어색한 조사, 문단 사이의 비약을 고친다.
- 파일을 수정했다면 저장소 루트에서 아래 검사를 실행한다. `before`와 `after`는 각각 기준본과 한국어 결과 파일 경로다. 짧은 발췌문은 두 텍스트만 직접 대조해도 된다.

```sh
bundle exec ruby .agents/skills/blog-korean-translation/scripts/compare.rb "$before" "$after"
bundle exec ruby tools/check_blog_metadata.rb
```

[대조 도구](scripts/compare.rb)는 자주 쓰는 Markdown 표기에서 수식, 코드, 숫자와 일부 단위, 링크, Liquid 구문, 메타데이터 등의 변경과 순서 차이를 찾는다. 차이가 있으면 종료 코드 1을 반환한다. 언어 전환 링크나 한국어 어순 때문에 생긴 차이는 문맥을 보고 판단한다. 도구가 통과해도 숫자가 가리키는 대상, 표 구조, 문장 의미는 따로 확인한다. 글을 바꿨다면 메타데이터 지침에 따라 빌드와 화면 확인까지 진행한다. 실제로 확인한 범위와 남은 차이만 보고한다.

## 참고한 공개 지침

용어 일관성과 문장 재구성은 [IT Docs Translation KO](https://github.com/Violet-Bora-Lee/tech-translation-ko/tree/573efbd3dddd7109fec668aa0917112a4f0b3ca8/skills/it-docs-translation-ko), 한국어 문장 검토는 [Korean Writing Reviewer](https://github.com/CreatoonForge/korean-writing-reviewer/tree/8f37444fa5ce7237602606c3e325e272fff3622e/skills/general-agent)를 참고했다. 두 자료는 실행에 필요하지 않다.
