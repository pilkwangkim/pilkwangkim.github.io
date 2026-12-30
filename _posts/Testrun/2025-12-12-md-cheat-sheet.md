---
title: "Markdown 문법 & Chirpy 테마 치트시트"
date: 2025-12-12 16:00:00 +0900
categories: [Reference, Private]
tags: [cheat-sheet, latex, markdown]
math: true
hidden: true
topic: reference
lang: ko
translation_key: markdown-chirpy-cheat-sheet
---

`hidden: true`로 설정한 글은 블로그 목록에 표시되지 않습니다. 주소를 알면 열 수 있으니 나중에 다시 보려면 북마크해 두세요. 목록에서 숨겨도 접근 권한까지 제한되지는 않습니다.

---

## 1. 텍스트 강조 (Text Formatting)

- **굵게(Bold)**: `**텍스트**` (단축키: `Ctrl + B`)
- *기울임(Italic)*: `*텍스트*` (단축키: `Ctrl + I`)
- ~~취소선(Strikethrough)~~: `~~텍스트~~`
- `인라인 코드`: 문장 안에서 변수명을 표시하려면 양쪽에 백틱을 하나씩 붙입니다.

---

## 2. 수식 입력 (LaTeX)

> 수식을 표시하려면 글의 front matter에 `math: true`를 추가하세요.
{: .prompt-warning }

### 인라인 수식 (본문 중간)
문장 안에 $E = mc^2$처럼 수식을 넣으려면 수식 앞뒤에 달러 기호(`$`)를 하나씩 붙이세요.

입력한 식과 표시 결과를 나란히 비교해 보세요.

| Markdown | 수식 |
|---|---|
| `$E = mc^2$` | $E = mc^2$ |
| `$\vec{F} = m\vec{a}$` | $\vec{F} = m\vec{a}$ |
{: .article-example-table }

### 블록 수식 (별도 줄)
수식을 별도 줄에 표시하려면 수식 앞뒤에 달러 기호를 두 개씩 붙이세요.

$$
\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}
$$

**작성법:**
```latex
$$
\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}
$$
```

---

## 3. 코드 블록 (Code Block)

코드 앞뒤에 백틱을 3개씩 붙입니다. 첫 줄의 백틱 뒤에 `python`, `bash`, `c++`처럼 언어 이름을 적으면 문법에 따라 코드에 색이 표시됩니다.

```python
import numpy as np

def calculate_bandgap(materials):
    """
    밴드갭 계산 함수
    """
    return 1.12 # eV
```

```bash
$ git add .
$ git commit -m "Update post"
$ git push origin main
```

---

## 4. 이미지 및 크기 조절 (Chirpy 전용)

### 기본 이미지
`![설명](/assets/img/sample.png)`

### 크기 및 정렬 조절
이미지 주소를 닫는 괄호 바로 뒤에 `{: .w-50 }`처럼 속성을 붙입니다. 일반 Markdown 미리보기에서는 속성이 그대로 보일 수 있으니 Jekyll로 빌드한 페이지에서 크기와 정렬을 확인하세요.

- **너비 50%**: `![설명](/assets/img/file.png){: .w-50 }`
- **너비 75%**: `![설명](/assets/img/file.png){: .w-75 }`
- **왼쪽 정렬**: `![설명](/assets/img/file.png){: .left }`
- **오른쪽 정렬**: `![설명](/assets/img/file.png){: .right }`
- **그림자 효과**: `![설명](/assets/img/file.png){: .shadow }`

---

## 5. 인용문 및 프롬프트 (Alerts)

### 일반 인용구
> 이것은 일반적인 인용구입니다.
> `>` 기호를 사용합니다.

### Chirpy 전용 프롬프트 (강력 추천 ⭐)
`>` 뒤에 안내 문구를 쓰고 **바로 다음 줄**에 속성을 붙입니다. 예를 들어 아래처럼 쓰면 첫 번째 팁 상자가 표시됩니다.

```markdown
> **팁** — VS Code에서 미리보기를 열려면 `Ctrl + K`를 누른 다음 `V`를 누르세요.
{: .prompt-tip }
```

> **팁** — VS Code에서 미리보기를 열려면 `Ctrl + K`를 누른 다음 `V`를 누르세요.
{: .prompt-tip }

> **정보** — `{: .prompt-info }`를 붙이면 이렇게 정보 상자가 표시됩니다.
{: .prompt-info }

> **주의:** `_config.yml` 파일은 함부로 수정하지 마세요.
{: .prompt-warning }

> **위험:** 파일을 삭제하면 복구할 수 없습니다.
{: .prompt-danger }

---

## 6. 목록 (Lists)

**순서 없는 목록:**
- 아이템 1 (`-` 또는 `*` 사용)
- 아이템 2
  - 들여쓰기 (탭 키)

**순서 있는 목록:**
1. 첫 번째
2. 두 번째
3. 세 번째

---

## 7. 표 (Tables)

| Parameter | 값 (Unit) |              설명 |
| :-------- | :-------: | ----------------: |
| `ECUT`    |  520 eV   |     Cutoff Energy |
| `KPOINTS` |   4x4x4   |    Monkhorst-Pack |
| `ISMEAR`  |     0     | Gaussian Smearing |

---

## 8. 링크 (Links)

- [내 블로그 홈으로 가기](https://pilkwangkim.github.io)
- `[표시할 텍스트](URL주소)`
