---
title: "Clean Code와 TDD: 읽기 쉽고 고치기 쉬운 코드"
description: "워크숍 신청을 처리하는 Python 코드에서 정원과 대기 순서가 지켜지는지, 원본 명단이 그대로 남는지 테스트합니다. 같은 규칙을 구현한 코드를 비교하며 어디서 함수를 나누고 어떤 이름을 붙일지 판단합니다."
date: 2026-10-30 21:00:00 +0900
categories: [Software Engineering]
tags: [software-engineering, clean-code, python, refactoring, software-testing, tdd]
math: true
interactive_labs: [cleancode]
pin: false
topic: software-engineering
lang: ko
translation_key: clean-code-and-tdd
image:
  path: /assets/img/posts/2026-11-04-clean-code-tdd/cover-flat.png
  alt: "정원 1명인 워크숍에서 확정된 A가 취소하면 대기 중인 B가 자리를 받습니다. 실제 명단은 [A]에서 [B]로 바뀌고 refactoring 뒤에도 [B]입니다. 세 단계 모두 기대한 결과는 [B]입니다."
  width: 1672
  height: 941
  fit: contain
  hide_caption: true
---

[Python + pytest 실습 프로젝트 ZIP]({{ site.baseurl }}/assets/code/clean-code-tdd-workshop.zip) / [핵심 구현 코드]({{ site.baseurl }}/assets/code/clean-code-tdd/workshop.py) / [실제 테스트 실행 기록]({{ site.baseurl }}/assets/data/cleancode/tdd-runs.json)

정원이 두 명인 워크숍에 A와 B가 먼저 신청했습니다. 그 뒤로 C와 D가 차례로 대기 명단에 이름을 올렸습니다. A가 취소하면 먼저 기다리던 C가 빈자리를 채워야 합니다. 실제로 프로그램을 돌려 보니 참가 명단에는 B와 C가, 대기 명단에는 D만 남았습니다. 테스트도 통과했으니 신청 순서대로 자리를 배정하는 것 같습니다.

그런데 C와 D는 신청 순서와 ID의 알파벳순이 같습니다. 프로그램이 대기자를 ID순으로 정렬해 맨 앞사람에게 자리를 줘도 이 테스트는 통과합니다. D가 C보다 먼저 신청했다면 어떨까요? ID순이면 C가, 신청 순서라면 D가 빈자리를 채웁니다.

누가 빈자리를 채울지 결정하는 코드를 쉽게 찾을 수 있을까요? 이건 설계의 문제입니다. 프로그램이 실제로 어떤 기준으로 대기자를 고르는지 확인하려면 어떤 입력을 써야 할까요? 이건 테스트의 문제입니다.

**Clean code**는 읽는 사람이 각 부분의 역할을 파악하고, 동작을 바꾸려면 어디를 고쳐야 할지 쉽게 찾을 수 있는 코드입니다. **Test-driven development**, 줄여서 **TDD**는 작은 동작 하나를 골라 먼저 테스트로 표현하고, 그 테스트를 통과하도록 구현하는 개발 방식입니다. 테스트를 통과하면 동작을 유지하면서 구조를 개선할 여지가 있는지 살펴봅니다. Clean code가 목표라면 TDD는 그 목표에 다가가는 한 가지 방법입니다. [Kent Beck, *Canon TDD*](https://newsletter.kentbeck.com/p/canon-tdd), [Martin Fowler, *Test Driven Development*](https://martinfowler.com/bliki/TestDrivenDevelopment.html).

Tim Peters는 *The Zen of Python*에서 다음과 같이 썼습니다.

> Readability counts.

[PEP 20](https://peps.python.org/pep-0020/). 읽기 쉬운 코드가 중요하다는 뜻입니다. 그렇다고 짧게 쓰기만 하면 되는 것은 아닙니다. 짧은 식이 규칙을 감출 수도 있고, 조금 긴 이름이 의도를 더 분명히 드러낼 수도 있습니다. 테스트는 수정한 동작을 확인하는 데 도움이 되지만, 설계에 관한 모든 판단을 대신하지는 않습니다.

## 1. 함수의 역할과 바꾸려는 동작
{: id="1-함수의-줄-수보다-바꾸려는-동작부터-보자" }

“확정 참가자가 취소하면 대기자 중 가장 먼저 신청한 사람에게 자리를 준다”는 요청을 받았습니다. 참가자 조회부터 명단 수정, 파일 저장, 메시지 출력까지 한 함수에서 처리하면 규칙 하나를 고치기 위해 살펴볼 코드가 많아집니다. 함수 이름마저 `process(data, x, flag)`라면 본문을 읽어야 각 인자가 무엇을 뜻하는지 알 수 있습니다.

이때 다음 질문을 기준으로 코드를 읽어 보세요.

- 파일을 저장하는 부분을 읽지 않고도 취소 규칙을 찾을 수 있나요?
- 대기 순서도 결과의 일부인가요?
- 함수에 넘긴 원본 명단까지 바뀌나요?
- 대기자 중 맨 마지막에 신청한 사람에게 자리를 줘도 테스트에서 알아낼 수 있을까요?

이 질문에 쉽게 답할 수 있도록 함수의 이름과 역할을 정리하고 테스트를 작성합니다. 함수가 몇 줄인지만으로는 이런 판단을 내리기 어렵습니다. Google의 code review 지침도 모든 함수에 공통으로 적용할 길이를 정하기보다 불필요하게 복잡한 부분이나 아직 필요하지 않은 일반화가 있는지 살피도록 권합니다. [Google Engineering Practices, *What to look for in a code review*](https://google.github.io/eng-practices/review/reviewer/looking-for.html).

예제는 함수, 조건문, list, dict를 알면 시작할 수 있습니다. 함수의 **interface**는 다른 코드가 그 함수를 사용하는 방법입니다. 함수 이름과 인자, 반환값뿐 아니라 문서에 명시한 오류 처리 방식도 여기에 포함됩니다. **Implementation**은 그 동작을 실제로 수행하는 내부 코드입니다. `cancel(state, "A")`처럼 호출하기로 정했다고 해서 내부의 반복문이나 보조 함수(**helper**)까지 정해진 것은 아닙니다. 다른 코드에서 호출하도록 공개한 함수들과 그 사용 규약을 프로그램의 **API**라고 합니다. 웹서비스에만 쓰는 말은 아닙니다.

## 2. 워크숍 신청과 취소 규칙
{: id="2-워크숍의-규칙을-먼저-분명히-정하자" }

**Contract**는 허용하는 입력과 호출자가 기대할 수 있는 결과를 정한 약속입니다. 상태는 정확히 세 필드를 가진 dict로 나타냅니다.

```python
state = {
    "capacity": 2,
    "confirmed": ["A", "B"],
    "waiting": ["C", "D"],
}
```

`capacity`는 양의 정수입니다. `confirmed`와 `waiting`은 참가자 ID를 순서대로 담은 list입니다. ID는 비어 있지 않은 문자열이어야 합니다. ID를 비교할 때는 대소문자를 구분하고 공백도 그대로 둡니다. 따라서 `"A"`와 `"a"`는 서로 다른 ID입니다. 실제 사용자 계정의 이름 규칙까지 검사하지는 않습니다.

동작은 다음과 같이 정합니다.

1. 자리가 남아 있으면 신청한 ID를 `confirmed` 끝에 넣습니다.
2. 정원이 찼으면 `waiting` 끝에 넣습니다.
3. 어느 명단에든 이미 있는 ID는 다시 넣지 않습니다.
4. 확정 참가자가 취소하면 그 ID를 빼고, 대기자가 있다면 맨 먼저 신청한 사람을 확정 명단에 넣습니다.
5. 대기자가 취소하면 그 ID만 뺍니다. 없는 ID의 취소 요청은 아무것도 바꾸지 않습니다.
6. 인자로 받은 dict와 그 안의 list는 바꾸지 않습니다. 값이 그대로인 경우에도 새 dict와 독립적인 두 list를 반환합니다.

이전 상태를 그대로 남겨 두면 처리 전후를 비교할 수 있습니다. 반환된 list도 따로 만들기 때문에, 나중에 결과를 수정하더라도 이전 명단은 바뀌지 않습니다.

**FIFO**는 *first in, first out*의 약자입니다. 먼저 들어온 항목을 먼저 꺼낸다는 뜻입니다. C가 D보다 먼저 신청했으므로 C가 빈자리를 채웁니다. 나머지 사람들의 순서는 바뀌지 않습니다. A가 신청을 취소했을 때 기대하는 상태는 다음과 같습니다.

```python
expected = {
    "capacity": 2,
    "confirmed": ["B", "C"],
    "waiting": ["D"],
}
```

**Invariant**는 유효한 연산 전후에 항상 성립해야 하는 조건입니다. 여기서는 확정 인원이 정원을 넘지 않고, 두 명단 전체에 같은 ID가 두 번 나오지 않아야 합니다. 대기자가 있다면 확정 명단은 가득 차 있어야 합니다. 하지만 이 조건들만 확인해서는 FIFO까지 검증할 수 없습니다. C 대신 D에게 자리를 줘도 세 조건을 모두 만족할 수 있기 때문입니다.

<div class="cleancode-figure-desktop">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-01-state.svg" alt="A가 취소하면 B는 확정 명단에 남고, 맨 먼저 신청한 대기자 C가 빈자리를 채웁니다. D는 계속 대기합니다." width="960" height="670">
</div>
<div class="cleancode-figure-mobile">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-01-state-mobile.svg" alt="A가 취소하기 전에는 C와 D가 대기하고, 취소 후에는 C가 참가하고 D만 대기합니다." width="480" height="1000">
</div>
*Figure 1. 정원은 두 명입니다. A가 빠지면 B가 명단 앞쪽으로 이동하고, 대기자 중 먼저 신청한 C가 B 뒤에 들어갑니다. 남은 대기자는 D입니다. 숫자는 실제 좌석 번호가 아니라 list의 index입니다.*

{% include interactive/article-lab.html id="cleancode-state" %}

정원을 두 명으로 설정하고 A, B, C, D 순으로 신청해 보세요. A가 취소하면 두 명단이 어떻게 바뀔까요? 참가자 ID로 A를 고르고 **취소**를 눌러 확인해 보세요. 이번에는 대기 중인 D의 신청을 취소하고 B로 다시 신청해 보세요. B는 이미 참가가 확정됐으므로 두 명단 모두 그대로여야 합니다.

<details markdown="1">
<summary>입력 검사와 이 예제에서 다루는 범위</summary>

실습 프로젝트의 `workshop.py`는 상태에 필요한 필드가 정확히 세 개 있는지, 정원이 양의 정수인지 검사합니다. 두 명단에 올바른 ID만 있는지, ID가 중복되지는 않는지, 인원 조건을 만족하는지도 확인합니다. `True`와 `False`는 참과 거짓을 나타내는 Python의 `bool` 값입니다. Python은 이를 여러 정수 연산에서 1과 0처럼 다루지만, 여기서는 정원으로 허용하지 않습니다. 잘못된 상태나 ID를 받으면 `ValueError`를 발생시킵니다. 이는 값이 허용 조건에 맞지 않는다는 것을 알리는 exception입니다. 공백만 있는 문자열도 비어 있지는 않으므로, 이 단순한 ID 규칙에서는 허용합니다.

마지막 과제 전까지는 정원을 중간에 바꿀 수 없습니다. 이 예제에서는 프로그램 하나가 요청을 한 번에 하나씩 처리합니다. 명단을 파일에 저장하더라도 두 사람이 동시에 같은 자리를 신청하거나 저장 도중에 프로그램이 중단되면 문제가 생길 수 있습니다. 동시 신청, 사용자 인증, 중단 후 복구에는 각각 별도의 규칙과 테스트가 필요합니다.

</details>

## 3. Assertion으로 실제 결과와 미리 정한 기댓값 비교하기
{: id="3-assertion은-실제-결과와-따로-정한-기대값을-비교한다" }

**Test**는 상황을 준비하고, 동작을 실행한 뒤, 기대한 결과가 나오는지 확인하는 코드입니다. 그중 결과를 확인하는 식이 **assertion**입니다.

`from workshop import cancel`은 `workshop.py`에서 `cancel` 함수를 가져와 쓸 수 있게 합니다.

일반 모드에서 Python이 `assert 조건`을 실행할 때, 조건이 참이면 다음 줄로 넘어갑니다. 거짓이면 `AssertionError`가 발생합니다. pytest는 이를 테스트 실패로 보고합니다. [Python, *The assert statement*](https://docs.python.org/3/reference/simple_stmts.html#the-assert-statement).

`==`는 dict의 key와 값을 비교하며, key를 적은 순서는 상관없습니다. 다만 `confirmed`처럼 값이 list라면 항목의 순서까지 비교합니다. 따라서 `["B", "C"]`와 `["C", "B"]`는 서로 다른 결과입니다. [Python, *Built-in Types*](https://docs.python.org/3/library/stdtypes.html).

```python
from workshop import cancel


def test_cancelling_confirmed_promotes_first_waiting():
    before = {
        "capacity": 2,
        "confirmed": ["A", "B"],
        "waiting": ["C", "D"],
    }

    actual = cancel(before, "A")

    assert actual == {
        "capacity": 2,
        "confirmed": ["B", "C"],
        "waiting": ["D"],
    }
    assert before == {
        "capacity": 2,
        "confirmed": ["A", "B"],
        "waiting": ["C", "D"],
    }
```

첫 assertion은 반환한 상태를 확인하고, 둘째는 호출자가 넘긴 원본 상태가 유지됐는지 확인합니다. 반환값이 맞더라도 원본까지 바꿔 버리는 구현이 있을 수 있기 때문입니다.

이 구성을 **Arrange-Act-Assert**라고도 부릅니다. `before`를 준비하고, `cancel`을 호출하고, 결과를 검사하는 순서입니다.

기댓값은 워크숍의 규칙에서 정합니다. `expected = cancel(before, "A")`로 기댓값을 만든 뒤 다른 `cancel` 호출 결과와 비교하면 양쪽에서 같은 오류가 나도 알아차리지 못할 수 있습니다. **Test oracle**은 테스트가 정답을 판단하는 근거를 뜻합니다. 여기서는 FIFO 규칙을 보고 직접 적은 상태가 그 역할을 합니다. Beck도 테스트를 통과시키려고 실제 계산 결과를 기댓값에 그대로 붙여 넣는 일을 경계합니다. [*Canon TDD*, “Make it Pass”](https://newsletter.kentbeck.com/p/canon-tdd).

<div class="cleancode-figure-desktop">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-02-test.svg" alt="먼저 신청한 C에게 돌아가야 할 자리를 잘못된 코드가 D에게 줍니다." width="960" height="810">
</div>
<div class="cleancode-figure-mobile">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-02-test-mobile.svg" alt="A의 취소 후 확정 명단은 B와 C여야 하는데 실제로는 B와 D가 남습니다." width="480" height="1060">
</div>
*Figure 2. FIFO를 따르면 C가 빈자리를 채워야 합니다. 잘못된 구현은 C 대신 D에게 자리를 줍니다. 인원수는 둘 다 두 명이지만 참가자가 달라서 assertion이 실패합니다.*

## 4. pytest로 실제 테스트 실행하기

**pytest**는 test runner입니다. 테스트 함수를 찾아 실행하고, 실패한 부분을 보여 줍니다. 프로젝트를 내려받아 압축을 푼 뒤 `workshop.py`와 `pytest.ini`가 있는 폴더에서 터미널을 열어 다음 명령을 실행하세요.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

macOS와 Linux에서는 보통 `python3`로 가상환경을 만들고 두 번째 명령으로 활성화합니다. 활성화한 뒤에는 `python`이 가상환경의 interpreter를 가리킵니다. Windows에서는 첫 줄을 `py -m venv .venv` 또는 `python -m venv .venv`로 실행합니다. PowerShell에서 활성화할 때는 `.\.venv\Scripts\Activate.ps1`를 씁니다. **가상환경**은 프로젝트에서 설치한 Python 패키지를 다른 프로젝트와 분리합니다. [Python, `venv`](https://docs.python.org/3/library/venv.html#how-venvs-work).

`python -m pytest`는 선택한 Python interpreter로 pytest를 실행합니다. 실습 프로젝트는 pytest 8.4.2를 사용합니다.

이 명령은 완성본을 검사하므로 설치가 잘됐다면 처음부터 모든 테스트를 통과합니다. 직접 구현해 볼 6절과 15절의 실습 파일은 따로 지정해야 실행됩니다.

앞 절의 테스트를 `tests/test_walkthrough.py`로 저장했다면 `python -m pytest -q tests/test_walkthrough.py`로 그 파일만 실행할 수 있습니다. `test_*.py`와 `test_*` 같은 이름은 pytest가 테스트를 찾는 규칙입니다. 결과의 `F`는 실패, `.`는 통과를 나타냅니다. `[100%]`는 실행이 끝났다는 표시이지, 모든 테스트를 통과했다는 뜻이 아닙니다. [pytest, *Get Started*](https://docs.pytest.org/en/stable/getting-started.html).

실패 보고서에는 기대한 결과와 실제 결과의 차이, assertion의 위치가 나옵니다. 어느 단계에서 실패했는지 먼저 확인하세요. 결과가 `["B", "C"]`여야 하는데 `["B", "D"]`가 나왔다면 대기자 중 누구에게 먼저 자리를 줬는지 살펴봐야 합니다. pytest를 찾을 수 없다는 메시지가 나왔다면 설치나 실행 환경부터 확인하세요. 화면의 빨간색만으로는 두 경우를 구별할 수 없습니다.

<details markdown="1">
<summary>프로젝트 파일 구성과 의도한 실패 구별하기</summary>

```text
clean-code-tdd/
    workshop.py
    practice.py
    test_practice.py
    storage.py
    tdd_snapshots.py
    exercise.py
    exercise_solution.py
    tests/
    exercise_tests/
    requirements.txt
    pytest.ini
    README.md
```

`tdd_snapshots.py`에는 5절의 실행 기록에 쓰인 각 버전의 코드가 들어 있습니다. 6절에서는 `test_practice.py`로 직접 작성한 `practice.py`를 검사하고, 15절에서는 `exercise_tests` 폴더의 테스트로 `exercise.py`를 검사합니다.

`python -m pytest -q tests/test_walkthrough.py -x`는 그 파일의 첫 실패에서 실행을 멈춥니다. `python -m pytest --version`으로 설치한 버전을 확인할 수 있습니다. 정답 코드는 별도 파일에 두었습니다. 정답을 읽거나 실행해도 작성 중인 함수가 덮어써지지 않습니다.

</details>

## 5. TDD로 확인할 동작 하나 고르기
{: id="5-tdd는-다음에-확인할-동작-하나를-고른다" }

지금까지는 프로그램을 짜고 나서 테스트했습니다. 코드를 보고 기대한 결과를 적다 보면 코드에 있는 실수까지 그대로 옮길 수 있습니다. 이번에는 순서를 바꿔 봅시다. 빈자리를 채우는 코드를 짜기 전에, 대기 명단 맨 앞사람이 자리를 받는지 확인하는 테스트부터 씁니다. 테스트가 **바로 그 기능이 없어서** 실패한다면, 빈자리를 채우지 않는 실수를 이 테스트로 잡아낼 수 있다는 뜻입니다.

**Red-Green-Refactor**는 작은 개발 주기의 세 단계를 뜻합니다.

1. **Red.** 다음에 필요한 동작이 없거나 잘못되어 테스트가 실패합니다.
2. **Green.** 그 테스트와 기존 테스트를 통과하도록 구현을 바꿉니다.
3. **Refactor.** 개선할 부분이 있으면 동작을 유지하면서 내부 구조를 다듬습니다.

먼저 확인할 상황의 목록을 만듭니다. 처음 신청할 때, 같은 사람이 두 번 신청할 때, 정원이 찬 뒤에 신청할 때는 각각 어떻게 처리해야 할까요? 대기 순서는 어떻게 정할까요? 참가자가 취소하면 누가 빈자리를 채울까요? 명단에 없는 사람이 취소하면 어떻게 할까요? 이 모든 것을 미리 테스트 코드로 완성하는 대신, 항목 하나를 골라 실행 가능한 테스트로 만듭니다. 그 주기를 마치면 다음 항목을 고르고, 새로 발견한 상황은 목록에 추가합니다. Beck은 테스트할 상황을 목록으로 정리하는 일과 그중 하나를 골라 테스트를 작성하는 일을 구분합니다. Fowler는 테스트를 먼저 생각하는 과정이 내부 구현보다 interface를 먼저 고민하게 한다고 설명합니다. [Beck, *Canon TDD*](https://newsletter.kentbeck.com/p/canon-tdd), [Fowler, *Test Driven Development*](https://martinfowler.com/bliki/TestDrivenDevelopment.html).

**Green은 현재 실행한 테스트가 통과했다는 뜻입니다.** 목록에 적은 모든 기능을 구현했다는 뜻은 아닙니다. 구현이 잘못됐는데도 그 결과에 맞춰 기댓값을 바꿨다면 Green에 도달했다고 볼 수 없습니다.

<div class="cleancode-figure-desktop">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-03-cycle.svg" alt="세 버전 모두 Ada가 참가하고 Bo와 Cy가 대기하는 상태에서 출발합니다. Ada가 취소하면 Green과 Refactor에서만 Bo가 그 자리를 채웁니다." width="960" height="730">
</div>
<div class="cleancode-figure-mobile">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-03-cycle-mobile.svg" alt="Ada가 취소하면 Red에서는 Ada가 명단에 남고, Green과 Refactor에서는 Bo가 참가하고 Cy는 계속 기다립니다." width="480" height="960">
</div>
*Figure 3. 세 버전 모두 정원은 한 명입니다. Ada(네모)는 참가가 확정됐고 Bo와 Cy(동그라미)는 차례로 기다리고 있습니다. Red의 코드는 대기자 취소만 처리할 수 있어서 Ada가 명단에 남습니다. Green에서는 Bo가 빈자리를 채웁니다. 복사 코드를 별도 함수로 분리한 Refactor에서도 결과는 같습니다. 숫자는 테스트 다섯 개 중 몇 개가 통과하고 몇 개가 실패했는지 나타냅니다.*

{% include interactive/article-lab.html id="cleancode-tdd" %}

첫 기록은 참가 신청을 처리하는 예입니다. Figure 3과 비교하려면 전체 11개 중 9번째 기록을 선택하고 **다음 기록**을 두 번 눌러 보세요. **TDD 단계**와 pytest 결과가 어떻게 바뀌나요?

- **9번째(Red)**: 대기 중인 Bo의 신청을 취소하는 테스트는 통과합니다. 그런데 참가가 확정된 Ada의 신청을 취소하는 테스트를 추가하니 실패합니다.
- **10번째(Green)**: Ada가 취소하면 Bo가 빈자리를 채우도록 구현합니다. 이제 테스트 다섯 개가 모두 통과합니다.
- **11번째(Refactor)**: 중복된 복사 코드를 별도 함수로 옮깁니다. 같은 테스트 다섯 개가 모두 통과하고, 여전히 Bo가 자리를 받습니다.

이 다섯 테스트는 반환값만 비교합니다. `copy_state`가 list를 복사하지 않고 입력을 그대로 돌려줘도 모두 통과합니다. 함수를 호출한 직후에도, 반환된 list를 수정한 뒤에도 원본이 그대로인지는 완성본의 `tests/test_workshop.py`에 있는 `test_operations_preserve_input_and_return_independent_lists`에서 따로 검사합니다.

실행 기록에 나온 코드는 입력이 올바르다고 가정합니다. 완성본 `workshop.py`는 contract에 명시한 입력 조건도 검사합니다. 브라우저는 저장된 기록을 보여 주며 Python이나 pytest를 직접 실행하지 않습니다. [실행 기록 파일]({{ site.baseurl }}/assets/data/cleancode/tdd-runs.json)에는 사용한 명령, 버전, 결과, 코드가 들어 있습니다.

## 6. 첫 신청부터 정원 초과까지 하나씩 구현하기

이번에는 ZIP을 푼 폴더에서 [첫 테스트]({{ site.baseurl }}/assets/code/clean-code-tdd/test_practice.py)를 실행해 보세요. 5절의 기록과 달리 정원이 찬 경우보다 중복 신청을 먼저 확인합니다. 테스트를 추가하는 순서가 달라도 신청 규칙은 같습니다.

```bash
python -m pytest -q test_practice.py
```

이 파일은 pytest가 기본으로 검사하는 `tests/` 폴더 밖에 있습니다. `register`도 완성본인 `workshop.py`가 아니라 [practice.py]({{ site.baseurl }}/assets/code/clean-code-tdd/practice.py)에서 가져옵니다. 지금은 이 함수가 명단을 복사해 그대로 돌려주기만 합니다. 그래서 `["A"]`를 기대한 자리에 빈 list가 나와 테스트가 실패합니다. 이 실습의 첫 Red입니다.

처음에는 빈자리가 있을 때 신청자를 확정 명단에 넣는 경우부터 구현합니다. `new_workshop(2)`는 정원이 두 명이고 `confirmed`와 `waiting`이 모두 빈 새 상태를 만듭니다. 테스트에서는 A가 신청했을 때 확정 명단에 A가 들어가고 대기 명단은 비어 있는지 확인합니다.

```python
from workshop import new_workshop
from practice import register


def test_first_registration():
    actual = register(new_workshop(2), "A")
    assert actual == {
        "capacity": 2,
        "confirmed": ["A"],
        "waiting": [],
    }
```

`practice.py`의 `return updated` 바로 위에 `updated["confirmed"].append(participant_id)`를 한 줄 추가하고 같은 명령을 다시 실행해 보세요. 첫 테스트를 통과합니다. 그런데 A가 실수로 두 번 신청하면 어떻게 될까요?

아래 함수 중 첫 번째만 `test_practice.py` 끝에 추가하고 다시 실행해 보세요. A가 두 번 등록돼서 테스트가 실패했는지 확인한 뒤 `practice.py`를 고칩니다. 기존 테스트는 그대로 두고 나머지 두 테스트도 하나씩 추가하면서 같은 과정을 반복하세요. 새 테스트를 처음부터 통과했다면 이미 구현한 규칙만으로 그 경우까지 처리할 수 있는지 살펴보세요. Red를 만들려고 잘 작동하는 코드를 일부러 망가뜨릴 필요는 없습니다.

```python
def test_duplicate_registration_changes_nothing():
    once = register(new_workshop(2), "A")
    twice = register(once, "A")
    assert twice == {
        "capacity": 2,
        "confirmed": ["A"],
        "waiting": [],
    }


def test_waiting_duplicate_changes_nothing():
    before = {
        "capacity": 1,
        "confirmed": ["A"],
        "waiting": ["B"],
    }
    assert register(before, "B") == {
        "capacity": 1,
        "confirmed": ["A"],
        "waiting": ["B"],
    }


def test_registration_at_capacity_joins_waiting():
    full = register(new_workshop(1), "A")
    actual = register(full, "B")
    assert actual == {
        "capacity": 1,
        "confirmed": ["A"],
        "waiting": ["B"],
    }
```

앞의 두 테스트는 참가가 확정된 사람과 대기 중인 사람이 다시 신청하는 경우를 각각 확인합니다. 따라서 새 ID를 넣기 전에 두 명단을 모두 확인해야 합니다. 마지막 테스트에서는 정원이 찼을 때 신청자를 어느 명단에 넣어야 하는지 확인합니다. 여기서 **boundary**, 즉 경계는 확정 인원이 정원과 같아지는 지점입니다. 정원이 한 명이고 이미 한 명이 확정이라면 다음 신청자는 대기해야 합니다. 빈자리가 있는 경우만 검사하면 확정 인원을 정원과 비교할 때 `<` 대신 `<=`를 써도 알아차릴 수 없습니다.

이 테스트들은 내부 코드를 특정한 방식으로 나누라고 요구하지 않습니다. 인자 두 개를 받는 함수로 시작하고, 예제를 추가하며 필요한 역할이 드러나면 구현을 정리할 수 있습니다. 지금 필요한 동작과 관계없는 구조까지 미리 만들 필요는 없습니다.

<details markdown="1">
<summary>입력 검사와 명단 배치 규칙을 구분해서 읽기</summary>

아래 예제는 `validate_state`로 상태를 검사하고 참가자 ID가 올바른지 확인한 뒤, 중복 신청을 걸러 내고 어느 명단에 넣을지 결정합니다. `register_worked`를 참고해 실습 코드를 고칠 때는 `practice.py`의 함수 이름을 `register`로 유지하세요. 테스트가 이 이름으로 함수를 가져옵니다.

```python
from workshop import validate_state


def register_worked(state, participant_id):
    validate_state(state)
    if not isinstance(participant_id, str) or not participant_id:
        raise ValueError("participant_id must be a nonempty string")

    # Copy both lists: the input remains the caller's unchanged state.
    result = {
        "capacity": state["capacity"],
        "confirmed": list(state["confirmed"]),
        "waiting": list(state["waiting"]),
    }
    already_registered = (
        participant_id in result["confirmed"]
        or participant_id in result["waiting"]
    )
    if already_registered:
        return result

    if len(result["confirmed"]) < result["capacity"]:
        result["confirmed"].append(participant_id)
    else:
        result["waiting"].append(participant_id)
    return result
```

이미 신청한 ID라면 바로 반환합니다. 그러면 이후 코드에서는 중복 신청을 제외한 경우만 생각하면 됩니다. 이렇게 특정 경우에 먼저 반환해 중첩을 줄이는 패턴을 **guard clause**라고 합니다. 경우를 구분하기 쉬워질 때 쓰는 방법이지, 모든 조건문을 이렇게 고쳐야 하는 것은 아닙니다. [Fowler, *Replace Nested Conditional with Guard Clauses*](https://refactoring.com/catalog/replaceNestedConditionalWithGuardClauses.html).

</details>

## 7. 취소 테스트에서 확인할 인원수와 순서
{: id="7-취소-테스트에서는-인원수뿐-아니라-순서도-확인해야-한다" }

취소 후 확정자가 두 명이고 대기자가 한 명이라는 사실만으로는 누가 빈자리를 채웠는지 알 수 없습니다. 3절에서 대기자를 두 명 둔 이유가 여기에 있습니다. 그래야 FIFO를 적용했을 때와 LIFO를 적용했을 때 결과가 다르기 때문입니다.

**LIFO**는 *last in, first out*, 나중에 들어온 항목을 먼저 꺼내는 방식입니다. 이 방식이라면 D가 먼저 자리를 받습니다. 다른 프로그램에서는 올바른 정책일 수 있지만, 여기서 정한 contract에는 맞지 않습니다. 테스트는 요구사항을 표현해야 합니다. 익숙한 자료구조의 처리 순서라고 해서 서로 바꾸어 써도 되는 것은 아닙니다.

누가 취소했는지에 따라 결과도 달라집니다. 확정 참가자가 취소하면 대기자가 있을 때만 빈자리를 채웁니다. 대기자가 취소하면 확정 명단은 그대로 둡니다. 명단에 없는 ID라면 두 명단의 내용과 순서가 모두 같아야 합니다. 테스트에서는 함수 밖에서 확인할 수 있는 이런 결과를 검사합니다. 내부 helper를 몇 번 호출해야 하는지까지 정할 필요는 없습니다.

<details markdown="1">
<summary>겉의 dict만 복사하면 안 되는 이유</summary>

```python
before = {
    "capacity": 2,
    "confirmed": ["A"],
    "waiting": [],
}
shallow = dict(before)
shallow["confirmed"].append("B")
assert before["confirmed"] == ["A", "B"]
```

`dict(before)`는 바깥 dict를 새로 만들지만 안쪽 list는 공유합니다. **Aliasing**은 서로 다른 참조가 같은 object를 가리키는 경우를 뜻합니다. 어느 참조로 `append`를 호출해도 같은 list가 바뀝니다. Python의 단순 대입 자체는 object를 복사하지 않습니다. [Python, *copy - Shallow and deep copy operations*](https://docs.python.org/3/library/copy.html).

`register_worked`처럼 각 list를 따로 복사하면 이 상태 구조에서는 충분합니다. List의 원소가 내용을 바꿀 수 없는 문자열이기 때문입니다. 더 복잡하게 중첩된 모든 구조에 그대로 적용할 수 있는 deep-copy 방법이라는 뜻은 아닙니다. List처럼 그 자리에서 내용을 바꿀 수 있는 object를 **mutable**하다고 합니다. 문자열은 내용을 그 자리에서 바꿀 수 없으므로 **immutable**합니다.

입력을 바꾸지 않는 것은 이 예제에서 선택한 API의 약속입니다. 입력을 바꾸는 API를 TDD로 개발할 수도 있습니다. 그때는 바뀌어야 하는 상태를 테스트로 확인해야 합니다.

</details>

## 8. 이름과 함수의 역할을 정리하는 기준

이름이 분명하면 역할을 알아내기 위해 읽어야 하는 코드가 줄어듭니다. `participant_id`는 화면에 보여 줄 이름이 아니라 식별자라는 점을 드러냅니다. `confirmed`와 `waiting`은 `list1`과 `list2`가 감추는 두 명단의 역할을 설명합니다. PEP 8도 외부에 공개하는 이름은 내부 구현 방식보다 사용자가 쓰는 방식에 맞추라고 권합니다. [PEP 8, *Naming conventions*](https://peps.python.org/pep-0008/#naming-conventions).

**Cohesion**은 한곳에 모아 둔 역할들이 얼마나 밀접하게 관련되어 있는지를 말합니다. 신청 여부를 검사하고 어느 명단에 넣을지 판단하는 일은 같은 워크숍 규칙에 속합니다. 터미널에 출력할 문장을 만드는 일은 목적이 다릅니다. **Coupling**은 코드 사이의 의존 관계입니다. 규칙을 계산하는 함수가 특정 파일을 직접 열면, 그 규칙을 테스트할 때 파일도 준비해야 합니다.

파일을 다루는 코드를 분리하면 신청 규칙이 잘 보입니다. 남은 코드도 더 잘게 나누면 읽기 편해질까요? `is_registered(state, participant_id)`는 반복해서 확인하는 조건에 의미 있는 이름을 붙여 줍니다. 반면 `do_part_two`라는 helper는 코드를 한 번 더 찾아 들어가게 할 뿐, 그 함수의 역할은 알려 주지 못합니다. Fowler의 *Extract Function*은 함수를 추출하는 방법을 보여 줍니다. 어떤 코드를 별도 함수로 만들지는 그 함수의 이름만으로 동작을 짐작할 수 있는지 생각해 보고 결정합니다. [Refactoring catalog](https://refactoring.com/catalog/extractFunction.html).

주석에는 코드만으로 쉽게 알 수 없는 정보를 남깁니다. 순서를 지켜야 하는 이유, 호환성 조건, 겉보기에는 좋아 보이는 수정이 틀리는 이유가 그 예입니다. `x += 1` 위의 “x를 증가시킨다”는 주석은 정보를 거의 더하지 않습니다. “신청한 순서대로 자리를 주기로 했으므로 맨 앞의 ID를 꺼낸다”는 주석은 이유를 설명합니다. 코드를 바꿀 때 주석도 함께 확인해야 합니다. [PEP 8, *Comments*](https://peps.python.org/pep-0008/#comments).

비슷한 코드를 너무 일찍 하나로 묶는 일에 대해 Beck은 이렇게 썼습니다.

> Duplication is a hint, not a command.

[*Canon TDD*](https://newsletter.kentbeck.com/p/canon-tdd). 중복은 살펴볼 단서이지, 무조건 없애라는 명령은 아니라는 뜻입니다. 비슷해 보이는 식도 서로 다른 정책을 구현하고 있어서 나중에 따로 바뀔 수 있습니다. 반대로 같은 워크숍 규칙이 여러 곳에 반복되면 수정할 때 일부를 놓치기 쉽습니다. 모양이 비슷한지보다 같은 이유로 바뀌는 코드인지가 중요합니다.

### 함수를 짧게 나누면 고치기도 쉬울까요?

한 자리가 났을 때 실행하는 코드가 `confirmed.append(waiting.pop(0))`라고 해 봅시다. Python에서 `pop(0)`은 첫 항목을 꺼내서 돌려주고, `append`는 그 항목을 다른 명단 끝에 붙입니다. 먼저 신청한 사람이 먼저 자리를 받는지 확인하려면 어느 부분을 보면 될까요?

<details markdown="1">
<summary>같은 빈자리를 채우는 세 가지 구현에 똑같은 테스트를 적용해 보기</summary>

세 함수는 원본 명단을 복사하고 취소한 사람을 뺀 뒤에 호출합니다. 따라서 각 함수가 직접 수정하는 두 명단은 **복사본**입니다. 대기자가 없으면 자리를 비워 둡니다.

A, B, C의 코드 블록을 차례로 복사해 `tests/test_designs.py` 한 파일에 넣어 보세요. C의 마지막에 있는 테스트가 세 함수를 모두 호출합니다. 프로젝트 폴더에서 `python -m pytest -q tests/test_designs.py`로 실행할 수 있습니다.

**A. 한 함수 안에서 처리합니다.** 어느 위치에서 ID를 꺼내는지 바로 보입니다. 이 규칙을 쓰는 곳이 하나뿐이라면 이 정도면 충분합니다.

```python
def fill_inline(confirmed, waiting):
    if waiting:
        confirmed.append(waiting.pop(0))
```

**B. 연산마다 함수를 만듭니다.** 이제는 명단의 어느 쪽에서 ID를 꺼내고 어디에 넣는지 알려면 `take`와 `put`의 정의까지 찾아가야 합니다.

```python
def take(items):
    return items.pop(0)


def put(items, item):
    items.append(item)


def fill_fragmented(confirmed, waiting):
    if waiting:
        put(confirmed, take(waiting))
```

**C. 누구 차례인지 결정하는 부분만 분리합니다.** 호출하는 쪽은 다음 대기자를 요청하고, helper가 누구를 고를지 결정합니다. 서로 다른 두 기능에서 늘 같은 순서로 대기자를 골라야 한다면, 나중에 규칙이 바뀌어도 한 곳만 고치면 됩니다.

```python
def take_next_in_line(waiting):
    return waiting.pop(0)


def fill_by_policy(confirmed, waiting):
    if waiting:
        confirmed.append(take_next_in_line(waiting))


def test_one_seat_three_designs():
    for fill in (fill_inline, fill_fragmented, fill_by_policy):
        confirmed, waiting = ["B"], ["D", "C"]
        fill(confirmed, waiting)
        assert confirmed == ["B", "D"]
        assert waiting == ["C"]
```

ID순으로는 C가 앞서지만 먼저 신청한 사람은 D입니다. 반복문을 한 번 돌 때마다 두 명단을 새로 만듭니다. 그래야 첫 함수가 D를 확정 명단에 넣은 뒤에도 다음 함수가 똑같은 조건에서 시작할 수 있습니다. 테스트는 누가 빈자리를 채웠고 누가 남았는지만 확인합니다. `take_next_in_line`을 호출했는지는 묻지 않으므로 함수를 분리하기 전에도 같은 테스트를 쓸 수 있습니다.

</details>

이번에는 참가자에게 나눠 줄 명찰을 인쇄할 때도 지금은 명단 맨 앞에서부터 한 명씩 꺼낸다고 해 봅시다. 나중에 명찰을 부서별로 모아서 인쇄하기로 해도 대기자가 자리를 받는 순서는 바뀌면 안 됩니다. 두 곳 모두 `pop(0)`을 쓴다는 이유만으로 같은 함수에 맡기면, 명찰 출력 순서를 바꾸다가 엉뚱하게 대기 순서까지 바꿀 수 있습니다.

Helper를 따로 테스트하기는 쉬워져도 그 함수를 호출하는 코드는 오히려 읽기 어려워질 수 있습니다. 코드 한 줄을 다른 함수로 옮겼을 뿐인데 여러 테스트가 한꺼번에 실패한다면 무엇을 확인하는 테스트인지 살펴보세요. 약속한 결과를 검사하나요, 아니면 예전 코드가 그 결과를 내던 과정까지 똑같아야 하나요?

## 9. Refactoring에서 유지해야 하는 동작
{: id="9-refactoring은-약속한-동작을-유지한다" }

Fowler의 정의에는 다음 표현이 들어 있습니다.

> without changing its observable behavior.

[*Refactoring*](https://refactoring.com/). 외부에서 관찰할 수 있는 동작은 바꾸지 않는다는 뜻입니다.

예를 들어 이 API를 쓰는 사람은 함수가 어떤 명단을 어떤 순서로 돌려주는지, 잘못된 입력에 어떤 오류를 내는지, 원본을 바꾸는지 확인할 수 있습니다. 함수 안에서만 쓰는 변수의 이름을 고쳐도 이 결과들은 달라지지 않습니다. 하지만 맨 먼저 신청한 대기자 대신 마지막 신청자에게 자리를 주면 동작이 달라집니다. 코드가 짧아졌더라도 refactoring이라고 할 수 없습니다.

실제로는 테스트를 통과시킨 뒤, 구조 한 부분을 바꾸고, 다시 테스트하고, diff를 읽는 식으로 진행합니다. **Diff**는 두 버전 사이에서 달라진 줄을 보여 줍니다. **Private helper**는 외부 코드에 사용을 약속한 함수가 아니라 내부 구현에 쓰는 보조 함수입니다. Python에서는 흔히 이름 앞에 underscore를 붙여 표시하지만, 접근을 막는 문법은 아닙니다. 테스트가 helper의 이름이나 호출 방식에 의존하면 올바른 refactoring에도 실패할 수 있습니다. 공개된 규칙 자체를 바꾸려는 경우에는 명세와 테스트를 함께 검토하고, 기능 변경이나 버그 수정으로 분명히 구분합니다.

5절의 Refactor 단계에서는 입력이 올바르다고 가정하고 두 명단을 복사했습니다. 완성본 `workshop.py`에서는 복사하기 전에 상태도 검사합니다. `register`와 `cancel`에 모두 필요한 두 작업을 `copy_state`로 묶었습니다.

```python
from workshop import validate_state


def copy_state(state):
    """Validate state and return a copy with independent nested lists."""
    validate_state(state)
    return {
        "capacity": state["capacity"],
        "confirmed": state["confirmed"].copy(),
        "waiting": state["waiting"].copy(),
    }
```

`register`와 `cancel`은 이 helper를 호출한 뒤 각자의 규칙을 처리합니다. 참가자 ID 검사와 확정, 대기 명단에 누구를 넣을지 결정하는 코드는 각 함수에 남습니다. 공통 준비 코드를 한곳으로 옮겨도 자리를 받는 사람은 달라지지 않습니다. [Fowler, *Extract Function*](https://refactoring.com/catalog/extractFunction.html).

<div class="cleancode-figure-desktop">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-04-refactor.svg" alt="register와 cancel에서 공통으로 하던 상태 검사와 명단 복사를 copy_state로 옮깁니다. 신청과 취소 규칙은 각 함수에 남습니다." width="960" height="810">
</div>
<div class="cleancode-figure-mobile">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-04-refactor-mobile.svg" alt="register와 cancel에서 공통으로 하던 상태 검사와 명단 복사를 copy_state로 옮깁니다. 신청과 취소 규칙은 각 함수에 남습니다." width="480" height="1300">
</div>
*Figure 4. 두 함수에서 반복하던 상태 검사와 두 list의 복사를 공통 helper인 `copy_state`로 옮깁니다. 참가자 ID 검사와 신청, 취소 규칙은 각 함수에 남습니다. 연결선은 추출한 코드와 호출의 관계를 나타냅니다.*

조건문의 중첩을 줄이는 것도 refactoring의 한 예입니다. 이미 신청한 ID를 다시 받은 경우처럼 추가할 일이 없으면 바로 반환합니다. 그러면 이후 코드에서는 나머지 경우만 다루면 됩니다. 6절의 **guard clause**를 적용한 경우입니다. 아래 실습에서는 Figure 4처럼 별도 함수를 만드는 대신 조건문의 구조만 바꿔서 두 버전의 결과를 비교합니다.

{% include interactive/article-lab.html id="cleancode-refactor" %}

**정원이 차면 B는 대기**를 선택해 보세요. 중첩 조건문을 쓰든 guard clause를 쓰든 A는 확정 명단에, B는 대기 명단에 들어갑니다. 6절에서는 빈자리가 있는지(`<`) 확인했습니다. 이 실습의 JavaScript 코드는 반대로 정원이 찼는지(`>=`) 확인합니다. **오류 버전 (잘못된 경계)**을 선택해 보세요. `>=`를 `>`로 바꾸면 확정 인원과 정원이 같을 때도 빈자리가 있다고 판단해 B의 참가까지 확정합니다.

결과가 다른 예가 하나만 있어도 두 구현이 다르다는 사실을 알 수 있습니다. 반대로 네 가지 예에서 결과가 모두 같아도, 허용하는 모든 입력에서 두 구현이 같다고 증명한 것은 아닙니다.

## 10. 테스트의 초기 조건을 분명하게 드러내는 방법
{: id="10-테스트도-준비한-상황이-잘-보여야-한다" }

같은 준비 코드가 계속 반복되면 테스트가 무엇을 확인하는지 파악하기 어렵습니다. 그렇다고 준비 과정을 helper 안에 지나치게 감춰도 초기 조건을 알기 어렵지요. pytest의 **fixture**는 테스트에 필요한 데이터나 자원을 준비합니다. 테스트 함수의 인자로 fixture 이름을 지정하면 pytest가 해당 함수를 실행해 반환값을 넘겨줍니다.

```python
import pytest
from workshop import cancel


@pytest.fixture
def full_workshop():
    return {
        "capacity": 2,
        "confirmed": ["A", "B"],
        "waiting": ["C", "D"],
    }


def test_waiting_cancellation_keeps_confirmed(full_workshop):
    actual = cancel(full_workshop, "C")
    assert actual["confirmed"] == ["A", "B"]
    assert actual["waiting"] == ["D"]
```

`@pytest.fixture`는 **decorator**입니다. 바로 아래 함수에 표시나 동작을 추가하는 Python 문법입니다. 여기서는 그 함수를 fixture로 등록합니다. **Test suite**는 실행할 테스트들의 모음입니다.

Fixture의 **scope**는 pytest가 반환된 값을 언제까지 재사용할지 정합니다. 기본값인 `function` scope에서는 이 fixture를 요청하는 테스트마다 함수를 다시 호출합니다. 위 함수는 호출할 때 dict와 list를 새로 만들므로 테스트끼리 데이터를 공유하지 않습니다. 다만 scope가 object를 자동으로 복사해 주는 것은 아닙니다. 전역 list를 반환하는 fixture라면 그 list는 여전히 공유됩니다. [pytest, *How to use fixtures*](https://docs.pytest.org/en/stable/how-to/fixtures.html).

**Parametrization**을 쓰면 같은 테스트 함수를 여러 입력에 대해 실행할 수 있습니다. 다음 테스트는 정원으로 허용하지 않는 값을 하나씩 넣어 봅니다.

```python
import pytest
from workshop import new_workshop


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_invalid_capacity_is_rejected(capacity):
    with pytest.raises(ValueError):
        new_workshop(capacity)
```

`with pytest.raises(ValueError):`는 들여쓴 코드에서 `ValueError`가 발생해야 한다는 검사입니다. 예외가 발생하지 않거나 다른 종류의 예외가 발생하면 테스트가 실패합니다. 입력 사례의 값은 자동으로 복사되지 않으므로, list나 dict를 바꾸는 테스트에서는 공유 여부에도 주의해야 합니다. [pytest parametrization](https://docs.pytest.org/en/stable/how-to/parametrize.html), [exception 검사](https://docs.pytest.org/en/stable/getting-started.html#assert-that-a-certain-exception-is-raised).

**Isolation**은 어떤 테스트가 다른 테스트의 실행 순서나 남겨 둔 데이터에 의존하지 않는다는 뜻입니다. 매번 새로 준비한 상태를 쓰고, 숨겨진 전역 list를 없애고, 임시 파일을 나누면 이를 지키기 쉽습니다. 테스트는 검사하려는 동작 때문에 실패해야 합니다. 다른 테스트가 준비 데이터를 바꾸었기 때문에 실패한다면 원인을 파악하기가 어려워집니다.

## 11. 워크숍 규칙과 파일 작업 분리하기
{: id="11-규칙을-계산하는-코드와-파일-작업을-나누자" }

점심시간에 접수처에서 프로그램을 종료했다가 오후에 다시 실행한다고 해 봅시다. A와 B는 참가가 확정됐고, 대기자 중에는 D가 C보다 먼저 신청했습니다. 오후에도 D가 C보다 앞에 있어야 합니다. 신청을 받을 때 순서를 올바르게 정했는지, 파일에 저장했다가 다시 읽어도 그 순서가 유지되는지 따로 테스트하면 어느 쪽에서 문제가 생겼는지 알기 쉽습니다.

파일을 읽고 쓰는 일은 **I/O**, 즉 input/output입니다. 함수의 인자와 반환값 외에 외부 자원을 사용합니다. 파일이 없거나 권한이 없어서 실패할 수도 있습니다. C를 대기자로 넣을지 결정하는 데 파일 이름을 알 필요는 없습니다.

신청과 취소를 처리하는 함수는 입력을 바꾸지 않고 파일도 읽거나 쓰지 않습니다. 주어진 값만으로 결과를 계산합니다. 허용된 입력 범위에서는 이런 함수를 **pure function**이라고 합니다. 같은 입력 값이면 같은 결과를 내고, 외부에서 관찰할 수 있는 side effect가 없다는 뜻입니다. **Side effect**는 반환값 외의 관찰 가능한 변화입니다. 호출자가 가진 list를 바꾸거나, 출력하거나, 파일을 쓰는 일이 여기에 해당합니다. 여기서는 pure function이 유용하지만, TDD를 적용하려면 반드시 pure function을 써야 하는 것은 아닙니다.

저장 코드를 담은 `storage.py`는 관련 정의들을 모은 Python 파일, 즉 **module**입니다. 이 module은 상태를 **JSON**이라는 텍스트 형식으로 바꾸거나 다시 읽어 옵니다. Python의 `json` module은 encoding과 decoding을 처리합니다. 그 결과가 워크숍의 contract까지 만족하는지는 `validate_state` 같은 입력 검사 함수가 확인해야 합니다. `{"capacity": -3}`은 올바른 JSON이지만 유효한 워크숍 상태는 아닙니다. [Python JSON 문서](https://docs.python.org/3/library/json.html).

테스트에서는 실제 파일 접근을 작은 함수로 대신할 수도 있습니다. 이런 용도로 실제 함수를 대신하는 코드를 **test double**이라고 합니다. **Stub**은 미리 준비한 값을 반환하고, **spy**는 전달받은 값을 기록합니다. Figure 5에서 파일을 직접 읽고 쓰는 경로와 test double을 사용하는 경로를 비교해 보세요. [Fowler, *Test Double*](https://martinfowler.com/bliki/TestDouble.html).

<div class="cleancode-figure-desktop">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-05-boundaries.svg" alt="세 경로를 비교합니다. 첫째는 register나 cancel을 호출하고, 둘째는 JSON 파일에 저장한 뒤 다시 읽습니다. 셋째는 stub에서 받은 상태로 register를 호출한 뒤 결과를 spy에 전달합니다." width="960" height="850">
</div>
<div class="cleancode-figure-mobile">
<img src="{{ site.baseurl }}/assets/img/posts/2026-11-04-clean-code-tdd/fig-05-boundaries-mobile.svg" alt="세 경로를 비교합니다. 첫째는 register나 cancel을 호출하고, 둘째는 JSON 파일에 저장한 뒤 다시 읽습니다. 셋째는 stub에서 받은 상태로 register를 호출한 뒤 결과를 spy에 전달합니다." width="480" height="1250">
</div>
*Figure 5. 첫 번째 테스트는 파일 없이 신청과 취소 규칙을 확인합니다. 두 번째는 상태를 JSON 파일에 저장하고 다시 읽은 값이 원래 값과 같은지 확인합니다. 세 번째는 파일을 읽고 쓰는 대신 stub과 spy를 사용합니다. Stub은 미리 준비한 상태를 반환하고, spy는 `save`를 호출할 때 넘긴 값을 기록합니다.*

**Unit test**는 작은 동작 하나에 집중해 확인합니다. 여기서는 파일 없이 워크숍 API를 호출할 수 있습니다. **Integration test**는 여러 부분이 함께 작동하는지 확인합니다. 검사할 범위를 구분하는 이름이지, unit test가 반드시 함수 하나만 호출해야 한다거나 integration test가 원격 서비스에 접속해야 한다는 뜻은 아닙니다. [Fowler, *Unit Test*](https://martinfowler.com/bliki/UnitTest.html), [*Integration Test*](https://martinfowler.com/bliki/IntegrationTest.html).

파일에 저장하고 다시 읽는 과정만 검사하려고 `register`를 호출하지 않고 두 명단을 직접 적었습니다. `save_workshop`에는 복사본을 넘깁니다. 저장 함수가 입력을 바꾸더라도 기댓값은 그대로 남아야 하기 때문입니다. 저장하거나 읽으면서 대기 명단을 ID순으로 정렬하면 `["D", "C"]`가 `["C", "D"]`로 바뀌어 테스트가 실패합니다.

```python
from copy import deepcopy
from storage import load_workshop, save_workshop


def test_workshop_survives_a_json_round_trip(tmp_path):
    path = tmp_path / "workshop.json"
    expected = {"capacity": 2, "confirmed": ["A", "B"], "waiting": ["D", "C"]}

    save_workshop(path, deepcopy(expected))
    actual = load_workshop(path)

    assert actual == expected
```

실습 프로젝트에서 `python -m pytest -q tests/test_storage.py::test_workshop_survives_a_json_round_trip`를 실행하면 JSON 변환, 파일 저장과 읽기, 원래 자료형으로의 변환, 상태 검사를 한꺼번에 확인할 수 있습니다. `deepcopy`는 dict와 그 안의 list까지 복사합니다.

`tmp_path`는 이 테스트만을 위한 임시 폴더를 제공하는 기본 fixture입니다. `tmp_path / "workshop.json"`의 `/`는 임시 폴더 경로와 파일 이름을 연결하는 연산입니다. 숫자를 나누는 연산이 아닙니다. 실제 참가자 파일을 덮어쓰지 않습니다. 저장한 뒤 다시 읽어서 원래 값과 비교하는 round trip 테스트만으로는 쓰기와 읽기의 오류가 서로 상쇄되는 경우를 놓칠 수 있습니다. 프로젝트는 파일 내용과 잘못된 입력도 따로 검사합니다. [pytest, 임시 폴더와 파일](https://docs.pytest.org/en/stable/how-to/tmp_path.html).

## 12. 외부 의존성을 바꿔 끼우는 이유

신청 직후에는 화면에 새 명단이 보였는데 프로그램을 다시 켜니 예전 명단이 나왔다고 합시다. 앞의 테스트로 확인한 건 파일에 쓴 내용을 그대로 읽어 올 수 있다는 점입니다. 그런데 신청을 처리하는 코드가 저장 함수에 **예전 명단**을 넘겨도 그 테스트는 통과합니다. 이번에는 저장 함수를 호출할 때 실제로 어떤 명단을 넘겼는지 확인해야 합니다.

함수가 동작하는 데 필요한 다른 함수나 외부 자원을 **dependency**라고 합니다. 예를 들어 시작 상태를 파일에서 읽어 오려면 파일을 읽는 함수가 필요합니다. Python에서는 함수도 값처럼 다른 함수에 인자로 넘길 수 있습니다. 이렇게 필요한 기능을 밖에서 전달하는 방식을 **dependency injection**이라고 합니다.

```python
from workshop import register


def register_with_storage(participant_id, load, save):
    updated = register(load(), participant_id)
    save(updated)
    return updated
```

호출하는 쪽은 `load`와 `save`에 파일 이름이 아니라 함수를 넘깁니다. 위 코드에서는 `load()`로 시작 상태를 얻고, `save(updated)`에 계산된 상태를 전달합니다. 신청 규칙은 `register`에 그대로 둡니다. 전달하는 함수에 따라 실제 파일을 읽고 쓸 수도 있고, 테스트에서 준비한 값만 주고받을 수도 있습니다.

<details markdown="1">
<summary>일반 함수로 만드는 test double</summary>

아래 테스트는 앞에서 정의한 `register_with_storage`와 같은 파일에 두세요. 내려받은 프로젝트에는 이 함수가 들어 있지 않습니다.

```python
from copy import deepcopy

from workshop import new_workshop


def test_registration_can_be_checked_without_a_file():
    saved = []

    def load_known_state():
        return new_workshop(1)

    def record_save(state):
        saved.append(deepcopy(state))

    expected = {"capacity": 1, "confirmed": ["A"], "waiting": []}
    actual = register_with_storage("A", load_known_state, record_save)
    assert saved == [expected]
    assert actual == expected
```

왜 복사본을 남길까요? `record_save`에서 `saved.append(state)`만 실행하면 나중에 대기 명단을 수정했을 때 spy에 남긴 기록까지 바뀝니다. `deepcopy`로 두 명단까지 복사해 두면 `save`를 호출한 시점의 상태를 그대로 확인할 수 있습니다. 첫 번째 assertion은 `save`를 딱 한 번 호출했는지, 그때 넘긴 값이 맞는지 확인합니다. 두 번째는 함수의 반환값을 확인합니다. 두 결과 모두 워크숍 규칙에 따라 미리 적어 둔 `expected`와 비교합니다.

위 코드에서 `load_known_state`는 stub이고, `record_save`는 spy입니다. **Fake**는 메모리에서만 동작하는 저장소처럼 간단하지만 실제로 작동하는 구현입니다. **Mock**에는 보통 어떤 함수를 어떤 인자로 호출해야 하는지까지 미리 지정합니다. 라이브러리마다 용어가 조금씩 다르므로 각 객체가 실제로 어떤 역할을 대신하는지 확인하는 편이 좋습니다. [Fowler, *Test Double*](https://martinfowler.com/bliki/TestDouble.html).

Test double만으로는 JSON 변환이나 파일 접근 권한, 실제 저장까지 확인할 수 없습니다. 반대로 파일을 사용하는 테스트만으로는 대기 순서를 결정하는 규칙에 문제가 있는지 알아내기 어려울 수 있습니다. 그래서 신청 규칙을 확인하는 테스트와 실제 파일 작업을 확인하는 테스트를 따로 둡니다.

</details>

## 13. 테스트가 통과해도 놓칠 수 있는 버그

4절에서 만든 가상환경을 활성화한 상태에서 ZIP을 **별도 폴더**에 다시 푸세요. 터미널에서 새로 푼 프로젝트 폴더로 이동해 `workshop.py`를 엽니다. `pop(0)`이 있는 줄 바로 위에 같은 깊이로 들여써서 `updated["waiting"].sort()`를 추가해 보세요. 이제는 늦게 신청해도 ID가 알파벳순으로 앞서면 먼저 자리를 받습니다. 그런데 이 버그를 넣고도 **기존 `tests/test_workshop.py`의 테스트 52개를 모두 통과했습니다.** 두 명이 대기하는 취소 테스트에서 마침 신청 순서가 ID 순서와 같았기 때문입니다.

한 명만 기다린다면 어느 쪽으로 구현해도 같은 사람이 자리를 받습니다. 두 명이면 어떨까요? A와 B는 그대로 두고, 대기자 C와 D의 순서만 바꿔서 버그를 찾아보세요.

{% include interactive/article-lab.html id="cleancode-order" %}

`CD`를 뒤집어 `DC`로 바꾸면 D에게 돌아가야 할 자리를 C가 받습니다. 이번에는 `CED`로 바꿔 보세요. C가 빈자리를 채우는 건 똑같습니다. 차이는 **남은 대기 명단**에 있습니다. 신청 순서를 지키면 `ED`인데 정렬하고 나면 `DE`입니다. 마지막 신청자에게 먼저 자리를 주거나 아예 빈자리로 두는 버전도 선택해 보세요. 각각 대기자가 최소 몇 명이면 오류가 드러날까요?

지금 내려받을 수 있는 프로젝트에는 이 버그가 다시 생겼을 때 잡아내도록 다음 **regression test**를 추가했습니다.

```python
from workshop import cancel


def test_cancel_respects_arrival_order():
    before = {
        "capacity": 2,
        "confirmed": ["A", "B"],
        "waiting": ["D", "C"],
    }
    after = cancel(before, "A")
    assert after["confirmed"] == ["B", "D"]
    assert after["waiting"] == ["C"]
```

프로젝트를 복사한 폴더에서 다음 명령을 실행해 보세요. 첫 번째는 pytest의 `-k` 옵션으로 새 테스트 하나만 빼고 실행합니다. 두 번째는 새 테스트까지 모두 실행합니다.

```bash
python -m pytest -q tests/test_workshop.py -k "not test_cancel_respects_arrival_order"
python -m pytest -q tests/test_workshop.py
```

정렬하는 코드를 넣었을 때 첫 번째 명령으로는 52개를 모두 통과하지만, 두 번째 명령으로는 52개를 통과하고 1개에 실패합니다. 정렬하는 줄을 지우면 53개를 모두 통과합니다. 차이를 만든 건 테스트 개수보다 **두 구현의 결과가 달라지는 입력**입니다.

**Code coverage**는 테스트 중 어떤 줄을 실행했는지, 조건문에서 어느 쪽으로 넘어갔는지 등을 알려 줍니다. 앞의 예처럼 잘못된 줄을 실제로 실행하고 명단까지 비교했는데도 버그를 놓칠 수 있습니다. Coverage를 보면 실행하지 않은 코드를 찾을 수 있지만, 어떤 입력을 더 넣어야 두 구현을 구별할 수 있는지까지 알 수는 없습니다. [Fowler, *Test Coverage*](https://martinfowler.com/bliki/TestCoverage.html).

일부러 오류 하나를 넣은 버전을 **mutant**라고 합니다. 이런 버전을 만들어 테스트가 어떤 실수를 잡아내는지 확인하는 방법이 **mutation testing**입니다. 아래 실습에서는 방금 확인한 정렬 버그와는 다른 네 가지 오류를 하나씩 넣어 봅니다. Python에서 이런 변형을 자동으로 만들어 주는 도구로는 [mutmut](https://github.com/boxed/mutmut)가 있습니다.

<div class="cleancode-test-matrix-wrapper" role="region" aria-labelledby="cleancode-matrix-title" tabindex="0">
<table id="cleancode-test-matrix">
<caption id="cleancode-matrix-title">테스트별로 검출할 수 있는 오류</caption>
<colgroup><col class="cc-matrix-test"><col><col><col><col></colgroup>
<thead><tr>
<th scope="col" aria-label="오류별 검사"><span class="cc-matrix-full">오류별 검사</span><span class="cc-matrix-brief" aria-hidden="true">검사</span></th>
<th scope="col" aria-label="잘못된 정원 비교"><span class="cc-matrix-full">잘못된 정원 비교</span><span class="cc-matrix-brief" aria-hidden="true">정원</span></th>
<th scope="col" aria-label="중복 신청 허용"><span class="cc-matrix-full">중복 신청 허용</span><span class="cc-matrix-brief" aria-hidden="true">중복</span></th>
<th scope="col" aria-label="마지막 신청자 우선"><span class="cc-matrix-full">마지막 신청자 우선</span><span class="cc-matrix-brief" aria-hidden="true">LIFO</span></th>
<th scope="col" aria-label="원본 상태 변경"><span class="cc-matrix-full">원본 상태 변경</span><span class="cc-matrix-brief" aria-hidden="true">입력</span></th>
</tr></thead>
<tbody>
<tr data-test="boundary"><th scope="row" aria-label="T1 - 정원이 찬 경우"><span class="cc-matrix-full">T1 - 정원이 찬 경우</span><span class="cc-matrix-brief" aria-hidden="true">T1</span></th>
<td data-detected="true" class="cc-matrix-detected"><span aria-hidden="true">●</span><span class="visually-hidden">오류 검출</span></td>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
</tr>
<tr data-test="duplicate"><th scope="row" aria-label="T2 - 중복 ID"><span class="cc-matrix-full">T2 - 중복 ID</span><span class="cc-matrix-brief" aria-hidden="true">T2</span></th>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
<td data-detected="true" class="cc-matrix-detected"><span aria-hidden="true">●</span><span class="visually-hidden">오류 검출</span></td>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
</tr>
<tr data-test="fifo"><th scope="row" aria-label="T3 - 대기 순서"><span class="cc-matrix-full">T3 - 대기 순서</span><span class="cc-matrix-brief" aria-hidden="true">T3</span></th>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
<td data-detected="true" class="cc-matrix-detected"><span aria-hidden="true">●</span><span class="visually-hidden">오류 검출</span></td>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
</tr>
<tr data-test="nonmutation"><th scope="row" aria-label="T4 - 입력 보존"><span class="cc-matrix-full">T4 - 입력 보존</span><span class="cc-matrix-brief" aria-hidden="true">T4</span></th>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
<td data-detected="false"><span aria-hidden="true">-</span><span class="visually-hidden">이 테스트로는 검출하지 못함</span></td>
<td data-detected="true" class="cc-matrix-detected"><span aria-hidden="true">●</span><span class="visually-hidden">오류 검출</span></td>
</tr>
</tbody>
</table>
</div>
<div class="cleancode-matrix-mobile-key">
<p><strong>T1</strong> 정원이 찬 경우</p>
<p><strong>T2</strong> 중복 ID</p>
<p><strong>T3</strong> 대기 순서</p>
<p><strong>T4</strong> 입력 보존</p>
</div>
<p class="cleancode-matrix-legend"><strong>● 오류 검출:</strong> 해당 오류를 넣으면 테스트가 실패합니다. <strong>-</strong> 이 테스트만으로는 해당 오류를 검출하지 못합니다.</p>

*Table 1. 아래 실습의 테스트 여섯 개 중 오류를 하나라도 찾아낸 네 개만 표에 표시했습니다. 빈자리가 있을 때 신청하는 테스트와 대기 중인 사람이 취소하는 테스트는 네 가지 오류 중 어느 것을 넣어도 통과합니다.*

{% include interactive/article-lab.html id="cleancode-tests" %}

빈자리가 있을 때 신청하는 테스트만 선택해 보세요. 어떤 결함을 놓칠까요? 중복 신청, 정원이 정확히 찬 경우, FIFO, 입력 보존 검사를 하나씩 추가하면서 어떤 입력에서 결과가 달라지는지 확인하세요. 표에 있는 결함을 모두 찾아내더라도 목록 밖의 결함이나 명세 자체의 오류까지 알 수는 없습니다.

<details markdown="1">
<summary>구체적인 예와 함께 검사할 수 있는 property</summary>

**Property**는 여러 입력에서 공통으로 성립해야 하는 성질입니다. 예를 들어 같은 ID로 두 번 신청하더라도 첫 신청 때와 명단이 같아야 합니다. 이처럼 연산을 다시 적용해도 결과가 같으면 그 연산을 **idempotent**하다고 합니다. 중복 신청과 정원 제한을 모두 검사해도 대기자 순서까지 확인할 수는 없습니다.

초기 명단에 넣을 ID를 A, B, C로, 정원을 1명, 2명, 3명으로 한정하면 규칙에 맞는 두 명단을 순서까지 고려해 모두 나열할 수 있습니다. 각 상태에서 세 ID와 명단에 없는 다른 ID 하나로 신청과 취소를 각각 실행한 뒤 invariant가 유지되는지 검사합니다. 이 결과는 검사한 상태와 연산에만 적용됩니다.

취소로 생긴 빈자리를 채우지 않는 버그는 대기자가 한 명만 있어도 드러납니다. 맨 마지막 대기자에게 먼저 자리를 주는 버그는 두 명이 있어야 알 수 있습니다. 대기자가 없으면 두 버그 모두 드러나지 않습니다.

아예 결과를 확인하지 않는 테스트도 생각해 볼 수 있습니다.

```python
from workshop import cancel


def test_executes_but_checks_nothing():
    cancel({"capacity": 1, "confirmed": ["A"], "waiting": ["B"]}, "A")
```

예상하지 못한 예외가 발생하면 이 테스트도 실패합니다. 하지만 틀린 명단을 반환하기만 하면 그대로 통과합니다.

</details>

## 14. 테스트가 없는 기존 코드부터 고쳐야 한다면

앞에서는 워크숍 신청 규칙을 보고 어떤 결과가 나와야 하는지 정했습니다. 그런데 테스트도 없고 규칙을 제대로 적어 놓은 문서도 없는 프로그램을 넘겨받았다면 어떨까요? 어떤 결과가 맞는지 바로 알기는 어렵습니다. 그래도 refactoring을 할 때 한 가지는 확인할 수 있습니다. 코드를 정리하다가 기존 동작까지 바꾸지는 않았을까요?

구조를 바꾸기 전에 다른 코드에서 호출하는 함수 하나를 골라, 같은 입력을 넣을 때마다 어떤 결과가 나오는지 확인합니다. 그 결과를 테스트의 기댓값으로 적어 두면 나중에 동작이 달라졌을 때 알아챌 수 있습니다. 이런 테스트를 **characterization test**라고 합니다. 기존 동작이 옳은지는 따로 판단해야 합니다. Alberto Savoia는 Michael Feathers가 제시한 이 개념을 [*Working Effectively With Characterization Tests*](https://www.artima.com/weblogs/viewpost.jsp?thread=198296)에서 직접 작성한 예제로 설명합니다.

현재 코드에서는 C가 먼저 신청했는데도 D에게 자리를 준다고 합시다. 처음 characterization test에는 그 사실을 기록해 구조 변경과 동작 변경을 따로 확인할 수 있습니다. 합의한 요구사항이 FIFO라면 기존의 LIFO assertion을 검토해 고치거나 제거하고, C를 기대하는 테스트에 맞춰 동작을 의도적으로 수정합니다. 서로 모순되는 두 assertion을 그대로 두면 둘 다 통과시킬 수 없습니다. 버그까지 포함해 기존 동작을 유지하는 일과 버그를 수정하는 일은 다릅니다. 테스트 이름과 변경 설명에서도 구별해 두는 편이 좋습니다.

처음에는 동작 하나를 고르고 그 동작을 확인하는 데 필요한 입력만 준비합니다. 파일 접근 때문에 규칙만 검사하기 어렵다면 필요한 만큼 분리해 테스트할 수 있게 만듭니다. 모든 module을 다시 짜면서 업무 규칙까지 동시에 바꾸지는 않습니다. 기존 코드를 test-first로 만들었다고 할 수는 없지만, 동작을 유지하는 작은 변경은 지금부터 적용할 수 있습니다. [Fowler, *Refactoring*](https://refactoring.com/).

<details markdown="1">
<summary>도구를 도입하고 함수를 나누는 것만으로는 해결되지 않는 문제</summary>

Formatter는 들여쓰기를 일정하게 만들 수 있지만 어떤 취소 규칙이 필요한지는 정하지 못합니다. **Type hint**는 `participant_id: str`처럼 기대하는 자료형을 적는 표시입니다. 이것만으로 실행 중의 값이 자동 검사되지는 않습니다. [Python typing 문서](https://docs.python.org/3/library/typing.html)도 이 점을 명시합니다. 함수 하나를 여러 개로 나누어도 새 이름들이 의미를 설명하지 못하면 오히려 여기저기 찾아다녀야 합니다.

List에서 ID를 찾으려면 최악의 경우 모든 참가자를 확인해야 하고, list 전체를 복사할 때도 모든 항목을 거칩니다. 이 작은 순차 실행 프로그램에서는 이런 작업량이 참가자 수에 비례해 커질 수 있습니다. Helper를 더 만든다고 이 증가율이 좋아지는 것은 아닙니다. 명단이 매우 커지거나, 요청을 동시에 처리하거나, 프로그램이 중단돼도 저장한 내용을 잃지 않아야 한다면 그 요구에 맞춰 자료구조와 설계를 바꿀 수 있습니다. 필요하기 전에 모두 넣으면 이해해야 할 contract부터 늘어납니다.

</details>

## 15. 실패한 테스트를 읽고 기능 추가하기
{: id="15-실패를-읽고-작은-기능을-추가해-보자" }

{% include interactive/article-lab.html id="cleancode-quiz" %}

워크숍 명단과 코드, 실패 메시지를 보고 어떤 결과를 확인해야 정답과 오답을 구별할 수 있을지 생각해 보세요. 보기를 선택하면 해설을 읽을 수 있습니다.

### Coding task: 정원이 늘어나면 대기 순서대로 빈자리 채우기
{: id="coding-task-정원을-늘리면-대기자를-순서대로-승급시키기" }

`exercise.py`의 `increase_capacity(state, new_capacity)`를 구현합니다. 정원을 바꾸는 기능은 기존 API에 없으므로, 이 과제는 refactoring이 아니라 기능 추가입니다.

- `new_capacity`는 `bool`을 제외한 양의 정수여야 합니다.
- 현재보다 작으면 `ValueError`를 발생시키고, 같으면 상태의 값은 바꾸지 않습니다.
- 정원이 늘어나면 빈자리가 남아 있는 동안 대기 순서대로 참가를 확정합니다. 대기자가 더 없으면 남은 자리는 비워 둡니다.
- 기존 확정 명단의 순서는 유지합니다. 남은 대기자의 순서도 바꾸지 않습니다.
- 인자로 받은 상태와 그 안의 list는 바꾸지 않습니다.
- 정원이 그대로여도 새 dict와 독립적인 `confirmed`, `waiting` list를 반환합니다.
- 입력 상태는 2절의 contract를 만족해야 합니다. 잘못된 상태를 받으면 `ValueError`를 발생시킵니다.

정원이 두 명이고 확정 명단이 `["A", "B"]`, 대기 명단이 `["C", "D"]`일 때 정원을 세 명으로 늘리면 확정 명단은 `["A", "B", "C"]`, 대기 명단은 `["D"]`가 됩니다. 다섯 명으로 늘리면 대기자 두 명 모두 참가해도 한 자리가 남습니다.

구현하기 전에 어떤 경우를 확인할지 적어 보세요. 정원이 그대로일 때, 한 자리나 여러 자리가 늘어날 때, 빈자리가 대기자보다 많을 때, 대기자가 없을 때를 생각해 볼 수 있습니다. 잘못된 입력을 거부하는지, 원본을 그대로 두는지도 확인해야 합니다. 그중 하나를 골라 테스트를 작성하거나, 실습 프로젝트에 있는 테스트로 시작하세요. 다음 명령은 `-k`로 정원이 그대로인 경우만 골라 실행합니다.

```bash
python -m pytest -q exercise_tests -k same_capacity
```

처음에는 `exercise.py`의 함수가 `NotImplementedError`를 발생시킵니다. 선택한 테스트를 통과하도록 구현한 뒤, 다음 테스트를 하나씩 추가하며 이전 테스트도 함께 실행하세요. 공개 테스트 18개를 모두 실행하려면 다음 명령을 씁니다.

```bash
python -m pytest -q exercise_tests
```

아직 구현하지 않은 규칙을 검사하는 테스트는 실패할 수 있습니다. 정답은 별도 파일인 `exercise_solution.py`에 있으며 이를 import해도 작성 중인 함수를 바꾸지 않습니다. README에는 정답 코드에 같은 테스트를 적용하는 방법이 나와 있습니다. Helper 이름과 알고리즘은 자유롭게 정해도 됩니다.

<details markdown="1">
<summary>정답을 열기 전에 볼 수 있는 힌트</summary>

새 정원에서 빈자리가 몇 개인지 먼저 계산합니다. 빈자리 수와 대기자 수 중 작은 값만큼 대기 명단 앞에서 ID를 가져와 확정 명단의 복사본에 붙이고, 나머지를 새 대기 명단으로 남깁니다. Python slice를 쓰면 앞부분과 나머지를 분명히 나눌 수 있습니다.

Ed와 Ada의 참가가 확정됐고 대기 명단이 `["Di", "Bo", "Cy", "Al"]`이라고 해 봅시다. 정원을 두 명에서 네 명으로 늘리면 확정 명단은 `["Ed", "Ada", "Di", "Bo"]`, 대기 명단은 `["Cy", "Al"]`이 됩니다. 왜 Al까지 넣었을까요? Cy 혼자 남으면 대기 명단을 거꾸로 뒤집어도 결과가 같기 때문입니다. 두 명단 모두 순서까지 확인하고 원본이 그대로인지도 검사하세요.

[참고 구현]({{ site.baseurl }}/assets/code/clean-code-tdd/exercise_solution.py) / [실습 시작 코드]({{ site.baseurl }}/assets/code/clean-code-tdd/exercise.py)

</details>

## 16. Clean Code와 TDD의 효과와 한계

Interface가 분명하면 함수를 사용하는 쪽에서 내부 구현을 속속들이 알 필요가 없습니다. 테스트는 요구사항의 구체적인 예를 실행 가능한 형태로 남깁니다. Refactoring의 범위를 작게 잡으면 구조가 어떻게 바뀌었는지 검토하기도 쉽습니다. TDD에서는 다음에 필요한 동작 하나를 정하고 짧은 주기로 결과를 확인하면서 이 과정을 반복합니다.

TDD만으로 명세가 정확한지, 중요한 동작을 빠짐없이 검사했는지까지 알 수는 없습니다. 설계가 언제나 좋아지거나 모든 프로젝트에서 개발 속도가 빨라진다는 보장도 없습니다. 테스트 역시 유지하고 고쳐야 하는 코드입니다. 사소한 내부 구현에 얽매인 테스트는 동작을 그대로 유지하는 수정까지 어렵게 만듭니다. 테스트가 느리거나 결과가 들쭉날쭉해도 변경을 확인하기 어렵습니다. **Flaky test**는 검사하는 동작이 바뀌지 않았는데도 결과가 달라지는 테스트입니다. 여러 테스트가 mutable state를 공유하거나, 통제하지 않은 실행 시간에 의존할 때 이런 문제가 생길 수 있습니다. [pytest의 flaky test 설명](https://docs.pytest.org/en/stable/explanation/flaky.html)에서 이런 원인을 다룹니다.

성능, 접근성, 보안, 동시 실행은 각각의 요구사항과 적절한 검사가 필요합니다. 대기 순서 테스트를 통과했다는 사실이 이런 속성까지 검증했다는 근거는 아닙니다.

다음에 필요한 동작을 정했다면, 구현이 틀렸을 때 그 차이가 드러나는 예를 고릅니다. 테스트가 왜 실패했는지 확인한 뒤 코드를 고치고, 다음 사람이 같은 규칙을 쉽게 찾을 수 있도록 정리합니다.

## 참고문헌과 실행 자료

### 개념과 원문 인용

- [Kent Beck, *Canon TDD*](https://newsletter.kentbeck.com/p/canon-tdd) - 테스트 목록, 다음 테스트 하나, 구현 수정, 성급한 추상화를 피하는 판단.
- [Martin Fowler, *Test Driven Development*](https://martinfowler.com/bliki/TestDrivenDevelopment.html) - Red-Green-Refactor와 interface를 먼저 생각하는 방식.
- [Martin Fowler, *Refactoring*](https://refactoring.com/) - 동작을 유지하면서 구조를 바꾸는 작업.
- [Refactoring catalog: Extract Function](https://refactoring.com/catalog/extractFunction.html), [Guard Clauses](https://refactoring.com/catalog/replaceNestedConditionalWithGuardClauses.html) - 공통 코드를 함수로 분리하는 방법과 중첩된 조건문을 단순하게 만드는 방법.
- [Tim Peters, PEP 20](https://peps.python.org/pep-0020/), [PEP 8](https://peps.python.org/pep-0008/) - Python의 설계 지침, 이름, 주석.
- [Google Engineering Practices, code review 지침](https://google.github.io/eng-practices/review/reviewer/looking-for.html) - 복잡성, 기능 검토, 아직 필요하지 않은 일반화.
- [Martin Fowler, *Test Coverage*](https://martinfowler.com/bliki/TestCoverage.html), [*Test Double*](https://martinfowler.com/bliki/TestDouble.html) - coverage 해석과 테스트 대역의 구분.
- [Martin Fowler, *Unit Test*](https://martinfowler.com/bliki/UnitTest.html), [*Integration Test*](https://martinfowler.com/bliki/IntegrationTest.html) - 작은 동작과 여러 부분의 연동을 검사하는 방법. 검사할 범위를 함수 개수 하나로 정하지는 않습니다.

### 문서, GitHub, 예제 파일

- [pytest: Get Started](https://docs.pytest.org/en/stable/getting-started.html), [fixtures](https://docs.pytest.org/en/stable/how-to/fixtures.html), [parametrization](https://docs.pytest.org/en/stable/how-to/parametrize.html), [임시 파일](https://docs.pytest.org/en/stable/how-to/tmp_path.html).
- [pytest GitHub](https://github.com/pytest-dev/pytest) - runner의 구현, 테스트, 프로젝트 문서.
- [mutmut GitHub](https://github.com/boxed/mutmut) - Python mutation 도구. [Alberto Savoia의 characterization test 예제](https://www.artima.com/weblogs/viewpost.jsp?thread=198296) - 현재 동작을 관찰해 기록하는 방법.
- [Python typing 문서](https://docs.python.org/3/library/typing.html), [pytest flaky test 설명](https://docs.pytest.org/en/stable/explanation/flaky.html) - type annotation의 runtime 한계와 통제하지 않은 테스트 상태.
- [Python: copying](https://docs.python.org/3/library/copy.html), [JSON](https://docs.python.org/3/library/json.html) - 예제에서 사용하는 언어, library의 동작.
- [Python: assert 문](https://docs.python.org/3/reference/simple_stmts.html#the-assert-statement) - 조건 검사와 `AssertionError`. 일반 `assert`를 생략할 수 있는 `python -O` 옵션은 이 검사에 사용하지 않습니다.
- [전체 실습 프로젝트 ZIP]({{ site.baseurl }}/assets/code/clean-code-tdd-workshop.zip), [workshop.py]({{ site.baseurl }}/assets/code/clean-code-tdd/workshop.py), [README]({{ site.baseurl }}/assets/code/clean-code-tdd/README.md).
- [Python 개발 단계의 실제 실행 기록]({{ site.baseurl }}/assets/data/cleancode/tdd-runs.json), [구현 간 비교에 사용한 사례]({{ site.baseurl }}/assets/data/cleancode/workshop-fixtures.json).
