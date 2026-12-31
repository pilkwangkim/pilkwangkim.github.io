# Clean Code / TDD workshop

Python 3.13.5 and pytest 8.4.2 were used to check this download. The code uses
only the Python standard library; pytest is its sole test dependency.

## Run the GREEN example

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

`pytest.ini` selects `tests/`, not the deliberately unfinished exercise.
On macOS and Linux, use `python3` to create the environment. After activation,
`python` selects the interpreter in that environment. On Windows, replace the
first command with `py -m venv .venv` or `python -m venv .venv`.
In PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead.
On Windows Command Prompt (`cmd.exe`), use `.\.venv\Scripts\activate.bat`.

```python
from workshop import cancel, new_workshop, register

state = new_workshop(1)
state = register(state, "Ada")
state = register(state, "Bo")
state = register(state, "Cy")
state = cancel(state, "Ada")
assert state == {"capacity": 1, "confirmed": ["Bo"], "waiting": ["Cy"]}
```

## Practice: make the first registration pass

Run `python -m pytest -q test_practice.py` explicitly. The default suite skips
this file. The first test fails because `practice.py` returns an unchanged copy.
Edit its `register` function, run again, then add one test at a time from
section 6. Leave `workshop.py` unchanged: it is the completed reference.

The regression test `test_cancel_respects_arrival_order` in
`tests/test_workshop.py` uses waiting IDs D then C. Sorting the queue before
removing its first ID breaks this case even though it passes the old 52 tests
in that file. Use `python -m pytest -q tests/test_workshop.py` to run all 53.

## State contract

- Exactly three dictionary keys: `capacity`, `confirmed`, `waiting`.
- `capacity` is a positive integer. Booleans and floats are rejected.
- Both participant lists are Python lists of exact, nonempty strings.
  Case and whitespace are preserved: `"Ada"`, `"ada"`, and `" "` are distinct
  valid IDs. This is a teaching ID contract, not a username-validation policy.
- No ID occurs twice, either within one list or across the lists.
- Confirmed count cannot exceed capacity. If waiting is nonempty, confirmed is full.
- `register` confirms a free seat or appends to waiting. Existing IDs are value no-ops.
- `cancel` removes a confirmed ID and promotes the first waiting ID, removes a
  waiting ID without another change, or leaves values unchanged for an unknown ID.
- Every operation returns a new dictionary and independent nested lists, including
  value no-ops. The input is never mutated. This is this example's design choice,
  not a requirement imposed by TDD.
- Invalid states, IDs, or capacities raise `ValueError`.

`workshop.py` is the complete implementation. `tdd_snapshots.py` contains smaller,
earlier versions with deliberately incomplete behavior and a growing test suite.
Those snapshots use valid inputs only; the final module adds state/input validation.
The repository command `python tools/build_cleancode_assets.py` executes each
snapshot in a fresh temporary directory to record real pytest outcomes.

## JSON boundary

Run section 11's round-trip test with
`python -m pytest -q tests/test_storage.py::test_workshop_survives_a_json_round_trip`.
With A and B confirmed, D joined the queue before C. Saving and loading must
preserve `["D", "C"]`. The test passes a copy to the writer to keep its expected
state independent.

```python
from storage import load_workshop, save_workshop
from workshop import new_workshop, register

save_workshop("workshop.json", new_workshop(1))
state = load_workshop("workshop.json")
save_workshop("workshop.json", register(state, "Ada"))
```

`load_workshop` parses JSON and validates the resulting state. `save_workshop`
validates before opening the destination. Missing files, malformed JSON, and
other file I/O errors propagate. The integration tests use pytest's temporary
directory fixture, `tmp_path`, and do not touch a real registration file.

This is a single-process sequential example. A successful test does not provide
file locking, atomic replacement, crash recovery, concurrent-update protection,
database transactions, authentication, or a production registration service.

## Exercise: increase capacity

Implement `increase_capacity(state, new_capacity)` in `exercise.py`.

1. An equal capacity is a value no-op.
2. A smaller capacity raises `ValueError`.
3. A larger capacity promotes as many waiting IDs as fit, in FIFO order.
4. Preserve the input and return independent lists, even for a value no-op.
5. Validate state and positive integer capacity under the same contract.

Start with the unchanged-capacity test, then run all 18 published cases:

```sh
python -m pytest -q exercise_tests -k same_capacity
python -m pytest exercise_tests -q
```

Both commands initially fail because the starter function
raises `NotImplementedError`. This exercise RED is distinct from the recorded
TDD snapshots, whose RED steps fail behavioral assertions.

A separate solution is in `exercise_solution.py`; it does not overwrite the starter.
Run exactly the same published contract tests against it:

```sh
WORKSHOP_EXERCISE_SOLUTION=1 python -m pytest exercise_tests -q
```

PowerShell: set `$env:WORKSHOP_EXERCISE_SOLUTION="1"`, run the pytest command,
then remove it with `Remove-Item Env:WORKSHOP_EXERCISE_SOLUTION`.

## 한국어 실행 안내

기본 명령 `python -m pytest -q`는 완성된 예제의 `tests/`만 실행합니다.
6절 실습은 `python -m pytest -q test_practice.py`로 시작합니다.
처음에는 A가 명단에 없어 실패합니다. `practice.py`의 함수를 고쳐 첫 테스트를
통과한 뒤 본문의 테스트를 하나씩 추가하세요.
11절의 파일 저장과 읽기를 검사하려면 다음 명령을 실행하세요.
`python -m pytest -q tests/test_storage.py::test_workshop_survives_a_json_round_trip`
대기 중인 D가 C보다 먼저 신청했다면 파일을 다시 읽은 뒤에도 D가 앞서야 합니다.

15절 과제에서는 `python -m pytest -q exercise_tests -k same_capacity`로
정원이 그대로인 경우부터 검사하세요. `python -m pytest exercise_tests -q`로
공개 테스트 18개를 모두 실행할 수 있습니다.
`exercise.py`를 구현하기 전에는 `NotImplementedError`로 실패합니다.
위의 환경 변수를 설정하면 작성한 코드를 그대로 두고 `exercise_solution.py`의
정답에 같은 테스트를 적용할 수 있습니다.

ID는 공백과 대소문자를 그대로 두고 비교합니다. 원래 상태와 두 명단은 바꾸지
않습니다. JSON 예제는 요청을 하나씩 처리하며 파일 잠금, atomic write,
동시 신청 처리는 다루지 않습니다.
