"""Source for the recorded TDD steps, executed by the repository asset builder.

These deliberately small snapshots use valid inputs only. The final workshop.py
also validates the complete published contract. A RED step is a failing assertion,
not an import error or an unfinished-environment error.
"""

from textwrap import dedent


START = '''\
def new_workshop(capacity):
    return {"capacity": capacity, "confirmed": [], "waiting": []}


'''

COPY = '''\
    updated = {
        "capacity": state["capacity"],
        "confirmed": state["confirmed"].copy(),
        "waiting": state["waiting"].copy(),
    }
'''

REGISTER_STUB = "def register(state, participant_id):\n" + COPY + "    return updated\n"
REGISTER_CONFIRM = "def register(state, participant_id):\n" + COPY + '''\
    updated["confirmed"].append(participant_id)
    return updated
'''
REGISTER_WAIT = "def register(state, participant_id):\n" + COPY + '''\
    if len(updated["confirmed"]) < updated["capacity"]:
        updated["confirmed"].append(participant_id)
    else:
        updated["waiting"].append(participant_id)
    return updated
'''
REGISTER_DUPLICATE = "def register(state, participant_id):\n" + COPY + '''\
    if participant_id in updated["confirmed"] or participant_id in updated["waiting"]:
        return updated
    if len(updated["confirmed"]) < updated["capacity"]:
        updated["confirmed"].append(participant_id)
    else:
        updated["waiting"].append(participant_id)
    return updated
'''
CANCEL_STUB = "\n\ndef cancel(state, participant_id):\n" + COPY + "    return updated\n"
CANCEL_WAITING = "\n\ndef cancel(state, participant_id):\n" + COPY + '''\
    if participant_id in updated["waiting"]:
        updated["waiting"].remove(participant_id)
    return updated
'''
CANCEL_COMPLETE = "\n\ndef cancel(state, participant_id):\n" + COPY + '''\
    if participant_id in updated["confirmed"]:
        updated["confirmed"].remove(participant_id)
        if updated["waiting"]:
            updated["confirmed"].append(updated["waiting"].pop(0))
    elif participant_id in updated["waiting"]:
        updated["waiting"].remove(participant_id)
    return updated
'''

TEST_CONFIRM = '''\
from workshop import new_workshop, register


def test_free_seat_is_confirmed():
    assert register(new_workshop(1), "Ada") == {
        "capacity": 1, "confirmed": ["Ada"], "waiting": []
    }
'''
TEST_WAIT = TEST_CONFIRM + '''\


def test_full_workshop_adds_to_waiting():
    state = {"capacity": 1, "confirmed": ["Ada"], "waiting": []}
    assert register(state, "Bo") == {
        "capacity": 1, "confirmed": ["Ada"], "waiting": ["Bo"]
    }
'''
TEST_DUPLICATE = TEST_WAIT + '''\


def test_duplicate_id_is_a_value_noop():
    state = {"capacity": 1, "confirmed": ["Ada"], "waiting": ["Bo"]}
    assert register(state, "Ada") == state
    assert register(state, "Bo") == state
'''
TEST_CANCEL_WAITING = TEST_DUPLICATE.replace(
    "from workshop import new_workshop, register",
    "from workshop import cancel, new_workshop, register",
) + '''\


def test_cancel_waiting_only_removes_that_id():
    state = {"capacity": 1, "confirmed": ["Ada"], "waiting": ["Bo", "Cy"]}
    assert cancel(state, "Bo") == {
        "capacity": 1, "confirmed": ["Ada"], "waiting": ["Cy"]
    }
'''
TEST_CANCEL = TEST_CANCEL_WAITING + '''\


def test_cancel_confirmed_promotes_first_waiting():
    state = {"capacity": 1, "confirmed": ["Ada"], "waiting": ["Bo", "Cy"]}
    assert cancel(state, "Ada") == {
        "capacity": 1, "confirmed": ["Bo"], "waiting": ["Cy"]
    }
'''

REFACTORED = START + '''\
def copy_state(state):
    return {
        "capacity": state["capacity"],
        "confirmed": state["confirmed"].copy(),
        "waiting": state["waiting"].copy(),
    }


def register(state, participant_id):
    updated = copy_state(state)
    if participant_id in updated["confirmed"] or participant_id in updated["waiting"]:
        return updated
    if len(updated["confirmed"]) < updated["capacity"]:
        updated["confirmed"].append(participant_id)
    else:
        updated["waiting"].append(participant_id)
    return updated


def cancel(state, participant_id):
    updated = copy_state(state)
    if participant_id in updated["confirmed"]:
        updated["confirmed"].remove(participant_id)
        if updated["waiting"]:
            updated["confirmed"].append(updated["waiting"].pop(0))
    elif participant_id in updated["waiting"]:
        updated["waiting"].remove(participant_id)
    return updated
'''


def snapshot(identifier, stage, title_en, title_ko, code, test, passed, failed,
             reason_en, reason_ko):
    return {
        "id": identifier,
        "stage": stage,
        "title": {"en": title_en, "ko": title_ko},
        "code": dedent(code),
        "test": dedent(test),
        "expected_passed": passed,
        "expected_failed": failed,
        "failure_reason": {"en": reason_en, "ko": reason_ko},
    }


SNAPSHOTS = [
    snapshot("confirm-red", "red", "A free seat should confirm Ada", "빈자리가 있을 때 Ada가 신청하면?",
             START + REGISTER_STUB, TEST_CONFIRM, 0, 1,
             "The assertion fails: confirmed is still empty.",
             "Ada가 확정 명단에 없어서 assertion이 실패합니다."),
    snapshot("confirm-green", "green", "Confirm the first participant", "첫 신청자 등록하기",
             START + REGISTER_CONFIRM, TEST_CONFIRM, 1, 0,
             "The single free-seat test passes; full workshops are not tested yet.",
             "빈자리가 있는 경우의 테스트만 통과했습니다. 정원이 찬 경우는 아직 확인하지 않았습니다."),
    snapshot("waiting-red", "red", "A full workshop needs a waiting list", "정원이 찬 뒤에 Bo가 신청하면?",
             START + REGISTER_CONFIRM, TEST_WAIT, 1, 1,
             "Bo was appended to confirmed instead of waiting.",
             "대기 명단에 있어야 할 Bo가 확정 명단에 들어갔습니다."),
    snapshot("waiting-green", "green", "Choose confirmed or waiting", "빈자리가 없으면 대기 명단에 넣기",
             START + REGISTER_WAIT, TEST_WAIT, 2, 0,
             "Both free-seat and full-workshop tests pass.",
             "빈자리가 있을 때와 정원이 찼을 때 모두 예상대로 처리했습니다."),
    snapshot("duplicate-red", "red", "Registering twice must not duplicate an ID", "이미 신청한 ID로 다시 신청하면?",
             START + REGISTER_WAIT, TEST_DUPLICATE, 2, 1,
             "An existing ID was appended again.",
             "같은 ID가 두 번 들어갔습니다."),
    snapshot("duplicate-green", "green", "Keep an existing registration unchanged", "중복 신청은 명단에 반영하지 않기",
             START + REGISTER_DUPLICATE, TEST_DUPLICATE, 3, 0,
             "The duplicate test covers IDs in confirmed and waiting.",
             "확정 명단과 대기 명단 양쪽에서 중복 신청을 확인합니다."),
    snapshot("waiting-cancel-red", "red", "Cancelling a waiting ID must remove it", "대기 중인 Bo가 신청을 취소하면?",
             START + REGISTER_DUPLICATE + CANCEL_STUB, TEST_CANCEL_WAITING, 3, 1,
             "The new waiting-cancellation assertion fails because the stub leaves Bo in the queue.",
             "Bo가 신청을 취소했는데도 대기 명단에 그대로 남았습니다."),
    snapshot("waiting-cancel-green", "green", "Remove only the cancelled waiting ID", "취소한 사람만 대기 명단에서 빼기",
             START + REGISTER_DUPLICATE + CANCEL_WAITING, TEST_CANCEL_WAITING, 4, 0,
             "The four tests pass. Confirmed cancellation and FIFO promotion have not been implemented yet.",
             "테스트 네 개를 통과했습니다. 참가가 확정된 사람이 취소할 때 빈자리를 채우는 코드는 아직 없습니다."),
    snapshot("cancel-red", "red", "Cancelling a confirmed ID must promote FIFO", "Ada가 취소하면 누구 차례일까?",
             START + REGISTER_DUPLICATE + CANCEL_WAITING, TEST_CANCEL, 4, 1,
             "Only the new confirmed-cancellation assertion fails: Ada remains confirmed instead of Bo.",
             "빈자리를 Bo가 채워야 하는데 확정 명단에는 Ada가 그대로 남았습니다."),
    snapshot("cancel-green", "green", "Remove and promote in FIFO order", "대기 순서대로 빈자리 채우기",
             START + REGISTER_DUPLICATE + CANCEL_COMPLETE, TEST_CANCEL, 5, 0,
             "All five tests pass after implementing cancellation.",
             "취소할 때 빈자리를 채우도록 코드를 고치자 테스트 다섯 개를 모두 통과했습니다."),
    snapshot("copy-refactor", "refactor", "Extract the repeated state copy", "반복되는 복사 코드를 helper로 묶기",
             REFACTORED, TEST_CANCEL, 5, 0,
             "The same five tests still pass; no requirement or test changed.",
             "복사 코드를 분리한 뒤에도 같은 테스트 다섯 개를 모두 통과했습니다."),
]
