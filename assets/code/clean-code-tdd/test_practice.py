"""Run with python -m pytest -q test_practice.py; add one case at a time."""
from workshop import new_workshop
from practice import register


def test_first_registration():
    actual = register(new_workshop(2), "A")
    assert actual == {
        "capacity": 2,
        "confirmed": ["A"],
        "waiting": [],
    }
