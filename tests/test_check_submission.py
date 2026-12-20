import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from check_submission import check_line  # noqa: E402


def test_valid_rows():
    assert check_line({"id": "q1", "type": "number", "answer": 1.5}) == []
    assert check_line({"id": "q1", "type": "string", "answer": "abc"}) == []
    assert check_line({"id": "q1", "type": "date", "answer": "2026-01-31"}) == []
    assert check_line({"id": "q1", "type": "abstain"}) == []


def test_invalid_rows():
    assert check_line({"id": "", "type": "number", "answer": 1})
    assert check_line({"id": "q1", "type": "unknown", "answer": 1})
    assert check_line({"id": "q1", "type": "number", "answer": "1"})
    assert check_line({"id": "q1", "type": "number"})
    assert check_line({"id": "q1", "type": "table", "answer": [1, 2]})
