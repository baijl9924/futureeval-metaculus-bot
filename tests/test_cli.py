from __future__ import annotations

import json
from pathlib import Path

from futureeval.cli import main


def test_cli_backtest_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "bt.json"
    code = main(["backtest", "--out", str(out)])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["question_count"] == 57


def test_cli_run_live_refuses_without_token(monkeypatch) -> None:
    monkeypatch.delenv("METACULUS_TOKEN", raising=False)
    code = main(["run", "--tournament", "minibench", "--live"])
    assert code == 2
