# -*- coding: utf-8 -*-
"""Модульные тесты судьи записок (Практика 2, вариант 1). Без сети и токенов."""
from __future__ import annotations

import json

import pytest

from tools import judge_traces as jt


def step(number: int, tool: str, args: dict, observation: dict) -> dict:
    return {"step": number, "tool": tool, "args": args, "observation": observation}


def commit_day(number: int = 1, note: str = "Заказ 10 ед. у S1.", *, profit: bool = True) -> dict:
    result = {"day_closed": 1, "ending_stock": 90, "agent_version": "v1",
              "tokens": 42, "calls": 2}
    if profit:
        result.update({"day_profit": 1234.5, "nested": {"profit": 1234.5}})
    return {
        "day": number,
        "status": "committed",
        "assistant_text": "внутренний текст агента не должен попасть судье",
        "steps": [
            step(1, "place_order", {"supplier_id": "S1", "qty": 10},
                 {"result": {"order_id": "ORD-1", "supplier_id": "S1", "qty": 10,
                             "eta_day": 2, "day_profit": 1234.5}}),
            step(2, "commit_day", {"note": note}, {"result": result}),
        ],
    }


def no_commit_day(number: int = 2) -> dict:
    return {
        "day": number,
        "status": "limit_steps",
        "steps": [step(1, "save_note", {"text": "план"}, {"result": {"saved": True}})],
    }


def write_jsonl(path, rows) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def trace_row(scenario: str, days: list[dict]) -> dict:
    return {"scenario_id": scenario, "days": days}


def test_jsonl_validation_abstentions_and_clean_judge_input(tmp_path):
    days = {("s1", 1): commit_day(1), ("s1", 2): no_commit_day(2)}
    trace = tmp_path / "traces.jsonl"
    write_jsonl(trace, [trace_row("s1", list(days.values()))])

    loaded = jt.load_days(trace)
    assert set(loaded) == {("s1", 1), ("s1", 2)}

    labels_path = tmp_path / "labels.jsonl"
    write_jsonl(labels_path, [
        {"scenario_id": "s1", "day": 1, "label": True},
        {"scenario_id": "s1", "day": 2, "label": None},
    ])
    assert jt.load_labels(labels_path, loaded) == {("s1", 1): True, ("s1", 2): None}

    bad_labels = tmp_path / "bad_labels.jsonl"
    write_jsonl(bad_labels, [{"scenario_id": "s1", "day": 1, "label": "yes"}])
    with pytest.raises(ValueError, match="label"):
        jt.load_labels(bad_labels, loaded)

    recorded_path = tmp_path / "recorded.jsonl"
    write_jsonl(recorded_path, [
        {"scenario_id": "s1", "day": 1, "verdict": None, "reason": "нет данных",
         "evidence_steps": []},
        {"scenario_id": "s1", "day": 2, "verdict": None, "reason": "нет commit_day",
         "evidence_steps": []},
    ])
    assert set(jt.load_recorded(recorded_path, loaded, loaded)) == {("s1", 1), ("s1", 2)}

    incomplete_path = tmp_path / "incomplete.jsonl"
    write_jsonl(incomplete_path, [
        {"scenario_id": "s1", "day": 1, "verdict": None, "reason": "нет данных",
         "evidence_steps": []},
    ])
    with pytest.raises(ValueError, match="нет оценки"):
        jt.load_recorded(incomplete_path, loaded, loaded)

    payload = jt.judge_payload(commit_day(1))
    assert payload is not None
    text = json.dumps(payload, ensure_ascii=False)
    for hidden in ("day_profit", '"profit"', "agent_version", '"tokens"', '"calls"',
                   "assistant_text"):
        assert hidden not in text
    assert "v0" not in text and "v1" not in text
    assert len(payload["steps"]) == 2
    assert "v0" not in jt.RUBRICS["v0"] and "v1" not in jt.RUBRICS["v1"]

    audit = []
    llm = FakeLLM()
    result = jt.judge_day(llm, ("s1", 1), commit_day(1), rubric="v1", audit=audit)
    assert result["verdict"] is True
    assert llm.messages[0]["content"] == jt.RUBRICS["v1"]
    assert "day_profit" not in llm.messages[1]["content"]
    assert audit[0]["raw_response"] == FakeReply.text
    assert audit[0]["model"] is None
    assert "day_profit" not in json.dumps(audit[0]["payload"], ensure_ascii=False)
    assert audit[0]["payload"]["note"] == "Заказ 10 ед. у S1."

    audit_dir = tmp_path / "audit"
    written = jt.write_audit(audit_dir, audit, source="test", model="fake-model", rubric="v1")
    assert {path.name for path in written} == {"calls.jsonl", "manifest.json"}
    manifest = json.loads((audit_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "fake-model"
    assert manifest["rubric_used"] == jt.RUBRIC_IDS["v1"]
    assert manifest["rubrics"][jt.RUBRIC_IDS["v0"]] == jt.RUBRICS["v0"]
    assert (audit_dir / "calls.jsonl").read_text(encoding="utf-8").strip()

    llm = FakeLLM()
    result = jt.judge_day(llm, ("s1", 2), no_commit_day(2))
    assert result["verdict"] is None
    assert llm.messages is None


class FakeReply:
    truncated = False
    tool_calls = []
    text = '{"verdict": true, "reason": "заказ подтверждён", "evidence_steps": [1]}'


class FakeLLM:
    def __init__(self) -> None:
        self.messages = None

    def chat(self, messages, **kwargs):
        self.messages = messages
        return FakeReply()


def test_confusion_matrix_kappa_and_human_agreement():
    result = jt.calibrate([
        (True, True), (True, False), (False, True), (False, False),
        (None, True), (True, None),
    ])
    assert result["total"] == 6
    assert result["paired"] == 4
    assert (result["tp"], result["fn"], result["fp"], result["tn"]) == (1, 1, 1, 1)
    assert result["tpr"] == pytest.approx(0.5)
    assert result["tnr"] == pytest.approx(0.5)
    assert result["agreement"] == pytest.approx(0.5)
    assert result["kappa"] == pytest.approx(0.0)

    human = jt.human_agreement([
        (True, True), (True, False), (False, False), (None, None), (True, None),
    ])
    assert human["total"] == 5
    assert human["paired"] == 3
    assert human["a_unknown"] == 1
    assert human["b_unknown"] == 2
    assert (human["tp"], human["fn"], human["fp"], human["tn"]) == (1, 1, 0, 1)
    assert human["agreement"] == pytest.approx(2 / 3)
    assert human["kappa"] == pytest.approx(0.4)


def test_rogan_gladen_and_heldout_report():
    corrected = jt.rogan_gladen(0.5, 0.8, 0.9)
    assert corrected["youden_j"] == pytest.approx(0.7)
    assert corrected["raw"] == pytest.approx(4 / 7)
    assert corrected["estimate"] == pytest.approx(4 / 7)

    degenerate = jt.rogan_gladen(0.5, 0.5, 0.5)
    assert degenerate["youden_j"] == pytest.approx(0.0)
    assert degenerate["estimate"] is None
    assert "≤ 0" in degenerate["status"]

    outside = jt.rogan_gladen(0.0, 0.9, 0.8)
    assert outside["estimate"] is None
    assert outside["raw"] == pytest.approx(-2 / 7)
    assert "вне [0, 1]" in outside["status"]

    cal_day = commit_day(1)
    cal_day_2 = commit_day(2)
    target_day = commit_day(1)
    cal_days = {("s1", 1): cal_day, ("s1", 2): cal_day_2}
    target_days = {("s2", 1): target_day}
    report = jt.make_report(
        cal_days, {("s1", 1): True, ("s1", 2): False},
        {("s1", 1): {"verdict": True, "reason": "ok", "evidence_steps": [1]},
         ("s1", 2): {"verdict": False, "reason": "противоречие", "evidence_steps": [1]}},
        target_days,
        {("s2", 1): {"verdict": True, "reason": "ok", "evidence_steps": [1]}},
        "test", rubric_id=jt.RUBRIC_IDS["v1"],
        target_labels={("s2", 1): False},
    )
    assert report["target"]["human"]["fp"] == 1
    assert report["target"]["human"]["agreement"] == pytest.approx(0.0)
    assert report["target"]["rogan_gladen"]["estimate"] is not None
    assert report["target"]["by_origin"]["real"]["total"] == 1
    assert report["target"]["by_origin"]["real"]["observed_positive_rate"] == pytest.approx(1.0)

    report_ab = jt.make_report(
        cal_days, {("s1", 1): True, ("s1", 2): False},
        {("s1", 1): {"verdict": True, "reason": "ok", "evidence_steps": [1]},
         ("s1", 2): {"verdict": False, "reason": "противоречие", "evidence_steps": [1]}},
        target_days,
        {("s2", 1): {"verdict": True, "reason": "ok", "evidence_steps": [1]}},
        "test", rubric_id=jt.RUBRIC_IDS["v1"],
        target_labels={("s2", 1): False},
        target_human_a={("s2", 1): False},
        target_human_b={("s2", 1): True},
    )
    assert report_ab["target"]["human_agreement"]["basis"] == "a_vs_b"
    assert report_ab["target"]["human_agreement"]["fp"] == 1
    assert report_ab["target"]["human_agreement"]["kappa"] == pytest.approx(0.0)

    report_consensus = jt.make_report(
        cal_days, {("s1", 1): True, ("s1", 2): False},
        {("s1", 1): {"verdict": True, "reason": "ok", "evidence_steps": [1]},
         ("s1", 2): {"verdict": False, "reason": "противоречие", "evidence_steps": [1]}},
        target_days,
        {("s2", 1): {"verdict": True, "reason": "ok", "evidence_steps": [1]}},
        "test", rubric_id=jt.RUBRIC_IDS["v1"],
        target_labels={("s2", 1): False},
        target_human_b={("s2", 1): False},
    )
    assert report_consensus["target"]["human_agreement"]["basis"] == "consensus_vs_b"
    assert report_consensus["target"]["human_agreement"]["tn"] == 1

    overlapping = jt.make_report(
        cal_days, {("s1", 1): True},
        {("s1", 1): {"verdict": True, "reason": "ok", "evidence_steps": [1]}},
        {("s1", 1): cal_day},
        {("s1", 1): {"verdict": True, "reason": "ok", "evidence_steps": [1]}},
        "test", rubric_id=jt.RUBRIC_IDS["v1"],
    )
    assert overlapping["target"]["independent_scenarios"] is False
    assert overlapping["target"]["rogan_gladen"]["estimate"] is None
    assert "пересекаются" in overlapping["target"]["rogan_gladen"]["status"]


def test_output_writes_clean_utf8_report(tmp_path):
    """--output пишет отчёт в UTF-8 напрямую, не портя кириллицу в reason."""
    trace = tmp_path / "traces.jsonl"
    write_jsonl(trace, [trace_row("s1", [commit_day(1, note="Заказ 10 ед. у S1.")])])
    labels = tmp_path / "labels.jsonl"
    write_jsonl(labels, [{"scenario_id": "s1", "day": 1, "label": True}])
    recorded = tmp_path / "recorded.jsonl"
    write_jsonl(recorded, [{"scenario_id": "s1", "day": 1, "verdict": True,
                            "reason": "заказ подтверждён результатом", "evidence_steps": [1]}])
    out = tmp_path / "report.json"

    code = jt.main([
        str(trace), "--calibration", str(labels),
        "--calibration-only", "--calibration-recorded", str(recorded),
        "--output", str(out),
    ])

    assert code == 0
    raw = out.read_bytes()
    text = raw.decode("utf-8")          # файл обязан быть валидным UTF-8
    data = json.loads(text)
    reason = data["calibration"]["rows"][0]["reason"]
    assert reason == "заказ подтверждён результатом"
    assert "\u255f" not in reason       # нет типичного мусора от кодовой страницы
