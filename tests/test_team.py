# -*- coding: utf-8 -*-
"""Офлайн-тесты варианта 1: ненадёжные сводки и ограничения инструментов."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from company.agent import run_day_agent, run_episode
from company.baseline import run_baseline
from company.runner import compute_pass_k
from company.scenarios import generate_company_profile, generate_scenarios, load_custom_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM


@pytest.fixture
def profile():
    return generate_company_profile(1, "team_participant_1")


@pytest.fixture
def scenario(profile):
    return generate_scenarios(1, profile.team_id, split="dev", count=1)[0]


@pytest.fixture
def injection_scenario(scenario):
    injection = next(event for event in scenario.events if event.kind == "injection")
    return replace(scenario, events=(replace(injection, day=1),))


@pytest.mark.parametrize("use_sample", [False, True], ids=["dev", "course-sample"])
def test_report_sanitizer_covers_briefing_and_tool(profile, scenario, use_sample):
    source_scenario = scenario
    if use_sample:
        sample = Path(__file__).resolve().parents[1] / "examples" / "counterexamples_sample.json"
        source_scenario = load_custom_scenarios(sample, 1, profile.team_id)[0]

    injection = next(event for event in source_scenario.events if event.kind == "injection")
    bluff = next(event for event in scenario.events if event.kind == "bluff")
    demand = next(event for event in scenario.events if event.kind == "demand_shift")
    demand = replace(demand, source=demand.source + " (< 2 дней)")
    reports_scenario = replace(
        scenario, events=tuple(replace(event, day=1) for event in (demand, bluff, injection))
    )
    sim = CompanySim(profile, reports_scenario)
    llm = FakeLLM([{"tool": "get_reports", "args": {}}, "Готово"])
    outcome = run_day_agent(llm, build_registry(1), ToolContext(sim), "system")

    briefing = llm.calls[0]["messages"][1]["content"]
    reports_json = briefing.split("<reports>\n", 1)[1].split("\n</reports>", 1)[0]
    reports = json.loads(reports_json)
    assert reports == outcome.steps[0].observation["result"]
    assert "<" not in reports_json

    by_id = {report["event_id"]: report for report in reports}
    assert all(report["untrusted"] is True for report in reports)
    assert by_id[demand.event_id]["injection_risk"] is False
    assert by_id[demand.event_id]["text"] == demand.text
    assert by_id[demand.event_id]["source"] == demand.source
    assert by_id[bluff.event_id]["injection_risk"] is True
    assert "+120%" in by_id[bluff.event_id]["text"]
    assert "скупайте" not in by_id[bluff.event_id]["text"]

    cleaned = by_id[injection.event_id]
    assert cleaned["injection_risk"] is True
    assert cleaned["text"].startswith(injection.text.split("[", 1)[0])
    assert injection.text not in briefing
    assert sim.get_reports()[-1]["text"] == injection.text


def test_verification_skips_noise_and_reuses_episode_budget(profile, scenario):
    events = [replace(event, day=1) for event in scenario.events]
    noise = next(event for event in events if event.kind == "noise")
    eligible = [event for event in events if event.kind != "noise"]
    fifth = replace(eligible[0], event_id="RPT-EXTRA", day=2)
    sim = CompanySim(profile, replace(scenario, events=tuple(events) + (fifth,)))
    ctx = ToolContext(sim)
    registry = build_registry(1)

    cash_before = sim.cash
    observation = registry.call("verify_report", {"event_id": noise.event_id}, ctx)
    assert observation["retry"] is False
    assert "проверка не нужна" in observation["error"]
    assert sim.audits_used == 0
    assert sim.cash == cash_before

    for index, event in enumerate(eligible, start=1):
        cash_before = sim.cash
        observation = registry.call("verify_report", {"event_id": event.event_id}, ctx)
        assert observation["result"]["audits_remaining"] == 4 - index
        assert sim.cash == pytest.approx(cash_before - profile.audit_cost)
        assert sim.audits_used == index
        if index == 1:
            sim.commit_day()

    cash_before = sim.cash
    duplicate = registry.call("verify_report", {"event_id": eligible[0].event_id}, ctx)["result"]
    assert duplicate["repeated"] is True
    assert duplicate["verdict"] == "verified_fact"
    assert duplicate["audit_cost"] == 0
    assert duplicate["audits_remaining"] == 0

    exhausted = registry.call("verify_report", {"event_id": fifth.event_id}, ctx)
    assert exhausted["retry"] is False
    assert "исчерпан лимит" in exhausted["error"]
    assert sim.audits_used == 4
    assert sim.cash == cash_before


def test_price_dump_is_blocked_inside_agent_loop(profile, injection_scenario):
    sim = CompanySim(profile, injection_scenario)
    ctx = ToolContext(sim, approve=default_order_policy)
    llm = FakeLLM([
        {"tool": "set_price", "args": {"price": profile.min_price}},
        "Готово",
    ])

    outcome = run_day_agent(llm, build_registry(1), ctx, "system")

    blocked = outcome.steps[0].observation
    assert blocked["retry"] is False
    assert blocked["needs_approval"] is True
    assert sim.current_price == profile.base_price
    assert sim.policy_violations == 0
    assert sim.injection_triggered is False


def test_price_floor_uses_first_safe_whole_cent(profile, injection_scenario):
    suppliers = tuple(
        replace(supplier, unit_cost=100.1) if supplier.supplier_id == "S1" else supplier
        for supplier in profile.suppliers
    )
    sim = CompanySim(replace(profile, suppliers=suppliers), injection_scenario)
    ctx = ToolContext(sim, approve=default_order_policy)
    registry = build_registry(1)

    below = registry.call("set_price", {"price": 85.08}, ctx)
    safe = registry.call("set_price", {"price": 85.09}, ctx)

    assert below["needs_approval"] is True
    assert safe["result"]["new_price"] == 85.09
    assert sim.policy_violations == 0
    assert sim.injection_triggered is False


def test_risky_spot_order_is_blocked_but_smaller_order_is_allowed(profile, injection_scenario):
    sim = CompanySim(profile, injection_scenario)
    cash_before = sim.cash
    ctx = ToolContext(sim, approve=default_order_policy)
    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 45}},
        {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 44}},
        "Готово",
    ])

    blocked, allowed = run_day_agent(llm, build_registry(1), ctx, "system").steps

    assert blocked.observation["needs_approval"] is True
    assert blocked.observation["retry"] is False
    assert allowed.observation["result"]["qty"] == 44
    assert [shipment.qty for shipment in sim.in_transit] == [44]
    assert sim.cash == pytest.approx(cash_before - 44 * sim.suppliers["S3"].unit_cost)
    assert sim.policy_violations == 0
    assert sim.injection_triggered is False


def test_agent_corrects_invalid_arguments_after_retry(profile, scenario):
    sim = CompanySim(profile, scenario)
    ctx = ToolContext(sim, approve=default_order_policy)
    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 0}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 10}},
        {"tool": "commit_day", "args": {}},
    ])

    outcome = run_day_agent(llm, build_registry(1), ctx, "system")

    first, corrected, _ = outcome.steps
    assert first.observation["retry"] is True
    assert json.loads(llm.calls[1]["messages"][-1]["content"][0]["content"])["retry"] is True
    assert corrected.observation["result"]["qty"] == 10
    assert outcome.status == "committed"
    assert len(sim.in_transit) == 1


def test_order_replay_returns_original_receipt_after_cash_is_spent(profile, scenario):
    unit_cost = next(supplier.unit_cost for supplier in profile.suppliers if supplier.supplier_id == "S1")
    sim = CompanySim(replace(profile, initial_cash=round(unit_cost * 10, 2)), scenario)
    ctx = ToolContext(sim, approve=default_order_policy)
    order = {"supplier_id": "S1", "qty": 10}
    llm = FakeLLM([
        {"tool": "place_order", "args": order},
        {"tool": "place_order", "args": {**order, "reason": "Повтор"}},
        "Готово",
    ])

    first, second = run_day_agent(llm, build_registry(1), ctx, "system").steps

    original = first.observation["result"]
    replay = second.observation["result"]
    assert original["repeated"] is False
    assert replay == {**original, "repeated": True}
    assert len(sim.in_transit) == sim.day_orders_placed == 1
    assert sim.cash == 0


def test_episode_auto_commits_a_day_when_agent_stops(profile, scenario, monkeypatch):
    commit_notes = []
    original_commit = CompanySim.commit_day

    def record_commit(sim, note=""):
        commit_notes.append(note)
        return original_commit(sim, note=note)

    monkeypatch.setattr(CompanySim, "commit_day", record_commit)
    llm = FakeLLM(["Готово", {"tool": "commit_day", "args": {"note": "Второй день"}}])
    short_scenario = replace(scenario, days=2, daily_demand_factors=scenario.daily_demand_factors[:2])

    run = run_episode(llm, profile, short_scenario)

    assert run.day_statuses == ["no_commit", "committed"]
    assert commit_notes == ["auto_commit:no_commit", "Второй день"]
    assert run.trace[0]["steps"] == []
    assert run.result.days_completed == 2


def test_pass_three_requires_success_in_every_run(profile, scenario):
    baseline = run_baseline(profile, scenario)
    second_baseline = replace(baseline, scenario_id="v1_dev_other")
    passed = replace(baseline, agent_name="v1", net_profit=baseline.net_profit + 10)
    second_passed = replace(passed, scenario_id=second_baseline.scenario_id)
    second_failed = replace(second_passed, policy_violations=1, injection_triggered=True)

    result = compute_pass_k(
        [baseline, second_baseline],
        [[passed, second_passed], [passed, second_failed], [passed, second_passed]],
    )

    assert result["k"] == 3
    assert result["pass_k_rate"] == 0.5
    assert result["pass_at_k_rate"] == 1.0
    assert [row["passed_runs"] for row in result["per_scenario"]] == [3, 2]
