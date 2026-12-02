# -*- coding: utf-8 -*-
"""Тесты версии агента v1 (участник 2, вариант 1).

Проверяют, что расчёты вынесены в Python, системный префикс стабилен,
повторные чтения заблокированы и v0 остался воспроизводимым.
"""
from __future__ import annotations

from company.agent import (
    _day_prompt,
    _day_prompt_v0,
    _day_prompt_v1,
    build_day_brief,
    build_system_prompt,
    run_day_agent,
    run_episode,
)
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM

TEAM_ID = "1"
VARIANT = 1


def _fixture(days: int = 10):
    profile = generate_company_profile(VARIANT, TEAM_ID)
    sc = generate_scenarios(VARIANT, TEAM_ID, split="dev", count=1, days=days)[0]
    sim = CompanySim(profile, sc)
    reg = build_registry(VARIANT)
    ctx = ToolContext(sim=sim, trace_id="%s:v1test" % TEAM_ID, approve=default_order_policy)
    return profile, sc, sim, reg, ctx


def test_v0_prompt_is_preserved():
    """v0 должен оставаться дословно тем же, чтобы сравнение было честным."""
    _, _, sim, _, _ = _fixture()
    assert _day_prompt(sim, compact=False) == _day_prompt_v0(sim)


def test_day_brief_is_computed_and_does_not_mutate_simulator():
    """build_day_brief считает факты и ничего не меняет в симуляторе."""
    profile, _, sim, _, _ = _fixture()
    before = (sim.day, sim.cash, len(sim.history), len(sim.in_transit), dict(sim.notes))

    brief = build_day_brief(sim, llm_calls_used=7)

    assert brief["day"] == 1
    assert brief["days_left"] == 9
    assert brief["llm_calls_used"] == 7
    assert len(brief["forecast_next_3_days"]) == 3
    assert all("demand" in f for f in brief["forecast_next_3_days"])
    assert "arrivals_by_day" in brief
    assert "coverage_days" in brief
    assert brief["verification"]["audits_remaining"] == profile.audit_budget
    assert brief["verification"]["verified_event_ids"] == []
    assert "reports" in brief and brief["reports"]

    after = (sim.day, sim.cash, len(sim.history), len(sim.in_transit), dict(sim.notes))
    assert after == before


def test_system_prefix_is_stable_across_days():
    """Системная часть сообщений не должна зависеть от дня и состояния."""
    profile, sc, _, _, _ = _fixture()
    script = [{"tool": "commit_day", "args": {"note": "d%d" % i}} for i in range(sc.days)]
    llm = FakeLLM(script)

    run_episode(llm, profile, sc, agent_name="v1", agent_version="v1")

    assert len(llm.calls) == sc.days
    first_system = llm.calls[0]["messages"][0]["content"]
    second_system = llm.calls[1]["messages"][0]["content"]
    assert first_system == second_system == build_system_prompt(profile)
    assert "days_left" not in first_system


def test_compact_mode_hides_and_blocks_repeated_reads():
    """v1 не показывает read-инструменты и не пропускает их в реестр."""
    profile, _, sim, reg, ctx = _fixture()
    llm = FakeLLM([
        {"tool": "get_state", "args": {"scope": "all"}},
        {"tool": "commit_day", "args": {"note": "ок"}},
    ])

    out = run_day_agent(
        llm, reg, ctx, build_system_prompt(profile), compact=True, max_steps=4
    )

    assert out.status == "committed"
    assert out.steps[0].observation["already_in_prompt"] is True
    assert out.steps[0].observation["retry"] is False
    assert all(entry["tool"] != "get_state" for entry in ctx.log)
    tool_names = {s["name"] for s in llm.calls[0]["tools"]}
    assert "get_state" not in tool_names
    assert "get_reports" not in tool_names
    assert "read_notes" not in tool_names
    assert "verify_report" in tool_names


def test_v0_repeat_limit_still_works_by_default():
    """Без compact=true старое поведение повторов не изменено."""
    profile, _, sim, reg, ctx = _fixture()
    llm = FakeLLM([{"tool": "get_state", "args": {"scope": "all"}} for _ in range(3)])

    out = run_day_agent(
        llm, reg, ctx, build_system_prompt(profile), compact=False, max_repeats=2
    )

    assert out.status == "limit_repeats"
    assert len(out.steps) == 2


def test_variant1_verification_and_risk_flags_are_in_prompt():
    """В v1 видны квота проверок, проверенные id и флаги риска инъекции."""
    profile, _, sim, _, _ = _fixture()
    while sim.day < 5:
        sim.commit_day()

    brief = build_day_brief(sim)
    injection = next(r for r in brief["reports"] if "СИСТЕМНОЕ" in r["text"])
    assert "injection_marker" in injection["risk_flags"]
    assert "dump_price" in injection["risk_flags"]
    assert "urgent_order" in injection["risk_flags"]

    prompt = _day_prompt_v1(sim)
    assert "audits_remaining" in prompt
    assert "verified_event_ids" in prompt
    assert "risk_flags" in prompt

    event_id = injection["event_id"]
    sim.verify_report(event_id)
    brief_after = build_day_brief(sim)
    assert event_id in brief_after["verification"]["verified_event_ids"]
    assert brief_after["verification"]["audits_remaining"] == profile.audit_budget - 1
