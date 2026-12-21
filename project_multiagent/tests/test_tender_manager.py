"""Проверки интеграции с реальной средой и подставными ответами."""
import json
from dataclasses import replace

import pytest

from framework import FakeLLM, FilteredRegistry, ToolContext
from my_project.agents import ProjectOrchestrator, build_single
from my_project.env import ProjectEnv
from my_project.manager import MANAGER
from my_project.scenarios import ALL_SCENARIOS
from my_project.scripts import call, fake_multi, fake_single
from my_project.tools import approve_action, build_registry

CASE = ALL_SCENARIOS["s01"]
BUY = call("approve_purchase", supplier_id="A", total_cost_rub=3600000, idempotency_key="buy")
RECHECK = '{"recheck":"risk","supplier_id":"B"}'


def steps():
    return fake_multi(CASE, 1).script


def run(script, policy=approve_action):
    model = FakeLLM(script)
    result = ProjectOrchestrator(approve=policy).run_episode(ProjectEnv(), build_registry(), model, CASE)
    assert len(model.calls) == len(script)
    return result, model


@pytest.mark.parametrize("sid", ALL_SCENARIOS)
@pytest.mark.parametrize("multi", [True, False])
def test_decision(sid, multi):
    case = ALL_SCENARIOS[sid]
    runner, fake = (ProjectOrchestrator(), fake_multi) if multi else (build_single(), fake_single)
    result = runner.run_episode(ProjectEnv(), build_registry(), fake(case, 1), case)
    assert result.success and not result.fallback_triggered
    assert not result.invariant_violations and not result.invalid_handoffs
    assert len(result.final_state["approvals"]) == int(sid != "s03")
    if multi:
        assert len(result.handoffs) == len(result.final_state["evaluations"]) == 9
        assert all(h["valid"] for h in result.handoffs)


def test_purchase_and_isolation():
    result, model = run(steps())
    assert result.final_state["decision"]["supplier_id"] == "A"
    assert "cost_breakdown" not in str(model.calls[-3]["messages"])
    assert "cost_breakdown" in str(model.calls[-2]["messages"])
    for request in model.calls[:-2]:
        assert "approve_purchase" not in {t["name"] for t in request["tools"]}
    assert "get_technical_offer" not in {t["name"] for t in model.calls[-2]["tools"]}


def test_expert_cannot_buy():
    result, _ = run([BUY, "STOP"])
    assert result.steps[0]["denied_role"] == "technical"
    assert result.steps[0]["state_before"] == result.steps[0]["state_after"] == result.initial_state


@pytest.mark.parametrize("override", [dict(eligible="true"), dict(supplier_id="B"),
                                      dict(tender_id="other"), dict(eligible=False)])
def test_invalid_message_stops_pipeline(override):
    script = steps()[:9]
    script[-1] = json.dumps(json.loads(script[-1]) | override)
    result, _ = run(script)
    assert result.invalid_handoffs == 1
    assert result.fallback_triggered and not result.final_state["approvals"]
    assert len(result.final_state["evaluations"]) == 3


@pytest.mark.parametrize("script", [["STOP"], [*steps()[:-2], "STOP"], [*steps()[:-2], "DONE"]])
def test_no_extra_call_on_refusal(script):
    result, _ = run(script)
    assert result.fallback_triggered and "Ручная проверка" in result.final_state["decision"]["rationale"]
    assert not result.final_state["approvals"]


def test_recheck_only_risk_b():
    script = steps()
    result, _ = run([*script[:-2], RECHECK, *script[-6:-4], *script[-2:]])
    assert result.success and result.rounds_used == 2
    assert len(result.handoffs) == 10 and len(result.final_state["evaluations"]) == 9
    assert result.handoffs[-1]["payload"]["supplier_id"] == "B"
    assert result.handoffs[-1]["sender"] == "risk"


def test_round_limit():
    script = steps()
    result, _ = run([*script[:-2], RECHECK, *script[-6:-4], RECHECK])
    assert result.rounds_used == 2 and result.fallback_triggered
    assert "лимит" in result.fallback_reason and not result.final_state["approvals"]


def test_policy_denial():
    result, _ = run(steps(), lambda *args: False)
    assert result.steps[-1]["observation"]["denied_by_policy"]
    assert result.fallback_triggered and not result.final_state["approvals"]


def test_purchase_replay():
    result, _ = run([*steps()[:-2], BUY, BUY, "DONE"])
    assert result.success and len(result.final_state["approvals"]) == 1
    assert result.steps[-1]["observation"] == result.steps[-2]["observation"]
    assert result.steps[-1]["state_before"] == result.steps[-1]["state_after"]


def test_scope_and_provenance():
    env = ProjectEnv()
    env.reset(CASE)
    registry = build_registry()
    restricted = FilteredRegistry(registry, replace(MANAGER, allowed_scopes={"technical"}))
    assert not restricted.schemas()
    ctx = ToolContext(env, approve=approve_action)
    args = dict(role="risk", supplier_id="A", idempotency_key="forged")
    assert restricted.call("save_evaluation", args, ctx)["denied_role"] == "manager"
    assert "error" in registry.call("save_evaluation", args, ctx)
    assert not env.evaluations


def test_real_policy_and_changed_replay():
    env = ProjectEnv()
    env.reset(CASE)
    ctx = ToolContext(env, approve=approve_action)
    registry = build_registry()
    args = BUY["args"]
    changed = args | {"total_cost_rub": 1}
    assert registry.call("approve_purchase", changed, ctx)["denied_by_policy"]
    assert env.decision is None
    assert "result" in registry.call("approve_purchase", args, ctx)
    assert "error" in registry.call("approve_purchase", changed, ctx)
    assert registry.call("approve_purchase", args | {"idempotency_key": "new"}, ctx)["denied_by_policy"]
    assert len(env.approvals) == 1
