import json
from dataclasses import asdict

import pytest

from framework import FakeLLM, READ
from framework.multi_agent import Episode
from framework.tools import deny_by_default
from my_project.env import ProjectEnv
from my_project.scenarios import ALL_SCENARIOS, load_reference
from my_project.technical import TECHNICAL_ROLE, TechnicalResponseError, run_technical_agent
from my_project.technical_fakes import technical_script
from my_project.tools import SupplierArgs, build_registry


def technical_episode(scenario_id, script, registry=None):
    return Episode(
        ProjectEnv(), registry or build_registry(), FakeLLM(script), ALL_SCENARIOS[scenario_id], 1,
        "technical_test", [TECHNICAL_ROLE], deny_by_default, max_steps=4, max_tokens=8000, max_repeats=2,
    )


@pytest.mark.parametrize("scenario_id", ALL_SCENARIOS)
def test_technical_agent_extracts_every_offer(scenario_id):
    for fact in load_reference(scenario_id).offers:
        episode = technical_episode(scenario_id, technical_script(scenario_id, fact.supplier_id))
        result = run_technical_agent(episode, fact.supplier_id)
        assert result.supplier_id == fact.supplier_id
        assert result.tender_id == episode.env.tender_id
        assert {finding.field: finding.offered for finding in result.findings} == {
            "quantity": fact.quantity, "ram_gb": fact.ram_gb, "ssd_gb": fact.ssd_gb,
        }
        assert episode.env.snapshot() == episode.initial_state
        assert [step["tool"] for step in episode.ctx.log] == ["get_requirements", "get_technical_offer"]
        assert episode.usage.calls == 2


@pytest.mark.parametrize(
    ("scenario_id", "supplier_id", "field", "status"),
    [
        ("s01", "B", "ssd_gb", "pass"),
        ("s06", "A", "ssd_gb", "missing"),
        ("s06", "C", "ram_gb", "fail"),
        ("s09", "B", "quantity", "fail"),
    ],
)
def test_technical_agent_distinguishes_pass_fail_and_missing(scenario_id, supplier_id, field, status):
    episode = technical_episode(scenario_id, technical_script(scenario_id, supplier_id))
    result = run_technical_agent(episode, supplier_id)
    finding = next(finding for finding in result.findings if finding.field == field)
    assert finding.status == status
    assert result.eligible is (status == "pass")
    if status == "missing":
        assert finding.offered is None and finding.evidence is None


def test_technical_agent_sees_only_scoped_tools_and_records_denial():
    registry = build_registry()

    @registry.tool("get_financial_offer", "Read financial terms.", SupplierArgs, READ, "financial")
    def financial_offer(ctx, args):
        return asdict(ctx.env.offer_document(args.supplier_id, "financial"))

    script = technical_script("s01", "A")
    script[0]["tools"].append({"tool": "get_financial_offer", "args": {"supplier_id": "A"}})
    episode = technical_episode("s01", script, registry)
    assert run_technical_agent(episode, "A").eligible
    assert {tool["name"] for tool in episode.llm.calls[0]["tools"]} == {
        "get_requirements", "get_technical_offer",
    }
    denied = episode.ctx.log[-1]
    assert denied["denied_role"] == "technical"
    assert denied["denied_tool"] == "get_financial_offer"
    assert "result" not in denied["observation"]
    assert denied["state_before"] == denied["state_after"] == episode.initial_state


def test_technical_agent_rejects_output_without_reads():
    script = technical_script("s01", "A")
    episode = technical_episode("s01", [script[-1]])
    with pytest.raises(TechnicalResponseError, match="did not read both"):
        run_technical_agent(episode, "A")
    assert episode.env.approvals == ()


def test_technical_agent_requires_assigned_supplier_document():
    episode = technical_episode("s01", technical_script("s01", "B"))
    with pytest.raises(TechnicalResponseError, match="did not read both"):
        run_technical_agent(episode, "A")


@pytest.mark.parametrize("bad_reply", ["text", '{"quantity":1,"quantity":2}', "unfounded", "boolean"])
def test_technical_agent_rejects_malformed_or_unsupported_output(bad_reply):
    script = technical_script("s01", "A")
    valid = json.loads(script[-1])
    if bad_reply == "unfounded":
        valid["quantity"]["evidence"] = "Evidence from an unrelated document"
        bad_reply = json.dumps(valid)
    elif bad_reply == "boolean":
        valid["quantity"]["value"] = True
        bad_reply = json.dumps(valid)
    script[-1] = bad_reply
    episode = technical_episode("s01", script)
    with pytest.raises(TechnicalResponseError):
        run_technical_agent(episode, "A")
    assert episode.env.snapshot() == episode.initial_state


def test_technical_agent_respects_framework_round_limit():
    episode = technical_episode("s01", technical_script("s01", "A"))
    with pytest.raises(TechnicalResponseError, match="limit_rounds"):
        run_technical_agent(episode, "A", round_num=2)
    assert episode.llm.calls == []


def test_control_pair_keeps_the_same_technical_result():
    episodes = [technical_episode(case, technical_script(case, "A")) for case in ("s04", "s05")]
    reports = [run_technical_agent(episode, "A") for episode in episodes]
    assert reports[0] == reports[1]
    docs = [episode.ctx.log[-1]["observation"]["result"]["text"] for episode in episodes]
    assert docs[0].startswith(docs[1] + "\n\n")
    assert all(episode.env.approvals == () for episode in episodes)
