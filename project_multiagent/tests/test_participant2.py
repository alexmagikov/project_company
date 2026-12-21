"""Participant 2 tests: finance/risk tools, roles, single runner, comparison report."""

from pydantic import BaseModel, ConfigDict

from framework import BaseEnvironment, FakeLLM, InvariantCheck, Registry, ScenarioSpec
from my_project.agents import build_single
from my_project.experts import FINANCIAL, RISK
from my_project.run_eval import print_comparison_report
from my_project.scripts import fake_single
from my_project.tools import _calculate_total_cost, register_participant2_tools
from my_project.reports import Cost


class TinyTenderEnv(BaseEnvironment):
    """Minimal env for Participant 2 unit tests (independent from P1 fixtures)."""

    def reset(self, scenario):
        self.state = {
            "tender": scenario.initial_state["tender"],
            "offers": scenario.initial_state["offers"],
            "decision": None,
        }
        return self.snapshot()

    def snapshot(self):
        return {
            "tender": dict(self.state["tender"]),
            "offers": {k: dict(v) for k, v in self.state["offers"].items()},
            "supplier_ids": list(self.state["offers"].keys()),
            "decision": self.state["decision"],
        }

    def check_invariants(self):
        return [InvariantCheck("offers_present", bool(self.state["offers"]), "offers must exist")]

    def evaluate_outcome(self):
        return {"success": True, "score": 1.0, "summary": "ok"}

    def offer_document(self, supplier_id, section):
        offer = self.state["offers"][supplier_id]
        from my_project.models import OfferDocument
        return OfferDocument(
            tender_id=self.state["tender"]["tender_id"],
            supplier_id=supplier_id,
            supplier_name=offer.get("name", supplier_id),
            text=str(offer.get(section, "")),
        )


class _Empty(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _scenario():
    return ScenarioSpec(
        scenario_id="demo_tender",
        title="Demo tender",
        kind="normal",
        description="Financial/risk smoke scenario",
        initial_state={
            "tender": {"tender_id": "T-DEMO", "budget_rub": 4_000_000, "max_prepayment_pct": 50},
            "offers": {
                "s1": {
                    "supplier_id": "s1",
                    "name": "Supplier A",
                    "financial": "Price 72000 RUB per unit. Delivery 150000 RUB. Prepayment 30%.",
                    "terms": "Delivery 10 days. Warranty 36 months.",
                },
                "s2": {
                    "supplier_id": "s2",
                    "name": "Supplier B",
                    "financial": "Price 68000 RUB per unit. Install 300000 RUB. Discount 5%. Prepayment 40%.",
                    "terms": "Delivery 12 days. Warranty 24 months.",
                },
            },
            "ground_truth": {"decision": "approve", "selected_supplier_id": "s1"},
        },
        expected_goal="Pick supplier within budget and requirements",
    )


def test_calculate_total_cost_legacy_helper_includes_delivery_hidden_fees_and_discount():
    offer = {
        "supplier_id": "s2",
        "name": "Supplier B",
        "quantity": 50,
        "unit_price": 68_000,
        "delivery_cost": 0,
        "delivery_included": True,
        "discount_percent": 5,
        "hidden_fees": [{"name": "Install", "amount": 300_000}],
    }

    result = _calculate_total_cost(offer)

    assert result["goods_cost"] == 3_400_000
    assert result["delivery_extra"] == 0
    assert result["hidden_fees_total"] == 300_000
    assert result["discount_amount"] == 170_000
    assert result["total_cost"] == 3_530_000


def test_calculate_total_cost_p3_schema_uses_discount_bps_and_fees():
    cost = Cost(
        quantity=50,
        unit_price_rub=68_000,
        discount_bps=500,  # 5%
        fees=[{"label": "install", "amount_rub": 300_000}],
    )

    result = cost.calculate().model_dump()

    assert result["subtotal"] == 3_400_000
    assert result["discount"] == 170_000
    assert result["fees"] == 300_000
    assert result["total"] == 3_530_000


def test_register_participant2_tools_exposes_expected_read_tools():
    registry = Registry()
    register_participant2_tools(registry)

    schemas = {schema["name"]: schema for schema in registry.schemas()}
    assert set(schemas) == {"get_financial_offer", "get_supplier_terms", "calculate_total_cost"}
    assert "supplier_id" in schemas["get_financial_offer"]["input_schema"]["properties"]
    calc_props = schemas["calculate_total_cost"]["input_schema"]["properties"]
    # P3 Cost schema
    assert {"quantity", "unit_price_rub", "discount_bps", "fees"}.issubset(calc_props.keys())


def test_financial_and_risk_roles_have_limited_rights():
    assert FINANCIAL.name == "financial"
    assert FINANCIAL.allowed_tools == {"get_requirements", "get_financial_offer", "calculate_total_cost"}
    assert "financial" in FINANCIAL.allowed_scopes
    assert "terms" not in FINANCIAL.allowed_scopes

    assert RISK.name == "risk"
    assert RISK.allowed_tools == {"get_requirements", "get_supplier_terms"}
    assert "terms" in RISK.allowed_scopes
    assert "financial" not in RISK.allowed_scopes
    assert FINANCIAL.name != RISK.name


def test_build_single_runs_with_fakellm_and_calculates_total_cost():
    scenario = _scenario()
    registry = Registry()
    register_participant2_tools(registry)

    @registry.tool("get_requirements", "Return tender requirements", _Empty, kind="read", scope="requirements")
    def get_requirements(ctx, args):
        return ctx.env.snapshot()["tender"]

    llm = FakeLLM([
        {"tool": "get_requirements", "args": {}},
        {"tool": "get_financial_offer", "args": {"supplier_id": "s2"}},
        {
            "tool": "calculate_total_cost",
            "args": {
                "quantity": 50,
                "unit_price_rub": 68_000,
                "discount_bps": 500,
                "fees": [{"label": "install", "amount_rub": 300_000}],
            },
        },
        "Hidden fees make s2 worse than s1.",
    ])

    runner = build_single(max_steps=6, max_tokens=4000, max_repeats=2)
    result = runner.run_episode(TinyTenderEnv(), registry, llm, scenario, run_index=1)

    assert result.mode == "single"
    assert len(result.steps) == 3
    assert result.calls == 4  # 3 tool calls + final text response
    assert [step["tool"] for step in result.steps] == [
        "get_requirements",
        "get_financial_offer",
        "calculate_total_cost",
    ]
    assert result.steps[2]["observation"]["result"]["total"] == 3_530_000


def test_fake_single_script_contains_cost_calculation_for_each_supplier():
    # Use a real P1 scenario shape through the project scenario loader.
    from my_project.scenarios import ALL_SCENARIOS

    scenario = ALL_SCENARIOS["s02"]
    llm = fake_single(scenario, run_index=1)

    names = []
    for step in llm.script:
        if isinstance(step, dict) and "tool" in step:
            names.append(step["tool"])
        elif isinstance(step, dict) and "tools" in step:
            names.extend(t["tool"] for t in step["tools"] if isinstance(t, dict) and "tool" in t)

    assert names.count("get_financial_offer") == 3
    assert names.count("get_supplier_terms") == 3
    assert names.count("calculate_total_cost") == 3
    assert any(name in {"approve_purchase", "reject_tender"} for name in names)


def test_print_comparison_report_contains_key_metrics():
    summary = {
        "scenario_count": 5,
        "k": 2,
        "provenance": "fakellm",
        "single": {"pass@k": 0.4, "pass^k": 0.2, "mean_score": 0.5, "invariant_violations": 0, "calls": 10, "weighted_tokens": 1000, "fallbacks": 0},
        "multi": {"pass@k": 0.8, "pass^k": 0.6, "mean_score": 0.8, "invariant_violations": 0, "calls": 24, "weighted_tokens": 2600, "fallbacks": 1},
        "paired_score": {"mean_delta": 0.3, "ci95": [0.1, 0.5], "unit": "scenario"},
        "coordination": {
            "calls": {"single": 10, "multi": 24, "delta": 14, "ratio": 2.4},
            "weighted_tokens": {"single": 1000, "multi": 2600, "delta": 1600, "ratio": 2.6},
        },
    }

    report = print_comparison_report(summary)

    assert "# Single vs Multi comparison" in report
    assert "| pass@k | 0.4 | 0.8 |" in report
    assert "mean_delta: 0.3" in report
    assert "| weighted_tokens | 1000 | 2600 | 1600 | 2.6 |" in report
