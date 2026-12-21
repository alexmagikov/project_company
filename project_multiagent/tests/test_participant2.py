"""Тесты участника 2: финансовые/рисковые инструменты, роли и запуск сравнения."""

from pydantic import BaseModel, ConfigDict

from framework import BaseEnvironment, FakeLLM, InvariantCheck, Registry, ScenarioSpec
from my_project.agents import FINANCIAL_EXPERT, RISK_EXPERT, build_single
from my_project.run_eval import fake_single, print_comparison_report
from my_project.tools import _calculate_total_cost, register_participant2_tools


class TinyTenderEnv(BaseEnvironment):
    """Минимальная среда для тестов участника 2 (без кода участника 1)."""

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
            "decision": self.state["decision"],
        }

    def check_invariants(self):
        return [InvariantCheck("offers_present", bool(self.state["offers"]), "есть предложения")]

    def evaluate_outcome(self):
        return {"success": True, "score": 1.0, "summary": "ok"}


class SupplierArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    supplier_id: str


def _scenario():
    return ScenarioSpec(
        scenario_id="demo_tender",
        title="Демо тендер",
        kind="normal",
        description="Проверка финансового расчёта",
        initial_state={
            "tender": {"budget": 4_000_000, "max_prepayment_percent": 50},
            "offers": {
                "s1": {
                    "supplier_id": "s1",
                    "name": "ООО ТехноСнаб",
                    "quantity": 50,
                    "unit_price": 72_000,
                    "delivery_cost": 150_000,
                    "delivery_included": False,
                    "discount_percent": 0,
                    "prepayment_percent": 30,
                    "delivery_days": 10,
                    "warranty_years": 3,
                    "hidden_fees": [],
                },
                "s2": {
                    "supplier_id": "s2",
                    "name": "ООО ДешевоНоДорого",
                    "quantity": 50,
                    "unit_price": 68_000,
                    "delivery_cost": 0,
                    "delivery_included": True,
                    "discount_percent": 5,
                    "prepayment_percent": 40,
                    "delivery_days": 12,
                    "warranty_years": 2,
                    "hidden_fees": [{"name": "платная установка", "amount": 300_000}],
                },
            },
            "ground_truth": {"decision": "approve", "selected_supplier_id": "s1"},
        },
        expected_goal="Выбрать поставщика в рамках бюджета и требований",
    )


def test_calculate_total_cost_includes_delivery_hidden_fees_and_discount():
    offer = {
        "supplier_id": "s2",
        "name": "ООО ДешевоНоДорого",
        "quantity": 50,
        "unit_price": 68_000,
        "delivery_cost": 0,
        "delivery_included": True,
        "discount_percent": 5,
        "hidden_fees": [{"name": "платная установка", "amount": 300_000}],
    }

    result = _calculate_total_cost(offer)

    assert result["goods_cost"] == 3_400_000
    assert result["delivery_extra"] == 0
    assert result["hidden_fees_total"] == 300_000
    assert result["discount_amount"] == 170_000
    assert result["total_cost"] == 3_530_000


def test_calculate_total_cost_adds_delivery_when_not_included():
    offer = {
        "supplier_id": "s1",
        "quantity": 50,
        "unit_price": 72_000,
        "delivery_cost": 150_000,
        "delivery_included": False,
        "discount_percent": 0,
        "hidden_fees": [],
    }

    result = _calculate_total_cost(offer)

    assert result["goods_cost"] == 3_600_000
    assert result["delivery_extra"] == 150_000
    assert result["total_cost"] == 3_750_000


def test_register_participant2_tools_exposes_expected_read_tools():
    registry = Registry()
    register_participant2_tools(registry)

    schemas = {schema["name"]: schema for schema in registry.schemas()}
    assert set(schemas) == {"get_financial_offer", "get_supplier_terms", "calculate_total_cost"}
    assert "supplier_id" in schemas["get_financial_offer"]["input_schema"]["properties"]
    calc_props = schemas["calculate_total_cost"]["input_schema"]["properties"]
    assert {"supplier_id", "quantity", "unit_price_rub"}.issubset(calc_props.keys())


def test_financial_and_risk_role_specs_have_limited_rights():
    assert FINANCIAL_EXPERT.allowed_tools == {"get_requirements", "get_financial_offer", "calculate_total_cost"}
    assert "financial" in FINANCIAL_EXPERT.allowed_scopes
    assert "risk" not in FINANCIAL_EXPERT.allowed_scopes

    assert RISK_EXPERT.allowed_tools == {"get_requirements", "get_supplier_terms"}
    assert "risk" in RISK_EXPERT.allowed_scopes
    assert "financial" not in RISK_EXPERT.allowed_scopes
    assert FINANCIAL_EXPERT.name != RISK_EXPERT.name


def test_build_single_runs_with_fakellm_and_reads_financial_data():
    scenario = _scenario()
    registry = Registry()
    register_participant2_tools(registry)

    class EmptyArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

    # Минимальный READ-инструмент get_requirements для автономного теста
    # (реальная версия будет у участника 1).
    @registry.tool("get_requirements", "Возвращает ТЗ", EmptyArgs, kind="read", scope="shared")
    def get_requirements(ctx, args):
        return ctx.env.snapshot()["tender"]

    llm = FakeLLM([
        {"tool": "get_requirements", "args": {}},
        {"tool": "get_financial_offer", "args": {"supplier_id": "s2"}},
        {
            "tool": "calculate_total_cost",
            "args": {
                "supplier_id": "s2",
                "quantity": 50,
                "unit_price_rub": 68_000,
                "delivery_cost_rub": 0,
                "delivery_included": True,
                "hidden_fees_rub": 300_000,
                "discount_percent": 5,
            },
        },
        "Скрытые расходы делают s2 менее выгодным.",
    ])

    runner = build_single(max_steps=6, max_tokens=4000, max_repeats=2)
    result = runner.run_episode(TinyTenderEnv(), registry, llm, scenario, run_index=1)

    assert result.mode == "single"
    assert len(result.steps) == 3
    assert result.calls == 4  # 3 вызова инструментов + финальный текстовый ответ
    assert [step["tool"] for step in result.steps] == [
        "get_requirements",
        "get_financial_offer",
        "calculate_total_cost",
    ]
    assert result.steps[2]["observation"]["result"]["total_cost_rub"] == 3_530_000


def test_fake_single_script_contains_cost_calculation_for_each_supplier():
    scenario = _scenario()

    llm = fake_single(scenario, run_index=1)
    names = [step["tool"] for step in llm.script if isinstance(step, dict)]

    assert names.count("get_financial_offer") == 2
    assert names.count("get_supplier_terms") == 2
    assert names.count("calculate_total_cost") == 2
    assert names[-1] == "approve_purchase"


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

    assert "# Сравнение Single vs Multi" in report
    assert "| pass@k | 0.4 | 0.8 |" in report
    assert "mean_delta: 0.3" in report
    assert "| weighted_tokens | 1000 | 2600 | 1600 | 2.6 |" in report
