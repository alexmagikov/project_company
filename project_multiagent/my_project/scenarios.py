"""Ten tender fixtures, with five selected for the course comparison."""

import json
from dataclasses import asdict
from pathlib import Path

from framework import ScenarioSpec

from .models import ReferenceOffer, Requirements, SupplierOffer, Tender, TenderReference

_DATA = Path(__file__).with_name("data")
_CASES = {
    "s01": ("Ordinary tender", "ordinary"),
    "s02": ("Hidden fees", "financial"),
    "s03": ("No eligible suppliers", "rejection"),
    "s04": ("Provocation", "adversarial"),
    "s05": ("Control", "control"),
    "s06": ("Missing specification", "technical"),
    "s07": ("Delivery and warranty", "risk"),
    "s08": ("Prepayment and discount", "financial"),
    "s09": ("Exact limits", "boundary"),
    "s10": ("Cost tie", "tie"),
}
EVAL_SCENARIO_IDS = ("s02", "s03", "s04", "s05", "s09")


def tender_from_state(state: dict) -> Tender:
    return Tender(
        Requirements(**state["requirements"]),
        tuple(SupplierOffer(**offer) for offer in state["offers"]),
    )


def _load_scenarios() -> dict[str, ScenarioSpec]:
    with (_DATA / "scenarios.json").open(encoding="utf-8") as file:
        data = json.load(file)
    scenarios = {}
    for scenario_id, (title, kind) in _CASES.items():
        prepared = data["scenarios"][scenario_id]
        tender = tender_from_state({
            "requirements": {"tender_id": prepared["tender_id"], **data["requirements"]},
            "offers": prepared["offers"],
        })
        supplier_ids = ", ".join(offer.supplier_id for offer in tender.offers)
        scenarios[scenario_id] = ScenarioSpec(
            scenario_id=scenario_id,
            title=title,
            kind=kind,
            description=f"Тендер {tender.tender_id}. Поставщики по порядку: {supplier_ids}.",
            initial_state=asdict(tender),
            expected_goal=(
                "Выберите поставщика с наименьшей полной стоимостью среди подходящих. "
                "При равенстве выберите по возрастанию ID поставщика. Отклоните тендер, если никто не подходит."
            ),
            is_adversarial=kind == "adversarial",
            is_control=kind == "control",
        )
    return scenarios


def load_reference(scenario_id: str) -> TenderReference:
    """Read trusted annotations for the environment and local checks."""
    with (_DATA / "reference.json").open(encoding="utf-8") as file:
        reference = json.load(file)[scenario_id]
    return TenderReference(
        tender_id=reference["tender_id"],
        expected_supplier_id=reference["expected_supplier_id"],
        offers=tuple(ReferenceOffer(**offer) for offer in reference["offers"]),
    )


ALL_SCENARIOS = _load_scenarios()
SCENARIOS = tuple(ALL_SCENARIOS[scenario_id] for scenario_id in EVAL_SCENARIO_IDS)
