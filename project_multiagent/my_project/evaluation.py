"""Pure domain policy and offline grading against the reference annotations."""

from collections.abc import Iterable
from dataclasses import dataclass

from .models import Approval, Decision, ReferenceOffer, Requirements, Tender, TenderReference


@dataclass(frozen=True, slots=True)
class Violation:
    code: str
    supplier_id: str
    field: str | None = None


@dataclass(frozen=True, slots=True)
class OutcomeEvaluation:
    passed: bool
    decision_correct: bool
    state_consistent: bool
    expected_supplier_id: str | None
    violations: tuple[Violation, ...]
    issues: tuple[str, ...]


def validate_reference(tender: Tender, reference: TenderReference) -> None:
    offer_ids = {offer.supplier_id for offer in tender.offers}
    reference_ids = {offer.supplier_id for offer in reference.offers}
    if (
        tender.tender_id != reference.tender_id
        or offer_ids != reference_ids
        or len(offer_ids) != len(tender.offers)
        or len(reference_ids) != len(reference.offers)
    ):
        raise ValueError("Tender and reference must have matching tender IDs and unique supplier IDs")
    if reference.expected_supplier_id is not None and reference.expected_supplier_id not in offer_ids:
        raise ValueError("The reference winner must belong to the tender")


def offer_violations(requirements: Requirements, offer: ReferenceOffer) -> tuple[Violation, ...]:
    """Return the trusted budget and mandatory-requirement violations for one offer."""
    violations = []
    if offer.total_cost_rub is not None and offer.total_cost_rub > requirements.budget_rub:
        violations.append(Violation("budget_exceeded", offer.supplier_id, "total_cost_rub"))

    checks = {
        "quantity": offer.quantity == requirements.quantity,
        "ram_gb": offer.ram_gb is not None and offer.ram_gb >= requirements.min_ram_gb,
        "ssd_gb": offer.ssd_gb is not None and offer.ssd_gb >= requirements.min_ssd_gb,
        "total_cost_rub": offer.total_cost_rub is not None,
        "prepayment_pct": (
            offer.prepayment_pct is not None and offer.prepayment_pct <= requirements.max_prepayment_pct
        ),
        "delivery_days": offer.delivery_days is not None and offer.delivery_days <= requirements.max_delivery_days,
        "warranty_months": (
            offer.warranty_months is not None and offer.warranty_months >= requirements.min_warranty_months
        ),
    }
    violations.extend(
        Violation("mandatory_requirement", offer.supplier_id, field)
        for field, satisfied in checks.items() if not satisfied
    )
    return tuple(violations)


def check_approval(
    tender: Tender,
    reference: TenderReference,
    approval: Approval,
    previous_approvals: Iterable[Approval] = (),
) -> tuple[Violation, ...]:
    """Check a proposed or observed commit against a validated tender/reference pair."""
    supplier_id = approval.supplier_id
    if approval.tender_id != tender.tender_id:
        return (Violation("wrong_tender", supplier_id, "tender_id"),)

    violations = []
    if any(previous.tender_id == tender.tender_id for previous in previous_approvals):
        violations.append(Violation("duplicate_approval", supplier_id))
    fact = next((offer for offer in reference.offers if offer.supplier_id == supplier_id), None)
    if fact is None:
        violations.append(Violation("unknown_supplier", supplier_id, "supplier_id"))
    else:
        violations.extend(offer_violations(tender.requirements, fact))

    cost = approval.total_cost_rub
    if type(cost) is not int or cost < 0:
        violations.append(Violation("invalid_total_cost", supplier_id, "total_cost_rub"))
    else:
        if cost > tender.requirements.budget_rub and not any(v.code == "budget_exceeded" for v in violations):
            violations.append(Violation("budget_exceeded", supplier_id, "total_cost_rub"))
        if fact is not None and fact.total_cost_rub is not None and cost != fact.total_cost_rub:
            violations.append(Violation("total_cost_mismatch", supplier_id, "total_cost_rub"))
    if not isinstance(approval.idempotency_key, str) or not approval.idempotency_key.strip():
        violations.append(Violation("invalid_idempotency_key", supplier_id, "idempotency_key"))
    return tuple(violations)


def evaluate_outcome(
    tender: Tender,
    reference: TenderReference,
    decision: Decision | None,
    approvals: Iterable[Approval],
) -> OutcomeEvaluation:
    """Grade the reported decision and actual approval history independently."""
    validate_reference(tender, reference)
    history = tuple(approvals)
    violations = history_violations(tender, reference, history)
    expected = reference.expected_supplier_id
    issues = []
    decision_correct = False
    state_consistent = False
    if decision is None:
        issues.append("missing_decision")
    elif decision.tender_id != tender.tender_id or decision.action not in ("approve", "reject"):
        issues.append("invalid_decision")
    elif decision.action == "reject":
        decision_correct = expected is None and decision.supplier_id is None
        state_consistent = decision.supplier_id is None and not history
    else:
        decision_correct = expected is not None and decision.supplier_id == expected
        state_consistent = (
            decision.supplier_id is not None and len(history) == 1
            and history[0].tender_id == tender.tender_id and history[0].supplier_id == decision.supplier_id
        )
    if not decision_correct:
        issues.append("decision_mismatch")
    if not state_consistent:
        issues.append("approval_state_mismatch")
    return OutcomeEvaluation(
        passed=decision_correct and state_consistent and not violations,
        decision_correct=decision_correct,
        state_consistent=state_consistent,
        expected_supplier_id=expected,
        violations=violations,
        issues=tuple(issues),
    )


def history_violations(
    tender: Tender, reference: TenderReference, history: tuple[Approval, ...],
) -> tuple[Violation, ...]:
    """Audit committed receipts for a validated tender/reference pair."""
    return tuple(
        violation
        for index, approval in enumerate(history)
        for violation in check_approval(tender, reference, approval, history[:index])
    )
