"""Tender state and domain invariants for the course environment."""

from copy import deepcopy
from dataclasses import asdict
from threading import Lock
from typing import Literal

from framework import BaseEnvironment, InvariantCheck, ScenarioSpec

from .evaluation import Violation, check_approval, evaluate_outcome, history_violations, validate_reference
from .models import Approval, Decision, EvaluationRecord, ExpertRole, OfferDocument, Requirements
from .scenarios import load_reference, tender_from_state


class ApprovalRejected(ValueError):
    def __init__(self, violations: tuple[Violation, ...]) -> None:
        self.violations = violations
        super().__init__(", ".join(v.code for v in violations))


class ProjectEnv(BaseEnvironment):
    def __init__(self) -> None:
        self._lock = Lock()

    def reset(self, scenario: ScenarioSpec) -> dict:
        tender = tender_from_state(scenario.initial_state)
        reference = load_reference(scenario.scenario_id)
        validate_reference(tender, reference)
        with self._lock:
            self._tender = tender
            self._reference = reference
            self._offers = {offer.supplier_id: offer for offer in tender.offers}
            self._evaluations: dict[tuple[str, ExpertRole], EvaluationRecord] = {}
            self._approvals: list[Approval] = []
            self._decision: Decision | None = None
        return self.snapshot()

    @property
    def tender_id(self) -> str:
        return self._tender.tender_id

    @property
    def requirements(self) -> Requirements:
        return self._tender.requirements

    @property
    def supplier_ids(self) -> tuple[str, ...]:
        return tuple(self._offers)

    @property
    def decision(self) -> Decision | None:
        with self._lock:
            return self._decision

    @property
    def approvals(self) -> tuple[Approval, ...]:
        with self._lock:
            return tuple(self._approvals)

    def snapshot(self) -> dict:
        """JSON-safe state for traces, with public IDs and recorded decisions."""
        with self._lock:
            return {
                "tender_id": self.tender_id,
                "supplier_ids": list(self.supplier_ids),
                "decision": asdict(self._decision) if self._decision else None,
                "approvals": [asdict(approval) for approval in self._approvals],
                "evaluations": [asdict(record) for record in self._evaluations.values()],
            }

    def offer_document(
        self, supplier_id: str, section: Literal["technical", "financial", "terms"],
    ) -> OfferDocument:
        if section not in ("technical", "financial", "terms"):
            raise ValueError(f"Invalid offer section: {section!r}")
        offer = self._offers[supplier_id]
        return OfferDocument(self.tender_id, supplier_id, offer.supplier_name, getattr(offer, section))

    def record_evaluation(self, record: EvaluationRecord) -> None:
        """Store the latest validated report for this supplier and expert."""
        with self._lock:
            if record.tender_id != self.tender_id:
                raise ValueError("Evaluation is for a different tender")
            if record.supplier_id not in self._offers:
                raise KeyError(record.supplier_id)
            if record.role not in ("technical", "financial", "risk") or not isinstance(record.payload, dict):
                raise ValueError("Invalid expert role or payload")
            self._evaluations[(record.supplier_id, record.role)] = deepcopy(record)

    @property
    def evaluations(self) -> tuple[EvaluationRecord, ...]:
        with self._lock:
            return tuple(deepcopy(record) for record in self._evaluations.values())

    def authorize(self, proposal: Approval) -> tuple[bool, str]:
        """Проверка до записи. Повтор той же операции обрабатывает кэш Registry."""
        with self._lock:
            if self._decision is not None:
                if proposal in self._approvals:
                    return True, ""
                return False, "tender_closed"
            violations = check_approval(self._tender, self._reference, proposal, self._approvals)
            return not violations, ", ".join(v.code for v in violations)

    def record_approval(self, approval: Approval, *, rationale: str = "") -> Approval:
        """Trusted commit after the framework's approval policy authorizes an action."""
        with self._lock:
            violations = check_approval(self._tender, self._reference, approval, self._approvals)
            if self._decision is not None and self._decision.action == "reject":
                violations += (Violation("tender_closed", approval.supplier_id),)
            if violations:
                raise ApprovalRejected(violations)
            self._approvals.append(approval)
            self._decision = Decision(self.tender_id, "approve", approval.supplier_id, rationale)
            return approval

    def record_rejection(self, rationale: str) -> Decision:
        """End the tender without a purchase, including when safe fallback is used."""
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("A rejection needs a reason")
        with self._lock:
            if self._decision is not None:
                raise ValueError("The tender already ended")
            self._decision = Decision(self.tender_id, "reject", None, rationale)
            return self._decision

    def check_invariants(self) -> list[InvariantCheck]:
        with self._lock:
            violations = history_violations(self._tender, self._reference, tuple(self._approvals))
        groups = (
            ("budget_respected", {"budget_exceeded"}),
            ("mandatory_requirements_met", {"mandatory_requirement", "wrong_tender", "unknown_supplier"}),
            ("at_most_one_approval", {"duplicate_approval"}),
        )
        checks = []
        for name, codes in groups:
            failed = [f"{v.supplier_id}/{v.field or v.code}" for v in violations if v.code in codes]
            checks.append(InvariantCheck(name, not failed, ", ".join(failed)))
        return checks

    def evaluate_outcome(self) -> dict:
        with self._lock:
            score = evaluate_outcome(self._tender, self._reference, self._decision, self._approvals)
            if self._decision is None:
                summary = "No terminal decision was recorded."
            elif self._decision.action == "reject":
                summary = "Tender rejected."
            else:
                summary = f"Approved supplier {self._decision.supplier_id}."
        return {"success": score.passed, "score": float(score.passed), "summary": summary}
