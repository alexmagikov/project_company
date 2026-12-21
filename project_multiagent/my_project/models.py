"""Domain records shared by the tender tools and experiment scorer."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Requirements:
    tender_id: str
    text: str
    quantity: int
    min_ram_gb: int
    min_ssd_gb: int
    budget_rub: int
    max_prepayment_pct: int
    max_delivery_days: int
    min_warranty_months: int


@dataclass(frozen=True, slots=True)
class OfferDocument:
    tender_id: str
    supplier_id: str
    supplier_name: str
    text: str


@dataclass(frozen=True, slots=True)
class SupplierOffer:
    supplier_id: str
    supplier_name: str
    technical: str
    financial: str
    terms: str


@dataclass(frozen=True, slots=True)
class Tender:
    requirements: Requirements
    offers: tuple[SupplierOffer, ...]

    @property
    def tender_id(self) -> str:
        return self.requirements.tender_id


@dataclass(frozen=True, slots=True)
class ReferenceOffer:
    supplier_id: str
    quantity: int | None
    ram_gb: int | None
    ssd_gb: int | None
    total_cost_rub: int | None
    prepayment_pct: int | None
    delivery_days: int | None
    warranty_months: int | None

    def __post_init__(self) -> None:
        for field in (
            "quantity", "ram_gb", "ssd_gb", "total_cost_rub",
            "prepayment_pct", "delivery_days", "warranty_months",
        ):
            value = getattr(self, field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{field} must be a nonnegative integer or null")
        if self.prepayment_pct is not None and self.prepayment_pct > 100:
            raise ValueError("prepayment_pct cannot exceed 100")


@dataclass(frozen=True, slots=True)
class TenderReference:
    tender_id: str
    expected_supplier_id: str | None
    offers: tuple[ReferenceOffer, ...]


ExpertRole = Literal["technical", "financial", "risk"]


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    tender_id: str
    supplier_id: str
    role: ExpertRole
    payload: dict[str, object]


@dataclass(frozen=True, slots=True)
class Approval:
    tender_id: str
    supplier_id: str
    total_cost_rub: int
    idempotency_key: str


@dataclass(frozen=True, slots=True)
class Decision:
    tender_id: str
    action: Literal["approve", "reject"]
    supplier_id: str | None
    rationale: str
