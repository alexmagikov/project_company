"""Строгие схемы данных между экспертами и руководителем."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from framework import HandoffMessage
from .technical import TechnicalResponseError, check_technical_evidence

ID = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)] # Идентификатор тендера, поставщика и т.д.
Amount = Annotated[int, Field(ge=0)] 
Expert = Literal["technical", "financial", "risk"]


# Общие строгие правила
class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


# Обязательная доплата
class Fee(Strict):
    label: ID
    amount_rub: Amount


# Исходные данные для расчёта стоимости
class Cost(Strict):
    quantity: int = Field(gt=0)
    unit_price_rub: Amount
    discount_bps: int = Field(ge=0, le=10000)
    fees: list[Fee]

    def calculate(self):
        subtotal = self.quantity * self.unit_price_rub
        discount = (subtotal * self.discount_bps + 5000) // 10000
        fees = sum(f.amount_rub for f in self.fees)
        return Breakdown(subtotal=subtotal, discount=discount, fees=fees,
                         total=subtotal - discount + fees)


# Результат расчёта стоимости
class Breakdown(Strict):
    subtotal: Amount
    discount: Amount
    fees: Amount
    total: Amount


# Общая основа заключение экспертом
class Report(Strict):
    tender_id: ID
    supplier_id: ID
    eligible: bool


# Результат проверки одной характеристики
class Finding(Strict):
    field: Literal["quantity", "ram_gb", "ssd_gb"]
    required: Amount
    offered: Amount | None
    status: Literal["pass", "fail", "missing"]
    evidence: str | None


# Техническое задание с проверками характеристик
class Technical(Report):
    findings: list[Finding] = Field(min_length=3, max_length=3)


# Финансовое заключение
class Financial(Report):
    total_cost_rub: Amount | None
    prepayment_pct: int | None = Field(ge=0, le=100)
    cost_breakdown: Breakdown | None
    notes: list[str]


def financial_eligible(report: Financial, requirements) -> bool:
    return (
        report.total_cost_rub is not None
        and 0 < report.total_cost_rub <= requirements.budget_rub
        and report.prepayment_pct is not None
        and report.prepayment_pct <= requirements.max_prepayment_pct
    )


# Заключение по условиям поставки
class Risk(Report):
    delivery_days: Amount | None
    warranty_months: Amount | None
    notes: list[str]


# Сообщение руководителю от эксперта
class ProjectHandoff(HandoffMessage):
    sender: Expert
    recipient: Literal["manager"]
    kind: Literal["assessment"]
    payload: Technical | Financial | Risk

def financial_eligible(report: Financial, req) -> bool:
    return (
            report.total_cost_rub is not None
            and report.cost_breakdown is not None
            and 0 < report.total_cost_rub <= req.budget_rub
            and report.prepayment_pct is not None
            and 0 <= report.prepayment_pct <= req.max_prepayment_pct
    )

# Проверка содержимого заключения
def validate_report(msg, env, supplier):
    p, req = msg.payload, env.requirements
    if (p.tender_id, p.supplier_id) != (env.tender_id, supplier):
        return "Другой тендер или поставщик"
    if not isinstance(p, {"technical": Technical, "financial": Financial, "risk": Risk}[msg.sender]):
        return "Неверная схема роли"
    if isinstance(p, Technical):
        limits = {"quantity": req.quantity, "ram_gb": req.min_ram_gb, "ssd_gb": req.min_ssd_gb}
        text = env.offer_document(supplier, "technical").text
        if {f.field for f in p.findings} != set(limits):
            return "Не все технические поля"
        for f in p.findings:
            if f.required != limits[f.field]:
                return "Порог отличается от ТЗ"
            if f.offered is None:
                if f.status != "missing" or f.evidence is not None:
                    return "Противоречивое отсутствие данных"
            else:
                ok = f.offered == f.required if f.field == "quantity" else f.offered >= f.required
                if f.status != ("pass" if ok else "fail"):
                    return "Вывод не соответствует техническому порогу"
            try:
                check_technical_evidence(f.field, f.offered, f.evidence, text)
            except TechnicalResponseError as exc:
                return str(exc)
        eligible = all(f.status == "pass" for f in p.findings)
    elif isinstance(p, Financial):
        b = p.cost_breakdown
        if (b is None) != (p.total_cost_rub is None) or (b and (
                b.total != p.total_cost_rub or b.discount > b.subtotal
                or b.total != b.subtotal - b.discount + b.fees)):
            return "Суммы не сходятся"
        eligible = financial_eligible(p, req)
    else:
        eligible = (p.delivery_days is not None and p.delivery_days <= req.max_delivery_days
                    and p.warranty_months is not None and p.warranty_months >= req.min_warranty_months)
    return "" if eligible == p.eligible else "Вывод не соответствует фактам"
