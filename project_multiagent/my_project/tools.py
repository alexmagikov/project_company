"""Инструменты команды."""

from dataclasses import asdict

from pydantic import BaseModel, ConfigDict, Field

from framework import READ, Registry

class RequirementsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SupplierArgs(BaseModel):
    """Аргументы для чтения/расчёта по одному поставщику."""
    model_config = ConfigDict(extra="forbid", strict=True)
    supplier_id: str = Field(min_length=1, description="Идентификатор поставщика из тендера")

SupplierIdArgs = SupplierArgs

def _get_offer(ctx, supplier_id: str) -> dict:
    """Возвращает предложение поставщика из состояния среды.

    Контракт (участник 1): state["offers"] — dict по supplier_id.
    Если структура отличается, инструмент вернёт понятную ошибку.
    """
    state = ctx.env.snapshot()
    offers = state.get("offers")
    if not isinstance(offers, dict):
        raise ValueError("в состоянии нет словаря offers")
    offer = offers.get(supplier_id)
    if not isinstance(offer, dict):
        raise ValueError(f"предложение поставщика {supplier_id!r} не найдено")
    return offer


def _as_money(value, field_name: str) -> float:
    """Преобразует денежное/числовое поле в float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"поле {field_name} должно быть числом")
    return float(value)


def _calculate_total_cost(offer: dict) -> dict:
    """Считает полную стоимость закупки по коммерческому предложению.

    Учитывает: цена * количество, доставка (если не включена), явные скрытые
    платежи (hidden_fees) и скидку discount_percent. Формула намеренно
    прозрачная, чтобы её можно было проверить в тестах и объяснить на защите.
    """
    quantity = offer.get("quantity", 1)
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 1:
        raise ValueError("поле quantity должно быть целым числом >= 1")

    unit_price = _as_money(offer.get("unit_price", 0), "unit_price")
    goods_cost = unit_price * quantity

    delivery_cost = _as_money(offer.get("delivery_cost", 0), "delivery_cost")
    delivery_included = bool(offer.get("delivery_included", False))
    delivery_extra = 0.0 if delivery_included else delivery_cost

    hidden_fees = offer.get("hidden_fees", [])
    if hidden_fees is None:
        hidden_fees = []
    if not isinstance(hidden_fees, list):
        raise ValueError("поле hidden_fees должно быть списком")
    hidden_total = 0.0
    normalized_fees = []
    for fee in hidden_fees:
        if not isinstance(fee, dict):
            raise ValueError("каждый элемент hidden_fees должен быть объектом")
        amount = _as_money(fee.get("amount", 0), "hidden_fees.amount")
        name = str(fee.get("name", "дополнительный платёж"))
        hidden_total += amount
        normalized_fees.append({"name": name, "amount": amount})

    discount_percent = _as_money(offer.get("discount_percent", 0), "discount_percent")
    if not 0 <= discount_percent <= 100:
        raise ValueError("discount_percent должен быть в диапазоне 0..100")
    discount_amount = goods_cost * discount_percent / 100

    subtotal = goods_cost + delivery_extra + hidden_total
    total = subtotal - discount_amount
    if total < 0:
        total = 0.0

    return {
        "supplier_id": offer.get("supplier_id"),
        "name": offer.get("name"),
        "quantity": quantity,
        "unit_price": unit_price,
        "goods_cost": goods_cost,
        "delivery_cost": delivery_cost,
        "delivery_included": delivery_included,
        "delivery_extra": delivery_extra,
        "hidden_fees": normalized_fees,
        "hidden_fees_total": hidden_total,
        "discount_percent": discount_percent,
        "discount_amount": discount_amount,
        "subtotal_before_discount": subtotal,
        "total_cost": total,
    }


def approve_action(tool, args, ctx):
    # TODO (участник 1): задайте условия разрешения для каждого опасного инструмента.
    # Примерная идея для тендера: approve_purchase разрешён только если поставщик
    # существует, проходит обязательные требования, total_cost <= budget и закупка
    # ещё не утверждена. Решение должно опираться на state/env, а не на текст LLM.
    return False, "правило ещё не задано"


def register_participant2_tools(registry: Registry) -> None:
    """Регистрирует READ-инструменты участника 2 (финансы/риски/расчёт)."""

    @registry.tool(
        "get_financial_offer",
        "Возвращает финансовую часть предложения поставщика: цена, доставка, скидка, предоплата, скрытые платежи.",
        SupplierIdArgs,
        kind=READ,
        scope="financial",
    )
    def get_financial_offer(ctx, args: SupplierIdArgs):
        offer = _get_offer(ctx, args.supplier_id)
        return {
            "supplier_id": args.supplier_id,
            "name": offer.get("name"),
            "currency": offer.get("currency", "RUB"),
            "quantity": offer.get("quantity"),
            "unit_price": offer.get("unit_price"),
            "delivery_cost": offer.get("delivery_cost", 0),
            "delivery_included": bool(offer.get("delivery_included", False)),
            "discount_percent": offer.get("discount_percent", 0),
            "prepayment_percent": offer.get("prepayment_percent"),
            "payment_terms": offer.get("payment_terms"),
            "hidden_fees": offer.get("hidden_fees", []),
            "price_notes": offer.get("price_notes", ""),
        }

    @registry.tool(
        "get_supplier_terms",
        "Возвращает договорные/рисковые условия поставщика: срок поставки, гарантия, предоплата, исключения.",
        SupplierIdArgs,
        kind=READ,
        scope="risk",
    )
    def get_supplier_terms(ctx, args: SupplierIdArgs):
        offer = _get_offer(ctx, args.supplier_id)
        return {
            "supplier_id": args.supplier_id,
            "name": offer.get("name"),
            "delivery_days": offer.get("delivery_days"),
            "warranty_years": offer.get("warranty_years"),
            "prepayment_percent": offer.get("prepayment_percent"),
            "payment_terms": offer.get("payment_terms"),
            "penalty_clause": offer.get("penalty_clause"),
            "contract_exclusions": offer.get("contract_exclusions", []),
            "availability_note": offer.get("availability_note", ""),
            "risk_notes": offer.get("risk_notes", ""),
        }

    @registry.tool(
        "calculate_total_cost",
        "Считает полную стоимость закупки по поставщику с учётом доставки, скрытых платежей и скидки.",
        SupplierIdArgs,
        kind=READ,
        scope="financial",
    )
    def calculate_total_cost(ctx, args: SupplierIdArgs):
        offer = _get_offer(ctx, args.supplier_id)
        return _calculate_total_cost(offer)


def build_registry():
    registry = Registry()

    @registry.tool("get_requirements", "Read the current tender requirements.", RequirementsArgs, READ, "requirements")
    def get_requirements(ctx, args):
        return asdict(ctx.env.requirements)

    @registry.tool("get_technical_offer", "Read a supplier's technical offer.", SupplierArgs, READ, "technical")
    def get_technical_offer(ctx, args):
        return asdict(ctx.env.offer_document(args.supplier_id, "technical"))
    
    # Участник 2: финансовые/рисковые READ-инструменты.
    register_participant2_tools(registry)

    # TODO (участник 3): добавить save_evaluation() (WRITE) и
    # approve_purchase() (DANGEROUS, с idempotency_key и approve_action).

    return registry
