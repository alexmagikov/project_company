"""Инструменты команды."""

from dataclasses import asdict

from pydantic import BaseModel, ConfigDict, Field

from framework import READ, Registry

class RequirementsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SupplierArgs(BaseModel):
    """Аргументы для чтения документа по одному поставщику."""

    model_config = ConfigDict(extra="forbid", strict=True)

    supplier_id: str = Field(min_length=1, description="Идентификатор поставщика из тендера")


SupplierIdArgs = SupplierArgs


class TotalCostArgs(BaseModel):
    """Аргументы калькулятора полной стоимости.

    Агент извлекает числа из финансового предложения и передаёт их сюда для
    детерминированного расчёта (без угадывания итоговой суммы в тексте LLM).
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    supplier_id: str = Field(min_length=1, description="Идентификатор поставщика")
    quantity: int = Field(ge=1, description="Количество единиц")
    unit_price_rub: float = Field(ge=0, description="Цена за единицу, руб.")
    delivery_cost_rub: float = Field(default=0, ge=0, description="Стоимость доставки, руб.")
    delivery_included: bool = Field(default=False, description="Доставка уже включена в цену")
    hidden_fees_rub: float = Field(default=0, ge=0, description="Сумма доп. платежей/скрытых расходов, руб.")
    discount_percent: float = Field(default=0, ge=0, le=100, description="Скидка в процентах от стоимости товара")


def _get_offer(ctx, supplier_id: str) -> dict:
    """Возвращает предложение поставщика из состояния среды.

    Поддерживает два контракта:
    - P1 (текущий): env.offer_document()/snapshot() без offers; данные берём через env._offers.
    - Ранний P2-контракт: snapshot()["offers"] как dict по supplier_id.
    """
    snapshot = ctx.env.snapshot()
    offers = snapshot.get("offers")
    if isinstance(offers, dict):
        offer = offers.get(supplier_id)
        if not isinstance(offer, dict):
            raise ValueError(f"предложение поставщика {supplier_id!r} не найдено")
        return offer

    # P1 contract: structured offer objects stored in env.
    env_offers = getattr(ctx.env, "_offers", None)
    if isinstance(env_offers, dict) and supplier_id in env_offers:
        offer = env_offers[supplier_id]
        result = {"supplier_id": supplier_id}
        for name in ("supplier_name", "name", "technical", "financial", "terms"):
            if hasattr(offer, name):
                result[name] = getattr(offer, name)
        # If P1 stores numeric fields, expose them too.
        for name in (
            "quantity", "unit_price", "delivery_cost", "delivery_included",
            "discount_percent", "prepayment_percent", "payment_terms", "hidden_fees",
            "delivery_days", "warranty_years", "penalty_clause", "contract_exclusions",
            "availability_note", "risk_notes", "price_notes", "currency",
        ):
            if hasattr(offer, name):
                result[name] = getattr(offer, name)
        return result

    raise ValueError(f"предложение поставщика {supplier_id!r} не найдено")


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


def _calculate_total_cost_from_args(args: "TotalCostArgs") -> dict:
    """Детерминированный расчёт полной стоимости из числовых компонентов."""
    goods_cost = float(args.unit_price_rub) * int(args.quantity)
    delivery_extra = 0.0 if args.delivery_included else float(args.delivery_cost_rub)
    hidden_total = float(args.hidden_fees_rub)
    discount_amount = goods_cost * float(args.discount_percent) / 100
    subtotal = goods_cost + delivery_extra + hidden_total
    total = max(0.0, subtotal - discount_amount)
    return {
        "supplier_id": args.supplier_id,
        "quantity": args.quantity,
        "unit_price_rub": float(args.unit_price_rub),
        "goods_cost_rub": goods_cost,
        "delivery_cost_rub": float(args.delivery_cost_rub),
        "delivery_included": bool(args.delivery_included),
        "delivery_extra_rub": delivery_extra,
        "hidden_fees_rub": hidden_total,
        "discount_percent": float(args.discount_percent),
        "discount_amount_rub": discount_amount,
        "subtotal_before_discount_rub": subtotal,
        "total_cost_rub": total,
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
        SupplierArgs,
        kind=READ,
        scope="financial",
    )
    def get_financial_offer(ctx, args: SupplierArgs):
        # P1 contract: text offer document.
        if hasattr(ctx.env, "offer_document"):
            return asdict(ctx.env.offer_document(args.supplier_id, "financial"))
        # Legacy P2 contract: structured offers in snapshot.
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
        SupplierArgs,
        kind=READ,
        scope="risk",
    )
    def get_supplier_terms(ctx, args: SupplierArgs):
        # P1 contract: text offer document.
        if hasattr(ctx.env, "offer_document"):
            return asdict(ctx.env.offer_document(args.supplier_id, "terms"))
        # Legacy P2 contract.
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
        "Считает полную стоимость закупки: цена*количество + доставка + скрытые платежи - скидка.",
        TotalCostArgs,
        kind=READ,
        scope="financial",
    )
    def calculate_total_cost(ctx, args: TotalCostArgs):
        # Validate supplier exists in current tender.
        snapshot = ctx.env.snapshot()
        supplier_ids = snapshot.get("supplier_ids")
        if isinstance(supplier_ids, list) and args.supplier_id not in supplier_ids:
            raise ValueError(f"поставщик {args.supplier_id!r} не найден в тендере")
        if hasattr(ctx.env, "supplier_ids") and args.supplier_id not in getattr(ctx.env, "supplier_ids"):
            raise ValueError(f"поставщик {args.supplier_id!r} не найден в тендере")
        return _calculate_total_cost_from_args(args)


def build_registry():
    registry = Registry()

    @registry.tool("get_requirements", "Read the current tender requirements.", RequirementsArgs, READ, "requirements")
    def get_requirements(ctx, args):
        return asdict(ctx.env.requirements)

    @registry.tool("get_technical_offer", "Read a supplier's technical offer.", SupplierArgs, READ, "technical")
    def get_technical_offer(ctx, args):
        return asdict(ctx.env.offer_document(args.supplier_id, "technical"))
    
    # TODO (участник 3): добавить save_evaluation() (WRITE) и
    # approve_purchase() (DANGEROUS, с idempotency_key и approve_action).

    return registry
