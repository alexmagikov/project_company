"""Реестр инструментов чтения, расчёта стоимости и принятия решения."""

from dataclasses import asdict

from pydantic import BaseModel, ConfigDict, Field

from framework import READ, Registry
from .manager import Purchase, register_manager_tools
from .reports import Cost


class RequirementsArgs(BaseModel):
    """Чтение требований не принимает аргументов: тендер уже выбран средой."""

    model_config = ConfigDict(extra="forbid", strict=True)


class SupplierArgs(BaseModel):
    """Аргументы для чтения документа по одному поставщику."""

    model_config = ConfigDict(extra="forbid", strict=True)

    supplier_id: str = Field(min_length=1, description="Идентификатор поставщика из тендера")


def approve_action(tool, args, ctx):
    """Каркас вызывает эту проверку перед опасным действием DANGEROUS."""
    if tool.name != "approve_purchase" or not isinstance(args, Purchase):
        return False, "Неподдерживаемое опасное действие"
    candidates = getattr(ctx, "manager_offers", None)
    if candidates is not None and candidates[:1] != ((args.total_cost_rub, args.supplier_id),):
        return False, "Approve the first eligible offer at its verified cost"
    return ctx.env.authorize(args.receipt(ctx.env))


def register_commercial_tools(registry: Registry) -> None:
    """Добавляет чтение финансов и условий поставки, а также калькулятор."""

    @registry.tool(
        "get_financial_offer",
        "Read a supplier's financial offer document.",
        SupplierArgs,
        kind=READ,
        scope="financial",
    )
    def get_financial_offer(ctx, args: SupplierArgs):
        return asdict(ctx.env.offer_document(args.supplier_id, "financial"))

    @registry.tool(
        "get_supplier_terms",
        "Read a supplier's delivery/terms document.",
        SupplierArgs,
        kind=READ,
        scope="terms",
    )
    def get_supplier_terms(ctx, args: SupplierArgs):
        return asdict(ctx.env.offer_document(args.supplier_id, "terms"))

    @registry.tool(
        "calculate_total_cost",
        "Calculate total purchase cost from structured cost components.",
        Cost,
        kind=READ,
        scope="financial",
    )
    def calculate_total_cost(ctx, args: Cost):
        return args.calculate().model_dump()


def build_registry() -> Registry:
    """Собирает общий реестр; доступ отдельных ролей ограничивает каркас."""
    registry = Registry()
    register_manager_tools(registry)

    @registry.tool("get_requirements", "Read the current tender requirements.", RequirementsArgs, READ, "requirements")
    def get_requirements(ctx, args):
        return asdict(ctx.env.requirements)

    @registry.tool("get_technical_offer", "Read a supplier's technical offer.", SupplierArgs, READ, "technical")
    def get_technical_offer(ctx, args):
        return asdict(ctx.env.offer_document(args.supplier_id, "technical"))

    register_commercial_tools(registry)
    return registry
