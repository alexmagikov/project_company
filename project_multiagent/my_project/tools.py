"""Participant 1 READ tools registered in the course framework."""

from dataclasses import asdict

from pydantic import BaseModel, ConfigDict, Field

from framework import READ, Registry
from .manager import Purchase, register_manager_tools
from .reports import Cost


class RequirementsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SupplierArgs(RequirementsArgs):
    supplier_id: str = Field(min_length=1)


def approve_action(tool, args, ctx):
    if tool.name != "approve_purchase" or not isinstance(args, Purchase):
        return False, "Неизвестная операция"
    return ctx.env.authorize(args.receipt(ctx.env))


def build_registry():
    registry = Registry()
    register_manager_tools(registry)

    @registry.tool("get_requirements", "Read the current tender requirements.", RequirementsArgs, READ, "requirements")
    def get_requirements(ctx, args):
        return asdict(ctx.env.requirements)

    @registry.tool("get_technical_offer", "Read a supplier's technical offer.", SupplierArgs, READ, "technical")
    def get_technical_offer(ctx, args):
        return asdict(ctx.env.offer_document(args.supplier_id, "technical"))

    @registry.tool("get_financial_offer", "Цена и предоплата", SupplierArgs, READ, "financial")
    def get_financial_offer(ctx, args):
        return asdict(ctx.env.offer_document(args.supplier_id, "financial"))

    @registry.tool("get_supplier_terms", "Сроки и гарантии", SupplierArgs, READ, "terms")
    def get_supplier_terms(ctx, args):
        return asdict(ctx.env.offer_document(args.supplier_id, "terms"))

    @registry.tool("calculate_total_cost", "Скидка до сборов, только целые рубли", Cost, READ, "financial")
    def calculate_total_cost(ctx, args):
        return args.calculate().model_dump()

    return registry
