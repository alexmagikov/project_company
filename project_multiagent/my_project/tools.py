"""Participant 1 READ tools registered in the course framework."""

from dataclasses import asdict

from pydantic import BaseModel, ConfigDict, Field

from framework import READ, Registry


class RequirementsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SupplierArgs(RequirementsArgs):
    supplier_id: str = Field(min_length=1)


def approve_action(tool, args, ctx):
    # TODO: задайте условия разрешения для каждого опасного инструмента.
    return False, "правило ещё не задано"


def build_registry():
    registry = Registry()

    @registry.tool("get_requirements", "Read the current tender requirements.", RequirementsArgs, READ, "requirements")
    def get_requirements(ctx, args):
        return asdict(ctx.env.requirements)

    @registry.tool("get_technical_offer", "Read a supplier's technical offer.", SupplierArgs, READ, "technical")
    def get_technical_offer(ctx, args):
        return asdict(ctx.env.offer_document(args.supplier_id, "technical"))

    return registry
