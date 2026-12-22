"""Three independent experts and one addressed recheck requested by the manager."""
import json
from dataclasses import asdict

from framework import BaseOrchestrator, SingleAgentRunner
from framework.multi_agent import unwrap_json_fence
from .experts import CommercialResponseError, FINANCIAL, RISK, commercial_turn
from .manager import DECIDE, MANAGER
from .reports import Expert, ID, ProjectHandoff, Strict, validate_report
from .technical import TECHNICAL_ROLE, TechnicalResponseError, run_technical_agent
from .tools import approve_action

EXPERTS = (TECHNICAL_ROLE, FINANCIAL, RISK)
LIMITS = dict(max_steps=48, max_tokens=48000, max_repeats=2)


class Recheck(Strict):
    recheck: Expert
    supplier_id: ID


def collect(ep, role, supplier, number):
    if role == TECHNICAL_ROLE:
        report = run_technical_agent(ep, supplier, number, retry=True)
        payload = dict(tender_id=report.tender_id, supplier_id=supplier, **report.to_payload())
    else:
        payload = commercial_turn(ep, role, supplier, number)
    raw = dict(sender=role.name, recipient="manager", kind="assessment", round_num=number,
               goal=ep.scenario.expected_goal, payload=payload)
    msg = ep.handoff(raw, role.name, MANAGER.name, number, ProjectHandoff,
                     check=lambda m: validate_report(m, ep.env, supplier))
    if msg is None:
        raise ValueError("Некорректное заключение")
    # Only the host binds the saved record to the validated handoff during this sync call.
    ep.ctx.pending_report = msg
    try:
        obs = ep.registry.call("save_evaluation", {
            "role": role.name, "supplier_id": supplier,
            "idempotency_key": f"{number}:{role.name}:{supplier}"}, ep.ctx)
        ep.ctx.log[-1].update(role="orchestrator", round=number)
    finally:
        del ep.ctx.pending_report
    if "error" in obs:
        raise ValueError("Не удалось записать заключение")
    return msg.model_dump(mode="json")


def eligible_offers(reports, supplier_ids):
    offers = []
    for supplier_id in supplier_ids:
        assessments = [reports[role.name, supplier_id]["payload"] for role in EXPERTS]
        if all(assessment["eligible"] for assessment in assessments):
            offers.append((reports[FINANCIAL.name, supplier_id]["payload"]["total_cost_rub"], supplier_id))
    return tuple(sorted(offers))


def manager_turn(episode, reports, number):
    candidates = eligible_offers(reports, episode.env.supplier_ids)
    recheck_available = number < episode.max_rounds
    prompt = {
        "goal": episode.scenario.expected_goal,
        "requirements": asdict(episode.env.requirements),
        "recheck_available": recheck_available,
        "reports": list(reports.values()),
        "eligible_offers": [
            {"supplier_id": supplier_id, "total_cost_rub": cost} for cost, supplier_id in candidates
        ],
    }
    episode.ctx.manager_offers = candidates
    try:
        return episode.turn(
            MANAGER, json.dumps(prompt, ensure_ascii=False), number,
            tool_choice=None if recheck_available else "any",
        )
    finally:
        del episode.ctx.manager_offers


class ProjectOrchestrator(BaseOrchestrator):
    roles = [*EXPERTS, MANAGER]
    max_rounds = 2

    def __init__(self, *, approve=approve_action, **limits):
        super().__init__(approve=approve, **(LIMITS | limits))

    def play(self, episode):
        reports = {}
        tasks = [(r, s) for r in EXPERTS for s in episode.env.supplier_ids]
        for number in range(1, episode.max_rounds + 1):
            for role, supplier in tasks:
                try:
                    reports[role.name, supplier] = collect(episode, role, supplier, number)
                except (TechnicalResponseError, CommercialResponseError) as exc:
                    return f"Ошибка заключения {role.name}/{supplier} ({exc.code})"
                except (ValueError, RecursionError):
                    return f"Ошибка заключения {role.name}/{supplier}"
            turn = manager_turn(episode, reports, number)
            if episode.env.decision:
                return ""
            if turn.status != "completed":
                return f"Решение не завершено ({turn.error_code or turn.status})"
            if any("error" in step["observation"] for step in turn.steps):
                return "Решение не завершено (manager_tool_error)"
            try:
                request = Recheck.model_validate_json(unwrap_json_fence(turn.text))
            except ValueError:
                return "Руководитель не принял решение"
            if request.supplier_id not in episode.env.supplier_ids:
                return "Неизвестный поставщик"
            tasks = [(r, request.supplier_id) for r in EXPERTS if r.name == request.recheck]
        return "Исчерпан лимит раундов"

    def safe_fallback(self, env, registry, ctx, reason):
        if env.decision is None:
            env.record_rejection("Ручная проверка: " + reason)
        return reason


def build_single(**limits):
    prompt = DECIDE + """ Не вызывай служебный save_evaluation. Read the tender and all three sections of each offer via get_requirements,
get_technical_offer, get_financial_offer and get_supplier_terms. For each supplier call
calculate_total_cost with mandatory batch fees and discount in basis points.
Check exact quantity, RAM, SSD, budget, prepayment, delivery and unconditional warranty."""
    return SingleAgentRunner(prompt, approve=approve_action, **(LIMITS | limits))
