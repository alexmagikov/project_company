"""Три независимых эксперта и один адресный повтор по запросу руководителя."""
import json

from framework import BaseOrchestrator, FilteredRegistry, SingleAgentRunner
from .experts import FINANCIAL, RISK, commercial_turn
from .manager import DECIDE, MANAGER
from .reports import Expert, ID, ProjectHandoff, Strict, validate_report
from .technical import TECHNICAL_ROLE, run_technical_agent
from .tools import approve_action

EXPERTS = (TECHNICAL_ROLE, FINANCIAL, RISK)
LIMITS = dict(max_steps=48, max_tokens=48000, max_repeats=2)


class Recheck(Strict):
    recheck: Expert
    supplier_id: ID


def collect(ep, role, supplier, number):
    if role == TECHNICAL_ROLE:
        report = run_technical_agent(ep, supplier, number)
        payload = dict(tender_id=report.tender_id, supplier_id=supplier, **report.to_payload())
    else:
        payload = commercial_turn(ep, role, supplier, number)
    raw = dict(sender=role.name, recipient="manager", kind="assessment", round_num=number,
               goal=ep.scenario.expected_goal, payload=payload)
    msg = ep.handoff(raw, role.name, MANAGER.name, number, ProjectHandoff,
                     check=lambda m: validate_report(m, ep.env, supplier))
    if msg is None:
        raise ValueError("Некорректное заключение")
    # Только хост на время этого синхронного вызова связывает запись с проверенным сообщением.
    ep.ctx.pending_report = msg
    try:
        obs = FilteredRegistry(ep.registry, MANAGER).call("save_evaluation", {
            "role": role.name, "supplier_id": supplier,
            "idempotency_key": f"{number}:{role.name}:{supplier}"}, ep.ctx)
        ep.ctx.log[-1].update(role=MANAGER.name, round=number)
    finally:
        del ep.ctx.pending_report
    if "error" in obs:
        raise ValueError("Не удалось записать заключение")
    return msg.model_dump(mode="json")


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
                except (ValueError, RecursionError):
                    return f"Ошибка заключения {role.name}/{supplier}"
            prompt = {"goal": episode.scenario.expected_goal, "reports": list(reports.values())}
            turn = episode.turn(MANAGER, json.dumps(prompt, ensure_ascii=False), number)
            if episode.env.decision:
                return ""
            if turn.status != "completed" or any("error" in s["observation"] for s in turn.steps):
                return "Решение не завершено"
            try:
                request = Recheck.model_validate_json(turn.text)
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
    prompt = DECIDE + """ Прочитай ТЗ и все три раздела каждого КП через get_requirements,
get_technical_offer, get_financial_offer и get_supplier_terms. Для каждого поставщика вызови
calculate_total_cost с обязательными сборами за партию и скидкой в базисных пунктах.
Проверь точное количество, RAM, SSD, бюджет, предоплату, срок и безусловную гарантию."""
    return SingleAgentRunner(prompt, approve=approve_action, **(LIMITS | limits))
