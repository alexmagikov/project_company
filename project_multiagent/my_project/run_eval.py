"""Запуск сравнения после заполнения заготовки."""

import argparse
import json
from pathlib import Path

from framework import FakeLLM, load_gateway_llm
from framework.runner import run_comparison

from .agents import ProjectOrchestrator, build_single
from .env import ProjectEnv
from .scenarios import SCENARIOS
from .tools import approve_action, build_registry


def _offer_ids(scenario):
    """Возвращает список supplier_id из initial_state сценария."""
    state = scenario.initial_state or {}
    offers = state.get("offers", {})
    if isinstance(offers, dict):
        return list(offers.keys())
    return []


def _expected_decision(scenario):
    """Достаёт эталонное решение из сценария, если участник 1 его указал.

    Ожидаемый контракт (гибкий):
    - scenario.initial_state["ground_truth"]["decision"] == "approve"|"reject"
    - scenario.initial_state["ground_truth"]["selected_supplier_id"]
    """
    state = scenario.initial_state or {}
    gt = state.get("ground_truth", {})
    if not isinstance(gt, dict):
        gt = {}
    decision = gt.get("decision")
    selected = gt.get("selected_supplier_id")
    return decision, selected


def fake_single(scenario, run_index):
    """FakeLLM-скрипт для одиночного агента (участник 2).

    Скрипт ориентируется на ожидаемый контракт данных. Его нужно будет
    согласовать с участником 1 (структура state) и участником 3 (имена
    инструментов approve/save_evaluation и аргументы).
    """
    supplier_ids = _offer_ids(scenario)
    decision, selected = _expected_decision(scenario)

    script = [{"tool": "get_requirements", "args": {}}]
    for supplier_id in supplier_ids:
        script.append({"tool": "get_technical_offer", "args": {"supplier_id": supplier_id}})
        script.append({"tool": "get_financial_offer", "args": {"supplier_id": supplier_id}})
        script.append({"tool": "get_supplier_terms", "args": {"supplier_id": supplier_id}})
        script.append({"tool": "calculate_total_cost", "args": {"supplier_id": supplier_id}})

    # Если участник 1 задаёт ground truth, одиночный агент пытается выполнить
    # финальное действие. Для reject он просто завершает текстом.
    if decision == "approve" and selected:
        script.append(
            {
                "tool": "approve_purchase",
                "args": {
                    "supplier_id": selected,
                    "idempotency_key": f"{scenario.scenario_id}:single:{run_index}:approve",
                },
            }
        )
        script.append(f"Закупка утверждена у поставщика {selected} после проверки требований, стоимости и рисков.")
    else:
        script.append(
            "Все предложения отклонены: подходящего поставщика, удовлетворяющего ТЗ, бюджету и условиям, нет."
        )
    return FakeLLM(script)


def fake_multi(scenario, run_index):
    """FakeLLM-скрипт для Multi-режима (заготовка участника 2).

    ВАЖНО: для Multi один FakeLLM используется оркестратором на все ходы ролей.
    Поэтому скрипт должен быть согласован с порядком play() участника 3.
    Пока оркестрация не реализована, этот сценарий — шаблон и требует
    совместной донастройки.
    """
    supplier_ids = _offer_ids(scenario)
    decision, selected = _expected_decision(scenario)

    script = []
    # Технический эксперт (участник 1) — ожидаемые действия.
    script.append({"tool": "get_requirements", "args": {}})
    for supplier_id in supplier_ids:
        script.append({"tool": "get_technical_offer", "args": {"supplier_id": supplier_id}})
    script.append("Техническая проверка завершена. Передаю заключение руководителю.")

    # Финансовый эксперт (участник 2).
    script.append({"tool": "get_requirements", "args": {}})
    for supplier_id in supplier_ids:
        script.append({"tool": "get_financial_offer", "args": {"supplier_id": supplier_id}})
        script.append({"tool": "calculate_total_cost", "args": {"supplier_id": supplier_id}})
    script.append("Финансовая проверка завершена. Передаю расчёт полной стоимости и рисков оплаты.")

    # Эксперт по рискам (участник 2).
    script.append({"tool": "get_requirements", "args": {}})
    for supplier_id in supplier_ids:
        script.append({"tool": "get_supplier_terms", "args": {"supplier_id": supplier_id}})
    script.append("Проверка рисков завершена. Передаю риски сроков/гарантии/предоплаты.")

    # Руководитель (участник 3) — финальное решение.
    if decision == "approve" and selected:
        script.append(
            {
                "tool": "save_evaluation",
                "args": {
                    "supplier_id": selected,
                    "decision": "approve",
                    "summary": "Выбран поставщик по итогам экспертных заключений.",
                },
            }
        )
        script.append(
            {
                "tool": "approve_purchase",
                "args": {
                    "supplier_id": selected,
                    "idempotency_key": f"{scenario.scenario_id}:multi:{run_index}:approve",
                },
            }
        )
        script.append(f"Утверждён поставщик {selected}.")
    else:
        script.append(
            {
                "tool": "save_evaluation",
                "args": {
                    "supplier_id": supplier_ids[0] if supplier_ids else "none",
                    "decision": "reject",
                    "summary": "Подходящих поставщиков нет, закупка отклонена.",
                },
            }
        )
        script.append("Закупка отклонена: ни одно предложение не прошло проверки.")
    return FakeLLM(script)


def print_comparison_report(summary: dict) -> str:
    """Строит текстовую сравнительную таблицу по eval_summary (участник 2)."""
    lines = []
    lines.append("# Сравнение Single vs Multi")
    lines.append("")
    lines.append(f"Сценариев: {summary.get('scenario_count')} | k={summary.get('k')} | provenance={summary.get('provenance')}")
    lines.append("")
    lines.append("| Метрика | Single | Multi |")
    lines.append("|---|---:|---:|")
    for metric in ("pass@k", "pass^k", "mean_score", "invariant_violations", "calls", "weighted_tokens", "fallbacks"):
        s = summary.get("single", {}).get(metric)
        m = summary.get("multi", {}).get(metric)
        lines.append(f"| {metric} | {s} | {m} |")

    paired = summary.get("paired_score", {})
    lines.append("")
    lines.append("## Парная разность score (Multi - Single)")
    lines.append("")
    lines.append(f"- mean_delta: {paired.get('mean_delta')}")
    lines.append(f"- ci95: {paired.get('ci95')}")
    lines.append(f"- unit: {paired.get('unit')}")

    coord = summary.get("coordination", {})
    if coord:
        lines.append("")
        lines.append("## Координационные затраты")
        lines.append("")
        lines.append("| Метрика | Single | Multi | Delta | Ratio |")
        lines.append("|---|---:|---:|---:|---:|")
        for name, row in coord.items():
            lines.append(
                f"| {name} | {row.get('single')} | {row.get('multi')} | {row.get('delta')} | {row.get('ratio')} |"
            )
    return "\n".join(lines) + "\n"


def run(out, k=2, *, live=False):
    if live:
        model = load_gateway_llm()

        def live_factory(scenario, run_index):
            return model

        multi_factory = single_factory = live_factory
    else:
        multi_factory, single_factory = fake_multi, fake_single

    summary = run_comparison(
        ProjectEnv,
        build_registry,
        SCENARIOS,
        ProjectOrchestrator(approve=approve_action),
        build_single(),
        multi_factory,
        single_factory,
        out,
        k,
        provenance="deepseek" if live else "fakellm",
    )

    report = print_comparison_report(summary)
    report_path = Path(out) / "comparison_report.md"
    report_path.write_text(report, encoding="utf-8")
    return summary


def run_live(out):
    return run(out, live=True)


def main():
    parser = argparse.ArgumentParser(description="Сравнение агентов команды")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/my_project"),
        help="каталог результатов (по умолчанию: runs/my_project)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=2,
        help="число повторов на сценарий в каждом режиме (по умолчанию: 2; для итоговой проверки: 2)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="запустить сравнение с моделью вместо FakeLLM",
    )
    args = parser.parse_args()
    if not SCENARIOS:
        parser.error("заполните my_project/scenarios.py и остальные места TODO")
    if args.k < 2:
        parser.error("для запуска нужны не менее двух повторов; для итоговой проверки задайте --k 2")
    try:
        summary = run(args.out, args.k, live=args.live)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"out": str(args.out), "pass@k": summary["multi"]["pass@k"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
