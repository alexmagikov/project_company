"""Run comparison for the project."""

import argparse
import json
from pathlib import Path

from framework import load_gateway_llm
from framework.runner import run_comparison

from .agents import ProjectOrchestrator, build_single
from .env import ProjectEnv
from .scenarios import SCENARIOS
from .scripts import fake_multi, fake_single
from .tools import approve_action, build_registry, register_participant2_tools


def _build_registry():
    registry = build_registry()
    # build_registry() already registers P2 tools in current integration,
    # but keep this call safe for isolated usage.
    existing = {s["name"] for s in registry.schemas()}
    if "calculate_total_cost" not in existing:
        register_participant2_tools(registry)
    return registry


def print_comparison_report(summary: dict) -> str:
    """Build a short human-readable comparison table from eval_summary."""
    lines = []
    lines.append("# Single vs Multi comparison")
    lines.append("")
    lines.append(
        f"Scenarios: {summary.get('scenario_count')} | k={summary.get('k')} | provenance={summary.get('provenance')}"
    )
    lines.append("")
    lines.append("| Metric | Single | Multi |")
    lines.append("|---|---:|---:|")
    for metric in ("pass@k", "pass^k", "mean_score", "invariant_violations", "calls", "weighted_tokens", "fallbacks"):
        s = summary.get("single", {}).get(metric)
        m = summary.get("multi", {}).get(metric)
        lines.append(f"| {metric} | {s} | {m} |")

    paired = summary.get("paired_score", {})
    lines.append("")
    lines.append("## Paired score delta (Multi - Single)")
    lines.append("")
    lines.append(f"- mean_delta: {paired.get('mean_delta')}")
    lines.append(f"- ci95: {paired.get('ci95')}")
    lines.append(f"- unit: {paired.get('unit')}")

    coord = summary.get("coordination", {})
    if coord:
        lines.append("")
        lines.append("## Coordination costs")
        lines.append("")
        lines.append("| Metric | Single | Multi | Delta | Ratio |")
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
        _build_registry,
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
    parser = argparse.ArgumentParser(description="Run project Single vs Multi comparison")
    parser.add_argument("--out", type=Path, default=Path("runs/my_project"), help="Output directory")
    parser.add_argument("--k", type=int, default=2, help="Runs per scenario per mode")
    parser.add_argument("--live", action="store_true", help="Use real LLM instead of FakeLLM")
    args = parser.parse_args()
    if not SCENARIOS:
        parser.error("No scenarios found in my_project/scenarios.py")
    if args.k < 2:
        parser.error("Use --k >= 2 for pass@k/pass^k")
    try:
        summary = run(args.out, args.k, live=args.live)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"out": str(args.out), "pass@k": summary["multi"]["pass@k"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
