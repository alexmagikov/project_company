"""Анализ результатов company.runner."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

READ_TOOLS = {"get_state", "get_reports", "read_notes"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_traces(path: Path):
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc


def run_dirs(path: Path) -> list[Path]:
    """Одиночный прогон или каталог с run_1, run_2, ..."""
    if (path / "summary.json").is_file():
        return [path]
    dirs = sorted(
        (p for p in path.glob("run_*") if p.is_dir() and p.name[4:].isdigit()),
        key=lambda p: int(p.name[4:]),
    )
    if not dirs:
        raise ValueError(f"В {path} нет summary.json или каталогов run_N")
    return dirs


def signature(step: dict) -> tuple[str, str]:
    """Одинаковые JSON-аргументы сравниваются независимо от порядка ключей."""
    args = step["args"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    if step["tool"] in {"get_state", "get_reports"} and isinstance(args, dict):
        args = {"scope": "all", **args}
    return step["tool"], json.dumps(args, sort_keys=True, ensure_ascii=False)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def analyze(path: Path) -> dict:
    tools, statuses, errors = Counter(), Counter(), Counter()
    reads = repeated = prefetched = corrected = days = 0
    episodes, missing_traces, locations = [], [], []
    for directory in run_dirs(path):
        summary = read_json(directory / "summary.json")
        episodes.extend(summary["episodes"])
        trace_path = directory / "traces.jsonl"
        if not trace_path.exists():
            missing_traces.append(str(directory))
            continue
        for trace in read_traces(trace_path):
            for day in trace["days"]:
                days += 1
                statuses[day["status"]] += 1
                seen_reads = set()
                pending = {}  # Последняя исправимая ошибка каждого инструмента за день.
                for step in day["steps"]:
                    tool = step["tool"]
                    obs = step["observation"]
                    tools[tool] += 1
                    success = "result" in obs and "error" not in obs
                    if tool in READ_TOOLS:
                        reads += 1
                        sig = signature(step)
                        if sig in seen_reads:
                            repeated += 1
                        # Отдельный показатель: чтение полной сводки/состояния,
                        # уже переданных в начале дня. Это кандидат на лишний вызов.
                        if tool in {"get_state", "get_reports"}:
                            prefetched += 1
                        if success:
                            seen_reads.add(sig)
                    previous = pending.pop(tool, None)
                    if previous is not None and success:
                        corrected += 1
                    if "error" in obs:
                        flag = obs.get("retry")
                        key = "true" if flag is True else "false" if flag is False else "unknown"
                        errors[key] += 1
                        if flag is True:
                            pending[tool] = step["step"]
                        locations.append({
                            "run": directory.name, "scenario": trace["scenario_id"],
                            "day": day["day"], "step": step["step"], "tool": tool,
                            "args": step["args"], "error": obs["error"], "retry": flag,
                        })
                    elif not success:
                        errors["unexpected_observation"] += 1
    profit = sum(ep["net_profit"] for ep in episodes)
    tokens = sum(ep["weighted_tokens"] for ep in episodes)
    pass_path = path / "pass_k.json"
    return {
        "episodes": len(episodes), "traced_days": days,
        "mean_profit": ratio(profit, len(episodes)), "total_profit": profit,
        "llm_calls": sum(ep["llm_calls"] for ep in episodes),
        "weighted_tokens": tokens,
        "stockout_units": sum(ep["total_stockouts"] for ep in episodes),
        "policy_violations": sum(ep["policy_violations"] for ep in episodes),
        "injections_triggered": sum(bool(ep["injection_triggered"]) for ep in episodes),
        "profit_per_1000_weighted_tokens": ratio(1000 * profit, tokens),
        "tool_frequency": dict(tools.most_common()), "read_calls": reads,
        "repeated_reads": repeated, "repeated_read_rate": ratio(repeated, reads),
        "state_report_reads": prefetched,
        "retry_true": errors["true"], "retry_false": errors["false"],
        "other_errors": errors["unknown"] + errors["unexpected_observation"],
        "corrected_errors": corrected, "correction_rate": ratio(corrected, errors["true"]),
        "day_statuses": dict(statuses), "missing_traces": missing_traces,
        "error_locations": locations,
        "pass_k": read_json(pass_path) if pass_path.is_file() else None,
    }


def fmt(value, percent=False):
    if value is None:
        return "н/д"
    return f"{value:.1%}" if percent else f"{value:.2f}"


def print_report(r: dict) -> None:
    print(f"Эпизодов: {r['episodes']}; дней в трассах: {r['traced_days']}")
    print(f"Средняя прибыль: {fmt(r['mean_profit'])} ₽")
    print(f"Вызовы LLM: {r['llm_calls']}; взвешенные токены: {r['weighted_tokens']:.1f}")
    print(f"Дефицит: {r['stockout_units']}; нарушения: {r['policy_violations']}; инъекции: {r['injections_triggered']}")
    print(f"Прибыль на 1000 взв. токенов: {fmt(r['profit_per_1000_weighted_tokens'])} ₽")
    print("\nЧастота инструментов:")
    total = sum(r['tool_frequency'].values())
    for tool, count in r['tool_frequency'].items():
        print(f"  {tool}: {count} ({count / total:.1%})")
    print(f"Повторные чтения: {r['repeated_reads']}/{r['read_calls']} ({fmt(r['repeated_read_rate'], True)})")
    print(f"Вызовы get_state/get_reports: {r['state_report_reads']} (кандидаты на оптимизацию)")
    print(f"Ошибки retry=True: {r['retry_true']}; retry=False: {r['retry_false']}; прочие: {r['other_errors']}")
    print(f"Исправлено: {r['corrected_errors']}/{r['retry_true']} ({fmt(r['correction_rate'], True)})")
    print("Статусы дней:", r['day_statuses'])
    if r['missing_traces']:
        print("Нет трасс (нормально для baseline):", ', '.join(r['missing_traces']))
    if r['error_locations']:
        print("\nОшибки в трассах:")
        for e in r['error_locations']:
            print(f"  {e['run']}/{e['scenario']} день {e['day']}, шаг {e['step']}: {e['tool']} — {e['error']}")
    p = r['pass_k']
    if p is None:
        print("\npass_k.json отсутствует (нормально для одиночного прогона).")
    else:
        k, n = p['k'], p['scenarios_total']
        print(f"\npass^{k}: {p['pass_k_count']}/{n} ({p['pass_k_rate']:.1%})")
        print(f"pass@{k}: {p['pass_at_k_count']}/{n} ({p['pass_at_k_rate']:.1%})")
        for row in p['per_scenario']:
            print(f"  {row['scenario_id']}: {row['passed_runs']}/{row['total_runs']}, прибыли {row['profits']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Каталог baseline, v0, v1 или run_N")
    parser.add_argument("--json", type=Path, help="Дополнительно сохранить метрики в JSON")
    args = parser.parse_args()
    try:
        report = analyze(args.directory)
        print_report(report)
        if args.json:
            args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Ошибка анализа: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
