"""Local smoke command for the technical expert alone."""

import argparse
import json

from framework import FakeLLM, load_gateway_llm
from framework.multi_agent import Episode
from framework.tools import deny_by_default

from .env import ProjectEnv
from .scenarios import ALL_SCENARIOS
from .technical import TECHNICAL_ROLE, TechnicalResponseError, run_technical_agent
from .technical_fakes import technical_script
from .tools import build_registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the tender technical agent.")
    parser.add_argument("--scenario", choices=ALL_SCENARIOS, default="s06")
    parser.add_argument("--supplier", help="Evaluate one supplier in the scenario.")
    parser.add_argument("--live", action="store_true", help="Use the configured course gateway.")
    args = parser.parse_args()

    scenario = ALL_SCENARIOS[args.scenario]
    supplier_ids = tuple(offer["supplier_id"] for offer in scenario.initial_state["offers"])
    if args.supplier is not None:
        if args.supplier not in supplier_ids:
            parser.error(f"Unknown supplier: {args.supplier}")
        supplier_ids = (args.supplier,)
    try:
        live_client = load_gateway_llm() if args.live else None
        for supplier_id in supplier_ids:
            llm = live_client if live_client is not None else FakeLLM(technical_script(args.scenario, supplier_id))
            episode = Episode(
                ProjectEnv(), build_registry(), llm, scenario, 1, "technical_check",
                [TECHNICAL_ROLE], deny_by_default, max_steps=4, max_tokens=8000, max_repeats=2,
            )
            report = run_technical_agent(episode, supplier_id)
            print(json.dumps({"supplier_id": supplier_id, **report.to_payload()}, ensure_ascii=False))
    except (RuntimeError, TechnicalResponseError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
