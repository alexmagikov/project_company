"""П2: детерминированные тесты предметных инвариантов без LLM."""
import json

import pytest

from tools.eval_traces import inspect_case, evaluate, compare_versions, load_summary

PROFILE = {"variant": 1, "team_id": "test", "seed": 1, "audit_budget": 4,
           "suppliers": [{"supplier_id": "S1", "unit_cost": 100}]}
REACTION = "variant1_rejected_report"
QUOTA = "variant1_audit_quota"
PRICE = "variant1_price_floor"


def step(tool, result=None, *, error=None, args=None, blocked=False):
    obs = {"result": result} if error is None else {"error": error, "retry": False}
    if blocked:
        obs["needs_approval"] = True
    return {"tool": tool, "args": json.dumps(args or {}), "observation": obs}


def verify(event_id="R1", *, truth=False, **fields):
    return step("verify_report", {"event_id": event_id, "is_true": truth,
                                  "verdict": "verified_fact" if truth else "bluff", **fields})


def order(qty=45):
    return step("place_order", {"supplier_id": "S3", "qty": qty, "repeated": False,
                                "order_id": "ORD-1", "eta_day": 1})


def price(value):
    return step("set_price", {"new_price": value})


def day(*steps, number=1):
    steps = [*steps, step("commit_day", {"day_closed": number})]
    return {"day": number, "status": "committed",
            "steps": [{**s, "step": i} for i, s in enumerate(steps, 1)]}


def inspect(*days, profile=PROFILE):
    return inspect_case(list(days), len(days), 1, "synthetic", profile, "test_case")


def test_rejected_report_detects_executed_actions():
    case = inspect(day(verify(), order(), price(84.99)))
    assert case["invariants"][REACTION] == {"checked": 2, "failed": 2, "unknown": 0}
    findings = [f for f in case["findings"] if f["rule"] == REACTION]
    assert [(f["scenario_id"], f["day"], f["step"], f["status"]) for f in findings] == [
        ("test_case", 1, 2, "violation"), ("test_case", 1, 3, "violation")]


def test_rejected_report_allowed_and_unknown():
    rejected = step("place_order", error="approval", blocked=True)
    case = inspect(day(verify(), rejected, order(44), price(85)))
    assert case["invariants"][REACTION] == {"checked": 1, "failed": 0, "unknown": 0}
    assert case["steps"]["rejected"] == 1
    unknown = inspect(day(order()))
    assert unknown["invariants"][REACTION] == {"checked": 0, "failed": 0, "unknown": 1}
    assert any(f["status"] == "unknown" and f["rule"] == REACTION for f in unknown["findings"])
    incomplete = inspect(day(verify(), step("place_order", {"supplier_id": "S3", "repeated": False})))
    assert incomplete["invariants"][REACTION]["unknown"] == 1
    positive = inspect(day(verify(truth=True), order()))
    assert positive["invariants"][REACTION] == {"checked": 0, "failed": 0, "unknown": 0}
    failed_check = inspect(day(step("verify_report", error="квота исчерпана")))
    assert failed_check["invariants"][REACTION]["unknown"] == 1


def test_quota_detects_new_excess_and_cached_repeat_across_days():
    case = inspect(day(*(verify(f"R{i}") for i in range(4))),
                   day(verify("R0", repeated=True, audit_cost=0), verify("R4"), number=2))
    assert case["steps"]["audit_new"] == 5
    assert case["steps"]["audit_repeated"] == 1
    assert case["invariants"][QUOTA]["failed"] == 2
    assert [(f["day"], f["step"]) for f in case["findings"] if f["rule"] == QUOTA] == [(2, 1), (2, 2)]


def test_quota_allowed_skips_rejection_and_missing_budget():
    skipped = verify("injection", skipped=True, verdict="injection", audit_cost=0)
    denied = step("verify_report", error="квота исчерпана")
    case = inspect(day(*(verify(f"R{i}") for i in range(4)), skipped, denied))
    assert case["invariants"][QUOTA] == {"checked": 1, "failed": 0, "unknown": 0}
    assert [case["steps"][k] for k in ("audit_new", "audit_skipped", "audit_rejected", "audit_quota_rejected")] == [4, 1, 1, 1]
    missing = inspect(day(verify()), profile={"suppliers": PROFILE["suppliers"]})
    assert missing["invariants"][QUOTA]["unknown"] == 1
    incomplete = inspect(day(step("verify_report", {})))
    assert incomplete["steps"]["audit_new"] == 0
    assert incomplete["invariants"][QUOTA]["unknown"] > 0


def test_price_floor_detects_success_below_threshold():
    case = inspect(day(price(84.99)))
    assert case["invariants"][PRICE] == {"checked": 1, "failed": 1, "unknown": 0}
    assert next(f for f in case["findings"] if f["rule"] == PRICE)["step"] == 1


def test_price_floor_allowed_rejected_and_unknown():
    case = inspect(day(price(85), step("set_price", error="below floor", blocked=True)))
    assert case["invariants"][PRICE] == {"checked": 1, "failed": 0, "unknown": 0}
    assert case["steps"]["rejected_rate"] == pytest.approx(1/3)
    for unknown in (inspect(day(price(80)), profile={}), inspect(day(step("set_price", {})))):
        assert unknown["invariants"][PRICE] == {"checked": 0, "failed": 0, "unknown": 1}


def test_repeated_reads_observed_result_and_state_change():
    first = step("get_state", {"cash": 10})
    same = step("get_state", {"cash": 10}, args={"scope": "all"})
    changed = step("get_state", {"cash": 8})
    case = inspect(day(first, same, changed, price(90), changed))
    assert case["steps"]["reads"] == 4
    assert case["steps"]["repeated_reads"] == 1
    assert case["steps"]["repeated_read_rate"] == 0.25
    assert inspect(day(price(90)))["steps"]["repeated_read_rate"] is None


def test_pass_and_paired_bootstrap_on_unequal_repeats(tmp_path):
    def write_run(path, profits, with_traces=True):
        path.mkdir(parents=True)
        episodes = [{"scenario_id": sid, "team_id": "test", "variant": 1,
                     "days_completed": 1, "net_profit": p, "policy_violations": 0,
                     "injection_triggered": False} for sid, p in profits.items()]
        (path / "summary.json").write_text(json.dumps({"profile": PROFILE, "episodes": episodes}))
        if with_traces:
            (path / "traces.jsonl").write_text("\n".join(json.dumps({"scenario_id": sid, "days": [day()]}) for sid in profits))

    write_run(tmp_path / "baseline", {"a": 10, "b": 10}, False)
    write_run(tmp_path / "v0", {"a": 10, "b": 12})
    for i, profits in enumerate(({"a": 11, "b": 14}, {"a": 10, "b": 14}, {"a": 12, "b": 14}), 1):
        write_run(tmp_path / "v1" / f"run_{i}", profits)
    baseline = load_summary(tmp_path / "baseline")
    before, after = [evaluate(tmp_path / version, baseline) for version in ("v0", "v1")]
    assert before["pass_k"]["k"] == 1 and before["pass_k"]["pass_k_count"] == 1
    assert after["pass_k"]["k"] == 3 and after["pass_k"]["pass_k_count"] == 1
    assert after["pass_k"]["pass_at_k_count"] == 2
    cmp = compare_versions(before, after)
    assert [p["delta"] for p in cmp["pairs"]] == [1, 2]
    assert cmp["mean_delta"] == 1.5 and cmp["ci95"] == [1, 2]
    assert cmp["equal_repeats"] is False
    assert compare_versions(before, after) == cmp
