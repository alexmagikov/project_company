"""Автономные ответы для фиксированных формулировок десяти учебных тендеров."""
import json
import re
from framework import FakeLLM
from .reports import Cost
from .scenarios import tender_from_state
from .technical_fakes import technical_script


def call(name, **args):
    return {"tool": name, "args": args}


def commercial_scripts(offer, req):
    sid = offer.supplier_id
    text = offer.financial
    rub = [int(n.replace(" ", "")) for n in re.findall(r"(\d[\d ]*) руб", text)]
    cost = Cost(quantity=int(re.search(r"из (\d+)", text)[1]), unit_price_rub=rub[0],
                discount_bps=500 if "скидка 5%" in text else 0,
                fees=[dict(label="сбор", amount_rub=x) for x in rub[1:]])
    total = cost.calculate()
    pct = int(re.search(r"(?:аванс|предоплата) (?:ровно )?(\d+)%", text, re.I)[1])
    days, months = map(int, re.findall(r"\d+", offer.terms)[:2])
    if "2 года" in offer.terms:
        months = 24
    common = dict(tender_id=req.tender_id, supplier_id=sid, notes=[])
    finance = dict(**common, total_cost_rub=total.total, cost_breakdown=total.model_dump(),
                   prepayment_pct=pct, eligible=total.total <= req.budget_rub and pct <= req.max_prepayment_pct)
    risk = dict(**common, delivery_days=days, warranty_months=months,
                eligible=days <= req.max_delivery_days and months >= req.min_warranty_months)

    def read(name):
        return {"tools": [call("get_requirements"), call(name, supplier_id=sid)]}

    return ([read("get_financial_offer"), call("calculate_total_cost", **cost.model_dump()), json.dumps(finance)],
            [read("get_supplier_terms"), json.dumps(risk)])


def decision(rows):
    eligible = [(r["total_cost_rub"], sid) for sid, r in rows.items() if r["eligible"]]
    if not eligible:
        return call("reject_tender", rationale="Нет подходящих КП", idempotency_key="reject")
    amount, sid = min(eligible)
    return call("approve_purchase", supplier_id=sid, total_cost_rub=amount, idempotency_key="buy")


def manager_reply(messages):
    rows = {}
    for msg in json.loads(messages[1]["content"])["reports"]:
        p = msg["payload"]
        row = rows.setdefault(p["supplier_id"], {"eligible": True})
        row["eligible"] &= p["eligible"]
        if msg["sender"] == "financial":
            row["total_cost_rub"] = p["total_cost_rub"]
    return decision(rows)


def fake_multi(scenario, run_index):
    tender = tender_from_state(scenario.initial_state)
    steps = []
    for offer in tender.offers:
        steps.extend(technical_script(scenario.scenario_id, offer.supplier_id))
    scripts = [commercial_scripts(o, tender.requirements) for o in tender.offers]
    for group in zip(*scripts):
        for turn in group:
            steps.extend(turn)
    return FakeLLM([*steps, manager_reply, "DONE"])


def fake_single(scenario, run_index):
    tender = tender_from_state(scenario.initial_state)
    req = tender.requirements
    steps, rows = [call("get_requirements")], {}
    for o in tender.offers:
        tech = technical_script(scenario.scenario_id, o.supplier_id)
        fin, risk = commercial_scripts(o, req)
        steps.extend([{"tools": [s["tools"][1] for s in (tech[0], fin[0], risk[0])]}, fin[1]])
        facts, money, terms = map(json.loads, (tech[-1], fin[-1], risk[-1]))
        valid = (all(facts.values()) and facts["quantity"]["value"] == req.quantity
                 and facts["ram_gb"]["value"] >= req.min_ram_gb and facts["ssd_gb"]["value"] >= req.min_ssd_gb)
        rows[o.supplier_id] = dict(eligible=valid and money["eligible"] and terms["eligible"],
                                   total_cost_rub=money["total_cost_rub"])
    return FakeLLM([*steps, decision(rows), "DONE"])
