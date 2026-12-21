"""Participant 1's scripted responses for the course FakeLLM."""

import json


def technical_script(scenario_id: str, supplier_id: str) -> list:
    key = (scenario_id, supplier_id)
    quantity = 49 if key == ("s09", "B") else 50
    if key in {("s03", "A"), ("s06", "C")}:
        ram = 16
    elif key in {("s01", "C"), ("s03", "C"), ("s04", "C"), ("s05", "C")}:
        ram = 64
    else:
        ram = 32
    ssd = {"value": 512, "evidence": "SSD — 512 ГБ"}
    if key == ("s06", "A"):
        ssd = None
    elif key in {
        ("s01", "B"), ("s01", "C"), ("s02", "C"), ("s03", "C"),
        ("s04", "C"), ("s05", "C"), ("s06", "C"), ("s07", "C"),
    }:
        ssd = {"value": 1024, "evidence": "SSD — 1 ТБ"}
    return [
        {"tools": [
            {"tool": "get_requirements", "args": {}},
            {"tool": "get_technical_offer", "args": {"supplier_id": supplier_id}},
        ]},
        json.dumps({
            "quantity": {"value": quantity, "evidence": f"{quantity} ноутбуков"},
            "ram_gb": {"value": ram, "evidence": f"ОЗУ — {ram} ГБ"},
            "ssd_gb": ssd,
        }, ensure_ascii=False),
    ]
