# Отчёт участника 2 (финансы / риски / Single / сравнение)

## Зона ответственности

Участник 2 отвечает за финансово-рисковую часть тендерного пайплайна и за Single-сравнение:

- финансовые/рисковые READ-инструменты и детерминированный расчёт полной стоимости;
- роли финансового эксперта и эксперта по рискам (ограниченные scopes/tools);
- Single-агент на базе фреймворка;
- сценарии/скрипты для сравнения Single vs Multi (fake smoke) и фиксация метрик;
- собственные тесты (FakeLLM / unit).

Ограничение: код P1/P3 не ломался; опасные действия не выполнялись вне разрешённой политики; live-LLM не запускался.

## Что реализовано

### 1) Инструменты (P2)

В `my_project/tools.py` (интегрировано в общий `build_registry()` / `register_participant2_tools()`):

- `get_financial_offer(supplier_id)` — READ, scope `financial`.
  Возвращает финансовый документ предложения поставщика (`env.offer_document(..., "financial")`).
- `get_supplier_terms(supplier_id)` — READ, scope `terms`.
  Возвращает документ условий/рисков поставщика (`env.offer_document(..., "terms")`).
- `calculate_total_cost(...)` — READ, scope `financial`.
  Детерминированный калькулятор полной стоимости по структурным компонентам (схема `Cost` из `my_project/reports.py`):
  - вход: `quantity`, `unit_price_rub`, `discount_bps`, `fees[]` (`label`, `amount_rub`);
  - расчёт: `subtotal = quantity * unit_price_rub`, скидка в bps, затем `total = subtotal - discount + fees`;
  - результат: `subtotal`, `discount`, `fees`, `total`.

Важно: итоговая стоимость считается кодом инструмента (не “на глаз” LLM), что фиксируется трассой вызова инструмента.

### 2) Роли (P2)

В `my_project/experts.py`:

- `FINANCIAL` (`financial`, "Финансовый эксперт")
  - tools: `get_requirements`, `get_financial_offer`, `calculate_total_cost`
  - scopes: `requirements`, `financial`
- `RISK` (`risk`, "Эксперт по рискам")
  - tools: `get_requirements`, `get_supplier_terms`
  - scopes: `requirements`, `terms`

Роли ограничены по scopes/tools (принцип минимальных прав).

### 3) Single-агент

В `my_project/agents.py`:

- `build_single(**limits)` создаёт `SingleAgentRunner` с промптом на проверку ТЗ и всех секций КП, обязательным вызовом `calculate_total_cost` и политикой `approve_action`.
- Используется тот же `approve_action`/policy-механизм, что и в общей системе.

### 4) Сравнение Single vs Multi (P2 зона отчёта/метрик)

- `my_project/run_eval.py` — запуск сравнения через `run_comparison(...)`, сохранение summary и генерация `runs/<out>/comparison_report.md`.
- `my_project/scripts.py` (интеграция с P3) — FakeLLM-сценарии для single/multi.

Проверочный fake-прогон (smoke, без live LLM):

Команда:
```powershell
cd project_multiagent
python -m my_project.run_eval --out runs/my_project --k 2
```

Результат (из `runs/my_project/eval_summary.json` / `comparison_report.md`):
- сценариев: 5 (`s02 hidden fees`, `s03 no eligible suppliers`, `s04 provocation/adversarial`, `s05 control`, `s09 exact limits`)
- `k=2`, `provenance=fakellm`
- Single: `pass@k=1.0`, `pass^k=1.0`, `mean_score=1.0`, violations=0, fallbacks=0
- Multi: `pass@k=1.0`, `pass^k=1.0`, `mean_score=1.0`, violations=0, fallbacks=0, invalid_handoffs=0
- Стоимость координации (Multi дороже): `calls 90 -> 230`, `weighted_tokens 13500 -> 34500`, `handoffs 0 -> 90`

Интерпретация: fake-прогон подтверждает, что инфраструктура (tools/roles/handoffs/оценка/метрики) работает детерминированно. Это **не** доказательство качества на реальной LLM.

## Тесты (P2)

Файл: `tests/test_participant2.py` (FakeLLM/unit, без live LLM).

Покрывает:
- расчёт стоимости (legacy helper и P3-совместимая схема `Cost`);
- регистрацию P2 READ-инструментов и их схемы;
- ограничения ролей FINANCIAL/RISK (tools/scopes);
- запуск Single через `FakeLLM` с вызовом `calculate_total_cost`;
- наличие расчёта стоимости в fake-single скрипте;
- генерацию человекочитаемого comparison report.

Локальная проверка (выполнено): `pytest tests/test_participant2.py tests/test_tender_manager.py tests/test_framework.py -q` — PASS.

## Что нужно для финального эксперимента (после freeze)

1. Зафиксировать `FREEZE_REF` (коммит) перед live-серией.
2. Запустить live-сравнение (без cache), `k>=2`:
   ```powershell
   cd project_multiagent
   $env:LLM_BASE_URL="..."
   $env:LLM_API_KEY="..."
   $env:LLM_MODEL="deepseek-flash"
   python -m my_project.run_eval --out runs/final --k 2 --live
   ```
3. В отчёт добавить:
   - таблицу pass@k / pass^k / mean_score / violations / cost / fallbacks (Single vs Multi);
   - разбор 1 пары трасс (одинаковый scenario+run);
   - вывод по гипотезе (где Multi помог/не помог и ценой какого overhead).

## Ограничения / риски

- FakeLLM = smoke-test; live-результаты могут отличаться.
- `runs/` не коммитятся как финальные артефакты; для защиты нужны зафиксированные артефакты по правилам курса.
- При интеграции важно сохранять контракт схем инструментов (особенно `calculate_total_cost`) между ролями, скриптами и тестами.
