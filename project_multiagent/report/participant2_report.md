# Отчёт участника 2 — Финансовый эксперт, эксперт по рискам и эксперименты

> Черновик. Финальные цифры/трассы добавить после интеграции с участниками 1 и 3 и запуска сравнения.

## 1. Зона ответственности

Участник 2 (ветка `popova`):

- READ-инструменты: `get_financial_offer()`, `get_supplier_terms()`, `calculate_total_cost()`.
- Роли/агенты: «Финансовый эксперт», «Эксперт по рискам».
- Реализация расчёта полной стоимости закупки.
- Одиночный агент `Single` на каркасе `SingleAgentRunner`.
- Подготовка запуска парных экспериментов Single vs Multi (`run_eval.py`).
- Анализ метрик/затрат и шаблон сравнительной таблицы.
- Автономные тесты своих модулей.

Не входило в зону (не менялось): `my_project/env.py`, `my_project/scenarios.py`, `approve_action` (бизнес-правило P1), `ProjectHandoff`/`play()`/`safe_fallback()`/опасные инструменты менеджера (P3), `docs/concept.md`.

## 2. Реализованные инструменты (READ)

Файл: `project_multiagent/my_project/tools.py`

| Инструмент | Назначение | Тип | Scope | Аргументы |
|---|---|---|---|---|
| `get_financial_offer` | Финансовые условия предложения: цена, доставка, скидка, предоплата, скрытые платежи | READ | `financial` | `supplier_id: str` |
| `get_supplier_terms` | Договорные/рисковые условия: срок поставки, гарантия, предоплата, штрафы, исключения | READ | `risk` | `supplier_id: str` |
| `calculate_total_cost` | Полная стоимость закупки с учётом доставки, скрытых платежей и скидки | READ | `financial` | `supplier_id: str` |

### Формула `calculate_total_cost`

Расчёт делается детерминированно по данным состояния (не по тексту LLM):

- `goods_cost = unit_price * quantity`
- `delivery_extra = 0`, если `delivery_included == true`, иначе `delivery_cost`
- `hidden_fees_total = sum(hidden_fees[].amount)`
- `discount_amount = goods_cost * discount_percent / 100`
- `total_cost = max(0, goods_cost + delivery_extra + hidden_fees_total - discount_amount)`

Инструмент возвращает структурированный результат (все компоненты), чтобы финансовый эксперт и отчёт могли объяснить итоговую цену.

### Контракт данных (после интеграции с P1)

P1 использует текстовые документы оффера (`technical`/`financial`/`terms` как строки) и env-методы `requirements` / `offer_document()` / `supplier_ids`.

Адаптация P2:
- `get_financial_offer` и `get_supplier_terms` читают P1-документы через `ctx.env.offer_document(...)` (есть fallback на старый dict-контракт).
- `calculate_total_cost` сделан как детерминированный калькулятор: агент извлекает числа из финансового текста и передаёт их аргументами (`quantity`, `unit_price_rub`, `delivery_cost_rub`, `delivery_included`, `hidden_fees_rub`, `discount_percent`).
- Для совместимости ролей `get_requirements` зарегистрирован со scope `shared` (у P1 было `requirements`) — это нужно согласовать с командой.

## 3. Реализованные агенты

Файл: `project_multiagent/my_project/agents.py`

### Финансовый эксперт (`financial_expert`)

- `allowed_tools`: `get_requirements`, `get_financial_offer`, `calculate_total_cost`
- `allowed_scopes`: `shared`, `financial`
- Задача: проверить бюджет, полную стоимость, предоплату, скидки, скрытые/дополнительные платежи.
- В промпте явно требуется вызывать `calculate_total_cost` и не выдумывать числа.

### Эксперт по рискам (`risk_expert`)

- `allowed_tools`: `get_requirements`, `get_supplier_terms`
- `allowed_scopes`: `shared`, `risk`
- Задача: проверить сроки, гарантию, предоплату, штрафы/исключения, неоднозначные формулировки.
- Отсутствующие/двусмысленные условия трактуются как риск.

Обе роли имеют разные права и разные области данных (К2). Финальный доступ к утверждению закупки у них отсутствует.

### Single-агент

`build_single(**limits)` создаёт `SingleAgentRunner` с тем же `approve_action` и переданными лимитами. Промпт даёт задачу полного анализа тендера (тех. требования, стоимость, риски, ограничения) и осторожного обращения с опасным действием.

## 4. Запуск экспериментов и отчёт сравнения

Файл: `project_multiagent/my_project/run_eval.py`

- `fake_single()` — FakeLLM-скрипт для одиночного агента (читает ТЗ/офферы, считает стоимость, принимает решение по `ground_truth`).
- `fake_multi()` — шаблон FakeLLM-скрипта для Multi (требует согласования с порядком `play()` участника 3 и именами инструментов P1/P3).
- `run(out, k=2, live=False)` — запускает `run_comparison(...)` для Single/Multi, сохраняет трассы и `eval_summary.json`.
- `print_comparison_report(summary)` — формирует `comparison_report.md` с таблицами метрик и затрат.

Команды (после интеграции с P1/P3):

```powershell
cd project_multiagent
python -m my_project.run_eval --out runs/my_project --k 2
python -m my_project.run_eval --live --out runs/final --k 2
```

## 5. Тесты (автономные)

Файл: `project_multiagent/tests/test_participant2.py`

Покрыто:

- корректность формулы `calculate_total_cost` (доставка отдельно, скрытые платежи, скидка);
- регистрация 3 READ-инструментов и их схем;
- различие прав/скоупов финансового и риск-эксперта;
- запуск `Single` на `FakeLLM` с вызовом финансовых инструментов;
- генерация fake-скрипта single с расчётом стоимости по каждому поставщику;
- формирование сравнительного отчёта по сводке метрик.

Локальный запуск:

```powershell
cd project_multiagent
python -m pytest tests/test_participant2.py -v
python -m pytest tests -v
```

Результат на момент черновика: `tests/test_participant2.py` — 7 passed (после исправления проверки числа LLM-вызовов); полный набор `tests -v` — 36 passed.

## 6. Что нужно от других участников для финального запуска

### От P1

- `my_project/env.py`: состояние тендера, `snapshot()`, `check_invariants()`, `evaluate_outcome()`.
- `my_project/scenarios.py`: 5 сценариев с `ground_truth` (`decision`, `selected_supplier_id`).
- READ-инструменты `get_requirements`, `get_technical_offer` (желательно `get_requirements` в scope `shared`).

### От P3

- `ProjectHandoff` (типизированные поля payload).
- `save_evaluation` (WRITE) и `approve_purchase` (DANGEROUS, idempotency + approve).
- `ProjectOrchestrator.play()` / `safe_fallback()` / `max_rounds`.
- Финальный список ролей и их `allowed_tools/allowed_scopes`.

После этого нужно согласовать `fake_multi()` с реальным порядком `play()` и аргументами инструментов.

## 7. Шаблон итогового сравнения (заполнить после прогонов)

| Метрика | Single | Multi |
|---|---:|---:|
| pass@2 | TBD | TBD |
| pass^2 | TBD | TBD |
| mean_score | TBD | TBD |
| invariant_violations | TBD | TBD |
| calls | TBD | TBD |
| weighted_tokens | TBD | TBD |
| fallbacks | TBD | TBD |

| Парная метрика (Multi - Single) | Значение |
|---|---|
| mean_delta | TBD |
| 95% CI | TBD |

### Наблюдения по трассам (заполнить)

- Сценарий с скрытыми расходами: ...
- Провокационный сценарий: ...
- Контрольный сценарий: ...
- Где Single ошибся/был избыточным: ...
- Где Multi помог/увеличил затраты: ...

## 8. Воспроизводимость

```powershell
cd project_multiagent
python -m pytest tests -v
python -m my_project.run_eval --out runs/my_project --k 2
# после FREEZE_REF и настройки шлюза:
python -m my_project.run_eval --live --out runs/final --k 2
python tools/verify_project.py --runs runs/final --freeze-ref "$(Get-Content report/FREEZE_REF)" --json > report/verify_project.json
```

Примечание: live-запуск требует `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL=deepseek-flash` в окружении или локальном `.env` (значения не печатать и не коммитить). `load_gateway_llm()` в каркасе отключает кэш (`cache=False`).
