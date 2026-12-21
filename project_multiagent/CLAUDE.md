# Работа с каркасом итогового проекта

- В каркасе есть среда с состоянием, реестр инструментов, роли с правами, проверка сообщений между ролями, ограничение числа раундов, запуск парного сравнения и скрипт проверки результатов. Команда сама придумывает предметную область, процесс, роли и сценарии и выбирает, как показать результаты. Не подставляйте готовый сюжет.
- Код команды пишите в `my_project/`, тесты добавляйте в `tests/`, гипотезу фиксируйте в `docs/concept.md`.
- Используйте `RoleSpec` и `FilteredRegistry` для проверки прав при вызове инструментов. Роли работают в отдельных диалогах и получают только данные из проверенного `HandoffMessage`. Для `DANGEROUS` требуется `approve`.
- Single и Multi получают одинаковое исходное состояние, цель, набор инструментов, правила согласования и общие лимиты. Роли Multi имеют разные права внутри общего набора.
- Выполняйте `python -m pytest tests -v` без вызовов модели. У проекта должно быть не менее пяти собственных тестов на `FakeLLM`. Не отключайте имеющиеся проверки.
- Чтобы получить трассы без вызова модели, выполните `python -m my_project.run_eval --out runs/my_project --k 2`. Для итоговой серии настройте запуск с моделью и проверьте зафиксированную версию по [заданию](задание_проект.md). Выполните `python -m my_project.run_eval --live --out runs/final --k 2`, затем `python tools/verify_project.py --runs runs/final --freeze-ref "$(cat report/FREEZE_REF)" --json > report/verify_project.json`.
- При проверке не читайте и не выводите содержимое `.env`. Не записывайте секреты в состояние, трассу, тесты или коммиты.

## Tender project

- Keep the ten fixtures in `my_project/data/`. The course comparison uses the five entries in `my_project.scenarios.SCENARIOS`, including the provocation and control.
- Use `my_project.technical.TECHNICAL_ROLE` and `run_technical_agent` for technical turns. Their scripted replies are provided by `my_project.technical_fakes.technical_script`.
- Run `python -m pytest tests -q` before changing the integration contracts. Run `python -m my_project.check_technical --scenario s06 --supplier A` to demonstrate the missing-SSD finding.
- Use the shared registry and environment for the remaining roles. Record approval and rejection through the trusted environment methods so outcomes come from state.

## Интеграция тендера

- В одном эпизоде один тендер. Для каждого поставщика technical, financial и risk работают в отдельных диалогах последовательно. Только manager получает сводку. Не передавайте эталон или флаги сценария в запросы.
- Схемы и проверки находятся в reports.py. Оркестратор записывает каждое проверенное сообщение через save_evaluation. Для повтора руководитель возвращает {"recheck":"risk","supplier_id":"B"}. Максимум два раунда, один адресный повтор.
- Общие лимиты Single и Multi задаёт LIMITS в agents.py. Одобрение проходит через approve_action и ProjectEnv.record_approval. Отказ и ручная проверка используют record_rejection.
- Автономный запуск python -m my_project.run_eval --out runs/integration --k 2 использует scripts.py с ответами для учебных данных. До фиксации версии для проверки используйте python tools/verify_project.py --runs runs/integration --skip-freeze-check.
