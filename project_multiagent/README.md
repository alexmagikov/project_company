# Тендер на поставку ноутбуков · Single и Multi

**[Участнице 2 — что уже готово, где менять код и как проверить результат](docs/README_participant_2.md)**

Комиссия выбирает самое дешёвое предложение, которое выполняет все обязательные условия, либо отклоняет тендер. Сравниваем одиночного агента и трёх экспертов с руководителем закупки. См. [концепцию](docs/concept.md) и [задание](задание_проект.md).

| Каталог или файл | Назначение |
| --- | --- |
| `framework/` | Среда, инструменты, передача данных между ролями и запуск парного сравнения. |
| `my_project/` | Роли, среда, инструменты, сценарии и запуск сравнения. |
| `tests/` | Автономные проверки каркаса и тендера. |
| `tools/verify_project.py` | Скрипт проверки проекта и результатов сравнения. |
| `examples/` | Шаблоны [концепции](examples/concept_template.md), [слайдов](examples/slides_outline_template.md) и [критерии защиты](examples/defense_rubric.md). |
| `задание_проект.md` | Требования, порядок работы, сдача и защита. |

## Tender technical expert

Participant 1’s implementation uses the framework in this directory. Run the local tests and a scripted technical check from `project_multiagent/`.

```sh
python -m pip install -r requirements.txt
python -m pytest tests -q
python -m my_project.check_technical --scenario s06 --supplier A
```

For a live technical check, configure the ignored `.env` file as described below and add `--live` to the last command. The full comparison is available offline with FakeLLM. The live comparison requires a configured gateway and a frozen project version. See the [concept](docs/concept.md) and [Participant 1 integration report](docs/participant_1_report.md).

## Запуск своего проекта

Нужен Python 3.11 или новее. Выполняйте команды из `project_multiagent/`:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -v
```

Для автономного сравнения с FakeLLM выполните команду ниже.

```bash
python -m my_project.run_eval --out runs/my_project --k 2
```

Скрипт сохраняет трассы в `runs/my_project/single/traces.jsonl` и `runs/my_project/multi/traces.jsonl`, а сводку в `runs/my_project/eval_summary.json`. Способ просмотра трасс команда выбирает сама. Подставные ответы подходят для отладки, но не заменяют итоговую серию.

## Запуск с моделью DeepSeek

Разместите проект рядом с `desk` в `asbiz-seminars/seminars` и установите зависимости курса. Настройте `LLM_BASE_URL`, `LLM_API_KEY` и `LLM_MODEL=deepseek-flash` в окружении или локальном `.env`. Не выводите значения и не добавляйте `.env` в Git. Адаптер отключает кэш ответов (`cache=False`). Если пакет `desk` не установлен в окружении, добавьте его родительский каталог в `PYTHONPATH`, как в задании.

Зафиксируйте концепцию, код, сценарии и тесты по [заданию](задание_проект.md) и сохраните хэш коммита в `report/FREEZE_REF`. После проверки `git diff`, описанной в задании, запустите итоговое сравнение и проверьте результаты:

```bash
FREEZE_REF=$(<report/FREEZE_REF)
python -m my_project.run_eval --live --out runs/final --k 2
python tools/verify_project.py --runs runs/final --freeze-ref "$FREEZE_REF" --json > report/verify_project.json
```

Скрипт сам не обращается к модели; тесты команды должны работать без сети. Счётчик включает тесты каркаса и не подтверждает, что команда добавила пять собственных тестов и использовала в них `FakeLLM`. В слое `architecture_and_freeze` значение `freeze: see_issues` отсылает к замечаниям всего слоя, в том числе к проверкам ролей и сообщений. Проверка коммита сопоставляет только концепцию; проверяйте неизменность кода и тестов отдельно через `git diff`.
