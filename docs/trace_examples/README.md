# Два полных диагностических trace

JSON-файлы в этой папке сгенерированы из запуска изолированного тестового harness (`tests/test_day06.py::instrumented_fixture`). Выполнялись реальные функции planning, acting, observation, finalize и реальные Python-инструменты через mock-адаптеры. Это реальные результаты модульной проверки, **не** интеграционный LangGraph run и не LangSmith cloud export. Измеренные времена относятся только к этому harness. Для собственного полного запуска графа используй `python main.py --final-demo` (результаты в `traces/`).

## 1. Успешный: search_then_read.json

Цель: найти LangGraph и прочитать найденный документ. Полный массив `trace` содержит `plan → action → observation → action → observation → stop`. В `nodes` семь снимков: `planning → acting → observation → planning → acting → observation → finalize`.

| Узел | Наблюдаемое изменение |
|---|---|
| planning 1 | План из двух шагов, выбран search |
| acting 1 | Вызван text_search, временный результат |
| observation 1 | Найден report.txt:2, 1 observation, 1 критерий met |
| planning 2 | Выбран read_file с filename=report.txt из памяти |
| acting 2 | Вызван read_local_file |
| observation 2 | 2 observations, 2 критерия met |
| finalize | completed, plan_completed |

Итог: 2 вызова инструментов, 2/2 критерия, в final_answer — найденная строка и содержимое файла. По trace восстанавливается зависимость между инструментами.

## 2. Ошибочный: tool_error.json

Цель: вычислить 1/0. План состоит из одного шага. `trace`: `plan → action → observation → stop`; `nodes`: planning, acting, observation, finalize.

| Узел | Наблюдаемое изменение |
|---|---|
| planning | Выбран calculate с expression=1/0 |
| acting | Calculator вызван, получена ZeroDivisionError |
| observation | 1 observation с ok=false, 0 успешных cached results, 0/1 criteria |
| finalize | status=tool_error, stop_reason=tool_error |

Ошибка не приводит к падению приложения: формируется ответ и сохраняется причина остановки. Счётчик вызовов — 1; повторов нет. Время и UUID в JSON принадлежат этим локальным тестовым запускам.

## Где увидеть частично успешный сценарий

`python main.py --observability-demo` создаёт отдельный отчёт для `partial_step_limit`: один результат сохранён, второй шаг не выполнен, `stop_reason=step_limit`. Этот сценарий также включён в `--final-demo`.
