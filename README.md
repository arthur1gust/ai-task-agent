# AI Task Execution Agent

Учебный single-agent mini-product: Python, LangChain, LangGraph, LangSmith, Pydantic и Groq. Агент принимает задачу на естественном языке, строит план, выбирает и вызывает инструменты, сохраняет результаты в рабочей памяти, проходит управляемый граф и возвращает ответ с причиной завершения и трассировкой. Это локальный CLI, а не автономная production-платформа.

## Быстрый запуск (Windows / PowerShell)

Для нового клона проекта:

```powershell
git clone https://github.com/arthur1gust/ai-task-agent.git
cd ai-task-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Рекомендуется Python 3.11 или 3.12. Для существующего проекта достаточно распаковать `agents_day07_update.zip` поверх дня 6, предварительно сохранив свои изменения. Архив не заменяет `.env`, `.git`, `.venv` и данные. Новых зависимостей нет.

### Offline: без API-ключей и внешних запросов

```powershell
python main.py --offline --demo
python main.py --final-demo
python -m unittest discover -s tests -v
python main.py --guardrails-demo
python main.py --observability-demo
```

Offline использует настоящий LangGraph и LangChain tools с детерминированным планировщиком вместо LLM. Ожидаются `Final demo: 8/8 passed`, `Guardrails demo: 8/8 passed`, `Observability demo: 3/3 passed` и `Ran 90 tests` / `OK` без пропусков при установленных зависимостях. `--final-demo` возвращает ненулевой exit code, если хотя бы одна проверка не пройдена. Все три диагностические команды автоматически работают offline; финальная и observability demo сохраняют по одному JSON на запуск в `traces/`.

### Live: Groq и опциональный LangSmith

Если `.env` ещё нет, выполни `Copy-Item .env.example .env`. Существующий файл не перезаписывай. Заполни его:

```dotenv
GROQ_API_KEY=your_groq_key
GROQ_MODEL=openai/gpt-oss-20b
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=ai-task-agent
```

```powershell
python main.py --goal "Найди LangGraph, затем прочитай найденный файл." --trace-dir traces
python main.py --demo
```

Для облачной трассировки создай API key на https://smith.langchain.com/ и задай `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` и `LANGSMITH_PROJECT=ai-task-agent` в `.env`. Если требуется, укажи настройки workspace/endpoint из `.env.example`. Переменные окружения имеют приоритет над `.env`. Не запускай с `--offline`, иначе облачная трассировка отключается. Код использует нативное трассирование LangChain/LangGraph и передаёт run ID, имя `ai-task-agent`, tags и metadata. После запуска открой указанный tracing project в LangSmith и сравни идентификатор и последовательность узлов с локальным JSON. Включённый флаг сам по себе не гарантирует доставку trace. Отсутствие LangSmith не мешает offline-демо; при включённом флаге ключ обязателен.

> Безопасность: `.env` и `traces/` исключены из Git. Используй учебные документы: в логах, локальном state, Groq и LangSmith могут присутствовать данные пользователя и содержимое файлов. Не передавай секреты в goal или документы. Настроенные credentials не экспортируются специально, но произвольные входные данные не очищаются автоматически.

## CLI

| Команда/параметр | Назначение |
|---|---|
| `--goal "..."` | Одна пользовательская задача |
| `--demo` | 6 обычных demo-задач, по умолчанию live |
| `--offline` | Rule-based planner, без Groq и LangSmith |
| `--final-demo` | 8 offline acceptance-сценариев с проверкой результатов и trace |
| `--guardrails-demo` | 8 offline сценариев остановки и ошибок |
| `--observability-demo` | 3 offline диагностических сценария |
| `--graph` | Mermaid-схема настоящего графа |
| `--max-steps N` | Бюджет шагов (1–100, по умолчанию 5); диагностические fixtures используют свои лимиты |
| `--json` | Полный финальный AgentState; для demo — массив состояний |
| `--trace-dir traces` | Локальный диагностический JSON на каждый запуск |

Пример проверки ошибки:

```powershell
python main.py --offline --goal "Посчитай 1/0" --json --trace-dir traces
```

Ожидаемые ошибки задачи представлены структурированным состоянием; обычная команда может завершиться с exit code 0 при `tool_error`. Диагностические demo возвращают 1 при несовпадении с ожидаемым результатом; непредвиденные исключения CLI также возвращают 1. `--json` печатает JSON в stdout, логи идут в stderr.

## Инструменты

| Tool | Input | Output |
|---|---|---|
| `calculator` | `expression` | Выражение и число |
| `read_local_file` | `filename` | Имя, содержимое, признак усечения |
| `text_search` | `query`, `max_results` (1–20, default 5) | Совпадения: файл, строка, текст |

`tools.py` регистрирует LangChain tools через `@tool`, `tool_schemas.py` определяет Pydantic-контракты, `tool_impl.py` содержит Python-реализацию. Калькулятор использует разрешённые AST-операции без `eval`. Чтение и поиск ограничены локальным `data/`, форматами TXT/MD/CSV и лимитами; чтение до 64 000 байт с выводом до 12 000 символов. Поиск по подстроке, не веб-поиск и не RAG.

## Graph architecture

```mermaid
flowchart TD
    START --> planning
    planning -->|valid action| acting
    planning -->|clarify or planner error or limit| finalize
    acting --> observation
    observation -->|more steps and no stop reason| planning
    observation -->|stop reason or plan ended| finalize
    finalize --> END
```

- `planning`: создаёт начальный план и критерии; выбирает следующий инструмент с учётом working memory. Live: structured output и native tool calling через LangChain.
- `acting`: валидирует аргументы Pydantic, ищет результат в кэше либо вызывает LangChain tool; ошибки превращает в observation.
- `observation`: обновляет evidence store, заметки, критерии и guardrails; conditional edge решает, продолжить ли выполнение.
- `finalize`: собирает результаты, включая частичные, выставляет статус и stop reason, возвращает ответ.

Узлы возвращают частичные обновления централизованного `AgentState`; LangGraph передаёт их дальше. `memory.with_snapshot` измеряет время узла и логирует состояние до/после. Внешний while-loop для исполнения агента не используется.

## AgentState и Working Memory

| Поле | Назначение |
|---|---|
| `goal`, `plan`, `current_step`, `max_steps` | Цель, план и бюджет выполнения |
| `next_action`, `pending_observation` | Текущее действие и временный результат |
| `observations` | Полные результаты и ошибки, без дублирования кэшированных результатов |
| `tool_results` | Индекс успешных вызовов по tool + валидированным аргументам |
| `notes`, `history` | Компактные заметки и история |
| `done_criteria` | pending/met/failed, ссылка на observation, reused |
| `trace`, `state_trace` | События и снимки после узлов, включая latency и dispatch |
| `tool_invocations`, `no_progress_streak` | Счётчики вызовов и повторов без новых результатов |
| `status`, `stop_reason`, `stop_detail`, `final_answer` | Итог выполнения |

Память существует только в рамках одного запуска; кэш работает для успешных read-only вызовов с одинаковыми валидированными аргументами. `notes` ограничены 8 заметками по 300 символов, `history` — 12 записей по 1200 символов. Контекст LLM включает до 6 результатов (с сохранением последнего поиска), отрывки файлов до 500 символов, до 3 совпадений поиска и статусы критериев. Полные observations хранятся локально, поэтому размер всего state не является константой.

## Demo и критерии приёмки

`examples/goals.json` содержит 6 обычных задач. `examples/final_demo.json` дополнительно задаёт ожидаемые статусы, ответы, порядок инструментов, счётчики и критерии для 8 сценариев:

| Сценарий | Ожидаемый итог | Tool calls / reuse |
|---|---|---|
| 1250 + 875 | 2125, completed | 1 / 0 |
| Прочитать report.txt | Содержимое файла, completed | 1 / 0 |
| Найти LangGraph | report.txt:2, completed | 1 / 0 |
| Найти и прочитать найденное | Поиск → чтение, completed | 2 / 0 |
| Два вычисления | 2125, 4250, completed | 2 / 0 |
| 2+2; 2+2; 3*4 | 4, 4 (reuse), 12, completed | 2 / 1 |
| Два вычисления, лимит 1 | Частичный ответ, step_limit | 1 / 0 |
| 1/0 | Обработанная ошибка, tool_error | 1 / 0 |

`acceptance.py` проверяет фактические поля state, фрагменты ответа, порядок инструментов, соответствие счётчиков trace, ссылки критериев на observations, отсутствие pending результата и финальный stop event. Это детерминированные acceptance-тесты, не универсальная проверка смысловой корректности произвольного запроса.

## Trace и диагностика

В `docs/trace_examples/` находятся два полных локальных диагностических отчёта, созданных запуском настоящих функций узлов с mock-адаптерами LangChain, вызывающими реальные Python-инструменты. Они явно помечены `offline-node-fixture`: это не интеграционный запуск LangGraph и не облачные traces. См. [разбор двух трассировок](docs/trace_examples/README.md). Чтобы получить настоящие локальные traces LangGraph, выполни `python main.py --final-demo`; для облачных — live-команду с настроенным LangSmith. Экспорт компактный: он содержит всю последовательность событий и снимков, но может усекать содержимое инструмента; не предназначен для дословного воспроизведения LLM.

| Failure mode | Диагностика / stop_reason |
|---|---|
| Неверные аргументы | Pydantic, bad_arguments, dispatch=rejected |
| Деление на ноль / отсутствующий файл | tool_error, observation.ok=false |
| Лимит | step_limit, незавершённые criteria |
| Два последовательных reuse без новых результатов при оставшихся шагах | no_progress, loop_detected |
| Нет файла по результату поиска | clarification_required |
| Провайдер недоступен / некорректный план | planner_error; встроенные retry Groq не гарантируют успех |
| Не все критерии выполнены | incomplete_plan |
| LangSmith не доставил trace | Проверить конфигурацию и облачный интерфейс отдельно от результата задачи |

Частичные результаты сохраняются. Завершение плана при точном достижении лимита считается успехом. Guardrail с двумя reuse — эвристика, которая способна остановить легитимные повторы. Непредвиденная ошибка вне штатного маршрута логируется; итоговый JSON в таком случае может отсутствовать.

## Структура проекта

```text
main.py                  CLI
settings.py              env / LangSmith
graph.py                 StateGraph и запуск
nodes.py                 Planning / Acting / Observation / Finalization
planner.py, prompts.py   Offline и live planning
schemas.py               AgentState и DTO
memory.py                Working memory и state snapshots
guardrails.py            Stopping policy
observability.py         JSON reports
acceptance.py            Итоговые проверки
tools.py                 LangChain adapters
tool_impl.py             Python business logic
tool_schemas.py          Tool contracts
data/                    Учебные файлы
examples/                Demo fixtures
docs/trace_examples/     Примеры trace и разбор
tests/                   Unit и integration tests
requirements.txt         Зависимости
.env.example             Конфигурация без секретов
```

## Scope и ограничения

Один агент, три read-only инструмента, CLI; FastAPI не нужен для задания. Нет интернет-поиска, произвольного выполнения кода, записи файлов через tools, постоянной памяти, параллельных действий и динамического перепланирования. Offline понимает ограниченные шаблоны запросов; live зависит от качества плана, tool calls и доступности Groq. `done_criteria` отслеживают технический успех инструментов, а не семантическое достижение цели: поиск без совпадений может иметь `ok=true`. Финальный ответ собирается Python из observations, не является свободной генерацией LLM. Кэш предполагает, что файлы не меняются в рамках запуска. Облачная трассировка опциональна и требует отдельной проверки доставки.

## История разработки

1. Agent skeleton: CLI, state, LangGraph.
2. Tools: калькулятор, чтение, поиск, Pydantic.
3. Planning: план и multi-step orchestration.
4. Memory: notes, cache, done criteria, snapshots.
5. Guardrails: step limit, errors, loop detection, stop reason.
6. Observability: LangSmith config, timings, JSON export, diagnostics.
7. Finalization: чистый README, acceptance suite, два полных диагностических примера и итоговые интеграционные тесты.

Проверка при сборке Day 7: 90 тестов обнаружено, 64 прошли, 26 пропущены из-за отсутствия LangGraph/LangChain в среде сборки. Все восемь acceptance fixtures проверены на изолированном harness функций узлов; настоящий LangGraph, запуск по README с установленными зависимостями и доставка в LangSmith должны быть подтверждены локально. LIVE-запуски предыдущих дней не заменяют проверку итоговой версии.
