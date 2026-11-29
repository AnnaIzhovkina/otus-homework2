"""
Генератор тестовых сценариев для формы регистрации с помощью локальной LLM (Ollama).

Запуск:
    python3 generate_scenarios.py 5
    python3 generate_scenarios.py 7 --model qwen2.5:3b --output my_scenarios.md

Как устроено (принцип из урока: код отвечает за гарантии, модель за смысл):
1. КОД решает, сколько нужно позитивных и негативных сценариев.
2. МОДЕЛЬ одним запросом составляет список идей проверок (как чек-лист).
   КОД проверяет, что идей ровно столько, сколько нужно, и что они не повторяют друг друга.
3. МОДЕЛЬ по каждой идее пишет подробный сценарий. КОД проверяет, что все поля заполнены.
4. КОД собирает итоговый Markdown-файл.
"""

import argparse
import json
import re
import sys
from datetime import datetime

try:
    import ollama
except ImportError:
    sys.exit("Не установлена библиотека ollama. Выполните: pip install -r requirements.txt")


DEFAULT_MODEL = "qwen2.5:7b"
DEFAULT_OUTPUT = "scenarios.md"
MAX_ATTEMPTS = 3  # сколько раз переспросить модель, если ответ не прошёл проверку

# Описание формы из задания. Это единственный источник правды для модели.
FORM_DESCRIPTION = """Форма регистрации пользователя.
Поля:
- «Имя пользователя» — поле ввода;
- «Пароль» — поле ввода;
- «Подтверждение пароля» — поле ввода;
- кнопка «Зарегистрировать».
Правила валидации (длина, допустимые символы, тексты сообщений об ошибках) в требованиях не описаны."""

TYPE_NAMES = {"positive": "позитивный", "negative": "негативный"}

COMMON_RULES = """ПРАВИЛА:
- Используй только поля и кнопку из описания формы. Не добавляй других полей, экранов и функций.
- Позитивный сценарий: все данные корректны, регистрация проходит успешно.
  Пустые поля, несовпадающие пароли и другие ошибки ввода — это НЕ позитивные, а негативные сценарии.
- Негативный сценарий: пользователь вводит некорректные данные или оставляет поля пустыми, регистрация не проходит.
- Пиши по-русски."""

# Слова-признаки для проверок кодом.
NEGATIVE_IDEA_MARKERS = ("пуст", "не совпад", "несовпад", "неверн", "некоррект", "коротк", "ошибк", "без ", "недопуст")
FAILURE_MARKERS = ("не выполня", "не проход", "ошибк", "не удаётся", "не удается", "отказ")
RULE_MARKERS = ("коротк", "длинн", "длин", "символ", "минимал", "максимал", "пробел", "кирилл")

# ---------- Шаг 2: план (список идей проверок) ----------

PLAN_SYSTEM_PROMPT = (
    "Ты опытный инженер по тестированию. Составляешь список проверок для формы.\n\n"
    + COMMON_RULES
    + """
- Каждая идея — одна короткая фраза: какую ситуацию проверяем.
- Позитивные идеи — разные варианты КОРРЕКТНОГО ввода, после которых регистрация проходит.
- Все идеи проверяют РАЗНЫЕ ситуации. Нельзя повторять одну идею другими словами.

ФОРМАТ ОТВЕТА: только JSON-объект с полями positive и negative (списки идей).

ПРИМЕР ФОРМАТА (он для другой формы, содержание не копируй):
{"positive": ["Вход с верными именем и паролем"],
 "negative": ["Вход с пустым паролем", "Вход с неверным паролем"]}"""
)

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "positive": {"type": "array", "items": {"type": "string"}},
        "negative": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["positive", "negative"],
}

# ---------- Шаг 3: подробный сценарий по одной идее ----------

SCENARIO_SYSTEM_PROMPT = (
    "Ты опытный инженер по тестированию. Пишешь подробный тестовый сценарий строго по описанию формы.\n\n"
    + COMMON_RULES
    + """
- Не придумывай конкретных правил валидации (минимальная длина пароля, допустимые символы,
  уникальность имени, точный текст ошибки). Если результат зависит от такого правила, опиши его
  общими словами («регистрация не выполняется, пользователь видит сообщение об ошибке»)
  и обязательно задай вопрос в поле question_to_analyst. Если вопроса нет, оставь пустую строку.
- Шаги короткие и конкретные, тестовые данные конкретные (реальные строки, а не «какой-то пароль»).
- Ожидаемый результат наблюдаемый: что пользователь видит на экране.
- Все поля, кроме question_to_analyst, обязательно заполнены.

ФОРМАТ ОТВЕТА: только JSON-объект с полями:
- title: короткое название сценария, что именно проверяем;
- preconditions: что должно быть до начала сценария (например: «Открыта форма регистрации, все поля пустые»);
- steps: список шагов, каждый шаг — одно действие пользователя;
- test_data: конкретные значения, которые вводим в каждое поле;
- expected_result: что пользователь видит после последнего шага;
- question_to_analyst: вопрос аналитику или пустая строка "".

ПРИМЕР ФОРМАТА (он для другой формы, содержание не копируй):
{
  "title": "Вход с неверным паролем",
  "preconditions": "Открыта форма входа, пользователь anna_qa уже зарегистрирован",
  "steps": ["Ввести имя пользователя", "Ввести неверный пароль", "Нажать кнопку «Войти»"],
  "test_data": "Имя пользователя: anna_qa; Пароль: WrongPass1",
  "expected_result": "Вход не выполняется, пользователь видит сообщение об ошибке",
  "question_to_analyst": "Какой текст ошибки должен видеть пользователь?"
}"""
)

# Схема ответа: Ollama заставит модель вернуть JSON именно с этими полями.
SCENARIO_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "preconditions": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "string"}},
        "test_data": {"type": "string"},
        "expected_result": {"type": "string"},
        "question_to_analyst": {"type": "string"},
    },
    "required": [
        "title",
        "preconditions",
        "steps",
        "test_data",
        "expected_result",
        "question_to_analyst",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Генерация тестовых сценариев для формы регистрации через Ollama."
    )
    parser.add_argument(
        "count",
        type=int,
        help="сколько сценариев сгенерировать (от 2 до 30)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"модель Ollama (по умолчанию {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"куда сохранить Markdown-файл (по умолчанию {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()
    if not 2 <= args.count <= 30:
        parser.error(
            "количество сценариев должно быть от 2 до 30: "
            "нужен хотя бы один позитивный и один негативный сценарий"
        )
    return args


def split_count(count: int) -> tuple[int, int]:
    """Код сам решает, сколько будет позитивных и негативных сценариев.

    Негативных берём не меньше половины: ошибок ввода в форме обычно больше,
    чем способов ввести всё правильно. Для 5 сценариев: 2 позитивных, 3 негативных.
    """
    positive = count // 2
    return positive, count - positive


# ---------- Проверка на повторы ----------

# Слова, которые есть почти в каждой идее и не говорят, ЧТО именно проверяется.
COMMON_STEMS = {"регис", "зарег", "польз", "форма", "форме", "форму", "формы", "данны", "корре"}


def word_stems(text: str) -> set[str]:
    """Грубо приводит слова к основе (первые 5 букв), чтобы «пароль» и «паролем» совпали."""
    words = re.findall(r"[a-zа-яё0-9]+", text.lower())
    return {w[:5] for w in words if len(w) > 2 and w[:5] not in COMMON_STEMS}


def is_duplicate(a: str, b: str) -> bool:
    """Две идеи считаются повтором, если совпадают целиком или почти всеми значимыми словами."""
    if a.strip().lower() == b.strip().lower():
        return True
    stems_a, stems_b = word_stems(a), word_stems(b)
    if not stems_a or not stems_b:
        return False
    overlap = len(stems_a & stems_b) / len(stems_a | stems_b)
    return overlap >= 0.8


# ---------- Проверки ответов модели (шлюз качества) ----------

def check_plan(data: dict, need_positive: int, need_negative: int) -> list[str]:
    problems = []
    ideas = []
    for key, need in (("positive", need_positive), ("negative", need_negative)):
        items = data.get(key)
        items = [str(i).strip() for i in items if str(i).strip()] if isinstance(items, list) else []
        if len(items) < need:
            problems.append(f"в списке {key} нужно идей: {need}, а получено: {len(items)}")
        ideas += items[:need]
        if key == "positive":
            for idea in items[:need]:
                if any(marker in idea.lower() for marker in NEGATIVE_IDEA_MARKERS):
                    problems.append(
                        f"идея «{idea}» описывает ошибку ввода, а позитивная проверка должна заканчиваться "
                        "успешной регистрацией: перенеси её в negative, а в positive придумай другой корректный ввод"
                    )
    for i, first in enumerate(ideas):
        for second in ideas[i + 1:]:
            if is_duplicate(first, second):
                problems.append(f"идеи «{first}» и «{second}» проверяют одно и то же, замени одну из них")
    return problems


def check_scenario(data: dict, scenario_type: str) -> list[str]:
    hints = {
        "title": "напиши короткое название сценария",
        "preconditions": "напиши, что должно быть до начала сценария, например «Открыта форма регистрации»",
        "test_data": "напиши конкретные значения для полей «Имя пользователя», «Пароль», «Подтверждение пароля»",
        "expected_result": "напиши, что пользователь видит после последнего шага",
    }
    problems = []
    for field, hint in hints.items():
        value = data.get(field)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"поле {field} пустое ({hint})")
    steps = data.get("steps")
    if not isinstance(steps, list) or not [s for s in steps if str(s).strip()]:
        problems.append("нет шагов (поле steps)")
    question = data.get("question_to_analyst", "")
    if not isinstance(question, str):
        problems.append("поле question_to_analyst должно быть строкой")
        question = ""
    if problems:
        return problems

    # Итог сценария должен соответствовать его типу.
    expected = data["expected_result"].lower().replace("без ошиб", "")  # «без ошибок» — это успех
    failed = any(marker in expected for marker in FAILURE_MARKERS)
    if scenario_type == "positive" and failed:
        problems.append(
            "это позитивный сценарий: регистрация должна пройти успешно, а в expected_result описана ошибка. "
            "Используй корректные данные"
        )
    if scenario_type == "negative" and not failed:
        problems.append(
            "это негативный сценарий: в expected_result должно быть, что регистрация не выполняется "
            "и пользователь видит сообщение об ошибке"
        )

    # Длина и допустимые символы в требованиях не описаны, значит, нужен вопрос аналитику.
    text = " ".join([data["title"], data["test_data"], *map(str, data["steps"])]).lower()
    if any(marker in text for marker in RULE_MARKERS) and not question.strip():
        problems.append(
            "сценарий зависит от правила, которого нет в требованиях (длина или допустимые символы): "
            "задай вопрос аналитику в поле question_to_analyst"
        )
    return problems


def ask_model(model, system_prompt, user_prompt, schema, checker, strict=True):
    """Спрашивает модель и проверяет ответ. Если ответ не прошёл проверку,
    возвращает модели её ответ с конкретными замечаниями и переспрашивает.

    strict=True: после всех попыток с ошибками — исключение.
    strict=False: после всех попыток возвращаем последний ответ и список замечаний.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    data, problems = None, []
    for _attempt in range(MAX_ATTEMPTS):
        response = ollama.chat(
            model=model,
            messages=messages,
            format=schema,
            options={"temperature": 0.5},
        )
        answer = response["message"]["content"]
        try:
            data = json.loads(answer)
            problems = checker(data) if isinstance(data, dict) else ["ответ не JSON-объект"]
        except json.JSONDecodeError:
            data, problems = None, ["ответ не является корректным JSON"]
        if not problems:
            return data, []
        messages.append({"role": "assistant", "content": answer})
        messages.append(
            {
                "role": "user",
                "content": "Ответ не прошёл проверку: "
                + "; ".join(problems)
                + ". Исправь и верни ответ заново, только JSON по схеме.",
            }
        )
    if strict or not isinstance(data, dict):
        raise ValueError(f"модель не смогла дать корректный ответ за {MAX_ATTEMPTS} попытки: {'; '.join(problems)}")
    return data, problems


# ---------- Шаги генерации ----------

def make_plan(model: str, need_positive: int, need_negative: int) -> list[tuple[str, str]]:
    """Возвращает список пар (тип, идея) нужной длины."""
    user_prompt = f"""ОПИСАНИЕ ФОРМЫ:
{FORM_DESCRIPTION}

ЗАДАЧА: составь список идей для проверок этой формы:
ровно {need_positive} позитивных и ровно {need_negative} негативных."""
    data, problems = ask_model(
        model,
        PLAN_SYSTEM_PROMPT,
        user_prompt,
        PLAN_SCHEMA,
        lambda d: check_plan(d, need_positive, need_negative),
        strict=False,
    )
    if problems:
        print("  ⚠ План не идеален, проверьте результат вручную: " + "; ".join(problems))
    plan = []
    for key, need in (("positive", need_positive), ("negative", need_negative)):
        items = data.get(key) if isinstance(data.get(key), list) else []
        items = [str(i).strip() for i in items if str(i).strip()][:need]
        if key == "positive":
            # Негативную идею в списке позитивных не берём: модель выберет корректный ввод сама.
            items = [i for i in items if not any(m in i.lower() for m in NEGATIVE_IDEA_MARKERS)]
        items += [""] * (need - len(items))  # если идей не хватило, модель выберет сама
        plan += [(key, idea) for idea in items]
    return plan


def write_scenario(model: str, number: int, scenario_type: str, idea: str, other_ideas: list[str]) -> dict:
    others = "\n".join(f"- {i}" for i in other_ideas if i) or "- нет"
    if idea:
        focus = idea
    elif scenario_type == "positive":
        focus = "выбери сам вариант корректного ввода, после которого регистрация проходит и которого нет среди других сценариев"
    else:
        focus = "выбери сам ошибку ввода, которой нет среди других сценариев"
    user_prompt = f"""ОПИСАНИЕ ФОРМЫ:
{FORM_DESCRIPTION}

ЗАДАЧА: напиши сценарий №{number}. Тип: {TYPE_NAMES[scenario_type]}.
ЧТО ПРОВЕРЯЕТ ЭТОТ СЦЕНАРИЙ: {focus}

ДРУГИЕ СЦЕНАРИИ (их не повторяй):
{others}"""
    data, _ = ask_model(
        model,
        SCENARIO_SYSTEM_PROMPT,
        user_prompt,
        SCENARIO_SCHEMA,
        lambda d: check_scenario(d, scenario_type),
    )
    return data


def to_markdown(scenarios: list[dict], model: str) -> str:
    """Код (не модель) собирает итоговый документ, поэтому формат всегда одинаковый."""
    positive = sum(1 for s in scenarios if s["type"] == "positive")
    negative = len(scenarios) - positive
    lines = [
        "# Тестовые сценарии: форма регистрации пользователя",
        "",
        f"- Модель: `{model}`",
        f"- Дата генерации: {datetime.now():%d.%m.%Y %H:%M}",
        f"- Всего сценариев: {len(scenarios)} (позитивных: {positive}, негативных: {negative})",
        "",
        "## Объект тестирования",
        "",
        FORM_DESCRIPTION,
        "",
        "## Сводка",
        "",
        "| ID | Тип | Название |",
        "|----|-----|----------|",
    ]
    for s in scenarios:
        mark = "✅ позитивный" if s["type"] == "positive" else "❌ негативный"
        title = s["title"].strip().replace("|", "/")
        lines.append(f"| {s['id']} | {mark} | {title} |")

    for s in scenarios:
        mark = "✅ Позитивный" if s["type"] == "positive" else "❌ Негативный"
        lines += [
            "",
            f"## {s['id']}. {s['title'].strip()}",
            "",
            f"**Тип:** {mark}",
            "",
            f"**Предусловия:** {s['preconditions'].strip()}",
            "",
            "**Шаги:**",
            "",
        ]
        steps = [str(step).strip() for step in s["steps"] if str(step).strip()]
        lines += [f"{i}. {step}" for i, step in enumerate(steps, start=1)]
        lines += [
            "",
            f"**Тестовые данные:** {s['test_data'].strip()}",
            "",
            f"**Ожидаемый результат:** {s['expected_result'].strip()}",
        ]
        question = s.get("question_to_analyst", "").strip()
        if question:
            lines += ["", f"> ⚠️ **Вопрос аналитику:** {question}"]

    lines += [
        "",
        "---",
        "",
        "_Черновик сгенерирован с помощью ИИ. Проверил: _____________________",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    need_positive, need_negative = split_count(args.count)
    print(
        f"Модель: {args.model}. Всего сценариев: {args.count} "
        f"(позитивных: {need_positive}, негативных: {need_negative})."
    )

    try:
        print("  Составляю список идей проверок...", flush=True)
        plan = make_plan(args.model, need_positive, need_negative)
        ideas = [idea for _, idea in plan]

        scenarios: list[dict] = []
        for number, (scenario_type, idea) in enumerate(plan, start=1):
            print(f"  [{number}/{args.count}] {TYPE_NAMES[scenario_type]}: {idea or 'на выбор модели'}", flush=True)
            other_ideas = ideas[: number - 1] + ideas[number:]
            data = write_scenario(args.model, number, scenario_type, idea, other_ideas)
            data["id"] = f"TC-{number:02d}"
            data["type"] = scenario_type  # тип ставит код, а не модель
            scenarios.append(data)
    except ConnectionError:
        sys.exit(
            "Не удалось подключиться к Ollama. Убедитесь, что приложение Ollama установлено и запущено "
            "(https://ollama.com/download)."
        )
    except ollama.ResponseError as error:
        if error.status_code == 404:
            sys.exit(f"Модель «{args.model}» не найдена. Скачайте её командой: ollama pull {args.model}")
        sys.exit(f"Ollama вернула ошибку: {error.error}")
    except ValueError as error:
        sys.exit(f"Ошибка генерации: {error}")

    with open(args.output, "w", encoding="utf-8") as file:
        file.write(to_markdown(scenarios, args.model))
    print(f"Готово: сценарии сохранены в {args.output}")


if __name__ == "__main__":
    main()
