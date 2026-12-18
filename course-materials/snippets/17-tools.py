import json
import re
from pathlib import Path
from zipfile import ZipFile

FILES = ("SYLLABUS.md", "TEACHING_MAP.md")
BUNDLE = Path("course-tools.zip")
TOOL_ARGUMENT = {"lookup_session": "session", "lookup_chapter": "chapter"}


def read_sources():
    if "LAB_DATA_JSON" in globals():
        return json.loads(globals()["LAB_DATA_JSON"])
    if BUNDLE.is_file():
        with ZipFile(BUNDLE) as archive:
            return {name: archive.read(name).decode("utf-8") for name in FILES}
    root = (
        Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
    )
    if not all((root / name).is_file() for name in FILES):
        raise FileNotFoundError(f"Place {BUNDLE} next to this Notebook.")
    return {name: (root / name).read_text(encoding="utf-8") for name in FILES}


def load_catalog(sources):
    sessions = {}
    for row in re.findall(r"^\|\s*\d+\s*\|[^\n]+", sources[FILES[0]], re.M):
        key, hours, topic, lab, material = (
            cell.strip() for cell in row.strip("|").split("|")
        )
        number = int(key)
        sessions[number] = {
            "session": number,
            "hours": int(hours),
            "topic": topic,
            "lab": lab,
            "material": material,
            "source": FILES[0],
        }
    chapters = {}
    for match in re.finditer(
        r"^\|\s*(\d+)\s+·\s+([^|]+)\|\s*(\d+)–(\d+)\s*\|",
        sources[FILES[1]],
        re.M,
    ):
        key, title, first, last = match.groups()
        chapters[int(key)] = {
            "chapter": int(key),
            "title": title.strip(),
            "first_slide": int(first),
            "last_slide": int(last),
            "source": FILES[1],
        }
    return {"lookup_session": sessions, "lookup_chapter": chapters}


def error(code):
    return {"ok": False, "code": code}


# region dispatch
def dispatch(raw, catalog):
    try:
        call = json.loads(raw)
    except json.JSONDecodeError:
        return error("bad_json")
    if type(call) is not dict or set(call) != {"name", "arguments"}:
        return error("bad_envelope")
    tool, args = call["name"], call["arguments"]
    field = TOOL_ARGUMENT.get(tool) if type(tool) is str else None
    if field is None:
        return error("unknown_tool")
    if type(args) is not dict or set(args) != {field} or type(args[field]) is not int:
        return error("bad_argument")
    record = catalog[tool].get(args[field])
    if record is None:
        return error("not_found")
    return {"ok": True, "tool": tool, "id": args[field], "record": record}


# endregion dispatch


# region replay
def replay(calls, catalog, required, limit=3):
    trace, evidence = [], {}
    for raw in calls[:limit]:
        result = dispatch(raw, catalog)
        trace.append(result)
        if result["ok"]:
            evidence[result["tool"], result["id"]] = result["record"]
        if required <= evidence.keys():
            break
    missing = sorted(required - evidence.keys())
    status = "complete" if not missing else "incomplete"
    if missing and len(trace) == limit:
        status = "budget_exhausted"
    return status, trace, evidence, missing


# endregion replay


catalog = load_catalog(read_sources())
assert len(catalog["lookup_session"]) == len(catalog["lookup_chapter"]) == 16
task = "核对第 9 次课的学时与上机任务，以及第 10 章的课件起始页。"
required = {("lookup_session", 9), ("lookup_chapter", 10)}
lesson_call = '{"name":"lookup_session","arguments":{"session":9}}'
chapter_call = '{"name":"lookup_chapter","arguments":{"chapter":10}}'
wrong_chapter = '{"name":"lookup_chapter","arguments":{"chapter":9}}'
wrong_type = '{"name":"lookup_session","arguments":{"session":"9"}}'
scenarios = {
    "正常": [lesson_call, chapter_call],
    "参数纠正": [wrong_type, lesson_call, chapter_call],
    "合法但查错": [lesson_call, wrong_chapter],
    "预算用完": ["{", wrong_type, lesson_call, chapter_call],
}
print(task)
for label, calls in scenarios.items():
    status, trace, evidence, missing = replay(calls, catalog, required)
    reasons = [
        f"{item['tool']}({item['id']})" if item["ok"] else item["code"]
        for item in trace
    ]
    print(f"{label} | {status} | {len(trace)} 次 | {' → '.join(reasons)}")
    if missing:
        print("  缺失证据:", missing)
    elif label == "正常":
        lesson = evidence["lookup_session", 9]
        chapter = evidence["lookup_chapter", 10]
        print(f"  {lesson['source']} · {lesson['hours']} 学时；上机 {lesson['lab']}")
        print(
            f"  {chapter['source']} · {chapter['title']} 从第 {chapter['first_slide']} 页开始"
        )
