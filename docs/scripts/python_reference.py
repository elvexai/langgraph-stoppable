"""Writes content/reference/python.md from the docstrings and signatures in the Python package."""

import json
import re
from pathlib import Path

import griffe

HERE = Path(__file__).parent.parent
SECTIONS = {
    "Stopping": ["Stop", "astop", "stop", "ThreadBusy", "stopped", "current_stop"],
    "Middleware": ["middleware.StoppableMiddleware", "middleware.deepagents_middleware", "middleware.RepairMiddleware"],
    "Custom LangGraph graphs": [
        *["areply", "reply", "atool_call", "tool_call", "amodel_call", "model_call"],
        *["CutOff", "arepair", "repair", "note"],
    ],
    "Human-in-the-loop": [
        *["aopen_interrupts", "open_interrupts", "aresume", "resume", "acarry_on", "carry_on"],
        *["OpenInterrupt", "NotWaiting", "SharedTask"],
    ],
    "What the model is told": ["StopNotices", "mark_of", "Mark"],
}
LANGCHAIN = "https://reference.langchain.com/python/"
OWN = [name.split(".")[-1] for names in SECTIONS.values() for name in names]
LINKS = {name: v["python"]["url"] for name, v in json.loads((HERE / "src/api.json").read_text()).items()} | {
    **{name: f"/reference/python#{name.lower()}" for name in OWN},
    "stop": "/reference/python#stop-1",  # the class `Stop` comes first
    "AIMessage": f"{LANGCHAIN}langchain-core/messages/ai/AIMessage",
    "BaseMessage": f"{LANGCHAIN}langchain-core/messages/base/BaseMessage",
    "HumanMessage": f"{LANGCHAIN}langchain-core/messages/human/HumanMessage",
    "ToolMessage": f"{LANGCHAIN}langchain-core/messages/tool/ToolMessage",
    "RunnableConfig": f"{LANGCHAIN}langchain-core/runnables/config/RunnableConfig",
    "ToolCallRequest": f"{LANGCHAIN}langgraph.prebuilt/prebuilt/tool_node/ToolCallRequest",
    "Graph": f"{LANGCHAIN}langgraph/pregel/main/Pregel",
}
HOOKS = ("before_", "after_", "wrap_")  # LangChain calls these


def public(cls: griffe.Class) -> list[griffe.Function | griffe.Attribute]:
    members = [m for m in cls.members.values() if not m.is_alias and not m.name.startswith("_")]
    return [m for m in members if not m.name.startswith((*HOOKS, *(f"a{h}" for h in HOOKS)))]


def names_in(obj: griffe.Object) -> set[str]:
    """The types in a signature."""
    if isinstance(obj, griffe.Function):
        found = [p.annotation for p in obj.parameters] + [obj.returns]
    elif isinstance(obj, griffe.Class):
        found = [*obj.bases, *(n for m in public(obj) for n in names_in(m))]
        if init := obj.members.get("__init__"):
            found += names_in(init)
    else:
        found = [obj.annotation]
    names = {f for f in found if isinstance(f, str)}
    return names | {
        e.name for f in found if isinstance(f, griffe.Expr) for e in f.iterate() if isinstance(e, griffe.ExprName)
    }


def description(text: str, own: str) -> str:
    """Fences the indented code, and links the names in the rest."""

    def link(match: re.Match[str]) -> str:
        name = match[1]
        return f"[{match[0]}]({LINKS[name]})" if name in LINKS and name != own else match[0]

    parts = re.split(r"((?:^    .*\n|^\n(?=    ))+)", text + "\n", flags=re.MULTILINE)
    for i, part in enumerate(parts):
        code = re.sub(r"^    ", "", part, flags=re.MULTILINE).strip()
        parts[i] = f"\n```python\n{code}\n```\n" if i % 2 else re.sub(r"`(\w+)(?:\(\))?`", link, part)
    return "".join(parts).strip()


def split_args(text: str) -> tuple[str, dict[str, str]]:
    """The docstring without its `Args:`, and those by name."""
    text, _, args = text.partition("\nArgs:\n")
    found = re.findall(r"^    (\w+): (.*(?:\n {8}.*)*)", args, flags=re.MULTILINE)
    return text, {name: re.sub(r"\s+", " ", what) for name, what in found}


def arguments(obj: griffe.Object, found: dict[str, str]) -> str:
    """A table of them. Fails if the docstring leaves one out, or has one that doesn't exist."""
    title = "Argument"
    if isinstance(obj, griffe.Class) and "dataclass" in obj.labels:
        title = "Field"
        found = {m.name: m.docstring.value if m.docstring else "" for m in public(obj)}
        names = list(found)
    else:
        call = obj.members.get("__init__") if isinstance(obj, griffe.Class) else obj
        names = [p.name for p in call.parameters if p.name != "self"] if isinstance(call, griffe.Function) else []
    if isinstance(obj, griffe.Class) and any(str(b) == "Exception" for b in obj.bases):
        return ""  # nobody makes these but the package
    assert names == [n for n in found if found[n]], f"{obj.path} has {names}, but its docstring has {list(found)}"
    if not names:
        return ""
    rows = [f"| `{n}` | {description(found[n], obj.name).replace('|', '&#124;')} |" for n in names]
    return "\n".join([f"| {title} | Description |", "|---|---|", *rows])


def signature(obj: griffe.Object) -> str:
    if isinstance(obj, griffe.Attribute):
        return f"{obj.name}: {obj.annotation}" if obj.annotation else f"{obj.name} = {obj.value}"
    if isinstance(obj, griffe.Function):
        lines: list[str] = []
        for p in obj.parameters:
            if p.name == "self":
                continue
            if p.kind is griffe.ParameterKind.keyword_only and "    *," not in lines:
                lines.append("    *,")
            lines.append(f"    {p.name}: {p.annotation}" + (f" = {p.default}" if p.default is not None else "") + ",")
        body = "\n" + "\n".join(lines) + "\n" if len(lines) > 1 else "".join(lines).strip(" ,")
        kind = "async def " if "async" in obj.labels else "" if obj.name == "__init__" else "def "
        name = obj.parent.name if obj.name == "__init__" and obj.parent else obj.name
        returns = "" if obj.name == "__init__" else f" -> {obj.returns}"
        return f"{kind}{name}({body}){returns}"
    assert isinstance(obj, griffe.Class)
    bases = f"({', '.join(str(b) for b in obj.bases)})" if obj.bases else ""
    if "dataclass" in obj.labels:
        fields = [signature(m) + (f" = {m.value}" if m.value else "") for m in public(obj)]
        return f"class {obj.name}{bases}:\n    " + "\n    ".join(fields)
    init = obj.members.get("__init__")
    head = f"class {obj.name}{bases}"
    return f"{head}\n\n{signature(init)}" if isinstance(init, griffe.Function) and len(init.parameters) > 1 else head


def entry(obj: griffe.Object, title: str, level: int) -> str:
    parts = [f"{'#' * level} `{title}`", f"```python\n{signature(obj)}\n```"]
    text, args = split_args(obj.docstring.value if obj.docstring else "")
    if text:
        parts.append(description(text, obj.name))
    if isinstance(obj, griffe.Class | griffe.Function) and (table := arguments(obj, args)):
        parts.append(table)
    links = [f"[`{n}`]({LINKS[n]})" for n in sorted(names_in(obj)) if n in LINKS and n != obj.name]
    if links:
        parts.append("Types: " + ", ".join(links))
    if isinstance(obj, griffe.Class) and "dataclass" not in obj.labels:
        parts += [
            entry(m, f"{obj.name}.{m.name}", level + 1) for m in public(obj) if m.docstring or m.name == "stopped"
        ]
    return "\n\n".join(parts)


def main() -> None:
    package = griffe.load("langgraph_stoppable", search_paths=[str(HERE.parent / "python/src")], resolve_aliases=True)
    missing = set(package.exports or ()) - {n for names in SECTIONS.values() for n in names} - {"InterruptId"}
    assert not missing, f"Not in the reference: {missing}"
    parts = ["---\ntitle: Python\n---"]
    for section, names in SECTIONS.items():
        parts.append(f"## {section}")
        if section == "Middleware":
            parts.append("In `langgraph_stoppable.middleware`. Everything else is in `langgraph_stoppable`.")
        for name in names:
            obj = package[name]
            parts.append(entry(obj.final_target if obj.is_alias else obj, name.split(".")[-1], 3))
    target = HERE / "content/reference/python.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "\n\n".join(parts) + "\n"
    for name, value in {"DEFAULT_TIMEOUT": "5.0", "DEFAULT_NOTICES": "StopNotices()"}.items():
        text = text.replace(f"= {name}", f"= {value}")
    target.write_text(text)


if __name__ == "__main__":
    main()
