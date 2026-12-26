"""Read the project code and build the interactive map in docs/index.html.

Standard library only. Run it again whenever the code changes:
    python scripts/build_map.py
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/wesleyosouza1/b2b-churn-early-warning/blob/main/"

# Map texts. Links, functions and line counts are extracted from the code.
TITLES = {
    "synthetic": ("Synthetic data", "Creates fictional customers and 42 months."),
    "target": ("Churn", "Three months in a row without orders, and when it is known."),
    "features": ("Signals", "Describes each customer with what was known that month."),
    "model": ("Risk model", "Trains with the past and ranks customers by risk."),
    "evaluate": (
        "Evaluation",
        "Goes back in time, makes the lists and checks who really left.",
    ),
    "build_demo": ("Demo data", "Calculates in advance the lists the demo shows."),
    "test_time": ("Time tests", "Change the future and check that no risk changes."),
    "test_rules": ("Rule tests", "Check the definitions on small cases done by hand."),
    "results": ("Results", "The numbers of the final months, saved by the evaluation."),
    "demo": ("Live demo", "Pick a month and see which customers to call."),
    "sklearn": ("scikit-learn", "The library behind the risk model."),
}
TOUR = [
    ("synthetic", "It starts with orders", "How much each customer bought per month."),
    ("target", "What counts as leaving", "A short pause is not churn."),
    ("features", "Signs of trouble", "Falling orders, complaints and late payments."),
    ("model", "Who is at risk", "It learns only from outcomes already known."),
    ("test_time", "Proof that nothing leaks", "If the future changes, risk stays."),
    ("evaluate", "The test", "Of the 30 customers called, how many were leaving?"),
]
# Files written by a script: name of the card -> (script, files).
OUTPUTS = {
    "results": ("evaluate", ["results.json"]),
    "demo": ("build_demo", ["index.html", "demo_data.js"]),
}


def find_imports(tree, modules):
    """Project modules and external libraries used by the file."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module)
    internal = {name.split(".")[-1] for name in names} & modules
    external = {name.split(".")[0] for name in names}
    external -= modules | {"churn_warning"} | set(sys.stdlib_module_names)
    return internal, external


def functions(tree):
    output = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            doc = (ast.get_docstring(node) or "").split("\n\n")[0]
            output.append(
                {
                    "name": node.name,
                    "args": [arg.arg for arg in node.args.args],
                    "doc": doc.replace("\n", " "),
                }
            )
    return output


def card(name, kind, **values):
    title, text = TITLES[name]
    empty = {"path": "", "lines": 0, "functions": [], "libraries": []}
    return {"id": name, "kind": kind, "title": title, "text": text, **empty, **values}


def analyze():
    package = sorted((ROOT / "churn_warning").glob("*.py"))
    paths = [path for path in package if path.stem != "__init__"]
    paths += [ROOT / "evaluate.py", ROOT / "build_demo.py"]
    paths += sorted((ROOT / "tests").glob("test_*.py"))
    modules = {path.stem for path in paths}

    cards, uses = {}, {}
    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        uses[path.stem], libraries = find_imports(tree, modules)
        cards[path.stem] = card(
            path.stem,
            "test" if path.stem.startswith("test_") else "core",
            path=path.relative_to(ROOT).as_posix(),
            lines=len(source.splitlines()),
            functions=functions(tree),
            libraries=sorted(libraries),
        )
    for name, (script, files) in OUTPUTS.items():
        cards[name] = card(name, "output", path=files[0], files=files)
        uses[name] = {script}
    cards["sklearn"] = card("sklearn", "library")
    uses["sklearn"] = set()
    uses["model"].add("sklearn")

    def layer(name):
        if cards[name]["kind"] == "library":
            return 0
        return 1 + max((layer(used) for used in uses[name]), default=0)

    # The library shares the first column with the files that depend on nothing.
    for name in cards:
        cards[name]["layer"] = max(layer(name) - 1, 0)
    return {
        "nodes": list(cards.values()),
        "links": [[used, name] for name in uses for used in sorted(uses[name])],
        "tour": [{"id": i, "title": title, "text": text} for i, title, text in TOUR],
        "github": GITHUB,
    }


def main():
    payload = json.dumps(analyze(), ensure_ascii=False).replace("<", "\\u003c")
    template = (ROOT / "scripts" / "map_template.html").read_text(encoding="utf-8")
    target = ROOT / "docs" / "index.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(template.replace("/*DATA*/null", payload), encoding="utf-8")
    print(f"Map written to {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
