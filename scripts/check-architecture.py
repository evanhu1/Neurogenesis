import json
import re
import subprocess
import sys
import tomllib
from fnmatch import fnmatchcase
from graphlib import CycleError, TopologicalSorter
from os.path import normpath
from pathlib import Path

from sources import nodes, parser, project_files

ALLOWED = {
    "config": set(),
    "types": {"config"},
    "brain": {"types"},
    "world-sim": {"brain", "config", "types"},
    "metrics": {"types"},
    "views": {"brain", "config", "metrics", "types", "world-sim"},
    "cli": {"config", "metrics", "views", "world-sim"},
    "sim-server": {"config", "types", "views", "world-sim"},
}
WEB = Path("web-client/src")
TRANSPORT = "features/sim/api/worldClient.ts"
STORAGE = {"features/sim/founders.ts", "features/sim/storage.ts"}


def crates(graph, errors):
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version=1"]
    )
    for package in json.loads(metadata)["packages"]:
        name = package["name"]
        if name not in ALLOWED:
            errors.append(f"{name}: declare its approved dependencies")
        graph[name] = {d["name"] for d in package["dependencies"] if "path" in d}
        for target in graph[name] - ALLOWED.get(name, set()):
            errors.append(f"{name} must not depend on {target}")

        manifest = tomllib.loads(Path(package["manifest_path"]).read_text())
        for group in [manifest, *manifest.get("target", {}).values()]:
            for section in ("dependencies", "build-dependencies", "dev-dependencies"):
                for dep, spec in group.get(section, {}).items():
                    if not isinstance(spec, dict) or not spec.get("workspace"):
                        errors.append(f"{name}: inherit {dep} from the workspace")


def module_specifier(node):
    if node.type in {"import_statement", "export_statement"}:
        source = node.child_by_field_name("source")
        if source:
            return source.text[1:-1].decode()
    if (
        node.type == "call_expression"
        and node.child_by_field_name("function").type == "import"
    ):
        args = node.child_by_field_name("arguments").named_children
        if args and args[0].type == "string":
            return args[0].text[1:-1].decode()
    return None


def resolve(path, specifier, files):
    base = Path(normpath(path.parent / specifier))
    if base in files:
        return base
    for ext in (".ts", ".tsx"):
        for candidate in (base.with_suffix(ext), base / ("index" + ext)):
            if candidate in files:
                return candidate
    return None


def browser(graph, files, errors):
    modules = {
        p.relative_to(WEB)
        for p in files
        if p.is_relative_to(WEB) and p.suffix in {".ts", ".tsx"}
    }
    for path in sorted(modules):
        name = str(path)
        graph[name] = set()
        core = name in {"types.ts", "protocol.ts", "world.ts"}
        simulation = name.startswith("features/sim/") and not name.startswith(
            "features/sim/hooks/"
        )
        language = "tsx" if path.suffix == ".tsx" else "typescript"
        for node in nodes(parser(language).parse((WEB / path).read_bytes()).root_node):
            if node.type in {"identifier", "type_identifier", "property_identifier"}:
                symbol = node.text.decode()
                if symbol in {"fetch", "WebSocket"} and name != TRANSPORT:
                    errors.append(f"{name}: move {symbol} to {TRANSPORT}")
                if name.startswith("rendering/") and symbol in {
                    "applyTickDelta",
                    "TickDelta",
                }:
                    errors.append(f"{name}: render the complete session snapshot")
                if symbol == "localStorage" and name not in STORAGE:
                    errors.append(f"{name}: use the session storage functions")
                if re.match(r"Api[A-Z]", symbol) and name not in {
                    TRANSPORT,
                    "protocol.ts",
                    "types.ts",
                }:
                    errors.append(
                        f"{name}: consume normalized data instead of {symbol}"
                    )

            specifier = module_specifier(node)
            if (
                specifier
                and (simulation or core)
                and specifier.split("/")[0] in {"react", "react-dom", "three"}
            ):
                errors.append(
                    f"{name}: keep UI dependencies outside the simulation model"
                )
            if not specifier or not specifier.startswith("."):
                continue
            target = resolve(path, specifier, modules)
            if not target:
                if Path(specifier).suffix in {"", ".js", ".ts", ".tsx"}:
                    errors.append(f"{name}: unresolved internal module {specifier}")
                continue
            graph[name].add(str(target))
            if name.startswith("rendering/") and target.parts[0] == "features":
                errors.append(f"{name}: renderer must not depend on {target}")
            if simulation and (
                target.parts[0] == "rendering"
                or (
                    target.parts[0] == "features"
                    and (target.parts[1] != "sim" or "hooks" in target.parts)
                )
            ):
                errors.append(f"{name}: keep the session independent of {target}")
            if core and target.parts[0] in {
                "features",
                "rendering",
            }:
                errors.append(f"{name}: data contracts must not depend on {target}")


def layout(files, errors):
    for path in files:
        if path.parts[0] in {"target-native", "target"}:
            errors.append(f"{path}: do not track build outputs")
        if path.name in {"world.toml", "seed_genome.toml"} and path.parent != Path(
            "config"
        ):
            errors.append(f"{path}: keep the simulation baseline in config/")
        if path.name in {"pnpm-lock.yaml", "yarn.lock", "bun.lock", "bun.lockb"}:
            errors.append(f"{path}: use the npm lockfile")


def documentation(files, errors):
    index = Path("docs/adr/005-governance.md")
    if index not in files:
        errors.append(f"{index}: missing ADR and record inventory")
        return
    inventory = index.read_text().partition("### Non-ADR inventory")[2]
    patterns = [
        pattern
        for line in inventory.splitlines()
        if line.startswith("| ") and line.count("|") >= 4
        for pattern in re.findall(r"`([^`]+)`", line.split("|")[2])
    ]
    numbers = {}
    for path in sorted(files):
        if path == Path("web-client/index.html"):
            continue
        if path.parts[0] != "docs" and path.suffix.lower() not in {
            ".md",
            ".mdx",
            ".markdown",
            ".rst",
            ".adoc",
            ".html",
        }:
            continue
        if any(fnmatchcase(str(path), pattern) for pattern in patterns):
            continue
        if path.suffix != ".md":
            errors.append(f"{path}: unclassified documentation, flag for review")
            continue
        text = path.read_text()
        title = re.match(r"^# ADR (\d+) · .+", text)
        required = {"## Context", "## Decision", "## Consequences"}
        if (
            not title
            or not required.issubset(text.splitlines())
            or "**Status**" not in text
        ):
            errors.append(f"{path}: record as an ADR or flag for owner review")
            continue
        number = int(title[1])
        if number in numbers:
            errors.append(f"{path}: duplicate ADR number with {numbers[number]}")
        numbers[number] = path
        for link in re.findall(r"\]\(([^\s)]+)\)", text):
            target = link.partition("#")[0]
            if target and ":" not in target and not (path.parent / target).exists():
                errors.append(f"{path}: missing local link {target}")


def main():
    files = set(project_files())
    graph = {}
    errors = []
    layout(files, errors)
    documentation(files, errors)
    crates(graph, errors)
    browser(graph, files, errors)
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as cycle:
        errors.append("dependency cycle: " + " -> ".join(cycle.args[1]))
    if "--graph" in sys.argv:
        print("digraph NeuroGenesis {")
        for name, dependencies in sorted(graph.items()):
            print(f'  "{name}"')
            for target in sorted(dependencies):
                print(f'  "{name}" -> "{target}"')
        print("}")
    for error in sorted(set(errors)):
        print(error, file=sys.stderr)
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
