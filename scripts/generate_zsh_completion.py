"""Compile NewRL's command tree and config schemas into a zsh completion table."""

import json
import os
import subprocess
import sys
from argparse import ArgumentParser, _SubParsersAction
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import MISSING, fields, is_dataclass
from functools import partial
from importlib import import_module
from io import StringIO
from pathlib import Path
from shlex import quote
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import NoneType, UnionType
from typing import Literal, Union, get_args, get_origin, get_type_hints


def config_completions(schema):
    from newrl.utils.config import cs

    keys, values = {"config_out", "+exp"}, defaultdict(set)
    values["+exp"].update(cs.names("exp"))

    def visit(node, prefix, ancestors):
        cls = node if isinstance(node, type) else type(node)
        if not is_dataclass(cls) or cls in ancestors:
            return
        hints = get_type_hints(cls)
        for field in fields(cls):
            if not field.init or field.metadata.get("runtime"):
                continue
            path = prefix + field.name
            keys.add(path)
            hint = hints.get(field.name)
            choices = get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)
            known_types = tuple(choice for choice in choices if is_dataclass(choice))
            children = set(known_types)

            if field.metadata.get("item_preset_group") == "robot":
                keys.add(path + ".robot")
                values[path + ".robot"].update(cs.names("robot"))
            group = field.metadata.get("preset_group")
            if group is None:
                for choice in choices:
                    if choice is bool:
                        values[path].update(("true", "false"))
                    elif choice is NoneType:
                        values[path].add("none")
                    elif get_origin(choice) is Literal:
                        values[path].update(str(option) for option in get_args(choice))
                suffix = path
                while suffix and not cs.names(suffix):
                    _, _, suffix = suffix.partition(".")
                group = suffix
            for name, preset in cs.definitions(group).items():
                schema = preset
                if cs.is_factory(group, name) and not isinstance(preset, type):
                    function = preset.func if isinstance(preset, partial) else preset
                    schema = get_type_hints(function).get("return")
                preset_cls = schema if isinstance(schema, type) else type(schema)
                if known_types and not issubclass(preset_cls, known_types):
                    continue
                values[path].add(name)
                visit(schema, path + ".", ancestors | {cls})

            sample = getattr(node, field.name, MISSING) if not isinstance(node, type) else field.default
            if is_dataclass(sample):
                visit(sample, path + ".", ancestors | {cls})
            if is_dataclass(field.default_factory):
                children.add(field.default_factory)
            for child in children:
                visit(child, path + ".", ancestors | {cls})

    visit(schema, "", set())
    return keys, values


def collect_presets(dest: Path) -> None:
    """Run in the selected environment. Never instantiate a task or robot."""
    import newrl.experiments  # noqa: F401
    import newrl.tasks.presets  # noqa: F401
    from newrl.projects import load_projects
    from newrl.utils.config import cs

    core_robots = set(cs.names("robot"))
    load_projects()
    groups = {
        group: [name for name in cs.names(group) if ":" in name]
        for group in ("task", "algo", "robot", "exp")
    }
    # An unqualified project robot cannot trigger automatic routing on its own.
    groups["local_robots"] = sorted(set(cs.names("robot")) - core_robots - set(groups["robot"]))
    # Keep native import banners and arbitrary plugin output off the data channel.
    dest.write_text(json.dumps(groups))


def project_presets(root: Path) -> dict[str, list[str]] | None:
    env = root / ".venv"
    python = env / "bin/python"
    if not python.is_file() or not (env / "bin/newrl").is_file():
        print(f"Skipping {root.name} completion (missing installed .venv)", file=sys.stderr)
        return None
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "presets.json"
        try:
            result = subprocess.run(
                [str(python), "-I", str(Path(__file__).resolve()), "--collect", str(output)],
                cwd=root, env={**os.environ, "VIRTUAL_ENV": str(env),
                               "PATH": str(python.parent) + os.pathsep + os.environ.get("PATH", "")},
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False,
            )
            if result.returncode:
                lines = result.stderr.strip().splitlines()
                raise ValueError(lines[-1] if lines else f"exit {result.returncode}")
            groups = json.loads(output.read_text())
            if not any(groups.values()):
                raise ValueError("no project presets registered")
            return groups
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            print(f"Skipping {root.name} completion ({error})", file=sys.stderr)
            return None


def render(parser: ArgumentParser) -> str:
    from newrl.projects import list_projects

    roots = list_projects()
    projects = []
    presets = defaultdict(set)
    local_robots = defaultdict(set)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for root, groups in zip(roots, pool.map(project_presets, roots), strict=True):
            if groups is None:
                continue
            projects.append(root.name)
            robots = groups.pop("local_robots", [])
            local_robots[root.name].update(robots)
            for group, names in groups.items():
                for preset in names:
                    local_robots[preset.partition(":")[0]].update(robots)
                presets[group].update(names)

    lines = [
        "# Generated by scripts/install_zsh_completion.sh.",
        "typeset -gA _newrl_commands=() _newrl_flags=() _newrl_keys=() _newrl_values=()",
        "typeset -ga _newrl_projects=(" + " ".join(map(quote, projects)) + ")",
        "typeset -ga _newrl_checkouts=(" + " ".join(quote(root.name) for root in roots) + ")",
    ]

    def row(table, key, options):
        if options:
            lines.append(f"{table}[{quote(key)}]={quote(' '.join(sorted(options)))}")

    for project, robots in sorted(local_robots.items()):
        row("_newrl_values", f"robots:{project}", robots)

    def visit(command, path):
        row("_newrl_flags", path, {option for action in command._actions for option in action.option_strings})
        for action in command._actions:
            if isinstance(action, _SubParsersAction):
                row("_newrl_commands", path, action.choices)
                for name, child in action.choices.items():
                    visit(child, f"{path}:{name}")
        module = command.get_default("config_command")
        if module:
            schema = getattr(import_module(module), command.get_default("config_schema"))
            keys, values = config_completions(schema)
            for group in ("task", "algo"):
                if group in keys:
                    values[group].update(presets[group])
            values["+exp"].update(presets["exp"])
            if "task.robots.robot" in keys:
                values["task.robots.robot"].update(presets["robot"])
            row("_newrl_keys", path, keys)
            for key, options in sorted(values.items()):
                row("_newrl_values", f"{path}:{key}", options)

    # Load each command's registrations before collecting any preset choices.
    def load_commands(command):
        if module := command.get_default("config_command"):
            import_module(module)
        for action in command._actions:
            if isinstance(action, _SubParsersAction):
                for child in action.choices.values():
                    load_commands(child)

    load_commands(parser)
    import newrl.experiments  # Register built-in experiment presets.
    visit(parser, "newrl")
    return "\n".join(lines) + "\n" + Path(__file__).with_name("newrl-completion.zsh").read_text()


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--collect", action="store_true", help="Collect presets in a project worker")
    parser.add_argument("destination", nargs="?", type=Path)
    args = parser.parse_args()
    if args.collect:
        if not args.destination:
            parser.error("--collect needs a destination")
        collect_presets(args.destination)
        return

    from newrl.cli import build_parser

    with redirect_stdout(StringIO()):
        text = render(build_parser())
    if not text.startswith("# Generated by scripts/install_zsh_completion.sh."):
        raise SystemExit("zsh completion generator produced invalid output")
    dest = args.destination
    if dest is None:
        sys.stdout.write(text)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A shell can be completing a command while the table is being refreshed.
    with NamedTemporaryFile(mode="w", dir=dest.parent, delete_on_close=False) as tmp:
        tmp.write(text)
        tmp.close()
        Path(tmp.name).replace(dest)


if __name__ == "__main__":
    main()
