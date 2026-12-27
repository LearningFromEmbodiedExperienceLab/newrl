"""Compose typed Python dataclasses from presets and command-line overrides.

Define configs with dataclass fields and defaults. Register reusable presets
with ``cs.store(name, node, group=...)``. Register an instance to give each
caller a deep copy, or register a dataclass class to construct a new instance
at selection time. A bare class preset calls the constructor with its defaults.
Register a function with ``factory=True`` to invoke it at selection time.
Use ``name(arg1,arg2,option=value)`` for positional and keyword arguments.
Callable values without ``factory=True`` remain deferred callable references.

Select a preset with ``group=name`` and override a field with a dotted
``path.to.field=value`` assignment. Top-level dataclass fields can select
presets from the group named after the field. To declare a group explicitly,
use ``field(metadata={"preset_group": "group_name"})``. Nested selections
match the longest registered group suffix, such as ``terrain.border`` in
``task.terrain.border``. Preset selections are applied before field overrides,
so an override can appear before the selection that supplies its field.
Mapping fields may declare typed item presets using metadata
``{"item_preset_group": "group_name"}``.

Select a full command dataclass with ``+exp=name``. Experiment presets live in
the ``exp`` group and are ``TrainConfig`` instances or factories that return
one. Playback commands adopt the experiment's ``task`` and ``algo``. CLI
overrides apply on top of the experiment. Command defaults still apply after
the experiment and before explicit field overrides.

Values accept strings, numbers, booleans, ``None``, lists, tuples, JSON objects,
``Literal`` choices, and ``slice(start, stop, step)``. Quote the entire shell argument when it
contains parentheses or spaces. Quote individual factory arguments inside
that shell argument when they contain commas or parentheses.

    newrl train task=AnymalLocoFlat algo=ppo task.num_envs=64 config_out=run.json
    newrl play task=AS2WSphereLocoFlat 'task.terrain=reconstructed("maps/west track")'
    newrl train +exp=anymal_ppo_tuned algo.lr=1e-4

Use ``resolve(Config, argv)`` from Python, or decorate a command with
``@main(Config)`` to pass it the resolved dataclass. A decorated command
accepts ``config_out=path`` to save the resolved config before running.
Pass ``defaults={"task.num_envs": 4}`` to either API for typed composition
defaults. These apply after preset selection and before explicit field overrides;
paths through absent optional configs are skipped.
Use ``save_config`` and ``load_config`` for files, and ``dump`` and ``load``
for in-memory JSON-compatible data. Type tags preserve dataclasses, tuples,
and slices across a round trip. Dataclass fields with ``init=False`` and
fields declared with ``runtime_field()`` are omitted. Callable references are
restored by import path. Load trusted
config data because loading imports objects and invokes constructors.
"""

import copy
import dataclasses
import importlib
import json
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

_MISSING = dataclasses.MISSING


class ConfigStore:
    """Store named presets by group and construct independent values on lookup."""

    def __init__(self) -> None:
        self._nodes: dict[tuple[str, str], Any] = {}
        self._factories: set[tuple[str, str]] = set()

    def store(self, name: str, node: Any, *, group: str, factory: bool = False) -> None:
        key = (group, name)
        if key in self._nodes:
            raise ValueError(f"Config {group}/{name} is already registered")
        if factory and not callable(node):
            raise TypeError("Config factories must be callable")
        self._nodes[key] = node
        if factory:
            self._factories.add(key)

    def get(self, group: str, name: str) -> Any:
        preset, call, arguments = name.partition("(")
        try:
            node = self._nodes[(group, preset)]
        except KeyError:
            known = self.names(group)
            raise KeyError(f"Unknown {group} config {preset!r}. Known: {known}") from None
        is_factory = (group, preset) in self._factories or isinstance(node, type)
        if call:
            if not arguments.endswith(")"):
                raise ValueError(f"Unclosed preset call {name!r}")
            if not is_factory:
                raise TypeError(f"Preset {group}/{preset} is not a config factory")
            args, kwargs = [], {}
            for argument in _split_args(arguments[:-1]):
                key, assignment, value = argument.partition("=")
                if assignment and key.strip().isidentifier():
                    key = key.strip()
                    if key in kwargs:
                        raise ValueError(f"Repeated factory argument {key!r}")
                    kwargs[key] = parse_literal(value)
                else:
                    if kwargs:
                        raise ValueError("Positional factory arguments must precede keyword arguments")
                    args.append(parse_literal(argument))
            return node(*args, **kwargs)
        if is_factory:
            return node()
        return copy.deepcopy(node)

    def is_factory(self, group: str, name: str) -> bool:
        """Whether selection invokes the registered node, without invoking it."""
        node = self._nodes[(group, name)]
        return (group, name) in self._factories or isinstance(node, type)

    def names(self, group: str) -> list[str]:
        return sorted(name for item_group, name in self._nodes if item_group == group)

    def groups(self) -> list[str]:
        return sorted({group for group, _name in self._nodes})

    def definitions(self, group: str) -> dict[str, Any]:
        """Inspect registered presets without invoking their constructors."""
        return {name: node for (key, name), node in self._nodes.items() if key == group}

    def __contains__(self, key: tuple[str, str]) -> bool:
        group, name = key
        return (group, name.partition("(")[0]) in self._nodes


cs = ConfigStore()


class ConfigError(ValueError):
    """Invalid command-line configuration, suitable for a CLI usage error."""


def save_config(path: str | Path, config: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(dump(config), indent=2) + "\n")


def load_config(path: str | Path) -> Any:
    return load(json.loads(Path(path).read_text()))


def runtime_field(default: Any = None) -> Any:
    """Declare a keyword-only field for runtime data supplied via replace()."""
    return dataclasses.field(
        default=default,
        kw_only=True,
        repr=False,
        compare=False,
        metadata={"runtime": True},
    )


def config_for_logging(value: Any) -> Any:
    """Convert a config to plain values for inspection and filtering."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: config_for_logging(
                dict(getattr(value, field.name))
                if field.metadata.get("named_pairs")
                else getattr(value, field.name)
            )
            for field in dataclasses.fields(value)
            if field.init and not field.metadata.get("runtime")
        }
    if isinstance(value, Mapping):
        return {key: config_for_logging(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [config_for_logging(item) for item in value]
    if isinstance(value, slice):
        return {"start": value.start, "stop": value.stop, "step": value.step}
    if isinstance(value, Path):
        return str(value)
    if callable(value):
        return _qualname(value)
    return value


def dump(value: Any) -> Any:
    """Encode a config tree. ``init=False`` fields are omitted."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, slice):
        return {"__type__": "slice", "value": [value.start, value.stop, value.step]}
    if isinstance(value, tuple):
        return {"__type__": "tuple", "value": [dump(item) for item in value]}
    if isinstance(value, list):
        return [dump(item) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Config dict keys must be strings")
        return {
            "__type__": "dict",
            "value": {key: dump(item) for key, item in value.items()},
        }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {
            field.name: dump(getattr(value, field.name))
            for field in dataclasses.fields(value)
            if field.init and not field.metadata.get("runtime")
        }
        return {
            "__type__": _qualname(type(value)),
            "fields": fields,
        }
    if callable(value):
        path = _qualname(value)
        if "<" in path:
            raise TypeError(f"Refusing to save unimportable callable {value!r}")
        return {"__type__": "callable", "value": path}
    raise TypeError(f"Cannot save config value of type {type(value).__name__}")


def load(value: Any) -> Any:
    if isinstance(value, list):
        return [load(item) for item in value]
    if isinstance(value, dict) and "__type__" in value:
        kind = value["__type__"]
        if kind == "slice":
            return slice(*(load(item) for item in value["value"]))
        if kind == "tuple":
            return tuple(load(item) for item in value["value"])
        if kind == "dict":
            return {key: load(item) for key, item in value["value"].items()}
        if kind == "callable":
            return _import(value["value"])
        return _import(kind)(
            **{key: load(item) for key, item in value["fields"].items()}
        )
    return value


def resolve(
    config_cls: type,
    argv: Sequence[str],
    *,
    defaults: Mapping[str, Any] | None = None,
    base: Any | None = None,
) -> Any:
    """Resolve presets, typed defaults, then explicit field overrides.

    Defaults map dotted field paths to Python values. Paths through an absent
    optional config are skipped. Field metadata can declare a preset group.
    ``+exp=name`` starts from a registered experiment dataclass, and ``base``
    from the given one.
    """
    experiment, tokens = _take_experiment(argv)
    if experiment is not None:
        if base is not None:
            raise ValueError("+exp= cannot be combined with a base configuration")
        base = cs.get("exp", experiment)
    assignments = [_split_assignment(token) for token in tokens]
    hints = get_type_hints(config_cls)
    fields = dataclasses.fields(config_cls)
    preset_groups = {
        field.name: field.metadata["preset_group"]
        for field in fields
        if "preset_group" in field.metadata
    }
    consumed: set[str] = set()
    if base is None:
        selected: dict[str, Any] = {}
        for key, raw in assignments:
            if "." in key:
                continue
            preset = _top_level_preset(key, raw, hints, preset_groups)
            if preset is _MISSING:
                continue
            selected[key] = preset
            consumed.add(key)
        missing = [
            field.name
            for field in fields
            if field.init
            and field.default is _MISSING
            and field.default_factory is _MISSING
            and field.name not in selected
        ]
        if missing:
            details = []
            for name in missing:
                options = cs.names(preset_groups.get(name, name))
                if name in ("task", "algo") or options:
                    options = [*options, *(f"+exp={item}" for item in cs.names("exp"))]
                if options:
                    details.append(f"{name} (choose from {', '.join(options)})")
                else:
                    details.append(name)
            raise ValueError(f"Missing config values: {'; '.join(details)}")
        config = config_cls(**selected)
    else:
        config = _adopt_experiment(config_cls, base)
        for key, raw in assignments:
            if "." in key:
                continue
            preset = _top_level_preset(key, raw, hints, preset_groups)
            if preset is _MISSING:
                continue
            config = dataclasses.replace(config, **{key: preset})
            consumed.add(key)
    for key, raw in sorted(assignments, key=lambda item: item[0].count(".")):
        if key in consumed:
            continue
        parts = key.split(".")
        if len(parts) > 1:
            for index in range(len(parts)):
                group = ".".join(parts[index:])
                if cs.names(group) and isinstance(parse_literal(raw), str):
                    config = _assign(config, parts, raw, selection=cs.get(group, raw))
                    consumed.add(key)
                    break
    for key, value in (defaults or {}).items():
        if key in consumed:
            continue
        config = _assign(
            config, key.split("."), "", selection=copy.deepcopy(value), skip_none=True
        )
    for key, raw in sorted(assignments, key=lambda item: item[0].count(".")):
        if key in consumed:
            continue
        config = _assign(config, key.split("."), raw)
    return config


def _take_experiment(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    selected = None
    tokens: list[str] = []
    for token in argv:
        if token.startswith("+exp="):
            name = token.split("=", 1)[1]
            if not name:
                raise ValueError("Expected +exp=name")
            if selected is not None:
                raise ValueError("Only one +exp= selection is allowed")
            selected = name
            continue
        if token == "+exp" or token.startswith("+exp"):
            raise ValueError("Expected +exp=name")
        if token.startswith("exp="):
            raise ValueError("Use +exp=name to select an experiment preset")
        tokens.append(token)
    return selected, tokens


def _top_level_preset(
    key: str, raw: str, hints: Mapping[str, Any], preset_groups: Mapping[str, str]
) -> Any:
    hint = hints.get(key)
    if key in preset_groups:
        return coerce(cs.get(preset_groups[key], raw), hint)
    options = (hint,)
    if get_origin(hint) in (Union, types.UnionType):
        options = get_args(hint)
    candidates = tuple(option for option in options if dataclasses.is_dataclass(option))
    if candidates and cs.names(key) and isinstance(parse_literal(raw), str):
        preset = cs.get(key, raw)
        if not isinstance(preset, candidates):
            raise TypeError(f"Preset {key}={raw} is incompatible with {hint}")
        return preset
    return _MISSING


def _adopt_experiment(config_cls: type, experiment: Any) -> Any:
    if not dataclasses.is_dataclass(experiment) or isinstance(experiment, type):
        raise TypeError(
            f"Experiment must be a dataclass instance, got {type(experiment).__name__}"
        )
    if isinstance(experiment, config_cls):
        return copy.deepcopy(experiment)
    fields = {field.name: field for field in dataclasses.fields(config_cls)}
    task_field = fields.get("task")
    optional_task = task_field is not None and (
        task_field.default is not _MISSING or task_field.default_factory is not _MISSING
    )
    if (
        optional_task
        and "algo" in fields
        and hasattr(experiment, "task")
        and hasattr(experiment, "algo")
    ):
        return config_cls(
            task=copy.deepcopy(experiment.task),
            algo=copy.deepcopy(experiment.algo),
        )
    raise TypeError(
        f"Experiment {type(experiment).__name__} is incompatible with {config_cls.__name__}"
    )


def main(
    config_cls: type, *, defaults: Mapping[str, Any] | None = None,
    base: Callable[[type, Sequence[str]], Any | None] | None = None,
) -> Callable:
    """Call ``fn(config)`` after resolving CLI overrides.

    ``defaults={"task.num_envs": 4}`` applies after preset selection and before
    explicit field overrides. Absent optional configs are left absent.
    ``base(config_cls, overrides)`` may return a config that replaces the
    command's own defaults, such as the one saved in a checkpoint.
    ``config_out=path`` is removed from the overrides and, when present, the
    resolved dataclass is written there as tagged JSON.
    """

    def decorate(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(argv: Sequence[str] | None  =  None) -> Any:
            tokens = list(sys.argv[1:] if argv is None else argv)
            config_out = None
            overrides = []
            for token in tokens:
                if token.startswith("config_out="):
                    config_out = token.split("=", 1)[1]
                else:
                    overrides.append(token)
            try:
                config = resolve(
                    config_cls, overrides, defaults=defaults,
                    base=None if base is None else base(config_cls, overrides),
                )
            except (KeyError, TypeError, ValueError) as error:
                message = error.args[0] if isinstance(error, KeyError) else str(error)
                raise ConfigError(message) from error
            if config_out:
                save_config(config_out, config)
            return fn(config)

        return wrapper

    return decorate


def _assign(
    obj: Any, parts: list[str], raw: str, *,
    selection: Any = _MISSING, skip_none: bool = False,
) -> Any:
    if obj is None and skip_none:
        return None
    head, *rest = parts
    if isinstance(obj, dict):
        if head not in obj:
            raise KeyError(f"Unknown config key {head!r}")
        updated = dict(obj)
        updated[head] = (
            _assign(obj[head], rest, raw, selection=selection, skip_none=skip_none)
            if rest
            else (
                selection if selection is not _MISSING else _parse_like(obj[head], raw)
            )
        )
        return updated
    if not dataclasses.is_dataclass(obj):
        raise KeyError(f"Cannot override {head!r} on {type(obj).__name__}")
    hints = get_type_hints(type(obj))
    field = next((field for field in dataclasses.fields(obj) if field.name == head), None)
    if head not in hints or field is None or not field.init or field.metadata.get("runtime"):
        raise KeyError(f"{type(obj).__name__} has no field {head!r}")
    if rest:
        current = getattr(obj, head)
        if len(rest) == 1 and "item_preset_group" in field.metadata and selection is _MISSING:
            group = field.metadata["item_preset_group"]
            item = cs.get(group, raw)
            item_type = get_args(hints[head])[1]
            if get_origin(item_type) is Callable:
                if not callable(item):
                    raise TypeError(f"Preset {group}/{raw} must be callable")
            else:
                item = coerce(item, item_type)
            return dataclasses.replace(obj, **{head: {**current, rest[0]: item}})
        if field.metadata.get("named_pairs"):
            current = dict(current)
        return dataclasses.replace(
            obj, **{head: _assign(
                current, rest, raw, selection=selection, skip_none=skip_none
            )}
        )
    value = selection if selection is not _MISSING else parse_literal(raw)
    return dataclasses.replace(obj, **{head: coerce(value, hints[head])})


def _parse_like(existing: Any, raw: str) -> Any:
    value = parse_literal(raw)
    if isinstance(existing, tuple) and isinstance(value, list):
        return tuple(value)
    return value


def coerce(value: Any, hint: Any) -> Any:
    if hint is Any:
        return value
    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        for option in get_args(hint):
            try:
                return coerce(value, option)
            except (TypeError, ValueError):
                continue
        raise TypeError(f"Cannot coerce {value!r} to {hint}")
    if origin is Literal:
        allowed = get_args(hint)
        if value in allowed:
            return value
        raise TypeError(f"Expected one of {allowed} for {hint}, got {value!r}")
    if (
        hint is float
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        return float(value)
    if hint is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if hint is bool and isinstance(value, bool):
        return value
    if hint is str and isinstance(value, str):
        return value
    if hint is slice and isinstance(value, slice):
        return value
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"Expected a sequence for {hint}, got {value!r}")
        args = get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(coerce(item, args[0]) for item in value)
        if args and len(args) == len(value):
            return tuple(
                coerce(item, arg) for item, arg in zip(value, args, strict=True)
            )
        if not args:
            return tuple(value)
        raise TypeError(f"Expected {len(args)} items for {hint}, got {len(value)}")
    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"Expected a list for {hint}, got {value!r}")
        (item_type,) = get_args(hint) or (Any,)
        return [coerce(item, item_type) for item in value]
    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"Expected a dict for {hint}, got {value!r}")
        key_type, value_type = get_args(hint) or (Any, Any)
        return {
            coerce(key, key_type): coerce(item, value_type)
            for key, item in value.items()
        }
    if isinstance(value, hint):
        return value
    raise TypeError(f"Cannot coerce {value!r} to {hint}")


def parse_literal(text: str) -> Any:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return json.loads(text)
    if text.startswith("slice(") and text.endswith(")"):
        args = [_slice_bound(part) for part in _split_args(text[len("slice(") : -1])]
        return slice(*args)
    if text.startswith("[") and text.endswith("]"):
        return [parse_literal(part) for part in _split_args(text[1:-1])]
    if text.startswith("(") and text.endswith(")"):
        return tuple(parse_literal(part) for part in _split_args(text[1:-1]))
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("none", "null"):
        return None
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text.lstrip("+-").isdigit():
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def _slice_bound(text: str) -> int | None:
    value = parse_literal(text)
    if value is None or isinstance(value, int):
        return value
    raise ValueError(f"Slice bounds must be integers, got {text!r}")


def _split_assignment(token: str) -> tuple[str, str]:
    if "=" not in token:
        raise ValueError(f"Expected key=value, got {token!r}")
    key, raw = token.split("=", 1)
    if not key:
        raise ValueError(f"Expected key=value, got {token!r}")
    return key, raw


def _split_args(text: str) -> list[str]:
    if not text.strip():
        return []
    parts: list[str] = []
    start = 0
    depth = 0
    quote = ""
    for index, char in enumerate(text):
        if quote:
            if char == quote:
                quote = ""
            continue
        if char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def _qualname(value: Any) -> str:
    return f"{value.__module__}.{value.__qualname__}"


def _import(path: str) -> Any:
    parts = path.split(".")
    for index in range(len(parts) - 1, 0, -1):
        try:
            module = importlib.import_module(".".join(parts[:index]))
        except ModuleNotFoundError:
            continue
        obj = module
        for name in parts[index:]:
            obj = getattr(obj, name)
        return obj
    raise ImportError(f"Cannot import {path}")
