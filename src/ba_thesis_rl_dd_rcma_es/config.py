"""Optional YAML configuration for the existing command-line interfaces."""

import argparse
import sys
from pathlib import Path


RUN_CONFIG_VERSION = 2


def require_current_run_config(config: dict) -> dict:
    if config.get("schema_version") != RUN_CONFIG_VERSION:
        raise ValueError("Incompatible run configuration; start a new training run.")
    return config


def load_yaml_mapping(path) -> dict:
    """Read a YAML mapping, rejecting duplicate or non-string keys."""
    try:
        import yaml
    except ImportError:
        raise ValueError("YAML configuration requires PyYAML (pip install pyyaml).") from None

    # Reject duplicate keys rather than silently using the last value.
    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def construct_mapping(loader, node):
        loader.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node)
            if not isinstance(key, str):
                raise ValueError("YAML configuration keys must be strings.")
            if key in result:
                raise ValueError(f"Duplicate YAML key: {key}")
            result[key] = loader.construct_object(value_node)
        return result

    UniqueKeyLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping,
    )
    try:
        with Path(path).open(encoding="utf-8") as file:
            config = yaml.load(file, Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("The YAML configuration must be a mapping.")
    return config


def parse_config_args(parser: argparse.ArgumentParser, *, argv=None,
                      sections=None, exclusive_groups=()) -> argparse.Namespace:
    """Expand a YAML file into CLI arguments, with explicit CLI values taking precedence."""
    parser.add_argument("--config", type=Path, help="YAML configuration file.")
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument("--config", type=Path)
    config_args, _ = bootstrap.parse_known_args(argv)
    if config_args.config is None:
        return parser.parse_args(argv)

    try:
        config = load_yaml_mapping(config_args.config)
    except (OSError, ValueError) as exc:
        parser.error(f"{config_args.config}: {exc}")

    # Use the existing argparse definitions as the single source of truth.
    options = {action.dest: action for action in parser._actions
               if action.option_strings and action.dest not in ("help", "config")}
    sections = sections or {}
    values = {}
    for key, value in config.items():
        if key in sections:
            if not isinstance(value, dict):
                parser.error(f"YAML section '{key}' must be a mapping.")
            entries = []
            for child, child_value in value.items():
                if child not in sections[key]:
                    parser.error(f"Unknown YAML key: {key}.{child}")
                entries.append((sections[key][child], child_value))
        else:
            entries = [(key, value)]
        for name, entry in entries:
            if name not in options:
                parser.error(f"Unknown YAML key: {name}")
            if name in values:
                parser.error(f"Duplicate configuration value: {name}")
            values[name] = entry

    explicit = set()
    for token in argv:
        if token == "--":
            break
        if token.startswith("--"):
            option = token.split("=", 1)[0]
            # Recognize existing argparse option abbreviations as well.
            matches = [name for name, action in options.items()
                       if any(flag.startswith(option) for flag in action.option_strings)]
            exact = [name for name, action in options.items() if option in action.option_strings]
            if exact:
                explicit.update(exact)
            elif len(matches) == 1:
                explicit.update(matches)

    overridden = set(explicit)
    for group in exclusive_groups:
        if explicit.intersection(group):
            overridden.update(group)

    config_argv = []
    for name, value in values.items():
        if name in overridden or value is None:
            continue
        action = options[name]
        flag = next(flag for flag in action.option_strings if flag.startswith("--"))
        if action.nargs == "+":
            if not isinstance(value, list) or not value or any(
                    type(item) not in (str, int, float) for item in value):
                parser.error(f"YAML key '{name}' must be a nonempty list of scalar values.")
            config_argv.extend([flag, *map(str, value)])
        elif action.nargs == 0:
            if not isinstance(value, bool):
                parser.error(f"YAML key '{name}' must be true or false.")
            if isinstance(action, argparse.BooleanOptionalAction):
                config_argv.append(flag if value else next(
                    opt for opt in action.option_strings if opt.startswith("--no-")))
            elif value:
                config_argv.append(flag)
        else:
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                parser.error(f"YAML key '{name}' must be a scalar value.")
            config_argv.append(f"{flag}={value}")

    return parser.parse_args(config_argv + argv)
