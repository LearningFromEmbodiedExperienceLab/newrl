"""Command-line entry point for NewRL."""

import argparse
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from newrl.history import record as record_command, recent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="newrl")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description, module, schema in (
        ("train", "Train a policy with the built-in on-policy loop", "train", "TrainConfig"),
        ("play", "Play a policy or inspect a task", "play", "PlayConfig"),
        ("eval", "Score a checkpoint over many worlds and record chosen episodes", "evaluate", "EvalConfig"),
        ("play-attach", "Watch a training run by directory or run ID", "play_attach", "AttachConfig"),
        ("play-timeline", "Play, rewind, and branch a single world", "play_timeline", "TimelinePlayConfig"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--project", metavar="NAME_OR_PATH", help="Use a specific project environment")
        if name == "play-attach":
            command.add_argument("target", metavar="TARGET")
        command.add_argument("overrides", nargs=argparse.REMAINDER, metavar="key=value")
        command.set_defaults(config_command=f"newrl.commands.{module}", config_schema=schema)
    monitor = commands.add_parser("monitor", help="Serve or query the local experiment monitor")
    monitor.add_argument(
        "monitor_args", nargs=argparse.REMAINDER,
        help="serve, list, show, metrics, storage, tag, note, campaign, assign, delete",
    )
    history = commands.add_parser("history", help="List recently run newrl commands")
    history.add_argument("-n", "--limit", type=int, default=20, help="Number of commands to show (default 20)")
    scene = commands.add_parser("scene", help="Manage versioned procedural interiors")
    scenes = scene.add_subparsers(dest="scene_command", required=True)
    scenes.add_parser("list")
    fetch = scenes.add_parser("fetch")
    fetch.add_argument("names", nargs="+", metavar="NAME@VERSION")
    fetch.add_argument("--visual", action="store_true")
    fetch.add_argument("--validation", action="store_true")
    assets = commands.add_parser('assets', help='Manage cached robot assets')
    asset_commands = assets.add_subparsers(dest='assets_command', required=True)
    asset_commands.add_parser("list", help="List registered cooking recipes")
    robots = commands.add_parser("robots", help="Discover registered robot factories")
    robots.add_subparsers(dest="robots_command", required=True).add_parser("list")
    rebuild = asset_commands.add_parser('rebuild', help='Explicitly rebuild cooked robot bundles')
    rebuild.add_argument('names', nargs='+', metavar='ROBOT')
    project = commands.add_parser("project", help="Manage research projects")
    project_commands = project.add_subparsers(dest="project_command", required=True)
    create = project_commands.add_parser("create", help="Scaffold a standalone project")
    create.add_argument("name")
    create.add_argument("--dir", type=Path, help="Parent directory for the new project")
    install = project_commands.add_parser("install", help="Clone a project and install its environment")
    install.add_argument("url", help="HTTPS or SSH Git repository URL")
    install.add_argument("--dir", type=Path, help="Parent directory for the project")
    listing = project_commands.add_parser("list", help="List local project checkouts")
    listing.add_argument("--dir", type=Path, help="Parent directory containing projects")
    update = project_commands.add_parser("update", help="Pull project checkouts")
    selection = update.add_mutually_exclusive_group(required=True)
    selection.add_argument("name", nargs="?", help="Directory name shown by project list")
    selection.add_argument("--all", action="store_true", help="Update all projects in parallel")
    update.add_argument("--dir", type=Path, help="Parent directory containing projects")
    remove = project_commands.add_parser("remove", help="Delete a project checkout and its local data")
    remove.add_argument("name", help="Directory name shown by project list")
    remove.add_argument("--dir", type=Path, help="Parent directory containing projects")
    remove.add_argument("-y", "--yes", action="store_true", help="Confirm deletion without prompting")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Callers that pass argv, such as tests, are not commands the user ran.
    if argv is None and args.command != "history":
        record_command(sys.argv[1:])

    if hasattr(args, "config_command"):
        from newrl.projects import project_environment, run_in_project
        from newrl.utils.config import ConfigError

        if args.command == "play-attach":
            args.overrides.insert(0, args.target)
        try:
            environment = project_environment(args.overrides, args.project)
            if environment is not None:
                return run_in_project(environment, args.command, args.overrides)
        except (OSError, ValueError) as error:
            parser.error(str(error))

        try:
            import_module(args.config_command).main(args.overrides)
        except ConfigError as error:
            parser.error(str(error))
    elif args.command == "monitor":
        from newrl.monitor.cli import main as monitor_main
        monitor_main(args.monitor_args)
    elif args.command == "history":
        if args.limit < 1:
            parser.error("--limit must be positive")
        for entry in recent(args.limit):
            print(f"{entry['time']}  {entry['command']}\n    in {entry['cwd']}")
    elif args.command == "scene":
        from newrl.scenes import CATALOG, fetch

        if args.scene_command == "list":
            print(*CATALOG, sep="\n")
        else:
            try:
                for name in args.names:
                    print(fetch(name, visual=args.visual, validation=args.validation))
            except (ValueError, OSError) as error:
                parser.error(str(error))
    elif args.command in ("assets", "robots"):
        from newrl.assets.cooking import cooked_robot, robot_model_dir
        from newrl.projects import load_projects
        from newrl.utils.config import cs

        load_projects()
        group = "asset" if args.command == "assets" else "robot"
        names = cs.names(group)
        if args.command == "robots" or args.assets_command == "list":
            for name in names:
                print(name)
        else:
            unknown = set(args.names) - set(names)
            if unknown:
                parser.error(f"Unknown robots: {', '.join(sorted(unknown))}. Choose from: {', '.join(names)}")
            for name in dict.fromkeys(args.names):
                print(f"Rebuilt {name}: {cooked_robot(name, robot_model_dir(), rebuild=True)}")
    else:
        from newrl.projects import (
            create_project,
            install_project,
            list_projects,
            refresh_zsh_completion,
            remove_project,
            update_projects,
        )

        try:
            if args.project_command == "create":
                root = create_project(args.name, args.dir)
                print(f"Created project {root}")
                print("See its README for environment setup and training.")
            elif args.project_command == "install":
                root = install_project(args.url, args.dir)
                print(f"Installed project {root}")
                print("Use namespaced task or algo presets with newrl train or newrl play.")
                refresh_zsh_completion(args.dir)
            elif args.project_command == "list":
                roots = list_projects(args.dir)
                for root in roots:
                    print(f"{root.name}\t{root}")
                if not roots:
                    print("No local projects found.")
            elif args.project_command == "update":
                results = update_projects(args.name, args.dir)
                for root, result in results:
                    print(f"{root.name}: {'failed' if result.returncode else 'updated'}")
                    for output in (result.stdout, result.stderr):
                        if output and output.strip():
                            print(output.rstrip())
                if not results:
                    print("No local projects found.")
                if any(not result.returncode for _, result in results):
                    refresh_zsh_completion(args.dir)
                if any(result.returncode for _, result in results):
                    raise SystemExit(1)
            else:
                roots = {root.name: root for root in list_projects(args.dir)}
                if args.name not in roots:
                    raise ValueError("Choose a project name shown by newrl project list")
                if not args.yes:
                    answer = input(
                        f"Delete {roots[args.name]}, including its environment, assets, "
                        "and uncommitted work? [y/N] "
                    )
                    if answer.strip().lower() not in ("y", "yes"):
                        print("Removal cancelled.")
                        return
                print(f"Removed project {remove_project(args.name, args.dir)}")
                refresh_zsh_completion(args.dir)
        except (OSError, ValueError, subprocess.CalledProcessError, EOFError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
