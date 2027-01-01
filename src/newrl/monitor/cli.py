"""Command-line entry for the NewRL monitor."""

from __future__ import annotations

import argparse
import errno
import json
import sys

from newrl.monitor.catalog import add_campaign_note, find_run_directory, load_catalog, upsert_campaign
from newrl.monitor.health import list_runs, run_detail
from newrl.monitor.lifecycle import bind_error_message, existing_monitor, stop_monitor
from newrl.monitor.server import MonitorServer
from newrl.monitor.storage import delete_run, storage_summary
from newrl.monitor.store import RunStore


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="newrl monitor")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Serve the dashboard on localhost")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    listing = commands.add_parser("list", help="List discovered runs")
    listing.add_argument("--json", action="store_true")
    listing.add_argument("--campaign")
    listing.add_argument("--status")
    show = commands.add_parser("show", help="Show one run")
    show.add_argument("run_id")
    tag = commands.add_parser("tag", help="Replace a run's tags")
    tag.add_argument("run_id")
    tag.add_argument("tags", nargs="+")
    note = commands.add_parser("note", help="Add a note to a run or campaign")
    note.add_argument("target")
    note.add_argument("text")
    note.add_argument("--author", default="agent")
    note.add_argument("--campaign", action="store_true")
    campaign = commands.add_parser("campaign", help="Create or update a campaign")
    campaign.add_argument("campaign_id")
    campaign.add_argument("--title")
    campaign.add_argument("--conclusion")
    assign = commands.add_parser("assign", help="Move a run into a campaign")
    assign.add_argument("run_id")
    assign.add_argument("campaign_id")
    metrics = commands.add_parser("metrics", help="Print a run's metric series")
    metrics.add_argument("run_id")
    metrics.add_argument("--keys", default="learning/return")
    storage = commands.add_parser("storage", help="Show disk usage for monitored runs")
    storage.add_argument("--json", action="store_true")
    delete = commands.add_parser("delete", help="Delete a finished run and its evaluations")
    delete.add_argument("run_id")
    delete.add_argument("--yes", action="store_true", help="Delete without a confirmation prompt")
    args = parser.parse_args(argv)

    if args.command == "serve":
        _serve(args.host, args.port)
        return
    if args.command == "list":
        runs = list_runs()
        if args.campaign:
            runs = [run for run in runs if run.get("campaign") == args.campaign]
        if args.status:
            runs = [run for run in runs if run.get("status") == args.status]
        if args.json:
            json.dump({"runs": runs}, sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            try:
                for run in runs:
                    print(
                        f"{run['run_id']}  {run['status']:8}  {run.get('campaign') or '-':20}  "
                        f"{run.get('task') or '-'}  iter={run.get('iteration')}  {run['name']}"
                    )
            except BrokenPipeError:
                return
        return
    if args.command == "show":
        directory = find_run_directory(args.run_id)
        if directory is None:
            raise SystemExit(f"No run directory for {args.run_id}")
        json.dump(run_detail(directory), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return
    if args.command == "tag":
        store = _store(args.run_id)
        json.dump({"tags": store.set_tags(args.tags)}, sys.stdout)
        sys.stdout.write("\n")
        return
    if args.command == "note":
        if args.campaign:
            json.dump(add_campaign_note(args.target, args.text, author=args.author), sys.stdout)
        else:
            json.dump(_store(args.target).add_note(args.text, author=args.author), sys.stdout)
        sys.stdout.write("\n")
        return
    if args.command == "campaign":
        fields = {}
        if args.title:
            fields["title"] = args.title
        if args.conclusion:
            fields["conclusion"] = args.conclusion
        json.dump(upsert_campaign(args.campaign_id, **fields), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return
    if args.command == "assign":
        store = _store(args.run_id)
        store.set_campaign(args.campaign_id)
        upsert_campaign(args.campaign_id, title=args.campaign_id)
        json.dump(store.read_annotations(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return
    if args.command == "storage":
        payload = storage_summary(refresh=True)
        if args.json:
            json.dump(payload, sys.stdout, indent=2)
            sys.stdout.write("\n")
        else:
            filesystem = payload["filesystem"]
            print(
                f"runs {payload['runs_bytes']} bytes  "
                f"free {filesystem['free_bytes']} / {filesystem['total_bytes']} bytes"
            )
            for run in sorted(payload["runs"], key=lambda item: item["bytes"], reverse=True):
                print(f"{run['run_id']}  {run['bytes']}  {run['directory']}")
        return
    if args.command == "delete":
        directory = find_run_directory(args.run_id)
        if directory is None:
            raise SystemExit(f"No run directory for {args.run_id}")
        if not args.yes:
            answer = input(f"Delete run {args.run_id} and its evaluations? [y/N] ")
            if answer.strip().lower() not in {"y", "yes"}:
                raise SystemExit("Deletion cancelled")
        json.dump(delete_run(directory), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return
    if args.command == "metrics":
        from newrl.monitor.series import extract_series
        store = _store(args.run_id)
        keys = [item for item in args.keys.split(",") if item]
        json.dump(extract_series(store.read_metrics(), keys), sys.stdout)
        sys.stdout.write("\n")
        return
    load_catalog()


def _serve(host: str, port: int) -> None:
    try:
        server = MonitorServer(host, port)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        existing = existing_monitor(host, port)
        if existing is None:
            raise SystemExit(bind_error_message(host, port)) from error
        print(bind_error_message(host, port), flush=True)
        stop_monitor(host, port)
        server = MonitorServer(host, port)
    server.serve_forever()


def _store(run_id: str) -> RunStore:
    directory = find_run_directory(run_id)
    if directory is None:
        raise SystemExit(f"No run directory for {run_id}")
    return RunStore(directory)
