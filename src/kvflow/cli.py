"""Run a repeatable KV-cache workload from JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cache import PagedKVCache


def run_workload(path: Path) -> list[dict[str, object]]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    cache = PagedKVCache(spec["total_blocks"], spec["block_size"])
    timeline: list[dict[str, object]] = []
    for index, operation in enumerate(spec["operations"], start=1):
        action = operation["action"]
        sequence_id = operation["sequence_id"]
        if action == "add":
            cache.add_sequence(
                sequence_id,
                operation.get("tokens", []),
                share_prefix_with=operation.get("share_prefix_with"),
                auto_share_prefix=operation.get("auto_share_prefix", False),
            )
        elif action == "append":
            cache.append_tokens(sequence_id, operation.get("tokens", []))
        elif action == "remove":
            cache.remove_sequence(sequence_id)
        else:
            raise ValueError(f"unsupported action: {action}")
        timeline.append({"step": index, "action": action, **cache.stats().to_dict()})
    return timeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    timeline = run_workload(args.workload)
    if args.json:
        print(json.dumps(timeline, indent=2))
        return
    columns = (
        "step",
        "action",
        "used_blocks",
        "free_blocks",
        "logical_tokens",
        "stored_tokens",
        "sharing_saved_tokens",
        "shared_blocks",
        "internal_fragmentation_tokens",
    )
    print("  ".join(columns))
    for row in timeline:
        print("  ".join(str(row[column]) for column in columns))


if __name__ == "__main__":
    main()
