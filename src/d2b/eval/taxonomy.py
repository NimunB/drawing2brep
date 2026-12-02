"""Sort a model's graded replies into kinds of failure."""

# Run with: uv run python -m d2b.eval.taxonomy outputs/finetuned_full_checkpoint-900_test.jsonl

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from collections import Counter
from pathlib import Path

import cadquery as cq

from d2b.data.verify import run_program
from d2b.eval.geometry import load_step, to_shape
from d2b.eval.run import CLOSE_IOU, DEFAULT_PAIRS, DEFAULT_ROOT
from d2b.eval.sandbox import run_untrusted
from d2b.models.prompt import extract_program

# An overall width, depth or height counts as wrong when it is off by more than this fraction.
SIZE_TOLERANCE = 0.05

# The kinds, in the order they are checked and printed.
KINDS = {
    "correct": "Close to the true part",
    "unfinished": "Reply reached the length limit before finishing",
    "no_program": "Reply finished but had no code block",
    "error": "Program stopped with an error",
    "invalid": "Solid was not a proper closed solid",
    "wrong_size": "Overall size is wrong on at least one axis",
    "wrong_bodies": "Right size, wrong number of separate bodies",
    "missing_features": "Right size, fewer faces than the true part",
    "extra_features": "Right size, more faces than the true part",
    "wrong_inner_sizes": "Right size and face count, features the wrong size or place",
}


# Measures the things about a solid that the kinds are decided from.
def measure(shape: cq.Shape) -> dict:
    # The smallest box that encloses the solid gives its overall width, depth and height.
    box = shape.BoundingBox()
    return {
        "sizes": [box.xlen, box.ylen, box.zlen],
        "faces": len(shape.Faces()),
        "bodies": len(shape.Solids()),
    }


# Gives the relative error of each overall size (x, y, z) against the true part.
def size_errors(candidate: dict, truth: dict) -> list[float]:
    return [abs(a - b) / b for a, b in zip(candidate["sizes"], truth["sizes"], strict=True)]


# Counts the build steps in a program written in the label style, one "# Step" comment each.
def count_steps(program: str) -> int:
    return program.count("# Step ")


# Says whether a reply wrote fewer, the same or more build steps than the part needs.
def step_balance(record: dict) -> str:
    if record["steps_written"] < record["steps"]:
        return "fewer"
    return "same" if record["steps_written"] == record["steps"] else "more"


# Decides the kind of one reply from its grade and the measurements of the three solids.
def classify(graded: dict, cut_off: bool, candidate: dict, truth: dict, label: dict) -> str:
    # The checks run in a fixed order, and the first one that applies decides the kind.
    if graded["status"] == "no_program":
        # A reply with no code block either ran out of room or never wrote one.
        return "unfinished" if cut_off else "no_program"
    if graded["status"] != "ok":
        # Any other status means the program did not run to the end, or its solid is not closed.
        return "invalid" if graded["status"] == "invalid" else "error"
    if graded["iou_aligned"] > CLOSE_IOU:
        return "correct"
    # From here on a solid was built and it is not close to the true part.
    if max(size_errors(candidate, truth)) > SIZE_TOLERANCE:
        return "wrong_size"
    # The overall size is right, so what is wrong is inside it.
    if candidate["bodies"] != truth["bodies"]:
        return "wrong_bodies"
    # Face counts depend on how a solid was built, so they are compared with the label's solid.
    if candidate["faces"] < label["faces"]:
        return "missing_features"
    if candidate["faces"] > label["faces"]:
        return "extra_features"
    return "wrong_inner_sizes"


# Sorts one reply: builds the solids it needs to measure, then classifies it.
def sort_task(task: tuple[dict, dict, str, Path]) -> dict:
    reply, graded, label_program, root = task
    record = {"name": reply["name"], "steps": graded["steps"]}
    record["steps_written"] = count_steps(reply["reply"])
    # Replies that built no solid have nothing to measure, and classify does not need it.
    candidate = truth = label = {}
    if graded["status"] == "ok":
        # The model's program is untrusted, so it runs in the sandbox, as it did when graded.
        candidate = measure(to_shape(run_untrusted(extract_program(reply["reply"])).shape))
        truth = measure(load_step(root / "reconstruction" / f"{reply['name']}.step"))
        # The label program's solid is built too, for the face-count comparison.
        label = measure(to_shape(run_program(label_program)))
        record["size_errors"] = size_errors(candidate, truth)
    return record | {"kind": classify(graded, reply.get("cut_off", False), candidate, truth, label)}


# Prints how many replies fall into each kind, in total and for parts of each complexity.
def print_table(records: list[dict]) -> None:
    total = len(records)
    counts = Counter(r["kind"] for r in records)
    print(f"\n{'kind':<20}{'replies':>8}{'share':>8}{'1 step':>8}{'2 steps':>8}{'3+':>6}")
    for kind in KINDS:
        if not counts[kind]:
            continue
        rows = [r for r in records if r["kind"] == kind]
        # Parts are grouped as 1 step, 2 steps, or 3 and more.
        by_steps = [sum(min(r["steps"], 3) == n for r in rows) for n in (1, 2, 3)]
        cells = "".join(f"{n:>{w}}" for n, w in zip(by_steps, (8, 8, 6), strict=True))
        print(f"{kind:<20}{counts[kind]:>8}{counts[kind] / total:>8.1%}{cells}")
    wrong_size = [r for r in records if r["kind"] == "wrong_size"]
    if wrong_size:
        # For each wrong-size part, count how many of its three sizes are wrong.
        axes = Counter(sum(e > SIZE_TOLERANCE for e in r["size_errors"]) for r in wrong_size)
        print(f"\nwrong_size, by number of wrong axes: {dict(sorted(axes.items()))}")
    # Step counts only mean something for replies written in the label style.
    if any(r["steps_written"] for r in records):
        print("\nsteps written against steps needed:")
        for title, rows in (
            ("correct", [r for r in records if r["kind"] == "correct"]),
            ("failed", [r for r in records if r["kind"] != "correct"]),
        ):
            balance = Counter(step_balance(r) for r in rows)
            summary = ", ".join(f"{name} {balance[name]}" for name in ("fewer", "same", "more"))
            print(f"  {title:<8} {summary}")


# Command-line entry point: sort every reply in a graded file and save the kinds.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replies", type=Path)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()

    # The grades come from d2b.eval.run, which writes them next to the replies file.
    graded_path = args.replies.with_name(f"{args.replies.stem}_graded.jsonl")
    graded = {r["name"]: r for r in map(json.loads, graded_path.read_text().splitlines())}
    labels = {p["name"]: p["program"] for p in map(json.loads, args.pairs.read_text().splitlines())}
    replies = [json.loads(line) for line in args.replies.read_text().splitlines()]
    tasks = [(r, graded[r["name"]], labels[r["name"]], args.root) for r in replies]
    # Building solids is slow, so the replies are spread over the processor's cores, leaving two.
    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        records = pool.map(sort_task, tasks)

    print_table(records)
    out = args.replies.with_name(f"{args.replies.stem}_taxonomy.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(f"\nkinds saved to {out}")


if __name__ == "__main__":
    main()
