"""The reward for GRPO: scores one model reply by how far its program gets."""

# Run with: uv run python -m d2b.models.reward outputs/finetuned_full_checkpoint-900.jsonl \
#   --pairs data/processed/pairs_validation.jsonl

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq

from d2b.data.verify import run_program
from d2b.eval.geometry import align_centres, iou, to_shape
from d2b.eval.sandbox import run_untrusted
from d2b.eval.taxonomy import SIZE_TOLERANCE, measure, size_errors
from d2b.models.prompt import extract_program

# The most each rung of the ladder can add. Together they come to 1.
FINISHED = 0.1
VALID = 0.1
SIZE = 0.2
SHAPE = 0.6


# Holds what one reply earned on each rung, so each can be logged on its own.
@dataclass(frozen=True)
class Reward:
    finished: float  # the reply closed its code block
    valid: float  # the program ran and built a proper closed solid
    size: float  # the overall width, depth and height match the true part
    shape: float  # the solid overlaps the true part

    # Adds the rungs into the single number the training loop uses.
    @property
    def total(self) -> float:
        return self.finished + self.valid + self.size + self.shape


# Turns what a reply achieved into its reward on each rung.
def combine(finished: bool, valid: bool, sizes_matched: int, overlap: float) -> Reward:
    if not finished:
        return Reward(0.0, 0.0, 0.0, 0.0)
    if not valid:
        return Reward(FINISHED, 0.0, 0.0, 0.0)
    # Each of the three overall sizes that matches earns a third of the size rung.
    return Reward(FINISHED, VALID, SIZE * sizes_matched / 3, SHAPE * overlap)


# Scores one reply against the true solid by running its program and measuring the result.
def score_reply(reply: str, reference: cq.Shape) -> Reward:
    program = extract_program(reply)
    # A reply that ran out of room never closes its code block, so it has no program.
    if program is None:
        return combine(False, False, 0, 0.0)
    outcome = run_untrusted(program)
    # Code the sandbox refuses as unsafe earns nothing; a plain syntax error is an ordinary crash.
    if outcome.status == "rejected" and not outcome.detail.startswith("syntax error"):
        return combine(False, False, 0, 0.0)
    if outcome.status != "ok":
        return combine(True, False, 0, 0.0)
    shape = to_shape(outcome.shape)
    if not (shape.isValid() and shape.Volume() > 0.0):
        return combine(True, False, 0, 0.0)
    errors = size_errors(measure(shape), measure(reference))
    matched = sum(error <= SIZE_TOLERANCE for error in errors)
    # Position is not graded, so the solid is slid onto the true part before measuring overlap.
    return combine(True, True, matched, iou(align_centres(shape, reference), reference))


# Scores one saved reply against the solid its label program builds.
def score_task(task: tuple[str, str]) -> Reward:
    reply, label_program = task
    # The label program is our own verified code, so its solid stands in for the true part.
    return score_reply(reply, to_shape(run_program(label_program)))


# Prints the average earned on each rung over a set of rewards.
def print_summary(rewards: list[Reward]) -> None:
    count = len(rewards)
    print(f"replies scored: {count}")
    print(f"mean reward:    {sum(r.total for r in rewards) / count:.3f}")
    for rung, most in (("finished", FINISHED), ("valid", VALID), ("size", SIZE), ("shape", SHAPE)):
        mean = sum(getattr(r, rung) for r in rewards) / count
        print(f"  {rung:<9} {mean:.3f} of {most}")


# Command-line entry point: score every reply in a saved file and print the averages.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replies", type=Path)
    parser.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()

    labels = {p["name"]: p["program"] for p in map(json.loads, args.pairs.read_text().splitlines())}
    replies = [json.loads(line) for line in args.replies.read_text().splitlines()]
    tasks = [(r["reply"], labels[r["name"]]) for r in replies]
    # Running programs is slow, so the replies are spread over the processor's cores, leaving two.
    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        print_summary(pool.map(score_task, tasks))


if __name__ == "__main__":
    main()
