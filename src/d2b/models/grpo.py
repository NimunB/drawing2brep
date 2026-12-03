"""Train the fine-tuned model with GRPO: reward the shape its programs build, not their text."""

# Run on the GPU machine with: uv run --extra gpu python -m d2b.models.grpo --run-name first \
#   --adapter outputs/finetune/full/checkpoint-900

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import time
from pathlib import Path

from PIL import Image

from d2b.models.baselines import SUBSET_SEED
from d2b.models.finetune import (
    IGNORE,
    MAX_ANSWER_TOKENS,
    SEED,
    VALIDATION_COUNT,
    answer_lengths,
    keep_short,
    learning_rate_scale,
    set_memory_saving,
    split_validation,
)
from d2b.models.qwen import DEFAULT_MODEL, batches, build_messages, pick_device
from d2b.models.reward import Reward, score_task

DEFAULT_TRAIN_PAIRS = Path("data/processed/pairs_train.jsonl")
DEFAULT_OUT = Path("outputs/grpo")

# The names of the four marks a reward is made of, in the order they are logged.
MARKS = ("finished", "valid", "size", "shape")


# Counts the build steps in a label program, one "# Step" comment each.
def count_steps(program: str) -> int:
    return program.count("# Step ")


# Compares each reward with the average of its group; above average is positive.
def advantages(rewards: list[float]) -> list[float]:
    mean = sum(rewards) / len(rewards)
    return [reward - mean for reward in rewards]


# Orders drawings for training so that parts with 1, 2 and 3 or more steps come up equally often.
def balanced_schedule(pairs: list[dict], count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    buckets: dict[int, list[dict]] = {}
    for pair in sorted(pairs, key=lambda pair: pair["name"]):
        buckets.setdefault(min(count_steps(pair["program"]), 3), []).append(pair)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    schedule, turn = [], 0
    keys = sorted(buckets)
    while len(schedule) < count:
        bucket = buckets[keys[turn % len(keys)]]
        # A bucket that runs out starts again from its beginning.
        schedule.append(bucket[(turn // len(keys)) % len(bucket)])
        turn += 1
    return schedule


# Picks the held-back drawings used for progress checks, in the order phase 5 scored them.
def check_drawings(validation_pairs: list[dict], count: int) -> list[dict]:
    ordered = validation_pairs[:]
    # The same fixed shuffle the Qwen script uses, so earlier replies cover the same drawings.
    random.Random(SUBSET_SEED).shuffle(ordered)
    return ordered[:count]


# Cuts a sampled reply off after its first end-of-reply token; says whether it had one.
def trim_reply(tokens: list[int], end_tokens: set[int]) -> tuple[list[int], bool]:
    for position, token in enumerate(tokens):
        if token in end_tokens:
            return tokens[: position + 1], True
    return tokens, False


# Averages each mark, and the total, over a set of rewards.
def mean_marks(rewards: list[Reward]) -> dict[str, float]:
    count = len(rewards)
    summary = {mark: sum(getattr(r, mark) for r in rewards) / count for mark in MARKS}
    return summary | {"reward": sum(r.total for r in rewards) / count}


# Says what share of groups gave no signal because every program in them scored the same.
def tied_share(groups: list[list[float]]) -> float:
    return sum(max(group) - min(group) < 1e-9 for group in groups) / len(groups)


# Says why training should stop early, or None: the last two checks are both clearly worse.
def stop_reason(first: dict, checks: list[dict], reward_drop: float, valid_drop: float):
    if len(checks) < 2:
        return None
    # One bad check can be noise from a small set of drawings, so two in a row are needed.
    for mark, drop in (("reward", reward_drop), ("valid", valid_drop)):
        if all(check[mark] < first[mark] - drop for check in checks[-2:]):
            return f"{mark} was more than {drop} below its starting value at two checks in a row"
    return None


# Loads the model with the fine-tuned LoRA weights attached and ready to be trained further.
def load_for_grpo(model_id: str, device: str, adapter: Path):
    # These libraries are only installed on the GPU machine, so they are imported here.
    import torch
    from peft import PeftModel

    from d2b.models.qwen import load_model

    model, processor = load_model(model_id, device)
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    # The frozen weights stay half-size; the few trained ones are full-size for accurate updates.
    for parameter in trainable:
        parameter.data = parameter.data.to(torch.float32)
    print(f"trainable weights: {sum(p.numel() for p in trainable):,} in {len(trainable)} tensors")
    return model, processor


# Turns one drawing and the instructions into the tensors the model reads before it replies.
def encode_prompt(processor, image: Image.Image, device: str, copies: int = 1):
    text = processor.apply_chat_template(
        build_messages(), tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text] * copies, images=[image] * copies, return_tensors="pt")
    return inputs.to(device)


# Lets the model write several programs for one drawing; returns each reply's tokens.
def sample_group(model, processor, image, device: str, size: int, limit: int, temperature: float):
    import torch

    inputs = encode_prompt(processor, image, device, copies=size)
    with torch.inference_mode():
        # Nothing reshapes the model's own probabilities here, so the loss pushes on what was drawn.
        output = model.generate(
            **inputs,
            max_new_tokens=limit,
            do_sample=True,
            temperature=temperature,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
        )
    new_tokens = output[:, inputs["input_ids"].shape[1] :].tolist()
    tokenizer = processor.tokenizer
    end_tokens = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    return [trim_reply(tokens, end_tokens)[0] for tokens in new_tokens]


# Lets the model write its single most likely program for each drawing in a batch.
def write_greedy(model, processor, images: list, device: str, limit: int) -> list[str]:
    import torch

    text = processor.apply_chat_template(
        build_messages(), tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text] * len(images), images=images, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=limit, do_sample=False)
    new_tokens = output[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)


# Measures how surprised the model is by one of its own replies: the loss before weighting.
def reply_loss(model, processor, image, reply_tokens: list[int], device: str):
    import torch

    inputs = encode_prompt(processor, image, device)
    reply = torch.tensor([reply_tokens], device=device)
    prompt_length = inputs["input_ids"].shape[1]
    inputs["input_ids"] = torch.cat([inputs["input_ids"], reply], dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    # The processor marks each prompt token as text or image; the reply's tokens are all text.
    if "mm_token_type_ids" in inputs:
        text_marks = torch.zeros_like(reply)
        inputs["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], text_marks], dim=1)
    # Only the reply's tokens are targets; the instructions and the drawing are context.
    labels = inputs["input_ids"].clone()
    labels[:, :prompt_length] = IGNORE
    set_memory_saving(model, inputs["input_ids"].numel())
    # Half-size arithmetic on the GPU, which is faster and is what the frozen weights use.
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        return model(**inputs, labels=labels).loss


# Scores the model on held-back drawings with randomness off; returns the mean of each mark.
def check_progress(model, processor, pairs, image_root, device, limit: int, pool) -> dict:
    model.eval()
    replies = []
    for batch in batches(pairs, 8):
        images = [Image.open(image_root / pair["image"]).convert("RGB") for pair in batch]
        replies += write_greedy(model, processor, images, device, limit)
    model.train()
    tasks = [(reply, pair["program"]) for reply, pair in zip(replies, pairs, strict=True)]
    return mean_marks(pool.map(score_task, tasks))


# Trains with GRPO: write programs, score them, and push the model toward the better ones.
def train(model, processor, schedule, validation_pairs, args, run_dir: Path, pool) -> None:
    import torch

    device = pick_device()
    image_root = args.pairs.parent
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=args.learning_rate, weight_decay=0.0)
    warmup = max(1, int(args.rounds * args.warmup))
    started = time.time()
    # The model is scored once before any training, so later checks have a starting line.
    first = check_progress(
        model, processor, validation_pairs, image_root, device, args.max_new_tokens, pool
    )
    best = {"reward": first["reward"], "round": 0}
    checks: list[dict] = []
    with (run_dir / "log.jsonl").open("a") as handle:
        handle.write(json.dumps({"round": 0, "validation": first}) + "\n")
    print(json.dumps({"round": 0, "validation": first}))

    for round_number, drawings in enumerate(batches(schedule, args.drawings_per_round), 1):
        # Move 2: the model writes a group of programs for each drawing, with randomness on.
        clock = time.time()
        model.eval()
        samples = []
        for pair in drawings:
            image = Image.open(image_root / pair["image"]).convert("RGB")
            group = sample_group(
                model,
                processor,
                image,
                device,
                args.group_size,
                args.max_new_tokens,
                args.temperature,
            )
            samples += [(pair, image, tokens) for tokens in group]
        model.train()

        seconds = {"writing": time.time() - clock}
        clock = time.time()

        # Move 3: every program is run and scored, on the processor's cores.
        texts = [processor.decode(tokens, skip_special_tokens=True) for _, _, tokens in samples]
        tasks = [(text, pair["program"]) for text, (pair, _, _) in zip(texts, samples, strict=True)]
        rewards = pool.map(score_task, tasks)

        seconds["scoring"] = time.time() - clock
        clock = time.time()

        # Move 4: each program is compared with the others written for the same drawing.
        groups = batches([reward.total for reward in rewards], args.group_size)
        weights_per_sample = [advantage for group in groups for advantage in advantages(group)]

        # Move 5: the model is pushed toward programs that beat their group, away from the rest.
        for scale in optimizer.param_groups:
            scale["lr"] = args.learning_rate * learning_rate_scale(
                round_number - 1, args.rounds, warmup
            )
        for (_, image, tokens), advantage in zip(samples, weights_per_sample, strict=True):
            # A program that scored exactly its group's average teaches nothing, so it is skipped.
            if abs(advantage) < 1e-9:
                continue
            loss = reply_loss(model, processor, image, tokens, device)
            # Lowering this loss raises the reply's probability when the advantage is positive.
            (advantage * loss / len(samples)).backward()
        # Very large gradients are scaled down, so one odd round cannot wreck the weights.
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        seconds["learning"] = time.time() - clock
        record = {"round": round_number, "minutes": (time.time() - started) / 60.0}
        # How long each move took, to see where a round's time goes.
        record["seconds"] = {move: round(value, 1) for move, value in seconds.items()}
        record |= mean_marks(rewards)
        record["tied_groups"] = tied_share(groups)
        record["mean_tokens"] = sum(len(tokens) for _, _, tokens in samples) / len(samples)
        # Every sampled program is kept with its marks, to study later what the model tried.
        with (run_dir / "rollouts.jsonl").open("a") as handle:
            for text, (pair, _, _), reward in zip(texts, samples, rewards, strict=True):
                marks = {mark: getattr(reward, mark) for mark in MARKS}
                row = {"round": round_number, "name": pair["name"], "reply": text} | marks
                handle.write(json.dumps(row) + "\n")

        if round_number % args.check_every == 0 or round_number == args.rounds:
            check = check_progress(
                model, processor, validation_pairs, image_root, device, args.max_new_tokens, pool
            )
            record["validation"] = check
            checks.append(check)
            # Remember which checkpoint scored highest on the held-back drawings so far.
            if check["reward"] > best["reward"]:
                best = {"reward": check["reward"], "round": round_number}
                (run_dir / "best.json").write_text(json.dumps(best))
            # Only the small LoRA weights are saved, not the whole model.
            model.save_pretrained(run_dir / f"checkpoint-{round_number}")
        with (run_dir / "log.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record))
        # Training that is making the model worse is ended here, with nobody watching.
        reason = stop_reason(first, checks, args.stop_reward_drop, args.stop_valid_drop)
        if reason:
            with (run_dir / "log.jsonl").open("a") as handle:
                handle.write(json.dumps({"round": round_number, "stopped": reason}) + "\n")
            print(f"stopped early: {reason}")
            break
        if round_number >= args.rounds:
            break
    print(f"finished; highest validation reward: {best}")


# Command-line entry point: read the pairs, load the fine-tuned model and train it with GRPO.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_TRAIN_PAIRS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rounds", type=int, default=290)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--drawings-per-round", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--check-every", type=int, default=25)
    parser.add_argument("--check-count", type=int, default=50)
    parser.add_argument("--stop-reward-drop", type=float, default=0.03)
    parser.add_argument("--stop-valid-drop", type=float, default=0.02)
    parser.add_argument("--validation-count", type=int, default=VALIDATION_COUNT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    run_dir = args.out / args.run_name
    if (run_dir / "log.jsonl").exists():
        raise SystemExit(f"{run_dir} already holds a run; choose another --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)
    # The settings are saved beside the results, so the run can be repeated.
    settings = {key: str(value) for key, value in vars(args).items()}
    (run_dir / "settings.json").write_text(json.dumps(settings, indent=2))

    # The scoring processes are started before the model is loaded, while this one is still small.
    pool = multiprocessing.Pool(max(1, (os.cpu_count() or 2) - 2))

    pairs = [json.loads(line) for line in args.pairs.read_text().splitlines()]
    # The same split as the fine-tune, so the validation drawings were never trained on.
    train_pairs, validation_pairs = split_validation(pairs, args.validation_count, args.seed)

    device = pick_device()
    print(f"loading {args.model} with {args.adapter} on {device} ...")
    model, processor = load_for_grpo(args.model, device, args.adapter)

    # A part whose correct program cannot fit in a reply could never earn a reward.
    limit = min(args.max_new_tokens, MAX_ANSWER_TOKENS)
    train_pairs = keep_short(train_pairs, answer_lengths(processor, train_pairs), limit)
    validation_pairs = check_drawings(validation_pairs, args.check_count)
    print(f"drawings to train on: {len(train_pairs)}, to check on: {len(validation_pairs)}")

    schedule = balanced_schedule(train_pairs, args.rounds * args.drawings_per_round, args.seed)
    train(model, processor, schedule, validation_pairs, args, run_dir, pool)
    pool.close()
    print(f"checkpoints, log and rollouts saved to {run_dir}")


if __name__ == "__main__":
    main()
