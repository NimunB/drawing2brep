import pytest

from d2b.models.grpo import (
    advantages,
    balanced_schedule,
    check_drawings,
    count_steps,
    mean_marks,
    stop_reason,
    tied_share,
    trim_reply,
)
from d2b.models.reward import Reward


# Makes a pair whose label program has the given number of build steps.
def pair(name: str, steps: int) -> dict:
    return {"name": name, "program": "".join(f"# Step {n}: x\n" for n in range(1, steps + 1))}


# Build steps are counted by their "# Step" comments.
def test_count_steps():
    assert count_steps(pair("a", 3)["program"]) == 3


# Each advantage is the reward minus the average of its group.
def test_advantages_are_relative_to_the_group():
    assert advantages([0.95, 0.70, 0.35, 0.0]) == pytest.approx([0.45, 0.20, -0.15, -0.50])


# The advantages of a group always cancel out.
def test_advantages_sum_to_zero():
    assert sum(advantages([0.1, 0.9, 0.4])) == pytest.approx(0.0)


# A group whose programs all scored the same gives no signal.
def test_tied_group_has_zero_advantages():
    assert advantages([0.3, 0.3, 0.3]) == pytest.approx([0.0, 0.0, 0.0])


# The schedule takes drawings from each step count in turn.
def test_schedule_is_balanced_by_steps():
    pairs = [pair(f"one{n}", 1) for n in range(20)] + [pair("two", 2), pair("many", 5)]
    schedule = balanced_schedule(pairs, 9, seed=0)
    steps = [min(count_steps(p["program"]), 3) for p in schedule]
    assert steps == [1, 2, 3, 1, 2, 3, 1, 2, 3]


# The same seed gives the same schedule, and a small group of drawings is reused.
def test_schedule_repeats_and_reuses():
    pairs = [pair("a", 1), pair("b", 1), pair("c", 2)]
    assert balanced_schedule(pairs, 6, seed=1) == balanced_schedule(pairs, 6, seed=1)
    assert len(balanced_schedule(pairs, 6, seed=1)) == 6


# A reply is cut after its first end token, and that token is kept.
def test_trim_reply_keeps_the_end_token():
    assert trim_reply([5, 6, 99, 0, 0], {99}) == ([5, 6, 99], True)


# A reply with no end token is kept whole and marked as unfinished.
def test_trim_reply_without_end_token():
    assert trim_reply([5, 6, 7], {99}) == ([5, 6, 7], False)


# The mean of each mark and of the total is taken over the rewards.
def test_mean_marks():
    rewards = [Reward(0.1, 0.1, 0.2, 0.6), Reward(0.1, 0.0, 0.0, 0.0)]
    summary = mean_marks(rewards)
    assert summary["valid"] == pytest.approx(0.05)
    assert summary["reward"] == pytest.approx(0.55)


# The share of tied groups counts only groups where every reward is equal.
def test_tied_share():
    assert tied_share([[0.0, 0.0], [0.1, 0.5], [0.2, 0.2], [0.0, 1.0]]) == pytest.approx(0.5)


# The drawings for progress checks are the same ones every time.
def test_check_drawings_are_fixed():
    pairs = [pair(str(n), 1) for n in range(30)]
    assert check_drawings(pairs, 5) == check_drawings(pairs, 5)
    assert len(check_drawings(pairs, 5)) == 5


FIRST = {"reward": 0.58, "valid": 0.078}


# Makes the result of one progress check with the given reward and valid mark.
def check(reward: float, valid: float = 0.078) -> dict:
    return {"reward": reward, "valid": valid}


# One check is never enough to stop, however bad it is.
def test_one_bad_check_does_not_stop():
    assert stop_reason(FIRST, [check(0.1)], 0.03, 0.02) is None


# A bad check followed by a recovery does not stop training.
def test_recovery_does_not_stop():
    assert stop_reason(FIRST, [check(0.50), check(0.57)], 0.03, 0.02) is None


# Two checks in a row with the reward clearly down stop training.
def test_two_low_rewards_stop():
    assert "reward" in stop_reason(FIRST, [check(0.60), check(0.54), check(0.53)], 0.03, 0.02)


# A fall in valid programs stops training even when the reward has held up.
def test_two_low_valid_marks_stop():
    assert "valid" in stop_reason(FIRST, [check(0.58, 0.05), check(0.58, 0.05)], 0.03, 0.02)


# A drop that stays inside the allowed amount does not stop training.
def test_small_drop_is_tolerated():
    assert stop_reason(FIRST, [check(0.56), check(0.56)], 0.03, 0.02) is None
