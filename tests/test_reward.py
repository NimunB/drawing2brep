import cadquery as cq
import pytest

from d2b.models.reward import FINISHED, SHAPE, SIZE, VALID, Reward, combine, score_reply

BOX = cq.Workplane("XY").box(2, 3, 4).val()


# Wraps a one-line CadQuery expression as a model reply in the form the prompt asks for.
def reply_for(expression: str) -> str:
    return f"```python\nimport cadquery as cq\nresult = {expression}\n```"


# The four rungs add up to 1, so a perfect reply scores exactly 1.
def test_rungs_sum_to_one():
    assert FINISHED + VALID + SIZE + SHAPE == pytest.approx(1.0)
    assert combine(True, True, 3, 1.0).total == pytest.approx(1.0)


# An unfinished reply earns nothing, whatever else is claimed for it.
def test_unfinished_earns_nothing():
    assert combine(False, True, 3, 1.0) == Reward(0.0, 0.0, 0.0, 0.0)


# A finished reply with no valid solid earns only the first rung.
def test_no_valid_solid_earns_first_rung():
    assert combine(True, False, 3, 1.0).total == pytest.approx(FINISHED)


# Each matching size earns a third of the size rung.
def test_size_rung_is_in_thirds():
    assert combine(True, True, 2, 0.0).size == pytest.approx(SIZE * 2 / 3)


# The shape rung is in proportion to the overlap.
def test_shape_rung_follows_overlap():
    assert combine(True, True, 0, 0.5).shape == pytest.approx(SHAPE * 0.5)


# A program that builds the true part exactly earns the full reward.
def test_exact_part_scores_one():
    assert score_reply(reply_for('cq.Workplane("XY").box(2, 3, 4)'), BOX).total == pytest.approx(
        1.0
    )


# Where a part sits in space does not change its reward.
def test_position_is_not_graded():
    moved = reply_for('cq.Workplane("XY").box(2, 3, 4).translate((5, 5, 5))')
    assert score_reply(moved, BOX).total == pytest.approx(1.0)


# A part that is half as tall keeps two size thirds and half the shape rung.
def test_wrong_height_loses_size_and_shape():
    reward = score_reply(reply_for('cq.Workplane("XY").box(2, 3, 2)'), BOX)
    assert reward.size == pytest.approx(SIZE * 2 / 3)
    assert reward.shape == pytest.approx(SHAPE * 0.5, abs=0.01)


# A program that crashes earns only the first rung.
def test_crash_earns_first_rung():
    assert score_reply(reply_for("cq.Workplane().no_such_command()"), BOX).total == FINISHED


# A reply with no closed code block earns nothing.
def test_unclosed_code_block_earns_nothing():
    assert (
        score_reply("```python\nimport cadquery as cq\nresult = cq.Workplane()", BOX).total == 0.0
    )


# Code the sandbox refuses to run earns nothing.
def test_refused_code_earns_nothing():
    reply = "```python\nimport os\nimport cadquery as cq\nresult = cq.Workplane().box(2, 3, 4)\n```"
    assert score_reply(reply, BOX).total == 0.0


# A program with a syntax error counts as a crash, not as unsafe code.
def test_syntax_error_earns_first_rung():
    assert score_reply("```python\nresult = cq.Workplane(.box(1, 1, 1)\n```", BOX).total == FINISHED
