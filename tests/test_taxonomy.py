import cadquery as cq

from d2b.eval.taxonomy import KINDS, classify, count_steps, measure, size_errors, step_balance

BOX = {"sizes": [2.0, 3.0, 4.0], "faces": 6, "bodies": 1}
WRONG = {"status": "ok", "iou_aligned": 0.5}


# Returns a copy of the plain box's measurements with some values changed.
def changed(**values) -> dict:
    return BOX | values


# A box is measured as its three sizes, six faces and one body.
def test_measure_box():
    assert measure(cq.Workplane("XY").box(2, 3, 4).val()) == BOX


# Each size error is the difference as a fraction of the true size.
def test_size_errors_are_relative():
    assert size_errors(changed(sizes=[2.0, 3.0, 5.0]), BOX) == [0.0, 0.0, 0.25]


# A reply cut off at the length limit is unfinished; one that just has no code is no_program.
def test_no_program_split_by_cut_off():
    graded = {"status": "no_program"}
    assert classify(graded, True, {}, {}, {}) == "unfinished"
    assert classify(graded, False, {}, {}, {}) == "no_program"


# A program that did not run and a solid that is not closed are kept apart.
def test_error_and_invalid():
    assert classify({"status": "error"}, False, {}, {}, {}) == "error"
    assert classify({"status": "timeout"}, False, {}, {}, {}) == "error"
    assert classify({"status": "invalid"}, False, {}, {}, {}) == "invalid"


# A close solid is correct whatever its face count.
def test_close_solid_is_correct():
    graded = {"status": "ok", "iou_aligned": 0.95}
    assert classify(graded, False, changed(faces=9), BOX, BOX) == "correct"


# A wrong overall size is reported before anything about the inside.
def test_wrong_size_comes_first():
    candidate = changed(sizes=[2.0, 3.0, 5.0], faces=4, bodies=2)
    assert classify(WRONG, False, candidate, BOX, BOX) == "wrong_size"


# A size inside the tolerance does not count as wrong.
def test_small_size_error_is_tolerated():
    assert classify(WRONG, False, changed(sizes=[2.0, 3.0, 4.1]), BOX, BOX) == "wrong_inner_sizes"


# With the right size, the remaining kinds are told apart by bodies, then faces.
def test_inside_kinds():
    assert classify(WRONG, False, changed(bodies=2), BOX, BOX) == "wrong_bodies"
    assert classify(WRONG, False, changed(faces=5), BOX, BOX) == "missing_features"
    assert classify(WRONG, False, changed(faces=8), BOX, BOX) == "extra_features"
    assert classify(WRONG, False, BOX, BOX, BOX) == "wrong_inner_sizes"


# Faces are compared with the label's solid, not the true solid.
def test_faces_compared_with_label():
    assert classify(WRONG, False, BOX, changed(faces=10), BOX) == "wrong_inner_sizes"


# Every kind the classifier can return has a description.
def test_every_kind_is_described():
    assert set(KINDS) >= {"correct", "unfinished", "error", "invalid", "wrong_size"}


# Build steps are counted by their "# Step" comments.
def test_count_steps():
    assert count_steps("# Step 1: new body\nx = 1\n# Step 2: cut\n") == 2
    assert count_steps("result = cq.Workplane().box(1, 1, 1)") == 0


# A reply is compared with the number of steps the part needs.
def test_step_balance():
    assert step_balance({"steps_written": 1, "steps": 2}) == "fewer"
    assert step_balance({"steps_written": 2, "steps": 2}) == "same"
    assert step_balance({"steps_written": 5, "steps": 2}) == "more"
