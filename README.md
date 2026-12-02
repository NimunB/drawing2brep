# drawing2brep

Engineers describe parts with 2D technical drawings, but design software needs a 3D model that can be edited. This project turns a 2D drawing of a part into an editable 3D CAD program, checks the result against the true geometry, and (planned) lets you change it with requests like "make it 5 mm thicker". This is a vision-language task: the model reads an image and writes code. It is trained and tested on [Fusion 360 Gallery](https://github.com/AutodeskAILab/Fusion360GalleryDataset), Autodesk Research's dataset of real designs with their construction history.

> **Status:** the pipeline runs end to end, from the raw dataset to a fine-tuned model scored on 3D geometry. LoRA fine-tuning takes an open 3B model from 1.2% to 81.1% valid solids and from 0.005 to 0.533 mean IoU (see [Results](#results)). Next: training on a geometric reward, and a demo.

## Example

One part from the dataset: a hex nut with a stepped hole (design `22430_c6f08b03_0029`).

**1. Input: a 2D technical drawing of the part.** Front, top and right views, with hidden edges dashed and the overall dimensions marked.

<img src="docs/example_drawing.png" alt="Three-view technical drawing of a hex nut" width="560">

**2. Output: a CadQuery program.** Step 1 draws a hexagon with a round hole and extrudes it. Step 2 cuts a wider, shallower hole into one end.

```python
import cadquery as cq

# Step 1: new body
plane_1 = cq.Plane(origin=(0.0, -0.1981, 0.0), xDir=(1.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0))
part_1 = (
    cq.Workplane(plane_1)
    .polyline([(-0.1378, -0.2388), (-0.2757, 0.0), (-0.1378, 0.2388), (0.1378, 0.2388), (0.2757, 0.0), (0.1378, -0.2388)]).close()
    .moveTo(0.0, 0.0).circle(0.1181)
    .extrude(0.3962)
)
result = part_1

# Step 2: cut
plane_2 = cq.Plane(origin=(0.0, -0.1981, 0.0), xDir=(1.0, 0.0, 0.0), normal=(0.0, -1.0, 0.0))
part_2 = (
    cq.Workplane(plane_2)
    .moveTo(0.0, 0.0).circle(0.2083)
    .moveTo(0.0, 0.0).circle(0.1181)
    .extrude(-0.3175)
)
result = result.cut(part_2)
```

**3. Result: the 3D part the program builds.** Running the program gives this solid, which matches the dataset's ground-truth solid with an IoU of 0.9997.

<img src="docs/example_part.png" alt="Shaded 3D render of the hex nut built by the program" width="360">

The program above is the verified label for this part: what the model is trained to write when given the drawing.

## Results

Every model is scored on the same 243 test drawings, with the same prompt, one attempt per drawing and no examples in the prompt. Each program is executed in a sandbox and the solid it builds is compared with the ground-truth solid. Per-part measurements are in [`results/`](results/).

| Measure | Claude Opus 5.5, zero-shot | Qwen2.5-VL (3B), zero-shot | Qwen2.5-VL (3B), fine-tuned |
| --- | --- | --- | --- |
| Valid solid | 99.6% | 1.2% | 81.1% |
| Mean IoU | 0.940 | 0.005 | 0.533 |
| IoU > 0.9 | 86.0% | 0.4% | 33.3% |
| Chamfer distance | 0.0029 | – | 0.0093 |
| Volume error | 0.1% | – | 13.0% |

- **How it is scored.** IoU is measured after aligning the centres of the two solids, because a drawing does not show where a part sits in space. Size and orientation are graded. A reply with no valid solid counts as IoU 0. Chamfer distance and volume error are medians over valid solids, and are left empty for zero-shot Qwen because it built only 3.
- **The open model does not know CadQuery until it is fine-tuned.** Zero-shot, 238 of its 243 programs stop on a name that does not exist, such as `cube(...)`. After fine-tuning none do, and valid solids rise from 3 to 197.
- **The dataset is easy by design.** About half its parts are a single extrude, and the drawings are clean and computer-generated.

**Outcome of every program.** Each model wrote one program per test drawing. This is how many of the 243 ended in each outcome:

| Outcome | Claude Opus 5.5, zero-shot | Qwen2.5-VL (3B), zero-shot | Qwen2.5-VL (3B), fine-tuned |
| --- | --- | --- | --- |
| Valid solid, IoU above 0.9 | 209 | 1 | 81 |
| Valid solid, IoU from 0.5 to 0.9 | 24 | 0 | 47 |
| Valid solid, IoU below 0.5 | 9 | 2 | 69 |
| Reply reached the length limit unfinished | 0 | 1 | 27 |
| Program raised an error | 1 | 239 | 10 |
| Solid was invalid | 0 | 0 | 9 |
| **Total** | **243** | **243** | **243** |

**By complexity.** Share of parts with IoU above 0.9, by the number of build steps in the true program:

| Steps | Parts | Claude Opus 5.5, zero-shot | Qwen2.5-VL (3B), zero-shot | Qwen2.5-VL (3B), fine-tuned |
| --- | --- | --- | --- | --- |
| 1 | 116 | 93.1% | 0.0% | 57.8% |
| 2 | 63 | 90.5% | 0.0% | 17.5% |
| 3 or more | 64 | 68.8% | 1.6% | 4.7% |

What the fine-tuned model gets wrong:

- **It works on single-step parts and falls off sharply after that.**
- **It does not know when to stop.** In 22 of the 27 unfinished replies the true program fits well inside the length limit, but the model keeps adding steps, up to 17 for a part that needs 2.
- **It gets stated sizes wrong.** The drawing gives the overall width, depth and height, yet 71 of its 197 valid solids are off by more than 5% on at least one of them.
- **Its errors are geometric, not syntactic.** 7 of the 10 are an arc through three points that do not define one.

Next-token loss does not reward stopping or correct geometry. That is the reason for the planned stage that trains on a geometric reward.

## Fine-tuning

Qwen2.5-VL (3B) is trained to write the verified program when shown the drawing. The training loop is written in plain PyTorch, in [`src/d2b/models/finetune.py`](src/d2b/models/finetune.py).

| Setting | Value |
| --- | --- |
| Method | LoRA (rank 16) on the attention layers of the language model. The vision encoder is frozen |
| Trainable weights | 7.4 million, about 0.2% of the model |
| Loss | Next-token cross-entropy on the program tokens only. The prompt and the image are masked out |
| Data | 5,685 training pairs and 300 validation pairs |
| Schedule | Learning rate 2e-4 with warm-up and cosine decay, 16 pairs per update, 3 epochs |
| Hardware and time | One RTX 3090 (24 GB), 3 hours 26 minutes |

- **Only the learning rate was searched.** Three rates (5e-5, 1e-4, 2e-4) were each trained for 150 updates and compared on validation loss. The rest are common LoRA defaults.
- **The checkpoint was chosen by geometry, not by loss.** Validation loss fell at every check and ended level with the training loss. The three best checkpoints each wrote programs for 100 validation drawings, and the one whose solids scored highest was kept.
- **The test set was used once,** after every choice was fixed.
- **Long programs had to fit in 24 GB.** The longest examples did not fit even one at a time, so gradient checkpointing is switched on for the longest 5% of batches only.

## Data pipeline

### Converter and verifier

The dataset records how each part was built. The converter in [`src/d2b/data/to_cadquery.py`](src/d2b/data/to_cadquery.py) turns that record into a CadQuery program. The program is then executed, and it is kept as a training label only if its solid matches the dataset's solid with an IoU above 0.99.

| Outcome | Designs | Share |
| --- | --- | --- |
| Verified (kept as a label) | 7,696 | 89.2% |
| Not supported by the converter | 755 | 8.8% |
| Program failed to execute | 80 | 0.9% |
| Executed, but the solid did not match | 59 | 0.7% |
| Executed, but the solid was invalid | 35 | 0.4% |
| **Total** | **8,625** | |

- **Split.** The dataset's official split is used: 6,155 of its 6,900 training designs and 1,541 of its 1,725 test designs are verified.
- **Not supported.** Splines and ellipses (540 designs) are the main reason the yield is not higher.
- **Measuring IoU reliably needed one fix.** A single boolean operation sometimes reported zero overlap for two identical solids. The verifier in [`src/d2b/eval/geometry.py`](src/d2b/eval/geometry.py) now measures the shared volume two independent ways and accepts it only if they agree to within 0.1%. Otherwise it estimates IoU from 20,000 sampled points.

### Drawings and 3D representations

A Ray job in [`src/d2b/pipeline/`](src/d2b/pipeline/) produces four things for each verified design. All 7,696 designs were processed with no failures.

| Output | Contents |
| --- | --- |
| Drawing | Front, top and right views in a 768 × 768 image, with hidden edges dashed and the overall width, height and depth marked. This is the model's input |
| Mesh | Vertices and triangles, tessellated to 0.1% of the design's diagonal |
| Point cloud | 2,048 surface points sampled by area, with normals |
| B-Rep face-adjacency graph | Per face: surface type, area, centre, normal. Per shared edge: the two faces, curve type, length |

The model uses only the drawing. The other three are produced to support later work on B-Rep data. Every graph has the correct number of faces, and mesh volume differs from the solid's by a median of 0.015%.

Throughput on 800 designs, producing all four outputs (Apple M4 Pro):

| Workers | Designs per second | Speed-up |
| --- | --- | --- |
| 1 | 3.4 | 1.0× |
| 2 | 6.2 | 1.8× |
| 4 | 12.3 | 3.6× |
| 8 | 18.5 | 5.4× |

## Design choices

- **The output is a CadQuery program,** not a mesh. It is readable, editable, and runs without a CAD application.
- **Every label is verified.** A converted program is kept only if its solid matches the original.
- **Drawings carry overall dimensions,** because without them scale cannot be recovered. Sizes of inner features such as holes are not marked, so the model has to estimate them from the image.
- **Baselines come before training,** on the same test drawings.

## Roadmap

Built: converter with verification, Ray pipeline, geometric evaluator with a sandbox, two zero-shot baselines, LoRA fine-tune.

Next:

- [ ] Demo: upload a drawing, see the solid
- [ ] GRPO with a geometric reward
- [ ] Execute, check, repair loop
- [ ] WebGL viewer with MCP tools for natural-language edits, with approval before each change

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). The environment uses Python 3.12.

```bash
uv sync
uv run pytest
```

To reproduce the conversion results, download the Fusion 360 Gallery reconstruction dataset (r1.0.1) from the [dataset repository](https://github.com/AutodeskAILab/Fusion360GalleryDataset) and extract it to `data/raw/r1.0.1/`. Then:

```bash
uv run python -m d2b.data.verify   # all 8,625 designs, about 13 minutes on 10 cores
```

Training is in [`src/d2b/models/finetune.py`](src/d2b/models/finetune.py), generation in [`src/d2b/models/qwen.py`](src/d2b/models/qwen.py) and scoring in [`src/d2b/eval/run.py`](src/d2b/eval/run.py). The first two need a GPU with 24 GB.

## Data and licence

The dataset is not included in this repository. It is released by Autodesk under the Fusion 360 Gallery Dataset License, which permits non-commercial research use only.
