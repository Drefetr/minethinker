# Mine Cruncher · Technical reference

See the [model card](README.md) for a minimal ONNX example. The network
scores a batch of Expert positions. It never reads a game process, selects
a move or calls a search engine.

## Inputs

The adapter accepts two arrays of shape `[16, 30]`, indexed by row and column
from the top left. Cell index `30 * row + column` follows the same order.

* **view** holds integers 0–8 for visible clues and −1 for every covered cell.
  Treat a flag as covered. If a cell is known to be a mine, set its safety to 0.
* **safety** holds the probability of being **safe** in [0, 1], with 1 for visible
  cells. The sum of `1 - safety` should be 99. The adapter uses six decimal places.
* **wide** is optional. The default adapter builds this learned preference field
  using [wide.npz](wide.npz). A caller with the exact field may pass it as a
  third array and omit that file. Values range from −0.95 to 0.95 on candidates,
  with −1 elsewhere. Substituting zeros changes both the features and the mask.

The intended inputs have more than two open cells, no covered cell at safety
0.99999 or higher, and at least two candidates within 0.16 of the highest
covered safety. The adapter checks shapes and numeric conventions. It cannot
establish whether the supplied probabilities agree with the visible clues.

The ONNX input `features` has shape `[B, 32, 16, 30]` and dtype float32. The
training pipeline rounded the completed planes through float16 before casting
back to float32. The adapter includes this step. [config.json](config.json)
lists the planes in order. [example.npz](example.npz) contains one synthetic
view, its safety and W arrays, the encoded tensor and four expected outputs
from the original NumPy evaluator. No training or evaluation records are included.

## Outputs

| Name | Shape | Meaning |
|---|---|---|
| `scores` | B × 16 × 30 | Float32 combined score, valid only on eligible cells |
| `eligible` | B × 16 × 30 | Boolean candidate mask from channel 23 |
| `joint` | B × 11 × 16 × 30 | Float32 preference residual, relative return residual and nine auxiliary predictions |
| `preference` | B × 16 × 30 | Float32 preference residual from the second network |

Scores are **unmasked**. Ignore every cell where `eligible` is false, including
when normalizing scores. The outputs have no calibrated interpretation as mine
probabilities, safety guarantees or chances of winning. Very close scores can
change order with floating-point arithmetic.

The scoring rule selected during development is M. For a position with
feature planes `x`, joint maps `j` and preference map `t`, it uses

```text
prior = 6*x[25] - 1.25*max(0, x[24] - 0.32)
value = 0.55*(1 - x[17]) + 0.075*x[25] + 0.04*j[1]
score = 0.5*((j[0] + prior) + (t + prior)) + 16*value
```

The joint auxiliary targets describe possible next clues. In order, they
summarize best safety, second safety, blended safety, existence of a safe
cell, existence of a living clear, a zero clue, information change, squared
safety change and a clue-mass entropy term. They were normalized and clipped
for training. See `joint_auxiliary` in [config.json](config.json) for the scales.
The preference-only checkpoint retains ten additional readout channels with
no direct training target. The graph omits those channels from its outputs.

## Inspect or fine-tune the weights

[model.safetensors](model.safetensors) holds both complete PyTorch state
dictionaries, including batch-normalization statistics. The key prefixes are
`joint.` and `teacher.` The second name denotes a network trained on preferences.
The original teacher is absent. [network.py](network.py) defines the architecture.
No optimizer or training examples are present.

```sh
python -m pip install numpy==2.2.6 torch==2.7.1 safetensors==0.6.2
python -B check.py --torch
```

```python
import numpy as np
import torch
from network import load

model = load()
with np.load("example.npz", allow_pickle=False) as data, torch.inference_mode():
    scores, eligible, joint, preference = model(torch.from_numpy(data["features"]))
    print(scores[eligible].max().item())
```

## Where the weights came from

The two board networks and the smaller input model were trained in the
Minebencher project. Training used generated positions with 99 mines on a
30-column, 16-row board and a protected top-left opening.

| Component | Training | Distributed parameters |
|---|---|---|
| Joint CNN | Seed 1961, epoch 19. Move preferences, relative final outcomes and nine possible-clue statistics | `joint.` in [model.safetensors](model.safetensors) |
| Preference CNN | Seed 1962, epoch 20. Move preferences only | `teacher.` in the same file |
| Input preference field W | Three 48-input, 16-hidden-unit networks trained on synthetic game outcomes, then updated on outcomes and teacher preferences | [wide.npz](wide.npz) |

The [Minesweeper solver project](https://api.github.com/repositories/128989710)
supplied the preference targets. Training used an archived build of revision
`827e5b9b898ec9b8a8b03383b42a374ad12586b1` with 4:1 safety weights.
The download contains the trained networks and their input adapter.
It includes no game assets or solver implementation.

Each board network uses 48 channels, five residual blocks and two global
context layers. Each has 227,483 trainable parameters. The combined 454,966
excludes W, which is only needed to construct the input field. Both CNNs
trained for 28 epochs on 39,200 positions from 20,000 simulated games. The
7,748 validation positions from 4,000 other games selected the checkpoints.
A separate 4,096-game development comparison selected scoring rule M.

The W model started from three AdjustedNet fits. Of 4,096 simulated training
boards, 3,783 produced eligible ties. Later training continued each fit for 48 Adam
steps, combining the earlier outcome objective with teacher preferences
within 0.04 of the highest safety. At inference the adapter forms a broader
candidate band of 0.16, scores it with W and centers the field using the
narrow band. [encode.py](encode.py) specifies the exact transformations.

## What was tested

[parity.json](parity.json) compares both CPU exports with the original NumPy
implementation. The adapter reproduced every input plane exactly. Both runtimes
matched every candidate mask and every highest-scoring eligible cell.

| Export | Same top cell | Largest absolute score difference |
|---|---:|---:|
| ONNX Runtime 1.23.2 | 7,748 / 7,748 | 0.0000191 |
| PyTorch 2.7.1 | 7,748 / 7,748 | 0.0000305 |

The model export preserved all 144 original PyTorch state tensors. The
adapter produced the same numerical features as the archived implementation
for 39,200 training and 7,748 validation positions. Floating-point zeros can
differ in sign. Compare feature values numerically.

These tests measure conversion fidelity on previously used positions. A
win rate requires a complete playing system with its own safety estimates
and decisions. Other board dimensions and mine counts are outside this
release. Different safety estimators can change the scores.

## License

The [MIT License](LICENSE) applies to the code, documentation, examples
and learned parameters, including both CNNs and W. The weight files carry
the notice in ONNX metadata, Safetensors metadata and the NPZ archive
comment respectively. Keep the notice with redistributed copies.
