# Mine Thinker

**Research in progress · [Model 196](https://github.com/Drefetr/minethinker/tree/model-196)**

**Mine Thinker** uses two neural networks to rank covered cells on an
Expert Minesweeper board (16 rows, 30 columns, 99 mines). It helps you
compare moves when several cells have similar chances of being safe.

This snapshot comes from **training round 196**. It pairs `joint1961`
(epoch 19) with `teacher1962` (epoch 20) using scoring rule **M**.
For comparisons with future runs, pin the Git tag `model-196`.
[Checkpoint details and hashes](config.json) identify the exact weights.

[**Open the decision explorer**](https://drefetr.github.io/minethinker/#decisions) to
inspect 12 positions where Mine Thinker and Hill chose different cells.
Compare scores and safety estimates, then reveal what happened. To use
the viewer offline, open `docs/index.html` from a copy of the repository.

**You supply the visible clues and a per-cell safety estimate.** The included
encoder converts them into the 32 feature planes the network expects.
The output is a grid of relative scores and a mask of eligible cells.
Higher scores indicate a stronger preference within that position.

**The [MIT License](LICENSE) covers the code and all trained weights.**
You can run the model locally, adapt it, fine-tune it and share it.
Inference needs no game executable, solver, account, GPU or web service.

## How did it compare with Hill?

**Playing without Hill.** The complete player `196-M` won
[9,638 of 24,000 live Expert games (40.16%)](https://drefetr.github.io/minethinker/#compare-NH).
On those same boards, Reward won 9,240 (38.50%) and Hill 4:1 won 9,957
(41.49%). These rates include each player’s safety estimates and move rules.

**Ordering Hill’s endgame search.** On a separate set of 600,000 paired
Expert replays, [Hill with Mine Thinker](https://drefetr.github.io/minethinker/#compare-YH)
won **220 more games than Hill alone** (41.1758% vs 41.1392%). The networks
ranked moves to check. Exact search had to prove a better move before the
player could change Hill’s choice.

With the same search budget, [checking the safest moves first](https://drefetr.github.io/minethinker/#compare-YZ)
won 15 more games than neural ordering. That difference was inconclusive.
The gain over Hill applies to the combined player.

## Try the included example

Clone the repository or extract its source ZIP. Run these commands from
the project root using Python 3.13. The example uses a synthetic position
and works offline once the dependencies are installed.

```sh
python -m pip install numpy==2.2.6 onnxruntime==1.23.2
python -B check.py
```

```python
import numpy as np
import onnxruntime as ort
from encode import encode

session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
with np.load("example.npz", allow_pickle=False) as data:
    features = encode(data["view"], data["safety"])

scores, eligible = session.run(["scores", "eligible"], {"features": features})
valid = scores[0][eligible[0]]
print(f"{valid.size} candidates, highest score {valid.max():.4f}")
```

Expected output is `471 candidates, highest score 6.7686`. Scores use an
arbitrary scale. They do not represent the probability of a mine or of
winning a game. Only compare cells where `eligible` is true.

## Use your own data

Provide two 16 × 30 arrays. In `view`, use −1 for a covered cell and 0–8
for a visible clue. In `safety`, use the probability of being safe, with
1 on visible cells. The model was trained for uncertain positions with
more than two visible cells and at least two similarly safe candidates.
Reuse the session for repeated calls.

| Goal | Files |
|---|---|
| Run the network on prepared features | [model.onnx](model.onnx) · 1.84 MB, opset 17, dynamic batch size |
| Build features from clues and safety | [encode.py](encode.py) and [wide.npz](wide.npz) |
| Inspect or fine-tune both networks | [model.safetensors](model.safetensors) and [network.py](network.py) |
| Check an implementation | [Synthetic example](example.npz), [self-test](check.py) and [checksums](SHA256SUMS) |

Both exports ranked the same eligible cell highest as the original model
on all 7,748 validation positions. This measures how closely the exported
models reproduce the original scores. See the [technical reference](REFERENCE.md)
for the input conventions, training history and model architecture, and
the [numerical comparison](parity.json) for the error measurements.
