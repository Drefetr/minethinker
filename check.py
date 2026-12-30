# SPDX-License-Identifier: MIT
"""Offline self-test for the model download. No game files or training data."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from encode import encode


ROOT = Path(__file__).resolve().parent
NAMES = ["scores", "eligible", "joint", "preference"]


def check(run, label):
    with np.load(ROOT / "example.npz", allow_pickle=False) as data:
        x = encode(data["view"], data["safety"])
        np.testing.assert_array_equal(x, data["features"])
        np.testing.assert_array_equal(encode(data["view"], data["safety"], data["wide"]), x)
        for size in (1, 3):
            result = run(np.repeat(x, size, axis=0))
            for key, actual in zip(NAMES, result, strict=True):
                expected = np.repeat(data[key], size, axis=0)
                if actual.dtype != expected.dtype or actual.shape != expected.shape:
                    raise ValueError(f"Incorrect shape or dtype for {key}")
                if key == "eligible":
                    np.testing.assert_array_equal(actual, expected)
                else:
                    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=0, equal_nan=False)
    print(label, "passed the feature, score, mask and raw output checks for batches of 1 and 3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", action="store_true", help="Use the Safetensors weights instead of ONNX")
    args = parser.parse_args()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        if Path(name).name != name or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"File mismatch: {name}")
    if args.torch:
        import torch
        import network
        torch.set_num_threads(1)
        model = network.load()
        with torch.inference_mode():
            check(lambda x: [a.numpy() for a in model(torch.from_numpy(x))], "PyTorch")
    else:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(ROOT / "model.onnx"), options, providers=["CPUExecutionProvider"])
        check(lambda x: session.run(NAMES, {"features": x}), "ONNX Runtime")


if __name__ == "__main__":
    main()
