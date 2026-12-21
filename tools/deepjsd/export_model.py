"""Export the pinned VGG19 checkpoint for IQM DeepJSD."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


CHECKPOINT_SHA256 = (
    "dcbb9e9dad569fff7a846263a77324fc349"
    "78fea2bfb039c012d710e1776ae44"
)

MODEL_SHA256 = (
    "67f683396338584858049cc98ada057267"
    "2670ec5e9665e201caa2608ff45a58"
)

INDICES = (
    0, 2, 5, 7, 10, 12, 14, 16,
    19, 21, 23, 25, 28, 30, 32, 34
)

CHANNELS = (
    64, 64, 128, 128, 256, 256, 256, 256,
    512, 512, 512, 512, 512, 512, 512, 512
)

EXPECTED_VALUES = 20_024_384
EXPECTED_BYTES = 80_097_536


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def export(checkpoint_path, output_dir):
    if sha256(checkpoint_path) != CHECKPOINT_SHA256:
        raise RuntimeError("Checkpoint SHA-256 mismatch")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    packed = bytearray()
    records = []

    offset = 0
    input_channels = 3

    for index, output_channels in zip(INDICES, CHANNELS):
        weight = checkpoint[f"features.{index}.weight"]
        bias = checkpoint[f"features.{index}.bias"]

        expected_shape = (
            output_channels, input_channels, 3, 3
        )

        if tuple(weight.shape) != expected_shape:
            raise RuntimeError(
                f"Invalid weight shape: layer {index}"
            )

        if tuple(bias.shape) != (output_channels,):
            raise RuntimeError(
                f"Invalid bias shape: layer {index}"
            )

        if (
            weight.dtype != torch.float32
            or bias.dtype != torch.float32
        ):
            raise RuntimeError(
                f"Invalid datatype: layer {index}"
            )

        weight_offset = offset
        bias_offset = offset + weight.numel()

        for tensor in (weight, bias):
            data = (
                tensor.detach()
                .cpu()
                .contiguous()
                .numpy()
                .astype(np.dtype("<f4"), copy=False)
                .tobytes(order="C")
            )

            packed.extend(data)

        records.append(
            f"{index}\t{input_channels}\t"
            f"{output_channels}\t{weight_offset}\t"
            f"{bias_offset}\n"
        )

        offset = bias_offset + bias.numel()
        input_channels = output_channels

    if offset != EXPECTED_VALUES:
        raise RuntimeError("Unexpected parameter count")

    if len(packed) != EXPECTED_BYTES:
        raise RuntimeError("Unexpected packed model size")

    actual_hash = hashlib.sha256(packed).hexdigest()

    if actual_hash != MODEL_SHA256:
        raise RuntimeError("Packed model SHA-256 mismatch")

    output_dir.mkdir(parents=True, exist_ok=False)

    weights_path = output_dir / "weights.f32"
    layers_path = output_dir / "layers.tsv"

    weights_path.write_bytes(packed)
    layers_path.write_bytes(
        "".join(records).encode("ascii")
    )

    print(f"CONVOLUTION_LAYERS={len(records)}")
    print(f"TOTAL_FP32_VALUES={offset}")
    print(f"TOTAL_BYTES={len(packed)}")
    print(f"MODEL_SHA256={actual_hash}")
    print(f"OUTPUT_DIRECTORY={output_dir}")
    print("MODEL_EXPORT=PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--checkpoint", required=True, type=Path
    )

    parser.add_argument(
        "--output", required=True, type=Path
    )

    args = parser.parse_args()

    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
