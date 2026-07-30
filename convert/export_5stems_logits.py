#!/usr/bin/env python3
"""Export Deezer's Spleeter 5-stem checkpoint as five FP16 logit graphs.

The original checkpoint applies a softmax jointly across all five U-Nets. A
phone cannot afford to keep five sessions resident at once, so these graphs end
at each U-Net's pre-softmax logits. A consumer can run them sequentially, retain
the logits, and reproduce the joint softmax exactly before applying Spleeter's
power-2 ratio mask.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper
from onnxconverter_common.float16 import convert_float_to_float16

from convert_to_pb import freeze_graph


STEMS = ("vocals", "piano", "drums", "bass", "other")
SOURCE_URL = "https://github.com/deezer/spleeter/releases/download/v1.4.0/5stems.tar.gz"


def output_node(stem_index: int) -> str:
    return f"conv2d_{6 + 7 * stem_index}/BiasAdd" if stem_index else "conv2d_6/BiasAdd"


def normalize_contract(raw_path: Path, fp32_path: Path, stem: str) -> None:
    model = onnx.load(raw_path)
    old_input = model.graph.input[0].name
    for node in model.graph.node:
        for index, value in enumerate(node.input):
            if value == old_input:
                node.input[index] = "x"
    model.graph.input[0].name = "x"

    raw_output = model.graph.output[0].name
    model.graph.node.append(
        helper.make_node("Transpose", [raw_output], ["y"], perm=[0, 3, 1, 2], name="output_nchw")
    )
    del model.graph.output[:]
    model.graph.output.append(
        helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 512, 1024])
    )

    del model.metadata_props[:]
    metadata = {
        "model_type": "spleeter-softmax-logit",
        "sample_rate": "44100",
        "stems": "5",
        "stem": stem,
        "source_model": "Deezer Spleeter 5stems v1.4.0",
        "source_url": SOURCE_URL,
        "conv_activation": "ELU",
        "deconv_activation": "ELU",
        "output": "pre-softmax logits",
    }
    for key, value in metadata.items():
        item = model.metadata_props.add()
        item.key = key
        item.value = value
    onnx.checker.check_model(model)
    onnx.save(model, fp32_path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path, help="Directory extracted from 5stems.tar.gz")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    for index, stem in enumerate(STEMS):
        node = output_node(index)
        frozen = args.output / f"frozen-{stem}-logits.pb"
        raw = args.output / f"{stem}-logits-fp32-raw.onnx"
        fp32 = args.output / f"{stem}-logits-fp32.onnx"
        fp16 = args.output / f"spleeter-5stem-{stem}-logits-fp16.onnx"

        freeze_graph(str(args.checkpoint), node, str(frozen))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tf2onnx.convert",
                "--graphdef",
                str(frozen),
                "--inputs",
                "strided_slice_3:0[1,512,1024,2]",
                "--inputs-as-nchw",
                "strided_slice_3:0",
                "--outputs",
                f"{node}:0",
                "--opset",
                "13",
                "--output",
                str(raw),
            ],
            check=True,
        )
        normalize_contract(raw, fp32, stem)
        fp16_model = convert_float_to_float16(onnx.load(fp32), keep_io_types=True)
        onnx.checker.check_model(fp16_model)
        onnx.save(fp16_model, fp16)
        print(f"{sha256(fp16)}  {fp16.name}  ({fp16.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
