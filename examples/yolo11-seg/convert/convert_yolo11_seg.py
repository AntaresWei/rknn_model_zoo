"""将 YOLO11s-seg 导出为 CPU 解码的 RK3588 FP16 或 INT8 模型。"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from rknn.api import RKNN


# Tensor names and shapes from the project's Ultralytics YOLO11s-seg export.
OUTPUTS = {
    "/model.23/Concat_output_0": (1, 64, 8400),
    "/model.23/Sigmoid_output_0": (1, 4, 8400),
    "/model.23/Concat_2_output_0": (1, 32, 8400),
    "output1": (1, 32, 160, 160),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dtype", choices=["fp", "i8"], default="fp")
    parser.add_argument("--dataset", type=Path, help="INT8 校准图片列表")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".rknn":
        parser.error("--output must end in .rknn")
    if args.dtype == "i8" and args.dataset is None:
        parser.error("INT8 conversion requires --dataset")

    onnx_path = args.onnx.resolve(strict=True)
    output = args.output.parent.resolve() / args.output.name
    if output.resolve() == onnx_path:
        parser.error("--output must differ from --onnx")
    dataset = args.dataset.resolve(strict=True) if args.dtype == "i8" else None
    if dataset is not None and not dataset.is_file():
        parser.error("--dataset must be a file")
    model = onnx.load(onnx_path)
    opset = next(item.version for item in model.opset_import if item.domain in ("", "ai.onnx"))
    if opset > 19:
        model = onnx.version_converter.convert_version(model, 19)
    model = onnx.shape_inference.infer_shapes(model)
    values = {value.name: value for value in (*model.graph.value_info, *model.graph.output)}
    for name, expected_shape in OUTPUTS.items():
        if name not in values:
            raise ValueError(f"Missing YOLO11s-seg tensor: {name}")
        shape = tuple(dim.dim_value for dim in values[name].type.tensor_type.shape.dim)
        if shape != expected_shape:
            raise ValueError(f"{name} has shape {shape}, expected {expected_shape}")

    split_model = onnx.utils.Extractor(model).extract_model(["images"], list(OUTPUTS))
    onnx.checker.check_model(split_model)
    output.parent.mkdir(parents=True, exist_ok=True)
    original_dir = Path.cwd()
    with TemporaryDirectory(prefix=".rknn-build-", dir=output.parent) as temp_dir:
        split_path = Path(temp_dir) / "seg-heads.onnx"
        rknn_path = Path(temp_dir) / output.name
        onnx.save(split_model, split_path)

        os.chdir(temp_dir)
        try:
            build_rknn(split_path, rknn_path, dataset)
        finally:
            os.chdir(original_dir)
        rknn_path.replace(output)
    print(f"Saved {output}")


def build_rknn(onnx_path, output_path, dataset):
    rknn = RKNN()
    try:
        ret = rknn.config(
            target_platform="rk3588",
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            quantized_dtype="w8a8",
        )
        if ret != 0:
            raise RuntimeError(f"rknn.config failed: {ret}")
        ret = rknn.load_onnx(model=str(onnx_path))
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {ret}")
        ret = rknn.build(do_quantization=dataset is not None,
                         dataset=str(dataset) if dataset is not None else None)
        if ret != 0:
            raise RuntimeError(f"rknn.build failed: {ret}")
        ret = rknn.export_rknn(str(output_path))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {ret}")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
