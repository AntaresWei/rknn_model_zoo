"""Build the RK3588 FP model with box decoding left to the CPU."""

import argparse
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
    args = parser.parse_args()
    if args.output.suffix.lower() != ".rknn":
        parser.error("--output must end in .rknn")

    model = onnx.load(args.onnx)
    opset = next(item.version for item in model.opset_import if item.domain == "")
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp_dir:
        split_path = Path(temp_dir) / "seg-heads.onnx"
        rknn_path = Path(temp_dir) / args.output.name
        onnx.save(split_model, split_path)

        rknn = RKNN()
        try:
            ret = rknn.config(
                target_platform="rk3588",
                mean_values=[[0, 0, 0]],
                std_values=[[255, 255, 255]],
            )
            if ret != 0:
                raise RuntimeError(f"rknn.config failed: {ret}")
            ret = rknn.load_onnx(model=str(split_path))
            if ret != 0:
                raise RuntimeError(f"rknn.load_onnx failed: {ret}")
            ret = rknn.build(do_quantization=False)
            if ret != 0:
                raise RuntimeError(f"rknn.build failed: {ret}")
            ret = rknn.export_rknn(str(rknn_path))
            if ret != 0:
                raise RuntimeError(f"rknn.export_rknn failed: {ret}")
        finally:
            rknn.release()
        rknn_path.replace(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
