"""将 YOLO26n-seg 导出为 CPU 解码的 RK3588 FP16 或 INT8 模型。"""

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import onnx
from onnx import TensorProto, helper
from rknn.api import RKNN

from convert_onnx_opset import standard_opset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from yolo26_seg import HEAD_SHAPES

HEAD_OUTPUTS = (
    ("/model.23/Concat_output_0", "distances"),
    ("/model.23/Sigmoid_output_0", "scores"),
    ("/model.23/Concat_2_output_0", "mask_coeffs"),
    ("output1", "output1"),
)


def load_onnx(path):
    model = onnx.load(path)
    if standard_opset(model) > 19:
        model = onnx.version_converter.convert_version(model, 19)
    return model


def extract_head(model):
    names = tuple(name for _, name in HEAD_OUTPUTS)
    if tuple(value.name for value in model.graph.output) == names:
        head = model
    else:
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        sources = [source for source, _ in HEAD_OUTPUTS]
        values = {value.name for value in (*model.graph.value_info, *model.graph.output)}
        if missing := [name for name in sources if name not in values]:
            raise ValueError(f"缺少 YOLO26n-seg 检测头张量 {missing}")
        # 在解码、TopK 和 Gather 之前取出各分支。
        head = onnx.utils.Extractor(model).extract_model(
            [value.name for value in model.graph.input], sources,
        )
        for value, (source, name) in zip(head.graph.output, HEAD_OUTPUTS):
            if source != name:
                head.graph.node.append(helper.make_node("Cast", [source], [name], to=TensorProto.FLOAT))
                value.name = name
                value.type.tensor_type.elem_type = TensorProto.FLOAT
    shapes = tuple(
        tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        for value in head.graph.output
    )
    if shapes != HEAD_SHAPES:
        raise ValueError(f"预期 YOLO26n-seg 固定 640×640 的 COCO 检测头，实际输出 {shapes}")
    onnx.checker.check_model(head, full_check=True)
    return head


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx_path")
    parser.add_argument("--output", default="yolo26n_seg_rk3588.rknn")
    parser.add_argument("--dtype", choices=["fp", "i8"], default="fp")
    parser.add_argument("--dataset", help="INT8 calibration dataset txt file")
    parser.add_argument("--packed-output", action="store_true", help="保留原始模型输出，用于对照旧转换路径")
    args = parser.parse_args()
    if args.dtype == "i8" and args.dataset is None:
        parser.error("INT8 conversion requires --dataset")
    return args


def build_rknn(onnx_path, output_path, dataset_path, *, verify=None):
    rknn = RKNN(verbose=True)
    try:
        print("--> Config model", flush=True)
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform="rk3588",
            quantized_dtype="w8a8",
            disable_rules=["seperate_conv_rs_split"],
        )
        if ret != 0:
            raise RuntimeError("rknn.config failed")

        print("--> Load ONNX model", flush=True)
        ret = rknn.load_onnx(model=str(onnx_path))
        if ret != 0:
            raise RuntimeError("rknn.load_onnx failed")

        print("--> Build RKNN model", flush=True)
        ret = rknn.build(
            do_quantization=dataset_path is not None,
            dataset=str(dataset_path) if dataset_path is not None else None,
        )
        if ret != 0:
            raise RuntimeError("rknn.build failed")

        print("--> Export RKNN model", flush=True)
        ret = rknn.export_rknn(str(output_path))
        if ret != 0:
            raise RuntimeError("rknn.export_rknn failed")
        if verify is not None:
            verify(rknn)
    finally:
        rknn.release()


def main():
    args = parse_args()
    original_dir = Path.cwd()
    onnx_path = Path(args.onnx_path).resolve(strict=True)
    output = Path(args.output)
    output_path = output.parent.resolve() / output.name
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)
    if output_path.resolve() == onnx_path:
        raise ValueError("输出路径必须与输入模型不同")
    if output_path.suffix.lower() != ".rknn":
        raise ValueError("--output 须以 .rknn 结尾")

    dataset_path = None
    if args.dtype == "i8":
        dataset_path = Path(args.dataset).resolve(strict=True)
        if not dataset_path.is_file():
            raise FileNotFoundError(dataset_path)
    model = load_onnx(onnx_path)
    if not args.packed_output:
        model = extract_head(model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Toolkit 在当前目录写优化快照。独立目录使并行任务各自清理临时文件。
    with TemporaryDirectory(prefix=".rknn-build-", dir=output_path.parent) as directory:
        staged_output = Path(directory) / output_path.name
        prepared_onnx = Path(directory) / "yolo26n-seg.onnx"
        onnx.save(model, prepared_onnx)
        os.chdir(directory)
        try:
            build_rknn(prepared_onnx, staged_output, dataset_path)
        finally:
            os.chdir(original_dir)
        os.replace(staged_output, output_path)

    print(f"RKNN model saved to {output_path}")


if __name__ == "__main__":
    main()
