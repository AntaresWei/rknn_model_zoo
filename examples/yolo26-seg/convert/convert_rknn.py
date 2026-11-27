"""将 ONNX 模型导出为面向 RK3588 的 FP16 或 INT8 RKNN。"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from rknn.api import RKNN


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx_path")
    parser.add_argument("--output", default="yolo26n_seg_rk3588.rknn")
    parser.add_argument("--dtype", choices=["fp", "i8"], default="fp")
    parser.add_argument("--dataset", help="INT8 calibration dataset txt file")
    args = parser.parse_args()
    if args.dtype == "i8" and args.dataset is None:
        parser.error("INT8 conversion requires --dataset")
    return args


def build_rknn(onnx_path, output_path, dataset_path):
    rknn = RKNN(verbose=True)
    try:
        print("--> Config model", flush=True)
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform="rk3588",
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

    dataset_path = None
    if args.dtype == "i8":
        dataset_path = Path(args.dataset).resolve(strict=True)
        if not dataset_path.is_file():
            raise FileNotFoundError(dataset_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Toolkit 在当前目录写优化快照。独立目录使并行任务各自清理临时文件。
    with TemporaryDirectory(prefix=".rknn-build-", dir=output_path.parent) as directory:
        staged_output = Path(directory) / output_path.name
        os.chdir(directory)
        try:
            build_rknn(onnx_path, staged_output, dataset_path)
        finally:
            os.chdir(original_dir)
        os.replace(staged_output, output_path)

    print(f"RKNN model saved to {output_path}")


if __name__ == "__main__":
    main()
