"""将 YOLO26 检测 ONNX 转换为 Model Zoo 推理示例使用的 RKNN。"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
MODEL_ZOO_DIR = EXAMPLE_DIR.parents[1]
DATASET_PATH = MODEL_ZOO_DIR / "datasets" / "COCO" / "coco_subset_20.txt"
DEFAULT_RKNN_PATH = EXAMPLE_DIR / "model" / "yolo26.rknn"

# 保留分数和已解码的框，现有推理示例在 CPU 上执行阈值筛选和 TopK。
YOLO26_OUTPUTS = ["/model.23/Sigmoid_output_0", "/model.23/Mul_2_output_0"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx_model", type=Path)
    parser.add_argument("platform", help="目标平台，例如 rk3588")
    parser.add_argument("dtype", nargs="?", default="i8", choices=("i8", "fp"),
                        help="i8 使用校准数据，fp 导出 FP16（默认 i8）")
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_RKNN_PATH)
    return parser.parse_args()


def export_model(onnx_path, platform, dataset, output):
    from rknn.api import RKNN

    rknn = RKNN(verbose=False)
    try:
        print("--> Config model", flush=True)
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform=platform,
        )
        if ret != 0:
            raise RuntimeError(f"rknn.config failed: {ret}")

        print(f"--> Load model with outputs {YOLO26_OUTPUTS}", flush=True)
        ret = rknn.load_onnx(model=str(onnx_path), outputs=YOLO26_OUTPUTS)
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {ret}")

        print("--> Build model", flush=True)
        ret = rknn.build(do_quantization=dataset is not None,
                         dataset=str(dataset) if dataset is not None else None)
        if ret != 0:
            raise RuntimeError(f"rknn.build failed: {ret}")

        print("--> Export RKNN model", flush=True)
        ret = rknn.export_rknn(str(output))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {ret}")
    finally:
        rknn.release()


def main():
    args = parse_args()
    onnx_path = args.onnx_model.resolve()
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)

    output = args.output.absolute()
    if output.resolve() == onnx_path:
        raise ValueError("输出路径必须与输入模型不同")
    dataset = DATASET_PATH if args.dtype == "i8" else None
    output.parent.mkdir(parents=True, exist_ok=True)
    original_dir = Path.cwd()
    # 在当前任务的临时目录构建，随任务清理 Toolkit 生成的中间文件。
    with TemporaryDirectory(prefix=".rknn-build-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        os.chdir(directory)
        try:
            export_model(onnx_path, args.platform, dataset, staged)
        finally:
            os.chdir(original_dir)
        staged.replace(output)
    print(f"RKNN model saved to {output}")


if __name__ == "__main__":
    main()
