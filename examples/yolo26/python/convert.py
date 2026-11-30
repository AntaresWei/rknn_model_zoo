"""将 YOLO26 检测 ONNX 转换为 Model Zoo 推理示例使用的 RKNN。"""

import argparse
import os
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
MODEL_ZOO_DIR = EXAMPLE_DIR.parents[1]
DATASET_PATH = MODEL_ZOO_DIR / "datasets" / "COCO" / "coco_subset_20.txt"
DEFAULT_RKNN_PATH = EXAMPLE_DIR / "model" / "yolo26.rknn"
CALIBRATION_SAMPLES = 128

# 保留分数和已解码的框，现有推理示例在 CPU 上执行阈值筛选和 TopK。
YOLO26_OUTPUTS = ["/model.23/Sigmoid_output_0", "/model.23/Mul_2_output_0"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx_model", type=Path)
    parser.add_argument("platform", help="目标平台，例如 rk3588")
    parser.add_argument("dtype", nargs="?", default="i8", choices=("i8", "fp"),
                        help="i8 使用校准数据，fp 导出 FP16（默认 i8）")
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_RKNN_PATH)
    parser.add_argument("--dataset", type=Path,
                        help="INT8 校准列表，或固定抽样至多 128 张图片的目录")
    args = parser.parse_args()
    if args.dataset is not None and args.dtype != "i8":
        parser.error("--dataset 只用于 INT8 量化")
    return args


def prepare_calibration(dataset, onnx_path, work_dir):
    if dataset.is_file():
        return dataset
    if not dataset.is_dir():
        raise FileNotFoundError(dataset)

    import cv2
    import onnx

    sys.path.insert(0, str(MODEL_ZOO_DIR))
    from py_utils.coco_utils import COCO_test_helper

    inputs = onnx.load(onnx_path, load_external_data=False).graph.input
    if len(inputs) != 1:
        raise ValueError("图片目录校准需要单输入 ONNX")
    shape = [dim.dim_value for dim in inputs[0].type.tensor_type.shape.dim]
    if len(shape) != 4 or shape[:2] != [1, 3] or min(shape[2:]) <= 0:
        raise ValueError(f"图片目录校准需要固定的 [1,3,H,W] 输入，实际为 {shape}")

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted(path for path in dataset.iterdir() if path.suffix.lower() in extensions and path.is_file())
    if not images:
        raise ValueError(f"校准目录中缺少可用图片：{dataset}")
    selected = Random(0).sample(images, min(CALIBRATION_SAMPLES, len(images)))
    print(f"校准集：从 {len(images)} 张图片选取 {len(selected)} 张（seed=0）", flush=True)
    helper = COCO_test_helper()
    calibration_dir = work_dir / "calibration"
    calibration_dir.mkdir()
    listing = calibration_dir / "dataset.txt"
    with listing.open("w", encoding="utf-8") as file:
        for index, path in enumerate(selected):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"无法读取校准图片：{path}")
            # 与检测示例使用相同的等比缩放和黑色补边，像素归一化由 Toolkit 执行。
            padded = helper.letter_box(image, tuple(shape[2:]), pad_color=(0, 0, 0))
            name = f"{index:04d}.png"
            if not cv2.imwrite(str(calibration_dir / name), padded):
                raise OSError(f"无法写入校准图片：{name}")
            file.write(f"./{name}\n")
    return listing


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
    dataset = None
    if args.dtype == "i8":
        dataset = (args.dataset or DATASET_PATH).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    original_dir = Path.cwd()
    # 在当前任务的临时目录构建，随任务清理 Toolkit 生成的中间文件。
    with TemporaryDirectory(prefix=".rknn-build-", dir=output.parent) as directory:
        work_dir = Path(directory)
        staged = work_dir / output.name
        if dataset is not None:
            dataset = prepare_calibration(dataset, onnx_path, work_dir)
        os.chdir(directory)
        try:
            export_model(onnx_path, args.platform, dataset, staged)
        finally:
            os.chdir(original_dir)
        staged.replace(output)
    print(f"RKNN model saved to {output}")


if __name__ == "__main__":
    main()
