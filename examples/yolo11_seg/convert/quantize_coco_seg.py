"""用 COCO 验证集图片校准 YOLO 分割模型，导出 RK3588 INT8 RKNN。"""

import argparse
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import onnx

CONVERT_DIR = Path(__file__).resolve().parent
MODEL_ZOO_DIR = CONVERT_DIR.parents[2]
sys.path.insert(0, str(MODEL_ZOO_DIR))
from py_utils.coco_utils import COCO_test_helper


def input_size(onnx_path):
    graph = onnx.load(onnx_path, load_external_data=False).graph
    if len(graph.input) != 1:
        raise ValueError("校准脚本需要一个图像输入")
    shape = [dim.dim_value for dim in graph.input[0].type.tensor_type.shape.dim]
    if len(shape) != 4 or shape[:2] != [1, 3] or min(shape[2:]) <= 0:
        raise ValueError(f"模型输入须为固定的 NCHW [1, 3, H, W]，实际为 {shape}")
    return tuple(shape[2:])


def main():
    seg_dir = MODEL_ZOO_DIR.parent / "rknn_trans" / "yolo11-seg"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="COCO images/val2017 目录")
    parser.add_argument("--onnx", type=Path, default=seg_dir / "yolo26n-seg-op19.onnx")
    parser.add_argument("--output", type=Path,
                        default=seg_dir / "export_rknn" / "yolo26n-seg-op19-rk3588-int8.rknn")
    parser.add_argument("--samples", type=int, default=128, help="校准图片数，默认 128")
    parser.add_argument("--seed", type=int, default=0, help="随机采样种子，默认 0")
    args = parser.parse_args()

    images = sorted(args.images.glob("*.jpg"))
    if not 0 < args.samples <= len(images):
        parser.error(f"--samples 须为正数且不超过目录中的 JPEG 数量（{len(images)}）")
    selected = Random(args.seed).sample(images, args.samples)
    shape = input_size(args.onnx)
    coco = COCO_test_helper()
    cv2.setNumThreads(1)

    print(f"从 {len(images)} 张图片选取 {len(selected)} 张校准（seed={args.seed}）", flush=True)
    with TemporaryDirectory(prefix=".coco-calibration-") as directory:
        calibration_dir = Path(directory)
        dataset = calibration_dir / "dataset.txt"
        with dataset.open("w", encoding="utf-8") as listing:
            for source in selected:
                image = cv2.imread(str(source))
                if image is None:
                    raise ValueError(f"无法读取校准图片 {source}")
                # 先完成等比缩放和补边，避免 Toolkit 拉伸原图到模型输入尺寸。
                prepared = calibration_dir / f"{source.stem}.png"
                padded = coco.letter_box(image, new_shape=shape, pad_color=(114, 114, 114))
                if not cv2.imwrite(str(prepared), padded):
                    raise OSError(f"无法写入校准图片 {prepared}")
                listing.write(f"./{prepared.name}\n")

        subprocess.run(
            [
                sys.executable, str(CONVERT_DIR / "convert_yolo11_seg.py"), str(args.onnx),
                "--dtype", "i8", "--dataset", str(dataset), "--output", str(args.output),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
