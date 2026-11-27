"""将 YOLO26n-seg 的坐标、分数、类别及掩码系数分开量化。"""

import argparse
import os
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper
from rknn.api import RKNN

MODEL_ZOO_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(MODEL_ZOO_DIR))
from py_utils.coco_utils import COCO_test_helper

OUTPUTS = (("boxes", 4), ("scores", 1), ("class_ids", 1), ("mask_coeffs", 32))


def split_outputs(model):
    graph = model.graph
    if [value.name for value in graph.output] != ["output0", "output1"]:
        raise ValueError("预期原始 YOLO26n-seg 双输出")
    producers = {name: node for node in graph.node for name in node.output}
    output_cast = producers["output0"]
    packed = producers[output_cast.input[0]]
    # 原图在 TopK 之前还做了一次拼接和拆分，这里为三路特征各自保留转置。
    split = producers[producers[packed.input[0]].input[0]]
    transpose = producers[split.input[0]]
    merged = producers[transpose.input[0]]
    if (
        [n.op_type for n in (output_cast, packed, split, transpose, merged)]
        != ["Cast", "Concat", "Split", "Transpose", "Concat"]
        or len(packed.input) != len(OUTPUTS)
        or len(merged.input) != len(split.output) or len(split.output) != 3
        or list(transpose.attribute[0].ints) != [0, 2, 1]
        or helper.get_attribute_value(packed.attribute[0]) != -1
        or helper.get_attribute_value(merged.attribute[0]) != 1
        or helper.get_attribute_value(split.attribute[0]) != -1
    ):
        raise ValueError("模型的检测头结构与此转换脚本不匹配")

    proto = onnx.ValueInfoProto()
    proto.CopyFrom(graph.output[1])
    removed_outputs = {n.output[0] for n in (output_cast, packed, transpose, merged)}
    nodes = []
    for node in graph.node:
        if node == split:
            nodes.extend(
                helper.make_node("Transpose", [source], [target], perm=[0, 2, 1],
                                 name=f"{split.name}_{index}")
                for index, (source, target) in enumerate(zip(merged.input, split.output))
            )
        elif node.output[0] not in removed_outputs:
            nodes.append(node)

    outputs = []
    for source, (name, width) in zip(packed.input, OUTPUTS):
        nodes.append(helper.make_node("Cast", [source], [name], to=TensorProto.FLOAT,
                                      name=f"export_{name}"))
        outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 300, width]))

    del graph.node[:]
    graph.node.extend(nodes)
    del graph.output[:]
    graph.output.extend([*outputs, proto])
    onnx.checker.check_model(model, full_check=True)
    return model


def padded_image(path, shape):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"无法读取图片 {path}")
    return COCO_test_helper().letter_box(image, shape, (114, 114, 114))


def verify_onnx(source, split, image):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    tensor = image.transpose(2, 0, 1)[None].astype(np.float32) / 255
    feeds = {"images": tensor}
    original = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    separate = ort.InferenceSession(str(split), options, providers=["CPUExecutionProvider"])
    packed, proto = original.run(None, feeds)
    *detections, separate_proto = separate.run(None, feeds)
    np.testing.assert_array_equal(np.concatenate(detections, axis=-1), packed)
    np.testing.assert_array_equal(separate_proto, proto)
    print("ONNX 对照通过，拆分后重新拼接的检测结果和掩码原型与原图逐元素一致", flush=True)


def check_simulator(rknn, image, conf):
    if rknn.init_runtime() != 0:
        raise RuntimeError("RKNN 模拟器初始化失败")
    outputs = rknn.inference(inputs=[image[None]], data_format=["nhwc"])
    shapes = [(1, 300, width) for _, width in OUTPUTS] + [(1, 32, 160, 160)]
    if outputs is None or [value.shape for value in outputs] != shapes:
        raise ValueError("RKNN 模拟器的输出形状与拆分模型不一致")
    boxes, scores, class_ids, coeffs, proto = outputs
    if not all(np.isfinite(value).all() for value in (boxes, scores, class_ids, coeffs, proto)):
        raise ValueError("RKNN 输出中有非有限值")
    selected = scores[0, :, 0] >= conf
    if not selected.any():
        raise ValueError(f"RKNN 模拟器在阈值 {conf} 下无检出，最高分 {scores.max():.6f}")
    print(f"RKNN 模拟器在阈值 {conf} 下检出 {selected.sum()} 个实例", flush=True)
    for label, score in zip(class_ids[0, selected, 0], scores[0, selected, 0]):
        print(f"类别 {round(float(label))}，分数 {score:.6f}", flush=True)


def main():
    model_dir = MODEL_ZOO_DIR.parent / "rknn_trans" / "yolo11-seg"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="COCO images/val2017 目录")
    parser.add_argument("--onnx", type=Path, default=model_dir / "yolo26n-seg-op19.onnx")
    parser.add_argument("--output", type=Path,
                        default=model_dir / "export_rknn" / "yolo26n-seg-rk3588-int8-split.rknn")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-image", type=Path, help="用该图校验 ONNX 并运行 INT8 模拟器")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    images = sorted(args.images.glob("*.jpg"))
    if not 0 < args.samples <= len(images):
        parser.error(f"--samples 须为正数且不超过 JPEG 数量（{len(images)}）")
    output = args.output.absolute()
    if output.suffix != ".rknn" or output.exists():
        parser.error("--output 须为尚未存在的 .rknn 文件")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    model = split_outputs(onnx.load(args.onnx))
    source = args.onnx.resolve()
    _, _, height, width = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    shape = (height, width)
    check_image = None if args.check_image is None else cv2.cvtColor(
        padded_image(args.check_image, shape), cv2.COLOR_BGR2RGB
    )

    original_dir = Path.cwd()
    with TemporaryDirectory(prefix=".rknn-split-", dir=output.parent) as directory:
        work = Path(directory)
        split = work / "split.onnx"
        onnx.save(model, split)
        if check_image is not None:
            verify_onnx(source, split, check_image)
        dataset = work / "dataset.txt"
        with dataset.open("w", encoding="utf-8") as listing:
            for sample in Random(args.seed).sample(images, args.samples):
                image = padded_image(sample, shape)
                name = f"{sample.stem}.png"
                if not cv2.imwrite(str(work / name), image):
                    raise OSError(f"无法写入校准图片 {name}")
                listing.write(f"./{name}\n")

        print(f"校准图片 {args.samples} 张，seed={args.seed}", flush=True)
        os.chdir(work)
        try:
            rknn = RKNN(verbose=False)
            try:
                if rknn.config(target_platform="rk3588", mean_values=[[0, 0, 0]],
                               std_values=[[255, 255, 255]], quantized_dtype="w8a8",
                               disable_rules=["seperate_conv_rs_split"]) != 0:
                    raise RuntimeError("RKNN 配置失败")
                if rknn.load_onnx(model=str(split)) != 0:
                    raise RuntimeError("RKNN 加载拆分 ONNX 失败")
                if rknn.build(do_quantization=True, dataset=str(dataset)) != 0:
                    raise RuntimeError("RKNN INT8 构建失败")
                staged = work / output.name
                if rknn.export_rknn(str(staged)) != 0:
                    raise RuntimeError("RKNN 导出失败")
                if check_image is not None:
                    check_simulator(rknn, check_image, args.conf)
            finally:
                rknn.release()
        finally:
            os.chdir(original_dir)
        os.link(staged, output)
    print(f"已保存 {output}")


if __name__ == "__main__":
    main()
