"""将 YOLO26n-seg 导出为分开量化的 RK3588 INT8 模型。"""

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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from py_utils.coco_utils import COCO_test_helper
from py_utils.segmentation import preprocess
from yolo26_seg import HEAD_SHAPES, decoded_outputs, instances

OUTPUTS = (("boxes", 4), ("scores", 1), ("class_ids", 1), ("mask_coeffs", 32))


def extract_head(model):
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    tensors = (
        ("/model.23/Concat_output_0", "distances"),
        ("/model.23/Sigmoid_output_0", "scores"),
        ("/model.23/Concat_2_output_0", "mask_coeffs"),
        ("output1", "output1"),
    )
    shapes = {
        value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)
        for value in (*model.graph.value_info, *model.graph.output)
    }
    if tuple(shapes.get(source) for source, _ in tensors) != HEAD_SHAPES:
        raise ValueError("预期 YOLO26n-seg 固定 640×640 的 COCO 检测头")
    # 截在网格加减和像素步长乘法前，一并移出 TopK 和按索引取框、取系数。
    head = onnx.utils.Extractor(model).extract_model(
        [value.name for value in model.graph.input], [source for source, _ in tensors],
    )
    for value, (source, name) in zip(head.graph.output, tensors):
        if source != name:
            head.graph.node.append(helper.make_node("Cast", [source], [name], to=TensorProto.FLOAT))
            value.name = name
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    onnx.checker.check_model(head, full_check=True)
    return head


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


def verify_onnx(source, split, image, cpu_decode, conf):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    tensor = image.transpose(2, 0, 1)[None].astype(np.float32) / 255
    feeds = {"images": tensor}
    original = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    separate = ort.InferenceSession(str(split), options, providers=["CPUExecutionProvider"])
    packed, proto = original.run(None, feeds)
    outputs = separate.run(None, feeds)
    if cpu_decode:
        rows, separate_proto = decoded_outputs(outputs, min_confidence=conf)
        expected = packed[0, packed[0, :, 4] > conf]
        np.testing.assert_array_equal(rows[0, :, 5:], expected[:, 5:])
        # 原图在 TopK 分数输出和坐标计算中仍有 FP16 舍入。
        np.testing.assert_allclose(rows[0, :, 4], expected[:, 4], atol=5e-4, rtol=0)
        np.testing.assert_allclose(rows[0, :, :4], expected[:, :4], atol=0.6, rtol=1e-3)
        print(f"ONNX 对照通过，阈值 {conf} 以上的类别和掩膜系数一致，分数和坐标通过误差校验", flush=True)
    else:
        *detections, separate_proto = outputs
        np.testing.assert_array_equal(np.concatenate(detections, axis=-1), packed)
        print("ONNX 对照通过，重新拼接的检测结果与原图逐元素一致", flush=True)
    np.testing.assert_array_equal(separate_proto, proto)
    return packed, proto


def check_simulator(rknn, image, conf, cpu_decode, original, reference):
    if rknn.init_runtime() != 0:
        raise RuntimeError("RKNN 模拟器初始化失败")
    outputs = rknn.inference(inputs=[image[None]], data_format=["nhwc"])
    if cpu_decode:
        if outputs is None or not all(np.isfinite(value).all() for value in outputs):
            raise ValueError("RKNN 模拟器输出无效")
        _, content_rect = preprocess(original)
        sim = list(instances(outputs, original.shape, content_rect, conf))
        if not sim:
            raise ValueError(f"RKNN 模拟器在阈值 {conf} 下无有效掩膜，最高分 {outputs[1].max():.6f}")
        expected = list(instances(reference, original.shape, content_rect, conf))
        print(f"RKNN 模拟器在阈值 {conf} 下生成 {len(sim)} 个有效掩膜", flush=True)
        for label, score, box, mask in sim:
            overlaps = [
                np.count_nonzero(mask & reference_mask) / np.count_nonzero(mask | reference_mask)
                for ref_label, _, _, reference_mask in expected if label == ref_label
            ]
            print(f"类别 {label}，分数 {score:.6f}，原图框 {box.round(2).tolist()}，"
                  f"同类最佳 ONNX 掩膜 IoU {max(overlaps, default=0):.2%}", flush=True)
        return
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
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-decode", action="store_true", help="输出原始边距、概率和掩膜系数，在 CPU 解码")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-image", type=Path, help="用该图校验 ONNX 并运行 INT8 模拟器")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    images = sorted(args.images.glob("*.jpg"))
    if not 0 < args.samples <= len(images):
        parser.error(f"--samples 须为正数且不超过 JPEG 数量（{len(images)}）")
    suffix = "cpu-decode" if args.cpu_decode else "split"
    output = (args.output or model_dir / "export_rknn" / f"yolo26n-seg-rk3588-int8-{suffix}.rknn").absolute()
    if output.suffix != ".rknn" or output.exists():
        parser.error("--output 须为尚未存在的 .rknn 文件")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    source = args.onnx.resolve()
    model = onnx.load(source)
    model = extract_head(model) if args.cpu_decode else split_outputs(model)
    _, _, height, width = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    shape = (height, width)
    if args.check_image is not None:
        original = cv2.imread(str(args.check_image))
        if original is None:
            raise ValueError(f"无法读取图片 {args.check_image}")
        check_image = preprocess(original)[0][0]

    original_dir = Path.cwd()
    with TemporaryDirectory(prefix=".rknn-split-", dir=output.parent) as directory:
        work = Path(directory)
        split = work / "split.onnx"
        onnx.save(model, split)
        if args.check_image is not None:
            reference = verify_onnx(source, split, check_image, args.cpu_decode, args.conf)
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
                if args.check_image is not None:
                    check_simulator(rknn, check_image, args.conf, args.cpu_decode, original, reference)
            finally:
                rknn.release()
        finally:
            os.chdir(original_dir)
        os.link(staged, output)
    print(f"已保存 {output}")


if __name__ == "__main__":
    main()
