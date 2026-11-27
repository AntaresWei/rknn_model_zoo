r"""
将现有 ONNX 转换到指定 opset，默认 19。

stem='yolo26n-seg'
python convert_onnx_opset.py \
  "../${stem}.onnx" \
  -o "./export_rknn/${stem}-op19.onnx"
"""

import argparse
import math
import os
import sys
from heapq import heapify, heappop, heappush
from pathlib import Path
from tempfile import TemporaryDirectory


def sort_graph_nodes(graph):
    nodes = list(graph.node)
    available = {value.name for value in graph.input}
    available.update(value.name for value in graph.initializer)
    available.update(value.values.name for value in graph.sparse_initializer)

    producers = {}
    for index, node in enumerate(nodes):
        for name in filter(None, node.output):
            if name in producers:
                raise ValueError(f"张量 {name!r} 有多个生产节点")
            producers[name] = index

    consumers = [[] for _ in nodes]
    pending = []
    for index, node in enumerate(nodes):
        dependencies = set()
        for name in filter(None, node.input):
            if name in available:
                continue
            if name not in producers:
                raise ValueError(f"节点 {node.name or node.op_type!r} 的输入 {name!r} 缺少来源")
            dependencies.add(producers[name])
        pending.append(len(dependencies))
        for producer in dependencies:
            consumers[producer].append(index)

    # 优先保留原图的节点顺序，避免移动已经可以执行的无关节点。
    ready = [index for index, count in enumerate(pending) if count == 0]
    heapify(ready)
    ordered = []
    while ready:
        index = heappop(ready)
        ordered.append(nodes[index])
        for consumer in consumers[index]:
            pending[consumer] -= 1
            if pending[consumer] == 0:
                heappush(ready, consumer)

    if len(ordered) != len(nodes):
        raise ValueError("主图包含循环依赖，无法完成拓扑排序")
    del graph.node[:]
    graph.node.extend(ordered)


def standard_opset(model):
    versions = [item.version for item in model.opset_import
                if item.domain in ("", "ai.onnx")]
    if len(versions) != 1:
        raise ValueError("模型必须有一个明确的 ONNX 标准域 opset")
    return versions[0]


def print_tensors(model):
    for label, values in (("输入", model.graph.input), ("输出", model.graph.output)):
        for value in values:
            tensor = value.type.tensor_type
            shape = [
                dim.dim_value if dim.HasField("dim_value") else dim.dim_param or "?"
                for dim in tensor.shape.dim
            ] if tensor.HasField("shape") else "?"
            print(f"{label} {value.name}  shape={shape}")


def compare_outputs(source, converted, input_npz, rtol, atol):
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    original, result = [
        ort.InferenceSession(str(path), sess_options=options,
                             providers=["CPUExecutionProvider"])
        for path in (source, converted)
    ]
    input_names = {value.name for value in original.get_inputs()}
    if input_names != {value.name for value in result.get_inputs()}:
        raise ValueError("转换前后的输入名称不一致")
    output_names = [value.name for value in original.get_outputs()]
    if set(output_names) != {value.name for value in result.get_outputs()}:
        raise ValueError("转换前后的输出名称不一致")

    with np.load(input_npz, allow_pickle=False) as arrays:
        if input_names != set(arrays.files):
            raise ValueError(f"NPZ 的键必须与 ONNX 输入名一致，预期 {sorted(input_names)}")
        inputs = {name: arrays[name] for name in input_names}

    before = original.run(output_names, inputs)
    after = result.run(output_names, inputs)
    mismatches = []
    for name, expected, actual in zip(output_names, before, after):
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            mismatches.append(f"{name} 的 shape 或 dtype 发生变化")
            continue
        if np.issubdtype(expected.dtype, np.inexact):
            # 提升精度后计算误差，避免 FP16 相减溢出。
            precision = np.result_type(expected.dtype, np.float64)
            expected = expected.astype(precision, copy=False)
            actual = actual.astype(precision, copy=False)
            finite = np.isfinite(expected).all() and np.isfinite(actual).all()
            passed = finite and np.allclose(actual, expected, rtol=rtol, atol=atol)
            error = np.max(np.abs(actual - expected), initial=0) if finite else float("inf")
            print(f"对比 {name}  最大绝对误差={error:.6g}  {'通过' if passed else '失败'}")
        else:
            passed = np.array_equal(actual, expected)
            print(f"对比 {name}  {'通过' if passed else '失败'}")
        if not passed:
            mismatches.append(name)
    if mismatches:
        raise ValueError("输出对比失败：" + ", ".join(mismatches))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="原始 ONNX 文件")
    parser.add_argument("-o", "--output", type=Path, help="输出文件，默认在原文件名后加 -op19 等后缀")
    parser.add_argument("--target-opset", type=int, default=19)
    parser.add_argument("--input-npz", type=Path, help="可选。预处理后的输入张量，键名为 ONNX 输入名")
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    if args.target_opset < 1:
        parser.error("--target-opset 必须是正整数")
    if not all(math.isfinite(value) and value >= 0 for value in (args.rtol, args.atol)):
        parser.error("--rtol 和 --atol 必须是有限非负数")

    source = args.source.resolve()
    output = args.output or source.with_name(f"{source.stem}-op{args.target_opset}.onnx")
    if output.resolve() == source:
        parser.error("输出路径必须与输入路径不同")
    if output.exists() or output.is_symlink():
        parser.error(f"输出文件已存在，请另选文件名：{output}")

    stage = "导入 ONNX 依赖"
    try:
        import onnx
        from onnx import version_converter

        stage = "校验并读取原始 ONNX"
        try:
            onnx.checker.check_model(str(source))
        except onnx.checker.ValidationError as exc:
            if "Nodes in a graph must be topologically sorted" not in str(exc):
                raise
            # 部分 FP16 导出会将 Cast 追加到末尾，消费者可能已在前面引用其输出。
            stage = "重排并校验原始 ONNX 主图"
            original = onnx.load(str(source))
            sort_graph_nodes(original.graph)
            onnx.checker.check_model(original)
            print("已重排原始 ONNX 主图并通过校验")
        else:
            original = onnx.load(str(source))
        current = standard_opset(original)
        print(f"ONNX 标准域 opset  {current} -> {args.target_opset}")

        stage = "转换算子版本"
        converted = version_converter.convert_version(original, args.target_opset)
        if standard_opset(converted) != args.target_opset:
            raise ValueError("产物的标准域 opset 与目标版本不一致")

        stage = "保存并校验转换后的 ONNX"
        output.parent.mkdir(parents=True, exist_ok=True)
        # 在同一文件系统中暂存，验证通过后再发布正式文件。
        with TemporaryDirectory(prefix=".onnx-", dir=output.parent) as temp:
            staged = Path(temp) / output.name
            onnx.save(converted, str(staged))
            onnx.checker.check_model(str(staged))
            print_tensors(converted)
            if args.input_npz is not None:
                stage = "比较转换前后的输出"
                compare_outputs(source, staged, args.input_npz, args.rtol, args.atol)
            stage = "写入输出文件"
            # 硬链接可原子发布文件，目标已存在时立即失败。
            os.link(staged, output)
        print(f"已保存 {output}")
        if args.input_npz is None:
            print("已通过 ONNX 结构检查。可用 --input-npz 执行数值对比。")
        return 0
    except Exception as exc:
        print(f"{stage}失败（{type(exc).__name__}）：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
