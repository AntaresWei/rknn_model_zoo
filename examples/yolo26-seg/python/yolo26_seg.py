"""在 RK3588 上运行 YOLO26n-seg FP16 或 INT8，支持四张量 CPU 解码。"""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

MODEL_ZOO_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(MODEL_ZOO_DIR))
from py_utils.segmentation import INPUT_SIZE, infer, preprocess

STRIDES = (8, 16, 32)
NUM_CLASSES = 80
MAX_DET = 300
NUM_CANDIDATES = sum((INPUT_SIZE // stride) ** 2 for stride in STRIDES)
HEAD_SHAPES = (
    (1, 4, NUM_CANDIDATES),
    (1, NUM_CLASSES, NUM_CANDIDATES),
    (1, 32, NUM_CANDIDATES),
    (1, 32, 160, 160),
)
PACKED_SHAPES = ((1, MAX_DET, 38), HEAD_SHAPES[-1])
COCO_LABELS = MODEL_ZOO_DIR / "examples" / "yolo26" / "model" / "coco_80_labels_list.txt"


def grid():
    anchors, strides = [], []
    for stride in STRIDES:
        size = INPUT_SIZE // stride
        rows, cols = np.indices((size, size), dtype=np.float32)
        anchors.append(np.column_stack((cols.ravel(), rows.ravel())) + 0.5)
        strides.append(np.full((size * size, 1), stride, dtype=np.float32))
    return np.concatenate(anchors), np.concatenate(strides)


def decoded_outputs(outputs, min_confidence=None):
    shapes = tuple(value.shape for value in outputs)
    if shapes not in (PACKED_SHAPES, HEAD_SHAPES):
        raise ValueError(f"YOLO26n-seg 输出形状不匹配：{shapes}")
    if any(value.dtype.kind != "f" for value in outputs):
        raise ValueError("输入后处理的 RKNN 输出须先按各自的量化参数反量化")
    if shapes == PACKED_SHAPES:
        return outputs

    distances, probabilities, coefficients, proto = outputs
    scores = probabilities[0].T
    # 分两次 TopK，与原 ONNX 的候选筛选一致。部署时可提前去除低于阈值的候选。
    per_anchor = scores.max(axis=1)
    candidates = np.flatnonzero(per_anchor > min_confidence) if min_confidence is not None else np.arange(len(scores))
    anchors = candidates[np.argsort(-per_anchor[candidates], kind="stable")[:MAX_DET]]
    top_scores = scores[anchors].ravel()
    ranked = np.argsort(-top_scores, kind="stable")[:MAX_DET]
    if min_confidence is not None:
        ranked = ranked[top_scores[ranked] > min_confidence]
    local_anchors, classes = np.divmod(ranked, NUM_CLASSES)
    indices = anchors[local_anchors]

    centers, strides = grid()
    centers = centers[indices]
    offsets = distances[0].T[indices].astype(np.float32)
    # YOLO26 的四个回归值已是边距，可直接以网格中心和步长还原像素坐标。
    corners = np.column_stack((centers - offsets[:, :2], centers + offsets[:, 2:])) * strides[indices]
    rows = np.column_stack((corners, top_scores[ranked], classes.astype(np.float32),
                            coefficients[0].T[indices]))
    return rows[None], proto


def instances(outputs, image_shape, content_rect, confidence):
    rows, prototypes = decoded_outputs(outputs, min_confidence=confidence)
    left, top, resized_width, resized_height = content_rect
    height, width = image_shape[:2]
    scale = np.array((width / resized_width, height / resized_height), dtype=np.float32)
    proto = prototypes[0].astype(np.float32, copy=False)
    channels, proto_height, proto_width = proto.shape
    flat_proto = proto.reshape(channels, -1)
    for row in rows[0, rows[0, :, 4] > confidence]:
        label = row[5]
        if not 0 <= label < NUM_CLASSES or label != np.floor(label) or not np.isfinite(row[:4]).all():
            continue
        class_id = int(label)
        box = (row[:4].astype(np.float32).reshape(2, 2) - (left, top)) * scale
        box = np.clip(box, (0, 0), (width, height))
        (x1, y1), (x2, y2) = np.ceil(box).astype(int)
        if x2 <= x1 or y2 <= y1:
            print(f"无效框 class_id={class_id} score={row[4]:.4f} xyxy={row[:4].tolist()}")
            continue
        logits = (row[6:].astype(np.float32) @ flat_proto).reshape(proto_height, proto_width)
        logits = cv2.resize(logits, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        logits = logits[top:top + resized_height, left:left + resized_width]
        logits = cv2.resize(logits, (width, height), interpolation=cv2.INTER_LINEAR)
        mask = np.zeros((height, width), dtype=bool)
        mask[y1:y2, x1:x2] = logits[y1:y2, x1:x2] > 0
        if mask.any():
            yield class_id, float(row[4]), box.ravel(), mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--conf", default=0.25, type=float)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or args.output.resolve() in (args.model.resolve(), args.image.resolve()):
        parser.error("置信度阈值须介于 0 和 1，输出路径须与模型、输入图片不同")
    class_names = [line.strip() for line in COCO_LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(class_names) != NUM_CLASSES:
        raise ValueError(f"预期 {NUM_CLASSES} 个 COCO 类名，实际为 {len(class_names)}")
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"无法读取 {args.image}")
    input_tensor, content_rect = preprocess(image)
    outputs = infer(args.model, input_tensor)
    count = 0
    for class_id, score, box, mask in instances(outputs, image.shape, content_rect, args.conf):
        label = class_names[class_id]
        color = (45, 210, 80)
        image[mask] = image[mask] * 0.6 + np.asarray(color) * 0.4
        x1, y1, x2, y2 = np.rint(box).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{label} {score:.2f}", (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        print(f"{label} class_id={class_id} score={score:.6f} xyxy={box.round(2).tolist()} mask_pixels={mask.sum()}")
        count += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), image):
        raise OSError(f"无法写入 {args.output}")
    print(f"已保存 {args.output}，{count} 个实例")


if __name__ == "__main__":
    main()
