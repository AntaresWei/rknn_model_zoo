"""Run the RK3588 YOLO11s-seg model built by convert.py on one image."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from rknnlite.api import RKNNLite


INPUT_SIZE = 640
STRIDES = (8, 16, 32)
CLASS_NAMES = ("gun", "inner_cover", "tank_cover", "tank_hole")
COLORS = ((30, 160, 240), (235, 155, 30), (45, 210, 80), (210, 80, 220))
OUTPUT_SHAPES = ((1, 64, 8400), (1, 4, 8400), (1, 32, 8400), (1, 32, 160, 160))


def preprocess(image):
    height, width = image.shape[:2]
    scale = INPUT_SIZE / max(height, width)
    resized_width = max(round(width * scale), 1)
    resized_height = max(round(height * scale), 1)
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    pad_width, pad_height = INPUT_SIZE - resized_width, INPUT_SIZE - resized_height
    left, top = pad_width // 2, pad_height // 2
    padded = cv2.copyMakeBorder(
        resized, top, pad_height - top, left, pad_width - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    # The RKNN model applies the division by 255 to these uint8 pixels.
    return rgb[None], (left, top, resized_width, resized_height)


def infer(model_path, input_tensor):
    rknn = RKNNLite()
    try:
        ret = rknn.load_rknn(str(model_path))
        if ret != 0:
            raise RuntimeError(f"load_rknn failed: {ret}")
        ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
        if ret != 0:
            raise RuntimeError(f"init_runtime failed: {ret}")
        outputs = rknn.inference(inputs=[input_tensor], data_format=["nhwc"])
        if outputs is None:
            raise RuntimeError("RKNN inference failed")
        return outputs
    finally:
        rknn.release()


def decode_boxes(regression, candidates):
    anchors, strides = [], []
    for stride in STRIDES:
        size = INPUT_SIZE // stride
        rows, cols = np.indices((size, size), dtype=np.float32)
        anchors.append(np.stack((cols.ravel(), rows.ravel()), axis=1) + 0.5)
        strides.append(np.full(size * size, stride, dtype=np.float32))
    centers = np.concatenate(anchors)[candidates]
    stride = np.concatenate(strides)[candidates, None]

    # DFL turns each 16-bin distribution into a distance to one box edge.
    logits = regression[0].T[candidates].reshape(-1, 4, 16)
    weights = np.exp(logits - logits.max(axis=2, keepdims=True))
    distances = (weights @ np.arange(16, dtype=np.float32)) / weights.sum(axis=2)
    corners = np.column_stack((centers - distances[:, :2], centers + distances[:, 2:]))
    return corners * stride


def postprocess(outputs, image_shape, content_rect, confidence=0.25, iou=0.45):
    shapes = tuple(output.shape for output in outputs)
    if shapes != OUTPUT_SHAPES:
        raise ValueError(f"Expected the four outputs from convert.py, got {shapes}")
    regression, class_scores, mask_coefficients, prototypes = outputs
    class_ids = class_scores[0].argmax(axis=0)
    scores = class_scores[0].max(axis=0)
    candidates = np.flatnonzero(scores > confidence)
    if candidates.size == 0:
        return

    boxes = decode_boxes(regression, candidates)
    classes = class_ids[candidates]
    selected_scores = scores[candidates]
    xywh = np.column_stack((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]))
    kept = []
    for class_id in np.unique(classes):
        indices = np.flatnonzero(classes == class_id)
        picks = cv2.dnn.NMSBoxes(
            xywh[indices].tolist(), selected_scores[indices].tolist(), confidence, iou,
        )
        kept.extend(indices[np.asarray(picks, dtype=np.intp).reshape(-1)])
    kept.sort(key=lambda index: selected_scores[index], reverse=True)

    left, top, resized_width, resized_height = content_rect
    height, width = image_shape[:2]
    scale = np.array([width / resized_width, height / resized_height], dtype=np.float32)
    proto = prototypes[0]
    proto_channels, proto_height, proto_width = proto.shape
    flat_proto = proto.reshape(proto_channels, -1)
    for index in kept[:300]:
        box = boxes[index].reshape(2, 2).copy()
        box -= (left, top)
        box *= scale
        np.clip(box, (0, 0), (width, height), out=box)
        (x1, y1), (x2, y2) = np.ceil(box).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue

        coefficients = mask_coefficients[0, :, candidates[index]]
        logits = (coefficients @ flat_proto).reshape(proto_height, proto_width)
        logits = cv2.resize(logits, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        logits = logits[top:top + resized_height, left:left + resized_width]
        logits = cv2.resize(logits, (width, height), interpolation=cv2.INTER_LINEAR)
        mask = np.zeros((height, width), dtype=bool)
        mask[y1:y2, x1:x2] = logits[y1:y2, x1:x2] > 0
        if mask.any():
            yield int(classes[index]), float(selected_scores[index]), box.ravel(), mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
        parser.error("--conf and --iou must be between 0 and 1")
    if args.output.resolve() == args.image.resolve():
        parser.error("--output must differ from --image")

    image = cv2.imread(str(args.image))
    if image is None:
        raise RuntimeError(f"Could not read {args.image}")
    input_tensor, content_rect = preprocess(image)
    outputs = infer(args.model, input_tensor)
    detections = postprocess(outputs, image.shape, content_rect, args.conf, args.iou)

    count = 0
    for class_id, score, box, mask in detections:
        color = COLORS[class_id]
        image[mask] = image[mask] * 0.60 + np.asarray(color, dtype=np.float32) * 0.40
        x1, y1, x2, y2 = np.floor(box).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASS_NAMES[class_id]} {score:.2f}"
        cv2.putText(image, label, (x1, max(y1 - 6, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        print(f"{label}  xyxy=({x1}, {y1}, {x2}, {y2})  mask_pixels={mask.sum()}")
        count += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), image):
        raise RuntimeError(f"Could not write {args.output}")
    print(f"Saved {args.output} ({count} instances)")


if __name__ == "__main__":
    main()
