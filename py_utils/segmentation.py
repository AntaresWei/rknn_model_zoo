"""YOLO 分割示例共用的图像预处理与 RKNNLite 调用。"""

import cv2


INPUT_SIZE = 640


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
    # RKNN 转换时已配置除以 255，板端传入原始 uint8 像素。
    return rgb[None], (left, top, resized_width, resized_height)


def infer(model_path, input_tensor):
    from rknnlite.api import RKNNLite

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
