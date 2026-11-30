# YOLO26n-seg on RK3588

此示例运行 COCO 80 类实例分割，固定输入为 640 × 640。Python 和 C++ 使用相同的模型与后处理，输出图保留原图尺寸。

## 板端单图推理

在 `/projects/yolo-seg` 下执行。运行新版 FP16 时，将 `precision` 改为 `fp-cpu-decode`。

```bash
example=rknn_model_zoo/examples/yolo26-seg
precision=int8
.venv/bin/python "$example/python/yolo26_seg.py" \
  --model "weights/coco/yolo26n-seg-coco-rk3588-$precision.rknn" \
  --image data/coco-000000014007.jpg \
  --output "$example/result/coco-${precision}-python.png"
```

编译 C++ 需要 CMake、C++17、OpenCV 开发库和 RKNN 运行库。在同一目录执行以下命令。

```bash
example=rknn_model_zoo/examples/yolo26-seg
precision=int8
cmake -S "$example/cpp" -B "$example/cpp/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$example/cpp/build" -j2
"$example/cpp/build/rknn_yolo26_seg_demo" \
  --model "weights/coco/yolo26n-seg-coco-rk3588-$precision.rknn" \
  --image data/coco-000000014007.jpg \
  --output "$example/result/coco-${precision}-cpp.png"
```

两个入口都支持 `--conf`，默认置信度阈值为 `0.25`。终端会打印类别、置信度、原图框坐标和掩膜像素数。

## 模型输出

| 版本 | RKNN 输出 | CPU 上的处理 |
| --- | --- | --- |
| FP16 / INT8，默认转换 | `[1, 4, 8400]` 四边距离、`[1, 80, 8400]` 类别分数、`[1, 32, 8400]` 掩膜系数及 `[1, 32, 160, 160]` 掩膜原型 | 执行两次 TopK，按网格解码坐标，再重建掩膜 |
| 原版 FP16 | `[1, 300, 38]` 已解码检测行和 `[1, 32, 160, 160]` 掩膜原型 | 筛选分数并重建掩膜 |

INT8 使用 RKNN 运行库按张量反量化。两个版本都沿用 YOLO26 的端到端候选筛选方式。坐标和掩膜会去掉预处理补边并映射回原图。

## 从 ONNX 转换

在安装了 RKNN Toolkit2 2.5.0 的转换环境中执行。FP16 和 INT8 默认在坐标解码和 TopK 之前截取四个张量。转换脚本会将高于 19 的 ONNX opset 转为 19。

```bash
example=rknn_model_zoo/examples/yolo26-seg
python "$example/convert/convert_rknn.py" weights/coco/yolo26n-seg-op19.onnx \
  --dtype fp --output weights/coco/yolo26n-seg-coco-rk3588-fp-cpu-decode.rknn

python "$example/convert/quantize_coco_seg.py" data/coco/images/val2017 \
  --onnx weights/coco/yolo26n-seg-op19.onnx --samples 128 \
  --output weights/coco/yolo26n-seg-coco-rk3588-int8-cpu-decode.rknn
```

板端推理时，将 `--model` 指向上面生成的模型文件。使用已有的校准列表时，可以直接调用 `convert_rknn.py --dtype i8 --dataset /path/to/calibration.txt`。复现原版双张量 FP16 时，给转换命令加上 `--packed-output`。
