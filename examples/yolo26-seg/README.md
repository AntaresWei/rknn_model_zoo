# YOLO26n-seg on RK3588

此示例运行 COCO 80 类实例分割，固定输入为 640 × 640。Python 和 C++ 使用相同的模型与后处理，输出图保留原图尺寸。

## 板端单图推理

在 `/projects/yolo-seg` 下执行，可将 `precision` 改为 `fp` 运行 FP16。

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
| FP16 | `[1, 300, 38]` 已解码检测行和 `[1, 32, 160, 160]` 掩膜原型 | 筛选分数并重建掩膜 |
| INT8 | `[1, 4, 8400]` 四边距离、`[1, 80, 8400]` 类别分数、`[1, 32, 8400]` 掩膜系数及 `[1, 32, 160, 160]` 掩膜原型 | 在 CPU 上执行两次 TopK，按网格解码坐标，再重建掩膜 |

INT8 使用 RKNN 运行库按张量反量化。两个版本都沿用 YOLO26 的端到端候选筛选方式。坐标和掩膜会去掉预处理补边并映射回原图。

重新量化时，给 `convert/quantize_yolo26_split_outputs.py` 传入 `--cpu-decode`，即可导出这里使用的四张量 INT8 模型。
