# YOLO11s-seg on RK3588

此示例使用项目里的四类别 YOLO11s-seg 模型，输入为固定的 640 × 640。RK3588 的 NPU 运行模型，CPU 解码候选框、去除重复框，并将实例掩膜叠加到原图。

## 板端单图推理

在 `/projects/yolo-seg` 下运行。板端使用现有的 `.venv`，其中包含 RKNN Toolkit Lite2、OpenCV 和 NumPy。

```bash
.venv/bin/python rknn_model_zoo/examples/yolo11-seg/python/yolo11_seg.py \
  --model weights/tank/cover_innerCover_hole_seg11_s_640_20260323-rk3588-fp-cpu-decode.rknn \
  --image data/tank_input_color.jpg \
  --output rknn_model_zoo/examples/yolo11-seg/result/input_color_seg.png
```

输出 PNG 保持原图尺寸。终端会打印每个实例的类别、置信度、原图框坐标和掩膜像素数。默认置信度阈值为 `0.25`，可通过 `--conf` 调整。

## C++ 单图推理

在 RK3588 Linux 板上的 `/projects/yolo-seg` 下执行。编译使用 C++17、CMake、OpenCV C++ 开发库和 `librknnrt.so`，模型使用上面相同的 `*-fp-cpu-decode.rknn`。

```bash
example=rknn_model_zoo/examples/yolo11-seg
cmake -S "$example/cpp" -B "$example/cpp/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$example/cpp/build" -j2
"$example/cpp/build/rknn_yolo11_seg_demo" \
  --model weights/tank/cover_innerCover_hole_seg11_s_640_20260323-rk3588-fp-cpu-decode.rknn \
  --image data/tank_input_color.jpg \
  --output "$example/result/input_color_seg_cpp.png"
```

`--conf` 和 `--iou` 的默认值分别为 `0.25` 和 `0.45`，后者是同类检测框去重时使用的 IoU 阈值。

## RKNN 输出与后处理

原始双输出模型在这块 RK3588 上跑出的部分检测框坐标异常。转换脚本在框解码前取出回归张量，把 DFL 和坐标解码交给 CPU。改后的模型提供四个输出。

| 输出形状 | 内容 |
| --- | --- |
| `[1, 64, 8400]` | 每个候选框的四组边距分布，每组 16 个值 |
| `[1, 4, 8400]` | 四个类别的分数，模型内已做 sigmoid |
| `[1, 32, 8400]` | 每个候选位置的 32 个掩膜系数 |
| `[1, 32, 160, 160]` | 32 张共享的掩膜原型 |

1. 输入图片先等比例缩放并补边到 640 × 640，转成 RGB 的 `uint8` 再交给 RKNN。除以 255 的归一化由转换配置应用。
2. 按最高类别分数过滤候选框。对候选框的每组边距做 softmax 和加权求和（DFL），再结合步长 8、16、32 的网格中心，得到左上角和右下角坐标。
3. 按类别执行非极大值抑制（NMS），去除重叠的重复框。
4. 用保留候选的 32 个系数对 32 张掩膜原型求加权和。在掩膜上去掉补边并缩放回原图，在框内将大于 0 的值转成前景。框坐标也去掉补边并按原图尺寸缩放。

## 从 ONNX 重新转换

在安装了 RKNN Toolkit2 2.5.0 的转换环境中，从同一目录运行。转换脚本会将高于 19 的 ONNX opset 转为 19，在 DFL 前截取回归张量，并导出供 Python 和 C++ 推理读取的四个张量。

```bash
python rknn_model_zoo/examples/yolo11-seg/convert/convert_yolo11_seg.py \
  --onnx weights/tank/cover_innerCover_hole_seg11_s_640_20260323.onnx \
  --dtype fp \
  --output weights/tank/cover_innerCover_hole_seg11_s_640_20260323-rk3588-fp-cpu-decode.rknn
```

默认导出 FP16。导出 INT8 时，改用 `--dtype i8 --dataset /path/to/calibration.txt` 并指定 INT8 输出文件。校准列表每行一张图，建议使用已经等比例缩放并补边到 640 × 640 的业务图片。两个精度版本使用相同的输出顺序和 CPU 后处理。
