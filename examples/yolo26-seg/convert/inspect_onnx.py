"""
检查 ONNX 输出

python inspect_onnx.py yolo11n-seg.onnx
"""
import sys
import onnx

model_path = sys.argv[1]
model = onnx.load(model_path)
onnx.checker.check_model(model)

print("ONNX check passed")
print()

for value in model.graph.input:
    dims = []
    for dim in value.type.tensor_type.shape.dim:
        if dim.dim_value:
            dims.append(dim.dim_value)
        elif dim.dim_param:
            dims.append(dim.dim_param)
        else:
            dims.append("?")
    print("input :", value.name, dims)

print()

for value in model.graph.output:
    dims = []
    for dim in value.type.tensor_type.shape.dim:
        if dim.dim_value:
            dims.append(dim.dim_value)
        elif dim.dim_param:
            dims.append(dim.dim_param)
        else:
            dims.append("?")
    print("output:", value.name, dims)