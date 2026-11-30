import os
import cv2
import sys
import argparse
from pathlib import Path
from platform import machine

# Locate shared code and bundled images regardless of the working directory.
EXAMPLE_DIR = Path(__file__).resolve().parents[1]
MODEL_ZOO_DIR = EXAMPLE_DIR.parents[1]
sys.path.insert(0, str(MODEL_ZOO_DIR))

from py_utils.coco_utils import COCO_test_helper
import numpy as np

OBJ_THRESH = 0.25

IMG_SIZE = (640, 640)  # (width, height), such as (1280, 736)

# YOLO26 truncated output nodes
YOLO26_OUTPUTS = ['/model.23/Sigmoid_output_0', '/model.23/Mul_2_output_0']

CLASSES = ("person", "bicycle", "car","motorbike ","aeroplane ","bus ","train","truck ","boat","traffic light",
           "fire hydrant","stop sign ","parking meter","bench","bird","cat","dog ","horse ","sheep","cow","elephant",
           "bear","zebra ","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
           "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife ",
           "spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza ","donut","cake","chair","sofa",
           "pottedplant","bed","diningtable","toilet ","tvmonitor","laptop	","mouse	","remote ","keyboard ","cell phone","microwave ",
           "oven ","toaster","sink","refrigerator ","book","clock","vase","scissors ","teddy bear ","hair drier", "toothbrush ")

coco_id_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
         35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
         64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


def load_onnx_model(model_path):
    import onnx

    model = onnx.load(model_path)
    if [value.name for value in model.graph.output] == YOLO26_OUTPUTS:
        return model

    available = {name for node in model.graph.node for name in node.output}
    if not available.issuperset(YOLO26_OUTPUTS):
        return model

    model = onnx.shape_inference.infer_shapes(model)
    # Remove the downstream TopK and Gather nodes when the two heads can be extracted.
    inputs = [value.name for value in model.graph.input]
    return onnx.utils.Extractor(model).extract_model(inputs, YOLO26_OUTPUTS)


def post_process(outputs, conf_threshold=OBJ_THRESH, topk=300):
    """Filter one-to-one detections before drawing or COCO evaluation."""
    tensors = [output[0] if output.ndim == 3 and output.shape[0] == 1 else output
               for output in outputs]
    if len(tensors) == 1 and tensors[0].ndim == 2 and tensors[0].shape[1] == 6:
        rows = tensors[0]
        boxes, scores, classes = rows[:, :4], rows[:, 4], rows[:, 5]
        indices = np.flatnonzero((scores > conf_threshold) & (classes >= 0)
                                 & (classes < len(CLASSES)) & (classes == np.floor(classes)))
    elif len(tensors) == 2 and all(tensor.ndim == 2 for tensor in tensors):
        boxes, probabilities = tensors
        if probabilities.shape[0] == 4:
            boxes, probabilities = probabilities, boxes
        if boxes.shape[0] != 4 or probabilities.shape != (len(CLASSES), boxes.shape[1]):
            raise ValueError(f"Unexpected YOLO26 output shapes: {[o.shape for o in outputs]}")
        boxes = boxes.T
        scores = probabilities.max(axis=0)
        indices = np.flatnonzero(scores > conf_threshold)
        classes = None
    else:
        raise ValueError(f"Unexpected YOLO26 output shapes: {[o.shape for o in outputs]}")

    selected = boxes[indices]
    valid = np.isfinite(selected).all(axis=1) & (selected[:, 2:] > selected[:, :2]).all(axis=1)
    indices = indices[valid]
    if not indices.size:
        return None, None, None

    if indices.size > topk:
        indices = indices[np.argsort(-scores[indices], kind="stable")[:topk]]
    class_ids = (probabilities[:, indices].argmax(axis=0) if classes is None
                 else classes[indices].astype(np.intp))
    return boxes[indices].astype(np.float32, copy=False), class_ids, scores[indices]


def draw(image, boxes, scores, classes):
    for box, score, cl in zip(boxes, scores, classes):
        top, left, right, bottom = [int(_b) for _b in box]
        print("%s @ (%d %d %d %d) %.3f" % (CLASSES[cl], top, left, right, bottom, score))
        cv2.rectangle(image, (top, left), (right, bottom), (255, 0, 0), 2)
        cv2.putText(image, '{0} {1:.2f}'.format(CLASSES[cl], score),
                    (top, left - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


class ONNX_model_container:
    """ONNX model container with truncation support for YOLO26"""
    def __init__(self, model_path):
        import onnxruntime

        self.session = onnxruntime.InferenceSession(
            load_onnx_model(model_path).SerializeToString(),
            providers=['CPUExecutionProvider']
        )
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.input_dtype = np.float16 if model_input.type == "tensor(float16)" else np.float32
    
    def run(self, input_datas):
        image = input_datas[0].astype(self.input_dtype, copy=False)
        return self.session.run(None, {self.input_name: image})
    
    def release(self):
        del self.session
        self.session = None


class LocalRKNNModel:
    def __init__(self, model_path):
        from rknnlite.api import RKNNLite

        self.runtime = RKNNLite()
        try:
            ret = self.runtime.load_rknn(model_path)
            if ret != 0:
                raise RuntimeError(f"Failed to load {model_path}: {ret}")
            ret = self.runtime.init_runtime()
            if ret != 0:
                raise RuntimeError(f"Failed to initialize RKNNLite: {ret}")
        except Exception:
            self.runtime.release()
            raise

    def run(self, inputs):
        # RKNNLite returns dequantized float outputs for INT8 models.
        outputs = self.runtime.inference(
            inputs=[image[None] for image in inputs], data_format=["nhwc"] * len(inputs),
        )
        if outputs is None:
            raise RuntimeError("RKNNLite inference failed")
        return outputs

    def release(self):
        self.runtime.release()


def setup_model(args):
    model_path = args.model_path
    if model_path.endswith('.rknn'):
        platform = 'rknn'
        if machine() in ('aarch64', 'armv7l') and args.target is None and args.device_id is None:
            model = LocalRKNNModel(model_path)
        else:
            from py_utils.rknn_executor import RKNN_model_container
            model = RKNN_model_container(model_path, args.target or 'rk3566', args.device_id)
    elif model_path.endswith('onnx'):
        platform = 'onnx'
        model = ONNX_model_container(args.model_path)
    else:
        assert False, "{} is not rknn/onnx model".format(model_path)
    print('Model-{} is {} model, starting val'.format(model_path, platform))
    return model, platform


def img_check(path):
    img_type = ['.jpg', '.jpeg', '.png', '.bmp']
    for _type in img_type:
        if path.endswith(_type) or path.endswith(_type.upper()):
            return True
    return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLO26 inference demo')
    # basic params
    parser.add_argument('--model_path', type=str, required=True, help='model path, could be .onnx or .rknn file')
    parser.add_argument('--target', type=str, help='target RKNPU platform for remote inference')
    parser.add_argument('--device_id', type=str, default=None, help='device id')
    
    parser.add_argument('--img_show', action='store_true', default=False, help='draw the result and show')
    parser.add_argument('--img_save', action='store_true', default=False, help='save the result')
    parser.add_argument('--result_dir', default='./result', help='directory for saved detection images')

    # data params
    parser.add_argument('--anno_json', type=str,
                        default=str(MODEL_ZOO_DIR / 'datasets/COCO/annotations/instances_val2017.json'),
                        help='coco annotation path')
    # coco val folder: '../../../datasets/COCO//val2017'
    parser.add_argument('--img_folder', type=str, default=str(EXAMPLE_DIR / 'model'), help='img folder path')
    parser.add_argument('--coco_map_test', action='store_true', help='enable coco map test')

    args = parser.parse_args()

    # init model
    model, platform = setup_model(args)

    file_list = sorted(os.listdir(args.img_folder))
    img_list = []
    for path in file_list:
        if img_check(path):
            img_list.append(path)
    co_helper = COCO_test_helper(enable_letter_box=True)

    # run test
    for i in range(len(img_list)):
        print('infer {}/{}'.format(i+1, len(img_list)), end='\r')

        img_name = img_list[i]
        img_path = os.path.join(args.img_folder, img_name)
        if not os.path.exists(img_path):
            print("{} is not found", img_name)
            continue

        img_src = cv2.imread(img_path)
        if img_src is None:
            continue

        # Due to rga init with (0,0,0), we using pad_color (0,0,0) instead of (114, 114, 114)
        pad_color = (0,0,0)
        img = co_helper.letter_box(im= img_src.copy(), new_shape=(IMG_SIZE[1], IMG_SIZE[0]), pad_color=(0,0,0))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # preprocess if not rknn model
        if platform in ['onnx']:
            input_data = img.transpose((2,0,1))
            input_data = input_data.reshape(1,*input_data.shape).astype(np.float32)
            input_data = input_data/255.
        else:
            input_data = img

        outputs = model.run([input_data])
        boxes, classes, scores = post_process(outputs)

        if args.img_show or args.img_save:
            print('\n\nIMG: {}'.format(img_name))
            img_p = img_src.copy()
            if boxes is not None:
                draw(img_p, co_helper.get_real_box(boxes), scores, classes)

            if args.img_save:
                os.makedirs(args.result_dir, exist_ok=True)
                result_path = os.path.join(args.result_dir, img_name)
                if not cv2.imwrite(result_path, img_p):
                    raise OSError(f"Could not save {result_path}")
                print('Detection result save to {}'.format(result_path))
                        
            if args.img_show:
                cv2.imshow("full post process result", img_p)
                cv2.waitKeyEx(0)

        # record maps
        if args.coco_map_test is True:
            if boxes is not None:
                for i in range(boxes.shape[0]):
                    co_helper.add_single_record(image_id = int(img_name.split('.')[0]),
                                                category_id = coco_id_list[int(classes[i])],
                                                bbox = boxes[i],
                                                score = round(scores[i], 5).item()
                                                )

    # calculate maps
    if args.coco_map_test is True:
        pred_json = args.model_path.split('.')[-2]+ '_{}'.format(platform) +'.json'
        pred_json = pred_json.split('/')[-1]
        pred_json = os.path.join('./', pred_json)
        co_helper.export_to_json(pred_json)

        from py_utils.coco_utils import coco_eval_with_json
        coco_eval_with_json(args.anno_json, pred_json)

    # release
    model.release()

