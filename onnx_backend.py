"""Small CPU-only YOLO11 ONNX predictor for memory-limited free hosting."""
import ast
from types import SimpleNamespace

import cv2
import numpy as np
import onnxruntime as ort


class OnnxDetector:
    task = 'detect'

    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if shape != [1, 3, 640, 640]:
            raise ValueError('Expected a 640-pixel YOLO11 detection export.')
        names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        self.names = {int(key): value for key, value in names.items()}

    def predict(self, image, conf=0.25, imgsz=640, verbose=False):
        # Match Ultralytics' fixed-square letterbox preprocessing.
        rgb = np.asarray(image.convert('RGB'))
        height, width = rgb.shape[:2]
        scale = min(640 / width, 640 / height)
        resized_w, resized_h = max(1, round(width * scale)), max(1, round(height * scale))
        pad_x, pad_y = (640 - resized_w) / 2, (640 - resized_h) / 2
        left, top = round(pad_x - 0.1), round(pad_y - 0.1)
        resized = cv2.resize(rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[top:top + resized_h, left:left + resized_w] = resized
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        predictions = self.session.run(None, {self.input_name: tensor})[0][0].T
        if predictions.shape[1] != 4 + len(self.names):
            raise ValueError('Unsupported ONNX detection output.')
        classes = predictions[:, 4:].argmax(axis=1)
        scores = predictions[np.arange(len(predictions)), 4 + classes]
        keep = scores >= conf
        predictions, classes, scores = predictions[keep], classes[keep], scores[keep]
        xywh = predictions[:, :4].copy()
        xywh[:, :2] -= xywh[:, 2:] / 2
        selected = []
        # Class-wise NMS keeps overlapping objects of different classes.
        for class_id in np.unique(classes):
            positions = np.flatnonzero(classes == class_id)
            indices = cv2.dnn.NMSBoxes(xywh[positions].tolist(), scores[positions].tolist(),
                                       score_threshold=conf, nms_threshold=0.7)
            selected.extend(positions[np.asarray(indices, dtype=int).reshape(-1)].tolist())
        selected = sorted(selected, key=lambda index: float(scores[index]), reverse=True)[:300]
        boxes = []
        for index in selected:
            x, y, box_w, box_h = xywh[index]
            coords = np.array([(x - pad_x) / scale, (y - pad_y) / scale,
                               (x + box_w - pad_x) / scale, (y + box_h - pad_y) / scale])
            coords[[0, 2]] = np.clip(coords[[0, 2]], 0, width)
            coords[[1, 3]] = np.clip(coords[[1, 3]], 0, height)
            # NumPy scalars expose the same item()/tolist() interface used by
            # the shared renderer; all predictions come from the ONNX model.
            boxes.append(SimpleNamespace(cls=np.asarray(classes[index]),
                                         conf=np.asarray(scores[index]), xyxy=coords[None]))
        return [SimpleNamespace(names=self.names, boxes=boxes)]
