"""Runs the exported YOLOv8 classifiers without PyTorch, to save memory."""
import ast

import cv2
import numpy as np
import onnxruntime as ort


class OnnxClassifier:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])

    def probabilities(self, image):
        """Same preprocessing as ultralytics 8.0.124: centre square, 224 px, 0 to 1."""
        pixels = np.asarray(image.convert("RGB"))
        h, w = pixels.shape[:2]
        side = min(h, w)
        top, left = (h - side) // 2, (w - side) // 2
        square = cv2.resize(pixels[top:top + side, left:left + side], (224, 224),
                            interpolation=cv2.INTER_LINEAR)
        batch = square.transpose(2, 0, 1)[None].astype(np.float32) / 255
        return self.session.run(None, {self.input: batch})[0][0].tolist()
