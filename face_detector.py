import cv2
import numpy as np
import os


class FaceDetector:
    def __init__(self, confidence_threshold=0.5):
        self.confidence_threshold = confidence_threshold

        # 模型文件路径（放在项目的 models 文件夹里）
        base_dir = os.path.dirname(__file__)
        prototxt = os.path.join(base_dir, "models", "deploy.prototxt")
        model = os.path.join(base_dir, "models", "res10_300x300_ssd_iter_140000.caffemodel")

        # 加载模型
        self.net = cv2.dnn.readNetFromCaffe(prototxt, model)

    def detect_faces(self, image):
        h, w = image.shape[:2]

        # 预处理图像
        blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                                     (300, 300), (104.0, 177.0, 123.0))
        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                faces.append((x1, y1, x2 - x1, y2 - y1, confidence))
        return faces