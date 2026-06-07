import cv2
import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from torch.nn.functional import softmax

class ExpressionRecognizer:
    EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

    def __init__(self, model_name="abhilash88/face-emotion-detection"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.processor = ViTImageProcessor.from_pretrained(model_name)
        self.model = ViTForImageClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()
        print(f"表情识别模型加载成功，运行设备: {self.device}")

    def preprocess_face(self, face_roi):
        """将人脸ROI转换为模型所需格式"""
        # OpenCV BGR 转 RGB
        rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        # 使用 processor 处理图像
        inputs = self.processor(images=rgb_face, return_tensors="pt")
        return inputs

    def recognize(self, face_roi):
        """识别单个人脸的表情"""
        if face_roi is None or face_roi.size == 0:
            return 'Unknown', 0.0

        try:
            inputs = self.preprocess_face(face_roi)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = softmax(logits, dim=-1)

            predicted_class_id = logits.argmax(-1).item()
            emotion_label = self.EMOTIONS[predicted_class_id]
            confidence = probabilities[0][predicted_class_id].item()
            return emotion_label, confidence
        except Exception as e:
            print(f"表情识别出错: {e}")
            return 'Unknown', 0.0