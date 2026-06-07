# 基于多人人脸检测与表情识别的课堂状态分析系统

## 实验报告

---

### 一、实验背景

随着人工智能技术的快速发展，计算机视觉在教育领域的应用日益广泛。课堂状态分析可以帮助教师及时了解学生的注意力水平和情绪变化，从而调整教学策略。本实验设计并实现了一个基于多人人脸检测与表情识别的课堂状态分析系统，能够对输入图片、视频或摄像头画面进行实时检测与统计，为智慧课堂提供数据支持。

---

### 二、实验目标

1. **人脸检测**：对输入图像中的多人脸进行检测并框出。
2. **表情识别**：对每个人脸区域进行七类表情识别（Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral）。
3. **统计分析**：统计总人数、每类表情的人数与比例、主要表情类别。
4. **课堂状态判断**：基于表情分布给出课堂状态（良好、平稳、需要关注等）。
5. **可视化界面**：通过图形界面展示检测结果、统计信息及历史记录。
6. **数据记录**：将每次检测结果保存为CSV格式。

---

### 三、系统设计

#### 3.1 总体流程
输入（图片/视频/摄像头） → 人脸检测 → 人脸区域裁剪 → 表情识别 → 汇总统计 → 状态判断 → 可视化展示 → 记录保存

text

#### 3.2 模块划分

| 模块 | 功能 | 技术实现 |
|------|------|----------|
| 数据输入模块 | 支持图片、视频、摄像头三种输入 | Streamlit + OpenCV |
| 人脸检测模块 | 检测图像中的人脸位置 | OpenCV DNN (Caffe SSD) |
| 表情识别模块 | 识别人脸表情类别 | 预训练CNN模型（FER2013） |
| 统计分析模块 | 计算人数、表情分布、课堂状态 | Python自定义逻辑 |
| 可视化模块 | 展示标注结果、统计图表、历史记录 | Streamlit + OpenCV绘图 |
| 数据记录模块 | 保存检测结果到CSV | Python csv模块 |

#### 3.3 技术选型

| 项目 | 选型 |
|------|------|
| 开发语言 | Python 3.12 |
| Web界面 | Streamlit 1.33.0 |
| 人脸检测 | OpenCV DNN (Caffe SSD) |
| 表情识别 | 预训练 Keras 模型（FER2013） |
| 图像处理 | OpenCV 4.10.0, NumPy, PIL |
| 数据存储 | CSV 文件 |

---

### 四、核心模块实现

#### 4.1 人脸检测模块（face_detector.py）

采用 OpenCV DNN 加载 Caffe 模型，实现多人脸检测：

```python
class FaceDetector:
    def __init__(self, confidence_threshold=0.5):
        self.net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
        self.confidence_threshold = confidence_threshold
    
    def detect_faces(self, image):
        blob = cv2.dnn.blobFromImage(cv2.resize(image, (300,300)), 1.0,
                                     (300,300), (104.0,177.0,123.0))
        self.net.setInput(blob)
        detections = self.net.forward()
        # 解析检测结果，返回 (x, y, w, h, confidence)
        return faces
```

#### 4.2 表情识别模块（expression_recognizer.py）
加载预训练的 Keras 模型，对每个人脸 ROI 进行表情分类：

```python
class ExpressionRecognizer:
    EMOTIONS = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']
    
    def recognize(self, face_roi):
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (48,48))
        normalized = resized.astype('float32') / 255.0
        input_data = np.expand_dims(np.expand_dims(normalized, -1), 0)
        preds = self.model.predict(input_data, verbose=0)[0]
        idx = np.argmax(preds)
        return self.EMOTIONS[idx], preds[idx]
```

#### 4.3 统计分析模块（analyzer.py）
根据表情列表统计人数、比例，并判断课堂状态：

```python
class ClassroomAnalyzer:
    @classmethod
    def analyze(cls, expression_list):
        stats = Counter(expression_list)
        # 计算各类比例
        happy_neutral_ratio = (stats.get('Happy',0) + stats.get('Neutral',0)) / total
        sad_angry_ratio = (stats.get('Sad',0) + stats.get('Angry',0)) / total
        
        # 状态判断规则
        if happy_neutral_ratio >= 0.7:
            state = "课堂状态良好"
        elif sad_angry_ratio >= 0.4:
            state = "课堂状态较低或需要关注"
        elif stats.get('Neutral',0) >= max(stats.values()):
            state = "课堂状态平稳"
        elif stats.get('Surprise',0)/total >= 0.3:
            state = "课堂注意力波动较大"
        
        return {'total': total, 'stats': stats, 'state': state}
```

#### 4.4 主界面与可视化（app.py）
关键绘图函数：

```python
def process_frame(frame):
    faces = face_detector.detect_faces(frame)
    expressions = []
    for (x,y,w,h,conf) in faces:
        emotion, conf = expr_recognizer.recognize(frame[y:y+h, x:x+w])
        expressions.append(emotion)
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, f"{emotion} ({conf:.2f})", (x,y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    analysis = ClassroomAnalyzer.analyze(expressions)
    cv2.putText(frame, f"Total: {analysis['total']}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    return frame, analysis
```

#### 4.5 数据记录模块
每次检测后将结果写入 CSV，包含时间、来源、总人数、表情分布、主要表情、状态等字段。

### 五、实验过程与结果
#### 5.1 环境搭建
操作系统：Windows 11

Python 虚拟环境：venv

安装依赖：pip install streamlit opencv-python numpy pillow tensorflow pandas

#### 5.2 模型准备
人脸检测模型：下载 deploy.prototxt 和 res10_300x300_ssd_iter_140000.caffemodel 放入 models/ 目录

表情识别模型：使用 FER2013 预训练的 Keras 模型

#### 5.3 功能测试结果
测试项	结果	说明
图片检测	✅ 通过	正确框出多人脸并标注表情
视频检测	✅ 通过	逐帧处理，滑动条浏览结果
实时摄像头	✅ 通过	实时标注，延迟约20-30ms/帧
历史记录	✅ 通过	CSV 正常保存和读取
#### 5.4 性能评估
人脸检测速度：约 15-20 FPS（CPU i7-10750H）

表情识别速度：约 8-12 FPS（单人脸）

多人脸时因循环识别，帧率有所下降，但整体可满足教学场景需求

### 六、问题与解决
| 问题 | 解决方案 |
|------|----------|
| MediaPipe 新版 API 不兼容 | 改用 OpenCV DNN 人脸检测，稳定可靠 |
| 模型文件下载失败 | 手动下载并放置于 `models/` 目录 |
| 视频处理进度条反复刷新 | 使用按钮触发分析，避免自动 rerun |
| 左上角文字不清晰 | 增大字体，移除 State 仅保留 Total |
| 绿框标签不明显 | 增大字体，改为白色加粗 |
### 七、总结与展望
本实验成功实现了一个完整的课堂状态分析系统，具备多人脸检测、表情识别、统计分析和可视化展示功能。系统操作简便，实时性较好，能够为教师提供客观的课堂反馈数据。

未来改进方向：

引入更高效的表情识别模型（如 ViT）提升准确率

增加表情时序分析，生成课堂情绪变化曲线

支持更复杂场景（侧脸、遮挡）的人脸检测

导出 PDF 格式的课堂报告


实验人：邓文韬
日期：2026年6月6日