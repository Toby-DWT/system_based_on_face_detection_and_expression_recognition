import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
import csv
from datetime import datetime
from face_detector import FaceDetector
from expression_recognizer import ExpressionRecognizer
from analyzer import ClassroomAnalyzer

# 初始化检测器
face_detector = FaceDetector(confidence_threshold=0.5)
expr_recognizer = ExpressionRecognizer()


def process_frame(frame):
    faces = face_detector.detect_faces(frame)
    expressions = []
    for (x, y, w, h, conf) in faces:
        face_roi = frame[y:y + h, x:x + w]
        emotion, e_conf = expr_recognizer.recognize(face_roi)
        expressions.append(emotion)
        # 绿框
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # 表情标签：白色字体，稍大一点
        label = f"{emotion} ({e_conf:.2f})"
        cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    analysis = ClassroomAnalyzer.analyze(expressions)

    # 左上角只显示 Total，字体适中，加个黑色半透明底（可选）
    info_text = f"Total: {analysis['total']}"
    cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    # 如果觉得红色不明显，可以改成白色或青色，但红色是之前的颜色，保留也行

    return frame, analysis


def save_record(analysis, source_info):
    os.makedirs("output", exist_ok=True)
    filepath = "output/records.csv"
    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                ["时间", "来源", "总人数", "表情统计", "主要表情", "状态", "积极比例", "中性比例", "消极比例"])
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        writer.writerow([
            timestamp, source_info, analysis['total'], str(analysis['stats']),
            analysis['main_emotion'], analysis['state'],
            analysis['positive_ratio'], analysis['neutral_ratio'], analysis['negative_ratio']
        ])


# ------------------ Streamlit UI ------------------
st.set_page_config(page_title="课堂状态分析系统", layout="wide")
st.title("📸 课堂状态分析系统")

# 初始化session_state
if 'input_source' not in st.session_state:
    st.session_state['input_source'] = "图片上传"
if 'run_camera' not in st.session_state:
    st.session_state['run_camera'] = False
if 'video_processed_frames' not in st.session_state:
    st.session_state['video_processed_frames'] = None
if 'current_video_idx' not in st.session_state:
    st.session_state['current_video_idx'] = 0
if 'video_uploaded_file' not in st.session_state:
    st.session_state['video_uploaded_file'] = None
if 'last_analysis' not in st.session_state:
    st.session_state['last_analysis'] = None

st.sidebar.header("选择数据源")
source = st.sidebar.radio("输入方式", ["📷 图片上传", "🎥 视频上传", "📹 实时摄像头"])

# 切换数据源清理状态
if source != st.session_state['input_source']:
    st.session_state['input_source'] = source
    if source != "🎥 视频上传":
        st.session_state['video_processed_frames'] = None
        st.session_state['current_video_idx'] = 0
        st.session_state['video_uploaded_file'] = None
    if source != "📹 实时摄像头":
        st.session_state['run_camera'] = False

# ------------------ 图片上传 ------------------
if source == "📷 图片上传":
    uploaded = st.sidebar.file_uploader("上传图片", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        bytes_data = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img = cv2.imdecode(bytes_data, cv2.IMREAD_COLOR)
        processed_img, analysis = process_frame(img.copy())
        st.session_state['last_analysis'] = analysis
        st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB), width=600)
        save_record(analysis, f"图片_{uploaded.name}")
        st.sidebar.success("✅ 处理完成，记录已保存")

# ------------------ 视频上传（按钮触发） ------------------
elif source == "🎥 视频上传":
    uploaded_video = st.sidebar.file_uploader("上传视频", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        if st.session_state['video_uploaded_file'] != uploaded_video.name:
            st.session_state['video_uploaded_file'] = uploaded_video.name
            st.session_state['video_processed_frames'] = None
            st.session_state['current_video_idx'] = 0

    if uploaded_video is not None and st.session_state['video_processed_frames'] is None:
        if st.sidebar.button("🚀 开始分析视频"):
            # 提取所有帧
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
                tmp.write(uploaded_video.read())
                tmp_path = tmp.name
            cap = cv2.VideoCapture(tmp_path)
            raw_frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                raw_frames.append(frame)
            cap.release()
            os.unlink(tmp_path)
            if not raw_frames:
                st.sidebar.error("视频无有效帧")
            else:
                processed_frames = []
                progress = st.sidebar.progress(0)
                status = st.sidebar.empty()
                total = len(raw_frames)
                # 只保存每帧的统计信息？这里为了展示，处理所有帧并保存最后一帧的分析记录
                last_analysis = None
                for i, frame in enumerate(raw_frames):
                    status.text(f"处理中... {i + 1}/{total}")
                    proc_frame, analysis = process_frame(frame.copy())
                    processed_frames.append(proc_frame)
                    last_analysis = analysis
                    progress.progress((i + 1) / total)
                st.session_state['video_processed_frames'] = processed_frames
                st.session_state['last_analysis'] = last_analysis
                save_record(last_analysis, f"视频_{uploaded_video.name}")
                status.empty()
                progress.empty()
                st.sidebar.success("✅ 分析完成")
                st.rerun()

    # 展示视频结果
    if st.session_state['video_processed_frames'] is not None:
        frames = st.session_state['video_processed_frames']
        idx = st.slider("选择帧", 0, len(frames) - 1, st.session_state['current_video_idx'])
        if idx != st.session_state['current_video_idx']:
            st.session_state['current_video_idx'] = idx
        st.image(cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB), width=600)

# ------------------ 实时摄像头 ------------------
elif source == "📹 实时摄像头":
    start = st.sidebar.button("启动摄像头")
    stop = st.sidebar.button("停止摄像头")
    if start:
        st.session_state['run_camera'] = True
    if stop:
        st.session_state['run_camera'] = False

    if st.session_state['run_camera']:
        placeholder = st.empty()
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("无法打开摄像头")
            st.session_state['run_camera'] = False
        else:
            while st.session_state['run_camera']:
                ret, frame = cap.read()
                if not ret:
                    break
                proc_frame, analysis = process_frame(frame.copy())
                st.session_state['last_analysis'] = analysis
                placeholder.image(cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB), width=600)
                time.sleep(0.03)
            cap.release()
            placeholder.empty()
            # 保存最后一次分析的记录（可选）
            if st.session_state['last_analysis']:
                save_record(st.session_state['last_analysis'], "实时摄像头")
                st.session_state['last_analysis'] = None

# ------------------ 统计信息展示（主界面下方） ------------------
st.markdown("---")
st.subheader("📊 本次检测统计")
if st.session_state.get('last_analysis'):
    ana = st.session_state['last_analysis']
    col1, col2, col3 = st.columns(3)
    col1.metric("检测总人数", ana['total'])
    col2.metric("主要表情", ana['main_emotion'])
    col3.metric("课堂状态", ana['state'])

    st.write("**表情分布**")
    if ana['stats']:
        for emotion, count in ana['stats'].items():
            st.write(f"- {emotion}: {count}人 ({ana['ratios'][emotion] * 100:.0f}%)")
    else:
        st.write("未检测到人脸")

    st.write("**情绪比例**")
    st.write(f"- 积极 (Happy/Surprise): {ana['positive_ratio'] * 100:.0f}%")
    st.write(f"- 中性 (Neutral): {ana['neutral_ratio'] * 100:.0f}%")
    st.write(f"- 消极 (Angry/Sad/Fear/Disgust): {ana['negative_ratio'] * 100:.0f}%")
else:
    st.info("暂无检测数据，请上传图片/视频或启动摄像头进行检测")

# 调试信息（可选）
with st.expander("🔧 调试信息"):
    st.write("当前数据源:", source)
    st.write("视频已处理帧数:",
             len(st.session_state['video_processed_frames']) if st.session_state['video_processed_frames'] else 0)