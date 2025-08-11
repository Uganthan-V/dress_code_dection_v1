# # import streamlit as st
# # import tempfile
# # import os
# # import cv2
# # import numpy as np
# # from deep_sort.deep_sort import DeepSort
# # from ultralytics import YOLO
# # from tensorflow.keras.models import load_model
# # from tensorflow.keras.preprocessing import image

# # # ---------------- CONFIG ----------------
# # IMAGE_WIDTH = 128
# # IMAGE_HEIGHT = 128
# # CONF_THRESHOLD = 0.78
# # MIN_WIDTH = 100
# # MIN_HEIGHT = 230
# # MAX_IMAGES_PER_ID = 4
# # class_names = ['normal', 'uniform']

# # # Theme color (Streamlit)
# # st.markdown("""
# #     <style>
# #     body {
# #         background-color: #f3e8ff;
# #         color: #4b0082;
# #     }
# #     .stButton>button {
# #         background-color: #6a0dad;
# #         color: white;
# #         border-radius: 8px;
# #     }
# #     .stProgress > div > div > div {
# #         background-color: #6a0dad;
# #     }
# #     </style>
# # """, unsafe_allow_html=True)

# # # Title
# # st.title("🎥 Person Detection & Classification")
# # st.markdown("**Upload a video** and let the AI detect people, classify as `normal` or `uniform`, and save cropped results.")

# # # File upload
# # uploaded_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov", "mkv"])

# # if uploaded_file is not None:
# #     # Save to a temporary file
# #     tfile = tempfile.NamedTemporaryFile(delete=False)
# #     tfile.write(uploaded_file.read())

# #     st.success("✅ Video uploaded successfully")

# #     # Output folders
# #     output_folder = "ppl_img"
# #     os.makedirs(output_folder, exist_ok=True)

# #     # Load models
# #     yolo_model = YOLO("models/yolo/yolov5su.pt")
# #     tracker = DeepSort(model_path='deep_sort/deep/checkpoint/ckpt.t7', max_age=70)
# #     classifier_model = load_model("final_model_vgg16_finetuned.keras")

# #     # Open video
# #     cap = cv2.VideoCapture(tfile.name)
# #     frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
# #     frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# #     fps = cap.get(cv2.CAP_PROP_FPS)
# #     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
# #     output_path = "output.mp4"
# #     out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# #     unique_track_ids = set()
# #     saved_counts = {}

# #     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
# #     progress_bar = st.progress(0)
# #     frame_counter = 0

# #     while cap.isOpened():
# #         ret, frame = cap.read()
# #         if not ret:
# #             break

# #         rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
# #         results = yolo_model(rgb_frame)

# #         boxes = results[0].boxes
# #         bboxes = boxes.xyxy.cpu().numpy()
# #         class_ids = boxes.cls.cpu().numpy()
# #         scores = boxes.conf.cpu().numpy()

# #         xywhs, confs, conf_map = [], [], {}
# #         for i, cls in enumerate(class_ids):
# #             if int(cls) == 0:  # Only persons
# #                 conf_val = scores[i]
# #                 x1, y1, x2, y2 = bboxes[i]
# #                 w = x2 - x1
# #                 h = y2 - y1
# #                 x_c = x1 + w / 2
# #                 y_c = y1 + h / 2
# #                 xywhs.append([x_c, y_c, w, h])
# #                 confs.append(conf_val)
# #                 conf_map[len(xywhs) - 1] = (conf_val, int(x1), int(y1), int(x2), int(y2))

# #         xywhs = np.array(xywhs)
# #         confs = np.array(confs)

# #         if len(xywhs) > 0:
# #             tracks = tracker.update(xywhs, confs, rgb_frame)

# #             for t_idx, output in enumerate(tracks):
# #                 x1, y1, x2, y2, track_id = output.astype(int)
# #                 conf_val, bx1, by1, bx2, by2 = conf_map.get(t_idx, (0, 0, 0, 0, 0))
# #                 width = bx2 - bx1
# #                 height = by2 - by1

# #                 if conf_val >= CONF_THRESHOLD and width >= MIN_WIDTH and height >= MIN_HEIGHT:
# #                     saved_counts.setdefault(track_id, 0)
# #                     if saved_counts[track_id] < MAX_IMAGES_PER_ID:
# #                         crop = frame[by1:by2, bx1:bx2]
# #                         if crop.size > 0:
# #                             img_resized = cv2.resize(crop, (IMAGE_WIDTH, IMAGE_HEIGHT))
# #                             img_array = image.img_to_array(img_resized) / 255.0
# #                             img_array = np.expand_dims(img_array, axis=0)
# #                             prediction = classifier_model.predict(img_array, verbose=0)
# #                             predicted_class_index = np.argmax(prediction)
# #                             predicted_class = class_names[predicted_class_index]

# #                             cv2.putText(crop, predicted_class, (10, 25),
# #                                         cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

# #                             save_path = os.path.join(output_folder, f"person_{track_id}_{saved_counts[track_id]+1}.jpg")
# #                             cv2.imwrite(save_path, crop)
# #                             saved_counts[track_id] += 1

# #                 unique_track_ids.add(track_id)

# #         person_count = len(unique_track_ids)
# #         cv2.putText(frame, f"Person Count: {person_count}", (10, 30),
# #                     cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

# #         out.write(frame)

# #         frame_counter += 1
# #         progress_bar.progress(frame_counter / total_frames)

# #     cap.release()
# #     out.release()

# #     st.success("✅ Processing complete")
# #     st.video(output_path)


# import streamlit as st
# import cv2
# import os
# import numpy as np
# from deep_sort.deep_sort import DeepSort
# from ultralytics import YOLO
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing import image

# # ---------------- CONFIG ----------------
# IMAGE_WIDTH = 128
# IMAGE_HEIGHT = 128
# CONF_THRESHOLD = 0.78
# MIN_WIDTH = 100
# MIN_HEIGHT = 230
# MAX_IMAGES_PER_ID = 4
# class_names = ['normal', 'uniform']

# # Streamlit theme
# st.set_page_config(page_title="Real-time Person Detection", layout="wide")
# st.markdown(
#     """
#     <style>
#     body {
#         background-color: #f3e8ff;
#         color: #4b0082;
#     }
#     .stButton>button {
#         background-color: #6a0dad;
#         color: white;
#         border-radius: 8px;
#     }
#     </style>
#     """, unsafe_allow_html=True
# )

# # Title
# st.title("📹 Real-time Person Detection & Classification")

# # Upload video
# uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

# if uploaded_file:
#     # Save temp video
#     temp_video_path = "temp_video.mp4"
#     with open(temp_video_path, "wb") as f:
#         f.write(uploaded_file.read())

#     # Load models
#     yolo_model = YOLO("models/yolo/yolov5su.pt")
#     tracker = DeepSort(model_path='deep_sort/deep/checkpoint/ckpt.t7', max_age=70)
#     classifier_model = load_model("final_model_vgg16_finetuned.keras")

#     # Output folder for cropped people
#     output_folder = "ppl_img"
#     os.makedirs(output_folder, exist_ok=True)

#     cap = cv2.VideoCapture(temp_video_path)
#     unique_track_ids = set()
#     saved_counts = {}

#     frame_placeholder = st.empty()  # Placeholder for live video

#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break

#         rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         results = yolo_model(rgb_frame)

#         boxes = results[0].boxes
#         bboxes = boxes.xyxy.cpu().numpy()
#         class_ids = boxes.cls.cpu().numpy()
#         scores = boxes.conf.cpu().numpy()

#         xywhs, confs, conf_map = [], [], {}
#         for i, cls in enumerate(class_ids):
#             if int(cls) == 0:
#                 conf_val = scores[i]
#                 x1, y1, x2, y2 = bboxes[i]
#                 w = x2 - x1
#                 h = y2 - y1
#                 x_c = x1 + w / 2
#                 y_c = y1 + h / 2
#                 xywhs.append([x_c, y_c, w, h])
#                 confs.append(conf_val)
#                 conf_map[len(xywhs) - 1] = (conf_val, int(x1), int(y1), int(x2), int(y2))

#         xywhs = np.array(xywhs)
#         confs = np.array(confs)

#         if len(xywhs) > 0:
#             tracks = tracker.update(xywhs, confs, rgb_frame)
#             for t_idx, output in enumerate(tracks):
#                 x1, y1, x2, y2, track_id = output.astype(int)
#                 conf_val, bx1, by1, bx2, by2 = conf_map.get(t_idx, (0, 0, 0, 0, 0))

#                 width = bx2 - bx1
#                 height = by2 - by1

#                 if conf_val >= CONF_THRESHOLD and width >= MIN_WIDTH and height >= MIN_HEIGHT:
#                     saved_counts.setdefault(track_id, 0)
#                     if saved_counts[track_id] < MAX_IMAGES_PER_ID:
#                         crop = frame[by1:by2, bx1:bx2]
#                         if crop.size > 0:
#                             img_resized = cv2.resize(crop, (IMAGE_WIDTH, IMAGE_HEIGHT))
#                             img_array = image.img_to_array(img_resized) / 255.0
#                             img_array = np.expand_dims(img_array, axis=0)
#                             prediction = classifier_model.predict(img_array, verbose=0)
#                             predicted_class_index = np.argmax(prediction)
#                             predicted_class = class_names[predicted_class_index]

#                             cv2.putText(crop, predicted_class, (10, 25),
#                                         cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

#                             save_path = os.path.join(output_folder, f"person_{track_id}_{saved_counts[track_id]+1}.jpg")
#                             cv2.imwrite(save_path, crop)
#                             saved_counts[track_id] += 1

#                 unique_track_ids.add(track_id)

#         person_count = len(unique_track_ids)
#         cv2.putText(frame, f"Person Count: {person_count}", (10, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

#         # Convert to RGB for Streamlit display
#         frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

#     cap.release()
#     st.success("✅ Video processing complete")


import streamlit as st
import cv2
import os
import numpy as np
from deep_sort.deep_sort import DeepSort
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ---------------- CONFIG ----------------
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
CONF_THRESHOLD = 0.78
MIN_WIDTH = 100
MIN_HEIGHT = 230
MAX_IMAGES_PER_ID = 4
class_names = ['normal', 'uniform']

# Streamlit theme
st.set_page_config(page_title="Real-time Person Detection", layout="wide")
st.markdown(
    """
    <style>
    body {
        background-color: #f3e8ff;
        color: #4b0082;
    }
    .stButton>button {
        background-color: #6a0dad;
        color: white;
        border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True
)

st.title("📹 Real-time Person Detection & Classification")

# Session state for controls
if "pause" not in st.session_state:
    st.session_state.pause = False
if "stop" not in st.session_state:
    st.session_state.stop = False

# Upload video
uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

# Control buttons
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("⏯ Pause/Resume"):
        st.session_state.pause = not st.session_state.pause
with col2:
    if st.button("⏹ Stop"):
        st.session_state.stop = True

if uploaded_file and not st.session_state.stop:
    # Save temp video
    temp_video_path = "temp_video.mp4"
    with open(temp_video_path, "wb") as f:
        f.write(uploaded_file.read())

    # Load models
    yolo_model = YOLO("models/yolo/yolov5su.pt")
    tracker = DeepSort(model_path='deep_sort/deep/checkpoint/ckpt.t7', max_age=70)
    classifier_model = load_model("models/uniform/final_model_vgg16_finetuned.keras")

    # Output folder
    output_folder = "ppl_img"
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(temp_video_path)
    unique_track_ids = set()
    saved_counts = {}

    frame_placeholder = st.empty()

    while cap.isOpened() and not st.session_state.stop:
        if st.session_state.pause:
            # When paused, just skip reading and keep showing the same frame
            st.sleep(0.1)
            continue

        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = yolo_model(rgb_frame)

        boxes = results[0].boxes
        bboxes = boxes.xyxy.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy()
        scores = boxes.conf.cpu().numpy()

        xywhs, confs, conf_map = [], [], {}
        for i, cls in enumerate(class_ids):
            if int(cls) == 0:
                conf_val = scores[i]
                x1, y1, x2, y2 = bboxes[i]
                w = x2 - x1
                h = y2 - y1
                x_c = x1 + w / 2
                y_c = y1 + h / 2
                xywhs.append([x_c, y_c, w, h])
                confs.append(conf_val)
                conf_map[len(xywhs) - 1] = (conf_val, int(x1), int(y1), int(x2), int(y2))

        xywhs = np.array(xywhs)
        confs = np.array(confs)

        if len(xywhs) > 0:
            tracks = tracker.update(xywhs, confs, rgb_frame)
            for t_idx, output in enumerate(tracks):
                x1, y1, x2, y2, track_id = output.astype(int)
                conf_val, bx1, by1, bx2, by2 = conf_map.get(t_idx, (0, 0, 0, 0, 0))

                width = bx2 - bx1
                height = by2 - by1

                if conf_val >= CONF_THRESHOLD and width >= MIN_WIDTH and height >= MIN_HEIGHT:
                    saved_counts.setdefault(track_id, 0)
                    if saved_counts[track_id] < MAX_IMAGES_PER_ID:
                        crop = frame[by1:by2, bx1:bx2]
                        if crop.size > 0:
                            img_resized = cv2.resize(crop, (IMAGE_WIDTH, IMAGE_HEIGHT))
                            img_array = image.img_to_array(img_resized) / 255.0
                            img_array = np.expand_dims(img_array, axis=0)
                            prediction = classifier_model.predict(img_array, verbose=0)
                            predicted_class_index = np.argmax(prediction)
                            predicted_class = class_names[predicted_class_index]

                            cv2.putText(crop, predicted_class, (10, 25),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                            save_path = os.path.join(output_folder, f"person_{track_id}_{saved_counts[track_id]+1}.jpg")
                            cv2.imwrite(save_path, crop)
                            saved_counts[track_id] += 1

                unique_track_ids.add(track_id)

        person_count = len(unique_track_ids)
        cv2.putText(frame, f"Person Count: {person_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

    cap.release()
    st.success("✅ Video processing complete")
