

import cv2
import numpy as np
import os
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
class_names = ['normal', 'uniform']  # Ensure this matches your model training

# Load YOLO model
yolo_model = YOLO("models/yolo/yolov5su.pt")

# Load DeepSORT tracker
deep_sort_weights = 'deep_sort/deep/checkpoint/ckpt.t7'
tracker = DeepSort(model_path=deep_sort_weights, max_age=70)

# Load classification model
classifier_model = load_model("fmodels/uniform/final_model_vgg16_finetuned.keras")
# classifier_model = load_model("models/uniform/final_model_vgg16.keras")


# Video source
video_path = 'video/both kv and normal.mp4'
# video_path = 'video/kv students.mp4'
# video_path = 'video/ppl walking.mp4'

cap = cv2.VideoCapture(video_path)

# Output video writer (optional)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output.mp4', fourcc, fps, (frame_width, frame_height))

# Create output folder
output_folder = "ppl_img"
os.makedirs(output_folder, exist_ok=True)

# Track unique IDs and save count
unique_track_ids = set()
saved_counts = {}  # track_id: num_images_saved

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # YOLO detection
    results = yolo_model(rgb_frame)
    boxes = results[0].boxes
    bboxes = boxes.xyxy.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy()
    scores = boxes.conf.cpu().numpy()

    xywhs = []
    confs = []
    conf_map = {}
    for i, cls in enumerate(class_ids):
        if int(cls) == 0:  # Only persons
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

            # Save only if confidence and size pass threshold
            if conf_val >= CONF_THRESHOLD and width >= MIN_WIDTH and height >= MIN_HEIGHT:
                saved_counts.setdefault(track_id, 0)
                if saved_counts[track_id] < MAX_IMAGES_PER_ID:
                    crop = frame[by1:by2, bx1:bx2]
                    if crop.size > 0:
                        # ---------------- Predict label ----------------
                        img_resized = cv2.resize(crop, (IMAGE_WIDTH, IMAGE_HEIGHT))
                        img_array = image.img_to_array(img_resized) / 255.0
                        img_array = np.expand_dims(img_array, axis=0)
                        prediction = classifier_model.predict(img_array, verbose=0)
                        predicted_class_index = np.argmax(prediction)
                        predicted_class = class_names[predicted_class_index]
                        # -------------------------------------------------

                        # # Put label on image
                        cv2.putText(crop, predicted_class, (10, 25),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                        # Save image
                        save_path = os.path.join(output_folder, f"person_{track_id}_{saved_counts[track_id]+1}.jpg")
                        cv2.imwrite(save_path, crop)
                        saved_counts[track_id] += 1
                        print(f"Saved {save_path} with label '{predicted_class}' (Conf={conf_val:.2f}, Size={width}x{height})")

            unique_track_ids.add(track_id)

    # Person count display
    person_count = len(unique_track_ids)
    cv2.putText(frame, f"Person Count: {person_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    out.write(frame)
    cv2.imshow('Frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
