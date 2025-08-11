import os
import shutil
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# CONFIG
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
class_names = ['normal', 'uniform']
MISCLASSIFIED_DIR = 'misclassified'

# Currently testing only "normal" images
true_class = "normal"
test_dir = f"augmented/{true_class}"

# Create destination folder if not exist
os.makedirs(os.path.join(MISCLASSIFIED_DIR, true_class), exist_ok=True)

# Load model
model = load_model("models/uniform/final_model_vgg16_finetuned.keras")

# Get list of image files
image_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

# Process images
for filename in image_files:
    img_path = os.path.join(test_dir, filename)

    # Load and preprocess image
    img = image.load_img(img_path, target_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array, verbose=0)
    predicted_class_index = np.argmax(prediction)
    predicted_class = class_names[predicted_class_index]
    confidence = np.max(prediction) * 100

    # Print result
    print(f"{filename} → Predicted: {predicted_class} ({confidence:.1f}%)", end=" ")

    # Automatically move misclassified images
    if predicted_class != true_class:
        dest_path = os.path.join(MISCLASSIFIED_DIR, true_class, filename)
        shutil.copy(img_path, dest_path)
        print(f"[MISCLASSIFIED] -> copied to {dest_path}")
    else:
        print("[CORRECT]")
