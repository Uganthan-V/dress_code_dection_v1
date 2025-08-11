import os
import cv2
import numpy as np

# Paths
dataset_dir = "ppl_img"
output_dir = "augmented_ppl_img"
os.makedirs(output_dir, exist_ok=True)

# Parameters
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
AUG_PER_IMAGE = 5

# Augmentation functions
def rotate_image(image, angle):
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_NEAREST)

def shift_image(image, shift_x, shift_y):
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), flags=cv2.INTER_NEAREST)

def zoom_image(image, zoom_factor):
    h, w = image.shape[:2]
    new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    if zoom_factor < 1:  # zoom out
        pad_h = (h - new_h) // 2
        pad_w = (w - new_w) // 2
        padded = cv2.copyMakeBorder(resized, pad_h, h - new_h - pad_h, pad_w, w - new_w - pad_w, cv2.BORDER_CONSTANT)
        return padded
    else:  # zoom in
        start_x = (new_w - w) // 2
        start_y = (new_h - h) // 2
        return resized[start_y:start_y + h, start_x:start_x + w]

def flip_image(image):
    return cv2.flip(image, 1)  # horizontal flip

# Process each class
for class_name in os.listdir(dataset_dir):
    class_path = os.path.join(dataset_dir, class_name)
    if not os.path.isdir(class_path):
        continue

    output_class_path = os.path.join(output_dir, class_name)
    os.makedirs(output_class_path, exist_ok=True)

    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_NEAREST)

        # Save original
        cv2.imwrite(os.path.join(output_class_path, img_name), img)

        # Augmentations (preserving colors)
        for i in range(AUG_PER_IMAGE):
            aug_img = img.copy()
            if i % 2 == 0:
                aug_img = rotate_image(aug_img, np.random.randint(-20, 20))
            if i % 3 == 0:
                aug_img = shift_image(aug_img, np.random.randint(-10, 10), np.random.randint(-10, 10))
            if i % 4 == 0:
                aug_img = zoom_image(aug_img, np.random.uniform(0.9, 1.1))
            if i % 5 == 0:
                aug_img = flip_image(aug_img)

            save_path = os.path.join(output_class_path, f"aug_{i}_{img_name}")
            cv2.imwrite(save_path, aug_img)

print(f"✅ Augmentation complete without color changes. Saved to '{output_dir}'")
