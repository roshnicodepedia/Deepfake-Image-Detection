import cv2
import os
import albumentations as A

# ================================
# 📂 STEP 1: Define folders
# ================================

input_folder = "Images"        # Folder containing REAL images
output_folder = "Fake_Images"  # Folder to save FAKE images

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# ================================
# 🔄 STEP 2: Define transformations
# ================================

transform = A.Compose([
    # Blur effects (simulate low-quality generation)
    A.GaussianBlur(blur_limit=9, p=0.6),
    A.MotionBlur(blur_limit=9, p=0.6),

    # Compression artifacts (VERY IMPORTANT for fake look)
    A.ImageCompression(quality_range=(10, 40), p=0.8),

    # Color and lighting variations
    A.RandomBrightnessContrast(p=0.6),
    A.RGBShift(p=0.6),

    # Noise addition (simulate GAN noise)
    A.GaussNoise(p=0.7),

    # Distortion effects (simulate deepfake imperfections)
    A.ElasticTransform(alpha=1, sigma=50, p=0.5),
    A.GridDistortion(p=0.5),

    # Random patches removed (simulate artifacts)
    A.CoarseDropout(
        num_holes_range=(1, 3),
        hole_height_range=(10, 30),
        hole_width_range=(10, 30),
        p=0.5
    ),

    # Flip image (increase variation)
    A.HorizontalFlip(p=0.5),
])

# ================================
# 🔁 STEP 3: Process images
# ================================

count = 0

for img_name in os.listdir(input_folder):
    img_path = os.path.join(input_folder, img_name)

    # Read image
    image = cv2.imread(img_path)

    # Skip if image not loaded properly
    if image is None:
        continue

    print(f"Processing: {img_name}")  # Debug print

    # ================================
    # 🔥 STEP 4: Create multiple fakes
    # ================================

    for i in range(3):  # Create 3 fake images per real image

        augmented = transform(image=image)["image"]

        save_path = os.path.join(output_folder, f"fake_{count}.jpg")
        cv2.imwrite(save_path, augmented)

        count += 1

# ================================
# ✅ STEP 5: Done
# ================================

print("✅ Total fake images created:", count)