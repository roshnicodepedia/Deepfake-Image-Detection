import cv2
import os
import albumentations as A

input_folder = "Images"
output_folder = "Fake_Images"

os.makedirs(output_folder, exist_ok=True)

# Lighter + effective transform (safe for laptop)
transform = A.Compose([
    A.GaussianBlur(blur_limit=7, p=0.5),
    A.MotionBlur(blur_limit=7, p=0.5),
    A.ImageCompression(quality_range=(20, 50), p=0.7),
    A.RandomBrightnessContrast(p=0.6),
    A.RGBShift(p=0.6),
    A.GaussNoise(p=0.6),
    A.HorizontalFlip(p=0.5),
])

# Get all images
image_list = sorted(os.listdir(input_folder))

# 🔥 Start from index 105
start_index = 105

# Continue count from existing images
count = len(os.listdir(output_folder))

for idx, img_name in enumerate(image_list):

    if idx < start_index:
        continue   # skip already processed images

    img_path = os.path.join(input_folder, img_name)
    image = cv2.imread(img_path)

    if image is None:
        continue

    print(f"Processing: {img_name}")

    # 🔥 Only ONE fake per image
    augmented = transform(image=image)["image"]

    save_path = os.path.join(output_folder, f"fake_{count}.jpg")
    cv2.imwrite(save_path, augmented)

    count += 1

print("✅ Done! Total fake images now:", count)