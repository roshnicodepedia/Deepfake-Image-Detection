import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

# ================================
# 📂 STEP 1: Load trained model
# ================================

model = tf.keras.models.load_model("best_model.keras")

# ================================
# 🖼️ STEP 2: Load image
# ================================

img_path = "test_img_f7.jpg"   # 👉 change this to your image file

img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)

# ================================
# 🎨 STEP 3: Show image
# ================================

plt.imshow(img)
plt.title("Input Image")
plt.axis('off')
plt.show()

# ================================
# ⚙️ STEP 4: Preprocess image
# ================================

img_array = np.expand_dims(img_array, axis=0)
img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

# ================================
# 🔮 STEP 5: Prediction
# ================================

prediction = model.predict(img_array)[0][0]
# ================================
# 🧠 STEP 6: Result
# ================================

if prediction > 0.3:
    print(f"Prediction: FAKE ❌ ({prediction*100:.2f}%)")
else:
    print(f"Prediction: REAL ✅ ({(1-prediction)*100:.2f}%)")