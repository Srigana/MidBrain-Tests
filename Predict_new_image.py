import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# ------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------
MODEL_PATH = "fixed_unet_pons_midbrain.h5"  # Path to your trained model
IMG_SIZE = (256, 256)                       # Must match training size

# ------------------------------------------------------
# LOAD TRAINED MODEL
# ------------------------------------------------------
print("Loading trained U-Net model...")
model = load_model(MODEL_PATH, compile=False)
print("Model loaded successfully!")

# ------------------------------------------------------
# PREPROCESSING
# ------------------------------------------------------
def preprocess_image(img_path):
    """Reads, resizes, and normalizes image for model"""
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not read {img_path}")
    
    original = img.copy()
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return original, img

# ------------------------------------------------------
# CONVERT PREDICTION TO COLOR MASK
# ------------------------------------------------------
def mask_to_color(pred_mask):
    """Converts class prediction (0/1/2) to color visualization"""
    color_mask = np.zeros((pred_mask.shape[0], pred_mask.shape[1], 3), dtype=np.uint8)
    color_mask[pred_mask == 1] = [0, 255, 0]    # Pons = Green
    color_mask[pred_mask == 2] = [255, 0, 0]    # Midbrain = Red
    return color_mask

# ------------------------------------------------------
# OVERLAY MASK ON IMAGE
# ------------------------------------------------------
def create_overlay(image, color_mask, alpha=0.4):
    """Blends the prediction mask with the original image"""
    color_mask = cv2.resize(color_mask, (image.shape[1], image.shape[0]))
    overlay = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)
    return overlay

# ------------------------------------------------------
# MAIN PREDICTION FUNCTION
# ------------------------------------------------------
def predict_new_image(img_path):
    original, input_img = preprocess_image(img_path)
    prediction = model.predict(input_img, verbose=0)[0]
    pred_mask = np.argmax(prediction, axis=-1)
    color_mask = mask_to_color(pred_mask)
    overlay = create_overlay(original, color_mask)

    # Display results
    plt.figure(figsize=(15,5))
    plt.subplot(1,3,1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.imshow(color_mask)
    plt.title("Predicted Segmentation Mask")
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title("Overlay (Prediction + Image)")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # Optionally save overlay in the TestImages_Result folder as ovelay_output.png
    cv2.imwrite("Dataset_Results/TestImages_Reuslt/overlay_output.png", overlay)

    print("Saved overlay as overlay_output.png")

# ------------------------------------------------------
# RUN PREDICTION
# ------------------------------------------------------
if __name__ == "__main__":
    # Replace this with the path to your new photo to test other pictures
    new_image_path = "dataset/TestImages/Test_photo.png"
    predict_new_image(new_image_path)
