
import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, concatenate, Dropout, BatchNormalization
import matplotlib.pyplot as plt

# -----------------------------
# Paths & Setup
# -----------------------------
img_dir = "dataset/images"
mask_dir = "dataset/masks"
img_size = (256, 256)

# -----------------------------
# Simple Data Augmentation (built-in)
# -----------------------------
#  Rotates each picture twice (Augment_facot), to get more samlping pictures to work and learn from. 
def simple_augment_data(images, masks, augment_factor=2):
    """Simple augmentation using OpenCV"""
    augmented_images = list(images)
    augmented_masks = list(masks)
    
    for img, mask in zip(images, masks):
        for _ in range(augment_factor):
            # Random horizontal flip
            if np.random.random() > 0.5:
                img_aug = cv2.flip(img, 1)
                mask_aug = cv2.flip(mask, 1)
                augmented_images.append(img_aug)
                augmented_masks.append(mask_aug)
            
            # Random rotation
            angle = np.random.uniform(-15, 15)
            center = (img.shape[1]//2, img.shape[0]//2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0) # the pictue is rotation from the center angle, keeping it the same size (1.0)
            
            img_rot = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
            mask_rot = cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST)
            
            augmented_images.append(img_rot)
            augmented_masks.append(mask_rot)
    
    return np.array(augmented_images), np.array(augmented_masks)

# -----------------------------
# Load & preprocess images + masks
# -----------------------------
images = []
masks = []

for filename in sorted(os.listdir(img_dir)):
    if not (filename.endswith(".jpg") or filename.endswith(".png")):
        continue

    # Load image
    img_path = os.path.join(img_dir, filename)
    img = cv2.imread(img_path)
    img = cv2.resize(img, img_size)
    images.append(img)

    # Load mask
    mask_path = os.path.join(mask_dir, filename)
    mask = cv2.imread(mask_path)

    if mask is None:
        print(f"\u26a0\ufe0f Mask not found for {filename}, skipping")
        images.pop()
        continue

    gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    mapped = np.zeros_like(gray)
    mapped[(gray > 60) & (gray < 110)] = 1    # pons (green in your image)
    mapped[(gray > 130) & (gray < 170)] = 2   # midbrain (red in your image)

    mapped = cv2.resize(mapped, img_size, interpolation=cv2.INTER_NEAREST)
    masks.append(mapped)

    print(f"{filename} \u2192 unique mask values: {np.unique(mapped)}, counts: {np.bincount(mapped.flatten())}")

images = np.array(images, dtype=np.float32) / 255.0
masks = np.array(masks, dtype=np.uint8)

print("Original class distribution:")
for i in range(3):
    count = np.sum(masks == i)
    perc = (count / masks.size) * 100
    print(f"Class {i}: {count} pixels ({perc:.2f}%)")

# Apply simple augmentation
print("\
Applying data augmentation...")
images_aug, masks_aug = simple_augment_data(images, masks, augment_factor=3)

print("Augmented class distribution:")
for i in range(3):
    count = np.sum(masks_aug == i)
    perc = (count / masks_aug.size) * 100
    print(f"Class {i}: {count} pixels ({perc:.2f}%)")

masks_cat = to_categorical(masks_aug, num_classes=3)

# -----------------------------
# Train-validation split
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(images_aug, masks_cat, test_size=0.2, random_state=42)
print(f"\u2705 Training on {len(X_train)} images, validating on {len(X_val)} images")

# -----------------------------
# Improved U-Net with deeper architecture
# -----------------------------
def improved_unet_model(input_size=(256,256,3), num_classes=3):
    inputs = Input(input_size)

    # Encoder with more filters and deeper architecture
    c1 = Conv2D(32, 3, activation='relu', padding='same')(inputs)
    c1 = BatchNormalization()(c1)
    c1 = Conv2D(32, 3, activation='relu', padding='same')(c1)
    c1 = BatchNormalization()(c1)
    p1 = MaxPooling2D()(c1)

    c2 = Conv2D(64, 3, activation='relu', padding='same')(p1)
    c2 = BatchNormalization()(c2)
    c2 = Conv2D(64, 3, activation='relu', padding='same')(c2)
    c2 = BatchNormalization()(c2)
    p2 = MaxPooling2D()(c2)

    c3 = Conv2D(128, 3, activation='relu', padding='same')(p2)
    c3 = BatchNormalization()(c3)
    c3 = Conv2D(128, 3, activation='relu', padding='same')(c3)
    c3 = BatchNormalization()(c3)
    p3 = MaxPooling2D()(c3)

    c4 = Conv2D(256, 3, activation='relu', padding='same')(p3)
    c4 = BatchNormalization()(c4)
    c4 = Conv2D(256, 3, activation='relu', padding='same')(c4)
    c4 = BatchNormalization()(c4)
    p4 = MaxPooling2D()(c4)

    c5 = Conv2D(512, 3, activation='relu', padding='same')(p4)
    c5 = BatchNormalization()(c5)
    c5 = Conv2D(512, 3, activation='relu', padding='same')(c5)
    c5 = BatchNormalization()(c5)
    p5 = MaxPooling2D()(c5)

    # Bottleneck
    c6 = Conv2D(1024, 3, activation='relu', padding='same')(p5)
    c6 = BatchNormalization()(c6)
    c6 = Dropout(0.5)(c6)
    c6 = Conv2D(1024, 3, activation='relu', padding='same')(c6)
    c6 = BatchNormalization()(c6)

    # Decoder: find the finner details that is missing in the encoder
    u7 = Conv2DTranspose(512, 2, strides=2, padding='same')(c6)
    u7 = concatenate([u7, c5])
    c7 = Conv2D(512, 3, activation='relu', padding='same')(u7)
    c7 = BatchNormalization()(c7)
    c7 = Conv2D(512, 3, activation='relu', padding='same')(c7)
    c7 = BatchNormalization()(c7)

    u8 = Conv2DTranspose(256, 2, strides=2, padding='same')(c7)
    u8 = concatenate([u8, c4])
    c8 = Conv2D(256, 3, activation='relu', padding='same')(u8)
    c8 = BatchNormalization()(c8)
    c8 = Conv2D(256, 3, activation='relu', padding='same')(c8)
    c8 = BatchNormalization()(c8)

    u9 = Conv2DTranspose(128, 2, strides=2, padding='same')(c8)
    u9 = concatenate([u9, c3])
    c9 = Conv2D(128, 3, activation='relu', padding='same')(u9)
    c9 = BatchNormalization()(c9)
    c9 = Conv2D(128, 3, activation='relu', padding='same')(c9)
    c9 = BatchNormalization()(c9)

    u10 = Conv2DTranspose(64, 2, strides=2, padding='same')(c9)
    u10 = concatenate([u10, c2])
    c10 = Conv2D(64, 3, activation='relu', padding='same')(u10)
    c10 = BatchNormalization()(c10)
    c10 = Conv2D(64, 3, activation='relu', padding='same')(c10)
    c10 = BatchNormalization()(c10)

    u11 = Conv2DTranspose(32, 2, strides=2, padding='same')(c10)
    u11 = concatenate([u11, c1])
    c11 = Conv2D(32, 3, activation='relu', padding='same')(u11)
    c11 = BatchNormalization()(c11)
    c11 = Conv2D(32, 3, activation='relu', padding='same')(c11)
    c11 = BatchNormalization()(c11)

    outputs = Conv2D(num_classes, 1, activation='softmax')(c11)
    model = Model(inputs, outputs)
    return model

# -----------------------------
# Advanced Loss Functions
# -----------------------------
def focal_loss(gamma=2.0, alpha=0.25):
    """Focal Loss to handle class imbalance"""
    def focal_loss_fixed(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)
        
        # Calculate cross entropy
        ce = -y_true * tf.math.log(y_pred)
        
        # Calculate focal weight
        weight = alpha * y_true * tf.pow((1 - y_pred), gamma)
        
        # Apply focal weight
        focal = weight * ce
        
        return tf.reduce_mean(tf.reduce_sum(focal, axis=-1))
    
    return focal_loss_fixed

def dice_loss():
    """Dice loss for better overlap"""
    def dice_loss_fixed(y_true, y_pred):
        smooth = 1e-6
        
        # Calculate dice for each class
        dice_scores = []
        for i in range(3):
            y_true_class = y_true[:, :, :, i]
            y_pred_class = y_pred[:, :, :, i]
            
            intersection = tf.reduce_sum(y_true_class * y_pred_class)
            union = tf.reduce_sum(y_true_class) + tf.reduce_sum(y_pred_class)
            dice = (2.0 * intersection + smooth) / (union + smooth)
            dice_scores.append(dice)
        
        # Return 1 - average dice (loss should be minimized)
        return 1.0 - tf.reduce_mean(dice_scores)
    
    return dice_loss_fixed

def combined_loss(class_weights):
    """Combined Focal + Dice + Weighted CE Loss"""
    def loss_function(y_true, y_pred):
        # Focal Loss
        focal = focal_loss(gamma=2.0, alpha=0.25)(y_true, y_pred)
        
        # Weighted Cross Entropy
        weights = tf.reduce_sum(class_weights * y_true, axis=-1)
        ce = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
        weighted_ce = tf.reduce_mean(ce * weights)
        
        # Dice Loss
        dice = dice_loss()(y_true, y_pred)
        
        # Combine losses with weights
        total_loss = 0.4 * focal + 0.3 * weighted_ce + 0.3 * dice
        return total_loss
    
    return loss_function

def dice_coefficient_class(class_idx):
    """Dice coefficient for specific class"""
    def dice_coef(y_true, y_pred):
        smooth = 1e-6
        y_true_class = y_true[:, :, :, class_idx]
        y_pred_class = y_pred[:, :, :, class_idx]
        
        intersection = tf.reduce_sum(y_true_class * y_pred_class)
        union = tf.reduce_sum(y_true_class) + tf.reduce_sum(y_pred_class)
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return dice
    
    return dice_coef

def calculate_extreme_class_weights(masks):
    """Calculate class weights with extreme emphasis on small regions"""
    total = masks.size
    weights = []
    
    for i in range(3):
        count = np.sum(masks == i)
        if count > 0:
            # Use logarithmic scaling to handle extreme imbalance
            weight = np.log(total / count + 1)
        else:
            weight = 1.0
        weights.append(weight)
    
    weights = np.array(weights)
    
    # Normalize
    weights = weights / np.sum(weights) * 3
    
    # Apply extreme boost to small classes
    if len(weights) > 1:
        weights[1] *= 5.0  # pons - 5x boost
        weights[2] *= 5.0  # midbrain - 5x boost
    
    return weights

class_weights_tensor = tf.constant(calculate_extreme_class_weights(masks_aug), dtype=tf.float32)
print("Extreme class weights:", class_weights_tensor.numpy())

# -----------------------------
# Compile model
# -----------------------------
model = improved_unet_model()

# Use very low learning rate for stable training
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5)

model.compile(
    optimizer=optimizer,
    loss=combined_loss(class_weights_tensor),
    metrics=[
        'accuracy',
        dice_coefficient_class(0),  # background
        dice_coefficient_class(1),  # pons
        dice_coefficient_class(2),  # midbrain
    ]
)

# Enhanced callbacks
callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.3, 
        patience=5, 
        min_lr=1e-8,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', 
        patience=20, 
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        'best_fixed_unet.h5', 
        monitor='val_loss', 
        save_best_only=True,
        verbose=1
    )
]

# -----------------------------
# Enhanced Visualization
# -----------------------------
def visualize_predictions_detailed(model, X_val, y_val, num_samples=3):
    fig, axes = plt.subplots(num_samples, 4, figsize=(20, 5*num_samples))
    
    for i in range(num_samples):
        idx = np.random.randint(0, len(X_val))
        test_img = X_val[idx]
        true_mask = np.argmax(y_val[idx], axis=-1)
        pred_mask = model.predict(np.expand_dims(test_img, axis=0), verbose=0)[0]
        pred_classes = np.argmax(pred_mask, axis=-1)

        def mask_to_color(mask_classes):
            color_mask = np.zeros((mask_classes.shape[0], mask_classes.shape[1], 3), dtype=np.uint8)
            color_mask[mask_classes == 1] = [0, 255, 0]  # pons - green
            color_mask[mask_classes == 2] = [255, 0, 0]  # midbrain - red
            return color_mask

        pred_color = mask_to_color(pred_classes)
        true_color = mask_to_color(true_mask)

        # Create overlay
        overlay = (test_img*255).astype(np.uint8).copy()
        mask_overlay = ((pred_classes==1)|(pred_classes==2))
        
        # Apply color overlay only where predictions exist
        for y in range(overlay.shape[0]):
            for x in range(overlay.shape[1]):
                if mask_overlay[y, x]:
                    overlay[y, x] = cv2.addWeighted(
                        overlay[y, x].reshape(1, 1, 3), 0.7, 
                        pred_color[y, x].reshape(1, 1, 3), 0.3, 0
                    ).flatten()

        if num_samples == 1: 
            axes = [axes]

        axes[i][0].imshow(test_img)
        axes[i][0].set_title("Input Image")
        axes[i][0].axis('off')
        
        axes[i][1].imshow(true_color)
        axes[i][1].set_title("True Mask")
        axes[i][1].axis('off')
        
        axes[i][2].imshow(pred_color)
        axes[i][2].set_title("Predicted Mask")
        axes[i][2].axis('off')
        
        axes[i][3].imshow(overlay)
        axes[i][3].set_title("Overlay")
        axes[i][3].axis('off')
        
        # Calculate metrics
        pons_true = np.sum(true_mask == 1)
        pons_pred = np.sum(pred_classes == 1)
        pons_intersection = np.sum((true_mask == 1) & (pred_classes == 1))
        pons_dice = (2 * pons_intersection) / (pons_true + pons_pred + 1e-7)
        
        midbrain_true = np.sum(true_mask == 2)
        midbrain_pred = np.sum(pred_classes == 2)
        midbrain_intersection = np.sum((true_mask == 2) & (pred_classes == 2))
        midbrain_dice = (2 * midbrain_intersection) / (midbrain_true + midbrain_pred + 1e-7)
        
        print(f"Sample {i+1}:")
        print(f"  Pons - True: {pons_true}, Pred: {pons_pred}, Dice: {pons_dice:.3f}")
        print(f"  Midbrain - True: {midbrain_true}, Pred: {midbrain_pred}, Dice: {midbrain_dice:.3f}")
    
    plt.tight_layout()
    # Image result saved in the Dataset_Results folder
    plt.savefig(f'Dataset_Results/detailed_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()

# -----------------------------
# Training
# -----------------------------
print("="*60)
print("STARTING FIXED U-NET TRAINING FOR PONS & MIDBRAIN SEGMENTATION")
print("="*60)

# Show initial predictions
print("Initial predictions (before training):")
visualize_predictions_detailed(model, X_val, y_val, num_samples=2)

# Train the model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=2,  # Very small batch size for stable gradients
    epochs=100,    # More epochs with early stopping
    verbose=1,
    callbacks=callbacks
)

# Show final predictions
print("Final predictions (after training):")
visualize_predictions_detailed(model, X_val, y_val, num_samples=3)

# -----------------------------
# Save final model
# -----------------------------
model.save("fixed_unet_pons_midbrain.h5")
print("\u2705 Model saved as 'fixed_unet_pons_midbrain.h5'")
print("TRAINING COMPLETED!")


