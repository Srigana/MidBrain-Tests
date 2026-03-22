# Validating the trained U-Net
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import os

def load_test_data(img_dir="dataset/images", mask_dir="dataset/masks", img_size=(256, 256)):
    """Load test data for validation"""
    images = []
    masks = []
    filenames = []
    
    for filename in sorted(os.listdir(img_dir))[:5]:  # Test on first 5 images
        if not (filename.endswith(".jpg") or filename.endswith(".png")):
            continue
            
        # Load image
        img_path = os.path.join(img_dir, filename)
        img = cv2.imread(img_path)
        img = cv2.resize(img, img_size)
        img = img.astype(np.float32) / 255.0
        images.append(img)
        
        # Load mask
        mask_path = os.path.join(mask_dir, filename)
        mask = cv2.imread(mask_path)
        
        if mask is None:
            print(f"\u26a0\ufe0f Mask not found for {filename}")
            continue
            
        gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        mapped = np.zeros_like(gray)
        mapped[(gray > 60) & (gray < 110)] = 1    # pons
        mapped[(gray > 130) & (gray < 170)] = 2   # midbrain
        mapped = cv2.resize(mapped, img_size, interpolation=cv2.INTER_NEAREST)
        masks.append(mapped)
        filenames.append(filename)
    
    return np.array(images), np.array(masks), filenames

def calculate_metrics(true_mask, pred_mask):
    """Calculate segmentation metrics"""
    metrics = {}
    
    for class_id, class_name in [(1, 'pons'), (2, 'midbrain')]:
        true_class = (true_mask == class_id)
        pred_class = (pred_mask == class_id)
        
        # Dice Score
        intersection = np.sum(true_class & pred_class)
        union = np.sum(true_class) + np.sum(pred_class)
        dice = (2.0 * intersection) / (union + 1e-7)
        
        # IoU (Intersection over Union)
        iou = intersection / (np.sum(true_class | pred_class) + 1e-7)
        
        # Precision and Recall
        tp = intersection
        fp = np.sum(pred_class & ~true_class)
        fn = np.sum(true_class & ~pred_class)
        
        precision = tp / (tp + fp + 1e-7)
        recall = tp / (tp + fn + 1e-7)
        
        metrics[class_name] = {
            'dice': dice,
            'iou': iou,
            'precision': precision,
            'recall': recall,
            'true_pixels': np.sum(true_class),
            'pred_pixels': np.sum(pred_class)
        }
    
    return metrics

def visualize_comparison(images, true_masks, pred_masks, filenames, metrics_list):
    """Create comparison visualization"""
    n_samples = len(images)
    fig, axes = plt.subplots(n_samples, 4, figsize=(20, 5*n_samples))
    
    if n_samples == 1:
        axes = [axes]
    
    for i in range(n_samples):
        def mask_to_color(mask_classes):
            color_mask = np.zeros((mask_classes.shape[0], mask_classes.shape[1], 3), dtype=np.uint8)
            color_mask[mask_classes == 1] = [0, 255, 0]  # pons - green
            color_mask[mask_classes == 2] = [255, 0, 0]  # midbrain - red
            return color_mask
        
        true_color = mask_to_color(true_masks[i])
        pred_color = mask_to_color(pred_masks[i])
        
        # Create overlay
        overlay = (images[i] * 255).astype(np.uint8)
        mask_overlay = ((pred_masks[i] == 1) | (pred_masks[i] == 2))
        
        for y in range(overlay.shape[0]):
            for x in range(overlay.shape[1]):
                if mask_overlay[y, x]:
                    overlay[y, x] = cv2.addWeighted(
                        overlay[y, x].reshape(1, 1, 3), 0.7,
                        pred_color[y, x].reshape(1, 1, 3), 0.3, 0
                    ).flatten()
        
        axes[i][0].imshow(images[i])
        axes[i][0].set_title(f"Input: {filenames[i]}")
        axes[i][0].axis('off')
        
        axes[i][1].imshow(true_color)
        axes[i][1].set_title("Ground Truth")
        axes[i][1].axis('off')
        
        axes[i][2].imshow(pred_color)
        axes[i][2].set_title("Prediction")
        axes[i][2].axis('off')
        
        axes[i][3].imshow(overlay)
        axes[i][3].set_title("Overlay")
        axes[i][3].axis('off')
        
        # Add metrics text
        metrics = metrics_list[i]
        metrics_text = f"Pons Dice: {metrics['pons']['dice']:.3f}\
"
        metrics_text += f"Midbrain Dice: {metrics['midbrain']['dice']:.3f}"
        axes[i][3].text(10, 30, metrics_text, fontsize=10, 
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('validation_results.png', dpi=150, bbox_inches='tight')
    plt.show()

def evaluate_model(model_path):
    """Main evaluation function"""
    print("="*60)
    print("U-NET VALIDATION - CHECKING IF SOLUTION WORKS")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"\u274c Model not found: {model_path}")
        print("Please train the model first using: python fixed_unet_trainer.py")
        return
    
    # Load model
    print(f"\ud83d\udcc2 Loading model: {model_path}")
    try:
        model = load_model(model_path, compile=False)
        print("\u2705 Model loaded successfully")
    except Exception as e:
        print(f"\u274c Error loading model: {e}")
        return
    
    # Load test data
    print("\ud83d\udcc2 Loading test data...")
    try:
        images, true_masks, filenames = load_test_data()
        print(f"\u2705 Loaded {len(images)} test samples")
    except Exception as e:
        print(f"\u274c Error loading test data: {e}")
        return
    
    # Make predictions
    print("\ud83d\udd2e Making predictions...")
    predictions = []
    metrics_list = []
    
    for i, img in enumerate(images):
        pred = model.predict(np.expand_dims(img, axis=0), verbose=0)[0]
        pred_mask = np.argmax(pred, axis=-1)
        predictions.append(pred_mask)
        
        # Calculate metrics
        metrics = calculate_metrics(true_masks[i], pred_mask)
        metrics_list.append(metrics)
        
        print(f"Sample {i+1} ({filenames[i]}):")
        print(f"  Pons - Dice: {metrics['pons']['dice']:.3f}, IoU: {metrics['pons']['iou']:.3f}")
        print(f"  Midbrain - Dice: {metrics['midbrain']['dice']:.3f}, IoU: {metrics['midbrain']['iou']:.3f}")
    
    # Calculate average metrics
    avg_pons_dice = np.mean([m['pons']['dice'] for m in metrics_list])
    avg_midbrain_dice = np.mean([m['midbrain']['dice'] for m in metrics_list])
    avg_pons_precision = np.mean([m['pons']['precision'] for m in metrics_list])
    avg_midbrain_precision = np.mean([m['midbrain']['precision'] for m in metrics_list])
    
    print("\
" + "="*60)
    print("\ud83d\udcca OVERALL RESULTS:")
    print(f"Average Pons Dice Score: {avg_pons_dice:.3f}")
    print(f"Average Midbrain Dice Score: {avg_midbrain_dice:.3f}")
    print(f"Average Pons Precision: {avg_pons_precision:.3f}")
    print(f"Average Midbrain Precision: {avg_midbrain_precision:.3f}")
    
    # Evaluation
    print("\
\ud83c\udfaf SOLUTION EVALUATION:")
    if avg_pons_dice > 0.6 and avg_midbrain_dice > 0.6:
        print("\u2705 SUCCESS! The solution is working well.")
        print("   - Dice scores > 0.6 indicate good segmentation")
        print("   - Model is focusing on specific regions")
    elif avg_pons_dice > 0.4 and avg_midbrain_dice > 0.4:
        print("\u26a0\ufe0f PARTIAL SUCCESS. The solution is improving but needs more training.")
        print("   - Continue training for more epochs")
        print("   - Consider increasing class weights further")
    else:
        print("\u274c NEEDS IMPROVEMENT. The solution needs adjustment.")
        print("   - Try increasing class weights to 10x")
        print("   - Reduce learning rate further")
        print("   - Check data preprocessing")
    
    # Check for overgeneralization
    avg_pred_pons = np.mean([m['pons']['pred_pixels'] for m in metrics_list])
    avg_true_pons = np.mean([m['pons']['true_pixels'] for m in metrics_list])
    avg_pred_midbrain = np.mean([m['midbrain']['pred_pixels'] for m in metrics_list])
    avg_true_midbrain = np.mean([m['midbrain']['true_pixels'] for m in metrics_list])
    
    print(f"\
\ud83d\udd0d OVERGENERALIZATION CHECK:")
    print(f"Pons - True pixels: {avg_true_pons:.0f}, Predicted pixels: {avg_pred_pons:.0f}")
    print(f"Midbrain - True pixels: {avg_true_midbrain:.0f}, Predicted pixels: {avg_pred_midbrain:.0f}")
    
    if avg_pred_pons > 3 * avg_true_pons or avg_pred_midbrain > 3 * avg_true_midbrain:
        print("\u26a0\ufe0f Still some overgeneralization detected")
        print("   - Model is predicting larger regions than ground truth")
        print("   - Consider increasing focal loss gamma parameter")
    else:
        print("\u2705 No significant overgeneralization detected")
    
    # Create visualization
    print("\
\ud83d\udcca Creating visualization...")
    visualize_comparison(images, true_masks, predictions, filenames, metrics_list)
    
    print("="*60)

if __name__ == "__main__":
    # Try to evaluate different model files
    model_files = [
        "fixed_unet_pons_midbrain.h5",
        "best_fixed_unet.h5",
        "enhanced_unet_pons_midbrain.h5",
        "best_attention_unet.h5"
    ]
    
    model_found = False
    for model_file in model_files:
        if os.path.exists(model_file):
            evaluate_model(model_file)
            model_found = True
            break
    
    if not model_found:
        print("\u274c No trained model found!")
        print("Available model files to look for:")
        for model_file in model_files:
            print(f"   - {model_file}")
        print("\
Please train a model first using:")
        print("   python fixed_unet_trainer.py")
