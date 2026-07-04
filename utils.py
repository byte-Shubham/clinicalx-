import torch
import torchvision
import torchxrayvision as xrv
import numpy as np
import cv2
from PIL import Image
import skimage.io
from io import BytesIO
import base64
import time
import logging
import pydicom
import os


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class XRayProcessor:
    """Handles X-ray image processing and model inference"""

    def __init__(self, device='cpu'):
        self.device = torch.device(device)
        self.model = None
        self.transform = None
        self.load_model()

    def load_model(self):
        """Warm-load model at app startup (required by spec)"""
        try:
            logger.info("Loading torchxrayvision DenseNet121-res224-all model...")
            self.model = xrv.models.DenseNet(weights="densenet121-res224-all")
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Model loaded successfully on device: {self.device}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise

    def handle_dicom(self, filepath):
        """Handle DICOM files - strip metadata before processing (required by spec)"""
        try:
            logger.info(f"Processing DICOM file: {filepath}")
            dcm = pydicom.dcmread(filepath)

            # Strip private tags (metadata) for de-identification
            dcm.remove_private_tags()

            # Extract pixel array
            pixel_array = dcm.pixel_array

            # Normalize to 0-255 range
            if pixel_array.dtype != np.uint8:
                pixel_array = (
                    (pixel_array - pixel_array.min())
                    / (pixel_array.max() - pixel_array.min())
                    * 255
                ).astype(np.uint8)

            return pixel_array

        except Exception as e:
            logger.error(f"Error handling DICOM file: {str(e)}")
            raise

    def preprocess_image(self, image_path):
        """Preprocess image for model input (required by spec)

        Returns:
            - img_tensor: Processed PyTorch tensor
            - img_np: Original image as numpy array
            - preprocess_time: Time taken for preprocessing
        """
        start_time = time.time()

        try:
            # Load image based on file type
            if image_path.lower().endswith(('.dcm', '.dicom')):
                img = self.handle_dicom(image_path)
            else:
                img = skimage.io.imread(image_path)

            # Convert to float
            if img.dtype != np.float32:
                img = img.astype(np.float32)
                if img.max() > 1:
                    img = xrv.datasets.normalize(img, 255)
                else:
                    img = xrv.datasets.normalize(img, 1)

            # Convert to grayscale if needed (required by spec)
            if len(img.shape) == 3:
                img = img.mean(axis=2)

            # Add batch dimension
            img = img[None, ...]

            # Apply torchxrayvision transforms (resize to 224x224, center crop)
            img = xrv.datasets.XRayResizer(224)(img)

            # Convert to tensor and add batch dimension
            img_tensor = torch.from_numpy(img).unsqueeze(0).float().to(self.device)

            preprocess_time = time.time() - start_time

            logger.info(f"Preprocessing completed in {preprocess_time*1000:.2f}ms")
            return img_tensor, img, preprocess_time

        except Exception as e:
            logger.error(f"Error preprocessing image: {str(e)}")
            raise

    def predict(self, image_path):
        """Run inference and return predictions (required by spec)

        Returns:
            - predictions: Dict with pathology labels and probabilities
            - original_image: Original image numpy array
            - preprocess_time: Preprocessing latency
            - inference_time: Inference latency
            - image_tensor: Processed tensor (for heatmap generation)
            - raw_logits: Raw model outputs
        """
        try:
            # Preprocess image
            img_tensor, img_np, preprocess_time = self.preprocess_image(image_path)

            # Run inference (measure latency as required by spec)
            inference_start = time.time()
            with torch.no_grad():
                logits = self.model(img_tensor)
            inference_time = time.time() - inference_start

            logger.info(f"Inference completed in {inference_time*1000:.2f}ms")

            # Get probabilities using sigmoid
            probs = torch.sigmoid(logits).cpu().numpy()  # shape: (1, num_classes)
            probs_flat = probs[0]  # extract first batch element → shape: (num_classes,)

            # Pathology labels from torchxrayvision
            pathology_labels = list(self.model.pathologies)

            # Create predictions dictionary (18 pathologies as per spec)
            predictions = {}
            for i, label in enumerate(pathology_labels):
                if i < len(probs_flat):
                    predictions[label] = float(probs_flat[i])

            # Sort by confidence (highest first)
            sorted_predictions = dict(
                sorted(predictions.items(), key=lambda x: x[1], reverse=True)
            )

            return {
                'predictions': sorted_predictions,
                'original_image': img_np,
                'preprocess_time': preprocess_time,
                'inference_time': inference_time,
                'image_tensor': img_tensor,
                'raw_logits': logits
            }

        except Exception as e:
            logger.error(f"Error in prediction: {str(e)}")
            raise


class GradCAMVisualizer:
    """Generate Grad-CAM heatmaps for explainability (required by spec)"""

    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = torch.device(device)
        self.activation = None
        self.gradient = None
        self.hooks = []

    def register_hooks(self, target_layer):
        """Register forward and backward hooks"""

        def forward_hook(module, input, output):
            self.activation = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradient = grad_output.detach()

        h1 = target_layer.register_forward_hook(forward_hook)
        h2 = target_layer.register_full_backward_hook(backward_hook)
        self.hooks = [h1, h2]

    def remove_hooks(self):
        """Remove hooks to prevent memory leaks"""
        for hook in self.hooks:
            hook.remove()

    def generate_heatmap(self, input_tensor, target_class=None):
        """Generate Grad-CAM heatmap (required by spec)"""
        try:
            # Forward pass
            logits = self.model(input_tensor)

            if target_class is None:
                target_class = torch.argmax(logits, dim=1).item()

            self.model.zero_grad()

            # Create one-hot vector for target class
            one_hot = torch.zeros_like(logits)
            one_hot[0, target_class] = 1

            # Backward pass
            logits.backward(gradient=one_hot)

            # Compute Grad-CAM
            weights = torch.mean(self.gradient, dim=[2, 3], keepdim=True)
            heatmap = torch.sum(weights * self.activation, dim=1, keepdim=True)
            heatmap = torch.relu(heatmap)

            # Normalize to [0, 1]
            heatmap_max = torch.max(heatmap)
            if heatmap_max > 0:
                heatmap = heatmap / heatmap_max

            heatmap = heatmap.squeeze().cpu().numpy()
            return heatmap, target_class

        except Exception as e:
            logger.error(f"Error generating heatmap: {str(e)}")
            raise

    def overlay_heatmap(self, original_img, heatmap):
        """Overlay Grad-CAM heatmap on original image (required by spec)"""
        try:
            # Normalize original image to 0-255
            original_normalized = (
                (original_img - original_img.min())
                / (original_img.max() - original_img.min())
                * 255
            ).astype(np.uint8)

            # Resize heatmap to match original dimensions
            target_size = original_normalized.shape[0]
            heatmap_resized = cv2.resize(heatmap, (target_size, target_size))

            # Apply jet colormap
            heatmap_colored = cv2.applyColorMap(
                (heatmap_resized * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

            # Blend images (60% original, 40% heatmap)
            overlay = cv2.addWeighted(
                cv2.cvtColor(original_normalized, cv2.COLOR_GRAY2RGB),
                0.6,
                heatmap_colored,
                0.4,
                0
            )

            return Image.fromarray(overlay)

        except Exception as e:
            logger.error(f"Error overlaying heatmap: {str(e)}")
            raise


def image_to_base64(img):
    """Convert PIL Image to base64 string for frontend display"""
    try:
        buffered = BytesIO()
        img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"
    except Exception as e:
        logger.error(f"Error converting image to base64: {str(e)}")
        return None


def allowed_file(filename, allowed_extensions):
    """Validate file type (required by spec) - WITH DEBUG"""
    if not filename or '.' not in filename:
        print(f"❌ Invalid filename format: {filename}")
        return False

    file_ext = filename.rsplit('.', 1)[1].lower()
    is_allowed = file_ext in allowed_extensions

    print(f"File: {filename}, Extension: {file_ext}, Allowed: {is_allowed}")
    return is_allowed