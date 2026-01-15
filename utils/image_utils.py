
# Image Preprocessing Module
# Provides image enhancement and preprocessing utilities for OCR.

import logging
import cv2
import numpy as np
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Handles image preprocessing for improved OCR accuracy.
    Supports contrast enhancement, denoising, and binarization.
    """

    def __init__(self):
        """Initialize image preprocessor."""
        self.target_size = None

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply full preprocessing pipeline to image.

        Args:
            image: Input image as numpy array (RGB)

        Returns:
            Preprocessed image (RGB)
        """
        # Convert to BGR for OpenCV
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Apply preprocessing steps
        image_denoised = self.denoise(image_bgr)
        image_enhanced = self.enhance_contrast(image_denoised)

        # Convert back to RGB
        image_rgb = cv2.cvtColor(image_enhanced, cv2.COLOR_BGR2RGB)

        return image_rgb

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Remove noise from image using bilateral filtering.

        Args:
            image: Input image (BGR)

        Returns:
            Denoised image
        """
        try:
            # Bilateral filter preserves edges while reducing noise
            denoised = cv2.bilateralFilter(image, 9, 75, 75)
            return denoised
        except Exception as e:
            logger.warning(f"Denoising failed: {e}")
            return image

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Args:
            image: Input image (BGR)

        Returns:
            Contrast-enhanced image
        """
        try:
            # Convert to LAB color space for better contrast enhancement
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l_clahe = clahe.apply(l)

            # Merge channels back
            lab_enhanced = cv2.merge([l_clahe, a, b])
            enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

            return enhanced
        except Exception as e:
            logger.warning(f"Contrast enhancement failed: {e}")
            return image

    def binarize(
        self, image: np.ndarray, threshold: int = 127
    ) -> np.ndarray:
        """
        Convert image to binary using Otsu's thresholding.

        Args:
            image: Input image (BGR or grayscale)
            threshold: Initial threshold value

        Returns:
            Binary image (0 or 255)
        """
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

            # Apply Otsu's thresholding
            _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_OTSU)
            return binary
        except Exception as e:
            logger.warning(f"Binarization failed: {e}")
            return image

    def resize_image(
        self, image: np.ndarray, max_width: int = 1920, max_height: int = 1440
    ) -> np.ndarray:
        """
        Resize image while maintaining aspect ratio.

        Args:
            image: Input image
            max_width: Maximum width
            max_height: Maximum height

        Returns:
            Resized image (if needed)
        """
        height, width = image.shape[:2]

        # Check if resizing is needed
        if width <= max_width and height <= max_height:
            return image

        # Calculate scaling factor
        scale = min(max_width / width, max_height / height)
        new_width = int(width * scale)
        new_height = int(height * scale)

        # Resize image
        resized = cv2.resize(
            image, (new_width, new_height), interpolation=cv2.INTER_AREA
        )
        logger.debug(f"Resized image from {width}x{height} to {new_width}x{new_height}")

        return resized

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Convert image to grayscale.

        Args:
            image: Input image (BGR or RGB)

        Returns:
            Grayscale image
        """
        if len(image.shape) == 2:
            return image

        # Assume BGR for OpenCV
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return gray

    def get_image_info(self, image: np.ndarray) -> dict:
        """
        Get image metadata.

        Args:
            image: Input image

        Returns:
            Dictionary with image properties
        """
        height, width = image.shape[:2]
        channels = image.shape[2] if len(image.shape) == 3 else 1
        dtype = str(image.dtype)

        return {
            'width': width,
            'height': height,
            'channels': channels,
            'dtype': dtype,
            'aspect_ratio': width / height if height > 0 else 0,
        }