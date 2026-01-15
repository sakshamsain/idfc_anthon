"""
Detector Module
Signature and stamp detection using OpenCV contour detection.
"""

import logging
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Result of visual element detection."""
    present: bool
    bbox: List[int]  # [x, y, w, h]
    confidence: float
    area: int = 0


class SignatureDetector:
    """
    Detects signatures and stamps using contour analysis.
    Lightweight, template-free approach using shape and position heuristics.
    """

    def __init__(
        self,
        min_area: int = 500,
        max_area: int = 200000,
        aspect_ratio_range: Tuple[float, float] = (0.5, 3.0),
    ):
        """
        Initialize detector.

        Args:
            min_area: Minimum contour area in pixels
            max_area: Maximum contour area in pixels
            aspect_ratio_range: (min_ratio, max_ratio) for width/height
        """
        self.min_area = min_area
        self.max_area = max_area
        self.aspect_ratio_min, self.aspect_ratio_max = aspect_ratio_range

    def detect_signature(
        self, image: np.ndarray, region: Optional[Dict] = None
    ) -> DetectionResult:
        """
        Detect signature in document.

        Signatures typically appear at bottom of document.

        Args:
            image: Input image (RGB or BGR)
            region: Optional region dict with {'x', 'y', 'width', 'height'}
                   to limit search area (useful for bottom region)

        Returns:
            DetectionResult with presence, bbox, and confidence
        """
        return self._detect_element(
            image,
            region=region,
            min_area=self.min_area,
            max_area=self.max_area * 0.5,  # Signatures are typically smaller
            position_preference='bottom',
            name='signature'
        )

    def detect_stamp(
        self, image: np.ndarray, region: Optional[Dict] = None
    ) -> DetectionResult:
        """
        Detect official stamp in document.

        Stamps can appear anywhere but often in top-right or center.

        Args:
            image: Input image (RGB or BGR)
            region: Optional region dict with {'x', 'y', 'width', 'height'}

        Returns:
            DetectionResult with presence, bbox, and confidence
        """
        return self._detect_element(
            image,
            region=region,
            min_area=self.min_area,
            max_area=self.max_area,
            position_preference='center',
            name='stamp'
        )

    def _detect_element(
        self,
        image: np.ndarray,
        region: Optional[Dict] = None,
        min_area: int = 500,
        max_area: int = 200000,
        position_preference: str = 'any',
        name: str = 'element'
    ) -> DetectionResult:
        """
        Generic element detection using contour analysis.

        Args:
            image: Input image
            region: Optional search region
            min_area: Minimum contour area
            max_area: Maximum contour area
            position_preference: 'bottom', 'center', or 'any'
            name: Element name for logging

        Returns:
            DetectionResult
        """
        try:
            # Convert to BGR if RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            else:
                image_bgr = image

            # Extract region if specified
            if region:
                x, y = region['x'], region['y']
                w, h = region['width'], region['height']
                search_image = image_bgr[y:y+h, x:x+w]
                region_offset = (x, y)
            else:
                search_image = image_bgr
                region_offset = (0, 0)

            # Preprocess
            gray = cv2.cvtColor(search_image, cv2.COLOR_BGR2GRAY)
            binary = self._adaptive_threshold(gray)

            # Find contours
            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            # Filter contours
            valid_contours = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if min_area <= area <= max_area:
                    valid_contours.append(contour)

            if not valid_contours:
                logger.debug(f"No {name} detected")
                return DetectionResult(present=False, bbox=[0, 0, 0, 0], confidence=0.0)

            # Select best contour based on preference
            best_contour = self._select_best_contour(
                valid_contours, search_image.shape, position_preference
            )

            if best_contour is None:
                return DetectionResult(present=False, bbox=[0, 0, 0, 0], confidence=0.0)

            # Get bounding box
            x, y, w, h = cv2.boundingRect(best_contour)
            area = cv2.contourArea(best_contour)

            # Adjust for region offset
            x += region_offset[0]
            y += region_offset[1]

            # Calculate confidence based on shape regularity
            confidence = self._calculate_confidence(best_contour, area)

            logger.info(
                f"{name} detected at ({x}, {y}) "
                f"size {w}x{h}, confidence {confidence:.2f}"
            )

            return DetectionResult(
                present=True,
                bbox=[x, y, w, h],
                confidence=confidence,
                area=int(area)
            )

        except Exception as e:
            logger.error(f"Element detection failed: {e}")
            return DetectionResult(present=False, bbox=[0, 0, 0, 0], confidence=0.0)

    def _adaptive_threshold(self, gray: np.ndarray) -> np.ndarray:
        """Apply adaptive thresholding for document analysis."""
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        return binary

    def _select_best_contour(
        self,
        contours: List,
        image_shape: Tuple,
        position_preference: str
    ):
        """
        Select best contour based on position preference.

        Args:
            contours: List of valid contours
            image_shape: Shape of image (height, width)
            position_preference: 'bottom', 'center', or 'any'

        Returns:
            Best matching contour or None
        """
        if position_preference == 'any':
            # Return largest contour by area
            return max(contours, key=cv2.contourArea)

        height, width = image_shape[:2]
        scores = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)

            # Calculate position score
            if position_preference == 'bottom':
                # Prefer bottom region (y > 0.6 * height)
                y_center = y + h / 2
                position_score = max(0, (y_center - 0.6 * height) / (0.4 * height))
            elif position_preference == 'center':
                # Prefer center region
                y_center = y + h / 2
                x_center = x + w / 2
                cy_score = 1 - abs(y_center - 0.5 * height) / (0.5 * height)
                cx_score = 1 - abs(x_center - 0.5 * width) / (0.5 * width)
                position_score = (cy_score + cx_score) / 2
            else:
                position_score = 0

            # Combined score: area + position
            combined_score = area * (0.5 + 0.5 * position_score)
            scores.append((contour, combined_score))

        if scores:
            best_contour = max(scores, key=lambda x: x[1])[0]
            return best_contour

        return None

    def _calculate_confidence(
        self, contour, area: float
    ) -> float:
        """
        Calculate confidence based on contour shape regularity.

        Args:
            contour: OpenCV contour
            area: Contour area

        Returns:
            Confidence score 0.0-1.0
        """
        # Approximate contour
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Fit circle
        (x, y), radius = cv2.minEnclosingCircle(contour)
        circle_area = np.pi * radius ** 2

        if circle_area > 0:
            # How well contour fits enclosing circle
            compactness = area / circle_area
        else:
            compactness = 0

        # Confidence based on compactness
        confidence = min(compactness, 1.0)
        return float(confidence)
