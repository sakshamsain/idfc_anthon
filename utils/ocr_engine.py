"""
OCR Engine Module
Wraps PaddleOCR for multilingual text extraction.
"""

import logging
import time
import numpy as np
from typing import List, Dict, Optional, Union
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False


@dataclass
class TextBlock:
    """Represents a text block detected by OCR."""
    text: str
    bbox: List[List[float]]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    confidence: float
    language: str = 'unknown'


@dataclass
class OCRResult:
    """Complete OCR result for an image."""
    full_text: str
    blocks: List[Dict]
    avg_confidence: float
    processing_time: float
    num_blocks: int
    languages_detected: List[str]


class OCREngine:
    """
    Wraps PaddleOCR for efficient multilingual text extraction.
    Supports English, Hindi, and Gujarati.
    """

    def __init__(self, languages: Optional[List[str]] = None):
        """
        Initialize OCR engine.

        Args:
            languages: List of language codes (default: ['en', 'hi', 'gu'])

        Raises:
            RuntimeError: If PaddleOCR is not installed
        """
        if not PADDLEOCR_AVAILABLE:
            raise RuntimeError("PaddleOCR not installed. Run: pip install paddleocr")

        self.languages = languages or ['en', 'hi', 'gu']

        logger.info(f"Initializing PaddleOCR with languages: {self.languages}")

        # Initialize PaddleOCR
        self.ocr = PaddleOCR(
            use_gpu=False,  # CPU-friendly
            lang=self.languages,
            show_log=False,
            det_threshold=0.5,
            rec_threshold=0.5,
        )

    def extract_text(self, image: np.ndarray) -> str:
        """
        Extract text from image (simple version).

        Args:
            image: Input image as numpy array

        Returns:
            Extracted text as string
        """
        result = self.ocr.ocr(image, cls=True)
        text_lines = []

        if result and result[0]:
            for line in result[0]:
                if line[1]:  # Check if recognition result exists
                    text_lines.append(line[1][0])

        return '\n'.join(text_lines)

    def extract_text_with_layout(
        self, image: np.ndarray
    ) -> OCRResult:
        """
        Extract text with layout information (bounding boxes).

        Args:
            image: Input image as numpy array

        Returns:
            OCRResult object with full text, blocks, and metadata
        """
        start_time = time.time()

        try:
            # Run OCR
            result = self.ocr.ocr(image, cls=True)

            # Parse results
            blocks = []
            text_lines = []
            confidences = []
            languages_detected = set()

            if result and result[0]:
                for line in result[0]:
                    if len(line) >= 2:
                        bbox, text_conf = line[0], line[1]
                        text = text_conf[0]
                        confidence = float(text_conf[1])

                        # Convert bbox to standard format [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                        bbox_list = [list(point) for point in bbox]

                        # Detect language (simple heuristic)
                        language = self._detect_language(text)
                        languages_detected.add(language)

                        blocks.append({
                            'text': text,
                            'bbox': bbox_list,
                            'confidence': confidence,
                            'language': language,
                        })

                        text_lines.append(text)
                        confidences.append(confidence)

            # Calculate statistics
            full_text = '\n'.join(text_lines)
            avg_confidence = (
                np.mean(confidences) if confidences else 0.0
            )
            processing_time = time.time() - start_time

            result = OCRResult(
                full_text=full_text,
                blocks=blocks,
                avg_confidence=float(avg_confidence),
                processing_time=processing_time,
                num_blocks=len(blocks),
                languages_detected=list(languages_detected),
            )

            logger.info(
                f"OCR: {len(blocks)} blocks, "
                f"{avg_confidence:.2f} avg confidence, "
                f"{processing_time:.2f}s"
            )

            return result

        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return OCRResult(
                full_text="",
                blocks=[],
                avg_confidence=0.0,
                processing_time=time.time() - start_time,
                num_blocks=0,
                languages_detected=[],
            )

    def _detect_language(self, text: str) -> str:
        """
        Detect language of text using simple heuristic.

        Args:
            text: Input text

        Returns:
            Language code: 'en', 'hi', 'gu', or 'unknown'
        """
        # Hindi character ranges
        hindi_start, hindi_end = 0x0900, 0x097F
        # Gujarati character ranges
        gujarati_start, gujarati_end = 0x0A80, 0x0AFF

        hindi_count = 0
        gujarati_count = 0
        total_chars = 0

        for char in text:
            code = ord(char)
            if hindi_start <= code <= hindi_end:
                hindi_count += 1
            elif gujarati_start <= code <= gujarati_end:
                gujarati_count += 1
            # Count non-space characters
            if not char.isspace():
                total_chars += 1

        if total_chars == 0:
            return 'unknown'

        hindi_ratio = hindi_count / total_chars
        gujarati_ratio = gujarati_count / total_chars

        if hindi_ratio > 0.3:
            return 'hi'
        elif gujarati_ratio > 0.3:
            return 'gu'
        else:
            return 'en'

    def batch_ocr(
        self, images: List[np.ndarray]
    ) -> List[OCRResult]:
        """
        Process multiple images.

        Args:
            images: List of images

        Returns:
            List of OCRResult objects
        """
        results = []
        for i, image in enumerate(images):
            logger.info(f"Processing image {i + 1}/{len(images)}")
            result = self.extract_text_with_layout(image)
            results.append(result)

        return results
