"""
Integration Test Example
Quick validation that all modules work together.
"""

import sys
import logging
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test that all modules can be imported."""
    logger.info("Testing imports...")
    try:
        from utils.pdf_ingestion import PDFIngestion, get_pdf_files
        from utils.image_utils import ImagePreprocessor
        from utils.ocr_engine import OCREngine
        from utils.detector import SignatureDetector
        from utils.field_parser import FieldParser
        from utils.postprocess import PostProcessor
        from utils.metrics import MetricsCalculator
        logger.info("✓ All imports successful")
        return True
    except ImportError as e:
        logger.error(f"✗ Import failed: {e}")
        return False


def test_image_preprocessing():
    """Test image preprocessing module."""
    logger.info("Testing image preprocessing...")
    try:
        from utils.image_utils import ImagePreprocessor
        
        preprocessor = ImagePreprocessor()
        
        # Create test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test preprocessing
        result = preprocessor.preprocess_image(test_image)
        
        assert result.shape == test_image.shape
        logger.info("✓ Image preprocessing works")
        return True
    except Exception as e:
        logger.error(f"✗ Image preprocessing failed: {e}")
        return False


def test_ocr_engine():
    """Test OCR engine initialization."""
    logger.info("Testing OCR engine...")
    try:
        from utils.ocr_engine import OCREngine
        
        engine = OCREngine(languages=['en'])
        logger.info("✓ OCR engine initialized")
        return True
    except Exception as e:
        logger.error(f"✗ OCR engine failed: {e}")
 
