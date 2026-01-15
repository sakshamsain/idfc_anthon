"""
IDFC Document AI - Utility Package Initialization
Exports main classes and functions for document processing pipeline.
"""

__version__ = "1.0.0"
__author__ = "IDFC ML Team"

from .pdf_ingestion import PDFIngestion, get_pdf_files
from .image_utils import ImagePreprocessor
from .ocr_engine import OCREngine
from .detector import SignatureDetector
from .field_parser import FieldParser
from .postprocess import PostProcessor
from .metrics import MetricsCalculator

__all__ = [
    'PDFIngestion',
    'ImagePreprocessor',
    'OCREngine',
    'SignatureDetector',
    'FieldParser',
    'PostProcessor',
    'MetricsCalculator',
    'get_pdf_files',
]