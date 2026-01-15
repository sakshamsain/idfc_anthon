#!/usr/bin/env python3
"""
IDFC Document AI - Main Executable
CLI entry point for document processing pipeline.
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('processing.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

from utils.pdf_ingestion import PDFIngestion, get_pdf_files
from utils.image_utils import ImagePreprocessor
from utils.ocr_engine import OCREngine
from utils.detector import SignatureDetector
from utils.field_parser import FieldParser
from utils.postprocess import PostProcessor
from utils.metrics import MetricsCalculator


def main():
    """Main entry point."""
    # Parse arguments
    args = parse_arguments()

    # Configure logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Verbose mode enabled")

    logger.info("=" * 70)
    logger.info("IDFC Document AI - Tractor Loan Quotation Extraction")
    logger.info("=" * 70)

    # Validate inputs
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get PDF files
    try:
        pdf_files = get_pdf_files(input_dir)
    except Exception as e:
        logger.error(f"Failed to discover PDF files: {e}")
        sys.exit(1)

    if not pdf_files:
        logger.warning(f"No PDF files found in {input_dir}")
        sys.exit(0)

    logger.info(f"Found {len(pdf_files)} PDF files to process")

    # Initialize components
    pdf_ingestion = PDFIngestion(dpi=200)
    image_preprocessor = ImagePreprocessor()
    ocr_engine = OCREngine()
    detec
