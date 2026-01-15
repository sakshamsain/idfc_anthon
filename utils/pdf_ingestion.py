"""
PDF Ingestion Module
Handles PDF file discovery, loading, and conversion to images.
"""

import logging
from pathlib import Path
from typing import List, Optional
import numpy as np

try:
    import fitz  # PyMuPDF
    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False

try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False

logger = logging.getLogger(__name__)


class PDFIngestion:
    """
    Handles PDF file loading and conversion to numpy arrays (images).
    Supports multiple PDF libraries with fallback mechanism.
    """

    def __init__(self, dpi: int = 200):
        """
        Initialize PDF ingestion engine.

        Args:
            dpi: Resolution for PDF to image conversion (default: 200)
        """
        self.dpi = dpi
        self.use_fitz = FITZ_AVAILABLE
        self.use_pdf2image = PDF2IMAGE_AVAILABLE

        if not self.use_fitz and not self.use_pdf2image:
            raise RuntimeError(
                "No PDF library available. Install PyMuPDF or pdf2image."
            )

    def pdf_to_images(self, pdf_path: Path) -> List[np.ndarray]:
        """
        Convert PDF pages to numpy array images.

        Args:
            pdf_path: Path to input PDF file

        Returns:
            List of numpy arrays, one per page (RGB format)

        Raises:
            FileNotFoundError: If PDF file not found
            RuntimeError: If conversion fails
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        # Try PyMuPDF first (faster and more reliable)
        if self.use_fitz:
            try:
                return self._pdf_to_images_fitz(pdf_path)
            except Exception as e:
                logger.warning(f"PyMuPDF conversion failed: {e}")
                if not self.use_pdf2image:
                    raise

        # Fallback to pdf2image
        if self.use_pdf2image:
            return self._pdf_to_images_pdf2image(pdf_path)

        raise RuntimeError(f"Failed to convert PDF: {pdf_path}")

    def _pdf_to_images_fitz(self, pdf_path: Path) -> List[np.ndarray]:
        """Convert PDF using PyMuPDF (fitz)."""
        try:
            doc = fitz.open(str(pdf_path))
            images = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                # Render page as image with specified DPI
                zoom = self.dpi / 72  # Default PDF DPI is 72
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False)

                # Convert to numpy array
                img_data = np.frombuffer(pix.samples, dtype=np.uint8)
                img_array = img_data.reshape(pix.height, pix.width, pix.n)

                # Ensure RGB format (discard alpha if present)
                if img_array.shape[2] == 4:
                    img_array = img_array[:, :, :3]

                images.append(img_array)

            doc.close()
            logger.info(f"Converted {len(images)} pages from {pdf_path.name}")
            return images

        except Exception as e:
            logger.error(f"PyMuPDF conversion failed: {e}")
            raise

    def _pdf_to_images_pdf2image(self, pdf_path: Path) -> List[np.ndarray]:
        """Convert PDF using pdf2image library."""
        try:
            from PIL import Image
            import io

            pil_images = convert_from_path(str(pdf_path), dpi=self.dpi)
            images = []

            for pil_img in pil_images:
                # Convert PIL Image to numpy array
                img_array = np.array(pil_img)

                # Ensure RGB format
                if len(img_array.shape) == 2:  # Grayscale
                    img_array = np.stack([img_array] * 3, axis=-1)
                elif img_array.shape[2] == 4:  # RGBA
                    img_array = img_array[:, :, :3]

                images.append(img_array)

            logger.info(f"Converted {len(images)} pages from {pdf_path.name}")
            return images

        except Exception as e:
            logger.error(f"pdf2image conversion failed: {e}")
            raise

    def load_pdf(self, pdf_path: Path) -> dict:
        """
        Load and convert a single PDF file.

        Args:
            pdf_path: Path to PDF file

        Returns:
            Dictionary with:
                - 'path': Path object
                - 'name': Filename without extension
                - 'pages': List of numpy arrays (images)
                - 'num_pages': Number of pages
                - 'error': Error message if failed, None otherwise
        """
        try:
            pdf_path = Path(pdf_path)
            pages = self.pdf_to_images(pdf_path)

            return {
                'path': pdf_path,
                'name': pdf_path.stem,
                'pages': pages,
                'num_pages': len(pages),
                'error': None
            }

        except Exception as e:
            logger.error(f"Failed to load {pdf_path}: {e}")
            return {
                'path': pdf_path,
                'name': pdf_path.stem,
                'pages': [],
                'num_pages': 0,
                'error': str(e)
            }


def get_pdf_files(directory: Path, recursive: bool = True) -> List[Path]:
    """
    Discover all PDF files in a directory.

    Args:
        directory: Directory to search
        recursive: Whether to search subdirectories

    Returns:
        List of Path objects pointing to PDF files
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    # Search for PDF files
    if recursive:
        pdf_files = list(directory.rglob('*.pdf'))
    else:
        pdf_files = list(directory.glob('*.pdf'))

    # Also include uppercase extensions
    if recursive:
        pdf_files.extend(directory.rglob('*.PDF'))
    else:
        pdf_files.extend(directory.glob('*.PDF'))

    # Remove duplicates and sort
    pdf_files = sorted(set(pdf_files))
    logger.info(f"Found {len(pdf_files)} PDF files in {directory}")

    return pdf_files