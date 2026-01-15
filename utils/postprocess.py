"""
Post-processing Module
Data validation, normalization, and confidence calculation.
"""

import logging
import json
from typing import Dict, Optional, Union, Any
from datetime import datetime

logger = logging.getLogger(__name__)


class PostProcessor:
    """
    Post-processing of extracted data.
    Validates, normalizes, and calculates confidence scores.
    """

    def __init__(self):
        """Initialize post-processor."""
        self.output_schema = {
            'doc_id': None,
            'status': 'success',
            'fields': {},
            'overall_confidence': 0.0,
            'num_pages': 0,
            'processing_time_sec': 0.0,
            'cost_estimate_usd': 0.0,
            'error': None,
            'timestamp': None,
        }

    def validate_fields(self, fields: Dict) -> Dict:
        """
        Validate extracted fields against expected types and formats.

        Args:
            fields: Dictionary of extracted fields

        Returns:
            Dictionary of validation results
        """
        validation_results = {}

        for field_name, field_value in fields.items():
            validation_results[field_name] = self._validate_field(
                field_name, field_value
            )

        return validation_results

    def _validate_field(self, field_name: str, field_value: Dict) -> Dict:
        """
        Validate individual field.

        Args:
            field_name: Field name
            field_value: Field dictionary with 'value', 'confidence', 'found'

        Returns:
            Validation result
        """
        if not field_value or not field_value.get('found'):
            return field_value

        value = field_value.get('value')
        field_type = self._get_expected_type(field_name)

        # Type validation
        if field_type == 'int':
            if not isinstance(value, int):
                logger.warning(f"Field {field_name}: expected int, got {type(value)}")
                fiel
