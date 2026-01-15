"""
Field Parser Module
Rule-based extraction of structured fields from OCR results.
"""

import logging
import re
from typing import List, Dict, Optional, Union
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)


class FieldParser:
    """
    Extracts structured fields from OCR text and layout information.
    Uses rule-based parsing with regex and fuzzy matching.
    """

    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize field parser.

        Args:
            confidence_threshold: Minimum confidence for field acceptance
        """
        self.confidence_threshold = confidence_threshold

        # Define keywords for each field
        self.keywords = {
            'dealer_name': ['dealer', 'dealership', 'name', 'डीलर', 'વેપારી'],
            'model_name': ['model', 'tractor', 'ટ્રેક્ટર', 'ट्रैक्टर'],
            'horse_power': ['hp', 'horse power', 'power', 'अश्वशक्ति'],
            'asset_cost': ['cost', 'price', 'amount', 'value', 'कीमत', 'કિંમત'],
        }

    def parse_all_fields(
        self, text: str, blocks: List[Dict]
    ) -> Dict[str, Dict]:
        """
        Extract all supported fields from document.

        Args:
            text: Full text from OCR
            blocks: List of text blocks with layout info

        Returns:
            Dictionary with all extracted fields
        """
        fields = {
            'dealer_name': self._parse_field(
                'dealer_name', text, blocks
            ),
            'model_name': self._parse_field(
                'model_name', text, blocks
            ),
            'horse_power': self._parse_field(
                'horse_power', text, blocks, field_type='int'
            ),
            'asset_cost': self._parse_field(
                'asset_cost', text, blocks, field_type='int'
            ),
        }

        return fields

    def _parse_field(
        self,
        field_name: str,
        text: str,
        blocks: List[Dict],
        field_type: str = 'str'
    ) -> Dict:
        """
        Generic field extraction.

        Args:
            field_name: Name of field to extract
            text: Full OCR text
            blocks: Text blocks with layout
            field_type: 'str' or 'int'

        Returns:
            Dictionary with 'value', 'confidence', 'found'
        """
        keywords = self.keywords.get(field_name, [])

        # Try to find keyword in text
        keyword_match = self._find_keyword(text, keywords)

        if keyword_match:
            keyword, match_pos = keyword_match
            # Extract value after keyword
            value = self._extract_value_after_keyword(
                text, match_pos + len(keyword), field_type=field_type
            )

            if value is not None:
                confidence = self._calculate_field_confidence(
                    value, field_name, field_type
                )

                return {
                    'value': value,
                    'confidence': confidence,
                    'found': confidence >= self.confidence_threshold
                }

        # Field not found
        return {
            'value': None,
            'confidence': 0.0,
            'found': False
        }

    def _find_keyword(
        self, text: str, keywords: List[str]
    ) -> Optional[tuple]:
        """
        Find keyword in text using fuzzy matching.

        Args:
            text: Text to search
            keywords: List of keywords

        Returns:
            Tuple of (matched_keyword, position) or None
        """
        text_lower = text.lower()

        # Try exact match first
        for keyword in keywords:
            keyword_lower = keyword.lower()
            pos = text_lower.find(keyword_lower)
            if pos != -1:
                return (keyword, pos)

        # Try fuzzy matching (for misspellings)
        best_match = None
        best_score = 0
        best_pos = -1

        for i in range(len(text) - 3):
            substring = text[i:i+10]
            for keyword in keywords:
                score = fuzz.token_sort_ratio(substring.lower(), keyword.lower())
                if score > best_score and score > 80:
                    best_score = score
                    best_match = keyword
                    best_pos = i

        if best_match:
            return (best_match, best_pos)

        return None

    def _extract_value_after_keyword(
        self, text: str, start_pos: int, field_type: str = 'str'
    ) -> Optional[Union[str, int]]:
        """
        Extract value following keyword position.

        Args:
            text: Full text
            start_pos: Position after keyword
            field_type: 'str' or 'int'

        Returns:
            Extracted value or None
        """
        # Get next 100 characters after keyword
        remaining_text = text[start_pos:start_pos+100]

        # Remove leading whitespace and special characters
        remaining_text = remaining_text.lstrip(': -').strip()

        if field_type == 'int':
            return self._extract_number(remaining_text)
        else:
            return self._extract_text_value(remaining_text)

    def _extract_number(self, text: str) -> Optional[int]:
        """
        Extract first number from text.

        Args:
            text: Input text

        Returns:
            First number found or None
        """
        # Match integers (with optional commas for thousands)
        match = re.search(r'(\d{1,3}(?:,\d{3})*|\d+)', text)

        if match:
            number_str = match.group(1).replace(',', '')
            try:
                return int(number_str)
            except ValueError:
                return None

        return None

    def _extract_text_value(self, text: str) -> Optional[str]:
        """
        Extract text value (next word/line).

        Args:
            text: Input text

        Returns:
            Extracted text or None
        """
        # Get first line until punctuation or newline
        lines = text.split('\n')
        if not lines:
            return None

        value = lines[0].strip()

        # Clean up: remove common OCR artifacts
        value = re.sub(r'[^a-zA-Z0-9\s\-._]', '', value)
        value = value.strip()

        # Require minimum length
        if len(value) < 2:
            return None

        return value

    def _calculate_field_confidence(
        self, value: Union[str, int], field_name: str, field_type: str
    ) -> float:
        """
        Calculate confidence for extracted field.

        Args:
            value: Extracted value
            field_name: Field name
            field_type: Type of field

        Returns:
            Confidence score 0.0-1.0
        """
        if value is None:
            return 0.0

        confidence = 0.5  # Base confidence

        # Type-specific validation
        if field_type == 'int':
            if isinstance(value, int):
                # Check if value is in reasonable range
                if field_name == 'horse_power' and 5 <= value <= 500:
                    confidence = 0.85
                elif field_name == 'asset_cost' and 100000 <= value <= 5000000:
                    confidence = 0.85
                else:
                    confidence = 0.6
            else:
                confidence = 0.3
        else:  # str
            if isinstance(value, str) and len(value) >= 3:
                confidence = 0.8

        return float(confidence)

    def parse_dealer_name(self, text: str, blocks: List[Dict]) -> Optional[str]:
        """Extract dealer name."""
        result = self._parse_field('dealer_name', text, blocks, field_type='str')
        return result['value'] if result['found'] else None

    def parse_model_name(self, text: str, blocks: List[Dict]) -> Optional[str]:
        """Extract model name."""
        result = self._parse_field('model_name', text, blocks, field_type='str')
        return result['value'] if result['found'] else None

    def parse_horse_power(self, text: str, blocks: List[Dict]) -> Optional[int]:
        """Extract horse power."""
        result = self._parse_field('horse_power', text, blocks, field_type='int')
        return result['value'] if result['found'] else None

    def parse_asset_cost(self, text: str, blocks: List[Dict]) -> Optional[int]:
        """Extract asset cost."""
        result = self._parse_field('asset_cost', text, blocks, field_type='int')
        return result['value'] if result['found'] else None