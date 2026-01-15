"""
Metrics Module - Performance metrics and benchmarking for document processing
"""

import json
import time
from datetime import datetime
from typing import Dict, List, Any


class MetricsCalculator:
    """Calculate and track performance metrics for document processing"""

    def __init__(self):
        """Initialize metrics calculator"""
        self.metrics = {
            'total_documents': 0,
            'successful_documents': 0,
            'failed_documents': 0,
            'total_processing_time': 0,
            'average_time_per_document': 0,
            'field_extraction_accuracy': {},
            'confidence_scores': {
                'min': 1.0,
                'max': 0.0,
                'average': 0.0
            }
        }
        self.start_time = None
        self.end_time = None

    def start_processing(self):
        """Mark start of processing"""
        self.start_time = time.time()

    def end_processing(self):
        """Mark end of processing"""
        self.end_time = time.time()
        self.metrics['total_processing_time'] = self.end_time - self.start_time

    def record_document(self, doc_id: str, status: str, confidence: float, processing_time: float):
        """
        Record metrics for a processed document
        
        Args:
            doc_id: Document identifier
            status: Processing status ('success' or 'failed')
            confidence: Confidence score (0-1)
            processing_time: Time taken to process (seconds)
        """
        self.metrics['total_documents'] += 1
        
        if status == 'success':
            self.metrics['successful_documents'] += 1
            self._update_confidence_scores(confidence)
        else:
            self.metrics['failed_documents'] += 1

    def _update_confidence_scores(self, confidence: float):
        """Update confidence score statistics"""
        if confidence < self.metrics['confidence_scores']['min']:
            self.metrics['confidence_scores']['min'] = confidence
        
        if confidence > self.metrics['confidence_scores']['max']:
            self.metrics['confidence_scores']['max'] = confidence

    def record_field_accuracy(self, field_name: str, found: bool, confidence: float):
        """
        Record field extraction accuracy
        
        Args:
            field_name: Name of the field
            found: Whether field was found
            confidence: Confidence score for extraction
        """
        if field_name not in self.metrics['field_extraction_accuracy']:
            self.metrics['field_extraction_accuracy'][field_name] = {
                'found_count': 0,
                'total_count': 0,
                'average_confidence': 0
            }
        
        metrics = self.metrics['field_extraction_accuracy'][field_name]
        metrics['total_count'] += 1
        
        if found:
            metrics['found_count'] += 1
            # Update average confidence
            old_avg = metrics['average_confidence']
            new_count = metrics['found_count']
            metrics['average_confidence'] = (
                (old_avg * (new_count - 1) + confidence) / new_count
            )

    def calculate_summary(self) -> Dict[str, Any]:
        """
        Calculate summary metrics
        
        Returns:
            Dictionary containing summary metrics
        """
        summary = {
            'total_documents_processed': self.metrics['total_documents'],
            'successful': self.metrics['successful_documents'],
            'failed': self.metrics['failed_documents'],
            'success_rate': (
                self.metrics['successful_documents'] / self.metrics['total_documents']
                if self.metrics['total_documents'] > 0 else 0
            ),
            'total_time_seconds': self.metrics['total_processing_time'],
            'average_time_per_document': (
                self.metrics['total_processing_time'] / self.metrics['total_documents']
                if self.metrics['total_documents'] > 0 else 0
            ),
            'confidence_statistics': self.metrics['confidence_scores'],
            'field_accuracy': self.metrics['field_extraction_accuracy'],
            'timestamp': datetime.now().isoformat()
        }
        
        return summary

    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics"""
        return self.metrics.copy()

    def export_metrics(self, filepath: str):
        """
        Export metrics to JSON file
        
        Args:
            filepath: Path to save metrics JSON
        """
        summary = self.calculate_summary()
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)

    def print_summary(self):
        """Print metrics summary to console"""
        summary = self.calculate_summary()
        
        print("\n" + "="*50)
        print("PROCESSING METRICS SUMMARY")
        print("="*50)
        print(f"Total Documents: {summary['total_documents_processed']}")
        print(f"Successful: {summary['successful']}")
        print(f"Failed: {summary['failed']}")
        print(f"Success Rate: {summary['success_rate']:.1%}")
        print(f"Total Time: {summary['total_time_seconds']:.2f}s")
        print(f"Avg Time/Doc: {summary['average_time_per_document']:.2f}s")
        print(f"Avg Confidence: {summary['confidence_statistics']['average']:.2f}")
        print("="*50 + "\n")