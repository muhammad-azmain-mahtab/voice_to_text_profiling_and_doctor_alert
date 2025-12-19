"""
Metrics Reporter
Generates comprehensive performance and accuracy reports for the audio processing system.
Separates reporting logic from the main processing pipeline.
"""

import numpy as np
from colorama import Fore, Style
from jiwer import wer
from sklearn.metrics import precision_recall_fscore_support
from whisper.normalizers import EnglishTextNormalizer
from typing import Dict, List


class MetricsReporter:
    """
    Handles all metrics calculation and reporting.
    Provides clean separation between data collection and presentation.
    """
    
    def __init__(self):
        self.normalizer = EnglishTextNormalizer()
    
    def generate_report(self, metrics: Dict, ground_truth: Dict) -> None:
        """
        Generate and print comprehensive metrics report.
        
        Args:
            metrics: Dictionary containing:
                - transcription_times: List of transcription latencies
                - alert_times: List of alert latencies
                - predictions: List of prediction dictionaries
            ground_truth: Dictionary mapping filename to ground truth data
        """
        print("\n" + "="*70)
        print(f"{Fore.CYAN}              PERFORMANCE METRICS REPORT              {Style.RESET_ALL}")
        print("="*70)
        
        # 1. Transcription Latency
        self._report_transcription_latency(metrics.get("transcription_times", []))
        
        # 2. Alert Latency
        self._report_alert_latency(metrics.get("alert_times", []))
        
        # 3. Transcription Accuracy (WER)
        self._report_transcription_accuracy(
            metrics.get("predictions", []),
            ground_truth
        )
        
        # 4. Risk Profiling Accuracy
        self._report_profiling_accuracy(
            metrics.get("predictions", []),
            ground_truth
        )
        
        # 5. Alert Reliability
        self._report_alert_reliability(
            metrics.get("predictions", []),
            ground_truth
        )
        
        print("="*70)
    
    def _report_transcription_latency(self, transcription_times: List[float]) -> None:
        """Report average transcription latency"""
        if transcription_times:
            avg_trans = np.mean(transcription_times)
            print(f"1. Transcription Avg Latency:           {avg_trans:.4f} seconds")
        else:
            print("1. Transcription Avg Latency:           N/A (No transcripts)")
    
    def _report_alert_latency(self, alert_times: List[float]) -> None:
        """Report average capture-to-alert latency"""
        if alert_times:
            avg_alert = np.mean(alert_times)
            print(f"\n2. Avg Latency (Capture -> Alert):      {avg_alert:.4f} seconds")
            print(f"   (For Medium/High Risk Events)")
        else:
            print("\n2. Avg Latency (Capture -> Alert):      N/A (No Alerts Triggered)")
    
    def _report_transcription_accuracy(
        self,
        predictions: List[Dict],
        ground_truth: Dict
    ) -> None:
        """Calculate and report Word Error Rate (WER)"""
        references = []
        hypotheses = []
        
        for pred in predictions:
            filename = pred["filename"]
            if filename in ground_truth:
                ref_phrase = ground_truth[filename]["phrase"]
                pred_text = pred["predicted_text"]
                
                references.append(self.normalizer(ref_phrase))
                hypotheses.append(self.normalizer(pred_text))
        
        if references and hypotheses:
            wer_score = wer(references, hypotheses) * 100
            print(f"\n3. Transcription WER:                   {wer_score:.2f}%")
        else:
            print("\n3. Transcription WER:                   N/A (No matching ground truth)")
    
    def _report_profiling_accuracy(
        self,
        predictions: List[Dict],
        ground_truth: Dict
    ) -> None:
        """Calculate and report risk profiling accuracy metrics"""
        y_true = []
        y_pred = []
        
        for pred in predictions:
            filename = pred["filename"]
            if filename in ground_truth:
                y_true.append(ground_truth[filename]["risk"])
                y_pred.append(pred["predicted_risk"])
        
        if not y_true or not y_pred:
            print("\n4. Profiling Accuracy:                  N/A (No predictions or ground truth)")
            return
        
        labels = ["LOW", "MEDIUM", "HIGH"]
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average='weighted', zero_division=0
        )
        
        print(f"\n4. Profiling Accuracy:")
        print(f"   Precision:                           {precision:.4f} ({precision*100:.2f}%)")
        print(f"   Recall:                              {recall:.4f} ({recall*100:.2f}%)")
        print(f"   F1-Score:                            {f1:.4f} ({f1*100:.2f}%)")
        
        # Per-class breakdown
        precision_pc, recall_pc, f1_pc, support_pc = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, zero_division=0
        )
        print(f"\n   Per-Class Breakdown:")
        for i, label in enumerate(labels):
            print(f"   {label:6s} - P: {precision_pc[i]:.3f}, R: {recall_pc[i]:.3f}, "
                  f"F1: {f1_pc[i]:.3f}, Support: {support_pc[i]}")
    
    def _report_alert_reliability(
        self,
        predictions: List[Dict],
        ground_truth: Dict
    ) -> None:
        """Calculate and report alert reliability metrics"""
        high_risk_total = 0
        high_risk_alerted = 0
        false_positives = 0
        total_alerts = 0
        
        for pred in predictions:
            filename = pred["filename"]
            if filename not in ground_truth:
                continue
            
            true_risk = ground_truth[filename]["risk"]
            pred_risk = pred["predicted_risk"]
            alert_sent = pred["alert_sent"]
            
            # Count HIGH risk events
            if true_risk == "HIGH":
                high_risk_total += 1
                if alert_sent:
                    high_risk_alerted += 1
            
            # Count false positives (alert sent but should be LOW)
            if alert_sent:
                total_alerts += 1
                if true_risk == "LOW":
                    false_positives += 1
        
        print(f"\n5. Alert Reliability:")
        
        # High-risk alert delivery rate
        if high_risk_total > 0:
            delivery_rate = (high_risk_alerted / high_risk_total) * 100
            print(f"   High-Risk Alert Delivery:            {high_risk_alerted}/{high_risk_total} ({delivery_rate:.1f}%)")
        else:
            print("   High-Risk Alert Delivery:            N/A (No high-risk events)")
        
        # False positive rate
        if total_alerts > 0:
            fp_rate = (false_positives / total_alerts) * 100
            print(f"   False Positive Rate:                 {false_positives}/{total_alerts} ({fp_rate:.2f}%)")
        else:
            print("   False Positive Rate:                 N/A (No alerts sent)")
    
    def get_summary_stats(self, metrics: Dict) -> Dict:
        """
        Get summary statistics without printing.
        Useful for logging or API responses.
        
        Args:
            metrics: Metrics dictionary
        
        Returns:
            Dictionary with summary statistics
        """
        return {
            "total_files": metrics.get("total_files", 0),
            "processed": len(metrics.get("predictions", [])),
            "avg_transcription_time": np.mean(metrics.get("transcription_times", [])) if metrics.get("transcription_times") else None,
            "avg_alert_time": np.mean(metrics.get("alert_times", [])) if metrics.get("alert_times") else None,
            "alerts_sent": sum(1 for p in metrics.get("predictions", []) if p.get("alert_sent", False))
        }
