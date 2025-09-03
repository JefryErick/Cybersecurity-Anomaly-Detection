"""Módulo de métricas para evaluación de detectores de anomalías.

Este módulo implementa métricas específicas para la evaluación de sistemas
de detección de ciberataques, incluyendo análisis por tipo de ataque.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, roc_curve, auc,
    confusion_matrix, classification_report, average_precision_score
)
from sklearn.preprocessing import label_binarize
from typing import Dict, List, Optional, Any, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

from ..utils.logger import get_logger
from ..utils.config import get_config


class AnomalyDetectionMetrics:
    """Clase para calcular métricas de evaluación de detección de anomalías."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Inicializa el calculador de métricas.
        
        Args:
            config: Configuración de métricas
        """
        self.logger = get_logger("metrics")
        
        if config is None:
            config = get_config('evaluation.metrics', {})
        
        self.config = config
        self.threshold_percentiles = config.get('threshold_percentiles', [90, 95, 99])
        self.attack_types = config.get('attack_types', [])
    
    def compute_binary_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                              y_scores: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Calcula métricas binarias básicas.
        
        Args:
            y_true: Etiquetas verdaderas (1 para anomalía, 0 para normal)
            y_pred: Predicciones binarias
            y_scores: Scores de anomalía (opcional)
            
        Returns:
            Diccionario con métricas
        """
        metrics = {}
        
        # Métricas básicas
        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
        metrics['precision'] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics['recall'] = float(recall_score(y_true, y_pred, zero_division=0))
        metrics['f1_score'] = float(f1_score(y_true, y_pred, zero_division=0))
        
        # Métricas específicas para detección de anomalías
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        
        # Tasas específicas
        metrics['true_positive_rate'] = float(tp / (tp + fn) if (tp + fn) > 0 else 0)
        metrics['false_positive_rate'] = float(fp / (fp + tn) if (fp + tn) > 0 else 0)
        metrics['true_negative_rate'] = float(tn / (tn + fp) if (tn + fp) > 0 else 0)
        metrics['false_negative_rate'] = float(fn / (fn + tp) if (fn + tp) > 0 else 0)
        
        # Métricas adicionales
        metrics['specificity'] = metrics['true_negative_rate']
        metrics['sensitivity'] = metrics['true_positive_rate']
        
        # Balanced accuracy
        metrics['balanced_accuracy'] = float(
            (metrics['sensitivity'] + metrics['specificity']) / 2
        )
        
        # Matthews Correlation Coefficient
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        if denominator != 0:
            metrics['mcc'] = float((tp * tn - fp * fn) / denominator)
        else:
            metrics['mcc'] = 0.0
        
        # Métricas basadas en scores si están disponibles
        if y_scores is not None:
            try:
                metrics['roc_auc'] = float(roc_auc_score(y_true, y_scores))
            except ValueError:
                metrics['roc_auc'] = 0.5
            
            try:
                metrics['average_precision'] = float(average_precision_score(y_true, y_scores))
            except ValueError:
                metrics['average_precision'] = 0.0
        
        return metrics
    
    def compute_threshold_metrics(self, y_true: np.ndarray, y_scores: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Calcula métricas para diferentes umbrales.
        
        Args:
            y_true: Etiquetas verdaderas
            y_scores: Scores de anomalía
            
        Returns:
            Diccionario con métricas por umbral
        """
        threshold_metrics = {}
        
        for percentile in self.threshold_percentiles:
            threshold = np.percentile(y_scores, percentile)
            y_pred = (y_scores > threshold).astype(int)
            
            metrics = self.compute_binary_metrics(y_true, y_pred, y_scores)
            metrics['threshold'] = float(threshold)
            metrics['threshold_percentile'] = percentile
            
            threshold_metrics[f'percentile_{percentile}'] = metrics
        
        return threshold_metrics
    
    def compute_roc_metrics(self, y_true: np.ndarray, y_scores: np.ndarray) -> Dict[str, Any]:
        """Calcula métricas relacionadas con la curva ROC.
        
        Args:
            y_true: Etiquetas verdaderas
            y_scores: Scores de anomalía
            
        Returns:
            Diccionario con datos de la curva ROC
        """
        try:
            fpr, tpr, thresholds = roc_curve(y_true, y_scores)
            roc_auc = auc(fpr, tpr)
            
            # Encontrar el punto óptimo (Youden's index)
            optimal_idx = np.argmax(tpr - fpr)
            optimal_threshold = thresholds[optimal_idx]
            
            return {
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'thresholds': thresholds.tolist(),
                'auc': float(roc_auc),
                'optimal_threshold': float(optimal_threshold),
                'optimal_tpr': float(tpr[optimal_idx]),
                'optimal_fpr': float(fpr[optimal_idx])
            }
        except ValueError as e:
            self.logger.warning(f"Error calculando ROC: {e}")
            return {
                'fpr': [],
                'tpr': [],
                'thresholds': [],
                'auc': 0.5,
                'optimal_threshold': 0.0,
                'optimal_tpr': 0.0,
                'optimal_fpr': 0.0
            }
    
    def compute_pr_metrics(self, y_true: np.ndarray, y_scores: np.ndarray) -> Dict[str, Any]:
        """Calcula métricas relacionadas con la curva Precision-Recall.
        
        Args:
            y_true: Etiquetas verdaderas
            y_scores: Scores de anomalía
            
        Returns:
            Diccionario con datos de la curva PR
        """
        try:
            precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
            pr_auc = auc(recall, precision)
            
            # Encontrar el punto óptimo (F1 máximo)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            optimal_idx = np.argmax(f1_scores)
            
            return {
                'precision': precision.tolist(),
                'recall': recall.tolist(),
                'thresholds': thresholds.tolist() if len(thresholds) > 0 else [],
                'auc': float(pr_auc),
                'optimal_threshold': float(thresholds[optimal_idx]) if len(thresholds) > 0 else 0.0,
                'optimal_precision': float(precision[optimal_idx]),
                'optimal_recall': float(recall[optimal_idx]),
                'optimal_f1': float(f1_scores[optimal_idx])
            }
        except ValueError as e:
            self.logger.warning(f"Error calculando PR: {e}")
            return {
                'precision': [],
                'recall': [],
                'thresholds': [],
                'auc': 0.0,
                'optimal_threshold': 0.0,
                'optimal_precision': 0.0,
                'optimal_recall': 0.0,
                'optimal_f1': 0.0
            }
    
    def compute_attack_type_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                   attack_types: np.ndarray, y_scores: Optional[np.ndarray] = None) -> Dict[str, Dict[str, float]]:
        """Calcula métricas por tipo de ataque.
        
        Args:
            y_true: Etiquetas verdaderas (binarias)
            y_pred: Predicciones binarias
            attack_types: Tipos de ataque para cada muestra
            y_scores: Scores de anomalía (opcional)
            
        Returns:
            Diccionario con métricas por tipo de ataque
        """
        attack_metrics = {}
        unique_attacks = np.unique(attack_types)
        
        for attack_type in unique_attacks:
            # Filtrar muestras de este tipo de ataque
            mask = attack_types == attack_type
            
            if np.sum(mask) == 0:
                continue
            
            y_true_attack = y_true[mask]
            y_pred_attack = y_pred[mask]
            y_scores_attack = y_scores[mask] if y_scores is not None else None
            
            # Calcular métricas para este tipo de ataque
            metrics = self.compute_binary_metrics(y_true_attack, y_pred_attack, y_scores_attack)
            metrics['sample_count'] = int(np.sum(mask))
            metrics['anomaly_count'] = int(np.sum(y_true_attack))
            metrics['normal_count'] = int(np.sum(1 - y_true_attack))
            
            attack_metrics[str(attack_type)] = metrics
        
        return attack_metrics
    
    def compute_comprehensive_evaluation(self, y_true: np.ndarray, y_scores: np.ndarray,
                                       attack_types: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Calcula una evaluación completa del detector.
        
        Args:
            y_true: Etiquetas verdaderas
            y_scores: Scores de anomalía
            attack_types: Tipos de ataque (opcional)
            
        Returns:
            Diccionario con evaluación completa
        """
        self.logger.info("Calculando evaluación completa")
        
        evaluation = {
            'dataset_info': {
                'total_samples': int(len(y_true)),
                'anomaly_samples': int(np.sum(y_true)),
                'normal_samples': int(np.sum(1 - y_true)),
                'anomaly_ratio': float(np.mean(y_true))
            }
        }
        
        # Métricas ROC y PR
        evaluation['roc_metrics'] = self.compute_roc_metrics(y_true, y_scores)
        evaluation['pr_metrics'] = self.compute_pr_metrics(y_true, y_scores)
        
        # Métricas por umbral
        evaluation['threshold_metrics'] = self.compute_threshold_metrics(y_true, y_scores)
        
        # Métricas por tipo de ataque si están disponibles
        if attack_types is not None:
            # Usar umbral óptimo de ROC
            optimal_threshold = evaluation['roc_metrics']['optimal_threshold']
            y_pred = (y_scores > optimal_threshold).astype(int)
            
            evaluation['attack_type_metrics'] = self.compute_attack_type_metrics(
                y_true, y_pred, attack_types, y_scores
            )
        
        # Estadísticas de scores
        evaluation['score_statistics'] = {
            'mean': float(np.mean(y_scores)),
            'std': float(np.std(y_scores)),
            'min': float(np.min(y_scores)),
            'max': float(np.max(y_scores)),
            'median': float(np.median(y_scores)),
            'q25': float(np.percentile(y_scores, 25)),
            'q75': float(np.percentile(y_scores, 75))
        }
        
        # Separar estadísticas por clase
        anomaly_scores = y_scores[y_true == 1]
        normal_scores = y_scores[y_true == 0]
        
        if len(anomaly_scores) > 0:
            evaluation['anomaly_score_statistics'] = {
                'mean': float(np.mean(anomaly_scores)),
                'std': float(np.std(anomaly_scores)),
                'min': float(np.min(anomaly_scores)),
                'max': float(np.max(anomaly_scores)),
                'median': float(np.median(anomaly_scores))
            }
        
        if len(normal_scores) > 0:
            evaluation['normal_score_statistics'] = {
                'mean': float(np.mean(normal_scores)),
                'std': float(np.std(normal_scores)),
                'min': float(np.min(normal_scores)),
                'max': float(np.max(normal_scores)),
                'median': float(np.median(normal_scores))
            }
        
        self.logger.info("Evaluación completa calculada")
        return evaluation
    
    def compare_detectors(self, evaluations: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Compara múltiples detectores.
        
        Args:
            evaluations: Diccionario con evaluaciones de cada detector
            
        Returns:
            Comparación de detectores
        """
        comparison = {
            'detector_names': list(evaluations.keys()),
            'summary_metrics': {},
            'rankings': {}
        }
        
        # Métricas clave para comparación
        key_metrics = ['roc_auc', 'average_precision', 'f1_score', 'balanced_accuracy']
        
        for metric in key_metrics:
            metric_values = {}
            
            for detector_name, evaluation in evaluations.items():
                # Buscar la métrica en diferentes ubicaciones
                if 'roc_metrics' in evaluation and metric == 'roc_auc':
                    metric_values[detector_name] = evaluation['roc_metrics']['auc']
                elif 'pr_metrics' in evaluation and metric == 'average_precision':
                    metric_values[detector_name] = evaluation['pr_metrics']['auc']
                elif 'threshold_metrics' in evaluation:
                    # Usar percentil 95 como referencia
                    percentile_metrics = evaluation['threshold_metrics'].get('percentile_95', {})
                    if metric in percentile_metrics:
                        metric_values[detector_name] = percentile_metrics[metric]
            
            if metric_values:
                comparison['summary_metrics'][metric] = metric_values
                
                # Ranking (mayor es mejor para estas métricas)
                sorted_detectors = sorted(metric_values.items(), key=lambda x: x[1], reverse=True)
                comparison['rankings'][metric] = [name for name, _ in sorted_detectors]
        
        # Ranking general (promedio de posiciones)
        if comparison['rankings']:
            detector_positions = {name: [] for name in comparison['detector_names']}
            
            for metric_ranking in comparison['rankings'].values():
                for position, detector_name in enumerate(metric_ranking):
                    detector_positions[detector_name].append(position + 1)
            
            average_positions = {
                name: np.mean(positions) for name, positions in detector_positions.items()
                if positions
            }
            
            comparison['overall_ranking'] = sorted(
                average_positions.items(), key=lambda x: x[1]
            )
        
        return comparison
    
    def generate_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                     attack_types: Optional[np.ndarray] = None) -> str:
        """Genera un reporte de clasificación detallado.
        
        Args:
            y_true: Etiquetas verdaderas
            y_pred: Predicciones
            attack_types: Tipos de ataque (opcional)
            
        Returns:
            Reporte de clasificación como string
        """
        # Reporte básico
        target_names = ['Normal', 'Anomaly']
        report = classification_report(y_true, y_pred, target_names=target_names)
        
        # Añadir información adicional
        cm = confusion_matrix(y_true, y_pred)
        
        additional_info = f"\n\nConfusion Matrix:\n{cm}\n"
        additional_info += f"\nDataset Information:\n"
        additional_info += f"Total samples: {len(y_true)}\n"
        additional_info += f"Normal samples: {np.sum(1 - y_true)} ({100 * np.mean(1 - y_true):.1f}%)\n"
        additional_info += f"Anomaly samples: {np.sum(y_true)} ({100 * np.mean(y_true):.1f}%)\n"
        
        if attack_types is not None:
            unique_attacks, counts = np.unique(attack_types, return_counts=True)
            additional_info += f"\nAttack Types:\n"
            for attack, count in zip(unique_attacks, counts):
                additional_info += f"  {attack}: {count} samples\n"
        
        return report + additional_info


def evaluate_detector(detector, X_test: np.ndarray, y_test: np.ndarray,
                     attack_types: Optional[np.ndarray] = None,
                     config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Función utilitaria para evaluar un detector.
    
    Args:
        detector: Detector a evaluar (debe tener método decision_function)
        X_test: Datos de prueba
        y_test: Etiquetas verdaderas
        attack_types: Tipos de ataque (opcional)
        config: Configuración de evaluación
        
    Returns:
        Evaluación completa del detector
    """
    # Obtener scores
    if hasattr(detector, 'decision_function'):
        y_scores = detector.decision_function(X_test)
    elif hasattr(detector, 'compute_anomaly_scores'):
        y_scores = detector.compute_anomaly_scores(X_test)
    else:
        raise ValueError("El detector debe tener método 'decision_function' o 'compute_anomaly_scores'")
    
    # Crear evaluador
    metrics_calculator = AnomalyDetectionMetrics(config)
    
    # Realizar evaluación completa
    evaluation = metrics_calculator.compute_comprehensive_evaluation(
        y_test, y_scores, attack_types
    )
    
    return evaluation


def compare_multiple_detectors(detectors: Dict[str, Any], X_test: np.ndarray, 
                              y_test: np.ndarray, attack_types: Optional[np.ndarray] = None,
                              config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compara múltiples detectores.
    
    Args:
        detectors: Diccionario con detectores a comparar
        X_test: Datos de prueba
        y_test: Etiquetas verdaderas
        attack_types: Tipos de ataque (opcional)
        config: Configuración de evaluación
        
    Returns:
        Comparación completa de detectores
    """
    evaluations = {}
    
    for name, detector in detectors.items():
        try:
            evaluation = evaluate_detector(detector, X_test, y_test, attack_types, config)
            evaluations[name] = evaluation
        except Exception as e:
            logger = get_logger("evaluation")
            logger.error(f"Error evaluando detector {name}: {e}")
    
    # Comparar detectores
    metrics_calculator = AnomalyDetectionMetrics(config)
    comparison = metrics_calculator.compare_detectors(evaluations)
    
    return {
        'individual_evaluations': evaluations,
        'comparison': comparison
    }