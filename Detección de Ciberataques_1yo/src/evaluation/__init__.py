"""Módulo de evaluación para detectores de anomalías.

Este módulo proporciona herramientas completas para evaluar el rendimiento
de algoritmos de detección de anomalías en datasets de ciberseguridad.

Clases principales:
- AnomalyDetectionMetrics: Calculadora de métricas de evaluación
- CyberAttackEvaluator: Evaluador principal con generación de reportes

Funciones principales:
- evaluate_detector: Evalúa un detector individual
- compare_multiple_detectors: Compara múltiples detectores
"""

from .metrics import (
    AnomalyDetectionMetrics,
    evaluate_detector,
    compare_multiple_detectors
)

from .evaluator import CyberAttackEvaluator

__all__ = [
    'AnomalyDetectionMetrics',
    'CyberAttackEvaluator',
    'evaluate_detector',
    'compare_multiple_detectors'
]