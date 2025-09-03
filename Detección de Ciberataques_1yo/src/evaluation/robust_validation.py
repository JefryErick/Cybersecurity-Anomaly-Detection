#!/usr/bin/env python3
"""
Módulo de Validación Cruzada Estratificada y Métricas Robustas.

Este módulo implementa técnicas avanzadas de validación cruzada y métricas
de evaluación robustas específicamente diseñadas para detección de anomalías
y datasets desbalanceados.

Autor: Sistema de Detección de Ciberataques
Fecha: 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional, Union, Callable
from sklearn.model_selection import (
    StratifiedKFold, TimeSeriesSplit, GroupKFold,
    cross_val_score, cross_validate
)
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, average_precision_score,
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, classification_report, roc_curve
)
from sklearn.base import BaseEstimator, clone
from sklearn.preprocessing import StandardScaler
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import warnings
from datetime import datetime
import json
import os

from ..utils.logger import get_logger


class RobustCrossValidator:
    """
    Validador cruzado robusto con múltiples estrategias de validación
    y métricas especializadas para detección de anomalías.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Inicializa el validador cruzado robusto.
        
        Args:
            config: Configuración del validador
        """
        self.config = config or {}
        self.logger = get_logger(__name__)
        
        # Configuración por defecto
        self.default_config = {
            'cv_folds': 5,
            'random_state': 42,
            'scoring_metrics': ['roc_auc', 'average_precision', 'f1', 'precision', 'recall'],
            'confidence_level': 0.95,
            'bootstrap_iterations': 1000,
            'time_series_splits': 5,
            'group_cv_min_groups': 3
        }
        
        # Combinar configuraciones
        for key, value in self.default_config.items():
            if key not in self.config:
                self.config[key] = value
        
        # Inicializar componentes
        self.validation_results = {}
        self.metric_calculators = self._initialize_metric_calculators()
        self.cv_strategies = self._initialize_cv_strategies()
        
        self.logger.info("RobustCrossValidator inicializado")
    
    def _initialize_metric_calculators(self) -> Dict[str, Callable]:
        """
        Inicializa los calculadores de métricas personalizadas.
        
        Returns:
            Diccionario de calculadores de métricas
        """
        return {
            'roc_auc': self._calculate_roc_auc,
            'average_precision': self._calculate_average_precision,
            'f1_weighted': self._calculate_f1_weighted,
            'precision_weighted': self._calculate_precision_weighted,
            'recall_weighted': self._calculate_recall_weighted,
            'balanced_accuracy': self._calculate_balanced_accuracy,
            'matthews_corrcoef': self._calculate_matthews_corrcoef,
            'cohen_kappa': self._calculate_cohen_kappa,
            'specificity': self._calculate_specificity,
            'sensitivity': self._calculate_sensitivity,
            'youden_index': self._calculate_youden_index,
            'geometric_mean': self._calculate_geometric_mean
        }
    
    def _initialize_cv_strategies(self) -> Dict[str, Any]:
        """
        Inicializa las estrategias de validación cruzada.
        
        Returns:
            Diccionario de estrategias CV
        """
        return {
            'stratified': StratifiedKFold(
                n_splits=self.config['cv_folds'],
                shuffle=True,
                random_state=self.config['random_state']
            ),
            'time_series': TimeSeriesSplit(
                n_splits=self.config['time_series_splits']
            ),
            'group': GroupKFold(
                n_splits=self.config['cv_folds']
            )
        }
    
    def stratified_cross_validation(self, 
                                  model: BaseEstimator,
                                  X: np.ndarray,
                                  y: np.ndarray,
                                  cv_strategy: str = 'stratified',
                                  groups: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Realiza validación cruzada estratificada con múltiples métricas.
        
        Args:
            model: Modelo a evaluar
            X: Características
            y: Etiquetas
            cv_strategy: Estrategia de CV ('stratified', 'time_series', 'group')
            groups: Grupos para GroupKFold
            
        Returns:
            Resultados de validación cruzada
        """
        self.logger.info(f"Iniciando validación cruzada {cv_strategy}")
        
        try:
            # Seleccionar estrategia CV
            if cv_strategy == 'group' and groups is None:
                raise ValueError("Groups requeridos para GroupKFold")
            
            cv = self.cv_strategies[cv_strategy]
            
            # Métricas de sklearn
            sklearn_metrics = {
                'roc_auc': 'roc_auc',
                'average_precision': 'average_precision',
                'f1': 'f1',
                'precision': 'precision',
                'recall': 'recall',
                'accuracy': 'accuracy'
            }
            
            # Realizar validación cruzada
            cv_results = cross_validate(
                model, X, y,
                cv=cv,
                scoring=list(sklearn_metrics.values()),
                return_train_score=True,
                return_estimator=True,
                groups=groups
            )
            
            # Calcular métricas personalizadas
            custom_metrics = self._calculate_custom_metrics_cv(
                model, X, y, cv, groups
            )
            
            # Combinar resultados
            results = {
                'cv_strategy': cv_strategy,
                'n_splits': cv.n_splits if hasattr(cv, 'n_splits') else len(list(cv.split(X, y, groups))),
                'sklearn_metrics': self._process_sklearn_results(cv_results, sklearn_metrics),
                'custom_metrics': custom_metrics,
                'fitted_models': cv_results['estimator'],
                'train_scores': cv_results,
                'statistical_analysis': self._perform_statistical_analysis(cv_results, custom_metrics)
            }
            
            self.validation_results[cv_strategy] = results
            self.logger.info(f"Validación cruzada {cv_strategy} completada")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error en validación cruzada {cv_strategy}: {e}")
            raise
    
    def _calculate_custom_metrics_cv(self,
                                   model: BaseEstimator,
                                   X: np.ndarray,
                                   y: np.ndarray,
                                   cv: Any,
                                   groups: Optional[np.ndarray] = None) -> Dict[str, List[float]]:
        """
        Calcula métricas personalizadas usando validación cruzada manual.
        
        Args:
            model: Modelo a evaluar
            X: Características
            y: Etiquetas
            cv: Objeto de validación cruzada
            groups: Grupos para GroupKFold
            
        Returns:
            Métricas personalizadas por fold
        """
        custom_results = defaultdict(list)
        
        for train_idx, val_idx in cv.split(X, y, groups):
            # Dividir datos
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Clonar y entrenar modelo
            model_clone = clone(model)
            
            # Manejar modelos de detección de anomalías
            if hasattr(model_clone, 'fit') and hasattr(model_clone, 'decision_function'):
                # Para modelos como IsolationForest, OneClassSVM
                if 'OneClass' in str(type(model_clone)) or 'Isolation' in str(type(model_clone)):
                    model_clone.fit(X_train[y_train == 0])  # Solo datos normales
                else:
                    model_clone.fit(X_train, y_train)
                
                # Obtener scores
                if hasattr(model_clone, 'decision_function'):
                    y_scores = model_clone.decision_function(X_val)
                elif hasattr(model_clone, 'predict_proba'):
                    y_scores = model_clone.predict_proba(X_val)[:, 1]
                else:
                    y_scores = model_clone.predict(X_val)
                
                # Calcular métricas personalizadas
                for metric_name, calculator in self.metric_calculators.items():
                    try:
                        score = calculator(y_val, y_scores)
                        custom_results[metric_name].append(score)
                    except Exception as e:
                        self.logger.warning(f"Error calculando {metric_name}: {e}")
                        custom_results[metric_name].append(np.nan)
        
        return dict(custom_results)
    
    def _process_sklearn_results(self, cv_results: Dict, sklearn_metrics: Dict) -> Dict[str, Dict]:
        """
        Procesa los resultados de sklearn cross_validate.
        
        Args:
            cv_results: Resultados de cross_validate
            sklearn_metrics: Mapeo de métricas
            
        Returns:
            Resultados procesados
        """
        processed = {}
        
        for metric_name, sklearn_name in sklearn_metrics.items():
            test_key = f'test_{sklearn_name}'
            train_key = f'train_{sklearn_name}'
            
            if test_key in cv_results:
                test_scores = cv_results[test_key]
                train_scores = cv_results.get(train_key, [])
                
                processed[metric_name] = {
                    'test_scores': test_scores.tolist(),
                    'train_scores': train_scores.tolist() if len(train_scores) > 0 else [],
                    'test_mean': np.mean(test_scores),
                    'test_std': np.std(test_scores),
                    'train_mean': np.mean(train_scores) if len(train_scores) > 0 else np.nan,
                    'train_std': np.std(train_scores) if len(train_scores) > 0 else np.nan
                }
        
        return processed
    
    def _perform_statistical_analysis(self, cv_results: Dict, custom_metrics: Dict) -> Dict[str, Any]:
        """
        Realiza análisis estadístico de los resultados.
        
        Args:
            cv_results: Resultados de sklearn
            custom_metrics: Métricas personalizadas
            
        Returns:
            Análisis estadístico
        """
        analysis = {
            'confidence_intervals': {},
            'normality_tests': {},
            'variance_analysis': {},
            'effect_sizes': {}
        }
        
        # Analizar métricas de sklearn
        for key, values in cv_results.items():
            if key.startswith('test_') and isinstance(values, np.ndarray):
                metric_name = key.replace('test_', '')
                analysis['confidence_intervals'][metric_name] = self._calculate_confidence_interval(values)
                analysis['normality_tests'][metric_name] = self._test_normality(values)
                analysis['variance_analysis'][metric_name] = self._analyze_variance(values)
        
        # Analizar métricas personalizadas
        for metric_name, scores in custom_metrics.items():
            if len(scores) > 0 and not all(np.isnan(scores)):
                clean_scores = np.array([s for s in scores if not np.isnan(s)])
                if len(clean_scores) > 1:
                    analysis['confidence_intervals'][metric_name] = self._calculate_confidence_interval(clean_scores)
                    analysis['normality_tests'][metric_name] = self._test_normality(clean_scores)
                    analysis['variance_analysis'][metric_name] = self._analyze_variance(clean_scores)
        
        return analysis
    
    def _calculate_confidence_interval(self, scores: np.ndarray) -> Dict[str, float]:
        """
        Calcula intervalo de confianza para las puntuaciones.
        
        Args:
            scores: Puntuaciones
            
        Returns:
            Intervalo de confianza
        """
        confidence_level = self.config['confidence_level']
        alpha = 1 - confidence_level
        
        mean = np.mean(scores)
        sem = stats.sem(scores)
        
        # t-distribution para muestras pequeñas
        dof = len(scores) - 1
        t_critical = stats.t.ppf(1 - alpha/2, dof)
        
        margin_error = t_critical * sem
        
        return {
            'mean': float(mean),
            'lower': float(mean - margin_error),
            'upper': float(mean + margin_error),
            'margin_error': float(margin_error),
            'confidence_level': confidence_level
        }
    
    def _test_normality(self, scores: np.ndarray) -> Dict[str, Any]:
        """
        Prueba la normalidad de las puntuaciones.
        
        Args:
            scores: Puntuaciones
            
        Returns:
            Resultados de pruebas de normalidad
        """
        results = {}
        
        if len(scores) >= 3:
            # Shapiro-Wilk test
            try:
                stat, p_value = stats.shapiro(scores)
                results['shapiro_wilk'] = {
                    'statistic': float(stat),
                    'p_value': float(p_value),
                    'is_normal': p_value > 0.05
                }
            except Exception as e:
                self.logger.warning(f"Error en test Shapiro-Wilk: {e}")
        
        if len(scores) >= 8:
            # D'Agostino test
            try:
                stat, p_value = stats.normaltest(scores)
                results['dagostino'] = {
                    'statistic': float(stat),
                    'p_value': float(p_value),
                    'is_normal': p_value > 0.05
                }
            except Exception as e:
                self.logger.warning(f"Error en test D'Agostino: {e}")
        
        return results
    
    def _analyze_variance(self, scores: np.ndarray) -> Dict[str, float]:
        """
        Analiza la varianza de las puntuaciones.
        
        Args:
            scores: Puntuaciones
            
        Returns:
            Análisis de varianza
        """
        return {
            'variance': float(np.var(scores)),
            'std_dev': float(np.std(scores)),
            'coefficient_variation': float(np.std(scores) / np.mean(scores)) if np.mean(scores) != 0 else np.inf,
            'range': float(np.max(scores) - np.min(scores)),
            'iqr': float(np.percentile(scores, 75) - np.percentile(scores, 25))
        }
    
    # Calculadores de métricas personalizadas
    def _calculate_roc_auc(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula ROC-AUC."""
        try:
            return roc_auc_score(y_true, y_scores)
        except Exception:
            return np.nan
    
    def _calculate_average_precision(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Average Precision."""
        try:
            return average_precision_score(y_true, y_scores)
        except Exception:
            return np.nan
    
    def _calculate_f1_weighted(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula F1-score weighted."""
        try:
            y_pred = (y_scores > 0).astype(int)
            return f1_score(y_true, y_pred, average='weighted')
        except Exception:
            return np.nan
    
    def _calculate_precision_weighted(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Precision weighted."""
        try:
            y_pred = (y_scores > 0).astype(int)
            return precision_score(y_true, y_pred, average='weighted')
        except Exception:
            return np.nan
    
    def _calculate_recall_weighted(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Recall weighted."""
        try:
            y_pred = (y_scores > 0).astype(int)
            return recall_score(y_true, y_pred, average='weighted')
        except Exception:
            return np.nan
    
    def _calculate_balanced_accuracy(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Balanced Accuracy."""
        try:
            y_pred = (y_scores > 0).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            return (sensitivity + specificity) / 2
        except Exception:
            return np.nan
    
    def _calculate_matthews_corrcoef(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Matthews Correlation Coefficient."""
        try:
            y_pred = (y_scores > 0).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            numerator = (tp * tn) - (fp * fn)
            denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            return numerator / denominator if denominator != 0 else 0
        except Exception:
            return np.nan
    
    def _calculate_cohen_kappa(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Cohen's Kappa."""
        try:
            from sklearn.metrics import cohen_kappa_score
            y_pred = (y_scores > 0).astype(int)
            return cohen_kappa_score(y_true, y_pred)
        except Exception:
            return np.nan
    
    def _calculate_specificity(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Specificity (True Negative Rate)."""
        try:
            y_pred = (y_scores > 0).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            return tn / (tn + fp) if (tn + fp) > 0 else 0
        except Exception:
            return np.nan
    
    def _calculate_sensitivity(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Sensitivity (True Positive Rate / Recall)."""
        try:
            y_pred = (y_scores > 0).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            return tp / (tp + fn) if (tp + fn) > 0 else 0
        except Exception:
            return np.nan
    
    def _calculate_youden_index(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Youden's Index (Sensitivity + Specificity - 1)."""
        try:
            sensitivity = self._calculate_sensitivity(y_true, y_scores)
            specificity = self._calculate_specificity(y_true, y_scores)
            return sensitivity + specificity - 1
        except Exception:
            return np.nan
    
    def _calculate_geometric_mean(self, y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """Calcula Geometric Mean de Sensitivity y Specificity."""
        try:
            sensitivity = self._calculate_sensitivity(y_true, y_scores)
            specificity = self._calculate_specificity(y_true, y_scores)
            return np.sqrt(sensitivity * specificity)
        except Exception:
            return np.nan
    
    def bootstrap_validation(self,
                           model: BaseEstimator,
                           X: np.ndarray,
                           y: np.ndarray,
                           n_iterations: Optional[int] = None) -> Dict[str, Any]:
        """
        Realiza validación bootstrap para estimación robusta de rendimiento.
        
        Args:
            model: Modelo a evaluar
            X: Características
            y: Etiquetas
            n_iterations: Número de iteraciones bootstrap
            
        Returns:
            Resultados de validación bootstrap
        """
        n_iterations = n_iterations or self.config['bootstrap_iterations']
        self.logger.info(f"Iniciando validación bootstrap con {n_iterations} iteraciones")
        
        bootstrap_results = defaultdict(list)
        n_samples = len(X)
        
        for i in range(n_iterations):
            # Muestreo bootstrap
            bootstrap_indices = np.random.choice(n_samples, size=n_samples, replace=True)
            oob_indices = np.setdiff1d(np.arange(n_samples), bootstrap_indices)
            
            if len(oob_indices) == 0:
                continue
            
            # Datos bootstrap y out-of-bag
            X_bootstrap, y_bootstrap = X[bootstrap_indices], y[bootstrap_indices]
            X_oob, y_oob = X[oob_indices], y[oob_indices]
            
            # Entrenar modelo
            model_clone = clone(model)
            
            try:
                # Manejar modelos de detección de anomalías
                if 'OneClass' in str(type(model_clone)) or 'Isolation' in str(type(model_clone)):
                    model_clone.fit(X_bootstrap[y_bootstrap == 0])
                else:
                    model_clone.fit(X_bootstrap, y_bootstrap)
                
                # Evaluar en datos OOB
                if hasattr(model_clone, 'decision_function'):
                    y_scores = model_clone.decision_function(X_oob)
                elif hasattr(model_clone, 'predict_proba'):
                    y_scores = model_clone.predict_proba(X_oob)[:, 1]
                else:
                    y_scores = model_clone.predict(X_oob)
                
                # Calcular métricas
                for metric_name, calculator in self.metric_calculators.items():
                    try:
                        score = calculator(y_oob, y_scores)
                        bootstrap_results[metric_name].append(score)
                    except Exception as e:
                        self.logger.warning(f"Error en bootstrap {i}, métrica {metric_name}: {e}")
                        bootstrap_results[metric_name].append(np.nan)
                        
            except Exception as e:
                self.logger.warning(f"Error en iteración bootstrap {i}: {e}")
                continue
        
        # Procesar resultados
        processed_results = {}
        for metric_name, scores in bootstrap_results.items():
            clean_scores = np.array([s for s in scores if not np.isnan(s)])
            if len(clean_scores) > 0:
                processed_results[metric_name] = {
                    'scores': clean_scores.tolist(),
                    'mean': float(np.mean(clean_scores)),
                    'std': float(np.std(clean_scores)),
                    'median': float(np.median(clean_scores)),
                    'confidence_interval': self._calculate_confidence_interval(clean_scores),
                    'percentiles': {
                        '5': float(np.percentile(clean_scores, 5)),
                        '25': float(np.percentile(clean_scores, 25)),
                        '75': float(np.percentile(clean_scores, 75)),
                        '95': float(np.percentile(clean_scores, 95))
                    }
                }
        
        self.logger.info("Validación bootstrap completada")
        return {
            'n_iterations': n_iterations,
            'metrics': processed_results,
            'summary': self._create_bootstrap_summary(processed_results)
        }
    
    def _create_bootstrap_summary(self, results: Dict) -> Dict[str, Any]:
        """
        Crea resumen de resultados bootstrap.
        
        Args:
            results: Resultados bootstrap
            
        Returns:
            Resumen
        """
        summary = {
            'best_metrics': {},
            'stability_analysis': {},
            'recommendations': []
        }
        
        # Encontrar mejores métricas
        for metric_name, metric_data in results.items():
            summary['best_metrics'][metric_name] = {
                'mean': metric_data['mean'],
                'confidence_interval': metric_data['confidence_interval']
            }
            
            # Análisis de estabilidad
            cv = metric_data['std'] / metric_data['mean'] if metric_data['mean'] != 0 else np.inf
            summary['stability_analysis'][metric_name] = {
                'coefficient_variation': cv,
                'is_stable': cv < 0.1,
                'stability_level': 'high' if cv < 0.05 else 'medium' if cv < 0.15 else 'low'
            }
        
        # Generar recomendaciones
        if any(data['stability_level'] == 'low' for data in summary['stability_analysis'].values()):
            summary['recommendations'].append("Considerar más datos de entrenamiento para mejorar estabilidad")
        
        if 'roc_auc' in summary['best_metrics'] and summary['best_metrics']['roc_auc']['mean'] < 0.7:
            summary['recommendations'].append("ROC-AUC bajo: considerar ingeniería de características o modelos más complejos")
        
        return summary
    
    def compare_validation_strategies(self,
                                    model: BaseEstimator,
                                    X: np.ndarray,
                                    y: np.ndarray,
                                    strategies: List[str] = None,
                                    groups: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Compara diferentes estrategias de validación.
        
        Args:
            model: Modelo a evaluar
            X: Características
            y: Etiquetas
            strategies: Lista de estrategias a comparar
            groups: Grupos para GroupKFold
            
        Returns:
            Comparación de estrategias
        """
        strategies = strategies or ['stratified', 'time_series']
        if groups is not None:
            strategies.append('group')
        
        self.logger.info(f"Comparando estrategias de validación: {strategies}")
        
        comparison_results = {}
        
        for strategy in strategies:
            try:
                if strategy == 'group' and groups is None:
                    continue
                    
                results = self.stratified_cross_validation(model, X, y, strategy, groups)
                comparison_results[strategy] = results
                
            except Exception as e:
                self.logger.error(f"Error en estrategia {strategy}: {e}")
                comparison_results[strategy] = {'error': str(e)}
        
        # Análisis comparativo
        comparison_analysis = self._analyze_strategy_comparison(comparison_results)
        
        return {
            'individual_results': comparison_results,
            'comparative_analysis': comparison_analysis,
            'recommendations': self._generate_strategy_recommendations(comparison_analysis)
        }
    
    def _analyze_strategy_comparison(self, results: Dict) -> Dict[str, Any]:
        """
        Analiza la comparación entre estrategias.
        
        Args:
            results: Resultados de diferentes estrategias
            
        Returns:
            Análisis comparativo
        """
        analysis = {
            'metric_comparison': {},
            'stability_comparison': {},
            'best_strategy_per_metric': {}
        }
        
        # Extraer métricas comunes
        common_metrics = set()
        for strategy, strategy_results in results.items():
            if 'error' not in strategy_results:
                if 'sklearn_metrics' in strategy_results:
                    common_metrics.update(strategy_results['sklearn_metrics'].keys())
                if 'custom_metrics' in strategy_results:
                    common_metrics.update(strategy_results['custom_metrics'].keys())
        
        # Comparar métricas
        for metric in common_metrics:
            metric_comparison = {}
            
            for strategy, strategy_results in results.items():
                if 'error' not in strategy_results:
                    # Buscar métrica en sklearn_metrics
                    if metric in strategy_results.get('sklearn_metrics', {}):
                        metric_data = strategy_results['sklearn_metrics'][metric]
                        metric_comparison[strategy] = {
                            'mean': metric_data['test_mean'],
                            'std': metric_data['test_std']
                        }
                    # Buscar métrica en custom_metrics
                    elif metric in strategy_results.get('custom_metrics', {}):
                        scores = strategy_results['custom_metrics'][metric]
                        clean_scores = [s for s in scores if not np.isnan(s)]
                        if clean_scores:
                            metric_comparison[strategy] = {
                                'mean': np.mean(clean_scores),
                                'std': np.std(clean_scores)
                            }
            
            if metric_comparison:
                analysis['metric_comparison'][metric] = metric_comparison
                
                # Encontrar mejor estrategia para esta métrica
                best_strategy = max(metric_comparison.keys(), 
                                  key=lambda s: metric_comparison[s]['mean'])
                analysis['best_strategy_per_metric'][metric] = best_strategy
        
        return analysis
    
    def _generate_strategy_recommendations(self, analysis: Dict) -> List[str]:
        """
        Genera recomendaciones basadas en el análisis comparativo.
        
        Args:
            analysis: Análisis comparativo
            
        Returns:
            Lista de recomendaciones
        """
        recommendations = []
        
        # Contar votos por estrategia
        strategy_votes = defaultdict(int)
        for metric, best_strategy in analysis['best_strategy_per_metric'].items():
            strategy_votes[best_strategy] += 1
        
        if strategy_votes:
            best_overall = max(strategy_votes.keys(), key=lambda s: strategy_votes[s])
            recommendations.append(f"Estrategia recomendada: {best_overall} (mejor en {strategy_votes[best_overall]} métricas)")
        
        # Recomendaciones específicas
        if 'time_series' in strategy_votes and strategy_votes['time_series'] > 0:
            recommendations.append("TimeSeriesSplit es apropiado para datos temporales")
        
        if 'group' in strategy_votes and strategy_votes['group'] > 0:
            recommendations.append("GroupKFold es recomendado cuando hay estructura de grupos en los datos")
        
        return recommendations
    
    def generate_validation_report(self, output_dir: str = "results") -> str:
        """
        Genera reporte completo de validación.
        
        Args:
            output_dir: Directorio de salida
            
        Returns:
            Ruta del archivo de reporte
        """
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = os.path.join(output_dir, f"validation_report_{timestamp}.json")
        
        report = {
            'timestamp': timestamp,
            'config': self.config,
            'validation_results': self.validation_results,
            'summary': self._create_validation_summary()
        }
        
        # Hacer serializable
        report = self._make_serializable(report)
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Reporte de validación guardado en: {report_file}")
        return report_file
    
    def _create_validation_summary(self) -> Dict[str, Any]:
        """
        Crea resumen de todos los resultados de validación.
        
        Returns:
            Resumen de validación
        """
        summary = {
            'strategies_evaluated': list(self.validation_results.keys()),
            'total_metrics': len(self.metric_calculators),
            'best_performances': {},
            'recommendations': []
        }
        
        # Encontrar mejores rendimientos
        for strategy, results in self.validation_results.items():
            if 'sklearn_metrics' in results:
                for metric, data in results['sklearn_metrics'].items():
                    if metric not in summary['best_performances']:
                        summary['best_performances'][metric] = {
                            'strategy': strategy,
                            'score': data['test_mean']
                        }
                    elif data['test_mean'] > summary['best_performances'][metric]['score']:
                        summary['best_performances'][metric] = {
                            'strategy': strategy,
                            'score': data['test_mean']
                        }
        
        return summary
    
    def _make_serializable(self, obj: Any) -> Any:
        """
        Convierte objeto a formato serializable JSON.
        
        Args:
            obj: Objeto a convertir
            
        Returns:
            Objeto serializable
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._make_serializable(item) for item in obj]
        elif hasattr(obj, '__dict__') and not isinstance(obj, (str, int, float, bool)):
            return str(obj)
        elif obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        else:
            return str(obj)
    
    def get_validation_summary(self) -> Dict[str, Any]:
        """
        Obtiene resumen de validación.
        
        Returns:
            Resumen de validación
        """
        return {
            'config': self.config,
            'available_metrics': list(self.metric_calculators.keys()),
            'available_strategies': list(self.cv_strategies.keys()),
            'completed_validations': list(self.validation_results.keys()),
            'summary': self._create_validation_summary()
        }