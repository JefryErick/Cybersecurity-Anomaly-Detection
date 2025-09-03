"""Módulo de balanceamiento de clases para detección de anomalías.

Este módulo implementa técnicas avanzadas de balanceamiento de clases
específicamente diseñadas para problemas de detección de anomalías.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional, Union
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks, CondensedNearestNeighbour
from imblearn.combine import SMOTEENN, SMOTETomek
import warnings
from collections import Counter

from ..utils.logger import get_logger
from ..utils.config import get_config


class AdvancedClassBalancer:
    """Balanceador de clases avanzado para detección de anomalías."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Inicializa el balanceador de clases.
        
        Args:
            config: Configuración del balanceador
        """
        self.logger = get_logger("class_balancer")
        
        if config is None:
            config = get_config('class_balancing', {})
        
        self.config = config
        
        # Parámetros de configuración
        self.random_state = config.get('random_state', 42)
        self.n_jobs = config.get('n_jobs', -1)
        
        # Parámetros SMOTE
        self.smote_k_neighbors = config.get('smote_k_neighbors', 5)
        self.smote_sampling_strategy = config.get('smote_sampling_strategy', 'auto')
        
        # Parámetros undersampling
        self.undersampling_strategy = config.get('undersampling_strategy', 'auto')
        self.tomek_sampling_strategy = config.get('tomek_sampling_strategy', 'majority')
        
        # Parámetros de threshold optimization
        self.threshold_method = config.get('threshold_method', 'f1')
        self.cv_folds = config.get('cv_folds', 5)
        
        # Almacenar transformadores ajustados
        self.fitted_samplers = {}
        self.optimal_thresholds = {}
        self.balancing_stats = {}
        
        self.logger.info("AdvancedClassBalancer inicializado")
    
    def analyze_class_distribution(self, y: np.ndarray) -> Dict[str, Any]:
        """Analiza la distribución de clases.
        
        Args:
            y: Etiquetas
            
        Returns:
            Estadísticas de distribución de clases
        """
        class_counts = Counter(y)
        total_samples = len(y)
        
        stats = {
            'class_counts': dict(class_counts),
            'class_proportions': {k: v/total_samples for k, v in class_counts.items()},
            'total_samples': total_samples,
            'n_classes': len(class_counts),
            'imbalance_ratio': max(class_counts.values()) / min(class_counts.values())
        }
        
        self.logger.info(f"Distribución de clases: {stats['class_counts']}")
        self.logger.info(f"Ratio de desbalance: {stats['imbalance_ratio']:.2f}")
        
        return stats
    
    def apply_smote_variants(self, X: np.ndarray, y: np.ndarray, 
                           method: str = 'smote') -> Tuple[np.ndarray, np.ndarray]:
        """Aplica variantes de SMOTE para oversampling.
        
        Args:
            X: Características
            y: Etiquetas
            method: Método SMOTE ('smote', 'borderline', 'adasyn')
            
        Returns:
            Datos balanceados
        """
        self.logger.info(f"Aplicando {method.upper()} oversampling...")
        
        # Verificar que hay suficientes muestras minoritarias
        class_counts = Counter(y)
        min_samples = min(class_counts.values())
        
        if min_samples < self.smote_k_neighbors:
            k_neighbors = max(1, min_samples - 1)
            self.logger.warning(f"Ajustando k_neighbors a {k_neighbors} debido a pocas muestras")
        else:
            k_neighbors = self.smote_k_neighbors
        
        try:
            if method == 'smote':
                sampler = SMOTE(
                    sampling_strategy=self.smote_sampling_strategy,
                    k_neighbors=k_neighbors,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs
                )
            elif method == 'borderline':
                sampler = BorderlineSMOTE(
                    sampling_strategy=self.smote_sampling_strategy,
                    k_neighbors=k_neighbors,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs
                )
            elif method == 'adasyn':
                sampler = ADASYN(
                    sampling_strategy=self.smote_sampling_strategy,
                    n_neighbors=k_neighbors,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs
                )
            else:
                raise ValueError(f"Método SMOTE no soportado: {method}")
            
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            
            # Guardar sampler
            self.fitted_samplers[f'{method}_oversampler'] = sampler
            
            # Estadísticas
            original_counts = Counter(y)
            new_counts = Counter(y_resampled)
            
            self.logger.info(f"Distribución original: {dict(original_counts)}")
            self.logger.info(f"Distribución después de {method}: {dict(new_counts)}")
            
            return X_resampled, y_resampled
            
        except Exception as e:
            self.logger.error(f"Error en {method}: {e}")
            self.logger.warning("Retornando datos originales")
            return X, y
    
    def apply_intelligent_undersampling(self, X: np.ndarray, y: np.ndarray,
                                      method: str = 'edited_nn') -> Tuple[np.ndarray, np.ndarray]:
        """Aplica undersampling inteligente.
        
        Args:
            X: Características
            y: Etiquetas
            method: Método ('edited_nn', 'tomek', 'condensed_nn')
            
        Returns:
            Datos balanceados
        """
        self.logger.info(f"Aplicando {method} undersampling...")
        
        try:
            if method == 'edited_nn':
                sampler = EditedNearestNeighbours(
                    sampling_strategy=self.undersampling_strategy,
                    n_neighbors=3,
                    n_jobs=self.n_jobs
                )
            elif method == 'tomek':
                sampler = TomekLinks(
                    sampling_strategy=self.tomek_sampling_strategy,
                    n_jobs=self.n_jobs
                )
            elif method == 'condensed_nn':
                sampler = CondensedNearestNeighbour(
                    sampling_strategy=self.undersampling_strategy,
                    random_state=self.random_state,
                    n_jobs=self.n_jobs
                )
            else:
                raise ValueError(f"Método de undersampling no soportado: {method}")
            
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            
            # Guardar sampler
            self.fitted_samplers[f'{method}_undersampler'] = sampler
            
            # Estadísticas
            original_counts = Counter(y)
            new_counts = Counter(y_resampled)
            
            self.logger.info(f"Distribución original: {dict(original_counts)}")
            self.logger.info(f"Distribución después de {method}: {dict(new_counts)}")
            
            return X_resampled, y_resampled
            
        except Exception as e:
            self.logger.error(f"Error en {method}: {e}")
            self.logger.warning("Retornando datos originales")
            return X, y
    
    def apply_combined_sampling(self, X: np.ndarray, y: np.ndarray,
                              method: str = 'smote_tomek') -> Tuple[np.ndarray, np.ndarray]:
        """Aplica técnicas combinadas de over y undersampling.
        
        Args:
            X: Características
            y: Etiquetas
            method: Método ('smote_tomek', 'smote_enn')
            
        Returns:
            Datos balanceados
        """
        self.logger.info(f"Aplicando {method} sampling combinado...")
        
        # Verificar que hay suficientes muestras
        class_counts = Counter(y)
        min_samples = min(class_counts.values())
        
        if min_samples < self.smote_k_neighbors:
            k_neighbors = max(1, min_samples - 1)
        else:
            k_neighbors = self.smote_k_neighbors
        
        try:
            if method == 'smote_tomek':
                sampler = SMOTETomek(
                    sampling_strategy=self.smote_sampling_strategy,
                    smote=SMOTE(
                        k_neighbors=k_neighbors,
                        random_state=self.random_state
                    ),
                    tomek=TomekLinks(
                        sampling_strategy=self.tomek_sampling_strategy
                    ),
                    random_state=self.random_state,
                    n_jobs=self.n_jobs
                )
            elif method == 'smote_enn':
                sampler = SMOTEENN(
                    sampling_strategy=self.smote_sampling_strategy,
                    smote=SMOTE(
                        k_neighbors=k_neighbors,
                        random_state=self.random_state
                    ),
                    enn=EditedNearestNeighbours(
                        sampling_strategy=self.undersampling_strategy
                    ),
                    random_state=self.random_state,
                    n_jobs=self.n_jobs
                )
            else:
                raise ValueError(f"Método combinado no soportado: {method}")
            
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            
            # Guardar sampler
            self.fitted_samplers[f'{method}_combined'] = sampler
            
            # Estadísticas
            original_counts = Counter(y)
            new_counts = Counter(y_resampled)
            
            self.logger.info(f"Distribución original: {dict(original_counts)}")
            self.logger.info(f"Distribución después de {method}: {dict(new_counts)}")
            
            return X_resampled, y_resampled
            
        except Exception as e:
            self.logger.error(f"Error en {method}: {e}")
            self.logger.warning("Retornando datos originales")
            return X, y
    
    def optimize_classification_threshold(self, y_true: np.ndarray, y_scores: np.ndarray,
                                        method: str = 'f1') -> float:
        """Optimiza el umbral de clasificación.
        
        Args:
            y_true: Etiquetas verdaderas
            y_scores: Scores de predicción
            method: Método de optimización ('f1', 'precision', 'recall', 'youden')
            
        Returns:
            Umbral óptimo
        """
        self.logger.info(f"Optimizando umbral usando método {method}...")
        
        # Calcular curva precision-recall
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        
        if method == 'f1':
            # Maximizar F1-score
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            optimal_idx = np.argmax(f1_scores)
            optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
            
        elif method == 'precision':
            # Maximizar precisión manteniendo recall > 0.5
            valid_indices = recall >= 0.5
            if np.any(valid_indices):
                valid_precision = precision[valid_indices]
                valid_thresholds = thresholds[valid_indices]
                optimal_idx = np.argmax(valid_precision)
                optimal_threshold = valid_thresholds[optimal_idx] if optimal_idx < len(valid_thresholds) else 0.5
            else:
                optimal_threshold = 0.5
                
        elif method == 'recall':
            # Maximizar recall manteniendo precisión > 0.5
            valid_indices = precision >= 0.5
            if np.any(valid_indices):
                valid_recall = recall[valid_indices]
                valid_thresholds = thresholds[valid_indices]
                optimal_idx = np.argmax(valid_recall)
                optimal_threshold = valid_thresholds[optimal_idx] if optimal_idx < len(valid_thresholds) else 0.5
            else:
                optimal_threshold = 0.5
                
        elif method == 'youden':
            # Maximizar índice de Youden (Sensitivity + Specificity - 1)
            # Aproximación usando precision-recall
            youden_scores = recall + precision - 1
            optimal_idx = np.argmax(youden_scores)
            optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
            
        else:
            raise ValueError(f"Método de optimización no soportado: {method}")
        
        self.optimal_thresholds[method] = optimal_threshold
        self.logger.info(f"Umbral óptimo ({method}): {optimal_threshold:.4f}")
        
        return optimal_threshold
    
    def cross_validate_balancing_methods(self, X: np.ndarray, y: np.ndarray,
                                       model, methods: list) -> Dict[str, Dict[str, float]]:
        """Valida cruzadamente diferentes métodos de balanceamiento.
        
        Args:
            X: Características
            y: Etiquetas
            model: Modelo a evaluar
            methods: Lista de métodos a probar
            
        Returns:
            Resultados de validación cruzada
        """
        self.logger.info("Iniciando validación cruzada de métodos de balanceamiento...")
        
        results = {}
        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        
        for method in methods:
            self.logger.info(f"Evaluando método: {method}")
            
            fold_scores = []
            
            for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                X_train_fold, X_val_fold = X[train_idx], X[val_idx]
                y_train_fold, y_val_fold = y[train_idx], y[val_idx]
                
                # Aplicar balanceamiento
                if method == 'none':
                    X_balanced, y_balanced = X_train_fold, y_train_fold
                elif method.startswith('smote'):
                    variant = method.split('_')[1] if '_' in method else 'smote'
                    X_balanced, y_balanced = self.apply_smote_variants(X_train_fold, y_train_fold, variant)
                elif method in ['edited_nn', 'tomek', 'condensed_nn']:
                    X_balanced, y_balanced = self.apply_intelligent_undersampling(X_train_fold, y_train_fold, method)
                elif method in ['smote_tomek', 'smote_enn']:
                    X_balanced, y_balanced = self.apply_combined_sampling(X_train_fold, y_train_fold, method)
                else:
                    self.logger.warning(f"Método no reconocido: {method}. Usando datos originales.")
                    X_balanced, y_balanced = X_train_fold, y_train_fold
                
                # Entrenar modelo
                try:
                    model_copy = type(model)(**model.get_params())
                    model_copy.fit(X_balanced, y_balanced)
                    
                    # Evaluar
                    y_scores = model_copy.decision_function(X_val_fold)
                    score = roc_auc_score(y_val_fold, y_scores)
                    fold_scores.append(score)
                    
                except Exception as e:
                    self.logger.warning(f"Error en fold {fold} para método {method}: {e}")
                    fold_scores.append(0.0)
            
            # Calcular estadísticas
            results[method] = {
                'mean_score': np.mean(fold_scores),
                'std_score': np.std(fold_scores),
                'scores': fold_scores
            }
            
            self.logger.info(f"{method}: {results[method]['mean_score']:.4f} ± {results[method]['std_score']:.4f}")
        
        return results
    
    def get_balancing_recommendation(self, X: np.ndarray, y: np.ndarray,
                                   model) -> Dict[str, Any]:
        """Recomienda la mejor estrategia de balanceamiento.
        
        Args:
            X: Características
            y: Etiquetas
            model: Modelo a evaluar
            
        Returns:
            Recomendación de balanceamiento
        """
        self.logger.info("Generando recomendación de balanceamiento...")
        
        # Analizar distribución
        distribution_stats = self.analyze_class_distribution(y)
        
        # Métodos a evaluar
        methods = ['none', 'smote', 'borderline', 'adasyn', 'edited_nn', 'tomek', 'smote_tomek', 'smote_enn']
        
        # Validación cruzada
        cv_results = self.cross_validate_balancing_methods(X, y, model, methods)
        
        # Encontrar mejor método
        best_method = max(cv_results.keys(), key=lambda k: cv_results[k]['mean_score'])
        best_score = cv_results[best_method]['mean_score']
        
        # Generar recomendación
        recommendation = {
            'best_method': best_method,
            'best_score': best_score,
            'all_results': cv_results,
            'distribution_stats': distribution_stats,
            'improvement_over_baseline': best_score - cv_results['none']['mean_score']
        }
        
        self.logger.info(f"Mejor método: {best_method} (Score: {best_score:.4f})")
        self.logger.info(f"Mejora sobre baseline: {recommendation['improvement_over_baseline']:.4f}")
        
        return recommendation
    
    def apply_recommended_balancing(self, X: np.ndarray, y: np.ndarray,
                                  method: str) -> Tuple[np.ndarray, np.ndarray]:
        """Aplica el método de balanceamiento recomendado.
        
        Args:
            X: Características
            y: Etiquetas
            method: Método recomendado
            
        Returns:
            Datos balanceados
        """
        self.logger.info(f"Aplicando método recomendado: {method}")
        
        if method == 'none':
            return X, y
        elif method.startswith('smote'):
            variant = method.split('_')[1] if '_' in method else 'smote'
            return self.apply_smote_variants(X, y, variant)
        elif method in ['edited_nn', 'tomek', 'condensed_nn']:
            return self.apply_intelligent_undersampling(X, y, method)
        elif method in ['smote_tomek', 'smote_enn']:
            return self.apply_combined_sampling(X, y, method)
        else:
            self.logger.warning(f"Método no reconocido: {method}. Retornando datos originales.")
            return X, y
    
    def get_balancing_summary(self) -> Dict[str, Any]:
        """Obtiene un resumen del balanceamiento aplicado.
        
        Returns:
            Resumen del balanceamiento
        """
        return {
            'fitted_samplers': list(self.fitted_samplers.keys()),
            'optimal_thresholds': self.optimal_thresholds,
            'balancing_stats': self.balancing_stats,
            'config': self.config
        }