#!/usr/bin/env python3
"""
Script de optimización del ensemble híbrido para detección de ciberataques.

Este script implementa búsqueda de hiperparámetros para optimizar:
- Pesos de los detectores en el ensemble
- Umbrales de decisión
- Métodos de combinación

Autor: Sistema de Detección de Ciberataques
Fecha: 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve, auc, make_scorer
)
from sklearn.base import BaseEstimator, ClassifierMixin
from scipy.optimize import minimize, differential_evolution
from itertools import product
import warnings
warnings.filterwarnings('ignore')

from src.ensemble.ensemble_detector import HybridEnsembleDetector, WeightedAverageEnsemble
from src.models.vae import CyberVAE
from src.models.classical_models import (
    IsolationForestDetector, OneClassSVMDetector, DBSCANDetector
)
from src.preprocessing.data_loader import CICIDS2017Loader, UNSWnb15Loader
from src.utils.logger import get_logger
from src.utils.config import get_config


class OptimizableEnsemble(BaseEstimator, ClassifierMixin):
    """Wrapper del ensemble para compatibilidad con sklearn."""
    
    def __init__(self, vae_weight=0.5, isolation_forest_weight=0.3, 
                 one_class_svm_weight=0.2, dbscan_weight=0.0, 
                 threshold_percentile=90, ensemble_method='weighted_average'):
        self.vae_weight = vae_weight
        self.isolation_forest_weight = isolation_forest_weight
        self.one_class_svm_weight = one_class_svm_weight
        self.dbscan_weight = dbscan_weight
        self.threshold_percentile = threshold_percentile
        self.ensemble_method = ensemble_method
        
        self.ensemble = None
        self.is_fitted = False
    
    def fit(self, X, y=None):
        """Entrena el ensemble con los pesos especificados."""
        # Normalizar pesos
        total_weight = (self.vae_weight + self.isolation_forest_weight + 
                       self.one_class_svm_weight + self.dbscan_weight)
        
        if total_weight == 0:
            total_weight = 1.0
        
        weights = {
            'vae': self.vae_weight / total_weight,
            'isolation_forest': self.isolation_forest_weight / total_weight,
            'one_class_svm': self.one_class_svm_weight / total_weight,
            'dbscan': self.dbscan_weight / total_weight
        }
        
        # Configurar ensemble
        config = {
            'method': self.ensemble_method,
            'detector_weights': weights,
            'voting_threshold_percentile': self.threshold_percentile,
            'normalize_scores': True
        }
        
        self.ensemble = HybridEnsembleDetector(config)
        
        # Cargar detectores pre-entrenados
        self._load_pretrained_detectors()
        
        # Marcar como entrenado
        self.ensemble.is_fitted = True
        self.is_fitted = True
        
        return self
    
    def _load_pretrained_detectors(self):
        """Carga detectores pre-entrenados."""
        try:
            # Cargar VAE
            vae = CyberVAE.load_model('models/ensemble_detector_vae')
            self.ensemble.add_vae_detector(vae)
            
            # Cargar detectores clásicos (simulados por ahora)
            isolation_forest = IsolationForestDetector()
            isolation_forest.is_fitted = True
            self.ensemble.add_classical_detector('isolation_forest', isolation_forest)
            
            one_class_svm = OneClassSVMDetector()
            one_class_svm.is_fitted = True
            self.ensemble.add_classical_detector('one_class_svm', one_class_svm)
            
            dbscan = DBSCANDetector()
            dbscan.is_fitted = True
            self.ensemble.add_classical_detector('dbscan', dbscan)
            
        except Exception as e:
            print(f"Error cargando detectores: {e}")
            # Crear detectores dummy para testing
            self._create_dummy_detectors()
    
    def _create_dummy_detectors(self):
        """Crea detectores dummy para testing."""
        # Esto es solo para testing - en producción usar detectores reales
        class DummyDetector:
            def __init__(self, name):
                self.name = name
                self.is_fitted = True
                self.is_trained = True
            
            def decision_function(self, X):
                np.random.seed(42 + hash(self.name) % 1000)
                return np.random.random(len(X))
            
            def compute_anomaly_scores(self, X):
                return self.decision_function(X)
        
        self.ensemble.vae_detector = DummyDetector('vae')
        self.ensemble.classical_detectors = {
            'isolation_forest': DummyDetector('isolation_forest'),
            'one_class_svm': DummyDetector('one_class_svm'),
            'dbscan': DummyDetector('dbscan')
        }
    
    def predict(self, X):
        """Predice usando el ensemble optimizado."""
        if not self.is_fitted:
            raise ValueError("El modelo no ha sido entrenado")
        
        return self.ensemble.predict(X, threshold=None)
    
    def predict_proba(self, X):
        """Retorna probabilidades (scores normalizados)."""
        if not self.is_fitted:
            raise ValueError("El modelo no ha sido entrenado")
        
        scores = self.ensemble.decision_function(X)
        # Normalizar scores a [0, 1]
        scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        
        # Retornar como probabilidades de clase [normal, anomalía]
        proba = np.column_stack([1 - scores_norm, scores_norm])
        return proba


class EnsembleOptimizer:
    """Optimizador de hiperparámetros para el ensemble híbrido."""
    
    def __init__(self, optimization_method='grid_search', cv_folds=5, 
                 scoring='f1', random_state=42):
        """
        Inicializa el optimizador.
        
        Args:
            optimization_method: Método de optimización ('grid_search', 'random_search', 'bayesian')
            cv_folds: Número de folds para validación cruzada
            scoring: Métrica de evaluación
            random_state: Semilla aleatoria
        """
        self.optimization_method = optimization_method
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.random_state = random_state
        self.logger = get_logger("ensemble_optimizer")
        
        self.best_params = None
        self.best_score = None
        self.optimization_results = {}
    
    def define_parameter_space(self) -> Dict[str, List]:
        """Define el espacio de búsqueda de hiperparámetros."""
        param_space = {
            'vae_weight': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            'isolation_forest_weight': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            'one_class_svm_weight': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            'dbscan_weight': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            'threshold_percentile': [85, 90, 95, 97, 99],
            'ensemble_method': ['weighted_average', 'voting', 'adaptive']
        }
        
        return param_space
    
    def optimize_with_grid_search(self, X_train: np.ndarray, y_train: np.ndarray, 
                                 X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Optimiza usando búsqueda en grilla."""
        self.logger.info("Iniciando optimización con Grid Search")
        
        param_space = self.define_parameter_space()
        
        # Reducir espacio de búsqueda para grid search
        reduced_space = {
            'vae_weight': [0.3, 0.5, 0.7],
            'isolation_forest_weight': [0.2, 0.4, 0.6],
            'one_class_svm_weight': [0.1, 0.3, 0.5],
            'dbscan_weight': [0.0, 0.2, 0.4],
            'threshold_percentile': [90, 95],
            'ensemble_method': ['weighted_average', 'adaptive']
        }
        
        estimator = OptimizableEnsemble()
        
        # Crear scorer personalizado
        scorer = make_scorer(f1_score, average='binary')
        
        # Configurar validación cruzada
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, 
                           random_state=self.random_state)
        
        # Ejecutar grid search
        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=reduced_space,
            scoring=scorer,
            cv=cv,
            n_jobs=-1,
            verbose=1
        )
        
        # Combinar datos de entrenamiento y validación para CV
        X_combined = np.vstack([X_train, X_val])
        y_combined = np.hstack([y_train, y_val])
        
        grid_search.fit(X_combined, y_combined)
        
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_
        
        self.logger.info(f"Mejores parámetros: {self.best_params}")
        self.logger.info(f"Mejor score: {self.best_score:.4f}")
        
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'cv_results': grid_search.cv_results_
        }
    
    def optimize_with_random_search(self, X_train: np.ndarray, y_train: np.ndarray,
                                   X_val: np.ndarray, y_val: np.ndarray,
                                   n_iter: int = 100) -> Dict[str, Any]:
        """Optimiza usando búsqueda aleatoria."""
        self.logger.info("Iniciando optimización con Random Search")
        
        param_space = self.define_parameter_space()
        
        estimator = OptimizableEnsemble()
        scorer = make_scorer(f1_score, average='binary')
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, 
                           random_state=self.random_state)
        
        random_search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_space,
            n_iter=n_iter,
            scoring=scorer,
            cv=cv,
            n_jobs=-1,
            random_state=self.random_state,
            verbose=1
        )
        
        X_combined = np.vstack([X_train, X_val])
        y_combined = np.hstack([y_train, y_val])
        
        random_search.fit(X_combined, y_combined)
        
        self.best_params = random_search.best_params_
        self.best_score = random_search.best_score_
        
        self.logger.info(f"Mejores parámetros: {self.best_params}")
        self.logger.info(f"Mejor score: {self.best_score:.4f}")
        
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'cv_results': random_search.cv_results_
        }
    
    def optimize_with_differential_evolution(self, X_train: np.ndarray, y_train: np.ndarray,
                                           X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Optimiza usando evolución diferencial."""
        self.logger.info("Iniciando optimización con Differential Evolution")
        
        def objective_function(params):
            """Función objetivo para minimizar (negativo del F1-score)."""
            vae_w, if_w, svm_w, dbscan_w, threshold = params
            
            # Normalizar pesos
            total_w = vae_w + if_w + svm_w + dbscan_w
            if total_w == 0:
                return 1.0  # Penalizar configuraciones inválidas
            
            try:
                ensemble = OptimizableEnsemble(
                    vae_weight=vae_w/total_w,
                    isolation_forest_weight=if_w/total_w,
                    one_class_svm_weight=svm_w/total_w,
                    dbscan_weight=dbscan_w/total_w,
                    threshold_percentile=threshold,
                    ensemble_method='weighted_average'
                )
                
                ensemble.fit(X_train)
                y_pred = ensemble.predict(X_val)
                
                f1 = f1_score(y_val, y_pred, average='binary')
                return -f1  # Minimizar el negativo del F1
                
            except Exception as e:
                self.logger.warning(f"Error en evaluación: {e}")
                return 1.0
        
        # Definir límites para los parámetros
        bounds = [
            (0.1, 1.0),  # vae_weight
            (0.1, 1.0),  # isolation_forest_weight
            (0.1, 1.0),  # one_class_svm_weight
            (0.0, 1.0),  # dbscan_weight
            (85, 99)     # threshold_percentile
        ]
        
        # Ejecutar optimización
        result = differential_evolution(
            objective_function,
            bounds,
            seed=self.random_state,
            maxiter=50,
            popsize=15,
            atol=1e-4,
            tol=1e-4
        )
        
        # Extraer mejores parámetros
        best_params_array = result.x
        total_w = sum(best_params_array[:4])
        
        self.best_params = {
            'vae_weight': best_params_array[0] / total_w,
            'isolation_forest_weight': best_params_array[1] / total_w,
            'one_class_svm_weight': best_params_array[2] / total_w,
            'dbscan_weight': best_params_array[3] / total_w,
            'threshold_percentile': int(best_params_array[4]),
            'ensemble_method': 'weighted_average'
        }
        
        self.best_score = -result.fun
        
        self.logger.info(f"Mejores parámetros: {self.best_params}")
        self.logger.info(f"Mejor score: {self.best_score:.4f}")
        
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'optimization_result': result
        }
    
    def run_optimization(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """Ejecuta la optimización usando el método especificado."""
        if self.optimization_method == 'grid_search':
            return self.optimize_with_grid_search(X_train, y_train, X_val, y_val)
        elif self.optimization_method == 'random_search':
            return self.optimize_with_random_search(X_train, y_train, X_val, y_val)
        elif self.optimization_method == 'differential_evolution':
            return self.optimize_with_differential_evolution(X_train, y_train, X_val, y_val)
        else:
            raise ValueError(f"Método de optimización no soportado: {self.optimization_method}")
    
    def evaluate_optimized_ensemble(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evalúa el ensemble optimizado en datos de test."""
        if self.best_params is None:
            raise ValueError("Debe ejecutar optimización primero")
        
        # Crear ensemble con mejores parámetros
        ensemble = OptimizableEnsemble(**self.best_params)
        ensemble.fit(X_test)  # Solo para configurar, ya está pre-entrenado
        
        # Predecir
        y_pred = ensemble.predict(X_test)
        y_scores = ensemble.predict_proba(X_test)[:, 1]
        
        # Calcular métricas
        metrics = {
            'precision': precision_score(y_test, y_pred, average='binary'),
            'recall': recall_score(y_test, y_pred, average='binary'),
            'f1_score': f1_score(y_test, y_pred, average='binary'),
            'roc_auc': roc_auc_score(y_test, y_scores)
        }
        
        # Calcular PR-AUC
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_scores)
        metrics['pr_auc'] = auc(recall_curve, precision_curve)
        
        self.logger.info("Métricas del ensemble optimizado:")
        for metric, value in metrics.items():
            self.logger.info(f"  {metric}: {value:.4f}")
        
        return metrics


def main():
    """Función principal para ejecutar la optimización."""
    logger = get_logger("main_optimizer")
    logger.info("Iniciando optimización del ensemble híbrido")
    
    try:
        # Cargar datos procesados directamente
        logger.info("Cargando datos...")
        import pickle
        
        # Cargar CICIDS2017 (donde tenemos problemas)
        with open('data/processed/cicids2017_train.pkl', 'rb') as f:
            train_data = pickle.load(f)
            X_train, y_train = train_data['X'], train_data['y']
        with open('data/processed/cicids2017_val.pkl', 'rb') as f:
            val_data = pickle.load(f)
            X_val, y_val = val_data['X'], val_data['y']
        with open('data/processed/cicids2017_test.pkl', 'rb') as f:
            test_data = pickle.load(f)
            X_test, y_test = test_data['X'], test_data['y']
        
        logger.info(f"Datos cargados - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        
        # Crear optimizador
        optimizer = EnsembleOptimizer(
            optimization_method='differential_evolution',  # Más eficiente
            cv_folds=3,  # Reducir para velocidad
            scoring='f1'
        )
        
        # Ejecutar optimización
        logger.info("Ejecutando optimización...")
        optimization_results = optimizer.run_optimization(X_train, y_train, X_val, y_val)
        
        # Evaluar en test
        logger.info("Evaluando ensemble optimizado...")
        test_metrics = optimizer.evaluate_optimized_ensemble(X_test, y_test)
        
        # Guardar resultados
        results = {
            'optimization_results': optimization_results,
            'test_metrics': test_metrics,
            'best_params': optimizer.best_params
        }
        
        # Guardar en archivo
        import json
        from datetime import datetime
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"results/ensemble_optimization_{timestamp}.json"
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Resultados guardados en: {results_file}")
        
        # Mostrar resumen
        print("\n=== RESUMEN DE OPTIMIZACIÓN ===")
        print(f"Mejores parámetros: {optimizer.best_params}")
        print(f"Score de validación: {optimizer.best_score:.4f}")
        print("\nMétricas en test:")
        for metric, value in test_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
    except Exception as e:
        logger.error(f"Error en optimización: {e}")
        raise


if __name__ == "__main__":
    main()