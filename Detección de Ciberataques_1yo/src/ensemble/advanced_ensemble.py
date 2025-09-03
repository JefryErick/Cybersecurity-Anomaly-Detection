"""Ensemble avanzado con técnicas sofisticadas de combinación.

Este módulo implementa métodos avanzados de ensemble incluyendo:
- Stacking con meta-learners
- Blending con validación holdout
- Pesos adaptativos basados en confianza
- Ensemble dinámico con selección de detectores
- Calibración de probabilidades
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple, Union
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from scipy.stats import entropy
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

from .ensemble_detector import EnsembleMethod, HybridEnsembleDetector
from ..utils.logger import get_logger


class StackingEnsemble(EnsembleMethod):
    """Ensemble basado en stacking con meta-learner."""
    
    def __init__(self, meta_learner: str = 'logistic', cv_folds: int = 5, 
                 calibrate: bool = True, random_state: int = 42):
        """Inicializa el ensemble de stacking.
        
        Args:
            meta_learner: Tipo de meta-learner ('logistic', 'rf', 'gb', 'mlp')
            cv_folds: Número de folds para validación cruzada
            calibrate: Si calibrar probabilidades
            random_state: Semilla aleatoria
        """
        super().__init__("StackingEnsemble")
        self.meta_learner_type = meta_learner
        self.cv_folds = cv_folds
        self.calibrate = calibrate
        self.random_state = random_state
        
        self.meta_learner = None
        self.is_fitted = False
        self.feature_names = []
        self.logger = get_logger("stacking_ensemble")
    
    def _create_meta_learner(self) -> Any:
        """Crea el meta-learner especificado."""
        if self.meta_learner_type == 'logistic':
            base_model = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            )
        elif self.meta_learner_type == 'rf':
            base_model = RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                class_weight='balanced',
                max_depth=5
            )
        elif self.meta_learner_type == 'gb':
            base_model = GradientBoostingClassifier(
                n_estimators=100,
                random_state=self.random_state,
                max_depth=3,
                learning_rate=0.1
            )
        elif self.meta_learner_type == 'mlp':
            base_model = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                random_state=self.random_state,
                max_iter=500,
                early_stopping=True
            )
        else:
            raise ValueError(f"Meta-learner no soportado: {self.meta_learner_type}")
        
        # Calibrar si es necesario
        if self.calibrate:
            return CalibratedClassifierCV(base_model, cv=3)
        else:
            return base_model
    
    def fit_meta_learner(self, scores: Dict[str, np.ndarray], y_true: np.ndarray) -> None:
        """Entrena el meta-learner usando validación cruzada.
        
        Args:
            scores: Diccionario con scores de cada detector
            y_true: Etiquetas verdaderas
        """
        self.feature_names = list(scores.keys())
        
        # Crear matriz de características
        X_meta = np.column_stack([scores[name] for name in self.feature_names])
        
        # Validación cruzada para generar predicciones out-of-fold
        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, 
                             random_state=self.random_state)
        
        meta_features = np.zeros((len(y_true), len(self.feature_names)))
        
        # Usar scores directamente como meta-features (sin re-entrenamiento)
        # En un escenario real, aquí se re-entrenarían los detectores base
        meta_features = X_meta.copy()
        
        # Entrenar meta-learner final
        self.meta_learner = self._create_meta_learner()
        self.meta_learner.fit(meta_features, y_true)
        
        self.is_fitted = True
        self.logger.info(f"Meta-learner {self.meta_learner_type} entrenado")
    
    def combine_scores(self, scores: Dict[str, np.ndarray], 
                      weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Combina scores usando el meta-learner entrenado.
        
        Args:
            scores: Diccionario con scores de cada detector
            weights: No utilizado en stacking
            
        Returns:
            Scores combinados del meta-learner
        """
        if not self.is_fitted:
            raise ValueError("Meta-learner no ha sido entrenado")
        
        # Crear matriz de características
        X_meta = np.column_stack([scores[name] for name in self.feature_names])
        
        # Predecir probabilidades
        if hasattr(self.meta_learner, 'predict_proba'):
            proba = self.meta_learner.predict_proba(X_meta)
            return proba[:, 1] if proba.shape[1] == 2 else proba[:, 0]
        else:
            return self.meta_learner.decision_function(X_meta)


class BlendingEnsemble(EnsembleMethod):
    """Ensemble basado en blending con holdout validation."""
    
    def __init__(self, holdout_ratio: float = 0.2, meta_learner: str = 'logistic',
                 random_state: int = 42):
        """Inicializa el ensemble de blending.
        
        Args:
            holdout_ratio: Proporción de datos para holdout
            meta_learner: Tipo de meta-learner
            random_state: Semilla aleatoria
        """
        super().__init__("BlendingEnsemble")
        self.holdout_ratio = holdout_ratio
        self.meta_learner_type = meta_learner
        self.random_state = random_state
        
        self.meta_learner = None
        self.is_fitted = False
        self.feature_names = []
        self.logger = get_logger("blending_ensemble")
    
    def fit_meta_learner(self, scores: Dict[str, np.ndarray], y_true: np.ndarray) -> None:
        """Entrena el meta-learner usando holdout validation.
        
        Args:
            scores: Diccionario con scores de cada detector
            y_true: Etiquetas verdaderas
        """
        self.feature_names = list(scores.keys())
        
        # Crear matriz de características
        X_meta = np.column_stack([scores[name] for name in self.feature_names])
        
        # Split holdout
        X_blend, X_holdout, y_blend, y_holdout = train_test_split(
            X_meta, y_true, test_size=self.holdout_ratio,
            random_state=self.random_state, stratify=y_true
        )
        
        # Entrenar meta-learner en holdout
        if self.meta_learner_type == 'logistic':
            self.meta_learner = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            )
        elif self.meta_learner_type == 'rf':
            self.meta_learner = RandomForestClassifier(
                n_estimators=50,
                random_state=self.random_state,
                class_weight='balanced'
            )
        
        self.meta_learner.fit(X_holdout, y_holdout)
        self.is_fitted = True
        
        self.logger.info(f"Blending meta-learner entrenado en {len(X_holdout)} muestras")
    
    def combine_scores(self, scores: Dict[str, np.ndarray], 
                      weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Combina scores usando blending.
        
        Args:
            scores: Diccionario con scores de cada detector
            weights: No utilizado en blending
            
        Returns:
            Scores combinados
        """
        if not self.is_fitted:
            raise ValueError("Meta-learner no ha sido entrenado")
        
        # Crear matriz de características
        X_meta = np.column_stack([scores[name] for name in self.feature_names])
        
        # Predecir
        if hasattr(self.meta_learner, 'predict_proba'):
            proba = self.meta_learner.predict_proba(X_meta)
            return proba[:, 1] if proba.shape[1] == 2 else proba[:, 0]
        else:
            return self.meta_learner.decision_function(X_meta)


class ConfidenceWeightedEnsemble(EnsembleMethod):
    """Ensemble con pesos adaptativos basados en confianza."""
    
    def __init__(self, confidence_method: str = 'entropy', 
                 adaptation_rate: float = 0.1):
        """Inicializa el ensemble basado en confianza.
        
        Args:
            confidence_method: Método para calcular confianza ('entropy', 'variance', 'margin')
            adaptation_rate: Tasa de adaptación de pesos
        """
        super().__init__("ConfidenceWeightedEnsemble")
        self.confidence_method = confidence_method
        self.adaptation_rate = adaptation_rate
        
        self.detector_confidences = {}
        self.adaptive_weights = {}
        self.logger = get_logger("confidence_ensemble")
    
    def _calculate_confidence(self, scores: np.ndarray) -> float:
        """Calcula la confianza de un detector.
        
        Args:
            scores: Scores del detector
            
        Returns:
            Valor de confianza
        """
        # Validar entrada
        if len(scores) == 0:
            return 1.0
        
        # Remover NaN e Inf
        valid_scores = scores[np.isfinite(scores)]
        if len(valid_scores) == 0:
            return 1.0
        
        if self.confidence_method == 'entropy':
            # Convertir scores a probabilidades
            score_range = valid_scores.max() - valid_scores.min()
            if score_range < 1e-10:  # Scores casi constantes
                return 0.5  # Confianza media
            
            probs = (valid_scores - valid_scores.min()) / score_range
            probs = np.clip(probs, 1e-8, 1 - 1e-8)
            
            # Calcular entropía (menor entropía = mayor confianza)
            ent = -np.mean(probs * np.log(probs) + (1 - probs) * np.log(1 - probs))
            if np.isnan(ent) or np.isinf(ent):
                return 0.5
            return 1.0 / (1.0 + ent)  # Invertir para que mayor confianza = mayor peso
        
        elif self.confidence_method == 'variance':
            # Menor varianza = mayor confianza
            var = np.var(valid_scores)
            if np.isnan(var) or np.isinf(var):
                return 0.5
            return 1.0 / (1.0 + var)
        
        elif self.confidence_method == 'margin':
            # Mayor margen de decisión = mayor confianza
            if len(valid_scores) < 20:
                return 0.5  # No hay suficientes datos
            
            sorted_scores = np.sort(valid_scores)
            margin = np.mean(sorted_scores[-10:] - sorted_scores[:10])
            if np.isnan(margin) or np.isinf(margin):
                return 0.5
            return margin / (1.0 + margin)
        
        else:
            return 1.0
    
    def combine_scores(self, scores: Dict[str, np.ndarray], 
                      weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Combina scores usando pesos basados en confianza.
        
        Args:
            scores: Diccionario con scores de cada detector
            weights: Pesos base (se adaptan según confianza)
            
        Returns:
            Scores combinados
        """
        if not scores:
            raise ValueError("No hay scores para combinar")
        
        # Calcular confianzas actuales
        current_confidences = {}
        for name, detector_scores in scores.items():
            confidence = self._calculate_confidence(detector_scores)
            # Validar confianza
            if np.isnan(confidence) or np.isinf(confidence):
                confidence = 0.5  # Valor por defecto
            current_confidences[name] = confidence
        
        # Adaptar pesos basado en confianza
        if weights is None:
            weights = {name: 1.0 for name in scores.keys()}
        
        adapted_weights = {}
        for name in scores.keys():
            base_weight = weights.get(name, 1.0)
            confidence = current_confidences[name]
            
            # Actualizar peso adaptativo
            if name not in self.adaptive_weights:
                self.adaptive_weights[name] = base_weight
            
            new_weight = (
                (1 - self.adaptation_rate) * self.adaptive_weights[name] +
                self.adaptation_rate * base_weight * confidence
            )
            
            # Validar nuevo peso
            if np.isnan(new_weight) or np.isinf(new_weight):
                new_weight = base_weight
            
            self.adaptive_weights[name] = new_weight
            adapted_weights[name] = new_weight
        
        # Normalizar pesos
        total_weight = sum(adapted_weights.values())
        if total_weight == 0 or np.isnan(total_weight) or np.isinf(total_weight):
            # Usar pesos uniformes como fallback
            adapted_weights = {name: 1.0/len(scores) for name in scores.keys()}
        else:
            adapted_weights = {name: w / total_weight for name, w in adapted_weights.items()}
        
        # Combinar scores
        combined_scores = np.zeros(len(list(scores.values())[0]))
        for name, detector_scores in scores.items():
            weight = adapted_weights[name]
            if not np.isnan(weight) and not np.isinf(weight):
                combined_scores += weight * detector_scores
        
        # Validar resultado final
        if np.any(np.isnan(combined_scores)) or np.any(np.isinf(combined_scores)):
            self.logger.warning("NaN/Inf detectados en scores combinados, usando promedio simple")
            # Fallback a promedio simple
            combined_scores = np.zeros(len(list(scores.values())[0]))
            for detector_scores in scores.values():
                combined_scores += detector_scores
            combined_scores /= len(scores)
        
        self.logger.debug(f"Pesos adaptativos: {adapted_weights}")
        
        return combined_scores


class DynamicEnsemble(EnsembleMethod):
    """Ensemble dinámico que selecciona detectores por instancia."""
    
    def __init__(self, selection_method: str = 'local_accuracy', 
                 k_neighbors: int = 5):
        """Inicializa el ensemble dinámico.
        
        Args:
            selection_method: Método de selección ('local_accuracy', 'diversity')
            k_neighbors: Número de vecinos para selección local
        """
        super().__init__("DynamicEnsemble")
        self.selection_method = selection_method
        self.k_neighbors = k_neighbors
        
        self.training_data = None
        self.training_labels = None
        self.detector_performances = {}
        self.logger = get_logger("dynamic_ensemble")
    
    def fit_selector(self, X: np.ndarray, scores: Dict[str, np.ndarray], 
                    y_true: np.ndarray) -> None:
        """Entrena el selector dinámico.
        
        Args:
            X: Datos de entrenamiento
            scores: Scores de cada detector
            y_true: Etiquetas verdaderas
        """
        self.training_data = X
        self.training_labels = y_true
        
        # Calcular rendimiento local de cada detector
        for name, detector_scores in scores.items():
            # Convertir scores a predicciones
            threshold = np.percentile(detector_scores, 90)
            predictions = (detector_scores > threshold).astype(int)
            
            # Calcular accuracy local
            accuracy = (predictions == y_true).astype(float)
            self.detector_performances[name] = accuracy
        
        self.logger.info("Selector dinámico entrenado")
    
    def _select_detectors(self, x_instance: np.ndarray) -> Dict[str, float]:
        """Selecciona detectores para una instancia específica.
        
        Args:
            x_instance: Instancia de entrada
            
        Returns:
            Pesos de detectores seleccionados
        """
        if self.training_data is None:
            # Si no hay datos de entrenamiento, usar pesos uniformes
            return {name: 1.0 for name in self.detector_performances.keys()}
        
        # Encontrar k vecinos más cercanos
        distances = np.linalg.norm(self.training_data - x_instance, axis=1)
        neighbor_indices = np.argsort(distances)[:self.k_neighbors]
        
        # Calcular pesos basado en rendimiento local
        weights = {}
        for name, performances in self.detector_performances.items():
            local_performance = np.mean(performances[neighbor_indices])
            weights[name] = max(local_performance, 0.1)  # Peso mínimo
        
        # Normalizar
        total_weight = sum(weights.values())
        weights = {name: w / total_weight for name, w in weights.items()}
        
        return weights
    
    def combine_scores(self, scores: Dict[str, np.ndarray], 
                      weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Combina scores usando selección dinámica.
        
        Args:
            scores: Diccionario con scores de cada detector
            weights: Pesos base (no utilizados)
            
        Returns:
            Scores combinados
        """
        n_samples = len(list(scores.values())[0])
        combined_scores = np.zeros(n_samples)
        
        # Para cada instancia, seleccionar detectores dinámicamente
        for i in range(n_samples):
            if self.training_data is not None and i < len(self.training_data):
                instance_weights = self._select_detectors(self.training_data[i])
            else:
                # Usar pesos uniformes si no hay datos de entrenamiento
                instance_weights = {name: 1.0 for name in scores.keys()}
                total = sum(instance_weights.values())
                instance_weights = {name: w/total for name, w in instance_weights.items()}
            
            # Combinar scores para esta instancia
            instance_score = 0.0
            for name, detector_scores in scores.items():
                weight = instance_weights.get(name, 0.0)
                instance_score += weight * detector_scores[i]
            
            combined_scores[i] = instance_score
        
        return combined_scores


class AdvancedHybridEnsemble(HybridEnsembleDetector):
    """Ensemble híbrido avanzado con múltiples técnicas sofisticadas."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Inicializa el ensemble avanzado.
        
        Args:
            config: Configuración del ensemble
        """
        super().__init__(config)
        
        # Métodos de ensemble avanzados
        self.stacking_ensemble = None
        self.blending_ensemble = None
        self.confidence_ensemble = None
        self.dynamic_ensemble = None
        
        # Configuración avanzada
        advanced_config = config.get('advanced', {}) if config else {}
        self.use_stacking = advanced_config.get('use_stacking', True)
        self.use_blending = advanced_config.get('use_blending', False)
        self.use_confidence = advanced_config.get('use_confidence', True)
        self.use_dynamic = advanced_config.get('use_dynamic', False)
        
        # Meta-ensemble para combinar métodos
        self.meta_ensemble_weights = advanced_config.get('meta_weights', {
            'stacking': 0.4,
            'blending': 0.2,
            'confidence': 0.3,
            'dynamic': 0.1
        })
        
        self.logger.info("Ensemble híbrido avanzado inicializado")
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'AdvancedHybridEnsemble':
        """Entrena el ensemble avanzado.
        
        Args:
            X: Datos de entrenamiento
            y: Etiquetas (requeridas para métodos avanzados)
            
        Returns:
            Self para method chaining
        """
        # Entrenar ensemble base
        super().fit(X, y)
        
        if y is None:
            self.logger.warning("No se proporcionaron etiquetas, métodos avanzados deshabilitados")
            return self
        
        # Obtener scores de todos los detectores
        scores = self._compute_all_scores(X)
        
        # Entrenar métodos avanzados
        if self.use_stacking:
            self.stacking_ensemble = StackingEnsemble(
                meta_learner=self.config.get('advanced', {}).get('stacking_meta_learner', 'logistic')
            )
            self.stacking_ensemble.fit_meta_learner(scores, y)
            self.logger.info("Stacking ensemble entrenado")
        
        if self.use_blending:
            self.blending_ensemble = BlendingEnsemble(
                holdout_ratio=self.config.get('advanced', {}).get('blending_holdout', 0.2)
            )
            self.blending_ensemble.fit_meta_learner(scores, y)
            self.logger.info("Blending ensemble entrenado")
        
        if self.use_confidence:
            self.confidence_ensemble = ConfidenceWeightedEnsemble(
                confidence_method=self.config.get('advanced', {}).get('confidence_method', 'entropy')
            )
            self.logger.info("Confidence ensemble inicializado")
        
        if self.use_dynamic:
            self.dynamic_ensemble = DynamicEnsemble(
                k_neighbors=self.config.get('advanced', {}).get('dynamic_k_neighbors', 5)
            )
            self.dynamic_ensemble.fit_selector(X, scores, y)
            self.logger.info("Dynamic ensemble entrenado")
        
        return self
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Calcula scores usando ensemble avanzado.
        
        Args:
            X: Datos de entrada
            
        Returns:
            Scores combinados avanzados
        """
        if not self.is_fitted:
            raise ValueError("El ensemble no ha sido entrenado")
        
        # Obtener scores base
        scores = self._compute_all_scores(X)
        
        if not scores:
            raise ValueError("No hay detectores entrenados disponibles")
        
        # Combinar usando métodos avanzados
        ensemble_scores = []
        ensemble_weights = []
        
        # Stacking
        if self.stacking_ensemble and self.stacking_ensemble.is_fitted:
            stacking_scores = self.stacking_ensemble.combine_scores(scores)
            ensemble_scores.append(stacking_scores)
            ensemble_weights.append(self.meta_ensemble_weights.get('stacking', 0.4))
        
        # Blending
        if self.blending_ensemble and self.blending_ensemble.is_fitted:
            blending_scores = self.blending_ensemble.combine_scores(scores)
            ensemble_scores.append(blending_scores)
            ensemble_weights.append(self.meta_ensemble_weights.get('blending', 0.2))
        
        # Confidence-based
        if self.confidence_ensemble:
            confidence_scores = self.confidence_ensemble.combine_scores(scores, self.detector_weights)
            ensemble_scores.append(confidence_scores)
            ensemble_weights.append(self.meta_ensemble_weights.get('confidence', 0.3))
        
        # Dynamic
        if self.dynamic_ensemble:
            dynamic_scores = self.dynamic_ensemble.combine_scores(scores)
            ensemble_scores.append(dynamic_scores)
            ensemble_weights.append(self.meta_ensemble_weights.get('dynamic', 0.1))
        
        # Si no hay métodos avanzados, usar método base
        if not ensemble_scores:
            return super().decision_function(X)
        
        # Combinar scores de métodos avanzados
        final_scores = np.zeros(len(ensemble_scores[0]))
        total_weight = sum(ensemble_weights)
        
        for scores_array, weight in zip(ensemble_scores, ensemble_weights):
            final_scores += (weight / total_weight) * scores_array
        
        return final_scores
    
    def get_ensemble_summary(self) -> str:
        """Retorna un resumen del ensemble avanzado.
        
        Returns:
            String con el resumen del ensemble
        """
        summary = []
        summary.append("=== Advanced Hybrid Ensemble Detector Summary ===")
        summary.append(f"Base ensemble method: {self.ensemble_method.name}")
        summary.append(f"VAE detector: {'Yes' if self.vae_detector is not None else 'No'}")
        summary.append(f"Classical detectors: {len(self.classical_detectors)}")
        
        summary.append("\nAdvanced methods:")
        summary.append(f"  - Stacking: {'Enabled' if self.use_stacking else 'Disabled'}")
        summary.append(f"  - Blending: {'Enabled' if self.use_blending else 'Disabled'}")
        summary.append(f"  - Confidence-based: {'Enabled' if self.use_confidence else 'Disabled'}")
        summary.append(f"  - Dynamic selection: {'Enabled' if self.use_dynamic else 'Disabled'}")
        
        summary.append("\nMeta-ensemble weights:")
        for method, weight in self.meta_ensemble_weights.items():
            summary.append(f"  - {method}: {weight:.3f}")
        
        summary.append(f"\nFitted: {self.is_fitted}")
        
        return "\n".join(summary)