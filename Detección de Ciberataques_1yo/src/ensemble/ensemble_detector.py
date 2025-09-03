"""Sistema de ensemble para combinar múltiples detectores de anomalías.

Este módulo implementa diferentes estrategias de ensemble para combinar
los resultados del VAE con los algoritmos clásicos de detección.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple, Union
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from sklearn.preprocessing import MinMaxScaler
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from ..models.vae import CyberVAE
from ..models.classical_models import BaseAnomalyDetector
from ..utils.logger import get_logger, log_model_training
from ..utils.config import get_config


class EnsembleMethod:
    """Clase base para métodos de ensemble."""
    
    def __init__(self, name: str):
        self.name = name
    
    def combine_scores(self, scores: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Combina scores de múltiples detectores.
        
        Args:
            scores: Diccionario con scores de cada detector
            weights: Pesos para cada detector
            
        Returns:
            Scores combinados
        """
        raise NotImplementedError("Subclases deben implementar combine_scores()")


class VotingEnsemble(EnsembleMethod):
    """Ensemble basado en votación mayoritaria."""
    
    def __init__(self, threshold_percentile: float = 90):
        """Inicializa el ensemble de votación.
        
        Args:
            threshold_percentile: Percentil para determinar umbral de anomalía
        """
        super().__init__("VotingEnsemble")
        self.threshold_percentile = threshold_percentile
    
    def combine_scores(self, scores: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Combina scores usando votación mayoritaria.
        
        Args:
            scores: Diccionario con scores de cada detector
            weights: Pesos para cada detector (no utilizados en votación simple)
            
        Returns:
            Scores combinados (proporción de detectores que consideran anomalía)
        """
        # Convertir scores a predicciones binarias
        binary_predictions = {}
        
        for detector_name, detector_scores in scores.items():
            threshold = np.percentile(detector_scores, self.threshold_percentile)
            binary_predictions[detector_name] = (detector_scores > threshold).astype(int)
        
        # Combinar votaciones
        votes_matrix = np.column_stack(list(binary_predictions.values()))
        
        # Aplicar pesos si se proporcionan
        if weights is not None:
            weight_vector = np.array([weights.get(name, 1.0) for name in binary_predictions.keys()])
            weighted_votes = votes_matrix * weight_vector
            combined_scores = np.sum(weighted_votes, axis=1) / np.sum(weight_vector)
        else:
            combined_scores = np.mean(votes_matrix, axis=1)
        
        return combined_scores


class WeightedAverageEnsemble(EnsembleMethod):
    """Ensemble basado en promedio ponderado de scores."""
    
    def __init__(self, normalize_scores: bool = True):
        """Inicializa el ensemble de promedio ponderado.
        
        Args:
            normalize_scores: Si normalizar scores antes de combinar
        """
        super().__init__("WeightedAverageEnsemble")
        self.normalize_scores = normalize_scores
        self.scalers = {}
    
    def combine_scores(self, scores: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Combina scores usando promedio ponderado.
        
        Args:
            scores: Diccionario con scores de cada detector
            weights: Pesos para cada detector
            
        Returns:
            Scores combinados
        """
        # Normalizar scores si es necesario
        normalized_scores = {}
        
        for detector_name, detector_scores in scores.items():
            if self.normalize_scores:
                if detector_name not in self.scalers:
                    self.scalers[detector_name] = MinMaxScaler()
                    normalized_scores[detector_name] = self.scalers[detector_name].fit_transform(
                        detector_scores.reshape(-1, 1)
                    ).flatten()
                else:
                    normalized_scores[detector_name] = self.scalers[detector_name].transform(
                        detector_scores.reshape(-1, 1)
                    ).flatten()
            else:
                normalized_scores[detector_name] = detector_scores
        
        # Aplicar pesos
        if weights is None:
            weights = {name: 1.0 for name in normalized_scores.keys()}
        
        # Combinar scores
        weighted_scores = np.zeros(len(list(normalized_scores.values())[0]))
        total_weight = 0
        
        for detector_name, detector_scores in normalized_scores.items():
            weight = weights.get(detector_name, 1.0)
            weighted_scores += weight * detector_scores
            total_weight += weight
        
        return weighted_scores / total_weight


class RankBasedEnsemble(EnsembleMethod):
    """Ensemble basado en ranking de scores."""
    
    def __init__(self):
        super().__init__("RankBasedEnsemble")
    
    def combine_scores(self, scores: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Combina scores usando ranking.
        
        Args:
            scores: Diccionario con scores de cada detector
            weights: Pesos para cada detector
            
        Returns:
            Scores combinados basados en ranking
        """
        # Convertir scores a rankings
        ranked_scores = {}
        
        for detector_name, detector_scores in scores.items():
            # Ranking (mayor score = mayor ranking)
            ranked_scores[detector_name] = np.argsort(np.argsort(detector_scores))
        
        # Aplicar pesos
        if weights is None:
            weights = {name: 1.0 for name in ranked_scores.keys()}
        
        # Combinar rankings
        combined_ranks = np.zeros(len(list(ranked_scores.values())[0]))
        total_weight = 0
        
        for detector_name, detector_ranks in ranked_scores.items():
            weight = weights.get(detector_name, 1.0)
            combined_ranks += weight * detector_ranks
            total_weight += weight
        
        return combined_ranks / total_weight


class AdaptiveEnsemble(EnsembleMethod):
    """Ensemble adaptativo que ajusta pesos basado en rendimiento."""
    
    def __init__(self, adaptation_method: str = 'auc'):
        """Inicializa el ensemble adaptativo.
        
        Args:
            adaptation_method: Método para adaptar pesos ('auc', 'precision_recall')
        """
        super().__init__("AdaptiveEnsemble")
        self.adaptation_method = adaptation_method
        self.detector_weights = {}
        self.is_adapted = False
    
    def adapt_weights(self, scores: Dict[str, np.ndarray], y_true: np.ndarray) -> Dict[str, float]:
        """Adapta pesos basado en el rendimiento de cada detector.
        
        Args:
            scores: Diccionario con scores de cada detector
            y_true: Etiquetas verdaderas (1 para anomalía, 0 para normal)
            
        Returns:
            Diccionario con pesos adaptados
        """
        weights = {}
        
        for detector_name, detector_scores in scores.items():
            if self.adaptation_method == 'auc':
                try:
                    weight = roc_auc_score(y_true, detector_scores)
                except ValueError:
                    weight = 0.5  # AUC por defecto si no se puede calcular
            
            elif self.adaptation_method == 'precision_recall':
                try:
                    precision, recall, _ = precision_recall_curve(y_true, detector_scores)
                    weight = auc(recall, precision)
                except ValueError:
                    weight = 0.5
            
            else:
                weight = 1.0
            
            weights[detector_name] = max(weight, 0.1)  # Peso mínimo
        
        # Normalizar pesos
        total_weight = sum(weights.values())
        weights = {name: w / total_weight for name, w in weights.items()}
        
        self.detector_weights = weights
        self.is_adapted = True
        
        return weights
    
    def combine_scores(self, scores: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Combina scores usando pesos adaptativos.
        
        Args:
            scores: Diccionario con scores de cada detector
            weights: Pesos externos (opcional, se usan los adaptativos si no se proporcionan)
            
        Returns:
            Scores combinados
        """
        # Usar pesos adaptativos si están disponibles
        if weights is None and self.is_adapted:
            weights = self.detector_weights
        elif weights is None:
            weights = {name: 1.0 for name in scores.keys()}
        
        # Combinar usando promedio ponderado
        ensemble = WeightedAverageEnsemble(normalize_scores=True)
        return ensemble.combine_scores(scores, weights)


class HybridEnsembleDetector:
    """Detector de ensemble híbrido que combina VAE con algoritmos clásicos."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Inicializa el detector de ensemble.
        
        Args:
            config: Configuración del ensemble
        """
        self.logger = get_logger("ensemble")
        
        if config is None:
            config = get_config('ensemble', {})
        
        self.config = config
        
        # Detectores
        self.vae_detector = None
        self.classical_detectors = {}
        
        # Método de ensemble
        ensemble_method = config.get('method', 'weighted_average')
        self.ensemble_method = self._create_ensemble_method(ensemble_method, config)
        
        # Estado
        self.is_fitted = False
        self.detector_weights = config.get('detector_weights', {})
        
        # Métricas
        self.training_metrics = {}
    
    def _create_ensemble_method(self, method_name: str, config: Dict[str, Any]) -> EnsembleMethod:
        """Crea el método de ensemble especificado.
        
        Args:
            method_name: Nombre del método
            config: Configuración
            
        Returns:
            Instancia del método de ensemble
        """
        if method_name == 'voting':
            threshold_percentile = config.get('voting_threshold_percentile', 90)
            return VotingEnsemble(threshold_percentile)
        
        elif method_name == 'weighted_average':
            normalize_scores = config.get('normalize_scores', True)
            return WeightedAverageEnsemble(normalize_scores)
        
        elif method_name == 'rank_based':
            return RankBasedEnsemble()
        
        elif method_name == 'adaptive':
            adaptation_method = config.get('adaptation_method', 'auc')
            return AdaptiveEnsemble(adaptation_method)
        
        else:
            raise ValueError(f"Método de ensemble no soportado: {method_name}")
    
    def add_vae_detector(self, vae_detector: CyberVAE) -> None:
        """Añade un detector VAE al ensemble.
        
        Args:
            vae_detector: Instancia del detector VAE
        """
        self.vae_detector = vae_detector
        self.logger.info("Detector VAE añadido al ensemble")
    
    def add_classical_detector(self, name: str, detector: BaseAnomalyDetector) -> None:
        """Añade un detector clásico al ensemble.
        
        Args:
            name: Nombre del detector
            detector: Instancia del detector
        """
        self.classical_detectors[name] = detector
        self.logger.info(f"Detector clásico '{name}' añadido al ensemble")
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'HybridEnsembleDetector':
        """Entrena todos los detectores del ensemble.
        
        Args:
            X: Datos de entrenamiento
            y: Etiquetas (opcional, para ensemble adaptativo)
            
        Returns:
            Self para method chaining
        """
        self.logger.info(f"Entrenando ensemble con {len(self.classical_detectors)} detectores clásicos")
        
        # Entrenar detectores clásicos
        for name, detector in self.classical_detectors.items():
            self.logger.info(f"Entrenando detector: {name}")
            detector.fit(X)
        
        # El VAE debe ser entrenado externamente
        if self.vae_detector is not None and not self.vae_detector.is_trained:
            self.logger.warning("El detector VAE no está entrenado")
        
        # Adaptar pesos si es ensemble adaptativo y hay etiquetas
        if isinstance(self.ensemble_method, AdaptiveEnsemble) and y is not None:
            scores = self._compute_all_scores(X)
            self.ensemble_method.adapt_weights(scores, y)
            self.logger.info("Pesos adaptativos calculados")
        
        self.is_fitted = True
        self.logger.info("Entrenamiento del ensemble completado")
        
        return self
    
    def _compute_all_scores(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Calcula scores de todos los detectores.
        
        Args:
            X: Datos de entrada
            
        Returns:
            Diccionario con scores de cada detector
        """
        scores = {}
        
        # Scores del VAE
        if self.vae_detector is not None and self.vae_detector.is_trained:
            scores['vae'] = self.vae_detector.compute_anomaly_scores(X)
        
        # Scores de detectores clásicos
        for name, detector in self.classical_detectors.items():
            if detector.is_fitted:
                scores[name] = detector.decision_function(X)
        
        return scores
    
    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predice anomalías usando el ensemble.
        
        Args:
            X: Datos de entrada
            threshold: Umbral para clasificación (si None, usa percentil 90)
            
        Returns:
            Predicciones binarias (1 para anomalía, 0 para normal)
        """
        if not self.is_fitted:
            raise ValueError("El ensemble no ha sido entrenado")
        
        # Calcular scores combinados
        combined_scores = self.decision_function(X)
        
        # Determinar umbral
        if threshold is None:
            threshold = np.percentile(combined_scores, 90)
        
        # Clasificar
        predictions = (combined_scores > threshold).astype(int)
        
        return predictions
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Calcula scores de anomalía combinados.
        
        Args:
            X: Datos de entrada
            
        Returns:
            Scores de anomalía combinados
        """
        if not self.is_fitted:
            raise ValueError("El ensemble no ha sido entrenado")
        
        # Obtener scores de todos los detectores
        scores = self._compute_all_scores(X)
        
        if not scores:
            raise ValueError("No hay detectores entrenados disponibles")
        
        # Combinar scores
        combined_scores = self.ensemble_method.combine_scores(scores, self.detector_weights)
        
        return combined_scores
    
    def get_individual_scores(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Obtiene scores individuales de cada detector.
        
        Args:
            X: Datos de entrada
            
        Returns:
            Diccionario con scores de cada detector
        """
        if not self.is_fitted:
            raise ValueError("El ensemble no ha sido entrenado")
        
        return self._compute_all_scores(X)
    
    def evaluate_detectors(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Evalúa el rendimiento de cada detector individualmente.
        
        Args:
            X: Datos de entrada
            y: Etiquetas verdaderas
            
        Returns:
            Diccionario con métricas de cada detector
        """
        scores = self._compute_all_scores(X)
        results = {}
        
        for detector_name, detector_scores in scores.items():
            try:
                auc_score = roc_auc_score(y, detector_scores)
                precision, recall, _ = precision_recall_curve(y, detector_scores)
                pr_auc = auc(recall, precision)
                
                results[detector_name] = {
                    'roc_auc': float(auc_score),
                    'pr_auc': float(pr_auc)
                }
            except ValueError as e:
                self.logger.warning(f"No se pudo evaluar {detector_name}: {e}")
                results[detector_name] = {
                    'roc_auc': 0.0,
                    'pr_auc': 0.0
                }
        
        return results
    
    def save_ensemble(self, filepath: str) -> None:
        """Guarda el ensemble completo.
        
        Args:
            filepath: Ruta donde guardar el ensemble
        """
        if not self.is_fitted:
            raise ValueError("El ensemble no ha sido entrenado")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        # Guardar VAE
        if self.vae_detector is not None:
            self.vae_detector.save_model(f"{filepath}_vae")
        
        # Guardar detectores clásicos
        for name, detector in self.classical_detectors.items():
            detector.save_model(f"{filepath}_classical_{name}")
        
        # Guardar configuración del ensemble
        ensemble_data = {
            'config': self.config,
            'detector_weights': self.detector_weights,
            'ensemble_method_name': self.ensemble_method.name,
            'is_fitted': self.is_fitted,
            'classical_detector_names': list(self.classical_detectors.keys()),
            'has_vae': self.vae_detector is not None
        }
        
        joblib.dump(ensemble_data, f"{filepath}_ensemble_config.pkl")
        
        self.logger.info(f"Ensemble guardado en: {filepath}")
    
    @classmethod
    def load_ensemble(cls, filepath: str) -> 'HybridEnsembleDetector':
        """Carga un ensemble previamente guardado.
        
        Args:
            filepath: Ruta del ensemble guardado
            
        Returns:
            Instancia del ensemble cargado
        """
        # Cargar configuración
        ensemble_data = joblib.load(f"{filepath}_ensemble_config.pkl")
        
        # Crear instancia
        ensemble = cls(config=ensemble_data['config'])
        ensemble.detector_weights = ensemble_data['detector_weights']
        ensemble.is_fitted = ensemble_data['is_fitted']
        
        # Cargar VAE si existe
        if ensemble_data['has_vae']:
            ensemble.vae_detector = CyberVAE.load_model(f"{filepath}_vae")
        
        # Cargar detectores clásicos
        for name in ensemble_data['classical_detector_names']:
            detector = BaseAnomalyDetector.load_model(f"{filepath}_classical_{name}", name)
            ensemble.classical_detectors[name] = detector
        
        return ensemble
    
    def get_ensemble_summary(self) -> str:
        """Retorna un resumen del ensemble.
        
        Returns:
            String con el resumen del ensemble
        """
        summary = []
        summary.append("=== Hybrid Ensemble Detector Summary ===")
        summary.append(f"Ensemble method: {self.ensemble_method.name}")
        summary.append(f"VAE detector: {'Yes' if self.vae_detector is not None else 'No'}")
        summary.append(f"Classical detectors: {len(self.classical_detectors)}")
        
        for name in self.classical_detectors.keys():
            weight = self.detector_weights.get(name, 1.0)
            summary.append(f"  - {name}: weight={weight:.3f}")
        
        if self.vae_detector is not None:
            vae_weight = self.detector_weights.get('vae', 1.0)
            summary.append(f"  - VAE: weight={vae_weight:.3f}")
        
        summary.append(f"Fitted: {self.is_fitted}")
        
        return "\n".join(summary)