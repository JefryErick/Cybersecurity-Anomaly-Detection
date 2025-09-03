"""Módulo de ingeniería de características avanzada para detección de ciberataques.

Este módulo implementa técnicas sofisticadas de selección y transformación de características
para mejorar el rendimiento de los modelos de detección de anomalías.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif, RFE, RFECV,
    VarianceThreshold, SelectFromModel
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LassoCV, ElasticNetCV
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, QuantileTransformer, PowerTransformer
)
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mutual_info_score
import warnings
from pathlib import Path

from ..utils.logger import get_logger
from ..utils.config import get_config


class AdvancedFeatureEngineer:
    """Ingeniero de características avanzado para ciberseguridad."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Inicializa el ingeniero de características.
        
        Args:
            config: Configuración del módulo
        """
        self.logger = get_logger("feature_engineer")
        
        if config is None:
            config = get_config('feature_engineering', {})
        
        self.config = config
        
        # Parámetros de configuración
        self.variance_threshold = config.get('variance_threshold', 0.01)
        self.correlation_threshold = config.get('correlation_threshold', 0.95)
        self.mutual_info_threshold = config.get('mutual_info_threshold', 0.1)
        self.n_components_pca = config.get('n_components_pca', 0.95)
        self.random_state = config.get('random_state', 42)
        
        # Almacenar transformadores ajustados
        self.fitted_transformers = {}
        self.feature_importance_scores = {}
        self.selected_features = {}
        self.feature_names = None
        
        self.logger.info("AdvancedFeatureEngineer inicializado")
    
    def analyze_feature_importance(self, X: np.ndarray, y: np.ndarray, 
                                 feature_names: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
        """Analiza la importancia de características usando múltiples métodos.
        
        Args:
            X: Matriz de características
            y: Vector de etiquetas
            feature_names: Nombres de las características
            
        Returns:
            Diccionario con scores de importancia por método
        """
        self.logger.info("Analizando importancia de características")
        
        if feature_names is not None:
            self.feature_names = feature_names
        else:
            self.feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        importance_scores = {}
        
        # 1. Random Forest Feature Importance
        try:
            rf = RandomForestClassifier(
                n_estimators=100, 
                random_state=self.random_state,
                n_jobs=-1
            )
            rf.fit(X, y)
            importance_scores['random_forest'] = rf.feature_importances_
            self.logger.info("✓ Random Forest importance calculada")
        except Exception as e:
            self.logger.warning(f"Error en Random Forest importance: {e}")
        
        # 2. Extra Trees Feature Importance
        try:
            et = ExtraTreesClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            )
            et.fit(X, y)
            importance_scores['extra_trees'] = et.feature_importances_
            self.logger.info("✓ Extra Trees importance calculada")
        except Exception as e:
            self.logger.warning(f"Error en Extra Trees importance: {e}")
        
        # 3. Mutual Information
        try:
            mi_scores = mutual_info_classif(
                X, y, 
                random_state=self.random_state,
                n_neighbors=5
            )
            importance_scores['mutual_info'] = mi_scores
            self.logger.info("✓ Mutual Information calculada")
        except Exception as e:
            self.logger.warning(f"Error en Mutual Information: {e}")
        
        # 4. F-score (ANOVA)
        try:
            f_scores, _ = f_classif(X, y)
            # Normalizar F-scores
            f_scores_norm = f_scores / np.max(f_scores)
            importance_scores['f_score'] = f_scores_norm
            self.logger.info("✓ F-score calculado")
        except Exception as e:
            self.logger.warning(f"Error en F-score: {e}")
        
        # 5. Lasso Feature Selection
        try:
            lasso = LassoCV(
                cv=5, 
                random_state=self.random_state,
                max_iter=1000
            )
            lasso.fit(X, y)
            lasso_importance = np.abs(lasso.coef_)
            importance_scores['lasso'] = lasso_importance
            self.logger.info("✓ Lasso importance calculada")
        except Exception as e:
            self.logger.warning(f"Error en Lasso importance: {e}")
        
        # Guardar scores
        self.feature_importance_scores = importance_scores
        
        # Crear ranking combinado
        combined_scores = self._combine_importance_scores(importance_scores)
        importance_scores['combined'] = combined_scores
        
        self.logger.info(f"Análisis de importancia completado para {len(self.feature_names)} características")
        
        return importance_scores
    
    def _combine_importance_scores(self, scores_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """Combina múltiples scores de importancia.
        
        Args:
            scores_dict: Diccionario con scores por método
            
        Returns:
            Scores combinados normalizados
        """
        # Normalizar cada score a [0, 1]
        normalized_scores = []
        weights = {
            'random_forest': 0.25,
            'extra_trees': 0.25,
            'mutual_info': 0.2,
            'f_score': 0.15,
            'lasso': 0.15
        }
        
        for method, scores in scores_dict.items():
            if method in weights:
                # Normalizar scores
                if np.max(scores) > 0:
                    norm_scores = scores / np.max(scores)
                else:
                    norm_scores = scores
                
                weighted_scores = weights[method] * norm_scores
                normalized_scores.append(weighted_scores)
        
        if normalized_scores:
            combined = np.sum(normalized_scores, axis=0)
            return combined / np.max(combined) if np.max(combined) > 0 else combined
        else:
            return np.zeros(len(self.feature_names))
    
    def select_features(self, X: np.ndarray, y: np.ndarray, 
                       method: str = 'combined', 
                       n_features: Optional[int] = None,
                       threshold: Optional[float] = None) -> Tuple[np.ndarray, List[int]]:
        """Selecciona las mejores características.
        
        Args:
            X: Matriz de características
            y: Vector de etiquetas
            method: Método de selección
            n_features: Número de características a seleccionar
            threshold: Umbral de importancia
            
        Returns:
            Tupla (X_selected, indices_selected)
        """
        self.logger.info(f"Seleccionando características usando método: {method}")
        
        if method == 'variance':
            return self._select_by_variance(X, threshold or self.variance_threshold)
        elif method == 'correlation':
            return self._select_by_correlation(X, threshold or self.correlation_threshold)
        elif method == 'mutual_info':
            return self._select_by_mutual_info(X, y, n_features or int(X.shape[1] * 0.8))
        elif method == 'rfe':
            return self._select_by_rfe(X, y, n_features or int(X.shape[1] * 0.8))
        elif method == 'combined':
            return self._select_by_combined_importance(X, y, n_features, threshold)
        else:
            raise ValueError(f"Método de selección no soportado: {method}")
    
    def _select_by_variance(self, X: np.ndarray, threshold: float) -> Tuple[np.ndarray, List[int]]:
        """Selecciona características por varianza."""
        selector = VarianceThreshold(threshold=threshold)
        X_selected = selector.fit_transform(X)
        selected_indices = list(np.where(selector.get_support())[0])
        
        self.fitted_transformers['variance_selector'] = selector
        self.selected_features['variance'] = selected_indices
        
        self.logger.info(f"Seleccionadas {len(selected_indices)} características por varianza")
        return X_selected, selected_indices
    
    def _select_by_correlation(self, X: np.ndarray, threshold: float) -> Tuple[np.ndarray, List[int]]:
        """Selecciona características eliminando alta correlación."""
        # Calcular matriz de correlación
        df = pd.DataFrame(X)
        corr_matrix = df.corr().abs()
        
        # Encontrar pares altamente correlacionados
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Encontrar características a eliminar
        to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > threshold)]
        selected_indices = [i for i in range(X.shape[1]) if i not in to_drop]
        
        X_selected = X[:, selected_indices]
        
        self.selected_features['correlation'] = selected_indices
        
        self.logger.info(f"Eliminadas {len(to_drop)} características por alta correlación")
        return X_selected, selected_indices
    
    def _select_by_mutual_info(self, X: np.ndarray, y: np.ndarray, 
                              n_features: int) -> Tuple[np.ndarray, List[int]]:
        """Selecciona características por información mutua."""
        selector = SelectKBest(score_func=mutual_info_classif, k=n_features)
        X_selected = selector.fit_transform(X, y)
        selected_indices = list(np.where(selector.get_support())[0])
        
        self.fitted_transformers['mutual_info_selector'] = selector
        self.selected_features['mutual_info'] = selected_indices
        
        self.logger.info(f"Seleccionadas {len(selected_indices)} características por información mutua")
        return X_selected, selected_indices
    
    def _select_by_rfe(self, X: np.ndarray, y: np.ndarray, 
                      n_features: int) -> Tuple[np.ndarray, List[int]]:
        """Selecciona características por eliminación recursiva."""
        estimator = RandomForestClassifier(
            n_estimators=50, 
            random_state=self.random_state
        )
        
        selector = RFE(estimator=estimator, n_features_to_select=n_features)
        X_selected = selector.fit_transform(X, y)
        selected_indices = list(np.where(selector.get_support())[0])
        
        self.fitted_transformers['rfe_selector'] = selector
        self.selected_features['rfe'] = selected_indices
        
        self.logger.info(f"Seleccionadas {len(selected_indices)} características por RFE")
        return X_selected, selected_indices
    
    def _select_by_combined_importance(self, X: np.ndarray, y: np.ndarray,
                                     n_features: Optional[int] = None,
                                     threshold: Optional[float] = None) -> Tuple[np.ndarray, List[int]]:
        """Selecciona características usando importancia combinada."""
        # Asegurar que tenemos scores de importancia
        if 'combined' not in self.feature_importance_scores:
            self.analyze_feature_importance(X, y)
        
        combined_scores = self.feature_importance_scores['combined']
        
        if threshold is not None:
            # Seleccionar por umbral
            selected_indices = list(np.where(combined_scores >= threshold)[0])
        elif n_features is not None:
            # Seleccionar top n características
            top_indices = np.argsort(combined_scores)[::-1][:n_features]
            selected_indices = list(top_indices)
        else:
            # Seleccionar top 80% por defecto
            n_features = int(X.shape[1] * 0.8)
            top_indices = np.argsort(combined_scores)[::-1][:n_features]
            selected_indices = list(top_indices)
        
        X_selected = X[:, selected_indices]
        
        self.selected_features['combined'] = selected_indices
        
        self.logger.info(f"Seleccionadas {len(selected_indices)} características por importancia combinada")
        return X_selected, selected_indices
    
    def transform_features(self, X: np.ndarray, method: str = 'robust') -> np.ndarray:
        """Aplica transformaciones a las características.
        
        Args:
            X: Matriz de características
            method: Método de transformación
            
        Returns:
            Características transformadas
        """
        self.logger.info(f"Aplicando transformación: {method}")
        
        if method == 'standard':
            return self._apply_standard_scaling(X)
        elif method == 'robust':
            return self._apply_robust_scaling(X)
        elif method == 'quantile':
            return self._apply_quantile_transform(X)
        elif method == 'power':
            return self._apply_power_transform(X)
        elif method == 'pca':
            return self._apply_pca(X)
        elif method == 'ica':
            return self._apply_ica(X)
        else:
            raise ValueError(f"Método de transformación no soportado: {method}")
    
    def _apply_standard_scaling(self, X: np.ndarray) -> np.ndarray:
        """Aplica escalado estándar."""
        if 'standard_scaler' not in self.fitted_transformers:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self.fitted_transformers['standard_scaler'] = scaler
        else:
            scaler = self.fitted_transformers['standard_scaler']
            X_scaled = scaler.transform(X)
        
        return X_scaled
    
    def _apply_robust_scaling(self, X: np.ndarray) -> np.ndarray:
        """Aplica escalado robusto."""
        if 'robust_scaler' not in self.fitted_transformers:
            scaler = RobustScaler()
            X_scaled = scaler.fit_transform(X)
            self.fitted_transformers['robust_scaler'] = scaler
        else:
            scaler = self.fitted_transformers['robust_scaler']
            X_scaled = scaler.transform(X)
        
        return X_scaled
    
    def _apply_quantile_transform(self, X: np.ndarray) -> np.ndarray:
        """Aplica transformación por cuantiles."""
        if 'quantile_transformer' not in self.fitted_transformers:
            transformer = QuantileTransformer(
                output_distribution='normal',
                random_state=self.random_state
            )
            X_transformed = transformer.fit_transform(X)
            self.fitted_transformers['quantile_transformer'] = transformer
        else:
            transformer = self.fitted_transformers['quantile_transformer']
            X_transformed = transformer.transform(X)
        
        return X_transformed
    
    def _apply_power_transform(self, X: np.ndarray) -> np.ndarray:
        """Aplica transformación de potencia (Yeo-Johnson)."""
        if 'power_transformer' not in self.fitted_transformers:
            transformer = PowerTransformer(
                method='yeo-johnson',
                standardize=True
            )
            X_transformed = transformer.fit_transform(X)
            self.fitted_transformers['power_transformer'] = transformer
        else:
            transformer = self.fitted_transformers['power_transformer']
            X_transformed = transformer.transform(X)
        
        return X_transformed
    
    def _apply_pca(self, X: np.ndarray) -> np.ndarray:
        """Aplica PCA."""
        if 'pca' not in self.fitted_transformers:
            pca = PCA(
                n_components=self.n_components_pca,
                random_state=self.random_state
            )
            X_pca = pca.fit_transform(X)
            self.fitted_transformers['pca'] = pca
            
            self.logger.info(f"PCA: {X.shape[1]} -> {X_pca.shape[1]} componentes")
            self.logger.info(f"Varianza explicada: {pca.explained_variance_ratio_.sum():.3f}")
        else:
            pca = self.fitted_transformers['pca']
            X_pca = pca.transform(X)
        
        return X_pca
    
    def _apply_ica(self, X: np.ndarray) -> np.ndarray:
        """Aplica ICA."""
        n_components = min(X.shape[1], int(X.shape[1] * 0.9))
        
        if 'ica' not in self.fitted_transformers:
            ica = FastICA(
                n_components=n_components,
                random_state=self.random_state,
                max_iter=1000
            )
            X_ica = ica.fit_transform(X)
            self.fitted_transformers['ica'] = ica
            
            self.logger.info(f"ICA: {X.shape[1]} -> {X_ica.shape[1]} componentes")
        else:
            ica = self.fitted_transformers['ica']
            X_ica = ica.transform(X)
        
        return X_ica
    
    def get_feature_report(self) -> Dict[str, Any]:
        """Genera un reporte completo de las características.
        
        Returns:
            Diccionario con información detallada
        """
        report = {
            'feature_names': self.feature_names,
            'importance_scores': self.feature_importance_scores,
            'selected_features': self.selected_features,
            'fitted_transformers': list(self.fitted_transformers.keys()),
            'config': self.config
        }
        
        # Agregar estadísticas de importancia si están disponibles
        if 'combined' in self.feature_importance_scores:
            scores = self.feature_importance_scores['combined']
            report['importance_stats'] = {
                'mean': float(np.mean(scores)),
                'std': float(np.std(scores)),
                'min': float(np.min(scores)),
                'max': float(np.max(scores)),
                'top_10_features': [
                    {
                        'name': self.feature_names[i] if self.feature_names else f'feature_{i}',
                        'score': float(scores[i]),
                        'index': int(i)
                    }
                    for i in np.argsort(scores)[::-1][:10]
                ]
            }
        
        return report
    
    def save_feature_engineering(self, filepath: str) -> None:
        """Guarda el estado del ingeniero de características.
        
        Args:
            filepath: Ruta donde guardar
        """
        import pickle
        
        # Crear directorio si no existe
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        # Guardar estado completo
        state = {
            'config': self.config,
            'fitted_transformers': self.fitted_transformers,
            'feature_importance_scores': self.feature_importance_scores,
            'selected_features': self.selected_features,
            'feature_names': self.feature_names
        }
        
        with open(f"{filepath}_feature_engineer.pkl", 'wb') as f:
            pickle.dump(state, f)
        
        # Guardar reporte en JSON
        import json
        report = self.get_feature_report()
        
        with open(f"{filepath}_feature_report.json", 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        self.logger.info(f"Feature engineering guardado en: {filepath}")
    
    @classmethod
    def load_feature_engineering(cls, filepath: str) -> 'AdvancedFeatureEngineer':
        """Carga un ingeniero de características previamente guardado.
        
        Args:
            filepath: Ruta del archivo guardado
            
        Returns:
            Instancia cargada
        """
        import pickle
        
        with open(f"{filepath}_feature_engineer.pkl", 'rb') as f:
            state = pickle.load(f)
        
        # Crear instancia
        engineer = cls(config=state['config'])
        
        # Restaurar estado
        engineer.fitted_transformers = state['fitted_transformers']
        engineer.feature_importance_scores = state['feature_importance_scores']
        engineer.selected_features = state['selected_features']
        engineer.feature_names = state['feature_names']
        
        return engineer