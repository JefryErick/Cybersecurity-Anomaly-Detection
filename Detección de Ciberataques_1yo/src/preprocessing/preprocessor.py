"""Módulo de preprocesamiento de datos para detección de ciberataques.

Este módulo implementa las técnicas de preprocesamiento necesarias para
preparar los datos de CICIDS2017 y UNSW-NB15 para el entrenamiento de modelos.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional, Union, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
import time
import joblib
from pathlib import Path

from ..utils.logger import get_logger, log_data_processing
from ..utils.config import get_config


class DataPreprocessor:
    """Preprocesador de datos para datasets de ciberseguridad."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Inicializa el preprocesador.
        
        Args:
            config: Configuración de preprocesamiento. Si es None, usa la configuración por defecto
        """
        self.logger = get_logger("preprocessor")
        
        # Cargar configuración
        if config is None:
            config = get_config('preprocessing', {})
        
        self.config = config
        
        # Parámetros de configuración
        self.test_size = config.get('test_size', 0.2)
        self.validation_size = config.get('validation_size', 0.1)
        self.random_state = config.get('random_state', 42)
        self.stratify = config.get('stratify', True)
        self.normalize = config.get('normalize', True)
        self.encoding_method = config.get('encoding_method', 'label')
        self.handle_missing = config.get('handle_missing', 'drop')
        self.outlier_detection = config.get('outlier_detection', True)
        self.outlier_threshold = config.get('outlier_threshold', 3.0)
        
        # Objetos de transformación
        self.scaler = None
        self.label_encoders = {}
        self.imputer = None
        self.feature_selector = None
        
        # Información sobre los datos
        self.feature_names = None
        self.categorical_features = None
        self.numerical_features = None
        
    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """Ajusta el preprocesador y transforma los datos.
        
        Args:
            X: Características
            y: Etiquetas
            
        Returns:
            Tupla con (X_transformado, y_transformado)
        """
        start_time = time.time()
        self.logger.info("Iniciando preprocesamiento de datos")
        
        # Guardar nombres de características
        self.feature_names = X.columns.tolist()
        
        # Identificar tipos de características
        self._identify_feature_types(X)
        
        # Manejar valores faltantes
        X_clean = self._handle_missing_values(X)
        
        # Codificar características categóricas
        X_encoded = self._encode_categorical_features(X_clean)
        
        # Detectar y manejar outliers
        if self.outlier_detection:
            X_no_outliers, y_no_outliers = self._handle_outliers(X_encoded, y)
        else:
            X_no_outliers, y_no_outliers = X_encoded, y
        
        # Normalizar características numéricas
        if self.normalize:
            X_normalized = self._normalize_features(X_no_outliers)
        else:
            X_normalized = X_no_outliers
        
        # Selección de características
        X_selected = self._select_features(X_normalized, y_no_outliers)
        
        processing_time = time.time() - start_time
        
        self.logger.info(
            f"Preprocesamiento completado: {X_selected.shape[0]} filas, "
            f"{X_selected.shape[1]} características"
        )
        
        log_data_processing(
            "preprocess", "training_data", X_selected.shape, processing_time
        )
        
        return X_selected, y_no_outliers.values
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transforma nuevos datos usando los transformadores ajustados.
        
        Args:
            X: Características a transformar
            
        Returns:
            Datos transformados
        """
        if self.scaler is None:
            raise ValueError("El preprocesador no ha sido ajustado. Llame a fit_transform primero.")
        
        start_time = time.time()
        
        # Asegurar que las columnas coincidan
        X_aligned = self._align_features(X)
        
        # Manejar valores faltantes
        X_clean = self._handle_missing_values(X_aligned, fit=False)
        
        # Codificar características categóricas
        X_encoded = self._encode_categorical_features(X_clean, fit=False)
        
        # Normalizar
        if self.normalize:
            X_normalized = self._normalize_features(X_encoded, fit=False)
        else:
            X_normalized = X_encoded
        
        # Seleccionar características
        X_selected = self._select_features(X_normalized, fit=False)
        
        processing_time = time.time() - start_time
        
        log_data_processing(
            "transform", "new_data", X_selected.shape, processing_time
        )
        
        return X_selected
    
    def _identify_feature_types(self, X: pd.DataFrame) -> None:
        """Identifica tipos de características (categóricas vs numéricas)."""
        self.categorical_features = []
        self.numerical_features = []
        
        for col in X.columns:
            if X[col].dtype == 'object' or X[col].dtype.name == 'category':
                self.categorical_features.append(col)
            else:
                # Verificar si es realmente categórica (pocos valores únicos)
                unique_values = X[col].nunique()
                if unique_values <= 10 and X[col].dtype in ['int64', 'int32']:
                    self.categorical_features.append(col)
                else:
                    self.numerical_features.append(col)
        
        self.logger.info(
            f"Identificadas {len(self.categorical_features)} características categóricas "
            f"y {len(self.numerical_features)} numéricas"
        )
    
    def _handle_missing_values(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Maneja valores faltantes."""
        if X.isnull().sum().sum() == 0:
            return X
        
        self.logger.info(f"Manejando {X.isnull().sum().sum()} valores faltantes")
        
        if self.handle_missing == 'drop':
            return X.dropna()
        
        elif self.handle_missing == 'impute':
            if fit:
                # Imputar numéricas con mediana, categóricas con moda
                self.imputer = {
                    'numerical': SimpleImputer(strategy='median'),
                    'categorical': SimpleImputer(strategy='most_frequent')
                }
                
                if self.numerical_features:
                    X[self.numerical_features] = self.imputer['numerical'].fit_transform(
                        X[self.numerical_features]
                    )
                
                if self.categorical_features:
                    X[self.categorical_features] = self.imputer['categorical'].fit_transform(
                        X[self.categorical_features]
                    )
            else:
                if self.numerical_features:
                    X[self.numerical_features] = self.imputer['numerical'].transform(
                        X[self.numerical_features]
                    )
                
                if self.categorical_features:
                    X[self.categorical_features] = self.imputer['categorical'].transform(
                        X[self.categorical_features]
                    )
            
            return X
        
        elif self.handle_missing == 'forward_fill':
            return X.fillna(method='ffill').fillna(method='bfill')
        
        else:
            return X
    
    def _encode_categorical_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Codifica características categóricas."""
        if not self.categorical_features:
            return X
        
        X_encoded = X.copy()
        
        for col in self.categorical_features:
            if fit:
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    # Manejar valores no vistos durante el entrenamiento
                    le = self.label_encoders[col]
                    unique_values = set(le.classes_)
                    X_encoded[col] = X_encoded[col].astype(str)
                    
                    # Reemplazar valores no vistos con el más frecuente
                    mask = ~X_encoded[col].isin(unique_values)
                    if mask.any():
                        most_frequent = le.classes_[0]  # Primer valor como por defecto
                        X_encoded.loc[mask, col] = most_frequent
                    
                    X_encoded[col] = le.transform(X_encoded[col])
        
        return X_encoded
    
    def _handle_outliers(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Detecta y maneja outliers usando Z-score."""
        if not self.numerical_features:
            return X, y
        
        X_numeric = X[self.numerical_features]
        
        # Calcular Z-scores
        z_scores = np.abs((X_numeric - X_numeric.mean()) / X_numeric.std())
        
        # Identificar outliers
        outlier_mask = (z_scores > self.outlier_threshold).any(axis=1)
        outliers_count = outlier_mask.sum()
        
        if outliers_count > 0:
            self.logger.info(f"Detectados {outliers_count} outliers, removiendo...")
            
            # Remover outliers
            X_clean = X[~outlier_mask]
            y_clean = y[~outlier_mask]
            
            return X_clean, y_clean
        
        return X, y
    
    def _normalize_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """Normaliza características numéricas."""
        if fit:
            # Usar RobustScaler para ser menos sensible a outliers
            self.scaler = RobustScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def _select_features(self, X: Union[pd.DataFrame, np.ndarray], 
                        y: Optional[pd.Series] = None, fit: bool = True) -> np.ndarray:
        """Selecciona características más relevantes."""
        if fit and y is not None:
            # Remover características con varianza muy baja
            variance_selector = VarianceThreshold(threshold=0.01)
            X_variance = variance_selector.fit_transform(X)
            
            # Seleccionar las mejores características usando ANOVA F-test
            k_best = min(50, X_variance.shape[1])  # Máximo 50 características
            self.feature_selector = {
                'variance': variance_selector,
                'k_best': SelectKBest(score_func=f_classif, k=k_best)
            }
            
            X_selected = self.feature_selector['k_best'].fit_transform(X_variance, y)
            
            self.logger.info(
                f"Selección de características: {X.shape[1]} -> {X_selected.shape[1]}"
            )
            
            return X_selected
        
        elif not fit and self.feature_selector is not None:
            X_variance = self.feature_selector['variance'].transform(X)
            X_selected = self.feature_selector['k_best'].transform(X_variance)
            return X_selected
        
        else:
            return X if isinstance(X, np.ndarray) else X.values
    
    def _align_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Alinea las características con las del entrenamiento."""
        if self.feature_names is None:
            return X
        
        # Agregar columnas faltantes con ceros
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        
        # Remover columnas extra
        X_aligned = X[self.feature_names]
        
        return X_aligned
    
    def split_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, ...]:
        """Divide los datos en conjuntos de entrenamiento, validación y prueba.
        
        Args:
            X: Características
            y: Etiquetas
            
        Returns:
            Tupla con (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Primera división: train+val vs test
        stratify_y = y if self.stratify else None
        
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=stratify_y
        )
        
        # Segunda división: train vs val
        val_size_adjusted = self.validation_size / (1 - self.test_size)
        stratify_y_temp = y_temp if self.stratify else None
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=self.random_state, stratify=stratify_y_temp
        )
        
        self.logger.info(
            f"División de datos - Train: {X_train.shape[0]}, "
            f"Val: {X_val.shape[0]}, Test: {X_test.shape[0]}"
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_preprocessor(self, filepath: Union[str, Path]) -> None:
        """Guarda el preprocesador entrenado.
        
        Args:
            filepath: Ruta donde guardar el preprocesador
        """
        preprocessor_data = {
            'config': self.config,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'imputer': self.imputer,
            'feature_selector': self.feature_selector,
            'feature_names': self.feature_names,
            'categorical_features': self.categorical_features,
            'numerical_features': self.numerical_features
        }
        
        joblib.dump(preprocessor_data, filepath)
        self.logger.info(f"Preprocesador guardado en: {filepath}")
    
    @classmethod
    def load_preprocessor(cls, filepath: Union[str, Path]) -> 'DataPreprocessor':
        """Carga un preprocesador previamente entrenado.
        
        Args:
            filepath: Ruta del preprocesador guardado
            
        Returns:
            Instancia del preprocesador cargado
        """
        preprocessor_data = joblib.load(filepath)
        
        preprocessor = cls(config=preprocessor_data['config'])
        preprocessor.scaler = preprocessor_data['scaler']
        preprocessor.label_encoders = preprocessor_data['label_encoders']
        preprocessor.imputer = preprocessor_data['imputer']
        preprocessor.feature_selector = preprocessor_data['feature_selector']
        preprocessor.feature_names = preprocessor_data['feature_names']
        preprocessor.categorical_features = preprocessor_data['categorical_features']
        preprocessor.numerical_features = preprocessor_data['numerical_features']
        
        return preprocessor
    
    def get_feature_importance_names(self) -> List[str]:
        """Retorna los nombres de las características seleccionadas.
        
        Returns:
            Lista de nombres de características
        """
        if (self.feature_selector is None or 
            self.feature_names is None or 
            'k_best' not in self.feature_selector):
            return []
        
        # Obtener índices de características seleccionadas
        variance_mask = self.feature_selector['variance'].get_support()
        k_best_mask = self.feature_selector['k_best'].get_support()
        
        # Aplicar máscaras secuencialmente
        selected_features = []
        variance_idx = 0
        
        for i, feature_name in enumerate(self.feature_names):
            if variance_mask[i]:
                if k_best_mask[variance_idx]:
                    selected_features.append(feature_name)
                variance_idx += 1
        
        return selected_features