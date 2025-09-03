"""Módulo de preprocesamiento de datos para detección de ciberataques.

Este módulo contiene las clases y funciones necesarias para cargar,
limpiar y preparar los datasets CICIDS2017 y UNSW-NB15 para el
entrenamiento de modelos de detección de anomalías.

Clases principales:
- BaseDataLoader: Clase base para cargadores de datos
- CICIDS2017Loader: Cargador específico para CICIDS2017
- UNSWnb15Loader: Cargador específico para UNSW-NB15
- DataPreprocessor: Preprocesador completo de datos

Funciones de utilidad:
- create_data_loader: Factory para crear cargadores
- load_dataset_from_config: Carga datasets desde configuración
"""

from .data_loader import (
    BaseDataLoader,
    CICIDS2017Loader,
    UNSWnb15Loader,
    create_data_loader,
    load_dataset_from_config
)

from .preprocessor import DataPreprocessor

__all__ = [
    'BaseDataLoader',
    'CICIDS2017Loader', 
    'UNSWnb15Loader',
    'create_data_loader',
    'load_dataset_from_config',
    'DataPreprocessor'
]