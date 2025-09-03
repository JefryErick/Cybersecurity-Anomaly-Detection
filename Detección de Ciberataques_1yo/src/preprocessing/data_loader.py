"""Módulo de carga de datos para datasets de ciberseguridad.

Este módulo maneja la carga y preprocesamiento inicial de los datasets
CICIDS2017 y UNSW-NB15 para detección de ciberataques.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Union
import time
from abc import ABC, abstractmethod

from ..utils.logger import get_logger, log_data_processing
from ..utils.config import get_config


class BaseDataLoader(ABC):
    """Clase base abstracta para cargadores de datos."""
    
    def __init__(self, data_path: Union[str, Path]):
        """Inicializa el cargador de datos.
        
        Args:
            data_path: Ruta a los datos
        """
        self.data_path = Path(data_path)
        self.logger = get_logger(f"data_loader.{self.__class__.__name__}")
        self._data = None
        self._features = None
        self._labels = None
    
    @abstractmethod
    def load_data(self) -> pd.DataFrame:
        """Carga los datos desde el archivo o directorio.
        
        Returns:
            DataFrame con los datos cargados
        """
        pass
    
    @abstractmethod
    def get_feature_columns(self) -> List[str]:
        """Retorna la lista de columnas de características.
        
        Returns:
            Lista de nombres de columnas de características
        """
        pass
    
    @abstractmethod
    def get_label_column(self) -> str:
        """Retorna el nombre de la columna de etiquetas.
        
        Returns:
            Nombre de la columna de etiquetas
        """
        pass
    
    def get_data(self) -> pd.DataFrame:
        """Retorna los datos cargados.
        
        Returns:
            DataFrame con los datos
        """
        if self._data is None:
            self._data = self.load_data()
        return self._data
    
    def get_features_and_labels(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Retorna las características y etiquetas separadas.
        
        Returns:
            Tupla con (características, etiquetas)
        """
        if self._data is None:
            self._data = self.load_data()
        
        feature_cols = self.get_feature_columns()
        label_col = self.get_label_column()
        
        features = self._data[feature_cols]
        labels = self._data[label_col]
        
        return features, labels


class CICIDS2017Loader(BaseDataLoader):
    """Cargador de datos para el dataset CICIDS2017."""
    
    def __init__(self, data_path: Union[str, Path]):
        """Inicializa el cargador CICIDS2017.
        
        Args:
            data_path: Ruta al directorio con archivos CSV de CICIDS2017
        """
        super().__init__(data_path)
        self.dataset_name = "CICIDS2017"
        
        # Mapeo de etiquetas a valores binarios (0: normal, 1: ataque)
        self.label_mapping = {
            'BENIGN': 0,
            'DoS Hulk': 1,
            'PortScan': 1,
            'DDoS': 1,
            'DoS GoldenEye': 1,
            'FTP-Patator': 1,
            'SSH-Patator': 1,
            'DoS slowloris': 1,
            'DoS Slowhttptest': 1,
            'Bot': 1,
            'Web Attack – Brute Force': 1,
            'Web Attack – XSS': 1,
            'Web Attack – Sql Injection': 1,
            'Infiltration': 1,
            'Heartbleed': 1
        }
    
    def load_data(self) -> pd.DataFrame:
        """Carga todos los archivos CSV del dataset CICIDS2017.
        
        Returns:
            DataFrame consolidado con todos los datos
        """
        start_time = time.time()
        self.logger.info(f"Iniciando carga del dataset {self.dataset_name}")
        
        if not self.data_path.exists():
            raise FileNotFoundError(f"Directorio no encontrado: {self.data_path}")
        
        # Buscar todos los archivos CSV
        csv_files = list(self.data_path.glob("*.csv"))
        
        if not csv_files:
            raise FileNotFoundError(f"No se encontraron archivos CSV en {self.data_path}")
        
        self.logger.info(f"Encontrados {len(csv_files)} archivos CSV")
        
        # Cargar y concatenar todos los archivos
        dataframes = []
        
        for csv_file in csv_files:
            self.logger.info(f"Cargando archivo: {csv_file.name}")
            
            try:
                df = pd.read_csv(csv_file, low_memory=False)
                
                # Limpiar nombres de columnas (remover espacios)
                df.columns = df.columns.str.strip()
                
                # Verificar que existe la columna de etiquetas
                if 'Label' not in df.columns:
                    self.logger.warning(f"Columna 'Label' no encontrada en {csv_file.name}")
                    continue
                
                dataframes.append(df)
                self.logger.info(f"Cargado {csv_file.name}: {df.shape[0]} filas, {df.shape[1]} columnas")
                
            except Exception as e:
                self.logger.error(f"Error cargando {csv_file.name}: {e}")
                continue
        
        if not dataframes:
            raise ValueError("No se pudieron cargar datos válidos")
        
        # Concatenar todos los DataFrames
        combined_df = pd.concat(dataframes, ignore_index=True)
        
        # Mapear etiquetas a valores binarios
        combined_df['Label_Binary'] = combined_df['Label'].map(self.label_mapping)
        
        # Remover filas con etiquetas desconocidas
        unknown_labels = combined_df['Label_Binary'].isna().sum()
        if unknown_labels > 0:
            self.logger.warning(f"Removiendo {unknown_labels} filas con etiquetas desconocidas")
            combined_df = combined_df.dropna(subset=['Label_Binary'])
        
        processing_time = time.time() - start_time
        
        self.logger.info(
            f"Dataset {self.dataset_name} cargado exitosamente: "
            f"{combined_df.shape[0]} filas, {combined_df.shape[1]} columnas"
        )
        
        log_data_processing(
            "load", self.dataset_name, combined_df.shape, processing_time
        )
        
        return combined_df
    
    def get_feature_columns(self) -> List[str]:
        """Retorna las columnas de características para CICIDS2017.
        
        Returns:
            Lista de nombres de columnas de características
        """
        if self._data is None:
            self._data = self.load_data()
        
        # Excluir columnas de etiquetas y metadatos
        exclude_cols = ['Label', 'Label_Binary']
        feature_cols = [col for col in self._data.columns if col not in exclude_cols]
        
        return feature_cols
    
    def get_label_column(self) -> str:
        """Retorna el nombre de la columna de etiquetas binarias.
        
        Returns:
            Nombre de la columna de etiquetas
        """
        return 'Label_Binary'
    
    def get_attack_distribution(self) -> Dict[str, int]:
        """Retorna la distribución de tipos de ataques.
        
        Returns:
            Diccionario con el conteo de cada tipo de ataque
        """
        if self._data is None:
            self._data = self.load_data()
        
        return self._data['Label'].value_counts().to_dict()


class UNSWnb15Loader(BaseDataLoader):
    """Cargador de datos para el dataset UNSW-NB15."""
    
    def __init__(self, data_path: Union[str, Path]):
        """Inicializa el cargador UNSW-NB15.
        
        Args:
            data_path: Ruta al archivo CSV de UNSW-NB15
        """
        super().__init__(data_path)
        self.dataset_name = "UNSW-NB15"
    
    def load_data(self) -> pd.DataFrame:
        """Carga el dataset UNSW-NB15.
        
        Returns:
            DataFrame con los datos cargados
        """
        start_time = time.time()
        self.logger.info(f"Iniciando carga del dataset {self.dataset_name}")
        
        # Buscar archivo CSV principal
        if self.data_path.is_file() and self.data_path.suffix == '.csv':
            csv_file = self.data_path
        else:
            # Buscar archivos específicos de UNSW-NB15
            training_file = self.data_path / "UNSW_NB15_training-set.csv"
            testing_file = self.data_path / "UNSW_NB15_testing-set.csv"
            
            if training_file.exists():
                csv_file = training_file
            elif testing_file.exists():
                csv_file = testing_file
            else:
                # Buscar cualquier archivo CSV como fallback
                csv_files = list(self.data_path.glob("*.csv"))
                if not csv_files:
                    raise FileNotFoundError(f"No se encontraron archivos CSV en {self.data_path}")
                csv_file = csv_files[0]
        
        self.logger.info(f"Cargando archivo: {csv_file}")
        
        try:
            df = pd.read_csv(csv_file, low_memory=False)
            
            # Limpiar nombres de columnas
            df.columns = df.columns.str.strip()
            
            # Verificar columnas esperadas
            if 'label' not in df.columns and 'Label' not in df.columns:
                raise ValueError("Columna de etiquetas no encontrada")
            
            # Normalizar nombre de columna de etiquetas
            if 'label' in df.columns:
                df['Label'] = df['label']
            
            processing_time = time.time() - start_time
            
            self.logger.info(
                f"Dataset {self.dataset_name} cargado exitosamente: "
                f"{df.shape[0]} filas, {df.shape[1]} columnas"
            )
            
            log_data_processing(
                "load", self.dataset_name, df.shape, processing_time
            )
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error cargando {csv_file}: {e}")
            raise
    
    def get_feature_columns(self) -> List[str]:
        """Retorna las columnas de características para UNSW-NB15.
        
        Returns:
            Lista de nombres de columnas de características
        """
        if self._data is None:
            self._data = self.load_data()
        
        # Excluir columnas de etiquetas y metadatos
        exclude_cols = ['Label', 'label', 'attack_cat']
        feature_cols = [col for col in self._data.columns if col not in exclude_cols]
        
        return feature_cols
    
    def get_label_column(self) -> str:
        """Retorna el nombre de la columna de etiquetas.
        
        Returns:
            Nombre de la columna de etiquetas
        """
        return 'Label'
    
    def get_attack_distribution(self) -> Dict[str, int]:
        """Retorna la distribución de tipos de ataques.
        
        Returns:
            Diccionario con el conteo de cada tipo de ataque
        """
        if self._data is None:
            self._data = self.load_data()
        
        if 'attack_cat' in self._data.columns:
            return self._data['attack_cat'].value_counts().to_dict()
        else:
            return self._data['Label'].value_counts().to_dict()


def create_data_loader(dataset_name: str, data_path: Union[str, Path]) -> BaseDataLoader:
    """Factory function para crear cargadores de datos.
    
    Args:
        dataset_name: Nombre del dataset ('cicids2017' o 'unsw_nb15')
        data_path: Ruta a los datos
        
    Returns:
        Instancia del cargador de datos apropiado
        
    Raises:
        ValueError: Si el nombre del dataset no es reconocido
    """
    dataset_name = dataset_name.lower()
    
    if dataset_name == 'cicids2017':
        return CICIDS2017Loader(data_path)
    elif dataset_name == 'unsw_nb15':
        return UNSWnb15Loader(data_path)
    else:
        raise ValueError(f"Dataset no reconocido: {dataset_name}. "
                        "Opciones válidas: 'cicids2017', 'unsw_nb15'")


def load_dataset_from_config(dataset_name: str) -> BaseDataLoader:
    """Carga un dataset usando la configuración.
    
    Args:
        dataset_name: Nombre del dataset en la configuración
        
    Returns:
        Instancia del cargador de datos
    """
    config = get_config(f'datasets.{dataset_name}')
    if not config:
        raise ValueError(f"Configuración no encontrada para dataset: {dataset_name}")
    
    data_path = config['path']
    return create_data_loader(dataset_name, data_path)