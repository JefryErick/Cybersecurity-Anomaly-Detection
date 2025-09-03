"""Módulo de logging para el sistema de detección de ciberataques.

Este módulo configura y maneja el sistema de logging usando loguru.
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any
from loguru import logger

from .config import get_config


class LoggerManager:
    """Gestor del sistema de logging."""
    
    def __init__(self):
        """Inicializa el gestor de logging."""
        self._configured = False
        self._logger = logger
    
    def setup_logger(self, config: Optional[Dict[str, Any]] = None) -> logger:
        """Configura el sistema de logging.
        
        Args:
            config: Configuración de logging. Si es None, usa la configuración por defecto
            
        Returns:
            Instancia del logger configurado
        """
        if self._configured:
            return self._logger
        
        # Remover configuración por defecto de loguru
        self._logger.remove()
        
        # Obtener configuración
        if config is None:
            try:
                config = get_config('logging', {})
            except:
                config = self._get_default_config()
        
        # Configurar nivel de logging
        level = config.get('level', 'INFO')
        
        # Configurar formato
        log_format = config.get('format', 
            "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}")
        
        # Configurar salida a consola
        self._logger.add(
            sys.stdout,
            format=log_format,
            level=level,
            colorize=True,
            backtrace=True,
            diagnose=True
        )
        
        # Configurar salida a archivo si está especificada
        log_file = config.get('file')
        if log_file:
            # Crear directorio de logs si no existe
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            self._logger.add(
                log_file,
                format=log_format,
                level=level,
                rotation=config.get('rotation', '10 MB'),
                retention=config.get('retention', '1 month'),
                compression="zip",
                backtrace=True,
                diagnose=True
            )
        
        self._configured = True
        
        # Log inicial
        self._logger.info("Sistema de logging configurado correctamente")
        self._logger.info(f"Nivel de logging: {level}")
        if log_file:
            self._logger.info(f"Archivo de log: {log_file}")
        
        return self._logger
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Retorna la configuración por defecto de logging."""
        return {
            'level': 'INFO',
            'format': '{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}',
            'file': 'logs/cybersecurity_detection.log',
            'rotation': '10 MB',
            'retention': '1 month'
        }
    
    def get_logger(self, name: Optional[str] = None) -> logger:
        """Obtiene una instancia del logger.
        
        Args:
            name: Nombre del logger. Si es None, usa el logger principal
            
        Returns:
            Instancia del logger
        """
        if not self._configured:
            self.setup_logger()
        
        if name:
            return self._logger.bind(name=name)
        return self._logger
    
    def log_experiment_start(self, experiment_name: str, config: Dict[str, Any]) -> None:
        """Registra el inicio de un experimento.
        
        Args:
            experiment_name: Nombre del experimento
            config: Configuración del experimento
        """
        logger = self.get_logger("experiment")
        logger.info(f"=== INICIO DEL EXPERIMENTO: {experiment_name} ===")
        logger.info(f"Configuración del experimento: {config}")
    
    def log_experiment_end(self, experiment_name: str, results: Dict[str, Any]) -> None:
        """Registra el final de un experimento.
        
        Args:
            experiment_name: Nombre del experimento
            results: Resultados del experimento
        """
        logger = self.get_logger("experiment")
        logger.info(f"=== FIN DEL EXPERIMENTO: {experiment_name} ===")
        logger.info(f"Resultados del experimento: {results}")
    
    def log_model_training(self, model_name: str, epoch: int, loss: float, 
                          metrics: Optional[Dict[str, float]] = None) -> None:
        """Registra información de entrenamiento de modelos.
        
        Args:
            model_name: Nombre del modelo
            epoch: Época actual
            loss: Valor de la pérdida
            metrics: Métricas adicionales
        """
        logger = self.get_logger("training")
        log_msg = f"Modelo: {model_name} | Época: {epoch} | Loss: {loss:.6f}"
        
        if metrics:
            metrics_str = " | ".join([f"{k}: {v:.6f}" for k, v in metrics.items()])
            log_msg += f" | {metrics_str}"
        
        logger.info(log_msg)
    
    def log_data_processing(self, stage: str, dataset_name: str, 
                           shape: tuple, processing_time: float) -> None:
        """Registra información de procesamiento de datos.
        
        Args:
            stage: Etapa del procesamiento
            dataset_name: Nombre del dataset
            shape: Forma de los datos
            processing_time: Tiempo de procesamiento en segundos
        """
        logger = self.get_logger("data")
        logger.info(
            f"Procesamiento: {stage} | Dataset: {dataset_name} | "
            f"Forma: {shape} | Tiempo: {processing_time:.2f}s"
        )
    
    def log_evaluation_results(self, model_name: str, dataset: str, 
                              metrics: Dict[str, float]) -> None:
        """Registra resultados de evaluación.
        
        Args:
            model_name: Nombre del modelo
            dataset: Dataset evaluado
            metrics: Métricas de evaluación
        """
        logger = self.get_logger("evaluation")
        logger.info(f"=== EVALUACIÓN: {model_name} en {dataset} ===")
        
        for metric_name, metric_value in metrics.items():
            logger.info(f"{metric_name}: {metric_value:.6f}")


# Instancia global del gestor de logging
_logger_manager = LoggerManager()


def setup_logger(config: Optional[Dict[str, Any]] = None) -> logger:
    """Función de conveniencia para configurar el logger.
    
    Args:
        config: Configuración de logging
        
    Returns:
        Instancia del logger configurado
    """
    return _logger_manager.setup_logger(config)


def get_logger(name: Optional[str] = None) -> logger:
    """Función de conveniencia para obtener un logger.
    
    Args:
        name: Nombre del logger
        
    Returns:
        Instancia del logger
    """
    return _logger_manager.get_logger(name)


def log_experiment_start(experiment_name: str, config: Dict[str, Any]) -> None:
    """Función de conveniencia para registrar inicio de experimento."""
    _logger_manager.log_experiment_start(experiment_name, config)


def log_experiment_end(experiment_name: str, results: Dict[str, Any]) -> None:
    """Función de conveniencia para registrar fin de experimento."""
    _logger_manager.log_experiment_end(experiment_name, results)


def log_model_training(model_name: str, epoch: int, loss: float, 
                      metrics: Optional[Dict[str, float]] = None) -> None:
    """Función de conveniencia para registrar entrenamiento."""
    _logger_manager.log_model_training(model_name, epoch, loss, metrics)


def log_data_processing(stage: str, dataset_name: str, 
                       shape: tuple, processing_time: float) -> None:
    """Función de conveniencia para registrar procesamiento de datos."""
    _logger_manager.log_data_processing(stage, dataset_name, shape, processing_time)


def log_evaluation_results(model_name: str, dataset: str, 
                          metrics: Dict[str, float]) -> None:
    """Función de conveniencia para registrar resultados de evaluación."""
    _logger_manager.log_evaluation_results(model_name, dataset, metrics)