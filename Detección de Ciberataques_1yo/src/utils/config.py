"""Módulo de configuración del sistema de detección de ciberataques.

Este módulo maneja la carga y validación de configuraciones desde archivos YAML.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class ConfigManager:
    """Gestor de configuración del sistema."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Inicializa el gestor de configuración.
        
        Args:
            config_path: Ruta al archivo de configuración. Si es None, usa config.yaml
        """
        if config_path is None:
            # Buscar config.yaml en el directorio raíz del proyecto
            project_root = Path(__file__).parent.parent.parent
            config_path = project_root / "config.yaml"
        
        self.config_path = Path(config_path)
        self._config = None
        
    def load_config(self) -> Dict[str, Any]:
        """Carga la configuración desde el archivo YAML.
        
        Returns:
            Diccionario con la configuración cargada
            
        Raises:
            FileNotFoundError: Si el archivo de configuración no existe
            yaml.YAMLError: Si hay errores en el formato YAML
        """
        if not self.config_path.exists():
            raise FileNotFoundError(f"Archivo de configuración no encontrado: {self.config_path}")
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as file:
                self._config = yaml.safe_load(file)
            
            # Validar configuración básica
            self._validate_config()
            
            # Crear directorios necesarios
            self._create_directories()
            
            return self._config
            
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"Error al parsear el archivo de configuración: {e}")
    
    def _validate_config(self) -> None:
        """Valida que la configuración tenga las secciones requeridas."""
        required_sections = [
            'datasets', 'preprocessing', 'models', 'ensemble', 
            'evaluation', 'visualization', 'logging', 'output'
        ]
        
        for section in required_sections:
            if section not in self._config:
                raise ValueError(f"Sección requerida '{section}' no encontrada en la configuración")
    
    def _create_directories(self) -> None:
        """Crea los directorios necesarios basados en la configuración."""
        project_root = self.config_path.parent
        
        # Directorios de datos
        for dataset_name, dataset_config in self._config['datasets'].items():
            dataset_path = project_root / dataset_config['path']
            dataset_path.mkdir(parents=True, exist_ok=True)
        
        # Directorios de salida
        for output_type, output_path in self._config['output'].items():
            full_path = project_root / output_path
            full_path.mkdir(parents=True, exist_ok=True)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Obtiene un valor de configuración usando notación de punto.
        
        Args:
            key: Clave en notación de punto (ej: 'models.vae.latent_dim')
            default: Valor por defecto si la clave no existe
            
        Returns:
            Valor de configuración o valor por defecto
        """
        if self._config is None:
            self.load_config()
        
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def update(self, key: str, value: Any) -> None:
        """Actualiza un valor de configuración.
        
        Args:
            key: Clave en notación de punto
            value: Nuevo valor
        """
        if self._config is None:
            self.load_config()
        
        keys = key.split('.')
        config_ref = self._config
        
        # Navegar hasta el penúltimo nivel
        for k in keys[:-1]:
            if k not in config_ref:
                config_ref[k] = {}
            config_ref = config_ref[k]
        
        # Actualizar el valor final
        config_ref[keys[-1]] = value
    
    def save_config(self, output_path: Optional[str] = None) -> None:
        """Guarda la configuración actual en un archivo YAML.
        
        Args:
            output_path: Ruta de salida. Si es None, sobrescribe el archivo original
        """
        if self._config is None:
            raise ValueError("No hay configuración cargada para guardar")
        
        save_path = Path(output_path) if output_path else self.config_path
        
        with open(save_path, 'w', encoding='utf-8') as file:
            yaml.dump(self._config, file, default_flow_style=False, 
                     allow_unicode=True, indent=2)
    
    @property
    def config(self) -> Dict[str, Any]:
        """Retorna la configuración completa."""
        if self._config is None:
            self.load_config()
        return self._config


# Instancia global del gestor de configuración
_config_manager = ConfigManager()


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Función de conveniencia para cargar la configuración.
    
    Args:
        config_path: Ruta al archivo de configuración
        
    Returns:
        Diccionario con la configuración
    """
    if config_path:
        manager = ConfigManager(config_path)
        return manager.load_config()
    else:
        return _config_manager.load_config()


def get_config(key: str, default: Any = None) -> Any:
    """Función de conveniencia para obtener valores de configuración.
    
    Args:
        key: Clave en notación de punto
        default: Valor por defecto
        
    Returns:
        Valor de configuración
    """
    return _config_manager.get(key, default)


def update_config(key: str, value: Any) -> None:
    """Función de conveniencia para actualizar configuración.
    
    Args:
        key: Clave en notación de punto
        value: Nuevo valor
    """
    _config_manager.update(key, value)