"""Sistema de Detección de Ciberataques con Aprendizaje No Supervisado Híbrido

Este paquete implementa un sistema avanzado de detección de ciberataques
utilizando técnicas híbridas que combinan Variational Autoencoders (VAE)
con algoritmos clásicos de detección de anomalías.

Módulos principales:
- preprocessing: Preprocesamiento de datasets CICIDS2017 y UNSW-NB15
- models: Implementación de VAE y algoritmos clásicos
- ensemble: Sistema de votación y combinación de modelos
- evaluation: Métricas y evaluación de rendimiento
- visualization: Visualizaciones avanzadas y análisis
- utils: Utilidades generales del sistema

Autor: [Tu nombre]
Proyecto: Detección de Ciberataques con Aprendizaje No Supervisado Híbrido
Versión: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Cybersecurity Research Team"
__email__ = "research@cybersecurity.com"

# Importaciones principales
from .utils.config import load_config
from .utils.logger import setup_logger

# Configuración global
CONFIG = load_config()
LOGGER = setup_logger()

__all__ = [
    "CONFIG",
    "LOGGER",
    "load_config",
    "setup_logger"
]