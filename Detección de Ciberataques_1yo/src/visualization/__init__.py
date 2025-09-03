"""Módulo de visualización para análisis de detección de anomalías.

Este módulo proporciona herramientas completas de visualización y análisis
estadístico para generar gráficos científicos de alta calidad para artículos
de investigación en ciberseguridad.

Clases principales:
- CyberVisualizationSuite: Suite completa de visualizaciones científicas
- StatisticalAnalyzer: Analizador estadístico avanzado

Funcionalidades:
- Gráficos científicos (ROC, PR curves, confusion matrices, t-SNE)
- Análisis estadístico profundo (distribuciones, correlaciones, effect sizes)
- Dashboards interactivos con Plotly
- Generación automática de figuras para publicación
"""

from .plots import CyberVisualizationSuite
from .analysis import StatisticalAnalyzer

__all__ = [
    'CyberVisualizationSuite',
    'StatisticalAnalyzer'
]