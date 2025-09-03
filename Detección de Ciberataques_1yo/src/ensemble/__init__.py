"""Módulo de ensemble para combinar múltiples detectores.

Este módulo implementa diferentes estrategias para combinar
los resultados de múltiples detectores de anomalías.

Clases principales:
    - HybridEnsembleDetector: Detector principal que combina VAE con algoritmos clásicos
    - EnsembleMethod: Clase base para métodos de ensemble
    - VotingEnsemble: Ensemble basado en votación mayoritaria
    - WeightedAverageEnsemble: Ensemble basado en promedio ponderado
    - RankBasedEnsemble: Ensemble basado en ranking de scores
    - AdaptiveEnsemble: Ensemble adaptativo que ajusta pesos automáticamente
"""

# Importar clases principales
from .ensemble_detector import (
    HybridEnsembleDetector,
    EnsembleMethod,
    VotingEnsemble,
    WeightedAverageEnsemble,
    RankBasedEnsemble,
    AdaptiveEnsemble
)

# Importar clases avanzadas
from .advanced_ensemble import (
    StackingEnsemble,
    BlendingEnsemble,
    ConfidenceWeightedEnsemble,
    DynamicEnsemble,
    AdvancedHybridEnsemble
)

__all__ = [
    'HybridEnsembleDetector',
    'EnsembleMethod',
    'VotingEnsemble',
    'WeightedAverageEnsemble',
    'RankBasedEnsemble',
    'AdaptiveEnsemble',
    'StackingEnsemble',
    'BlendingEnsemble',
    'ConfidenceWeightedEnsemble',
    'DynamicEnsemble',
    'AdvancedHybridEnsemble'
]