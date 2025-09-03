import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union
from sklearn.model_selection import ParameterGrid, cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import joblib
import logging
from datetime import datetime
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

class HyperparameterOptimizer:
    """
    Optimizador exhaustivo de hiperparámetros que combina:
    - Grid Search tradicional para espacios pequeños
    - Optimización Bayesiana (Optuna) para espacios grandes
    - Validación cruzada estratificada
    - Paralelización para eficiencia
    """
    
    def __init__(self, 
                 cv_folds: int = 5,
                 n_jobs: int = -1,
                 random_state: int = 42,
                 scoring: str = 'roc_auc',
                 verbose: bool = True):
        """
        Inicializa el optimizador de hiperparámetros.
        
        Args:
            cv_folds: Número de folds para validación cruzada
            n_jobs: Número de trabajos paralelos (-1 para usar todos)
            random_state: Semilla para reproducibilidad
            scoring: Métrica de evaluación
            verbose: Si mostrar información detallada
        """
        self.cv_folds = cv_folds
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.scoring = scoring
        self.verbose = verbose
        
        # Configurar logging
        self.logger = logging.getLogger(__name__)
        
        # Configurar validación cruzada estratificada
        self.cv = StratifiedKFold(
            n_splits=cv_folds, 
            shuffle=True, 
            random_state=random_state
        )
        
        # Almacenar resultados
        self.optimization_results = {}
        self.best_params = {}
        self.best_scores = {}
        
    def define_search_spaces(self) -> Dict[str, Dict[str, Any]]:
        """
        Define los espacios de búsqueda para cada modelo.
        
        Returns:
            Diccionario con espacios de búsqueda para cada modelo
        """
        search_spaces = {
            'vae': {
                'grid_search': {
                    'latent_dim': [8, 16, 32, 64],
                    'hidden_dims': [[128, 64], [256, 128], [512, 256], [256, 128, 64]],
                    'learning_rate': [0.001, 0.0005, 0.0001],
                    'batch_size': [32, 64, 128],
                    'beta': [1.0, 2.0, 4.0]
                },
                'bayesian_bounds': {
                    'latent_dim': (8, 128),
                    'learning_rate': (1e-5, 1e-2),
                    'batch_size': (16, 256),
                    'beta': (0.1, 10.0),
                    'dropout_rate': (0.0, 0.5),
                    'l2_reg': (1e-6, 1e-2)
                }
            },
            'isolation_forest': {
                'grid_search': {
                    'n_estimators': [50, 100, 200, 300],
                    'max_samples': [0.5, 0.7, 0.9, 1.0],
                    'contamination': [0.05, 0.1, 0.15, 0.2],
                    'max_features': [0.5, 0.7, 0.9, 1.0]
                },
                'bayesian_bounds': {
                    'n_estimators': (50, 500),
                    'max_samples': (0.1, 1.0),
                    'contamination': (0.01, 0.3),
                    'max_features': (0.1, 1.0)
                }
            },
            'one_class_svm': {
                'grid_search': {
                    'kernel': ['rbf', 'poly', 'sigmoid'],
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1.0],
                    'nu': [0.01, 0.05, 0.1, 0.2, 0.3],
                    'degree': [2, 3, 4]  # Solo para kernel poly
                },
                'bayesian_bounds': {
                    'gamma_value': (1e-5, 10.0),  # Para gamma numérico
                    'nu': (0.001, 0.5),
                    'degree': (2, 5)
                }
            },
            'ensemble': {
                'grid_search': {
                    'vae_weight': [0.2, 0.3, 0.4, 0.5],
                    'isolation_forest_weight': [0.2, 0.3, 0.4, 0.5],
                    'one_class_svm_weight': [0.1, 0.2, 0.3, 0.4],
                    'meta_ensemble_weights': [
                        {'stacking': 0.6, 'confidence': 0.4},
                        {'stacking': 0.7, 'confidence': 0.3},
                        {'stacking': 0.5, 'confidence': 0.5},
                        {'stacking': 0.8, 'confidence': 0.2}
                    ]
                },
                'bayesian_bounds': {
                    'vae_weight': (0.1, 0.6),
                    'isolation_forest_weight': (0.1, 0.6),
                    'one_class_svm_weight': (0.05, 0.5),
                    'stacking_weight': (0.3, 0.9),
                    'confidence_weight': (0.1, 0.7)
                }
            }
        }
        
        return search_spaces
    
    def grid_search_optimization(self, 
                               model_class,
                               param_grid: Dict[str, List],
                               X_train: np.ndarray,
                               y_train: np.ndarray,
                               model_name: str) -> Tuple[Dict[str, Any], float]:
        """
        Realiza optimización por grid search.
        
        Args:
            model_class: Clase del modelo a optimizar
            param_grid: Grilla de parámetros
            X_train: Datos de entrenamiento
            y_train: Etiquetas de entrenamiento
            model_name: Nombre del modelo
            
        Returns:
            Mejores parámetros y score
        """
        if self.verbose:
            self.logger.info(f"Iniciando Grid Search para {model_name}")
        
        best_score = -np.inf
        best_params = None
        all_results = []
        
        # Generar todas las combinaciones de parámetros
        param_combinations = list(ParameterGrid(param_grid))
        
        if self.verbose:
            self.logger.info(f"Evaluando {len(param_combinations)} combinaciones de parámetros")
        
        for i, params in enumerate(param_combinations):
            try:
                # Crear modelo con parámetros actuales
                if model_name == 'one_class_svm' and params.get('kernel') != 'poly':
                    # Remover degree si no es kernel poly
                    params = {k: v for k, v in params.items() if k != 'degree'}
                
                model = model_class(**params)
                
                # Validación cruzada
                cv_scores = []
                for train_idx, val_idx in self.cv.split(X_train, y_train):
                    X_train_fold = X_train[train_idx]
                    X_val_fold = X_train[val_idx]
                    y_val_fold = y_train[val_idx]
                    
                    # Entrenar modelo
                    model.fit(X_train_fold)
                    
                    # Predecir
                    if hasattr(model, 'decision_function'):
                        scores = model.decision_function(X_val_fold)
                    else:
                        scores = model.score_samples(X_val_fold)
                    
                    # Calcular métrica
                    if self.scoring == 'roc_auc':
                        score = roc_auc_score(y_val_fold, scores)
                    else:
                        # Convertir scores a predicciones binarias
                        threshold = np.percentile(scores, 10)  # 10% como anomalías
                        y_pred = (scores < threshold).astype(int)
                        
                        if self.scoring == 'f1':
                            score = f1_score(y_val_fold, y_pred)
                        elif self.scoring == 'precision':
                            score = precision_score(y_val_fold, y_pred)
                        elif self.scoring == 'recall':
                            score = recall_score(y_val_fold, y_pred)
                    
                    cv_scores.append(score)
                
                # Promedio de scores de validación cruzada
                mean_score = np.mean(cv_scores)
                std_score = np.std(cv_scores)
                
                all_results.append({
                    'params': params.copy(),
                    'mean_score': mean_score,
                    'std_score': std_score,
                    'cv_scores': cv_scores
                })
                
                # Actualizar mejores parámetros
                if mean_score > best_score:
                    best_score = mean_score
                    best_params = params.copy()
                
                if self.verbose and (i + 1) % 10 == 0:
                    self.logger.info(f"Progreso: {i + 1}/{len(param_combinations)} - Mejor score: {best_score:.4f}")
                    
            except Exception as e:
                if self.verbose:
                    self.logger.warning(f"Error con parámetros {params}: {str(e)}")
                continue
        
        # Guardar resultados
        self.optimization_results[f"{model_name}_grid_search"] = {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': all_results,
            'method': 'grid_search'
        }
        
        if self.verbose:
            self.logger.info(f"Grid Search completado para {model_name}")
            self.logger.info(f"Mejores parámetros: {best_params}")
            self.logger.info(f"Mejor score: {best_score:.4f}")
        
        return best_params, best_score
    
    def bayesian_optimization(self,
                            model_class,
                            param_bounds: Dict[str, Tuple],
                            X_train: np.ndarray,
                            y_train: np.ndarray,
                            model_name: str,
                            n_trials: int = 100) -> Tuple[Dict[str, Any], float]:
        """
        Realiza optimización bayesiana usando Optuna.
        
        Args:
            model_class: Clase del modelo a optimizar
            param_bounds: Límites de parámetros para optimización
            X_train: Datos de entrenamiento
            y_train: Etiquetas de entrenamiento
            model_name: Nombre del modelo
            n_trials: Número de trials para optimización
            
        Returns:
            Mejores parámetros y score
        """
        if self.verbose:
            self.logger.info(f"Iniciando Optimización Bayesiana para {model_name}")
        
        def objective(trial):
            try:
                # Sugerir parámetros basado en el modelo
                params = self._suggest_parameters(trial, model_name, param_bounds)
                
                # Crear modelo
                model = model_class(**params)
                
                # Validación cruzada
                cv_scores = []
                for train_idx, val_idx in self.cv.split(X_train, y_train):
                    X_train_fold = X_train[train_idx]
                    X_val_fold = X_train[val_idx]
                    y_val_fold = y_train[val_idx]
                    
                    # Entrenar
                    model.fit(X_train_fold)
                    
                    # Predecir
                    if hasattr(model, 'decision_function'):
                        scores = model.decision_function(X_val_fold)
                    else:
                        scores = model.score_samples(X_val_fold)
                    
                    # Calcular métrica
                    if self.scoring == 'roc_auc':
                        score = roc_auc_score(y_val_fold, scores)
                    else:
                        threshold = np.percentile(scores, 10)
                        y_pred = (scores < threshold).astype(int)
                        
                        if self.scoring == 'f1':
                            score = f1_score(y_val_fold, y_pred)
                        elif self.scoring == 'precision':
                            score = precision_score(y_val_fold, y_pred)
                        elif self.scoring == 'recall':
                            score = recall_score(y_val_fold, y_pred)
                    
                    cv_scores.append(score)
                
                return np.mean(cv_scores)
                
            except Exception as e:
                if self.verbose:
                    self.logger.warning(f"Error en trial: {str(e)}")
                return 0.0
        
        # Crear estudio Optuna
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=self.random_state),
            pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=5)
        )
        
        # Optimizar
        study.optimize(objective, n_trials=n_trials, show_progress_bar=self.verbose)
        
        # Obtener mejores parámetros
        best_params = study.best_params
        best_score = study.best_value
        
        # Guardar resultados
        self.optimization_results[f"{model_name}_bayesian"] = {
            'best_params': best_params,
            'best_score': best_score,
            'study': study,
            'method': 'bayesian',
            'n_trials': n_trials
        }
        
        if self.verbose:
            self.logger.info(f"Optimización Bayesiana completada para {model_name}")
            self.logger.info(f"Mejores parámetros: {best_params}")
            self.logger.info(f"Mejor score: {best_score:.4f}")
        
        return best_params, best_score
    
    def _suggest_parameters(self, trial, model_name: str, param_bounds: Dict) -> Dict[str, Any]:
        """
        Sugiere parámetros para un trial de optimización bayesiana.
        
        Args:
            trial: Trial de Optuna
            model_name: Nombre del modelo
            param_bounds: Límites de parámetros
            
        Returns:
            Diccionario de parámetros sugeridos
        """
        params = {}
        
        if model_name == 'vae':
            params['latent_dim'] = trial.suggest_int('latent_dim', 
                                                   param_bounds['latent_dim'][0], 
                                                   param_bounds['latent_dim'][1])
            params['learning_rate'] = trial.suggest_float('learning_rate', 
                                                        param_bounds['learning_rate'][0], 
                                                        param_bounds['learning_rate'][1], 
                                                        log=True)
            params['batch_size'] = trial.suggest_categorical('batch_size', [16, 32, 64, 128, 256])
            params['beta'] = trial.suggest_float('beta', 
                                               param_bounds['beta'][0], 
                                               param_bounds['beta'][1])
            params['dropout_rate'] = trial.suggest_float('dropout_rate', 
                                                       param_bounds['dropout_rate'][0], 
                                                       param_bounds['dropout_rate'][1])
            params['l2_reg'] = trial.suggest_float('l2_reg', 
                                                  param_bounds['l2_reg'][0], 
                                                  param_bounds['l2_reg'][1], 
                                                  log=True)
            
            # Sugerir arquitectura de hidden layers
            n_layers = trial.suggest_int('n_layers', 2, 4)
            hidden_dims = []
            for i in range(n_layers):
                dim = trial.suggest_categorical(f'hidden_dim_{i}', [64, 128, 256, 512])
                hidden_dims.append(dim)
            params['hidden_dims'] = sorted(hidden_dims, reverse=True)
            
        elif model_name == 'isolation_forest':
            params['n_estimators'] = trial.suggest_int('n_estimators', 
                                                     param_bounds['n_estimators'][0], 
                                                     param_bounds['n_estimators'][1])
            params['max_samples'] = trial.suggest_float('max_samples', 
                                                      param_bounds['max_samples'][0], 
                                                      param_bounds['max_samples'][1])
            params['contamination'] = trial.suggest_float('contamination', 
                                                        param_bounds['contamination'][0], 
                                                        param_bounds['contamination'][1])
            params['max_features'] = trial.suggest_float('max_features', 
                                                       param_bounds['max_features'][0], 
                                                       param_bounds['max_features'][1])
            
        elif model_name == 'one_class_svm':
            kernel = trial.suggest_categorical('kernel', ['rbf', 'poly', 'sigmoid'])
            params['kernel'] = kernel
            
            if kernel == 'poly':
                params['degree'] = trial.suggest_int('degree', 
                                                    param_bounds['degree'][0], 
                                                    param_bounds['degree'][1])
            
            # Sugerir gamma
            gamma_type = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'numeric'])
            if gamma_type == 'numeric':
                params['gamma'] = trial.suggest_float('gamma_value', 
                                                     param_bounds['gamma_value'][0], 
                                                     param_bounds['gamma_value'][1], 
                                                     log=True)
            else:
                params['gamma'] = gamma_type
            
            params['nu'] = trial.suggest_float('nu', 
                                             param_bounds['nu'][0], 
                                             param_bounds['nu'][1])
        
        return params
    
    def optimize_model(self, 
                      model_class,
                      model_name: str,
                      X_train: np.ndarray,
                      y_train: np.ndarray,
                      use_grid_search: bool = True,
                      use_bayesian: bool = True,
                      bayesian_trials: int = 100) -> Dict[str, Any]:
        """
        Optimiza un modelo usando ambos métodos si se especifica.
        
        Args:
            model_class: Clase del modelo
            model_name: Nombre del modelo
            X_train: Datos de entrenamiento
            y_train: Etiquetas
            use_grid_search: Si usar grid search
            use_bayesian: Si usar optimización bayesiana
            bayesian_trials: Número de trials bayesianos
            
        Returns:
            Resultados de optimización
        """
        search_spaces = self.define_search_spaces()
        model_space = search_spaces.get(model_name, {})
        
        results = {
            'model_name': model_name,
            'methods_used': [],
            'best_overall': None
        }
        
        best_score = -np.inf
        best_method = None
        best_params = None
        
        # Grid Search
        if use_grid_search and 'grid_search' in model_space:
            try:
                params, score = self.grid_search_optimization(
                    model_class, 
                    model_space['grid_search'], 
                    X_train, 
                    y_train, 
                    model_name
                )
                
                results['methods_used'].append('grid_search')
                results['grid_search'] = {
                    'best_params': params,
                    'best_score': score
                }
                
                if score > best_score:
                    best_score = score
                    best_method = 'grid_search'
                    best_params = params
                    
            except Exception as e:
                self.logger.error(f"Error en Grid Search para {model_name}: {str(e)}")
        
        # Optimización Bayesiana
        if use_bayesian and 'bayesian_bounds' in model_space:
            try:
                params, score = self.bayesian_optimization(
                    model_class,
                    model_space['bayesian_bounds'],
                    X_train,
                    y_train,
                    model_name,
                    bayesian_trials
                )
                
                results['methods_used'].append('bayesian')
                results['bayesian'] = {
                    'best_params': params,
                    'best_score': score
                }
                
                if score > best_score:
                    best_score = score
                    best_method = 'bayesian'
                    best_params = params
                    
            except Exception as e:
                self.logger.error(f"Error en Optimización Bayesiana para {model_name}: {str(e)}")
        
        # Establecer mejor resultado general
        results['best_overall'] = {
            'method': best_method,
            'params': best_params,
            'score': best_score
        }
        
        # Guardar en atributos de clase
        self.best_params[model_name] = best_params
        self.best_scores[model_name] = best_score
        
        return results
    
    def save_results(self, filepath: str):
        """
        Guarda los resultados de optimización.
        
        Args:
            filepath: Ruta donde guardar los resultados
        """
        results = {
            'optimization_results': self.optimization_results,
            'best_params': self.best_params,
            'best_scores': self.best_scores,
            'config': {
                'cv_folds': self.cv_folds,
                'scoring': self.scoring,
                'random_state': self.random_state
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Crear directorio si no existe
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Guardar como JSON (excluyendo objetos no serializables)
        serializable_results = self._make_serializable(results)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        if self.verbose:
            self.logger.info(f"Resultados guardados en: {filepath}")
    
    def _make_serializable(self, obj):
        """
        Convierte objetos no serializables a formato JSON.
        """
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items() 
                   if k not in ['study']}  # Excluir objetos Optuna
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        else:
            return obj
    
    def load_results(self, filepath: str):
        """
        Carga resultados de optimización previamente guardados.
        
        Args:
            filepath: Ruta del archivo de resultados
        """
        with open(filepath, 'r') as f:
            results = json.load(f)
        
        self.optimization_results = results.get('optimization_results', {})
        self.best_params = results.get('best_params', {})
        self.best_scores = results.get('best_scores', {})
        
        if self.verbose:
            self.logger.info(f"Resultados cargados desde: {filepath}")
    
    def get_optimization_summary(self) -> pd.DataFrame:
        """
        Genera un resumen de los resultados de optimización.
        
        Returns:
            DataFrame con resumen de resultados
        """
        summary_data = []
        
        for model_name, score in self.best_scores.items():
            params = self.best_params.get(model_name, {})
            
            summary_data.append({
                'Model': model_name,
                'Best_Score': score,
                'Best_Params': str(params),
                'Num_Params': len(params)
            })
        
        return pd.DataFrame(summary_data)