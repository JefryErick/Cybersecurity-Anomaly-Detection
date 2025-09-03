#!/usr/bin/env python3
"""
Sistema Integrado de Detección de Ciberataques.

Este script integra todos los componentes desarrollados para crear un sistema
completo y robusto de detección de anomalías y ciberataques.

Componentes integrados:
- VAE mejorado con arquitectura profunda
- Ingeniería de características avanzada
- Ensemble sofisticado con múltiples algoritmos
- Optimización de hiperparámetros
- Técnicas de balanceamiento de clases
- Validación cruzada robusta

Autor: Sistema de Detección de Ciberataques
Fecha: 2025
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
import time
import os
from datetime import datetime
warnings.filterwarnings('ignore')

# Importar todos nuestros módulos
from src.models.vae import CyberVAE
from src.feature_engineering.advanced_features import AdvancedFeatureEngineer
from src.ensemble.advanced_ensemble import AdvancedHybridEnsemble
from src.optimization.hyperparameter_optimizer import HyperparameterOptimizer
from src.preprocessing.class_balancing import AdvancedClassBalancer
from src.evaluation.robust_validation import RobustCrossValidator
from src.utils.logger import setup_logger, get_logger


class IntegratedCyberDetectionSystem:
    """
    Sistema integrado de detección de ciberataques que combina todos los
    componentes desarrollados en una solución completa.
    """
    
    def __init__(self, config=None):
        """
        Inicializa el sistema integrado.
        
        Args:
            config: Configuración del sistema
        """
        self.config = config or self._get_default_config()
        self.logger = get_logger(__name__)
        
        # Componentes del sistema
        self.feature_engineer = None
        self.class_balancer = None
        self.ensemble = None
        self.hyperparameter_optimizer = None
        self.validator = None
        
        # Datos y modelos
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        
        # Resultados
        self.results = {
            'feature_engineering': {},
            'class_balancing': {},
            'hyperparameter_optimization': {},
            'ensemble_training': {},
            'validation': {},
            'final_evaluation': {}
        }
        
        self.logger.info("Sistema Integrado de Detección de Ciberataques inicializado")
    
    def _get_default_config(self):
        """
        Obtiene la configuración por defecto del sistema.
        
        Returns:
            Configuración por defecto
        """
        return {
            'random_state': 42,
            'test_size': 0.2,
            'validation_size': 0.2,
            'feature_engineering': {
                'statistical_features': True,
                'frequency_features': True,
                'interaction_features': True,
                'polynomial_features': True,
                'pca_components': 10
            },
            'class_balancing': {
                'method': 'auto',  # Selección automática
                'cv_folds': 3
            },
            'hyperparameter_optimization': {
                'method': 'bayesian',
                'n_trials': 50,
                'timeout': 1800  # 30 minutos
            },
            'ensemble': {
                'use_stacking': True,
                'use_blending': True,
                'use_confidence_weights': True
            },
            'validation': {
                'cv_folds': 5,
                'bootstrap_iterations': 100,
                'confidence_level': 0.95
            },
            'output_dir': 'results/integrated_system'
        }
    
    def create_synthetic_dataset(self, n_samples=2000, n_features=50, imbalance_ratio=0.05):
        """
        Crea un dataset sintético para demostración.
        
        Args:
            n_samples: Número de muestras
            n_features: Número de características
            imbalance_ratio: Ratio de anomalías
            
        Returns:
            X, y: Características y etiquetas
        """
        self.logger.info(f"Creando dataset sintético: {n_samples} muestras, {n_features} características")
        
        # Crear dataset base
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=int(n_features * 0.7),
            n_redundant=int(n_features * 0.2),
            n_clusters_per_class=2,
            weights=[1-imbalance_ratio, imbalance_ratio],
            flip_y=0.01,
            random_state=self.config['random_state']
        )
        
        # Añadir características específicas de ciberataques
        cyber_features = self._add_cyber_features(X, y)
        X = np.hstack([X, cyber_features])
        
        self.logger.info(f"Dataset creado: {X.shape}, distribución: {dict(Counter(y))}")
        return X, y
    
    def _add_cyber_features(self, X, y):
        """
        Añade características específicas de ciberataques.
        
        Args:
            X: Características base
            y: Etiquetas
            
        Returns:
            Características adicionales
        """
        n_samples = X.shape[0]
        
        # Características de red simuladas
        packet_size = np.random.exponential(500, n_samples)
        connection_duration = np.random.gamma(2, 100, n_samples)
        port_numbers = np.random.choice([22, 80, 443, 8080, 3389], n_samples)
        
        # Características de comportamiento
        login_attempts = np.random.poisson(2, n_samples)
        file_access_count = np.random.poisson(10, n_samples)
        
        # Hacer que las anomalías tengan patrones diferentes
        anomaly_mask = y == 1
        packet_size[anomaly_mask] *= np.random.uniform(5, 20, np.sum(anomaly_mask))
        login_attempts[anomaly_mask] += np.random.poisson(10, np.sum(anomaly_mask))
        
        cyber_features = np.column_stack([
            packet_size,
            connection_duration,
            port_numbers,
            login_attempts,
            file_access_count
        ])
        
        return cyber_features
    
    def prepare_data(self, X, y):
        """
        Prepara los datos dividiendo en conjuntos de entrenamiento y prueba.
        
        Args:
            X: Características
            y: Etiquetas
        """
        self.logger.info("Preparando datos...")
        
        # Dividir datos
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.config['test_size'],
            random_state=self.config['random_state'],
            stratify=y
        )
        
        # Normalizar
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        self.logger.info(f"Datos preparados: Train {self.X_train.shape}, Test {self.X_test.shape}")
        self.logger.info(f"Distribución train: {dict(Counter(self.y_train))}")
        self.logger.info(f"Distribución test: {dict(Counter(self.y_test))}")
    
    def engineer_features(self):
        """
        Aplica ingeniería de características avanzada.
        """
        self.logger.info("Iniciando ingeniería de características...")
        
        # Crear ingeniero de características
        self.feature_engineer = AdvancedFeatureEngineer(self.config['feature_engineering'])
        
        # Analizar importancia de características
        importance_scores = self.feature_engineer.analyze_feature_importance(self.X_train, self.y_train)
        
        # Seleccionar características importantes
        X_train_selected, selected_indices = self.feature_engineer.select_features(
            self.X_train, self.y_train, method='combined'
        )
        
        # Aplicar selección a conjunto de prueba
        self.X_test = self.X_test[:, selected_indices]
        
        # Transformar características
        self.X_train = self.feature_engineer.transform_features(X_train_selected, method='robust')
        self.X_test = self.feature_engineer.transform_features(self.X_test, method='robust')
        
        # Obtener resumen
        summary = self.feature_engineer.get_feature_report()
        self.results['feature_engineering'] = summary
        
        self.logger.info(f"Ingeniería de características completada")
        self.logger.info(f"Características seleccionadas: {len(selected_indices)}")
        self.logger.info(f"Forma final de entrenamiento: {self.X_train.shape}")
        self.logger.info(f"Forma final de prueba: {self.X_test.shape}")
    
    def balance_classes(self):
        """
        Aplica técnicas de balanceamiento de clases.
        """
        self.logger.info("Iniciando balanceamiento de clases...")
        
        # Crear balanceador
        self.class_balancer = AdvancedClassBalancer(self.config['class_balancing'])
        
        # Obtener recomendación de balanceamiento
        from sklearn.ensemble import RandomForestClassifier
        temp_model = RandomForestClassifier(n_estimators=30, random_state=42)
        
        recommendation = self.class_balancer.get_balancing_recommendation(
            self.X_train, self.y_train, temp_model
        )
        
        # Aplicar método recomendado
        best_method = recommendation['best_method']
        self.logger.info(f"Método de balanceamiento recomendado: {best_method}")
        
        if best_method != 'none':
            self.X_train, self.y_train = self.class_balancer.apply_recommended_balancing(
                self.X_train, self.y_train, best_method
            )
            
            self.logger.info(f"Balanceamiento aplicado: {self.X_train.shape}")
            self.logger.info(f"Nueva distribución: {dict(Counter(self.y_train))}")
        
        self.results['class_balancing'] = recommendation
    
    def optimize_hyperparameters(self):
        """
        Optimiza hiperparámetros de los modelos.
        """
        self.logger.info("Iniciando optimización de hiperparámetros...")
        
        # Crear optimizador
        self.hyperparameter_optimizer = HyperparameterOptimizer()
        
        # Optimizar modelos principales
        models_to_optimize = ['isolation_forest', 'one_class_svm']
        optimization_results = {}
        
        for model_name in models_to_optimize:
            self.logger.info(f"Optimizando {model_name}...")
            
            try:
                result = self.hyperparameter_optimizer.optimize_model(
                    model_name,
                    self.X_train,
                    self.y_train,
                    method=self.config['hyperparameter_optimization']['method'],
                    n_trials=self.config['hyperparameter_optimization']['n_trials']
                )
                
                optimization_results[model_name] = result
                self.logger.info(f"Optimización {model_name} completada: Score {result['best_score']:.4f}")
                
            except Exception as e:
                self.logger.error(f"Error optimizando {model_name}: {e}")
                optimization_results[model_name] = {'error': str(e)}
        
        self.results['hyperparameter_optimization'] = optimization_results
    
    def train_ensemble(self):
        """
        Entrena el ensemble avanzado.
        """
        self.logger.info("Iniciando entrenamiento del ensemble...")
        
        # Crear ensemble
        self.ensemble = AdvancedHybridEnsemble(self.config['ensemble'])
        
        # Agregar detectores clásicos
        from src.models.classical_models import IsolationForestDetector, OneClassSVMDetector
        
        # Isolation Forest
        isolation_forest = IsolationForestDetector({
            'n_estimators': 100,
            'contamination': 0.1,
            'random_state': self.config['random_state']
        })
        self.ensemble.add_classical_detector('isolation_forest', isolation_forest)
        
        # One-Class SVM
        one_class_svm = OneClassSVMDetector({
            'nu': 0.1,
            'kernel': 'rbf',
            'gamma': 'scale'
        })
        self.ensemble.add_classical_detector('one_class_svm', one_class_svm)
        
        # Agregar VAE si está configurado
        if self.config['ensemble'].get('use_vae', True):
            vae_config = {
                'encoder_layers': [64, 32],
                'decoder_layers': [32, 64],
                'latent_dim': 16,
                'learning_rate': 0.001
            }
            vae_detector = CyberVAE(self.X_train.shape[1], vae_config)
            self.ensemble.add_vae_detector(vae_detector)
        
        # Entrenar ensemble
        self.ensemble.fit(self.X_train, self.y_train)
        
        # Obtener resumen
        summary = self.ensemble.get_ensemble_summary()
        self.results['ensemble_training'] = {'summary': summary}
        
        self.logger.info(f"Ensemble entrenado exitosamente")
        self.logger.info(f"Detectores configurados: {len(self.ensemble.classical_detectors)}")
        if self.ensemble.vae_detector:
            self.logger.info("VAE detector incluido")
    
    def validate_system(self):
        """
        Valida el sistema usando métricas de evaluación robustas.
        """
        self.logger.info("Iniciando validación del sistema...")
        
        # Crear validador
        self.validator = RobustCrossValidator(self.config['validation'])
        
        # Validación manual sin usar cross_val_score (que requiere get_params)
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
        
        # Validación cruzada manual
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.config['random_state'])
        cv_scores = {'roc_auc': [], 'precision': [], 'recall': [], 'f1': []}
        
        for train_idx, val_idx in skf.split(self.X_train, self.y_train):
            X_train_fold, X_val_fold = self.X_train[train_idx], self.X_train[val_idx]
            y_train_fold, y_val_fold = self.y_train[train_idx], self.y_train[val_idx]
            
            # Crear y entrenar ensemble para este fold
            fold_ensemble = AdvancedHybridEnsemble(self.config['ensemble'])
            
            # Agregar detectores (mismo código que en train_ensemble)
            from src.models.classical_models import IsolationForestDetector, OneClassSVMDetector
            
            isolation_forest = IsolationForestDetector({
                'n_estimators': 100,
                'contamination': 0.1,
                'random_state': self.config['random_state']
            })
            fold_ensemble.add_classical_detector('isolation_forest', isolation_forest)
            
            one_class_svm = OneClassSVMDetector({
                'nu': 0.1,
                'kernel': 'rbf',
                'gamma': 'scale'
            })
            fold_ensemble.add_classical_detector('one_class_svm', one_class_svm)
            
            # Entrenar y evaluar
            fold_ensemble.fit(X_train_fold, y_train_fold)
            y_scores = fold_ensemble.decision_function(X_val_fold)
            y_pred = (y_scores > 0).astype(int)
            
            # Calcular métricas
            cv_scores['roc_auc'].append(roc_auc_score(y_val_fold, y_scores))
            cv_scores['precision'].append(precision_score(y_val_fold, y_pred, average='weighted', zero_division=0))
            cv_scores['recall'].append(recall_score(y_val_fold, y_pred, average='weighted', zero_division=0))
            cv_scores['f1'].append(f1_score(y_val_fold, y_pred, average='weighted', zero_division=0))
        
        # Calcular estadísticas
        cv_results = {}
        for metric, scores in cv_scores.items():
            cv_results[metric] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'scores': scores
            }
        
        self.results['validation'] = {
            'cross_validation': cv_results,
            'validation_completed': True
        }
        
        self.logger.info("Validación del sistema completada")
        for metric, stats in cv_results.items():
            self.logger.info(f"{metric.upper()}: {stats['mean']:.4f} (+/- {stats['std']:.4f})")
    
    def evaluate_final_performance(self):
        """
        Evalúa el rendimiento final en el conjunto de prueba.
        """
        self.logger.info("Evaluando rendimiento final...")
        
        # Predicciones en conjunto de prueba
        y_scores = self.ensemble.decision_function(self.X_test)
        y_pred = self.ensemble.predict(self.X_test)
        
        # Métricas principales
        roc_auc = roc_auc_score(self.y_test, y_scores)
        
        # Reporte de clasificación
        class_report = classification_report(self.y_test, y_pred, output_dict=True)
        
        # Matriz de confusión
        conf_matrix = confusion_matrix(self.y_test, y_pred)
        
        self.results['final_evaluation'] = {
            'roc_auc': roc_auc,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix.tolist(),
            'test_size': len(self.y_test),
            'predictions': {
                'y_true': self.y_test.tolist(),
                'y_pred': y_pred.tolist(),
                'y_scores': y_scores.tolist()
            }
        }
        
        self.logger.info(f"Evaluación final completada")
        self.logger.info(f"ROC-AUC: {roc_auc:.4f}")
        self.logger.info(f"Precisión: {class_report['weighted avg']['precision']:.4f}")
        self.logger.info(f"Recall: {class_report['weighted avg']['recall']:.4f}")
        self.logger.info(f"F1-Score: {class_report['weighted avg']['f1-score']:.4f}")
    
    def generate_comprehensive_report(self):
        """
        Genera un reporte comprehensivo del sistema.
        
        Returns:
            Ruta del archivo de reporte
        """
        self.logger.info("Generando reporte comprehensivo...")
        
        # Crear directorio de salida
        output_dir = self.config['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Reporte principal
        report = {
            'timestamp': timestamp,
            'config': self.config,
            'system_components': {
                'feature_engineer': str(type(self.feature_engineer).__name__) if self.feature_engineer else None,
                'class_balancer': str(type(self.class_balancer).__name__) if self.class_balancer else None,
                'ensemble': str(type(self.ensemble).__name__) if self.ensemble else None,
                'hyperparameter_optimizer': str(type(self.hyperparameter_optimizer).__name__) if self.hyperparameter_optimizer else None,
                'validator': str(type(self.validator).__name__) if self.validator else None
            },
            'data_info': {
                'train_shape': self.X_train.shape if self.X_train is not None else None,
                'test_shape': self.X_test.shape if self.X_test is not None else None,
                'train_distribution': dict(Counter(self.y_train)) if self.y_train is not None else None,
                'test_distribution': dict(Counter(self.y_test)) if self.y_test is not None else None
            },
            'results': self.results,
            'summary': self._create_system_summary()
        }
        
        # Guardar reporte
        import json
        report_file = os.path.join(output_dir, f"integrated_system_report_{timestamp}.json")
        
        # Hacer serializable
        report = self._make_json_serializable(report)
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Reporte guardado en: {report_file}")
        
        # Generar visualizaciones
        self._generate_visualizations(output_dir, timestamp)
        
        return report_file
    
    def _create_system_summary(self):
        """
        Crea un resumen del sistema.
        
        Returns:
            Resumen del sistema
        """
        summary = {
            'execution_summary': {},
            'performance_summary': {},
            'recommendations': []
        }
        
        # Resumen de ejecución
        summary['execution_summary'] = {
            'feature_engineering_completed': 'feature_engineering' in self.results and bool(self.results['feature_engineering']),
            'class_balancing_completed': 'class_balancing' in self.results and bool(self.results['class_balancing']),
            'hyperparameter_optimization_completed': 'hyperparameter_optimization' in self.results and bool(self.results['hyperparameter_optimization']),
            'ensemble_training_completed': 'ensemble_training' in self.results and bool(self.results['ensemble_training']),
            'validation_completed': 'validation' in self.results and bool(self.results['validation']),
            'final_evaluation_completed': 'final_evaluation' in self.results and bool(self.results['final_evaluation'])
        }
        
        # Resumen de rendimiento
        if 'final_evaluation' in self.results:
            final_eval = self.results['final_evaluation']
            summary['performance_summary'] = {
                'final_roc_auc': final_eval.get('roc_auc', 0),
                'final_precision': final_eval.get('classification_report', {}).get('weighted avg', {}).get('precision', 0),
                'final_recall': final_eval.get('classification_report', {}).get('weighted avg', {}).get('recall', 0),
                'final_f1': final_eval.get('classification_report', {}).get('weighted avg', {}).get('f1-score', 0)
            }
        
        # Generar recomendaciones
        if summary['performance_summary'].get('final_roc_auc', 0) < 0.8:
            summary['recommendations'].append("Considerar más datos de entrenamiento o características adicionales")
        
        if summary['performance_summary'].get('final_precision', 0) < 0.7:
            summary['recommendations'].append("Ajustar umbrales de clasificación para mejorar precisión")
        
        return summary
    
    def _make_json_serializable(self, obj):
        """
        Convierte objeto a formato serializable JSON.
        
        Args:
            obj: Objeto a convertir
            
        Returns:
            Objeto serializable
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, dict):
            return {self._make_json_serializable(key): self._make_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._make_json_serializable(item) for item in obj]
        elif hasattr(obj, '__dict__') and not isinstance(obj, (str, int, float, bool)):
            return str(obj)
        elif obj is None or isinstance(obj, (str, int, float, bool)):
            return obj
        else:
            return str(obj)
    
    def _generate_visualizations(self, output_dir, timestamp):
        """
        Genera visualizaciones del sistema.
        
        Args:
            output_dir: Directorio de salida
            timestamp: Timestamp para nombres de archivo
        """
        try:
            # Configurar matplotlib
            plt.style.use('default')
            
            # 1. Matriz de confusión
            if 'final_evaluation' in self.results and 'confusion_matrix' in self.results['final_evaluation']:
                plt.figure(figsize=(8, 6))
                conf_matrix = np.array(self.results['final_evaluation']['confusion_matrix'])
                sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                           xticklabels=['Normal', 'Anomalía'],
                           yticklabels=['Normal', 'Anomalía'])
                plt.title('Matriz de Confusión - Sistema Integrado')
                plt.ylabel('Etiqueta Real')
                plt.xlabel('Etiqueta Predicha')
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'confusion_matrix_{timestamp}.png'), dpi=300, bbox_inches='tight')
                plt.close()
            
            # 2. Distribución de scores
            if 'final_evaluation' in self.results and 'predictions' in self.results['final_evaluation']:
                plt.figure(figsize=(10, 6))
                predictions = self.results['final_evaluation']['predictions']
                y_true = np.array(predictions['y_true'])
                y_scores = np.array(predictions['y_scores'])
                
                plt.hist(y_scores[y_true == 0], bins=30, alpha=0.7, label='Normal', color='blue')
                plt.hist(y_scores[y_true == 1], bins=30, alpha=0.7, label='Anomalía', color='red')
                plt.xlabel('Score de Anomalía')
                plt.ylabel('Frecuencia')
                plt.title('Distribución de Scores de Anomalía')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'score_distribution_{timestamp}.png'), dpi=300, bbox_inches='tight')
                plt.close()
            
            self.logger.info("Visualizaciones generadas exitosamente")
            
        except Exception as e:
            self.logger.warning(f"Error generando visualizaciones: {e}")
    
    def run_complete_pipeline(self, X=None, y=None):
        """
        Ejecuta el pipeline completo del sistema.
        
        Args:
            X: Características (opcional, se crea dataset sintético si no se proporciona)
            y: Etiquetas (opcional)
            
        Returns:
            Ruta del reporte generado
        """
        start_time = time.time()
        
        self.logger.info("🚀 INICIANDO PIPELINE COMPLETO DEL SISTEMA INTEGRADO")
        self.logger.info("="*80)
        
        try:
            # 1. Crear o usar dataset
            if X is None or y is None:
                X, y = self.create_synthetic_dataset()
            
            # 2. Preparar datos
            self.prepare_data(X, y)
            
            # 3. Ingeniería de características
            self.engineer_features()
            
            # 4. Balanceamiento de clases
            self.balance_classes()
            
            # 5. Optimización de hiperparámetros
            self.optimize_hyperparameters()
            
            # 6. Entrenamiento del ensemble
            self.train_ensemble()
            
            # 7. Validación del sistema
            self.validate_system()
            
            # 8. Evaluación final
            self.evaluate_final_performance()
            
            # 9. Generar reporte
            report_file = self.generate_comprehensive_report()
            
            # Tiempo total
            total_time = time.time() - start_time
            
            self.logger.info("\n" + "="*80)
            self.logger.info("✅ PIPELINE COMPLETO EJECUTADO EXITOSAMENTE")
            self.logger.info("="*80)
            self.logger.info(f"Tiempo total de ejecución: {total_time:.2f} segundos")
            
            # Mostrar resumen final
            if 'final_evaluation' in self.results:
                final_eval = self.results['final_evaluation']
                self.logger.info(f"\n📊 RENDIMIENTO FINAL:")
                self.logger.info(f"  ROC-AUC: {final_eval['roc_auc']:.4f}")
                if 'classification_report' in final_eval:
                    cr = final_eval['classification_report']['weighted avg']
                    self.logger.info(f"  Precisión: {cr['precision']:.4f}")
                    self.logger.info(f"  Recall: {cr['recall']:.4f}")
                    self.logger.info(f"  F1-Score: {cr['f1-score']:.4f}")
            
            self.logger.info(f"\n📄 Reporte completo guardado en: {report_file}")
            self.logger.info("\n🎉 Sistema de Detección de Ciberataques completamente funcional!")
            
            return report_file
            
        except Exception as e:
            self.logger.error(f"Error en pipeline: {e}")
            import traceback
            traceback.print_exc()
            raise


def main():
    """
    Función principal para ejecutar el sistema integrado.
    """
    try:
        # Configurar logging
        log_config = {
            'level': 'INFO',
            'file': 'logs/integrated_system.log'
        }
        setup_logger(log_config)
        
        # Crear y ejecutar sistema
        system = IntegratedCyberDetectionSystem()
        report_file = system.run_complete_pipeline()
        
        print(f"\n🎯 Sistema ejecutado exitosamente!")
        print(f"📄 Reporte disponible en: {report_file}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error ejecutando sistema: {e}")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)