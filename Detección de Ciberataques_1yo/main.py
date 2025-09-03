#!/usr/bin/env python3
"""Script principal para el sistema de detección de ciberataques híbrido.

Este script integra todos los módulos del sistema para realizar:
- Descarga automática de datasets
- Preprocesamiento de datos
- Entrenamiento de modelos híbridos (VAE + clásicos)
- Evaluación científica
- Generación de visualizaciones
- Exportación de resultados

Autor: Sistema de Detección de Ciberataques
Versión: 1.0.0
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import warnings

# Suprimir warnings innecesarios
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Imports del proyecto
from src.utils.config import ConfigManager
from src.utils.logger import LoggerManager
from src.utils.dataset_downloader import DatasetDownloader
from src.preprocessing import create_data_loader, DataPreprocessor
from src.feature_engineering import AdvancedFeatureEngineer
from src.models import CyberVAE, create_classical_detector
from src.ensemble import HybridEnsembleDetector, AdvancedHybridEnsemble
from src.evaluation import CyberAttackEvaluator
from src.visualization import CyberVisualizationSuite, StatisticalAnalyzer


class CyberAttackDetectionPipeline:
    """Pipeline principal para detección de ciberataques."""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """Inicializa el pipeline.
        
        Args:
            config_path: Ruta al archivo de configuración
        """
        # Cargar configuración
        self.config_manager = ConfigManager(config_path)
        self.config = self.config_manager.config
        
        # Configurar logging
        self.logger_manager = LoggerManager()
        self.logger_manager.setup_logger(self.config.get('logging'))
        self.logger = self.logger_manager.get_logger('main_pipeline')
        
        # Inicializar componentes
        self.downloader = DatasetDownloader(self.config.get('datasets', {}))
        self.preprocessor = None
        self.feature_engineer = None
        self.ensemble_detector = None
        self.evaluator = None
        self.visualizer = None
        self.analyzer = None
        
        # Estado del pipeline
        self.datasets_downloaded = False
        self.data_preprocessed = False
        self.models_trained = False
        
        self.logger.info("Pipeline de detección de ciberataques inicializado")
    
    def download_datasets(self, force_redownload: bool = False) -> bool:
        """Descarga los datasets necesarios.
        
        Args:
            force_redownload: Forzar re-descarga
            
        Returns:
            True si la descarga fue exitosa
        """
        self.logger.info("=== FASE 1: DESCARGA DE DATASETS ===")
        
        try:
            # Verificar estado actual
            status = self.downloader.get_download_status()
            
            # Determinar si necesitamos descargar
            need_download = force_redownload
            for dataset_name, dataset_status in status.items():
                if dataset_status['completion_percentage'] < 100:
                    need_download = True
                    break
            
            if not need_download:
                self.logger.info("Todos los datasets ya están descargados y válidos")
                self.datasets_downloaded = True
                return True
            
            # Limpiar archivos inválidos
            self.logger.info("Limpiando archivos inválidos...")
            cleaned = self.downloader.clean_invalid_files()
            if any(cleaned.values()):
                self.logger.info(f"Archivos limpiados: {cleaned}")
            
            # Descargar datasets
            self.logger.info("Iniciando descarga de datasets...")
            results = self.downloader.download_all_datasets(force_redownload=force_redownload)
            
            # Verificar resultados
            success = True
            for dataset_name, dataset_results in results.items():
                dataset_success = all(dataset_results.values()) if dataset_results else False
                if not dataset_success:
                    self.logger.warning(f"Descarga incompleta para {dataset_name}")
                    success = False
            
            if success:
                self.logger.info("✓ Descarga de datasets completada exitosamente")
                self.datasets_downloaded = True
            else:
                self.logger.error("✗ Algunos datasets no se descargaron correctamente")
            
            # Mostrar estado final
            self.downloader.print_download_status()
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error en descarga de datasets: {e}")
            return False
    
    def preprocess_data(self, dataset_name: str = 'cicids2017') -> bool:
        """Preprocesa los datos del dataset especificado.
        
        Args:
            dataset_name: Nombre del dataset a procesar
            
        Returns:
            True si el preprocesamiento fue exitoso
        """
        self.logger.info(f"=== FASE 2: PREPROCESAMIENTO DE DATOS ({dataset_name.upper()}) ===")
        
        try:
            # Crear data loader
            self.logger.info(f"Cargando dataset {dataset_name}...")
            
            # Obtener ruta del dataset
            datasets_config = self.config.get('datasets', {})
            if dataset_name == 'cicids2017':
                data_path = datasets_config.get('cicids2017', {}).get('data_path', 'data/raw/cicids2017')
            elif dataset_name == 'unsw_nb15':
                data_path = datasets_config.get('unsw_nb15', {}).get('data_path', 'data/raw/unsw_nb15')
            else:
                data_path = f'data/raw/{dataset_name}'
            
            data_loader = create_data_loader(dataset_name, data_path)
            
            # Cargar datos
            start_time = time.time()
            data = data_loader.load_data()
            load_time = time.time() - start_time
            
            self.logger.info(f"Dataset cargado en {load_time:.2f}s")
            self.logger.info(f"Forma de los datos: {data.shape}")
            self.logger.info(f"Columnas: {list(data.columns)}")
            
            # Crear y configurar preprocessor
            self.preprocessor = DataPreprocessor(self.config.get('preprocessing', {}))
            
            # Separar características y etiquetas
            X = data.drop(columns=['label']) if 'label' in data.columns else data.iloc[:, :-1]
            y = data['label'] if 'label' in data.columns else data.iloc[:, -1]
            
            # Preprocesamiento inicial
            self.logger.info("Aplicando preprocesamiento inicial...")
            start_time = time.time()
            X_processed, y_processed = self.preprocessor.fit_transform(X, y)
            processing_time = time.time() - start_time
            self.logger.info(f"Preprocesamiento inicial completado en {processing_time:.2f}s")
            
            # === INGENIERÍA DE CARACTERÍSTICAS AVANZADA ===
            self.logger.info("=== APLICANDO INGENIERÍA DE CARACTERÍSTICAS AVANZADA ===")
            
            # Crear feature engineer
            self.feature_engineer = AdvancedFeatureEngineer(
                config=self.config.get('feature_engineering', {})
            )
            
            # Análisis de importancia de características
            self.logger.info("Analizando importancia de características...")
            start_time = time.time()
            
            feature_names = list(X.columns) if hasattr(X, 'columns') else None
            importance_scores = self.feature_engineer.analyze_feature_importance(
                X_processed, y_processed, feature_names
            )
            
            analysis_time = time.time() - start_time
            self.logger.info(f"Análisis de importancia completado en {analysis_time:.2f}s")
            
            # Selección de características
            self.logger.info("Seleccionando características óptimas...")
            start_time = time.time()
            
            # Usar selección combinada con umbral adaptativo
            n_features_target = min(int(X_processed.shape[1] * 0.8), 100)  # Máximo 100 características
            X_selected, selected_indices = self.feature_engineer.select_features(
                X_processed, y_processed, 
                method='combined',
                n_features=n_features_target
            )
            
            selection_time = time.time() - start_time
            self.logger.info(f"Selección de características completada en {selection_time:.2f}s")
            self.logger.info(f"Características: {X_processed.shape[1]} -> {X_selected.shape[1]}")
            
            # Transformación avanzada de características
            self.logger.info("Aplicando transformaciones avanzadas...")
            start_time = time.time()
            
            # Aplicar transformación robusta
            X_transformed = self.feature_engineer.transform_features(
                X_selected, method='robust'
            )
            
            transform_time = time.time() - start_time
            self.logger.info(f"Transformaciones aplicadas en {transform_time:.2f}s")
            
            # Usar características transformadas como resultado final
            X_processed = X_transformed
            
            # Generar reporte de feature engineering
            feature_report = self.feature_engineer.get_feature_report()
            self.logger.info("Reporte de características generado")
            
            # Log de estadísticas importantes
            if 'importance_stats' in feature_report:
                stats = feature_report['importance_stats']
                self.logger.info(f"Top 5 características más importantes:")
                for i, feat in enumerate(stats['top_10_features'][:5]):
                    self.logger.info(f"  {i+1}. {feat['name']}: {feat['score']:.4f}")
            
            # Dividir datos
            self.logger.info("Dividiendo datos en train/val/test...")
            X_train, X_val, X_test, y_train, y_val, y_test = self.preprocessor.split_data(X_processed, y_processed)
            
            # Crear diccionario de splits
            splits = {
                'train': {'X': X_train, 'y': y_train},
                'val': {'X': X_val, 'y': y_val},
                'test': {'X': X_test, 'y': y_test}
            }
            
            # Guardar información de splits
            for split_name, split_data in splits.items():
                self.logger.info(f"{split_name}: {split_data['X'].shape[0]} muestras")
                if 'y' in split_data:
                    normal_count = (split_data['y'] == 0).sum()
                    anomaly_count = (split_data['y'] == 1).sum()
                    self.logger.info(f"  Normal: {normal_count}, Anomalías: {anomaly_count}")
            
            # Guardar preprocessor y feature engineer
            models_dir = Path(self.config.get('output', {}).get('models_dir', 'models'))
            models_dir.mkdir(parents=True, exist_ok=True)
            
            # Guardar preprocessor
            preprocessor_path = models_dir / 'preprocessor.pkl'
            self.preprocessor.save_preprocessor(preprocessor_path)
            self.logger.info(f"Preprocessor guardado en: {preprocessor_path}")
            
            # Guardar feature engineer
            feature_engineer_path = models_dir / 'feature_engineer'
            self.feature_engineer.save_feature_engineering(str(feature_engineer_path))
            self.logger.info(f"Feature engineer guardado en: {feature_engineer_path}")
            
            # Guardar reporte de características
            feature_report_path = models_dir / f'feature_report_{dataset_name}.json'
            import json
            with open(feature_report_path, 'w') as f:
                json.dump(feature_report, f, indent=2, default=str)
            self.logger.info(f"Reporte de características guardado en: {feature_report_path}")
            
            # Guardar splits procesados
            processed_dir = Path(self.config.get('datasets', {}).get('processed_data_dir', 'data/processed'))
            processed_dir.mkdir(parents=True, exist_ok=True)
            
            for split_name, split_data in splits.items():
                split_path = processed_dir / f"{dataset_name}_{split_name}.pkl"
                import pickle
                with open(split_path, 'wb') as f:
                    pickle.dump(split_data, f)
                self.logger.info(f"Split {split_name} guardado en: {split_path}")
            
            self.data_preprocessed = True
            self.logger.info("✓ Preprocesamiento completado exitosamente")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error en preprocesamiento: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
    
    def train_models(self, dataset_name: str = 'cicids2017') -> bool:
        """Entrena los modelos del ensemble híbrido.
        
        Args:
            dataset_name: Nombre del dataset
            
        Returns:
            True si el entrenamiento fue exitoso
        """
        self.logger.info("=== FASE 3: ENTRENAMIENTO DE MODELOS ===")
        
        try:
            # Cargar datos procesados
            processed_dir = Path(self.config.get('datasets', {}).get('processed_data_dir', 'data/processed'))
            
            import pickle
            with open(processed_dir / f"{dataset_name}_train.pkl", 'rb') as f:
                train_data = pickle.load(f)
            with open(processed_dir / f"{dataset_name}_val.pkl", 'rb') as f:
                val_data = pickle.load(f)
            
            X_train, y_train = train_data['X'], train_data.get('y')
            X_val, y_val = val_data['X'], val_data.get('y')
            
            self.logger.info(f"Datos de entrenamiento: {X_train.shape}")
            self.logger.info(f"Datos de validación: {X_val.shape}")
            
            # Crear ensemble detector avanzado
            self.ensemble_detector = AdvancedHybridEnsemble(
                config=self.config.get('ensemble', {})
            )
            
            # Crear y entrenar VAE
            self.logger.info("Creando modelo VAE...")
            vae_config = self.config.get('models', {}).get('vae', {})
            input_dim = X_train.shape[1]
            
            vae = CyberVAE(input_dim, vae_config)
            
            # Entrenar VAE
            self.logger.info("Entrenando VAE...")
            epochs = vae_config.get('epochs', 100)
            batch_size = vae_config.get('batch_size', 256)
            
            # Convertir a float32 para compatibilidad con TensorFlow
            X_train_f32 = X_train.astype('float32')
            X_val_f32 = X_val.astype('float32')
            
            vae.train(X_train_f32, X_val_f32, epochs=epochs, batch_size=batch_size)
            
            # Agregar VAE entrenado al ensemble
            self.ensemble_detector.add_vae_detector(vae)
            
            # Crear y agregar detectores clásicos
            classical_configs = self.config.get('models', {}).get('classical', {})
            
            for detector_name, detector_config in classical_configs.items():
                if detector_config.get('enabled', True):
                    self.logger.info(f"Creando detector {detector_name}...")
                    detector = create_classical_detector(detector_name, detector_config)
                    self.ensemble_detector.add_classical_detector(detector_name, detector)
            
            # Entrenar ensemble
            self.logger.info("Entrenando ensemble híbrido...")
            start_time = time.time()
            
            self.ensemble_detector.fit(X_train, y_train)
            
            training_time = time.time() - start_time
            self.logger.info(f"Entrenamiento completado en {training_time:.2f}s")
            
            # Guardar modelos
            models_dir = Path(self.config.get('output', {}).get('models_dir', 'models'))
            models_dir.mkdir(parents=True, exist_ok=True)
            
            ensemble_path = models_dir / 'ensemble_detector'
            self.ensemble_detector.save_ensemble(str(ensemble_path))
            self.logger.info(f"Ensemble guardado en: {ensemble_path}")
            
            self.models_trained = True
            self.logger.info("✓ Entrenamiento de modelos completado exitosamente")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error en entrenamiento: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
    
    def evaluate_models(self, dataset_name: str = 'cicids2017') -> bool:
        """Evalúa los modelos entrenados.
        
        Args:
            dataset_name: Nombre del dataset
            
        Returns:
            True si la evaluación fue exitosa
        """
        self.logger.info("=== FASE 4: EVALUACIÓN DE MODELOS ===")
        
        try:
            # Cargar preprocesador si no existe
            if not hasattr(self, 'preprocessor') or self.preprocessor is None:
                self.logger.info("Cargando preprocesador...")
                preprocessor_path = Path(self.config.get('output', {}).get('models_dir', 'models')) / 'preprocessor.pkl'
                if not preprocessor_path.exists():
                    raise FileNotFoundError(f"No se encontró preprocesador en: {preprocessor_path}")
                
                from src.preprocessing.preprocessor import DataPreprocessor
                self.preprocessor = DataPreprocessor.load_preprocessor(preprocessor_path)
                self.logger.info("Preprocesador cargado exitosamente")
            
            # Cargar feature engineer si no existe
            if not hasattr(self, 'feature_engineer') or self.feature_engineer is None:
                self.logger.info("Cargando feature engineer...")
                models_dir = Path(self.config.get('output', {}).get('models_dir', 'models'))
                feature_engineer_path = models_dir / 'feature_engineer'
                
                feature_engineer_file = Path(str(feature_engineer_path) + '_feature_engineer.pkl')
                if not feature_engineer_file.exists():
                    self.logger.warning(f"No se encontró feature engineer en: {feature_engineer_file}")
                    self.logger.warning("Continuando sin feature engineering avanzado...")
                    self.feature_engineer = None
                else:
                    self.feature_engineer = AdvancedFeatureEngineer.load_feature_engineering(str(feature_engineer_path))
                    self.logger.info("Feature engineer cargado exitosamente")
            
            # Cargar datos de test sin procesar y aplicar preprocesador
            self.logger.info(f"Cargando datos de test sin procesar para {dataset_name}...")
            
            # Obtener ruta del dataset
            datasets_config = self.config.get('datasets', {})
            if dataset_name == 'cicids2017':
                data_path = datasets_config.get('cicids2017', {}).get('data_path', 'data/raw/cicids2017')
            elif dataset_name == 'unsw_nb15':
                data_path = datasets_config.get('unsw_nb15', {}).get('data_path', 'data/raw/unsw_nb15')
            else:
                data_path = f'data/raw/{dataset_name}'
            
            from src.preprocessing.data_loader import create_data_loader
            data_loader = create_data_loader(dataset_name, data_path)
            
            # Cargar datos completos
            data = data_loader.load_data()
            
            # Separar características y etiquetas
            X = data.drop(columns=['label']) if 'label' in data.columns else data.iloc[:, :-1]
            y = data['label'] if 'label' in data.columns else data.iloc[:, -1]
            
            # Aplicar solo transform (no fit_transform) ya que el preprocesador ya está entrenado
            X_processed = self.preprocessor.transform(X)
            y_processed = y
            
            # Aplicar feature engineering si está disponible
            if self.feature_engineer is not None:
                self.logger.info("Aplicando feature engineering a datos de test...")
                
                # Aplicar selección de características usando los índices guardados
                if 'combined' in self.feature_engineer.selected_features:
                    selected_indices = self.feature_engineer.selected_features['combined']
                    X_processed = X_processed[:, selected_indices]
                    self.logger.info(f"Características seleccionadas aplicadas: {len(selected_indices)} features")
                
                # Aplicar transformaciones usando los transformadores entrenados
                if 'robust_scaler' in self.feature_engineer.fitted_transformers:
                    scaler = self.feature_engineer.fitted_transformers['robust_scaler']
                    X_processed = scaler.transform(X_processed)
                    self.logger.info("Transformación robusta aplicada")
            
            # Dividir datos usando el mismo método que en entrenamiento
            _, _, X_test, _, _, y_test = self.preprocessor.split_data(X_processed, y_processed)
            
            self.logger.info(f"Datos de test procesados: {X_test.shape}")
            
            # Cargar ensemble si no existe (modo evaluate-only)
            if not hasattr(self, 'ensemble_detector') or self.ensemble_detector is None:
                self.logger.info("Cargando ensemble entrenado...")
                models_dir = Path(self.config.get('output', {}).get('models_dir', 'models'))
                ensemble_path = models_dir / 'ensemble_detector'
                
                ensemble_config_path = Path(str(ensemble_path) + '_ensemble_config.pkl')
                if not ensemble_config_path.exists():
                    raise FileNotFoundError(f"No se encontró ensemble entrenado en: {ensemble_config_path}")
                
                self.ensemble_detector = AdvancedHybridEnsemble.load_ensemble(str(ensemble_path))
                self.logger.info("Ensemble cargado exitosamente")
            
            # Crear evaluador
            self.evaluator = CyberAttackEvaluator(
                config=self.config.get('evaluation', {})
            )
            
            # Evaluar ensemble
            self.logger.info("Evaluando ensemble híbrido...")
            start_time = time.time()
            
            results = self.evaluator.evaluate_single_detector(
                'Hybrid_Ensemble',
                self.ensemble_detector, 
                X_test, y_test
            )
            
            eval_time = time.time() - start_time
            self.logger.info(f"Evaluación completada en {eval_time:.2f}s")
            
            # Evaluar detectores individuales
            individual_results = {}
            
            # VAE individual
            if self.ensemble_detector.vae_detector is not None:
                self.logger.info("Evaluando VAE individual...")
                vae_detector = self.ensemble_detector.vae_detector
                individual_results['VAE'] = self.evaluator.evaluate_single_detector(
                    'VAE', vae_detector, X_test, y_test
                )
            
            # Detectores clásicos individuales
            for name, detector in self.ensemble_detector.classical_detectors.items():
                self.logger.info(f"Evaluando {name} individual...")
                individual_results[name] = self.evaluator.evaluate_single_detector(
                    name, detector, X_test, y_test
                )
            
            # Comparar todos los detectores
            all_detectors = {'Hybrid_Ensemble': self.ensemble_detector}
            if self.ensemble_detector.vae_detector is not None:
                all_detectors['VAE'] = self.ensemble_detector.vae_detector
            all_detectors.update(self.ensemble_detector.classical_detectors)
            
            self.logger.info("Comparando todos los detectores...")
            comparison_results = self.evaluator.evaluate_multiple_detectors(
                all_detectors, X_test, y_test, dataset_name=dataset_name
            )
            
            # Generar reporte científico
            self.logger.info("Generando reporte científico...")
            report = self.evaluator.generate_scientific_report(
                dataset_name=dataset_name,
                output_format='json'
            )
            
            # Guardar resultados
            results_dir = Path(self.config.get('output', {}).get('results_dir', 'results'))
            results_dir.mkdir(parents=True, exist_ok=True)
            
            # Exportar en múltiples formatos
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            
            # JSON
            json_path = self.evaluator.export_results(format='json')
            
            # CSV
            csv_path = self.evaluator.export_results(format='csv')
            
            self.logger.info(f"Resultados exportados:")
            self.logger.info(f"  Reporte científico: {report}")
            self.logger.info(f"  JSON: {json_path}")
            self.logger.info(f"  CSV: {csv_path}")
            
            # Mostrar resumen de métricas
            self.logger.info("\n=== RESUMEN DE RESULTADOS ===")
            for detector_name, metrics in comparison_results.items():
                if 'binary_metrics' in metrics:
                    bm = metrics['binary_metrics']
                    self.logger.info(f"{detector_name}:")
                    self.logger.info(f"  Precision: {bm['precision']:.4f}")
                    self.logger.info(f"  Recall: {bm['recall']:.4f}")
                    self.logger.info(f"  F1-Score: {bm['f1_score']:.4f}")
                    self.logger.info(f"  ROC-AUC: {bm['roc_auc']:.4f}")
            
            self.logger.info("✓ Evaluación completada exitosamente")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error en evaluación: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
    
    def generate_visualizations(self, dataset_name: str = 'cicids2017') -> bool:
        """Genera visualizaciones científicas.
        
        Args:
            dataset_name: Nombre del dataset
            
        Returns:
            True si la generación fue exitosa
        """
        self.logger.info("=== FASE 5: GENERACIÓN DE VISUALIZACIONES ===")
        
        try:
            # Cargar preprocesador si no existe
            if not hasattr(self, 'preprocessor') or self.preprocessor is None:
                self.logger.info("Cargando preprocesador...")
                preprocessor_path = Path(self.config.get('output', {}).get('models_dir', 'models')) / 'preprocessor.pkl'
                if not preprocessor_path.exists():
                    raise FileNotFoundError(f"No se encontró preprocesador en: {preprocessor_path}")
                
                from src.preprocessing.preprocessor import DataPreprocessor
                self.preprocessor = DataPreprocessor.load_preprocessor(preprocessor_path)
                self.logger.info("Preprocesador cargado exitosamente")
            
            # Cargar datos de test sin procesar y aplicar preprocesador
            self.logger.info(f"Cargando datos de test sin procesar para {dataset_name}...")
            
            # Obtener ruta del dataset
            datasets_config = self.config.get('datasets', {})
            if dataset_name == 'cicids2017':
                data_path = datasets_config.get('cicids2017', {}).get('data_path', 'data/raw/cicids2017')
            elif dataset_name == 'unsw_nb15':
                data_path = datasets_config.get('unsw_nb15', {}).get('data_path', 'data/raw/unsw_nb15')
            else:
                data_path = f'data/raw/{dataset_name}'
            
            from src.preprocessing.data_loader import create_data_loader
            data_loader = create_data_loader(dataset_name, data_path)
            
            # Cargar datos completos
            data = data_loader.load_data()
            
            # Separar características y etiquetas
            X = data.drop(columns=['label']) if 'label' in data.columns else data.iloc[:, :-1]
            y = data['label'] if 'label' in data.columns else data.iloc[:, -1]
            
            # Aplicar solo transform (no fit_transform) ya que el preprocesador ya está entrenado
            X_processed = self.preprocessor.transform(X)
            y_processed = y
            
            # Dividir datos usando el mismo método que en entrenamiento
            _, _, X_test, _, _, y_test = self.preprocessor.split_data(X_processed, y_processed)
            
            self.logger.info(f"Datos de test procesados: {X_test.shape}")
            
            # Crear visualizador
            self.visualizer = CyberVisualizationSuite(
                config=self.config.get('visualization', {})
            )
            
            # Crear analizador estadístico
            self.analyzer = StatisticalAnalyzer()
            
            # Directorio de salida
            viz_dir = Path(self.config.get('output', {}).get('plots_dir', 'plots'))
            viz_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            
            # Cargar ensemble si no existe (modo visualize-only)
            if not hasattr(self, 'ensemble_detector') or self.ensemble_detector is None:
                self.logger.info("Cargando ensemble entrenado...")
                models_dir = Path(self.config.get('output', {}).get('models_dir', 'models'))
                ensemble_path = models_dir / 'ensemble_detector'
                
                ensemble_config_path = Path(str(ensemble_path) + '_ensemble_config.pkl')
                if not ensemble_config_path.exists():
                    raise FileNotFoundError(f"No se encontró ensemble entrenado en: {ensemble_config_path}")
                
                from src.ensemble import AdvancedHybridEnsemble
                self.ensemble_detector = AdvancedHybridEnsemble.load_ensemble(str(ensemble_path))
                self.logger.info("Ensemble cargado exitosamente")
            
            # Obtener predicciones del ensemble
            self.logger.info("Obteniendo predicciones para visualizaciones...")
            y_pred = self.ensemble_detector.predict(X_test)
            y_scores = self.ensemble_detector.decision_function(X_test)
            
            # 1. Matriz de confusión
            self.logger.info("Generando matriz de confusión...")
            cm_path = viz_dir / f'confusion_matrix_{timestamp}.png'
            self.visualizer.plot_confusion_matrix(
                y_test, y_pred, 
                title='Hybrid Ensemble - Confusion Matrix',
                save_path=cm_path
            )
            
            # 2. Curvas ROC
            self.logger.info("Generando curvas ROC...")
            roc_path = viz_dir / f'roc_curves_{timestamp}.png'
            
            # Obtener scores de todos los detectores
            detectors_results = {}
            
            # Ensemble completo
            detectors_results['Hybrid_Ensemble'] = {
                'y_true': y_test,
                'y_scores': y_scores
            }
            
            # VAE individual
            if self.ensemble_detector.vae_detector is not None:
                vae_scores = self.ensemble_detector.vae_detector.compute_anomaly_scores(X_test)
                detectors_results['VAE'] = {
                    'y_true': y_test,
                    'y_scores': vae_scores
                }
            
            # Detectores clásicos individuales
            for name, detector in self.ensemble_detector.classical_detectors.items():
                detector_scores = detector.decision_function(X_test)
                detectors_results[name] = {
                    'y_true': y_test,
                    'y_scores': detector_scores
                }
            
            self.visualizer.plot_roc_curves(
                detectors_results,
                title='ROC Curves Comparison',
                save_path=roc_path
            )
            
            # 3. Curvas Precision-Recall
            self.logger.info("Generando curvas Precision-Recall...")
            pr_path = viz_dir / f'precision_recall_{timestamp}.png'
            self.visualizer.plot_precision_recall_curves(
                detectors_results,
                title='Precision-Recall Curves',
                save_path=pr_path
            )
            
            # 4. Distribución de scores de anomalía
            self.logger.info("Generando distribución de scores...")
            dist_path = viz_dir / f'anomaly_scores_distribution_{timestamp}.png'
            
            # Separar scores por clase
            normal_mask = y_test == 0
            anomaly_mask = y_test == 1
            scores_normal = y_scores[normal_mask]
            scores_anomaly = y_scores[anomaly_mask]
            
            self.visualizer.plot_anomaly_score_distribution(
                scores_normal, scores_anomaly,
                detector_name='Hybrid Ensemble',
                save_path=dist_path
            )
            
            # 5. Análisis t-SNE
            self.logger.info("Generando análisis t-SNE...")
            tsne_path = viz_dir / f'tsne_analysis_{timestamp}.png'
            
            # Usar representación latente del VAE si está disponible
            if self.ensemble_detector.vae_detector is not None:
                vae = self.ensemble_detector.vae_detector
                latent_repr = vae.encode(X_test)
                
                # Convertir a numpy array si es necesario
                if hasattr(latent_repr, 'numpy'):
                    latent_repr = latent_repr.numpy()
                elif not isinstance(latent_repr, np.ndarray):
                    latent_repr = np.array(latent_repr)
                
                # Asegurar que tenga 2 dimensiones (samples, features)
                if len(latent_repr.shape) > 2:
                    latent_repr = latent_repr.reshape(latent_repr.shape[0], -1)
                
                self.logger.info(f"Forma de representación latente: {latent_repr.shape}")
                
                self.visualizer.plot_tsne_analysis(
                    X_test, y_test,
                    latent_representations=latent_repr,
                    title='t-SNE Analysis - VAE Latent Space',
                    save_path=tsne_path
                )
            else:
                # Usar datos originales con muestreo
                sample_size = min(5000, X_test.shape[0])
                indices = np.random.choice(X_test.shape[0], sample_size, replace=False)
                self.visualizer.plot_tsne_analysis(
                    X_test[indices], y_test[indices],
                    title='t-SNE Analysis - Original Features',
                    save_path=tsne_path
                )
            
            # 6. Comparación de rendimiento
            self.logger.info("Generando comparación de rendimiento...")
            perf_path = viz_dir / f'performance_comparison_{timestamp}.png'
            
            # Calcular métricas para todos los detectores
            from src.evaluation.metrics import AnomalyDetectionMetrics
            metrics_calc = AnomalyDetectionMetrics()
            
            performance_data = {}
            for name, detector_data in detectors_results.items():
                scores = detector_data['y_scores']
                pred = (scores > 0).astype(int)
                metrics = metrics_calc.compute_binary_metrics(y_test, pred, scores)
                performance_data[name] = metrics
            
            # Convertir a DataFrame
            import pandas as pd
            performance_df = pd.DataFrame(performance_data).T
            
            self.visualizer.plot_performance_comparison(
                performance_df,
                title='Performance Comparison - All Detectors',
                save_path=perf_path
            )
            
            # 7. Análisis estadístico
            self.logger.info("Generando análisis estadístico...")
            
            # Análisis de distribución de scores
            score_analysis = self.analyzer.analyze_score_distributions(
                y_scores, y_test
            )
            
            # Análisis de importancia de features
            feature_analysis = self.analyzer.analyze_feature_importance(
                X_test, y_test
            )
            
            # Generar reporte estadístico
            # Primero necesitamos crear los análisis requeridos
            scores_normal = y_scores[y_test == 0]
            scores_anomaly = y_scores[y_test == 1]
            
            analysis_results = {
                'score_distribution_analysis': self.analyzer.analyze_score_distributions(
                    scores_normal, scores_anomaly
                )
            }
            
            stat_report = self.analyzer.generate_statistical_report(analysis_results)
            
            # Guardar reporte estadístico
            stat_path = viz_dir / f'statistical_analysis_{timestamp}.json'
            import json
            with open(stat_path, 'w') as f:
                json.dump(stat_report, f, indent=2, default=str)
            
            # 8. Dashboard interactivo
            self.logger.info("Generando dashboard interactivo...")
            dashboard_path = viz_dir / f'interactive_dashboard_{timestamp}.html'
            
            self.visualizer.create_interactive_dashboard(
                detectors_results,
                save_path=dashboard_path
            )
            
            self.logger.info(f"Visualizaciones generadas:")
            self.logger.info(f"  Confusion Matrix: {cm_path}")
            self.logger.info(f"  ROC Curves: {roc_path}")
            self.logger.info(f"  Precision-Recall: {pr_path}")
            self.logger.info(f"  Score Distribution: {dist_path}")
            self.logger.info(f"  t-SNE Analysis: {tsne_path}")
            self.logger.info(f"  Performance Comparison: {perf_path}")
            self.logger.info(f"  Statistical Analysis: {stat_path}")
            self.logger.info(f"  Interactive Dashboard: {dashboard_path}")
            
            self.logger.info("✓ Generación de visualizaciones completada exitosamente")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error en generación de visualizaciones: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
    
    def run_full_pipeline(self, dataset_name: str = 'cicids2017', 
                         force_redownload: bool = False) -> bool:
        """Ejecuta el pipeline completo.
        
        Args:
            dataset_name: Nombre del dataset
            force_redownload: Forzar re-descarga
            
        Returns:
            True si todo el pipeline fue exitoso
        """
        self.logger.info("\n" + "=" * 80)
        self.logger.info("INICIANDO PIPELINE COMPLETO DE DETECCIÓN DE CIBERATAQUES")
        self.logger.info("=" * 80)
        
        start_time = time.time()
        
        # Fase 1: Descarga de datasets
        if not self.download_datasets(force_redownload):
            self.logger.error("Pipeline abortado: Error en descarga de datasets")
            return False
        
        # Fase 2: Preprocesamiento
        if not self.preprocess_data(dataset_name):
            self.logger.error("Pipeline abortado: Error en preprocesamiento")
            return False
        
        # Fase 3: Entrenamiento
        if not self.train_models(dataset_name):
            self.logger.error("Pipeline abortado: Error en entrenamiento")
            return False
        
        # Fase 4: Evaluación
        if not self.evaluate_models(dataset_name):
            self.logger.error("Pipeline abortado: Error en evaluación")
            return False
        
        # Fase 5: Visualizaciones
        if not self.generate_visualizations(dataset_name):
            self.logger.error("Pipeline abortado: Error en visualizaciones")
            return False
        
        total_time = time.time() - start_time
        
        self.logger.info("\n" + "=" * 80)
        self.logger.info("PIPELINE COMPLETADO EXITOSAMENTE")
        self.logger.info(f"Tiempo total: {total_time:.2f} segundos ({total_time/60:.2f} minutos)")
        self.logger.info("=" * 80)
        
        return True


def main():
    """Función principal del script."""
    parser = argparse.ArgumentParser(
        description='Sistema de Detección de Ciberataques Híbrido',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python main.py --full-pipeline                    # Pipeline completo
  python main.py --download-only                    # Solo descargar datasets
  python main.py --preprocess-only --dataset unsw_nb15  # Solo preprocesar
  python main.py --train-only                       # Solo entrenar modelos
  python main.py --evaluate-only                    # Solo evaluar
  python main.py --visualize-only                   # Solo generar visualizaciones
  python main.py --status                           # Ver estado de datasets
        """
    )
    
    # Argumentos principales
    parser.add_argument('--config', default='config.yaml',
                       help='Ruta al archivo de configuración')
    parser.add_argument('--dataset', choices=['cicids2017', 'unsw_nb15'], 
                       default='cicids2017',
                       help='Dataset a utilizar')
    
    # Modos de ejecución
    parser.add_argument('--full-pipeline', action='store_true',
                       help='Ejecutar pipeline completo')
    parser.add_argument('--download-only', action='store_true',
                       help='Solo descargar datasets')
    parser.add_argument('--preprocess-only', action='store_true',
                       help='Solo preprocesar datos')
    parser.add_argument('--train-only', action='store_true',
                       help='Solo entrenar modelos')
    parser.add_argument('--evaluate-only', action='store_true',
                       help='Solo evaluar modelos')
    parser.add_argument('--visualize-only', action='store_true',
                       help='Solo generar visualizaciones')
    parser.add_argument('--status', action='store_true',
                       help='Mostrar estado de datasets')
    
    # Opciones adicionales
    parser.add_argument('--force-redownload', action='store_true',
                       help='Forzar re-descarga de datasets')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Modo verbose')
    
    args = parser.parse_args()
    
    # Configurar logging básico
    import logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format='%(asctime)s - %(levelname)s - %(message)s')
    
    try:
        # Crear pipeline
        pipeline = CyberAttackDetectionPipeline(args.config)
        
        # Ejecutar según argumentos
        if args.status:
            pipeline.downloader.print_download_status()
            return
        
        if args.full_pipeline:
            success = pipeline.run_full_pipeline(args.dataset, args.force_redownload)
        elif args.download_only:
            success = pipeline.download_datasets(args.force_redownload)
        elif args.preprocess_only:
            success = pipeline.preprocess_data(args.dataset)
        elif args.train_only:
            success = pipeline.train_models(args.dataset)
        elif args.evaluate_only:
            success = pipeline.evaluate_models(args.dataset)
        elif args.visualize_only:
            success = pipeline.generate_visualizations(args.dataset)
        else:
            # Por defecto, ejecutar pipeline completo
            success = pipeline.run_full_pipeline(args.dataset, args.force_redownload)
        
        if success:
            print("\n✓ Operación completada exitosamente")
            sys.exit(0)
        else:
            print("\n✗ Operación falló")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\nOperación cancelada por el usuario")
        sys.exit(1)
    except Exception as e:
        print(f"\nError inesperado: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    # Importar numpy para visualizaciones
    import numpy as np
    main()