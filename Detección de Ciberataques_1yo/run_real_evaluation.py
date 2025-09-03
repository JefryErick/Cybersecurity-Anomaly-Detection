#!/usr/bin/env python3
"""
Script para evaluar el sistema de detección con datos reales ya procesados.
Este script usa los datos CICIDS2017 y UNSW-NB15 que ya están disponibles.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Añadir el directorio src al path
sys.path.append(str(Path(__file__).parent / 'src'))

from utils.logger import setup_logger, get_logger
from utils.config import ConfigManager

def load_processed_data(dataset_name):
    """Carga datos ya procesados."""
    data_dir = Path('data/processed')
    
    train_file = data_dir / f'{dataset_name}_train.pkl'
    test_file = data_dir / f'{dataset_name}_test.pkl'
    val_file = data_dir / f'{dataset_name}_val.pkl'
    
    if not all([train_file.exists(), test_file.exists(), val_file.exists()]):
        raise FileNotFoundError(f"Archivos procesados no encontrados para {dataset_name}")
    
    with open(train_file, 'rb') as f:
        train_data = pickle.load(f)
    with open(test_file, 'rb') as f:
        test_data = pickle.load(f)
    with open(val_file, 'rb') as f:
        val_data = pickle.load(f)
    
    return train_data, test_data, val_data

def evaluate_single_detector(detector, X_train, y_train, X_test, y_test, detector_name):
    """Evalúa un detector individual."""
    logger = get_logger("evaluation")
    
    try:
        # Entrenar el detector
        if detector_name == 'isolation_forest':
            detector.fit(X_train)
            # Para Isolation Forest, -1 es anomalía, 1 es normal
            y_pred = detector.predict(X_test)
            y_pred_binary = (y_pred == -1).astype(int)
            
            # Obtener scores para ROC-AUC
            scores = detector.decision_function(X_test)
            # Invertir scores para que valores más altos indiquen anomalías
            scores = -scores
            
        elif detector_name == 'one_class_svm':
            detector.fit(X_train)
            y_pred = detector.predict(X_test)
            y_pred_binary = (y_pred == -1).astype(int)
            
            scores = detector.decision_function(X_test)
            scores = -scores
            
        elif detector_name == 'dbscan':
            # DBSCAN no necesita entrenamiento separado
            y_pred = detector.fit_predict(X_test)
            # En DBSCAN, -1 son outliers (anomalías)
            y_pred_binary = (y_pred == -1).astype(int)
            
            # Para DBSCAN, usar distancia al cluster más cercano como score
            from sklearn.neighbors import NearestNeighbors
            nn = NearestNeighbors(n_neighbors=5)
            nn.fit(X_test[y_pred != -1])  # Fit solo en puntos no-outliers
            distances, _ = nn.kneighbors(X_test)
            scores = distances.mean(axis=1)
        
        # Calcular métricas
        if len(np.unique(y_test)) > 1 and len(np.unique(y_pred_binary)) > 1:
            roc_auc = roc_auc_score(y_test, scores)
        else:
            roc_auc = 0.5
            
        precision = precision_score(y_test, y_pred_binary, zero_division=0)
        recall = recall_score(y_test, y_pred_binary, zero_division=0)
        f1 = f1_score(y_test, y_pred_binary, zero_division=0)
        
        results = {
            'detector': detector_name,
            'roc_auc': roc_auc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': y_pred_binary,
            'scores': scores
        }
        
        logger.info(f"{detector_name} - ROC-AUC: {roc_auc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        return results
        
    except Exception as e:
        logger.error(f"Error evaluando {detector_name}: {e}")
        return {
            'detector': detector_name,
            'roc_auc': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0,
            'error': str(e)
        }

def create_ensemble_prediction(results_list, X_test, y_test):
    """Crea predicción ensemble simple."""
    logger = get_logger("ensemble")
    
    try:
        # Obtener todas las predicciones válidas
        valid_predictions = []
        valid_scores = []
        
        for result in results_list:
            if 'predictions' in result and 'scores' in result:
                valid_predictions.append(result['predictions'])
                valid_scores.append(result['scores'])
        
        if not valid_predictions:
            logger.warning("No hay predicciones válidas para ensemble")
            return {
                'detector': 'ensemble',
                'roc_auc': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0
            }
        
        # Ensemble por votación mayoritaria
        ensemble_pred = np.array(valid_predictions).mean(axis=0)
        ensemble_pred_binary = (ensemble_pred > 0.5).astype(int)
        
        # Ensemble de scores (promedio)
        ensemble_scores = np.array(valid_scores).mean(axis=0)
        
        # Calcular métricas del ensemble
        if len(np.unique(y_test)) > 1 and len(np.unique(ensemble_pred_binary)) > 1:
            roc_auc = roc_auc_score(y_test, ensemble_scores)
        else:
            roc_auc = 0.5
            
        precision = precision_score(y_test, ensemble_pred_binary, zero_division=0)
        recall = recall_score(y_test, ensemble_pred_binary, zero_division=0)
        f1 = f1_score(y_test, ensemble_pred_binary, zero_division=0)
        
        logger.info(f"Ensemble - ROC-AUC: {roc_auc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        return {
            'detector': 'ensemble',
            'roc_auc': roc_auc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
    except Exception as e:
        logger.error(f"Error en ensemble: {e}")
        return {
            'detector': 'ensemble',
            'roc_auc': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0,
            'error': str(e)
        }

def evaluate_dataset(dataset_name):
    """Evalúa un dataset específico."""
    logger = get_logger("evaluation")
    logger.info(f"=== EVALUANDO DATASET: {dataset_name.upper()} ===")
    
    try:
        # Cargar datos
        train_data, test_data, val_data = load_processed_data(dataset_name)
        
        # Extraer características y etiquetas
        if isinstance(train_data, dict):
            X_train = train_data['X']
            y_train = train_data['y']
            X_test = test_data['X']
            y_test = test_data['y']
        else:
            # Si son tuplas
            X_train, y_train = train_data
            X_test, y_test = test_data
        
        logger.info(f"Datos cargados - Train: {X_train.shape}, Test: {X_test.shape}")
        logger.info(f"Distribución de clases - Train: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")
        
        # Normalizar datos
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Configurar detectores
        detectors = {
            'isolation_forest': IsolationForest(
                contamination=0.1,
                random_state=42,
                n_estimators=100
            ),
            'one_class_svm': OneClassSVM(
                nu=0.1,
                kernel='rbf',
                gamma='scale'
            ),
            'dbscan': DBSCAN(
                eps=0.5,
                min_samples=5
            )
        }
        
        # Evaluar cada detector
        results = []
        for name, detector in detectors.items():
            logger.info(f"Evaluando {name}...")
            result = evaluate_single_detector(
                detector, X_train_scaled, y_train, X_test_scaled, y_test, name
            )
            results.append(result)
        
        # Crear ensemble
        logger.info("Creando ensemble...")
        ensemble_result = create_ensemble_prediction(results, X_test_scaled, y_test)
        results.append(ensemble_result)
        
        return {
            'dataset': dataset_name,
            'results': results,
            'data_info': {
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'features': X_train.shape[1],
                'train_anomaly_ratio': np.mean(y_train),
                'test_anomaly_ratio': np.mean(y_test)
            }
        }
        
    except Exception as e:
        logger.error(f"Error evaluando {dataset_name}: {e}")
        return {
            'dataset': dataset_name,
            'error': str(e),
            'results': []
        }

def generate_summary_report(all_results):
    """Genera un reporte resumen de todos los resultados."""
    logger = get_logger("report")
    
    report = []
    report.append("=" * 80)
    report.append("REPORTE DE EVALUACIÓN - SISTEMA DE DETECCIÓN DE CIBERATAQUES")
    report.append("=" * 80)
    report.append("")
    
    for dataset_result in all_results:
        dataset_name = dataset_result['dataset']
        report.append(f"Dataset: {dataset_name.upper()}")
        report.append("-" * 50)
        
        if 'error' in dataset_result:
            report.append(f"ERROR: {dataset_result['error']}")
            report.append("")
            continue
        
        # Información del dataset
        data_info = dataset_result.get('data_info', {})
        report.append(f"Muestras de entrenamiento: {data_info.get('train_samples', 'N/A')}")
        report.append(f"Muestras de prueba: {data_info.get('test_samples', 'N/A')}")
        report.append(f"Características: {data_info.get('features', 'N/A')}")
        report.append(f"Ratio de anomalías (train): {data_info.get('train_anomaly_ratio', 0):.3f}")
        report.append(f"Ratio de anomalías (test): {data_info.get('test_anomaly_ratio', 0):.3f}")
        report.append("")
        
        # Resultados por detector
        report.append("Resultados por detector:")
        report.append(f"{'Detector':<20} {'ROC-AUC':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
        report.append("-" * 70)
        
        for result in dataset_result['results']:
            if 'error' in result:
                report.append(f"{result['detector']:<20} ERROR: {result['error']}")
            else:
                report.append(
                    f"{result['detector']:<20} "
                    f"{result['roc_auc']:<10.4f} "
                    f"{result['precision']:<10.4f} "
                    f"{result['recall']:<10.4f} "
                    f"{result['f1_score']:<10.4f}"
                )
        
        report.append("")
        report.append("")
    
    # Resumen general
    report.append("RESUMEN GENERAL")
    report.append("=" * 50)
    
    all_metrics = []
    for dataset_result in all_results:
        if 'results' in dataset_result:
            for result in dataset_result['results']:
                if 'error' not in result and result['detector'] == 'ensemble':
                    all_metrics.append({
                        'dataset': dataset_result['dataset'],
                        'roc_auc': result['roc_auc'],
                        'precision': result['precision'],
                        'recall': result['recall'],
                        'f1_score': result['f1_score']
                    })
    
    if all_metrics:
        avg_roc_auc = np.mean([m['roc_auc'] for m in all_metrics])
        avg_precision = np.mean([m['precision'] for m in all_metrics])
        avg_recall = np.mean([m['recall'] for m in all_metrics])
        avg_f1 = np.mean([m['f1_score'] for m in all_metrics])
        
        report.append(f"Promedio ROC-AUC (Ensemble): {avg_roc_auc:.4f}")
        report.append(f"Promedio Precision (Ensemble): {avg_precision:.4f}")
        report.append(f"Promedio Recall (Ensemble): {avg_recall:.4f}")
        report.append(f"Promedio F1-Score (Ensemble): {avg_f1:.4f}")
    
    report_text = "\n".join(report)
    
    # Guardar reporte
    os.makedirs('results', exist_ok=True)
    report_file = 'results/real_evaluation_report.txt'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    logger.info(f"Reporte guardado en: {report_file}")
    print(report_text)
    
    return report_file, all_metrics

def main():
    """Función principal."""
    # Configurar logging
    setup_logger({
        'level': 'INFO',
        'file': 'logs/real_evaluation.log'
    })
    logger = get_logger("main")
    
    logger.info("=== INICIANDO EVALUACIÓN CON DATOS REALES ===")
    
    # Datasets disponibles
    datasets = ['cicids2017', 'unsw_nb15']
    all_results = []
    
    # Evaluar cada dataset
    for dataset in datasets:
        result = evaluate_dataset(dataset)
        all_results.append(result)
    
    # Generar reporte
    report_file, metrics = generate_summary_report(all_results)
    
    logger.info("=== EVALUACIÓN COMPLETADA ===")
    logger.info(f"Reporte disponible en: {report_file}")
    
    return all_results, metrics

if __name__ == "__main__":
    try:
        results, metrics = main()
        print("\n🎯 Evaluación completada exitosamente!")
        print(f"📄 Resultados disponibles en: results/real_evaluation_report.txt")
    except Exception as e:
        print(f"\n❌ Error en evaluación: {e}")
        import traceback
        traceback.print_exc()