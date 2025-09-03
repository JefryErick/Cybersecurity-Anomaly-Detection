"""Módulo principal de evaluación para detectores de anomalías.

Este módulo proporciona una interfaz unificada para evaluar detectores
y generar reportes automáticos para artículos científicos.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple, Union
import json
from pathlib import Path
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from .metrics import AnomalyDetectionMetrics, evaluate_detector, compare_multiple_detectors
from ..utils.logger import get_logger
from ..utils.config import get_config


class CyberAttackEvaluator:
    """Evaluador principal para sistemas de detección de ciberataques."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Inicializa el evaluador.
        
        Args:
            config: Configuración del evaluador
        """
        self.logger = get_logger("evaluator")
        
        if config is None:
            config = get_config('evaluation', {})
        
        self.config = config
        self.metrics_calculator = AnomalyDetectionMetrics(config.get('metrics', {}))
        
        # Configuración de reportes
        self.output_dir = Path(config.get('output_dir', 'results'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Almacenar resultados
        self.evaluation_results = {}
        self.comparison_results = {}
        
        # Configuración de datasets
        self.dataset_configs = config.get('datasets', {})
    
    def evaluate_single_detector(self, detector_name: str, detector: Any,
                                X_test: np.ndarray, y_test: np.ndarray,
                                attack_types: Optional[np.ndarray] = None,
                                dataset_name: str = 'unknown') -> Dict[str, Any]:
        """Evalúa un detector individual.
        
        Args:
            detector_name: Nombre del detector
            detector: Instancia del detector
            X_test: Datos de prueba
            y_test: Etiquetas verdaderas
            attack_types: Tipos de ataque (opcional)
            dataset_name: Nombre del dataset
            
        Returns:
            Resultados de la evaluación
        """
        self.logger.info(f"Evaluando detector: {detector_name} en dataset: {dataset_name}")
        
        start_time = time.time()
        
        try:
            # Realizar evaluación
            evaluation = evaluate_detector(
                detector, X_test, y_test, attack_types, self.config.get('metrics')
            )
            
            # Añadir metadatos
            evaluation['metadata'] = {
                'detector_name': detector_name,
                'dataset_name': dataset_name,
                'evaluation_time': time.time() - start_time,
                'timestamp': datetime.now().isoformat(),
                'config': self.config
            }
            
            # Almacenar resultados
            if dataset_name not in self.evaluation_results:
                self.evaluation_results[dataset_name] = {}
            
            self.evaluation_results[dataset_name][detector_name] = evaluation
            
            self.logger.info(f"Evaluación completada para {detector_name} - Tiempo: {time.time() - start_time:.2f}s")
            
            return evaluation
            
        except Exception as e:
            self.logger.error(f"Error evaluando {detector_name}: {e}")
            raise
    
    def evaluate_multiple_detectors(self, detectors: Dict[str, Any],
                                   X_test: np.ndarray, y_test: np.ndarray,
                                   attack_types: Optional[np.ndarray] = None,
                                   dataset_name: str = 'unknown') -> Dict[str, Any]:
        """Evalúa múltiples detectores y los compara.
        
        Args:
            detectors: Diccionario con detectores a evaluar
            X_test: Datos de prueba
            y_test: Etiquetas verdaderas
            attack_types: Tipos de ataque (opcional)
            dataset_name: Nombre del dataset
            
        Returns:
            Resultados de evaluación y comparación
        """
        self.logger.info(f"Evaluando {len(detectors)} detectores en dataset: {dataset_name}")
        
        start_time = time.time()
        
        # Evaluar cada detector individualmente
        for detector_name, detector in detectors.items():
            self.evaluate_single_detector(
                detector_name, detector, X_test, y_test, attack_types, dataset_name
            )
        
        # Realizar comparación
        comparison_results = compare_multiple_detectors(
            detectors, X_test, y_test, attack_types, self.config.get('metrics')
        )
        
        # Añadir metadatos a la comparación
        comparison_results['metadata'] = {
            'dataset_name': dataset_name,
            'num_detectors': len(detectors),
            'detector_names': list(detectors.keys()),
            'evaluation_time': time.time() - start_time,
            'timestamp': datetime.now().isoformat()
        }
        
        # Almacenar resultados de comparación
        self.comparison_results[dataset_name] = comparison_results
        
        self.logger.info(f"Evaluación múltiple completada - Tiempo: {time.time() - start_time:.2f}s")
        
        return comparison_results
    
    def generate_scientific_report(self, dataset_name: str, 
                                  output_format: str = 'json') -> str:
        """Genera un reporte científico de los resultados.
        
        Args:
            dataset_name: Nombre del dataset
            output_format: Formato de salida ('json', 'latex', 'markdown')
            
        Returns:
            Ruta del archivo generado
        """
        if dataset_name not in self.evaluation_results:
            raise ValueError(f"No hay resultados para el dataset: {dataset_name}")
        
        self.logger.info(f"Generando reporte científico para {dataset_name}")
        
        # Preparar datos del reporte
        report_data = {
            'dataset_name': dataset_name,
            'generation_timestamp': datetime.now().isoformat(),
            'evaluation_results': self.evaluation_results[dataset_name],
            'comparison_results': self.comparison_results.get(dataset_name, {}),
            'summary_statistics': self._generate_summary_statistics(dataset_name),
            'performance_tables': self._generate_performance_tables(dataset_name),
            'recommendations': self._generate_recommendations(dataset_name)
        }
        
        # Generar archivo según formato
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if output_format == 'json':
            filename = f"scientific_report_{dataset_name}_{timestamp}.json"
            filepath = self.output_dir / filename
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)
        
        elif output_format == 'latex':
            filename = f"scientific_report_{dataset_name}_{timestamp}.tex"
            filepath = self.output_dir / filename
            
            latex_content = self._generate_latex_report(report_data)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(latex_content)
        
        elif output_format == 'markdown':
            filename = f"scientific_report_{dataset_name}_{timestamp}.md"
            filepath = self.output_dir / filename
            
            markdown_content = self._generate_markdown_report(report_data)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(markdown_content)
        
        else:
            raise ValueError(f"Formato no soportado: {output_format}")
        
        self.logger.info(f"Reporte generado: {filepath}")
        return str(filepath)
    
    def _generate_summary_statistics(self, dataset_name: str) -> Dict[str, Any]:
        """Genera estadísticas resumen.
        
        Args:
            dataset_name: Nombre del dataset
            
        Returns:
            Estadísticas resumen
        """
        results = self.evaluation_results[dataset_name]
        
        summary = {
            'num_detectors': len(results),
            'detector_names': list(results.keys()),
            'best_performers': {},
            'metric_statistics': {}
        }
        
        # Métricas clave
        key_metrics = ['roc_auc', 'average_precision', 'f1_score', 'balanced_accuracy']
        
        for metric in key_metrics:
            metric_values = []
            detector_scores = {}
            
            for detector_name, evaluation in results.items():
                score = self._extract_metric_value(evaluation, metric)
                if score is not None:
                    metric_values.append(score)
                    detector_scores[detector_name] = score
            
            if metric_values:
                summary['metric_statistics'][metric] = {
                    'mean': float(np.mean(metric_values)),
                    'std': float(np.std(metric_values)),
                    'min': float(np.min(metric_values)),
                    'max': float(np.max(metric_values)),
                    'range': float(np.max(metric_values) - np.min(metric_values))
                }
                
                # Mejor detector para esta métrica
                best_detector = max(detector_scores.items(), key=lambda x: x[1])
                summary['best_performers'][metric] = {
                    'detector': best_detector[0],
                    'score': best_detector[1]
                }
        
        return summary
    
    def _extract_metric_value(self, evaluation: Dict[str, Any], metric: str) -> Optional[float]:
        """Extrae el valor de una métrica de la evaluación.
        
        Args:
            evaluation: Resultados de evaluación
            metric: Nombre de la métrica
            
        Returns:
            Valor de la métrica o None si no se encuentra
        """
        # Buscar en diferentes ubicaciones
        if metric == 'roc_auc' and 'roc_metrics' in evaluation:
            return evaluation['roc_metrics'].get('auc')
        
        elif metric == 'average_precision' and 'pr_metrics' in evaluation:
            return evaluation['pr_metrics'].get('auc')
        
        elif 'threshold_metrics' in evaluation:
            # Usar percentil 95 como referencia
            percentile_metrics = evaluation['threshold_metrics'].get('percentile_95', {})
            return percentile_metrics.get(metric)
        
        return None
    
    def _generate_performance_tables(self, dataset_name: str) -> Dict[str, Any]:
        """Genera tablas de rendimiento para el reporte.
        
        Args:
            dataset_name: Nombre del dataset
            
        Returns:
            Tablas de rendimiento
        """
        results = self.evaluation_results[dataset_name]
        
        # Tabla principal de métricas
        main_metrics = ['roc_auc', 'average_precision', 'f1_score', 'precision', 'recall', 'balanced_accuracy']
        
        performance_table = []
        for detector_name, evaluation in results.items():
            row = {'detector': detector_name}
            
            for metric in main_metrics:
                value = self._extract_metric_value(evaluation, metric)
                row[metric] = f"{value:.4f}" if value is not None else "N/A"
            
            performance_table.append(row)
        
        # Tabla de métricas por umbral
        threshold_table = []
        for detector_name, evaluation in results.items():
            if 'threshold_metrics' in evaluation:
                for threshold_key, threshold_data in evaluation['threshold_metrics'].items():
                    row = {
                        'detector': detector_name,
                        'threshold_percentile': threshold_data.get('threshold_percentile', 'N/A'),
                        'threshold_value': f"{threshold_data.get('threshold', 0):.4f}",
                        'precision': f"{threshold_data.get('precision', 0):.4f}",
                        'recall': f"{threshold_data.get('recall', 0):.4f}",
                        'f1_score': f"{threshold_data.get('f1_score', 0):.4f}"
                    }
                    threshold_table.append(row)
        
        return {
            'main_performance': performance_table,
            'threshold_analysis': threshold_table
        }
    
    def _generate_recommendations(self, dataset_name: str) -> Dict[str, str]:
        """Genera recomendaciones basadas en los resultados.
        
        Args:
            dataset_name: Nombre del dataset
            
        Returns:
            Recomendaciones
        """
        summary = self._generate_summary_statistics(dataset_name)
        recommendations = {}
        
        # Recomendación general
        if 'best_performers' in summary:
            best_overall = None
            best_score = 0
            
            for metric, performer in summary['best_performers'].items():
                if performer['score'] > best_score:
                    best_score = performer['score']
                    best_overall = performer['detector']
            
            if best_overall:
                recommendations['best_overall'] = f"El detector {best_overall} muestra el mejor rendimiento general con un score de {best_score:.4f}."
        
        # Recomendaciones específicas por métrica
        if 'roc_auc' in summary['best_performers']:
            roc_best = summary['best_performers']['roc_auc']
            recommendations['roc_performance'] = f"Para maximizar el AUC-ROC, se recomienda {roc_best['detector']} (AUC: {roc_best['score']:.4f})."
        
        if 'f1_score' in summary['best_performers']:
            f1_best = summary['best_performers']['f1_score']
            recommendations['f1_performance'] = f"Para equilibrar precisión y recall, se recomienda {f1_best['detector']} (F1: {f1_best['score']:.4f})."
        
        return recommendations
    
    def _generate_latex_report(self, report_data: Dict[str, Any]) -> str:
        """Genera reporte en formato LaTeX.
        
        Args:
            report_data: Datos del reporte
            
        Returns:
            Contenido LaTeX
        """
        latex_content = []
        
        # Encabezado
        latex_content.append("\\documentclass{article}")
        latex_content.append("\\usepackage[utf8]{inputenc}")
        latex_content.append("\\usepackage{booktabs}")
        latex_content.append("\\usepackage{array}")
        latex_content.append("\\title{Cyber Attack Detection Evaluation Report}")
        latex_content.append(f"\\date{{{report_data['generation_timestamp']}}}")
        latex_content.append("\\begin{document}")
        latex_content.append("\\maketitle")
        
        # Resumen
        latex_content.append("\\section{Executive Summary}")
        summary = report_data.get('summary_statistics', {})
        latex_content.append(f"This report presents the evaluation results for {summary.get('num_detectors', 0)} anomaly detection algorithms on the {report_data['dataset_name']} dataset.")
        
        # Tabla de rendimiento
        latex_content.append("\\section{Performance Results}")
        latex_content.append("\\subsection{Main Performance Metrics}")
        
        performance_table = report_data.get('performance_tables', {}).get('main_performance', [])
        if performance_table:
            latex_content.append("\\begin{table}[h]")
            latex_content.append("\\centering")
            latex_content.append("\\begin{tabular}{lcccccc}")
            latex_content.append("\\toprule")
            latex_content.append("Detector & ROC-AUC & PR-AUC & F1-Score & Precision & Recall & Balanced Acc \\\\")
            latex_content.append("\\midrule")
            
            for row in performance_table:
                line = f"{row['detector']} & {row.get('roc_auc', 'N/A')} & {row.get('average_precision', 'N/A')} & {row.get('f1_score', 'N/A')} & {row.get('precision', 'N/A')} & {row.get('recall', 'N/A')} & {row.get('balanced_accuracy', 'N/A')} \\\\"
                latex_content.append(line)
            
            latex_content.append("\\bottomrule")
            latex_content.append("\\end{tabular}")
            latex_content.append("\\caption{Performance comparison of anomaly detection algorithms}")
            latex_content.append("\\end{table}")
        
        # Recomendaciones
        latex_content.append("\\section{Recommendations}")
        recommendations = report_data.get('recommendations', {})
        for rec_type, rec_text in recommendations.items():
            latex_content.append(f"\\textbf{{{rec_type.replace('_', ' ').title()}:}} {rec_text}")
            latex_content.append("")
        
        latex_content.append("\\end{document}")
        
        return "\n".join(latex_content)
    
    def _generate_markdown_report(self, report_data: Dict[str, Any]) -> str:
        """Genera reporte en formato Markdown.
        
        Args:
            report_data: Datos del reporte
            
        Returns:
            Contenido Markdown
        """
        md_content = []
        
        # Encabezado
        md_content.append("# Cyber Attack Detection Evaluation Report")
        md_content.append(f"**Dataset:** {report_data['dataset_name']}")
        md_content.append(f"**Generated:** {report_data['generation_timestamp']}")
        md_content.append("")
        
        # Resumen ejecutivo
        md_content.append("## Executive Summary")
        summary = report_data.get('summary_statistics', {})
        md_content.append(f"This report presents evaluation results for {summary.get('num_detectors', 0)} anomaly detection algorithms.")
        md_content.append("")
        
        # Tabla de rendimiento
        md_content.append("## Performance Results")
        performance_table = report_data.get('performance_tables', {}).get('main_performance', [])
        
        if performance_table:
            md_content.append("### Main Performance Metrics")
            md_content.append("")
            
            # Encabezado de tabla
            md_content.append("| Detector | ROC-AUC | PR-AUC | F1-Score | Precision | Recall | Balanced Acc |")
            md_content.append("|----------|---------|--------|----------|-----------|--------|--------------|")
            
            # Filas de datos
            for row in performance_table:
                line = f"| {row['detector']} | {row.get('roc_auc', 'N/A')} | {row.get('average_precision', 'N/A')} | {row.get('f1_score', 'N/A')} | {row.get('precision', 'N/A')} | {row.get('recall', 'N/A')} | {row.get('balanced_accuracy', 'N/A')} |"
                md_content.append(line)
            
            md_content.append("")
        
        # Recomendaciones
        md_content.append("## Recommendations")
        recommendations = report_data.get('recommendations', {})
        for rec_type, rec_text in recommendations.items():
            md_content.append(f"**{rec_type.replace('_', ' ').title()}:** {rec_text}")
            md_content.append("")
        
        return "\n".join(md_content)
    
    def export_results(self, format: str = 'json') -> str:
        """Exporta todos los resultados.
        
        Args:
            format: Formato de exportación ('json', 'csv', 'excel')
            
        Returns:
            Ruta del archivo exportado
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format == 'json':
            filename = f"evaluation_results_{timestamp}.json"
            filepath = self.output_dir / filename
            
            export_data = {
                'evaluation_results': self.evaluation_results,
                'comparison_results': self.comparison_results,
                'export_timestamp': datetime.now().isoformat(),
                'config': self.config
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        elif format == 'csv':
            # Exportar como múltiples CSVs
            base_filename = f"evaluation_results_{timestamp}"
            
            for dataset_name, dataset_results in self.evaluation_results.items():
                # Crear DataFrame con métricas principales
                rows = []
                for detector_name, evaluation in dataset_results.items():
                    row = {'detector': detector_name, 'dataset': dataset_name}
                    
                    # Extraer métricas clave
                    metrics = ['roc_auc', 'average_precision', 'f1_score', 'precision', 'recall']
                    for metric in metrics:
                        row[metric] = self._extract_metric_value(evaluation, metric)
                    
                    rows.append(row)
                
                df = pd.DataFrame(rows)
                csv_filepath = self.output_dir / f"{base_filename}_{dataset_name}.csv"
                df.to_csv(csv_filepath, index=False)
            
            filepath = str(self.output_dir / f"{base_filename}_*.csv")
        
        else:
            raise ValueError(f"Formato no soportado: {format}")
        
        self.logger.info(f"Resultados exportados: {filepath}")
        return str(filepath)
    
    def get_evaluation_summary(self) -> Dict[str, Any]:
        """Obtiene un resumen de todas las evaluaciones.
        
        Returns:
            Resumen de evaluaciones
        """
        summary = {
            'total_datasets': len(self.evaluation_results),
            'datasets': list(self.evaluation_results.keys()),
            'total_evaluations': sum(len(detectors) for detectors in self.evaluation_results.values()),
            'detector_summary': {}
        }
        
        # Resumen por detector
        all_detectors = set()
        for dataset_results in self.evaluation_results.values():
            all_detectors.update(dataset_results.keys())
        
        for detector in all_detectors:
            datasets_evaluated = []
            for dataset_name, dataset_results in self.evaluation_results.items():
                if detector in dataset_results:
                    datasets_evaluated.append(dataset_name)
            
            summary['detector_summary'][detector] = {
                'datasets_evaluated': datasets_evaluated,
                'num_datasets': len(datasets_evaluated)
            }
        
        return summary