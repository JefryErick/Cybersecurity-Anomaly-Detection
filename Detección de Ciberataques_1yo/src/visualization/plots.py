"""Módulo de visualización para análisis de detección de anomalías.

Este módulo proporciona funciones para generar visualizaciones científicas
de alta calidad para artículos de investigación en ciberseguridad.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score
)
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings
warnings.filterwarnings('ignore')

from ..utils.logger import get_logger
from ..utils.config import get_config


class CyberVisualizationSuite:
    """Suite completa de visualizaciones para detección de ciberataques."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None, style: str = 'scientific'):
        """Inicializa la suite de visualización.
        
        Args:
            config: Configuración de visualización
            style: Estilo de gráficos ('scientific', 'presentation', 'publication')
        """
        self.logger = get_logger("visualization")
        
        if config is None:
            config = get_config('visualization', {})
        
        self.config = config
        self.style = style
        
        # Configurar estilo de matplotlib
        self._setup_matplotlib_style()
        
        # Paleta de colores científica
        self.color_palette = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'accent': '#F18F01',
            'success': '#C73E1D',
            'normal': '#87CEEB',
            'anomaly': '#FF6B6B',
            'ensemble': '#4ECDC4'
        }
        
        # Configuración de figuras
        self.figure_config = {
            'dpi': config.get('dpi', 300),
            'figsize': config.get('figsize', (10, 8)),
            'save_format': config.get('save_format', 'png'),
            'transparent': config.get('transparent', False)
        }
    
    def _setup_matplotlib_style(self):
        """Configura el estilo de matplotlib para publicaciones científicas."""
        if self.style == 'scientific':
            plt.style.use('seaborn-v0_8-whitegrid')
            plt.rcParams.update({
                'font.size': 12,
                'axes.titlesize': 14,
                'axes.labelsize': 12,
                'xtick.labelsize': 10,
                'ytick.labelsize': 10,
                'legend.fontsize': 10,
                'figure.titlesize': 16,
                'font.family': 'serif',
                'font.serif': ['Times New Roman', 'DejaVu Serif'],
                'mathtext.fontset': 'stix'
            })
        elif self.style == 'presentation':
            plt.style.use('seaborn-v0_8-talk')
        elif self.style == 'publication':
            plt.style.use('seaborn-v0_8-paper')
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             labels: Optional[List[str]] = None,
                             title: str = "Confusion Matrix",
                             normalize: bool = True,
                             save_path: Optional[str] = None) -> plt.Figure:
        """Genera matriz de confusión con estilo científico.
        
        Args:
            y_true: Etiquetas verdaderas
            y_pred: Predicciones
            labels: Etiquetas de clase
            title: Título del gráfico
            normalize: Si normalizar la matriz
            save_path: Ruta para guardar el gráfico
            
        Returns:
            Figura de matplotlib
        """
        # Calcular matriz de confusión
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            cbar_label = 'Normalized Frequency'
        else:
            fmt = 'd'
            cbar_label = 'Count'
        
        # Crear figura
        fig, ax = plt.subplots(figsize=self.figure_config['figsize'])
        
        # Generar heatmap
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=labels or ['Normal', 'Anomaly'],
                   yticklabels=labels or ['Normal', 'Anomaly'],
                   cbar_kws={'label': cbar_label}, ax=ax)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            self._save_figure(fig, save_path)
        
        return fig
    
    def plot_roc_curves(self, detectors_results: Dict[str, Dict[str, np.ndarray]],
                       title: str = "ROC Curves Comparison",
                       save_path: Optional[str] = None) -> plt.Figure:
        """Genera curvas ROC para múltiples detectores.
        
        Args:
            detectors_results: Diccionario con resultados de detectores
                              {detector_name: {'y_true': array, 'y_scores': array}}
            title: Título del gráfico
            save_path: Ruta para guardar el gráfico
            
        Returns:
            Figura de matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figure_config['figsize'])
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(detectors_results)))
        
        for i, (detector_name, results) in enumerate(detectors_results.items()):
            y_true = results['y_true']
            y_scores = results['y_scores']
            
            # Calcular curva ROC
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            auc_score = roc_auc_score(y_true, y_scores)
            
            # Plotear curva
            ax.plot(fpr, tpr, color=colors[i], linewidth=2,
                   label=f'{detector_name} (AUC = {auc_score:.3f})')
        
        # Línea diagonal de referencia
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.7, label='Random Classifier')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            self._save_figure(fig, save_path)
        
        return fig
    
    def plot_precision_recall_curves(self, detectors_results: Dict[str, Dict[str, np.ndarray]],
                                    title: str = "Precision-Recall Curves",
                                    save_path: Optional[str] = None) -> plt.Figure:
        """Genera curvas Precision-Recall para múltiples detectores.
        
        Args:
            detectors_results: Diccionario con resultados de detectores
            title: Título del gráfico
            save_path: Ruta para guardar el gráfico
            
        Returns:
            Figura de matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figure_config['figsize'])
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(detectors_results)))
        
        for i, (detector_name, results) in enumerate(detectors_results.items()):
            y_true = results['y_true']
            y_scores = results['y_scores']
            
            # Calcular curva PR
            precision, recall, _ = precision_recall_curve(y_true, y_scores)
            ap_score = average_precision_score(y_true, y_scores)
            
            # Plotear curva
            ax.plot(recall, precision, color=colors[i], linewidth=2,
                   label=f'{detector_name} (AP = {ap_score:.3f})')
        
        # Línea de referencia (prevalencia de anomalías)
        anomaly_rate = np.mean(list(detectors_results.values())[0]['y_true'])
        ax.axhline(y=anomaly_rate, color='k', linestyle='--', linewidth=1, alpha=0.7,
                  label=f'Random Classifier (AP = {anomaly_rate:.3f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc="lower left", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            self._save_figure(fig, save_path)
        
        return fig
    
    def plot_anomaly_score_distribution(self, scores_normal: np.ndarray,
                                       scores_anomaly: np.ndarray,
                                       detector_name: str = "Detector",
                                       bins: int = 50,
                                       save_path: Optional[str] = None) -> plt.Figure:
        """Genera distribución de scores de anomalía.
        
        Args:
            scores_normal: Scores para muestras normales
            scores_anomaly: Scores para muestras anómalas
            detector_name: Nombre del detector
            bins: Número de bins para histograma
            save_path: Ruta para guardar el gráfico
            
        Returns:
            Figura de matplotlib
        """
        fig, ax = plt.subplots(figsize=self.figure_config['figsize'])
        
        # Histogramas
        ax.hist(scores_normal, bins=bins, alpha=0.7, color=self.color_palette['normal'],
               label=f'Normal (n={len(scores_normal)})', density=True)
        ax.hist(scores_anomaly, bins=bins, alpha=0.7, color=self.color_palette['anomaly'],
               label=f'Anomaly (n={len(scores_anomaly)})', density=True)
        
        # Estadísticas
        normal_mean = np.mean(scores_normal)
        anomaly_mean = np.mean(scores_anomaly)
        
        ax.axvline(normal_mean, color=self.color_palette['normal'], linestyle='--',
                  linewidth=2, alpha=0.8, label=f'Normal Mean: {normal_mean:.3f}')
        ax.axvline(anomaly_mean, color=self.color_palette['anomaly'], linestyle='--',
                  linewidth=2, alpha=0.8, label=f'Anomaly Mean: {anomaly_mean:.3f}')
        
        ax.set_xlabel('Anomaly Score', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'Anomaly Score Distribution - {detector_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            self._save_figure(fig, save_path)
        
        return fig
    
    def plot_tsne_analysis(self, X: np.ndarray, y: np.ndarray,
                          latent_representations: Optional[np.ndarray] = None,
                          attack_types: Optional[np.ndarray] = None,
                          title: str = "t-SNE Analysis",
                          save_path: Optional[str] = None) -> plt.Figure:
        """Genera análisis t-SNE de representaciones latentes.
        
        Args:
            X: Datos originales
            y: Etiquetas (0=normal, 1=anomaly)
            latent_representations: Representaciones latentes (ej. del VAE)
            attack_types: Tipos de ataque específicos
            title: Título del gráfico
            save_path: Ruta para guardar el gráfico
            
        Returns:
            Figura de matplotlib
        """
        # Usar representaciones latentes si están disponibles, sino los datos originales
        data_to_plot = latent_representations if latent_representations is not None else X
        
        # Ajustar etiquetas si el número de muestras no coincide
        if data_to_plot.shape[0] != y.shape[0]:
            # Si hay menos muestras en data_to_plot, tomar las primeras etiquetas
            y = y[:data_to_plot.shape[0]]
            if attack_types is not None:
                attack_types = attack_types[:data_to_plot.shape[0]]
        
        # Reducir dimensionalidad si es necesario
        if data_to_plot.shape[1] > 50:
            n_components = min(50, data_to_plot.shape[0], data_to_plot.shape[1])
            self.logger.info(f"Aplicando PCA antes de t-SNE para reducir dimensionalidad a {n_components} componentes")
            pca = PCA(n_components=n_components)
            data_to_plot = pca.fit_transform(data_to_plot)
        
        # Aplicar t-SNE
        self.logger.info("Aplicando t-SNE...")
        # Ajustar perplejidad basada en el número de muestras
        perplexity = min(30, max(1, data_to_plot.shape[0] - 1))
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
        X_tsne = tsne.fit_transform(data_to_plot)
        
        # Crear subplots
        if attack_types is not None:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        else:
            fig, ax1 = plt.subplots(figsize=self.figure_config['figsize'])
        
        # Plot 1: Normal vs Anomaly
        normal_mask = y == 0
        anomaly_mask = y == 1
        
        ax1.scatter(X_tsne[normal_mask, 0], X_tsne[normal_mask, 1],
                   c=self.color_palette['normal'], alpha=0.6, s=20, label='Normal')
        ax1.scatter(X_tsne[anomaly_mask, 0], X_tsne[anomaly_mask, 1],
                   c=self.color_palette['anomaly'], alpha=0.8, s=20, label='Anomaly')
        
        ax1.set_xlabel('t-SNE Component 1', fontsize=12)
        ax1.set_ylabel('t-SNE Component 2', fontsize=12)
        ax1.set_title(f'{title} - Normal vs Anomaly', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Por tipos de ataque (si están disponibles)
        if attack_types is not None:
            unique_attacks = np.unique(attack_types[anomaly_mask])
            colors = plt.cm.Set3(np.linspace(0, 1, len(unique_attacks)))
            
            # Plotear normales
            ax2.scatter(X_tsne[normal_mask, 0], X_tsne[normal_mask, 1],
                       c=self.color_palette['normal'], alpha=0.6, s=20, label='Normal')
            
            # Plotear cada tipo de ataque
            for i, attack_type in enumerate(unique_attacks):
                attack_mask = (y == 1) & (attack_types == attack_type)
                if np.any(attack_mask):
                    ax2.scatter(X_tsne[attack_mask, 0], X_tsne[attack_mask, 1],
                               c=[colors[i]], alpha=0.8, s=20, label=attack_type)
            
            ax2.set_xlabel('t-SNE Component 1', fontsize=12)
            ax2.set_ylabel('t-SNE Component 2', fontsize=12)
            ax2.set_title(f'{title} - By Attack Type', fontsize=14, fontweight='bold')
            ax2.legend(fontsize=8, bbox_to_anchor=(1.05, 1), loc='upper left')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            self._save_figure(fig, save_path)
        
        return fig
    
    def plot_performance_comparison(self, results_df: pd.DataFrame,
                                  metrics: List[str] = ['roc_auc', 'f1_score', 'precision', 'recall'],
                                  title: str = "Performance Comparison",
                                  save_path: Optional[str] = None) -> plt.Figure:
        """Genera gráfico de barras comparativo de rendimiento.
        
        Args:
            results_df: DataFrame con resultados (detectores como filas, métricas como columnas)
            metrics: Lista de métricas a mostrar
            title: Título del gráfico
            save_path: Ruta para guardar el gráfico
            
        Returns:
            Figura de matplotlib
        """
        # Filtrar métricas disponibles
        available_metrics = [m for m in metrics if m in results_df.columns]
        
        if not available_metrics:
            raise ValueError("No se encontraron métricas válidas en el DataFrame")
        
        # Configurar subplot
        n_metrics = len(available_metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(4*n_metrics, 6))
        
        if n_metrics == 1:
            axes = [axes]
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(results_df)))
        
        for i, metric in enumerate(available_metrics):
            ax = axes[i]
            
            # Crear gráfico de barras
            bars = ax.bar(range(len(results_df)), results_df[metric], 
                         color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
            
            # Añadir valores en las barras
            for j, (bar, value) in enumerate(zip(bars, results_df[metric])):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontsize=9)
            
            ax.set_xlabel('Detector', fontsize=12)
            ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
            ax.set_title(f'{metric.replace("_", " ").title()}', fontsize=12, fontweight='bold')
            ax.set_xticks(range(len(results_df)))
            ax.set_xticklabels(results_df.index, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_ylim(0, 1.1)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            self._save_figure(fig, save_path)
        
        return fig
    
    def plot_threshold_analysis(self, y_true: np.ndarray, y_scores: np.ndarray,
                               detector_name: str = "Detector",
                               save_path: Optional[str] = None) -> plt.Figure:
        """Genera análisis de umbrales de decisión.
        
        Args:
            y_true: Etiquetas verdaderas
            y_scores: Scores de anomalía
            detector_name: Nombre del detector
            save_path: Ruta para guardar el gráfico
            
        Returns:
            Figura de matplotlib
        """
        # Calcular métricas para diferentes umbrales
        thresholds = np.percentile(y_scores, np.arange(5, 100, 5))
        
        precisions = []
        recalls = []
        f1_scores = []
        
        for threshold in thresholds:
            y_pred = (y_scores >= threshold).astype(int)
            
            # Evitar división por cero
            tp = np.sum((y_true == 1) & (y_pred == 1))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            fn = np.sum((y_true == 1) & (y_pred == 0))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        
        # Crear gráfico
        fig, ax = plt.subplots(figsize=self.figure_config['figsize'])
        
        ax.plot(thresholds, precisions, 'o-', color=self.color_palette['primary'], 
               linewidth=2, markersize=4, label='Precision')
        ax.plot(thresholds, recalls, 's-', color=self.color_palette['secondary'], 
               linewidth=2, markersize=4, label='Recall')
        ax.plot(thresholds, f1_scores, '^-', color=self.color_palette['accent'], 
               linewidth=2, markersize=4, label='F1-Score')
        
        # Encontrar mejor F1
        best_f1_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_f1_idx]
        best_f1 = f1_scores[best_f1_idx]
        
        ax.axvline(best_threshold, color='red', linestyle='--', alpha=0.7,
                  label=f'Best F1 Threshold: {best_threshold:.3f}')
        
        ax.set_xlabel('Threshold', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(f'Threshold Analysis - {detector_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
        
        plt.tight_layout()
        
        if save_path:
            self._save_figure(fig, save_path)
        
        return fig
    
    def create_interactive_dashboard(self, results_data: Dict[str, Any],
                                   save_path: Optional[str] = None) -> go.Figure:
        """Crea dashboard interactivo con Plotly.
        
        Args:
            results_data: Datos de resultados para el dashboard
            save_path: Ruta para guardar el HTML
            
        Returns:
            Figura de Plotly
        """
        # Crear subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('ROC Curves', 'Performance Metrics', 
                           'Score Distribution', 'Threshold Analysis'),
            specs=[[{"type": "scatter"}, {"type": "bar"}],
                   [{"type": "histogram"}, {"type": "scatter"}]]
        )
        
        # ROC Curves (subplot 1,1)
        if 'roc_data' in results_data:
            for detector, data in results_data['roc_data'].items():
                fig.add_trace(
                    go.Scatter(x=data['fpr'], y=data['tpr'], 
                             name=f"{detector} (AUC: {data['auc']:.3f})",
                             mode='lines'),
                    row=1, col=1
                )
        
        # Performance Metrics (subplot 1,2)
        if 'performance_data' in results_data:
            perf_data = results_data['performance_data']
            fig.add_trace(
                go.Bar(x=list(perf_data.keys()), y=list(perf_data.values()),
                      name="F1-Score"),
                row=1, col=2
            )
        
        # Score Distribution (subplot 2,1)
        if 'score_data' in results_data:
            score_data = results_data['score_data']
            fig.add_trace(
                go.Histogram(x=score_data['normal'], name="Normal", opacity=0.7),
                row=2, col=1
            )
            fig.add_trace(
                go.Histogram(x=score_data['anomaly'], name="Anomaly", opacity=0.7),
                row=2, col=1
            )
        
        # Threshold Analysis (subplot 2,2)
        if 'threshold_data' in results_data:
            thresh_data = results_data['threshold_data']
            fig.add_trace(
                go.Scatter(x=thresh_data['thresholds'], y=thresh_data['f1_scores'],
                          name="F1-Score", mode='lines+markers'),
                row=2, col=2
            )
        
        # Actualizar layout
        fig.update_layout(
            title_text="Cyber Attack Detection Dashboard",
            title_x=0.5,
            height=800,
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def _save_figure(self, fig: plt.Figure, save_path: str):
        """Guarda figura con configuración optimizada.
        
        Args:
            fig: Figura de matplotlib
            save_path: Ruta de guardado
        """
        try:
            fig.savefig(
                save_path,
                dpi=self.figure_config['dpi'],
                format=self.figure_config['save_format'],
                bbox_inches='tight',
                transparent=self.figure_config['transparent'],
                facecolor='white'
            )
            self.logger.info(f"Figura guardada: {save_path}")
        except Exception as e:
            self.logger.error(f"Error guardando figura: {e}")
    
    def generate_publication_figures(self, evaluation_results: Dict[str, Any],
                                   output_dir: str = "figures") -> Dict[str, str]:
        """Genera todas las figuras necesarias para publicación.
        
        Args:
            evaluation_results: Resultados de evaluación
            output_dir: Directorio de salida
            
        Returns:
            Diccionario con rutas de figuras generadas
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        generated_figures = {}
        
        try:
            # ROC Curves
            if 'roc_data' in evaluation_results:
                roc_path = os.path.join(output_dir, "roc_curves.png")
                self.plot_roc_curves(evaluation_results['roc_data'], save_path=roc_path)
                generated_figures['roc_curves'] = roc_path
            
            # Confusion Matrices
            if 'confusion_data' in evaluation_results:
                for detector, data in evaluation_results['confusion_data'].items():
                    cm_path = os.path.join(output_dir, f"confusion_matrix_{detector}.png")
                    self.plot_confusion_matrix(
                        data['y_true'], data['y_pred'], 
                        title=f"Confusion Matrix - {detector}",
                        save_path=cm_path
                    )
                    generated_figures[f'confusion_matrix_{detector}'] = cm_path
            
            # Performance Comparison
            if 'performance_df' in evaluation_results:
                perf_path = os.path.join(output_dir, "performance_comparison.png")
                self.plot_performance_comparison(
                    evaluation_results['performance_df'], save_path=perf_path
                )
                generated_figures['performance_comparison'] = perf_path
            
            # t-SNE Analysis
            if 'tsne_data' in evaluation_results:
                tsne_data = evaluation_results['tsne_data']
                tsne_path = os.path.join(output_dir, "tsne_analysis.png")
                self.plot_tsne_analysis(
                    tsne_data['X'], tsne_data['y'],
                    tsne_data.get('latent_representations'),
                    tsne_data.get('attack_types'),
                    save_path=tsne_path
                )
                generated_figures['tsne_analysis'] = tsne_path
            
            self.logger.info(f"Generadas {len(generated_figures)} figuras en {output_dir}")
            
        except Exception as e:
            self.logger.error(f"Error generando figuras: {e}")
        
        return generated_figures