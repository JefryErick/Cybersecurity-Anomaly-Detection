"""Módulo de análisis estadístico avanzado para detección de anomalías.

Este módulo proporciona herramientas de análisis estadístico profundo
para complementar las visualizaciones y generar insights científicos.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import ks_2samp, mannwhitneyu, chi2_contingency
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.cluster import KMeans
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

from ..utils.logger import get_logger


class StatisticalAnalyzer:
    """Analizador estadístico para resultados de detección de anomalías."""
    
    def __init__(self):
        """Inicializa el analizador estadístico."""
        self.logger = get_logger("statistical_analyzer")
    
    def analyze_score_distributions(self, scores_normal: np.ndarray, 
                                  scores_anomaly: np.ndarray) -> Dict[str, Any]:
        """Analiza las distribuciones de scores de anomalía.
        
        Args:
            scores_normal: Scores para muestras normales
            scores_anomaly: Scores para muestras anómalas
            
        Returns:
            Diccionario con análisis estadístico
        """
        analysis = {
            'normal_stats': self._compute_distribution_stats(scores_normal),
            'anomaly_stats': self._compute_distribution_stats(scores_anomaly),
            'separation_analysis': {},
            'statistical_tests': {}
        }
        
        # Análisis de separación
        analysis['separation_analysis'] = self._analyze_separation(
            scores_normal, scores_anomaly
        )
        
        # Tests estadísticos
        analysis['statistical_tests'] = self._perform_statistical_tests(
            scores_normal, scores_anomaly
        )
        
        return analysis
    
    def _compute_distribution_stats(self, scores: np.ndarray) -> Dict[str, float]:
        """Calcula estadísticas descriptivas de una distribución.
        
        Args:
            scores: Array de scores
            
        Returns:
            Estadísticas descriptivas
        """
        return {
            'mean': float(np.mean(scores)),
            'median': float(np.median(scores)),
            'std': float(np.std(scores)),
            'var': float(np.var(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores)),
            'q25': float(np.percentile(scores, 25)),
            'q75': float(np.percentile(scores, 75)),
            'iqr': float(np.percentile(scores, 75) - np.percentile(scores, 25)),
            'skewness': float(stats.skew(scores)),
            'kurtosis': float(stats.kurtosis(scores)),
            'cv': float(np.std(scores) / np.mean(scores)) if np.mean(scores) != 0 else 0
        }
    
    def _analyze_separation(self, scores_normal: np.ndarray, 
                          scores_anomaly: np.ndarray) -> Dict[str, float]:
        """Analiza la separación entre distribuciones normales y anómalas.
        
        Args:
            scores_normal: Scores normales
            scores_anomaly: Scores anómalos
            
        Returns:
            Métricas de separación
        """
        # Cohen's d (effect size)
        pooled_std = np.sqrt(((len(scores_normal) - 1) * np.var(scores_normal) + 
                             (len(scores_anomaly) - 1) * np.var(scores_anomaly)) / 
                            (len(scores_normal) + len(scores_anomaly) - 2))
        
        cohens_d = (np.mean(scores_anomaly) - np.mean(scores_normal)) / pooled_std
        
        # Overlap coefficient
        min_max_normal = np.max(scores_normal)
        max_min_anomaly = np.min(scores_anomaly)
        overlap = max(0, min(min_max_normal, max_min_anomaly) - 
                     max(np.min(scores_normal), np.min(scores_anomaly)))
        total_range = max(np.max(scores_anomaly), np.max(scores_normal)) - \
                     min(np.min(scores_normal), np.min(scores_anomaly))
        overlap_coefficient = overlap / total_range if total_range > 0 else 0
        
        # Bhattacharyya distance (aproximación)
        mean_diff = np.mean(scores_anomaly) - np.mean(scores_normal)
        var_normal = np.var(scores_normal)
        var_anomaly = np.var(scores_anomaly)
        
        bhattacharyya_dist = 0.25 * np.log(0.25 * (var_normal/var_anomaly + 
                                                   var_anomaly/var_normal + 2)) + \
                           0.25 * (mean_diff**2) / (var_normal + var_anomaly)
        
        return {
            'cohens_d': float(cohens_d),
            'overlap_coefficient': float(overlap_coefficient),
            'bhattacharyya_distance': float(bhattacharyya_dist),
            'mean_difference': float(np.mean(scores_anomaly) - np.mean(scores_normal)),
            'std_ratio': float(np.std(scores_anomaly) / np.std(scores_normal)) 
                        if np.std(scores_normal) > 0 else float('inf')
        }
    
    def _perform_statistical_tests(self, scores_normal: np.ndarray, 
                                 scores_anomaly: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Realiza tests estadísticos entre distribuciones.
        
        Args:
            scores_normal: Scores normales
            scores_anomaly: Scores anómalos
            
        Returns:
            Resultados de tests estadísticos
        """
        tests = {}
        
        # Kolmogorov-Smirnov test
        ks_stat, ks_pvalue = ks_2samp(scores_normal, scores_anomaly)
        tests['kolmogorov_smirnov'] = {
            'statistic': float(ks_stat),
            'p_value': float(ks_pvalue),
            'significant': ks_pvalue < 0.05
        }
        
        # Mann-Whitney U test
        mw_stat, mw_pvalue = mannwhitneyu(scores_normal, scores_anomaly, 
                                         alternative='two-sided')
        tests['mann_whitney_u'] = {
            'statistic': float(mw_stat),
            'p_value': float(mw_pvalue),
            'significant': mw_pvalue < 0.05
        }
        
        # Welch's t-test (unequal variances)
        t_stat, t_pvalue = stats.ttest_ind(scores_normal, scores_anomaly, 
                                          equal_var=False)
        tests['welch_t_test'] = {
            'statistic': float(t_stat),
            'p_value': float(t_pvalue),
            'significant': t_pvalue < 0.05
        }
        
        return tests
    
    def analyze_feature_importance(self, X: np.ndarray, y: np.ndarray, 
                                 feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Analiza la importancia de features para detección de anomalías.
        
        Args:
            X: Matriz de features
            y: Etiquetas (0=normal, 1=anomaly)
            feature_names: Nombres de features
            
        Returns:
            Análisis de importancia de features
        """
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
        
        analysis = {
            'univariate_analysis': {},
            'correlation_analysis': {},
            'variance_analysis': {}
        }
        
        # Análisis univariado
        analysis['univariate_analysis'] = self._univariate_feature_analysis(
            X, y, feature_names
        )
        
        # Análisis de correlación
        analysis['correlation_analysis'] = self._correlation_analysis(
            X, y, feature_names
        )
        
        # Análisis de varianza
        analysis['variance_analysis'] = self._variance_analysis(
            X, y, feature_names
        )
        
        return analysis
    
    def _univariate_feature_analysis(self, X: np.ndarray, y: np.ndarray, 
                                   feature_names: List[str]) -> Dict[str, Any]:
        """Análisis univariado de features.
        
        Args:
            X: Matriz de features
            y: Etiquetas
            feature_names: Nombres de features
            
        Returns:
            Análisis univariado
        """
        results = []
        
        for i, feature_name in enumerate(feature_names):
            feature_values = X[:, i]
            normal_values = feature_values[y == 0]
            anomaly_values = feature_values[y == 1]
            
            # Test estadístico
            if len(np.unique(feature_values)) > 10:  # Continua
                stat, p_value = stats.ttest_ind(normal_values, anomaly_values, 
                                               equal_var=False)
                test_type = 'welch_t_test'
            else:  # Categórica
                contingency_table = pd.crosstab(feature_values, y)
                stat, p_value, _, _ = chi2_contingency(contingency_table)
                test_type = 'chi2_test'
            
            # Effect size
            if test_type == 'welch_t_test':
                pooled_std = np.sqrt(((len(normal_values) - 1) * np.var(normal_values) + 
                                     (len(anomaly_values) - 1) * np.var(anomaly_values)) / 
                                    (len(normal_values) + len(anomaly_values) - 2))
                effect_size = (np.mean(anomaly_values) - np.mean(normal_values)) / pooled_std
            else:
                effect_size = np.sqrt(stat / len(feature_values))  # Cramer's V
            
            results.append({
                'feature_name': feature_name,
                'test_type': test_type,
                'statistic': float(stat),
                'p_value': float(p_value),
                'effect_size': float(effect_size),
                'significant': p_value < 0.05,
                'normal_mean': float(np.mean(normal_values)),
                'anomaly_mean': float(np.mean(anomaly_values)),
                'normal_std': float(np.std(normal_values)),
                'anomaly_std': float(np.std(anomaly_values))
            })
        
        # Ordenar por p-value
        results.sort(key=lambda x: x['p_value'])
        
        return {
            'feature_results': results,
            'significant_features': [r['feature_name'] for r in results if r['significant']],
            'top_features_by_effect_size': sorted(results, key=lambda x: abs(x['effect_size']), reverse=True)[:10]
        }
    
    def _correlation_analysis(self, X: np.ndarray, y: np.ndarray, 
                            feature_names: List[str]) -> Dict[str, Any]:
        """Análisis de correlación entre features y etiquetas.
        
        Args:
            X: Matriz de features
            y: Etiquetas
            feature_names: Nombres de features
            
        Returns:
            Análisis de correlación
        """
        # Correlaciones de Pearson
        pearson_corrs = []
        for i, feature_name in enumerate(feature_names):
            corr, p_value = stats.pearsonr(X[:, i], y)
            pearson_corrs.append({
                'feature_name': feature_name,
                'correlation': float(corr),
                'p_value': float(p_value),
                'significant': p_value < 0.05
            })
        
        # Correlaciones de Spearman
        spearman_corrs = []
        for i, feature_name in enumerate(feature_names):
            corr, p_value = stats.spearmanr(X[:, i], y)
            spearman_corrs.append({
                'feature_name': feature_name,
                'correlation': float(corr),
                'p_value': float(p_value),
                'significant': p_value < 0.05
            })
        
        # Ordenar por correlación absoluta
        pearson_corrs.sort(key=lambda x: abs(x['correlation']), reverse=True)
        spearman_corrs.sort(key=lambda x: abs(x['correlation']), reverse=True)
        
        return {
            'pearson_correlations': pearson_corrs,
            'spearman_correlations': spearman_corrs,
            'top_pearson_features': pearson_corrs[:10],
            'top_spearman_features': spearman_corrs[:10]
        }
    
    def _variance_analysis(self, X: np.ndarray, y: np.ndarray, 
                         feature_names: List[str]) -> Dict[str, Any]:
        """Análisis de varianza de features.
        
        Args:
            X: Matriz de features
            y: Etiquetas
            feature_names: Nombres de features
            
        Returns:
            Análisis de varianza
        """
        variance_results = []
        
        for i, feature_name in enumerate(feature_names):
            feature_values = X[:, i]
            normal_values = feature_values[y == 0]
            anomaly_values = feature_values[y == 1]
            
            # Varianzas
            var_normal = np.var(normal_values)
            var_anomaly = np.var(anomaly_values)
            var_total = np.var(feature_values)
            
            # Ratio de varianzas
            var_ratio = var_anomaly / var_normal if var_normal > 0 else float('inf')
            
            # Test de Levene para igualdad de varianzas
            levene_stat, levene_p = stats.levene(normal_values, anomaly_values)
            
            variance_results.append({
                'feature_name': feature_name,
                'variance_normal': float(var_normal),
                'variance_anomaly': float(var_anomaly),
                'variance_total': float(var_total),
                'variance_ratio': float(var_ratio),
                'levene_statistic': float(levene_stat),
                'levene_p_value': float(levene_p),
                'equal_variances': levene_p > 0.05
            })
        
        # Ordenar por ratio de varianza
        variance_results.sort(key=lambda x: abs(np.log(x['variance_ratio'])) 
                            if x['variance_ratio'] != float('inf') else float('inf'), 
                            reverse=True)
        
        return {
            'variance_results': variance_results,
            'features_different_variances': [r['feature_name'] for r in variance_results 
                                           if not r['equal_variances']]
        }
    
    def analyze_clustering_quality(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Analiza la calidad del clustering/agrupamiento.
        
        Args:
            X: Datos
            labels: Etiquetas de cluster
            
        Returns:
            Métricas de calidad de clustering
        """
        if len(np.unique(labels)) < 2:
            return {'error': 'Se necesitan al menos 2 clusters'}
        
        metrics = {}
        
        try:
            # Silhouette Score
            silhouette_avg = silhouette_score(X, labels)
            metrics['silhouette_score'] = float(silhouette_avg)
            
            # Calinski-Harabasz Index
            ch_score = calinski_harabasz_score(X, labels)
            metrics['calinski_harabasz_score'] = float(ch_score)
            
            # Inertia (para K-means)
            if len(np.unique(labels)) <= 10:  # Solo para pocos clusters
                kmeans = KMeans(n_clusters=len(np.unique(labels)), random_state=42, n_init=10)
                kmeans.fit(X)
                metrics['inertia'] = float(kmeans.inertia_)
            
        except Exception as e:
            self.logger.warning(f"Error calculando métricas de clustering: {e}")
            metrics['error'] = str(e)
        
        return metrics
    
    def generate_statistical_report(self, analysis_results: Dict[str, Any]) -> str:
        """Genera reporte estadístico en formato texto.
        
        Args:
            analysis_results: Resultados de análisis
            
        Returns:
            Reporte en formato texto
        """
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("STATISTICAL ANALYSIS REPORT")
        report_lines.append("=" * 60)
        report_lines.append("")
        
        # Análisis de distribuciones
        if 'score_distribution_analysis' in analysis_results:
            dist_analysis = analysis_results['score_distribution_analysis']
            
            report_lines.append("1. SCORE DISTRIBUTION ANALYSIS")
            report_lines.append("-" * 40)
            
            # Estadísticas normales
            normal_stats = dist_analysis['normal_stats']
            report_lines.append(f"Normal Scores:")
            report_lines.append(f"  Mean: {normal_stats['mean']:.4f} ± {normal_stats['std']:.4f}")
            report_lines.append(f"  Median: {normal_stats['median']:.4f}")
            report_lines.append(f"  Range: [{normal_stats['min']:.4f}, {normal_stats['max']:.4f}]")
            report_lines.append(f"  Skewness: {normal_stats['skewness']:.4f}")
            report_lines.append(f"  Kurtosis: {normal_stats['kurtosis']:.4f}")
            report_lines.append("")
            
            # Estadísticas anómalas
            anomaly_stats = dist_analysis['anomaly_stats']
            report_lines.append(f"Anomaly Scores:")
            report_lines.append(f"  Mean: {anomaly_stats['mean']:.4f} ± {anomaly_stats['std']:.4f}")
            report_lines.append(f"  Median: {anomaly_stats['median']:.4f}")
            report_lines.append(f"  Range: [{anomaly_stats['min']:.4f}, {anomaly_stats['max']:.4f}]")
            report_lines.append(f"  Skewness: {anomaly_stats['skewness']:.4f}")
            report_lines.append(f"  Kurtosis: {anomaly_stats['kurtosis']:.4f}")
            report_lines.append("")
            
            # Análisis de separación
            sep_analysis = dist_analysis['separation_analysis']
            report_lines.append(f"Separation Analysis:")
            report_lines.append(f"  Cohen's d: {sep_analysis['cohens_d']:.4f}")
            report_lines.append(f"  Overlap Coefficient: {sep_analysis['overlap_coefficient']:.4f}")
            report_lines.append(f"  Bhattacharyya Distance: {sep_analysis['bhattacharyya_distance']:.4f}")
            report_lines.append("")
            
            # Tests estadísticos
            stat_tests = dist_analysis['statistical_tests']
            report_lines.append(f"Statistical Tests:")
            for test_name, test_result in stat_tests.items():
                significance = "***" if test_result['significant'] else "ns"
                report_lines.append(f"  {test_name}: p = {test_result['p_value']:.6f} {significance}")
            report_lines.append("")
        
        # Análisis de features
        if 'feature_importance_analysis' in analysis_results:
            feat_analysis = analysis_results['feature_importance_analysis']
            
            report_lines.append("2. FEATURE IMPORTANCE ANALYSIS")
            report_lines.append("-" * 40)
            
            # Top features significativas
            univ_analysis = feat_analysis['univariate_analysis']
            sig_features = univ_analysis['significant_features']
            report_lines.append(f"Significant Features ({len(sig_features)} total):")
            
            top_features = univ_analysis['top_features_by_effect_size'][:5]
            for i, feature in enumerate(top_features, 1):
                report_lines.append(f"  {i}. {feature['feature_name']}: ")
                report_lines.append(f"     Effect Size: {feature['effect_size']:.4f}")
                report_lines.append(f"     p-value: {feature['p_value']:.6f}")
            report_lines.append("")
            
            # Top correlaciones
            corr_analysis = feat_analysis['correlation_analysis']
            top_corr = corr_analysis['top_pearson_features'][:5]
            report_lines.append(f"Top Correlations with Anomaly Label:")
            for i, feature in enumerate(top_corr, 1):
                report_lines.append(f"  {i}. {feature['feature_name']}: r = {feature['correlation']:.4f}")
            report_lines.append("")
        
        # Análisis de clustering
        if 'clustering_analysis' in analysis_results:
            clust_analysis = analysis_results['clustering_analysis']
            
            report_lines.append("3. CLUSTERING QUALITY ANALYSIS")
            report_lines.append("-" * 40)
            
            if 'error' not in clust_analysis:
                report_lines.append(f"Silhouette Score: {clust_analysis.get('silhouette_score', 'N/A'):.4f}")
                report_lines.append(f"Calinski-Harabasz Score: {clust_analysis.get('calinski_harabasz_score', 'N/A'):.4f}")
                if 'inertia' in clust_analysis:
                    report_lines.append(f"Inertia: {clust_analysis['inertia']:.4f}")
            else:
                report_lines.append(f"Error: {clust_analysis['error']}")
            report_lines.append("")
        
        report_lines.append("=" * 60)
        report_lines.append("END OF REPORT")
        report_lines.append("=" * 60)
        
        return "\n".join(report_lines)
    
    def compute_effect_sizes(self, results_dict: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, float]:
        """Calcula effect sizes para comparar detectores.
        
        Args:
            results_dict: Diccionario con resultados de detectores
                         {detector_name: {'y_true': array, 'y_scores': array}}
            
        Returns:
            Effect sizes por detector
        """
        effect_sizes = {}
        
        for detector_name, results in results_dict.items():
            y_true = results['y_true']
            y_scores = results['y_scores']
            
            # Separar scores por clase
            normal_scores = y_scores[y_true == 0]
            anomaly_scores = y_scores[y_true == 1]
            
            # Calcular Cohen's d
            if len(normal_scores) > 0 and len(anomaly_scores) > 0:
                pooled_std = np.sqrt(((len(normal_scores) - 1) * np.var(normal_scores) + 
                                     (len(anomaly_scores) - 1) * np.var(anomaly_scores)) / 
                                    (len(normal_scores) + len(anomaly_scores) - 2))
                
                cohens_d = (np.mean(anomaly_scores) - np.mean(normal_scores)) / pooled_std
                effect_sizes[detector_name] = float(cohens_d)
            else:
                effect_sizes[detector_name] = 0.0
        
        return effect_sizes