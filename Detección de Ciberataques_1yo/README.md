# Comparative Analysis of Classical Unsupervised Methods for Cybersecurity Anomaly Detection

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research-yellow.svg)]()

## 📋 Description

This project presents a systematic comparative analysis of classical unsupervised learning algorithms for cybersecurity anomaly detection. The framework evaluates different unsupervised techniques including Isolation Forest, One-Class SVM, and DBSCAN both individually and through an ensemble mechanism.

### 🎯 Key Features

- **Classical Methods Comparison**: Systematic evaluation of Isolation Forest, One-Class SVM, and DBSCAN
- **Ensemble Approach**: Combined methodology for improved detection
- **Benchmark Datasets**: Evaluation on UNSW-NB15 dataset
- **Scientific Evaluation**: Complete metrics and automated reports
- **Visualization Tools**: Scientific plots and statistical analysis
- **Reproducible Pipeline**: From data loading to final results

## 🏗️ Project Structure

```
├── src/
│   ├── preprocessing/     # Data loading and preprocessing
│   ├── models/           # Classical anomaly detection models
│   ├── ensemble/         # Ensemble detection system
│   ├── evaluation/       # Metrics and scientific evaluation
│   ├── visualization/    # Plots and statistical analysis
│   └── utils/           # Utilities (config, logging)
├── imgpaper/            # Paper figures
├── config.yaml          # Main configuration
├── main.py             # Main script
├── RESTIformato.tex    # Research paper
└── requirements.txt    # Dependencies
```

## 🚀 Installation

### Requirements

- **Python**: 3.8 or higher
- **RAM**: Minimum 8GB, recommended 16GB
- **Storage**: ~5GB for datasets and results

### 1. Clone Repository

```bash
git clone https://github.com/usuario/cybersecurity-anomaly-detection
cd cybersecurity-anomaly-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Dataset

Place the UNSW-NB15 dataset in the `data/raw/unsw_nb15/` directory or modify the paths in `config.yaml`.

## 🔧 Usage

### Basic Execution

```bash
python main.py
```

### Advanced Options

```bash
# Run with specific configuration
python main.py --config custom_config.yaml

# Run evaluation only
python run_real_evaluation.py

# Run optimization experiments
python run_optimized_experiments.py
```

## 📊 Results

The system generates comprehensive evaluation results including:

- **Performance Metrics**: ROC-AUC, Precision, Recall, F1-Score
- **Statistical Analysis**: Significance tests and confidence intervals
- **Visualizations**: ROC curves, Precision-Recall curves, Confusion matrices
- **Comparative Analysis**: Performance comparison across methods

### Key Findings

- **DBSCAN** achieved the best individual performance (ROC-AUC: 0.391, F1-Score: 0.560)
- **Ensemble approach** showed mixed results (ROC-AUC: 0.27, F1-Score: 0.13)
- **High false positive rates** highlight challenges in cybersecurity anomaly detection

## 📁 Configuration

The system uses a YAML configuration file (`config.yaml`) for easy customization:

```yaml
data:
  dataset: "unsw_nb15"
  test_size: 0.2
  random_state: 42

models:
  isolation_forest:
    contamination: 0.1
    random_state: 42
  
  dbscan:
    eps: 0.5
    min_samples: 5
  
  one_class_svm:
    nu: 0.1
    kernel: "rbf"
```

## 📈 Visualization

The project generates scientific-quality visualizations:

- ROC Curves comparison
- Precision-Recall curves
- Confusion matrices
- Performance comparison charts
- Statistical analysis plots

## 🔬 Research Paper

This project is accompanied by a research paper (`RESTIformato.tex`) that provides:

- Systematic methodology description
- Comprehensive experimental evaluation
- Statistical significance analysis
- Discussion of limitations and challenges

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 Citation

If you use this work in your research, please cite:

```bibtex
@article{quispe2024comparative,
  title={Comparative Analysis of Classical Unsupervised Methods for Cybersecurity Anomaly Detection},
  author={Quispe-Ramos, Jefry-Erick},
  journal={Research Paper},
  year={2024}
}
```

## 👥 Authors

- **Jefry-Erick Quispe-Ramos** - *Universidad Nacional del Altiplano, Puno, Perú*

## 🙏 Acknowledgments

- UNSW-NB15 dataset creators
- scikit-learn community
- Research community in cybersecurity anomaly detection