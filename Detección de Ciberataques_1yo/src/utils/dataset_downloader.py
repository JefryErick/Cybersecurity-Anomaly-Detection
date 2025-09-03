"""Módulo para descarga automática de datasets de ciberseguridad.

Este módulo proporciona funciones para descargar automáticamente
los datasets CICIDS2017 y UNSW-NB15 desde sus fuentes oficiales.
"""

import os
import requests
import zipfile
import tarfile
import gzip
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List
from urllib.parse import urlparse
import hashlib
import time
from tqdm import tqdm
import pandas as pd

from .logger import get_logger
from .config import get_config


class DatasetDownloader:
    """Descargador automático de datasets de ciberseguridad."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Inicializa el descargador.
        
        Args:
            config: Configuración del descargador
        """
        self.logger = get_logger("dataset_downloader")
        
        if config is None:
            config = get_config('datasets', {})
        
        self.config = config
        self.base_data_dir = Path(config.get('base_data_dir', 'data'))
        self.raw_data_dir = self.base_data_dir / 'raw'
        self.processed_data_dir = self.base_data_dir / 'processed'
        
        # Crear directorios
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        # URLs y configuraciones de datasets
        self.dataset_configs = {
            'cicids2017': {
                'name': 'CICIDS2017',
                'base_url': 'https://www.unb.ca/cic/datasets/ids-2017.html',
                'files': {
                    'monday': {
                        'url': 'http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCVE/Monday-WorkingHours.pcap_ISCX.csv',
                        'filename': 'Monday-WorkingHours.pcap_ISCX.csv'
                    },
                    'tuesday': {
                        'url': 'http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCVE/Tuesday-WorkingHours.pcap_ISCX.csv',
                        'filename': 'Tuesday-WorkingHours.pcap_ISCX.csv'
                    },
                    'wednesday': {
                        'url': 'http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv',
                        'filename': 'Wednesday-workingHours.pcap_ISCX.csv'
                    },
                    'thursday_morning': {
                        'url': 'http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCVE/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
                        'filename': 'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv'
                    },
                    'thursday_afternoon': {
                        'url': 'http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCVE/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
                        'filename': 'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv'
                    },
                    'friday_morning': {
                        'url': 'http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCVE/Friday-WorkingHours-Morning.pcap_ISCX.csv',
                        'filename': 'Friday-WorkingHours-Morning.pcap_ISCX.csv'
                    },
                    'friday_afternoon': {
                        'url': 'http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
                        'filename': 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv'
                    },
                    'friday_afternoon_portscan': {
                        'url': 'http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCVE/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
                        'filename': 'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv'
                    }
                },
                'total_size_gb': 8.0,
                'description': 'Canadian Institute for Cybersecurity Intrusion Detection System 2017'
            },
            'unsw_nb15': {
                'name': 'UNSW-NB15',
                'base_url': 'https://research.unsw.edu.au/projects/unsw-nb15-dataset',
                'files': {
                    'training_set': {
                        'url': 'https://cloudstor.aarnet.edu.au/plus/s/2DhnLGDdEECo4ys/download?path=%2FUNSW-NB15%20-%20CSV%20Files&files=UNSW_NB15_training-set.csv',
                        'filename': 'UNSW_NB15_training-set.csv'
                    },
                    'testing_set': {
                        'url': 'https://cloudstor.aarnet.edu.au/plus/s/2DhnLGDdEECo4ys/download?path=%2FUNSW-NB15%20-%20CSV%20Files&files=UNSW_NB15_testing-set.csv',
                        'filename': 'UNSW_NB15_testing-set.csv'
                    },
                    'features': {
                        'url': 'https://cloudstor.aarnet.edu.au/plus/s/2DhnLGDdEECo4ys/download?path=%2FUNSW-NB15%20-%20CSV%20Files&files=NUSW-NB15_features.csv',
                        'filename': 'NUSW-NB15_features.csv'
                    }
                },
                'total_size_gb': 2.0,
                'description': 'University of New South Wales Network-Based 15 Dataset'
            }
        }
    
    def download_file(self, url: str, filepath: Path, 
                     chunk_size: int = 8192, timeout: int = 30) -> bool:
        """Descarga un archivo desde una URL.
        
        Args:
            url: URL del archivo
            filepath: Ruta donde guardar el archivo
            chunk_size: Tamaño del chunk para descarga
            timeout: Timeout en segundos
            
        Returns:
            True si la descarga fue exitosa
        """
        try:
            self.logger.info(f"Descargando: {url}")
            
            # Crear directorio padre si no existe
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            # Realizar request con stream
            response = requests.get(url, stream=True, timeout=timeout)
            response.raise_for_status()
            
            # Obtener tamaño del archivo
            total_size = int(response.headers.get('content-length', 0))
            
            # Descargar con barra de progreso
            with open(filepath, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, 
                         desc=filepath.name) as pbar:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            self.logger.info(f"Descarga completada: {filepath}")
            return True
            
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Error descargando {url}: {e}")
            # Eliminar archivo parcial si existe
            if filepath.exists():
                filepath.unlink()
            return False
        
        except Exception as e:
            self.logger.error(f"Error inesperado descargando {url}: {e}")
            if filepath.exists():
                filepath.unlink()
            return False
    
    def verify_file_integrity(self, filepath: Path, 
                            expected_hash: Optional[str] = None) -> bool:
        """Verifica la integridad de un archivo descargado.
        
        Args:
            filepath: Ruta del archivo
            expected_hash: Hash esperado (opcional)
            
        Returns:
            True si el archivo es válido
        """
        if not filepath.exists():
            return False
        
        # Verificar que el archivo no esté vacío
        if filepath.stat().st_size == 0:
            self.logger.warning(f"Archivo vacío: {filepath}")
            return False
        
        # Verificar hash si se proporciona
        if expected_hash:
            file_hash = self._calculate_file_hash(filepath)
            if file_hash != expected_hash:
                self.logger.warning(f"Hash no coincide para {filepath}")
                return False
        
        # Verificar que sea un CSV válido
        if filepath.suffix.lower() == '.csv':
            try:
                # Intentar leer las primeras líneas
                pd.read_csv(filepath, nrows=5)
                return True
            except Exception as e:
                self.logger.warning(f"Archivo CSV inválido {filepath}: {e}")
                return False
        
        return True
    
    def _calculate_file_hash(self, filepath: Path, algorithm: str = 'md5') -> str:
        """Calcula el hash de un archivo.
        
        Args:
            filepath: Ruta del archivo
            algorithm: Algoritmo de hash
            
        Returns:
            Hash del archivo
        """
        hash_obj = hashlib.new(algorithm)
        
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_obj.update(chunk)
        
        return hash_obj.hexdigest()
    
    def download_cicids2017(self, files_to_download: Optional[List[str]] = None,
                           force_redownload: bool = False) -> Dict[str, bool]:
        """Descarga el dataset CICIDS2017.
        
        Args:
            files_to_download: Lista de archivos específicos a descargar
            force_redownload: Forzar re-descarga de archivos existentes
            
        Returns:
            Diccionario con estado de descarga por archivo
        """
        self.logger.info("Iniciando descarga de CICIDS2017")
        
        dataset_config = self.dataset_configs['cicids2017']
        dataset_dir = self.raw_data_dir / 'cicids2017'
        dataset_dir.mkdir(exist_ok=True)
        
        # Determinar archivos a descargar
        if files_to_download is None:
            files_to_download = list(dataset_config['files'].keys())
        
        download_results = {}
        
        for file_key in files_to_download:
            if file_key not in dataset_config['files']:
                self.logger.warning(f"Archivo no reconocido: {file_key}")
                download_results[file_key] = False
                continue
            
            file_config = dataset_config['files'][file_key]
            filepath = dataset_dir / file_config['filename']
            
            # Verificar si ya existe y es válido
            if filepath.exists() and not force_redownload:
                if self.verify_file_integrity(filepath):
                    self.logger.info(f"Archivo ya existe y es válido: {filepath}")
                    download_results[file_key] = True
                    continue
                else:
                    self.logger.warning(f"Archivo existente inválido, re-descargando: {filepath}")
            
            # Descargar archivo
            success = self.download_file(file_config['url'], filepath)
            
            if success:
                # Verificar integridad
                if self.verify_file_integrity(filepath):
                    download_results[file_key] = True
                    self.logger.info(f"Descarga exitosa: {file_key}")
                else:
                    download_results[file_key] = False
                    self.logger.error(f"Archivo descargado inválido: {file_key}")
            else:
                download_results[file_key] = False
            
            # Pausa entre descargas para ser respetuoso con el servidor
            time.sleep(2)
        
        # Resumen
        successful = sum(download_results.values())
        total = len(download_results)
        self.logger.info(f"CICIDS2017: {successful}/{total} archivos descargados exitosamente")
        
        return download_results
    
    def download_unsw_nb15(self, force_redownload: bool = False) -> Dict[str, bool]:
        """Descarga el dataset UNSW-NB15.
        
        Args:
            force_redownload: Forzar re-descarga de archivos existentes
            
        Returns:
            Diccionario con estado de descarga por archivo
        """
        self.logger.info("Iniciando descarga de UNSW-NB15")
        
        dataset_config = self.dataset_configs['unsw_nb15']
        dataset_dir = self.raw_data_dir / 'unsw_nb15'
        dataset_dir.mkdir(exist_ok=True)
        
        download_results = {}
        
        for file_key, file_config in dataset_config['files'].items():
            filepath = dataset_dir / file_config['filename']
            
            # Verificar si ya existe y es válido
            if filepath.exists() and not force_redownload:
                if self.verify_file_integrity(filepath):
                    self.logger.info(f"Archivo ya existe y es válido: {filepath}")
                    download_results[file_key] = True
                    continue
                else:
                    self.logger.warning(f"Archivo existente inválido, re-descargando: {filepath}")
            
            # Descargar archivo
            success = self.download_file(file_config['url'], filepath)
            
            if success:
                # Verificar integridad
                if self.verify_file_integrity(filepath):
                    download_results[file_key] = True
                    self.logger.info(f"Descarga exitosa: {file_key}")
                else:
                    download_results[file_key] = False
                    self.logger.error(f"Archivo descargado inválido: {file_key}")
            else:
                download_results[file_key] = False
            
            # Pausa entre descargas
            time.sleep(2)
        
        # Resumen
        successful = sum(download_results.values())
        total = len(download_results)
        self.logger.info(f"UNSW-NB15: {successful}/{total} archivos descargados exitosamente")
        
        return download_results
    
    def download_all_datasets(self, force_redownload: bool = False) -> Dict[str, Dict[str, bool]]:
        """Descarga todos los datasets disponibles.
        
        Args:
            force_redownload: Forzar re-descarga de archivos existentes
            
        Returns:
            Diccionario con resultados de descarga por dataset
        """
        self.logger.info("Iniciando descarga de todos los datasets")
        
        all_results = {}
        
        # Descargar CICIDS2017
        try:
            all_results['cicids2017'] = self.download_cicids2017(force_redownload=force_redownload)
        except Exception as e:
            self.logger.error(f"Error descargando CICIDS2017: {e}")
            all_results['cicids2017'] = {}
        
        # Descargar UNSW-NB15
        try:
            all_results['unsw_nb15'] = self.download_unsw_nb15(force_redownload=force_redownload)
        except Exception as e:
            self.logger.error(f"Error descargando UNSW-NB15: {e}")
            all_results['unsw_nb15'] = {}
        
        return all_results
    
    def get_download_status(self) -> Dict[str, Dict[str, Any]]:
        """Obtiene el estado de descarga de todos los datasets.
        
        Returns:
            Estado de descarga por dataset
        """
        status = {}
        
        for dataset_name, dataset_config in self.dataset_configs.items():
            dataset_dir = self.raw_data_dir / dataset_name
            
            dataset_status = {
                'name': dataset_config['name'],
                'description': dataset_config['description'],
                'total_files': len(dataset_config['files']),
                'downloaded_files': 0,
                'valid_files': 0,
                'files_status': {},
                'total_size_gb': dataset_config['total_size_gb']
            }
            
            for file_key, file_config in dataset_config['files'].items():
                filepath = dataset_dir / file_config['filename']
                
                file_status = {
                    'exists': filepath.exists(),
                    'valid': False,
                    'size_mb': 0
                }
                
                if filepath.exists():
                    dataset_status['downloaded_files'] += 1
                    file_status['size_mb'] = filepath.stat().st_size / (1024 * 1024)
                    
                    if self.verify_file_integrity(filepath):
                        file_status['valid'] = True
                        dataset_status['valid_files'] += 1
                
                dataset_status['files_status'][file_key] = file_status
            
            # Calcular porcentaje de completitud
            dataset_status['completion_percentage'] = (
                dataset_status['valid_files'] / dataset_status['total_files'] * 100
            )
            
            status[dataset_name] = dataset_status
        
        return status
    
    def print_download_status(self):
        """Imprime el estado de descarga de forma legible."""
        status = self.get_download_status()
        
        print("\n" + "=" * 60)
        print("DATASET DOWNLOAD STATUS")
        print("=" * 60)
        
        for dataset_name, dataset_status in status.items():
            print(f"\n{dataset_status['name']} ({dataset_name.upper()})")
            print("-" * 40)
            print(f"Description: {dataset_status['description']}")
            print(f"Progress: {dataset_status['valid_files']}/{dataset_status['total_files']} files ")
            print(f"         ({dataset_status['completion_percentage']:.1f}% complete)")
            print(f"Expected Size: ~{dataset_status['total_size_gb']} GB")
            
            if dataset_status['valid_files'] > 0:
                print("\nDownloaded Files:")
                for file_key, file_status in dataset_status['files_status'].items():
                    if file_status['valid']:
                        print(f"  ✓ {file_key}: {file_status['size_mb']:.1f} MB")
                    elif file_status['exists']:
                        print(f"  ✗ {file_key}: {file_status['size_mb']:.1f} MB (invalid)")
            
            missing_files = [k for k, v in dataset_status['files_status'].items() 
                           if not v['valid']]
            if missing_files:
                print(f"\nMissing/Invalid Files: {', '.join(missing_files)}")
        
        print("\n" + "=" * 60)
    
    def clean_invalid_files(self) -> Dict[str, List[str]]:
        """Limpia archivos inválidos o corruptos.
        
        Returns:
            Diccionario con archivos eliminados por dataset
        """
        self.logger.info("Limpiando archivos inválidos")
        
        cleaned_files = {}
        
        for dataset_name, dataset_config in self.dataset_configs.items():
            dataset_dir = self.raw_data_dir / dataset_name
            cleaned_files[dataset_name] = []
            
            for file_key, file_config in dataset_config['files'].items():
                filepath = dataset_dir / file_config['filename']
                
                if filepath.exists() and not self.verify_file_integrity(filepath):
                    try:
                        filepath.unlink()
                        cleaned_files[dataset_name].append(file_config['filename'])
                        self.logger.info(f"Archivo inválido eliminado: {filepath}")
                    except Exception as e:
                        self.logger.error(f"Error eliminando archivo {filepath}: {e}")
        
        return cleaned_files


def download_datasets_cli():
    """Función CLI para descargar datasets."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Descarga datasets de ciberseguridad')
    parser.add_argument('--dataset', choices=['cicids2017', 'unsw_nb15', 'all'], 
                       default='all', help='Dataset a descargar')
    parser.add_argument('--force', action='store_true', 
                       help='Forzar re-descarga de archivos existentes')
    parser.add_argument('--status', action='store_true', 
                       help='Mostrar estado de descarga')
    parser.add_argument('--clean', action='store_true', 
                       help='Limpiar archivos inválidos')
    
    args = parser.parse_args()
    
    downloader = DatasetDownloader()
    
    if args.status:
        downloader.print_download_status()
        return
    
    if args.clean:
        cleaned = downloader.clean_invalid_files()
        print(f"Archivos limpiados: {cleaned}")
        return
    
    if args.dataset == 'cicids2017':
        results = downloader.download_cicids2017(force_redownload=args.force)
    elif args.dataset == 'unsw_nb15':
        results = downloader.download_unsw_nb15(force_redownload=args.force)
    else:
        results = downloader.download_all_datasets(force_redownload=args.force)
    
    print(f"\nResultados de descarga: {results}")
    downloader.print_download_status()


if __name__ == '__main__':
    download_datasets_cli()