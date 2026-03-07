# =============================================================================
# data/dataset.py — Dataset ISIC 2018 y PH2 para segmentación de lesiones
# =============================================================================
# Implementa PyTorch Dataset para ambos benchmarks dermoscópicos.
# Sección 3.1 del paper: "Datasets" y Sección 3.2: "Preprocessing"
#
# Estructura esperada de directorios:
#   data/
#     ISIC2018/
#       train/images/*.jpg   train/masks/*.png
#       val/images/*.jpg     val/masks/*.png
#       test/images/*.jpg    test/masks/*.png
#     PH2/
#       images/*.bmp
#       masks/*.bmp
# =============================================================================

import os
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import yaml


class SegmentacionDermoscopica(Dataset):
    """
    Dataset unificado para ISIC 2018 y PH2.

    Carga pares (imagen, máscara) y aplica el pipeline de transformación
    especificado. Las máscaras se binarilizan a {0, 1} (Sección 3.2.3).

    Args:
        directorio_imagenes (str | Path): Ruta al directorio de imágenes.
        directorio_mascaras (str | Path): Ruta al directorio de máscaras.
        transformaciones (callable, optional): Pipeline A.Compose de albumentations.
        es_test (bool): Si True, no carga máscaras (solo inferencia).

    Atributos:
        rutas_imagenes (List[Path]): Lista ordenada de rutas de imágenes.
        rutas_mascaras (List[Path]): Lista ordenada de rutas de máscaras.

    Ejemplo:
        >>> from data.transforms import obtener_transformaciones_entrenamiento
        >>> cfg = yaml.safe_load(open('config.yaml'))
        >>> transforms = obtener_transformaciones_entrenamiento(cfg)
        >>> dataset = SegmentacionDermoscopica(
        ...     directorio_imagenes='data/ISIC2018/train/images',
        ...     directorio_mascaras='data/ISIC2018/train/masks',
        ...     transformaciones=transforms
        ... )
        >>> imagen, mascara = dataset[0]
        >>> print(imagen.shape)   # torch.Size([3, 192, 256])
        >>> print(mascara.shape)  # torch.Size([1, 192, 256])
    """

    # Extensiones válidas de imagen
    EXTENSIONES_IMAGEN  = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    EXTENSIONES_MASCARA = {'.png', '.bmp', '.jpg', '.jpeg'}

    def __init__(
        self,
        directorio_imagenes: str,
        directorio_mascaras: str,
        transformaciones=None,
        es_test: bool = False
    ):
        self.directorio_imagenes = Path(directorio_imagenes)
        self.directorio_mascaras = Path(directorio_mascaras)
        self.transformaciones    = transformaciones
        self.es_test             = es_test

        # Verificar que los directorios existen
        assert self.directorio_imagenes.exists(), \
            f"Directorio de imágenes no encontrado: {self.directorio_imagenes}"
        if not es_test:
            assert self.directorio_mascaras.exists(), \
                f"Directorio de máscaras no encontrado: {self.directorio_mascaras}"

        # Cargar y ordenar rutas
        self.rutas_imagenes = sorted([
            p for p in self.directorio_imagenes.iterdir()
            if p.suffix.lower() in self.EXTENSIONES_IMAGEN
        ])

        if not es_test:
            self.rutas_mascaras = sorted([
                p for p in self.directorio_mascaras.iterdir()
                if p.suffix.lower() in self.EXTENSIONES_MASCARA
            ])
            # Verificar que hay el mismo número de imágenes y máscaras
            assert len(self.rutas_imagenes) == len(self.rutas_mascaras), (
                f"Número de imágenes ({len(self.rutas_imagenes)}) "
                f"!= máscaras ({len(self.rutas_mascaras)})"
            )
        else:
            self.rutas_mascaras = []

        print(f"Dataset cargado: {len(self.rutas_imagenes)} imágenes "
              f"desde {self.directorio_imagenes}")

    def __len__(self) -> int:
        """Retorna el número de muestras en el dataset."""
        return len(self.rutas_imagenes)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Carga y transforma un par (imagen, máscara).

        Args:
            idx (int): Índice de la muestra.

        Returns:
            imagen (torch.Tensor): Tensor (3, H, W) normalizado.
            mascara (torch.Tensor): Tensor (1, H, W) binario {0, 1}.
                                    Si es_test=True, retorna tensor de ceros.
        """
        # ── Cargar imagen ────────────────────────────────────────────────────
        ruta_imagen = self.rutas_imagenes[idx]
        imagen = cv2.imread(str(ruta_imagen))
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)  # BGR → RGB

        # ── Cargar máscara ───────────────────────────────────────────────────
        if not self.es_test and len(self.rutas_mascaras) > 0:
            ruta_mascara = self.rutas_mascaras[idx]
            mascara = cv2.imread(str(ruta_mascara), cv2.IMREAD_GRAYSCALE)

            # Binarizar máscara a {0, 1} (Sección 3.2.3 del paper)
            mascara = (mascara > 127).astype(np.float32)
        else:
            # Para inferencia sin ground truth
            H, W = imagen.shape[:2]
            mascara = np.zeros((H, W), dtype=np.float32)

        # ── Aplicar transformaciones ─────────────────────────────────────────
        if self.transformaciones is not None:
            resultado = self.transformaciones(
                image=imagen,
                mask=mascara
            )
            imagen  = resultado['image']   # Tensor (3, H, W)
            mascara = resultado['mask']    # Tensor (H, W)
        else:
            # Conversión mínima si no hay transformaciones
            imagen  = torch.from_numpy(imagen.transpose(2, 0, 1)).float() / 255.0
            mascara = torch.from_numpy(mascara)

        # Asegurar que la máscara tenga dimensión de canal (1, H, W)
        if mascara.dim() == 2:
            mascara = mascara.unsqueeze(0)

        return imagen, mascara

    def obtener_nombre(self, idx: int) -> str:
        """
        Retorna el nombre del archivo de imagen (sin extensión).

        Útil para guardar resultados con el nombre original.

        Args:
            idx (int): Índice de la muestra.

        Returns:
            str: Nombre del archivo sin extensión.
        """
        return self.rutas_imagenes[idx].stem


def crear_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """
    Crea los DataLoaders para entrenamiento, validación, test ISIC y test PH2.

    Configura automáticamente los pipelines de transformación según la
    partición (entrenamiento con augmentación, validación/test sin augmentación).

    Args:
        config (dict): Configuración completa desde config.yaml.

    Returns:
        Tuple con (loader_train, loader_val, loader_test_isic, loader_test_ph2).

    Ejemplo:
        >>> cfg = yaml.safe_load(open('config.yaml'))
        >>> train_loader, val_loader, test_isic, test_ph2 = crear_dataloaders(cfg)
        >>> for imagenes, mascaras in train_loader:
        ...     print(imagenes.shape)  # (16, 3, 192, 256)
        ...     break
    """
    from data.transforms import (
        obtener_transformaciones_entrenamiento,
        obtener_transformaciones_validacion
    )

    rutas    = config['rutas']
    cfg_ent  = config['entrenamiento']
    datos    = rutas['datos_raiz']

    # ── Transformaciones ─────────────────────────────────────────────────────
    t_train = obtener_transformaciones_entrenamiento(config)
    t_val   = obtener_transformaciones_validacion(config)

    # ── Datasets ─────────────────────────────────────────────────────────────
    ds_train = SegmentacionDermoscopica(
        directorio_imagenes=os.path.join(datos, rutas['isic2018']['train_imagenes']),
        directorio_mascaras=os.path.join(datos, rutas['isic2018']['train_mascaras']),
        transformaciones=t_train
    )

    ds_val = SegmentacionDermoscopica(
        directorio_imagenes=os.path.join(datos, rutas['isic2018']['val_imagenes']),
        directorio_mascaras=os.path.join(datos, rutas['isic2018']['val_mascaras']),
        transformaciones=t_val
    )

    ds_test_isic = SegmentacionDermoscopica(
        directorio_imagenes=os.path.join(datos, rutas['isic2018']['test_imagenes']),
        directorio_mascaras=os.path.join(datos, rutas['isic2018']['test_mascaras']),
        transformaciones=t_val
    )

    ds_test_ph2 = SegmentacionDermoscopica(
        directorio_imagenes=os.path.join(datos, rutas['ph2']['test_imagenes']),
        directorio_mascaras=os.path.join(datos, rutas['ph2']['test_mascaras']),
        transformaciones=t_val
    )

    # ── DataLoaders ──────────────────────────────────────────────────────────
    kwargs_comun = dict(
        num_workers=cfg_ent['num_workers'],
        pin_memory=cfg_ent['pin_memory']
    )

    loader_train = DataLoader(
        ds_train,
        batch_size=cfg_ent['batch_size'],
        shuffle=True,
        **kwargs_comun
    )

    loader_val = DataLoader(
        ds_val,
        batch_size=config['evaluacion']['batch_size'],
        shuffle=False,
        **kwargs_comun
    )

    loader_test_isic = DataLoader(
        ds_test_isic,
        batch_size=config['evaluacion']['batch_size'],
        shuffle=False,
        **kwargs_comun
    )

    loader_test_ph2 = DataLoader(
        ds_test_ph2,
        batch_size=config['evaluacion']['batch_size'],
        shuffle=False,
        **kwargs_comun
    )

    # Resumen de los datasets
    print(f"\n{'='*50}")
    print(f"  Datasets creados correctamente")
    print(f"{'='*50}")
    print(f"  Train ISIC 2018:  {len(ds_train):>5} imágenes")
    print(f"  Val   ISIC 2018:  {len(ds_val):>5} imágenes")
    print(f"  Test  ISIC 2018:  {len(ds_test_isic):>5} imágenes")
    print(f"  Test  PH2:        {len(ds_test_ph2):>5} imágenes")
    print(f"{'='*50}\n")

    return loader_train, loader_val, loader_test_isic, loader_test_ph2
