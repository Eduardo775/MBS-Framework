# =============================================================================
# data/dataset.py — Dataset ISIC 2018 y PH2 para segmentación de lesiones
# =============================================================================
# Estructura ISIC 2018 (oficial challenge):
#   ISIC2018_Task1-2_Training_Input/        ← imágenes (.jpg)
#   ISIC2018_Task1_Training_GroundTruth/    ← máscaras (_segmentation.png)
#   ISIC2018_Task1-2_Validation_Input/
#   ISIC2018_Task1_Validation_GroundTruth/
#   ISIC2018_Task1-2_Test_Input/
#   ISIC2018_Task1_Test_GroundTruth/
#
# Estructura PH2 (por carpeta por imagen):
#   PH2 Dataset images/
#     IMD002/
#       IMD002_Dermoscopic_Image/IMD002.bmp   ← imagen
#       IMD002_lesion/IMD002_lesion.bmp        ← máscara
#     IMD003/
#     ...
# =============================================================================

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader


class ISIC2018Dataset(Dataset):
    """
    Dataset para ISIC 2018 Task 1.

    Convención de nombres:
        Imagen:  ISIC_0024306.jpg
        Máscara: ISIC_0024306_segmentation.png

    Args:
        dir_imagenes (str): Carpeta con imágenes.
        dir_mascaras (str): Carpeta con máscaras. None para inferencia.
        transformaciones: Pipeline albumentations.
    """

    def __init__(self, dir_imagenes, dir_mascaras=None, transformaciones=None):
        self.dir_imagenes     = Path(dir_imagenes)
        self.dir_mascaras     = Path(dir_mascaras) if dir_mascaras else None
        self.transformaciones = transformaciones

        assert self.dir_imagenes.exists(), \
            f"No encontrado: {self.dir_imagenes}"

        self.rutas_imagenes = sorted([
            p for p in self.dir_imagenes.iterdir()
            if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
        ])
        print(f"  ISIC2018: {len(self.rutas_imagenes)} imágenes ← {self.dir_imagenes.name}")

    def __len__(self):
        return len(self.rutas_imagenes)

    def __getitem__(self, idx):
        ruta_img = self.rutas_imagenes[idx]
        imagen   = cv2.cvtColor(cv2.imread(str(ruta_img)), cv2.COLOR_BGR2RGB)

        if self.dir_mascaras is not None:
            nombre_mask = ruta_img.stem + '_segmentation.png'
            ruta_mask   = self.dir_mascaras / nombre_mask
            if not ruta_mask.exists():
                candidatos = list(self.dir_mascaras.glob(f"{ruta_img.stem}*"))
                ruta_mask  = candidatos[0] if candidatos else None
            mascara = cv2.imread(str(ruta_mask), cv2.IMREAD_GRAYSCALE)
            mascara = (mascara > 127).astype(np.float32)
        else:
            H, W    = imagen.shape[:2]
            mascara = np.zeros((H, W), dtype=np.float32)

        if self.transformaciones:
            r       = self.transformaciones(image=imagen, mask=mascara)
            imagen  = r['image']
            mascara = r['mask']
        else:
            imagen  = torch.from_numpy(imagen.transpose(2,0,1)).float() / 255.0
            mascara = torch.from_numpy(mascara)

        if mascara.dim() == 2:
            mascara = mascara.unsqueeze(0)
        return imagen, mascara

    def obtener_nombre(self, idx):
        return self.rutas_imagenes[idx].stem


class PH2Dataset(Dataset):
    """
    Dataset para PH2 con estructura anidada por caso.

    Estructura:
        PH2 Dataset images/
          IMD002/
            IMD002_Dermoscopic_Image/IMD002.bmp
            IMD002_lesion/IMD002_lesion.bmp
          IMD003/
          ...

    Args:
        dir_raiz (str): Ruta a "PH2 Dataset images".
        transformaciones: Pipeline albumentations.
    """

    def __init__(self, dir_raiz, transformaciones=None):
        self.dir_raiz         = Path(dir_raiz)
        self.transformaciones = transformaciones

        assert self.dir_raiz.exists(), f"No encontrado: {self.dir_raiz}"

        # Construir pares (imagen, máscara) para cada caso IMD***
        self.pares = []
        for caso in sorted(self.dir_raiz.iterdir()):
            if not (caso.is_dir() and caso.name.startswith('IMD')):
                continue
            id_caso   = caso.name
            ruta_img  = caso / f"{id_caso}_Dermoscopic_Image" / f"{id_caso}.bmp"
            ruta_mask = caso / f"{id_caso}_lesion" / f"{id_caso}_lesion.bmp"

            if ruta_img.exists() and ruta_mask.exists():
                self.pares.append((ruta_img, ruta_mask))
            else:
                # Intentar extensiones alternativas
                for ext in ['.png', '.jpg']:
                    ri = caso / f"{id_caso}_Dermoscopic_Image" / f"{id_caso}{ext}"
                    rm = caso / f"{id_caso}_lesion" / f"{id_caso}_lesion{ext}"
                    if ri.exists() and rm.exists():
                        self.pares.append((ri, rm))
                        break
                else:
                    print(f"  ⚠ Caso omitido: {id_caso}")

        print(f"  PH2: {len(self.pares)} casos válidos ← {self.dir_raiz.name}")

    def __len__(self):
        return len(self.pares)

    def __getitem__(self, idx):
        ruta_img, ruta_mask = self.pares[idx]

        imagen  = cv2.cvtColor(cv2.imread(str(ruta_img)), cv2.COLOR_BGR2RGB)
        mascara = cv2.imread(str(ruta_mask), cv2.IMREAD_GRAYSCALE)
        mascara = (mascara > 127).astype(np.float32)

        if self.transformaciones:
            r       = self.transformaciones(image=imagen, mask=mascara)
            imagen  = r['image']
            mascara = r['mask']
        else:
            imagen  = torch.from_numpy(imagen.transpose(2,0,1)).float() / 255.0
            mascara = torch.from_numpy(mascara)

        if mascara.dim() == 2:
            mascara = mascara.unsqueeze(0)
        return imagen, mascara

    def obtener_nombre(self, idx):
        return self.pares[idx][0].parent.parent.name


def crear_dataloaders(config: dict):
    """
    Crea los 4 DataLoaders del pipeline: train, val, test ISIC, test PH2.

    Args:
        config (dict): Configuración desde config.yaml.

    Returns:
        Tuple: (loader_train, loader_val, loader_test_isic, loader_test_ph2)
    """
    from data.transforms import (
        obtener_transformaciones_entrenamiento,
        obtener_transformaciones_validacion
    )

    rutas   = config['rutas']
    datos   = rutas['datos_raiz']
    cfg_ent = config['entrenamiento']

    t_train = obtener_transformaciones_entrenamiento(config)
    t_val   = obtener_transformaciones_validacion(config)

    ds_train = ISIC2018Dataset(
        dir_imagenes=os.path.join(datos, rutas['isic2018']['train_imagenes']),
        dir_mascaras=os.path.join(datos, rutas['isic2018']['train_mascaras']),
        transformaciones=t_train
    )
    ds_val = ISIC2018Dataset(
        dir_imagenes=os.path.join(datos, rutas['isic2018']['val_imagenes']),
        dir_mascaras=os.path.join(datos, rutas['isic2018']['val_mascaras']),
        transformaciones=t_val
    )
    ds_test_isic = ISIC2018Dataset(
        dir_imagenes=os.path.join(datos, rutas['isic2018']['test_imagenes']),
        dir_mascaras=os.path.join(datos, rutas['isic2018']['test_mascaras']),
        transformaciones=t_val
    )
    ds_test_ph2 = PH2Dataset(
        dir_raiz=os.path.join(datos, rutas['ph2']['dir_raiz']),
        transformaciones=t_val
    )

    kwargs = dict(num_workers=cfg_ent['num_workers'], pin_memory=cfg_ent['pin_memory'])

    loader_train     = DataLoader(ds_train,     batch_size=cfg_ent['batch_size'],   shuffle=True,  **kwargs)
    loader_val       = DataLoader(ds_val,       batch_size=config['evaluacion']['batch_size'], shuffle=False, **kwargs)
    loader_test_isic = DataLoader(ds_test_isic, batch_size=config['evaluacion']['batch_size'], shuffle=False, **kwargs)
    loader_test_ph2  = DataLoader(ds_test_ph2,  batch_size=config['evaluacion']['batch_size'], shuffle=False, **kwargs)

    print(f"\n{'='*50}")
    print(f"  Datasets listos")
    print(f"  Train ISIC 2018:  {len(ds_train):>5} imágenes")
    print(f"  Val   ISIC 2018:  {len(ds_val):>5} imágenes")
    print(f"  Test  ISIC 2018:  {len(ds_test_isic):>5} imágenes")
    print(f"  Test  PH2:        {len(ds_test_ph2):>5} imágenes")
    print(f"{'='*50}\n")

    return loader_train, loader_val, loader_test_isic, loader_test_ph2
