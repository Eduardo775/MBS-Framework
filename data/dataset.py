# =============================================================================
# data/dataset.py — Dataset ISIC 2018 y PH2 para segmentación de lesiones
# =============================================================================
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader


class ISIC2018Dataset(Dataset):
    def __init__(self, dir_imagenes, dir_mascaras=None, transformaciones=None):
        self.dir_imagenes     = Path(dir_imagenes)
        self.dir_mascaras     = Path(dir_mascaras) if dir_mascaras else None
        self.transformaciones = transformaciones
        assert self.dir_imagenes.exists(), f"No encontrado: {self.dir_imagenes}"
        self.rutas_imagenes = sorted([
            p for p in self.dir_imagenes.iterdir()
            if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
        ])
        print(f"  ISIC2018: {len(self.rutas_imagenes)} imagenes <- {self.dir_imagenes.name}")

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
            # Albumentations Normalize ya escala a rango ImageNet — NO dividir entre 255
            imagen  = torch.tensor(r['image'].transpose(2,0,1).copy(), dtype=torch.float32)
            mascara = torch.tensor(r['mask'].copy(), dtype=torch.float32)
        else:
            imagen  = torch.tensor(imagen.transpose(2,0,1).copy(), dtype=torch.float32) / 255.0
            mascara = torch.tensor(mascara.copy(), dtype=torch.float32)

        if mascara.dim() == 2:
            mascara = mascara.unsqueeze(0)
        return imagen, mascara

    def obtener_nombre(self, idx):
        return self.rutas_imagenes[idx].stem


class PH2Dataset(Dataset):
    def __init__(self, dir_raiz, transformaciones=None):
        self.dir_raiz         = Path(dir_raiz)
        self.transformaciones = transformaciones
        assert self.dir_raiz.exists(), f"No encontrado: {self.dir_raiz}"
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
                for ext in ['.png', '.jpg']:
                    ri = caso / f"{id_caso}_Dermoscopic_Image" / f"{id_caso}{ext}"
                    rm = caso / f"{id_caso}_lesion" / f"{id_caso}_lesion{ext}"
                    if ri.exists() and rm.exists():
                        self.pares.append((ri, rm))
                        break
                else:
                    print(f"  Caso omitido: {id_caso}")
        print(f"  PH2: {len(self.pares)} casos validos <- {self.dir_raiz.name}")

    def __len__(self):
        return len(self.pares)

    def __getitem__(self, idx):
        ruta_img, ruta_mask = self.pares[idx]
        imagen  = cv2.cvtColor(cv2.imread(str(ruta_img)), cv2.COLOR_BGR2RGB)
        mascara = cv2.imread(str(ruta_mask), cv2.IMREAD_GRAYSCALE)
        mascara = (mascara > 127).astype(np.float32)
        if self.transformaciones:
            r       = self.transformaciones(image=imagen, mask=mascara)
            # Albumentations Normalize ya escala a rango ImageNet — NO dividir entre 255
            imagen  = torch.tensor(r['image'].transpose(2,0,1).copy(), dtype=torch.float32)
            mascara = torch.tensor(r['mask'].copy(), dtype=torch.float32)
        else:
            imagen  = torch.tensor(imagen.transpose(2,0,1).copy(), dtype=torch.float32) / 255.0
            mascara = torch.tensor(mascara.copy(), dtype=torch.float32)
        if mascara.dim() == 2:
            mascara = mascara.unsqueeze(0)
        return imagen, mascara

    def obtener_nombre(self, idx):
        return self.pares[idx][0].parent.parent.name


def crear_dataloaders(config: dict):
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
        dir_raiz=rutas['ph2']['dir_raiz'],
        transformaciones=t_val
    )
    kwargs = dict(num_workers=cfg_ent['num_workers'], pin_memory=cfg_ent['pin_memory'])
    loader_train     = DataLoader(ds_train,     batch_size=cfg_ent['batch_size'],              shuffle=True,  **kwargs)
    loader_val       = DataLoader(ds_val,       batch_size=config['evaluacion']['batch_size'], shuffle=False, **kwargs)
    loader_test_isic = DataLoader(ds_test_isic, batch_size=config['evaluacion']['batch_size'], shuffle=False, **kwargs)
    loader_test_ph2  = DataLoader(ds_test_ph2,  batch_size=config['evaluacion']['batch_size'], shuffle=False, **kwargs)
    print(f"\n{'='*50}")
    print(f"  Train ISIC 2018:  {len(ds_train):>5} imagenes")
    print(f"  Val   ISIC 2018:  {len(ds_val):>5} imagenes")
    print(f"  Test  ISIC 2018:  {len(ds_test_isic):>5} imagenes")
    print(f"  Test  PH2:        {len(ds_test_ph2):>5} imagenes")
    print(f"{'='*50}\n")
    return loader_train, loader_val, loader_test_isic, loader_test_ph2
