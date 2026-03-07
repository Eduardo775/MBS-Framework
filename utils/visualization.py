# =============================================================================
# utils/visualization.py — Funciones base de visualización
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path
from typing import List, Optional, Tuple


# Parámetros globales de estilo para figuras del paper
ESTILO_PAPER = {
    'figure.dpi':        300,
    'figure.facecolor':  'white',
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'font.size':         10,
    'axes.labelsize':    11,
    'axes.titlesize':    12,
}


def desnormalizar_imagen(tensor: torch.Tensor) -> np.ndarray:
    """
    Revierte la normalización ImageNet para visualización.

    Args:
        tensor (torch.Tensor): Imagen normalizada (3, H, W) o (B, 3, H, W).

    Returns:
        np.ndarray: Imagen en rango [0, 255] uint8 con forma (H, W, 3).
    """
    media = np.array([0.485, 0.456, 0.406])
    std   = np.array([0.229, 0.224, 0.225])

    if tensor.dim() == 4:
        tensor = tensor[0]   # Tomar primera imagen del batch

    img = tensor.cpu().numpy().transpose(1, 2, 0)   # (H, W, 3)
    img = img * std + media
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def tensor_a_mascara(tensor: torch.Tensor, umbral: float = 0.5) -> np.ndarray:
    """
    Convierte tensor de probabilidad a máscara binaria numpy.

    Args:
        tensor (torch.Tensor): Probabilidades (1, H, W) o (B, 1, H, W).
        umbral (float): Umbral de binarización.

    Returns:
        np.ndarray: Máscara binaria (H, W) ∈ {0, 1}.
    """
    if tensor.dim() == 4:
        tensor = tensor[0]
    return (tensor.squeeze().cpu().numpy() >= umbral).astype(np.uint8)


def superponer_mapa_calor(
    imagen:    np.ndarray,
    mapa:      np.ndarray,
    alpha:     float = 0.5,
    cmap:      str   = 'jet'
) -> np.ndarray:
    """
    Superpone un mapa de calor sobre una imagen RGB.

    Usado para visualizar mapas de atención de los Attention Gates
    y el módulo MFR (Figure 11 del paper).

    Args:
        imagen (np.ndarray): Imagen RGB (H, W, 3) uint8.
        mapa   (np.ndarray): Mapa normalizado (H, W) ∈ [0, 1].
        alpha  (float): Transparencia del mapa. Default: 0.5.
        cmap   (str): Colormap de matplotlib. Default: 'jet'.

    Returns:
        np.ndarray: Imagen con mapa superpuesto (H, W, 3) uint8.
    """
    import cv2

    # Normalizar mapa a [0, 255]
    mapa_norm = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-7)
    mapa_color = plt.get_cmap(cmap)(mapa_norm)[:, :, :3]
    mapa_uint8 = (mapa_color * 255).astype(np.uint8)

    # Redimensionar si es necesario
    if mapa_uint8.shape[:2] != imagen.shape[:2]:
        mapa_uint8 = cv2.resize(
            mapa_uint8,
            (imagen.shape[1], imagen.shape[0]),
            interpolation=cv2.INTER_LINEAR
        )

    # Mezclar
    resultado = (alpha * mapa_uint8 + (1 - alpha) * imagen).astype(np.uint8)
    return resultado


def guardar_figura(fig, nombre: str, directorio: str, formato: str = 'png'):
    """
    Guarda una figura matplotlib en alta resolución.

    Args:
        fig: Figura matplotlib.
        nombre (str): Nombre del archivo (sin extensión).
        directorio (str): Directorio de destino.
        formato (str): Formato de salida ('png', 'pdf', 'svg').
    """
    Path(directorio).mkdir(parents=True, exist_ok=True)
    ruta = Path(directorio) / f"{nombre}.{formato}"
    fig.savefig(ruta, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Figura guardada: {ruta}")
