# =============================================================================
# utils/checkpoints.py — Gestión de checkpoints del modelo
# =============================================================================

import os
import torch
from pathlib import Path
from typing import Dict, Optional
import json


def guardar_checkpoint(
    modelo,
    optimizador,
    scheduler,
    epoch:       int,
    metrica_val: float,
    config:      dict,
    es_mejor:    bool = False,
    nombre:      Optional[str] = None
):
    """
    Guarda checkpoint completo del framework.

    Guarda estado del modelo, optimizador, scheduler y métricas
    para permitir reanudación exacta del entrenamiento.

    Args:
        modelo: Instancia de MBSFramework.
        optimizador: Optimizador Adam.
        scheduler: CosineAnnealingLR.
        epoch (int): Época actual.
        metrica_val (float): Dice de validación (para tracking del mejor modelo).
        config (dict): Configuración del experimento.
        es_mejor (bool): Si True, también guarda como 'best_model.pth'.
        nombre (str, optional): Nombre personalizado del checkpoint.
    """
    directorio = Path(config['rutas']['checkpoints'])
    directorio.mkdir(parents=True, exist_ok=True)

    estado = {
        'epoch':            epoch,
        'metrica_val':      metrica_val,
        'modelo_estado':    modelo.state_dict(),
        'optimizador_estado': optimizador.state_dict(),
        'scheduler_estado': scheduler.state_dict(),
        'config':           config
    }

    # Checkpoint periódico
    nombre_archivo = nombre or f"checkpoint_epoch_{epoch:04d}.pth"
    ruta = directorio / nombre_archivo
    torch.save(estado, ruta)

    # Mejor modelo
    if es_mejor:
        ruta_mejor = directorio / 'best_model.pth'
        torch.save(estado, ruta_mejor)
        print(f"  ✓ Mejor modelo guardado: Dice val = {metrica_val:.4f}")


def cargar_checkpoint(
    ruta:       str,
    modelo,
    optimizador = None,
    scheduler   = None,
    dispositivo: str = 'cuda'
) -> Dict:
    """
    Carga checkpoint y restaura estado del modelo.

    Args:
        ruta (str): Ruta al archivo .pth.
        modelo: Instancia de MBSFramework a restaurar.
        optimizador: Opcional — restaurar estado del optimizador.
        scheduler: Opcional — restaurar estado del scheduler.
        dispositivo (str): 'cuda' o 'cpu'.

    Returns:
        dict con 'epoch' y 'metrica_val' del checkpoint cargado.
    """
    estado = torch.load(ruta, map_location=dispositivo)

    modelo.load_state_dict(estado['modelo_estado'])

    if optimizador is not None:
        optimizador.load_state_dict(estado['optimizador_estado'])

    if scheduler is not None:
        scheduler.load_state_dict(estado['scheduler_estado'])

    print(f"  ✓ Checkpoint cargado: epoch {estado['epoch']}, "
          f"Dice val = {estado['metrica_val']:.4f}")

    return {
        'epoch':       estado['epoch'],
        'metrica_val': estado['metrica_val']
    }
