# =============================================================================
# training/train.py — Training loop completo del MBS-Framework
# =============================================================================
# Implementa el Algoritmo 1 del paper con:
#   - Mixed precision (torch.cuda.amp) para T4 x2
#   - DataParallel para multi-GPU
#   - Early stopping (patience=10)
#   - CosineAnnealingLR
#   - Logging completo (WandB + CSV) para Figure 8
#   - Checkpointing cada N épocas + mejor modelo
# =============================================================================

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from pathlib import Path
from tqdm import tqdm
from typing import Dict, Tuple
import numpy as np
import random

# Agregar raíz del proyecto al path
sys.path.append(str(Path(__file__).parent.parent))

from models.framework  import MBSFramework
from losses.hybrid_loss import HybridLoss
from data.dataset       import crear_dataloaders
from utils.metrics      import calcular_todas_metricas, AcumuladorMetricas
from utils.checkpoints  import guardar_checkpoint, cargar_checkpoint
from utils.logger       import Logger


def fijar_semilla(semilla: int = 42):
    """
    Fija la semilla para reproducibilidad completa.

    Args:
        semilla (int): Valor de semilla. Default: 42.
    """
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def entrenar_epoch(
    framework:    MBSFramework,
    loader:       torch.utils.data.DataLoader,
    optimizador:  torch.optim.Optimizer,
    perdida_fn:   HybridLoss,
    scaler:       GradScaler,
    config:       dict,
    dispositivo:  torch.device
) -> Dict[str, float]:
    """
    Ejecuta una época completa de entrenamiento.

    Implementa el Algoritmo 1 del paper (Stage 1-6) para todos
    los mini-batches del conjunto de entrenamiento.

    Args:
        framework: MBSFramework instancia.
        loader: DataLoader de entrenamiento.
        optimizador: Adam optimizer.
        perdida_fn: HybridLoss instancia.
        scaler: GradScaler para mixed precision.
        config: Configuración del experimento.
        dispositivo: torch.device.

    Returns:
        dict con 'L_coarse', 'L_ref', 'L_total' promediados sobre la época.
    """
    framework.train()

    acum_coarse = 0.0
    acum_ref    = 0.0
    acum_total  = 0.0
    n_batches   = 0

    barra = tqdm(loader, desc="  Entrenamiento", leave=False)

    for imagenes, mascaras in barra:
        imagenes = imagenes.to(dispositivo, non_blocking=True)
        mascaras = mascaras.to(dispositivo, non_blocking=True)

        optimizador.zero_grad()

        # ── Forward pass con mixed precision ──────────────────────────────
        with autocast("cuda", enabled=config['entrenamiento']['mixed_precision']):

            # Algoritmo 1: Stages 1-4
            salidas = framework(imagenes, modo='train')

            # Algoritmo 1: Stage 5 — Cálculo de pérdidas (Ec. 15-16)
            perdidas = framework.calcular_perdidas(
                salidas, mascaras, perdida_fn, config
            )

        # ── Algoritmo 1: Stage 6 — Backpropagation ────────────────────────
        # Nota: El stop-gradient en Mc ya fue aplicado en framework.forward()
        # mediante Mc.detach(). Por tanto:
        #   - L_coarse actualiza SOLO Coarse-SN (vía ∇_fc L_coarse)
        #   - L_ref    actualiza Enhanced-SN Y Coarse-SN (vía ω del MFR)
        #   - L_total  actualiza MFR (vía ∇_g L_total)
        scaler.scale(perdidas['L_total']).backward()

        # Gradient clipping — estabiliza entrenamiento con alta varianza
        scaler.unscale_(optimizador)
        torch.nn.utils.clip_grad_norm_(
            framework.parameters(),
            max_norm=config['entrenamiento'].get('grad_clip', 1.0)
        )

        scaler.step(optimizador)
        scaler.update()

        # Acumular pérdidas
        acum_coarse += perdidas['L_coarse'].item()
        acum_ref    += perdidas['L_ref'].item()
        acum_total  += perdidas['L_total'].item()
        n_batches   += 1

        # Actualizar barra de progreso
        barra.set_postfix({
            'L_total':  f"{perdidas['L_total'].item():.4f}",
            'L_coarse': f"{perdidas['L_coarse'].item():.4f}",
            'L_ref':    f"{perdidas['L_ref'].item():.4f}"
        })

    return {
        'L_coarse': acum_coarse / n_batches,
        'L_ref':    acum_ref    / n_batches,
        'L_total':  acum_total  / n_batches
    }


@torch.no_grad()
def validar_epoch(
    framework:   MBSFramework,
    loader:      torch.utils.data.DataLoader,
    perdida_fn:  HybridLoss,
    config:      dict,
    dispositivo: torch.device
) -> Dict[str, float]:
    """
    Evalúa el framework en el conjunto de validación.

    Args:
        framework: MBSFramework en modo eval.
        loader: DataLoader de validación.
        perdida_fn: HybridLoss.
        config: Configuración.
        dispositivo: torch.device.

    Returns:
        dict con métricas promedio: dice_val, iou_val, hd_val, etc.
    """
    framework.eval()

    acumulador = AcumuladorMetricas()
    acum_loss  = 0.0
    n_batches  = 0

    barra = tqdm(loader, desc="  Validación", leave=False)

    for imagenes, mascaras in barra:
        imagenes = imagenes.to(dispositivo, non_blocking=True)
        mascaras = mascaras.to(dispositivo, non_blocking=True)

        salidas  = framework(imagenes, modo='inference')
        Pr       = salidas['Pr']

        # Pérdida de validación (solo L_ref)
        loss = perdida_fn(Pr, mascaras)
        acum_loss += loss.item()
        n_batches += 1

        # Métricas por imagen
        acumulador.actualizar_por_imagen(
            Pr.cpu(),
            mascaras.cpu(),
            umbral=config['evaluacion']['umbral_binario']
        )

    resumen = acumulador.resumen()

    return {
        'val_loss':        acum_loss / n_batches,
        'dice_val':        resumen['dice']['media'],
        'iou_val':         resumen['iou']['media'],
        'hd_val':          resumen['hausdorff']['media'],
        'asd_val':         resumen['asd']['media'],
        'sensitivity_val': resumen['sensitivity']['media'],
        'specificity_val': resumen['specificity']['media']
    }


def entrenar(config_path: str = 'config.yaml', reanudar: str = None):
    """
    Función principal de entrenamiento del MBS-Framework.

    Ejecuta el pipeline completo de entrenamiento:
        1. Configuración del entorno y semilla
        2. Creación de dataloaders
        3. Inicialización del framework, pérdida, optimizador
        4. Loop de entrenamiento con early stopping
        5. Logging continuo para Figure 8
        6. Checkpointing del mejor modelo

    Args:
        config_path (str): Ruta al archivo config.yaml.
        reanudar    (str): Ruta a checkpoint para reanudar entrenamiento.
                           None para entrenar desde cero.
    """
    # ── Configuración ────────────────────────────────────────────────────────
    with open(config_path) as f:
        config = yaml.safe_load(f)

    fijar_semilla(config['entrenamiento']['semilla'])

    dispositivo = torch.device(
        config['gpu']['dispositivo'] if torch.cuda.is_available() else 'cpu'
    )
    print(f"\n{'='*60}")
    print(f"  MBS-Framework — Entrenamiento")
    print(f"  Dispositivo: {dispositivo}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"{'='*60}")

    # ── Dataloaders ──────────────────────────────────────────────────────────
    loader_train, loader_val, _, _ = crear_dataloaders(config)

    # ── Framework ────────────────────────────────────────────────────────────
    framework = MBSFramework(config).to(dispositivo)

    if config['gpu']['usar_multi_gpu']:
        framework.configurar_multi_gpu()

    # Resumen de parámetros
    params = framework.contar_parametros()
    print(f"\n  Parámetros entrenables:")
    print(f"    Coarse-SN:   {params['coarse_sn']:>12,}")
    print(f"    Enhanced-SN: {params['enhanced_sn']:>12,}")
    print(f"    MFR:         {params['mfr']:>12,}")
    print(f"    Total:       {params['total']:>12,}")

    # ── Pérdida, Optimizador, Scheduler ─────────────────────────────────────
    perdida_fn  = HybridLoss(config)

    optimizador = optim.Adam(
        framework.parameters(),
        lr=config['entrenamiento']['lr_inicial'],
        weight_decay=config['entrenamiento']['weight_decay']
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizador,
        T_max=config['entrenamiento']['scheduler']['T_max']
    )

    scaler = GradScaler("cuda", enabled=config['entrenamiento']['mixed_precision'])

    # ── Reanudar entrenamiento ───────────────────────────────────────────────
    epoch_inicio = 0
    mejor_dice   = 0.0

    if reanudar:
        info = cargar_checkpoint(reanudar, framework, optimizador, scheduler, dispositivo)
        epoch_inicio = info['epoch'] + 1
        mejor_dice   = info['metrica_val']
        print(f"  Reanudando desde época {epoch_inicio}")

    # ── Logger ───────────────────────────────────────────────────────────────
    logger = Logger(config)

    # ── Early Stopping ───────────────────────────────────────────────────────
    paciencia_actual = 0
    paciencia_max    = config['entrenamiento']['paciencia']

    # ══════════════════════════════════════════════════════════════════════════
    # LOOP PRINCIPAL DE ENTRENAMIENTO
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n  Iniciando entrenamiento ({config['entrenamiento']['epocas']} épocas máx.)\n")

    for epoch in range(epoch_inicio, config['entrenamiento']['epocas']):

        lr_actual = optimizador.param_groups[0]['lr']
        print(f"  Época {epoch+1:>3}/{config['entrenamiento']['epocas']} | LR: {lr_actual:.2e}")

        # ── Entrenamiento ────────────────────────────────────────────────────
        metricas_train = entrenar_epoch(
            framework, loader_train, optimizador,
            perdida_fn, scaler, config, dispositivo
        )

        # ── Validación ───────────────────────────────────────────────────────
        metricas_val = validar_epoch(
            framework, loader_val, perdida_fn, config, dispositivo
        )

        # ── Actualizar scheduler ─────────────────────────────────────────────
        scheduler.step()

        # ── Logging ─────────────────────────────────────────────────────────
        metricas_epoch = {
            **metricas_train,
            **metricas_val,
            'lr': lr_actual
        }
        logger.registrar_epoch(epoch + 1, metricas_epoch)

        # Imprimir resumen de época
        print(
            f"    L_coarse: {metricas_train['L_coarse']:.4f} | "
            f"L_ref: {metricas_train['L_ref']:.4f} | "
            f"L_total: {metricas_train['L_total']:.4f} | "
            f"Dice_val: {metricas_val['dice_val']:.4f} | "
            f"HD_val: {metricas_val['hd_val']:.2f}px"
        )

        # ── Checkpointing ────────────────────────────────────────────────────
        dice_val   = metricas_val['dice_val']
        es_mejor   = dice_val > mejor_dice

        if es_mejor:
            mejor_dice       = dice_val
            paciencia_actual = 0
        else:
            paciencia_actual += 1

        # Guardar checkpoint periódico
        if (epoch + 1) % config['entrenamiento']['guardar_cada'] == 0:
            guardar_checkpoint(
                framework, optimizador, scheduler,
                epoch + 1, dice_val, config,
                es_mejor=es_mejor
            )
        elif es_mejor:
            guardar_checkpoint(
                framework, optimizador, scheduler,
                epoch + 1, dice_val, config,
                es_mejor=True
            )

        # ── Early Stopping ───────────────────────────────────────────────────
        if paciencia_actual >= paciencia_max:
            print(f"\n  Early stopping en época {epoch+1} "
                  f"(sin mejora por {paciencia_max} épocas)")
            break

    # ── Finalización ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Entrenamiento completado")
    print(f"  Mejor Dice de validación: {mejor_dice:.4f}")
    print(f"{'='*60}\n")

    logger.finalizar()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Entrenar MBS-Framework')
    parser.add_argument('--config',   type=str, default='config.yaml',
                        help='Ruta al archivo de configuración')
    parser.add_argument('--reanudar', type=str, default=None,
                        help='Ruta a checkpoint para reanudar entrenamiento')
    args = parser.parse_args()

    entrenar(config_path=args.config, reanudar=args.reanudar)
