# =============================================================================
# utils/logger.py — Logging de experimentos (WandB + CSV)
# =============================================================================

import csv
import os
from pathlib import Path
from typing import Dict, Optional
import json


class Logger:
    """
    Logger de experimentos con soporte para WandB y CSV local.

    Registra métricas de entrenamiento y validación en cada época,
    generando el archivo training_log.csv necesario para Figure 8.

    Args:
        config (dict): Configuración desde config.yaml.
        nombre_run (str, optional): Nombre del experimento.
    """

    def __init__(self, config: dict, nombre_run: Optional[str] = None):
        self.config     = config
        self.usar_wandb = config['logging']['usar_wandb']
        self.directorio = Path(config['rutas']['logs'])
        self.directorio.mkdir(parents=True, exist_ok=True)

        nombre = nombre_run or config['logging']['nombre_run']

        # ── CSV local ────────────────────────────────────────────────────────
        self.ruta_csv = self.directorio / f"{nombre}_training_log.csv"
        self.campos_csv = [
            'epoch', 'L_coarse', 'L_ref', 'L_total',
            'dice_val', 'iou_val', 'hd_val', 'asd_val',
            'sensitivity_val', 'specificity_val', 'lr'
        ]
        self._inicializar_csv()

        # ── WandB ────────────────────────────────────────────────────────────
        if self.usar_wandb:
            try:
                import wandb
                wandb.init(
                    project=config['logging']['proyecto'],
                    entity=config['logging']['entidad'] or None,
                    name=nombre,
                    config=config
                )
                self.wandb = wandb
                print("  ✓ WandB inicializado")
            except Exception as e:
                print(f"  ⚠ WandB no disponible: {e}. Usando solo CSV.")
                self.usar_wandb = False
                self.wandb = None
        else:
            self.wandb = None

    def _inicializar_csv(self):
        """Crea el archivo CSV con encabezados si no existe."""
        if not self.ruta_csv.exists():
            with open(self.ruta_csv, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.campos_csv)
                writer.writeheader()

    def registrar_epoch(self, epoch: int, metricas: Dict):
        """
        Registra métricas de una época en CSV y WandB.

        Args:
            epoch (int): Número de época.
            metricas (dict): Diccionario con valores de pérdida y métricas.
        """
        # CSV
        fila = {'epoch': epoch}
        fila.update({k: metricas.get(k, '') for k in self.campos_csv[1:]})
        with open(self.ruta_csv, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.campos_csv)
            writer.writerow(fila)

        # WandB
        if self.usar_wandb and self.wandb:
            self.wandb.log({'epoch': epoch, **metricas})

    def finalizar(self):
        """Cierra la sesión de WandB al terminar el entrenamiento."""
        if self.usar_wandb and self.wandb:
            self.wandb.finish()
            print("  ✓ WandB finalizado")
