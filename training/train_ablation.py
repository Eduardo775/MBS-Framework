# =============================================================================
# training/train_ablation.py — Entrenamiento de variantes para Tabla 7
# =============================================================================
# Variantes:
#   'base'              → sin MFR, solo Dice Loss
#   'base_mfr'          → con MFR, solo Dice Loss
#   'base_hybrid'       → sin MFR, con Hybrid Loss
#   'full'              → con MFR, con Hybrid Loss
# =============================================================================

import os, sys, yaml, torch, torch.nn as nn, torch.optim as optim
from torch.amp import GradScaler, autocast
from pathlib import Path
from tqdm import tqdm
import numpy as np, random

sys.path.append(str(Path(__file__).parent.parent))

from models.coarse_sn   import CoarseSN
from models.enhanced_sn import EnhancedSN
from models.mfr         import MFR
from losses.hybrid_loss import HybridLoss, DiceLoss
from data.dataset       import crear_dataloaders
from utils.metrics      import AcumuladorMetricas
from utils.checkpoints  import guardar_checkpoint
from utils.logger       import Logger


class MBSVariante(nn.Module):
    """Framework con MFR y HybridLoss opcionales para ablation study."""

    def __init__(self, config, usar_mfr=True, usar_hybrid_loss=True):
        super().__init__()
        self.usar_mfr          = usar_mfr
        self.usar_hybrid_loss  = usar_hybrid_loss
        self.config            = config

        self.coarse_sn   = CoarseSN(config)
        self.enhanced_sn = EnhancedSN(config)

        if usar_mfr:
            self.mfr = MFR(
                canales_coarse=config['arquitectura']['mfr']['canales_coarse'],
                canales_enhanced=config['arquitectura']['mfr']['canales_enhanced'],
                ratio_reduccion=config['arquitectura']['mfr']['ratio_reduccion']
            )

    def forward(self, I, modo='train'):
        Pc, Mc, Fc = self.coarse_sn(I)

        Mc_input = Mc.detach() if modo == 'train' else Mc
        I_aug    = torch.cat([I, Mc_input], dim=1)

        if self.usar_mfr:
            _, Fe    = self.enhanced_sn(I_aug, Fc_prima=None)
            Fe_tilde = self.mfr(Fc, Fe)
            Pr, _    = self.enhanced_sn(I_aug, Fc_prima=Fe_tilde)
        else:
            # Sin MFR: Enhanced-SN directo sin recalibración
            Pr, _ = self.enhanced_sn(I_aug, Fc_prima=None)

        return {'Pc': Pc, 'Mc': Mc, 'Pr': Pr}

    def calcular_perdidas(self, salidas, Y, perdida_fn, config):
        alpha    = config['perdida']['alpha']
        L_coarse = perdida_fn(salidas['Pc'], Y)
        L_ref    = perdida_fn(salidas['Pr'], Y)
        L_total  = alpha * L_coarse + (1 - alpha) * L_ref
        return {'L_coarse': L_coarse, 'L_ref': L_ref, 'L_total': L_total}

    def configurar_multi_gpu(self):
        if torch.cuda.device_count() > 1:
            self.enhanced_sn = nn.DataParallel(self.enhanced_sn)
            if self.usar_mfr:
                self.mfr = nn.DataParallel(self.mfr)

    def contar_parametros(self):
        def _c(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
        d = {'coarse_sn': _c(self.coarse_sn), 'enhanced_sn': _c(self.enhanced_sn)}
        if self.usar_mfr:
            d['mfr'] = _c(self.mfr)
        d['total'] = sum(d.values())
        return d


def fijar_semilla(s=42):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def entrenar_variante(
    config_path:      str,
    nombre_variante:  str,   # 'base' | 'base_mfr' | 'base_hybrid' | 'full'
):
    """
    Entrena una variante del ablation study.

    Args:
        config_path:     Ruta al config.yaml
        nombre_variante: Nombre de la variante a entrenar
    """
    VARIANTES = {
        'base':         {'usar_mfr': False, 'usar_hybrid_loss': False},
        'base_mfr':     {'usar_mfr': True,  'usar_hybrid_loss': False},
        'base_hybrid':  {'usar_mfr': False, 'usar_hybrid_loss': True},
        'full':         {'usar_mfr': True,  'usar_hybrid_loss': True},
    }

    assert nombre_variante in VARIANTES, f"Variante desconocida: {nombre_variante}"
    opts = VARIANTES[nombre_variante]

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Ajustar rutas de checkpoint/log por variante
    config['entrenamiento']['nombre_run']  = nombre_variante
    config['logging']['nombre_run']        = nombre_variante

    ckpt_base = config['rutas']['checkpoints']
    log_base  = config['rutas']['logs']
    config['rutas']['checkpoints'] = f"{ckpt_base}/{nombre_variante}"
    config['rutas']['logs']        = f"{log_base}/{nombre_variante}"

    os.makedirs(config['rutas']['checkpoints'], exist_ok=True)
    os.makedirs(config['rutas']['logs'],        exist_ok=True)

    fijar_semilla(config['entrenamiento']['semilla'])
    dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*60}")
    print(f"  Ablation — Variante: {nombre_variante.upper()}")
    print(f"  MFR: {'✓' if opts['usar_mfr'] else '✗'}  |  "
          f"Hybrid Loss: {'✓' if opts['usar_hybrid_loss'] else '✗'}")
    print(f"{'='*60}\n")

    # Dataloaders
    loader_train, loader_val, _, _ = crear_dataloaders(config)

    # Modelo
    framework = MBSVariante(config, **opts).to(dispositivo)
    if config['gpu']['usar_multi_gpu']:
        framework.configurar_multi_gpu()

    params = framework.contar_parametros()
    print(f"  Parámetros totales: {params['total']:,}")

    # Función de pérdida
    if opts['usar_hybrid_loss']:
        perdida_fn = HybridLoss(config)
    else:
        perdida_fn = DiceLoss()

    optimizador = optim.Adam(
        framework.parameters(),
        lr=config['entrenamiento']['lr_inicial'],
        weight_decay=config['entrenamiento']['weight_decay']
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizador, T_max=config['entrenamiento']['scheduler']['T_max']
    )
    scaler = GradScaler("cuda", enabled=config['entrenamiento']['mixed_precision'])
    logger = Logger(config)

    mejor_dice      = 0.0
    paciencia_actual = 0
    paciencia_max    = config['entrenamiento']['paciencia']

    print(f"  Iniciando entrenamiento ({config['entrenamiento']['epocas']} épocas máx.)\n")

    for epoch in range(config['entrenamiento']['epocas']):

        # ── Entrenamiento ────────────────────────────────────────────────────
        framework.train()
        acum_total = 0.0
        n_batches  = 0

        for imagenes, mascaras in tqdm(loader_train, desc=f"  Época {epoch+1}", leave=False):
            imagenes = imagenes.to(dispositivo)
            mascaras = mascaras.to(dispositivo)
            optimizador.zero_grad()

            with autocast("cuda", enabled=config['entrenamiento']['mixed_precision']):
                salidas  = framework(imagenes, modo='train')
                perdidas = framework.calcular_perdidas(salidas, mascaras, perdida_fn, config)

            scaler.scale(perdidas['L_total']).backward()
            scaler.step(optimizador)
            scaler.update()

            acum_total += perdidas['L_total'].item()
            n_batches  += 1

        L_total_epoch = acum_total / n_batches

        # ── Validación ───────────────────────────────────────────────────────
        framework.eval()
        acumulador = AcumuladorMetricas()

        with torch.no_grad():
            for imagenes, mascaras in loader_val:
                imagenes = imagenes.to(dispositivo)
                mascaras = mascaras.to(dispositivo)
                salidas  = framework(imagenes, modo='inference')
                acumulador.actualizar_por_imagen(
                    salidas['Pr'].cpu(), mascaras.cpu(), umbral=0.5
                )

        resumen  = acumulador.resumen()
        dice_val = resumen['dice']['media']
        hd_val   = resumen['hausdorff']['media']

        scheduler.step()

        print(f"  Época {epoch+1:>3} | L_total: {L_total_epoch:.4f} | "
              f"Dice_val: {dice_val:.4f} | HD_val: {hd_val:.2f}px")

        # Logging
        logger.registrar_epoch(epoch+1, {
            'L_total': L_total_epoch, 'dice_val': dice_val,
            'hd_val': hd_val, 'lr': optimizador.param_groups[0]['lr']
        })

        # Checkpoint
        es_mejor = dice_val > mejor_dice
        if es_mejor:
            mejor_dice       = dice_val
            paciencia_actual = 0
            guardar_checkpoint(framework, optimizador, scheduler,
                               epoch+1, dice_val, config, es_mejor=True)
            print(f"  ✓ Mejor modelo guardado: Dice val = {mejor_dice:.4f}")
        else:
            paciencia_actual += 1

        if paciencia_actual >= paciencia_max:
            print(f"\n  Early stopping en época {epoch+1}")
            break

    print(f"\n{'='*60}")
    print(f"  Variante {nombre_variante} completada")
    print(f"  Mejor Dice val: {mejor_dice:.4f}")
    print(f"{'='*60}\n")

    logger.finalizar()
    return mejor_dice


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',   type=str, default='config.yaml')
    parser.add_argument('--variante', type=str, required=True,
                        choices=['base', 'base_mfr', 'base_hybrid', 'full'])
    args = parser.parse_args()
    entrenar_variante(config_path=args.config, nombre_variante=args.variante)
