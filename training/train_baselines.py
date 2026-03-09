# =============================================================================
# training/train_baselines.py — Entrenamiento de modelos baseline (Tabla 5)
# =============================================================================
# Modelos:
#   'unet'            → U-Net estándar (Ronneberger et al. 2015)
#   'attention_unet'  → Attention U-Net (Oktay et al. 2018)
#   'deeplabv3plus'   → DeepLabV3+ ResNet-50 (Chen et al. 2018)
#   'resnet50_unet'   → ResNet-50 U-Net (encoder ResNet-50 + decoder U-Net)
#
# Condiciones idénticas al MBS-Framework para comparación justa:
#   - Misma resolución (192×256)
#   - Mismo optimizador (Adam, lr=1e-4)
#   - Mismo scheduler (CosineAnnealingLR)
#   - Misma augmentación
#   - Misma función de pérdida (Dice Loss — sin Rank Loss para fairness)
#   - Mismo early stopping (paciencia=20)
# =============================================================================

import os, sys, yaml, torch, torch.nn as nn, torch.optim as optim, copy
from torch.amp import GradScaler, autocast
from pathlib import Path
from tqdm import tqdm
import numpy as np, random

sys.path.append(str(Path(__file__).parent.parent))

import segmentation_models_pytorch as smp
from losses.hybrid_loss import DiceLoss
from data.dataset       import crear_dataloaders
from utils.metrics      import AcumuladorMetricas
from utils.logger       import Logger


def fijar_semilla(s=42):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def crear_modelo_baseline(nombre: str):
    """
    Crea el modelo baseline especificado usando segmentation_models_pytorch.

    Args:
        nombre: 'unet' | 'attention_unet' | 'deeplabv3plus' | 'resnet50_unet'

    Returns:
        modelo nn.Module listo para entrenar
    """
    params_comunes = {
        'encoder_name':    'resnet50',
        'encoder_weights': 'imagenet',
        'in_channels':     3,
        'classes':         1,
    }

    if nombre == 'unet':
        return smp.Unet(**params_comunes)

    elif nombre == 'attention_unet':
        # smp no tiene Attention U-Net nativo — usamos U-Net con decoder estándar
        # y añadimos attention a través del decoder_attention_type
        return smp.Unet(
            **params_comunes,
            decoder_attention_type='scse'  # Spatial + Channel Squeeze & Excitation
        )

    elif nombre == 'deeplabv3plus':
        return smp.DeepLabV3Plus(**params_comunes)

    elif nombre == 'resnet50_unet':
        # ResNet-50 U-Net: ResNet-50 encoder + U-Net++ decoder
        return smp.UnetPlusPlus(**params_comunes)

    else:
        raise ValueError(f"Modelo desconocido: {nombre}")


def entrenar_baseline(config_path: str, nombre: str):
    """
    Entrena un modelo baseline con las mismas condiciones que el MBS-Framework.

    Args:
        config_path: Ruta al config.yaml
        nombre:      Nombre del baseline a entrenar
    """
    NOMBRES_VALIDOS = ['unet', 'attention_unet', 'deeplabv3plus', 'resnet50_unet']
    assert nombre in NOMBRES_VALIDOS, f"Modelo desconocido: {nombre}"

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Ajustar rutas por baseline
    config = copy.deepcopy(config)
    config['rutas']['checkpoints']  = f"{config['rutas']['checkpoints']}/baselines/{nombre}"
    config['rutas']['logs']         = f"{config['rutas']['logs']}/baselines/{nombre}"
    config['logging']['nombre_run'] = f"baseline_{nombre}"

    os.makedirs(config['rutas']['checkpoints'], exist_ok=True)
    os.makedirs(config['rutas']['logs'],        exist_ok=True)

    fijar_semilla(config['entrenamiento']['semilla'])
    dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*60}")
    print(f"  Baseline — {nombre.upper().replace('_', ' ')}")
    print(f"  Dispositivo: {dispositivo}")
    print(f"{'='*60}\n")

    # Dataloaders
    loader_train, loader_val, _, _ = crear_dataloaders(config)

    # Modelo
    modelo = crear_modelo_baseline(nombre).to(dispositivo)
    if torch.cuda.device_count() > 1:
        modelo = nn.DataParallel(modelo)
        print(f"  DataParallel activado ({torch.cuda.device_count()} GPUs)")

    params_total = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"  Parámetros entrenables: {params_total:,}\n")

    # Pérdida — solo Dice para comparación justa
    perdida_fn  = DiceLoss()
    optimizador = optim.Adam(
        modelo.parameters(),
        lr=config['entrenamiento']['lr_inicial'],
        weight_decay=config['entrenamiento']['weight_decay']
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizador, T_max=config['entrenamiento']['scheduler']['T_max']
    )
    scaler = GradScaler("cuda", enabled=config['entrenamiento']['mixed_precision'])
    logger = Logger(config)

    mejor_dice       = 0.0
    mejor_metricas   = {}
    paciencia_actual = 0
    paciencia_max    = config['entrenamiento']['paciencia']

    print(f"  Iniciando entrenamiento ({config['entrenamiento']['epocas']} épocas máx.)\n")

    for epoch in range(config['entrenamiento']['epocas']):

        # ── Entrenamiento ────────────────────────────────────────────────────
        modelo.train()
        acum_loss = 0.0
        n_batches = 0

        for imagenes, mascaras in tqdm(loader_train, desc=f"  Época {epoch+1}", leave=False):
            imagenes = imagenes.to(dispositivo)
            mascaras = mascaras.to(dispositivo)
            optimizador.zero_grad()

            with autocast("cuda", enabled=config['entrenamiento']['mixed_precision']):
                Pr    = torch.sigmoid(modelo(imagenes))
                loss  = perdida_fn(Pr, mascaras)

            scaler.scale(loss).backward()
            scaler.step(optimizador)
            scaler.update()

            acum_loss += loss.item()
            n_batches += 1

        loss_epoch = acum_loss / n_batches

        # ── Validación ───────────────────────────────────────────────────────
        modelo.eval()
        acumulador = AcumuladorMetricas()

        with torch.no_grad():
            for imagenes, mascaras in loader_val:
                imagenes = imagenes.to(dispositivo)
                mascaras = mascaras.to(dispositivo)
                Pr = torch.sigmoid(modelo(imagenes))
                acumulador.actualizar_por_imagen(
                    Pr.cpu(), mascaras.cpu(), umbral=0.5
                )

        resumen  = acumulador.resumen()
        dice_val = resumen['dice']['media']
        hd_val   = resumen['hausdorff']['media']

        scheduler.step()

        print(f"  Época {epoch+1:>3} | Loss: {loss_epoch:.4f} | "
              f"Dice_val: {dice_val:.4f} | HD_val: {hd_val:.2f}px")

        logger.registrar_epoch(epoch+1, {
            'L_total': loss_epoch, 'dice_val': dice_val,
            'hd_val': hd_val, 'lr': optimizador.param_groups[0]['lr']
        })

        # Checkpoint
        es_mejor = dice_val > mejor_dice
        if es_mejor:
            mejor_dice       = dice_val
            paciencia_actual = 0
            mejor_metricas   = {
                'dice':        resumen['dice']['media'],
                'iou':         resumen['iou']['media'],
                'accuracy':    resumen['accuracy']['media'],
                'sensitivity': resumen['sensitivity']['media'],
                'hd':          resumen['hausdorff']['media'],
                'asd':         resumen['asd']['media'],
                # Guardar valores individuales para boxplots (Figure 9)
                'dice_valores': resumen['dice']['valores'],
                'hd_valores':   resumen['hausdorff']['valores'],
            }
            # Guardar checkpoint
            ckpt_path = os.path.join(config['rutas']['checkpoints'], 'best_model_model.pth')
            modelo_state = modelo.module.state_dict() if hasattr(modelo, 'module') else modelo.state_dict()
            torch.save(modelo_state, ckpt_path)
            print(f"  ✓ Mejor modelo guardado: Dice val = {mejor_dice:.4f}")
        else:
            paciencia_actual += 1

        if paciencia_actual >= paciencia_max:
            print(f"\n  Early stopping en época {epoch+1}")
            break

    print(f"\n{'='*60}")
    print(f"  {nombre} completado")
    print(f"  Mejor Dice val: {mejor_dice:.4f}")
    print(f"{'='*60}\n")

    logger.finalizar()
    return mejor_metricas


def evaluar_baseline_en_test(config_path: str, nombre: str):
    """
    Evalúa el mejor checkpoint de un baseline en el test set de ISIC 2018.
    Retorna métricas para llenar la Tabla 5 y valores para Figure 9.

    Args:
        config_path: Ruta al config.yaml
        nombre:      Nombre del baseline

    Returns:
        dict con métricas promedio y vectores de valores individuales
    """
    from data.dataset import ISIC2018Dataset
    from data.transforms import obtener_transformaciones_validacion
    from torch.utils.data import DataLoader

    with open(config_path) as f:
        config = yaml.safe_load(f)

    dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Cargar modelo
    modelo     = crear_modelo_baseline(nombre).to(dispositivo)
    ckpt_path  = f"{config['rutas']['checkpoints']}/baselines/{nombre}/best_model_model.pth"
    state_dict = torch.load(ckpt_path, map_location=dispositivo)
    modelo.load_state_dict(state_dict)
    modelo.eval()
    print(f"✓ {nombre} cargado desde {ckpt_path}")

    # Test set
    t_val   = obtener_transformaciones_validacion(config)
    ds_test = ISIC2018Dataset(
        dir_imagenes=config['rutas']['datos_raiz'] + '/' + config['rutas']['isic2018']['test_imagenes'],
        dir_mascaras=config['rutas']['datos_raiz'] + '/' + config['rutas']['isic2018']['test_mascaras'],
        transformaciones=t_val
    )
    loader_test = DataLoader(ds_test, batch_size=8, shuffle=False, num_workers=0)
    print(f"✓ Test set: {len(ds_test)} imágenes")

    acumulador = AcumuladorMetricas()

    with torch.no_grad():
        for imagenes, mascaras in tqdm(loader_test, desc=f"  Evaluando {nombre}"):
            imagenes = imagenes.to(dispositivo)
            mascaras = mascaras.to(dispositivo)
            Pr = torch.sigmoid(modelo(imagenes))
            acumulador.actualizar_por_imagen(Pr.cpu(), mascaras.cpu(), umbral=0.5)

    resumen = acumulador.resumen()
    metricas = {
        'dice':         resumen['dice']['media'],
        'iou':          resumen['iou']['media'],
        'accuracy':     resumen['accuracy']['media'],
        'sensitivity':  resumen['sensitivity']['media'],
        'hd':           resumen['hausdorff']['media'],
        'asd':          resumen['asd']['media'],
        'dice_valores': resumen['dice']['valores'],
        'hd_valores':   resumen['hausdorff']['valores'],
    }

    print(f"\n  Tabla 5 — {nombre}:")
    print(f"    Dice:        {metricas['dice']*100:.2f}%")
    print(f"    IoU:         {metricas['iou']*100:.2f}%")
    print(f"    Accuracy:    {metricas['accuracy']*100:.2f}%")
    print(f"    Sensitivity: {metricas['sensitivity']*100:.2f}%")
    print(f"    HD:          {metricas['hd']:.2f}px")
    print(f"    ASD:         {metricas['asd']:.2f}px")

    return metricas


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',  type=str, default='config.yaml')
    parser.add_argument('--modelo',  type=str, required=True,
                        choices=['unet', 'attention_unet', 'deeplabv3plus', 'resnet50_unet'])
    parser.add_argument('--modo',    type=str, default='entrenar',
                        choices=['entrenar', 'evaluar'])
    args = parser.parse_args()

    if args.modo == 'entrenar':
        entrenar_baseline(config_path=args.config, nombre=args.modelo)
    else:
        evaluar_baseline_en_test(config_path=args.config, nombre=args.modelo)
