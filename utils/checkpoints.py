# =============================================================================
# utils/checkpoints.py — Gestión de checkpoints del modelo
# =============================================================================
# Versión compatible con torch==2.2.2 en Kaggle.
# Guarda cada componente por separado para evitar bug torch.utils.hooks.
# =============================================================================

import torch
from pathlib import Path
from typing import Dict, Optional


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
    Guarda checkpoint guardando cada componente por separado.
    Evita el bug de torch.utils.hooks en torch==2.2.2.
    """
    directorio = Path(config['rutas']['checkpoints'])
    directorio.mkdir(parents=True, exist_ok=True)

    base = str(directorio / (nombre or f"checkpoint_epoch_{epoch:04d}"))

    # Guardar componentes por separado
    torch.save(modelo.state_dict(),      base + '_model.pth')
    torch.save(optimizador.state_dict(), base + '_optim.pth')
    torch.save(scheduler.state_dict(),   base + '_sched.pth')
    torch.save({'epoch': epoch, 'metrica_val': metrica_val},
                base + '_meta.pth')

    if es_mejor:
        base_mejor = str(directorio / 'best_model')
        torch.save(modelo.state_dict(),      base_mejor + '_model.pth')
        torch.save(optimizador.state_dict(), base_mejor + '_optim.pth')
        torch.save(scheduler.state_dict(),   base_mejor + '_sched.pth')
        torch.save({'epoch': epoch, 'metrica_val': metrica_val},
                    base_mejor + '_meta.pth')
        print(f"  ✓ Mejor modelo guardado: Dice val = {metrica_val:.4f}")


def cargar_checkpoint(
    ruta:        str,
    modelo,
    optimizador  = None,
    scheduler    = None,
    dispositivo: str = 'cuda'
) -> Dict:
    """
    Carga checkpoint desde archivos separados.
    ruta: prefijo sin sufijo (ej: 'checkpoints/best_model')
    """
    base = str(ruta).replace('_model.pth', '').replace('_meta.pth', '')

    modelo.load_state_dict(
        torch.load(base + '_model.pth', map_location=dispositivo))

    if optimizador is not None:
        optimizador.load_state_dict(
            torch.load(base + '_optim.pth', map_location=dispositivo))

    if scheduler is not None:
        scheduler.load_state_dict(
            torch.load(base + '_sched.pth', map_location=dispositivo))

    meta = torch.load(base + '_meta.pth', map_location=dispositivo)
    print(f"  ✓ Checkpoint cargado: epoch {meta['epoch']}, "
          f"Dice val = {meta['metrica_val']:.4f}")

    return {'epoch': meta['epoch'], 'metrica_val': meta['metrica_val']}
