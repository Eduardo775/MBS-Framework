# =============================================================================
# data/transforms.py — Pipeline de augmentación con Albumentations
# =============================================================================
# Implementa la Tabla 1 del paper:
#   "Parameters and probabilities for the random data augmentation pipeline"
#
# Distingue entre:
#   - Transformaciones espaciales: aplicadas a imagen Y máscara simultáneamente
#   - Transformaciones de píxel: aplicadas solo a la imagen
# =============================================================================

import albumentations as A
from albumentations.pytorch import ToTensorV2
import yaml
from pathlib import Path


def obtener_transformaciones_entrenamiento(config: dict) -> A.Compose:
    """
    Construye el pipeline de augmentación para entrenamiento.

    Las transformaciones espaciales se aplican simultáneamente a la imagen
    y la máscara para mantener consistencia geométrica. Las transformaciones
    de píxel solo se aplican a la imagen (Sección 3.2.2 del paper).

    Args:
        config (dict): Configuración cargada desde config.yaml.
                       Se usa config['preprocesamiento'] y config['augmentacion'].

    Returns:
        A.Compose: Pipeline de augmentación listo para usar en el Dataset.

    Ejemplo:
        >>> cfg = yaml.safe_load(open('config.yaml'))
        >>> transforms = obtener_transformaciones_entrenamiento(cfg)
        >>> resultado = transforms(image=img, mask=mascara)
        >>> imagen_aug = resultado['image']   # Tensor (3, H, W)
        >>> mascara_aug = resultado['mask']   # Tensor (H, W)
    """
    prep = config['preprocesamiento']
    aug  = config['augmentacion']

    H = prep['altura']   # 192
    W = prep['ancho']    # 256

    return A.Compose([
        # ── Transformaciones ESPACIALES (imagen + máscara) ──────────────────

        # Volteo horizontal aleatorio (p=0.5)
        A.HorizontalFlip(
            p=aug['volteo_horizontal']['probabilidad']
        ),

        # Shift, Scale, Rotate simultáneo
        A.ShiftScaleRotate(
            scale_limit=aug['shift_scale_rotate']['escala'],
            shift_limit=aug['shift_scale_rotate']['desplazamiento'],
            rotate_limit=aug['shift_scale_rotate']['rotacion'],
            p=aug['shift_scale_rotate']['probabilidad'],
            border_mode=0
        ),

        # Padding si la imagen es más pequeña que el crop
        A.PadIfNeeded(
            min_height=H,
            min_width=W,
            border_mode=aug['pad_if_needed']['modo_borde'],
            p=aug['pad_if_needed']['probabilidad']
        ),

        # Crop aleatorio a la resolución objetivo
        A.RandomCrop(
            height=H,
            width=W,
            p=aug['random_crop']['probabilidad']
        ),

        # ── Transformaciones de PÍXEL (solo imagen) ─────────────────────────

        # CLAHE: Contrast Limited Adaptive Histogram Equalization
        A.CLAHE(
            clip_limit=aug['clahe']['limite_clip'],
            tile_grid_size=tuple(aug['clahe']['grid_tile']),
            p=aug['clahe']['probabilidad']
        ),

        # Ajuste de brillo/gamma
        A.RandomGamma(
            gamma_limit=tuple(aug['brillo_gamma']['limite_gamma']),
            p=aug['brillo_gamma']['probabilidad']
        ),

        # Sharpening
        A.Sharpen(
            alpha=tuple(aug['sharpen']['alpha']),
            lightness=tuple(aug['sharpen']['claridad']),
            p=aug['sharpen']['probabilidad']
        ),

        # Blur / Motion Blur
        A.OneOf([
            A.Blur(blur_limit=aug['blur']['limite_blur']),
            A.MotionBlur(blur_limit=aug['blur']['limite_blur']),
        ], p=aug['blur']['probabilidad']),

        # Hue, Saturation, Value
        A.HueSaturationValue(
            hue_shift_limit=aug['hue_saturation_value']['hue'],
            sat_shift_limit=aug['hue_saturation_value']['saturacion'],
            val_shift_limit=aug['hue_saturation_value']['valor'],
            p=aug['hue_saturation_value']['probabilidad']
        ),

        # ── Normalización y conversión a Tensor ─────────────────────────────

        # Normalización ImageNet (media y desviación estándar por canal)
        A.Normalize(
            mean=prep['media'],
            std=prep['desviacion'],
            max_pixel_value=255.0
        ),

        # Conversión a tensor PyTorch (C, H, W)
        ToTensorV2()
    ])


def obtener_transformaciones_validacion(config: dict) -> A.Compose:
    """
    Construye el pipeline de transformación para validación y test.

    Solo aplica resize, normalización y conversión a tensor.
    Sin augmentación para evaluación determinista.

    Args:
        config (dict): Configuración cargada desde config.yaml.

    Returns:
        A.Compose: Pipeline de transformación para evaluación.
    """
    prep = config['preprocesamiento']

    return A.Compose([
        # Solo resize a la resolución objetivo
        A.Resize(
            height=prep['altura'],
            width=prep['ancho']
        ),

        # Normalización ImageNet
        A.Normalize(
            mean=prep['media'],
            std=prep['desviacion'],
            max_pixel_value=255.0
        ),

        # Conversión a tensor PyTorch
        ToTensorV2()
    ])


def obtener_transformaciones_inferencia(config: dict) -> A.Compose:
    """
    Pipeline para inferencia en producción (sin máscara ground truth).

    Idéntico a validación pero sin necesidad de procesar máscaras.

    Args:
        config (dict): Configuración cargada desde config.yaml.

    Returns:
        A.Compose: Pipeline de transformación para inferencia.
    """
    return obtener_transformaciones_validacion(config)
