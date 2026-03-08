# =============================================================================
# data/transforms.py — Pipeline de augmentación con Albumentations
# =============================================================================
# Implementa la Tabla 1 del paper.
# Versión sin ToTensorV2 — compatible con albumentations==1.3.1 + torch==2.2.2
# La conversión a tensor se hace manualmente en dataset.py
# =============================================================================

import albumentations as A


def obtener_transformaciones_entrenamiento(config: dict) -> A.Compose:
    """
    Pipeline de augmentación para entrenamiento (Tabla 1 del paper).
    Retorna imagen y máscara como numpy arrays normalizados.
    La conversión a tensor ocurre en dataset.py.
    """
    prep = config['preprocesamiento']
    aug  = config['augmentacion']
    H    = prep['altura']   # 192
    W    = prep['ancho']    # 256

    return A.Compose([
        A.HorizontalFlip(
            p=aug['volteo_horizontal']['probabilidad']
        ),
        A.ShiftScaleRotate(
            scale_limit=aug['shift_scale_rotate']['escala'],
            shift_limit=aug['shift_scale_rotate']['desplazamiento'],
            rotate_limit=aug['shift_scale_rotate']['rotacion'],
            p=aug['shift_scale_rotate']['probabilidad'],
            border_mode=0
        ),
        A.PadIfNeeded(
            min_height=H,
            min_width=W,
            border_mode=aug['pad_if_needed']['modo_borde'],
            p=aug['pad_if_needed']['probabilidad']
        ),
        A.RandomCrop(height=H, width=W, p=1.0),
        A.CLAHE(
            clip_limit=aug['clahe']['limite_clip'],
            tile_grid_size=tuple(aug['clahe']['grid_tile']),
            p=aug['clahe']['probabilidad']
        ),
        A.RandomGamma(
            gamma_limit=tuple(aug['brillo_gamma']['limite_gamma']),
            p=aug['brillo_gamma']['probabilidad']
        ),
        A.Sharpen(
            alpha=tuple(aug['sharpen']['alpha']),
            lightness=tuple(aug['sharpen']['claridad']),
            p=aug['sharpen']['probabilidad']
        ),
        A.OneOf([
            A.Blur(blur_limit=aug['blur']['limite_blur']),
            A.MotionBlur(blur_limit=aug['blur']['limite_blur']),
        ], p=aug['blur']['probabilidad']),
        A.HueSaturationValue(
            hue_shift_limit=aug['hue_saturation_value']['hue'],
            sat_shift_limit=aug['hue_saturation_value']['saturacion'],
            val_shift_limit=aug['hue_saturation_value']['valor'],
            p=aug['hue_saturation_value']['probabilidad']
        ),
        A.Normalize(
            mean=prep['media'],
            std=prep['desviacion'],
            max_pixel_value=255.0
        ),
        # SIN ToTensorV2 — conversión manual en dataset.py
    ])


def obtener_transformaciones_validacion(config: dict) -> A.Compose:
    """Pipeline para validación y test. Sin augmentación."""
    prep = config['preprocesamiento']
    return A.Compose([
        A.Resize(height=prep['altura'], width=prep['ancho']),
        A.Normalize(
            mean=prep['media'],
            std=prep['desviacion'],
            max_pixel_value=255.0
        ),
        # SIN ToTensorV2 — conversión manual en dataset.py
    ])


def obtener_transformaciones_inferencia(config: dict) -> A.Compose:
    """Pipeline para inferencia."""
    return obtener_transformaciones_validacion(config)
