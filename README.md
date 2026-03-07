# MBS-Framework

**Segmentation-Centric Mutual Bootstrapping with Cross-Network Feature Reweighting for Dermoscopic Lesion Boundary Refinement**

Pipeline de investigación completo para reproducir todos los experimentos, figuras y tablas del paper.

---

## Estructura del proyecto

```
MBS_Framework/
├── config.yaml                    ← Hiperparámetros centralizados
├── requirements.txt
├── data/
│   ├── dataset.py                 ← Dataset ISIC 2018 + PH2
│   └── transforms.py              ← Augmentación (Tabla 1 del paper)
├── models/
│   ├── coarse_sn.py               ← DeepLabV3+ ResNet-50
│   ├── enhanced_sn.py             ← Attention U-Net ResNet-50 (4ch)
│   ├── mfr.py                     ← Módulo MFR (Ec. 7-10)
│   └── framework.py               ← Framework integrado (Alg. 1 y 2)
├── losses/
│   └── hybrid_loss.py             ← Dice + Top-K Rank Loss (Ec. 11-14)
├── training/
│   ├── train.py                   ← Loop de entrenamiento
│   └── evaluate.py                ← Evaluación completa
├── results/
│   ├── figures/                   ← Scripts para Figuras 7-11
│   └── tables/                    ← Scripts para Tablas 4-9
├── utils/
│   ├── metrics.py                 ← Dice, IoU, HD, ASD, Wilcoxon
│   ├── checkpoints.py             ← Gestión de checkpoints
│   ├── logger.py                  ← WandB + CSV
│   └── visualization.py           ← Funciones base de visualización
└── notebooks/
    └── MBS_Kaggle_setup.py        ← Setup para Kaggle T4 x2
```

---

## Instalación

```bash
git clone https://github.com/TU_USUARIO/MBS-Framework.git
cd MBS-Framework
pip install -r requirements.txt
```

---

## Estructura de datos

```
data/
  ISIC2018/
    train/images/   train/masks/     # 2,594 imágenes
    val/images/     val/masks/       # 100 imágenes
    test/images/    test/masks/      # 1,000 imágenes
  PH2/
    images/         masks/           # 200 imágenes
```

Ajustar rutas en `config.yaml` → `rutas.datos_raiz`.

---

## Entrenamiento

```bash
python training/train.py --config config.yaml
```

Reanudar desde checkpoint:
```bash
python training/train.py --config config.yaml --reanudar checkpoints/best_model.pth
```

---

## Evaluación

```bash
python training/evaluate.py --config config.yaml --checkpoint checkpoints/best_model.pth
```

---

## Generar figuras del paper

```bash
# Figure 8: Curvas de entrenamiento
python results/figures/figure8_training.py --log logs/full_model_training_log.csv

# Figure 7: Pesos MFR
python results/figures/figure7_mfr_weights.py --pred results/figures/predicciones_isic.pkl

# Figures 10, 11: Cualitativos y atención
python results/figures/figure9_10_11.py --pred results/figures/predicciones_isic.pkl
```

---

## Kaggle T4 x2

Ver `notebooks/MBS_Kaggle_setup.py` para instrucciones celda por celda.

**Configuración recomendada:**
- Accelerator: GPU T4 x2
- Internet: ON
- Datos: Google Drive montado via rclone

---

## Referencia al paper

```
Sánchez-Jiménez E., Hernández Y., et al.
"Segmentation-Centric Mutual Bootstrapping with Cross-Network Feature Reweighting for Dermoscopic Lesion Boundary Refinement"
Submitted to MDPI, 2026.
```

---

## Hiperparámetros principales (Tabla 3)

| Parámetro | Valor |
|-----------|-------|
| Learning rate | 1×10⁻⁴ |
| Weight decay | 1×10⁻⁵ |
| Batch size | 16 |
| Épocas | 100 (early stopping p=10) |
| λd (Dice) | 1.0 |
| λr (Rank) | 0.5 |
| α (balance) | 0.4 |
| K (Top-K) | 0.1 |
| m (margen) | 0.3 |
| r (MFR) | 16 |
| C_c (MFR) | 256 |
| C_e (MFR) | 1024 |
