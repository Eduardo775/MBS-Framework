# =============================================================================
# notebooks/MBS_Kaggle_setup.py
# =============================================================================
# Script de configuración para correr MBS-Framework en Kaggle T4 x2.
# Ejecutar celda por celda en un Kaggle Notebook con GPU T4 x2 activada.
# =============================================================================

"""
╔══════════════════════════════════════════════════════════════════╗
║          MBS-Framework — Setup para Kaggle T4 x2               ║
╚══════════════════════════════════════════════════════════════════╝

INSTRUCCIONES KAGGLE:
  1. Crear nuevo Notebook en Kaggle
  2. Settings → Accelerator → GPU T4 x2
  3. Settings → Internet → ON (para clonar GitHub y instalar paquetes)
  4. Agregar datasets de Google Drive o Kaggle Datasets
  5. Ejecutar celdas en orden

ESTRUCTURA DE DATOS ESPERADA EN DRIVE:
  /MBS_Framework/data/
    ISIC2018/
      train/images/    train/masks/
      val/images/      val/masks/
      test/images/     test/masks/
    PH2/
      images/          masks/
"""

# ============================================================
# CELDA 1 — Verificar GPUs disponibles
# ============================================================
CELDA_1 = """
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA disponible: {torch.cuda.is_available()}")
print(f"Número de GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    mem = torch.cuda.get_device_properties(i).total_memory / 1e9
    print(f"         VRAM: {mem:.1f} GB")
"""

# ============================================================
# CELDA 2 — Clonar repositorio desde GitHub
# ============================================================
CELDA_2 = """
import os

# Clonar repositorio (ajustar URL al repositorio real)
REPO_URL = "https://github.com/TU_USUARIO/MBS-Framework.git"

if not os.path.exists('/kaggle/working/MBS-Framework'):
    os.system(f"git clone {REPO_URL} /kaggle/working/MBS-Framework")
    print("✓ Repositorio clonado")
else:
    os.system("cd /kaggle/working/MBS-Framework && git pull")
    print("✓ Repositorio actualizado")

os.chdir('/kaggle/working/MBS-Framework')
print(f"Directorio actual: {os.getcwd()}")
"""

# ============================================================
# CELDA 3 — Instalar dependencias
# ============================================================
CELDA_3 = """
import subprocess

paquetes = [
    "segmentation-models-pytorch>=0.3.3",
    "albumentations>=1.3.1",
    "monai>=1.2.0",
    "medpy>=0.4.0",
    "fvcore>=0.1.5",
    "wandb>=0.15.0",
    "pyyaml>=6.0",
]

for paquete in paquetes:
    subprocess.run(
        f"pip install -q {paquete}",
        shell=True, check=True
    )
    print(f"  ✓ {paquete}")

print("\\n✓ Todas las dependencias instaladas")
"""

# ============================================================
# CELDA 4 — Montar Google Drive y configurar rutas
# ============================================================
CELDA_4 = """
# Opción A: Datos en Google Drive (requiere autenticación)
from google.oauth2 import service_account
from googleapiclient.discovery import build
import os

# Usar Kaggle Secrets para credenciales de Drive
# En Kaggle: Add-ons → Secrets → agregar GDRIVE_CREDENTIALS
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()

# Alternativa más simple: usar rclone para montar Drive
os.system("pip install -q rclone")

# Configurar config.yaml para rutas de Kaggle
import yaml

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Ajustar rutas según estructura de Drive montado
# (modificar según tu estructura real en Drive)
DRIVE_ROOT = '/kaggle/working/drive/MyDrive/MBS_Framework/data'

config['rutas']['datos_raiz'] = DRIVE_ROOT
config['rutas']['checkpoints'] = '/kaggle/working/checkpoints'
config['rutas']['resultados']  = '/kaggle/working/results'
config['rutas']['figuras']     = '/kaggle/working/results/figures'
config['rutas']['tablas']      = '/kaggle/working/results/tables'
config['rutas']['logs']        = '/kaggle/working/logs'

# Guardar config actualizado
with open('config.yaml', 'w') as f:
    yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

print("✓ Rutas configuradas para Kaggle")
print(f"  Datos:        {DRIVE_ROOT}")
print(f"  Checkpoints:  {config['rutas']['checkpoints']}")
print(f"  Resultados:   {config['rutas']['resultados']}")
"""

# ============================================================
# CELDA 5 — Verificar datasets
# ============================================================
CELDA_5 = """
import os
from pathlib import Path

rutas_verificar = [
    config['rutas']['datos_raiz'],
    os.path.join(config['rutas']['datos_raiz'],
                 config['rutas']['isic2018']['train_imagenes']),
    os.path.join(config['rutas']['datos_raiz'],
                 config['rutas']['ph2']['test_imagenes']),
]

print("Verificando estructura de datos:")
for ruta in rutas_verificar:
    existe = Path(ruta).exists()
    n_archivos = len(list(Path(ruta).iterdir())) if existe else 0
    estado = f"✓ ({n_archivos} archivos)" if existe else "✗ NO ENCONTRADO"
    print(f"  {estado}: {ruta}")
"""

# ============================================================
# CELDA 6 — Entrenar modelo completo
# ============================================================
CELDA_6 = """
import sys
sys.path.insert(0, '/kaggle/working/MBS-Framework')

from training.train import entrenar

# Iniciar entrenamiento
entrenar(
    config_path='/kaggle/working/MBS-Framework/config.yaml',
    reanudar=None   # Cambiar a ruta de checkpoint para reanudar
)
"""

# ============================================================
# CELDA 7 — Evaluar y generar resultados del paper
# ============================================================
CELDA_7 = """
from training.evaluate import evaluar_completo

res_isic, res_ph2 = evaluar_completo(
    config_path='/kaggle/working/MBS-Framework/config.yaml',
    checkpoint='/kaggle/working/checkpoints/best_model.pth'
)
"""

# ============================================================
# CELDA 8 — Generar todas las figuras del paper
# ============================================================
CELDA_8 = """
import pickle

DIR_FIGS = '/kaggle/working/results/figures'
DIR_LOGS = '/kaggle/working/logs'

# Figure 8: Curvas de entrenamiento
from results.figures.figure8_training import generar_figure8
generar_figure8(
    ruta_log_full=f'{DIR_LOGS}/full_model_training_log.csv',
    directorio_salida=DIR_FIGS
)

# Figures 7, 10, 11: Predicciones cualitativos
from results.figures.figure7_mfr_weights import generar_figure7
from results.figures.figure9_10_11 import generar_figure9, generar_figure10, generar_figure11

generar_figure7(
    ruta_predicciones=f'{DIR_FIGS}/predicciones_isic.pkl',
    directorio_salida=DIR_FIGS
)
generar_figure10(
    ruta_predicciones=f'{DIR_FIGS}/predicciones_isic.pkl',
    directorio_salida=DIR_FIGS
)
generar_figure11(
    ruta_predicciones=f'{DIR_FIGS}/predicciones_isic.pkl',
    directorio_salida=DIR_FIGS
)

print("\\n✓ Todas las figuras generadas en:", DIR_FIGS)
"""

# ============================================================
# CELDA 9 — Guardar outputs a Google Drive
# ============================================================
CELDA_9 = """
import shutil
import os

# Copiar resultados al output de Kaggle (persiste después de la sesión)
shutil.copytree(
    '/kaggle/working/results',
    '/kaggle/working/output/results',
    dirs_exist_ok=True
)
shutil.copytree(
    '/kaggle/working/checkpoints',
    '/kaggle/working/output/checkpoints',
    dirs_exist_ok=True
)

print("✓ Resultados guardados en /kaggle/working/output/")
print("  Los archivos en /kaggle/working/output/ se descargan")
print("  automáticamente al finalizar la sesión de Kaggle.")
"""

print("Script de setup para Kaggle cargado correctamente.")
print("Copia cada CELDA_N en una celda separada del notebook de Kaggle.")
