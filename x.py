import time, torch
from data.dataset import ISIC2018Dataset
from data.transforms import obtener_transformaciones_entrenamiento
from torch.utils.data import DataLoader

t = obtener_transformaciones_entrenamiento(config)
ds = ISIC2018Dataset(
    dir_imagenes=config['rutas']['datos_raiz'] + '/' + config['rutas']['isic2018']['train_imagenes'],
    dir_mascaras=config['rutas']['datos_raiz'] + '/' + config['rutas']['isic2018']['train_mascaras'],
    transformaciones=t
)
loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)

inicio = time.time()
for i, (img, mask) in enumerate(loader):
    if i == 10: break
fin = time.time()

print(f"10 batches en {fin-inicio:.1f} seg = {(fin-inicio)/10:.1f} seg/batch")
print(f"Estimado por época: {(fin-inicio)/10 * len(loader) / 60:.1f} min")
