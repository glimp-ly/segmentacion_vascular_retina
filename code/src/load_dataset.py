import kagglehub
from pathlib import Path

# Descarga del dataset DRIVE
if not Path('../dataset/DRIVE/').exists() :
    path_drive = kagglehub.dataset_download('andrewmvd/drive-digital-retinal-images-for-vessel-extraction', output_dir='../dataset/DRIVE')
    print("Ruta del dataset DRIVE:", path_drive)

# Descarga del dataset STARE
if not Path('../dataset/STARE/').exists() :
    path_stare = kagglehub.dataset_download('vidheeshnacode/stare-dataset', output_dir='../dataset/STARE')
    print("Ruta del dataset STARE:", path_stare)

print("Todo listo, los datasets se encuentran en su carpeta code/dataset/")