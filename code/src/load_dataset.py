import kagglehub
from pathlib import Path

CODE_PATH = Path(__file__).resolve().parents[1]

DRIVE_PATH = CODE_PATH / 'dataset' / 'DRIVE'
STARE_PATH = CODE_PATH / 'dataset' / 'STARE'

# Descarga del dataset DRIVE
if not Path(DRIVE_PATH).exists() :
    path_drive = kagglehub.dataset_download('andrewmvd/drive-digital-retinal-images-for-vessel-extraction', output_dir=DRIVE_PATH)
    print("Ruta del dataset DRIVE:", path_drive)

# Descarga del dataset STARE
if not Path(STARE_PATH).exists() :
    path_stare = kagglehub.dataset_download('vidheeshnacode/stare-dataset', output_dir=STARE_PATH)
    print("Ruta del dataset STARE:", path_stare)

print(f"Todo listo, los datasets se encuentran en su carpeta {CODE_PATH}/dataset/")