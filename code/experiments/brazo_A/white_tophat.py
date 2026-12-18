# se aplica el White top-hat a las imagenes que previamente
# se les aplico el filtro gaussiano

import cv2
from pathlib import Path

CODE_PATH = Path(__file__).resolve().parents[2]

DRIVE_PATH = CODE_PATH / 'dataset' / 'DRIVE_GAUSSI'
STARE_PATH = CODE_PATH / 'dataset' / 'STARE_GAUSSI'

OUTPUT_DRIVE = CODE_PATH / 'dataset' / 'DRIVE_TOPHAT'
OUTPUT_STARE = CODE_PATH / 'dataset' / 'STARE_TOPHAT'

def apply_white_tophat(input_dir: str, output_dir: str) -> None:
    in_path = Path(input_dir)
    out_path = Path(output_dir)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))

    for img_path in in_path.rglob('*'):

        # si no es un archivo
        if not img_path.is_file():
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[OMITIDO] No se pudo leer: {img_path}")
            continue

        img_tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)

        # preserva subcarpetas y guarda como .png
        rel_path = img_path.relative_to(in_path)
        save_path = (out_path / rel_path).with_suffix('.png')
        save_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(save_path), img_tophat)

apply_white_tophat(DRIVE_PATH, OUTPUT_DRIVE)
apply_white_tophat(STARE_PATH, OUTPUT_STARE)