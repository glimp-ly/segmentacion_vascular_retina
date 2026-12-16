# primero para que sea mas comodo invertimos el color de la imagen
# asi los capilares pasan a ser mas claros/brillantes y el fondo es
# el que pasa a ser oscuro
# idea matematica: 255 - pixel_target = pixel_invertido

import cv2
from pathlib import Path

CODE_PATH = Path(__file__).resolve().parents[2]

DRIVE_PATH = CODE_PATH / 'dataset' / 'DRIVE_GREEN'
STARE_PATH = CODE_PATH / 'dataset' / 'STARE_GREEN'

OUTPUT_DRIVE = CODE_PATH / 'dataset' / 'DRIVE_INVERT'
OUTPUT_STARE = CODE_PATH / 'dataset' / 'STARE_INVERT'

def invert_img_color(input_dir: str, output_dir: str) -> None:
    in_path = Path(input_dir)
    out_path = Path(output_dir)

    for img_path in in_path.rglob('*'):

        # si no es un archivo
        if not img_path.is_file():
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[OMITIDO] No se pudo leer: {img_path}")
            continue

        # le restamos para invertir
        invert_img = 255 - img

        # preserva subcarpetas y guarda como .png
        rel_path = img_path.relative_to(in_path)
        save_path = (out_path / rel_path).with_suffix('.png')
        save_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(save_path), invert_img)

invert_img_color(DRIVE_PATH, OUTPUT_DRIVE)
invert_img_color(STARE_PATH, OUTPUT_STARE)