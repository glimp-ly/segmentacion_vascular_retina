
import cv2
from pathlib import Path

CODE_PATH = Path(__file__).resolve().parents[2]

DRIVE_PATH = CODE_PATH / 'dataset' / 'DRIVE_CLAHE'
STARE_PATH = CODE_PATH / 'dataset' / 'STARE_CLAHE'

OUTPUT_DRIVE = CODE_PATH / 'dataset' / 'DRIVE_GAUSSI'
OUTPUT_STARE = CODE_PATH / 'dataset' / 'STARE_GAUSSI'

def apply_blur_gaussian(input_dir: str, output_dir: str) -> None:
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

        img_suavizada = cv2.GaussianBlur(img, (3,3), 0.8)

        # preserva subcarpetas y guarda como .png
        rel_path = img_path.relative_to(in_path)
        save_path = (out_path / rel_path).with_suffix('.png')
        save_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(save_path), img_suavizada)

apply_blur_gaussian(DRIVE_PATH, OUTPUT_DRIVE)
apply_blur_gaussian(STARE_PATH, OUTPUT_STARE)