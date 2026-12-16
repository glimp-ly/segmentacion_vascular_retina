import cv2
from pathlib import Path

CODE_PATH = Path(__file__).resolve().parents[1]

DRIVE_PATH = CODE_PATH / 'dataset' / 'DRIVE'
STARE_PATH = CODE_PATH / 'dataset' / 'STARE'

OUTPUT_DRIVE = CODE_PATH / 'dataset' / 'DRIVE_GREEN'
OUTPUT_STARE = CODE_PATH / 'dataset' / 'STARE_GREEN'

# formatos validos
VALID_EXTS = {'.tif', '.tiff', '.ppm', '.png', '.jpg', '.jpeg'}

def extract_green_channel(input_dir: str, output_dir: str) -> None:
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    omitido = 0

    for img_path in in_path.rglob('*'):
        # si no es un archivo o su sufijo no esta en VALID_EXTS se salta
        if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTS:
            omitido += 1
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[OMITIDO] No se pudo leer: {img_path}")
            continue

        # opencv lee en orden BGR
        green_channel = img[:, :, 1]

        # preserva subcarpetas y guarda como .png
        rel_path = img_path.relative_to(in_path)
        save_path = (out_path / rel_path).with_suffix('.png')
        save_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(save_path), green_channel)
    print(f"Omitidos por que son diferentes archivos: {omitido} en {input_dir}")

extract_green_channel(DRIVE_PATH, OUTPUT_DRIVE)
extract_green_channel(STARE_PATH, OUTPUT_STARE)
