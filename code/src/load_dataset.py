import gzip
import shutil
import tarfile
import tempfile
from pathlib import Path

import requests

CODE_PATH = Path(__file__).resolve().parents[1]
DRIVE_PATH = CODE_PATH / "dataset" / "DRIVE"
STARE_PATH = CODE_PATH / "dataset" / "STARE"

DRIVE_ARCHIVE_URL = "https://github.com/wfdubowen/Retina-Unet/archive/refs/heads/master.tar.gz"
DRIVE_SUBDIRS = (
    "training/images",
    "training/mask",
    "training/1st_manual",
    "test/images",
    "test/mask",
    "test/1st_manual",
    "test/2nd_manual",
)

STARE_ARCHIVES = {
    "images": "http://cecas.clemson.edu/~ahoover/stare/probing/stare-images.tar",
    "labels-ah": "http://cecas.clemson.edu/~ahoover/stare/probing/labels-ah.tar",
    "labels-vk": "http://cecas.clemson.edu/~ahoover/stare/probing/labels-vk.tar",
}

def download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
    return dest


def _is_drive_complete(drive_dir: Path) -> bool:
    for sub in DRIVE_SUBDIRS:
        sub_path = drive_dir / sub
        if not sub_path.is_dir():
            return False
        files = [p for p in sub_path.iterdir() if p.is_file() and not p.name.startswith(".")]
        if len(files) != 20:
            return False
    return True


def _is_stare_complete(stare_dir: Path) -> bool:
    for sub in STARE_ARCHIVES:
        sub_path = stare_dir / sub
        if not sub_path.is_dir():
            return False
        files = [
            p for p in sub_path.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".ppm"
        ]
        if len(files) != 20:
            return False
    return True


def download_drive(drive_dir: Path = DRIVE_PATH) -> Path:
    drive_dir = Path(drive_dir)
    if _is_drive_complete(drive_dir):
        print(f"[OK] DRIVE completo ya existe en {drive_dir}")
        return drive_dir

    print("Descargando dataset DRIVE completo (incluye test/1st_manual y test/2nd_manual)...")
    prefix = "Retina-Unet-master/DRIVE/"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        archive_path = tmp_path / "drive.tar.gz"
        download_file(DRIVE_ARCHIVE_URL, archive_path)

        extract_root = tmp_path / "drive_extracted"
        extract_root.mkdir(parents=True, exist_ok=True)

        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                rel = Path(member.name[len(prefix):])
                if rel.is_absolute() or ".." in rel.parts or rel.name.startswith("."):
                    continue
                target = extract_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is None:
                    continue
                with src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)

        if not _is_drive_complete(extract_root):
            raise RuntimeError("El archivo DRIVE descargado no contiene la estructura completa esperada.")

        if drive_dir.exists():
            shutil.rmtree(drive_dir)
        drive_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(extract_root), str(drive_dir))

    print(f"[OK] DRIVE completo guardado en {drive_dir}")
    return drive_dir


def download_stare(stare_dir: Path = STARE_PATH) -> Path:
    stare_dir = Path(stare_dir)
    if _is_stare_complete(stare_dir):
        print(f"[OK] STARE completo ya existe en {stare_dir}")
        return stare_dir

    print("Descargando dataset STARE oficial (20 imágenes + labels-ah + labels-vk)...")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        extract_root = tmp_path / "stare_extracted"

        for subdir, url in STARE_ARCHIVES.items():
            archive_path = tmp_path / f"{subdir}.tar"
            print(f"  - Descargando {subdir} desde {url}")
            download_file(url, archive_path)

            out_sub = extract_root / subdir
            out_sub.mkdir(parents=True, exist_ok=True)

            with tarfile.open(archive_path, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    fname = Path(member.name).name
                    if fname.startswith("."):
                        continue
                    src_f = tf.extractfile(member)
                    if src_f is None:
                        continue
                    if fname.endswith(".gz"):
                        out_name = fname[:-3]
                        target = out_sub / out_name
                        with src_f, gzip.GzipFile(fileobj=src_f, mode="rb") as gz_f, target.open("wb") as dst_f:
                            shutil.copyfileobj(gz_f, dst_f)
                    else:
                        target = out_sub / fname
                        with src_f, target.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)

        if not _is_stare_complete(extract_root):
            raise RuntimeError("Los archivos STARE descargados no contienen las 20 imágenes/máscaras esperadas.")

        if stare_dir.exists():
            shutil.rmtree(stare_dir)
        stare_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(extract_root), str(stare_dir))

    print(f"[OK] STARE completo guardado en {stare_dir}")
    return stare_dir


if __name__ == "__main__":
    download_drive(DRIVE_PATH)
    download_stare(STARE_PATH)
    print(f"Todo listo, los datasets completos se encuentran en {CODE_PATH / 'dataset'}")
