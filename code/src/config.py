from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = CODE_DIR / "dataset"
DRIVE_DIR = DATASET_DIR / "DRIVE"
STARE_DIR = DATASET_DIR / "STARE"
RESULTS_DIR = CODE_DIR / "results"

GLOBAL_SEED = 42

_all_drive_train_ids = list(range(21, 41))
random.Random(GLOBAL_SEED).shuffle(_all_drive_train_ids)
DRIVE_TRAIN_IDS: tuple[int, ...] = tuple(sorted(_all_drive_train_ids[:16]))
DRIVE_VAL_IDS: tuple[int, ...] = tuple(sorted(_all_drive_train_ids[16:]))


@dataclass
class BrazoAConfig:
    pad_fov: bool = True
    pad_iterations: int = 20
    clip_limit: float = 6.0
    tile_grid_size: tuple[int, int] = (16, 16)
    gaussian_ksize: int = 3
    gaussian_sigma: float = 0.6
    tophat_ksize: int = 9
    tophat_shape: str = "ellipse"
    threshold_method: str = "otsu"
    min_area: int = 40
    morph_open_ksize: int = 0
    fov_erode_px: int = 0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["tile_grid_size"] = list(self.tile_grid_size)
        return data

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "BrazoAConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "tile_grid_size" in data:
            data["tile_grid_size"] = tuple(data["tile_grid_size"])
        return cls(**data)
