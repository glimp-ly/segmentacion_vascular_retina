import math

import numpy as np
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Bloque convolucional doble básico de U-Net: (Conv3x3 -> BN -> ReLU) x 2."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        # Usamos bias=False porque BatchNorm2d ya incorpora un término de sesgo desplazable.
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        # Dropout espacial opcional para regularizar el bottleneck en datasets pequeños como DRIVE.
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.extend(
            [
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MiniUNet(nn.Module):
    """Mini-U-Net de 3 niveles (<2M parámetros) compartida por los Brazos B y C."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_filters: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # Progresión de canales por nivel: 24 -> 48 -> 96 -> 192 (ligera para evitar sobreajuste).
        f1 = base_filters
        f2 = base_filters * 2
        f3 = base_filters * 4
        f4 = base_filters * 8

        # Codificador (camino de contracción): captura contexto global de la red vascular.
        self.enc1 = DoubleConv(in_channels, f1)
        self.enc2 = DoubleConv(f1, f2)
        self.enc3 = DoubleConv(f2, f3)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Cuello de botella con dropout espacial ligero para mejorar generalización cross-dataset.
        self.bottleneck = DoubleConv(f3, f4, dropout=dropout)

        # Decodificador (camino de expansión): recupera resolución y bordes de capilares de 1 px.
        self.up3 = nn.ConvTranspose2d(f4, f3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(f4, f3)

        self.up2 = nn.ConvTranspose2d(f3, f2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(f3, f2)

        self.up1 = nn.ConvTranspose2d(f2, f1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(f2, f1)

        # Cabeza de salida 1x1 que produce logits sin sigmoide (necesario para BCEWithLogitsLoss).
        self.head = nn.Conv2d(f1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        # Las skip connections concatenan detalles espaciales finos del codificador con el decodificador.
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def count_parameters(model: nn.Module) -> int:
    """Devuelve el número total de parámetros entrenables del modelo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _axis_starts(length: int, patch_size: int, stride: int) -> list[int]:
    """Calcula coordenadas de inicio garantizando cubrir exactamente hasta el borde final."""
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, stride))
    # Añade un último parche alineado al borde derecho/inferior si no cayó exacto con el stride.
    if starts[-1] != length - patch_size:
        starts.append(length - patch_size)
    return starts


def extract_ordered_patches(
    img_chw: np.ndarray,
    patch_size: int = 64,
    stride: int = 32,
) -> tuple[np.ndarray, list[tuple[int, int]], tuple[int, int]]:
    """Corta una imagen CHW en una rejilla ordenada de parches con solapamiento para inferencia."""
    if img_chw.ndim != 3:
        raise ValueError(f"Se esperaba tensor CHW de 3 dims, recibido: {img_chw.shape}")
    _, h, w = img_chw.shape

    # Si la imagen es menor que patch_size, rellena por reflexión para no perder información.
    pad_h = max(0, int(math.ceil(max(h, patch_size) / 1.0)) - h)
    pad_w = max(0, int(math.ceil(max(w, patch_size) / 1.0)) - w)

    if pad_h > 0 or pad_w > 0:
        padded = np.pad(
            img_chw,
            pad_width=((0, 0), (0, pad_h), (0, pad_w)),
            mode="reflect" if h > 1 and w > 1 else "edge",
        )
    else:
        padded = img_chw

    _, ph, pw = padded.shape
    ys = _axis_starts(ph, patch_size, stride)
    xs = _axis_starts(pw, patch_size, stride)

    patches: list[np.ndarray] = []
    coords: list[tuple[int, int]] = []
    for y in ys:
        for x in xs:
            patches.append(padded[:, y : y + patch_size, x : x + patch_size])
            coords.append((y, x))

    return np.asarray(patches, dtype=np.float32), coords, (ph, pw)


def reconstruct_from_patches(
    patch_probs: np.ndarray,
    coords: list[tuple[int, int]],
    padded_shape: tuple[int, int],
    orig_shape: tuple[int, int],
) -> np.ndarray:
    """Reconstruye el mapa completo promediando las probabilidades en zonas solapadas."""
    ph, pw = padded_shape
    h, w = orig_shape
    # Acumulamos en float64 para evitar errores de precisión al promediar muchos parches solapados.
    acc = np.zeros((ph, pw), dtype=np.float64)
    counts = np.zeros((ph, pw), dtype=np.float64)

    for patch, (y, x) in zip(patch_probs, coords):
        p2d = patch.squeeze()
        p_h, p_w = p2d.shape
        acc[y : y + p_h, x : x + p_w] += p2d
        counts[y : y + p_h, x : x + p_w] += 1.0

    reconstructed = np.divide(acc, counts, out=np.zeros_like(acc), where=counts > 0)
    # Recorta cualquier relleno aplicado antes de extraer parches y devuelve la forma original.
    return reconstructed[:h, :w].astype(np.float32)
