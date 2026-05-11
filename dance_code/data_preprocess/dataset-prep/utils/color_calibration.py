import numpy as np


RGB_GAMMA = 2.4
SRGB_ALPHA = 0.055


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.float32 and image.dtype != np.float64:
        img = image.astype(np.float32) / 255.0
    else:
        img = image.astype(np.float32)

    img = np.clip(img, 0.0, 1.0)
    threshold = 0.04045
    below = img <= threshold
    linear = np.empty_like(img, dtype=np.float32)
    linear[below] = img[below] / 12.92
    linear[~below] = ((img[~below] + SRGB_ALPHA) / (1.0 + SRGB_ALPHA)) ** RGB_GAMMA
    return linear


def linear_to_srgb(image: np.ndarray) -> np.ndarray:
    img = np.clip(image, 0.0, 1.0).astype(np.float32)
    threshold = 0.0031308
    below = img <= threshold
    srgb = np.empty_like(img, dtype=np.float32)
    srgb[below] = img[below] * 12.92
    srgb[~below] = (1.0 + SRGB_ALPHA) * (img[~below] ** (1.0 / RGB_GAMMA)) - SRGB_ALPHA
    return srgb


def tonal_curve_to_lut_1d(curve, size: int = 4096) -> np.ndarray:
    """Convert a PchipInterpolator tonal curve to a 1D LUT array for visualization."""
    x = np.linspace(0, 1, size, dtype=np.float64)
    y = np.clip(curve(x), 0.0, 1.0)
    return y.astype(np.float32)


def save_cube_lut(lut: np.ndarray, output_path: str, title: str = "Color Correction LUT") -> None:
    size = lut.shape[0]

    with open(output_path, 'w') as f:
        f.write('#Generated with Macbeth ColorChecker Calibration\n')
        f.write(f'TITLE "{title}"\n\n')
        f.write(f'LUT_3D_SIZE {size}\n')

        for b_idx in range(size):
            for g_idx in range(size):
                for r_idx in range(size):
                    rgb = lut[r_idx, g_idx, b_idx]
                    f.write(f'{rgb[0]:.6f} {rgb[1]:.6f} {rgb[2]:.6f}\n')
