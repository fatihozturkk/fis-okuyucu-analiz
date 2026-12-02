"""Fiş görüntüleri için modüler ön işleme ve temizleme fonksiyonları (1. Aşama).

Bu modül; Türkçe karakter ve boşluk içeren dosya yollarını güvenli şekilde
okuyup kaydeden yardımcıların yanı sıra gri tonlama, gürültü azaltma,
perspektif düzeltme, CLAHE kontrast iyileştirme, uyarlamalı eşikleme ve
yan yana karşılaştırma görseli üretme adımlarını içerir.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple, Union

import cv2
import numpy as np

PathLike = Union[str, Path]
DenoiseMethod = Literal["gaussian", "median"]
ThresholdMethod = Literal["gaussian", "mean"]


@dataclass
class PreprocessingConfig:
    """Ön işleme hattı (pipeline) için ayarlanabilir parametreler."""

    denoise_method: DenoiseMethod = "gaussian"
    denoise_kernel_size: int = 5
    clahe_clip_limit: float = 2.5
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    enable_perspective_correction: bool = True
    min_contour_area_ratio: float = 0.15
    adaptive_method: ThresholdMethod = "gaussian"
    adaptive_block_size: int = 21
    adaptive_c: int = 10


@dataclass
class PreprocessingResult:
    """Her ön işleme adımının çıktısını ve ek bilgileri tutar."""

    original: np.ndarray
    grayscale: np.ndarray
    denoised: np.ndarray
    perspective: np.ndarray
    clahe: np.ndarray
    threshold: np.ndarray
    perspective_applied: bool
    detected_corners: Optional[np.ndarray] = None

    def as_steps_dict(self) -> Dict[str, np.ndarray]:
        """Kaydedilecek ara adımları sıralı bir sözlük olarak döndürür."""
        return {
            "01_grayscale": self.grayscale,
            "02_denoised": self.denoised,
            "03_perspective": self.perspective,
            "04_clahe": self.clahe,
            "05_threshold": self.threshold,
        }


def _validate_image(image: np.ndarray, func_name: str) -> None:
    """Girdi görüntüsünün geçerli ve boş olmadığını doğrular."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError(f"{func_name}: Geçersiz veya boş görüntü verildi.")


def _ensure_odd_kernel(value: int, minimum: int = 3) -> int:
    """Çekirdek boyutunun tek sayı ve en az `minimum` olmasını sağlar."""
    size = max(int(value), minimum)
    if size % 2 == 0:
        size += 1
    return size


def read_image_unicode(
    image_path: PathLike,
    flags: int = cv2.IMREAD_COLOR,
) -> np.ndarray:
    """Türkçe karakter veya boşluk içeren yollardan görüntüyü güvenli şekilde okur.

    OpenCV'nin `cv2.imread` fonksiyonu Windows ortamında Unicode dosya yollarında
    başarısız olabildiği için `numpy.fromfile` + `cv2.imdecode` kullanılır.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {path}")

    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    if raw_bytes.size == 0:
        raise ValueError(f"Görüntü dosyası boş veya okunamadı: {path}")

    image = cv2.imdecode(raw_bytes, flags)
    if image is None or image.size == 0:
        raise ValueError(f"Görüntü çözümlenemedi (bozuk veya desteklenmeyen dosya): {path}")

    return image


def save_image_unicode(
    output_path: PathLike,
    image: np.ndarray,
    params: Optional[list[int]] = None,
) -> Path:
    """Türkçe karakter veya boşluk içeren yollara görüntüyü güvenli şekilde kaydeder."""
    _validate_image(image, "save_image_unicode")

    path = Path(output_path)
    if not path.suffix:
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)

    ext = path.suffix
    encode_params = params if params is not None else []
    success, encoded_buffer = cv2.imencode(ext, image, encode_params)
    if not success:
        raise IOError(f"Görüntü kodlanamadı ({ext}): {path}")

    encoded_buffer.tofile(str(path))
    return path


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Görüntüyü gri tonlamaya (tek kanallı) çevirir."""
    _validate_image(image, "to_grayscale")

    if image.ndim == 2:
        return image.copy()

    channels = image.shape[2]
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    raise ValueError(f"Desteklenmeyen kanal sayısı: {channels}")


def denoise_image(
    image: np.ndarray,
    method: DenoiseMethod = "gaussian",
    kernel_size: int = 5,
) -> np.ndarray:
    """Görüntüdeki gürültüyü GaussianBlur veya medianBlur ile azaltır.

    Args:
        image: Girdi görüntüsü (gri tonlamalı veya renkli).
        method: `"gaussian"` veya `"median"`.
        kernel_size: Tek sayı çekirdek boyutu (çift verilirse +1 yapılır).
    """
    _validate_image(image, "denoise_image")
    ksize = _ensure_odd_kernel(kernel_size, minimum=3)

    method_normalized = method.lower().strip()
    if method_normalized == "gaussian":
        return cv2.GaussianBlur(image, (ksize, ksize), 0)
    if method_normalized == "median":
        return cv2.medianBlur(image, ksize)

    raise ValueError(
        f"Desteklenmeyen gürültü azaltma yöntemi: '{method}'. "
        "Beklenen değerler: 'gaussian' veya 'median'."
    )


def enhance_contrast_clahe(
    image: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """CLAHE (Contrast Limited Adaptive Histogram Equalization) ile kontrastı iyileştirir.

    Gri tonlamalı görüntülerde doğrudan, renkli BGR görüntülerde ise LAB renk
    uzayının parlaklık (L) kanalında uygulanır.
    """
    _validate_image(image, "enhance_contrast_clahe")

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)

    if image.ndim == 2:
        return clahe.apply(image)

    if image.ndim == 3 and image.shape[2] == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_enhanced = clahe.apply(l_channel)
        merged = cv2.merge((l_enhanced, a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    gray = to_grayscale(image)
    return clahe.apply(gray)


def order_points(points: np.ndarray) -> np.ndarray:
    """Dört köşe noktasını saat yönünde [sol-üst, sağ-üst, sağ-alt, sol-alt] sırasına dizer."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    clockwise = pts[np.argsort(angles)]
    top_left_idx = int(np.argmin(clockwise.sum(axis=1)))
    return np.roll(clockwise, -top_left_idx, axis=0).astype(np.float32)


def detect_receipt_corners(
    image: np.ndarray,
    min_area_ratio: float = 0.15,
    max_processing_dim: int = 1000,
) -> Optional[np.ndarray]:
    """Görüntüdeki fişe ait 4 köşeli dış konturu tespit etmeye çalışır.

    Güvenilir bir dörtgen bulunamazsa `None` döndürür.
    """
    _validate_image(image, "detect_receipt_corners")

    gray = to_grayscale(image)
    orig_h, orig_w = gray.shape[:2]
    if orig_h < 50 or orig_w < 50:
        return None

    # Çözünürlükten bağımsız kenar tespiti için geçici ölçekleme
    scale = 1.0
    max_dim = max(orig_h, orig_w)
    if max_dim > max_processing_dim:
        scale = max_processing_dim / float(max_dim)
        resized = cv2.resize(
            gray,
            (int(orig_w * scale), int(orig_h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = gray

    blurred = cv2.GaussianBlur(resized, (5, 5), 0)

    # Görüntü parlaklığına uyarlanan Canny eşik değerleri
    median_val = float(np.median(blurred))
    lower = int(max(20, 0.66 * median_val))
    upper = int(min(240, max(lower + 30, 1.33 * median_val)))
    edges = cv2.Canny(blurred, lower, upper)

    # Kesik fiş kenarlarını birleştirmek için morfolojik kapatma
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, morph_kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    resized_area = float(resized.shape[0] * resized.shape[1])
    contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    for contour in contours_sorted:
        area = cv2.contourArea(contour)
        area_ratio = area / resized_area
        if area_ratio < min_area_ratio:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue

        for epsilon_factor in (0.02, 0.03, 0.04):
            approx = cv2.approxPolyDP(contour, epsilon_factor * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                corners = approx.reshape(4, 2).astype(np.float32) / scale
                return order_points(corners)

    return None


def correct_perspective(
    image: np.ndarray,
    min_area_ratio: float = 0.15,
    min_output_side: int = 50,
) -> Tuple[np.ndarray, bool, Optional[np.ndarray]]:
    """Fiş köşeleri algılanabilirse `warpPerspective` ile perspektifi düzeltir.

    Köşe/kontur güvenilir şekilde algılanamazsa hata fırlatmaz; orijinal görüntüyü
    kopyalayarak güvenli şekilde devam eder.

    Returns:
        `(result_image, perspective_applied, detected_corners)` üçlüsü.
    """
    _validate_image(image, "correct_perspective")

    corners = detect_receipt_corners(image, min_area_ratio=min_area_ratio)
    if corners is None:
        return image.copy(), False, None

    tl, tr, br, bl = corners

    width_bottom = float(np.linalg.norm(br - bl))
    width_top = float(np.linalg.norm(tr - tl))
    max_width = int(round(max(width_bottom, width_top)))

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = int(round(max(height_right, height_left)))

    # Çok küçük veya bozuk bir dörtgen yakalandıysa dönüşümü iptal et
    if max_width < min_output_side or max_height < min_output_side:
        return image.copy(), False, None

    destination = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(corners, destination)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (max_width, max_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, True, corners


def apply_adaptive_threshold(
    image: np.ndarray,
    block_size: int = 21,
    c_value: int = 10,
    method: ThresholdMethod = "gaussian",
) -> np.ndarray:
    """Uyarlamalı eşikleme (`cv2.adaptiveThreshold`) ile metni arka plandan ayırır."""
    _validate_image(image, "apply_adaptive_threshold")

    gray = to_grayscale(image)
    valid_block_size = _ensure_odd_kernel(block_size, minimum=3)

    method_normalized = method.lower().strip()
    if method_normalized == "gaussian":
        adaptive_flag = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    elif method_normalized == "mean":
        adaptive_flag = cv2.ADAPTIVE_THRESH_MEAN_C
    else:
        raise ValueError(
            f"Desteklenmeyen eşikleme yöntemi: '{method}'. "
            "Beklenen değerler: 'gaussian' veya 'mean'."
        )

    return cv2.adaptiveThreshold(
        gray,
        255,
        adaptive_flag,
        cv2.THRESH_BINARY,
        valid_block_size,
        c_value,
    )


def _to_bgr(image: np.ndarray) -> np.ndarray:
    """Tek kanallı veya 4 kanallı görüntüleri 3 kanallı BGR formatına çevirir."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _resize_to_height(image: np.ndarray, target_height: int) -> np.ndarray:
    """En-boy oranını koruyarak görüntüyü hedef yüksekliğe ölçekler."""
    h, w = image.shape[:2]
    if h == target_height:
        return image
    scale = target_height / float(h)
    new_width = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, (new_width, target_height), interpolation=interp)


def create_comparison_image(
    original: np.ndarray,
    processed: np.ndarray,
    left_label: str = "Ham Goruntu (Raw)",
    right_label: str = "Temizlenmis (Cleaned)",
    max_height: int = 1200,
) -> np.ndarray:
    """Ham görüntü ile temizlenmiş görüntüyü yan yana gösteren karşılaştırma görseli üretir.

    Not: OpenCV'nin yerleşik Hershey yazı tipleri ASCII dışı karakterleri desteklemediği
    için varsayılan etiketler ASCII uyumlu tutulmuştur.
    """
    _validate_image(original, "create_comparison_image")
    _validate_image(processed, "create_comparison_image")

    left_bgr = _to_bgr(original)
    right_bgr = _to_bgr(processed)

    target_height = min(max(left_bgr.shape[0], right_bgr.shape[0]), max_height)
    left_resized = _resize_to_height(left_bgr, target_height)
    right_resized = _resize_to_height(right_bgr, target_height)

    header_height = 48
    divider_width = 8

    def _add_header(panel: np.ndarray, title: str) -> np.ndarray:
        header = np.full((header_height, panel.shape[1], 3), (35, 35, 35), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.75
        thickness = 2
        max_text_width = max(1, panel.shape[1] - 28)
        (text_w, _), _ = cv2.getTextSize(title, font, font_scale, thickness)
        if text_w > max_text_width:
            font_scale = max(0.35, font_scale * (max_text_width / float(text_w)))
            thickness = 1 if font_scale < 0.55 else 2
        cv2.putText(
            header,
            title,
            (14, 32),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        return np.vstack([header, panel])

    left_panel = _add_header(left_resized, left_label)
    right_panel = _add_header(right_resized, right_label)
    divider = np.full(
        (left_panel.shape[0], divider_width, 3),
        (70, 130, 180),
        dtype=np.uint8,
    )

    return np.hstack([left_panel, divider, right_panel])


def preprocess_receipt(
    image: np.ndarray,
    config: Optional[PreprocessingConfig] = None,
) -> PreprocessingResult:
    """Tüm fiş ön işleme adımlarını sırayla çalıştırır.

    Adımlar:
      1. Gri tonlamaya çevirme
      2. Gürültü azaltma (GaussianBlur / medianBlur)
      3. Perspektif düzeltme (köşe algılanırsa warpPerspective, yoksa güvenli devam)
      4. Kontrast iyileştirme (CLAHE)
      5. Uyarlamalı eşikleme (adaptiveThreshold)
    """
    _validate_image(image, "preprocess_receipt")
    cfg = config or PreprocessingConfig()

    gray = to_grayscale(image)
    denoised = denoise_image(
        gray,
        method=cfg.denoise_method,
        kernel_size=cfg.denoise_kernel_size,
    )

    if cfg.enable_perspective_correction:
        perspective_img, perspective_applied, corners = correct_perspective(
            denoised,
            min_area_ratio=cfg.min_contour_area_ratio,
        )
    else:
        perspective_img, perspective_applied, corners = denoised.copy(), False, None

    clahe_img = enhance_contrast_clahe(
        perspective_img,
        clip_limit=cfg.clahe_clip_limit,
        tile_grid_size=cfg.clahe_tile_grid_size,
    )

    threshold_img = apply_adaptive_threshold(
        clahe_img,
        block_size=cfg.adaptive_block_size,
        c_value=cfg.adaptive_c,
        method=cfg.adaptive_method,
    )

    return PreprocessingResult(
        original=image,
        grayscale=gray,
        denoised=denoised,
        perspective=perspective_img,
        clahe=clahe_img,
        threshold=threshold_img,
        perspective_applied=perspective_applied,
        detected_corners=corners,
    )
