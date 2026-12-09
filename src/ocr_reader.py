"""Türkçe fiş görüntüleri için EasyOCR tabanlı OCR okuma ve karşılaştırma modülü (2. Aşama).

Bu modül; hem ham fiş görseli (`data/samples/`) hem de 1. aşamada üretilen
işlenmiş/eşiklenmiş görsel (`outputs/steps/.../05_threshold.png`) üzerinde
Türkçe (`tr`) OCR çalıştırır. Her fiş için ham ve işlenmiş metinleri,
karakter/satır sayısı farklarını, ortalama güven skorlarını ve okuma sürelerini
yapılandırılmış biçimde döndürür.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .preprocessing import PathLike, read_image_unicode

logger = logging.getLogger("fis_on_isleme")


@dataclass
class OCRConfig:
    """EasyOCR okuyucu ayarları."""

    languages: Tuple[str, ...] = ("tr",)
    use_gpu: Optional[bool] = None  # None -> CUDA varsa otomatik kullan, yoksa CPU
    max_image_dim: int = 1600
    min_confidence: float = 0.05
    line_y_tolerance_ratio: float = 0.6
    verbose: bool = False


@dataclass
class SingleOCRResult:
    """Tek bir görüntü (ham veya işlenmiş) için OCR sonucu."""

    text: str
    lines: List[str]
    char_count: int
    line_count: int
    duration_sec: float
    avg_confidence: Optional[float] = None
    error: Optional[str] = None

    @classmethod
    def empty(cls, duration_sec: float = 0.0, error: Optional[str] = None) -> "SingleOCRResult":
        """Boş veya hatalı okuma için güvenli boş sonuç üretir."""
        return cls(
            text="",
            lines=[],
            char_count=0,
            line_count=0,
            duration_sec=round(float(duration_sec), 3),
            avg_confidence=None,
            error=error,
        )


@dataclass
class ReceiptOCRComparison:
    """Bir fişin ham ve işlenmiş görselleri üzerindeki OCR karşılaştırma çıktısı."""

    filename: str
    raw_path: str
    processed_path: Optional[str]
    raw: SingleOCRResult
    processed: SingleOCRResult
    char_diff: int
    line_diff: int
    total_duration_sec: float

    def to_dict(self) -> Dict[str, Any]:
        """Sonucu JSON uyumlu sözlüğe dönüştürür."""
        return {
            "filename": self.filename,
            "raw_path": self.raw_path,
            "processed_path": self.processed_path,
            "raw": asdict(self.raw),
            "processed": asdict(self.processed),
            "char_diff": self.char_diff,
            "line_diff": self.line_diff,
            "total_duration_sec": self.total_duration_sec,
        }


def _resolve_gpu_flag(use_gpu: Optional[bool]) -> bool:
    """CUDA kullanılabilirliğine göre GPU bayrağını belirler."""
    if use_gpu is not None:
        return bool(use_gpu)
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _prepare_image_for_ocr(image: np.ndarray, max_image_dim: int) -> np.ndarray:
    """Çok yüksek çözünürlüklü görüntüleri OCR için en-boy oranını koruyarak ölçekler."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("OCR için geçersiz veya boş görüntü verildi.")

    h, w = image.shape[:2]
    max_side = max(h, w)
    if max_image_dim > 0 and max_side > max_image_dim:
        scale = max_image_dim / float(max_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return image


def _group_detections_into_lines(
    detections: Sequence[Tuple[Any, str, float]],
    min_confidence: float = 0.05,
    y_tolerance_ratio: float = 0.6,
) -> Tuple[List[str], Optional[float]]:
    """EasyOCR kutucuklarını dikey konumlarına göre görsel satırlar halinde birleştirir.

    Fişlerde aynı satırdaki etiket ve tutar (ör. `TOPLAM :` ve `112.25`) çoğunlukla
    ayrı kutucuk olarak döner. Bu gruplama onları tek mantıksal satırda birleştirerek
    hem okunabilirliği hem de kural tabanlı ayrıştırma doğruluğunu artırır.
    """
    items: List[Dict[str, float | str]] = []
    confidences: List[float] = []

    for bbox, raw_text, conf in detections:
        text = " ".join(str(raw_text).split()).strip()
        if not text:
            continue
        conf_val = float(conf)
        if conf_val < min_confidence:
            continue

        try:
            pts = np.asarray(bbox, dtype=np.float32)
            x_min = float(pts[:, 0].min())
            y_min = float(pts[:, 1].min())
            y_max = float(pts[:, 1].max())
            y_center = (y_min + y_max) * 0.5
            height = max(1.0, y_max - y_min)
        except Exception:
            x_min, y_center, height = 0.0, float(len(items) * 20), 16.0

        items.append(
            {
                "text": text,
                "x_min": x_min,
                "y_center": y_center,
                "height": height,
            }
        )
        confidences.append(conf_val)

    if not items:
        return [], None

    # Yukarıdan aşağıya sırala, ardından yakın y_center değerlerini aynı satırda topla
    items.sort(key=lambda item: (float(item["y_center"]), float(item["x_min"])))

    rows: List[List[Dict[str, float | str]]] = []
    row_centers: List[float] = []
    row_heights: List[float] = []

    for item in items:
        y_c = float(item["y_center"])
        h = float(item["height"])

        placed = False
        if rows:
            avg_h = max(row_heights[-1], h)
            tolerance = max(8.0, avg_h * y_tolerance_ratio)
            if abs(y_c - row_centers[-1]) <= tolerance:
                rows[-1].append(item)
                n = len(rows[-1])
                row_centers[-1] = ((row_centers[-1] * (n - 1)) + y_c) / n
                row_heights[-1] = ((row_heights[-1] * (n - 1)) + h) / n
                placed = True

        if not placed:
            rows.append([item])
            row_centers.append(y_c)
            row_heights.append(h)

    lines: List[str] = []
    for row in rows:
        row.sort(key=lambda item: float(item["x_min"]))
        line_text = " ".join(str(item["text"]) for item in row).strip()
        if line_text:
            lines.append(line_text)

    avg_conf = round(float(sum(confidences) / len(confidences)), 4) if confidences else None
    return lines, avg_conf


class ReceiptOCRReader:
    """EasyOCR motorunu tek seferde başlatıp fişler üzerinde yeniden kullanan okuyucu."""

    def __init__(self, config: Optional[OCRConfig] = None) -> None:
        self.config = config or OCRConfig()
        self._reader: Any = None
        self._gpu_enabled: bool = _resolve_gpu_flag(self.config.use_gpu)

    def _ensure_reader(self) -> Any:
        """EasyOCR Reader örneğini ilk kullanımda güvenli şekilde yükler."""
        if self._reader is not None:
            return self._reader

        try:
            import easyocr  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "EasyOCR kurulu değil. Lütfen `pip install -r requirements.txt` "
                "komutunu çalıştırın."
            ) from exc

        langs = list(self.config.languages)
        logger.info(
            "EasyOCR başlatılıyor (diller=%s, gpu=%s)...",
            langs,
            self._gpu_enabled,
        )
        self._reader = easyocr.Reader(
            langs,
            gpu=self._gpu_enabled,
            verbose=self.config.verbose,
        )
        return self._reader

    def read_image(self, image: np.ndarray) -> SingleOCRResult:
        """Bellekteki NumPy görüntüsü üzerinde Türkçe OCR çalıştırır."""
        start = time.perf_counter()
        try:
            prepared = _prepare_image_for_ocr(image, self.config.max_image_dim)
            reader = self._ensure_reader()
            detections = reader.readtext(prepared, detail=1, paragraph=False)
            lines, avg_conf = _group_detections_into_lines(
                detections,
                min_confidence=self.config.min_confidence,
                y_tolerance_ratio=self.config.line_y_tolerance_ratio,
            )
            full_text = "\n".join(lines).strip()
            elapsed = round(time.perf_counter() - start, 3)
            return SingleOCRResult(
                text=full_text,
                lines=lines,
                char_count=len(full_text),
                line_count=len(lines),
                duration_sec=elapsed,
                avg_confidence=avg_conf,
                error=None,
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - start, 3)
            logger.error("OCR okuma hatası: %s: %s", type(exc).__name__, exc)
            return SingleOCRResult.empty(
                duration_sec=elapsed,
                error=f"{type(exc).__name__}: {exc}",
            )

    def read_image_file(self, image_path: PathLike) -> SingleOCRResult:
        """Türkçe karakter/boşluk içeren dosya yolundan görüntüyü okuyup OCR uygular."""
        start = time.perf_counter()
        try:
            image = read_image_unicode(image_path)
        except Exception as exc:
            elapsed = round(time.perf_counter() - start, 3)
            logger.error(
                "OCR için görsel okunamadı ('%s'): %s: %s",
                image_path,
                type(exc).__name__,
                exc,
            )
            return SingleOCRResult.empty(
                duration_sec=elapsed,
                error=f"{type(exc).__name__}: {exc}",
            )
        return self.read_image(image)

    def read_receipt_pair(
        self,
        raw_path: PathLike,
        processed_path: Optional[PathLike] = None,
    ) -> ReceiptOCRComparison:
        """Ham fiş görseli ve 1. aşama işlenmiş görseli birlikte okuyup karşılaştırır."""
        raw_file = Path(raw_path)
        proc_file = Path(processed_path) if processed_path is not None else None

        raw_res = self.read_image_file(raw_file)

        if proc_file is not None and proc_file.is_file():
            proc_res = self.read_image_file(proc_file)
            proc_path_str: Optional[str] = str(proc_file)
        else:
            proc_res = SingleOCRResult.empty(
                duration_sec=0.0,
                error="İşlenmiş görsel bulunamadı.",
            )
            proc_path_str = str(proc_file) if proc_file is not None else None

        char_diff = proc_res.char_count - raw_res.char_count
        line_diff = proc_res.line_count - raw_res.line_count
        total_duration = round(raw_res.duration_sec + proc_res.duration_sec, 3)

        return ReceiptOCRComparison(
            filename=raw_file.name,
            raw_path=str(raw_file),
            processed_path=proc_path_str,
            raw=raw_res,
            processed=proc_res,
            char_diff=char_diff,
            line_diff=line_diff,
            total_duration_sec=total_duration,
        )
