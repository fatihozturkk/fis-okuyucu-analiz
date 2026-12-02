"""Fiş Görüntü Ön İşleme ve Temizleme - Ana Çalıştırma Betiği (1. Aşama).

`data/samples/` klasöründeki tüm fiş görsellerini işler; her ara adımın
çıktısını ve ham/temizlenmiş yan yana karşılaştırma görselini `outputs/steps/`
altına kaydeder.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple

from src.preprocessing import (
    PreprocessingConfig,
    create_comparison_image,
    preprocess_receipt,
    read_image_unicode,
    save_image_unicode,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "samples"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "steps"


def configure_logging() -> logging.Logger:
    """Konsol loglamasını UTF-8 güvenli şekilde yapılandırır."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("fis_on_isleme")


def list_sample_images(input_dir: Path) -> List[Path]:
    """Klasördeki desteklenen tüm görsel dosyalarını sıralı olarak döndürür."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Girdi klasörü bulunamadı: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Girdi yolu bir klasör değil: {input_dir}")

    images = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(images, key=lambda p: p.name.casefold())


def build_output_folder_name(image_path: Path, stem_counts: Counter[str]) -> str:
    """Aynı isme sahip farklı uzantılı dosyaların çakışmasını önleyen klasör adı üretir."""
    stem_key = image_path.stem.casefold()
    if stem_counts[stem_key] > 1:
        ext_clean = image_path.suffix.lstrip(".").lower()
        return f"{image_path.stem}_{ext_clean}"
    return image_path.stem


def process_single_image(
    image_path: Path,
    target_dir: Path,
    config: PreprocessingConfig,
    logger: logging.Logger,
) -> None:
    """Tek bir fiş görüntüsünü işler ve tüm adım çıktılarını kaydeder."""
    original = read_image_unicode(image_path)
    result = preprocess_receipt(original, config=config)

    target_dir.mkdir(parents=True, exist_ok=True)

    for step_name, step_image in result.as_steps_dict().items():
        save_image_unicode(target_dir / f"{step_name}.png", step_image)

    comparison = create_comparison_image(
        original=result.original,
        processed=result.threshold,
        left_label="Ham Goruntu (Original)",
        right_label="Temizlenmis (Threshold)",
    )
    save_image_unicode(target_dir / "06_comparison.png", comparison)

    perspective_status = (
        "uygulandı (warpPerspective)"
        if result.perspective_applied
        else "köşe algılanamadı, orijinal kadraj korundu"
    )
    logger.info(
        "Tamamlandı: '%s' -> '%s' | Perspektif: %s",
        image_path.name,
        target_dir,
        perspective_status,
    )


def run_batch(
    input_dir: Path,
    output_dir: Path,
    config: PreprocessingConfig,
    logger: logging.Logger,
) -> Tuple[int, int]:
    """Klasördeki tüm görselleri hata yakalamalı (try/except) şekilde toplu işler."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = list_sample_images(input_dir)

    if not image_paths:
        logger.warning(
            "'%s' klasöründe desteklenen görsel bulunamadı. "
            "Desteklenen uzantılar: %s",
            input_dir,
            ", ".join(sorted(SUPPORTED_EXTENSIONS)),
        )
        return 0, 0

    logger.info("Toplam %d görsel bulundu. İşleme başlıyor...", len(image_paths))

    stem_counts = Counter(p.stem.casefold() for p in image_paths)
    succeeded = 0
    failed = 0

    for image_path in image_paths:
        folder_name = build_output_folder_name(image_path, stem_counts)
        target_dir = output_dir / folder_name
        try:
            process_single_image(image_path, target_dir, config, logger)
            succeeded += 1
        except Exception as exc:
            failed += 1
            logger.error(
                "Hata oluştu ('%s' işlenemedi): %s: %s",
                image_path.name,
                type(exc).__name__,
                exc,
            )

    logger.info(
        "İşlem tamamlandı. Başarılı: %d | Hatalı: %d | Çıktı klasörü: %s",
        succeeded,
        failed,
        output_dir,
    )
    return succeeded, failed


def parse_args() -> argparse.Namespace:
    """Komut satırı parametrelerini ayrıştırır."""
    parser = argparse.ArgumentParser(
        description="Fiş görüntülerini ön işler, ara adımları ve karşılaştırma görsellerini kaydeder."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Örnek fiş görsellerinin bulunduğu klasör (varsayılan: data/samples).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Ara adımların kaydedileceği klasör (varsayılan: outputs/steps).",
    )
    parser.add_argument(
        "--denoise-method",
        choices=["gaussian", "median"],
        default="gaussian",
        help="Gürültü azaltma yöntemi (varsayılan: gaussian).",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=5,
        help="Gürültü azaltma çekirdek boyutu (tek sayı, varsayılan: 5).",
    )
    parser.add_argument(
        "--clahe-clip",
        type=float,
        default=2.5,
        help="CLAHE clipLimit değeri (varsayılan: 2.5).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=21,
        help="adaptiveThreshold blockSize değeri (tek sayı, varsayılan: 21).",
    )
    parser.add_argument(
        "--c-value",
        type=int,
        default=10,
        help="adaptiveThreshold C sabiti (varsayılan: 10).",
    )
    parser.add_argument(
        "--no-perspective",
        action="store_true",
        help="Perspektif düzeltme adımını devre dışı bırakır.",
    )
    return parser.parse_args()


def main() -> int:
    """Ana giriş noktası."""
    logger = configure_logging()
    args = parse_args()

    config = PreprocessingConfig(
        denoise_method=args.denoise_method,
        denoise_kernel_size=args.kernel_size,
        clahe_clip_limit=args.clahe_clip,
        enable_perspective_correction=not args.no_perspective,
        adaptive_block_size=args.block_size,
        adaptive_c=args.c_value,
    )

    try:
        _, failed = run_batch(args.input_dir, args.output_dir, config, logger)
        return 1 if failed > 0 else 0
    except Exception as exc:
        logger.critical("Uygulama çalıştırılırken kritik hata: %s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
