"""Fiş Görüntü Ön İşleme, OCR Okuma, Alan Ayrıştırma ve Harcama Analizi - Ana Betik (1–3. Aşama).

1. Aşama:
    `data/samples/` klasöründeki tüm fiş görsellerini ön işler; ara adımları ve
    yan yana karşılaştırma görsellerini `outputs/steps/` altına kaydeder.
2. Aşama:
    Hem ham görseller (`data/samples/`) hem de 1. aşamada üretilen temizlenmiş
    görseller (`outputs/steps/<dosya>/05_threshold.png`) üzerinde Türkçe (`tr`)
    OCR çalıştırır; tarih, toplam tutar, işletme ve kategori alanlarını ayrıştırır;
    sonuçları `outputs/ocr_results.json` ve `outputs/ocr_results.csv` dosyalarına
    kaydedip konsolda özet tablo gösterir.
3. Aşama:
    2. aşama çıktıları üzerinde veri temizleme ve aykırı tutar ayrıştırma uygular;
    kategori bazlı harcama, tarih bazlı trend ve ham vs. işlenmiş OCR grafiklerini
    `outputs/charts/` altına kaydeder; özet raporu `outputs/expense_summary.csv` ve
    `outputs/expense_summary.json` olarak dışa aktarır.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.analytics import AnalyticsConfig, AnalyticsReport, analyze_expenses
from src.ocr_reader import OCRConfig, ReceiptOCRComparison, ReceiptOCRReader
from src.parser import ParsedReceipt, parse_receipt_comparison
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
DEFAULT_JSON_OUTPUT = PROJECT_ROOT / "outputs" / "ocr_results.json"
DEFAULT_CSV_OUTPUT = PROJECT_ROOT / "outputs" / "ocr_results.csv"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
DEFAULT_SUMMARY_CSV = PROJECT_ROOT / "outputs" / "expense_summary.csv"
DEFAULT_SUMMARY_JSON = PROJECT_ROOT / "outputs" / "expense_summary.json"

CSV_FIELDNAMES = [
    "filename",
    "date",
    "total_amount",
    "merchant",
    "category",
    "source_used",
    "confidence_note",
    "raw_char_count",
    "processed_char_count",
    "char_diff",
    "raw_line_count",
    "processed_line_count",
    "line_diff",
    "raw_ocr_sec",
    "processed_ocr_sec",
    "total_ocr_sec",
    "raw_avg_confidence",
    "processed_avg_confidence",
    "raw_error",
    "processed_error",
]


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
) -> Path:
    """Tek bir fiş görüntüsünü ön işler, adım çıktılarını kaydeder ve threshold yolunu döndürür."""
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
        "[1. Aşama] Tamamlandı: '%s' -> '%s' | Perspektif: %s",
        image_path.name,
        target_dir.name,
        perspective_status,
    )
    return target_dir / "05_threshold.png"


def run_batch(
    input_dir: Path,
    output_dir: Path,
    config: PreprocessingConfig,
    logger: logging.Logger,
) -> Tuple[int, int]:
    """1. Aşama: Klasördeki tüm görselleri hata yakalamalı (try/except) şekilde ön işler."""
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

    logger.info("[1. Aşama] Toplam %d görsel ön işleniyor...", len(image_paths))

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
                "[1. Aşama] Hata oluştu ('%s' işlenemedi): %s: %s",
                image_path.name,
                type(exc).__name__,
                exc,
            )

    logger.info(
        "[1. Aşama] Ön işleme tamamlandı. Başarılı: %d | Hatalı: %d | Çıktı: %s",
        succeeded,
        failed,
        output_dir,
    )
    return succeeded, failed


def _build_record(
    ocr_result: ReceiptOCRComparison,
    parsed: ParsedReceipt,
) -> Dict[str, Any]:
    """OCR karşılaştırması ile ayrıştırılmış fiş alanlarını tek bir kayıtta birleştirir."""
    return {
        "filename": ocr_result.filename,
        "raw_path": ocr_result.raw_path,
        "processed_path": ocr_result.processed_path,
        "date": parsed.date,
        "total_amount": parsed.total_amount,
        "merchant": parsed.merchant,
        "category": parsed.category,
        "source_used": parsed.source_used,
        "confidence_note": parsed.confidence_note,
        "raw_char_count": ocr_result.raw.char_count,
        "processed_char_count": ocr_result.processed.char_count,
        "char_diff": ocr_result.char_diff,
        "raw_line_count": ocr_result.raw.line_count,
        "processed_line_count": ocr_result.processed.line_count,
        "line_diff": ocr_result.line_diff,
        "raw_ocr_sec": ocr_result.raw.duration_sec,
        "processed_ocr_sec": ocr_result.processed.duration_sec,
        "total_ocr_sec": ocr_result.total_duration_sec,
        "raw_avg_confidence": ocr_result.raw.avg_confidence,
        "processed_avg_confidence": ocr_result.processed.avg_confidence,
        "raw_error": ocr_result.raw.error,
        "processed_error": ocr_result.processed.error,
        "raw_ocr_text": ocr_result.raw.text,
        "processed_ocr_text": ocr_result.processed.text,
    }


def _build_empty_error_record(
    image_path: Path,
    processed_path: Optional[Path],
    error_message: str,
) -> Dict[str, Any]:
    """Beklenmedik bir hata durumunda programın çökmemesi için güvenli boş kayıt üretir."""
    return {
        "filename": image_path.name,
        "raw_path": str(image_path),
        "processed_path": str(processed_path) if processed_path else None,
        "date": None,
        "total_amount": None,
        "merchant": None,
        "category": "diger",
        "source_used": "raw",
        "confidence_note": f"İşlem hatası nedeniyle ayrıştırılamadı: {error_message}",
        "raw_char_count": 0,
        "processed_char_count": 0,
        "char_diff": 0,
        "raw_line_count": 0,
        "processed_line_count": 0,
        "line_diff": 0,
        "raw_ocr_sec": 0.0,
        "processed_ocr_sec": 0.0,
        "total_ocr_sec": 0.0,
        "raw_avg_confidence": None,
        "processed_avg_confidence": None,
        "raw_error": error_message,
        "processed_error": error_message,
        "raw_ocr_text": "",
        "processed_ocr_text": "",
    }


def _compute_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tüm fişlerin OCR ve ayrıştırma sonuçlarından genel özet istatistiklerini hesaplar."""
    total = len(records)
    if total == 0:
        return {
            "total_receipts": 0,
            "date_found_count": 0,
            "total_amount_found_count": 0,
            "merchant_found_count": 0,
            "category_distribution": {},
            "source_used_distribution": {},
            "total_ocr_duration_sec": 0.0,
            "avg_ocr_duration_sec": 0.0,
            "avg_char_diff": 0.0,
            "avg_line_diff": 0.0,
        }

    date_found = sum(1 for r in records if r["date"])
    amount_found = sum(1 for r in records if r["total_amount"] is not None)
    merchant_found = sum(1 for r in records if r["merchant"])
    category_dist = dict(Counter(r["category"] for r in records))
    source_dist = dict(Counter(r["source_used"] for r in records))
    total_dur = round(sum(float(r["total_ocr_sec"]) for r in records), 3)
    avg_dur = round(total_dur / total, 3)
    avg_char_diff = round(sum(int(r["char_diff"]) for r in records) / total, 2)
    avg_line_diff = round(sum(int(r["line_diff"]) for r in records) / total, 2)

    return {
        "total_receipts": total,
        "date_found_count": date_found,
        "total_amount_found_count": amount_found,
        "merchant_found_count": merchant_found,
        "category_distribution": category_dist,
        "source_used_distribution": source_dist,
        "total_ocr_duration_sec": total_dur,
        "avg_ocr_duration_sec": avg_dur,
        "avg_char_diff": avg_char_diff,
        "avg_line_diff": avg_line_diff,
    }


def save_results_json(
    records: List[Dict[str, Any]],
    summary: Dict[str, Any],
    json_path: Path,
) -> None:
    """Sonuçları UTF-8 JSON dosyasına kaydeder."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summary,
        "results": records,
    }
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def save_results_csv(records: List[Dict[str, Any]], csv_path: Path) -> None:
    """Sonuçları Windows/Excel uyumlu UTF-8 (BOM) CSV dosyasına kaydeder."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def _truncate(value: Optional[str], max_len: int) -> str:
    """Konsol tablosu için metni güvenli uzunlukta kısaltır."""
    if not value:
        return "-"
    text = str(value).strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def print_summary_table(records: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    """Konsolda tüm fişlerin ayrıştırma ve OCR karşılaştırma özet tablosunu yazdırır."""
    if not records:
        return

    header = (
        f"{'Dosya':<25} | {'Tarih':<10} | {'Tutar':>9} | {'İşletme':<22} | "
        f"{'Kategori':<14} | {'Kaynak':<9} | {'Krk±':>6} | {'Sat±':>5} | {'Süre':>6}"
    )
    sep = "-" * len(header)

    print("\n" + sep)
    print("2. AŞAMA - OCR VE TÜRKÇE FİŞ AYRIŞTIRMA ÖZET TABLOSU")
    print(sep)
    print(header)
    print(sep)

    for rec in records:
        amount_str = (
            f"{rec['total_amount']:.2f}" if rec["total_amount"] is not None else "-"
        )
        char_diff_str = f"{rec['char_diff']:+d}"
        line_diff_str = f"{rec['line_diff']:+d}"
        dur_str = f"{rec['total_ocr_sec']:.1f}s"

        row = (
            f"{_truncate(rec['filename'], 25):<25} | "
            f"{_truncate(rec['date'], 10):<10} | "
            f"{amount_str:>9} | "
            f"{_truncate(rec['merchant'], 22):<22} | "
            f"{_truncate(rec['category'], 14):<14} | "
            f"{_truncate(rec['source_used'], 9):<9} | "
            f"{char_diff_str:>6} | "
            f"{line_diff_str:>5} | "
            f"{dur_str:>6}"
        )
        print(row)

    print(sep)
    total = summary["total_receipts"]
    print(
        f"Özet ({total} fiş): "
        f"Tarih={summary['date_found_count']}/{total} | "
        f"Tutar={summary['total_amount_found_count']}/{total} | "
        f"İşletme={summary['merchant_found_count']}/{total} | "
        f"Kaynak={summary['source_used_distribution']} | "
        f"Kategoriler={summary['category_distribution']}"
    )
    print(
        f"OCR Performansı: Toplam={summary['total_ocr_duration_sec']:.2f}s | "
        f"Ortalama={summary['avg_ocr_duration_sec']:.2f}s/fiş | "
        f"Ort. Karakter Farkı (işlenmiş-ham)={summary['avg_char_diff']:+.1f} | "
        f"Ort. Satır Farkı={summary['avg_line_diff']:+.1f}"
    )
    print(sep + "\n")


def run_ocr_and_parse_batch(
    input_dir: Path,
    steps_dir: Path,
    json_output: Path,
    csv_output: Path,
    ocr_config: OCRConfig,
    logger: logging.Logger,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """2. Aşama: Tüm fişleri ham ve işlenmiş görselleriyle OCR + parser hattından geçirir."""
    image_paths = list_sample_images(input_dir)
    if not image_paths:
        logger.warning("[2. Aşama] '%s' klasöründe işlenecek görsel bulunamadı.", input_dir)
        empty_summary = _compute_summary([])
        save_results_json([], empty_summary, json_output)
        save_results_csv([], csv_output)
        return [], empty_summary

    logger.info("[2. Aşama] %d fiş için OCR ve alan ayrıştırma başlıyor...", len(image_paths))
    reader = ReceiptOCRReader(config=ocr_config)
    stem_counts = Counter(p.stem.casefold() for p in image_paths)
    records: List[Dict[str, Any]] = []

    for idx, image_path in enumerate(image_paths, start=1):
        folder_name = build_output_folder_name(image_path, stem_counts)
        processed_candidate = steps_dir / folder_name / "05_threshold.png"
        processed_path: Optional[Path] = (
            processed_candidate if processed_candidate.is_file() else None
        )

        try:
            ocr_comp = reader.read_receipt_pair(
                raw_path=image_path,
                processed_path=processed_path,
            )
            parsed = parse_receipt_comparison(
                raw_text=ocr_comp.raw.text,
                processed_text=ocr_comp.processed.text,
                raw_avg_confidence=ocr_comp.raw.avg_confidence,
                processed_avg_confidence=ocr_comp.processed.avg_confidence,
            )
            record = _build_record(ocr_comp, parsed)
            records.append(record)

            amount_disp = (
                f"{parsed.total_amount:.2f}" if parsed.total_amount is not None else "None"
            )
            logger.info(
                "[%02d/%02d] %-24s | Tarih=%-10s | Tutar=%-8s | Kategori=%-14s | "
                "Kaynak=%-9s | Krk=%+d | Süre=%.2fs",
                idx,
                len(image_paths),
                image_path.name,
                parsed.date or "None",
                amount_disp,
                parsed.category,
                parsed.source_used,
                ocr_comp.char_diff,
                ocr_comp.total_duration_sec,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.error(
                "[%02d/%02d] Hata ('%s'): %s — boş değerlerle devam ediliyor.",
                idx,
                len(image_paths),
                image_path.name,
                err_msg,
            )
            records.append(_build_empty_error_record(image_path, processed_path, err_msg))

    summary = _compute_summary(records)
    save_results_json(records, summary, json_output)
    save_results_csv(records, csv_output)

    logger.info("[2. Aşama] JSON kaydedildi: %s", json_output)
    logger.info("[2. Aşama] CSV kaydedildi : %s", csv_output)
    print_summary_table(records, summary)
    return records, summary


def run_analytics_stage(
    source: Any,
    charts_dir: Path,
    summary_csv: Path,
    summary_json: Path,
    analytics_config: AnalyticsConfig,
    logger: logging.Logger,
) -> AnalyticsReport:
    """3. Aşama: Harcama analizi, aykırı değer ayrıştırma, özet dosyalar ve PNG grafikler."""
    logger.info("[3. Aşama] Harcama analizi ve grafik üretimi başlıyor...")
    report = analyze_expenses(
        source=source,
        config=analytics_config,
        charts_dir=charts_dir,
        summary_csv_path=summary_csv,
        summary_json_path=summary_json,
    )

    ov = report.overview
    ocr_s = report.ocr_summary
    sep = "=" * 92
    print(sep)
    print("3. AŞAMA - HARCAMA ANALİZİ VE VERİ KALİTESİ ÖZETİ")
    print(sep)
    print(
        f"Geçerli Fiş: {ov['valid_receipt_count']}/{ov['total_receipts']} | "
        f"Toplam Geçerli Harcama: {ov['total_valid_expense']:,.2f} TL | "
        f"Ortalama Fiş: {ov['average_valid_expense']:,.2f} TL | "
        f"Medyan: {ov['median_valid_expense']:,.2f} TL"
    )
    print(
        f"Eksik/Aykırı Kayıtlar: Tutar Eksik={ov['missing_amount_count']} | "
        f"Aykırı Tutar={ov['outlier_amount_count']} (eşik: {ov['outlier_upper_threshold']} TL) | "
        f"Tarih Eksik={ov['missing_date_count']} | İşletme Eksik={ov['missing_merchant_count']}"
    )
    print(
        f"OCR Kıyas Özeti: Ort. Karakter Ham={ocr_s['avg_raw_chars']:.1f} vs "
        f"İşlenmiş={ocr_s['avg_processed_chars']:.1f} ({ocr_s['avg_char_diff']:+.1f} krk) | "
        f"Seçilen Kaynak: raw={ocr_s['raw_selected_count']}, processed={ocr_s['processed_selected_count']}"
    )
    print("-" * 92)
    print(f"{'Kategori':<18} | {'Fiş':>4} | {'Toplam (TL)':>12} | {'Ortalama (TL)':>13} | {'Pay (%)':>8}")
    print("-" * 92)
    for row in report.category_summary_df.to_dict(orient="records"):
        print(
            f"{row['category_label']:<18} | {int(row['receipt_count']):>4} | "
            f"{float(row['total_amount']):>12,.2f} | {float(row['avg_amount']):>13,.2f} | "
            f"{float(row['share_pct']):>7.2f}%"
        )
    print(sep + "\n")

    logger.info("[3. Aşama] Özet CSV kaydedildi : %s", summary_csv)
    logger.info("[3. Aşama] Özet JSON kaydedildi: %s", summary_json)
    logger.info("[3. Aşama] Grafikler kaydedildi: %s (%d PNG)", charts_dir, len(report.chart_paths))
    return report


def parse_args() -> argparse.Namespace:
    """Komut satırı parametrelerini ayrıştırır."""
    parser = argparse.ArgumentParser(
        description=(
            "Fiş görüntülerini ön işler (1. Aşama), ham ve işlenmiş görsellerde Türkçe OCR "
            "uygular ve fiş alanlarını ayrıştırır (2. Aşama), harcama özeti ve grafikler üretir (3. Aşama)."
        )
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
        help="1. aşama ara adımlarının kaydedileceği klasör (varsayılan: outputs/steps).",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=DEFAULT_JSON_OUTPUT,
        help="2. aşama JSON çıktı yolu (varsayılan: outputs/ocr_results.json).",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=DEFAULT_CSV_OUTPUT,
        help="2. aşama CSV çıktı yolu (varsayılan: outputs/ocr_results.csv).",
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
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="1. aşamayı atlayıp mevcut outputs/steps/ görselleriyle doğrudan 2. aşamayı çalıştırır.",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="2. aşama (OCR ve ayrıştırma) atlanır; 3. aşama mevcut outputs/ocr_results.* dosyasını kullanır.",
    )
    parser.add_argument(
        "--skip-analytics",
        action="store_true",
        help="3. aşama (harcama analizi, özet rapor ve grafik üretimi) atlanır.",
    )
    parser.add_argument(
        "--charts-dir",
        type=Path,
        default=DEFAULT_CHARTS_DIR,
        help="3. aşama grafik PNG çıktı klasörü (varsayılan: outputs/charts).",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="3. aşama harcama özeti CSV yolu (varsayılan: outputs/expense_summary.csv).",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=DEFAULT_SUMMARY_JSON,
        help="3. aşama harcama özeti JSON yolu (varsayılan: outputs/expense_summary.json).",
    )
    parser.add_argument(
        "--max-valid-amount",
        type=float,
        default=5000.0,
        help="3. aşama analizinde geçerli sayılacak azami fiş tutarı (varsayılan: 5000.0).",
    )
    parser.add_argument(
        "--no-iqr-filter",
        action="store_true",
        help="3. aşamada IQR tabanlı otomatik aykırı tutar filtresini devre dışı bırakır.",
    )
    parser.add_argument(
        "--ocr-max-dim",
        type=int,
        default=1600,
        help="OCR öncesinde büyük görsellerin ölçekleneceği azami kenar uzunluğu (varsayılan: 1600).",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="EasyOCR'ı CUDA olsa dahi yalnızca CPU üzerinde çalıştırır.",
    )
    return parser.parse_args()


def main() -> int:
    """Ana giriş noktası (1. Aşama + 2. Aşama + 3. Aşama)."""
    logger = configure_logging()
    args = parse_args()

    prep_config = PreprocessingConfig(
        denoise_method=args.denoise_method,
        denoise_kernel_size=args.kernel_size,
        clahe_clip_limit=args.clahe_clip,
        enable_perspective_correction=not args.no_perspective,
        adaptive_block_size=args.block_size,
        adaptive_c=args.c_value,
    )

    ocr_config = OCRConfig(
        languages=("tr",),
        use_gpu=False if args.cpu_only else None,
        max_image_dim=args.ocr_max_dim,
    )

    analytics_config = AnalyticsConfig(
        max_valid_amount=args.max_valid_amount,
        use_iqr_outlier_filter=not args.no_iqr_filter,
    )

    failed_stage1 = 0
    ocr_records: Optional[List[Dict[str, Any]]] = None

    try:
        if not args.skip_preprocessing:
            _, failed_stage1 = run_batch(args.input_dir, args.output_dir, prep_config, logger)
        else:
            logger.info("[1. Aşama] --skip-preprocessing seçildi; mevcut outputs/steps/ kullanılacak.")

        if not args.skip_ocr:
            ocr_records, _ = run_ocr_and_parse_batch(
                input_dir=args.input_dir,
                steps_dir=args.output_dir,
                json_output=args.json_output,
                csv_output=args.csv_output,
                ocr_config=ocr_config,
                logger=logger,
            )
        else:
            logger.info("[2. Aşama] --skip-ocr seçildi; mevcut OCR sonuçları kullanılacak.")

        if not args.skip_analytics:
            analytics_source: Any = ocr_records
            if analytics_source is None:
                if args.json_output.is_file():
                    analytics_source = args.json_output
                elif args.csv_output.is_file():
                    analytics_source = args.csv_output
                else:
                    logger.warning(
                        "[3. Aşama] Analiz için OCR çıktısı bulunamadı (%s / %s). "
                        "Önce 2. aşamayı çalıştırın.",
                        args.json_output,
                        args.csv_output,
                    )
                    analytics_source = None

            if analytics_source is not None:
                run_analytics_stage(
                    source=analytics_source,
                    charts_dir=args.charts_dir,
                    summary_csv=args.summary_csv,
                    summary_json=args.summary_json,
                    analytics_config=analytics_config,
                    logger=logger,
                )

        return 1 if failed_stage1 > 0 else 0
    except Exception as exc:
        logger.critical("Uygulama çalıştırılırken kritik hata: %s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
