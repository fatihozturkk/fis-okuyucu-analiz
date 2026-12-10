"""Fiş görüntü ön işleme, OCR okuma, alan ayrıştırma ve harcama analizi paketi."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, Dict

_EXPORT_MAP: Dict[str, str] = {
    # 1. Aşama: Ön İşleme
    "PreprocessingConfig": ".preprocessing",
    "PreprocessingResult": ".preprocessing",
    "read_image_unicode": ".preprocessing",
    "save_image_unicode": ".preprocessing",
    "to_grayscale": ".preprocessing",
    "denoise_image": ".preprocessing",
    "enhance_contrast_clahe": ".preprocessing",
    "order_points": ".preprocessing",
    "detect_receipt_corners": ".preprocessing",
    "correct_perspective": ".preprocessing",
    "apply_adaptive_threshold": ".preprocessing",
    "create_comparison_image": ".preprocessing",
    "preprocess_receipt": ".preprocessing",
    # 2. Aşama: OCR Okuma
    "OCRConfig": ".ocr_reader",
    "SingleOCRResult": ".ocr_reader",
    "ReceiptOCRComparison": ".ocr_reader",
    "ReceiptOCRReader": ".ocr_reader",
    # 2. Aşama: Alan Ayrıştırma
    "ParsedReceipt": ".parser",
    "extract_date": ".parser",
    "extract_total_amount": ".parser",
    "extract_merchant_and_category": ".parser",
    "parse_receipt_text": ".parser",
    "parse_receipt_comparison": ".parser",
    # 3. Aşama: Analiz & Grafikler
    "CATEGORY_ORDER": ".analytics",
    "CATEGORY_LABELS": ".analytics",
    "AnalyticsConfig": ".analytics",
    "AnalyticsReport": ".analytics",
    "load_receipt_results": ".analytics",
    "clean_receipt_dataframe": ".analytics",
    "compute_category_summary": ".analytics",
    "compute_daily_summary": ".analytics",
    "compute_ocr_improvement_summary": ".analytics",
    "build_category_chart": ".analytics",
    "build_daily_trend_chart": ".analytics",
    "build_ocr_comparison_chart": ".analytics",
    "save_expense_summary_files": ".analytics",
    "analyze_expenses": ".analytics",
}

__all__ = list(_EXPORT_MAP.keys())

if TYPE_CHECKING:
    from .analytics import (
        CATEGORY_LABELS,
        CATEGORY_ORDER,
        AnalyticsConfig,
        AnalyticsReport,
        analyze_expenses,
        build_category_chart,
        build_daily_trend_chart,
        build_ocr_comparison_chart,
        clean_receipt_dataframe,
        compute_category_summary,
        compute_daily_summary,
        compute_ocr_improvement_summary,
        load_receipt_results,
        save_expense_summary_files,
    )
    from .ocr_reader import (
        OCRConfig,
        ReceiptOCRComparison,
        ReceiptOCRReader,
        SingleOCRResult,
    )
    from .parser import (
        ParsedReceipt,
        extract_date,
        extract_merchant_and_category,
        extract_total_amount,
        parse_receipt_comparison,
        parse_receipt_text,
    )
    from .preprocessing import (
        PreprocessingConfig,
        PreprocessingResult,
        apply_adaptive_threshold,
        correct_perspective,
        create_comparison_image,
        denoise_image,
        detect_receipt_corners,
        enhance_contrast_clahe,
        order_points,
        preprocess_receipt,
        read_image_unicode,
        save_image_unicode,
        to_grayscale,
    )


def __getattr__(name: str) -> Any:
    """Alt modülleri yalnızca ilgili sembol istendiğinde tembel (lazy) yükler."""
    module_name = _EXPORT_MAP.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
