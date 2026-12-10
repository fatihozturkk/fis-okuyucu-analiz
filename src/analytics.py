"""Fiş harcama analizi, aykırı değer temizleme ve grafik üretim modülü (3. Aşama).

Bu modül; 2. aşamada üretilen OCR ve ayrıştırma sonuçlarını (`outputs/ocr_results.json`,
`outputs/ocr_results.csv`, liste veya `pandas.DataFrame`) okuyup temizler, eksik veya
aykırı tutarları güvenli şekilde ayırır, kategori/tarih/OCR kıyaslama özetlerini
hesaplar, PNG grafikleri `outputs/charts/` altına kaydeder ve özet raporları
`outputs/expense_summary.csv` ile `outputs/expense_summary.json` olarak dışa aktarır.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

# Başsız (headless) ortamlarda ve CLI çalıştırmalarında pencere açmadan PNG üretebilmek için Agg backend
matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger("fis_on_isleme")

PathLike = Union[str, Path]
AnalyticsInput = Union[PathLike, pd.DataFrame, Sequence[Dict[str, Any]]]

CATEGORY_ORDER: Tuple[str, ...] = (
    "market",
    "yemek_kafe",
    "akaryakit",
    "kirtasiye_ofis",
    "diger",
)

CATEGORY_LABELS: Dict[str, str] = {
    "market": "Market",
    "yemek_kafe": "Yemek & Kafe",
    "akaryakit": "Akaryakıt",
    "kirtasiye_ofis": "Kırtasiye & Ofis",
    "diger": "Diğer",
}

CATEGORY_COLORS: Dict[str, str] = {
    "market": "#2E86AB",
    "yemek_kafe": "#F18F01",
    "akaryakit": "#C73E1D",
    "kirtasiye_ofis": "#6B4C9A",
    "diger": "#6C757D",
}

# Türkçe karakterler için DejaVu Sans yazı tipini tercih et
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class AnalyticsConfig:
    """Temizleme ve aykırı değer tespit eşikleri."""

    min_valid_amount: float = 0.50
    max_valid_amount: float = 5000.0
    use_iqr_outlier_filter: bool = True
    iqr_multiplier: float = 4.5
    min_samples_for_iqr: int = 5
    chart_dpi: int = 150


@dataclass
class AnalyticsReport:
    """3. aşama analiz çıktılarının tamamını taşıyan sonuç nesnesi."""

    cleaned_df: pd.DataFrame
    valid_df: pd.DataFrame
    flagged_df: pd.DataFrame
    category_summary_df: pd.DataFrame
    daily_summary_df: pd.DataFrame
    overview: Dict[str, Any]
    ocr_summary: Dict[str, Any]
    chart_paths: Dict[str, str]

    def to_json_payload(self) -> Dict[str, Any]:
        """`outputs/expense_summary.json` için yapılandırılmış sözlük üretir."""
        category_rows = self.category_summary_df.to_dict(orient="records")
        daily_rows: List[Dict[str, Any]] = []
        if not self.daily_summary_df.empty:
            for row in self.daily_summary_df.to_dict(orient="records"):
                daily_rows.append(
                    {
                        "date": str(row["date_label"]),
                        "receipt_count": int(row["receipt_count"]),
                        "total_amount": round(float(row["total_amount"]), 2),
                        "cumulative_amount": round(float(row["cumulative_amount"]), 2),
                    }
                )

        flagged_rows: List[Dict[str, Any]] = []
        if not self.flagged_df.empty:
            for row in self.flagged_df.to_dict(orient="records"):
                amt = row.get("total_amount_num")
                flagged_rows.append(
                    {
                        "filename": str(row.get("filename", "")),
                        "date": row.get("date") if pd.notna(row.get("date")) and row.get("date") else None,
                        "total_amount": round(float(amt), 2) if pd.notna(amt) else None,
                        "merchant": row.get("merchant") if pd.notna(row.get("merchant")) and row.get("merchant") else None,
                        "category": str(row.get("category", "diger")),
                        "status": str(row.get("amount_status", "flagged")),
                        "reason": str(row.get("anomaly_reason", "")),
                    }
                )

        return {
            "overview": self.overview,
            "ocr_improvement_summary": self.ocr_summary,
            "category_breakdown": category_rows,
            "daily_spending": daily_rows,
            "flagged_or_excluded_records": flagged_rows,
            "generated_charts": self.chart_paths,
        }


def load_receipt_results(source: AnalyticsInput) -> pd.DataFrame:
    """CSV, JSON, sözlük listesi veya DataFrame kaynağından fiş kayıtlarını yükler."""
    if isinstance(source, pd.DataFrame):
        return source.copy()

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Analiz girdi dosyası bulunamadı: {path}")

        suffix = path.suffix.lower()
        if suffix == ".json":
            with path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if isinstance(payload, dict) and "results" in payload:
                records = payload["results"]
            elif isinstance(payload, list):
                records = payload
            else:
                raise ValueError(f"Beklenmeyen JSON yapısı: {path}")
            return pd.DataFrame(records)

        if suffix == ".csv":
            return pd.read_csv(path, encoding="utf-8-sig")

        raise ValueError(f"Desteklenmeyen analiz dosya formatı: '{suffix}' (CSV veya JSON beklenir).")

    if isinstance(source, Sequence):
        return pd.DataFrame(list(source))

    raise TypeError(f"Desteklenmeyen analiz girdi türü: {type(source).__name__}")


def _normalize_category(value: Any) -> str:
    """Kategori değerini 5 standart sınıftan birine güvenli şekilde eşler."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "diger"
    text = str(value).strip().lower()
    if text in CATEGORY_ORDER:
        return text
    return "diger"


def _parse_date_safe(value: Any) -> Optional[pd.Timestamp]:
    """`gg.aa.yyyy`, `gg/aa/yyyy`, `gg-aa-yyyy` veya ISO tarih metnini güvenli ayrıştırır."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "-"}:
        return None

    for fmt in ("%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            dt = pd.to_datetime(text, format=fmt, errors="raise")
            if 2000 <= dt.year <= 2035:
                return dt
        except Exception:
            continue

    parsed = pd.to_datetime(text, dayfirst=True, errors="coerce")
    if pd.isna(parsed) or not (2000 <= parsed.year <= 2035):
        return None
    return parsed


def clean_receipt_dataframe(
    df: pd.DataFrame,
    config: Optional[AnalyticsConfig] = None,
) -> Tuple[pd.DataFrame, Optional[float]]:
    """Kayıtları standartlaştırır, tarih/tutar tiplerini dönüştürür ve aykırı değerleri işaretler.

    Returns:
        `(cleaned_df, upper_outlier_threshold)`
    """
    cfg = config or AnalyticsConfig()
    work = df.copy()

    expected_defaults: Dict[str, Any] = {
        "filename": "",
        "date": None,
        "total_amount": np.nan,
        "merchant": None,
        "category": "diger",
        "source_used": "raw",
        "confidence_note": "",
        "raw_char_count": 0,
        "processed_char_count": 0,
        "char_diff": 0,
        "raw_line_count": 0,
        "processed_line_count": 0,
        "line_diff": 0,
        "raw_ocr_sec": 0.0,
        "processed_ocr_sec": 0.0,
        "total_ocr_sec": 0.0,
        "raw_avg_confidence": np.nan,
        "processed_avg_confidence": np.nan,
    }
    for col, default_val in expected_defaults.items():
        if col not in work.columns:
            work[col] = default_val

    if work.empty:
        work["total_amount_num"] = pd.Series(dtype="float64")
        work["parsed_date"] = pd.Series(dtype="datetime64[ns]")
        work["amount_status"] = pd.Series(dtype="object")
        work["anomaly_reason"] = pd.Series(dtype="object")
        work["is_valid_amount"] = pd.Series(dtype="bool")
        return work, None

    # Sayısal kolonları güvenli dönüştür (virgüllü string gelirse noktaya çevir)
    raw_amt_series = work["total_amount"].apply(
        lambda v: str(v).replace(",", ".").strip() if isinstance(v, str) else v
    )
    work["total_amount_num"] = pd.to_numeric(raw_amt_series, errors="coerce")

    for int_col in (
        "raw_char_count",
        "processed_char_count",
        "char_diff",
        "raw_line_count",
        "processed_line_count",
        "line_diff",
    ):
        work[int_col] = pd.to_numeric(work[int_col], errors="coerce").fillna(0).astype(int)

    for float_col in ("raw_ocr_sec", "processed_ocr_sec", "total_ocr_sec"):
        work[float_col] = pd.to_numeric(work[float_col], errors="coerce").fillna(0.0).astype(float)

    for conf_col in ("raw_avg_confidence", "processed_avg_confidence"):
        work[conf_col] = pd.to_numeric(work[conf_col], errors="coerce")

    work["category"] = work["category"].apply(_normalize_category)
    work["source_used"] = (
        work["source_used"]
        .fillna("raw")
        .astype(str)
        .str.strip()
        .str.lower()
        .where(lambda s: s.isin(["raw", "processed"]), "raw")
    )

    work["parsed_date"] = work["date"].apply(_parse_date_safe)
    work["date_clean"] = work["parsed_date"].apply(
        lambda dt: dt.strftime("%d.%m.%Y") if pd.notna(dt) else None
    )
    work["merchant_clean"] = work["merchant"].apply(
        lambda v: None
        if v is None or (isinstance(v, float) and np.isnan(v)) or not str(v).strip() or str(v).strip() == "-"
        else str(v).strip()
    )

    # Aykırı tutar üst eşiğini hesapla (mutlak üst sınır + opsiyonel IQR koruması)
    positive_amounts = work["total_amount_num"].dropna()
    positive_amounts = positive_amounts[
        (positive_amounts >= cfg.min_valid_amount) & (positive_amounts <= cfg.max_valid_amount)
    ]

    iqr_upper_fence: Optional[float] = None
    if cfg.use_iqr_outlier_filter and len(positive_amounts) >= cfg.min_samples_for_iqr:
        q1 = float(positive_amounts.quantile(0.25))
        q3 = float(positive_amounts.quantile(0.75))
        iqr = q3 - q1
        if iqr > 0:
            iqr_upper_fence = round(q3 + cfg.iqr_multiplier * iqr, 2)

    effective_upper_limit = cfg.max_valid_amount
    if iqr_upper_fence is not None:
        effective_upper_limit = min(cfg.max_valid_amount, max(iqr_upper_fence, 500.0))

    statuses: List[str] = []
    reasons: List[str] = []
    valid_flags: List[bool] = []

    for val in work["total_amount_num"]:
        if pd.isna(val):
            statuses.append("missing")
            reasons.append("Toplam tutar OCR/ayrıştırma sonucunda bulunamadı (None/boş).")
            valid_flags.append(False)
        elif val < cfg.min_valid_amount:
            statuses.append("invalid")
            reasons.append(
                f"Tutar alt sınırın altında ({val:.2f} TL < {cfg.min_valid_amount:.2f} TL)."
            )
            valid_flags.append(False)
        elif val > effective_upper_limit:
            statuses.append("outlier")
            reasons.append(
                f"Aykırı/hatalı yüksek tutar ({val:.2f} TL > üst eşik {effective_upper_limit:.2f} TL; olası OCR rakam kayması)."
            )
            valid_flags.append(False)
        else:
            statuses.append("valid")
            reasons.append("")
            valid_flags.append(True)

    work["amount_status"] = statuses
    work["anomaly_reason"] = reasons
    work["is_valid_amount"] = valid_flags
    return work, round(float(effective_upper_limit), 2)


def compute_category_summary(valid_df: pd.DataFrame) -> pd.DataFrame:
    """5 standart kategori için toplam harcama, fiş sayısı, ortalama ve yüzdelik payı hesaplar."""
    grand_total = float(valid_df["total_amount_num"].sum()) if not valid_df.empty else 0.0
    rows: List[Dict[str, Any]] = []

    for cat in CATEGORY_ORDER:
        subset = valid_df[valid_df["category"] == cat] if not valid_df.empty else valid_df
        count = int(len(subset))
        total_amt = round(float(subset["total_amount_num"].sum()), 2) if count > 0 else 0.0
        avg_amt = round(total_amt / count, 2) if count > 0 else 0.0
        share_pct = round((total_amt / grand_total) * 100.0, 2) if grand_total > 0 else 0.0
        rows.append(
            {
                "category": cat,
                "category_label": CATEGORY_LABELS[cat],
                "receipt_count": count,
                "total_amount": total_amt,
                "avg_amount": avg_amt,
                "share_pct": share_pct,
            }
        )

    cat_df = pd.DataFrame(rows)
    cat_df = cat_df.sort_values(by=["total_amount", "receipt_count"], ascending=[False, False]).reset_index(
        drop=True
    )
    return cat_df


def compute_daily_summary(valid_df: pd.DataFrame) -> pd.DataFrame:
    """Geçerli tarihi ve geçerli tutarı bulunan fişler için gün bazlı harcama dağılımını hesaplar."""
    if valid_df.empty:
        return pd.DataFrame(columns=["parsed_date", "date_label", "receipt_count", "total_amount", "cumulative_amount"])

    dated = valid_df[valid_df["parsed_date"].notna()].copy()
    if dated.empty:
        return pd.DataFrame(columns=["parsed_date", "date_label", "receipt_count", "total_amount", "cumulative_amount"])

    grouped = (
        dated.groupby("parsed_date", as_index=False)
        .agg(
            receipt_count=("filename", "count"),
            total_amount=("total_amount_num", "sum"),
        )
        .sort_values("parsed_date")
        .reset_index(drop=True)
    )
    grouped["total_amount"] = grouped["total_amount"].round(2)
    grouped["cumulative_amount"] = grouped["total_amount"].cumsum().round(2)
    grouped["date_label"] = grouped["parsed_date"].dt.strftime("%d.%m.%Y")
    return grouped


def compute_ocr_improvement_summary(cleaned_df: pd.DataFrame) -> Dict[str, Any]:
    """Ham (raw) ve ön işleme sonrası (processed) OCR metriklerinin karşılaştırmasını özetler."""
    total = int(len(cleaned_df))
    if total == 0:
        return {
            "total_receipts": 0,
            "raw_total_chars": 0,
            "processed_total_chars": 0,
            "avg_raw_chars": 0.0,
            "avg_processed_chars": 0.0,
            "avg_char_diff": 0.0,
            "char_change_pct": 0.0,
            "avg_raw_lines": 0.0,
            "avg_processed_lines": 0.0,
            "avg_line_diff": 0.0,
            "raw_avg_confidence": None,
            "processed_avg_confidence": None,
            "processed_char_improved_count": 0,
            "raw_selected_count": 0,
            "processed_selected_count": 0,
            "processed_selected_pct": 0.0,
        }

    raw_total_chars = int(cleaned_df["raw_char_count"].sum())
    proc_total_chars = int(cleaned_df["processed_char_count"].sum())
    char_change_pct = (
        round(((proc_total_chars - raw_total_chars) / float(raw_total_chars)) * 100.0, 2)
        if raw_total_chars > 0
        else 0.0
    )
    raw_conf = cleaned_df["raw_avg_confidence"].dropna()
    proc_conf = cleaned_df["processed_avg_confidence"].dropna()

    raw_selected = int((cleaned_df["source_used"] == "raw").sum())
    proc_selected = int((cleaned_df["source_used"] == "processed").sum())

    return {
        "total_receipts": total,
        "raw_total_chars": raw_total_chars,
        "processed_total_chars": proc_total_chars,
        "avg_raw_chars": round(float(cleaned_df["raw_char_count"].mean()), 1),
        "avg_processed_chars": round(float(cleaned_df["processed_char_count"].mean()), 1),
        "avg_char_diff": round(float(cleaned_df["char_diff"].mean()), 1),
        "char_change_pct": char_change_pct,
        "avg_raw_lines": round(float(cleaned_df["raw_line_count"].mean()), 1),
        "avg_processed_lines": round(float(cleaned_df["processed_line_count"].mean()), 1),
        "avg_line_diff": round(float(cleaned_df["line_diff"].mean()), 1),
        "raw_avg_confidence": round(float(raw_conf.mean()), 4) if not raw_conf.empty else None,
        "processed_avg_confidence": round(float(proc_conf.mean()), 4) if not proc_conf.empty else None,
        "processed_char_improved_count": int((cleaned_df["char_diff"] > 0).sum()),
        "raw_selected_count": raw_selected,
        "processed_selected_count": proc_selected,
        "processed_selected_pct": round((proc_selected / float(total)) * 100.0, 1),
    }


def compute_overview_metrics(
    cleaned_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    upper_threshold: Optional[float],
) -> Dict[str, Any]:
    """Genel harcama ve veri kalitesi KPI'larını hesaplar."""
    total_receipts = int(len(cleaned_df))
    valid_count = int(len(valid_df))
    missing_amt_count = int((cleaned_df["amount_status"] == "missing").sum()) if total_receipts else 0
    invalid_amt_count = int((cleaned_df["amount_status"] == "invalid").sum()) if total_receipts else 0
    outlier_amt_count = int((cleaned_df["amount_status"] == "outlier").sum()) if total_receipts else 0
    missing_date_count = int(cleaned_df["parsed_date"].isna().sum()) if total_receipts else 0
    missing_merchant_count = int(cleaned_df["merchant_clean"].isna().sum()) if total_receipts else 0

    total_valid_exp = round(float(valid_df["total_amount_num"].sum()), 2) if valid_count else 0.0
    avg_valid_exp = round(total_valid_exp / valid_count, 2) if valid_count else 0.0
    median_valid_exp = (
        round(float(valid_df["total_amount_num"].median()), 2) if valid_count else 0.0
    )
    min_valid_exp = round(float(valid_df["total_amount_num"].min()), 2) if valid_count else 0.0
    max_valid_exp = round(float(valid_df["total_amount_num"].max()), 2) if valid_count else 0.0

    raw_total_all = (
        round(float(cleaned_df["total_amount_num"].dropna().sum()), 2)
        if total_receipts and not cleaned_df["total_amount_num"].dropna().empty
        else 0.0
    )
    valid_dated_count = int(valid_df["parsed_date"].notna().sum()) if valid_count else 0

    return {
        "total_receipts": total_receipts,
        "valid_receipt_count": valid_count,
        "valid_dated_receipt_count": valid_dated_count,
        "total_valid_expense": total_valid_exp,
        "average_valid_expense": avg_valid_exp,
        "median_valid_expense": median_valid_exp,
        "min_valid_expense": min_valid_exp,
        "max_valid_expense": max_valid_exp,
        "raw_total_including_outliers": raw_total_all,
        "outlier_upper_threshold": upper_threshold,
        "missing_amount_count": missing_amt_count,
        "invalid_amount_count": invalid_amt_count,
        "outlier_amount_count": outlier_amt_count,
        "excluded_amount_count": missing_amt_count + invalid_amt_count + outlier_amt_count,
        "missing_date_count": missing_date_count,
        "missing_merchant_count": missing_merchant_count,
        "total_missing_or_flagged_fields": (
            missing_amt_count
            + invalid_amt_count
            + outlier_amt_count
            + missing_date_count
            + missing_merchant_count
        ),
    }


def build_category_chart(category_df: pd.DataFrame) -> plt.Figure:
    """Kategori bazlı toplam harcama ve yüzdelik pay grafiğini (Figure) oluşturur."""
    fig, (ax_bar, ax_pie) = plt.subplots(
        1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.patch.set_facecolor("white")

    labels = category_df["category_label"].tolist()
    totals = category_df["total_amount"].tolist()
    counts = category_df["receipt_count"].tolist()
    shares = category_df["share_pct"].tolist()
    colors = [CATEGORY_COLORS.get(cat, "#6C757D") for cat in category_df["category"]]

    # Sol panel: Yatay çubuk grafik (tüm 5 kategori görünür)
    y_pos = np.arange(len(labels))
    bars = ax_bar.barh(y_pos, totals, color=colors, edgecolor="#222222", linewidth=0.5, height=0.6)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=10, fontweight="bold")
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Toplam Geçerli Harcama (TL)", fontsize=10)
    ax_bar.set_title("Kategori Bazlı Toplam Harcama", fontsize=12, fontweight="bold", pad=12)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    max_val = max(totals) if totals else 0.0
    ax_bar.set_xlim(0, max(max_val * 1.52, 100.0))

    for bar, val, cnt, pct in zip(bars, totals, counts, shares):
        ax_bar.text(
            val + max(max_val * 0.02, 5.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:,.2f} TL ({pct:.1f}% | {cnt} fiş)",
            va="center",
            ha="left",
            fontsize=9,
            color="#222222",
        )

    # Sağ panel: Yüzdelik pay (donut grafik)
    non_zero = category_df[category_df["total_amount"] > 0]
    if non_zero.empty:
        ax_pie.text(
            0.5,
            0.5,
            "Geçerli harcama verisi yok",
            ha="center",
            va="center",
            fontsize=11,
            color="#666666",
        )
        ax_pie.axis("off")
    else:
        pie_colors = [CATEGORY_COLORS.get(cat, "#6C757D") for cat in non_zero["category"]]
        wedges, _, autotexts = ax_pie.pie(
            non_zero["total_amount"],
            labels=None,
            colors=pie_colors,
            autopct=lambda pct: f"{pct:.1f}%" if pct >= 3.0 else "",
            startangle=135,
            pctdistance=0.76,
            wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
        )
        for txt in autotexts:
            txt.set_color("white")
            txt.set_fontweight("bold")
            txt.set_fontsize(9.5)

        grand_total = float(non_zero["total_amount"].sum())
        ax_pie.text(
            0,
            0.05,
            "Toplam",
            ha="center",
            va="center",
            fontsize=9.5,
            color="#555555",
        )
        ax_pie.text(
            0,
            -0.12,
            f"{grand_total:,.2f} TL",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#111111",
        )
        ax_pie.legend(
            wedges,
            [
                f"{lbl} ({pct:.1f}%)"
                for lbl, pct in zip(non_zero["category_label"], non_zero["share_pct"])
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
            frameon=False,
            fontsize=9,
        )
        ax_pie.set_title("Yüzdelik Harcama Payı", fontsize=12, fontweight="bold", pad=12)

    fig.suptitle(
        "Fiş Harcama Analizi — Kategori Dağılımı (Aykırı Değerler Hariç)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    return fig


def build_daily_trend_chart(daily_df: pd.DataFrame) -> plt.Figure:
    """Tarih/gün bazlı harcama dağılımı ve kümülatif trend grafiğini (Figure) oluşturur."""
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    fig.patch.set_facecolor("white")

    if daily_df.empty:
        ax.text(
            0.5,
            0.5,
            "Geçerli tarihli harcama kaydı bulunamadı",
            ha="center",
            va="center",
            fontsize=12,
            color="#666666",
        )
        ax.axis("off")
        fig.tight_layout()
        return fig

    x_idx = np.arange(len(daily_df))
    date_labels = daily_df["date_label"].tolist()
    daily_totals = daily_df["total_amount"].tolist()
    cumulative = daily_df["cumulative_amount"].tolist()
    counts = daily_df["receipt_count"].tolist()

    bars = ax.bar(
        x_idx,
        daily_totals,
        color="#2E86AB",
        alpha=0.85,
        width=0.58,
        label="Günlük Harcama (TL)",
        edgecolor="#1D5B75",
        linewidth=0.6,
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(date_labels, rotation=40, ha="right", fontsize=8.8)
    ax.set_ylabel("Günlük Harcama (TL)", fontsize=10, color="#1D5B75", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)

    max_daily = max(daily_totals) if daily_totals else 0.0
    ax.set_ylim(0, max(max_daily * 1.25, 100.0))

    for bar, val, cnt in zip(bars, daily_totals, counts):
        label_txt = f"{val:.0f}₺" if cnt == 1 else f"{val:.0f}₺\n({cnt} fiş)"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(max_daily * 0.02, 4.0),
            label_txt,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1F2937",
        )

    ax2 = ax.twinx()
    ax2.plot(
        x_idx,
        cumulative,
        color="#E63946",
        marker="o",
        linewidth=2.2,
        markersize=5,
        label="Kümülatif Harcama (TL)",
    )
    ax2.set_ylabel("Kümülatif Harcama (TL)", fontsize=10, color="#C1121F", fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0, max(max(cumulative) * 1.25, 100.0))

    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", frameon=True, facecolor="white")

    ax.set_title(
        "Tarih Bazlı Günlük Harcama Dağılımı ve Kümülatif Trend",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    return fig


def build_ocr_comparison_chart(
    cleaned_df: pd.DataFrame,
    ocr_summary: Dict[str, Any],
) -> plt.Figure:
    """Ön işleme öncesi (raw) vs sonrası (processed) OCR karakter ve başarı kıyas grafiği."""
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(13.0, 5.6), gridspec_kw={"width_ratios": [1.85, 1.0]}
    )
    fig.patch.set_facecolor("white")

    if cleaned_df.empty:
        ax_left.text(0.5, 0.5, "OCR verisi bulunamadı", ha="center", va="center")
        ax_left.axis("off")
        ax_right.axis("off")
        fig.tight_layout()
        return fig

    # Sol panel: Her fiş için Ham vs İşlenmiş karakter sayısı farkı (işlenmiş - ham)
    plot_df = cleaned_df[["filename", "raw_char_count", "processed_char_count", "char_diff", "source_used"]].copy()
    plot_df = plot_df.sort_values("char_diff", ascending=True).reset_index(drop=True)
    short_names = [Path(str(name)).stem[:22] for name in plot_df["filename"]]
    y_pos = np.arange(len(plot_df))
    diff_vals = plot_df["char_diff"].tolist()
    diff_colors = ["#2A9D8F" if v >= 0 else "#E76F51" for v in diff_vals]

    ax_left.barh(y_pos, diff_vals, color=diff_colors, height=0.72, edgecolor="#333333", linewidth=0.35)
    ax_left.axvline(0, color="#222222", linewidth=1.0)
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(short_names, fontsize=7.6)
    ax_left.set_xlabel("Karakter Farkı (İşlenmiş - Ham)", fontsize=9.5)
    ax_left.set_title(
        "Fiş Bazlı OCR Karakter Değişimi (Yeşil: Artış, Turuncu: Azalış)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_left.grid(axis="x", linestyle="--", alpha=0.35)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)

    # Sağ panel: Ham vs İşlenmiş genel özet (ortalama karakter, güven skoru ve seçilen kaynak)
    metrics_labels = ["Ort. Karakter", "Seçilen Kaynak\n(Fiş Sayısı)", "Ort. Güven\n(x100)"]
    raw_conf_100 = (
        ocr_summary["raw_avg_confidence"] * 100.0
        if ocr_summary["raw_avg_confidence"] is not None
        else 0.0
    )
    proc_conf_100 = (
        ocr_summary["processed_avg_confidence"] * 100.0
        if ocr_summary["processed_avg_confidence"] is not None
        else 0.0
    )

    # Sağ paneli 2 küçük alt grafik yerine temiz normalize gruplu çubuk + metin özeti olarak çiz
    x_cat = np.arange(2)
    width = 0.34
    raw_bar_vals = [ocr_summary["raw_selected_count"], raw_conf_100]
    proc_bar_vals = [ocr_summary["processed_selected_count"], proc_conf_100]

    b1 = ax_right.bar(x_cat - width / 2, raw_bar_vals, width, label="Ham (Raw)", color="#457B9D")
    b2 = ax_right.bar(
        x_cat + width / 2, proc_bar_vals, width, label="İşlenmiş (Processed)", color="#2A9D8F"
    )
    ax_right.set_xticks(x_cat)
    ax_right.set_xticklabels(["En İyi Kaynak\nSeçimi (Fiş)", "Ort. OCR Güven\nSkoru (%)"], fontsize=9.5)
    ax_right.set_title("Ham vs. İşlenmiş OCR Özeti", fontsize=11, fontweight="bold", pad=10)
    ax_right.grid(axis="y", linestyle="--", alpha=0.35)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)
    ax_right.set_ylim(0, max(max(raw_bar_vals + proc_bar_vals) * 1.28, 80))

    for bar, is_pct in zip(b1, [False, True]):
        val = bar.get_height()
        txt = f"{val:.1f}%" if is_pct else f"{int(round(val))}"
        ax_right.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            txt,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    for bar, is_pct in zip(b2, [False, True]):
        val = bar.get_height()
        txt = f"{val:.1f}%" if is_pct else f"{int(round(val))}"
        ax_right.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            txt,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax_right.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.8)

    summary_box = (
        f"Ort. Karakter: Ham={ocr_summary['avg_raw_chars']:.0f} | "
        f"İşlenmiş={ocr_summary['avg_processed_chars']:.0f} ({ocr_summary['avg_char_diff']:+.1f})\n"
        f"Karakter Artışı Sağlanan Fiş: "
        f"{ocr_summary['processed_char_improved_count']}/{ocr_summary['total_receipts']}"
    )
    ax_right.text(
        0.5,
        -0.22,
        summary_box,
        transform=ax_right.transAxes,
        ha="center",
        va="top",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )

    fig.suptitle(
        "Ön İşleme Öncesi vs. Sonrası OCR Performans Kıyaslaması",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    return fig


def save_expense_summary_files(
    report: AnalyticsReport,
    csv_path: PathLike,
    json_path: PathLike,
) -> Tuple[Path, Path]:
    """Özet tabloyu CSV (`utf-8-sig`) ve detaylı raporu JSON (`utf-8`) olarak kaydeder."""
    csv_out = Path(csv_path)
    json_out = Path(json_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.parent.mkdir(parents=True, exist_ok=True)

    # CSV: Kategori özeti + altta GENEL_TOPLAM satırı
    export_df = report.category_summary_df.copy()
    total_row = pd.DataFrame(
        [
            {
                "category": "GENEL_TOPLAM",
                "category_label": "Genel Toplam (Geçerli Fişler)",
                "receipt_count": report.overview["valid_receipt_count"],
                "total_amount": report.overview["total_valid_expense"],
                "avg_amount": report.overview["average_valid_expense"],
                "share_pct": 100.0 if report.overview["total_valid_expense"] > 0 else 0.0,
            }
        ]
    )
    export_df = pd.concat([export_df, total_row], ignore_index=True)
    export_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    with json_out.open("w", encoding="utf-8") as fh:
        json.dump(report.to_json_payload(), fh, ensure_ascii=False, indent=2)

    return csv_out, json_out


def analyze_expenses(
    source: AnalyticsInput,
    config: Optional[AnalyticsConfig] = None,
    charts_dir: Optional[PathLike] = None,
    summary_csv_path: Optional[PathLike] = None,
    summary_json_path: Optional[PathLike] = None,
) -> AnalyticsReport:
    """Tüm 3. aşama harcama analizini çalıştırır; istenirse grafikleri ve özet dosyalarını kaydeder."""
    cfg = config or AnalyticsConfig()
    raw_df = load_receipt_results(source)
    cleaned_df, upper_threshold = clean_receipt_dataframe(raw_df, config=cfg)

    valid_df = cleaned_df[cleaned_df["is_valid_amount"]].copy()
    flagged_df = cleaned_df[~cleaned_df["is_valid_amount"]].copy()

    category_df = compute_category_summary(valid_df)
    daily_df = compute_daily_summary(valid_df)
    ocr_summary = compute_ocr_improvement_summary(cleaned_df)
    overview = compute_overview_metrics(cleaned_df, valid_df, upper_threshold)

    chart_paths: Dict[str, str] = {}
    if charts_dir is not None:
        out_charts = Path(charts_dir)
        out_charts.mkdir(parents=True, exist_ok=True)

        chart_specs = [
            ("category_spending", out_charts / "01_category_spending.png", build_category_chart(category_df)),
            ("daily_spending_trend", out_charts / "02_daily_spending_trend.png", build_daily_trend_chart(daily_df)),
            ("ocr_comparison", out_charts / "03_ocr_comparison.png", build_ocr_comparison_chart(cleaned_df, ocr_summary)),
        ]
        for key, path, fig in chart_specs:
            fig.savefig(path, dpi=cfg.chart_dpi, bbox_inches="tight")
            plt.close(fig)
            chart_paths[key] = str(path)

    report = AnalyticsReport(
        cleaned_df=cleaned_df,
        valid_df=valid_df,
        flagged_df=flagged_df,
        category_summary_df=category_df,
        daily_summary_df=daily_df,
        overview=overview,
        ocr_summary=ocr_summary,
        chart_paths=chart_paths,
    )

    if summary_csv_path is not None and summary_json_path is not None:
        save_expense_summary_files(report, summary_csv_path, summary_json_path)

    return report
