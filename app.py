"""Fiş Okuyucu ve Harcama Analizi — İnteraktif Demo Arayüzü (3. Aşama).

Çalıştırma komutu:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import (
    CATEGORY_LABELS,
    CATEGORY_ORDER,
    AnalyticsConfig,
    analyze_expenses,
    build_category_chart,
    build_daily_trend_chart,
    build_ocr_comparison_chart,
    load_receipt_results,
)
from src.preprocessing import read_image_unicode

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
STEPS_DIR = PROJECT_ROOT / "outputs" / "steps"
OCR_JSON_PATH = PROJECT_ROOT / "outputs" / "ocr_results.json"
OCR_CSV_PATH = PROJECT_ROOT / "outputs" / "ocr_results.csv"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
SUMMARY_CSV_PATH = PROJECT_ROOT / "outputs" / "expense_summary.csv"
SUMMARY_JSON_PATH = PROJECT_ROOT / "outputs" / "expense_summary.json"


def _load_rgb_image(path: Path) -> Optional[np.ndarray]:
    """Türkçe karakter içeren dosya yollarından görüntüyü RGB biçiminde güvenli okur."""
    if not path.is_file():
        return None
    try:
        img = read_image_unicode(path)
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


def _resolve_receipt_images(row: pd.Series) -> Dict[str, Optional[Path]]:
    """Seçili fiş için ham, temizlenmiş (eşiklenmiş) ve karşılaştırma görsel yollarını bulur."""
    filename = str(row.get("filename", ""))
    raw_path_str = row.get("raw_path")
    proc_path_str = row.get("processed_path")

    raw_path = Path(raw_path_str) if isinstance(raw_path_str, str) and raw_path_str else DATA_SAMPLES_DIR / filename
    if not raw_path.is_file():
        fallback_raw = DATA_SAMPLES_DIR / filename
        raw_path = fallback_raw if fallback_raw.is_file() else raw_path

    if isinstance(proc_path_str, str) and proc_path_str and Path(proc_path_str).is_file():
        threshold_path = Path(proc_path_str)
        step_folder = threshold_path.parent
    else:
        stem = Path(filename).stem
        step_folder = STEPS_DIR / stem
        threshold_path = step_folder / "05_threshold.png"

    comparison_path = step_folder / "06_comparison.png"

    return {
        "raw": raw_path if raw_path.is_file() else None,
        "threshold": threshold_path if threshold_path.is_file() else None,
        "comparison": comparison_path if comparison_path.is_file() else None,
    }


def _load_initial_dataframe() -> Optional[pd.DataFrame]:
    """2. aşama OCR sonuçlarını (önce JSON, yoksa CSV) yükler."""
    if OCR_JSON_PATH.is_file():
        return load_receipt_results(OCR_JSON_PATH)
    if OCR_CSV_PATH.is_file():
        return load_receipt_results(OCR_CSV_PATH)
    return None


def _status_badge(status: str, amount: Optional[float]) -> str:
    """Seçim listesinde fiş durumunu gösteren kısa etiket üretir."""
    if status == "valid" and amount is not None and not pd.isna(amount):
        return f"✅ {amount:.2f} ₺"
    if status == "outlier" and amount is not None and not pd.isna(amount):
        return f"⚠️ Aykırı ({amount:.2f} ₺)"
    if status == "invalid" and amount is not None and not pd.isna(amount):
        return f"⚠️ Geçersiz ({amount:.2f} ₺)"
    return "❌ Tutar Eksik"


def main() -> None:
    """Streamlit uygulamasının ana akışı."""
    st.set_page_config(
        page_title="Fiş Okuyucu ve Harcama Analizi",
        page_icon="🧾",
        layout="wide",
    )

    st.title("🧾 Fiş Okuyucu ve Harcama Analizi (1–3. Aşama Demo)")
    st.caption(
        "OpenCV ön işleme, EasyOCR (tr) okuma, kural tabanlı ayrıştırma ve canlı harcama analizi ekranı"
    )

    if "receipts_df" not in st.session_state:
        initial_df = _load_initial_dataframe()
        if initial_df is None or initial_df.empty:
            st.error(
                "2. aşama sonuç dosyası (`outputs/ocr_results.json` veya `outputs/ocr_results.csv`) bulunamadı. "
                "Önce terminalde `python main.py` komutunu çalıştırın."
            )
            st.stop()
        st.session_state["receipts_df"] = initial_df.copy()
        st.session_state["original_df"] = initial_df.copy()
        st.session_state["manual_edit_count"] = 0

    # --- Kenar Çubuğu: Ayarlar ve Fiş Seçimi ---
    st.sidebar.header("⚙️ Analiz & Fiş Seçimi")
    use_iqr = st.sidebar.checkbox("Aykırı tutar (IQR) filtresi aktif", value=True)
    max_valid_amt = st.sidebar.number_input(
        "Azami geçerli fiş tutarı (₺)",
        min_value=100.0,
        max_value=50000.0,
        value=5000.0,
        step=250.0,
    )

    analytics_cfg = AnalyticsConfig(
        max_valid_amount=float(max_valid_amt),
        use_iqr_outlier_filter=bool(use_iqr),
    )

    # Canlı analiz raporu (manuel düzeltmeler anında buraya yansır)
    live_report = analyze_expenses(
        source=st.session_state["receipts_df"],
        config=analytics_cfg,
    )
    cleaned_df = live_report.cleaned_df
    overview = live_report.overview
    ocr_summary = live_report.ocr_summary

    only_flagged = st.sidebar.checkbox("Sadece eksik/aykırı fişleri listele", value=False)
    if only_flagged:
        selectable_indices = cleaned_df.index[~cleaned_df["is_valid_amount"]].tolist()
        if not selectable_indices:
            st.sidebar.success("Eksik veya aykırı tutarlı fiş kalmadı!")
            selectable_indices = cleaned_df.index.tolist()
    else:
        selectable_indices = cleaned_df.index.tolist()

    selected_idx = st.sidebar.selectbox(
        "İncelenecek Fişi Seçin",
        options=selectable_indices,
        format_func=lambda idx: (
            f"{cleaned_df.loc[idx, 'filename']}  —  "
            f"{_status_badge(str(cleaned_df.loc[idx, 'amount_status']), cleaned_df.loc[idx, 'total_amount_num'])}"
        ),
    )

    st.sidebar.divider()
    if st.session_state.get("manual_edit_count", 0) > 0:
        st.sidebar.info(f"Yapılan manuel düzeltme sayısı: {st.session_state['manual_edit_count']}")

    col_sb1, col_sb2 = st.sidebar.columns(2)
    with col_sb1:
        if st.button("💾 Özeti Kaydet", width="stretch"):
            analyze_expenses(
                source=st.session_state["receipts_df"],
                config=analytics_cfg,
                charts_dir=CHARTS_DIR,
                summary_csv_path=SUMMARY_CSV_PATH,
                summary_json_path=SUMMARY_JSON_PATH,
            )
            st.sidebar.success("`expense_summary` ve grafikler güncellendi.")
    with col_sb2:
        if st.button("↩️ Sıfırla", width="stretch"):
            st.session_state["receipts_df"] = st.session_state["original_df"].copy()
            st.session_state["manual_edit_count"] = 0
            st.rerun()

    # --- Bölüm 1: Canlı Harcama Özeti KPI Kartları ---
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Toplam Geçerli Harcama", f"{overview['total_valid_expense']:,.2f} ₺")
    k2.metric(
        "Geçerli Fiş Sayısı",
        f"{overview['valid_receipt_count']} / {overview['total_receipts']}",
    )
    k3.metric("Ortalama Fiş Tutarı", f"{overview['average_valid_expense']:,.2f} ₺")
    k4.metric(
        "Eksik / Aykırı Tutar",
        f"{overview['missing_amount_count']} eksik | {overview['outlier_amount_count']} aykırı",
    )
    k5.metric(
        "OCR Kaynak Seçimi",
        f"Ham: {ocr_summary['raw_selected_count']} | İşl: {ocr_summary['processed_selected_count']}",
    )

    st.divider()

    # --- Bölüm 2: Seçili Fiş İnceleme + Manuel Düzeltme ---
    row = cleaned_df.loc[selected_idx]
    st.subheader(f"🔍 Seçili Fiş: `{row['filename']}`")

    if row["amount_status"] != "valid":
        st.warning(f"Veri Kalitesi Uyarısı: {row['anomaly_reason']}")

    img_col, edit_col = st.columns([1.65, 1.0], gap="large")

    with img_col:
        img_paths = _resolve_receipt_images(row)
        view_mode = st.radio(
            "Görsel Görünümü",
            options=[
                "Ham & Temizlenmiş Yan Yana (Ayrı)",
                "1. Aşama Karşılaştırma Görseli (06_comparison.png)",
            ],
            horizontal=True,
        )

        if view_mode == "Ham & Temizlenmiş Yan Yana (Ayrı)":
            ic1, ic2 = st.columns(2)
            with ic1:
                raw_rgb = _load_rgb_image(img_paths["raw"]) if img_paths["raw"] else None
                if raw_rgb is not None:
                    st.image(raw_rgb, caption="Ham Fiş Görseli (data/samples)", width="stretch")
                else:
                    st.info("Ham görsel bulunamadı.")
            with ic2:
                thr_rgb = _load_rgb_image(img_paths["threshold"]) if img_paths["threshold"] else None
                if thr_rgb is not None:
                    st.image(
                        thr_rgb,
                        caption="Temizlenmiş / Eşiklenmiş (05_threshold.png)",
                        width="stretch",
                    )
                else:
                    st.info("Eşiklenmiş görsel bulunamadı.")
        else:
            comp_rgb = _load_rgb_image(img_paths["comparison"]) if img_paths["comparison"] else None
            if comp_rgb is not None:
                st.image(
                    comp_rgb,
                    caption="1. Aşama Yan Yana Karşılaştırma (06_comparison.png)",
                    width="stretch",
                )
            else:
                st.info("Karşılaştırma görseli bulunamadı.")

    with edit_col:
        st.markdown("#### 📋 Çıkarılan Alanlar & Manuel Düzeltme")
        st.caption(
            f"**Seçilen OCR Kaynağı:** `{row['source_used']}` | "
            f"**Karakter Farkı:** `{int(row['char_diff']):+d}` | "
            f"**Süre:** `{float(row['total_ocr_sec']):.2f}s`"
        )
        if row.get("confidence_note"):
            st.info(str(row["confidence_note"]))

        current_date_val = str(row["date_clean"]) if pd.notna(row["date_clean"]) and row["date_clean"] else ""
        current_amt_val = (
            f"{float(row['total_amount_num']):.2f}" if pd.notna(row["total_amount_num"]) else ""
        )
        current_merchant_val = (
            str(row["merchant_clean"]) if pd.notna(row["merchant_clean"]) and row["merchant_clean"] else ""
        )
        current_cat_val = str(row["category"]) if str(row["category"]) in CATEGORY_ORDER else "diger"

        with st.form(key=f"edit_form_{selected_idx}"):
            new_date = st.text_input(
                "Tarih (gg.aa.yyyy)",
                value=current_date_val,
                placeholder="Örn: 18.06.2024",
            )
            new_amount_str = st.text_input(
                "Toplam Tutar (₺)",
                value=current_amt_val,
                placeholder="Örn: 200.00 (boş bırakılırsa None)",
            )
            new_merchant = st.text_input(
                "İşletme Adı",
                value=current_merchant_val,
                placeholder="Örn: Sultan Peynircilik",
            )
            new_category = st.selectbox(
                "Kategori",
                options=list(CATEGORY_ORDER),
                index=list(CATEGORY_ORDER).index(current_cat_val),
                format_func=lambda c: f"{CATEGORY_LABELS[c]} ({c})",
            )
            submitted = st.form_submit_button(
                "✅ Değişiklikleri Uygula ve Özeti Anlık Güncelle",
                width="stretch",
            )

        if submitted:
            cleaned_amt_input = new_amount_str.replace(",", ".").strip()
            parsed_amt: Optional[float] = None
            amt_error = False
            if cleaned_amt_input:
                try:
                    parsed_amt = round(float(cleaned_amt_input), 2)
                except ValueError:
                    amt_error = True
                    st.error("Geçersiz tutar formatı. Lütfen sayısal bir değer girin (örn. 145.50).")

            if not amt_error:
                df_edit = st.session_state["receipts_df"].copy()
                df_edit.at[selected_idx, "date"] = new_date.strip() if new_date.strip() else None
                df_edit.at[selected_idx, "total_amount"] = parsed_amt
                df_edit.at[selected_idx, "merchant"] = (
                    new_merchant.strip() if new_merchant.strip() else None
                )
                df_edit.at[selected_idx, "category"] = new_category
                df_edit.at[selected_idx, "confidence_note"] = (
                    "Kullanıcı tarafından arayüzde manuel olarak düzeltildi."
                )
                st.session_state["receipts_df"] = df_edit
                st.session_state["manual_edit_count"] = st.session_state.get("manual_edit_count", 0) + 1
                st.rerun()

        with st.expander("📄 Seçili Fiş Ham ve İşlenmiş OCR Metinleri"):
            oc1, oc2 = st.columns(2)
            with oc1:
                st.markdown(f"**Ham OCR ({int(row['raw_char_count'])} krk)**")
                st.text_area(
                    "Ham metin",
                    value=str(row.get("raw_ocr_text", "") or ""),
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                )
            with oc2:
                st.markdown(f"**İşlenmiş OCR ({int(row['processed_char_count'])} krk)**")
                st.text_area(
                    "İşlenmiş metin",
                    value=str(row.get("processed_ocr_text", "") or ""),
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                )

    st.divider()

    # --- Bölüm 3: Canlı Harcama ve OCR Analiz Grafikleri ---
    st.subheader("📊 Canlı Harcama ve OCR Analiz Grafikleri")
    st.caption("Yukarıdaki formda yapılan manuel düzeltmeler aşağıdaki tüm grafikleri anlık olarak günceller.")

    fig_cat = build_category_chart(live_report.category_summary_df)
    st.pyplot(fig_cat, width="stretch")
    plt.close(fig_cat)

    c_chart1, c_chart2 = st.columns(2, gap="medium")
    with c_chart1:
        fig_daily = build_daily_trend_chart(live_report.daily_summary_df)
        st.pyplot(fig_daily, width="stretch")
        plt.close(fig_daily)
    with c_chart2:
        fig_ocr = build_ocr_comparison_chart(cleaned_df, ocr_summary)
        st.pyplot(fig_ocr, width="stretch")
        plt.close(fig_ocr)

    st.divider()

    # --- Bölüm 4: Kategori Özeti ve Eksik/Aykırı Kayıtlar ---
    t_col1, t_col2 = st.columns([1.0, 1.35], gap="large")
    with t_col1:
        st.markdown("#### 🏷️ Kategori Bazlı Özet Tablo")
        display_cat = live_report.category_summary_df.rename(
            columns={
                "category_label": "Kategori",
                "receipt_count": "Fiş",
                "total_amount": "Toplam (₺)",
                "avg_amount": "Ortalama (₺)",
                "share_pct": "Pay (%)",
            }
        )[["Kategori", "Fiş", "Toplam (₺)", "Ortalama (₺)", "Pay (%)"]]
        st.dataframe(display_cat, width="stretch", hide_index=True)

    with t_col2:
        st.markdown("#### ⚠️ Aykırı veya Eksik Tutarlı Kayıtlar")
        if live_report.flagged_df.empty:
            st.success("Tüm fişler geçerli tutar aralığında!")
        else:
            flagged_view = live_report.flagged_df[
                ["filename", "date_clean", "total_amount_num", "category", "amount_status", "anomaly_reason"]
            ].rename(
                columns={
                    "filename": "Dosya",
                    "date_clean": "Tarih",
                    "total_amount_num": "Tutar (₺)",
                    "category": "Kategori",
                    "amount_status": "Durum",
                    "anomaly_reason": "Açıklama",
                }
            )
            st.dataframe(flagged_view, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
