# Fiş Okuyucu ve Harcama Analizi (1–3. Aşama Final Sürümü)

Gerçek dünyadan toplanmış Türkçe alışveriş fişlerini uçtan uca işleyen modüler görüntü işleme, OCR, kural tabanlı alan ayrıştırma, harcama analizi ve interaktif sunum/demo projesi.

## Proje Amacı

Telefon kamerasıyla farklı ışık, gölge, perspektif ve kağıt kalitesi altında çekilmiş Türkçe fiş fotoğraflarından:
1. Görüntü kalitesini iyileştirmek ve her ön işleme adımını görselleştirmek (**OpenCV**),
2. Hem ham hem de işlenmiş görüntüler üzerinde Türkçe (`tr`) **OCR** çalıştırarak ön işlemenin okuma başarısına etkisini ölçmek (**EasyOCR**),
3. Tarih, toplam tutar, işletme adı ve harcama kategorisi alanlarını otomatik çıkarmak (**Regex + Anahtar Kelime Skorlama**),
4. Eksik veya hatalı/aykırı tutarları güvenli biçimde ayırarak kategori ve tarih bazlı harcama raporları, PNG grafikler ve canlı düzeltme destekli bir **Streamlit** demo arayüzü sunmak.

## 3 Commit'lik Geliştirme Süreci

| Aşama | Commit / Kapsam | Öne Çıkan Çıktılar |
| :--- | :--- | :--- |
| **1. Aşama** | `feat(preprocessing)` (`2429f28`) — Fiş Görüntü Ön İşleme ve Temizleme | `src/preprocessing.py`, `data/samples/` (28 fiş), `outputs/steps/` (ara adımlar + `06_comparison.png`), Unicode-güvenli I/O |
| **2. Aşama** | `feat(ocr)` (`733a6a8`) — Türkçe EasyOCR Okuma ve Fiş Alanı Ayrıştırma | `src/ocr_reader.py`, `src/parser.py`, `outputs/ocr_results.json`, `outputs/ocr_results.csv`, ham vs. işlenmiş kaynak seçimi |
| **3. Aşama** | `feat(analytics)` (Final Commit) — Harcama Analizi, Grafikler ve Streamlit Demo | `src/analytics.py`, `app.py`, `outputs/expense_summary.csv`, `outputs/expense_summary.json`, `outputs/charts/*.png` |

## Sistem Mimarisi ve Klasör Yapısı

```text
Ham Fiş Görselleri (data/samples/)
        │
        ▼  [1. Aşama: src/preprocessing.py]
  Gri Tonlama → Gürültü Azaltma → Perspektif Düzeltme (güvenli fallback) → CLAHE → Adaptive Threshold
        │                                                       │
        ▼  (outputs/steps/<dosya>/05_threshold.png)             ▼  (06_comparison.png)
        └───────────────┬───────────────────────────────────────┘
                        ▼  [2. Aşama: src/ocr_reader.py + src/parser.py]
            EasyOCR (tr): Ham vs. İşlenmiş Karşılaştırma → Regex + Skorlama ile Alan Çıkarımı
                        │  (outputs/ocr_results.json & outputs/ocr_results.csv)
                        ▼  [3. Aşama: src/analytics.py + app.py]
            Veri Temizleme & Aykırı Değer Filtresi → Özet Raporlar + PNG Grafikler + Streamlit Demo
```

```text
fis-okuyucu-analiz/
├── data/
│   └── samples/                    # 28 adet gerçek Türkçe fiş görseli
├── outputs/
│   ├── steps/                      # 1. aşama ara adım görselleri (01..05) ve 06_comparison.png
│   ├── charts/                     # 3. aşama PNG grafikler
│   │   ├── 01_category_spending.png
│   │   ├── 02_daily_spending_trend.png
│   │   └── 03_ocr_comparison.png
│   ├── ocr_results.json            # 2. aşama detaylı ham/işlenmiş OCR metinleri + alanlar
│   ├── ocr_results.csv             # 2. aşama Excel uyumlu (UTF-8 BOM) tablo
│   ├── expense_summary.json        # 3. aşama detaylı harcama, OCR ve aykırı kayıt raporu
│   └── expense_summary.csv         # 3. aşama kategori bazlı özet tablo
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # 1. aşama: OpenCV ön işleme + Unicode-güvenli okuma/yazma
│   ├── ocr_reader.py               # 2. aşama: EasyOCR (tr) ham vs. işlenmiş okuyucu
│   ├── parser.py                   # 2. aşama: Türkçe fiş alanı ayrıştırıcı
│   └── analytics.py                # 3. aşama: temizleme, aykırı değer analizi ve grafik üretimi
├── main.py                         # 1., 2. ve 3. aşamaları uçtan uca çalıştıran CLI betiği
├── app.py                          # İnteraktif Streamlit sunum/demo ve manuel düzeltme arayüzü
├── requirements.txt                # Python bağımlılıkları
└── README.md
```

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **EasyOCR Kurulum / İlk Çalıştırma Notu:**
> - Harici Tesseract kurulumu veya sistem `PATH` ayarı gerektirmez; `pip install -r requirements.txt` ile tüm bağımlılıklar kurulur.
> - **İlk çalıştırmada** EasyOCR Türkçe (`latin_g2`) ve metin algılama (`craft`) modellerini (~80–100 MB) kullanıcı dizinine otomatik indirir; sonraki çalıştırmalar çevrimdışı çalışır.
> - CUDA destekli GPU varsa otomatik kullanılır, yoksa CPU üzerinde güvenli biçimde çalışır.

## Çalıştırma Komutları

### 1) Uçtan Uca Komut Satırı Hattı (`main.py`)

```powershell
# 1. Aşama (Ön İşleme) + 2. Aşama (OCR & Ayrıştırma) + 3. Aşama (Analiz & Grafikler):
python main.py
```

İstenen aşamaları bağımsız çalıştırmak için:

```powershell
# Sadece 3. aşamayı (analiz, özet CSV/JSON ve grafikleri) mevcut OCR çıktısından üret:
python main.py --skip-preprocessing --skip-ocr

# Sadece 2. ve 3. aşamaları mevcut outputs/steps/ görselleriyle çalıştır:
python main.py --skip-preprocessing

# Sadece 1. aşama (ön işleme) çalıştır:
python main.py --skip-ocr --skip-analytics
```

Tüm parametreler için `python main.py --help` kullanılabilir.

### 2) İnteraktif Demo ve Sunum Arayüzü (`app.py`)

```powershell
# Önerilen (aktif Python ortamındaki Streamlit'i çalıştırır):
python -m streamlit run app.py

# Alternatif (PATH üzerindeki streamlit ile):
streamlit run app.py
```

Arayüz tek ekranda şunları sunar:
- Seçilen fişin **ham görseli**, **temizlenmiş/eşiklenmiş görseli** ve **yan yana karşılaştırması** (`06_comparison.png`),
- Çıkarılan alanlar (`tarih`, `tutar`, `işletme`, `kategori`, seçilen OCR kaynağı ve güven notu),
- **Anlık manuel düzeltme formu** (tutar, tarih, işletme veya kategori düzeltildiğinde üstteki KPI kartları, aykırı kayıt listesi ve tüm harcama grafikleri anında yeniden hesaplanır),
- Güncel özeti ve grafikleri doğrudan `outputs/` altına dışa aktarma veya değişiklikleri sıfırlama butonları.

## 28 Fiş Üzerindeki Test Sonuçları

### 1. Aşama (Ön İşleme)
- **İşlenen Fiş:** `28/28` (hatasız; 1 fişte 4 köşeli konveks fiş konturu algılanıp `warpPerspective` uygulandı, kalan 27 fişte güvenli fallback ile orijinal kadraj korundu).

### 2. Aşama (EasyOCR `tr` + Kural Tabanlı Ayrıştırma)
- **Alan Yakalama:** Tarih `21/28` (%75.0), Toplam Tutar `26/28` (%92.9), İşletme `26/28` (%92.9)
- **Seçilen En Temiz Kaynak:** `raw = 19` fiş (%67.9), `processed = 9` fiş (%32.1)
- **Karakter Değişimi:** 28 fişin `12`'sinde ön işleme sonrası okunan karakter sayısı arttı; ortalama karakter sayısı `Ham = 685.1` vs `İşlenmiş = 628.6` (`-56.6` krk), ortalama güven skoru `Ham = %59.6` vs `İşlenmiş = %54.9`.
- **Çalışma Süresi (CPU, 56 OCR okuması):** Toplam `286.92s` (ortalama `10.25s/fiş`).

### 3. Aşama (Harcama Analizi ve Aykırı Değer Temizleme)
- **Geçerli Fiş Sayısı:** `25 / 28` (geçerli tarihli ve tutarlı fiş: `20`)
- **Toplam Geçerli Harcama:** `5,838.60 TL` (Ortalama: `233.54 TL` | Medyan: `112.25 TL` | Min–Maks: `5.35 – 1,258.69 TL`)
- **Otomatik Ayrılan Kayıtlar (`3` fiş):**
  - `2` eksik tutar (`IMG-20240712-WA0024.jpg`, `IMG-20240712-WA0025.jpg` — okunamayan/bozuk çekimler)
  - `1` aykırı tutar (`IMG_20240619_174133.jpg` — `*200,00` tutarının ham OCR'da `8200.00 TL` okunması IQR üst eşiği `1,299.30 TL` ile yakalanarak toplamı bozması engellendi)

| Kategori | Geçerli Fiş | Toplam Harcama (TL) | Ortalama (TL) | Pay (%) |
| :--- | :---: | :---: | :---: | :---: |
| Diğer | 8 | 3,123.93 | 390.49 | %53.50 |
| Market | 15 | 2,194.67 | 146.31 | %37.59 |
| Yemek & Kafe | 2 | 520.00 | 260.00 | %8.91 |
| Akaryakıt | 0 | 0.00 | 0.00 | %0.00 |
| Kırtasiye & Ofis | 0 | 0.00 | 0.00 | %0.00 |
| **Genel Toplam** | **25** | **5,838.60** | **233.54** | **%100.00** |

## Projenin Sınırlılıkları ve Geliştirme Önerileri

1. **Bozuk, Soluk veya Çok Düşük Çözünürlüklü Fişler:** Çok bulanık, katlı veya yoğun parlamalı fişlerde (`IMG-20240712-WA0024.jpg`, `IMG-20240712-WA0025.jpg`) OCR çıktısı anlamsız sembollere dönüşebilir. Sistem bu durumlarda çökmeden `None` ile devam eder ve kaydı kullanıcı incelemesi için işaretler.
2. **Perspektif Düzeltme (Fallback) Davranışı:** Fiş ile arka plan (açık renkli masa/örtü) arasında güçlü kontrast olmadığında 4 köşeli dış kontur yakalanamayabilir (`1/28` fişte doğrudan warp uygulandı). Bu durumlarda hatalı kırpmayı önlemek için güvenli şekilde orijinal kadraj korunur; ileride belge segmentasyonu (ör. U-Net/HED) ile geliştirilebilir.
3. **Eşikleme (Adaptive Threshold) ve İnce Termal Yazılar:** Bazı soluk veya dokulu arka planlı fişlerde ikili eşikleme arka plan gürültüsü üreterek karakter sayısını düşürebilir. Bu nedenle 2. aşamada hem ham hem işlenmiş görüntü birlikte okunup daha yüksek kaliteli çıktı otomatik seçilir (`19 raw` / `9 processed`).
4. **OCR Rakam Kaymaları ve Aykırı Tutarlar:** Termal fişlerdeki `*` simgesi zaman zaman `8` olarak okunabilir (`*200,00` → `8200.00`, `*604,15` → `804.15`). 3. aşamadaki IQR tabanlı aykırı değer filtresi büyük sapmaları otomatik yakalar; küçük kaymalar ise `app.py` arayüzünden tek tıkla manuel düzeltilebilir.
5. **CPU Çalışma Süresi:** GPU bulunmayan makinelerde EasyOCR 28 fiş (56 görüntü) için yaklaşık 4–5 dakika sürer; üretim veya yoğun kullanım için CUDA GPU veya ONNX tabanlı hafif OCR motorları tercih edilebilir.
