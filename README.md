# Fiş Görüntü Ön İşleme, OCR Okuma ve Alan Ayrıştırma (1. ve 2. Aşama)

Python, OpenCV ve EasyOCR kullanılarak geliştirilmiş modüler Türkçe fiş işleme projesi:
- **1. Aşama (Ön İşleme ve Temizleme):** Fiş fotoğraflarındaki gölge, eğiklik, düşük kontrast ve gürültüyü temizleyerek ara adım görsellerini ve yan yana karşılaştırma çıktısını üretir.
- **2. Aşama (OCR Okuma ve Alan Ayrıştırma):** Hem ham fiş görseli hem de 1. aşamada üretilen işlenmiş görsel üzerinde Türkçe (`tr`) OCR çalıştırır; tarih, toplam tutar, işletme adı ve kategori alanlarını kural tabanlı (`regex` + anahtar kelime skorlama) olarak ayrıştırıp `JSON` ve `CSV` formatında kaydeder.

## Proje Yapısı

```text
fis-okuyucu-analiz/
├── data/
│   └── samples/                # İşlenecek ham fiş görselleri
├── outputs/
│   ├── steps/                  # 1. aşama: her görsel için ara adımlar ve karşılaştırma çıktıları
│   ├── ocr_results.json        # 2. aşama: ham/işlenmiş OCR metinleri + ayrıştırılmış alanlar + özet
│   └── ocr_results.csv         # 2. aşama: Excel uyumlu (UTF-8 BOM) tablo çıktısı
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # 1. aşama: ön işleme ve Unicode-güvenli I/O fonksiyonları
│   ├── ocr_reader.py           # 2. aşama: EasyOCR (tr) tabanlı ham vs işlenmiş OCR okuyucu
│   └── parser.py               # 2. aşama: Türkçe fiş alanı ayrıştırıcı (regex + skorlama)
├── main.py                     # 1. ve 2. aşamayı çalıştıran ana betik
├── requirements.txt            # Python bağımlılıkları
└── README.md
```

## 1. Aşama: Ön İşleme Adımları (`src/preprocessing.py`)

1. **Gri Tonlama (`to_grayscale`)**: Görüntüyü tek kanallı gri tonlamaya çevirir.
2. **Gürültü Azaltma (`denoise_image`)**: `GaussianBlur` veya `medianBlur` ile sensör/kağıt gürültüsünü yumuşatır.
3. **Perspektif Düzeltme (`correct_perspective`)**: Canny kenar tespiti ve kontur yaklaşımı (`approxPolyDP`) ile 4 köşeli fiş sınırını arar. Güvenilir bir dörtgen bulunursa `cv2.warpPerspective` uygular; bulunamazsa hata vermeden orijinal kadrajla devam eder.
4. **Kontrast İyileştirme (`enhance_contrast_clahe`)**: `CLAHE` (Contrast Limited Adaptive Histogram Equalization) ile soluk yazıları ve gölgeli bölgeleri belirginleştirir.
5. **Uyarlamalı Eşikleme (`apply_adaptive_threshold`)**: `cv2.adaptiveThreshold` ile değişken ışık koşullarında metni arka plandan ayırır.
6. **Karşılaştırma Görseli (`create_comparison_image`)**: Ham görüntü ile temizlenmiş son görüntüyü yan yana birleştirir.

> **Türkçe Karakter ve Boşluk Desteği:** Windows ortamında OpenCV'nin `cv2.imread`/`cv2.imwrite` fonksiyonları Unicode dosya yollarında sorun çıkarabildiği için okuma/yazma işlemleri `numpy.fromfile` + `cv2.imdecode` ve `cv2.imencode` + `tofile` tabanlı `read_image_unicode` / `save_image_unicode` fonksiyonlarıyla yapılır.

## 2. Aşama: OCR Okuma ve Türkçe Fiş Ayrıştırma

### OCR Okuyucu (`src/ocr_reader.py`)
- Varsayılan OCR motoru olarak harici sistem kurulumu gerektirmeyen ve doğrudan Türkçe (`tr`) desteği sunan **EasyOCR** (`easyocr>=1.7.0`) seçilmiştir.
- Her fiş için hem ham görsel (`data/samples/<dosya>`) hem de 1. aşamada üretilen temizlenmiş/eşiklenmiş görsel (`outputs/steps/<dosya_adi>/05_threshold.png`) okunur.
- Tespit edilen kutucuklar dikey koordinatlarına göre görsel satırlara gruplanır; her fiş için ham OCR metni, işlenmiş OCR metni, karakter/satır sayısı farkı (`işlenmiş - ham`), ortalama güven skoru ve okuma süresi döndürülür.
- CUDA destekli GPU varsa otomatik kullanır, yoksa CPU üzerinde güvenli şekilde çalışır.

### Kural Tabanlı Ayrıştırıcı (`src/parser.py`)
- **`date`**: `gg.aa.yyyy`, `gg/aa/yyyy`, `gg-aa-yyyy` biçimindeki geçerli tarihleri yakalar ve `gg.aa.yyyy` formatına normalize eder (`TARİH` / `FATURA TARİHİ` satırlarına öncelik verir).
- **`total_amount`**: `GENEL TOPLAM`, `TOPLAM TUTAR`, `TOPLAM`, `TOP`, `KDV DAHİL`, `KART`, `KREDİ`, `NAKİT`, `TUTAR` anahtar kelimelerini skorlayarak ondalıklı/virgüllü tutarları (`*604,15`, `112.25`, `1.245,50`) çıkarır; `TOPKDV`, `PARA ÜSTÜ`, `İNDİRİM`, `İSKONTO`, `MAXIPUAN` gibi yanıltıcı satırları eler. Anahtar kelime eşleşmezse en mantıklı tutar adayını seçer.
- **`merchant` ve `category`**: Bilinen marka sözlüğü ve üst başlık satırı analiziyle işletme adını tahmin eder; fişi `market`, `yemek_kafe`, `akaryakit`, `kirtasiye_ofis` veya `diger` kategorisine atar.
- **`source_used` ve `confidence_note`**: Ham (`raw`) ve işlenmiş (`processed`) OCR metinlerini ayrı ayrı ayrıştırıp daha yüksek kalite/tamlık skoruna sahip kaynağı seçer ve eksik/belirsiz alan notunu üretir.

## Kurulum

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> **Kurulum / İlk Çalıştırma Notu (EasyOCR):**
> - EasyOCR, harici Tesseract kurulumu veya `PATH` ayarı gerektirmez; `pip install -r requirements.txt` ile `torch` ve `easyocr` paketleri doğrudan kurulur.
> - **İlk çalıştırmada** EasyOCR Türkçe (`latin_g2`) ve metin algılama (`craft`) modellerini otomatik olarak (~80–100 MB) kullanıcı dizinine indirir; bu nedenle yalnızca ilk seferde internet bağlantısı gerekir. Sonraki çalıştırmalar tamamen çevrimdışı çalışır.
> - GPU yoksa işlem CPU üzerinde yürütülür; varsayılan `--ocr-max-dim 1600` ölçeklemesi hız ve doğruluk dengesini korur.

## Kullanım

1. Fiş görsellerini (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`) `data/samples/` klasörüne koyun.
2. Tüm hattı (1. aşama ön işleme + 2. aşama OCR ve ayrıştırma) çalıştırın:

```bash
python main.py
```

3. Üretilen çıktılar:
   - `outputs/steps/<dosya_adi>/`: `01_grayscale.png`–`05_threshold.png` ve `06_comparison.png`
   - `outputs/ocr_results.json`: Tüm fişler için ham/işlenmiş OCR metinleri, ayrıştırılmış alanlar ve genel özet
   - `outputs/ocr_results.csv`: Excel ve veri analizi araçlarıyla doğrudan açılabilen UTF-8 (BOM) özet tablo
   - Konsol ekranında tüm fişler için hizalı özet tablo ve başarı istatistikleri

### Sık Kullanılan Komut Satırı Seçenekleri

```bash
# Yalnızca 2. aşamayı çalıştır (mevcut outputs/steps/ görsellerini yeniden kullanarak):
python main.py --skip-preprocessing

# Yalnızca 1. aşamayı (ön işleme) çalıştır:
python main.py --skip-ocr

# Ön işleme ve OCR parametrelerini özelleştir:
python main.py --denoise-method median --block-size 25 --c-value 12 --ocr-max-dim 1600 --cpu-only
```

Tüm seçenekler için `python main.py --help` komutunu çalıştırabilirsiniz.
