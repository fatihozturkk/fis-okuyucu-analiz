# Fiş Görüntü Ön İşleme ve Temizleme (1. Aşama)

Python ve OpenCV kullanılarak geliştirilmiş modüler fiş görüntüsü ön işleme projesi. OCR (optik karakter tanıma) öncesinde fiş fotoğraflarındaki gölge, eğiklik, düşük kontrast ve gürültüyü temizleyerek okunabilir ikili (siyah-beyaz) görüntüler üretir.

## Proje Yapısı

```text
fis-okuyucu-analiz/
├── data/
│   └── samples/           # İşlenecek ham fiş görselleri
├── outputs/
│   └── steps/             # Her görsel için ara adımlar ve karşılaştırma çıktıları
├── src/
│   ├── __init__.py
│   └── preprocessing.py   # Modüler ön işleme ve Unicode-güvenli I/O fonksiyonları
├── main.py                # Toplu işleme betiği
├── requirements.txt       # Python bağımlılıkları
└── README.md
```

## Ön İşleme Adımları (`src/preprocessing.py`)

1. **Gri Tonlama (`to_grayscale`)**: Görüntüyü tek kanallı gri tonlamaya çevirir.
2. **Gürültü Azaltma (`denoise_image`)**: `GaussianBlur` veya `medianBlur` ile sensör/kağıt gürültüsünü yumuşatır.
3. **Perspektif Düzeltme (`correct_perspective`)**: Canny kenar tespiti ve kontur yaklaşımı (`approxPolyDP`) ile 4 köşeli fiş sınırını arar. Güvenilir bir dörtgen bulunursa `cv2.warpPerspective` uygular; bulunamazsa hata vermeden orijinal kadrajla devam eder.
4. **Kontrast İyileştirme (`enhance_contrast_clahe`)**: `CLAHE` (Contrast Limited Adaptive Histogram Equalization) ile soluk yazıları ve gölgeli bölgeleri belirginleştirir.
5. **Uyarlamalı Eşikleme (`apply_adaptive_threshold`)**: `cv2.adaptiveThreshold` ile değişken ışık koşullarında metni arka plandan ayırır.
6. **Karşılaştırma Görseli (`create_comparison_image`)**: Ham görüntü ile temizlenmiş son görüntüyü yan yana birleştirir.

> **Türkçe Karakter ve Boşluk Desteği:** Windows ortamında OpenCV'nin `cv2.imread`/`cv2.imwrite` fonksiyonları Unicode dosya yollarında sorun çıkarabildiği için okuma/yazma işlemleri `numpy.fromfile` + `cv2.imdecode` ve `cv2.imencode` + `tofile` tabanlı `read_image_unicode` / `save_image_unicode` fonksiyonlarıyla yapılır.

## Kurulum

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Kullanım

1. İşlemek istediğiniz fiş görsellerini (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`) `data/samples/` klasörüne koyun. Dosya adlarında Türkçe karakter veya boşluk bulunabilir (ör. `market fişi 01.jpg`).
2. Ana betiği çalıştırın:

```bash
python main.py
```

3. Çıktılar `outputs/steps/<dosya_adi>/` klasöründe oluşturulur:
   - `01_grayscale.png`
   - `02_denoised.png`
   - `03_perspective.png`
   - `04_clahe.png`
   - `05_threshold.png`
   - `06_comparison.png` (Ham görüntü ve temizlenmiş görüntü yan yana)

### İsteğe Bağlı Komut Satırı Parametreleri

```bash
python main.py \
  --denoise-method median \
  --kernel-size 5 \
  --clahe-clip 3.0 \
  --block-size 25 \
  --c-value 12
```

Perspektif düzeltmeyi kapatmak için `--no-perspective` bayrağı kullanılabilir. Tüm parametreler için `python main.py --help` komutunu çalıştırabilirsiniz.
