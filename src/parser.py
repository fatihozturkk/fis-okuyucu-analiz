"""Türkçe fiş OCR metinlerinden kural tabanlı alan ayrıştırma modülü (2. Aşama).

Regex ve anahtar kelime skorlaması kullanarak aşağıdaki alanları çıkarır:
  - `date` (`gg.aa.yyyy` formatına normalize edilmiş tarih)
  - `total_amount` (`float` veya `None`)
  - `merchant` (işletme adı tahmini)
  - `category` (`market`, `yemek_kafe`, `akaryakit`, `kirtasiye_ofis`, `diger`)
  - `source_used` (`raw` veya `processed`)
  - `confidence_note` (hangi kaynaktan daha temiz veri yakalandığı ve eksik/belirsiz alan notu)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Literal, Optional, Sequence, Tuple

SourceType = Literal["raw", "processed"]
CategoryType = Literal["market", "yemek_kafe", "akaryakit", "kirtasiye_ofis", "diger"]

_TR_FOLD_TABLE = str.maketrans(
    {
        "ç": "c",
        "Ç": "C",
        "ğ": "g",
        "Ğ": "G",
        "ı": "i",
        "İ": "I",
        "ö": "o",
        "Ö": "O",
        "ş": "s",
        "Ş": "S",
        "ü": "u",
        "Ü": "U",
    }
)


def normalize_tr_upper(text: str) -> str:
    """Türkçe karakterleri ASCII karşılıklarına katlayarak büyük harfe çevirir."""
    if not text:
        return ""
    folded = text.translate(_TR_FOLD_TABLE)
    return " ".join(folded.upper().split())


@dataclass
class _SingleParseResult:
    """Tek bir OCR metninden elde edilen ayrıştırma sonucu ve iç skorları."""

    date: Optional[str]
    date_from_keyword: bool
    total_amount: Optional[float]
    amount_from_keyword: bool
    amount_score: float
    merchant: Optional[str]
    merchant_confident: bool
    category: CategoryType
    category_score: float
    quality_score: float


@dataclass
class ParsedReceipt:
    """Ham ve işlenmiş OCR çıktılarının karşılaştırılmasıyla seçilen nihai fiş verisi."""

    date: Optional[str]
    total_amount: Optional[float]
    merchant: Optional[str]
    category: CategoryType
    source_used: SourceType
    confidence_note: str

    def to_dict(self) -> Dict[str, object]:
        """Sonucu sözlük biçiminde döndürür."""
        return asdict(self)


# Bilinen Türkiye markaları / zincirleri: (norm_anahtar, gosterim_adi, kategori)
KNOWN_BRANDS: Sequence[Tuple[str, str, CategoryType]] = (
    # Market & Süpermarket
    ("A101", "A101", "market"),
    ("YENI MAGAZACILIK", "A101", "market"),
    ("BIM BIRLESIK MAGAZALAR", "BİM", "market"),
    ("BIRLESIK MAGAZALAR", "BİM", "market"),
    ("BIH BIRLESIK", "BİM", "market"),
    ("BIM", "BİM", "market"),
    ("SOK MARKET", "ŞOK Market", "market"),
    ("MIGROS", "Migros", "market"),
    ("CARREFOURSA", "CarrefourSA", "market"),
    ("CARREFOUR", "CarrefourSA", "market"),
    ("FILE MARKET", "File Market", "market"),
    ("HAKMAR", "Hakmar", "market"),
    ("TARIM KREDI", "Tarım Kredi Kooperatif Market", "market"),
    ("HAPPY CENTER", "Happy Center", "market"),
    ("MOPAS", "Mopaş", "market"),
    ("CAGRI MARKET", "Çağrı Market", "market"),
    ("OZDILEK", "Özdilek", "market"),
    ("METRO GROSSMARKET", "Metro Market", "market"),
    ("METRO MARKET", "Metro Market", "market"),
    ("IRMAKLAR GIDA", "Irmaklar Gıda", "market"),
    ("IRMAKLAR", "Irmaklar Gıda", "market"),
    ("IRMAK BALIKYOLU", "Irmaklar Gıda", "market"),
    ("SULTAN PEYNIRCILIK", "Sultan Peynircilik", "market"),
    ("SULIAN PEYNIRCILIK", "Sultan Peynircilik", "market"),
    ("MACROCENTER", "Macrocenter", "market"),
    ("KIM MARKET", "Kim Market", "market"),
    ("ONUR MARKET", "Onur Market", "market"),
    ("SHOW MARKET", "Show Market", "market"),
    ("SECMARKET", "Seç Market", "market"),
    ("SEC MARKET", "Seç Market", "market"),
    ("GETIR", "Getir", "market"),
    # Yemek & Kafe
    ("TAB GIDA", "TAB Gıda", "yemek_kafe"),
    ("USTA DONERCI", "Usta Dönerci", "yemek_kafe"),
    ("BURGER KING", "Burger King", "yemek_kafe"),
    ("POPEYES", "Popeyes", "yemek_kafe"),
    ("SBARRO", "Sbarro", "yemek_kafe"),
    ("ARBYS", "Arby's", "yemek_kafe"),
    ("MCDONALD", "McDonald's", "yemek_kafe"),
    ("KFC", "KFC", "yemek_kafe"),
    ("DOMINO", "Domino's Pizza", "yemek_kafe"),
    ("PIZZA HUT", "Pizza Hut", "yemek_kafe"),
    ("LITTLE CAESARS", "Little Caesars", "yemek_kafe"),
    ("STARBUCKS", "Starbucks", "yemek_kafe"),
    ("KAHVE DUNYASI", "Kahve Dünyası", "yemek_kafe"),
    ("ESPRESSOLAB", "Espressolab", "yemek_kafe"),
    ("CARIBOU", "Caribou Coffee", "yemek_kafe"),
    ("GLORIA JEAN", "Gloria Jean's", "yemek_kafe"),
    ("TCHIBO", "Tchibo", "yemek_kafe"),
    ("MADO", "MADO", "yemek_kafe"),
    ("SIMIT SARAYI", "Simit Sarayı", "yemek_kafe"),
    ("KOFTECI YUSUF", "Köfteci Yusuf", "yemek_kafe"),
    ("TAVUK DUNYASI", "Tavuk Dünyası", "yemek_kafe"),
    ("HD ISKENDER", "HD İskender", "yemek_kafe"),
    ("PIDEM", "Pidem", "yemek_kafe"),
    ("KOMAGENE", "Komagene", "yemek_kafe"),
    ("OSES", "Oses Çiğköfte", "yemek_kafe"),
    ("BAYDONER", "Baydöner", "yemek_kafe"),
    ("BIGCHEFS", "BigChefs", "yemek_kafe"),
    ("MIDPOINT", "Midpoint", "yemek_kafe"),
    ("COOKSHOP", "Cookshop", "yemek_kafe"),
    ("GULLUOGLU", "Güllüoğlu", "yemek_kafe"),
    ("HAFIZ MUSTAFA", "Hafız Mustafa", "yemek_kafe"),
    ("PELIT", "Pelit Pastanesi", "yemek_kafe"),
    # Akaryakıt
    ("OPET", "Opet", "akaryakit"),
    ("SHELL", "Shell", "akaryakit"),
    ("PETROL OFISI", "Petrol Ofisi", "akaryakit"),
    ("TOTALENERGIES", "TotalEnergies", "akaryakit"),
    ("AYTEMIZ", "Aytemiz", "akaryakit"),
    ("TURKIYE PETROLLERI", "Türkiye Petrolleri", "akaryakit"),
    ("LUKOIL", "Lukoil", "akaryakit"),
    ("KADOIL", "Kadoil", "akaryakit"),
    ("SUNPET", "Sunpet", "akaryakit"),
    ("MOIL", "Moil", "akaryakit"),
    ("BP PETROLLERI", "BP", "akaryakit"),
    ("HYPO", "Hypo Akaryakıt", "akaryakit"),
    # Kırtasiye & Ofis
    ("D&R", "D&R", "kirtasiye_ofis"),
    ("NEZIH", "Nezih Kitabevi", "kirtasiye_ofis"),
    ("BKM KITAP", "BKM Kitap", "kirtasiye_ofis"),
    ("PENGUEN KITABEVI", "Penguen Kitabevi", "kirtasiye_ofis"),
    ("REMZI KITABEVI", "Remzi Kitabevi", "kirtasiye_ofis"),
    ("OFIX", "Ofix", "kirtasiye_ofis"),
    ("AVANSAS", "Avansas", "kirtasiye_ofis"),
    ("MABED KIRTASIYE", "Mabed Kırtasiye", "kirtasiye_ofis"),
    # Diğer bilinen perakende/giyim/kozmetik (yanlış kategorilenmeyi önlemek için)
    ("BTM MAGAZALARI", "BTM Mağazaları", "diger"),
    ("LC WAIKIKI", "LC Waikiki", "diger"),
    ("LC VALKIKI", "LC Waikiki", "diger"),
    ("VAIKIKI", "LC Waikiki", "diger"),
    ("VALKIKI", "LC Waikiki", "diger"),
    ("WAIKIKI", "LC Waikiki", "diger"),
    ("DEFACTO", "DeFacto", "diger"),
    ("KOTON", "Koton", "diger"),
    ("GRATIS", "Gratis", "diger"),
    ("WATSONS", "Watsons", "diger"),
    ("ROSSMANN", "Rossmann", "diger"),
    ("DECATHLON", "Decathlon", "diger"),
    ("TEKNOSA", "Teknosa", "diger"),
    ("MEDIAMARKT", "MediaMarkt", "diger"),
    ("VATAN BILGISAYAR", "Vatan Bilgisayar", "diger"),
    ("KOCTAS", "Koçtaş", "diger"),
    ("IKEA", "IKEA", "diger"),
    ("ECZANE", "Eczane", "diger"),
)

# Kategori skorlama anahtar kelimeleri: (kelime, agirlik)
CATEGORY_KEYWORDS: Dict[CategoryType, Sequence[Tuple[str, float]]] = {
    "market": (
        ("SUPERMARKET", 4.0),
        ("HIPERMARKET", 4.0),
        ("MARKET", 3.5),
        ("GIDA", 2.0),
        ("BAKKAL", 3.5),
        ("MANAV", 3.5),
        ("SARKUTERI", 3.5),
        ("KASAP", 3.0),
        ("GROSS", 3.0),
        ("EKMEK", 1.5),
        ("SUT ", 1.5),
        ("YOGURT", 1.8),
        ("PEYNIR", 1.8),
        ("YUMURTA", 1.8),
        ("ZEYTIN", 1.5),
        ("MARGARIN", 2.0),
        ("DETERJAN", 2.2),
        ("KAGIT HAVLU", 2.2),
        ("TUVALET KAGIDI", 2.2),
        ("LIMONATA", 1.4),
        ("KARPUZ", 1.5),
        ("SOGAN", 1.5),
        ("DOMATES", 1.5),
        ("PATATES", 1.5),
        ("MAKARNA", 1.6),
        ("PIRINC", 1.6),
        ("BULGUR", 1.6),
        ("BISKUVI", 1.5),
        ("CIKOLATA", 1.3),
        ("POSET", 1.2),
        ("ALISVERIS POSETI", 2.0),
        ("KILO", 1.2),
    ),
    "yemek_kafe": (
        ("RESTORAN", 4.0),
        ("RESTAURANT", 4.0),
        ("LOKANTA", 4.0),
        ("KAFE", 4.0),
        ("CAFE", 4.0),
        ("COFFEE", 4.0),
        ("KAHVE", 3.0),
        ("PASTANE", 3.5),
        ("PASTANESI", 3.5),
        ("FIRIN", 2.5),
        ("BOREK", 3.0),
        ("PIDE", 3.0),
        ("LAHMACUN", 3.5),
        ("KEBAP", 3.5),
        ("DONER", 3.5),
        ("DONERCI", 4.0),
        ("BURGER", 3.5),
        ("PIZZA", 3.5),
        ("YEMEK", 2.5),
        ("BUFE", 3.0),
        ("CORBA", 2.5),
        ("TANTUNI", 3.5),
        ("CIGKOFTE", 3.5),
        ("KOFTE", 2.8),
        ("SALATA", 2.2),
        ("AYRAN", 2.2),
        ("LATTE", 3.0),
        ("AMERICANO", 3.0),
        ("ESPRESSO", 3.0),
        ("CAPPUCCINO", 3.0),
        ("WAFFLE", 3.0),
        ("KUNEFE", 3.0),
        ("BAKLAVA", 2.8),
        ("TATLI", 2.2),
        ("KAHVALTI", 3.0),
        ("MENU", 2.2),
        ("SIPARIS NO", 2.5),
        ("MASA NO", 3.0),
        ("GARSON", 3.0),
        ("WC SIFRE", 2.5),
        ("TAVUKLU", 2.0),
        ("CAY BAHCESI", 3.5),
    ),
    "akaryakit": (
        ("AKARYAKIT", 5.0),
        ("PETROL", 4.5),
        ("BENZIN", 4.5),
        ("MOTORIN", 4.5),
        ("MAZOT", 4.5),
        ("EURODIESEL", 4.5),
        ("DIZEL", 4.0),
        ("DIESEL", 4.0),
        ("OTOGAZ", 4.5),
        ("LPG", 4.0),
        ("KURSUNSUZ", 4.5),
        ("V-POWER", 4.0),
        ("YAKIT", 3.5),
        ("POMPA", 3.5),
        ("ISTASYON", 3.0),
        ("PLAKA", 2.5),
        ("ENERJI PETROL", 4.5),
    ),
    "kirtasiye_ofis": (
        ("KIRTASIYE", 5.0),
        ("KITABEVI", 4.5),
        ("KITAP", 3.0),
        ("FOTOKOPI", 4.0),
        ("OZALIT", 4.0),
        ("MATBAA", 3.5),
        ("OFIS", 3.0),
        ("DEFTER", 3.0),
        ("KALEM", 3.0),
        ("SILGI", 3.0),
        ("KLASOR", 3.0),
        ("DOSYA", 2.2),
        ("ZIMBA", 3.0),
        ("TONER", 3.5),
        ("KARTUS", 3.5),
        ("AJANDA", 3.0),
        ("A4", 2.5),
        ("BASKI", 2.2),
        ("BOYA KALEMI", 3.5),
        ("YAPISTIRICI", 2.5),
    ),
    "diger": (
        ("GIYIM", 3.5),
        ("TEKSTIL", 3.0),
        ("AYAKKABI", 3.5),
        ("ECZANE", 4.0),
        ("KOZMETIK", 3.5),
        ("ELEKTRONIK", 3.5),
        ("OTOPARK", 4.0),
        ("BERBER", 3.5),
        ("KUAFOR", 3.5),
        ("OPTIK", 3.5),
        ("ZUCACIYE", 3.0),
        ("NALBUR", 3.0),
    ),
}

# Tarih kalıpları: gg.aa.yyyy, gg/aa/yyyy, gg-aa-yyyy
_DATE_REGEX = re.compile(
    r"(?<!\d)(\d{1,2})\s*([./-])\s*(\d{1,2})\s*\2\s*(20\d{2}|199\d)(?!\d)"
)
_DATE_MIXED_SEP_REGEX = re.compile(
    r"(?<!\d)(\d{1,2})\s*[./-]\s*(\d{1,2})\s*[./\-\s]\s*(20\d{2}|199\d)(?!\d)"
)

# Ondalıklı/virgüllü tutar kalıbı (opsiyonel binlik ayraçlı; OCR kaynaklı ';' ve boşluk toleranslı)
_AMOUNT_REGEX = re.compile(
    r"(?<!\d)(?P<prefix>[*₺=]?\s*)(?P<num>\d{1,3}(?:[.,]\d{3})+[.,;]\d{2}|\d{1,6}\s?[.,;]\s?\d{2})(?!\d)(?P<suffix>\s*(?:TL|TRY|IL|₺)?)",
    re.IGNORECASE,
)

# Sadece tam sayı tutar (yalnızca çok güçlü TOPLAM/NAKİT satırlarında son çare)
_INT_AMOUNT_REGEX = re.compile(
    r"(?<!\d)(?P<prefix>[*₺=]?\s*)(?P<num>\d{1,5})(?!\d)(?P<suffix>\s*(?:TL|TRY|₺))",
    re.IGNORECASE,
)

# İşletme adı olarak seçilmemesi gereken üst bilgi / adres / banka / meta satırları
_MERCHANT_BLACKLIST_TERMS = (
    "E-ARSIV",
    "E ARSIV",
    "FATURA",
    "TESEKKUR",
    "HOSGELDINIZ",
    "MALI DEGERI",
    "BILGI FISI",
    "SATIS FISI",
    "TARIH",
    "SAAT",
    "FIS NO",
    "BELGE NO",
    "VKN",
    "TCKN",
    "VD:",
    "V.D",
    "VERGI DAIRESI",
    "MERSIS",
    "TEL:",
    "TEL ",
    "FAX",
    "WEB",
    "WWW.",
    "HTTP",
    "SAYIN",
    "ADRES",
    "ETTN",
    "ISLEM NO",
    "ONAY KODU",
    "EKU NO",
    "Z NO",
    "KASA NO",
    "KASIYER",
    "URUN ADI",
    "MIKTAR",
    "TOPLAM",
    "TOPLAH",
    "TOPIAM",
    "NAKIT",
    "KREDI",
    "TEMEL GIDA",
    "TENEL GIDA",
    "TEHEL GIDA",
    "BEYAN EDILMEDI",
    "NIHA",
    "TUKETICI",
    "MALIYE BAKANLIGI",
    "GELIR IDARESI",
    "BANKASI",
    "ZIRAAT",
    "IS BANK",
    "HALK BANK",
    "GARANTI",
    "AKBANK",
    "YAPI KREDI",
    "VAKIFBANK",
    "FINANSBANK",
    "DENIZBANK",
    "KUVEYT TURK",
)

_ADDRESS_MARKERS = (
    "MAH.",
    "MAH ",
    "MAHALLESI",
    "CAD.",
    "CAD ",
    "CADDESI",
    "SOK.",
    "SOK ",
    "SOKAK",
    "SK.",
    "SK:",
    "BULV",
    "NO:",
    "KAT:",
    "DAIRE",
    "ISTANBUL",
    "ANKARA",
    "IZMIR",
    "BURSA",
    "ANTALYA",
    "ESENYURT",
    "BESIKTAS",
    "BAGCILAR",
    "KADIKOY",
    "USKUDAR",
    "SISLI",
    "FATIH",
)

_COMPANY_SUFFIX_MARKERS = (
    "LTD",
    "STI",
    "A.S",
    "A S",
    "ANONIM",
    "TIC",
    "SAN",
    "GIDA",
    "MARKET",
    "MAGAZA",
    "RESTORAN",
    "KAFE",
    "CAFE",
    "PETROL",
    "AKARYAKIT",
    "KIRTASIYE",
    "PAZ",
    "TURIZM",
)


def _parse_money_token(raw_num: str) -> Optional[float]:
    """Türkçe veya uluslararası biçimdeki sayı metnini float tutara çevirir."""
    cleaned = raw_num.replace(" ", "").replace(";", ",").strip()
    if not cleaned:
        return None

    # Hem nokta hem virgül varsa son ayraç ondalık ayraçtır (ör. 1.245,50 veya 1,245.50)
    if "." in cleaned and "," in cleaned:
        last_dot = cleaned.rfind(".")
        last_comma = cleaned.rfind(",")
        if last_comma > last_dot:
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) == 2:
            cleaned = f"{parts[0]}.{parts[1]}"
        else:
            cleaned = cleaned.replace(",", "")
    elif "." in cleaned:
        parts = cleaned.split(".")
        if len(parts) == 2 and len(parts[1]) == 2:
            cleaned = f"{parts[0]}.{parts[1]}"
        elif len(parts) > 2 and len(parts[-1]) == 2:
            cleaned = "".join(parts[:-1]) + "." + parts[-1]
        else:
            return None

    try:
        value = float(cleaned)
    except ValueError:
        return None

    if value < 0.0 or value > 250_000.0:
        return None
    return round(value, 2)


def _is_valid_date(day: int, month: int, year: int) -> bool:
    """Tarihin mantıklı ve geçerli bir takvim günü olduğunu doğrular."""
    if not (2000 <= year <= 2035):
        return False
    try:
        datetime(year, month, day)
        return True
    except ValueError:
        return False


def extract_date(lines: Sequence[str]) -> Tuple[Optional[str], bool]:
    """OCR satırlarından gg.aa.yyyy / gg/aa/yyyy / gg-aa-yyyy formatındaki tarihi çıkarır."""
    if not lines:
        return None, False

    candidates: List[Tuple[float, str, bool]] = []
    total_lines = max(1, len(lines))

    for idx, line in enumerate(lines):
        norm = normalize_tr_upper(line)
        # OCR tarih satırlarında '0' yerine 'O' okuyabiliyor -> sadece rakam çevresinde düzelt
        date_friendly = re.sub(r"(?<=\d)[Oo](?=\d|[./-])", "0", line)
        date_friendly = re.sub(r"(?<=[./-])[Oo](?=\d)", "0", date_friendly)

        matches = list(_DATE_REGEX.finditer(date_friendly))
        if not matches:
            matches = list(_DATE_MIXED_SEP_REGEX.finditer(date_friendly))

        if not matches:
            continue

        has_date_kw = any(kw in norm for kw in ("TARIH", "DATE", "FATURA TAR", "ISLEM TAR"))
        has_time = bool(re.search(r"\b\d{1,2}:\d{2}\b", line))

        for m in matches:
            if len(m.groups()) == 4:
                day_s, _, month_s, year_s = m.groups()
            else:
                day_s, month_s, year_s = m.groups()

            day, month, year = int(day_s), int(month_s), int(year_s)
            if not _is_valid_date(day, month, year):
                continue

            score = 10.0
            if has_date_kw:
                score += 50.0
            if has_time:
                score += 12.0
            if idx < total_lines * 0.55:
                score += 10.0

            formatted = f"{day:02d}.{month:02d}.{year:04d}"
            candidates.append((score, formatted, has_date_kw))

    if not candidates:
        return None, False

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best_date, from_kw = candidates[0]
    return best_date, from_kw


def _extract_amounts_on_line(line: str, fix_ocr_zeros: bool = False) -> List[Tuple[float, bool, bool]]:
    """Satırdaki parasal adayları `(tutar, yildiz_var_mi, tl_eki_var_mi)` olarak çıkarır."""
    # Tarihleri ve saatleri maskeleyerek tarih parçalarının tutar sanılmasını önle
    masked = _DATE_MIXED_SEP_REGEX.sub(" ", line)
    masked = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", masked)
    if fix_ocr_zeros:
        # TOPLAM/TUTAR satırlarında '95,OOIL' veya '95 OOIL' gibi OCR sıfır kaymalarını düzelt
        masked = re.sub(r"(?<=\d)\s*[.,;]\s*[Oo]{2}(?=\s*(?:TL|TRY|IL|₺|\b))", ",00", masked)
        masked = re.sub(r"(?<=\d)\s+[Oo]{2}(?=\s*(?:TL|TRY|IL|₺))", ",00", masked)
        masked = re.sub(r"(?<=[.,;])[Oo](?=\d)", "0", masked)
        masked = re.sub(r"(?<=\d)[Oo](?=[.,;\d])", "0", masked)

    results: List[Tuple[float, bool, bool]] = []
    for match in _AMOUNT_REGEX.finditer(masked):
        start_idx = match.start()
        end_idx = match.end()

        # Yüzde ifadesi (%10, %20) veya hemen ardından KG/GR/LT gelen miktarları ele
        before_ctx = masked[max(0, start_idx - 3) : start_idx]
        after_ctx = normalize_tr_upper(masked[end_idx : min(len(masked), end_idx + 8)])
        if "%" in before_ctx:
            continue
        if re.match(r"^(KG|GR|G\b|LT|L\b|ML|ADET|AD\b)", after_ctx):
            continue

        val = _parse_money_token(match.group("num"))
        if val is None:
            continue

        has_star = "*" in match.group("prefix")
        suffix_norm = match.group("suffix").strip().upper()
        has_currency = suffix_norm in {"TL", "TRY", "₺"} or ("₺" in match.group("prefix"))
        results.append((val, has_star, has_currency))

    if not results:
        for match in _INT_AMOUNT_REGEX.finditer(masked):
            try:
                val = float(int(match.group("num")))
            except ValueError:
                continue
            if 0.0 < val <= 100_000.0:
                has_star = "*" in match.group("prefix")
                results.append((round(val, 2), has_star, True))

    return results


def _line_exclusion_reason(norm_line: str) -> Optional[str]:
    """Satırın toplam tutar olmaması gereken bir alan (KDV, para üstü, puan vb.) olup olmadığını kontrol eder."""
    if any(k in norm_line for k in ("PARA USTU", "PARAUSTU", "PARA UST")):
        return "para_ustu"
    if any(k in norm_line for k in ("INDIRIM", "ISKONTO", "KAMPANYA")):
        return "indirim"
    if any(k in norm_line for k in ("MAXIPUAN", "WORLDPUAN", "PARAPUAN", "PUAN", "BONUS", "CHIP", "KAZANILAN")):
        return "puan"
    if any(k in norm_line for k in ("TOPKDV", "TOP KDV", "TOPKIV", "TOPLAM KDV", "KDV TUTAR", "MATRAH")):
        return "kdv"
    if "KDV" in norm_line and "DAHIL" not in norm_line:
        return "kdv"
    if any(k in norm_line for k in ("BARKOD", "VKN", "TCKN", "MERSIS", "ONAY KODU", "VERSIYON", "BATCH", "SIRA NO", "EKU NO", "Z NO")):
        return "meta"
    return None


def _line_total_keyword_score(norm_line: str) -> float:
    """Satırdaki anahtar kelimelere göre toplam tutar öncelik skoru döndürür."""
    if _line_exclusion_reason(norm_line) is not None:
        return -150.0

    if any(
        kw in norm_line
        for kw in (
            "GENEL TOPLAM",
            "TOPLAM TUTAR",
            "ODENECEK TUTAR",
            "ODENECEK",
            "KDV DAHIL TOPLAM",
            "NET TOPLAM",
            "SATIS TUTARI",
        )
    ):
        return 110.0

    if "KDV DAHIL" in norm_line:
        return 95.0

    if "ARA TOPLAM" in norm_line or "ARATOPLAM" in norm_line:
        return 45.0

    if "TOPLAM" in norm_line or re.search(r"\bT[O0]P[LI1][A4H][MHN]\b", norm_line):
        return 90.0

    if re.search(r"\bTOP\b|\bTOP[.:]", norm_line):
        return 80.0

    if any(
        kw in norm_line
        for kw in (
            "KREDI KARTI",
            "KREDI",
            "BANKA KARTI",
            "KART",
            "NAKIT",
            "VISA",
            "MASTERCARD",
            "TROY",
            "TEMASSIZ",
        )
    ):
        return 70.0

    if re.search(r"\bTUTAR\b", norm_line) and "URUN" not in norm_line and "MIKTAR" not in norm_line:
        return 65.0

    if re.search(r"\bODEME\b|\bALINAN\b", norm_line):
        return 40.0

    return 0.0


def extract_total_amount(lines: Sequence[str]) -> Tuple[Optional[float], bool, float]:
    """Fişin toplam tutarını anahtar kelime skorlaması ve tutarlılık kontrolüyle çıkarır.

    Returns:
        `(total_amount, from_keyword, best_score)`
    """
    if not lines:
        return None, False, 0.0

    norm_lines = [normalize_tr_upper(line) for line in lines]
    total_line_count = max(1, len(lines))

    # Para üstü değeri varsa yakala (ÖDEME - PARA ÜSTÜ = TOPLAM kontrolü için)
    change_amounts: List[float] = []
    for line, norm in zip(lines, norm_lines):
        if _line_exclusion_reason(norm) == "para_ustu":
            for val, _, _ in _extract_amounts_on_line(line):
                if val > 0:
                    change_amounts.append(val)

    # (score, amount, from_keyword, line_idx)
    keyword_candidates: List[Tuple[float, float, int]] = []
    fallback_candidates: List[Tuple[float, float, int]] = []

    for idx, (line, norm) in enumerate(zip(lines, norm_lines)):
        excl = _line_exclusion_reason(norm)
        kw_score = _line_total_keyword_score(norm)
        amounts = _extract_amounts_on_line(line, fix_ocr_zeros=(kw_score > 0))

        # Anahtar kelime satırında tutar yoksa hemen sonraki satıra bak (ör. POS fişinde TUTAR \n 144,99 TL)
        used_next_line = False
        if kw_score >= 60.0 and not amounts and idx + 1 < len(lines):
            next_norm = norm_lines[idx + 1]
            if _line_exclusion_reason(next_norm) is None:
                next_amounts = _extract_amounts_on_line(lines[idx + 1], fix_ocr_zeros=True)
                if next_amounts:
                    amounts = next_amounts
                    used_next_line = True

        if not amounts:
            continue

        # Pozitif anahtar kelime satırı
        if kw_score > 0:
            for pos_i, (val, has_star, has_curr) in enumerate(amounts):
                if val <= 0.0:
                    continue
                score = kw_score
                if used_next_line:
                    score -= 8.0
                if has_star:
                    score += 10.0
                if has_curr:
                    score += 8.0
                # Aynı satırda birden fazla sayı varsa en sağdaki toplam sütunudur
                if pos_i == len(amounts) - 1:
                    score += 5.0
                keyword_candidates.append((score, val, idx))
        elif excl is None:
            # Anahtar kelime olmayan ama hariç de tutulmayan satırlar (yedek adaylar)
            # Ürün satırlarında birim fiyat + satır tutarı yan yanadır; en sağdakini al
            has_unit_marker = bool(re.search(r"\b(KG|GR|ADET|AD|LT|ML|KILO|MIKTAR|FIYAT)\b", norm))
            val, has_star, has_curr = amounts[-1]
            if 0.50 <= val <= 100_000.0:
                fb_score = 15.0
                if has_star:
                    fb_score += 18.0
                if has_curr:
                    fb_score += 18.0
                if idx >= total_line_count * 0.35:
                    fb_score += 10.0
                if has_unit_marker:
                    fb_score -= 10.0
                fallback_candidates.append((fb_score, val, idx))

    if keyword_candidates:
        # Aynı tutarın birden fazla anahtar kelime satırında geçmesi (ör. TOPLAM + NAKİT) güçlü kanıttır
        by_amount: Dict[float, Dict[str, float]] = {}
        for score, val, _ in keyword_candidates:
            entry = by_amount.setdefault(val, {"best": 0.0, "count": 0.0})
            entry["best"] = max(entry["best"], score)
            entry["count"] += 1.0

        # Eğer ÖDEME - PARA ÜSTÜ == başka bir aday ise gerçek toplamı öne çıkar
        if change_amounts:
            for val in list(by_amount.keys()):
                for chg in change_amounts:
                    implied_total = round(val - chg, 2)
                    if implied_total > 0 and implied_total in by_amount:
                        by_amount[implied_total]["best"] += 35.0
                        by_amount[val]["best"] -= 40.0

        scored_totals: List[Tuple[float, float]] = []
        for val, info in by_amount.items():
            consensus_bonus = min(45.0, (info["count"] - 1.0) * 30.0)
            total_score = info["best"] + consensus_bonus
            scored_totals.append((total_score, val))

        scored_totals.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_score, best_val = scored_totals[0]
        return best_val, True, round(best_score, 2)

    if fallback_candidates:
        # Yedek adaylarda önce yüksek skor, sonra makul en büyük tutar tercih edilir
        by_fb: Dict[float, float] = {}
        for score, val, _ in fallback_candidates:
            by_fb[val] = max(by_fb.get(val, 0.0), score)
        ranked = sorted(by_fb.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
        best_val, best_score = ranked[0]
        return best_val, False, round(best_score, 2)

    return None, False, 0.0


def _clean_merchant_candidate(line: str) -> str:
    """İşletme adı aday satırındaki gereksiz baş/son sembollerini temizler."""
    cleaned = re.sub(r"^[^A-Za-zÇĞİÖŞÜçğıöşü0-9]+|[^A-Za-zÇĞİÖŞÜçğıöşü0-9.&'-]+$", "", line.strip())
    return " ".join(cleaned.split())


def _is_valid_merchant_line(line: str, norm_line: str) -> bool:
    """Satırın işletme adı olmaya uygun olup olmadığını değerlendirir."""
    if len(norm_line) < 3 or len(norm_line) > 70:
        return False

    alpha_count = sum(ch.isalpha() for ch in norm_line)
    digit_count = sum(ch.isdigit() for ch in norm_line)
    if alpha_count < 3 or digit_count > alpha_count:
        return False

    if any(term in norm_line for term in _MERCHANT_BLACKLIST_TERMS):
        return False
    if any(marker in norm_line for marker in _ADDRESS_MARKERS):
        return False
    if _DATE_MIXED_SEP_REGEX.search(line) or _AMOUNT_REGEX.search(line):
        return False

    return True


def extract_merchant_and_category(
    lines: Sequence[str],
) -> Tuple[Optional[str], bool, CategoryType, float]:
    """OCR satırlarından işletme adını ve fiş kategorisini belirler."""
    if not lines:
        return None, False, "diger", 0.0

    norm_lines = [normalize_tr_upper(line) for line in lines]
    full_norm = "\n".join(norm_lines)

    # 1. Bilinen marka taraması (üst satırlara ekstra öncelik ver)
    matched_brand: Optional[Tuple[str, CategoryType]] = None
    best_brand_score = -1.0

    for key, display_name, brand_cat in KNOWN_BRANDS:
        # Kısa anahtarlar (BIM, KFC, BP vb.) için kelime sınırı kullan
        if len(key) <= 4 and " " not in key:
            pattern = re.compile(rf"\b{re.escape(key)}\b")
            found_in_full = bool(pattern.search(full_norm))
            found_in_top = any(bool(pattern.search(nl)) for nl in norm_lines[:10])
        else:
            found_in_full = key in full_norm
            found_in_top = any(key in nl for nl in norm_lines[:10])

        if found_in_full:
            score = len(key) + (15.0 if found_in_top else 0.0)
            if score > best_brand_score:
                best_brand_score = score
                matched_brand = (display_name, brand_cat)

    # 2. Başlık satırlarından şirket/işletme adı tahmini
    header_merchant: Optional[str] = None
    header_confident = False

    best_header_score = -1.0
    for idx, (raw_line, norm_line) in enumerate(zip(lines[:10], norm_lines[:10])):
        if not _is_valid_merchant_line(raw_line, norm_line):
            continue

        cleaned = _clean_merchant_candidate(raw_line)
        if len(cleaned) < 3:
            continue

        score = 20.0 - (idx * 1.8)
        has_suffix = any(sfx in norm_line for sfx in _COMPANY_SUFFIX_MARKERS)
        if has_suffix:
            score += 18.0
        if 4 <= len(cleaned) <= 45:
            score += 5.0

        # Eğer hemen sonraki satır "SAN. TIC. LTD. STI." gibi devam satırıysa birleştir
        combined = cleaned
        if idx + 1 < min(len(lines), 10):
            next_norm = norm_lines[idx + 1]
            if (
                any(sfx in next_norm for sfx in ("LTD", "STI", "A.S", "TIC", "SAN"))
                and not any(m in next_norm for m in _ADDRESS_MARKERS)
                and not any(t in next_norm for t in _MERCHANT_BLACKLIST_TERMS)
                and len(next_norm) <= 35
            ):
                next_cleaned = _clean_merchant_candidate(lines[idx + 1])
                if next_cleaned and next_cleaned not in combined:
                    combined = f"{combined} {next_cleaned}"
                    has_suffix = True
                    score += 8.0

        if score > best_header_score:
            best_header_score = score
            header_merchant = combined
            header_confident = has_suffix or idx <= 2

    if matched_brand is not None:
        merchant_name = matched_brand[0]
        merchant_confident = True
    else:
        merchant_name = header_merchant
        merchant_confident = header_confident

    # 3. Kategori skorlaması
    scores: Dict[CategoryType, float] = {
        "market": 0.0,
        "yemek_kafe": 0.0,
        "akaryakit": 0.0,
        "kirtasiye_ofis": 0.0,
        "diger": 0.0,
    }

    if matched_brand is not None:
        scores[matched_brand[1]] += 7.5

    merchant_norm = normalize_tr_upper(merchant_name or "")
    for category, kw_list in CATEGORY_KEYWORDS.items():
        for kw, weight in kw_list:
            kw_clean = kw.strip()
            if len(kw_clean) <= 3:
                pat = re.compile(rf"\b{re.escape(kw_clean)}\b")
                in_merchant = bool(pat.search(merchant_norm))
                in_full = bool(pat.search(full_norm))
            else:
                in_merchant = kw in merchant_norm
                in_full = kw in full_norm

            if in_merchant:
                scores[category] += weight * 1.5
            elif in_full:
                scores[category] += weight

    best_category: CategoryType = "diger"
    best_cat_score = 0.0
    for cat_name in ("akaryakit", "kirtasiye_ofis", "yemek_kafe", "market", "diger"):
        cat_val = scores[cat_name]  # type: ignore[index]
        if cat_val > best_cat_score:
            best_cat_score = cat_val
            best_category = cat_name  # type: ignore[assignment]

    # Çok düşük skor varsa yanlış kategorileme yerine 'diger' seç
    if best_cat_score < 2.0:
        best_category = "diger"
        best_cat_score = 0.0

    return merchant_name, merchant_confident, best_category, round(best_cat_score, 2)


def _alphanumeric_cleanliness(text: str) -> float:
    """Metindeki anlamlı harf/rakam oranını (0..1) hesaplar."""
    stripped = "".join(text.split())
    if not stripped:
        return 0.0
    alnum = sum(ch.isalnum() for ch in stripped)
    return alnum / float(len(stripped))


def _parse_single_text(
    text: str,
    avg_confidence: Optional[float] = None,
) -> _SingleParseResult:
    """Tek bir OCR metnini ayrıştırıp alanları ve kalite skorunu döndürür."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return _SingleParseResult(
            date=None,
            date_from_keyword=False,
            total_amount=None,
            amount_from_keyword=False,
            amount_score=0.0,
            merchant=None,
            merchant_confident=False,
            category="diger",
            category_score=0.0,
            quality_score=0.0,
        )

    date_val, date_from_kw = extract_date(lines)
    total_val, amount_from_kw, amount_score = extract_total_amount(lines)
    merchant_val, merchant_conf, category_val, category_score = extract_merchant_and_category(lines)

    quality = 0.0
    if total_val is not None:
        quality += 45.0 if amount_from_kw else 22.0
        quality += min(10.0, amount_score / 20.0)
    if date_val is not None:
        quality += 30.0 if date_from_kw else 24.0
    if merchant_val is not None:
        quality += 24.0 if merchant_conf else 14.0
    if category_val != "diger":
        quality += 10.0

    if avg_confidence is not None:
        quality += avg_confidence * 12.0
    quality += _alphanumeric_cleanliness(text) * 5.0

    return _SingleParseResult(
        date=date_val,
        date_from_keyword=date_from_kw,
        total_amount=total_val,
        amount_from_keyword=amount_from_kw,
        amount_score=amount_score,
        merchant=merchant_val,
        merchant_confident=merchant_conf,
        category=category_val,
        category_score=category_score,
        quality_score=round(quality, 2),
    )


def parse_receipt_text(
    text: str,
    source_used: SourceType = "raw",
    avg_confidence: Optional[float] = None,
) -> ParsedReceipt:
    """Tek bir OCR metninden doğrudan `ParsedReceipt` üretir."""
    parsed = _parse_single_text(text, avg_confidence=avg_confidence)
    note = _build_confidence_note(parsed, source_used=source_used, has_text=bool(text.strip()))
    return ParsedReceipt(
        date=parsed.date,
        total_amount=parsed.total_amount,
        merchant=parsed.merchant,
        category=parsed.category,
        source_used=source_used,
        confidence_note=note,
    )


def _build_confidence_note(
    chosen: _SingleParseResult,
    source_used: SourceType,
    has_text: bool,
    other: Optional[_SingleParseResult] = None,
) -> str:
    """Seçilen kaynak ve eksik/belirsiz alanlar için okunabilir özet notu oluşturur."""
    if not has_text:
        return "OCR metni boş döndü; hiçbir alan ayrıştırılamadı."

    notes: List[str] = []
    source_label = "ham (raw)" if source_used == "raw" else "işlenmiş (processed)"

    missing: List[str] = []
    if chosen.date is None:
        missing.append("tarih")
    if chosen.total_amount is None:
        missing.append("toplam tutar")
    if chosen.merchant is None:
        missing.append("işletme")

    if not missing:
        notes.append(f"Tüm temel alanlar {source_label} metinden yakalandı")
    else:
        notes.append(f"{source_label} metin seçildi; eksik alan(lar): {', '.join(missing)}")

    if chosen.total_amount is not None and not chosen.amount_from_keyword:
        notes.append("tutar anahtar kelime olmadan aday tahminiyle seçildi")

    if chosen.merchant is not None and not chosen.merchant_confident:
        notes.append("işletme adı tahmini düşük güvenli")

    if chosen.category == "diger":
        notes.append("kategori genel ('diger') olarak atandı")

    if other is not None and chosen.total_amount is not None and other.total_amount is not None:
        if abs(chosen.total_amount - other.total_amount) <= 0.01:
            notes.append("ham ve işlenmiş tutar doğrulandı")
        else:
            notes.append(
                f"diğer kaynak farklı tutar buldu ({other.total_amount:.2f})"
            )

    return "; ".join(notes) + "."


def parse_receipt_comparison(
    raw_text: str,
    processed_text: str,
    raw_avg_confidence: Optional[float] = None,
    processed_avg_confidence: Optional[float] = None,
) -> ParsedReceipt:
    """Ham ve işlenmiş OCR metinlerini ayrı ayrı ayrıştırıp daha temiz sonucu seçer.

    Her iki metin de boşsa hata fırlatmaz; `None` alanlarla güvenli sonuç döndürür.
    """
    raw_has_text = bool(raw_text and raw_text.strip())
    proc_has_text = bool(processed_text and processed_text.strip())

    if not raw_has_text and not proc_has_text:
        return ParsedReceipt(
            date=None,
            total_amount=None,
            merchant=None,
            category="diger",
            source_used="raw",
            confidence_note="Hem ham hem işlenmiş OCR metni boş döndü; alanlar ayrıştırılamadı.",
        )

    raw_parsed = _parse_single_text(raw_text, avg_confidence=raw_avg_confidence)
    proc_parsed = _parse_single_text(processed_text, avg_confidence=processed_avg_confidence)

    if raw_has_text and not proc_has_text:
        source_used: SourceType = "raw"
        chosen, other = raw_parsed, None
    elif proc_has_text and not raw_has_text:
        source_used = "processed"
        chosen, other = proc_parsed, None
    elif proc_parsed.quality_score > raw_parsed.quality_score:
        source_used = "processed"
        chosen, other = proc_parsed, raw_parsed
    else:
        source_used = "raw"
        chosen, other = raw_parsed, proc_parsed

    note = _build_confidence_note(
        chosen=chosen,
        source_used=source_used,
        has_text=True,
        other=other,
    )

    return ParsedReceipt(
        date=chosen.date,
        total_amount=chosen.total_amount,
        merchant=chosen.merchant,
        category=chosen.category,
        source_used=source_used,
        confidence_note=note,
    )
