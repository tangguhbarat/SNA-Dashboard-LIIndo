import os
import re
import glob
import unicodedata
import pandas as pd
# pyrefly: ignore[missing-import]
import numpy as np
# pyrefly: ignore[missing-import]
import streamlit as st

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(BASE_DIR, 'data')
SCRAPE_DIR = os.path.join(BASE_DIR, 'ScrapeData')
PARQUET_PATH = os.path.join(DATA_DIR, 'enriched_corpus_for_sna.parquet')
CSV_PATH = os.path.join(DATA_DIR, 'enriched_corpus_for_sna.csv')
MASTER_PARQUET = os.path.join(DATA_DIR, 'master_scraped_corpus.parquet')
MASTER_CSV = os.path.join(DATA_DIR, 'master_scraped_corpus.csv')

# Indonesian Stopwords
STOPWORDS_ID = {
    'dan', 'yang', 'di', 'ini', 'itu', 'ke', 'dari', 'untuk', 'pada', 'dengan',
    'adalah', 'akan', 'atau', 'juga', 'dalam', 'bisa', 'ada', 'tidak', 'sudah',
    'karena', 'oleh', 'saat', 'para', 'seperti', 'lebih', 'harus', 'kami', 'kita',
    'bagi', 'saja', 'masih', 'tentang', 'telah', 'mereka', 'ia', 'itu', 'hal',
    'tersebut', 'kata', 'agar', 'lalu', 'maka', 'namun', 'serta', 'pun', 'yakni',
    'antara', 'setiap', 'tetapi', 'hingga', 'secara', 'begitu', 'bahwa', 'atas',
    'nya', 'se', 'tak', 'yg', 'gak', 'ga', 'gk', 'udah', 'dah', 'lah', 'dong',
    'kok', 'sih', 'kan', 'tuh', 'nih', 'deh', 'ya', 'lo', 'gue', 'lu', 'gw',
    'https', 'http', 'www', 'com', 'rt', 'amp', 'nan', 'none',
}

TOPIC_STOPWORDS = {
    'nu', 'nahdlatul', 'ulama', 'pbnu', 'pwnu', 'pcnu', 'nahdliyin',
    'muhammadiyah', 'pwm', 'pdm', 'persyarikatan',
    'baznas', 'baznaz', 'badan', 'amil', 'nasional',
    'ormas', 'warga', 'lembaga', 'islam', 'indonesia', 'ri',
    'pak', 'bapak', 'bu', 'ibu', 'gus', 'prof', 'kh',
}

ALL_STOPWORDS = STOPWORDS_ID | TOPIC_STOPWORDS

LEGACY_TOPIC_MAP = {
    'Nahdlatul_Ulama': 'Nahdlatul_Ulama',
    'Banom_dan_Warga_NU': 'Nahdlatul_Ulama',
    'Program_dan_Ekonomi_NU': 'Nahdlatul_Ulama',
    'Muhammadiyah': 'Muhammadiyah',
    'BAZNAS': 'BAZNAS',
    'Kelembagaan_BAZNAS': 'BAZNAS',
    'Zakat_dan_Program_BAZNAS': 'BAZNAS',
    'Layanan_dan_Akuntabilitas_BAZNAS': 'BAZNAS',
}


def _normalize_topic_series(df: pd.DataFrame) -> pd.Series:
    raw_t = df['topic'].fillna('').astype(str).str.strip() if 'topic' in df.columns else pd.Series('', index=df.index)
    mapped = raw_t.map(LEGACY_TOPIC_MAP)
    unresolved = mapped.isna()
    if unresolved.any():
        kw_s = df['keyword'].fillna('').astype(str).str.lower() if 'keyword' in df.columns else pd.Series('', index=df.index)
        txt_s = df['cleaned_content'].fillna('').astype(str).str.lower() if 'cleaned_content' in df.columns else pd.Series('', index=df.index)
        comb = kw_s + ' ' + txt_s
        is_baznas = comb.str.contains(r'baznas|baznaz|amil zakat', na=False)
        is_muh = comb.str.contains(r'muhammadiyah|aisyiyah|lazismu|amal usaha', na=False)
        fallback = pd.Series('Nahdlatul_Ulama', index=df.index)
        fallback = fallback.mask(is_muh, 'Muhammadiyah')
        fallback = fallback.mask(is_baznas, 'BAZNAS')
        mapped = mapped.fillna(fallback)
    return mapped


def clean_lii_entities(text: str) -> str:
    """
    Membersihkan kata entitas inti Lembaga Islam Indonesia (NU, Muhammadiyah, BAZNAS)
    dari teks agar WordCloud fokus pada ISU SUBSTANTIF yang dibahas masyarakat.
    """
    if not isinstance(text, str):
        return ""

    patterns = [
        r'\bnahdlatul\s+ulama\b',
        r'\bpengurus\s+besar\s+nahdlatul\s+ulama\b',
        r'\bbadan\s+amil\s+zakat\s+nasional\b',
        r'\bpp\s+muhammadiyah\b',
        r'\bormas\s+muhammadiyah\b',
        r'\bwarga\s+muhammadiyah\b',
        r'\bmuhammadiyah\b',
        r'\bbaznas\s+ri\b',
        r'\blembaga\s+baznas\b',
        r'\bbaznas\b',
        r'\bbaznaz\b',
        r'\bormas\s+nu\b',
        r'\bwarga\s+nu\b',
        r'\bpbnu\b',
        r'\bpwnu\b',
        r'\bpcnu\b',
        r'\bnu\s+online\b',
        r'\bnu\b',
    ]
    cleaned = text
    for pat in patterns:
        cleaned = re.sub(pat, ' ', cleaned, flags=re.IGNORECASE)
    return re.sub(r'\s+', ' ', cleaned).strip()


# Alias backward compatibility untuk modul visualisasi
clean_nu_entities = clean_lii_entities
clean_pu_entities = clean_lii_entities


EMOTION_LEXICON = {
    'Joy': ['senang', 'bahagia', 'gembira', 'sukacita', 'ceria', 'riang', 'puas',
            'bangga', 'syukur', 'bersyukur', 'mantap', 'keren', 'hebat', 'luar biasa', 'alhamdulillah', 'berkah'],
    'Trust': ['percaya', 'amanah', 'dukung', 'mendukung', 'apresiasi', 'salut', 'terbaik',
              'istiqomah', 'bermanfaat', 'membantu', 'peduli', 'khidmat', 'solid', 'kompak'],
    'Anticipation': ['semoga', 'berharap', 'harapan', 'rencana', 'target', 'menanti',
                     'persiapan', 'kedepan', 'masa depan', 'program', 'agenda'],
    'Sadness': ['sedih', 'duka', 'pilu', 'haru', 'menyesal', 'kecewa', 'kehilangan',
                'tragis', 'miris', 'prihatin', 'kasihan', 'berduka', 'wafat'],
    'Anger': ['marah', 'kesal', 'geram', 'murka', 'emosi', 'benci', 'muak',
              'kritik', 'protes', 'tolak', 'menolak', 'konflik', 'pecah', 'gagal', 'parah'],
    'Fear': ['takut', 'khawatir', 'cemas', 'was-was', 'ngeri', 'panik',
             'gelisah', 'ragu', 'ancaman', 'bahaya', 'waspada', 'rawan'],
    'Surprise': ['terkejut', 'kaget', 'heran', 'tercengang', 'wow', 'astaga',
                 'waduh', 'ternyata', 'mendadak', 'tiba-tiba', 'heboh', 'viral'],
    'Disgust': ['jijik', 'busuk', 'kotor', 'sampah', 'korupsi', 'bobrok',
                'memalukan', 'najis', 'hina', 'curang', 'culas', 'munafik'],
}


def detect_emotion(text):
    if not isinstance(text, str) or not text.strip():
        return 'Neutral'
    text_lower = text.lower()
    scores = {}
    for emotion, keywords in EMOTION_LEXICON.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[emotion] = score
    if not scores:
        return 'Neutral'
    return max(scores, key=scores.get)


def _baseline_sentiment(text):
    """Fallback sentimen cepat jika korpus masih mentah (belum di-inferensi IndoBERT)."""
    if not isinstance(text, str) or not text.strip():
        return 'Netral'
    t = text.lower()
    pos_kw = ['apresiasi', 'bangga', 'mantap', 'hebat', 'bermanfaat', 'bantuan', 'peduli',
              'alhamdulillah', 'berkah', 'sukses', 'dukung', 'positif', 'baik', 'sejuk', 'damai', 'inspiratif']
    neg_kw = ['kritik', 'kecewa', 'konflik', 'polemik', 'kontroversi', 'tolak', 'gagal',
              'parah', 'korupsi', 'buruk', 'ricuh', 'marah', 'protes', 'masalah', 'pecah', 'bubar']
    p_score = sum(1 for w in pos_kw if w in t)
    n_score = sum(1 for w in neg_kw if w in t)
    if p_score > n_score:
        return 'Positif'
    if n_score > p_score:
        return 'Negatif'
    return 'Netral'


def extract_emojis(text):
    if not isinstance(text, str):
        return []
    # pyrefly: ignore[missing-import]
    import emoji
    return [c for c in text if c in emoji.EMOJI_DATA]


def _apply_fast_lii_sentiment_guardrail(df: pd.DataFrame) -> None:
    """
    Lapisan koreksi cepat (<0.4s) pada korpus LII saat startup agar label data selaras
    dengan guardrail halaman Test Sentimen (menangani bug 'salah satu', doa tulus,
    apresiasi panjang, serta berita aksi filantropi BAZNAS/LAZISNU/LAZISMU).
    """
    if df is None or len(df) == 0 or 'sentiment_name' not in df.columns:
        return
    is_neg = (df['sentiment_name'] == 'Negatif')
    if not is_neg.any():
        return

    raw_s = df.loc[is_neg, 'raw_content'] if 'raw_content' in df.columns else df.loc[is_neg, 'cleaned_content']
    norm_list = [
        (s if s.isascii() else unicodedata.normalize('NFKC', s)).lower().replace('marah labid', 'kitab_tafsir_klasik')
        for s in raw_s.fillna(df.loc[is_neg, 'cleaned_content']).fillna('').astype(str).tolist()
    ]
    t_neg = pd.Series(norm_list, index=df.index[is_neg], dtype='object')

    is_bereavement = t_neg.str.contains(
        r'\b(?:innalillahi|berduka\s+cita|turut\s+berduka|belasungkawa)\b',
        regex=True, na=False
    )
    has_severe_bad = t_neg.str.contains(
        r'\b(?:ajg|anjg|anjing|bangsat|bajingan|brengsek|tolol|bodoh|goblok|goblog|idiot|bego|dungu|keparat|kampret|jancok|jancuk|asu|bgst|biadab|bedebah|sialan|'
        r'korupsi|korup|suap|riswah|politik\s+uang|skandal|ricuh|kisruh|tolak|menolak|penolakan|bubar|bubarkan|bobrok|munafik|menipu|ditipu|penipuan|gagal|hancur|ancur|fitnah|curang|maling|'
        r'keracunan|rusak|buruk|ngamuk|boikot|kacau|zalim|dzalim|cacat|penyelewengan|pungli|miras|desak\s+mundur|didesak\s+mundur)\b',
        regex=True, na=False
    )
    has_bad = has_severe_bad | t_neg.str.contains(
        r'\b(?:kritik|protes|marah|geram|kecewa|sedih|sesat|konflik|pecah|polemik|pencitraan|politisasi|mengancam|ancaman|berbahaya|rugi|merugikan|sengsara|menderita|menyesal|parah|resah|keresahan|isin|malu|memalukan|'
        r'intimidasi|kekerasan|pemalsuan|palsu|memanas|mencatut|catut|ternak|ternaknya|sadis|pembunuhan|pembunuh4n|membunuh|durjana|kehilangan\s+adab|nyesek|gugur|ledakan|bom)\b',
        regex=True, na=False
    )

    prayer_or_warm = (~is_bereavement) & t_neg.str.contains(
        r'\bsemoga\b.*?\b(?:amien|aamiin|amiin|amin|lancar|sukses|berkah|dirahmati|amanah|terbaik|menjadi\s+(?:rois|rais|ketua))\b|'
        r'\b(?:terima\s+kasih,\s*yai|hati\s+yang\s+penuh\s+cinta|selamat\s+dan\s+sukses|selamat\s+harlah)\b',
        regex=True, na=False
    )
    charity_or_praise = (~is_bereavement) & (~has_bad) & (
        (
            t_neg.str.contains(r'\b(?:baznas|lazismu|lazisnu|nu\s+care|zakat|infak|sedekah|bantuan|santunan|beasiswa)\b', regex=True, na=False)
            & t_neg.str.contains(r'\b(?:bantu|atasi|mengatasi|salurkan|menyalurkan|diresmikan|peduli|apresiasi|terima\s+kasih|alhamdulillah)\b', regex=True, na=False)
        )
        | t_neg.str.contains(r'\b(?:luar\s+biasa|alhamdulillah|ucapan\s+terima\s+kasih)\b', regex=True, na=False)
    )

    has_hard_scandal_or_irony = t_neg.str.contains(
        r'\b(?:ajg|anjg|anjing|bangsat|bajingan|brengsek|tolol|bodoh|goblok|goblog|idiot|bego|dungu|keparat|kampret|jancok|jancuk|asu|bgst|biadab|bedebah|sialan|'
        r'ironi\s+nu|kian\s+jauh\s+dari\s+cerminan|politik\s+uang|dugaan\s+suap|korupsi|korup|suap|riswah|skandal|usut\s+tuntas|pungli|penyelewengan|'
        r'saling\s+dorong|berlangsung\s+ricuh|tolak\s+hasil|bubar|bubarkan|bobrok|munafik|pengkhianat|sesat|fitnah|curang|maling|gadungan|miras|didesak\s+mundur|desak\s+mundur)\b',
        regex=True, na=False
    )
    ulama_ethic_or_harmony = (~is_bereavement) & (~has_hard_scandal_or_irony) & t_neg.str.contains(
        r'\b(?:beri\s+keteladanan|pesan\s+etik(?:\s+yang\s+kuat)?|amanah\s+keilmuan|mengajarkan\s+etika\s+kekuasaan|'
        r'ingatkan\s+pidato\s+gus\s+dur|pesan\s+gus\s+dur|wasiat\s+gus\s+dur|dawuh\s+gus\s+dur|'
        r'sungguh\s+adem|menyejukkan\s+hati|pemandangan\s+keakraban|keakraban\s+antara\s+dua\s+tokoh|'
        r'penuh\s+ketawadhuan|bentuk\s+tawadhu)\b',
        regex=True, na=False
    )
    ulama_biography = (~is_bereavement) & (~has_bad) & (~has_hard_scandal_or_irony) & t_neg.str.contains(
        r'\b(?:ulama\s+besar\s+asal|mahaguru\s+ulama|wafat\s+di\s+[a-z]+\s+pada\s+\d{3,4}|'
        r'(?:ulama\s+besar|tokoh\s+besar|pendiri\s+(?:nu|nahdlatul\s+ulama|muhammadiyah|aisyiyah))[^.!?\n]{0,120}\b(?:lahir|wafat|karya|pemikiran)\b|'
        r'(?:biografi|jejak\s+keteladanan|kisah\s+keteladanan)\s+(?:ulama|kiai|kyai|syekh|kh\.?))\b',
        regex=True, na=False
    )
    zakat_guide = (~has_bad) & (~has_hard_scandal_or_irony) & t_neg.str.contains(
        r'\b(?:panduan\s+zakat|zakat\s+fitrah,\s*fidyah,\s*dan\s+kafarat|ketahui\s+besaran\s+dan\s+maknanya|'
        r'besaran\s+zakat\s+fitrah|nisab\s+zakat|cara\s+(?:hitung|menghitung|bayar|membayar)\s+zakat|'
        r'niat\s+zakat\s+fitrah|syarat\s+wajib\s+zakat|menunaikan\s+kewajiban\s+zakat)\b',
        regex=True, na=False
    )
    civic_or_dakwah_reflection = (~is_bereavement) & t_neg.str.contains(
        r'demokrasi\s+seharusnya\s+tidak\s+berhenti\s+pada\s+soal\s+memilih\s+pemimpin.*?\bberjalan\s+dengan\s+bijaksana\b|'
        r'kondisi\s+seperti\s+itu\s+terkadang\s+tidak\s+perlu\s+ditanggapi(?:\s+berlebihan)?.*?\bislam\s+mengajarkan\s+untuk\s+memulihkan\b',
        regex=True, na=False
    )

    flip_pos_mask = ((~has_severe_bad) & (prayer_or_warm | charity_or_praise)) | ulama_ethic_or_harmony | ulama_biography
    flip_net_mask = (~flip_pos_mask) & (
        ((~has_bad) & (t_neg.str.contains(r'\bsalah\s+(?:satu(?:nya)?|seorang)\b', regex=True, na=False) | zakat_guide))
        | civic_or_dakwah_reflection
    )

    pos_idx = t_neg.index[flip_pos_mask]
    net_idx = t_neg.index[flip_net_mask]

    if len(pos_idx) > 0:
        df.loc[pos_idx, 'sentiment_name'] = 'Positif'
        if 'sentiment_label' in df.columns:
            df.loc[pos_idx, 'sentiment_label'] = 2
        if 'sentiment_score' in df.columns:
            df.loc[pos_idx, 'sentiment_score'] = 0.85
        if 'emotion' in df.columns:
            is_hope = prayer_or_warm.loc[pos_idx] & t_neg.loc[pos_idx].str.contains(r'\b(?:semoga|amien|aamiin|amiin|amin)\b', regex=True, na=False)
            is_joy = charity_or_praise.loc[pos_idx] & t_neg.loc[pos_idx].str.contains(r'\b(?:luar\s+biasa|alhamdulillah|selamat)\b', regex=True, na=False)
            df.loc[pos_idx, 'emotion'] = 'Trust'
            joy_idx = pos_idx[is_joy]
            if len(joy_idx) > 0:
                df.loc[joy_idx, 'emotion'] = 'Joy'
            hope_idx = pos_idx[is_hope]
            if len(hope_idx) > 0:
                df.loc[hope_idx, 'emotion'] = 'Anticipation'

    if len(net_idx) > 0:
        df.loc[net_idx, 'sentiment_name'] = 'Netral'
        if 'sentiment_label' in df.columns:
            df.loc[net_idx, 'sentiment_label'] = 1
        if 'sentiment_score' in df.columns:
            df.loc[net_idx, 'sentiment_score'] = 0.0
        if 'emotion' in df.columns:
            df.loc[net_idx, 'emotion'] = 'Neutral'


def _empty_schema_df():
    now_ts = pd.Timestamp.now()
    return pd.DataFrame({
        'platform': pd.Series(dtype='str'),
        'topic': pd.Series(dtype='str'),
        'keyword': pd.Series(dtype='str'),
        'author': pd.Series(dtype='str'),
        'handle': pd.Series(dtype='str'),
        'location': pd.Series(dtype='str'),
        'raw_content': pd.Series(dtype='str'),
        'cleaned_content': pd.Series(dtype='str'),
        'url': pd.Series(dtype='str'),
        'created_at': pd.Series(dtype='str'),
        'date': pd.Series(dtype='datetime64[ns]'),
        'date_str': pd.Series(dtype='str'),
        'year_month': pd.Series(dtype='str'),
        'likes': pd.Series(dtype='int32'),
        'comments': pd.Series(dtype='int32'),
        'shares': pd.Series(dtype='int32'),
        'reposts': pd.Series(dtype='int32'),
        'views': pd.Series(dtype='int32'),
        'total_engagement': pd.Series(dtype='int32'),
        'reach': pd.Series(dtype='int32'),
        'sentiment_label': pd.Series(dtype='int8'),
        'sentiment_name': pd.Series(dtype='str'),
        'emotion': pd.Series(dtype='str'),
    })


def _load_fallback_scrape_csvs():
    """Fallback otomatis memuat data CSV hasil scraping di ScrapeData/ jika korpus data/ belum dibuat."""
    csv_files = sorted(glob.glob(os.path.join(SCRAPE_DIR, 'scraped_*_Only.csv')))
    frames = []
    for path in csv_files:
        try:
            part = pd.read_csv(path, low_memory=False)
            if len(part) > 0:
                frames.append(part)
        except Exception:
            continue
    if not frames:
        return _empty_schema_df()
    df = pd.concat(frames, ignore_index=True)
    if 'content' in df.columns and 'cleaned_content' not in df.columns:
        df['cleaned_content'] = df['content'].fillna('').astype(str)
    if 'content' in df.columns and 'raw_content' not in df.columns:
        df['raw_content'] = df['content'].fillna('').astype(str)
    if 'retweets' in df.columns and 'reposts' not in df.columns:
        df['reposts'] = df['retweets']
    return df


_KEEP_PARQUET_COLS = [
    'platform', 'topic', 'keyword', 'author', 'handle', 'location', 'url',
    'raw_content', 'cleaned_content', 'emojis',
    'created_at', 'date', 'date_str', 'year_month',
    'likes', 'comments', 'shares', 'reposts', 'views', 'total_engagement', 'reach',
    'sentiment_label', 'sentiment_name', 'sentiment_score', 'emotion',
    'detected_region', 'issue_category',
]


@st.cache_resource(show_spinner=False)
def _load_main_data_cached(cache_key: str):
    import gc
    target_file = None
    for p in [PARQUET_PATH, CSV_PATH, MASTER_PARQUET, MASTER_CSV]:
        if os.path.exists(p):
            target_file = p
            break

    if target_file:
        if target_file.endswith('.parquet'):
            try:
                # pyrefly: ignore [missing-import]
                import pyarrow as pa
                # pyrefly: ignore [missing-import]
                import pyarrow.parquet as pq
                avail = set(pq.ParquetFile(target_file).schema_arrow.names)
                read_cols = [c for c in _KEEP_PARQUET_COLS if c in avail]
                if 'content' in avail and ('cleaned_content' not in avail or 'raw_content' not in avail):
                    read_cols.append('content')
                df = pd.read_parquet(target_file, columns=read_cols or None, engine='pyarrow')
                try:
                    pa.default_memory_pool().release_unused()
                except Exception:
                    pass
            except Exception:
                df = pd.read_parquet(target_file)
        else:
            df = pd.read_csv(target_file, low_memory=False)
    else:
        df = _load_fallback_scrape_csvs()

    if len(df) == 0:
        return _empty_schema_df()

    unused_cols = [
        'thumbnail', 'duration', 'saves', 'views_text', 'description', 'scraped_at',
        'post_type', 'source', 'post_id', 'user_id', 'hashtags', 'mentions', 'year',
        'content_frequency', 'is_repeated_content', 'content_frequency_global',
        'is_cross_platform_buzzer', 'emotion_9', 'emotion_confidence',
        'predicted_sentiment', 'emotion_sentiment'
    ]
    if 'cleaned_content' in df.columns and 'raw_content' in df.columns:
        unused_cols.append('content')
    df.drop(columns=[c for c in unused_cols if c in df.columns], inplace=True, errors='ignore')
    gc.collect()

    if 'content' in df.columns and 'cleaned_content' not in df.columns:
        df['cleaned_content'] = df['content']
    if 'cleaned_content' not in df.columns:
        df['cleaned_content'] = df.get('raw_content', '')
    if 'raw_content' not in df.columns:
        df['raw_content'] = df['cleaned_content']

    for col in ['cleaned_content', 'raw_content', 'handle', 'url', 'keyword', 'location']:
        if col in df.columns:
            df[col] = df[col].fillna('').astype(str)
        else:
            df[col] = ''
    df['location'] = df['location'].replace({'nan': '', 'None': '', 'none': '', 'NaN': ''})
    df.loc[df['location'].str.strip().str.lower().isin({'locations', 'lokasi', 'explore', 'instagram', 'khutbah jumat', 'khutbah jumat bahasa jawa', 'menteri lh', 'mui', 'ahli ugm', 'mengurai akar kehancuran mu'}), 'location'] = ''

    if 'author' in df.columns:
        df['author'] = df['author'].fillna(df['handle']).replace('', 'anonim').astype(str)
    else:
        df['author'] = 'anonim'

    if 'url' in df.columns:
        norm_url = df['url'].str.replace('/photo/', '/video/', regex=False)
        valid_url = norm_url.str.len() > 10
        dup_mask = valid_url & norm_url.duplicated(keep='first')
        if dup_mask.any():
            df.drop(index=df.index[dup_mask], inplace=True)
        del norm_url, valid_url, dup_mask

    if 'platform' in df.columns:
        df['platform'] = df['platform'].fillna('Other').astype(str)
    else:
        df['platform'] = 'Other'

    df['topic'] = _normalize_topic_series(df)

    # Guardrail Relevansi LII saat Load: menyaring baris nyasar non-LII & rekonsiliasi topik
    try:
        from tools.relevance_filter import filter_lii_dataframe
        df = filter_lii_dataframe(df)
        if len(df) == 0:
            return _empty_schema_df()
    except Exception:
        pass

    for col in ['likes', 'comments', 'shares', 'reposts', 'views', 'total_engagement', 'reach']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).clip(lower=0, upper=500_000).astype('int32')
        else:
            df[col] = 0

    # Sanitasi artefak parsing ID post & pengali 1.000x Facebook (misal '48 komentar' -> 48000, '1 menyukai' -> 500000)
    bad_comm = (df['likes'] < 1000) & (df['comments'] >= 50_000)
    if bad_comm.any():
        df.loc[bad_comm, 'comments'] = 0
    bad_sh = (df['likes'] < 1000) & (df['shares'] >= 50_000)
    if bad_sh.any():
        df.loc[bad_sh, 'shares'] = 0
    if 'platform' in df.columns:
        _is_fb = df['platform'].astype(str).str.lower() == 'facebook'
        if _is_fb.any():
            df.loc[_is_fb & (df['comments'] >= 499_000), 'comments'] = 0
            df.loc[_is_fb & (df['shares'] >= 499_000), 'shares'] = 0
            df.loc[_is_fb & (df['likes'] >= 499_000) & (df['comments'] < 500), 'likes'] = 0
            _c1k = _is_fb & (df['comments'] >= 2000) & ((df['comments'] % 1000) == 0) & (df['likes'] < (df['comments'] // 5))
            if _c1k.any():
                df.loc[_c1k, 'comments'] = (df.loc[_c1k, 'comments'] // 1000).astype('int32')
            _s1k = _is_fb & (df['shares'] >= 2000) & ((df['shares'] % 1000) == 0) & (df['likes'] < (df['shares'] // 5))
            if _s1k.any():
                df.loc[_s1k, 'shares'] = (df.loc[_s1k, 'shares'] // 1000).astype('int32')
            _cs = df['comments'] + df['shares']
            _l1k = _is_fb & (df['likes'] >= 1000) & ((df['likes'] % 1000) == 0) & ((_cs <= 5) | (df['likes'] >= (_cs + 1) * 1500))
            if _l1k.any():
                df.loc[_l1k, 'likes'] = (df.loc[_l1k, 'likes'] // 1000).astype('int32')

    df['total_engagement'] = (df['likes'] + df['comments'] + df['shares'] + df['reposts']).astype('int32')
    df['reach'] = (df['views'] + (df['likes'] * 3) + (df['comments'] * 5) + (df['shares'] * 10) + (df['reposts'] * 10)).astype('int32')

    if 'sentiment_name' not in df.columns:
        if 'sentiment_label' in df.columns:
            df['sentiment_label'] = pd.to_numeric(df['sentiment_label'], errors='coerce').fillna(1).astype('int8')
            df['sentiment_name'] = df['sentiment_label'].map({0: 'Negatif', 1: 'Netral', 2: 'Positif'}).fillna('Netral')
        else:
            df['sentiment_name'] = df['cleaned_content'].apply(_baseline_sentiment)
            df['sentiment_label'] = df['sentiment_name'].map({'Negatif': 0, 'Netral': 1, 'Positif': 2}).fillna(1).astype('int8')
    elif 'sentiment_label' not in df.columns:
        df['sentiment_label'] = df['sentiment_name'].map({'Negatif': 0, 'Netral': 1, 'Positif': 2}).fillna(1).astype('int8')
    else:
        df['sentiment_label'] = pd.to_numeric(df['sentiment_label'], errors='coerce').fillna(1).astype('int8')

    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
    else:
        df['date'] = pd.NaT

    if df['date'].isna().all() and 'created_at' in df.columns:
        df['date'] = pd.to_datetime(df['created_at'].astype(str).str.extract(r'(\d{4}-\d{2}-\d{2})')[0], errors='coerce')

    if df['date'].isna().any():
        valid_median = df['date'].dropna().median()
        fallback_dt = valid_median if pd.notna(valid_median) else pd.Timestamp.now().normalize()
        df['date'] = df['date'].fillna(fallback_dt)

    df['date_str'] = df['date'].dt.strftime('%Y-%m-%d')
    df['date_only'] = df['date'].dt.date
    df['year_month'] = df['date'].dt.to_period('M').astype(str)

    if 'emotion' not in df.columns:
        df['emotion'] = df['cleaned_content'].apply(detect_emotion)

    try:
        _apply_fast_lii_sentiment_guardrail(df)
    except Exception:
        pass

    if 'detected_region' not in df.columns or 'issue_category' not in df.columns:
        try:
            from src.tab_sentiment_drilldown import classify_regions_and_issues_series
            reg_vals, iss_vals = classify_regions_and_issues_series(df['cleaned_content'])
            if 'detected_region' not in df.columns:
                df['detected_region'] = reg_vals
            if 'issue_category' not in df.columns:
                df['issue_category'] = iss_vals
        except Exception:
            if 'detected_region' not in df.columns:
                df['detected_region'] = 'Nasional / Terpusat'
            if 'issue_category' not in df.columns:
                df['issue_category'] = 'Isu Umum Kelembagaan Islam'

    if 'location' in df.columns and 'detected_region' in df.columns:
        _has_loc = (df['location'].str.len() > 1) & (df['detected_region'].astype(str) == 'Nasional / Terpusat')
        if _has_loc.any():
            try:
                from src.tab_sentiment_drilldown import extract_affected_region
                df.loc[_has_loc, 'detected_region'] = df.loc[_has_loc, 'location'].map(extract_affected_region)
            except Exception:
                pass

    if 'emotion' in df.columns and 'sentiment_name' in df.columns:
        neg_mis = (df['sentiment_name'] == 'Negatif') & (~df['emotion'].isin(['Anger', 'Disgust', 'Fear', 'Sadness']))
        pos_mis = (df['sentiment_name'] == 'Positif') & (~df['emotion'].isin(['Trust', 'Joy', 'Anticipation']))
        net_mis = (df['sentiment_name'] == 'Netral') & (~df['emotion'].isin(['Neutral', 'Anticipation', 'Surprise']))
        mismatched = neg_mis | pos_mis | net_mis
        if mismatched.any():
            try:
                from src.sentiment_corrector import align_emotion_valence_9class
                df.loc[mismatched, 'emotion'] = [
                    align_emotion_valence_9class(t, s, e)
                    for t, s, e in zip(df.loc[mismatched, 'cleaned_content'], df.loc[mismatched, 'sentiment_name'], df.loc[mismatched, 'emotion'])
                ]
            except Exception:
                pass

    if 'sentiment_score' in df.columns:
        df['sentiment_score'] = pd.to_numeric(df['sentiment_score'], errors='coerce').fillna(0.0).astype('float32')

    cat_cols = ['platform', 'topic', 'keyword', 'year_month', 'sentiment_name', 'emotion', 'predicted_sentiment', 'emotion_sentiment', 'detected_region', 'issue_category']
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].fillna('Unknown').astype('category')

    import gc
    gc.collect()
    return df


LIVE_REPO_SLUG = os.environ.get("GITHUB_REPO", "tangguhbarat/SNA-Dashboard-LIIndo").strip()
LIVE_RAW_ROOT = f"https://raw.githubusercontent.com/{LIVE_REPO_SLUG}/data-live"


@st.cache_data(ttl=300, show_spinner=False)
def _sync_live_data_if_newer() -> float:
    """
    Mengecek `data/live_manifest.json` di branch `data-live` setiap 5 menit (TTL=300s).
    Jika ada data hasil auto-scraping terbaru dari server Ubuntu, mengunduh Parquet & ringkasan SNA
    secara atomik di belakang layar tanpa me-restart sesi Streamlit Cloud.
    """
    import json
    import time
    import urllib.request

    cb = int(time.time() // 60)
    local_manifest_path = os.path.join(DATA_DIR, "live_manifest.json")
    manifest_url = f"{LIVE_RAW_ROOT}/data/live_manifest.json?cb={cb}"
    try:
        req = urllib.request.Request(manifest_url, headers={"Cache-Control": "no-cache", "Pragma": "no-cache"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            remote_manifest = json.loads(resp.read().decode("utf-8", errors="ignore"))
        remote_epoch = int(remote_manifest.get("updated_epoch", 0))
    except Exception:
        return os.path.getmtime(PARQUET_PATH) if os.path.exists(PARQUET_PATH) else 0.0

    local_epoch = 0
    if os.path.exists(local_manifest_path):
        try:
            with open(local_manifest_path, "r", encoding="utf-8") as lf:
                local_epoch = int(json.load(lf).get("updated_epoch", 0))
        except Exception:
            local_epoch = 0

    remote_rows = int(remote_manifest.get("total_rows", 0))
    row_mismatch = False
    if remote_rows > 0 and os.path.exists(PARQUET_PATH):
        try:
            import pyarrow.parquet as pq
            if pq.ParquetFile(PARQUET_PATH).metadata.num_rows != remote_rows:
                row_mismatch = True
        except Exception:
            row_mismatch = True

    if remote_epoch > local_epoch or row_mismatch:
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(os.path.join(BASE_DIR, "sna", "output"), exist_ok=True)
        rel_files_to_pull = [
            "data/enriched_corpus_for_sna.parquet",
            "sna/output/all_topics_sna_summary.json",
            "sna/output/nahdlatul_ulama_sna_summary.json",
            "sna/output/muhammadiyah_sna_summary.json",
            "sna/output/baznas_sna_summary.json",
        ]
        parquet_ok = False
        for rel_p in rel_files_to_pull:
            dst = os.path.join(BASE_DIR, *rel_p.split("/"))
            tmp_dst = dst + ".dl_tmp"
            try:
                f_url = f"{LIVE_RAW_ROOT}/{rel_p}?v={remote_epoch}"
                req_f = urllib.request.Request(f_url, headers={"Cache-Control": "no-cache"})
                to_sec = 45 if rel_p.endswith(".parquet") else 20
                with urllib.request.urlopen(req_f, timeout=to_sec) as r_f, open(tmp_dst, "wb") as out_f:
                    out_f.write(r_f.read())
                if os.path.getsize(tmp_dst) > 100:
                    os.replace(tmp_dst, dst)
                    if rel_p == "data/enriched_corpus_for_sna.parquet":
                        parquet_ok = True
            except Exception:
                if os.path.exists(tmp_dst):
                    try:
                        os.remove(tmp_dst)
                    except Exception:
                        pass

        if parquet_ok:
            try:
                tmp_m = local_manifest_path + ".dl_tmp"
                with open(tmp_m, "w", encoding="utf-8") as mf:
                    json.dump(remote_manifest, mf, ensure_ascii=False, indent=2)
                os.replace(tmp_m, local_manifest_path)
            except Exception:
                pass

    return os.path.getmtime(PARQUET_PATH) if os.path.exists(PARQUET_PATH) else 0.0


def load_main_data():
    _sync_live_data_if_newer()
    for p in [PARQUET_PATH, CSV_PATH, MASTER_PARQUET, MASTER_CSV]:
        if os.path.exists(p):
            return _load_main_data_cached(f"v9:{p}:{os.path.getmtime(p)}")
    csv_files = sorted(glob.glob(os.path.join(SCRAPE_DIR, 'scraped_*_Only.csv')))
    sig = "|".join(f"{os.path.basename(f)}:{os.path.getmtime(f)}" for f in csv_files)
    return _load_main_data_cached(f"v9:scrape:{sig}")


def filter_dataset(df, selected_topic='Semua', selected_platform='Semua', start_date=None, end_date=None):
    if df is None or len(df) == 0:
        return df
    mask = None

    if selected_topic and selected_topic != 'Semua':
        m = (df['topic'] == selected_topic)
        mask = m if mask is None else (mask & m)

    if selected_platform and selected_platform != 'Semua':
        m = (df['platform'] == selected_platform)
        mask = m if mask is None else (mask & m)

    if start_date and end_date and 'date' in df.columns:
        start_ts = pd.to_datetime(start_date)
        end_ts = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        m = (df['date'] >= start_ts) & (df['date'] <= end_ts)
        mask = m if mask is None else (mask & m)

    out = df if mask is None else df[mask]
    out.attrs['cache_sig'] = (selected_topic, selected_platform, str(start_date), str(end_date), len(out))
    return out
