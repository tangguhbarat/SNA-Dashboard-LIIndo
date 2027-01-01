"""
Tab Analisis Sentimen Terpadu & Deteksi Wilayah Terdampak — Lembaga Islam Indonesia (LII)
===========================================================================================
Mengintegrasikan 5 Pilar Analisis per Sentimen untuk NU, Muhammadiyah, & BAZNAS:
1. Isu Dominan (Top Klaster Isu LII)
2. Daerah Terdampak (Deteksi Wilayah/Provinsi/PWNU-PWM-BAZNAS Daerah)
3. Platform Media & Sosial (Distribusi Kanal dengan Logo Platform)
4. Akun Pemengaruh (Top Influencers / Penyebar Utama)
5. Postingan Nyata (Daftar Kartu Postingan dengan Filter & Tautan Asli)
"""

import re
import html
import streamlit as st
import pandas as pd
import plotly.express as px
from src.clean_header_footer import render_html
from src.mh_style import render_logo_badge
from src.icons import get_platform_icon, get_ui_icon, PLATFORM_COLORS

# Gazetteer Wilayah & Jaringan Daerah (PWNU / PWM / BAZNAS Provinsi & Kab-Kota)
REGION_GAZETTEER = [
    ("Sumatera", r"\b(?:sumatera|sumut|sumbar|sumsel|medan|padang|aceh|riau|pekanbaru|palembang|lampung|jambi|bengkulu|deli\s+serdang|langkat|asahan|pwnu\s+sumut|pwm\s+sumbar|baznas\s+sumbar|baznas\s+riau|baznas\s+sumut)\b"),
    ("DKI Jakarta & Sekitarnya", r"\b(?:jakarta|jaksel|jaktim|jakbar|jakpus|jakut|kramat\s+raya|menteng|matraman|pwnu\s+dki|pwm\s+dki|baznas\s+bazis|baznas\s+dki)\b"),
    ("Jawa Barat & Banten", r"\b(?:jabar|jawa\s+barat|bandung|bogor|depok|bekasi|banten|tangerang|tangsel|cirebon|sukabumi|tasikmalaya|garut|serang|lebak|pandeglang|karawang|purwakarta|subang|majalengka|kuningan|indramayu|pwnu\s+jabar|pwm\s+jabar|baznas\s+jabar|baznas\s+banten)\b"),
    ("Jawa Tengah & Pantura", r"\b(?:jateng|jawa\s+tengah|semarang|demak|kudus|solo|surakarta|pantura|pekalongan|brebes|banyumas|purwokerto|cilacap|kebumen|magelang|klaten|sukoharjo|wonogiri|karanganyar|sragen|grobogan|pati|rembang|blora|temanggung|kendal|batang|tegal|pemalang|pwnu\s+jateng|pwm\s+jateng|baznas\s+jateng)\b"),
    ("D.I. Yogyakarta", r"\b(?:jogja|yogyakarta|diy|kauman|karangkajen|krapyak|kulon\s+progo|sleman|bantul|gunungkidul|pwnu\s+diy|pwm\s+diy|baznas\s+diy)\b"),
    ("Jawa Timur", r"\b(?:jatim|jawa\s+timur|surabaya|malang|batu|sidoarjo|banyuwangi|kediri|madura|gresik|mojokerto|jombang|tebuireng|lirboyo|ploso|blitar|madiun|tuban|lamongan|bojonegoro|ngawi|magetan|ponorogo|pacitan|trenggalek|tulungagung|lumajang|jember|bondowoso|situbondo|probolinggo|pasuruan|bangkalan|sampang|pamekasan|sumenep|pwnu\s+jatim|pwm\s+jatim|baznas\s+jatim)\b"),
    ("Kalimantan & IKN", r"\b(?:kalimantan|ikn|nusantara|kaltim|kalsel|kalbar|kalteng|kaltara|balikpapan|samarinda|pontianak|banjarmasin|palangkaraya|tarakan|martapura|pwnu\s+kalsel|pwm\s+kalsel|baznas\s+kaltim|baznas\s+kalsel)\b"),
    ("Sulawesi", r"\b(?:sulawesi|sulsel|sulut|sulteng|sultra|makassar|manado|palu|kendari|wajo|bitung|mamuju|sulbar|gorontalo|gowa|maros|bone|parepare|palopo|pwnu\s+sulsel|pwm\s+sulsel|baznas\s+sulsel)\b"),
    ("Bali & Nusa Tenggara", r"\b(?:bali|denpasar|lombok|ntb|ntt|kupang|flores|mataram|sumbawa|pwnu\s+ntb|pwm\s+ntb|baznas\s+ntb)\b"),
    ("Maluku & Papua", r"\b(?:maluku|papua|ambon|ternate|tidore|jayapura|merauke|sorong|manokwari|mimika|timika|pwnu\s+papua|pwm\s+papua|baznas\s+papua)\b"),
]

# Definisi 6 Klaster Isu Utama Lembaga Islam Indonesia (NU, Muhammadiyah & BAZNAS)
ISSUE_PATTERNS = [
    ("Filantropi Zakat, Kemanusiaan & Bencana (BAZNAS, LAZISMU, LAZISNU)", r"\b(?:baznas|baznaz|lazismu|lazisnu|nu\s+care|mdmc|lpbi|zakat|infak|infaq|sedekah|mustahik|muzakki|kemanusiaan|palestina|bencana|banjir|santunan|bantuan|penyaluran)\b"),
    ("Pendidikan, Pesantren, Sekolah & Kampus (NU, Muh & Beasiswa BAZNAS)", r"\b(?:pesantren|ponpes|santri|sekolah\s+muhammadiyah|kampus\s+muhammadiyah|universitas\s+muhammadiyah|umy|ums|umm|uad|madrasah|maarif|ma'arif|beasiswa\s+baznas|beasiswa|pendidikan|guru|dosen)\b"),
    ("Kelembagaan, Kepemimpinan & Konsolidasi (PBNU, PP Muh & BAZNAS RI)", r"\b(?:pbnu|pp\s+muhammadiyah|baznas\s+ri|rais\s+aam|ketum|haedar\s+nashir|abdul\s+mu'ti|gus\s+yahya|noor\s+achmad|muktamar|tanwir|milad|harlah|konsolidasi|pengurus)\b"),
    ("Organisasi Otonom, Perempuan & Pemuda (Ansor/Banser, Muslimat, Aisyiyah, IMM)", r"\b(?:gp\s+ansor|ansor|banser|muslimat|fatayat|aisyiyah|nasyiatul|pemuda\s+muhammadiyah|imm|ipm|ipnu|ippnu|pmii|kokam|nahdliyin|warga\s+muhammadiyah)\b"),
    ("Kesehatan, Amal Usaha & Ekonomi Umat (PKU, RSB & UMKM Mustahik)", r"\b(?:amal\s+usaha|aum|pku\s+muhammadiyah|rs\s+pku|rumah\s+sehat\s+baznas|klinik|kesehatan|umkm|zmart|zchicken|ekonomi\s+umat|pemberdayaan|wakaf|kururban|kurban)\b"),
    ("Kebangsaan, Moderasi, Kalender Ibadah & Akuntabilitas Publik", r"\b(?:moderasi|toleransi|kebangsaan|nkri|hisab|rukyat|ramadhan|idul\s+fitri|idul\s+adha|tambang|konsesi|politik|audit|transparansi|akuntabilitas|korupsi)\b"),
]

_INVISIBLE_CHARS_RE = re.compile(r'[\s\u200b-\u200f\u202a-\u202e\u2060\u3164\u2800\ufeff\u115f\u1160\uffa0\xa0]+')
_SOCIAL_PLATFORMS = {'Twitter', 'Instagram', 'Threads', 'TikTok'}
_URL_HANDLE_PATTERNS = [
    re.compile(r'tiktok\.com/@([^/?#]+)', re.IGNORECASE),
    re.compile(r'threads\.(?:net|com)/@([^/?#]+)', re.IGNORECASE),
    re.compile(r'youtube\.com/@([^/?#]+)', re.IGNORECASE),
    re.compile(r'instagram\.com/([^/?#]+)', re.IGNORECASE),
    re.compile(r'(?:twitter|x)\.com/([^/?#]+)', re.IGNORECASE),
]
_INVALID_URL_SEGMENTS = {'p', 'reel', 'reels', 'watch', 'photo', 'groups', 'share', 'explore', 'search', 'hashtag', 'i'}
_WORD_RE = re.compile(r"[a-z0-9']+")


def _build_fast_lookup(patterns):
    """Compiles single-word dict and multi-word phrase list for linear-time text classification."""
    single_map = {}
    phrase_list = []
    for idx, (_, pat) in enumerate(patterns):
        inner = re.sub(r'^\\b\(\?:|\)\\b$', '', pat)
        for alt in inner.split('|'):
            cleaned = alt.replace(r'\s+', ' ').strip()
            if ' ' in cleaned:
                phrase_list.append((cleaned, idx))
            elif cleaned:
                single_map.setdefault(cleaned, []).append(idx)
    return single_map, phrase_list


_REG_SINGLES, _REG_PHRASES = _build_fast_lookup(REGION_GAZETTEER)
_ISS_SINGLES, _ISS_PHRASES = _build_fast_lookup(ISSUE_PATTERNS)
_REG_PHRASE_TRIGGERS = {p.split()[0] for p, _ in _REG_PHRASES}
_ISS_PHRASE_TRIGGERS = {p.split()[0] for p, _ in _ISS_PHRASES}
_REG_NAMES = [r for r, _ in REGION_GAZETTEER]
_ISS_NAMES = [n for n, _ in ISSUE_PATTERNS]


def classify_regions_and_issues_series(text_series):
    """
    Klasifikasi wilayah (best-hit) dan klaster isu (priority-order) dalam 1 lintasan O(N),
    ~8-10x lebih cepat dibanding jutaan pemanggilan re.search per baris.
    """
    n = len(text_series)
    if n == 0:
        return [], []
    s_low = text_series.fillna('').astype(str).str.lower()
    reg_out = ["Nasional / Terpusat"] * n
    iss_out = ["Isu Umum Kelembagaan Islam"] * n

    findall = _WORD_RE.findall
    reg_singles = _REG_SINGLES
    reg_phrases = _REG_PHRASES
    reg_triggers = _REG_PHRASE_TRIGGERS
    iss_singles = _ISS_SINGLES
    iss_phrases = _ISS_PHRASES
    iss_triggers = _ISS_PHRASE_TRIGGERS
    reg_names = _REG_NAMES
    iss_names = _ISS_NAMES

    for i, txt in enumerate(s_low):
        if not txt:
            continue
        words = findall(txt)
        if not words:
            continue

        best_i = 999
        has_itrg = False
        rcounts = {}
        has_rtrg = False

        for w in words:
            ic = iss_singles.get(w)
            if ic and ic[0] < best_i:
                best_i = ic[0]
            if not has_itrg and w in iss_triggers:
                has_itrg = True

            rc = reg_singles.get(w)
            if rc:
                for r_i in rc:
                    rcounts[r_i] = rcounts.get(r_i, 0) + 1
            if not has_rtrg and w in reg_triggers:
                has_rtrg = True

        if best_i > 0 and has_itrg:
            for p, idx in iss_phrases:
                if idx < best_i and p in txt:
                    best_i = idx
        if best_i < 999:
            iss_out[i] = iss_names[best_i]

        if has_rtrg:
            for p, r_i in reg_phrases:
                if p in txt:
                    rcounts[r_i] = rcounts.get(r_i, 0) + txt.count(p)
        if rcounts:
            best_r = max(rcounts.items(), key=lambda x: (x[1], -x[0]))[0]
            reg_out[i] = reg_names[best_r]

    return reg_out, iss_out


def extract_affected_region(text):
    if not text or pd.isna(text):
        return "Nasional / Terpusat"
    t = str(text).lower()
    best_region = None
    best_hits = 0
    for reg, pat in REGION_GAZETTEER:
        hits = len(re.findall(pat, t))
        if hits > best_hits:
            best_hits = hits
            best_region = reg
    return best_region if best_region else "Nasional / Terpusat"


def extract_issue_category(text):
    if not text or pd.isna(text):
        return "Isu Umum Kelembagaan Islam"
    t = str(text).lower()
    for name, pat in ISSUE_PATTERNS:
        if re.search(pat, t):
            return name
    return "Isu Umum Kelembagaan Islam"


def get_issue_solution(issue_name):
    """Mengembalikan rekomendasi komunikasi strategis & unit penanggung jawab lintas Lembaga Islam Indonesia (NU, Muhammadiyah, BAZNAS)."""
    solutions_map = {
        "Filantropi Zakat, Kemanusiaan & Bencana (BAZNAS, LAZISMU, LAZISNU)": {
            "unit": "BAZNAS RI (BTB), LAZISMU PP Muhammadiyah & NU Care-LAZISNU",
            "sla": "12 - 24 Jam",
            "tindakan": "Publikasikan laporan penyaluran dana zakat, infak, dan bantuan kemanusiaan secara real-time lengkap dengan data penerima manfaat (mustahik) serta audit independen WTP untuk memperkuat kepercayaan muzakki.",
            "target": "Muzakki/donatur publik, Instagram, YouTube, TikTok, dan portal berita nasional."
        },
        "Pendidikan, Pesantren, Sekolah & Kampus (NU, Muh & Beasiswa BAZNAS)": {
            "unit": "Majelis Dikdasmen & Diktilitbang PP Muhammadiyah, RMI/LP Ma'arif PBNU & Divisi Pendidikan BAZNAS",
            "sla": "24 - 48 Jam",
            "tindakan": "Amplifikasi capaian prestasi santri/siswa/mahasiswa, pemerataan Beasiswa Cendekia BAZNAS, serta penguatan standar sekolah/pesantren ramah anak dan unggul digital.",
            "target": "Pelajar, wali santri/siswa, civitas akademika, TikTok, dan Instagram."
        },
        "Kelembagaan, Kepemimpinan & Konsolidasi (PBNU, PP Muh & BAZNAS RI)": {
            "unit": "Sekretariat PBNU, Sekretaris Umum PP Muhammadiyah & Humas BAZNAS RI",
            "sla": "12 - 24 Jam",
            "tindakan": "Sampaikan pernyataan resmi satu pintu (single-voice) yang menyejukkan dan berwibawa; tekankan sinergi khidmat keumatan lintas lembaga guna meredam spekulasi atau polarisasi di media sosial.",
            "target": "Pengurus wilayah/daerah, media arus utama, X/Twitter, dan Threads."
        },
        "Organisasi Otonom, Perempuan & Pemuda (Ansor/Banser, Muslimat, Aisyiyah, IMM)": {
            "unit": "PP GP Ansor/Muslimat NU & PP Aisyiyah/Pemuda Muhammadiyah/IMM",
            "sla": "12 - 24 Jam",
            "tindakan": "Kedepankan dokumentasi aksi nyata pengabdian masyarakat, pemberdayaan keluarga/perempuan, serta pendekatan dialogis kader muda untuk merespons kritik warganet secara konstruktif.",
            "target": "Komunitas pemuda, basis jamaah akar rumput, TikTok, X, dan Facebook."
        },
        "Kesehatan, Amal Usaha & Ekonomi Umat (PKU, RSB & UMKM Mustahik)": {
            "unit": "MPKU Muhammadiyah, LKNU/LPNU & Direktorat Pendayagunaan BAZNAS",
            "sla": "24 - 48 Jam",
            "tindakan": "Perluas publikasi layanan kesehatan inklusif (RS PKU, Rumah Sehat BAZNAS, klinik NU) serta kisah sukses pendampingan UMKM mustahik yang naik kelas secara mandiri.",
            "target": "Masyarakat penerima manfaat, pelaku UMKM, YouTube, Facebook, dan media daerah."
        },
        "Kebangsaan, Moderasi, Kalender Ibadah & Akuntabilitas Publik": {
            "unit": "Majelis Tarjih PP Muhammadiyah, Lembaga Bahtsul Masail/LTN PBNU & Itjen/Humas BAZNAS",
            "sla": "1 x 24 Jam",
            "tindakan": "Sajikan edukasi publik berbasis ilmu dan ukhuwah Islamiyah terkait perbedaan ijtihad/kalender ibadah, serta buka data transparansi tata kelola kebijakan strategis/ekonomi secara akuntabel.",
            "target": "Opini publik nasional, tokoh masyarakat, X/Twitter, Threads, dan portal berita."
        }
    }
    return solutions_map.get(issue_name, {
        "unit": "Tim Komunikasi Publik Lintas Lembaga (PBNU, PP Muhammadiyah & BAZNAS RI)",
        "sla": "24 - 48 Jam",
        "tindakan": "Pantau eskalasi percakapan secara berkala, lakukan verifikasi fakta lapangan bersama jaringan wilayah, dan siapkan materi komunikasi publik yang faktual, transparan, serta menyejukkan.",
        "target": "Seluruh kanal media sosial dan berita daring nasional."
    })


def fmt_val(num):
    try:
        val = float(num)
        if val >= 1_000_000:
            return f"{val/1_000_000:.1f}M"
        if val >= 1_000:
            return f"{val/1_000:.1f}K"
        return f"{int(val):,}"
    except Exception:
        return "0"


def _has_visible_alnum(text):
    cleaned = _INVISIBLE_CHARS_RE.sub(' ', str(text or '')).strip()
    return bool(re.search(r'[A-Za-z0-9]', cleaned))


def _resolve_author_info(author, handle='', url='', platform=''):
    """Resolves clean display name, falling back from blank/invisible nicknames."""
    cand = _INVISIBLE_CHARS_RE.sub(' ', str(author or '')).strip()
    h_cand = _INVISIBLE_CHARS_RE.sub(' ', str(handle or '')).strip()

    chosen = ""
    if _has_visible_alnum(cand) and cand.lower() not in ('nan', 'none', 'null', 'unknown', 'anonim'):
        chosen = cand
    elif _has_visible_alnum(h_cand) and h_cand.lower() not in ('nan', 'none', 'null', 'unknown', 'anonim'):
        chosen = h_cand
    else:
        url_str = str(url or '').strip()
        for pat in _URL_HANDLE_PATTERNS:
            m = pat.search(url_str)
            if m:
                seg = m.group(1).strip()
                if seg.lower() not in _INVALID_URL_SEGMENTS and _has_visible_alnum(seg):
                    chosen = f"@{seg.lstrip('@')}"
                    break

    if not chosen:
        chosen = "Anonim"

    plat_str = str(platform or '').strip()
    if plat_str in _SOCIAL_PLATFORMS and chosen != "Anonim":
        if chosen.startswith('@'):
            chosen = f"@{chosen.lstrip('@')}"
        elif ' ' not in chosen:
            chosen = f"@{chosen}"

    return chosen


def _get_initials(display_name):
    raw = str(display_name or '').strip().lstrip('@')
    tokens = re.findall(r'[A-Za-z0-9]+', raw)
    if not tokens:
        return "AN"
    if ' ' in raw and len(tokens) >= 2:
        return (tokens[0][0] + tokens[1][0]).upper()
    if len(tokens[0]) >= 2:
        return tokens[0][:2].upper()
    if len(tokens) >= 2:
        return (tokens[0][0] + tokens[1][0]).upper()
    return tokens[0][0].upper()


def _section_header_html(number, title, icon_name, accent_color="#0F2942", right_badge=""):
    icon_svg = get_ui_icon(icon_name, size=15, color=accent_color)
    badge_html = (
        f'<span style="font-size:10px; font-weight:700; color:#475569; background:#F1F5F9; '
        f'padding:2px 8px; border-radius:999px; border:1px solid #E2E8F0; white-space:nowrap;">{html.escape(right_badge)}</span>'
        if right_badge else ""
    )
    return (
        f'<div style="display:flex; justify-content:space-between; align-items:center; gap:8px; '
        f'padding-bottom:9px; margin-bottom:10px; border-bottom:1px solid #F1F5F9;">'
        f'<div style="display:flex; align-items:center; gap:8px; min-width:0;">'
        f'<span style="width:28px; height:28px; border-radius:7px; background:{accent_color}14; '
        f'border:1px solid {accent_color}30; display:inline-flex; align-items:center; justify-content:center; flex-shrink:0;">{icon_svg}</span>'
        f'<span style="font-size:14px; font-weight:800; color:#0F2942; line-height:1.25;">{number}. {html.escape(title)}</span>'
        f'</div>'
        f'{badge_html}'
        f'</div>'
    )


def _inject_sentiment_button_styles(selected_sent):
    """Scoped CSS styling for the 3 sentiment filter buttons with semantic borders/tints."""
    def _rule(key, border, bg, txt, is_active):
        if is_active:
            return (
                f'.st-key-{key} button {{ background:{bg} !important; border:2px solid {border} !important; '
                f'color:{txt} !important; box-shadow:0 2px 8px {border}24 !important; border-radius:10px !important; '
                f'min-height:58px !important; transition:all 0.15s ease !important; }}'
                f'.st-key-{key} button p, .st-key-{key} button span, .st-key-{key} button svg {{ color:{txt} !important; font-weight:800 !important; }}'
            )
        return (
            f'.st-key-{key} button {{ background:#FFFFFF !important; border:1px solid #E2E8F0 !important; '
            f'color:#334155 !important; border-radius:10px !important; min-height:58px !important; transition:all 0.15s ease !important; }}'
            f'.st-key-{key} button:hover {{ background:{bg} !important; border-color:{border} !important; color:{txt} !important; }}'
        )

    css = (
        "<style>"
        + _rule("btn_sent_neg", "#EF4444", "#FEF2F2", "#B91C1C", selected_sent == "Negatif")
        + _rule("btn_sent_net", "#64748B", "#F1F5F9", "#334155", selected_sent == "Netral")
        + _rule("btn_sent_pos", "#10B981", "#ECFDF5", "#047857", selected_sent == "Positif")
        + "</style>"
    )
    st.markdown(css, unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=16)
def _compute_drilldown_summary(_df_sent, cache_sig, selected_sent):
    """Aggregates issue, region, platform, and top accounts once per filter & sentiment without hashing DFs."""
    eng_sent = int(pd.to_numeric(_df_sent['total_engagement'], errors='coerce').fillna(0).sum()) if ('total_engagement' in _df_sent.columns and not _df_sent.empty) else 0
    issue_counts = _df_sent['issue_category'].astype(str).value_counts().reset_index()
    issue_counts.columns = ['Klaster Isu', 'Jumlah']

    region_counts = _df_sent['detected_region'].astype(str).value_counts().reset_index()
    region_counts.columns = ['Wilayah Terdampak', 'Jumlah']

    plat_counts = _df_sent['platform'].astype(str).value_counts().reset_index()
    plat_counts.columns = ['Platform', 'Jumlah']

    count_col = 'cleaned_content' if 'cleaned_content' in _df_sent.columns else ('content' if 'content' in _df_sent.columns else 'author')
    auth_s = _df_sent['author'].astype(str) if 'author' in _df_sent.columns else pd.Series('Anonim', index=_df_sent.index)
    plat_s = _df_sent['platform'].astype(str) if 'platform' in _df_sent.columns else pd.Series('Web', index=_df_sent.index)
    acc_raw = _df_sent.assign(_a=auth_s, _p=plat_s).groupby(['_a', '_p'], observed=True).agg(
        posts=(count_col, 'count'),
        total_eng=('total_engagement', 'sum')
    ).reset_index().sort_values(by=['total_eng', 'posts'], ascending=[False, False]).head(20)

    # Resolve invisible/blank handles cleanly on top candidates + fallback URL lookup if needed
    resolved_rows = []
    for _, r in acc_raw.iterrows():
        a_val = str(r['_a'])
        p_val = str(r['_p'])
        if not _has_visible_alnum(a_val) or a_val.lower() in ('nan', 'none', 'null', 'unknown', 'anonim'):
            match_sub = _df_sent[(auth_s == a_val) & (plat_s == p_val)].head(1)
            h_val = str(match_sub['handle'].iloc[0]) if ('handle' in match_sub.columns and len(match_sub) > 0) else ''
            u_val = str(match_sub['url'].iloc[0]) if ('url' in match_sub.columns and len(match_sub) > 0) else ''
            disp = _resolve_author_info(a_val, h_val, u_val, p_val)
        else:
            disp = _resolve_author_info(a_val, '', '', p_val)
        resolved_rows.append((disp, p_val, int(r['posts']), float(r['total_eng'])))

    # Merge any duplicate resolved display names
    merged = {}
    for disp, p_val, cnt_p, eng_p in resolved_rows:
        key = (disp, p_val)
        if key not in merged:
            merged[key] = {'_resolved_author': disp, '_plat_str': p_val, 'posts': cnt_p, 'total_eng': eng_p}
        else:
            merged[key]['posts'] += cnt_p
            merged[key]['total_eng'] += eng_p
    acc_grp = sorted(merged.values(), key=lambda x: (x['total_eng'], x['posts']), reverse=True)[:5]

    reg_options = ["Semua Wilayah Terdampak"] + sorted([str(x) for x in _df_sent['detected_region'].dropna().unique()])
    return {
        'eng_sent': eng_sent,
        'issue_counts': issue_counts,
        'region_counts': region_counts,
        'plat_counts': plat_counts,
        'acc_grp': acc_grp,
        'reg_options': reg_options,
    }


def render_tab_sentiment_drilldown(df_filtered, **kwargs):
    """
    Menampilkan tab eksplorasi sentimen multi-dimensi secara interaktif tanpa emoji.
    """
    if df_filtered.empty:
        st.warning("Tidak ada data yang tersedia untuk filter saat ini.")
        return

    df = df_filtered
    needs_reg = 'detected_region' not in df.columns
    needs_iss = 'issue_category' not in df.columns
    if needs_reg or needs_iss:
        df = df_filtered.copy()
        text_col = 'cleaned_content' if 'cleaned_content' in df.columns else ('raw_content' if 'raw_content' in df.columns else None)
        if text_col:
            reg_vals, iss_vals = classify_regions_and_issues_series(df[text_col])
            if needs_reg:
                df['detected_region'] = reg_vals
            if needs_iss:
                df['issue_category'] = iss_vals
        else:
            if needs_reg:
                df['detected_region'] = "Nasional / Terpusat"
            if needs_iss:
                df['issue_category'] = "Isu Umum Kelembagaan Islam"

    tot_all = len(df)
    sent_series = df['sentiment_name'].astype(str) if 'sentiment_name' in df.columns else pd.Series('Netral', index=df.index)
    n_neg = int((sent_series == 'Negatif').sum())
    n_net = int((sent_series == 'Netral').sum())
    n_pos = int((sent_series == 'Positif').sum())

    pct_neg = (n_neg / tot_all * 100) if tot_all > 0 else 0.0
    pct_net = (n_net / tot_all * 100) if tot_all > 0 else 0.0
    pct_pos = (n_pos / tot_all * 100) if tot_all > 0 else 0.0

    # Header Utama dengan Logo Platform
    logo_html = render_logo_badge(size=38)
    render_html(f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; padding:16px 20px; margin-bottom:16px; box-shadow:0 1px 3px rgba(15,23,42,0.04); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px;">
        <div style="display:flex; align-items:center; gap:14px; min-width:0; flex:1;">
            {logo_html}
            <div style="min-width:0;">
                <span style="display:inline-block; background:#0F2942; color:#FFFFFF; font-size:10px; font-weight:800; padding:3px 9px; border-radius:4px; letter-spacing:0.6px; margin-bottom:5px;">EKSPLORASI SENTIMEN MULTIDIMENSI</span>
                <div style="color:#0F2942; font-size:18px; font-weight:800; line-height:1.25;">Analisis Isu, Post, Akun, Platform &amp; Wilayah Terdampak</div>
                <div style="font-size:12px; color:#64748B; margin-top:3px; line-height:1.4;">Pilih kategori sentimen untuk membedah isu dominan, wilayah terdampak, kanal media, top pemengaruh, dan postingan aslinya (NU, Muhammadiyah &amp; BAZNAS).</div>
            </div>
        </div>
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:8px 14px; text-align:right; flex-shrink:0;">
            <div style="font-size:10px; font-weight:700; color:#64748B; letter-spacing:0.5px;">TOTAL KORPUS AKTIF</div>
            <div style="font-size:20px; font-weight:800; color:#0F2942; line-height:1.2;">{tot_all:,} <span style="font-size:11px; font-weight:600; color:#64748B;">post</span></div>
        </div>
    </div>
    """)

    # State switcher sentimen
    if 'active_drilldown_sent' not in st.session_state:
        st.session_state['active_drilldown_sent'] = 'Negatif'

    def _set_active_sent(val):
        st.session_state['active_drilldown_sent'] = val

    _inject_sentiment_button_styles(st.session_state['active_drilldown_sent'])

    col_btn1, col_btn2, col_btn3 = st.columns(3)
    with col_btn1:
        st.button(
            f"SENTIMEN NEGATIF  \n{n_neg:,} post ({pct_neg:.1f}%)",
            icon=":material/error_outline:",
            use_container_width=True,
            key="btn_sent_neg",
            on_click=_set_active_sent,
            args=("Negatif",),
        )
    with col_btn2:
        st.button(
            f"SENTIMEN NETRAL  \n{n_net:,} post ({pct_net:.1f}%)",
            icon=":material/remove_circle_outline:",
            use_container_width=True,
            key="btn_sent_net",
            on_click=_set_active_sent,
            args=("Netral",),
        )
    with col_btn3:
        st.button(
            f"SENTIMEN POSITIF  \n{n_pos:,} post ({pct_pos:.1f}%)",
            icon=":material/check_circle_outline:",
            use_container_width=True,
            key="btn_sent_pos",
            on_click=_set_active_sent,
            args=("Positif",),
        )

    selected_sent = st.session_state['active_drilldown_sent']
    df_sent = df[sent_series == selected_sent]

    theme_color = "#EF4444" if selected_sent == "Negatif" else ("#10B981" if selected_sent == "Positif" else "#64748B")
    theme_dark = "#B91C1C" if selected_sent == "Negatif" else ("#047857" if selected_sent == "Positif" else "#334155")
    theme_bg = "#FEF2F2" if selected_sent == "Negatif" else ("#ECFDF5" if selected_sent == "Positif" else "#F8FAFC")
    sent_icon_name = "sentiment_neg" if selected_sent == "Negatif" else ("sentiment_pos" if selected_sent == "Positif" else "sentiment_net")

    base_sig = df_filtered.attrs.get('cache_sig', (len(df), str(df['date'].min())[:10] if 'date' in df.columns and len(df) else '', str(df['date'].max())[:10] if 'date' in df.columns and len(df) else ''))
    if df_sent.empty:
        st.info(f"Tidak ada postingan bersentimen {selected_sent} pada kombinasi filter saat ini.")
        return

    summary = _compute_drilldown_summary(df_sent, base_sig, selected_sent)
    eng_sent = summary['eng_sent']
    pct_sel = (len(df_sent) / tot_all * 100) if tot_all > 0 else 0.0

    render_html(f"""
    <div style="background:{theme_bg}; border:1px solid {theme_color}35; border-left:4px solid {theme_color}; border-radius:8px; padding:10px 16px; margin:12px 0 18px 0; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <div style="display:flex; align-items:center; gap:9px; flex-wrap:wrap;">
            {get_ui_icon(sent_icon_name, size=16, color=theme_dark)}
            <span style="font-weight:800; font-size:12.5px; color:{theme_dark}; letter-spacing:0.3px;">FOKUS ANALISIS: SENTIMEN {selected_sent.upper()}</span>
            <span style="color:#475569; font-size:12px;">Menampilkan <strong>{len(df_sent):,}</strong> postingan ({pct_sel:.1f}%) dari total <strong>{tot_all:,}</strong> data korpus.</span>
        </div>
        <div style="font-size:11.5px; font-weight:700; color:#0F2942; background:#FFFFFF; border:1px solid {theme_color}30; padding:3px 10px; border-radius:999px;">
            Total Interaksi: {fmt_val(eng_sent)}
        </div>
    </div>
    """)

    # -------------------------------------------------------------
    # BAGIAN A: ISU DOMINAN & WILAYAH TERDAMPAK (2 Kolom)
    # -------------------------------------------------------------
    c_issue, c_region = st.columns([1, 1], gap="medium")
    issue_counts = summary['issue_counts']
    region_counts = summary['region_counts']

    with c_issue:
        with st.container(border=True):
            render_html(_section_header_html(1, f"Isu Dominan ({selected_sent})", "issue", theme_dark, "Klaster Kebijakan"))
            fig_issue = px.bar(
                issue_counts,
                x='Jumlah',
                y='Klaster Isu',
                orientation='h',
                text='Jumlah',
                color_discrete_sequence=[theme_color]
            )
            fig_issue.update_traces(textposition='outside', cliponaxis=False, marker_line_width=0)
            fig_issue.update_layout(
                yaxis=dict(autorange="reversed", title=None, tickfont=dict(size=11, color='#334155')),
                xaxis=dict(title=None, showgrid=True, gridcolor='#F1F5F9', tickfont=dict(size=10, color='#64748B')),
                margin=dict(l=8, r=42, t=6, b=6),
                height=260,
                font=dict(family='Plus Jakarta Sans, sans-serif'),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_issue, use_container_width=True, config={'displayModeBar': False}, key=f"drill_issue_chart_{selected_sent}")

    with c_region:
        with st.container(border=True):
            reg_color = "#DC2626" if selected_sent == "Negatif" else ("#059669" if selected_sent == "Positif" else "#2563EB")
            render_html(_section_header_html(2, f"Wilayah / Daerah Terdampak ({selected_sent})", "region", reg_color, "Top 7 Wilayah"))
            fig_region = px.bar(
                region_counts.head(7),
                x='Jumlah',
                y='Wilayah Terdampak',
                orientation='h',
                text='Jumlah',
                color_discrete_sequence=[reg_color]
            )
            fig_region.update_traces(textposition='outside', cliponaxis=False, marker_line_width=0)
            fig_region.update_layout(
                yaxis=dict(autorange="reversed", title=None, tickfont=dict(size=11, color='#334155')),
                xaxis=dict(title=None, showgrid=True, gridcolor='#F1F5F9', tickfont=dict(size=10, color='#64748B')),
                margin=dict(l=8, r=42, t=6, b=6),
                height=260,
                font=dict(family='Plus Jakarta Sans, sans-serif'),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_region, use_container_width=True, config={'displayModeBar': False}, key=f"drill_region_chart_{selected_sent}")

    # Rekomendasi Solusi Prioritas (Khusus Sentimen Negatif)
    if selected_sent == "Negatif" and not issue_counts.empty:
        top_neg_issue = str(issue_counts.iloc[0]['Klaster Isu'])
        neg_count = int(issue_counts.iloc[0]['Jumlah'])
        sol = get_issue_solution(top_neg_issue)
        sol_icon = get_ui_icon("solution", size=14, color="#B91C1C")

        render_html(f"""
        <div style="background:#FFF5F5; border:1px solid #FECACA; border-left:4px solid #DC2626; border-radius:10px; padding:14px 18px; margin:10px 0 18px 0; box-shadow:0 1px 2px rgba(220,38,38,0.05);">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; flex-wrap:wrap; gap:8px;">
                <span style="display:inline-flex; align-items:center; gap:6px; font-size:11px; font-weight:800; color:#991B1B; background:#FEE2E2; border:1px solid #FCA5A5; padding:4px 10px; border-radius:6px; letter-spacing:0.3px;">
                    {sol_icon}
                    <span>SOLUSI PRIORITAS ATAS ISU TERTINGGI: {html.escape(top_neg_issue.upper())} ({neg_count:,} Komplain)</span>
                </span>
                <span style="font-size:11px; font-weight:700; color:#991B1B; background:#FFFFFF; border:1px solid #FECACA; padding:3px 10px; border-radius:999px;">
                    Target Waktu Tanggap (SLA): {html.escape(sol['sla'])}
                </span>
            </div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:10px; margin-bottom:8px;">
                <div style="background:#FFFFFF; border:1px solid #FEE2E2; border-radius:6px; padding:8px 10px;">
                    <div style="font-size:10px; font-weight:700; color:#991B1B; text-transform:uppercase; letter-spacing:0.4px;">Penanggung Jawab</div>
                    <div style="font-size:12px; font-weight:700; color:#0F2942; margin-top:2px;">{html.escape(sol['unit'])}</div>
                </div>
                <div style="background:#FFFFFF; border:1px solid #FEE2E2; border-radius:6px; padding:8px 10px;">
                    <div style="font-size:10px; font-weight:700; color:#991B1B; text-transform:uppercase; letter-spacing:0.4px;">Fokus Wilayah / Sasaran</div>
                    <div style="font-size:12px; font-weight:600; color:#334155; margin-top:2px;">{html.escape(sol['target'])}</div>
                </div>
            </div>
            <div style="background:#FFFFFF; border:1px solid #FEE2E2; border-radius:6px; padding:9px 11px; font-size:12px; color:#1E293B; line-height:1.5;">
                <strong style="color:#991B1B;">Rencana Tindakan Cepat (Solusi):</strong> {html.escape(sol['tindakan'])}
            </div>
        </div>
        """)

    # -------------------------------------------------------------
    # BAGIAN B: PLATFORM PENYEBAR (DENGAN LOGO) & TOP AKUN PEMENGARUH
    # -------------------------------------------------------------
    c_plat, c_acc = st.columns([1, 1], gap="medium")
    plat_counts = summary['plat_counts']

    with c_plat:
        with st.container(border=True):
            render_html(_section_header_html(3, f"Kanal / Platform Penyebar ({selected_sent})", "channel", "#0F2942", "Sebaran Kanal"))
            plat_color_map = {
                'Instagram': PLATFORM_COLORS.get('instagram', '#E1306C'),
                'Facebook': PLATFORM_COLORS.get('facebook', '#1877F2'),
                'TikTok': PLATFORM_COLORS.get('tiktok', '#111827'),
                'Threads': PLATFORM_COLORS.get('threads', '#334155'),
                'Twitter': PLATFORM_COLORS.get('twitter', '#0F172A'),
                'YouTube': PLATFORM_COLORS.get('youtube', '#FF0000'),
                'News': PLATFORM_COLORS.get('news', '#0284C7'),
            }

            fig_plat = px.pie(
                plat_counts,
                names='Platform',
                values='Jumlah',
                hole=0.56,
                color='Platform',
                color_discrete_map=plat_color_map
            )
            fig_plat.update_traces(textinfo='percent', textfont=dict(size=11))
            fig_plat.update_layout(
                showlegend=False,
                margin=dict(l=8, r=8, t=4, b=4),
                height=178,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                annotations=[dict(
                    text=f"<b style='font-size:17px;color:#0F2942;'>{len(df_sent):,}</b><br><span style='font-size:10px;color:#64748B;'>Post</span>",
                    x=0.5, y=0.5, showarrow=False
                )]
            )
            st.plotly_chart(fig_plat, use_container_width=True, config={'displayModeBar': False}, key=f"drill_plat_chart_{selected_sent}")

            tot_plat_posts = max(1, int(plat_counts['Jumlah'].sum()))
            plat_pills = []
            for _, pr in plat_counts.iterrows():
                p_name = str(pr['Platform'])
                p_cnt = int(pr['Jumlah'])
                p_pct = p_cnt / tot_plat_posts * 100
                p_logo = get_platform_icon(p_name, size=14)
                plat_pills.append(
                    f'<div style="display:inline-flex; align-items:center; gap:6px; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; padding:4px 9px; font-size:11px;">'
                    f'{p_logo}'
                    f'<span style="font-weight:700; color:#0F2942;">{html.escape(p_name)}</span>'
                    f'<span style="color:#64748B; font-weight:600;">{p_cnt:,} ({p_pct:.1f}%)</span>'
                    f'</div>'
                )
            render_html(f'<div style="display:flex; flex-wrap:wrap; gap:6px; padding-top:8px; border-top:1px solid #F1F5F9;">{"".join(plat_pills)}</div>')

    with c_acc:
        with st.container(border=True):
            render_html(_section_header_html(4, f"Top Akun Pemengaruh / Paling Vokal ({selected_sent})", "users", "#0F2942", "Top 5 Engagement"))
            acc_rows = []
            for r in summary['acc_grp']:
                auth_full = str(r['_resolved_author'])
                plat = str(r['_plat_str'])
                eng = fmt_val(r['total_eng'])
                cnt = int(r['posts'])
                initials = html.escape(_get_initials(auth_full))
                plat_logo = get_platform_icon(plat, size=14)
                acc_rows.append(
                    f'<tr style="border-bottom:1px solid #F1F5F9; font-size:11.5px;">'
                    f'<td style="padding:10px 8px; max-width:190px;">'
                    f'<div style="display:flex; align-items:center; gap:8px; min-width:0;" title="{html.escape(auth_full)}">'
                    f'<span style="width:24px; height:24px; border-radius:50%; background:#0F2942; color:#FFFFFF; font-size:9.5px; font-weight:800; display:inline-flex; align-items:center; justify-content:center; flex-shrink:0;">{initials}</span>'
                    f'<span style="font-weight:700; color:#0F2942; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{html.escape(auth_full)}</span>'
                    f'</div>'
                    f'</td>'
                    f'<td style="padding:10px 8px; white-space:nowrap;">'
                    f'<span style="display:inline-flex; align-items:center; gap:6px; color:#334155; font-weight:600;">{plat_logo}<span>{html.escape(plat)}</span></span>'
                    f'</td>'
                    f'<td style="padding:10px 8px; text-align:center;">'
                    f'<span style="background:#EFF6FF; color:#2563EB; font-weight:700; font-size:11px; padding:2px 8px; border-radius:999px;">{cnt:,}</span>'
                    f'</td>'
                    f'<td style="padding:10px 8px; text-align:right; font-weight:800; color:#0F2942; white-space:nowrap;">{eng}</td>'
                    f'</tr>'
                )

            empty_row = '<tr><td colspan="4" style="padding:14px; text-align:center; color:#94A3B8; font-size:12px;">Tidak ada data akun</td></tr>'
            table_html = (
                '<div style="overflow-x:auto; border:1px solid #E2E8F0; border-radius:8px; background:#FFFFFF;">'
                '<table style="width:100%; border-collapse:collapse; table-layout:auto;">'
                '<thead>'
                '<tr style="background:#F8FAFC; border-bottom:1.5px solid #E2E8F0; font-size:10px; font-weight:800; color:#475569; letter-spacing:0.4px;">'
                '<th style="padding:10px 8px; text-align:left;">AKUN / PROFIL</th>'
                '<th style="padding:10px 8px; text-align:left;">PLATFORM</th>'
                '<th style="padding:10px 8px; text-align:center;">POST</th>'
                '<th style="padding:10px 8px; text-align:right;">ENGAGEMENT</th>'
                '</tr>'
                '</thead>'
                f'<tbody>{"".join(acc_rows) if acc_rows else empty_row}</tbody>'
                '</table>'
                '</div>'
            )
            render_html(table_html)

    # -------------------------------------------------------------
    # BAGIAN C: DAFTAR POSTINGAN NYATA (Dengan Logo Platform & Filter)
    # -------------------------------------------------------------
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    render_html(_section_header_html(5, f"Daftar Postingan Nyata ({selected_sent})", "posts", theme_dark, "Top 12 Interaksi"))

    c_search, c_reg = st.columns([1.8, 1.2], vertical_alignment="bottom")
    with c_search:
        search_q = st.text_input(
            f"Cari kata kunci dalam postingan {selected_sent}:",
            placeholder="Ketik topik, kata kunci, wilayah, atau nama akun...",
            key=f"search_drill_{selected_sent}"
        )
    with c_reg:
        selected_reg_filter = st.selectbox(
            "Filter Wilayah Terdampak:",
            summary['reg_options'],
            index=0,
            key=f"drill_reg_select_{selected_sent}"
        )

    df_display = df_sent
    if selected_reg_filter != "Semua Wilayah Terdampak":
        df_display = df_display[df_display['detected_region'].astype(str) == selected_reg_filter]

    if search_q.strip():
        tokens = [tok for tok in re.split(r'\s+', search_q.strip()) if tok]
        blob = (
            (df_display['cleaned_content'] if 'cleaned_content' in df_display.columns else pd.Series('', index=df_display.index)).fillna('').astype(str) + " "
            + (df_display['raw_content'] if 'raw_content' in df_display.columns else pd.Series('', index=df_display.index)).fillna('').astype(str) + " "
            + (df_display['author'] if 'author' in df_display.columns else pd.Series('', index=df_display.index)).fillna('').astype(str) + " "
            + df_display['detected_region'].astype(str) + " "
            + (df_display['location'] if 'location' in df_display.columns else pd.Series('', index=df_display.index)).fillna('').astype(str)
        )
        mask_q = pd.Series(True, index=df_display.index)
        for tok in tokens:
            mask_q &= blob.str.contains(tok, case=False, na=False, regex=False)
        df_display = df_display[mask_q]

    if df_display.empty:
        st.info(f"Tidak ada postingan {selected_sent} yang cocok dengan filter saat ini.")
        return

    st.caption(f"Menampilkan {min(len(df_display), 12):,} dari {len(df_display):,} postingan {selected_sent} terurut berdasarkan interaksi tertinggi.")

    df_sorted = df_display.sort_values(by='total_engagement', ascending=False).head(12)

    cols = st.columns(3)
    pin_svg = get_ui_icon("pin", size=11, color="#2563EB")
    heart_svg = get_ui_icon("heart", size=11, color="#64748B")
    share_svg = get_ui_icon("share", size=11, color="#64748B")
    ext_svg = get_ui_icon("external", size=11, color="#2563EB")

    for idx, (_, row) in enumerate(df_sorted.iterrows()):
        c = cols[idx % 3]

        raw_text = str(row.get('raw_content', row.get('cleaned_content', '')))
        sent_badge = str(row.get('sentiment_name', selected_sent))

        s_color = '#10B981' if sent_badge == 'Positif' else ('#EF4444' if sent_badge == 'Negatif' else '#64748B')
        s_bg = '#ECFDF5' if sent_badge == 'Positif' else ('#FEF2F2' if sent_badge == 'Negatif' else '#F8FAFC')

        author_disp = _resolve_author_info(
            row.get('author', ''),
            row.get('handle', ''),
            row.get('url', ''),
            row.get('platform', '')
        )
        initials = html.escape(_get_initials(author_disp))
        platform_name = str(row.get('platform', 'Web'))
        plat_logo = get_platform_icon(platform_name, size=15)

        raw_url = str(row.get('url', '')).strip()
        post_url = raw_url if (raw_url and raw_url.lower() != 'nan' and raw_url.startswith('http')) else "#"

        clean_snip = " ".join(raw_text.split())
        if len(clean_snip) > 165:
            clean_snip = clean_snip[:162].rstrip() + "..."

        likes_val = fmt_val(row.get('likes', 0))
        shares_val = fmt_val(max(row.get('shares', 0), row.get('reposts', 0)))
        date_val = html.escape(str(row.get('date_str', '')))
        reg_val = str(row.get('detected_region', 'Nasional / Terpusat'))
        loc_val = str(row.get('location', '') or '').strip()
        if loc_val.lower() in ('nan', 'none', 'null'):
            loc_val = ''
        if loc_val:
            if reg_val and reg_val != 'Nasional / Terpusat' and loc_val.lower() not in reg_val.lower() and reg_val.lower() not in loc_val.lower():
                pin_label = f"{loc_val} • {reg_val}"
            else:
                pin_label = loc_val
        else:
            pin_label = reg_val

        link_html = (
            f'<a href="{html.escape(post_url)}" target="_blank" rel="noopener noreferrer" '
            f'style="display:inline-flex; align-items:center; gap:4px; color:#2563EB; font-weight:700; '
            f'text-decoration:none; padding:3px 7px; border-radius:5px; background:#EFF6FF; border:1px solid #BFDBFE;">'
            f'<span>Buka</span>{ext_svg}</a>'
            if post_url != '#' else ''
        )

        card_html = (
            f'<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-top:3px solid {s_color}; border-radius:10px; padding:14px; margin-bottom:14px; box-shadow:0 1px 3px rgba(15,23,42,0.04); min-height:235px; display:flex; flex-direction:column; justify-content:space-between;">'
            f'<div>'
            f'<div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:10px;">'
            f'<div style="display:flex; align-items:center; gap:9px; min-width:0; flex:1;">'
            f'<div style="width:34px; height:34px; border-radius:50%; background:#0F2942; color:#FFFFFF; display:flex; align-items:center; justify-content:center; font-size:11px; font-weight:800; flex-shrink:0;">{initials}</div>'
            f'<div style="min-width:0; flex:1;">'
            f'<div style="font-size:12px; font-weight:700; color:#0F2942; line-height:1.25; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="{html.escape(author_disp)}">{html.escape(author_disp)}</div>'
            f'<div style="display:flex; align-items:center; gap:4px; font-size:10px; color:#2563EB; font-weight:600; margin-top:2px; min-width:0;" title="{html.escape(pin_label)}">'
            f'{pin_svg}<span style="white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{html.escape(pin_label)}</span>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'<div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">'
            f'<span title="{html.escape(platform_name)}" style="display:inline-flex; align-items:center;">{plat_logo}</span>'
            f'<span style="font-size:9.5px; font-weight:800; color:{s_color}; background:{s_bg}; padding:2px 7px; border-radius:4px; border:1px solid {s_color}35; white-space:nowrap;">{html.escape(sent_badge)}</span>'
            f'</div>'
            f'</div>'
            f'<div style="font-size:11.8px; color:#334155; line-height:1.5; margin-bottom:10px;">"{html.escape(clean_snip)}"</div>'
            f'</div>'
            f'<div style="border-top:1px solid #F1F5F9; padding-top:8px; display:flex; justify-content:space-between; align-items:center; font-size:10px; color:#64748B; gap:6px;">'
            f'<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">'
            f'<span style="display:inline-flex; align-items:center; gap:3px;">{heart_svg}<strong style="color:#0F2942;">{likes_val}</strong> Likes</span>'
            f'<span style="color:#CBD5E1;">&bull;</span>'
            f'<span style="display:inline-flex; align-items:center; gap:3px;">{share_svg}<strong style="color:#0F2942;">{shares_val}</strong> Shares</span>'
            f'</div>'
            f'<div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">'
            f'<span>{date_val}</span>'
            f'{link_html}'
            f'</div>'
            f'</div>'
            f'</div>'
        )
        with c:
            render_html(card_html)
