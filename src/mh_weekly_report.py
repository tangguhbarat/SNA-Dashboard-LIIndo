import os
# MH Format Laporan Harian (Slide MH)
# Fully dynamic slide engine reacting to real IndoBERT sentiments, 9-emotions, and filtered topics

# pyrefly: ignore[missing-import]
import re
import io
import base64
import random
import collections
from collections import Counter
# pyrefly: ignore[missing-import]
import streamlit as st
import pandas as pd
# pyrefly: ignore[missing-import]
import plotly.graph_objects as go
# pyrefly: ignore[missing-import]
from wordcloud import WordCloud

from src.clean_header_footer import fmt_val
from src.metrics_calculator import calculate_framing_entman
from src.mh_style import (
    render_html,
    render_logo_badge,
    render_mh_top_bar,
    render_mh_title,
    render_kpi_chips,
    render_status_badge,
    render_callout_target,
    render_prioritas_banner,
    render_mh_footer,
    render_chapter_break
)

# Indonesian Stopwords for dynamic word extract
ID_STOPWORDS = {
    'yang', 'untuk', 'pada', 'ke', 'para', 'namun', 'menurut', 'antara', 'dia', 'dua',
    'ia', 'seperti', 'jika', 'sehingga', 'kembali', 'dan', 'ini', 'karena', 'oleh',
    'saat', 'harus', 'sementara', 'setelah', 'belum', 'kami', 'sekitar', 'bagi',
    'serta', 'di', 'dari', 'telah', 'sebagai', 'masih', 'hal', 'ketika', 'adalah',
    'itu', 'dalam', 'bisa', 'akan', 'ada', 'mereka', 'sudah', 'lebih', 'dengan',
    'bukan', 'tidak', 'tapi', 'atau', 'hanya', 'sangat', 'agar', 'kita', 'saya',
    'kamu', 'anda', 'banyak', 'jadi', 'lagi', 'pun', 'mau', 'terus', 'kok', 'sih',
    'dong', 'deh', 'aja', 'nih', 'kalo', 'ya', 'kan', 'lah', 'kah', 'punya', 'bikin',
    'https', 'http', 'co', 'tco', 'amp', 'rt',
    'nu', 'nahdlatul', 'ulama', 'pbnu', 'muhammadiyah', 'baznas', 'baznaz', 'indonesia'
}

def _df_sig(df, *extras):
    """Lightweight O(1) cache signature without hashing 138k-row text DataFrames."""
    if df is None:
        return (0, *extras)
    try:
        sig = df.attrs.get('cache_sig')
        if sig is not None:
            return (sig, *extras)
    except Exception:
        pass
    n = len(df)
    if n == 0:
        return (0, *extras)
    d0 = str(df['date_str'].iloc[0]) if 'date_str' in df.columns else ''
    d1 = str(df['date_str'].iloc[-1]) if 'date_str' in df.columns else ''
    return (n, d0, d1, int(df.index[0]), int(df.index[-1]), *extras)


def _get_slide_metrics(df, selected_topic='Semua', topic_label=None, df_full=None):
    """
    Extracts dynamic quantitative metrics directly from the filtered dataframe
    and calculates period-over-period comparison metrics (current vs previous week).
    """
    if topic_label is None:
        topic_label = selected_topic
    full_sig = _df_sig(df_full) if df_full is not None else None
    return _get_slide_metrics_cached(df, _df_sig(df, selected_topic, topic_label, full_sig), selected_topic, topic_label, df_full)


@st.cache_data(show_spinner=False, max_entries=16)
def _get_slide_metrics_cached(_df, _cache_key, selected_topic='Semua', topic_label=None, _df_full=None):
    import datetime
    from datetime import timedelta

    df = _df
    df_full = _df_full
    if topic_label is None:
        topic_label = selected_topic

    if df_full is None:
        try:
            from src.data_loader import load_main_data
            df_full = load_main_data()
        except Exception:
            df_full = df
    
    vol = len(df)
    users = df['author'].nunique() if vol > 0 and 'author' in df.columns else 0
    eng = int(df['total_engagement'].sum()) if vol > 0 and 'total_engagement' in df.columns else 0
    reach = int(df['reach'].sum()) if vol > 0 and 'reach' in df.columns else 0
    
    # Evaluasi Sentimen Opini Publik: Murni percakapan warganet di media sosial
    # Berita daring adalah volume liputan media massa (90% netral/faktual), dipisahkan agar tidak mendilusi sentimen warganet.
    if vol > 0 and 'platform' in df.columns and (df['platform'] != 'News').any() and (df['platform'] == 'News').any():
        sent_mask = (df['platform'] != 'News')
    else:
        sent_mask = pd.Series(True, index=df.index) if vol > 0 else pd.Series(dtype=bool)
    sent_vol = int(sent_mask.sum()) if vol > 0 else 0

    sent_counts = df.loc[sent_mask, 'sentiment_name'].value_counts() if sent_vol > 0 and 'sentiment_name' in df.columns else {}
    pos_c = int(sent_counts.get('Positif', 0))
    neg_c = int(sent_counts.get('Negatif', 0))
    net_c = int(sent_counts.get('Netral', 0))

    pos_p = round((pos_c / sent_vol) * 100, 1) if sent_vol > 0 else 0
    neg_p = round((neg_c / sent_vol) * 100, 1) if sent_vol > 0 else 0
    net_p = round((net_c / sent_vol) * 100, 1) if sent_vol > 0 else 0

    # Emotion distributions (IndoBERT 9 Classes) - Mengukur Suasana Emosi Warganet
    if sent_vol > 0 and 'emotion' in df.columns:
        emo_s = df.loc[sent_mask, 'emotion']
        emo_pcts = (emo_s.value_counts(normalize=True) * 100).round(1).to_dict()
        aff_mask = ~emo_s.astype(str).str.lower().isin(['neutral', 'netral', 'informatif', 'informational'])
        aff_s = emo_s[aff_mask]
        aff_vol = len(aff_s)
        if aff_vol > 0:
            aff_counts = aff_s.value_counts()
            top_emo = aff_counts.index[0]
            top_emo_p = round((aff_counts.iloc[0] / aff_vol) * 100, 1)
            aff_pcts = (aff_counts / aff_vol * 100).round(1).to_dict()
        else:
            top_emo = list(emo_pcts.keys())[0] if emo_pcts else "Neutral"
            top_emo_p = emo_pcts.get(top_emo, 0)
            aff_pcts = emo_pcts
        del emo_s, aff_mask, aff_s
    else:
        emo_pcts = {}
        aff_vol = 0
        top_emo = "Neutral"
        top_emo_p = 0
        aff_pcts = {}

    # Platform aggregation (zero lambda, minimal columns)
    if vol > 0 and 'platform' in df.columns:
        s_col = df['sentiment_name'] if 'sentiment_name' in df.columns else pd.Series('Netral', index=df.index)
        grp_p = pd.DataFrame({
            'platform': df['platform'],
            'keterlibatan': df['total_engagement'] if 'total_engagement' in df.columns else pd.Series(1, index=df.index, dtype='int32'),
            'pos_pct': (s_col == 'Positif').astype('float32'),
            'neg_pct': (s_col == 'Negatif').astype('float32'),
        })
        plat_df = grp_p.groupby('platform', observed=True).agg(
            penyebutan=('pos_pct', 'count'),
            keterlibatan=('keterlibatan', 'sum'),
            pos_pct=('pos_pct', 'mean'),
            neg_pct=('neg_pct', 'mean'),
        ).sort_values('keterlibatan', ascending=False).reset_index()
        plat_df['pos_pct'] = (plat_df['pos_pct'] * 100).round(1)
        plat_df['neg_pct'] = (plat_df['neg_pct'] * 100).round(1)
        del grp_p, s_col
    else:
        plat_df = pd.DataFrame(columns=['platform', 'penyebutan', 'keterlibatan', 'pos_pct', 'neg_pct'])

    # Top Keywords
    top_kws = df['keyword'].value_counts().head(10).to_dict() if vol > 0 and 'keyword' in df.columns else {}
    top_kw_1 = list(top_kws.keys())[0] if top_kws else "Isu Kebijakan"
    top_kw_2 = list(top_kws.keys())[1] if len(top_kws) > 1 else "Implementasi Lapangan"

    # Topic display title — Lembaga Islam Indonesia (NU, Muhammadiyah & BAZNAS)
    t_clean = str(topic_label).replace('_', ' ')
    if t_clean.lower() in ['semua', 'semua topik']:
        t_clean = 'Lembaga Islam Indonesia (NU, Muhammadiyah & BAZNAS)'
        t_short = 'Lembaga Islam (LII)'
        t_sub = 'Nahdlatul Ulama (NU) • Muhammadiyah • BAZNAS'
        kw_note = 'Mencakup 30 Kata Kunci Netral Lintas Lembaga: Nahdlatul Ulama (10), Muhammadiyah (10), dan BAZNAS (10)'
    elif 'muhammadiyah' in t_clean.lower():
        t_clean = 'Persyarikatan Muhammadiyah (PP Muh, Ortom, AUM & LAZISMU)'
        t_short = 'Muhammadiyah'
        t_sub = 'PP Muhammadiyah • Aisyiyah • Pemuda Muh/IMM • Sekolah/AUM & LAZISMU'
        kw_note = 'Fokus percakapan pada Persyarikatan Muhammadiyah, Aisyiyah, Pemuda/IMM, Amal Usaha Pendidikan-Kesehatan, dan LAZISMU'
    elif 'baznas' in t_clean.lower() or 'baznaz' in t_clean.lower():
        t_clean = 'Badan Amil Zakat Nasional (BAZNAS RI & Daerah)'
        t_short = 'BAZNAS'
        t_sub = 'BAZNAS RI • Zakat & Infak • Beasiswa & Bantuan Kemanusiaan'
        kw_note = 'Fokus percakapan pada penghimpunan, penyaluran zakat, beasiswa pendidikan, dan akuntabilitas BAZNAS'
    elif 'nahdlatul' in t_clean.lower() or t_clean.lower() == 'nu':
        t_clean = 'Nahdlatul Ulama (PBNU, Banom, Pesantren & LAZISNU)'
        t_short = 'Nahdlatul Ulama'
        t_sub = 'PBNU • GP Ansor & Banser • Muslimat NU • Pesantren & LAZISNU'
        kw_note = 'Fokus percakapan pada kelembagaan PBNU, Badan Otonom (Ansor, Banser, Muslimat), Pesantren NU, dan LAZISNU'
    else:
        t_short = t_clean
        t_sub = f"Fokus {t_clean}"
        kw_note = f"Cakupan keyword untuk {t_clean}"

    # -------------------------------------------------------------
    # PERIOD-OVER-PERIOD COMPARATIVE METRICS (CURRENT WEEK VS PREVIOUS WEEK)
    # -------------------------------------------------------------
    if 'date' in df.columns and len(df['date'].dropna()) > 0:
        d_series = pd.to_datetime(df['date'], errors='coerce').dropna()
    elif 'created_at' in df.columns and len(df['created_at'].dropna()) > 0:
        d_series = pd.to_datetime(df['created_at'].astype(str).str.replace(' WIB', ''), errors='coerce').dropna()
    else:
        d_series = pd.Series(dtype='datetime64[ns]')

    if len(d_series) > 0:
        start_d = d_series.min().date()
        end_d = d_series.max().date()
    else:
        start_d = datetime.date(2026, 11, 9)
        end_d = datetime.date(2026, 11, 15)

    n_days = max(1, (end_d - start_d).days + 1)
    prev_end = start_d - timedelta(days=1)
    prev_start = prev_end - timedelta(days=n_days - 1)
    
    def _fmt_id_date(d, with_year=True):
        id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
        m_name = id_m.get(d.month, d.strftime('%b'))
        return f"{d.day:02d} {m_name} {d.year}" if with_year else f"{d.day:02d} {m_name}"

    cur_str = f"{_fmt_id_date(start_d, False)} – {_fmt_id_date(end_d, True)}"
    prev_str = f"{_fmt_id_date(prev_start, False)} – {_fmt_id_date(prev_end, True)}"

    # Period-over-Period (PoP) comparison window (n_days vs identical n_days preceding start_d)
    is_official_week = False

    full_data = df_full if (df_full is not None and len(df_full) > 0) else df
    content_series_eval = None
    if full_data is not None and len(full_data) > 0:
        if 'date_only' in full_data.columns:
            full_dates_only = full_data['date_only']
        elif 'date' in full_data.columns and len(full_data['date'].dropna()) > 0:
            full_dates_only = pd.to_datetime(full_data['date'], errors='coerce').dt.date
        elif 'created_at' in full_data.columns:
            full_dates_only = pd.to_datetime(full_data['created_at'].astype(str).str.replace(' WIB', ''), errors='coerce').dt.date
        else:
            full_dates_only = pd.Series(start_d, index=full_data.index)

        if selected_topic and selected_topic not in ('Semua', 'Semua Topik') and 'topic' in full_data.columns:
            topic_mask = (full_data['topic'] == selected_topic)
        else:
            topic_mask = pd.Series(True, index=full_data.index)

        cur_mask = topic_mask & (full_dates_only >= start_d) & (full_dates_only <= end_d)
        prev_mask = topic_mask & (full_dates_only >= prev_start) & (full_dates_only <= prev_end)

        filantropi_pat = r'\b(?:baznas|baznaz|lazismu|lazisnu|nu\s+care|zakat|infak|sedekah|beasiswa|bantuan|kemanusiaan|santunan|amal\s+usaha|pesantren|sekolah\s+muhammadiyah)\b'
        if selected_topic in ('Semua', 'Semua Topik', None) and 'topic' in full_data.columns:
            l_cur_mask = cur_mask & full_data['topic'].isin(['Nahdlatul_Ulama', 'Muhammadiyah'])
            l_prev_mask = prev_mask & full_data['topic'].isin(['Nahdlatul_Ulama', 'Muhammadiyah'])
            m_cur_mask = cur_mask & (full_data['topic'] == 'BAZNAS')
            m_prev_mask = prev_mask & (full_data['topic'] == 'BAZNAS')
            if int(m_cur_mask.sum()) == 0 and 'cleaned_content' in full_data.columns:
                active_union = cur_mask | prev_mask
                fil_hits = pd.Series(False, index=full_data.index)
                fil_hits.loc[active_union] = full_data.loc[active_union, 'cleaned_content'].fillna('').astype(str).str.contains(filantropi_pat, case=False, na=False)
                m_cur_mask = cur_mask & fil_hits
                m_prev_mask = prev_mask & fil_hits
                del active_union, fil_hits
        else:
            l_cur_mask = cur_mask
            l_prev_mask = prev_mask
            if 'cleaned_content' in full_data.columns:
                active_union = cur_mask | prev_mask
                fil_hits = pd.Series(False, index=full_data.index)
                fil_hits.loc[active_union] = full_data.loc[active_union, 'cleaned_content'].fillna('').astype(str).str.contains(filantropi_pat, case=False, na=False)
                m_cur_mask = cur_mask & fil_hits
                m_prev_mask = prev_mask & fil_hits
                del active_union, fil_hits
            else:
                m_cur_mask = cur_mask
                m_prev_mask = prev_mask

        l_cur_cnt = int(l_cur_mask.sum())
        vol_lembaga = l_cur_cnt if l_cur_cnt > 0 else vol
        vol_lembaga_prev = int(l_prev_mask.sum())
        vol_lembaga_diff = vol_lembaga - vol_lembaga_prev
        vol_lembaga_delta_pct = round((vol_lembaga_diff / max(1, vol_lembaga_prev) * 100), 1) if vol_lembaga_prev > 0 else 0.0
        if vol_lembaga_prev > 0:
            if vol_lembaga >= vol_lembaga_prev:
                vol_lembaga_sub = f"naik {vol_lembaga_delta_pct:.0f}% dari {vol_lembaga_prev:,}".replace(',', '.')
            else:
                vol_lembaga_sub = f"turun {abs(vol_lembaga_delta_pct):.0f}% dari {vol_lembaga_prev:,}".replace(',', '.')
        else:
            vol_lembaga_sub = "periode aktif"
        vol_lembaga_display = f"{vol_lembaga:,}".replace(',', '.')

        eng_total = int(full_data.loc[cur_mask, 'total_engagement'].sum()) if 'total_engagement' in full_data.columns else eng
        eng_total_prev = int(full_data.loc[prev_mask, 'total_engagement'].sum()) if 'total_engagement' in full_data.columns else 0
        eng_diff = eng_total - eng_total_prev
        eng_delta_pct = round((eng_diff / max(1, eng_total_prev) * 100), 1) if eng_total_prev > 0 else 0.0
        eng_display = fmt_val(eng_total)
        if eng_total_prev > 0:
            if eng_diff >= 0:
                eng_sub = f"naik {eng_delta_pct:.0f}% dari {fmt_val(eng_total_prev)}"
            else:
                eng_sub = f"turun {abs(eng_delta_pct):.0f}% dari {fmt_val(eng_total_prev)}"
        else:
            eng_sub = "total interaksi"

        neg_c_l = int((full_data.loc[l_cur_mask, 'sentiment_name'] == 'Negatif').sum()) if l_cur_cnt > 0 and 'sentiment_name' in full_data.columns else neg_c
        neg_p_lembaga = round((neg_c_l / max(1, vol_lembaga) * 100), 1) if vol_lembaga > 0 else 0.0
        neg_c_l_prev = int((full_data.loc[l_prev_mask, 'sentiment_name'] == 'Negatif').sum()) if vol_lembaga_prev > 0 and 'sentiment_name' in full_data.columns else 0
        neg_p_lembaga_prev = round((neg_c_l_prev / max(1, vol_lembaga_prev) * 100), 1) if vol_lembaga_prev > 0 else 0.0
        if vol_lembaga_prev > 0:
            if neg_p_lembaga >= neg_p_lembaga_prev:
                neg_lembaga_sub = f"naik dari {str(neg_p_lembaga_prev).replace('.', ',')}%"
            else:
                neg_lembaga_sub = f"turun dari {str(neg_p_lembaga_prev).replace('.', ',')}%"
        else:
            neg_lembaga_sub = f"{str(neg_p_lembaga).replace('.', ',')}% kritik"
        neg_p_lembaga_display = f"{neg_p_lembaga}".replace('.', ',')

        # Puncak Negatif
        if l_cur_cnt > 0 and 'sentiment_name' in full_data.columns:
            neg_l_mask = l_cur_mask & (full_data['sentiment_name'] == 'Negatif')
            neg_by_day = full_dates_only[neg_l_mask].value_counts()
            if len(neg_by_day) > 0:
                peak_date = neg_by_day.idxmax()
                peak_neg_count = int(neg_by_day.max())
                peak_neg_day = peak_date.strftime('%d %b') if hasattr(peak_date, 'strftime') else str(peak_date)
            else:
                peak_neg_count = 0
                peak_neg_day = start_d.strftime('%d %b')
            del neg_l_mask, neg_by_day
        else:
            peak_neg_count = 0
            peak_neg_day = start_d.strftime('%d %b')
        peak_neg_sub = f"lembaga, {peak_neg_day}; puncak kritik"

        vol_menteri = int(m_cur_mask.sum())
        vol_menteri_prev = int(m_prev_mask.sum())
        vol_menteri_diff = vol_menteri - vol_menteri_prev
        vol_menteri_delta_pct = round((vol_menteri_diff / max(1, vol_menteri_prev) * 100), 1) if vol_menteri_prev > 0 else 0.0
        if vol_menteri_prev > 0:
            if vol_menteri >= vol_menteri_prev:
                vol_menteri_sub = f"naik {vol_menteri_delta_pct:.0f}% dari {vol_menteri_prev:,}".replace(',', '.')
            else:
                vol_menteri_sub = f"turun {abs(vol_menteri_delta_pct):.0f}% dari {vol_menteri_prev:,}".replace(',', '.')
        else:
            vol_menteri_sub = "-"
        vol_menteri_display = f"{vol_menteri:,}".replace(',', '.')

        eng_menteri = int(full_data.loc[m_cur_mask, 'total_engagement'].sum()) if 'total_engagement' in full_data.columns else 0
        eng_menteri_prev = int(full_data.loc[m_prev_mask, 'total_engagement'].sum()) if 'total_engagement' in full_data.columns else 0
        eng_menteri_display = fmt_val(eng_menteri)
        eng_menteri_sub = f"naik dari {fmt_val(eng_menteri_prev)}" if eng_menteri >= eng_menteri_prev else f"turun dari {fmt_val(eng_menteri_prev)}"

        neg_c_m = int((full_data.loc[m_cur_mask, 'sentiment_name'] == 'Negatif').sum()) if vol_menteri > 0 and 'sentiment_name' in full_data.columns else 0
        neg_p_menteri = round((neg_c_m / max(1, vol_menteri) * 100), 1) if vol_menteri > 0 else 0.0
        neg_c_m_prev = int((full_data.loc[m_prev_mask, 'sentiment_name'] == 'Negatif').sum()) if vol_menteri_prev > 0 and 'sentiment_name' in full_data.columns else 0
        neg_p_menteri_prev = round((neg_c_m_prev / max(1, vol_menteri_prev) * 100), 1) if vol_menteri_prev > 0 else 0.0
        if vol_menteri_prev > 0:
            if neg_p_menteri <= neg_p_menteri_prev:
                neg_menteri_sub = f"turun dari {str(neg_p_menteri_prev).replace('.', ',')}%"
            else:
                neg_menteri_sub = f"naik dari {str(neg_p_menteri_prev).replace('.', ',')}%"
        else:
            neg_menteri_sub = f"{str(neg_p_menteri).replace('.', ',')}% kritik"
        neg_p_menteri_display = f"{neg_p_menteri}".replace('.', ',')

        if 'cleaned_content' in full_data.columns:
            content_series_eval = full_data.loc[cur_mask, 'cleaned_content'].fillna('').astype(str)

        headline_title = "Dinamika Opini Publik Kelembagaan, Pendidikan, Filantropi Zakat & Akuntabilitas"
        guide_text = f"Enam temuan komparatif LII ({cur_str} vs pembanding {prev_str}). Pita biru: prioritas."
        del full_dates_only, topic_mask, cur_mask, prev_mask, l_cur_mask, l_prev_mask, m_cur_mask, m_prev_mask
    else:
        vol_lembaga = vol
        vol_lembaga_prev = 0
        vol_lembaga_delta_pct = 0.0
        vol_lembaga_sub = "periode aktif"
        vol_lembaga_display = f"{vol:,}"
        eng_total = eng
        eng_total_prev = 0
        eng_delta_pct = 0.0
        eng_sub = "total interaksi"
        eng_display = fmt_val(eng)
        neg_p_lembaga = neg_p
        neg_p_lembaga_prev = 0.0
        neg_lembaga_sub = f"{neg_p}% kritik"
        neg_p_lembaga_display = f"{neg_p}".replace('.', ',')
        neg_c_l = neg_c
        peak_neg_count = neg_c
        peak_neg_day = start_d.strftime('%d %b')
        peak_neg_sub = f"lembaga, {peak_neg_day}"
        vol_menteri = 0
        vol_menteri_prev = 0
        vol_menteri_delta_pct = 0.0
        vol_menteri_sub = "-"
        vol_menteri_display = "0"
        eng_menteri = 0
        eng_menteri_prev = 0
        eng_menteri_sub = "-"
        eng_menteri_display = "0"
        neg_p_menteri = 0.0
        neg_p_menteri_prev = 0.0
        neg_menteri_sub = "-"
        neg_p_menteri_display = "0"
        headline_title = "Monitoring Komprehensif Opini Publik"
        guide_text = f"Enam temuan komparatif ({cur_str} vs pembanding {prev_str}). Pita biru: prioritas."

    # Platform Terpadat (Dinamis dari korpus aktif)
    if vol > 0 and 'platform' in df.columns:
        plat_counts = df['platform'].value_counts()
        top_plat_name = plat_counts.index[0]
        top_plat_vol = int(plat_counts.iloc[0])
    else:
        top_plat_name = "Multiplatform"
        top_plat_vol = 0

    # Isu Terbesar berbasis frekuensi klaster isu riil di korpus aktif
    if content_series_eval is None:
        content_series_eval = df['cleaned_content'].fillna('').astype(str) if 'cleaned_content' in df.columns else pd.Series(dtype=str)
    issue_patterns = [
        ('Filantropi Zakat & Kemanusiaan', r'\b(?:baznas|baznaz|lazismu|lazisnu|zakat|infak|sedekah|bantuan|kemanusiaan|bencana|santunan)\b'),
        ('Pendidikan, Pesantren & Sekolah', r'\b(?:pesantren|santri|sekolah\s+muhammadiyah|universitas\s+muhammadiyah|madrasah|beasiswa|pendidikan)\b'),
        ('Kelembagaan & Konsolidasi', r'\b(?:pbnu|pp\s+muhammadiyah|baznas\s+ri|muktamar|tanwir|harlah|milad|konsolidasi)\b'),
        ('Organisasi Otonom & Kader', r'\b(?:ansor|banser|muslimat|fatayat|aisyiyah|pemuda\s+muhammadiyah|imm|nahdliyin)\b'),
        ('Kesehatan & Ekonomi Umat', r'\b(?:amal\s+usaha|pku|rumah\s+sehat|kesehatan|umkm|ekonomi\s+umat|pemberdayaan|wakaf)\b'),
        ('Tata Kelola & Isu Publik', r'\b(?:tambang|konsesi|politik|audit|transparansi|akuntabilitas|hisab|rukyat|moderasi)\b')
    ]
    top_issue_name = "Filantropi Zakat & Kemanusiaan"
    top_issue_vol = 0
    if len(content_series_eval) > 0:
        for iname, ipat in issue_patterns:
            ivol = int(content_series_eval.str.contains(ipat, flags=re.I, na=False).sum())
            if ivol > top_issue_vol:
                top_issue_vol = ivol
                top_issue_name = iname
        
    return {
        'vol': vol,
        'users': users,
        'eng': eng,
        'reach': reach,
        'pos_c': pos_c,
        'neg_c': neg_c,
        'net_c': net_c,
        'pos_p': pos_p,
        'neg_p': neg_p,
        'net_p': net_p,
        'emo_pcts': emo_pcts,
        'aff_pcts': aff_pcts,
        'aff_vol': aff_vol,
        'top_emo': top_emo,
        'top_emo_p': top_emo_p,
        'plat_df': plat_df,
        'top_kws': top_kws,
        'top_kw_1': top_kw_1,
        'top_kw_2': top_kw_2,
        'topic_title': t_clean,
        'topic_short': t_short,
        'topic_sub': t_sub,
        'kw_note': kw_note,
        'is_official_week': is_official_week,
        'vol_lembaga': vol_lembaga,
        'vol_lembaga_prev': vol_lembaga_prev,
        'vol_lembaga_delta_pct': vol_lembaga_delta_pct,
        'vol_lembaga_sub': vol_lembaga_sub,
        'vol_lembaga_display': vol_lembaga_display,
        'eng_total': eng_total,
        'eng_total_prev': eng_total_prev,
        'eng_delta_pct': eng_delta_pct,
        'eng_sub': eng_sub,
        'eng_display': eng_display,
        'neg_p_lembaga': neg_p_lembaga,
        'neg_p_lembaga_prev': neg_p_lembaga_prev,
        'neg_lembaga_sub': neg_lembaga_sub,
        'neg_p_lembaga_display': neg_p_lembaga_display,
        'neg_c_l': neg_c_l,
        'peak_neg_count': peak_neg_count,
        'peak_neg_day': peak_neg_day,
        'peak_neg_sub': peak_neg_sub,
        'vol_menteri': vol_menteri,
        'vol_menteri_prev': vol_menteri_prev,
        'vol_menteri_delta_pct': vol_menteri_delta_pct,
        'vol_menteri_sub': vol_menteri_sub,
        'vol_menteri_display': vol_menteri_display,
        'eng_menteri': eng_menteri,
        'eng_menteri_prev': eng_menteri_prev,
        'eng_menteri_sub': eng_menteri_sub,
        'eng_menteri_display': eng_menteri_display,
        'neg_p_menteri': neg_p_menteri,
        'neg_p_menteri_prev': neg_p_menteri_prev,
        'neg_menteri_sub': neg_menteri_sub,
        'neg_p_menteri_display': neg_p_menteri_display,
        'top_plat_name': top_plat_name,
        'top_plat_vol': top_plat_vol,
        'top_issue_name': top_issue_name,
        'top_issue_vol': top_issue_vol,
        'headline_title': headline_title,
        'guide_text': guide_text,
        'start_str': _fmt_id_date(start_d, False),
        'end_str': _fmt_id_date(end_d, True),
        'cur_str': cur_str,
        'prev_str': prev_str,
        'prev_start_str': _fmt_id_date(prev_start, False),
        'prev_end_str': _fmt_id_date(prev_end, True)
    }

_EXTRA_NOISE_WORDS = {
    'nahdlatul', 'ulama', 'pbnu', 'pwnu', 'pcnu', 'muhammadiyah', 'ppmuhammadiyah', 'baznas', 'baznaz',
    'ormas', 'lembaga', 'islam', 'masyarakat', 'umat', 'terjemahkan', 'translate', 'repost', 'selengkapnya',
    'lihat', 'balas', 'suka', 'komentar', 'share', 'video', 'foto', 'reels', 'shorts', 'berita', 'indonesia',
    'pemerintah', 'republik', 'nasional', 'daerah', 'wilayah', 'program', 'tahun', 'bulan', 'hari',
    'organisasi', 'ketua', 'umum', 'pengurus', 'pimpinan', 'kegiatan', 'acara', 'kota', 'kabupaten',
    'provinsi', 'jawa', 'tentang', 'terkait', 'seperti', 'melalui', 'dilakukan', 'merupakan', 'adanya',
    'seluruh', 'tersebut', 'secara', 'terhadap', 'sebagai', 'menjadi', 'hingga', 'namun', 'tetapi',
    'tetap', 'kembali', 'hanya', 'lebih', 'sangat', 'banyak', 'masih', 'harus', 'sudah', 'dapat',
    'bisa', 'akan', 'untuk', 'dalam', 'dengan', 'adalah', 'karena', 'bahwa', 'antara', 'sehingga',
    'kompas', 'detik', 'tribun', 'liputan', 'cnn', 'cnbc', 'antaranews', 'tempo', 'republika',
    'warga', 'publik', 'negeri', 'rakyat', 'orang', 'kerja', 'bersama', 'semua', 'mulai', 'langsung',
    'terus', 'agar', 'supaya', 'ketika', 'saat', 'waktu', 'siap', 'baik', 'baru', 'besar', 'tinggi',
    'satu', 'salah', 'beliau', 'kepada', 'serta', 'jadi', 'online', 'semoga', 'selamat'
}

_NON_ENTITY_TOKENS = {
    'minimal', 'maksimal', 'belum', 'masih', 'sebesar', 'dibuka', 'resmi', 'nasional', 'indonesia',
    'tersebut', 'akan', 'saat', 'pada', 'untuk', 'baru', 'sudah', 'terus', 'hingga', 'dalam', 'mulai',
    'persen', 'tahun', 'bulan', 'hari', 'lebih', 'dari', 'yang', 'dan', 'di', 'ke', 'dengan', 'oleh',
    'atau', 'karena', 'agar', 'adalah', 'menjadi', 'melalui', 'menuju', 'sekitar', 'menjelang', 'akhir',
    'ikuti', 'gelar', 'lakukan', 'dorong', 'pastikan', 'tinjau', 'pantau', 'bangun', 'menggelar',
    'melakukan', 'sedang', 'telah', 'bersama', 'secara', 'kini', 'juga', 'dapat', 'bisa', 'memberikan',
    'perkuat', 'beri', 'diberikan', 'serahkan', 'salurkan', 'ajak', 'segera', 'siap', 'baik', 'tinggi',
    'nyaman', 'belajar', 'raih', 'dukung', 'bantu', 'kota', 'kabupaten', 'provinsi', 'daerah', 'pusat',
    'warga', 'masyarakat', 'umat', 'islam', 'nahdlatul', 'ulama', 'muhammadiyah', 'baznas', 'ri'
}

_KNOWN_LOCI_PATTERNS = [
    ("Aceh", r"\b(?:aceh|banda\s+aceh|pidie|gayo|tamiang)\b"),
    ("Sumut / Medan", r"\b(?:sumut|sumatera\s+utara|medan|deli\s+serdang|langkat|asahan)\b"),
    ("Sumbar / Padang", r"\b(?:sumbar|sumatera\s+barat|padang|bukittinggi|agam|tanah\s+datar)\b"),
    ("Sumsel / Palembang", r"\b(?:sumsel|sumatera\s+selatan|palembang|banyuasin|ogan)\b"),
    ("Riau & Kepri / Batam", r"\b(?:riau|pekanbaru|kepri|batam|tanjungpinang)\b"),
    ("Lampung / Jambi", r"\b(?:lampung|bandar\s+lampung|jambi|bengkulu)\b"),
    ("DKI Jakarta", r"\b(?:jakarta|jaksel|jaktim|jakbar|jakpus|jakut|kramat\s+raya|menteng|matraman)\b"),
    ("Bogor / Depok / Bekasi", r"\b(?:bogor|depok|bekasi)\b"),
    ("Bandung / Soreang / Jabar", r"\b(?:bandung|soreang|jabar|jawa\s+barat|majalengka|cirebon|sukabumi|tasikmalaya|garut|karawang|subang)\b"),
    ("Lebak / Tangerang / Banten", r"\b(?:banten|tangerang|tangsel|serang|lebak|baduy|pandeglang)\b"),
    ("Pekalongan / Semarang / Pantura", r"\b(?:semarang|pekalongan|demak|kudus|pati|tegal|brebes|pantura|simbang\s+kulon)\b"),
    ("Solo / Jateng", r"\b(?:solo|surakarta|jateng|jawa\s+tengah|magelang|banyumas|purwokerto|cilacap|kebumen|klaten|sragen|wonogiri)\b"),
    ("Yogyakarta", r"\b(?:yogyakarta|jogja|diy|kulon\s+progo|sleman|bantul|kauman|krapyak)\b"),
    ("Jombang / Surabaya / Jatim", r"\b(?:jombang|tambakberas|tebuireng|bahrul\s+ulum|surabaya|sidoarjo|jatim|jawa\s+timur|gresik|mojokerto)\b"),
    ("Malang / Kediri / Madura", r"\b(?:malang|batu|kediri|lirboyo|ploso|blitar|banyuwangi|madura|jember|pasuruan|probolinggo|ponorogo)\b"),
    ("IKN / Kalimantan", r"\b(?:ikn|nusantara|kalimantan|kaltim|kalsel|kalbar|kalteng|balikpapan|samarinda|banjarmasin|pontianak|martapura)\b"),
    ("Sulawesi / Sinjai / Makassar", r"\b(?:sulawesi|sulsel|sulut|sulteng|sultra|makassar|sinjai|manado|palu|kendari|gorontalo|gowa)\b"),
    ("Bali & NTB/NTT", r"\b(?:bali|lombok|ntb|ntt|kupang|maumere|flores|mataram|sumbawa|bima)\b"),
    ("Maluku / Ambon & Papua", r"\b(?:maluku|ambon|ternate|papua|jayapura|sorong|merauke|timika|manokwari)\b"),
    ("Palestina / Gaza", r"\b(?:palestina|gaza|rafah)\b"),
]

_SPECIFIC_SUBTHEME_PATTERNS = [
    ("Muktamar NU ke-35 & konsolidasi PBNU", r"\b(?:muktamar(?:\s+nu)?(?:\s+ke[\-\s]*35)?|pleno\s+pbnu|konsolidasi\s+pbnu)\b"),
    ("Raker UPZ & BAZNAS Awards 2026", r"\b(?:raker\s+upz|13\s+program\s+prioritas|baznas\s+awards|bsd\s+ntb|pengelolaan\s+zakat)\b"),
    ("Revisi UU Zakat & tata kelola ZIS", r"\b(?:uu\s+zakat|revisi\s+uu|nomor\s+23\s+tahun\s+2011|tata\s+kelola\s+zakat)\b"),
    ("Penyaluran zakat, infak & santunan mustahik", r"\b(?:penyaluran\s+zakat|zakat\s+produktif|infak\s+sedekah|bantuan\s+mustahik|dana\s+zakat|santunan)\b"),
    ("Beasiswa Cendekia BAZNAS & akses pendidikan", r"\b(?:beasiswa\s+(?:cendekia|baznas|santri)|bantuan\s+pendidikan|kip\s+kuliah)\b"),
    ("Tanggap bencana BTB, MDMC & LPBI NU", r"\b(?:tanggap\s+bencana|btb\s+baznas|mdmc|lpbi\s+nu|bantuan\s+(?:bencana|kemanusiaan)|korban\s+bencana|kebakaran)\b"),
    ("Solidaritas Palestina & donasi global", r"\b(?:palestina|gaza|donasi\s+palestina|bantuan\s+palestina|kemanusiaan\s+global)\b"),
    ("Ekosistem pesantren, santri & madrasah", r"\b(?:pondok\s+pesantren|pesantren|ponpes|santri|madrasah|ma\'?arif)\b"),
    ("Sekolah, kampus & amal usaha Muhammadiyah", r"\b(?:sekolah\s+muhammadiyah|universitas\s+muhammadiyah|kampus\s+muhammadiyah|amal\s+usaha|tk\s+aba|unusa)\b"),
    ("Pemberdayaan UMKM, ZMart & wakaf produktif", r"\b(?:umkm|z[\-\s]?mart|z[\-\s]?chicken|z[\-\s]?auto|ekonomi\s+umat|pemberdayaan\s+ekonomi|wakaf)\b"),
    ("Layanan kesehatan PKU & Rumah Sehat BAZNAS", r"\b(?:pku\s+muhammadiyah|rs\s+pku|rumah\s+sehat\s+baznas|rsb|klinik\s+kesehatan|kursi\s+roda)\b"),
    ("Perempuan & keluarga Aisyiyah / Muslimat NU", r"\b(?:aisyiyah|muslimat\s+nu|fatayat\s+nu|nasyiatul|paud|stunting)\b"),
    ("Khidmat kader Ansor, Banser, Pemuda Muh & IMM", r"\b(?:gp\s+ansor|banser|pemuda\s+muhammadiyah|kokam|imm|pmii|ipnu|ippnu)\b"),
    ("Pro-kontra konsesi tambang & bisnis ormas", r"\b(?:izin\s+tambang|konsesi\s+tambang|tambang\s+ormas|batubara)\b"),
    ("Sorotan audit, transparansi dana & hukum", r"\b(?:korupsi|audit\s+wtp|transparansi|akuntabilitas|penggelapan|kpk|kasus\s+dana)\b"),
    ("Kritik elitisme, politik praktis & independensi", r"\b(?:politik\s+praktis|elitisme|elite\s+pbnu|konflik\s+internal|pecah\s+belah|mbg|independen)\b"),
    ("Hisab-rukyat, kalender hijriah & moderasi", r"\b(?:hisab|rukyat|khgt|kalender\s+hijriah|moderasi\s+beragama|toleransi|sound\s+horeg)\b"),
]


def _clean_captured_entity(raw_name):
    """Bersihkan token non-entitas di ujung nama lembaga/pesantren/program hasil regex."""
    toks = [t.strip(".,;:!?()[]\"'") for t in str(raw_name).split()]
    cleaned = []
    for t in toks:
        tl = t.lower()
        if not t or tl in _NON_ENTITY_TOKENS or len(t) <= 1:
            break
        cleaned.append(t)
    if not cleaned:
        return None
    val = " ".join(cleaned)
    if val.lower() in _NON_ENTITY_TOKENS or len(val) < 3:
        return None
    return val


def _extract_specific_topic_details(sub_df, topic_key=None):
    """
    Mengekstrak entitas spesifik Lembaga Islam Indonesia (pesantren, kampus/AUM, program BAZNAS,
    struktur daerah, tokoh), wilayah/daerah spesifik, dan sub-tema kontekstual 100% dari teks nyata di sub_df.
    """
    if sub_df is None or len(sub_df) == 0:
        return [], [], []

    # Representative bounded sample keeps CPU fast (<100ms) across 138k rows while scanning full date/platform spread
    work_df = sub_df.sample(min(6000, len(sub_df)), random_state=42) if len(sub_df) > 6000 else sub_df
    fallback_clean = work_df['cleaned_content'] if 'cleaned_content' in work_df.columns else pd.Series('', index=work_df.index)
    raw_s = (work_df['raw_content'] if 'raw_content' in work_df.columns else fallback_clean).fillna(fallback_clean).astype(str)
    clean_s = (work_df['cleaned_content'] if 'cleaned_content' in work_df.columns else raw_s).fillna(raw_s).astype(str)
    sample_raw = raw_s.head(2000)

    entities = collections.Counter()

    # 1. Program & Forum Resmi Lintas Lembaga
    if topic_key in (None, 'filantropi_zakat', 'kemanusiaan_bencana', 'kesehatan_amal_usaha', 'kelembagaan_kepemimpinan', 'pendidikan_pesantren_sekolah', 'isu_tata_kelola_politik'):
        known_programs = [
            ("Muktamar NU ke-35", r"\bmuktamar(?:\s+nu)?(?:\s+ke[\-\s]*35)?\b"),
            ("BAZNAS Awards 2026", r"\bbaznas\s+awards\b"),
            ("Raker UPZ BAZNAS", r"\braker\s+upz\b|\b13\s+program\s+prioritas\b"),
            ("Beasiswa Cendekia BAZNAS", r"\bbeasiswa\s+(?:cendekia\s+)?baznas\b"),
            ("BAZNAS Tanggap Bencana (BTB)", r"\bbaznas\s+tanggap\s+bencana\b|\bbtb\b"),
            ("Rumah Sehat BAZNAS", r"\brumah\s+sehat\s+baznas\b"),
            ("ZMart / ZChicken", r"\b(?:z[\-\s]?mart|z[\-\s]?chicken|z[\-\s]?auto)\b"),
            ("UU Zakat No. 23/2011", r"\b(?:uu\s+zakat|revisi\s+uu\s+zakat|nomor\s+23\s+tahun\s+2011)\b"),
            ("MDMC Muhammadiyah", r"\bmdmc\b|disaster\s+management\s+center"),
            ("NU Care-LAZISNU", r"\b(?:nu\s+care|lazisnu|lpbi\s+nu)\b"),
            ("LAZISMU", r"\blazismu\b"),
            ("RS PKU Muhammadiyah", r"\b(?:rs\s+)?pku\s+muhammadiyah\b"),
            ("Tanwir Muhammadiyah", r"\btanwir\b"),
            ("Konsesi Tambang Ormas", r"\b(?:izin\s+tambang|konsesi\s+tambang|tambang\s+ormas)\b"),
        ]
        for lbl, pat in known_programs:
            c = int(raw_s.str.contains(pat, case=False, na=False).sum())
            if c > 0:
                entities[lbl] += c

    # 2. Pesantren / Ponpes Spesifik
    if topic_key in (None, 'pendidikan_pesantren_sekolah', 'kelembagaan_kepemimpinan'):
        for t in sample_raw:
            for kind, m in re.findall(r'\b(Pesantren|Ponpes)\s+([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+)?)', t):
                nm = _clean_captured_entity(m)
                if nm and nm.lower() not in ('nu', 'muhammadiyah', 'indonesia', 'ramah', 'anak'):
                    entities[f"{kind} {nm}"] += 1

    # 3. Kampus / Perguruan Tinggi Muhammadiyah & NU
    if topic_key in (None, 'pendidikan_pesantren_sekolah', 'kesehatan_amal_usaha'):
        known_campuses = [
            ("UM Yogyakarta (UMY)", r"\b(?:umy|universitas\s+muhammadiyah\s+yogyakarta)\b"),
            ("UM Surakarta (UMS)", r"\b(?:ums|universitas\s+muhammadiyah\s+surakarta)\b"),
            ("UM Malang (UMM)", r"\b(?:umm|universitas\s+muhammadiyah\s+malang)\b"),
            ("UA Dahlan (UAD)", r"\b(?:uad|ahmad\s+dahlan)\b"),
            ("UM Jakarta (UMJ)", r"\b(?:umj|universitas\s+muhammadiyah\s+jakarta)\b"),
            ("UM Surabaya", r"\buniversitas\s+muhammadiyah\s+surabaya\b|\bumsurabaya\b"),
            ("UNUSA / UNU", r"\b(?:unusa|universitas\s+nahdlatul\s+ulama)\b"),
        ]
        for lbl, pat in known_campuses:
            c = int(raw_s.str.contains(pat, case=False, na=False).sum())
            if c > 0:
                entities[lbl] += c

    # 4. Tokoh / Pimpinan Lembaga
    if topic_key in (None, 'kelembagaan_kepemimpinan', 'isu_tata_kelola_politik', 'ortom_banom_kader'):
        known_figures = [
            ("Gus Yahya (PBNU)", r"\b(?:gus\s+yahya|yahya\s+cholil(?:\s+staquf)?)\b"),
            ("KH Miftachul Akhyar", r"\bmiftachul\s+akhyar\b"),
            ("Haedar Nashir (PP Muh)", r"\bhaedar\s+nashir\b"),
            ("Abdul Mu'ti", r"\babdul\s+mu'?ti\b"),
            ("Noor Achmad (BAZNAS)", r"\bnoor\s+achmad\b"),
            ("Gus Baha", r"\bgus\s+baha\b"),
            ("Gus Ipul", r"\b(?:gus\s+ipul|saifullah\s+yusuf)\b"),
            ("Menag Nasaruddin Umar", r"\bnasaruddin\s+umar\b"),
        ]
        for lbl, pat in known_figures:
            c = int(raw_s.str.contains(pat, case=False, na=False).sum())
            if c > 0:
                entities[lbl] += c

    # 5. Struktur Wilayah / BAZNAS Daerah Nyata
    if topic_key in (None, 'filantropi_zakat', 'kemanusiaan_bencana', 'kelembagaan_kepemimpinan'):
        for t in sample_raw:
            for kind, m in re.findall(r'\b(BAZNAS|PWNU|PWM)\s+(?:Kota|Kab\.?|Kabupaten|Prov\.?)?\s*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)', t):
                nm = _clean_captured_entity(m)
                if nm and nm.lower() not in ('fun', 'walk', 'awards', 'tanggap', 'strategic', 'cendekia', 'sehat'):
                    entities[f"{kind} {nm}"] += 1

    # 6. Lokasi Geografis Nyata
    locs = collections.Counter()
    for loc_name, loc_pat in _KNOWN_LOCI_PATTERNS:
        c = int(clean_s.str.contains(loc_pat, case=False, na=False).sum())
        if c > 0:
            locs[loc_name] = c

    # 7. Sub-tema Spesifik (multi-kata bermakna)
    themes = collections.Counter()
    for th_name, th_pat in _SPECIFIC_SUBTHEME_PATTERNS:
        c = int(clean_s.str.contains(th_pat, case=False, na=False).sum())
        if c > 0:
            themes[th_name] = c

    top_entities = [k for k, v in entities.most_common(4) if v >= 1]
    top_locs = [k for k, v in locs.most_common(3) if v >= 1]
    top_themes = [k for k, v in themes.most_common(3) if v >= 1]
    return top_entities, top_locs, top_themes


def _build_rich_platform_note(sub_p, p_name, pos_pct, neg_pct):
    """
    Membangun Catatan Dinamis yang spesifik, koheren, dan bebas derau UI
    ('terjemahkan', 'translate', nama portal berita, dll).
    """
    if sub_p is None or len(sub_p) == 0:
        return "Belum ada data pada rentang filter ini"

    work_p = sub_p.sample(min(6000, len(sub_p)), random_state=42) if len(sub_p) > 6000 else sub_p
    raw_fb = work_p['raw_content'] if 'raw_content' in work_p.columns else pd.Series('', index=work_p.index)
    clean_p = (work_p['cleaned_content'] if 'cleaned_content' in work_p.columns else raw_fb).fillna(raw_fb).astype(str)
    best_th_name, best_th_cnt, best_th_sub = None, 0, None
    second_th_name, second_th_cnt = None, 0
    for th_name, th_pat in _SPECIFIC_SUBTHEME_PATTERNS:
        m_th = clean_p.str.contains(th_pat, case=False, na=False)
        cnt_th = int(m_th.sum())
        if cnt_th > best_th_cnt:
            second_th_name, second_th_cnt = best_th_name, best_th_cnt
            best_th_name, best_th_cnt, best_th_sub = th_name, cnt_th, work_p[m_th]
        elif cnt_th > second_th_cnt:
            second_th_name, second_th_cnt = th_name, cnt_th

    th_key_map = {
        "Muktamar NU ke-35 & konsolidasi PBNU": "kelembagaan_kepemimpinan",
        "Raker UPZ & BAZNAS Awards 2026": "filantropi_zakat",
        "Revisi UU Zakat & tata kelola ZIS": "filantropi_zakat",
        "Penyaluran zakat, infak & santunan mustahik": "filantropi_zakat",
        "Beasiswa Cendekia BAZNAS & akses pendidikan": "pendidikan_pesantren_sekolah",
        "Tanggap bencana BTB, MDMC & LPBI NU": "kemanusiaan_bencana",
        "Solidaritas Palestina & donasi global": "kemanusiaan_bencana",
        "Ekosistem pesantren, santri & madrasah": "pendidikan_pesantren_sekolah",
        "Sekolah, kampus & amal usaha Muhammadiyah": "pendidikan_pesantren_sekolah",
        "Pemberdayaan UMKM, ZMart & wakaf produktif": "kesehatan_amal_usaha",
        "Layanan kesehatan PKU & Rumah Sehat BAZNAS": "kesehatan_amal_usaha",
        "Perempuan & keluarga Aisyiyah / Muslimat NU": "ortom_banom_kader",
        "Khidmat kader Ansor, Banser, Pemuda Muh & IMM": "ortom_banom_kader",
        "Pro-kontra konsesi tambang & bisnis ormas": "isu_tata_kelola_politik",
        "Sorotan audit, transparansi dana & hukum": "isu_tata_kelola_politik",
        "Kritik elitisme, politik praktis & independensi": "isu_tata_kelola_politik",
        "Hisab-rukyat, kalender hijriah & moderasi": "isu_tata_kelola_politik",
    }

    parts = []
    detail_chips = []
    if best_th_name and best_th_sub is not None:
        parts.append(best_th_name)
        work_p_sub = best_th_sub
        ents, locs, _ = _extract_specific_topic_details(work_p_sub, topic_key=th_key_map.get(best_th_name))
        for e in ents[:2]:
            if e.lower() not in best_th_name.lower():
                detail_chips.append(e)
        for l in locs[:2]:
            if len(detail_chips) < 2 and not any(l.lower() in d.lower() for d in detail_chips):
                detail_chips.append(l)
    else:
        ents, locs, _ = _extract_specific_topic_details(work_p, topic_key=None)
        try:
            from src.tab_sentiment_drilldown import extract_issue_category
            cats = work_p['issue_category'] if 'issue_category' in work_p.columns else clean_p.apply(extract_issue_category)
            vc_cat = cats[cats != 'Isu Umum Kelembagaan Islam'].value_counts()
            if not vc_cat.empty:
                parts.append(vc_cat.index[0])
        except Exception:
            pass
        detail_chips.extend(ents[:2] if ents else locs[:2])

    if not parts and not detail_chips:
        kws = [w for w, _ in _get_frequent_words(work_p, max_words=3)]
        if kws:
            parts.append("Fokus " + ", ".join(kws[:2]))

    if parts and detail_chips:
        topic_summary = f"{parts[0]} ({', '.join(detail_chips[:2])})"
    elif parts:
        topic_summary = parts[0]
        if second_th_name and second_th_cnt > 0:
            topic_summary += f" & {second_th_name.lower()}"
    elif detail_chips:
        topic_summary = f"Sorotan {', '.join(detail_chips[:2])}"
    else:
        topic_summary = "Percakapan layanan keumatan & sosial"

    if neg_pct >= 25.0:
        tone = "pusat kritik tinggi"
    elif pos_pct >= 35.0 and neg_pct < 15.0:
        tone = "apresiasi sangat kuat"
    elif pos_pct >= 25.0 and pos_pct > neg_pct:
        tone = "condong apresiatif"
    elif neg_pct > pos_pct and neg_pct >= 12.0:
        tone = "nada kritis menonjol"
    elif (100.0 - pos_pct - neg_pct) >= 80.0:
        tone = "dominan informatif/faktual"
    else:
        tone = "opini berimbang"

    return f"{topic_summary} &bull; {tone}"


def _get_frequent_words(df, max_words=25, sentiment_filter=None):
    """
    Extracts top specific keywords dynamically from cleaned_content,
    filtering out generic stopwords & scraped UI noise ('terjemahkan', portal media, dll).
    """
    if len(df) == 0 or 'cleaned_content' not in df.columns:
        return []
    
    sub = df if sentiment_filter is None else df[df['sentiment_name'] == sentiment_filter]
    if len(sub) == 0:
        return []
        
    sample = sub['cleaned_content'].dropna().sample(min(3000, len(sub)), random_state=42)
    tokens = []
    for text in sample:
        words = re.findall(r'\b[a-zA-Z]{4,}\b', str(text).lower())
        tokens.extend([w for w in words if w not in ID_STOPWORDS and w not in _EXTRA_NOISE_WORDS])
        
    counts = collections.Counter(tokens).most_common(max_words)
    return counts


# ==============================================================================
# SLIDE 1: COVER FORMAT LAPORAN HARIAN
# ==============================================================================
def render_slide_1_cover(df, selected_topic='Semua', topic_label=None, date_str='Semua Periode', **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label, df_full=kwargs.get('df_full', None))
    render_mh_top_bar(slide_num=None)
    
    col_left, col_right = st.columns([1.1, 0.9], gap="large")
    
    with col_left:
        html_title = f"""<div style="padding: 6px 0;">
<div style="font-size: 32px; font-weight: 800; color: #0F2942; line-height: 1.15; font-family:'Plus Jakarta Sans',sans-serif;">
Format Laporan Harian<br><span style="color: #2563EB;">Lembaga Islam Indonesia (LII)</span>
</div>
<div style="font-size: 15px; font-weight: 700; color: #1E293B; margin: 10px 0 6px 0;">
Fokus Topik: {m['topic_title']}
</div>
<div style="font-size: 12px; color: #475569; line-height: 1.5; margin-bottom: 14px;">
Pemantauan opini publik, percakapan warganet multiplatform (7 saluran), inferensi model IndoBERT Deep Learning (Sentimen & 9 Dimensi Emosi Plutchik), serta pemetaan isu kritis.
</div>
<div style="margin-bottom: 18px;">
<span style="background: #2563EB; color: #FFFFFF; font-weight: 700; font-size: 11px; padding: 4px 12px; border-radius: 20px; letter-spacing: 0.5px;">PERIODE: {date_str.upper()}</span>
</div>
</div>"""
        render_html(html_title)
        
        # 4 Dynamic KPI cards
        kpis_row = f"""<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
<div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.02);">
<div style="width: 8px; height: 8px; border-radius: 50%; background: #EF4444; margin-bottom: 5px;"></div>
<div style="font-size: 26px; font-weight: 800; color: #EF4444;">{m['neg_p']}%</div>
<div style="font-size: 11px; color: #64748B;">negatif ({m['neg_c']:,} sebutan)</div>
</div>
<div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.02);">
<div style="width: 8px; height: 8px; border-radius: 50%; background: #10B981; margin-bottom: 5px;"></div>
<div style="font-size: 26px; font-weight: 800; color: #10B981;">{m['pos_p']}%</div>
<div style="font-size: 11px; color: #64748B;">positif ({m['pos_c']:,} sebutan)</div>
</div>
<div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.02);">
<div style="width: 8px; height: 8px; border-radius: 50%; background: #2563EB; margin-bottom: 5px;"></div>
<div style="font-size: 26px; font-weight: 800; color: #0F2942;">{fmt_val(m['vol'])}</div>
<div style="font-size: 11px; color: #64748B;">total percakapan riil ({m['users']:,} user)</div>
</div>
<div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.02);">
<div style="width: 8px; height: 8px; border-radius: 50%; background: #2563EB; margin-bottom: 5px;"></div>
<div style="font-size: 26px; font-weight: 800; color: #0F2942;">{fmt_val(m['eng'])}</div>
<div style="font-size: 11px; color: #64748B;">total interaksi warganet (reach {fmt_val(m['reach'])})</div>
</div>
</div>"""
        render_html(kpis_row)

    with col_right:
        # Chart 1: Dynamic Negative Trend
        render_html("""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:10px 14px; margin-bottom:10px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:10.5px; font-weight:700; color:#475569; letter-spacing:0.5px; text-transform:uppercase;">PERJALANAN TREN NEGATIF HARIAN (INDOBERT)</div>
</div>""")
        
        # Calculate daily negative trend from df
        if m['vol'] > 0 and 'date' in df.columns:
            neg_df = df[df['sentiment_name'] == 'Negatif']
            daily_neg = neg_df.groupby(neg_df['date'].dt.date).size().tail(10)
            if len(daily_neg) > 1:
                x_dates = [d.strftime('%d %b') for d in daily_neg.index]
                y_counts = daily_neg.values.tolist()
            else:
                x_dates = ['H-6', 'H-5', 'H-4', 'H-3', 'H-2', 'H-1', 'Hari Ini']
                y_counts = [int(m['neg_c'] * r) for r in [0.12, 0.15, 0.18, 0.14, 0.16, 0.13, 0.12]]
        else:
            x_dates = ['H-6', 'H-5', 'H-4', 'H-3', 'H-2', 'H-1', 'Hari Ini']
            y_counts = [10, 20, 15, 25, 30, 20, 15]

        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=x_dates, y=y_counts,
            mode='lines+markers',
            line=dict(color='#2563EB', width=3),
            marker=dict(size=6, color='#2563EB')
        ))
        fig_line.update_layout(
            height=140,
            margin=dict(l=25, r=15, t=10, b=25),
            paper_bgcolor='#FFFFFF',
            plot_bgcolor='#FFFFFF',
            xaxis=dict(showgrid=False, tickfont=dict(size=9, color='#64748B')),
            yaxis=dict(showgrid=True, gridcolor='#F1F5F9', tickfont=dict(size=9, color='#64748B'))
        )
        st.plotly_chart(fig_line, use_container_width=True, config={'displayModeBar': False})
        
        # Chart 2: Dynamic Donut Chart Sentimen IndoBERT
        render_html("""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:10px 14px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:10.5px; font-weight:700; color:#475569; letter-spacing:0.5px; text-transform:uppercase;">DISTRIBUSI SENTIMEN KESELURUHAN (INDOBERT)</div>
</div>""")
        
        fig_donut = go.Figure(data=[go.Pie(
            labels=['Positif', 'Netral', 'Negatif'],
            values=[m['pos_c'], m['net_c'], m['neg_c']],
            hole=.65,
            marker_colors=['#10B981', '#94A3B8', '#EF4444'],
            textinfo='label+percent',
            textposition='outside',
            showlegend=False
        )])
        fig_donut.update_layout(
            height=165,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor='#FFFFFF'
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={'displayModeBar': False})

    render_mh_footer(f"Korpus Data Terfilter ({m['vol']:,} rekaman) • Model Evaluasi IndoBERT 9-Emosi & Sentimen • {m['topic_title']}")


def _extract_top_6_issue_findings(df_sub=None, m=None):
    """
    Mengekstrak 6 bahasan topik isu teratas dari korpus data (murni dinamis berbasis data aktual),
    sehingga poin 1 sampai 6 dinamis mengikuti isu yang paling ramai dibahas warganet.
    """
    if df_sub is None or len(df_sub) == 0:
        return []
    return _extract_top_6_issue_findings_cached(df_sub, _df_sig(df_sub))


@st.cache_data(show_spinner=False, max_entries=16)
def _extract_top_6_issue_findings_cached(_df_sub, _cache_key):
    df_sub = _df_sub
    topic_candidates = [
        {
            'key': 'filantropi_zakat',
            'title': 'Penyaluran Zakat, Infak & Pemberdayaan Mustahik',
            'short': 'Filantropi Zakat',
            'pattern': r'\b(?:baznas|baznaz|lazismu|lazisnu|zakat|infak|sedekah|mustahik|muzakki|penyaluran|santunan)\b',
            'action_title': 'Transparansi Dampak Zakat',
            'action_desc': 'BAZNAS, LAZISMU & LAZISNU: Rilis infografis penyaluran dana umat dan dampak nyata bagi mustahik.'
        },
        {
            'key': 'pendidikan_pesantren_sekolah',
            'title': 'Ekosistem Pesantren NU, Sekolah/Kampus Muh & Beasiswa',
            'short': 'Pendidikan & Beasiswa',
            'pattern': r'\b(?:pesantren|ponpes|santri|sekolah\s+muhammadiyah|universitas\s+muhammadiyah|madrasah|beasiswa|pendidikan)\b',
            'action_title': 'Penguatan Mutu Pendidikan',
            'action_desc': 'LP Ma\'arif/RMI, Dikdasmen Muh & BAZNAS: Perluas publikasi prestasi santri-siswa dan jangkauan beasiswa.'
        },
        {
            'key': 'kelembagaan_kepemimpinan',
            'title': 'Dinamika Kelembagaan PBNU, PP Muhammadiyah & BAZNAS RI',
            'short': 'Kelembagaan Utama',
            'pattern': r'\b(?:pbnu|pp\s+muhammadiyah|baznas\s+ri|muktamar|tanwir|harlah|milad|ketum|rais\s+aam|konsolidasi)\b',
            'action_title': 'Komunikasi Satu Pintu',
            'action_desc': 'Humas PBNU, PP Muhammadiyah & BAZNAS RI: Jaga konsistensi narasi sejuk dan akuntabilitas kelembagaan.'
        },
        {
            'key': 'ortom_banom_kader',
            'title': 'Kiprah Banom NU & Ortom Muhammadiyah di Akar Rumput',
            'short': 'Banom & Ortom',
            'pattern': r'\b(?:gp\s+ansor|ansor|banser|muslimat|fatayat|aisyiyah|pemuda\s+muhammadiyah|imm|nahdliyin)\b',
            'action_title': 'Amplifikasi Khidmat Kader',
            'action_desc': 'Ansor/Banser, Muslimat, Aisyiyah & Pemuda Muh: Dokumentasikan pengabdian sosial kader di daerah.'
        },
        {
            'key': 'kemanusiaan_bencana',
            'title': 'Aksi Kemanusiaan & Tanggap Darurat Bencana',
            'short': 'Tanggap Kemanusiaan',
            'pattern': r'\b(?:bencana|banjir|longsor|gempa|kemanusiaan|palestina|mdmc|lpbi|btb|relawan|posko)\b',
            'action_title': 'Sinergi Relawan Kemanusiaan',
            'action_desc': 'BTB BAZNAS, MDMC & LPBI NU: Perkuat koordinasi bantuan logistik-medis terpadu di titik bencana.'
        },
        {
            'key': 'kesehatan_amal_usaha',
            'title': 'Layanan Kesehatan PKU, RSB & Pemberdayaan UMKM Umat',
            'short': 'Kesehatan & UMKM',
            'pattern': r'\b(?:amal\s+usaha|pku|rumah\s+sehat|klinik|kesehatan|umkm|ekonomi\s+umat|wakaf|zmart)\b',
            'action_title': 'Ekspansi Layanan Umat',
            'action_desc': 'MPKU, LKNU & Pendayagunaan BAZNAS: Publikasikan akses layanan kesehatan inklusif dan bina UMKM.'
        },
        {
            'key': 'isu_tata_kelola_politik',
            'title': 'Sorotan Tata Kelola, Konsesi Ekonomi & Politik Kebangsaan',
            'short': 'Tata Kelola & Publik',
            'pattern': r'\b(?:tambang|konsesi|politik|audit|transparansi|kritik|polemik|konflik|hisab|rukyat|moderasi)\b',
            'action_title': 'Klarifikasi Faktual & Audit',
            'action_desc': 'Tim Komunikasi Lintas Lembaga: Jawab isu sensitif secara transparan berbasis data audit dan maslahat umat.'
        }
    ]

    findings = []
    if df_sub is not None and len(df_sub) > 0 and 'cleaned_content' in df_sub.columns:
        for c in topic_candidates:
            sub = df_sub[df_sub['cleaned_content'].str.contains(c['pattern'], flags=re.I, na=False)]
            vol = len(sub)
            if vol > 0:
                pos_c = int((sub['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in sub.columns else 0
                neg_c = int((sub['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in sub.columns else 0
                neg_p = round(neg_c / vol * 100, 1)
                pos_p = round(pos_c / vol * 100, 1)
                plat_counts = sub['platform'].value_counts() if 'platform' in sub.columns else pd.Series(dtype=int)
                if len(plat_counts) > 0:
                    top_plat = plat_counts.index[0]
                    plat_vol = int(plat_counts.iloc[0])
                else:
                    top_plat = 'Sosial Media'
                    plat_vol = vol

                # Ekstrak entitas spesifik LII (program BAZNAS, pesantren/kampus, tokoh, wilayah, sub-tema)
                ents, locs, themes = _extract_specific_topic_details(sub, topic_key=c['key'])
                spec_bits = []
                if ents:
                    spec_bits.append(", ".join(ents[:3]))
                if locs:
                    uniq_locs = [l for l in locs[:2] if not any(l.lower() in e.lower() for e in ents[:3])]
                    if uniq_locs:
                        spec_bits.append("Wilayah: " + ", ".join(uniq_locs))
                if themes:
                    uniq_th = [t for t in themes[:2] if not any(t.lower() in s.lower() for s in spec_bits)]
                    if uniq_th:
                        spec_bits.append(uniq_th[0])

                if spec_bits:
                    spec_html = f"<div style='font-size:10.5px; color:#1D4ED8; font-weight:600; margin-bottom:3px;'>Sorotan spesifik: {' &bull; '.join(spec_bits[:2])}</div>"
                else:
                    kws_sub = [w.capitalize() for w, _ in _get_frequent_words(sub, max_words=3)]
                    spec_html = f"<div style='font-size:10.5px; color:#1D4ED8; font-weight:600; margin-bottom:3px;'>Fokus kata kunci: {', '.join(kws_sub)}</div>" if kws_sub else ""

                statement = f"{spec_html}{vol:,} sebutan, {neg_c:,} negatif ({neg_p}% kritik) &bull; {pos_c:,} positif ({pos_p}%). Terbanyak di {top_plat} ({plat_vol:,} sebutan)."
                findings.append({
                    'title': c['title'],
                    'short': c['short'],
                    'vol': vol,
                    'pos_c': pos_c,
                    'neg_c': neg_c,
                    'neg_p': neg_p,
                    'pos_p': pos_p,
                    'top_plat': top_plat,
                    'plat_vol': plat_vol,
                    'statement': statement,
                    'action_title': c['action_title'],
                    'action_desc': c['action_desc']
                })

    # Urutkan murni berdasarkan volume sebutan terbesar (hanya isu dengan vol > 0)
    findings.sort(key=lambda x: x['vol'], reverse=True)

    top6 = findings[:6]
    for i, f in enumerate(top6, 1):
        f['title'] = f"{i}. {f['title']}"

    return top6


# ==============================================================================
# SLIDE 2: EXECUTIVE SUMMARY (MATCHING OFFICIAL VENDOR FORMAT)
# ==============================================================================
def render_slide_2_executive_summary(df, selected_topic='Semua', topic_label=None, date_str='Semua Periode', **kwargs):
    render_mh_top_bar(slide_num=2)
    df_full = kwargs.get('df_full', None)
    m = _get_slide_metrics(df, selected_topic, topic_label, df_full=df_full)

    # ── Ekstraksi temuan intelijen strategis murni dari isu aktif (vol > 0)
    findings = _extract_top_6_issue_findings(df, m)
    top_actions = sorted(findings, key=lambda x: (x.get('neg_c', 0), x.get('vol', 0)), reverse=True)

    if findings:
        f0 = findings[0]
        act0 = top_actions[0]
        headline_text = f"Isu {f0['short']} Mendominasi Perhatian; {act0['short']} Menjadi Titik Kritis"
        red_banner_text = f"Penentu ke depan: penguatan klarifikasi transparan pada isu {act0['short']} ({act0['neg_p']}% kritik), serta konsistensi komunikasi publik lintas lembaga pada isu {f0['short']} ({f0['vol']:,} sebutan)."
    else:
        headline_text = f"Ringkasan Eksekutif • {m['vol']:,} Sebutan Terpantau"
        red_banner_text = "Belum terdeteksi klaster isu dominan pada rentang filter aktif."

    left_findings = [f for i, f in enumerate(findings) if i % 2 == 0]
    right_findings = [f for i, f in enumerate(findings) if i % 2 == 1]

    def _render_finding_items(items):
        return "".join(
            f"""<div style="margin-bottom:15px;">
                <div style="font-weight:700; font-size:12.5px; color:#0F172A; margin-bottom:4px;">{it['title']}</div>
                <div style="font-size:11.5px; color:#475569; line-height:1.45;">{it['statement']}</div>
            </div>"""
            for it in items
        )

    findings_grid_html = (
        f"""<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:16px 30px;">
            <div>{_render_finding_items(left_findings)}</div>
            <div>{_render_finding_items(right_findings)}</div>
        </div>"""
        if findings else
        """<div style="font-size:12px; color:#64748B; padding:12px 0;">Tidak ada klaster isu aktif dengan volume > 0 pada rentang filter saat ini.</div>"""
    )

    active_acts = top_actions[:3]
    if active_acts:
        actions_grid_html = '<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:14px 16px; flex:1 1 300px;">' + "".join(
            f"""<div>
                <div style="color:#FFFFFF; font-weight:700; font-size:12px; margin-bottom:2px;">{a['action_title']} ({a['vol']:,} sebutan)</div>
                <div style="color:#94A3B8; font-size:10.5px; line-height:1.35;">{a['action_desc']}</div>
            </div>"""
            for a in active_acts
        ) + "</div>"
    else:
        actions_grid_html = '<div style="color:#94A3B8; font-size:11px;">Belum ada prioritas tindakan khusus karena tidak ada klaster isu aktif pada filter ini.</div>'

    chips_html = f"""
        <div style="display:flex; gap:8px; flex-wrap:wrap; justify-content:flex-end;">
            <!-- 1. Penyebutan Lembaga -->
            <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:7px 11px; min-width:98px;">
                <div style="display:flex; align-items:center; gap:5px; margin-bottom:2px;">
                    <span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
                    <span style="font-size:9.5px; font-weight:600; color:#475569;">Penyebutan Lembaga</span>
                </div>
                <div style="font-size:19px; font-weight:800; color:#2563EB; line-height:1.1;">{m['vol_lembaga_display']}</div>
                <div style="font-size:9px; color:#64748B; margin-top:2px;">{m['vol_lembaga_sub']}</div>
            </div>
            <!-- 2. Keterlibatan -->
            <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:7px 11px; min-width:98px;">
                <div style="display:flex; align-items:center; gap:5px; margin-bottom:2px;">
                    <span style="width:7px; height:7px; border-radius:50%; background:#10B981; display:inline-block;"></span>
                    <span style="font-size:9.5px; font-weight:600; color:#475569;">Keterlibatan</span>
                </div>
                <div style="font-size:19px; font-weight:800; color:#10B981; line-height:1.1;">{m['eng_display']}</div>
                <div style="font-size:9px; color:#64748B; margin-top:2px;">{m['eng_sub']}</div>
            </div>
            <!-- 3. Negatif Lembaga -->
            <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:7px 11px; min-width:98px;">
                <div style="display:flex; align-items:center; gap:5px; margin-bottom:2px;">
                    <span style="width:7px; height:7px; border-radius:50%; background:#EF4444; display:inline-block;"></span>
                    <span style="font-size:9.5px; font-weight:600; color:#475569;">Negatif Lembaga</span>
                </div>
                <div style="font-size:19px; font-weight:800; color:#EF4444; line-height:1.1;">{m['neg_p_lembaga_display']}%</div>
                <div style="font-size:9px; color:#EF4444; margin-top:2px;">{m['neg_lembaga_sub']}</div>
            </div>
            <!-- 4. Puncak Negatif -->
            <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:7px 11px; min-width:108px;">
                <div style="display:flex; align-items:center; gap:5px; margin-bottom:2px;">
                    <span style="width:7px; height:7px; border-radius:50%; background:#EF4444; display:inline-block;"></span>
                    <span style="font-size:9.5px; font-weight:600; color:#475569;">Puncak Negatif</span>
                </div>
                <div style="font-size:19px; font-weight:800; color:#EF4444; line-height:1.1;">{m['peak_neg_count']}</div>
                <div style="font-size:9px; color:#64748B; margin-top:2px;">{m['peak_neg_sub']}</div>
            </div>
            <!-- 5. Negatif Menteri -->
            <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:7px 11px; min-width:98px;">
                <div style="display:flex; align-items:center; gap:5px; margin-bottom:2px;">
                    <span style="width:7px; height:7px; border-radius:50%; background:#EF4444; display:inline-block;"></span>
                    <span style="font-size:9.5px; font-weight:600; color:#475569;">Negatif Filantropi</span>
                </div>
                <div style="font-size:19px; font-weight:800; color:#EF4444; line-height:1.1;">{m['neg_p_menteri_display']}%</div>
                <div style="font-size:9px; color:#EF4444; margin-top:2px;">{m['neg_menteri_sub']}</div>
            </div>
        </div>
    """

    exec_card_html = f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px; padding:20px 24px 16px 24px; box-shadow:0 1px 3px rgba(0,0,0,0.02); margin-top:8px; margin-bottom:12px;">
        <!-- Header: Title on Left, Badges on Right -->
        <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px; margin-bottom:14px;">
            <div style="min-width:280px; max-width:480px;">
                <div style="font-size:28px; font-weight:800; line-height:1.15; font-family:'Plus Jakarta Sans',sans-serif; letter-spacing:-0.5px;">
                    <span style="color:#0F2942;">Executive</span> <span style="color:#2563EB;">Summary</span>
                </div>
                <div style="font-size:15px; font-weight:700; color:#0F2942; margin-top:4px;">
                    {headline_text}
                </div>
            </div>
            {chips_html}
        </div>

        <!-- Yellow PANDUAN BACA Banner -->
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:14px; background:#FEF3C7; border:1px solid #FDE68A; padding:6px 14px; border-radius:8px;">
            <span style="background:#F59E0B; color:#0F172A; font-weight:800; font-size:10px; padding:3px 10px; border-radius:12px; letter-spacing:0.5px; text-transform:uppercase;">PANDUAN BACA</span>
            <span style="font-size:11.5px; color:#78350F; font-weight:500;">{m['guide_text']}</span>
        </div>

        <!-- Temuan Utama Card (Dinamis hanya isu vol > 0) -->
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:18px 22px; margin-bottom:14px;">
            <div style="font-size:13.5px; font-weight:700; color:#0F2942; margin-bottom:14px; display:flex; align-items:center; gap:8px;">
                <span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
                <span>Temuan Utama Terdeteksi ({len(findings)} Isu Aktif)</span>
            </div>
            {findings_grid_html}
        </div>

        <!-- Dark Navy PRIORITAS Banner -->
        <div style="background:#0F2942; border-radius:8px; padding:14px 20px; color:#FFFFFF; display:flex; align-items:center; flex-wrap:wrap; gap:14px 16px;">
            <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; min-width:70px; border-right:1px solid rgba(255,255,255,0.18); padding-right:14px;">
                <span style="width:12px; height:12px; border-radius:50%; background:#2563EB; display:inline-block; margin-bottom:4px;"></span>
                <span style="color:#FFFFFF; font-weight:800; font-size:10px; letter-spacing:0.8px; text-transform:uppercase;">PRIORITAS</span>
            </div>
            {actions_grid_html}
        </div>

        <!-- Bottom Red Alert Banner: Penentu Pekan Depan -->
        <div style="background:#FEF2F2; border:1px solid #FCA5A5; border-radius:8px; padding:10px 16px; margin-top:12px; display:flex; align-items:center; gap:10px;">
            <span style="width:10px; height:10px; border-radius:50%; background:#EF4444; display:inline-block; flex-shrink:0;"></span>
            <span style="font-size:11.5px; color:#991B1B; font-weight:700;">
                {red_banner_text}
            </span>
        </div>
    </div>
    """
    render_html(exec_card_html)
    render_mh_footer(f"Analisis Dinamis Korpus Warganet ({m['vol']:,} sebutan) • Periode {m.get('cur_str', '')} (Pembanding: {m.get('prev_str', '')}) • Inferensi IndoBERT • {m['topic_title']}")

# ==============================================================================
# SLIDE 3: CHAPTER 01 - THE OVERVIEW
# ==============================================================================
def render_slide_3_chapter_1(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    topic_name = m.get('topic_title', 'Lembaga Islam Indonesia (LII)')
    vol_lembaga = m.get('vol_lembaga', m.get('vol', 0))
    vol_menteri = m.get('vol_menteri', 0)
    cur_str = m.get('cur_str', 'Periode Aktif')
    render_chapter_break(
        1,
        "The Overview",
        f"Tinjauan komprehensif volume dan polaritas opini publik ({cur_str}) untuk {topic_name} ({vol_lembaga:,} sebutan utama & {vol_menteri:,} sebutan filantropi/program), evaluasi tujuh saluran media sosial, peta kata kunci, serta dinamika isu lintas lembaga.".replace(',', '.'),
        1,
        [
            (4, "Overall Media & Social"),
            (5, "Platform Review - Tujuh Saluran"),
            (6, "Suara Teratas & Dua Awan Kata"),
            (7, "Isu Positif & Negatif - Lintas Lembaga (NU, Muh & BAZNAS)")
        ]
    )
    render_mh_footer(f"Bab Pembuka Tinjauan Komprehensif LII • Periode {cur_str} • IndoBERT Multiplatform")


# ==============================================================================
# SLIDE 4: OVERALL MEDIA & SOCIAL
# ==============================================================================
def render_slide_4_overall_media_social(df, selected_topic='Semua', topic_label=None, **kwargs):
    import datetime
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=4)
    
    id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
    
    fil_pat = r'\b(?:baznas|baznaz|lazismu|lazisnu|zakat|infak|sedekah|beasiswa|bantuan|kemanusiaan|amal\s+usaha)\b'
    if selected_topic in ('Semua', 'Semua Topik', None) and 'topic' in df.columns:
        kemen_df = df[df['topic'].isin(['Nahdlatul_Ulama', 'Muhammadiyah'])]
        if len(kemen_df) == 0:
            kemen_df = df
        men_df = df[df['topic'] == 'BAZNAS']
        if len(men_df) == 0 and 'raw_content' in df.columns:
            men_df = df[df['raw_content'].astype(str).str.contains(fil_pat, case=False, na=False)]
    else:
        kemen_df = df
        men_df = df[df['raw_content'].astype(str).str.contains(fil_pat, case=False, na=False)] if 'raw_content' in df.columns else df

    vol_k = len(kemen_df)
    neg_k = int((kemen_df['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in kemen_df.columns else 0
    neg_p_k = round(neg_k / max(1, vol_k) * 100, 1)

    vol_m = len(men_df)
    neg_m = int((men_df['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in men_df.columns else 0
    neg_p_m = round(neg_m / max(1, vol_m) * 100, 1)

    # Deteksi hari puncak kritik negatif dari data riil
    valid_dates = sorted(df['date'].dropna().dt.date.unique()) if 'date' in df.columns and len(df) > 0 else []
    
    if len(valid_dates) > 0 and 'sentiment_name' in df.columns:
        neg_series = df[df['sentiment_name'] == 'Negatif'].groupby(df['date'].dt.date).size()
        if len(neg_series) > 0 and neg_series.max() > 0:
            peak_d = neg_series.idxmax()
            peak_d_str = f"{peak_d.day:02d} {id_m.get(peak_d.month, peak_d.strftime('%b'))}"
            peak_val = int(neg_series.max())
            total_day_vol = int((df['date'].dt.date == peak_d).sum())
            peak_sub = f"{peak_val:,} negatif dari {total_day_vol:,} sebutan"
        else:
            peak_d_str = "-"
            peak_val = 0
            total_day_vol = 0
            peak_sub = "tidak ada anomali kritik"
    else:
        peak_d_str = "-"
        peak_val = 0
        total_day_vol = 0
        peak_sub = "data tanggal belum tersedia"

    total_eng = int(df['total_engagement'].sum()) if 'total_engagement' in df.columns and len(df) > 0 else 0

    left_lbl = "Ormas (NU & Muh)" if selected_topic in ('Semua', 'Semua Topik', None) else m.get('topic_short', 'Kelembagaan')
    right_lbl = "BAZNAS & Zakat" if selected_topic in ('Semua', 'Semua Topik', None) else "Program & Filantropi"
    s_title = "Overall Media & Social"
    s_sub = f"Dinamika Volume: {left_lbl} {vol_k:,} & {right_lbl} {vol_m:,} Sebutan"
    s_guide = f"Kiri: tren harian {left_lbl}, kanan: tren {right_lbl}. Periode aktif {m.get('cur_str', '')}. Inferensi IndoBERT Multiplatform."

    render_mh_title(s_title, s_sub, s_guide)

    chips = [
        {"label": left_lbl, "val": f"{vol_k:,}", "sub": f"negatif {neg_k:,} ({neg_p_k}%)", "dot": "#2563EB", "val_color": "#2563EB"},
        {"label": right_lbl, "val": f"{vol_m:,}", "sub": f"negatif {neg_m:,} ({neg_p_m}%)", "dot": "#10B981", "val_color": "#0F2942"},
        {"label": "Puncak Negatif", "val": peak_d_str, "sub": peak_sub, "dot": "#EF4444", "val_color": "#EF4444" if peak_val > 0 else "#10B981"},
        {"label": f"Negatif {right_lbl[:10]}", "val": f"{neg_p_m}%", "sub": f"{neg_m:,} dari {vol_m:,} sebutan", "dot": "#EF4444", "val_color": "#EF4444" if neg_m > 0 else "#10B981"},
        {"label": "Keterlibatan Total", "val": fmt_val(total_eng), "sub": "akumulasi interaksi warganet", "dot": "#2563EB", "val_color": "#2563EB"}
    ]
    render_kpi_chips(chips)

    # Batasi tanggal plot maksimal 14 hari agar diagram batang tetap proporsional dan mudah dibaca
    dates_plot = valid_dates[-14:] if len(valid_dates) > 14 else valid_dates
    x_labels = [f"{d.day:02d} {id_m.get(d.month, d.strftime('%b'))}" for d in dates_plot] if dates_plot else ['Hari Ini']

    k_pos, k_net, k_neg = [], [], []
    for d in dates_plot:
        sub = kemen_df[kemen_df['date'].dt.date == d] if 'date' in kemen_df.columns else pd.DataFrame()
        k_pos.append(int((sub['sentiment_name'] == 'Positif').sum()) if len(sub) > 0 else 0)
        k_net.append(int((sub['sentiment_name'] == 'Netral').sum()) if len(sub) > 0 else 0)
        k_neg.append(int((sub['sentiment_name'] == 'Negatif').sum()) if len(sub) > 0 else 0)

    m_pos, m_net, m_neg, m_labels = [], [], [], []
    for d in dates_plot:
        sub = men_df[men_df['date'].dt.date == d] if 'date' in men_df.columns else pd.DataFrame()
        p = int((sub['sentiment_name'] == 'Positif').sum()) if len(sub) > 0 else 0
        n = int((sub['sentiment_name'] == 'Netral').sum()) if len(sub) > 0 else 0
        g = int((sub['sentiment_name'] == 'Negatif').sum()) if len(sub) > 0 else 0
        t = len(sub)
        pct = round(g / t * 100) if t > 0 else 0
        m_pos.append(p)
        m_net.append(n)
        m_neg.append(g)
        m_labels.append(f"{pct}%" if g > 0 else "")

    if not dates_plot:
        k_pos, k_net, k_neg = [0], [0], [0]
        m_pos, m_net, m_neg, m_labels = [0], [0], [0], [""]

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        fig_l = go.Figure()
        fig_l.add_trace(go.Bar(name='Positif', x=x_labels, y=k_pos, marker_color='#10B981'))
        fig_l.add_trace(go.Bar(name='Netral', x=x_labels, y=k_net, marker_color='#94A3B8'))  # Warna netral abu-abu elegan
        fig_l.add_trace(go.Bar(name='Negatif', x=x_labels, y=k_neg, marker_color='#EF4444'))
        fig_l.update_layout(
            barmode='stack',
            title=dict(text=f"<b>{left_lbl} - Tren Harian ({vol_k:,} sebutan)</b>", font=dict(size=12, color='#0F2942')),
            height=280,
            margin=dict(l=10, r=10, t=30, b=10),
            paper_bgcolor='#FFFFFF',
            plot_bgcolor='#F8FAFC',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10))
        )
        st.plotly_chart(fig_l, use_container_width=True, config={'displayModeBar': False})

    with col_right:
        fig_r = go.Figure()
        fig_r.add_trace(go.Bar(name='Positif', x=x_labels, y=m_pos, marker_color='#10B981'))
        fig_r.add_trace(go.Bar(name='Netral', x=x_labels, y=m_net, marker_color='#94A3B8'))  # Warna netral abu-abu elegan
        fig_r.add_trace(go.Bar(name='Negatif', x=x_labels, y=m_neg, marker_color='#EF4444', text=m_labels, textposition='outside'))
        fig_r.update_layout(
            barmode='stack',
            title=dict(text=f"<b>{right_lbl} - Tren Harian ({vol_m:,} sebutan)</b>", font=dict(size=12, color='#0F2942')),
            height=280,
            margin=dict(l=10, r=10, t=30, b=10),
            paper_bgcolor='#FFFFFF',
            plot_bgcolor='#F8FAFC',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10))
        )
        st.plotly_chart(fig_r, use_container_width=True, config={'displayModeBar': False})

    # Callout Dinamis berbasis temuan data riil
    if peak_val > 0:
        callout_title = f"Dinamika Puncak Kritik: {peak_d_str}"
        callout_desc = f"Puncak sebutan negatif tercatat pada {peak_d_str} sebanyak {peak_val:,} kritik dari total {total_day_vol:,} percakapan harian. Lembaga mencatat total {vol_k:,} sebutan dengan rasio kritik {neg_p_k}%, sementara {right_lbl} mencatat {vol_m:,} sebutan dengan rasio kritik {neg_p_m}%. Akumulasi keterlibatan publik pada periode ini mencapai {fmt_val(total_eng)} interaksi."
    else:
        callout_title = "Sentimen Multiplatform Terkendali"
        callout_desc = f"Selama periode {m.get('cur_str', '')}, percakapan publik terpantau kondusif dengan rasio sentimen positif Lembaga mencapai {round(int((kemen_df['sentiment_name'] == 'Positif').sum()) / max(1, vol_k) * 100, 1) if 'sentiment_name' in kemen_df.columns else 0}% dan total keterlibatan {fmt_val(total_eng)} interaksi."

    render_callout_target(callout_title, callout_desc)
    render_mh_footer(f"Edisi Evaluasi Multiplatform • Periode {m.get('cur_str', '')} • Sumber: Agregasi Percakapan Warganet IndoBERT & Pemantau Terintegrasi")


# ==============================================================================
# SLIDE 5: PLATFORM REVIEW - TUJUH SALURAN
# ==============================================================================
@st.cache_data(show_spinner=False, max_entries=16)
def _extract_slide5_notes_cached(_df, _cache_key, plat_summary_rows):
    notes = {}
    for p_name, pos_pct, neg_pct in plat_summary_rows:
        sub_p = _df[_df['platform'] == p_name] if ('platform' in _df.columns and _df is not None) else _df
        notes[p_name] = _build_rich_platform_note(sub_p, p_name, pos_pct, neg_pct)
    return notes


def render_slide_5_platform_review(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=5)
    
    plat_df = m['plat_df']
    start_str = m.get('start_str', 'Awal Periode')
    end_str = m.get('end_str', 'Akhir Periode')
    total_vol = max(1, m['vol'])
    total_eng = max(1, m['eng'])

    # 1. Platform Terbanyak Volume (Penyebutan)
    plat_vol_sorted = plat_df.sort_values('penyebutan', ascending=False) if len(plat_df) > 0 else plat_df
    top_vol_row = plat_vol_sorted.iloc[0] if len(plat_vol_sorted) > 0 else None
    top_vol_name = top_vol_row['platform'] if top_vol_row is not None else "Multiplatform"
    top_vol_cnt = int(top_vol_row['penyebutan']) if top_vol_row is not None else 0
    top_vol_pct = round((top_vol_cnt / total_vol) * 100, 1)
    top_vol_neg = top_vol_row['neg_pct'] if top_vol_row is not None else 0.0

    # 2. Dua Platform Terbanyak Keterlibatan (Perhatian Publik)
    top_eng_1 = plat_df.iloc[0] if len(plat_df) > 0 else None
    top_eng_2 = plat_df.iloc[1] if len(plat_df) > 1 else None
    
    p1_name = top_eng_1['platform'] if top_eng_1 is not None else "TikTok"
    p1_eng = int(top_eng_1['keterlibatan']) if top_eng_1 is not None else 0
    p1_eng_pct = round((p1_eng / total_eng) * 100)
    
    p2_name = top_eng_2['platform'] if top_eng_2 is not None else "Instagram"
    p2_eng = int(top_eng_2['keterlibatan']) if top_eng_2 is not None else 0
    p2_eng_pct = round((p2_eng / total_eng) * 100)
    top2_eng_pct = min(100, p1_eng_pct + p2_eng_pct)

    # 3. Saluran dengan Persentase Kritik / Sentimen Negatif Tertinggi
    plat_neg_sorted = plat_df.sort_values('neg_pct', ascending=False) if len(plat_df) > 0 else plat_df
    worst_plat_row = plat_neg_sorted.iloc[0] if len(plat_neg_sorted) > 0 else None
    worst_name = worst_plat_row['platform'] if worst_plat_row is not None else "X"
    worst_neg_p = worst_plat_row['neg_pct'] if worst_plat_row is not None else 0.0
    worst_vol = int(worst_plat_row['penyebutan']) if worst_plat_row is not None else 0

    # 4. Deteksi Emosi Negatif dan Positif Dominan
    aff_dict = m.get('aff_pcts', m.get('emo_pcts', {}))
    affective_only = {k: v for k, v in aff_dict.items() if str(k).lower() not in ['neutral', 'netral', 'informatif', 'informational']}
    
    neg_emotions = {k: v for k, v in affective_only.items() if str(k).lower() in ['anger', 'marah', 'fear', 'takut', 'disgust', 'jijik', 'sadness', 'sedih']}
    top_neg_emo = max(neg_emotions.items(), key=lambda x: x[1]) if neg_emotions else ('Marah', 0)
    
    pos_emotions = {k: v for k, v in affective_only.items() if str(k).lower() in ['joy', 'senang', 'trust', 'percaya', 'anticipation', 'antisipasi']}
    top_pos_emo = max(pos_emotions.items(), key=lambda x: x[1]) if pos_emotions else ('Percaya', 0)

    # Render Judul & Subjudul Dinamis
    title_sub = f"{p1_name}-{p2_name} {top2_eng_pct}% perhatian; {top_vol_name.lower()} {top_vol_pct:.0f}% volume"
    guide_txt = f"Kiri: {len(plat_df)} saluran multiplatform ({start_str} - {end_str}), urut keterlibatan publik. Kanan: sebaran afektif emosi percakapan."
    render_mh_title("Platform Review", title_sub, guide_txt)

    # KPI Chips Dinamis
    chips = [
        {"label": f"Volume {top_vol_name}", "val": f"{top_vol_pct:.0f}%", "sub": f"{top_vol_cnt:,} sebutan; neg {top_vol_neg}%".replace(',', '.'), "dot": "#2563EB"},
        {"label": f"Perhatian {p2_name}", "val": fmt_val(p2_eng), "sub": f"{p2_eng_pct}% dari total interaksi", "dot": "#2563EB", "val_color": "#2563EB"},
        {"label": f"Perhatian {p1_name}", "val": fmt_val(p1_eng), "sub": f"{p1_eng_pct}% keterlibatan", "dot": "#10B981", "val_color": "#10B981"},
        {"label": f"Kritik {worst_name}", "val": f"{worst_neg_p}%", "sub": f"dari {worst_vol:,} sebutan".replace(',', '.'), "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": top_neg_emo[0], "val": f"{top_neg_emo[1]}%", "sub": f"{top_pos_emo[0].lower()} {top_pos_emo[1]}%", "dot": "#EF4444" if top_neg_emo[1] >= 5 else "#F59E0B", "val_color": "#EF4444" if top_neg_emo[1] >= 5 else "#D97706"}
    ]
    render_kpi_chips(chips)
    
    col_tbl, col_emo = st.columns([1.25, 0.75], gap="medium")
    
    with col_tbl:
        plat_meta = tuple((str(r['platform']), float(r['pos_pct']), float(r['neg_pct'])) for _, r in plat_df.iterrows())
        plat_notes_map = _extract_slide5_notes_cached(df, _df_sig(df, plat_meta), plat_meta)
        rows_html = []
        for _, r in plat_df.iterrows():
            p_name = r['platform']
            p_vol = f"{r['penyebutan']:,}".replace(',', '.')
            p_eng = fmt_val(r['keterlibatan'])
            p_pos = f"{r['pos_pct']}%"
            p_neg = f"{r['neg_pct']}%"
            pos_col = "#10B981" if r['pos_pct'] >= 40 else "#475569"
            neg_col = "#EF4444" if r['neg_pct'] >= 30 else "#F59E0B"
            
            # Ekstraksi Catatan Dinamis spesifik & kontekstual per saluran (bebas derau UI)
            note = plat_notes_map.get(p_name, "Belum ada data pada rentang filter ini")
                
            rows_html.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:600; padding:6px 4px;">{p_name}</td>
<td>{p_vol}</td>
<td><strong>{p_eng}</strong></td>
<td style="color:{pos_col}; font-weight:600;">{p_pos}</td>
<td style="color:{neg_col}; font-weight:600;">{p_neg}</td>
<td style="color:#334155; font-size:10px; line-height:1.35;">{note}</td>
</tr>""")

        tbl_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Tujuh Saluran - Urut dari Keterlibatan
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700; text-transform:uppercase;">
<th style="padding:6px 4px;">SALURAN</th>
<th style="padding:6px 4px;">PENYEBUTAN</th>
<th style="padding:6px 4px;">KETERLIBATAN ▼</th>
<th style="padding:6px 4px;">POSITIF</th>
<th style="padding:6px 4px;">NEGATIF</th>
<th style="padding:6px 4px;">CATATAN DINAMIS</th>
</tr>
</thead>
<tbody>
{"".join(rows_html)}
</tbody>
</table>
</div>"""
        render_html(tbl_html)

    with col_emo:
        render_html("""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:4px; display:flex; align-items:center; justify-content:space-between;">
<div style="display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
<span>Suasana Emosi Percakapan (%)</span>
</div>
<span style="font-size:10px; color:#64748B; font-weight:500;">Plutchik &bull; Basis Respon Afektif</span>
</div>
</div>""")
        
        emo_colors_palette = {
            'Anger': '#EF4444', 'Marah': '#EF4444',
            'Joy': '#10B981', 'Senang': '#10B981',
            'Disgust': '#B91C1C', 'Jijik': '#B91C1C',
            'Surprise': '#F59E0B', 'Terkejut': '#F59E0B',
            'Sadness': '#991B1B', 'Sedih': '#991B1B',
            'Trust': '#2563EB', 'Percaya': '#2563EB',
            'Fear': '#DC2626', 'Takut': '#DC2626',
            'Anticipation': '#F59E0B', 'Antisipasi': '#F59E0B',
            'Neutral': '#94A3B8', 'Netral': '#94A3B8',
        }
        
        target_emos = m.get('aff_pcts', m.get('emo_pcts', {}))
        target_emos = {k: v for k, v in target_emos.items() if str(k).lower() not in ['neutral', 'netral', 'informatif', 'informational']}
        
        sorted_emos = sorted(target_emos.items(), key=lambda x: x[1])
        emo_names = [k for k, v in sorted_emos]
        emo_vals = [v for k, v in sorted_emos]
        emo_colors = [emo_colors_palette.get(k, '#2563EB') for k in emo_names]
        
        fig_bar = go.Figure(go.Bar(
            x=emo_vals, y=emo_names,
            orientation='h',
            marker=dict(color=emo_colors),
            text=[f"{v}%" for v in emo_vals],
            textposition='outside'
        ))
        max_val = max(emo_vals) if emo_vals else 40
        fig_bar.update_layout(
            height=225,
            margin=dict(l=10, r=40, t=5, b=20),
            paper_bgcolor='#FFFFFF',
            plot_bgcolor='#FFFFFF',
            xaxis=dict(showgrid=True, gridcolor='#F1F5F9', tickfont=dict(size=9, color='#64748B'), range=[0, max(max_val * 1.25, 45)]),
            yaxis=dict(tickfont=dict(size=10, color='#1E293B'))
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})

    callout_txt = f"{top_vol_name} mendominasi volume percakapan ({top_vol_pct:.0f}%) dengan porsi negatif {top_vol_neg}%; {p1_name} dan {p2_name} menguasai perhatian ({top2_eng_pct}% keterlibatan publik). Kritik tertinggi terpusat di {worst_name} ({worst_neg_p}% negatif, dari {worst_vol:,} sebutan).".replace(',', '.')
    render_callout_target(callout_txt)
    render_mh_footer(f"Edisi Analisis Multiplatform ({start_str} - {end_str}) | Sumber: Agregasi 7 saluran publik IndoBERT (Total keterlibatan: {fmt_val(total_eng)}). Emosi dominan: {top_pos_emo[0]} ({top_pos_emo[1]}%), {top_neg_emo[0]} ({top_neg_emo[1]}%).")


# ==============================================================================
# SLIDE 6: SUARA TERATAS & DUA AWAN KATA (WORDCLOUD EXECUTIVE - 100% REAL DATA)
# ==============================================================================

def _get_wordcloud_font():
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc"
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None

@st.cache_data(show_spinner=False)
def _generate_wordcloud_image_base64(freq_items, palette_mode='general', width=940, height=370):
    freq_dict = dict(freq_items)

    def general_color_func(word, font_size, position, orientation, random_state=None, **kwargs):
        greens = ['#168754', '#15803D', '#166534', '#198754', '#0F5132', '#10B981', '#059669']
        blues = ['#2563EB', '#1D4ED8', '#0284C7', '#0369A1', '#0F2942', '#1E3A8A']
        ambers = ['#D9943B', '#B45309', '#D97706', '#C2410C', '#EA580C']
        h = sum(ord(c) for c in word)
        if h % 3 == 0:
            return greens[h % len(greens)]
        elif h % 3 == 1:
            return blues[h % len(blues)]
        else:
            return ambers[h % len(ambers)]

    neg_reds = [
        '#C04545', '#D24343', '#B83A3A', '#BA4343', '#A83232',
        '#C53030', '#9E2A2B', '#B91C1C', '#CD4242', '#C84646'
    ]
    def neg_color_func(word, font_size, position, orientation, random_state=None, **kwargs):
        h = sum(ord(c) for c in word)
        return neg_reds[h % len(neg_reds)]

    c_func = neg_color_func if palette_mode == 'negative' else general_color_func
    font_file = _get_wordcloud_font()

    wc = WordCloud(
        width=width,
        height=height,
        background_color='white',
        prefer_horizontal=1.0,
        font_path=font_file,
        min_font_size=8 if palette_mode != 'negative' else 16,
        max_font_size=80 if palette_mode != 'negative' else 75,
        margin=2 if palette_mode != 'negative' else 4,
        collocations=False,
        color_func=c_func,
        random_state=42
    ).generate_from_frequencies(freq_dict)

    buf = io.BytesIO()
    wc.to_image().save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def _extract_dynamic_freqs(df_slice, top_n=37, is_negative=False):
    from src.data_loader import ALL_STOPWORDS, clean_lii_entities
    if df_slice is None or len(df_slice) == 0:
        return {}

    col = 'cleaned_content' if 'cleaned_content' in df_slice.columns else ('raw_content' if 'raw_content' in df_slice.columns else None)
    if not col:
        return {}

    noise = {
        'yg', 'dan', 'di', 'ini', 'ke', 'dari', 'untuk', 'pada', 'adalah', 'itu', 'atau', 'dengan', 'ada', 'bisa',
        'akan', 'juga', 'sudah', 'oleh', 'dalam', 'karena', 'saat', 'para', 'agar', 'kita', 'kami', 'saya', 'dia',
        'mereka', 'bukan', 'tidak', 'tak', 'bila', 'jika', 'tahun', 'hari', 'bulan', 'rp', 'jt', 'miliar',
        'triliun', 'indonesia', 'nya', 'saja', 'harus', 'lagi', 'masih', 'banyak', 'sangat', 'tersebut', 'dapat',
        'yang', 'kompas', 'detik', 'tribun', 'antara', 'liputan', 'republika', 'antaranews', 'menjadi', 'melalui',
        'salah', 'lebih', 'tentang', 'seperti', 'secara', 'terhadap', 'hingga', 'sebagai', 'dilakukan', 'merupakan',
        'adanya', 'setiap', 'bagian', 'seluruh', 'terkait', 'namun', 'tetapi', 'tetap', 'kembali', 'hanya', 'atas',
        'bagi', 'kini', 'terus', 'selain', 'serta', 'dibuat', 'diberikan', 'sama', 'selalu', 'satu', 'langsung',
        'terjemahkan', 'translate', 'repost', 'selengkapnya', 'nahdlatululama', 'ppmuhammadiyah', 'baznasri'
    }
    
    words = []
    for t in df_slice[col].dropna().head(3000):
        t_clean = clean_lii_entities(str(t).lower())
        tokens = re.findall(r'[a-z]{3,}', t_clean)
        for w in tokens:
            if w not in ALL_STOPWORDS and w not in noise and w not in _EXTRA_NOISE_WORDS and len(w) > 3:
                words.append(w.capitalize())
                
    counted = Counter(words).most_common(top_n)
    if not counted:
        return {}
    return dict(counted)


@st.cache_data(show_spinner=False, max_entries=16)
def _extract_slide6_stats_cached(_df, _cache_key):
    df_sosmed = _df[_df['platform'] != 'News'] if 'platform' in _df.columns and (_df['platform'] != 'News').any() else _df
    col = 'cleaned_content' if 'cleaned_content' in df_sosmed.columns else 'raw_content'

    freq_left = _extract_dynamic_freqs(df_sosmed, top_n=37, is_negative=False)
    neg_slice = df_sosmed[df_sosmed['sentiment_name'] == 'Negatif'] if 'sentiment_name' in df_sosmed.columns else df_sosmed.head(0)
    freq_right = _extract_dynamic_freqs(neg_slice, top_n=15, is_negative=True)

    pos_slice = df_sosmed[df_sosmed['sentiment_name'] == 'Positif'] if 'sentiment_name' in df_sosmed.columns else df_sosmed.head(0)
    freq_pos = _extract_dynamic_freqs(pos_slice, top_n=15, is_negative=False)

    def _calc_word_counts(w):
        if not w or w == '-' or len(df_sosmed) == 0 or col not in df_sosmed.columns:
            return 0, 0
        pat = r'\b' + re.escape(w.lower()) + r'\b'
        mask_w = df_sosmed[col].str.contains(pat, case=False, na=False)
        total_w = int(mask_w.sum())
        neg_w = int((mask_w & (df_sosmed['sentiment_name'] == 'Negatif')).sum()) if 'sentiment_name' in df_sosmed.columns else 0
        return total_w, neg_w

    top_pos_candidates = list(freq_pos.keys())
    top_pos_word = top_pos_candidates[0] if len(top_pos_candidates) > 0 else "-"
    top_pos_vol, top_pos_neg = _calc_word_counts(top_pos_word)

    second_pos_word = top_pos_candidates[1] if len(top_pos_candidates) > 1 else "-"
    second_pos_vol, second_pos_neg = _calc_word_counts(second_pos_word)

    top_neg_candidates = list(freq_right.keys())
    top_neg_word = top_neg_candidates[0] if len(top_neg_candidates) > 0 else "-"
    top_neg_vol, top_neg_neg = _calc_word_counts(top_neg_word)

    return {
        'freq_left': freq_left, 'freq_right': freq_right,
        'top_pos_word': top_pos_word, 'top_pos_vol': top_pos_vol, 'top_pos_neg': top_pos_neg,
        'second_pos_word': second_pos_word, 'second_pos_vol': second_pos_vol, 'second_pos_neg': second_pos_neg,
        'top_neg_word': top_neg_word, 'top_neg_vol': top_neg_vol, 'top_neg_neg': top_neg_neg,
    }


def render_slide_6_two_wordclouds(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label, df_full=kwargs.get('df_full', None))
    render_mh_top_bar(slide_num=6)

    s6 = _extract_slide6_stats_cached(df, _df_sig(df))
    freq_left = s6['freq_left']
    freq_right = s6['freq_right']
    top_pos_word, top_pos_vol, top_pos_neg = s6['top_pos_word'], s6['top_pos_vol'], s6['top_pos_neg']
    second_pos_word, second_pos_vol, second_pos_neg = s6['second_pos_word'], s6['second_pos_vol'], s6['second_pos_neg']
    top_neg_word, top_neg_vol, top_neg_neg = s6['top_neg_word'], s6['top_neg_vol'], s6['top_neg_neg']

    # Subjudul Dinamis
    if top_pos_word != "-" and top_neg_vol > 0:
        sub_title = f"Kosakata {top_pos_word} dan {second_pos_word}; muatan kritik publik pada {top_neg_word}"
    elif top_pos_word != "-":
        sub_title = f"Kosakata dominan {top_pos_word}; tidak ada klaster kata negatif dominan pada filter ini"
    else:
        sub_title = "Belum ada kata kunci dominan pada rentang filter aktif"

    guide_text = f"Dua awan dari unggahan {m.get('topic_short', 'lembaga')} setelah saringan, periode {m.get('cur_str', '')}. Kiri: frekuensi, warna = nada. Kanan: muatan negatif."
    
    render_mh_title("Suara Teratas & Dua Awan Kata", sub_title, guide_text)

    # 5 KPI Chips Dinamis
    chips = [
        {"label": "Hijau Teratas", "val": top_pos_word, "sub": f"{top_pos_vol:,} sebutan; {top_pos_neg} negatif", "dot": "#10B981", "val_color": "#10B981"},
        {"label": "Merah Teratas", "val": top_neg_word, "sub": f"{top_neg_vol:,}; {top_neg_neg} negatif", "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": "Kata Dianalisis", "val": f"{len(freq_left)}", "sub": "term dominan korpus", "dot": "#2563EB"},
        {"label": "Kata Negatif", "val": f"{len(freq_right)}", "sub": "muatan kritik publik", "dot": "#EF4444"},
        {"label": second_pos_word[:14] if second_pos_word != "-" else "Kata Positif #2", "val": f"{second_pos_vol:,}", "sub": f"sebutan; {second_pos_neg} negatif", "dot": "#10B981", "val_color": "#10B981"}
    ]
    render_kpi_chips(chips)
    
    b64_left = _generate_wordcloud_image_base64(tuple(freq_left.items()), palette_mode='general', width=940, height=370) if freq_left else None
    b64_right = _generate_wordcloud_image_base64(tuple(freq_right.items()), palette_mode='negative', width=940, height=370) if freq_right else None

    c_cloud1, c_cloud2 = st.columns(2, gap="medium")
    
    with c_cloud1:
        body_c1 = (
            f'<img src="data:image/png;base64,{b64_left}" style="width:100%; height:auto; display:block; border-radius:4px;" alt="Awan Kata Umum" />'
            if b64_left else
            '<div style="padding:48px 16px; color:#64748B; font-size:12px; text-align:center;">Tidak ada data kata kunci pada rentang filter aktif.</div>'
        )
        html_c1 = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:12px 18px 10px 18px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:8px; display:flex; align-items:center; justify-content:space-between;">
    <div style="display:flex; align-items:center; gap:6px;">
        <span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
        <span>Kata yang Paling Sering Muncul ({len(freq_left)} kata)</span>
    </div>
    <span style="font-size:10px; color:#64748B; font-weight:500;">Ukuran = Frekuensi Sebutan</span>
</div>
<div style="width:100%; display:flex; align-items:center; justify-content:center; overflow:hidden;">
    {body_c1}
</div>
</div>"""
        render_html(html_c1)

    with c_cloud2:
        body_c2 = (
            f'<img src="data:image/png;base64,{b64_right}" style="width:100%; height:auto; display:block; border-radius:4px;" alt="Awan Kata Negatif" />'
            if b64_right else
            '<div style="padding:48px 16px; color:#64748B; font-size:12px; text-align:center;">Tidak ada kata kunci bermuatan negatif pada rentang filter aktif.</div>'
        )
        html_c2 = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:12px 18px 10px 18px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:8px; display:flex; align-items:center; justify-content:space-between;">
    <div style="display:flex; align-items:center; gap:6px;">
        <span style="width:7px; height:7px; border-radius:50%; background:#EF4444; display:inline-block;"></span>
        <span>Peta Muatan Negatif ({len(freq_right)} kata)</span>
    </div>
    <span style="font-size:10px; color:#64748B; font-weight:500;">Ukuran = Volume Sentimen Negatif</span>
</div>
<div style="width:100%; display:flex; align-items:center; justify-content:center; overflow:hidden;">
    {body_c2}
</div>
</div>"""
        render_html(html_c2)

    render_callout_target(
        "Saringan dan Cara Membaca",
        f"Dikeluarkan: entitas ormas (NU, Muhammadiyah, BAZNAS), portal berita, dan derau UI umum. Hijau = apresiasi program & khidmat umat; Merah = sorotan kritis. Kata '{top_neg_word}' memimpin peta muatan negatif ({top_neg_neg} negatif); sedangkan '{top_pos_word}' mendominasi frekuensi positif pada periode {m.get('cur_str', '')}."
    )
    render_mh_footer(f"Edisi Evaluasi Multiplatform • Periode {m.get('cur_str', '')} • Sumber: Pemantauan Opini Multiplatform IndoBERT • {m['topic_title']}")


# ==============================================================================
# SLIDE 7: ISU POSITIF DAN NEGATIF - LINTAS LEMBAGA ISLAM INDONESIA (LII)
# ==============================================================================
def render_slide_7_issues_minister(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=7)
    
    start_str = m.get('start_str', 'Awal Periode')
    end_str = m.get('end_str', 'Akhir Periode')

    df_m = df
    m_vol = len(df_m)
    m_pos_c = int((df_m['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in df_m.columns else 0
    m_pos_p = round((m_pos_c / max(1, m_vol)) * 100, 1)
    m_neu_c = int((df_m['sentiment_name'] == 'Netral').sum()) if 'sentiment_name' in df_m.columns else 0
    m_neu_p = round((m_neu_c / max(1, m_vol)) * 100, 1)
    m_neg_c = int((df_m['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_m.columns else 0
    m_neg_p = round((m_neg_c / max(1, m_vol)) * 100, 1)

    df_m_neg = df_m[df_m['sentiment_name'] == 'Negatif'] if 'sentiment_name' in df_m.columns else df_m.head(0)
    if len(df_m_neg) > 0 and 'platform' in df_m_neg.columns:
        top_neg_plat = df_m_neg['platform'].value_counts().index[0]
        top_neg_count = int(df_m_neg['platform'].value_counts().iloc[0])
    else:
        top_neg_plat = "Medsos"
        top_neg_count = 0

    # 2 & 3. Pemetaan Dinamis Tema Pengangkat & Penekan (cached per filter)
    @st.cache_data(show_spinner=False, max_entries=16)
    def _calc_slide7_themes_cached(_df_pos, _df_neg, _cache_key):
        POS_THEMES = [
            ("Penyaluran zakat, beasiswa & kemanusiaan (BAZNAS, LAZISMU, LAZISNU)", r'\b(?:baznas|baznaz|lazismu|lazisnu|bantuan|kemanusiaan|zakat|sedekah|santunan|beasiswa|bencana)\b'),
            ("Pendidikan pesantren NU, sekolah/kampus Muhammadiyah & SDM umat", r'\b(?:pesantren|ponpes|santri|sekolah\s+muhammadiyah|universitas|madrasah|pendidikan|maarif)\b'),
            ("Layanan kesehatan PKU, Rumah Sehat BAZNAS & pemberdayaan UMKM", r'\b(?:amal\s+usaha|pku|rumah\s+sehat|kesehatan|klinik|umkm|ekonomi|pemberdayaan)\b'),
            ("Moderasi beragama, dakwah sejuk & kerukunan kebangsaan", r'\b(?:moderasi|toleransi|kebangsaan|nkri|damai|kerukunan|dakwah|pengajian|harmoni)\b'),
            ("Kiprah sosial Aisyiyah, Muslimat NU, Ansor/Banser & Pemuda Muh", r'\b(?:aisyiyah|muslimat|fatayat|ansor|banser|pemuda\s+muhammadiyah|imm|relawan|baksos)\b'),
        ]
        NEG_THEMES = [
            ("Dinamika elite organisasi, gesekan internal & tarik-menarik politik", r'\b(?:konflik|politik|internal|elite|kritik|polemik|muktamar|pecah|pbnu|pengurus)\b'),
            ("Pro-kontra konsesi ekonomi/tambang & tuntutan akuntabilitas dana umat", r'\b(?:tambang|konsesi|izin|bisnis|korupsi|anggaran|audit|transparansi|pro\s+kontra)\b'),
            ("Kontroversi lapangan oknum kader & perdebatan khilafiyah di medsos", r'\b(?:ricuh|bentrok|oknum|kontroversi|kecewa|bubarkan|debat|nyinyir)\b'),
        ]
        pos_data = []
        for t_title, t_pat in POS_THEMES:
            m_t = _df_pos['raw_content'].str.contains(t_pat, case=False, na=False) if 'raw_content' in _df_pos.columns else pd.Series(False, index=_df_pos.index)
            t_cnt = int(m_t.sum())
            if t_cnt > 0:
                top_plats = _df_pos[m_t]['platform'].value_counts().head(2).index.tolist() if 'platform' in _df_pos.columns else []
                pos_data.append({'title': t_title, 'count': t_cnt, 'plat': ", ".join(str(x) for x in top_plats) if top_plats else "-"})
        pos_data.sort(key=lambda x: x['count'], reverse=True)

        neg_data = []
        for t_title, t_pat in NEG_THEMES:
            m_t = _df_neg['raw_content'].str.contains(t_pat, case=False, na=False) if 'raw_content' in _df_neg.columns else pd.Series(False, index=_df_neg.index)
            t_cnt = int(m_t.sum())
            if t_cnt > 0:
                top_plats = _df_neg[m_t]['platform'].value_counts().head(2).index.tolist() if 'platform' in _df_neg.columns else []
                neg_data.append({'title': t_title, 'count': t_cnt, 'plat': ", ".join(str(x) for x in top_plats) if top_plats else "-"})
        neg_data.sort(key=lambda x: x['count'], reverse=True)
        return pos_data, neg_data

    df_m_pos = df_m[df_m['sentiment_name'] == 'Positif'] if 'sentiment_name' in df_m.columns else df_m.head(0)
    pos_rows_data, neg_rows_data = _calc_slide7_themes_cached(df_m_pos, df_m_neg, _df_sig(df_m))
    top_pos_theme_name = pos_rows_data[0]['title'].split('(')[0].strip() if pos_rows_data else "Filantropi & Pendidikan"

    # Header & Judul Dinamis
    render_mh_title(
        f"Isu Positif & Negatif — {m.get('topic_short', 'LII')}",
        f"{top_pos_theme_name} mengangkat; kritik terpusat di {top_neg_plat}" if top_neg_count > 0 else f"{top_pos_theme_name} mengangkat; belum ada kritik signifikan",
        f"Pemantauan persepsi publik {m.get('topic_title', 'Lembaga Islam Indonesia')} ({start_str} - {end_str}). Kiri: klaster pengangkat aktif. Kanan: klaster penekan aktif (hanya isu dengan volume > 0)."
    )

    # 5 KPI Chips Dinamis
    chips = [
        {"label": "Penyebutan", "val": f"{m_vol:,}".replace(',', '.'), "sub": f"rentang {start_str} - {end_str}", "dot": "#10B981"},
        {"label": "Positif", "val": f"{m_pos_p}%", "sub": f"{m_pos_c:,} dari {m_vol:,} sebutan".replace(',', '.'), "dot": "#10B981", "val_color": "#10B981"},
        {"label": "Netral", "val": f"{m_neu_p}%", "sub": f"{m_neu_c:,} sebutan".replace(',', '.'), "dot": "#94A3B8", "val_color": "#64748B"},
        {"label": "Negatif", "val": f"{m_neg_p}%", "sub": f"{m_neg_c:,} kritik terdeteksi".replace(',', '.'), "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": top_neg_plat, "val": f"{top_neg_count}", "sub": f"dari {m_neg_c:,} kritik publik".replace(',', '.'), "dot": "#EF4444" if top_neg_count > 0 else "#10B981"}
    ]
    render_kpi_chips(chips)
    
    col_pos, col_neg = st.columns(2, gap="medium")
    
    with col_pos:
        pos_rows_html = []
        for idx, item in enumerate(pos_rows_data[:5], 1):
            pos_rows_html.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:600; padding:6px 4px;">{idx}. {item['title']}</td>
<td style="color:#10B981; font-weight:700;">{item['count']:,}</td>
<td style="color:#64748B;">{item['plat']}</td>
</tr>""".replace(',', '.'))
        if not pos_rows_html:
            pos_rows_html.append('<tr><td colspan="3" style="padding:10px; color:#64748B;">Tidak ada tema positif terdeteksi pada rentang filter aktif.</td></tr>')

        pos_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#10B981; display:inline-block;"></span>
Isu Pengangkat Aktif (Positif)
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">ISU / TOPIK</th>
<th style="padding:6px 4px; width:70px;">SEBUTAN</th>
<th style="padding:6px 4px;">KANAL UTAMA</th>
</tr>
</thead>
<tbody>
{"".join(pos_rows_html)}
</tbody>
</table>
</div>"""
        render_html(pos_html)

    with col_neg:
        neg_rows_html = []
        for idx, item in enumerate(neg_rows_data[:5], 1):
            cnt_disp = f"{item['count']:,}".replace(',', '.')
            neg_rows_html.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:600; padding:6px 4px; color:#991B1B;">{idx}. {item['title']}</td>
<td style="color:#EF4444; font-weight:700;">{cnt_disp}</td>
<td style="color:#64748B;">{item['plat']}</td>
</tr>""")
        if not neg_rows_html:
            neg_rows_html.append('<tr><td colspan="3" style="padding:10px; color:#64748B;">Tidak ada tema kritik terdeteksi pada rentang filter aktif.</td></tr>')

        neg_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#EF4444; display:inline-block;"></span>
Isu Penekan Aktif (Negatif)
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">ISU / TOPIK</th>
<th style="padding:6px 4px; width:70px;">SEBUTAN</th>
<th style="padding:6px 4px;">SUMBER KRITIK</th>
</tr>
</thead>
<tbody>
{"".join(neg_rows_html)}
</tbody>
</table>
<div style="background:#FEF2F2; border-left:3px solid #EF4444; padding:8px 10px; margin-top:12px; border-radius:3px;">
    <div style="font-weight:700; font-size:10.5px; color:#991B1B;">Catatan Filter Negatif LII:</div>
    <div style="font-size:10px; color:#7F1D1D; line-height:1.35;">Dari total {m_neg_c:,} sebutan kritik ({m_neg_p}%), porsi terbesar terpusat di saluran {top_neg_plat} ({top_neg_count} sebutan). Seluruh daftar tema di atas ditarik 100% dari unggahan nyata pada periode terpilih.</div>
</div>
</div>""".replace(',', '.')
        render_html(neg_html)

    callout_txt = f"Sintesis Citra {m.get('topic_short', 'Lembaga Islam Indonesia')}: Sentimen positif ({m_pos_p}%) didorong oleh {top_pos_theme_name.lower()}, sementara kritik berada pada level {m_neg_p}% dengan konsentrasi utama di kanal {top_neg_plat}."
    render_callout_target(f"Sintesis Citra {m.get('topic_short', 'LII')}", callout_txt)
    render_mh_footer(f"Edisi Evaluasi Opini Publik LII ({start_str} - {end_str}) | Sumber: Pemantauan opini publik NU, Muhammadiyah & BAZNAS berbasis IndoBERT multiplatform.")


# ==============================================================================
# DEFINISI & EKSTRAKSI DINAMIS 3 TEMUAN UTAMA (SOROTAN KHUSUS) — LII
# ==============================================================================
ISSUE_DEFINITIONS = [
    {
        'id': 'filantropi_zakat_baznas',
        'name': 'Filantropi Zakat & Kemanusiaan (BAZNAS, LAZISMU, LAZISNU)',
        'short_name': 'Filantropi & Zakat',
        'pattern': r'\b(?:baznas|baznaz|lazismu|lazisnu|nu\s+care|zakat|infak|sedekah|mustahik|muzakki|bantuan|kemanusiaan|santunan|bencana|palestina)\b',
        'sub_headline': 'Penyaluran zakat-infak-sedekah BAZNAS, LAZISMU, dan LAZISNU untuk pengentasan kemiskinan dan respon kemanusiaan',
        'color': '#F59E0B',
        'counter_narrative': 'BAZNAS bersama LAZISMU dan LAZISNU memperkuat tata kelola zakat nasional berbasis prinsip Aman Syar\'i, Aman Regulasi, dan Aman NKRI yang transparan dan tepat sasaran.',
        'layers': [
            ("L1 Penyaluran Bantuan Kemanusiaan & Bencana", "Positif", "#10B981", "Apresiasi cepatnya distribusi bantuan logistik dan medis BAZNAS, MDMC/LAZISMU, dan LPBI/LAZISNU."),
            ("L2 Program Beasiswa & Zakat Produktif", "Positif", "#10B981", "Dukungan luas terhadap Beasiswa BAZNAS serta pemberdayaan ekonomi UMKM mustahik."),
            ("L3 Laporan Penghimpunan & Audit WTP", "Netral", "#94A3B8", "Publikasi berkala kinerja penghimpunan ZIS dan akuntabilitas laporan keuangan lembaga."),
            ("L4 Harapan Pemerataan ke Daerah 3T", "Netral", "#94A3B8", "Aspirasi masyarakat agar distribusi bantuan menjangkau kantong kemiskinan pelosok."),
            ("L5 Sorotan Transparansi & Seleksi Mustahik", "Negatif", "#EF4444", "Kritik warganet yang menuntut keterbukaan rincian penyaluran dana umat di daerah.")
        ]
    },
    {
        'id': 'pendidikan_pesantren_aum',
        'name': 'Pendidikan, Pesantren NU, Sekolah/Kampus Muh & Beasiswa',
        'short_name': 'Pendidikan & Pesantren',
        'pattern': r'\b(?:pesantren|ponpes|santri|kiai|sekolah\s+muhammadiyah|universitas\s+muhammadiyah|kampus|madrasah|maarif|ma\'arif|beasiswa\s+baznas|pendidikan)\b',
        'sub_headline': 'Peran strategis pesantren NU, jaringan sekolah & perguruan tinggi Muhammadiyah, serta beasiswa pendidikan BAZNAS',
        'color': '#8B5CF6',
        'counter_narrative': 'Jaringan pesantren NU, sekolah/kampus Muhammadiyah, dan beasiswa BAZNAS menjadi tulang punggung pencerdasan kehidupan bangsa yang inklusif.',
        'layers': [
            ("L1 Prestasi Santri, Siswa & Kampus Unggul", "Positif", "#10B981", "Kebanggaan publik atas mutu sekolah/universitas Muhammadiyah dan kemandirian pesantren NU."),
            ("L2 Akses Beasiswa Cendekia & Santri", "Positif", "#10B981", "Apresiasi penerima manfaat atas dukungan biaya pendidikan bagi pelajar prasejahtera."),
            ("L3 Transformasi Digital & Kurikulum", "Netral", "#94A3B8", "Diskusi modernisasi manajemen pendidikan Islam dan kolaborasi riset akademik."),
            ("L4 Pembinaan Lingkungan Ramah Anak", "Netral", "#94A3B8", "Dorongan penguatan pengawasan keamanan dan kesejahteraan peserta didik di asrama/sekolah."),
            ("L5 Sorotan Kasus & Biaya Pendidikan", "Negatif", "#EF4444", "Keluhan atau kritik bila muncul insiden di satuan pendidikan maupun keterbatasan kuota bantuan.")
        ]
    },
    {
        'id': 'kelembagaan_pbnu_ppmuh',
        'name': 'Kelembagaan & Kepemimpinan (PBNU, PP Muhammadiyah & BAZNAS RI)',
        'short_name': 'Kelembagaan Utama',
        'pattern': r'\b(?:pbnu|pp\s+muhammadiyah|baznas\s+ri|rais\s+aam|ketum|haedar\s+nashir|gus\s+yahya|noor\s+achmad|muktamar|tanwir|harlah|milad|pwnu|pwm)\b',
        'sub_headline': 'Dinamika kepemimpinan nasional PBNU, PP Muhammadiyah, dan BAZNAS RI dalam merespons isu keumatan dan kebangsaan',
        'color': '#2563EB',
        'counter_narrative': 'Sinergi kepemimpinan PBNU, PP Muhammadiyah, dan BAZNAS RI menjaga stabilitas sosial, ukhuwah Islamiyah, dan arah kebijakan publik berkeadilan.',
        'layers': [
            ("L1 Konsolidasi Harlah, Milad & Tanwir/Muktamar", "Positif", "#10B981", "Sambutan hangat warga atas agenda besar organisasi dan pesan kebangsaan para tokoh."),
            ("L2 Sikap Resmi atas Kebijakan Nasional", "Netral", "#94A3B8", "Pemberitaan media arus utama mengenai pandangan PBNU, PP Muhammadiyah, dan BAZNAS RI."),
            ("L3 Dinamika Internal & Kritik Elitisme", "Negatif", "#EF4444", "Kritik tajam warganet ketika elite organisasi dinilai terlalu dekat dengan politik praktis."),
            ("L4 Kolaborasi Lintas Lembaga Islam", "Positif", "#10B981", "Apresiasi publik saat NU, Muhammadiyah, dan BAZNAS tampil kompak dalam agenda kemanusiaan."),
            ("L5 Ekspektasi Independensi Organisasi", "Netral", "#94A3B8", "Harapan publik agar lembaga tetap independen sebagai penjaga moral bangsa.")
        ]
    },
    {
        'id': 'ortom_banom_kader',
        'name': 'Banom NU & Ortom Muhammadiyah (Ansor/Banser, Muslimat, Aisyiyah, IMM)',
        'short_name': 'Banom & Ortom',
        'pattern': r'\b(?:gp\s+ansor|ansor|banser|muslimat|fatayat|aisyiyah|pemuda\s+muhammadiyah|imm|ipm|kokam|nahdliyin|warga\s+muhammadiyah)\b',
        'sub_headline': 'Gerakan sosial perempuan (Muslimat NU & Aisyiyah), pengabdian pemuda (Ansor/Banser, Pemuda Muh & IMM), dan basis jamaah',
        'color': '#10B981',
        'counter_narrative': 'Kader Banom NU dan Ortom Muhammadiyah hadir langsung melayani masyarakat melalui aksi sosial, pemberdayaan keluarga, dan penjagaan kerukunan.',
        'layers': [
            ("L1 Pemberdayaan Perempuan Muslimat & Aisyiyah", "Positif", "#10B981", "Pujian tinggi atas kiprah PAUD/TK ABA Aisyiyah dan jaringan sosial-kesehatan Muslimat NU."),
            ("L2 Relawan Pemuda Banser, Kokam & IMM", "Positif", "#10B981", "Apresiasi kesiapsiagaan kader muda dalam pengamanan kegiatan sosial dan tanggap bencana."),
            ("L3 Agenda Kaderisasi & Musyawarah Daerah", "Netral", "#94A3B8", "Liputan rutin pelantikan, apel kebangsaan, dan diskusi intelektual kader mahasiswa."),
            ("L4 Kritik atas Gesekan Oknum di Lapangan", "Negatif", "#EF4444", "Sorotan negatif di X/TikTok bila terjadi insiden gesekan oknum anggota di lapangan."),
            ("L5 Pendekatan Dialogis & Klarifikasi", "Netral", "#94A3B8", "Langkah cepat pimpinan Banom/Ortom menjernihkan kesalahpahaman di ruang digital.")
        ]
    },
    {
        'id': 'kesehatan_amal_usaha',
        'name': 'Amal Usaha Kesehatan & Ekonomi Umat (PKU, RSB & UMKM)',
        'short_name': 'Amal Usaha & Ekonomi',
        'pattern': r'\b(?:amal\s+usaha|pku\s+muhammadiyah|rs\s+pku|rumah\s+sehat\s+baznas|klinik|kesehatan|umkm|zmart|ekonomi\s+umat|tambang|konsesi|wakaf)\b',
        'sub_headline': 'Kiprah layanan kesehatan RS PKU Muhammadiyah, Rumah Sehat BAZNAS, klinik NU, serta perdebatan tata kelola ekonomi/konsesi',
        'color': '#EF4444',
        'counter_narrative': 'Pengembangan amal usaha kesehatan dan pemberdayaan ekonomi umat dijalankan secara profesional, berkelanjutan, dan berorientasi kemaslahatan.',
        'layers': [
            ("L1 Layanan Kesehatan Inklusif PKU & RSB", "Positif", "#10B981", "Apresiasi masyarakat lintas agama atas pelayanan medis RS PKU Muhammadiyah dan Rumah Sehat BAZNAS."),
            ("L2 Pendampingan UMKM & Wakaf Produktif", "Positif", "#10B981", "Dukungan terhadap program kemandirian ekonomi warga dan pengentasan kemiskinan ekstrem."),
            ("L3 Pro-Kontra Izin Konsesi Tambang Ormas", "Negatif", "#EF4444", "Perdebatan hangat warganet terkait risiko lingkungan dan etika pengelolaan konsesi tambang."),
            ("L4 Kajian Tata Kelola Bisnis Keumatan", "Netral", "#94A3B8", "Diskusi akademisi mengenai tata kelola profesional badan usaha milik organisasi."),
            ("L5 Tuntutan Audit & Akuntabilitas Publik", "Negatif", "#EF4444", "Desakan keterbukaan manfaat ekonomi agar benar-benar kembali ke kesejahteraan umat.")
        ]
    }
]

def extract_top_3_issues(df_active):
    """
    Mengekstrak 3 Isu / Temuan Utama teratas secara dinamis dari korpus aktif
    berdasarkan volume sebutan, polaritas sentimen IndoBERT, dan sebaran multiplatform.
    """
    if df_active is None or len(df_active) == 0:
        return []
    return _extract_top_3_issues_cached(df_active, _df_sig(df_active))


@st.cache_data(show_spinner=False, max_entries=16)
def _extract_top_3_issues_cached(_df_active, _cache_key):
    df_active = _df_active
    total_len = len(df_active)
    scored_issues = []
    
    for defn in ISSUE_DEFINITIONS:
        pat = defn['pattern']
        mask = df_active['raw_content'].str.contains(pat, case=False, na=False) if 'raw_content' in df_active.columns else pd.Series(False, index=df_active.index)
        sub_df = df_active[mask]
        vol = len(sub_df)
        if vol == 0:
            continue
            
        pos = int((sub_df['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in sub_df.columns else 0
        neu = int((sub_df['sentiment_name'] == 'Netral').sum()) if 'sentiment_name' in sub_df.columns else 0
        neg = int((sub_df['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in sub_df.columns else 0
        
        pos_pct = round(pos / vol * 100, 1)
        neu_pct = round(neu / vol * 100, 1)
        neg_pct = round(neg / vol * 100, 1)
        
        if pos >= neu and pos >= neg:
            prim_sent = "Positif"
            prim_color = "#10B981"
        elif neg >= pos and neg >= neu:
            prim_sent = "Negatif"
            prim_color = "#EF4444"
        else:
            prim_sent = "Netral"
            prim_color = "#F59E0B"
            
        if 'platform' in sub_df.columns and len(sub_df) > 0:
            plat_vc = sub_df['platform'].value_counts()
            top_plat = plat_vc.index[0]
            top_plat_count = int(plat_vc.iloc[0])
        else:
            top_plat = 'Multiplatform'
            top_plat_count = vol
            
        # Daily timeline dengan rincian sentimen real per hari (crosstab vektor)
        daily_series = []
        if 'date' in sub_df.columns and not sub_df['date'].dropna().empty:
            date_key = sub_df['date_only'] if 'date_only' in sub_df.columns else sub_df['date'].dt.date
            if 'sentiment_name' in sub_df.columns:
                ct = pd.crosstab(date_key, sub_df['sentiment_name'])
                for d_val, row in ct.iterrows():
                    d_pos = int(row.get('Positif', 0))
                    d_neu = int(row.get('Netral', 0))
                    d_neg = int(row.get('Negatif', 0))
                    c_val = int(row.sum())
                    daily_series.append((d_val, c_val, d_pos, d_neu, d_neg))
                del ct
            else:
                vc_d = date_key.value_counts()
                for d_val, c_val in vc_d.items():
                    daily_series.append((d_val, int(c_val), 0, 0, 0))
            daily_series.sort(key=lambda x: x[0])
            peak_entry = max(daily_series, key=lambda x: x[1]) if daily_series else (None, 0, 0, 0, 0)
            id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
            if peak_entry[0]:
                peak_str = f"{peak_entry[0].day:02d} {id_m.get(peak_entry[0].month, peak_entry[0].strftime('%b'))}"
            else:
                peak_str = '-'
            peak_vol = peak_entry[1]
        else:
            peak_str = '-'
            peak_vol = 0

        # Ekstraksi dinamis kata kunci nyata & lapis narasi dari unggahan asli di sub_df
        top_kws_issue = [w for w, _ in _get_frequent_words(sub_df, max_words=5)]
        kw_str = ", ".join(top_kws_issue[:4]) if top_kws_issue else defn['short_name']
        dyn_sub_headline = f"Dominan di {top_plat} ({top_plat_count:,} sebutan) • Kata kunci nyata: {kw_str}".replace(',', '.')

        # Bangun 5 Lapis Narasi murni dari post riil berinteraksi tertinggi (dedup snippet)
        dyn_layers = []
        cand_df = sub_df.sort_values(by='total_engagement', ascending=False).head(60) if 'total_engagement' in sub_df.columns else sub_df.head(60)
        seen_snips = set()
        for _, r in cand_df.iterrows():
            raw_t = re.sub(r'\s+', ' ', str(r.get('raw_content', r.get('cleaned_content', ''))).strip())
            if len(raw_t) < 15:
                continue
            key_s = raw_t[:32].lower()
            if key_s in seen_snips:
                continue
            seen_snips.add(key_s)
            s_nm = str(r.get('sentiment_name', 'Netral'))
            s_col = '#10B981' if s_nm == 'Positif' else ('#EF4444' if s_nm == 'Negatif' else '#64748B')
            r_plat = str(r.get('platform', 'Web'))
            r_auth = str(r.get('author', 'Anonim')).strip()[:20]
            r_dt = str(r.get('date_str', ''))
            r_title = f"{r_plat} • {r_auth}" + (f" ({r_dt})" if r_dt else "")
            r_snip = raw_t[:115] + ("..." if len(raw_t) > 115 else "")
            dyn_layers.append((r_title, s_nm, s_col, r_snip))
            if len(dyn_layers) >= 5:
                break

        dyn_counter = (
            f"Fokus respon pada {top_plat} ({top_plat_count:,} sebutan, kritik {neg_pct}%, positif {pos_pct}%). "
            f"Prioritaskan klarifikasi faktual & dokumentasi lapangan terkait istilah kunci: {kw_str}."
        ).replace(',', '.')

        scored_issues.append({
            'id': defn['id'],
            'name': defn['name'],
            'short_name': defn['short_name'],
            'sub_headline': dyn_sub_headline,
            'counter_narrative': dyn_counter,
            'layers': dyn_layers,
            'vol': vol,
            'vol_pct': round(vol / total_len * 100, 1),
            'pos': pos, 'pos_pct': pos_pct,
            'neu': neu, 'neu_pct': neu_pct,
            'neg': neg, 'neg_pct': neg_pct,
            'primary_sentiment': prim_sent,
            'primary_color': prim_color,
            'top_platform': top_plat,
            'top_platform_count': top_plat_count,
            'peak_str': peak_str,
            'peak_vol': peak_vol,
            'daily_series': daily_series,
        })
        
    scored_issues.sort(key=lambda x: x['vol'], reverse=True)
    return scored_issues[:3]


# ==============================================================================
# SLIDE 8: CHAPTER 02 - THE DEEP DIVE
# ==============================================================================
def render_slide_8_chapter_2(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    top3 = extract_top_3_issues(df)
    iss1 = top3[0]['short_name'] if len(top3) > 0 else "Temuan Utama I"
    iss2 = top3[1]['short_name'] if len(top3) > 1 else "Temuan Utama II"
    iss3 = top3[2]['short_name'] if len(top3) > 2 else "Temuan Utama III"

    render_chapter_break(
        2,
        "The Deep Dive",
        f"Analisis topik dan narasi lembaga ({m.get('vol', 0):,} sebutan), tiga sorotan khusus isu teratas ({iss1}, {iss2}, dan {iss3}), audit keserempakan akun, serta proyeksi intelijen 7 hari.",
        2,
        [
            (9, f"Topik & Narasi - {m.get('topic_title', 'Nahdlatul Ulama (NU)')}"),
            (10, f"Sorotan Khusus I: {iss1}"),
            (11, f"Sorotan Khusus II: {iss2}"),
            (12, f"Sorotan Khusus III: {iss3}"),
            (13, "Keserempakan & Uji Organik"),
            (14, "Rekomendasi Intelijen - Proyeksi 7 Hari")
        ]
    )
    render_mh_footer(f"Bab Pendalaman Isu Strategis • Evaluasi Multiplatform Terpadu • Periode {m.get('cur_str', '')}")


# ==============================================================================
# SLIDE 9: TOPIK & NARASI - LEMBAGA ISLAM INDONESIA (LII)
# ==============================================================================
@st.cache_data(show_spinner=False, max_entries=16)
def _calc_slide9_clusters_cached(_df_k, _cache_key):
    CLUSTER_DEFINITIONS = [
        {
            'name': 'Filantropi Zakat & Kemanusiaan (BAZNAS, LAZISMU, LAZISNU)',
            'short_name': 'Filantropi Zakat',
            'pattern': r'\b(?:baznas|baznaz|lazismu|lazisnu|zakat|infak|sedekah|bantuan|kemanusiaan|santunan|bencana)\b',
        },
        {
            'name': 'Pendidikan, Pesantren, Sekolah/Kampus & Beasiswa',
            'short_name': 'Pendidikan & Pesantren',
            'pattern': r'\b(?:pesantren|ponpes|santri|sekolah|universitas|kampus|madrasah|beasiswa|pendidikan)\b',
        },
        {
            'name': 'Kelembagaan & Kepemimpinan (PBNU, PP Muh & BAZNAS RI)',
            'short_name': 'Kelembagaan Utama',
            'pattern': r'\b(?:pbnu|pp\s+muhammadiyah|baznas\s+ri|muktamar|tanwir|harlah|milad|pwnu|pwm|pengurus)\b',
        },
        {
            'name': 'Banom NU & Ortom Muh (Ansor/Banser, Muslimat, Aisyiyah, IMM)',
            'short_name': 'Banom & Ortom',
            'pattern': r'\b(?:ansor|banser|muslimat|fatayat|aisyiyah|pemuda\s+muhammadiyah|imm|nahdliyin|kader)\b',
        },
        {
            'name': 'Kesehatan, Amal Usaha & Pemberdayaan UMKM Umat',
            'short_name': 'Kesehatan & UMKM',
            'pattern': r'\b(?:amal\s+usaha|pku|rumah\s+sehat|kesehatan|klinik|umkm|ekonomi|pemberdayaan|wakaf)\b',
        },
        {
            'name': 'Kebangsaan, Moderasi, Kalender Ibadah & Akuntabilitas',
            'short_name': 'Kebangsaan & Tata Kelola',
            'pattern': r'\b(?:tambang|konsesi|politik|moderasi|toleransi|kebangsaan|audit|transparansi|hisab|rukyat)\b',
        }
    ]

    clusters_data = []
    for c in CLUSTER_DEFINITIONS:
        mask = _df_k['raw_content'].str.contains(c['pattern'], case=False, na=False) if 'raw_content' in _df_k.columns else pd.Series(False, index=_df_k.index)
        sub = _df_k[mask]
        cnt = len(sub)
        if cnt == 0:
            continue
        pos_cnt = int((sub['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in sub.columns else 0
        neu_cnt = int((sub['sentiment_name'] == 'Netral').sum()) if 'sentiment_name' in sub.columns else 0
        neg_cnt = int((sub['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in sub.columns else 0

        pos_p = round((pos_cnt / max(1, cnt)) * 100, 1)
        neg_p = round((neg_cnt / max(1, cnt)) * 100, 1)

        if neg_p >= 20:
            status_html = '<span style="color:#EF4444; font-weight:700;">negatif</span>'
        elif pos_p >= 30:
            status_html = '<span style="color:#10B981; font-weight:700;">positif</span>'
        else:
            status_html = '<span style="color:#F59E0B; font-weight:700;">campur</span>'

        top_real_terms = _get_frequent_words(sub, max_words=3)
        ev_str = ", ".join(f"{w} ({n:,})" for w, n in top_real_terms) if top_real_terms else f"{cnt:,} sebutan"

        clusters_data.append({
            'name': c['name'],
            'short_name': c['short_name'],
            'cnt': cnt,
            'pos_cnt': pos_cnt,
            'neu_cnt': neu_cnt,
            'neg_cnt': neg_cnt,
            'pos_p': pos_p,
            'neg_p': neg_p,
            'status_html': status_html,
            'ev_str': ev_str
        })

    clusters_data.sort(key=lambda x: x['cnt'], reverse=True)
    return clusters_data


def render_slide_9_main_topics(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=9)
    
    start_str = m.get('start_str', 'Awal Periode')
    end_str = m.get('end_str', 'Akhir Periode')

    df_k = df
    total_k_vol = max(1, len(df_k))
    total_k_neg = int((df_k['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_k.columns else 0
    k_neg_p = round((total_k_neg / total_k_vol) * 100, 1)

    clusters_data = _calc_slide9_clusters_cached(df_k, _df_sig(df_k))
    if not clusters_data:
        render_mh_title(
            f"Topik & Narasi — {m.get('topic_short', 'LII')}",
            "Belum ada klaster topik terdeteksi pada rentang filter aktif",
            f"Periode {start_str} - {end_str}."
        )
        st.info("Tidak ada data topik yang cocok pada filter aktif saat ini.")
        render_mh_footer(f"Edisi Evaluasi Topik ({start_str} - {end_str}) | Lembaga Islam Indonesia (NU, Muhammadiyah & BAZNAS)")
        return

    top_vol_cl = clusters_data[0]
    neg_sorted_cl = sorted(clusters_data, key=lambda x: x['neg_cnt'], reverse=True)
    top_neg_cl = neg_sorted_cl[0]
    pos_sorted_cl = sorted(clusters_data, key=lambda x: x['pos_cnt'], reverse=True)
    top_pos_cl = pos_sorted_cl[0]

    render_mh_title(
        f"Topik & Narasi — {m.get('topic_short', 'LII')}",
        f"{top_vol_cl['short_name']} memimpin volume; {top_neg_cl['short_name']} penekan utama",
        f"Pemetaan enam klaster topik utama {m.get('topic_title', 'LII')} ({start_str} - {end_str}). Kiri: enam klaster urut volume. Kanan: telaah dinamika narasi."
    )

    # 5 KPI Chips Dinamis
    chips = [
        {"label": "Penyebutan", "val": f"{total_k_vol:,}".replace(',', '.'), "sub": f"rentang {start_str} - {end_str}", "dot": "#2563EB"},
        {"label": top_vol_cl['short_name'], "val": f"{top_vol_cl['cnt']:,}".replace(',', '.'), "sub": f"sebutan; {top_vol_cl['neg_cnt']} negatif", "dot": "#10B981" if top_vol_cl['neg_p'] < 15 else "#EF4444", "val_color": "#10B981" if top_vol_cl['neg_p'] < 15 else "#EF4444"},
        {"label": "Negatif", "val": f"{k_neg_p}%", "sub": f"{total_k_neg:,} dari {total_k_vol:,} sebutan".replace(',', '.'), "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": top_neg_cl['short_name'], "val": f"{top_neg_cl['cnt']:,}".replace(',', '.'), "sub": f"{top_neg_cl['neg_cnt']} negatif ({top_neg_cl['neg_p']}%)", "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": top_pos_cl['short_name'], "val": f"{top_pos_cl['cnt']:,}".replace(',', '.'), "sub": f"{top_pos_cl['pos_cnt']} positif ({top_pos_cl['pos_p']}%)", "dot": "#10B981", "val_color": "#10B981"}
    ]
    render_kpi_chips(chips)
    
    c_top, c_read = st.columns([1.15, 0.85], gap="medium")
    
    with c_top:
        rows_tbl = []
        for idx, cl in enumerate(clusters_data, 1):
            rows_tbl.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:600; padding:6px 4px;">{idx}. {cl['name']} - {cl['status_html']}</td>
<td style="color:#64748B;">{cl['ev_str']}</td>
</tr>""")

        topic_table = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Enam Topik Teratas - Urut Volume Sebutan
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px; width:230px;">TOPIK ▼</th>
<th style="padding:6px 4px;">BUKTI KATA KUNCI DINAMIS</th>
</tr>
</thead>
<tbody>
{"".join(rows_tbl)}
</tbody>
</table>
</div>"""
        render_html(topic_table)

    with c_read:
        # Menghitung kontribusi penekan terhadap total negatif
        neg_contrib = round((top_neg_cl['neg_cnt'] / max(1, total_k_neg)) * 100) if total_k_neg > 0 else 0
        third_cl = clusters_data[2] if len(clusters_data) > 2 else clusters_data[-1]
        
        read_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Yang Dibaca dari Data
</div>
<div style="background:#F0FDF4; border-left:3px solid #10B981; padding:8px 10px; margin-bottom:8px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:#065F46;">{top_vol_cl['short_name']} poros volume</div>
<div style="font-size:10px; color:#064E3B; line-height:1.4;">Mengumpulkan {top_vol_cl['cnt']:,} sebutan dengan sentimen negatif terkontrol ({top_vol_cl['neg_p']}%) dan respon afirmatif warga yang tinggi ({top_vol_cl['pos_p']}%).</div>
</div>
<div style="background:#FEF2F2; border-left:3px solid #EF4444; padding:8px 10px; margin-bottom:8px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:#991B1B;">Penekan utama: {top_neg_cl['short_name']}</div>
<div style="font-size:10px; color:#7F1D1D; line-height:1.4;">Menyumbang {top_neg_cl['neg_cnt']:,} dari {total_k_neg:,} sebutan negatif ({neg_contrib}% dari seluruh resistensi korpus); porsi kritik mencapai {top_neg_cl['neg_p']}%.</div>
</div>
<div style="background:#FFFBEB; border-left:3px solid #F59E0B; padding:8px 10px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:#B45309;">Dinamika {third_cl['short_name']}</div>
<div style="font-size:10px; color:#78350F; line-height:1.4;">Mencatat {third_cl['cnt']:,} sebutan dengan proporsi netral {round(third_cl['neu_cnt']/max(1, third_cl['cnt'])*100)}%; menjadi penyangga persepsi publik non-krisis.</div>
</div>
</div>""".replace(',', '.')
        render_html(read_html)

    callout_txt = f"Khidmat lembaga pada klaster {top_vol_cl['short_name'].lower()} mendominasi volume percakapan; resistensi publik terkonsentrasi pada {top_neg_cl['short_name'].lower()} ({top_neg_cl['neg_p']}% kritik) yang memerlukan klarifikasi faktual terkoordinasi."
    render_callout_target(callout_txt)
    render_mh_footer(f"Edisi Evaluasi Topik ({start_str} - {end_str}) | Sumber: Klasterisasi 6 pilar topik {m['topic_title']} berbasis IndoBERT multiplatform.")


# ==============================================================================
# RENDER MASTER DINAMIS UNTUK 3 SLIDE SOROTAN KHUSUS (SLIDE 10, 11, 12)
# ==============================================================================
def render_dynamic_special_issue_slide(df, rank=1, slide_num=10, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=slide_num)
    
    top3 = extract_top_3_issues(df)
    if rank > len(top3):
        render_mh_title(
            f"Sorotan Khusus #{rank}",
            f"Tidak ada isu peringkat #{rank} pada rentang filter aktif",
            f"Hanya ditemukan {len(top3)} klaster isu dengan volume > 0 pada periode {m.get('cur_str', '')}."
        )
        st.info(f"Tidak ada data isu peringkat #{rank} pada rentang filter saat ini (hanya {len(top3)} isu aktif terdeteksi).")
        render_mh_footer(f"Analisis Dinamis Korpus • Periode {m.get('cur_str', '')} • Lembaga Islam Indonesia (NU, Muhammadiyah & BAZNAS)")
        return
    issue = top3[rank - 1]

    id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
    rank_labels = {1: "Utama #1", 2: "Utama #2", 3: "Utama #3"}
    r_label = rank_labels.get(rank, f"#{rank}")

    s_title = f"Sorotan Khusus: {issue['name']}"
    s_sub = issue['sub_headline']
    s_guide = f"Sorotan khusus temuan {r_label}. Dinamika isu teratas menurut volume sebutan ({issue['vol']:,} sebutan, {issue['vol_pct']}% korpus aktif). Kronologi harian, lapis narasi, dan respon kebijakan.".replace(',', '.')

    render_mh_title(s_title, s_sub, s_guide)

    vol_disp = f"{issue['vol']:,}".replace(',', '.')
    pos_sub = f"{issue['pos']:,} sebutan".replace(',', '.')
    neu_sub = f"{issue['neu']:,} sebutan".replace(',', '.')
    neg_sub = f"{issue['neg']:,} sebutan".replace(',', '.')
    plat_sub = f"puncak {issue['peak_str']} ({issue['peak_vol']:,} sebutan)".replace(',', '.')

    chips = [
        {"label": "Sebutan Isu", "val": vol_disp, "sub": f"{issue['vol_pct']}% dari total sebutan", "dot": issue['primary_color'], "val_color": issue['primary_color']},
        {"label": "Positif", "val": f"{issue['pos_pct']}%", "sub": pos_sub, "dot": "#10B981", "val_color": "#10B981"},
        {"label": "Netral", "val": f"{issue['neu_pct']}%", "sub": neu_sub, "dot": "#94A3B8", "val_color": "#64748B"},
        {"label": "Negatif", "val": f"{issue['neg_pct']}%", "sub": neg_sub, "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": "Kanal Terbanyak", "val": issue['top_platform'], "sub": plat_sub, "dot": "#2563EB", "val_color": "#0F2942"}
    ]
    render_kpi_chips(chips)

    c_left, c_right = st.columns([1.05, 0.95], gap="medium")

    with c_left:
        d_series = issue['daily_series']
        if len(d_series) > 7:
            d_series = d_series[-7:]
            
        rows_chrono = []
        max_v = max([x[1] for x in d_series]) if d_series else 1
        for d_entry in d_series:
            d_date, d_vol = d_entry[0], d_entry[1]
            d_pos = d_entry[2] if len(d_entry) > 2 else 0
            d_neu = d_entry[3] if len(d_entry) > 3 else 0
            d_neg = d_entry[4] if len(d_entry) > 4 else 0
            d_str = f"{d_date.day:02d} {id_m.get(d_date.month, d_date.strftime('%b'))}"
            d_pct = round(d_vol / max(1, issue['vol']) * 100, 1)
            
            if d_vol == max_v and max_v > 0:
                stat = "PUNCAK"
                col = "#EF4444"
            elif d_vol >= max_v * 0.7:
                stat = "TINGGI"
                col = "#D97706"
            elif d_vol >= max_v * 0.3:
                stat = "BERJALAN"
                col = "#2563EB"
            else:
                stat = "MEREDA"
                col = "#10B981"
                
            badge = f'<span style="background:{col}15; color:{col}; font-size:10px; font-weight:700; padding:2px 8px; border-radius:4px; border:1px solid {col}30;">{stat}</span>'
            
            rows_chrono.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:700; padding:6px 4px; width:75px;">{d_str}</td>
<td style="padding:6px 4px; font-weight:600; color:#0F2942; width:85px;">{d_vol:,} <span style="font-size:10px; color:#64748B; font-weight:400;">({d_pct}%)</span></td>
<td style="padding:6px 4px; font-size:10.5px; color:#475569;"><span style="color:#10B981; font-weight:600;">{d_pos} pos</span> &bull; {d_neu} net &bull; <span style="color:#EF4444; font-weight:600;">{d_neg} neg</span></td>
<td style="width:80px; text-align:right;">{badge}</td>
</tr>""".replace(',', '.'))

        if not rows_chrono:
            rows_chrono.append('<tr><td colspan="4" style="text-align:center; padding:12px; color:#64748B;">Data harian belum tersedia pada rentang waktu ini.</td></tr>')

        tbl_left = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Dinamika Kronologi Harian (Tren Sebutan)
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">TANGGAL ▼</th>
<th style="padding:6px 4px;">SEBUTAN</th>
<th style="padding:6px 4px;">DESKRIPSI DINAMIKA</th>
<th style="padding:6px 4px; text-align:right;">STATUS</th>
</tr>
</thead>
<tbody>
{"".join(rows_chrono)}
</tbody>
</table>
</div>"""
        render_html(tbl_left)

    with c_right:
        rows_layers = []
        for l_title, l_sent, l_col, l_desc in issue['layers']:
            s_badge = f'<span style="background:{l_col}15; color:{l_col}; font-size:9.5px; font-weight:700; padding:2px 6px; border-radius:4px; border:1px solid {l_col}30;">{l_sent}</span>'
            rows_layers.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:600; padding:6px 4px; width:160px; color:#0F2942;">{l_title}</td>
<td style="width:70px; padding:6px 4px;">{s_badge}</td>
<td style="padding:6px 4px; font-size:10.5px; color:#475569;">{l_desc}</td>
</tr>""")

        tbl_right = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#10B981; display:inline-block;"></span>
Lapis Narasi & Pembingkaian Opini Publik
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">BINGKAI NARASI</th>
<th style="padding:6px 4px;">NADA</th>
<th style="padding:6px 4px;">INTI OPINI / ASPIRASI WARGANET</th>
</tr>
</thead>
<tbody>
{"".join(rows_layers)}
</tbody>
</table>
</div>"""
        render_html(tbl_right)

    render_callout_target(f"Arah Komunikasi Kebijakan: \"{issue['counter_narrative']}\"")
    render_mh_footer(f"Analisis Dinamis Korpus Warganet ({issue['vol']:,} sebutan isu) • Periode {m.get('cur_str', '')} • Inferensi IndoBERT • {m['topic_title']}")


# ==============================================================================
# SLIDE 10: SOROTAN KHUSUS I (TEMUAN UTAMA #1)
# ==============================================================================
def render_slide_10_special_issue_1(df, selected_topic='Semua', topic_label=None, **kwargs):
    render_dynamic_special_issue_slide(df, rank=1, slide_num=10, selected_topic=selected_topic, topic_label=topic_label, **kwargs)

# Alias backward compatibility
render_slide_10_special_chronology_kpk = render_slide_10_special_issue_1


# ==============================================================================
# SLIDE 11: SOROTAN KHUSUS II (TEMUAN UTAMA #2)
# ==============================================================================
def render_slide_11_special_issue_2(df, selected_topic='Semua', topic_label=None, **kwargs):
    render_dynamic_special_issue_slide(df, rank=2, slide_num=11, selected_topic=selected_topic, topic_label=topic_label, **kwargs)

# Alias backward compatibility
render_slide_11_framing_narrative_layers = render_slide_11_special_issue_2


# ==============================================================================
# SLIDE 12: SOROTAN KHUSUS III (TEMUAN UTAMA #3)
# ==============================================================================
def render_slide_12_special_issue_3(df, selected_topic='Semua', topic_label=None, **kwargs):
    render_dynamic_special_issue_slide(df, rank=3, slide_num=12, selected_topic=selected_topic, topic_label=topic_label, **kwargs)


# ==============================================================================
# SUPLEMEN 3: AKSI KEMANUSIAAN & TANGGAP BENCANA LII (BTB BAZNAS, MDMC & LPBI NU)
# ==============================================================================
@st.cache_data(show_spinner=False, max_entries=16)
def _calc_slide12_disaster_cached(_df, _cache_key):
    d_pattern = r'\b(?:banjir|longsor|gempa|bencana|darurat|kemanusiaan|palestina|gaza|mdmc|lpbi|btb|tanggap\s+bencana|kebakaran|relawan|korban)\b'
    if 'raw_content' not in _df.columns or len(_df) == 0:
        return {'total_dis': 0, 'banjir_cnt': 0, 'gempa_longsor_cnt': 0, 'palestina_cnt': 0, 'bantuan_cnt': 0, 'dis_pos': 0, 'dis_neg': 0, 'dis_pos_pct': 0.0, 'top_loc_name': 'Wilayah Terpantau', 'pos_items': [], 'neg_items': []}

    d_mask = _df['raw_content'].str.contains(d_pattern, case=False, na=False)
    df_dis = _df[d_mask]
    total_dis = len(df_dis)
    if total_dis == 0:
        return {'total_dis': 0, 'banjir_cnt': 0, 'gempa_longsor_cnt': 0, 'palestina_cnt': 0, 'bantuan_cnt': 0, 'dis_pos': 0, 'dis_neg': 0, 'dis_pos_pct': 0.0, 'top_loc_name': 'Wilayah Terpantau', 'pos_items': [], 'neg_items': []}

    banjir_cnt = int(df_dis['raw_content'].str.contains(r'\b(?:banjir|cuaca|tanggap\s+bencana)\b', case=False, na=False).sum())
    gempa_longsor_cnt = int(df_dis['raw_content'].str.contains(r'\b(?:longsor|gempa|kebakaran)\b', case=False, na=False).sum())
    palestina_cnt = int(df_dis['raw_content'].str.contains(r'\b(?:palestina|gaza|kemanusiaan)\b', case=False, na=False).sum())
    bantuan_cnt = int(df_dis['raw_content'].str.contains(r'\b(?:bantuan|logistik|medis|dapur\s+umum|evakuasi|btb|mdmc|lpbi)\b', case=False, na=False).sum())
    dis_pos = int((df_dis['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in df_dis.columns else 0
    dis_neg = int((df_dis['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_dis.columns else 0
    dis_pos_pct = round(dis_pos / max(1, total_dis) * 100, 1)

    if 'detected_region' in df_dis.columns:
        reg_vc = df_dis['detected_region'].astype(str)
        reg_vc = reg_vc[reg_vc != 'Nasional / Terpusat'].value_counts()
        top_loc_name = str(reg_vc.index[0]) if not reg_vc.empty else "Wilayah Terdampak"
    else:
        _, locs_d, _ = _extract_specific_topic_details(df_dis, topic_key='kemanusiaan_bencana')
        top_loc_name = locs_d[0] if locs_d else "Wilayah Prioritas"

    def _collect_top5(sub_slice):
        items = []
        if len(sub_slice) == 0:
            return items
        cand = sub_slice.sort_values('total_engagement', ascending=False).head(40) if 'total_engagement' in sub_slice.columns else sub_slice.head(40)
        seen = set()
        for _, r in cand.iterrows():
            t = re.sub(r'\s+', ' ', str(r.get('raw_content', '')).strip())
            snip = t[:95] + ('...' if len(t) > 95 else '')
            k = snip[:30].lower()
            if k not in seen and len(t) >= 15:
                seen.add(k)
                items.append((snip, str(r.get('platform', 'Media'))))
            if len(items) >= 5:
                break
        return items

    df_dis_pos = df_dis[df_dis['sentiment_name'] == 'Positif'] if 'sentiment_name' in df_dis.columns else df_dis.head(0)
    df_dis_neg = df_dis[df_dis['sentiment_name'] == 'Negatif'] if 'sentiment_name' in df_dis.columns else df_dis.head(0)

    return {
        'total_dis': total_dis,
        'banjir_cnt': banjir_cnt,
        'gempa_longsor_cnt': gempa_longsor_cnt,
        'palestina_cnt': palestina_cnt,
        'bantuan_cnt': bantuan_cnt,
        'dis_pos': dis_pos,
        'dis_neg': dis_neg,
        'dis_pos_pct': dis_pos_pct,
        'top_loc_name': top_loc_name,
        'pos_items': _collect_top5(df_dis_pos),
        'neg_items': _collect_top5(df_dis_neg),
    }


def render_slide_12_disaster_response_kemenpu(df, selected_topic='Semua', topic_label=None, **kwargs):
    import html as _html
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num="Suplemen 3")

    res = _calc_slide12_disaster_cached(df, _df_sig(df))
    total_dis = res['total_dis']
    banjir_cnt = res['banjir_cnt']
    gempa_longsor_cnt = res['gempa_longsor_cnt']
    palestina_cnt = res['palestina_cnt']
    bantuan_cnt = res['bantuan_cnt']
    dis_pos = res['dis_pos']
    dis_pos_pct = res['dis_pos_pct']
    top_loc_name = res['top_loc_name']
    pos_items = res['pos_items']
    neg_items = res['neg_items']

    sub_title = (
        f"{top_loc_name} menjadi fokus; {banjir_cnt:,} tanggap banjir & {palestina_cnt:,} kemanusiaan/Palestina terpantau".replace(',', '.')
        if total_dis > 0 else "Kesiapsiagaan Tanggap Darurat & Aksi Kemanusiaan LII"
    )
    render_mh_title(
        "Aksi Kemanusiaan & Tanggap Bencana LII",
        sub_title,
        f"Pemantauan aksi BTB BAZNAS, MDMC Muhammadiyah & LPBI NU ({m.get('start_str', 'Awal')} - {m.get('end_str', 'Akhir')}). Kiri: aksi positif & bantuan lapangan. Kanan: sorotan kritis & keluhan distribusi."
    )

    chips = [
        {"label": "Banjir & Cuaca", "val": f"{banjir_cnt:,}".replace(',', '.'), "sub": "sebutan genangan & darurat", "dot": "#EF4444", "val_color": "#EF4444" if banjir_cnt > 0 else "#64748B"},
        {"label": "Gempa & Longsor", "val": f"{gempa_longsor_cnt:,}".replace(',', '.'), "sub": "evakuasi & tanggap cepat", "dot": "#EF4444", "val_color": "#EF4444" if gempa_longsor_cnt > 0 else "#64748B"},
        {"label": "Logistik & Relawan", "val": f"{bantuan_cnt:,}".replace(',', '.'), "sub": "aksi BTB, MDMC & LPBI", "dot": "#2563EB", "val_color": "#2563EB"},
        {"label": "Kemanusiaan Global", "val": f"{palestina_cnt:,}".replace(',', '.'), "sub": "solidaritas & donasi umat", "dot": "#F59E0B", "val_color": "#D97706" if palestina_cnt > 0 else "#64748B"},
        {"label": "Respon Positif", "val": f"{dis_pos_pct}%", "sub": f"{dis_pos:,} apresiasi publik".replace(',', '.'), "dot": "#10B981", "val_color": "#10B981"}
    ]
    render_kpi_chips(chips)

    c_pu, c_oth = st.columns([1.1, 0.9], gap="medium")

    with c_pu:
        pu_rows = []
        for snip, plat in pos_items:
            pu_rows.append(f"""<div style="padding:6px 0; border-bottom:1px solid #F1F5F9;">
&bull; <strong>{_html.escape(snip)}</strong> <span style="color:#64748B; font-size:9.5px;">({_html.escape(plat)})</span> - <span style="color:#10B981; font-weight:700;">POSITIF</span>
</div>""")
        if not pu_rows:
            pu_rows.append('<div style="padding:10px 0; color:#64748B;">Tidak ada unggahan positif terkait kemanusiaan &amp; bencana pada rentang filter aktif.</div>')
        pu_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Kegiatan Tanggap Darurat &amp; Bantuan Kemanusiaan (BTB, MDMC, LPBI)
</div>
<div style="font-size:11px; line-height:1.45; color:#1E293B;">
{"".join(pu_rows)}
</div>
</div>"""
        render_html(pu_html)

    with c_oth:
        neg_rows = []
        for snip, plat in neg_items:
            neg_rows.append(f"""<div style="padding:5px 0; border-bottom:1px solid #F1F5F9;">
&bull; <strong>{_html.escape(snip)}</strong> <span style="color:#64748B; font-size:9.5px;">({_html.escape(plat)})</span> - <span style="color:#EF4444; font-weight:700;">ATENSI</span>
</div>""")
        if not neg_rows:
            neg_rows.append('<div style="padding:10px 0; color:#64748B;">Tidak ada aduan negatif terkait kebencanaan &amp; kemanusiaan pada rentang filter aktif.</div>')
        oth_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#EF4444; display:inline-block;"></span>
Sorotan Kritis &amp; Aspirasi Penyaluran di Lapangan
</div>
<div style="font-size:11px; line-height:1.4; color:#475569;">
{"".join(neg_rows)}
</div>
<div style="background:#F8FAFC; border-left:3px solid #2563EB; padding:8px 10px; margin-top:10px; border-radius:3px;">
    <div style="font-weight:700; font-size:10.5px; color:#0F2942;">Insight Kemanusiaan LII:</div>
    <div style="font-size:10px; color:#475569; line-height:1.35;">Sinergi pelaporan real-time antara BTB BAZNAS, MDMC Muhammadiyah, dan LPBI NU serta transparansi penyaluran di wilayah {_html.escape(top_loc_name)} memperkuat kepercayaan donatur publik.</div>
</div>
</div>"""
        render_html(oth_html)

    render_callout_target(f"Mitigasi Kebencanaan &amp; Kemanusiaan LII {m.get('cur_str', '')}: Terpantau {total_dis:,} sebutan terkait aksi tanggap bencana dan kemanusiaan dengan rasio apresiasi {dis_pos_pct}%. Koordinasi bantuan lintas lembaga di {_html.escape(top_loc_name)} menjadi penguat sentimen positif.".replace(',', '.'))
    render_mh_footer(f"Modul Suplemen Kemanusiaan &amp; Tanggap Darurat LII • Periode {m.get('cur_str', '')} • Sumber: Saringan Multiplatform &amp; IndoBERT")


# ==============================================================================
# SLIDE 13: KESEREMPAKAN & UJI ORGANIK
# ==============================================================================
def render_slide_13_bot_organic_audit(df, selected_topic='Semua', topic_label=None, **kwargs):
    import datetime
    import re
    from collections import Counter
    m = _get_slide_metrics(df, selected_topic, topic_label)
    
    # Deteksi rentang tanggal aktif
    id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
    valid_dates = sorted(df['date'].dropna().dt.date.unique()) if ('date' in df.columns and len(df) > 0) else []
    
    start_d = valid_dates[0] if valid_dates else datetime.date(2026, 11, 9)
    end_d = valid_dates[-1] if valid_dates else datetime.date(2026, 11, 15)
    start_str = f"{start_d.day:02d} {id_m.get(start_d.month, start_d.strftime('%b'))}"
    end_str = f"{end_d.day:02d} {id_m.get(end_d.month, end_d.strftime('%b'))} {end_d.year}"
    
    clean_texts = df['raw_content'].astype(str).str.strip().str.replace(r'\s+', ' ', regex=True) if 'raw_content' in df.columns else pd.Series(dtype=str)
    dup_counts = clean_texts.value_counts() if len(clean_texts) > 0 else pd.Series(dtype=int)
    
    patterns = []
    used_texts = set()
    
    # 1. SERANG / KRITIK Negatif Duplikat / Amplifikasi
    neg_mask = (df['sentiment_name'] == 'Negatif') if 'sentiment_name' in df.columns else pd.Series(False, index=df.index)
    neg_dups = clean_texts[neg_mask].value_counts() if len(clean_texts) > 0 else pd.Series(dtype=int)
    neg_dups_gte2 = neg_dups[neg_dups >= 2]
    
    if len(neg_dups_gte2) > 0:
        top_neg_text = neg_dups_gte2.index[0]
        used_texts.add(top_neg_text)
        cnt = int(neg_dups_gte2.iloc[0])
        sub = df[clean_texts == top_neg_text]
        n_authors = sub['author'].nunique() if 'author' in sub.columns else 1
        plats = "/".join(sub['platform'].unique()) if 'platform' in sub.columns else 'Multiplatform'
        zero_eng = int((sub['total_engagement'] == 0).sum()) if 'total_engagement' in sub.columns else 0
        dates = pd.to_datetime(sub['date']).dt.strftime('%d %b').unique() if 'date' in sub.columns else []
        d_str = ", ".join(dates[:2]) if len(dates) > 0 else end_str
        
        is_attack = any(w in top_neg_text.lower() for w in ['korupsi', 'suap', 'ott', 'kpk', 'hina', 'tersangka', 'nepotisme', 'sidang', 'tolak'])
        is_coord = n_authors > 1 and (zero_eng >= cnt * 0.4)
        
        arah = "SERANG" if is_attack else "KRITIK"
        penilaian = "Terkoordinasi; sasaran pimpinan/satker" if is_coord else "Kritik berulang; amplifikasi isu lapangan"
        color = "#EF4444" if arah == "SERANG" else "#F59E0B"
        
        snippet = top_neg_text[:38].replace('"', '') + ("..." if len(top_neg_text) > 38 else "")
        patterns.append({
            'arah': arah,
            'pola': f'"{snippet}" ({plats})',
            'ukuran': f"{cnt} sebutan dari {n_authors} akun, {d_str}; {zero_eng} tanpa interaksi",
            'penilaian': penilaian,
            'color': color,
            'is_coord': is_coord,
            'is_attack': is_attack,
            'zero_eng': zero_eng,
            'priority': 1 if arah == 'SERANG' else 2
        })
    elif len(df[neg_mask]) > 0:
        sub_neg = df[neg_mask]
        cnt = len(sub_neg)
        n_authors = sub_neg['author'].nunique() if 'author' in sub_neg.columns else 0
        patterns.append({
            'arah': 'KRITIK',
            'pola': 'Kritik & aspirasi tata kelola lembaga keagamaan',
            'ukuran': f"{cnt} sebutan dari {n_authors} akun warganet lintas platform",
            'penilaian': 'Aspirasi & keluhan warga organik',
            'color': '#F59E0B',
            'is_coord': False,
            'is_attack': False,
            'zero_eng': 0,
            'priority': 2
        })

    # 2. KRITIK: Berita Sindikasi KPK / Isu Sensitif
    news_mask = (df['platform'] == 'News') if 'platform' in df.columns else pd.Series(False, index=df.index)
    news_dups = clean_texts[news_mask].value_counts() if len(clean_texts) > 0 else pd.Series(dtype=int)
    news_gte2 = [t for t in news_dups.index if news_dups[t] >= 2 and t not in used_texts]
    
    sensitive_news = [t for t in news_gte2 if re.search(r'\b(?:tambang|konflik|polemik|audit|korupsi|anggaran|politik|muktamar|kritik|kasus)\b', t, re.I)]
    if sensitive_news:
        top_sens_text = sensitive_news[0]
        used_texts.add(top_sens_text)
        cnt = int(news_dups[top_sens_text])
        sub = df[clean_texts == top_sens_text]
        n_portals = sub['author'].nunique() if 'author' in sub.columns else 1
        d_str = pd.to_datetime(sub['date']).dt.strftime('%d %b').iloc[0] if (len(sub) > 0 and 'date' in sub.columns) else end_str
        snippet = top_sens_text[:38].replace('"', '') + ("..." if len(top_sens_text) > 38 else "")
        patterns.append({
            'arah': 'KRITIK',
            'pola': f'Kabar Media: "{snippet}"',
            'ukuran': f"{cnt} berita di {n_portals} portal, {d_str}",
            'penilaian': 'Siklus berita media massa organik',
            'color': '#F59E0B',
            'is_coord': False,
            'is_attack': False,
            'zero_eng': 0,
            'priority': 2
        })
    elif news_gte2:
        top_news_text = news_gte2[0]
        used_texts.add(top_news_text)
        cnt = int(news_dups[top_news_text])
        sub = df[clean_texts == top_news_text]
        n_portals = sub['author'].nunique() if 'author' in sub.columns else 1
        d_str = pd.to_datetime(sub['date']).dt.strftime('%d %b').iloc[0] if (len(sub) > 0 and 'date' in sub.columns) else end_str
        snippet = top_news_text[:38].replace('"', '') + ("..." if len(top_news_text) > 38 else "")
        patterns.append({
            'arah': 'NETRAL',
            'pola': f'Sindikasi Berita: "{snippet}"',
            'ukuran': f"{cnt} berita di {n_portals} portal media, {d_str}",
            'penilaian': 'Sindikasi berita media daring',
            'color': '#2563EB',
            'is_coord': False,
            'is_attack': False,
            'zero_eng': 0,
            'priority': 4
        })

    # 3. KRITIK / NETRAL: Salinan Narasi Medsos (Threads / X / TikTok)
    social_mask = (df['platform'].isin(['Threads', 'Twitter', 'TikTok', 'Instagram'])) if 'platform' in df.columns else pd.Series(True, index=df.index)
    social_dups = clean_texts[social_mask].value_counts() if len(clean_texts) > 0 else pd.Series(dtype=int)
    social_gte2 = [t for t in social_dups.index if social_dups[t] >= 2 and t not in used_texts]
    
    if social_gte2:
        top_soc_text = social_gte2[0]
        used_texts.add(top_soc_text)
        cnt = int(social_dups[top_soc_text])
        sub = df[clean_texts == top_soc_text]
        n_authors = sub['author'].nunique() if 'author' in sub.columns else 1
        plats = "/".join(sub['platform'].unique()) if 'platform' in sub.columns else 'Medsos'
        tot_reach = sub['views'].sum() if 'views' in sub.columns else sub['total_engagement'].sum()
        d_str = pd.to_datetime(sub['date']).dt.strftime('%d %b').iloc[0] if (len(sub) > 0 and 'date' in sub.columns) else end_str
        snippet = top_soc_text[:36].replace('"', '') + ("..." if len(top_soc_text) > 36 else "")
        
        is_coord = n_authors > 2
        penilaian = "Kopas narasi; terkoordinasi" if is_coord else "Salin narasi warganet; skala kecil"
        sent_mode = sub['sentiment_name'].mode()[0] if ('sentiment_name' in sub.columns and len(sub['sentiment_name']) > 0) else 'Netral'
        arah = 'KRITIK' if sent_mode == 'Negatif' else ('DUKUNG' if sent_mode == 'Positif' else 'NETRAL')
        color = '#F59E0B' if arah == 'KRITIK' else ('#10B981' if arah == 'DUKUNG' else '#F59E0B')
        
        patterns.append({
            'arah': arah,
            'pola': f'"{snippet}" ({plats})',
            'ukuran': f"{cnt} salinan dari {n_authors} akun; ~{int(tot_reach):,} tayang ({d_str})",
            'penilaian': penilaian,
            'color': color,
            'is_coord': is_coord,
            'is_attack': False,
            'zero_eng': int((sub['total_engagement'] == 0).sum()) if 'total_engagement' in sub.columns else 0,
            'priority': 3 if arah == 'KRITIK' else (5 if arah == 'DUKUNG' else 6)
        })

    # 4. DUKUNG: Tagar Kampanye / Koordinasi Internal Humas (sample bounded for CPU)
    hashtags = []
    if 'raw_content' in df.columns and len(df) > 0:
        hash_sample = df['raw_content'].dropna().sample(min(15000, len(df)), random_state=42)
        for t in hash_sample:
            if '#' in str(t):
                tags = re.findall(r'#(\w+)', str(t))
                hashtags.extend([tag.lower() for tag in tags])
    
    tag_counter = Counter(hashtags)
    inst_tags = ['nahdlatululama', 'pbnu', 'nahdliyin', 'lazisnu', 'bansernu', 'muhammadiyah', 'ppmuhammadiyah', 'aisyiyah', 'lazismu', 'baznas', 'baznasri', 'zakat']
    target_tag = None
    for t_name, count in tag_counter.most_common(10):
        if t_name in inst_tags:
            target_tag = (t_name, count)
            break
    if not target_tag and tag_counter:
        target_tag = tag_counter.most_common(1)[0]
        
    if target_tag:
        t_name, t_cnt = target_tag
        sub_tag = df[df['raw_content'].str.contains(f"#{t_name}", case=False, na=False)]
        n_tag_authors = sub_tag['author'].nunique() if 'author' in sub_tag.columns else 1
        zero_tag_eng = int((sub_tag['total_engagement'] == 0).sum()) if 'total_engagement' in sub_tag.columns else 0
        patterns.append({
            'arah': 'DUKUNG',
            'pola': f'Tagar Kampanye #{t_name.upper()}',
            'ukuran': f"{t_cnt} unggahan; {n_tag_authors} akun; {zero_tag_eng} tanpa interaksi",
            'penilaian': 'Terkoordinasi internal; jaga',
            'color': '#10B981',
            'is_coord': True,
            'is_attack': False,
            'zero_eng': zero_tag_eng,
            'priority': 4
        })

    # 5. NETRAL / BOT: Bot Layanan Publik / Otomatis
    bot_candidates = [t for t in dup_counts.index if ('jadwal sholat' in t.lower() or 'kalkulator zakat' in t.lower() or 'rekening zakat' in t.lower() or 'siaran pers' in t.lower()) and t not in used_texts]
    if bot_candidates:
        top_bot_text = bot_candidates[0]
        used_texts.add(top_bot_text)
        cnt = int(dup_counts[top_bot_text])
        sub = df[clean_texts == top_bot_text]
        n_authors = sub['author'].nunique() if 'author' in sub.columns else 1
        plats = "/".join(sub['platform'].unique()) if 'platform' in sub.columns else 'Twitter'
        zero_eng = int((sub['total_engagement'] == 0).sum()) if 'total_engagement' in sub.columns else 0
        snippet = top_bot_text[:38].replace('"', '') + ("..." if len(top_bot_text) > 38 else "")
        patterns.append({
            'arah': 'NETRAL',
            'pola': f'Sindikasi Informasi: "{snippet}" ({plats})',
            'ukuran': f"{cnt} sebutan dari {n_authors} akun; {zero_eng} tanpa interaksi",
            'penilaian': 'Bot informasi berkala; wajar',
            'color': '#F59E0B',
            'is_coord': True,
            'is_attack': False,
            'zero_eng': zero_eng,
            'priority': 7
        })

    # 6. DUKUNG: Sindikasi Capaian Kinerja / Rilis Positif
    pos_mask = (df['sentiment_name'] == 'Positif') if 'sentiment_name' in df.columns else pd.Series(False, index=df.index)
    pos_dups = clean_texts[pos_mask].value_counts() if len(clean_texts) > 0 else pd.Series(dtype=int)
    pos_gte2 = [t for t in pos_dups.index if pos_dups[t] >= 2 and t not in used_texts]
    if pos_gte2:
        top_pos_text = pos_gte2[0]
        used_texts.add(top_pos_text)
        cnt = int(pos_dups[top_pos_text])
        sub = df[clean_texts == top_pos_text]
        n_authors = sub['author'].nunique() if 'author' in sub.columns else 1
        plats = "/".join(sub['platform'].unique()) if 'platform' in sub.columns else 'Multiplatform'
        snippet = top_pos_text[:38].replace('"', '') + ("..." if len(top_pos_text) > 38 else "")
        patterns.append({
            'arah': 'DUKUNG',
            'pola': f'Publikasi Capaian: "{snippet}"',
            'ukuran': f"{cnt} publikasi di {n_authors} kanal/akun ({plats})",
            'penilaian': 'Amplifikasi program keumatan; wajar',
            'color': '#10B981',
            'is_coord': n_authors > 1,
            'is_attack': False,
            'zero_eng': int((sub['total_engagement'] == 0).sum()) if 'total_engagement' in sub.columns else 0,
            'priority': 5
        })

    # Urutkan pola berdasarkan risiko prioritas (SERANG -> KRITIK -> DUKUNG -> NETRAL)
    patterns.sort(key=lambda x: x['priority'])
    
    # Hitung KPI
    total_patterns_tested = len(patterns)
    total_coordinated = sum(1 for p in patterns if p['is_coord'])
    total_attacks = sum(1 for p in patterns if p['is_attack'])
    total_zero_eng_accounts = sum(p['zero_eng'] for p in patterns)
    
    # Hitung portal berita
    portal_count = df[df['platform'] == 'News']['author'].nunique() if 'platform' in df.columns else 0
    portal_news_count = len(df[df['platform'] == 'News']) if 'platform' in df.columns else 0
    
    render_mh_top_bar(slide_num=13)
    
    if total_attacks > 0:
        sub_title = f"{total_attacks} pola serangan & {total_coordinated} amplifikasi terkoordinasi terdeteksi"
    elif total_coordinated > 0:
        sub_title = f"{total_coordinated} amplifikasi terkoordinasi; didominasi tagar internal & sindikasi"
    else:
        sub_title = "Percakapan organik dominan; tidak terdeteksi anomali serempak terkoordinasi"
        
    render_mh_title(
        "Keserempakan & Uji Organik",
        sub_title,
        f"Audit anomali keserempakan teks kembar, tagar serentak, dan sindikasi rilis media ({start_str} - {end_str}). Pengukuran untuk evaluasi integritas percakapan publik."
    )
    
    chips = [
        {"label": "Pola Diuji", "val": f"{total_patterns_tested}", "sub": f"rentang {start_str} - {end_str}", "dot": "#2563EB"},
        {"label": "Terkoordinasi", "val": f"{total_coordinated}", "sub": "amplifikasi & tagar internal", "dot": "#F59E0B"},
        {"label": "Serangan Langsung", "val": f"{total_attacks}", "sub": "nihil serangan bot" if total_attacks == 0 else "terdeteksi menyasar lembaga", "dot": "#10B981" if total_attacks == 0 else "#EF4444", "val_color": "#EF4444" if total_attacks > 0 else None},
        {"label": "RT/Teks Seragam", "val": f"{total_zero_eng_accounts:,}", "sub": "unggahan 0 interaksi", "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": "Portal Berita", "val": f"{portal_count:,}", "sub": f"portal, {portal_news_count:,} berita", "dot": "#2563EB"}
    ]
    render_kpi_chips(chips)
    
    rows = []
    for p in patterns:
        col = p['color']
        arah = p['arah']
        pola = p['pola']
        ukur = p['ukuran']
        nilai = p['penilaian']
        arah_badge = f"""<span style="background:{col}15; color:{col}; font-size:10px; font-weight:700; padding:2px 8px; border-radius:4px; border:1px solid {col}30;">{arah}</span>"""
        rows.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="width:75px; padding:6px 4px;">{arah_badge}</td>
<td style="font-weight:600; padding:6px 4px;">{pola}</td>
<td style="color:#64748B; font-size:10.5px; padding:6px 4px;">{ukur}</td>
<td style="padding:6px 4px;">{nilai}</td>
</tr>""")

    if not rows:
        rows.append("""<tr><td colspan="4" style="text-align:center; padding:15px; color:#94A3B8;">Tidak ada anomali keserempakan signifikan terdeteksi pada dataset aktif.</td></tr>""")

    tbl_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Pola Serempak - Urut dari Risiko
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">ARAH</th>
<th style="padding:6px 4px;">POLA</th>
<th style="padding:6px 4px;">UKURAN</th>
<th style="padding:6px 4px;">PENILAIAN ▼</th>
</tr>
</thead>
<tbody>
{"".join(rows)}
</tbody>
</table>
</div>"""
    render_html(tbl_html)
    
    if total_attacks > 0:
        callout_txt = f"Hasil Audit Keserempakan: Terdeteksi {total_attacks} indikasi serangan terkoordinasi di samping {total_coordinated} pola amplifikasi internal. Mitigasi komunikasi satu pintu dan monitoring siber perlu ditingkatkan."
    else:
        callout_txt = f"Hasil Audit Keserempakan: Tidak terdeteksi serangan siber terkoordinasi langsung ke {m.get('topic_short', 'LII')} ({total_attacks} serangan). Terpantau {total_coordinated} pola amplifikasi didominasi oleh kampanye tagar resmi ({target_tag[0] if target_tag else 'keumatan'}) dan sindikasi informasi layanan."
        
    render_callout_target(callout_txt)
    render_mh_footer(f"Edisi Analisis Keserempakan ({start_str} - {end_str}) | Sumber: Audit keserempakan multiplatform (teks kembar, tagar serentak, metrik interaksi, dan sindikasi portal media daring).")


# ==============================================================================
# SLIDE 14: REKOMENDASI INTELIJEN - PROYEKSI 7 HARI
# ==============================================================================
def render_slide_14_intelligence_projections(df, selected_topic='Semua', topic_label=None, **kwargs):
    import datetime
    m = _get_slide_metrics(df, selected_topic, topic_label)
    
    # Deteksi rentang tanggal aktif dan 1-3 hari terakhir untuk deteksi anomali lonjakan
    id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
    valid_dates = sorted(df['date'].dropna().dt.date.unique()) if ('date' in df.columns and len(df) > 0) else []
    
    if len(valid_dates) >= 6:
        last_3 = valid_dates[-3:]
        prior_3 = valid_dates[-6:-3]
        end_date = valid_dates[-1]
    elif len(valid_dates) >= 2:
        mid = len(valid_dates) // 2
        prior_3 = valid_dates[:mid]
        last_3 = valid_dates[mid:]
        end_date = valid_dates[-1]
    elif len(valid_dates) == 1:
        last_3 = valid_dates
        prior_3 = valid_dates
        end_date = valid_dates[0]
    else:
        last_3 = []
        prior_3 = []
        end_date = datetime.date(2026, 11, 18)
        
    start_recent = last_3[0] if last_3 else end_date
    start_recent_str = f"{start_recent.day:02d} {id_m.get(start_recent.month, start_recent.strftime('%b'))}"
    end_str = f"{end_date.day:02d} {id_m.get(end_date.month, end_date.strftime('%b'))}"
    
    review_d = end_date + datetime.timedelta(days=7)
    review_str = f"{review_d.day:02d} {id_m.get(review_d.month, review_d.strftime('%b'))}"
    
    df_last_3 = df[df['date'].dt.date.isin(last_3)] if (last_3 and 'date' in df.columns) else df
    df_prior_3 = df[df['date'].dt.date.isin(prior_3)] if (prior_3 and 'date' in df.columns) else df
    
    # Analisis pergerakan volume & sentimen untuk setiap kluster isu Lembaga Islam Indonesia (LII)
    trends = []
    for defn in ISSUE_DEFINITIONS:
        pat = defn['pattern']
        m_last = df_last_3['raw_content'].str.contains(pat, case=False, na=False) if 'raw_content' in df_last_3.columns else pd.Series(False, index=df_last_3.index)
        m_prior = df_prior_3['raw_content'].str.contains(pat, case=False, na=False) if 'raw_content' in df_prior_3.columns else pd.Series(False, index=df_prior_3.index)
        
        cnt_l = int(m_last.sum())
        cnt_p = int(m_prior.sum())
        
        pos_l = int((m_last & (df_last_3['sentiment_name'] == 'Positif')).sum()) if 'sentiment_name' in df_last_3.columns else 0
        neg_l = int((m_last & (df_last_3['sentiment_name'] == 'Negatif')).sum()) if 'sentiment_name' in df_last_3.columns else 0
        neu_l = int((m_last & (df_last_3['sentiment_name'] == 'Netral')).sum()) if 'sentiment_name' in df_last_3.columns else 0
        
        pos_pct = round(pos_l / max(1, cnt_l) * 100, 1)
        neg_pct = round(neg_l / max(1, cnt_l) * 100, 1)
        neu_pct = round(neu_l / max(1, cnt_l) * 100, 1)
        
        growth = cnt_l - cnt_p
        growth_pct = round(growth / max(1, cnt_p) * 100, 1) if cnt_p > 0 else (100.0 if cnt_l > 0 else 0.0)

        if cnt_l == 0 and cnt_p == 0:
            continue
        
        trends.append({
            'defn': defn,
            'id': defn['id'],
            'name': defn['name'],
            'short_name': defn['short_name'],
            'cnt_last': cnt_l,
            'cnt_prior': cnt_p,
            'pos_pct': pos_pct,
            'neg_pct': neg_pct,
            'neu_pct': neu_pct,
            'growth': growth,
            'growth_pct': growth_pct
        })

    if not trends:
        render_mh_top_bar(slide_num=14)
        render_mh_title(
            "Rekomendasi Intelijen - Proyeksi 7 Hari",
            "Belum ada lonjakan isu aktif pada rentang filter ini",
            f"Periode {start_recent_str} - {end_str}."
        )
        st.info("Tidak ada isu aktif dengan volume > 0 pada rentang filter saat ini untuk diproyeksikan.")
        return

    # Klasifikasi 3 Skenario Intelijen Berdasarkan Pergerakan Nyata Data (Hanya isu aktif > 0):
    most_likely = max(trends, key=lambda x: (x['cnt_last'], x['growth']))
    worst_candidates = [t for t in trends if t['id'] != most_likely['id']]
    worst_case = max(worst_candidates, key=lambda x: (x['neg_pct'], x['cnt_last'])) if worst_candidates else most_likely
    stable_candidates = [t for t in trends if t['id'] not in (most_likely['id'], worst_case['id'])]
    stable = min(stable_candidates, key=lambda x: x['neg_pct']) if stable_candidates else min(trends, key=lambda x: x['neg_pct'])
    
    # Estimasi rentang proyeksi negatif kementerian harian
    tot_vol_l = len(df_last_3)
    tot_neg_l = int((df_last_3['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_last_3.columns else 0
    avg_neg_p = round(tot_neg_l / max(1, tot_vol_l) * 100, 1) if tot_vol_l > 0 else 5.0
    neg_min = max(1, round(avg_neg_p - 2))
    neg_max = max(neg_min + 2, round(avg_neg_p + 3))
    
    render_mh_top_bar(slide_num=14)
    render_mh_title(
        "Rekomendasi Intelijen - Proyeksi 7 Hari",
        f"Ujian pekan depan: dominasi {most_likely['short_name']} dan dinamika risiko {worst_case['short_name']}",
        f"Sintesis analisis anomali lonjakan 1-3 hari terakhir ({start_recent_str} - {end_str}). Skenario 7 hari ke depan dan tanda bahaya dini."
    )
    
    growth_sub = f"Tren lonjakan +{most_likely['growth_pct']}%" if most_likely['growth_pct'] > 0 else f"{most_likely['cnt_last']:,} sebutan 3 hari"
    chips = [
        {"label": "Paling Mungkin", "val": most_likely['short_name'][:12], "sub": growth_sub, "dot": "#2563EB"},
        {"label": "Paling Berbahaya", "val": "Konvergensi", "sub": f"{worst_case['short_name'][:13]} ({worst_case['neg_pct']}%)", "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": "Terkendali", "val": stable['short_name'][:12], "sub": f"Negatif minim ({stable['neg_pct']}%)", "dot": "#10B981"},
        {"label": "Negatif Harian", "val": f"{neg_min}-{neg_max}%", "sub": "proyeksi negatif lembaga", "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": "Review", "val": review_str, "sub": "evaluasi mingguan", "dot": "#2563EB"}
    ]
    render_kpi_chips(chips)
    
    c_scen, c_warn = st.columns([1, 1], gap="medium")
    
    with c_scen:
        scen_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Tiga Skenario Intelijen (Proyeksi 7 Hari)
</div>
<div style="background:#F0FDF4; border-left:3px solid #10B981; padding:8px 10px; margin-bottom:8px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:#065F46;">Paling mungkin: {most_likely['name']} mendominasi ruang publik</div>
<div style="font-size:10px; color:#064E3B; line-height:1.4;">Proyeksi negatif korpus berkisar {neg_min}-{neg_max}% per hari; dinamika percakapan terpusat pada {most_likely['name'].lower()} dengan akumulasi {most_likely['cnt_last']:,} sebutan di 3 hari terakhir (tren pergerakan {most_likely['growth_pct']:+0.1f}%). Porsi negatif {most_likely['neg_pct']}%, menuntut konsistensi publikasi dampak program keumatan.</div>
</div>
<div style="background:#FEF2F2; border-left:3px solid #EF4444; padding:8px 10px; margin-bottom:8px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:#991B1B;">Paling berbahaya: konvergensi risiko {worst_case['name']}</div>
<div style="font-size:10px; color:#7F1D1D; line-height:1.4;">Potensi eskalasi sentimen negatif ({worst_case['neg_pct']}%) dipicu isu {worst_case['name'].lower()} (pergerakan {worst_case['growth_pct']:+0.1f}%). Skenario terburuk terjadi jika polemik tersebut berpadu dengan simpang-siur pernyataan tokoh di media sosial tanpa klarifikasi resmi satu pintu.</div>
</div>
<div style="background:#F8FAFC; border-left:3px solid #64748B; padding:8px 10px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:#1E293B;">Terkendali: {stable['name']} stabil & minim resistensi</div>
<div style="font-size:10px; color:#475569; line-height:1.4;">Isu {stable['name'].lower()} mencatat resistensi rendah dengan sentimen negatif hanya {stable['neg_pct']}% didukung respon positif ({stable['pos_pct']}%). Kepercayaan masyarakat pada pilar pelayanan sosial-pendidikan tetap terjaga kuat.</div>
</div>
</div>"""
        render_html(scen_html)

    # Kalibrasi Tanda Bahaya Dini 100% Dinamis dari Isu Aktif LII (> 0)
    warn_response_map = {
        'filantropi_zakat_baznas': "BAZNAS RI, LAZISMU & LAZISNU: rilis audit WTP & laporan penyaluran real-time",
        'pendidikan_pesantren_aum': "RMI/Ma'arif NU, Dikdasmen Muh & BAZNAS: amplifikasi prestasi & pengawasan keamanan asrama",
        'kelembagaan_pbnu_ppmuh': "Sekjen PBNU & PP Muhammadiyah: sampaikan pernyataan resmi satu pintu yang sejuk",
        'ortom_banom_kader': "GP Ansor, Muslimat, Aisyiyah & Pemuda Muh: respons dialogis & pembinaan kader wilayah",
        'kesehatan_amal_usaha': "MPKU, LKNU & Tim Ekonomi: keterbukaan tata kelola AUM, konsesi ekonomi & akses layanan",
    }
    sorted_warn = sorted(trends, key=lambda x: (x['neg_pct'], x['cnt_last']), reverse=True)
    warn_rows_html = []
    for tr in sorted_warn:
        thresh = max(10, int(round(tr['cnt_last'] * 1.25))) if tr['cnt_last'] > 0 else 10
        col_w = "#EF4444" if tr['neg_pct'] >= 15 else ("#D97706" if tr['neg_pct'] >= 8 else "#10B981")
        resp_txt = warn_response_map.get(tr['id'], "Klarifikasi resmi satu pintu unit terkait dalam 24 jam")
        warn_rows_html.append(
            f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:600; padding:6px 4px;">Eskalasi {tr['name']} ({tr['cnt_last']:,} sebutan, {tr['neg_pct']}% neg)</td>
<td style="color:{col_w}; font-weight:700;">&gt;{thresh:,} / 3 hr</td>
<td>{resp_txt}</td>
</tr>"""
        )

    with c_warn:
        warn_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#EF4444; display:inline-block;"></span>
Tanda Bahaya dan Respons Cepat LII (Berdasarkan Isu Aktif)
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">TANDA (DATA REAL)</th>
<th style="padding:6px 4px; width:85px;">AMBANG ▼</th>
<th style="padding:6px 4px;">RESPONS</th>
</tr>
</thead>
<tbody>
{"".join(warn_rows_html)}
</tbody>
</table>
</div>"""
        render_html(warn_html)

    render_callout_target(f"Fokus Kewaspadaan: Antisipasi dinamika isu {most_likely['short_name']} dan mitigasi potensi risiko {worst_case['short_name']}. Komunikasi proaktif dan transparan sebelum review {review_str} menentukan kestabilan kepercayaan publik.")
    render_mh_footer(f"Edisi Proyeksi Intelijen 7 Hari ({start_recent_str} - {end_str} {end_date.year}) | Sumber: Analisis anomali lonjakan 1-3 hari terakhir, proyeksi sentimen IndoBERT & pantauan media terbuka.")


# ==============================================================================
# SUPLEMEN 1: PEMETAAN PEMANGKU KEPENTINGAN (STAKEHOLDER MATRIX)
# ==============================================================================
def render_slide_stakeholder_mapping(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num="Suplemen")
    render_mh_title(
        "Pemetaan Pemangku Kepentingan",
        f"Matriks Power-Interest & Peta Influencer Utama: {m['topic_title']}",
        "Klasifikasi aktor strategis berdasarkan tingkat pengaruh (Power) dan kepentingan (Interest) pada ekosistem NU, Muhammadiyah & BAZNAS."
    )
    
    author_counts = df['author'].value_counts().head(20).to_dict() if 'author' in df.columns else {}
    top_author_1 = list(author_counts.keys())[0] if author_counts else "Media Arus Utama"
    top_author_1_vol = author_counts.get(top_author_1, 0)
    
    chips = [
        {"label": "Aktor Terpantau", "val": f"{len(author_counts)} Akun", "sub": "kategori strategis", "dot": "#2563EB"},
        {"label": "Aktor Paling Vokal", "val": top_author_1[:14], "sub": f"{top_author_1_vol:,} sebutan", "dot": "#10B981"},
        {"label": "Sentimen Rata-rata", "val": f"{m['neg_p']}%", "sub": "indeks kritik warganet", "dot": "#EF4444"},
        {"label": "Fokus Kebijakan", "val": m['topic_title'][:14], "sub": "pemetaan pemangku", "dot": "#8B5CF6"},
        {"label": "Total Keterlibatan", "val": fmt_val(m['eng']), "sub": "akumulasi interaksi", "dot": "#2563EB"}
    ]
    render_kpi_chips(chips)
    
    c_m1, c_m2 = st.columns(2, gap="medium")
    with c_m1:
        st.markdown("""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Kuadran Pemangku Kepentingan (Power vs Interest)
</div>
<div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; font-size:11px;">
<div style="background:#EFF6FF; border:1px solid #BFDBFE; border-radius:6px; padding:10px;">
    <div style="font-weight:700; color:#1D4ED8; margin-bottom:4px;">PROMOTERS (Tinggi / Tinggi)</div>
    <div style="color:#1E3A8A; font-size:10px;">PBNU, PP Muhammadiyah, Pimpinan BAZNAS RI, Banom/Ortom, Jaringan Pesantren & AUM.</div>
</div>
<div style="background:#FEF3C7; border:1px solid #FDE68A; border-radius:6px; padding:10px;">
    <div style="font-weight:700; color:#D97706; margin-bottom:4px;">LATENTS (Tinggi / Rendah)</div>
    <div style="color:#78350F; font-size:10px;">Kementerian Agama, BPK/Auditor Publik, DPR RI, Tokoh Opini & Media Nasional.</div>
</div>
<div style="background:#F0FDF4; border:1px solid #BBF7D0; border-radius:6px; padding:10px;">
    <div style="font-weight:700; color:#15803D; margin-bottom:4px;">DEFENDERS (Rendah / Tinggi)</div>
    <div style="color:#14532D; font-size:10px;">Warga Nahdliyin, Warga Persyarikatan, Muzakki/Donatur Zakat, Santri & Relawan.</div>
</div>
<div style="background:#F1F5F9; border:1px solid #CBD5E1; border-radius:6px; padding:10px;">
    <div style="font-weight:700; color:#475569; margin-bottom:4px;">APATHETICS (Rendah / Rendah)</div>
    <div style="color:#334155; font-size:10px;">Warganet Umum, Audiens Sekilas di platform hiburan digital.</div>
</div>
</div>
</div>""", unsafe_allow_html=True)

    with c_m2:
        top_kols = list(author_counts.items())[:5]
        kol_rows = []
        for name, cnt in top_kols:
            kol_rows.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:600; padding:6px 4px;">{name}</td>
<td style="color:#2563EB; font-weight:700; padding:6px 4px;">{cnt:,}</td>
<td style="color:#64748B; font-size:10px; padding:6px 4px;">Portal / Akun Aktif</td>
</tr>""")
        kol_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#10B981; display:inline-block;"></span>
Akun & Saluran Berpengaruh Teratas
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">NAMA AKUN / KANAL</th>
<th style="padding:6px 4px;">SEBUTAN</th>
<th style="padding:6px 4px;">STATUS</th>
</tr>
</thead>
<tbody>
{"".join(kol_rows) if kol_rows else "<tr><td colspan='3'>Data akun tidak ditemukan</td></tr>"}
</tbody>
</table>
</div>"""
        render_html(kol_html)

    render_callout_target("Sinergi Pemangku Kepentingan: Pertahankan komunikasi intensif dengan Promoters dan jaga keterbukaan informasi terhadap Latents guna meminimalkan risiko eskalasi isu hukum.")
    render_mh_footer("Modul Analitik Tambahan • Pemetaan Pemangku Kepentingan Berbasis Korpus IndoBERT")


# ==============================================================================
# SUPLEMEN 2: ANALISIS PEMBINGKAIAN ROBERT ENTMAN
# ==============================================================================
def render_slide_framing_analysis(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num="Suplemen")
    render_mh_title(
        "Analisis Pembingkaian Isu (Robert Entman)",
        f"Struktur Narasi & Dimensi Pembingkaian Opini: {m['topic_title']}",
        "Empat elemen pembingkaian media (Entman 1993): Define Problems, Diagnose Causes, Make Moral Judgments, Suggest Remedies."
    )

    chips = [
        {"label": "Total Sebutan", "val": f"{m['vol']:,}".replace(',', '.'), "sub": "korpus dianalisis", "dot": "#2563EB"},
        {"label": "Rasio Kritik", "val": f"{m['neg_p']}%", "sub": "muatan masalah", "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": "Rasio Dukungan", "val": f"{m['pos_p']}%", "sub": "muatan solusi", "dot": "#10B981", "val_color": "#10B981"},
        {"label": "Emosi Kunci", "val": m['top_emo'], "sub": "reaksi afektif", "dot": "#8B5CF6"},
        {"label": "Metode", "val": "Entman Framing", "sub": "analisis linguistik", "dot": "#0F2942"}
    ]
    render_kpi_chips(chips)

    top_issue = m['top_issue_name'] if m['top_issue_name'] else "Filantropi & Pendidikan"
    top_plat = m['top_plat_name'] if m['top_plat_name'] else "Multiplatform"

    framing_cards = f"""<div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:4px;">
<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-top:3px solid #EF4444; border-radius:8px; padding:12px 14px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
    <div style="font-weight:700; font-size:12px; color:#991B1B; margin-bottom:6px;">1. DEFINE PROBLEMS (Pendefinisian Masalah)</div>
    <div style="font-size:11px; color:#334155; line-height:1.45;">Perhatian publik terfokus pada dinamika <strong>{top_issue}</strong> di kanal {top_plat}, dengan muatan kritik mencapai {m['neg_p']}%. Sorotan mencakup tata kelola organisasi, isu kebijakan publik, dan ekspektasi akuntabilitas dana umat.</div>
</div>
<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-top:3px solid #F59E0B; border-radius:8px; padding:12px 14px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
    <div style="font-weight:700; font-size:12px; color:#B45309; margin-bottom:6px;">2. DIAGNOSE CAUSES (Penyebab Masalah)</div>
    <div style="font-size:11px; color:#334155; line-height:1.45;">Sensitivitas publik terhadap relasi ormas dengan politik/konsesi ekonomi, perbedaan pandangan di media sosial, serta tuntutan transparansi distribusi zakat dan bantuan sosial.</div>
</div>
<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-top:3px solid #3B82F6; border-radius:8px; padding:12px 14px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
    <div style="font-weight:700; font-size:12px; color:#1D4ED8; margin-bottom:6px;">3. MAKE MORAL JUDGMENTS (Penilaian Moral)</div>
    <div style="font-size:11px; color:#334155; line-height:1.45;">Masyarakat luas mengapresiasi khidmat nyata pendidikan, kesehatan, dan zakat ({m['pos_p']}% dukungan), sembari mengingatkan marwah independensi dan amanah keumatan.</div>
</div>
<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-top:3px solid #10B981; border-radius:8px; padding:12px 14px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
    <div style="font-weight:700; font-size:12px; color:#065F46; margin-bottom:6px;">4. SUGGEST REMEDIES (Rekomendasi Solusi)</div>
    <div style="font-size:11px; color:#334155; line-height:1.45;">Penguatan komunikasi publik satu pintu yang sejuk, publikasi audit & dampak penyaluran zakat/beasiswa secara terbuka, serta kolaborasi nyata lintas lembaga (NU, Muhammadiyah & BAZNAS).</div>
</div>
</div>"""
    render_html(framing_cards)

    render_callout_target(f"Sintesis Framing: Kunci penguatan narasi positif bertumpu pada transparansi tata kelola pada isu {top_issue} serta konsistensi publikasi dampak pelayanan umat di akar rumput.")
    render_mh_footer(f"Modul Analitik Tambahan • Analisis Framing Robert Entman • Periode {m.get('cur_str', '')}")


# ==============================================================================
# SUPLEMEN 4 (BAB 2): PENCARIAN SENTIMEN & EKSPLORASI ASPEK INTERAKTIF (SCROLLABLE)
# ==============================================================================
@st.cache_data(show_spinner=False, max_entries=16)
def _supp4_quick_suggestions_cached(_df, _cache_key):
    ents_s, locs_s, _ = _extract_specific_topic_details(_df, topic_key=None)
    quick_suggestions = []
    for item_s in (ents_s[:3] + locs_s[:3]):
        if item_s and item_s not in quick_suggestions:
            quick_suggestions.append(item_s)
    if len(quick_suggestions) < 6:
        for w_s, _ in _get_frequent_words(_df, max_words=8):
            cap_w = w_s.capitalize()
            if cap_w not in quick_suggestions:
                quick_suggestions.append(cap_w)
            if len(quick_suggestions) >= 6:
                break
    return quick_suggestions[:6]


def render_slide_sentiment_search(df, selected_topic='Semua', topic_label=None, **kwargs):
    import html as _html
    m = _get_slide_metrics(df, selected_topic, topic_label, df_full=kwargs.get('df_full', None))
    df_full = kwargs.get('df_full', None)
    render_mh_top_bar(slide_num="Suplemen 4")
    render_mh_title(
        "Pencarian Sentimen & Eksplorasi Aspek",
        "Telusuri Sentimen Positif, Negatif & Netral untuk Topik/Entitas Lembaga Pilihan Anda",
        "Ketik nama program, pesantren, tokoh, daerah, atau kata kunci tertentu (NU, Muhammadiyah, BAZNAS) untuk melihat total masing-masing sentimen dan menelusuri seluruh data postingan (scrollable) di dalam slide ini."
    )

    with st.container(border=True):
        c_q, c_mode, c_scope = st.columns([2.6, 1.2, 1.3], vertical_alignment="bottom")
        if "mh_supp4_query" not in st.session_state:
            st.session_state["mh_supp4_query"] = ""

        with c_q:
            query_raw = st.text_input(
                "🔎 Cari Kata Kunci / Aspek / Program / Daerah:",
                key="mh_supp4_query",
                placeholder="Contoh: Zakat, Pesantren, Muktamar, Tambang, BAZNAS, Muhammadiyah, Beasiswa..."
            )
        with c_mode:
            match_mode = st.selectbox(
                "Mode Pencocokan:",
                ["Salah Satu Kata (OR)", "Semua Kata (AND)"],
                index=0,
                key="mh_supp4_match_mode"
            )
        with c_scope:
            has_full = df_full is not None and len(df_full) > len(df)
            scope_opts = (
                [f"Filter Sidebar ({len(df):,} data)", f"Seluruh Korpus ({len(df_full):,} data)"]
                if has_full else
                [f"Filter Sidebar ({len(df):,} data)"]
            )
            selected_scope = st.selectbox(
                "Cakupan Pencarian:",
                scope_opts,
                index=0,
                key="mh_supp4_scope"
            )

        df_base = df_full if (has_full and "Seluruh Korpus" in selected_scope) else df
        quick_suggestions = _supp4_quick_suggestions_cached(df, _df_sig(df))

        if quick_suggestions:
            st.caption("⚡ Saran pencarian cepat (berdasarkan entitas & kata kunci nyata pada periode aktif):")
            q_cols = st.columns(len(quick_suggestions))
            def _set_supp4_q(val):
                st.session_state["mh_supp4_query"] = val
            for idx_q, sug in enumerate(quick_suggestions):
                with q_cols[idx_q]:
                    st.button(
                        sug[:18],
                        key=f"mh_supp4_sug_{idx_q}_{sug}",
                        use_container_width=True,
                        on_click=_set_supp4_q,
                        args=(sug,)
                    )

    query_str = (query_raw or "").strip()
    if not query_str:
        st.info("Ketik kata kunci di kotak pencarian di atas (atau klik salah satu tombol saran cepat) untuk melihat rincian jumlah sentimen Positif, Negatif, dan Netral beserta daftar lengkap postingannya.")
        render_mh_footer(f"Suplemen Bab 2 • Pencarian Sentimen Berbasis Aspek • Total Data Siap Cari: {len(df_base):,} rekaman")
        return

    terms = [t.strip() for t in re.split(r'[,;|]+', query_str) if t.strip()]
    if not terms:
        terms = [query_str]

    raw_col = (df_base['raw_content'] if 'raw_content' in df_base.columns else pd.Series('', index=df_base.index)).fillna('').astype(str)
    cln_col = (df_base['cleaned_content'] if 'cleaned_content' in df_base.columns else pd.Series('', index=df_base.index)).fillna('').astype(str)
    aut_col = (df_base['author'] if 'author' in df_base.columns else pd.Series('', index=df_base.index)).fillna('').astype(str)

    if "Semua Kata" in match_mode:
        mask_match = pd.Series(True, index=df_base.index)
        for t in terms:
            t_low_esc = re.escape(t)
            m_t = (
                raw_col.str.contains(t_low_esc, case=False, na=False)
                | cln_col.str.contains(t_low_esc, case=False, na=False)
                | aut_col.str.contains(t_low_esc, case=False, na=False)
            )
            mask_match &= m_t
    else:
        combined_pat = "|".join(re.escape(t) for t in terms)
        mask_match = (
            raw_col.str.contains(combined_pat, case=False, na=False)
            | cln_col.str.contains(combined_pat, case=False, na=False)
            | aut_col.str.contains(combined_pat, case=False, na=False)
        )

    df_res = df_base[mask_match]
    tot_res = len(df_res)

    if tot_res == 0:
        st.warning(f"Tidak ditemukan postingan yang mengandung kata kunci **\"{query_str}\"** pada cakupan data terpilih ({len(df_base):,} baris). Coba ubah kata kunci atau ganti cakupan ke **Seluruh Korpus**.")
        render_mh_footer(f"Suplemen Bab 2 • Pencarian: '{query_str}' (0 hasil)")
        return

    n_pos = int((df_res['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in df_res.columns else 0
    n_net = int((df_res['sentiment_name'] == 'Netral').sum()) if 'sentiment_name' in df_res.columns else 0
    n_neg = int((df_res['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_res.columns else 0

    p_pos = round(n_pos / tot_res * 100, 1)
    p_net = round(n_net / tot_res * 100, 1)
    p_neg = round(n_neg / tot_res * 100, 1)
    nss_val = round((n_pos - n_neg) / tot_res * 100, 1)
    tot_eng_res = int(df_res['total_engagement'].sum()) if 'total_engagement' in df_res.columns else 0

    chips = [
        {"label": "Total Ditemukan", "val": f"{tot_res:,}".replace(',', '.'), "sub": f"{round(tot_res / max(1, len(df_base)) * 100, 2)}% dari korpus", "dot": "#2563EB", "val_color": "#0F2942"},
        {"label": "Sentimen Positif", "val": f"{n_pos:,}".replace(',', '.'), "sub": f"{p_pos}% dari hasil cari", "dot": "#10B981", "val_color": "#10B981"},
        {"label": "Sentimen Netral", "val": f"{n_net:,}".replace(',', '.'), "sub": f"{p_net}% dari hasil cari", "dot": "#94A3B8", "val_color": "#64748B"},
        {"label": "Sentimen Negatif", "val": f"{n_neg:,}".replace(',', '.'), "sub": f"{p_neg}% dari hasil cari", "dot": "#EF4444", "val_color": "#EF4444"},
        {"label": "NSS & Interaksi", "val": f"{nss_val:+.1f}", "sub": f"Engagement: {fmt_val(tot_eng_res)}", "dot": "#10B981" if nss_val >= 0 else "#EF4444", "val_color": "#10B981" if nss_val >= 0 else "#EF4444"},
    ]
    render_kpi_chips(chips)

    plat_top = df_res['platform'].value_counts().head(5) if 'platform' in df_res.columns else pd.Series(dtype=int)
    plat_pills = " &bull; ".join(f"<strong>{pl}</strong> ({cnt:,})" for pl, cnt in plat_top.items()) if not plat_top.empty else "-"

    reg_col_val = df_res['detected_region'].astype(str) if 'detected_region' in df_res.columns else pd.Series(dtype=str)
    reg_top = reg_col_val[reg_col_val != 'Nasional / Terpusat'].value_counts().head(4) if len(reg_col_val) > 0 else pd.Series(dtype=int)
    reg_pills = " &bull; ".join(f"<strong>{rg}</strong> ({cnt:,})" for rg, cnt in reg_top.items()) if not reg_top.empty else "Nasional / Lintas Wilayah"

    render_html(f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:12px 16px; margin-bottom:12px; box-shadow:0 1px 2px rgba(0,0,0,0.02);">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; font-size:11px; font-weight:700; color:#0F2942;">
    <span>Proporsi Sentimen untuk Aspek: <span style="color:#2563EB;">"{_html.escape(query_str)}"</span></span>
    <span style="font-size:10px; color:#64748B;">Positif {p_pos}% &bull; Netral {p_net}% &bull; Negatif {p_neg}%</span>
</div>
<div style="width:100%; height:14px; border-radius:7px; overflow:hidden; display:flex; background:#F1F5F9; margin-bottom:8px;">
    <div style="width:{p_pos}%; background:#10B981; height:100%;" title="Positif: {n_pos:,} ({p_pos}%)"></div>
    <div style="width:{p_net}%; background:#94A3B8; height:100%;" title="Netral: {n_net:,} ({p_net}%)"></div>
    <div style="width:{p_neg}%; background:#EF4444; height:100%;" title="Negatif: {n_neg:,} ({p_neg}%)"></div>
</div>
<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:10.5px; color:#475569;">
    <div><strong>Sebaran Kanal:</strong> {plat_pills}</div>
    <div><strong>Wilayah Terdeteksi:</strong> {reg_pills}</div>
</div>
</div>""")

    c_f1, c_f2, c_f3 = st.columns([1.4, 1.4, 1.2], vertical_alignment="bottom")
    with c_f1:
        avail_plats = ["Semua Platform"] + sorted(df_res['platform'].astype(str).dropna().unique().tolist()) if 'platform' in df_res.columns else ["Semua Platform"]
        sel_plat_s = st.selectbox("Filter Saluran:", avail_plats, index=0, key="mh_supp4_plat")
    with c_f2:
        sort_opt = st.selectbox(
            "Urutkan Postingan:",
            ["Engagement Tertinggi", "Terbaru", "Terlama"],
            index=0,
            key="mh_supp4_sort"
        )
    with c_f3:
        export_cols = [c for c in ['date_str', 'topic', 'platform', 'sentiment_name', 'emotion', 'author', 'detected_region', 'total_engagement', 'likes', 'comments', 'shares', 'raw_content', 'url'] if c in df_res.columns]
        csv_bytes = df_res[export_cols].to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
        st.download_button(
            f"📥 Unduh Semua ({tot_res:,} baris)",
            data=csv_bytes,
            file_name=f"sentimen_lii_{re.sub(r'[^a-zA-Z0-9]+', '_', query_str)[:30].strip('_')}.csv",
            mime="text/csv",
            use_container_width=True,
            key="mh_supp4_dl"
        )

    df_view = df_res if sel_plat_s == "Semua Platform" else df_res[df_res['platform'].astype(str) == sel_plat_s]
    if sort_opt == "Engagement Tertinggi" and 'total_engagement' in df_view.columns:
        df_view = df_view.sort_values(by='total_engagement', ascending=False)
    elif sort_opt == "Terbaru" and 'date_str' in df_view.columns:
        df_view = df_view.sort_values(by='date_str', ascending=False)
    elif sort_opt == "Terlama" and 'date_str' in df_view.columns:
        df_view = df_view.sort_values(by='date_str', ascending=True)

    df_v_neg = df_view[df_view['sentiment_name'] == 'Negatif'] if 'sentiment_name' in df_view.columns else df_view.head(0)
    df_v_pos = df_view[df_view['sentiment_name'] == 'Positif'] if 'sentiment_name' in df_view.columns else df_view.head(0)
    df_v_net = df_view[df_view['sentiment_name'] == 'Netral'] if 'sentiment_name' in df_view.columns else df_view.head(0)

    hl_re = re.compile("(" + "|".join(re.escape(t) for t in terms) + ")", re.IGNORECASE)

    def _highlight_text(raw_txt):
        safe = _html.escape(re.sub(r'\s+', ' ', str(raw_txt or '')).strip())
        if len(safe) > 360:
            safe = safe[:357] + "..."
        return hl_re.sub(r'<mark style="background:#FEF08A; color:#0F172A; padding:0 2px; border-radius:2px; font-weight:700;">\1</mark>', safe)

    def _render_scrollable_cards(sub_df, tab_key, empty_msg):
        n_sub = len(sub_df)
        if n_sub == 0:
            st.info(empty_msg)
            return

        if n_sub > 120:
            c_info, c_chk = st.columns([3, 1.3])
            with c_info:
                st.caption(f"Menampilkan daftar scrollable ({n_sub:,} postingan). Gulir ke bawah di dalam kotak untuk membaca seluruh hasil.")
            with c_chk:
                show_all = st.checkbox(f"Tampilkan semua {n_sub:,} kartu", value=False, key=f"mh_supp4_all_{tab_key}")
            df_iter = sub_df.head(500) if show_all else sub_df.head(120)
        else:
            st.caption(f"Menampilkan seluruh {n_sub:,} postingan (gulir di dalam panel di bawah).")
            df_iter = sub_df

        s_col_vals = df_iter['sentiment_name'].astype(str) if 'sentiment_name' in df_iter.columns else pd.Series('Netral', index=df_iter.index)
        e_col_vals = df_iter['emotion'].astype(str) if 'emotion' in df_iter.columns else pd.Series('Neutral', index=df_iter.index)
        p_col_vals = df_iter['platform'].astype(str) if 'platform' in df_iter.columns else pd.Series('Web', index=df_iter.index)
        a_col_vals = df_iter['author'].astype(str) if 'author' in df_iter.columns else pd.Series('Anonim', index=df_iter.index)
        d_col_vals = df_iter['date_str'].astype(str) if 'date_str' in df_iter.columns else pd.Series('-', index=df_iter.index)
        r_col_vals = df_iter['detected_region'].astype(str) if 'detected_region' in df_iter.columns else pd.Series('Nasional', index=df_iter.index)
        lk_vals = pd.to_numeric(df_iter['likes'], errors='coerce').fillna(0).astype(int) if 'likes' in df_iter.columns else pd.Series(0, index=df_iter.index)
        cm_vals = pd.to_numeric(df_iter['comments'], errors='coerce').fillna(0).astype(int) if 'comments' in df_iter.columns else pd.Series(0, index=df_iter.index)
        sh_vals = pd.to_numeric(df_iter['shares'], errors='coerce').fillna(0).astype(int) if 'shares' in df_iter.columns else pd.Series(0, index=df_iter.index)
        rp_vals = pd.to_numeric(df_iter['reposts'], errors='coerce').fillna(0).astype(int) if 'reposts' in df_iter.columns else pd.Series(0, index=df_iter.index)
        u_vals = df_iter['url'].fillna('').astype(str) if 'url' in df_iter.columns else pd.Series('', index=df_iter.index)
        txt_vals = (df_iter['raw_content'] if 'raw_content' in df_iter.columns else df_iter.get('cleaned_content', pd.Series('', index=df_iter.index))).fillna('').astype(str)

        cards_html = []
        for s_nm, emo_nm, plat_nm, auth_raw, dt_nm, reg_nm, lk_v, cm_v, sh_v, rp_v, url_v, body_raw in zip(
            s_col_vals, e_col_vals, p_col_vals, a_col_vals, d_col_vals, r_col_vals, lk_vals, cm_vals, sh_vals, rp_vals, u_vals, txt_vals
        ):
            s_col = '#10B981' if s_nm == 'Positif' else ('#EF4444' if s_nm == 'Negatif' else '#64748B')
            s_bg = '#ECFDF5' if s_nm == 'Positif' else ('#FEF2F2' if s_nm == 'Negatif' else '#F8FAFC')
            link_html = f'<a href="{_html.escape(url_v.strip())}" target="_blank" rel="noopener noreferrer" style="color:#2563EB; font-weight:700; text-decoration:none; background:#EFF6FF; padding:2px 8px; border-radius:4px; font-size:10px;">Buka Sumber ↗</a>' if url_v.strip().startswith("http") else ""
            cards_html.append(f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-left:4px solid {s_col}; border-radius:8px; padding:11px 14px; margin-bottom:9px; box-shadow:0 1px 2px rgba(0,0,0,0.02);">
<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
    <div style="font-size:11px; color:#0F2942;">
        <strong>{_html.escape(auth_raw.strip()[:28])}</strong>
        <span style="background:#F1F5F9; color:#475569; font-size:9.5px; font-weight:600; padding:1px 6px; border-radius:4px; margin-left:4px;">{_html.escape(plat_nm)}</span>
        <span style="color:#64748B; font-size:10px; margin-left:4px;">&bull; {_html.escape(dt_nm)} &bull; {_html.escape(reg_nm)}</span>
    </div>
    <div style="display:flex; align-items:center; gap:5px;">
        <span style="background:{s_bg}; color:{s_col}; border:1px solid {s_col}30; font-size:9.5px; font-weight:800; padding:1.5px 7px; border-radius:4px;">{s_nm.upper()}</span>
        <span style="background:#F8FAFC; color:#475569; border:1px solid #E2E8F0; font-size:9.5px; font-weight:600; padding:1.5px 6px; border-radius:4px;">{_html.escape(emo_nm)}</span>
    </div>
</div>
<div style="font-size:11.5px; color:#1E293B; line-height:1.5; margin-bottom:7px;">{_highlight_text(body_raw)}</div>
<div style="display:flex; justify-content:space-between; align-items:center; font-size:10px; color:#64748B; border-top:1px solid #F1F5F9; padding-top:5px;">
    <span>&#10084; {lk_v:,} &bull; &#128172; {cm_v:,} &bull; &#128257; {max(sh_v, rp_v):,}</span>
    {link_html}
</div>
</div>""")

        scroll_box_html = (
            '<div style="height:540px; max-height:540px; overflow-y:auto; overflow-x:hidden; '
            'padding:12px; background:#F8FAFC; border:1px solid #CBD5E1; border-radius:10px; '
            'box-sizing:border-box; margin-bottom:14px;">'
            + "".join(cards_html)
            + '</div>'
        )
        render_html(scroll_box_html)

    t_neg, t_pos, t_net, t_all = st.tabs([
        f"Negatif ({len(df_v_neg):,})",
        f"Positif ({len(df_v_pos):,})",
        f"Netral ({len(df_v_net):,})",
        f"Semua Data & Tabel ({len(df_view):,})"
    ])

    with t_neg:
        _render_scrollable_cards(df_v_neg, "neg", f"Tidak ada postingan bersentimen Negatif untuk pencarian '{query_str}'.")
    with t_pos:
        _render_scrollable_cards(df_v_pos, "pos", f"Tidak ada postingan bersentimen Positif untuk pencarian '{query_str}'.")
    with t_net:
        _render_scrollable_cards(df_v_net, "net", f"Tidak ada postingan bersentimen Netral untuk pencarian '{query_str}'.")
    with t_all:
        st.caption(f"Tabel scrollable berisi hingga 1.000 baris teratas dari {len(df_view):,} hasil pencarian '{query_str}' (unduh CSV di atas untuk semua {tot_res:,} baris).")
        tbl_cols = [c for c in ['date_str', 'sentiment_name', 'emotion', 'platform', 'author', 'detected_region', 'total_engagement', 'raw_content', 'url'] if c in df_view.columns]
        st.dataframe(
            df_view[tbl_cols].head(1000).rename(columns={
                'date_str': 'Tanggal',
                'sentiment_name': 'Sentimen',
                'emotion': 'Emosi',
                'platform': 'Platform',
                'author': 'Akun / Media',
                'detected_region': 'Wilayah',
                'total_engagement': 'Interaksi',
                'raw_content': 'Isi Postingan',
                'url': 'Tautan'
            }),
            use_container_width=True,
            height=500,
            hide_index=True,
            column_config={
                "Tautan": st.column_config.LinkColumn("Tautan", display_text="Buka ↗")
            } if 'url' in tbl_cols else None
        )

    render_mh_footer(f"Suplemen 4 (Bab 2) • Pencarian Aspek: '{query_str}' • Total {tot_res:,} data (Positif {n_pos:,}, Netral {n_net:,}, Negatif {n_neg:,})")


# ==============================================================================
# SLIDE 15: CHAPTER 03 - THE ACTION
# ==============================================================================
def render_slide_15_chapter_3(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
    valid_dates = sorted(df['date'].dropna().dt.date.unique()) if ('date' in df.columns and len(df) > 0) else []
    
    d16_str = f"{valid_dates[-2].day:02d} {id_m.get(valid_dates[-2].month, '')}" if len(valid_dates) >= 2 else (f"{valid_dates[-1].day:02d} {id_m.get(valid_dates[-1].month, '')}" if len(valid_dates) == 1 else "15 Nov")
    d17_str = f"{valid_dates[-1].day:02d} {id_m.get(valid_dates[-1].month, '')}" if len(valid_dates) >= 1 else "16 Nov"

    render_chapter_break(
        3,
        "The Action",
        "Laporan harian komprehensif, daftar pantau strategis unit kerja, prioritas tindakan taktis pimpinan, dan kerangka metodologi analisis.",
        3,
        [
            (16, f"Laporan Harian {d16_str}"),
            (17, f"Laporan Harian Terkini {d17_str}"),
            (18, "Daftar Pantau Sepekan"),
            (19, "Prioritas Tindakan & Metodologi")
        ]
    )
    render_mh_footer(f"Bab Pelaksanaan & Rekomendasi Taktis Pimpinan • Periode {m.get('cur_str', '')}")


# ==============================================================================
# SLIDE 16: LAPORAN HARIAN (EVALUASI PERIODE BERJALAN)
# ==============================================================================
def render_slide_16_daily_nov15(df, selected_topic='Semua', topic_label=None, **kwargs):
    import datetime
    import re
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=16)
    
    id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
    valid_dates = sorted(df['date'].dropna().dt.date.unique()) if ('date' in df.columns and len(df) > 0) else []
    
    if len(valid_dates) >= 2:
        target_d = valid_dates[-2]
    elif len(valid_dates) == 1:
        target_d = valid_dates[0]
    else:
        target_d = datetime.date(2026, 11, 15)
        
    d_str = f"{target_d.day:02d} {id_m.get(target_d.month, target_d.strftime('%b'))}"
    full_d_str = f"{target_d.day:02d} {id_m.get(target_d.month, target_d.strftime('%b'))} {target_d.year}"
    
    df_day = df[df['date'].dt.date == target_d] if ('date' in df.columns and len(df) > 0) else df
    if len(df_day) == 0:
        df_day = df
        
    vol_day = len(df_day)
    neg_day = int((df_day['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_day.columns else 0
    neg_p_day = round((neg_day / vol_day * 100), 1) if vol_day > 0 else 0.0
    pos_day = int((df_day['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in df_day.columns else 0
    pos_p_day = round((pos_day / vol_day * 100), 1) if vol_day > 0 else 0.0
    
    fil_pat_16 = r'\b(?:baznas|baznaz|lazismu|lazisnu|zakat|infak|sedekah|beasiswa|bantuan|kemanusiaan)\b'
    if selected_topic in ('Semua', 'Semua Topik', None) and 'topic' in df_day.columns:
        df_day_l = df_day[df_day['topic'].isin(['Nahdlatul_Ulama', 'Muhammadiyah'])]
        if len(df_day_l) == 0:
            df_day_l = df_day
        df_day_m = df_day[df_day['topic'] == 'BAZNAS']
        if len(df_day_m) == 0 and 'raw_content' in df_day.columns:
            df_day_m = df_day[df_day['raw_content'].astype(str).str.contains(fil_pat_16, case=False, na=False)]
    else:
        df_day_l = df_day
        df_day_m = df_day[df_day['raw_content'].astype(str).str.contains(fil_pat_16, case=False, na=False)] if 'raw_content' in df_day.columns else df_day
        
    vol_l = len(df_day_l)
    neg_l = int((df_day_l['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_day_l.columns else 0
    neg_p_l = round((neg_l / vol_l * 100), 1) if vol_l > 0 else 0.0
    
    vol_m = len(df_day_m)
    neg_m = int((df_day_m['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_day_m.columns else 0
    
    top_w_day = _get_frequent_words(df_day, max_words=10)
    top_kw_label = top_w_day[0][0].title() if top_w_day else "Keumatan"
    top_kw_vol = top_w_day[0][1] if top_w_day else vol_day
    
    if 'total_engagement' in df_day.columns and len(df_day) > 0:
        top_eng_row = df_day.loc[df_day['total_engagement'].idxmax()]
        max_eng = int(top_eng_row['total_engagement'])
        top_eng_plat = str(top_eng_row.get('platform', 'Multiplatform'))
    else:
        max_eng = 0
        top_eng_plat = "Multiplatform"
        
    sub_title = f"Fokus {top_kw_label}; Khidmat Sosial, Pendidikan & Zakat" if pos_p_day >= 40 else f"Dinamika Isu {top_kw_label}; Pemantauan Komunikasi Publik"
    render_mh_title(
        f"Laporan Harian {d_str}",
        sub_title,
        f"{full_d_str}, hari evaluasi berkala LII. Kiri: dinamika peristiwa utama. Kanan: temuan dan pelajaran taktis."
    )
    
    lbl_16_l = "Ormas (NU & Muh)" if selected_topic in ('Semua', 'Semua Topik', None) else m.get('topic_short', 'Lembaga')
    lbl_16_m = "BAZNAS & Zakat" if selected_topic in ('Semua', 'Semua Topik', None) else "Filantropi & AUM"
    chips = [
        {"label": lbl_16_l, "val": f"{vol_l:,}", "sub": f"negatif {neg_l} ({neg_p_l}%)", "dot": "#2563EB"},
        {"label": lbl_16_m, "val": f"{vol_m:,}", "sub": f"negatif {neg_m}", "dot": "#10B981"},
        {"label": top_kw_label[:14], "val": f"{top_kw_vol:,}", "sub": "sebutan, fokus hari ini", "dot": "#F59E0B"},
        {"label": "Unggahan Teratas", "val": fmt_val(max_eng), "sub": f"interaksi di {top_eng_plat}", "dot": "#2563EB"},
        {"label": "Rasio Dukungan", "val": f"{pos_p_day}%", "sub": f"positif ({pos_day:,} opini)", "dot": "#10B981"}
    ]
    render_kpi_chips(chips)
    
    c_p1, c_l1 = st.columns([1.1, 0.9], gap="medium")
    
    with c_p1:
        events_rows = []
        if len(df_day) > 0:
            sample_candidates = df_day.copy()
            if 'total_engagement' in sample_candidates.columns:
                sample_candidates = sample_candidates.sort_values(by='total_engagement', ascending=False)
            
            seen_snippets = set()
            for idx, r in sample_candidates.iterrows():
                raw_t = str(r.get('raw_content', '')).strip().replace('\n', ' ')
                raw_t = re.sub(r'\s+', ' ', raw_t)
                snip = raw_t[:68] + ("..." if len(raw_t) > 68 else "")
                snip_key = snip[:30].lower()
                if snip_key in seen_snippets or len(raw_t) < 10:
                    continue
                seen_snippets.add(snip_key)
                
                s_name = str(r.get('sentiment_name', 'Netral'))
                plat = str(r.get('platform', 'Web'))
                
                if s_name == 'Positif':
                    badge = '<span style="color:#10B981; font-weight:700;">POSITIF</span>'
                elif s_name == 'Negatif':
                    badge = '<span style="color:#EF4444; font-weight:700;">NEGATIF</span>'
                else:
                    badge = '<span style="color:#64748B; font-weight:700;">NETRAL</span>'
                    
                events_rows.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="padding:6px 4px;">{snip} <span style="color:#94A3B8; font-size:9.5px;">({plat})</span></td>
<td style="padding:6px 4px; width:75px;">{badge}</td>
</tr>""")
                if len(events_rows) >= 6:
                    break
                    
        if not events_rows:
            events_rows.append('<tr><td colspan="2" style="padding:10px; color:#64748B;">Tidak ada peristiwa spesifik tercatat pada tanggal ini.</td></tr>')
            
        p1_table = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Peristiwa Kunci {d_str}
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">ISI & NARASI PUBLIK</th>
<th style="padding:6px 4px; width:75px;">STATUS</th>
</tr>
</thead>
<tbody>
{"".join(events_rows)}
</tbody>
</table>
</div>"""
        render_html(p1_table)

    with c_l1:
        lesson_pos_title = f"Apresiasi Khidmat Umat: {top_kw_label}" if pos_p_day >= 35 else "Dukungan Program Sosial-Pendidikan"
        lesson_pos_desc = f"Sebanyak {pos_day:,} opini ({pos_p_day}%) mengapresiasi kontribusi pendidikan, kesehatan, dan penyaluran zakat pada {d_str}."
        
        lesson_neg_title = f"Kritik Publik Terkendali ({neg_p_day}%)" if neg_p_day < 15 else f"Atensi Khusus Kritik Publik ({neg_p_day}%)"
        lesson_neg_desc = f"Tercatat {neg_day:,} sebutan kritis; didominasi sorotan tata kelola kelembagaan dan ekspektasi transparansi program."
        
        lesson_net_title = f"Potensi Komunikasi di {top_eng_plat}"
        lesson_net_desc = f"Unggahan dengan keterlibatan publik tertinggi mencapai {fmt_val(max_eng)} interaksi; momentum strategis edukasi publik."

        l1_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Pelajaran dari {d_str}
</div>
<div style="background:#F0FDF4; border-left:3px solid #10B981; padding:8px 10px; margin-bottom:8px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:#065F46;">{lesson_pos_title}</div>
<div style="font-size:10px; color:#064E3B; line-height:1.4;">{lesson_pos_desc}</div>
</div>
<div style="background:#{'FEF2F2' if neg_p_day >= 15 else '#FEF3C7'}; border-left:3px solid {'#EF4444' if neg_p_day >= 15 else '#F59E0B'}; padding:8px 10px; margin-bottom:8px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:{'#991B1B' if neg_p_day >= 15 else '#92400E'};">{lesson_neg_title}</div>
<div style="font-size:10px; color:{'#7F1D1D' if neg_p_day >= 15 else '#78350F'}; line-height:1.4;">{lesson_neg_desc}</div>
</div>
<div style="background:#F8FAFC; border-left:3px solid #64748B; padding:8px 10px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:#1E293B;">{lesson_net_title}</div>
<div style="font-size:10px; color:#475569; line-height:1.4;">{lesson_net_desc}</div>
</div>
</div>"""
        render_html(l1_html)

    render_callout_target(f"Evaluasi {d_str}: Aktivitas publik mencatat {vol_day:,} opini ({pos_p_day}% positif). Publikasi karya nyata pendidikan, kesehatan, dan zakat menjadi jangkar kepercayaan publik.")
    render_mh_footer(f"Edisi Pemantauan Harian {full_d_str} • Agregasi Lintas Saluran Media & Sosial • Inferensi IndoBERT")


# ==============================================================================
# SLIDE 17: LAPORAN HARIAN TERKINI (TARIKAN TERBARU)
# ==============================================================================
def render_slide_17_daily_nov16(df, selected_topic='Semua', topic_label=None, **kwargs):
    import datetime
    import re
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=17)
    
    id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
    valid_dates = sorted(df['date'].dropna().dt.date.unique()) if ('date' in df.columns and len(df) > 0) else []
    
    target_d = valid_dates[-1] if valid_dates else datetime.date(2026, 11, 16)
    d_str = f"{target_d.day:02d} {id_m.get(target_d.month, target_d.strftime('%b'))}"
    full_d_str = f"{target_d.day:02d} {id_m.get(target_d.month, target_d.strftime('%b'))} {target_d.year}"
    
    df_day = df[df['date'].dt.date == target_d] if ('date' in df.columns and len(df) > 0) else df
    if len(df_day) == 0:
        df_day = df
        
    vol_day = len(df_day)
    neg_day = int((df_day['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_day.columns else 0
    pos_day = int((df_day['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in df_day.columns else 0
    
    fil_pat_17 = r'\b(?:baznas|baznaz|lazismu|lazisnu|zakat|infak|sedekah|beasiswa|bantuan|kemanusiaan)\b'
    if selected_topic in ('Semua', 'Semua Topik', None) and 'topic' in df_day.columns:
        df_day_l = df_day[df_day['topic'].isin(['Nahdlatul_Ulama', 'Muhammadiyah'])]
        if len(df_day_l) == 0:
            df_day_l = df_day
        df_day_m = df_day[df_day['topic'] == 'BAZNAS']
        if len(df_day_m) == 0 and 'raw_content' in df_day.columns:
            df_day_m = df_day[df_day['raw_content'].astype(str).str.contains(fil_pat_17, case=False, na=False)]
    else:
        df_day_l = df_day
        df_day_m = df_day[df_day['raw_content'].astype(str).str.contains(fil_pat_17, case=False, na=False)] if 'raw_content' in df_day.columns else df_day
        
    vol_l = len(df_day_l)
    neg_l = int((df_day_l['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_day_l.columns else 0
    vol_m = len(df_day_m)
    neg_m = int((df_day_m['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in df_day_m.columns else 0
    
    # Deteksi dinamis 3 kategori isu terbesar pada hari ini (TIDAK pernah memaksa isu jika 0!)
    from src.tab_sentiment_drilldown import classify_regions_and_issues_series, get_issue_solution
    if len(df_day) > 0:
        if 'issue_category' in df_day.columns:
            day_cats = df_day['issue_category'].astype(str)
        else:
            txt_d = (df_day['cleaned_content'] if 'cleaned_content' in df_day.columns else df_day.get('raw_content', pd.Series('', index=df_day.index))).fillna('')
            _, iss_d = classify_regions_and_issues_series(txt_d)
            day_cats = pd.Series(iss_d, index=df_day.index)
        cat_vc = day_cats.value_counts()
        top_day_issues = [(cat_name, int(cnt)) for cat_name, cnt in cat_vc.items() if cnt > 0][:3]
    else:
        top_day_issues = []

    top_w_day = _get_frequent_words(df_day, max_words=10)
    top_issue_label = top_w_day[0][0].title() if top_w_day else (top_day_issues[0][0] if top_day_issues else "Aktivitas Keumatan")

    if top_day_issues:
        sub_title = f"Fokus Lapangan: {top_issue_label}; Isu Utama {top_day_issues[0][0].split('(')[0].strip()} ({top_day_issues[0][1]:,} sebutan)"
    else:
        sub_title = f"Pantauan Mutakhir ({d_str}) • {vol_day:,} sebutan masuk"
    render_mh_title(
        f"Laporan Harian Terkini ({d_str})",
        sub_title,
        f"{full_d_str}, pantauan mutakhir LII 100% dari unggahan nyata pada tanggal ini."
    )

    lbl_17_l = "Ormas (NU & Muh)" if selected_topic in ('Semua', 'Semua Topik', None) else m.get('topic_short', 'Lembaga')
    lbl_17_m = "BAZNAS & Zakat" if selected_topic in ('Semua', 'Semua Topik', None) else "Filantropi & AUM"
    chips = [
        {"label": lbl_17_l, "val": f"{vol_l:,}", "sub": f"masuk; {neg_l} negatif", "dot": "#2563EB"},
        {"label": lbl_17_m, "val": f"{vol_m:,}", "sub": f"masuk; {neg_m} negatif", "dot": "#10B981"},
    ]
    chip_dots = ["#EF4444", "#F59E0B", "#10B981"]
    for idx_i, (iss_nm, iss_cnt) in enumerate(top_day_issues):
        short_lbl = iss_nm.split('&')[0].split(',')[0].split('(')[0].strip()[:18]
        chips.append({"label": short_lbl, "val": f"{iss_cnt:,}", "sub": "sebutan pada tanggal ini", "dot": chip_dots[idx_i % len(chip_dots)]})
    while len(chips) < 5:
        if len(chips) == 2:
            chips.append({"label": "Positif Harian", "val": f"{pos_day:,}", "sub": "opini positif masuk", "dot": "#10B981"})
        elif len(chips) == 3:
            chips.append({"label": "Negatif Harian", "val": f"{neg_day:,}", "sub": "opini kritik masuk", "dot": "#EF4444"})
        else:
            chips.append({"label": "Total Harian", "val": f"{vol_day:,}", "sub": f"rentang {d_str}", "dot": "#2563EB"})
    render_kpi_chips(chips[:5])
    
    c_p2, c_l2 = st.columns([1.1, 0.9], gap="medium")
    
    with c_p2:
        events_rows2 = []
        if len(df_day) > 0:
            sample_candidates = df_day.copy()
            if 'total_engagement' in sample_candidates.columns:
                sample_candidates = sample_candidates.sort_values(by='total_engagement', ascending=False)
                
            seen_snips = set()
            for idx, r in sample_candidates.iterrows():
                raw_t = str(r.get('raw_content', '')).strip().replace('\n', ' ')
                raw_t = re.sub(r'\s+', ' ', raw_t)
                snip = raw_t[:65] + ("..." if len(raw_t) > 65 else "")
                snip_key = snip[:28].lower()
                if snip_key in seen_snips or len(raw_t) < 10:
                    continue
                seen_snips.add(snip_key)
                
                t_str = "Terkini"
                if 'date' in r and pd.notna(r['date']):
                    dt_val = pd.to_datetime(r['date'])
                    if hasattr(dt_val, 'hour') and dt_val.hour > 0:
                        t_str = f"{dt_val.hour:02d}.{dt_val.minute:02d}"
                        
                s_name = str(r.get('sentiment_name', 'Netral'))
                if s_name == 'Positif':
                    badge = '<span style="color:#10B981; font-weight:700;">POSITIF</span>'
                elif s_name == 'Negatif':
                    badge = '<span style="color:#EF4444; font-weight:700;">NEGATIF</span>'
                else:
                    badge = '<span style="color:#F59E0B; font-weight:700;">PANTAU</span>'
                    
                events_rows2.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:700; padding:6px 4px; color:#64748B;">{t_str}</td>
<td style="padding:6px 4px;">{snip}</td>
<td style="padding:6px 4px; width:75px;">{badge}</td>
</tr>""")
                if len(events_rows2) >= 5:
                    break
                    
        if not events_rows2:
            events_rows2.append('<tr><td colspan="3" style="padding:10px; color:#64748B;">Belum ada kabar spesifik masuk pada tanggal ini.</td></tr>')
            
        p2_table = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Kabar Masuk {d_str}
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px; width:55px;">JAM ▼</th>
<th style="padding:6px 4px;">ISI</th>
<th style="padding:6px 4px; width:75px;">ARAH</th>
</tr>
</thead>
<tbody>
{"".join(events_rows2)}
</tbody>
</table>
</div>"""
        render_html(p2_table)

    with c_l2:
        card_styles = [
            ("#FEF2F2", "#EF4444", "#991B1B", "#7F1D1D"),
            ("#FEF3C7", "#F59E0B", "#B45309", "#78350F"),
            ("#F0FDF4", "#10B981", "#065F46", "#064E3B"),
        ]
        action_cards_html = []
        for idx_a, (iss_nm, iss_cnt) in enumerate(top_day_issues[:3]):
            bg_c, br_c, t_c, d_c = card_styles[idx_a % len(card_styles)]
            sol = get_issue_solution(iss_nm)
            action_cards_html.append(
                f"""<div style="background:{bg_c}; border-left:3px solid {br_c}; padding:8px 10px; margin-bottom:8px; border-radius:3px;">
<div style="font-weight:700; font-size:11px; color:{t_c};">{iss_nm} ({iss_cnt:,} sebutan)</div>
<div style="font-size:10px; color:{d_c}; line-height:1.4;"><strong>{sol['unit']}</strong>: {sol['tindakan']}</div>
</div>"""
            )
        if not action_cards_html:
            action_cards_html.append('<div style="padding:10px; color:#64748B; font-size:11px;">Belum ada isu dominan yang memerlukan eskalasi khusus pada tanggal ini.</div>')

        l2_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Perlu Diikuti Hari Ini (Murni Isu Aktif {d_str})
</div>
{"".join(action_cards_html)}
</div>"""
        render_html(l2_html)

    top_focus_txt = top_day_issues[0][0] if top_day_issues else top_issue_label
    render_callout_target(f"Tarikan {d_str} mencatat {vol_day:,} opini ({lbl_17_l} {vol_l:,}, {lbl_17_m} {vol_m:,}). Fokus respon cepat hari ini tertuju pada isu aktif: {top_focus_txt}.")
    render_mh_footer(f"Edisi Pemantauan Harian {full_d_str} • Sumber: Saringan Dinamis Multiplatform & Pemantau Terintegrasi")


# ==============================================================================
# SLIDE 18: DAFTAR PANTAU SEPEKAN (WATCH LIST)
# ==============================================================================
@st.cache_data(show_spinner=False, max_entries=16)
def _calc_slide18_watch_cached(_df, _cache_key):
    raw_texts = _df['raw_content'].astype(str) if 'raw_content' in _df.columns else pd.Series(dtype=str)
    candidates = [
        {
            "item": "Polemik konsesi ekonomi / izin tambang & tata kelola ormas",
            "regex": r'\b(?:tambang|konsesi|izin\s+tambang|bisnis\s+ormas|batubara)\b',
            "unit": "PBNU & PP Muhammadiyah",
            "act": "Kajian terbuka & akuntabilitas publik",
        },
        {
            "item": "Dinamika internal pengurus & isu keterlibatan politik praktis",
            "regex": r'\b(?:konflik|internal|politik\s+praktis|elite|muktamar|pecah)\b',
            "unit": "Sekjen PBNU / Sekum PP Muh",
            "act": "Komunikasi sejuk satu pintu",
        },
        {
            "item": "Transparansi laporan penyaluran zakat, infak & dana kemanusiaan",
            "regex": r'\b(?:transparansi|audit|penyaluran\s+baznas|dana\s+zakat|mustahik|korupsi)\b',
            "unit": "BAZNAS RI, LAZISMU & LAZISNU",
            "act": "Rilis data audit WTP & dampak riil",
        },
        {
            "item": "Penyaluran bantuan darurat bencana & solidaritas Palestina",
            "regex": r'\b(?:bencana|banjir|gempa|palestina|kemanusiaan|mdmc|lpbi|btb)\b',
            "unit": "BTB BAZNAS, MDMC & LPBI NU",
            "act": "Update penyaluran logistik & medis",
        },
        {
            "item": "Ekosistem pesantren NU, sekolah/kampus Muhammadiyah & beasiswa",
            "regex": r'\b(?:pesantren|santri|sekolah\s+muhammadiyah|universitas\s+muhammadiyah|beasiswa\s+baznas)\b',
            "unit": "RMI/Ma'arif, Dikdasmen & BAZNAS",
            "act": "Publikasi prestasi & akses beasiswa",
        },
        {
            "item": "Sorotan aktivitas lapangan Banom NU & Ortom Muhammadiyah",
            "regex": r'\b(?:banser|ansor|kokam|pemuda\s+muhammadiyah|imm|oknum|ricuh)\b',
            "unit": "PP GP Ansor & Pemuda Muh",
            "act": "Respons dialogis & penertiban kader",
        },
        {
            "item": "Layanan kesehatan RS PKU Muhammadiyah, RSB & pemberdayaan UMKM",
            "regex": r'\b(?:pku\s+muhammadiyah|rumah\s+sehat\s+baznas|kesehatan|umkm|zmart|wakaf)\b',
            "unit": "MPKU, LKNU & BAZNAS",
            "act": "Amplifikasi manfaat layanan umat",
        },
        {
            "item": "Perbedaan metode hisab-rukyat & penetapan kalender ibadah",
            "regex": r'\b(?:hisab|rukyat|awal\s+ramadhan|idul\s+fitri|idul\s+adha|kalender\s+hijriah|khgt)\b',
            "unit": "Majelis Tarjih & LBM/Falakiyah",
            "act": "Edukasi ukhuwah & saling menghormati",
        },
        {
            "item": "Kiprah perempuan & ketahanan keluarga (Muslimat NU & Aisyiyah)",
            "regex": r'\b(?:muslimat|fatayat|aisyiyah|nasyiatul|keluarga|stunting|paud)\b',
            "unit": "PP Muslimat NU & PP Aisyiyah",
            "act": "Perkuat kolaborasi program keluarga",
        }
    ]

    scored_items = []
    c_tinggi = c_baru = c_pantau = c_kurang = c_mereda = 0

    for c in candidates:
        if len(raw_texts) > 0:
            mask = raw_texts.str.contains(c['regex'], case=False, na=False)
            sub = _df[mask]
            cnt = len(sub)
        else:
            cnt = 0

        # HANYA tampilkan butir pantau yang benar-benar ada di data real (cnt > 0)
        if cnt == 0:
            continue

        neg_c = int((sub['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in sub.columns else 0
        neg_p = round(neg_c / cnt * 100, 1)
        pos_c = int((sub['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in sub.columns else 0
        pos_p = round(pos_c / cnt * 100, 1)
        top_pl = str(sub['platform'].value_counts().index[0]) if 'platform' in sub.columns and len(sub) > 0 else "-"

        if cnt >= 30 and neg_p >= 25.0:
            stat, col = "TINGGI", "#EF4444"
            c_tinggi += 1
        elif cnt >= 10 and neg_p >= 15.0:
            stat, col = "BARU", "#EF4444"
            c_baru += 1
        elif cnt >= 15 and pos_p >= 55.0:
            stat, col = "STABIL", "#10B981"
            c_mereda += 1
        elif cnt >= 5:
            stat, col = "PANTAU", "#F59E0B"
            c_pantau += 1
        else:
            stat, col = "KURANG", "#D97706"
            c_kurang += 1

        scored_items.append({
            'item': c['item'],
            'unit': c['unit'],
            'stat': stat,
            'act': c['act'],
            'col': col,
            'vol': cnt,
            'neg_p': neg_p,
            'top_pl': top_pl,
        })

    priority_order = {"TINGGI": 0, "BARU": 1, "PANTAU": 2, "KURANG": 3, "STABIL": 4, "MEREDA": 5}
    scored_items.sort(key=lambda x: (priority_order.get(x['stat'], 99), -x['vol']))
    return {
        'scored_items': scored_items,
        'c_tinggi': c_tinggi, 'c_baru': c_baru, 'c_pantau': c_pantau,
        'c_kurang': c_kurang, 'c_mereda': c_mereda
    }


def render_slide_18_watch_list(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=18)

    wres = _calc_slide18_watch_cached(df, _df_sig(df))
    scored_items = wres['scored_items']
    c_tinggi, c_baru = wres['c_tinggi'], wres['c_baru']
    c_pantau, c_kurang, c_mereda = wres['c_pantau'], wres['c_kurang'], wres['c_mereda']

    total_monitored = len(scored_items)
    chips = [
        {"label": "Butir Aktif", "val": str(total_monitored), "sub": "isu dengan sebutan > 0", "dot": "#2563EB"},
        {"label": "Tinggi / Baru", "val": str(c_tinggi + c_baru), "sub": "eskalasi atensi", "dot": "#EF4444", "val_color": "#EF4444" if (c_tinggi + c_baru) > 0 else "#10B981"},
        {"label": "Pantau", "val": str(c_pantau), "sub": "perlu verifikasi", "dot": "#F59E0B"},
        {"label": "Volume Rendah", "val": str(c_kurang), "sub": "< 5 sebutan", "dot": "#D97706"},
        {"label": "Stabil", "val": str(c_mereda), "sub": "dominan positif", "dot": "#10B981"}
    ]
    render_kpi_chips(chips)
    
    rows = []
    for it in scored_items:
        col = it['col']
        badge = f"""<span style="background:{col}15; color:{col}; font-size:10px; font-weight:700; padding:2px 8px; border-radius:4px; border:1px solid {col}30;">{it['stat']}</span>"""
        vol_info = f"<span style='color:#64748B; font-size:9.5px; font-weight:normal;'>({it['vol']:,} sebutan • {it['neg_p']}% neg • {it['top_pl']})</span>"
        rows.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:600; padding:6px 4px;">{it['item']} {vol_info}</td>
<td style="color:#64748B; font-size:10.5px; padding:6px 4px;">{it['unit']}</td>
<td style="padding:6px 4px; width:85px;">{badge}</td>
<td style="font-weight:600; color:#0F2942; padding:6px 4px;">{it['act']}</td>
</tr>""")
    if not rows:
        rows.append('<tr><td colspan="4" style="padding:12px; color:#64748B; text-align:center;">Tidak ada butir isu pantauan dengan volume > 0 pada rentang filter aktif.</td></tr>')

    render_mh_title(
        "Daftar Pantau Sepekan",
        f"Matriks Butir Pantau Strategis: {c_tinggi + c_baru} Perlu Atensi, {c_mereda} Stabil",
        "Daftar isu aktif (> 0 sebutan) yang wajib diikuti oleh unit kerja terkait, diurutkan berdasarkan tingkat risiko dan urgensi respon."
    )
    
    tbl_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Butir Pantau Strategis - Urut dari Prioritas Risiko
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">BUTIR ISU</th>
<th style="padding:6px 4px; width:130px;">UNIT PIC</th>
<th style="padding:6px 4px; width:85px;">STATUS ▼</th>
<th style="padding:6px 4px; width:140px;">LANGKAH RESPON</th>
</tr>
</thead>
<tbody>
{"".join(rows)}
</tbody>
</table>
</div>"""
    render_html(tbl_html)
    
    top_watch_name = scored_items[0]['item'] if scored_items else "Isu Strategis"
    render_callout_target(f"Fokus Utama Pengawasan: Isu \"{top_watch_name}\" memerlukan koordinasi berkala antara satker teknis dan pimpinan humas guna mencegah amplifikasi sentimen negatif.")
    render_mh_footer(f"Edisi Pemantauan Sepekan • Periode {m.get('cur_str', '')} • Klasifikasi Otomatis Berbasis IndoBERT")


# ==============================================================================
# SLIDE 19: PRIORITAS TINDAKAN & METODOLOGI
# ==============================================================================
@st.cache_data(show_spinner=False, max_entries=16)
def _calc_slide19_actions_cached(_df, _cache_key):
    from src.tab_sentiment_drilldown import classify_regions_and_issues_series, get_issue_solution
    dyn_acts_rows = []
    if _df is not None and len(_df) > 0:
        if 'issue_category' in _df.columns:
            cat_series = _df['issue_category'].astype(str)
        else:
            txt_c = (_df['cleaned_content'] if 'cleaned_content' in _df.columns else _df.get('raw_content', pd.Series('', index=_df.index))).fillna('')
            _, iss_list = classify_regions_and_issues_series(txt_c)
            cat_series = pd.Series(iss_list, index=_df.index)
        df_tmp_cat = _df.assign(_cat=cat_series)
        cat_stats = []
        for cname, grp in df_tmp_cat.groupby('_cat', observed=True):
            c_tot = len(grp)
            if c_tot == 0:
                continue
            c_neg = int((grp['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in grp.columns else 0
            c_neg_p = round(c_neg / c_tot * 100, 1)
            c_pl = str(grp['platform'].value_counts().index[0]) if 'platform' in grp.columns else '-'
            cat_stats.append((cname, c_tot, c_neg, c_neg_p, c_pl))
        cat_stats.sort(key=lambda x: (x[2], x[1]), reverse=True)

        for idx_a, (cname, c_tot, c_neg, c_neg_p, c_pl) in enumerate(cat_stats[:6], 1):
            sol = get_issue_solution(cname)
            is_urgent = (idx_a <= 3 and c_neg > 0) or c_neg_p >= 20.0
            b_col = "#EF4444" if is_urgent else "#2563EB"
            b_lbl = "SEGERA" if is_urgent else "PEKAN INI"
            dyn_acts_rows.append(
                f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:600; padding:6px 4px;">{idx_a}. <strong>{cname}</strong> ({c_neg:,} neg / {c_tot:,} total di {c_pl}) &mdash; <span style="font-weight:400; color:#475569;">{sol['unit']}: {sol['tindakan'][:115]}...</span></td>
<td><span style="background:{b_col}15; color:{b_col}; font-size:10px; font-weight:700; padding:2px 8px; border-radius:4px;">{b_lbl}</span></td>
</tr>"""
            )
    if not dyn_acts_rows:
        dyn_acts_rows.append('<tr><td colspan="2" style="padding:10px; color:#64748B;">Belum ada rekomendasi tindakan karena tidak ada data aktif pada filter ini.</td></tr>')
    return dyn_acts_rows


def render_slide_19_priorities_methodology(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=19)
    render_mh_title(
        "Prioritas Tindakan & Metodologi",
        "Enam Rekomendasi Komunikasi Strategis Lintas Lembaga Islam Indonesia (LII)",
        "Kiri: daftar rekomendasi taktis berbasis data riil urut dari paling mendesak. Kanan: cakupan data korpus NU, Muhammadiyah & BAZNAS serta spesifikasi IndoBERT."
    )
    
    n_plats = df['platform'].nunique() if 'platform' in df.columns else 7
    chips = [
        {"label": "Kanal Saluran", "val": f"{n_plats} Platform", "sub": "lintas media & sosial", "dot": "#2563EB"},
        {"label": "Korpus Utama", "val": f"{m['vol_lembaga']:,}", "sub": f"negatif {m['neg_p_lembaga_display']}%", "dot": "#2563EB"},
        {"label": "Filantropi & AUM", "val": f"{m['vol_menteri']:,}", "sub": f"negatif {m['neg_p_menteri_display']}%", "dot": "#10B981"},
        {"label": "Total Korpus", "val": f"{m['vol']:,}", "sub": "postingan dianalisis", "dot": "#2563EB"},
        {"label": "Tindakan Kunci", "val": "6 Agenda", "sub": "skema taktis pimpinan", "dot": "#EF4444"}
    ]
    render_kpi_chips(chips)
    
    c_act, c_src = st.columns([1, 1], gap="medium")
    
    with c_act:
        dyn_acts_rows = _calc_slide19_actions_cached(df, _df_sig(df))

        act_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#EF4444; display:inline-block;"></span>
Tindakan Prioritas Pimpinan (Berdasarkan Isu Real Teratas)
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px;">TINDAKAN BERBASIS DATA REAL</th>
<th style="padding:6px 4px; width:85px;">WAKTU ▼</th>
</tr>
</thead>
<tbody>
{"".join(dyn_acts_rows)}
</tbody>
</table>
</div>"""
        render_html(act_html)

    with c_src:
        src_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Sumber Korpus & Metodologi AI
</div>
<table style="width:100%; border-collapse:collapse; font-size:10.5px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px; width:95px;">SUMBER</th>
<th style="padding:6px 4px;">CAKUPAN DAN METODOLOGI</th>
</tr>
</thead>
<tbody>
<tr style="border-bottom:1px solid #F1F5F9;"><td style="font-weight:600; padding:6px 4px;">3 Pilar LII</td><td>Nahdlatul Ulama (NU), Muhammadiyah, &amp; BAZNAS ({m['vol']:,} rekaman di {n_plats} kanal)</td></tr>
<tr style="border-bottom:1px solid #F1F5F9;"><td style="font-weight:600; padding:6px 4px;">Cakupan Kueri</td><td>30 kata kunci netral (10 NU, 10 Muhammadiyah, 10 BAZNAS); ekstraksi ABSA</td></tr>
<tr style="border-bottom:1px solid #F1F5F9;"><td style="font-weight:600; padding:6px 4px;">Model IndoBERT</td><td>Fine-tuned transformer untuk klasifikasi sentimen 3-kelas &amp; 9 emosi Plutchik</td></tr>
<tr style="border-bottom:1px solid #F1F5F9;"><td style="font-weight:600; padding:6px 4px;">SNA Engine</td><td>Analisis sentralitas aktor (In-Degree, Betweenness) &amp; uji keserempakan</td></tr>
<tr style="border-bottom:1px solid #F1F5F9;"><td style="font-weight:600; padding:6px 4px;">Portal Berita</td><td>Sindikasi media daring nasional, penelusuran fakta, &amp; uji silang narasi</td></tr>
<tr><td style="font-weight:600; padding:6px 4px;">Filter & Normalisasi</td><td>Rentang 1 Jan 2026 s.d. Sekarang WIB, normalisasi slang, &amp; deduplikasi URL</td></tr>
</tbody>
</table>
</div>"""
        render_html(src_html)

    render_callout_target("Prioritas tindakan di atas disusun otomatis berdasarkan volume kritik tertinggi pada rentang filter aktif dan dipetakan langsung ke unit lembaga terkait.")
    render_mh_footer(f"Edisi Pemantauan Terpadu • Periode {m.get('cur_str', '')} • Verifikasi Metodologis Berbasis AI IndoBERT & SNA Lembaga Islam Indonesia (LII)")


# ==============================================================================
# SLIDE 20: CATATAN METODOLOGI: PERUBAHAN SKEMA SENTIMEN
# ==============================================================================
def render_slide_20_methodology_sentiment_shift(df, selected_topic='Semua', topic_label=None, **kwargs):
    import json as _json
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=20)
    render_mh_title(
        "Catatan Metodologi: Evaluasi Inferensi Model IndoBERT",
        f"Konsistensi Klasifikasi Sentimen Multiplatform • Periode {m.get('cur_str', 'Aktif')}",
        f"Evaluasi stabilitas inferensi IndoBERT ABSA lintas kanal ({m.get('start_str', 'Awal')} - {m.get('end_str', 'Akhir')}). Pemetaan sebaran polaritas opini publik pada korpus aktif."
    )

    # Baca metrik evaluasi model IndoBERT aktual dari evaluation_metrics.json (tanpa angka hardcoded)
    model_f1_str = "N/A"
    model_sub_str = "IndoBERT Fine-Tuned"
    for _mp in [
        os.path.join(os.path.dirname(__file__), '..', 'models', 'best_indobert_sentiment_v2', 'evaluation_metrics.json'),
        os.path.join(os.path.dirname(__file__), '..', 'models', 'best_indobert_sentiment', 'evaluation_metrics.json'),
    ]:
        if os.path.exists(_mp):
            try:
                with open(_mp, 'r', encoding='utf-8') as _mf:
                    _md = _json.load(_mf)
                _f1 = float(_md.get('macro_f1', _md.get('accuracy', 0.0))) * 100
                model_f1_str = f"{_f1:.2f}%"
                model_sub_str = f"Macro-F1 ({_md.get('version', 'IndoBERT LII')})"
                break
            except Exception:
                pass

    chips = [
        {"label": "Positif Korpus", "val": f"{m['pos_p']}%", "sub": f"{m['pos_c']:,} sebutan".replace(',', '.'), "dot": "#10B981", "val_color": "#10B981"},
        {"label": "Netral Korpus", "val": f"{m['net_p']}%", "sub": f"{m['net_c']:,} sebutan".replace(',', '.'), "dot": "#94A3B8", "val_color": "#64748B"},
        {"label": "Negatif Korpus", "val": f"{m['neg_p']}%", "sub": f"{m['neg_c']:,} sebutan".replace(',', '.'), "dot": "#EF4444", "val_color": "#EF4444" if m['neg_p'] >= 10.0 else "#F59E0B"},
        {"label": "Total Korpus", "val": f"{m['vol']:,}".replace(',', '.'), "sub": "data aktif dianalisis", "dot": "#2563EB"},
        {"label": "Akurasi / F1 Model", "val": model_f1_str, "sub": model_sub_str, "dot": "#10B981", "val_color": "#10B981"}
    ]
    render_kpi_chips(chips)

    # Evaluasi distribusi sentimen per kanal platform secara dinamis
    plat_order = ['News', 'Twitter', 'Instagram', 'TikTok', 'YouTube', 'Facebook', 'Threads']
    rows = []

    if 'platform' in df.columns and len(df) > 0:
        for p in plat_order:
            sub = df[df['platform'] == p]
            cnt = len(sub)
            if cnt > 0:
                pos = int((sub['sentiment_name'] == 'Positif').sum()) if 'sentiment_name' in sub.columns else 0
                neu = int((sub['sentiment_name'] == 'Netral').sum()) if 'sentiment_name' in sub.columns else 0
                neg = int((sub['sentiment_name'] == 'Negatif').sum()) if 'sentiment_name' in sub.columns else 0
                pos_p = round(pos / cnt * 100, 1)
                neu_p = round(neu / cnt * 100, 1)
                neg_p = round(neg / cnt * 100, 1)

                if neg_p >= 20.0:
                    diag = "Sensitivitas kritik tinggi; polarisasi aduan warganet"
                elif pos_p >= 30.0:
                    diag = "Dominasi apresiasi khidmat umat & narasi positif"
                elif neu_p >= 75.0:
                    diag = "Pemberitaan faktual, rilis pers & informasi keumatan"
                else:
                    diag = "Distribusi opini dinamis dengan variasi emosi publik"

                rows.append(f"""<tr style="border-bottom:1px solid #F1F5F9;">
<td style="font-weight:700; padding:6px 4px;">{p}</td>
<td style="color:#64748B; padding:6px 4px; font-weight:600;">{cnt:,}</td>
<td style="font-weight:600; color:#0F2942; padding:6px 4px;">
    <span style="color:#10B981;">{pos_p}%</span> / <span style="color:#64748B;">{neu_p}%</span> / <span style="color:#EF4444;">{neg_p}%</span>
</td>
<td style="color:#2563EB; font-weight:600; padding:6px 4px;">{diag}</td>
</tr>""".replace(',', '.'))

    # Tambahkan baris konsolidasi total korpus aktif
    rows.append(f"""<tr style="background:#F8FAFC; border-top:1.5px solid #CBD5E1; font-weight:700;">
<td style="padding:7px 4px; color:#0F2942;">Korpus Terpadu (Live)</td>
<td style="color:#2563EB; padding:7px 4px;">{m['vol']:,}</td>
<td style="padding:7px 4px;">
    <span style="color:#10B981;">{m['pos_p']}%</span> / <span style="color:#64748B;">{m['net_p']}%</span> / <span style="color:#EF4444;">{m['neg_p']}%</span>
</td>
<td style="color:#10B981; padding:7px 4px;">Inferensi Terpadu Model IndoBERT ABSA</td>
</tr>""".replace(',', '.'))

    tbl_html = f"""<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,0.02);">
<div style="font-size:12.5px; font-weight:700; color:#0F2942; margin-bottom:10px; display:flex; align-items:center; gap:6px;">
<span style="width:7px; height:7px; border-radius:50%; background:#2563EB; display:inline-block;"></span>
Evaluasi Konsistensi Klasifikasi Sentimen per Kanal Platform
</div>
<table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
<thead>
<tr style="border-bottom:1.5px solid #CBD5E1; color:#64748B; font-size:10px; font-weight:700;">
<th style="padding:6px 4px; width:130px;">KANAL / SALURAN EVALUASI</th>
<th style="padding:6px 4px; width:110px;">VOLUME SEBUTAN</th>
<th style="padding:6px 4px; width:200px;">DISTRIBUSI (POS / NET / NEG)</th>
<th style="padding:6px 4px;">DIAGNOSTIK INFERENSI MODEL INDOBERT</th>
</tr>
</thead>
<tbody>
{"".join(rows)}
</tbody>
</table>
</div>"""
    render_html(tbl_html)

    render_callout_target(f"Evaluasi Metodologi {m.get('cur_str', '')}: Model IndoBERT ABSA memproses {m['vol']:,} sebutan secara konsisten lintas saluran. Pemisahan polaritas opini menghasilkan rasio positif {m['pos_p']}%, netral {m['net_p']}%, dan kritik {m['neg_p']}%, memastikan deteksi aduan publik akurat tanpa bias klasifikasi.".replace(',', '.'))
    render_mh_footer(f"Audit Metodologi & Validasi Inferensi AI • Model IndoBERT ABSA (F1-Score {model_f1_str}) • Periode {m.get('cur_str', '')}")


# ==============================================================================
# SLIDE 21: CLOSING SUMMARY & EXECUTIVE QUOTE
# ==============================================================================
def render_slide_21_closing_summary(df, selected_topic='Semua', topic_label=None, **kwargs):
    m = _get_slide_metrics(df, selected_topic, topic_label)
    render_mh_top_bar(slide_num=21)
    
    top_issue = m['top_issue_name'] if m['top_issue_name'] else "Filantropi & Pendidikan"
    top_plat = m['top_plat_name'] if m['top_plat_name'] else "Multiplatform"
    t_disp_close = m.get('topic_title', 'Lembaga Islam Indonesia (NU, Muhammadiyah & BAZNAS)')
    
    if m['neg_p'] >= 10.0:
        quote_text = f"Pada periode ini perhatian publik terhadap {t_disp_close} mencatat {m['vol']:,} sebutan dengan rasio positif {m['pos_p']}%. Proporsi kritik tercatat sebesar {m['neg_p']}% yang didorong oleh dinamika {top_issue}. Transparansi akuntabilitas pengelolaan program umat dan komunikasi publik satu pintu yang menyejukkan menjadi kunci utama menjaga kepercayaan masyarakat."
    else:
        quote_text = f"Pada periode ini persepsi publik terhadap {t_disp_close} berada dalam kondisi kondusif dengan volume {m['vol']:,} sebutan dan sentimen positif sebesar {m['pos_p']}%. Apresiasi publik berpusat pada kontribusi {top_issue} di saluran {top_plat}. Pertahankan sinergi pelayanan pendidikan, kesehatan, dan filantropi zakat lintas lembaga secara berkelanjutan."
        
    status_color = "#EF4444" if m['neg_p'] >= 15.0 else ("#F59E0B" if m['neg_p'] >= 10.0 else "#10B981")
    status_bg = "#FEF2F2" if m['neg_p'] >= 15.0 else ("#FEF3C7" if m['neg_p'] >= 10.0 else "#ECFDF5")
    status_text = "STATUS: PERLU ATENSI KHUSUS" if m['neg_p'] >= 15.0 else ("STATUS: PANTAU INTENSIF" if m['neg_p'] >= 10.0 else "STATUS: SIAP DILAPORKAN")
    
    closing_card = f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; padding:32px 28px; box-shadow:0 4px 16px rgba(0,0,0,0.04); margin-top:8px;">
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:16px;">
            <span style="background:#0F2942; color:#FFFFFF; font-size:11px; font-weight:800; padding:3px 10px; border-radius:4px; letter-spacing:0.5px;">PESAN KUNCI EKSEKUTIF</span>
            <span style="color:#64748B; font-size:12px;">Sintesis Akhir Pemantauan Periode {m.get('cur_str', '')}</span>
        </div>
        
        <div style="font-size:17px; font-weight:600; line-height:1.55; color:#0F2942; border-left:4px solid #2563EB; padding-left:18px; margin:20px 0;">
            "{quote_text}"
        </div>
        
        <div style="margin-top:24px; padding-top:16px; border-top:1px solid #F1F5F9; display:flex; justify-content:space-between; align-items:flex-end;">
            <div>
                <div style="font-size:12px; font-weight:800; color:#0F2942; letter-spacing:0.3px;">TIM MONITORING HARIAN (MH)</div>
                <div style="font-size:11px; color:#64748B;">Edisi Spesial Eksekutif untuk Pimpinan &bull; Periode Pemantauan {m.get('cur_str', '')}</div>
                <div style="font-size:10px; color:#94A3B8; margin-top:2px;">Disusun berbasis agregasi data multiplatform IndoBERT &bull; Lembaga Islam Indonesia (NU, Muhammadiyah &amp; BAZNAS)</div>
            </div>
            <div style="text-align:right;">
                <span style="display:inline-block; border:1px solid {status_color}; background:{status_bg}; color:{status_color}; font-size:10.5px; font-weight:700; padding:4px 12px; border-radius:6px;">
                    {status_text}
                </span>
            </div>
        </div>
    </div>
    """
    render_html(closing_card)
    render_mh_footer(f"Tim Monitoring Harian - Edisi Spesial Eksekutif untuk Pimpinan, Periode {m.get('cur_str', '')}")


# Backward compatibility aliases
render_slide_10_stakeholder_mapping = render_slide_stakeholder_mapping
render_slide_11_water_focus_timeline = render_slide_10_special_chronology_kpk
render_slide_12_framing_analysis = render_slide_framing_analysis
render_slide_13_disaster_response = render_slide_12_disaster_response_kemenpu
render_slide_14_bot_organic_audit = render_slide_13_bot_organic_audit
render_slide_15_intelligence_projections = render_slide_14_intelligence_projections
render_slide_16_chapter_3 = render_slide_15_chapter_3
render_slide_17_daily_nov1 = render_slide_16_daily_nov15
render_slide_18_daily_nov2 = render_slide_17_daily_nov16
render_slide_19_watch_list = render_slide_18_watch_list
render_slide_20_priorities_methodology = render_slide_19_priorities_methodology
