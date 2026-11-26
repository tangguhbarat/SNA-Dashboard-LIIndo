"""
Langkah 2: Anotasi Gold Standard dengan Gemini API (3 Sentimen + 9 Emosi Plutchik)
Mendukung multi-model fallback resmi + checkpoint resume otomatis.
"""
import os
import sys
import json
import time
import re
import pandas as pd

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
COLAB_DIR = os.path.join(PROJECT_ROOT, 'colab_cells')
if COLAB_DIR not in sys.path:
    sys.path.insert(0, COLAB_DIR)

try:
    from cell_02_config import PROJECT_TITLE
except Exception:
    PROJECT_TITLE = "Opini Publik Indonesia"

try:
    # pyrefly: ignore [missing-import]
    from dotenv import load_dotenv
    load_dotenv(os.path.join(PROJECT_ROOT, '.env'))
except Exception:
    pass

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
INPUT_PATH = os.path.join(DATA_DIR, 'gold_standard_sample_1000.csv')
OUTPUT_PATH = os.path.join(DATA_DIR, 'gold_standard_annotated_1000.csv')
CHECKPOINT_PATH = os.path.join(DATA_DIR, 'annotation_checkpoint.json')

BATCH_SIZE = 5
MODELS = ['gemini-3-flash-preview', 'gemini-3.1-flash-lite-preview', 'gemini-flash-lite-latest']

VALID_SENTIMENTS = {'Positif', 'Netral', 'Negatif'}
VALID_EMOTIONS_9 = {'Trust', 'Anticipation', 'Joy', 'Disgust', 'Fear', 'Sadness', 'Anger', 'Surprise', 'Neutral'}
EMO_LABEL_MAP = {name: idx for idx, name in enumerate(['Trust', 'Anticipation', 'Joy', 'Disgust', 'Fear', 'Sadness', 'Anger', 'Surprise', 'Neutral'])}

PROMPT = """Kamu ahli linguistik Bahasa Indonesia dan analis opini publik khusus Lembaga Islam Indonesia (LII: Nahdlatul Ulama / NU, Muhammadiyah, & BAZNAS).

Tentukan label untuk SETIAP teks berikut secara cermat berdasarkan MAKSUD UTUH kalimat (bukan kata per kata):
- sentiment: "Positif" / "Netral" / "Negatif"
- emotion: pilih TEPAT SATU dari 9 emosi Plutchik sesuai valensi sentiment-nya:
  * JIKA Positif -> pilih: "Trust" (percaya/dukungan/amanah/apresiasi) | "Joy" (senang/bangga/ucapan selamat) | "Anticipation" (harapan tulus/optimisme/doa baik untuk kemajuan)
  * JIKA Negatif -> pilih: "Anger" (marah/kritik tajam/sarkasme/protes keras/umpatan) | "Disgust" (jijik/muak terhadap suap/korupsi/skandal/munafik) | "Sadness" (sedih/duka/kecewa/miris) | "Fear" (takut/cemas/khawatir akan bahaya/keracunan/ancaman nyata)
  * JIKA Netral  -> pilih: "Neutral" (berita objektif/laporan acara/pengumuman/kutipan netral) | "Surprise" (kabar mengejutkan yang tidak memuji atau mengecam)
- confidence: float 0.0 - 1.0
- reason: alasan singkat <= 12 kata

ATURAN WAJIB ANTI SALAH SENTIMEN LII:
1. BERITA / LAPORAN ACARA OBJEKTIF = "Netral" + "Neutral".
   Jangan terjebak kata tunggal seperti "salah satu", "salah satunya", "ketat", "pemilihan", "penetapan", atau "masalah".
   Contoh: "Hasil final tokoh terpilih sebagai anggota AHWA Muktamar NU ke-35 ... memilih salah satunya menjadi Ketua Tanfidziah" -> sentiment="Netral", emotion="Neutral".
2. AKSI SOSIAL, FILANTROPI, & BANTUAN BENCANA (BAZNAS/LAZISMU/LAZISNU/MDMC/LPBI) = "Positif" ("Trust" atau "Joy"), BUKAN Negatif meski ada kata "krisis", "bencana", "banjir", atau "korban".
   Contoh: "BAZNAS Riau resmikan 5 sarana air bersih bantu atasi krisis di Indragiri Hilir" -> sentiment="Positif", emotion="Trust".
3. KUTIPAN AYAT, HADITS, TAUSIYAH UMUM, & KALENDER IBADAH = "Netral" ("Neutral"), bukan "Negatif" meski menyinggung kata "tobat", "neraka", atau "amanat" secara normatif.
4. SARKASME / KRITIK TAJAM / DUGAAN SUAP / KERICUHAN / UMPATAN = "Negatif" ("Anger" atau "Disgust").
   Waspadai pujian semu bernada sindiran ("Keren banget ormas dapet tambang tapi muktamar ricuh").
5. APRESIASI / DOA TULUS / PRESTASI / HARLAH = "Positif" ("Joy", "Trust", atau "Anticipation").

Output HANYA JSON array valid tanpa markdown/teks lain:
[{{"idx":0,"sentiment":"Netral","emotion":"Neutral","confidence":0.95,"reason":"laporan objektif hasil pemilihan AHWA"}}]

TEKS:
{texts}"""


def _archive_existing_file(filepath):
    """Arsipkan file lama menjadi <nama>-old.<ext>, lalu <nama>-old1.<ext>, <nama>-old2.<ext>, dst."""
    if not filepath or not os.path.exists(filepath):
        return None
    folder = os.path.dirname(filepath)
    base = os.path.basename(filepath)
    stem, ext = os.path.splitext(base)
    cand = os.path.join(folder, f"{stem}-old{ext}")
    if os.path.exists(cand):
        idx = 1
        while os.path.exists(os.path.join(folder, f"{stem}-old{idx}{ext}")):
            idx += 1
        cand = os.path.join(folder, f"{stem}-old{idx}{ext}")
    os.rename(filepath, cand)
    print(f"   📦 Arsipkan file lama: {base} -> {os.path.basename(cand)}")
    return cand


def _parse_json_response(text, expected_n):
    t = (text or '').strip()
    if t.startswith('```'):
        t = re.sub(r'^```[a-zA-Z]*\n?', '', t)
        t = re.sub(r'\n?```$', '', t).strip()
    results = None
    try:
        results = json.loads(t)
    except Exception:
        m = re.search(r'\[.*\]', t, re.DOTALL)
        if m:
            try:
                results = json.loads(m.group())
            except Exception:
                pass
    if not isinstance(results, list):
        return None
    clean = []
    for item in results:
        if isinstance(item, dict) and 'sentiment' in item:
            clean.append(item)
        else:
            clean.append({"idx": len(clean), "sentiment": "Netral", "emotion": "Neutral", "confidence": 0.5, "reason": "default"})
    while len(clean) < expected_n:
        clean.append({"idx": len(clean), "sentiment": "Netral", "emotion": "Neutral", "confidence": 0.3, "reason": "padding"})
    return clean[:expected_n]


def _load_api_keys():
    """Muat daftar API key Gemini dari .env / environment untuk rotasi otomatis."""
    candidates = []
    env_file = os.path.join(PROJECT_ROOT, '.env')
    if os.path.exists(env_file):
        try:
            from dotenv import dotenv_values
            vals = dotenv_values(env_file)
            for k in ['GEMINI_API_KEY'] + [f'GEMINI_API_KEY_{i}' for i in range(2, 16)] + ['GOOGLE_API_KEY']:
                v = str(vals.get(k) or '').strip()
                if v:
                    candidates.append(v)
        except Exception:
            pass
    for k in ['GEMINI_API_KEY'] + [f'GEMINI_API_KEY_{i}' for i in range(2, 16)] + ['GOOGLE_API_KEY']:
        v = str(os.environ.get(k) or '').strip()
        if v:
            candidates.append(v)
    seen = set()
    return [x for x in candidates if not (x in seen or seen.add(x))]


def main():
    api_keys = _load_api_keys()
    if not api_keys:
        raise RuntimeError("Set environment variable GEMINI_API_KEY di .env atau environment terlebih dahulu.")

    # pyrefly: ignore [missing-import]
    from google import genai
    from google.genai import types as genai_types
    clients = [genai.Client(api_key=k) for k in api_keys]
    dead_clients = set()

    try:
        gen_cfg = genai_types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=8192,
            response_mime_type='application/json',
            thinking_config=genai_types.ThinkingConfig(thinking_budget=0),
        )
    except Exception:
        gen_cfg = {'temperature': 0.1, 'max_output_tokens': 8192, 'response_mime_type': 'application/json'}

    print("=" * 70)
    print(f"🤖 ANOTASI GOLD STANDARD GEMINI API — {PROJECT_TITLE}")
    print(f"   Model utama : {MODELS}")
    print(f"   API Keys    : {len(clients)} key rotasi aktif")
    print("=" * 70)

    df = pd.read_csv(INPUT_PATH)
    resume_mode = ('--resume' in sys.argv)
    if not resume_mode:
        _archive_existing_file(OUTPUT_PATH)
        _archive_existing_file(CHECKPOINT_PATH)
    cp = json.load(open(CHECKPOINT_PATH, encoding='utf-8')) if (resume_mode and os.path.exists(CHECKPOINT_PATH)) else {"done": [], "ann": []}
    done = set(cp.get("done", []))
    anns = cp.get("ann", [])

    batches = [df.iloc[i:i + BATCH_SIZE] for i in range(0, len(df), BATCH_SIZE)]
    t0 = time.time()
    fallback_count = 0

    for bn, bdf in enumerate(batches):
        if bn in done:
            continue
        texts_block = "".join(
            f'\n[{i}] ({row.get("platform", "")}/{row.get("topic", "")}) "{str(row["cleaned_content"])[:420]}"\n'
            for i, (_, row) in enumerate(bdf.iterrows())
        )
        prompt_str = PROMPT.format(domain=PROJECT_TITLE, texts=texts_block)
        batch_res = None
        for model_name in MODELS:
            for k_offset in range(len(clients)):
                c_idx = (bn + k_offset) % len(clients)
                if c_idx in dead_clients:
                    continue
                try:
                    resp = clients[c_idx].models.generate_content(
                        model=model_name,
                        contents=prompt_str,
                        config=gen_cfg,
                    )
                    batch_res = _parse_json_response(resp.text, len(bdf))
                    if batch_res:
                        break
                except Exception as e:
                    err_u = str(e).upper()
                    if '401' in err_u or '403' in err_u or 'API_KEY_INVALID' in err_u:
                        dead_clients.add(c_idx)
                    elif '429' in err_u or '503' in err_u or 'QUOTA' in err_u:
                        if 'PER_DAY' in err_u or 'DAILY' in err_u:
                            dead_clients.add(c_idx)
                        time.sleep(1.5)
                    elif '404' in err_u or 'NOT_FOUND' in err_u:
                        break
                    else:
                        time.sleep(0.5)
            if batch_res:
                break

        if not batch_res:
            fallback_count += len(bdf)
            batch_res = [{"idx": i, "sentiment": "Netral", "emotion": "Neutral", "confidence": 0.0, "reason": "fallback"} for i in range(len(bdf))]

        for i, (di, row) in enumerate(bdf.iterrows()):
            r = batch_res[i]
            s_val = r.get('sentiment', 'Netral')
            e_val = r.get('emotion', 'Neutral')
            s_val = s_val if s_val in VALID_SENTIMENTS else 'Netral'
            e_val = e_val if e_val in VALID_EMOTIONS_9 else 'Neutral'
            anns.append({
                "original_index": int(di),
                "platform": row.get('platform', ''),
                "topic": row.get('topic', ''),
                "cleaned_content": str(row['cleaned_content'])[:500],
                "old_sentiment": str(row.get('sentiment_name', '')),
                "old_emotion": str(row.get('emotion', '')),
                "gemini_sentiment": s_val,
                "gemini_emotion": e_val,
                "gemini_confidence": float(r.get('confidence', 0.5)),
                "gemini_reason": str(r.get('reason', '')),
            })

        done.add(bn)
        if (bn + 1) % 10 == 0 or (bn + 1) == len(batches):
            with open(CHECKPOINT_PATH, 'w', encoding='utf-8') as f:
                json.dump({"done": list(done), "ann": anns}, f, ensure_ascii=False)
        print(f"  Batch {bn+1}/{len(batches)} selesai ({len(done)/len(batches)*100:.0f}%) | {time.time()-t0:.0f}s")
        time.sleep(0.25)

    res_df = pd.DataFrame(anns)
    res_df['sentiment_label'] = res_df['gemini_sentiment'].map({'Negatif': 0, 'Netral': 1, 'Positif': 2})
    res_df['emotion_label'] = res_df['gemini_emotion'].map(EMO_LABEL_MAP)
    res_df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
    print(f"\n✅ Selesai! {len(res_df):,} data Gold Standard tersimpan ke: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
