"""Öneri düzeyinde yan özellikler: otomatik ölçümler ve üç LLM ailesinin 1–7 puanları.

Set seçiminde homojen ve çeşitli setlerin çeşitlilik dışındaki özelliklerde dengelenmesi için kullanılır.
Kapsam: ana deney için önerilen dört görev (TASKS).

Kullanım:
  python 05_analiz_kodu/puanlama.py hazirla   -> 07_puanlama/promptlar/*.txt (modellere yapıştırılacak) + anahtar
  python 05_analiz_kodu/puanlama.py oku       -> 07_puanlama/cevaplar/<Aile>/*.txt dosyalarını okur
                                                 -> data/features/llm_puanlari.csv (uzun biçim)
  python 05_analiz_kodu/puanlama.py otomatik  -> data/features/otomatik_ozellikler.csv
  python 05_analiz_kodu/puanlama.py birlestir -> data/features/oneri_ozellikleri.csv (öneri başına tek satır)

Puanlanan boyutlar (1–7): ilgililik, kalite, uygulanabilirlik, somutluk, ton.
Öneriler her promptta sabit tohumla karıştırılır; model hangi ailenin yazdığını görmez.
"""
import os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CLEANED, EMB, ROOT, load_tasks

TASKS = ["T1_gida", "T2_paket", "T4_bekleme", "T8_gurultu"]
DIMS = ["ilgililik", "kalite", "uygulanabilirlik", "somutluk", "ton"]
FAMILIES = ["ChatGPT", "Claude", "Gemini"]
BASE = ROOT / "07_puanlama"
FEAT = ROOT / "data" / "features"
PARTS, SEED = 2, 2026

RUBRIC = """Aşağıda bir problem ve bu problem için yazılmış çözüm önerileri var. Her öneriyi beş boyutta 1–7 arasında puanla.

1. ilgililik: Öneri bu problemi ne kadar doğrudan hedefliyor? (1 = problemle ilgisiz, 7 = doğrudan problemi hedefliyor)
2. kalite: Uygulanırsa problemi azaltmada ne kadar etkili olur? (1 = hiç etkili olmaz, 7 = çok etkili olur)
3. uygulanabilirlik: Gerçekleştirmek ne kadar kolay? Maliyet, teknoloji ve çaba açısından düşün. (1 = gerçekleştirmesi çok zor, 7 = kolayca uygulanabilir)
4. somutluk: Ne yapılacağı ne kadar somut ve ayrıntılı tarif edilmiş? (1 = genel ve soyut, 7 = somut ve ayrıntılı)
5. ton: Önerinin duygusal tonu nasıl? (1 = olumsuz, uyarıcı veya cezalandırıcı; 4 = nötr; 7 = olumlu, teşvik edici)

Kurallar:
- Her öneriyi diğerlerinden bağımsız puanla. Önerilerin sırası rastgeledir.
- Her öneri için tek satır yaz: kod;ilgililik;kalite;uygulanabilirlik;somutluk;ton
- Örnek satır: T1-007;6;5;4;5;4
- Başka hiçbir açıklama yazma. Listedeki bütün önerileri puanla.
"""


def pool():
    df = pd.read_csv(CLEANED / "suggestions_cleaned.csv")
    return df[df.task_id.isin(TASKS)].reset_index(drop=True)


def key_path():
    return BASE / "anahtar.csv"


def prepare():
    df = pool(); tasks = {t["task_id"]: t for t in load_tasks()["tasks"]}
    (BASE / "promptlar").mkdir(parents=True, exist_ok=True)
    for f in FAMILIES:
        (BASE / "cevaplar" / f).mkdir(parents=True, exist_ok=True)
    keys = []
    for tid in TASKS:
        g = df[df.task_id == tid].sample(frac=1, random_state=SEED).reset_index(drop=True)
        short = tasks[tid]["short_id"]
        g["kod"] = [f"{short}-{i:03d}" for i in range(1, len(g) + 1)]
        g["parca"] = np.arange(len(g)) * PARTS // len(g) + 1   # sırayla iki eşit parça
        keys.append(g[["kod", "suggestion_id", "task_id", "parca"]])
        for p in range(1, PARTS + 1):
            gp = g[g.parca == p]
            txt = (RUBRIC + f"\nProblem: {tasks[tid]['participant_text']}\n\nÖneriler ({len(gp)} adet):\n" +
                   "\n".join(f"{r.kod}: {r.text_clean}" for r in gp.itertuples()) + "\n")
            (BASE / "promptlar" / f"{tid}_parca{p}.txt").write_text(txt, encoding="utf-8")
            for f in FAMILIES:
                fp = BASE / "cevaplar" / f / f"{tid}_parca{p}.txt"
                if not fp.exists():
                    fp.write_text("", encoding="utf-8")
    pd.concat(keys).to_csv(key_path(), index=False)
    print(f"{len(TASKS) * PARTS} prompt yazıldı: {BASE / 'promptlar'}")


LINE = re.compile(r"(T\d-\d{3})\s*[;,|]\s*([1-7])\s*[;,|]\s*([1-7])\s*[;,|]\s*([1-7])\s*[;,|]\s*([1-7])\s*[;,|]\s*([1-7])")


def read():
    key = pd.read_csv(key_path()); rows, report = [], []
    for f in FAMILIES:
        for fp in sorted((BASE / "cevaplar" / f).glob("*.txt")):
            got = {}
            for m in LINE.finditer(fp.read_text(encoding="utf-8")):
                got[m.group(1)] = [int(x) for x in m.groups()[1:]]
            tid, part = fp.stem.split("_parca")
            expected = set(key[(key.task_id == tid) & (key.parca == int(part))].kod)
            report.append({"aile": f, "dosya": fp.name, "beklenen": len(expected), "okunan": len(set(got) & expected),
                           "eksik": len(expected - set(got)), "fazla": len(set(got) - expected)})
            for k, v in got.items():
                if k in expected:
                    rows.append({"kod": k, "aile": f, **dict(zip(DIMS, v))})
    rep = pd.DataFrame(report); print(rep.to_string(index=False))
    FEAT.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows).merge(key[["kod", "suggestion_id", "task_id"]])
    out.to_csv(FEAT / "llm_puanlari.csv", index=False)
    print(f"{len(out)} puan satırı -> {FEAT / 'llm_puanlari.csv'}")


VOWELS = re.compile(r"[aeıioöuüâîûAEIİOÖUÜÂÎÛ]")


def atesman(text):
    """Ateşman (1997) Türkçe okunabilirlik: 198.825 − 40.175·(hece/kelime) − 2.610·(kelime/cümle). Yüksek = kolay."""
    words = re.findall(r"\w+", text)
    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    syll = sum(max(1, len(VOWELS.findall(w))) for w in words)
    return 198.825 - 40.175 * syll / len(words) - 2.610 * len(words) / sentences


def automatic():
    """Uzunluk, okunabilirlik, aile ve görev metnine embedding benzerliği (tam boyutlu, üç model)."""
    from embed_analyze import MODELS, REVISIONS, embed
    df = pool(); tasks = {t["task_id"]: t for t in load_tasks()["tasks"]}
    out = df[["suggestion_id", "task_id", "provider", "text_clean"]].copy()
    out["kelime"] = df.text_clean.str.split().str.len()
    out["karakter"] = df.text_clean.str.len()
    out["atesman"] = df.text_clean.map(atesman)
    for mk in ["e5", "qwen3", "trmteb"]:
        T = embed(mk, [tasks[t]["participant_text"] for t in TASKS])       # görev metni vektörleri (aynı önek, aynı sürüm)
        sims = []
        for tid, tv in zip(TASKS, T):
            z = np.load(EMB / mk / f"{tid}.npz", allow_pickle=True)
            pos = {s: i for i, s in enumerate(z["ids"])}
            g = df[df.task_id == tid]
            sims.append(pd.Series(z["E"][[pos[s] for s in g.suggestion_id]] @ tv, index=g.index))
        out[f"gorev_benzerligi_{mk}"] = pd.concat(sims)
    FEAT.mkdir(parents=True, exist_ok=True)
    out.drop(columns="text_clean").to_csv(FEAT / "otomatik_ozellikler.csv", index=False)
    print(out.groupby("provider")[["kelime", "atesman", "gorev_benzerligi_e5"]].mean().round(2))


def merge():
    a = pd.read_csv(FEAT / "otomatik_ozellikler.csv")
    p = pd.read_csv(FEAT / "llm_puanlari.csv")
    wide = p.pivot_table(index="suggestion_id", columns="aile", values=DIMS)
    wide.columns = [f"{d}_{f}" for d, f in wide.columns]
    mean = p.groupby("suggestion_id")[DIMS].mean().add_suffix("_ort")
    out = a.merge(mean, left_on="suggestion_id", right_index=True, how="left").merge(
        wide, left_on="suggestion_id", right_index=True, how="left")
    out.to_csv(FEAT / "oneri_ozellikleri.csv", index=False)
    print(f"{len(out)} öneri, eksik LLM puanı: {out[[d + '_ort' for d in DIMS]].isna().any(axis=1).sum()}")


HUMAN_XLSX = BASE / "insan_puanlama_ornegi.xlsx"
N_HUMAN = 10


def human_sample():
    """Görev başına 10 öneri; LLM puanları gizli. 1–7 açılır liste."""
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.styles import Font, Alignment
    if HUMAN_XLSX.exists():
        sys.exit(f"{HUMAN_XLSX} zaten var; üzerine yazılmadı.")
    df = pool(); tasks = {t["task_id"]: t for t in load_tasks()["tasks"]}
    wb = Workbook(); ws0 = wb.active; ws0.title = "Talimat"
    for line in RUBRIC.split("\n")[:8] + ["", "Her öneriyi beş boyutta 1–7 arasında puanlayın (açılır liste). Görev metni her sayfanın başında."]:
        ws0.append([line])
    ws0.column_dimensions["A"].width = 120
    for tid in TASKS:
        s = df[df.task_id == tid].sample(n=N_HUMAN, random_state=SEED + 1)
        ws = wb.create_sheet(tasks[tid]["short_id"])
        ws.append([f"Problem: {tasks[tid]['participant_text']}"]); ws.merge_cells("A1:G1")
        ws["A1"].alignment = Alignment(wrap_text=True); ws.row_dimensions[1].height = 45
        ws.append(["suggestion_id", "oneri", *DIMS]); [setattr(c, "font", Font(bold=True)) for c in ws[2]]
        for r in s.itertuples():
            ws.append([r.suggestion_id, r.text_clean] + [None] * len(DIMS))
        dv = DataValidation(type="list", formula1='"1,2,3,4,5,6,7"', allow_blank=True)
        ws.add_data_validation(dv); dv.add(f"C3:G{N_HUMAN + 2}")
        ws.column_dimensions["A"].width = 24; ws.column_dimensions["B"].width = 85
        for col in "CDEFG":
            ws.column_dimensions[col].width = 15
        for row in ws.iter_rows(min_row=3, max_col=2):
            row[1].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(HUMAN_XLSX)
    print(f"{HUMAN_XLSX} yazıldı ({N_HUMAN} öneri × {len(TASKS)} görev).")


def human_agreement():
    """İnsan puanı ile üç LLM ailesinin ortalaması: Spearman ve ortalama mutlak fark (boyut başına)."""
    from scipy.stats import spearmanr
    tasks = {t["task_id"]: t for t in load_tasks()["tasks"]}
    h = pd.concat([pd.read_excel(HUMAN_XLSX, sheet_name=tasks[t]["short_id"], header=1) for t in TASKS])
    f = pd.read_csv(FEAT / "oneri_ozellikleri.csv")
    m = h.merge(f[["suggestion_id"] + [d + "_ort" for d in DIMS]], on="suggestion_id")
    rows = []
    for d in DIMS:
        x = m[[d, d + "_ort"]].dropna()
        rows.append({"boyut": d, "n": len(x), "spearman": spearmanr(x[d], x[d + "_ort"])[0],
                     "ort_mutlak_fark": (x[d] - x[d + "_ort"]).abs().mean(),
                     "insan_ort": x[d].mean(), "llm_ort": x[d + "_ort"].mean()})
    out = pd.DataFrame(rows); out.to_csv(FEAT / "insan_llm_uyumu.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    {"hazirla": prepare, "oku": read, "otomatik": automatic, "birlestir": merge,
     "insan_ornek": human_sample, "insan_uyum": human_agreement}[sys.argv[1]]()
