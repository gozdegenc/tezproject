"""Kategori kodlaması: özet, insan doğrulama örneklemi ve kodlayıcılar arası uyum.

Girdi:  data/coding/llm_draft_categories.csv  (suggestion_id, task_id, draft_category, coder)
        01_gorevler/tasks_v1.json            (taksonomiler)
        data/embeddings/<model>/<görev>.npz   (tam boyutlu vektörler, varsa)

Kullanım:
  python 05_analiz_kodu/kodlama.py ozet    -> data/coding/category_summary.csv, category_distribution.csv
  python 05_analiz_kodu/kodlama.py ornek   -> data/coding/insan_kodlama_ornegi.xlsx (görev başına 40 öneri, taslak kod gizli)
  python 05_analiz_kodu/kodlama.py uyum    -> data/coding/uyum_raporu.csv, uyumsuzluklar.csv (doldurulmuş Excel'den)

Taslak kodlar gizli tutulur: insan kodlayıcı Excel'de yalnızca öneri metnini ve taksonomiyi görür.
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CLEANED, EMB, ROOT, load_tasks

COD = ROOT / "data" / "coding"
DRAFT = COD / "llm_draft_categories.csv"
SAMPLE_XLSX = COD / "insan_kodlama_ornegi.xlsx"
N_PER_TASK, SEED = 40, 2026
# 05.12.2026: kodlama yükü nedeniyle T3–T8 örneklemi 20'ye indirildi (aynı rastgele sıranın ilk 20'si).
N_FINAL = {"T1_gida": 40, "T2_paket": 40}  # diğer görevler: 20
MODELS = ["e5", "qwen3", "trmteb"]
OTHER = "DIGER"


def taxonomies():
    return {t["task_id"]: t for t in load_tasks()["tasks"]}


def summary():
    d = pd.read_csv(DRAFT)
    d = d[d.suggestion_id.isin(pd.read_csv(CLEANED / "suggestions_cleaned.csv").suggestion_id)]  # güncel temiz havuz
    dist = d.groupby(["task_id", "draft_category"]).size().rename("n").reset_index()
    dist["share"] = dist["n"] / dist.groupby("task_id")["n"].transform("sum")
    dist.to_csv(COD / "category_distribution.csv", index=False)
    rows = []
    for tid, g in d.groupby("task_id", sort=False):
        vc = g["draft_category"].value_counts()
        tax = vc.drop(OTHER, errors="ignore")
        r = {"task_id": tid, "n": len(g), "n_taxonomy_categories": len(taxonomies()[tid]["taxonomy"]),
             "n_categories_used": int((tax > 0).sum()), "n_categories_ge10": int((tax >= 10).sum()),
             "largest_category": tax.idxmax(), "largest_share": tax.max() / len(g),
             "other_share": vc.get(OTHER, 0) / len(g)}
        # tam boyutlu embedding uzayında kategori içi / kategoriler arası uzaklık (DIGER hariç)
        for mk in MODELS:
            fp = EMB / mk / f"{tid}.npz"
            if not fp.exists():
                continue
            z = np.load(fp, allow_pickle=True)
            inpool = np.isin(z["ids"], g.suggestion_id.values)  # vektörler önceki havuzdan; yalnızca güncel öneriler
            lab = np.full(len(z["ids"]), OTHER, dtype=object)
            lab[inpool] = g.set_index("suggestion_id").loc[z["ids"][inpool], "draft_category"].values
            keep = (lab != OTHER) & inpool
            D = 1 - z["S"][np.ix_(keep, keep)]; lab = lab[keep]
            iu = np.triu_indices(len(lab), 1); same = (lab[:, None] == lab[None, :])[iu]
            w, b = D[iu][same].mean(), D[iu][~same].mean()
            from sklearn.metrics import silhouette_score
            r[f"{mk}_within"] = w; r[f"{mk}_between"] = b; r[f"{mk}_ratio"] = b / w
            r[f"{mk}_silhouette"] = silhouette_score(D, lab, metric="precomputed")
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(COD / "category_summary.csv", index=False)
    print(out.round(3).to_string(index=False))


def sample():
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.styles import Font, Alignment
    if SAMPLE_XLSX.exists():
        sys.exit(f"{SAMPLE_XLSX} zaten var; insan kodlarının üzerine yazılmaması için durduruldu.")
    d = pd.read_csv(DRAFT).merge(pd.read_csv(CLEANED / "suggestions_cleaned.csv")[["suggestion_id", "text_clean"]])
    tx = taxonomies()
    wb = Workbook(); ws0 = wb.active; ws0.title = "Talimat"
    for line in ["Her öneriyi, görevin taksonomisindeki TEK bir kategoriye kodlayın (C sütunu, açılır liste).",
                 "Belirleyici olan, önerinin asıl işi yapan mekanizmasıdır (ne değişiyor?), kullanılan araç değil.",
                 "Hiçbir kategoriye uymuyorsa DIGER seçin. Emin olmadığınız önerileri D sütununa not edin.",
                 "Kategori tanımları her görev sayfasının sağında yer alır."]:
        ws0.append([line])
    ws0.column_dimensions["A"].width = 110
    for tid, g in d.groupby("task_id", sort=False):
        s = g.sample(n=min(N_PER_TASK, len(g)), random_state=SEED).head(N_FINAL.get(tid, 20))
        ws = wb.create_sheet(tx[tid]["short_id"])
        ws.append(["suggestion_id", "oneri", "kod", "not"]); [setattr(c, "font", Font(bold=True)) for c in ws[1]]
        for r in s.itertuples():
            ws.append([r.suggestion_id, r.text_clean, None, None])
        codes = list(tx[tid]["taxonomy"]) + [OTHER]
        dv = DataValidation(type="list", formula1='"' + ",".join(codes) + '"', allow_blank=True)
        ws.add_data_validation(dv); dv.add(f"C2:C{len(s) + 1}")
        ws["F1"] = tx[tid]["title"]; ws["F1"].font = Font(bold=True)
        for i, (k, v) in enumerate(list(tx[tid]["taxonomy"].items()) + [(OTHER, "Taksonomideki hiçbir kategoriye uymuyor")], start=2):
            ws[f"F{i}"] = k; ws[f"G{i}"] = v
        ws.column_dimensions["A"].width = 26; ws.column_dimensions["B"].width = 90
        ws.column_dimensions["C"].width = 16; ws.column_dimensions["D"].width = 25; ws.column_dimensions["G"].width = 70
        for row in ws.iter_rows(min_row=2, max_col=2):
            row[1].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(SAMPLE_XLSX)
    print(f"{SAMPLE_XLSX} yazıldı ({N_PER_TASK} öneri × {d.task_id.nunique()} görev).")


def agreement():
    from sklearn.metrics import cohen_kappa_score
    d = pd.read_csv(DRAFT)
    tx = taxonomies(); short = {v["short_id"]: k for k, v in tx.items()}
    h = pd.concat([pd.read_excel(SAMPLE_XLSX, sheet_name=s, usecols="A:D").assign(task_id=t) for s, t in short.items()])
    h = h.dropna(subset=["kod"]).merge(d[["suggestion_id", "draft_category"]], on="suggestion_id")
    rows = []
    # Birleşik satırlarda kategori kodları göreve özgü olduğundan etiketler görev önekiyle birleştirilir.
    h["k_h"], h["k_d"] = h.task_id + ":" + h.kod, h.task_id + ":" + h.draft_category
    groups = list(h.groupby("task_id", sort=False)) + [
        ("T1–T2 (karar kuralları öncesi)", h[h.task_id.isin(["T1_gida", "T2_paket"])]),
        ("T3–T8 (karar kuralları sonrası)", h[~h.task_id.isin(["T1_gida", "T2_paket"])]),
        ("Önerilen görevler (T1, T2, T4, T8)", h[h.task_id.isin(["T1_gida", "T2_paket", "T4_bekleme", "T8_gurultu"])]),
        ("TUMU", h)]
    for tid, g in groups:
        rows.append({"task_id": tid, "n": len(g), "percent_agreement": (g.kod == g.draft_category).mean(),
                     "cohen_kappa": cohen_kappa_score(g.k_h, g.k_d)})
    out = pd.DataFrame(rows)
    out.to_csv(COD / "uyum_raporu.csv", index=False)
    h[h.kod != h.draft_category].to_csv(COD / "uyumsuzluklar.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    {"ozet": summary, "ornek": sample, "uyum": agreement}[sys.argv[1]]()
