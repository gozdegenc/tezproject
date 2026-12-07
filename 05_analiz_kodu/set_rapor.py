"""Seçilen setlerin raporu: model uyuşmazlıkları, en yakın komşu yanlılık kontrolü ve karşılaştırma tablosu.

Girdi: outputs/setler/setler.csv, set_olcumleri.csv, denge.csv (setler.py çıktıları)

1. Model uyuşmazlığı: Her setin ortalama çift uzaklığının (MPD) her modeldeki yüzdeliği. Homojen bir set bir
   modelde %10'luk dilimin, çeşitli bir set %90'lık dilimin dışına düşüyorsa uyuşmazlık sayılır; o modelde
   hangi öneri çiftinin seti farklılaştırdığı (görev içi z-uzaklık) raporlanır.
2. En yakın komşu (EYK) yanlılığı: Yaratıcı sabitlenme ileride "katılımcı fikrinin örnek setteki en yakın öneriye
   uzaklığı" ile ölçülecek. Çeşitli setler uzayın daha geniş bir bölümünü kapsadığı için, herhangi bir fikir
   çeşitli sete geometrik olarak daha yakın çıkabilir. Bunu şimdiden görmek için setlerin dışında kalan havuz
   önerileri referans fikir olarak alınır; her referansın homojen ve çeşitli sete EYK uzaklığı ve ortalama
   uzaklığı karşılaştırılır (eşleştirilmiş fark, Cohen's dz, çeşitli sete daha yakın olan referans oranı).
3. Karşılaştırma tablosu: outputs/setler/karsilastirma_tablosu.md

Kullanım: python 05_analiz_kodu/set_rapor.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CLEANED, OUT, load_tasks
from fizibilite import load_D, MODELS
from setler import FEATURES, REPORT_ONLY, PCT_HOM, PCT_DIV

OD = OUT / "setler"
LABEL = {"e5": "E5", "qwen3": "Qwen3", "trmteb": "BERTurk"}
FEAT_TR = {"kelime": "Kelime", "atesman": "Okunabilirlik (Ateşman)", "ilgililik_ort": "İlgililik",
           "kalite_ort": "Kalite", "uygulanabilirlik_ort": "Uygulanabilirlik", "somutluk_ort": "Somutluk",
           "ton_ort": "Duygusal ton", "merkezilik": "Merkezilik / sıra dışılık (rapor)", "gorev_benzerligi": "Görev metnine benzerlik (rapor)"}


def zdist(D):
    iu = np.triu_indices(len(D), 1)
    return (D - D[iu].mean()) / D[iu].std()


def main():
    items = pd.read_csv(OD / "setler.csv"); sets = pd.read_csv(OD / "set_olcumleri.csv"); bal = pd.read_csv(OD / "denge.csv")
    pool = pd.read_csv(CLEANED / "suggestions_cleaned.csv")
    mis_rows, nn_rows = [], []
    for tid, gi in items.groupby("task_id", sort=False):
        ids = pool[pool.task_id == tid].suggestion_id.values; pos = {s: i for i, s in enumerate(ids)}
        Dm = {m: load_D(m, tid, ids) for m in MODELS}
        for label, gp in gi.groupby("durum", sort=False):
            mem = {t: [pos[s] for s in gp[gp.set_type == t].suggestion_id] for t in ("homojen", "cesitli")}
            refs = np.setdiff1d(np.arange(len(ids)), mem["homojen"] + mem["cesitli"])
            for m, D in Dm.items():
                # 1. uyuşmazlık
                for t in ("homojen", "cesitli"):
                    srow = sets[(sets.task_id == tid) & (sets.durum == label) & (sets.set_type == t)].iloc[0]
                    pct = srow[f"{m}_yuzdelik"]
                    bad = pct > PCT_HOM if t == "homojen" else pct < PCT_DIV
                    if bad:
                        Z = zdist(D); s = mem[t]; texts = gp[gp.set_type == t].text.tolist()
                        pairs = [(Z[s[a], s[b]], a, b) for a in range(3) for b in range(a + 1, 3)]
                        zz, a, b = (max if t == "homojen" else min)(pairs)
                        mis_rows.append({"task_id": tid, "durum": label, "set_type": t, "model": LABEL[m], "yuzdelik": pct,
                                         "belirleyici_cift_z": zz, "oneri_a": texts[a], "oneri_b": texts[b],
                                         "cift_z_hepsi": "; ".join(f"{p[0]:.2f}" for p in pairs)})
                # 2. EYK yanlılığı
                nnH, nnD = D[np.ix_(refs, mem["homojen"])].min(1), D[np.ix_(refs, mem["cesitli"])].min(1)
                mH, mD = D[np.ix_(refs, mem["homojen"])].mean(1), D[np.ix_(refs, mem["cesitli"])].mean(1)
                dnn, dm = nnH - nnD, mH - mD
                nn_rows.append({"task_id": tid, "durum": label, "model": LABEL[m], "n_referans": len(refs),
                                "eyk_homojen": nnH.mean(), "eyk_cesitli": nnD.mean(), "eyk_fark": dnn.mean(),
                                "eyk_dz": dnn.mean() / dnn.std(ddof=1), "cesitliye_daha_yakin_oran": (nnD < nnH).mean(),
                                "ortuzak_homojen": mH.mean(), "ortuzak_cesitli": mD.mean(), "ortuzak_fark": dm.mean(),
                                "ortuzak_dz": dm.mean() / dm.std(ddof=1)})
    mis, nn = pd.DataFrame(mis_rows), pd.DataFrame(nn_rows)
    mis.to_csv(OD / "model_uyusmazliklari.csv", index=False, encoding="utf-8-sig")
    nn.to_csv(OD / "eyk_yanlilik.csv", index=False)
    write_table(items, sets, bal, mis, nn)
    print(f"uyuşmazlık: {len(mis)} satır; EYK yanlılığı: {len(nn)} satır; tablo: {OD / 'karsilastirma_tablosu.md'}")


def write_table(items, sets, bal, mis, nn):
    tasks = {t["task_id"]: t for t in load_tasks()["tasks"]}
    L = ["# Seçilen öneri setleri: karşılaştırma tablosu", "",
         "Her görev için bir homojen ve bir çeşitli set (3'er öneri, üç LLM ailesinden birer öneri). "
         "Uzaklıklar tam boyutlu embedding vektörlerinden hesaplanan cosine uzaklığıdır. "
         "Yüzdelik: setin ortalama çift uzaklığının (MPD), görevdeki bütün aile-dengeli üçlülerin MPD dağılımındaki yeri. "
         "Alternatif setler `setler.csv` ve `set_olcumleri.csv` dosyalarında.", ""]
    sel = items[items.durum == "secilen"]
    for tid, g in sel.groupby("task_id", sort=False):
        t = tasks[tid]
        L += [f"## {t['short_id']} {t['title']}", ""]
        for typ, name in (("homojen", "Homojen set"), ("cesitli", "Çeşitli set")):
            L += [f"**{name}**", "", "| Aile | Kategori | Öneri |", "|---|---|---|"]
            L += [f"| {r.provider} | {r.draft_category} | {r.text} |" for r in g[g.set_type == typ].itertuples()]
            L += [""]
        s = sets[(sets.task_id == tid) & (sets.durum == "secilen")].set_index("set_type")
        L += ["| Ölçüm | Homojen | Çeşitli |", "|---|---|---|"]
        L += [f"| Kategori sayısı | {s.loc['homojen','kategori_sayisi']} | {s.loc['cesitli','kategori_sayisi']} |",
              f"| Kategori dağılımı | {s.loc['homojen','kategoriler']} | {s.loc['cesitli','kategoriler']} |"]
        for m in MODELS:
            for k, nm in (("mpd", "ort. çift uzaklığı"), ("min", "en kısa çift"), ("max", "en uzun çift")):
                L.append(f"| {LABEL[m]} {nm} | {s.loc['homojen', f'{m}_{k}']:.3f} | {s.loc['cesitli', f'{m}_{k}']:.3f} |")
            L.append(f"| {LABEL[m]} yüzdelik | {s.loc['homojen', f'{m}_yuzdelik']:.1f} | {s.loc['cesitli', f'{m}_yuzdelik']:.1f} |")
        b = bal[(bal.task_id == tid) & (bal.durum == "secilen")].iloc[0]
        for f in FEATURES + REPORT_ONLY:
            smd = b[f] if f in FEATURES else b[f"{f}_smd_rapor"]
            L.append(f"| {FEAT_TR[f]} (ort.) | {s.loc['homojen', f]:.2f} | {s.loc['cesitli', f]:.2f} (\\|SMD\\| = {abs(smd):.2f}) |")
        L += [""]
    L += ["## Model uyuşmazlıkları (seçilen setler)", ""]
    ms = mis[mis.durum == "secilen"] if len(mis) else mis
    if ms.empty:
        L += ["Seçilen setlerde uyuşmazlık yok.", ""]
    else:
        L += ["| Görev | Set | Model | Yüzdelik | Seti farklılaştıran çift (z) |", "|---|---|---|---|---|"]
        L += [f"| {r.task_id} | {r.set_type} | {r.model} | {r.yuzdelik:.1f} | {r.belirleyici_cift_z:.2f}: \"{r.oneri_a}\" – \"{r.oneri_b}\" |"
              for r in ms.itertuples()]
        L += [""]
    L += ["## En yakın komşu (EYK) yanlılık kontrolü (seçilen setler)", "",
          "Setlerin dışında kalan her havuz önerisinin homojen ve çeşitli sete en yakın komşu uzaklığı. "
          "Pozitif fark: referans fikirler çeşitli sete daha yakın.", "",
          "| Görev | Model | EYK homojen | EYK çeşitli | Fark (dz) | Çeşitliye daha yakın | Ort. uzaklık farkı (dz) |",
          "|---|---|---|---|---|---|---|"]
    for r in nn[nn.durum == "secilen"].itertuples():
        L.append(f"| {r.task_id} | {r.model} | {r.eyk_homojen:.3f} | {r.eyk_cesitli:.3f} | {r.eyk_fark:+.3f} ({r.eyk_dz:+.2f}) | "
                 f"%{100 * r.cesitliye_daha_yakin_oran:.0f} | {r.ortuzak_fark:+.3f} ({r.ortuzak_dz:+.2f}) |")
    (OD / "karsilastirma_tablosu.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
