"""Homojen ve çeşitli öneri setlerinin seçimi (ön test için).

Her görev için 3'lü bir homojen set ve 3'lü bir çeşitli set seçer, alternatif set çiftlerini de saklar.
Bütün uzaklıklar tam boyutlu embedding vektörleri üzerinden hesaplanan cosine uzaklığıdır.

Yöntem:
  1. Aday üçlüler. Her sette üç LLM ailesinden (ChatGPT, Claude, Gemini) birer öneri olur; aileye göre
     yazım stili farkı iki koşulda aynı kalır. Görevdeki tüm aile-dengeli üçlüler taranır.
  2. Ortak uzaklık: üç modelin (E5, Qwen3, BERTurk) uzaklık matrisleri görev içinde z-standardize edilip
     ortalaması alınır. Eşikler bu ortak uzaklığın görev içi yüzdelikleridir.
       Homojen: her çift en yakın %15'lik dilimde, hiçbir çift en yakın %3'lük dilimde değil
                (aynı fikrin farklı yazılışlarını dışlar), üç öneri aynı kategoriden.
       Çeşitli: her çift en uzak %20'lik dilimde (en kısa çift uzaklığı büyütülür; iki yakın + bir uzak
                öneriden oluşan setler elenir), üç öneri üç farklı kategoriden (DIGER hariç).
  3. Model tutarlılığı: her aday setin ortalama çift uzaklığı (MPD) her modelde, o görevdeki bütün
     aile-dengeli üçlülerin MPD dağılımındaki yüzdeliğine çevrilir. Homojen setler birincil (E5) ve ikinci
     bağımsız modelde (Qwen3) %10'luk dilimin altında, çeşitli setler %90'lık dilimin üstünde olmalı.
  4. Denge (sert koşul): homojen ve çeşitli set ortalamaları arasındaki standartlaştırılmış fark (farkın,
     özelliğin görev içi standart sapmasına oranı) her yan özellikte |SMD| <= 0.30. Özellikler: kelime sayısı,
     okunabilirlik (Ateşman), LLM puanları (ilgililik, kalite, uygulanabilirlik, somutluk, ton).
  5. Bir çiftin iki seti arasında da aynı fikrin yazılışı bulunamaz (çapraz çiftler %3 sınırının üstünde).
  6. Seçim: dengeli, tutarlı ve örtüşmesiz çiftler içinden merkezilik farkı en küçük olan (eşitlikte ortak
     uzaklıktaki kontrastı en büyük olan) çift seçilir. Kullanılan öneriler çıkarılarak alternatif çiftler
     aynı kuralla seçilir.

Yalnızca raporlanan iki özellik:
  - Görev metnine embedding benzerliği: görev metni öneri uzayının merkezine yakındır; çeşitli setler tanım
    gereği merkezden uzak öneriler içerir. Eşitlemek çeşitli setleri merkeze çeker, manipülasyonu zayıflatır.
    Görevle ilgililik LLM puanıyla dengelenir.
  - Merkezilik (sıra dışılık): önerinin görevdeki diğer önerilere ortalama ortak uzaklığı. Çeşitli setler
    uzayın kenarından öneri içerdiği için aday havuzlarında homojen setlerden medyanda 1.4–1.8 SD daha sıra
    dışıdır; |SMD| <= 0.30 ile dengelenemez. Bu yüzden sert koşul değil, seçim ölçütüdür (adım 6).

Kullanım: python 05_analiz_kodu/setler.py [--n_alt 4]
Çıktılar: outputs/setler/setler.csv (seçilen + alternatif setler, öneri düzeyinde)
          outputs/setler/set_olcumleri.csv (set düzeyinde ölçümler)
          outputs/setler/denge.csv (homojen–çeşitli SMD'leri)
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CLEANED, OUT, ROOT
from fizibilite import load_D, zstd, MODELS

TASKS = ["T1_gida", "T2_paket", "T4_bekleme", "T8_gurultu"]
FAMILIES = ["ChatGPT", "Claude", "Gemini"]
OTHER = "DIGER"
FLOOR, HOM_MAX, DIV_MIN = 3, 15, 80          # ortak uzaklık yüzdelikleri
PCT_HOM, PCT_DIV = 10, 90                     # model tutarlılığı eşikleri
SMD_MAX = 0.30
TOP = {"homojen": 20000, "cesitli": 20000}    # eşleştirmeye giren en iyi aday sayısı (pratikte tümü)
FEATURES = ["kelime", "atesman", "ilgililik_ort", "kalite_ort", "uygulanabilirlik_ort", "somutluk_ort", "ton_ort"]
CENTRALITY = "merkezilik"
REPORT_ONLY = ["gorev_benzerligi", CENTRALITY]


def load_pool(tid):
    df = pd.read_csv(CLEANED / "suggestions_cleaned.csv")
    df = df[df.task_id == tid].merge(pd.read_csv(ROOT / "data/coding/llm_draft_categories.csv")[["suggestion_id", "draft_category"]])
    f = pd.read_csv(ROOT / "data/features/oneri_ozellikleri.csv")
    sims = [c for c in f.columns if c.startswith("gorev_benzerligi_")]
    f["gorev_benzerligi"] = f.groupby("task_id")[sims].transform(lambda s: (s - s.mean()) / s.std()).mean(axis=1)
    return df.merge(f[["suggestion_id"] + FEATURES + ["gorev_benzerligi"]], on="suggestion_id").reset_index(drop=True)


def triple_stats(D, fam):
    A, B, C = fam
    ab, ac, bc = D[np.ix_(A, B)][:, :, None], D[np.ix_(A, C)][:, None, :], D[np.ix_(B, C)][None, :, :]
    ab, ac, bc = np.broadcast_arrays(ab, ac, bc)
    return (ab + ac + bc) / 3, np.minimum(np.minimum(ab, ac), bc), np.maximum(np.maximum(ab, ac), bc)


def percentile_of(values, sorted_ref):
    """sorted_ref: önceden sıralanmış referans dağılım (bir kez sıralanır)."""
    return np.searchsorted(sorted_ref, values, side="right") / len(sorted_ref) * 100


def candidates(g, Dm, Dc):
    fam = [np.where(g.provider.values == f)[0] for f in FAMILIES]
    mpd_c, mn_c, mx_c = triple_stats(Dc, fam)
    v = Dc[np.triu_indices(len(Dc), 1)]
    floor, hmax, dmin = (np.percentile(v, p) for p in (FLOOR, HOM_MAX, DIV_MIN))
    cat = np.asarray(g.draft_category, dtype=object)
    ca, cb, cc = cat[fam[0]][:, None, None], cat[fam[1]][None, :, None], cat[fam[2]][None, None, :]
    same = (ca == cb) & (cb == cc) & (ca != OTHER)
    distinct = (ca != cb) & (ca != cc) & (cb != cc) & (ca != OTHER) & (cb != OTHER) & (cc != OTHER)
    model_mpd = {m: triple_stats(D, fam) for m, D in Dm.items()}
    sorted_ref = {m: np.sort(s[0].ravel()) for m, s in model_mpd.items()}
    out = {}
    for typ, mask, key in (("homojen", (mx_c <= hmax) & (mn_c >= floor) & same, mpd_c),
                           ("cesitli", (mn_c >= dmin) & distinct, -mn_c)):
        idx = np.argwhere(mask)
        idx = idx[np.argsort(key[tuple(idx.T)])][:TOP[typ]]
        rows = []
        for i, j, k in idx:
            members = [fam[0][i], fam[1][j], fam[2][k]]
            r = {"members": members, "ortak_mpd": mpd_c[i, j, k], "ortak_min": mn_c[i, j, k], "ortak_max": mx_c[i, j, k],
                 "kategori_sayisi": len(set(cat[members])), "kategoriler": " / ".join(cat[members])}
            for m, (mp, mn, mx) in model_mpd.items():
                r[f"{m}_mpd"], r[f"{m}_min"], r[f"{m}_max"] = mp[i, j, k], mn[i, j, k], mx[i, j, k]
                r[f"{m}_yuzdelik"] = percentile_of(mp[i, j, k], sorted_ref[m])
            for f in FEATURES + REPORT_ONLY:
                r[f] = g[f].values[members].mean()
            rows.append(r)
        c = pd.DataFrame(rows)
        if typ == "homojen":
            c["tutarli"] = (c.e5_yuzdelik <= PCT_HOM) & (c.qwen3_yuzdelik <= PCT_HOM)
        else:
            c["tutarli"] = (c.e5_yuzdelik >= PCT_DIV) & (c.qwen3_yuzdelik >= PCT_DIV)
        out[typ] = c
    return out


def choose_pairs(c, sd, sd_c, n_pairs, Dc, floor):
    H, Dv = c["homojen"][c["homojen"].tutarli].reset_index(drop=True), c["cesitli"][c["cesitli"].tutarli].reset_index(drop=True)
    fh, fd = H[FEATURES].values, Dv[FEATURES].values
    smd = np.abs(fh[:, None, :] - fd[None, :, :]) / sd[None, None, :]
    worst = smd.max(axis=2)
    contrast = Dv.ortak_mpd.values[None, :] - H.ortak_mpd.values[:, None]
    cgap = (Dv[CENTRALITY].values[None, :] - H[CENTRALITY].values[:, None]) / sd_c
    hm, dm = np.array(H.members.tolist()), np.array(Dv.members.tolist())
    ii, jj = np.where(worst <= SMD_MAX)                      # yalnızca dengeli çiftler
    # aynı fikrin yazılışları bir çiftin iki setine birden giremez (katılımcı iki seti de görür)
    cross = Dc[hm[ii][:, :, None], dm[jj][:, None, :]].min(axis=(1, 2))
    keep = cross >= floor
    ii, jj = ii[keep], jj[keep]
    order = np.lexsort((-contrast[ii, jj], np.abs(cgap[ii, jj])))   # önce en küçük merkezilik farkı
    used, pairs = set(), []
    for o in order:
        i, j = ii[o], jj[o]
        mem = set(hm[i]) | set(dm[j])
        if len(mem) < 6 or mem & used:
            continue
        pairs.append((H.iloc[i], Dv.iloc[j], smd[i, j], worst[i, j], contrast[i, j], cgap[i, j])); used |= mem
        if len(pairs) == n_pairs:
            break
    return pairs, len(H), len(Dv)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n_alt", type=int, default=4); a = ap.parse_args()
    od = OUT / "setler"; od.mkdir(parents=True, exist_ok=True)
    item_rows, set_rows, bal_rows = [], [], []
    for tid in TASKS:
        g = load_pool(tid); ids = g.suggestion_id.values
        Dm = {m: load_D(m, tid, ids) for m in MODELS}
        Dc = np.mean([zstd(D) for D in Dm.values()], axis=0)
        g[CENTRALITY] = Dc.sum(1) / (len(Dc) - 1)
        c = candidates(g, Dm, Dc)
        floor = np.percentile(Dc[np.triu_indices(len(Dc), 1)], FLOOR)
        pairs, nh, nd = choose_pairs(c, g[FEATURES].std().values, g[CENTRALITY].std(), 1 + a.n_alt, Dc, floor)
        print(f"{tid}: tutarlı aday homojen={nh} çeşitli={nd}; dengeli ve örtüşmesiz çift={len(pairs)}")
        for p_no, (h, d, smd, worst, contrast, cg) in enumerate(pairs):
            label = "secilen" if p_no == 0 else f"alternatif_{p_no}"
            for typ, s in (("homojen", h), ("cesitli", d)):
                set_id = f"{tid}_{label}_{typ}"
                set_rows.append({"task_id": tid, "set_id": set_id, "durum": label, "set_type": typ,
                                 **{k: v for k, v in s.items() if k not in ("members", "tutarli")},
                                 "cift_kontrast_ortak": contrast, "cift_max_abs_smd": worst, "cift_merkezilik_smd": cg})
                for m in s["members"]:
                    item_rows.append({"task_id": tid, "set_id": set_id, "durum": label, "set_type": typ,
                                      "suggestion_id": ids[m], "provider": g.provider[m], "draft_category": g.draft_category[m],
                                      "text": g.text_clean[m], **{f: g[f][m] for f in FEATURES + REPORT_ONLY}})
            gb = (h["gorev_benzerligi"] - d["gorev_benzerligi"]) / g["gorev_benzerligi"].std()
            bal_rows.append({"task_id": tid, "durum": label, **dict(zip(FEATURES, smd)), "max_abs_smd": worst,
                             "merkezilik_smd_rapor": cg, "gorev_benzerligi_smd_rapor": gb})
    pd.DataFrame(item_rows).to_csv(od / "setler.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(set_rows).to_csv(od / "set_olcumleri.csv", index=False)
    pd.DataFrame(bal_rows).to_csv(od / "denge.csv", index=False)


if __name__ == "__main__":
    main()
