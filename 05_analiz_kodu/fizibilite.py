"""Manipülasyon fizibilitesi: her görevde homojen ve çeşitli öneri setleri kurulabiliyor mu?

Soru (danışman ölçütü): Bir görevde (a) aynı bölgeden birbirine yakın öneriler, (b) farklı bölgelerden
birbirinden uzak öneriler seçilebiliyor mu, ve bu üç embedding modelinde tutarlı mı?

Yöntem (tüm uzaklıklar tam boyutlu cosine uzaklığı; 2B koordinat kullanılmaz):
  1. Her model için görev içi uzaklık matrisi D_m, güncel temiz havuz (R8 sonrası) üzerinden.
  2. Ortak uzaklık: her D_m üst üçgeninde z-standardize edilip üç modelin ortalaması alınır.
     Setler bu ortak uzaklıkla kurulur, böylece tek bir modele özgü olmazlar.
  3. Referans dağılım: 5000 rastgele K'lı set; ortalama çift uzaklığı (MPD) her model ve ortak uzaklık için.
  4. Homojen setler (örtüşmesiz, açgözlü): her adımda en sıkı K'lı set seçilir; ortak MPD rastgele setlerin
     %10'luk diliminin altındaysa kabul edilir, üyeleri havuzdan çıkar. Aynı fikrin farklı yazılışlarını dışlamak
     için setteki hiçbir çift, görev içi ortak uzaklığın en yakın %3'lük diliminde olamaz (--floor_pct).
     Eşik elle kontrol edildi: %1–2 dilimindeki çiftler aynı fikrin yazılışları, %3'ten itibaren farklı fikirler.
  5. Çeşitli setler (örtüşmesiz, açgözlü max-min): her üye farklı taksonomi kategorisinden (DIGER hariç);
     ortak MPD rastgele setlerin %90'lık diliminin üstündeyse kabul edilir.
  6. Her set her modelde ayrı sınanır: homojen set o modelde de p10 altında mı, çeşitli set p90 üstünde mi?
  7. Kontrast: (çeşitli setlerin medyan MPD'si − homojen setlerin medyan MPD'si) / rastgele MPD standart sapması.

Kullanım: python 05_analiz_kodu/fizibilite.py [--k 5]
Çıktılar: outputs/fizibilite/ozet.csv, setler.csv, model_tutarliligi.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CLEANED, EMB, OUT, ROOT, load_tasks

MODELS = ["e5", "qwen3", "trmteb"]
OTHER = "DIGER"
N_RANDOM, SEED = 5000, 2026


def load_D(mk, tid, ids):
    z = np.load(EMB / mk / f"{tid}.npz", allow_pickle=True)
    pos = {s: i for i, s in enumerate(z["ids"])}
    E = z["E"][[pos[s] for s in ids]]
    return 1 - np.clip(E @ E.T, -1, 1)


def zstd(D):
    iu = np.triu_indices(len(D), 1)
    Z = (D - D[iu].mean()) / D[iu].std()
    np.fill_diagonal(Z, 0)
    return Z


def mpd(D, idx):
    sub = D[np.ix_(idx, idx)]
    k = len(idx)
    return sub.sum() / (k * (k - 1))


def random_mpd(D, k, rng):
    n = len(D)
    return np.array([mpd(D, rng.choice(n, k, replace=False)) for _ in range(N_RANDOM)])


def tight_from_seed(D, seed, cand, k, floor):
    """Tohumdan başlayarak, sete ortalama uzaklığı en küçük adayı ekler; hiçbir çift 'floor'dan yakın olamaz
    (aynı fikrin farklı yazılışlarının aynı sete girmesini önler)."""
    S = [seed]
    while len(S) < k:
        ok = [c for c in cand if c not in S and D[c, S].min() >= floor]
        if not ok:
            return None
        S.append(min(ok, key=lambda c: D[c, S].mean()))
    return S


def homogeneous_sets(D, k, thr, floor):
    avail = np.ones(len(D), bool); sets = []
    while avail.sum() >= k:
        idx = list(np.where(avail)[0])
        best = None
        for s in idx:
            near = sorted(idx, key=lambda c: D[s, c])[:40]   # hız için tohumun en yakın 40 komşusu aday
            S = tight_from_seed(D, s, near, k, floor)
            if S is not None and (best is None or mpd(D, S) < best[0]):
                best = (mpd(D, S), S)
        if best is None or best[0] >= thr:
            break
        sets.append(best[1]); avail[best[1]] = False
    return sets


def diverse_sets(D, cats, k, thr):
    avail = np.ones(len(D), bool) & (cats != OTHER); sets = []
    while True:
        idx = np.where(avail)[0]
        if len(set(cats[idx])) < k:
            break
        start = idx[D[np.ix_(idx, idx)].mean(axis=1).argmax()]
        S = [start]
        while len(S) < k:
            used = set(cats[S])
            cand = [c for c in idx if c not in S and cats[c] not in used]
            if not cand:
                break
            S.append(max(cand, key=lambda c: D[c, S].min()))
        if len(S) < k or mpd(D, S) <= thr:
            break
        sets.append(S); avail[S] = False
    return sets


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--floor_pct", type=float, default=3.0, help="Homojen sette izin verilen en yakın çift: görev içi ortak uzaklığın bu yüzdeliği")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED); k = a.k
    df = pd.read_csv(CLEANED / "suggestions_cleaned.csv").merge(
        pd.read_csv(ROOT / "data" / "coding" / "llm_draft_categories.csv")[["suggestion_id", "draft_category"]], how="left")
    od = OUT / "fizibilite"; od.mkdir(parents=True, exist_ok=True)
    rows, set_rows, cons_rows = [], [], []
    for t in load_tasks()["tasks"]:
        tid = t["task_id"]; g = df[df.task_id == tid].reset_index(drop=True)
        ids, cats = g.suggestion_id.values, g.draft_category.values.astype(object)
        Dm = {mk: load_D(mk, tid, ids) for mk in MODELS}
        Dc = np.mean([zstd(D) for D in Dm.values()], axis=0)
        ref = {mk: random_mpd(D, k, rng) for mk, D in {**Dm, "ortak": Dc}.items()}
        lo, hi = np.percentile(ref["ortak"], 10), np.percentile(ref["ortak"], 90)
        floor = np.percentile(Dc[np.triu_indices(len(Dc), 1)], a.floor_pct)
        hom, div = homogeneous_sets(Dc, k, lo, floor), diverse_sets(Dc, cats, k, hi)
        vc = pd.Series(cats[cats != OTHER]).value_counts()
        r = {"task_id": tid, "n": len(g), "kategori_ge_k": int((vc >= k).sum()),
             "n_homojen_set": len(hom), "n_cesitli_set": len(div),
             "homojen_kategori_saflik": np.mean([pd.Series(cats[s]).value_counts().iloc[0] / k for s in hom]) if hom else np.nan}
        for mk in MODELS:
            p10, p90, sd = np.percentile(ref[mk], 10), np.percentile(ref[mk], 90), ref[mk].std()
            hm = [mpd(Dm[mk], s) for s in hom]; dv = [mpd(Dm[mk], s) for s in div]
            r[f"{mk}_homojen_gecerli"] = np.mean([v < p10 for v in hm]) if hm else np.nan
            r[f"{mk}_cesitli_gecerli"] = np.mean([v > p90 for v in dv]) if dv else np.nan
            r[f"{mk}_kontrast_sd"] = (np.median(dv) - np.median(hm)) / sd if hm and dv else np.nan
        rows.append(r)
        for typ, sets in (("homojen", hom), ("cesitli", div)):
            for j, s in enumerate(sets, 1):
                for m in s:
                    set_rows.append({"task_id": tid, "set_type": typ, "set_no": j, "suggestion_id": ids[m],
                                     "draft_category": cats[m], "text": g.text_clean[m],
                                     **{f"set_mpd_{mk}": mpd(Dm[mk], s) for mk in MODELS}})
        print(f"{tid}: n={len(g)} homojen={len(hom)} çeşitli={len(div)} "
              f"kontrast(e5/qwen3/trmteb)={r['e5_kontrast_sd']:.1f}/{r['qwen3_kontrast_sd']:.1f}/{r['trmteb_kontrast_sd']:.1f}")
    pd.DataFrame(rows).to_csv(od / "ozet.csv", index=False)
    pd.DataFrame(set_rows).to_csv(od / "setler.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
