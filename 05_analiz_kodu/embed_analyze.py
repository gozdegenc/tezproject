"""Tam boyutlu embedding + cosine matrisleri + görev fizibilite analizi.

Tüm uzaklık / benzerlik / kümeleme / set seçimi hesapları TAM BOYUTLU, L2-normalize
embedding vektörleri üzerinde yapılır. PCA ve UMAP yalnızca görsel kontrol (PNG) içindir;
2B koordinatlar hiçbir metrikte kullanılmaz.

Kullanım:
  python 05_analiz_kodu/embed_analyze.py                  # üç model (e5, qwen3, trmteb)
  python 05_analiz_kodu/embed_analyze.py --models e5      # yalnızca birincil model
Çıktılar: data/embeddings/<model>/<task>.npz  (E = tam boyutlu vektörler, S = cosine benzerlik, ids)
          outputs/<model>/feasibility.csv, near_duplicates_semantic.csv, candidate_sets.csv, plots/*.png
          outputs/cross_model_agreement.csv (>=2 model varsa)
"""
import argparse, itertools, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CLEANED, EMB, OUT, RAW, ROOT, load_tasks

INSTR = "Verilen metindeki problem çözüm fikrini temsil et"
MODELS = {
    # anahtar: (hf_id, temel model ailesi, encode kwargs/prefix)
    "e5":      ("intfloat/multilingual-e5-large-instruct", "XLM-RoBERTa (E5)", {"prefix": f"Instruct: {INSTR}\nQuery: "}),
    "qwen3":   ("Qwen/Qwen3-Embedding-0.6B", "Qwen3 (decoder LLM)", {"prefix": f"Instruct: {INSTR}\nQuery:"}),
    "trmteb":  ("trmteb/turkish-embedding-model-fine-tuned", "BERTurk (monolingual TR)", {"prefix": ""}),
}
# Sabitlenmiş model sürümleri (Hugging Face commit hash). 26.11.2026 çalıştırmasında kullanılan sürümler;
# yeniden çalıştırmada aynı checkpoint'in yüklenmesini garanti eder.
REVISIONS = {
    "e5": "274baa43b0e13e37fafa6428dbc7938e62e5c439",
    "qwen3": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "trmteb": "9156a7bbbc2a49fe77c7ccfab565b4dec86ef90c",
}


def write_run_log(models, path=None, extra=None):
    """Hangi model, hangi sürüm, hangi kütüphanelerle, ne zaman çalıştırıldığını kaydeder."""
    import datetime, platform, importlib.metadata as md
    libs = {p: md.version(p) for p in ["torch", "transformers", "sentence-transformers", "numpy", "scikit-learn", "umap-learn"]}
    log = {"run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "python": platform.python_version(), "libraries": libs, "device_dtype": "float32",
           **(extra or {}),
           "models": [{"key": k, "hf_id": MODELS[k][0], "base_family": MODELS[k][1], "revision": REVISIONS[k],
                       "input_prefix": MODELS[k][2].get("prefix", ""), "normalization": "L2"} for k in models]}
    path = path or OUT / "embedding_run_log.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(log, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


_MODEL_CACHE = {}


def _load_model(model_key):
    """Modeli bir kez yükler ve görevler arasında yeniden kullanır. CPU'da float16 çok yavaş olduğundan float32 kullanılır."""
    if model_key not in _MODEL_CACHE:
        import torch
        from sentence_transformers import SentenceTransformer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL_CACHE.clear()  # önceki modeli bellekten bırak
        _MODEL_CACHE[model_key] = SentenceTransformer(MODELS[model_key][0], revision=REVISIONS[model_key],
                                                      trust_remote_code=True, device=dev,
                                                      model_kwargs={"dtype": torch.float32})
    return _MODEL_CACHE[model_key]


def embed(model_key, texts):
    hf, _, kw = MODELS[model_key]
    m = _load_model(model_key)
    E = m.encode([kw.get("prefix", "") + t for t in texts], batch_size=32, show_progress_bar=False)
    E = np.asarray(E, dtype=np.float64)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def mpd(D, idx):
    idx = list(idx)
    return float(np.mean([D[a, b] for a, b in itertools.combinations(idx, 2)]))


def tight_set(D, members, k):
    """Küme içinden en sıkı k'lı set: her üye tohum olarak denenir, ortalama uzaklığı en az artıran eklenir."""
    best = None
    for s in members:
        S = [s]
        while len(S) < k:
            cand = [c for c in members if c not in S]
            c = min(cand, key=lambda c: D[c, S].mean())
            S.append(c)
        v = mpd(D, S)
        if best is None or v < best[0]:
            best = (v, S)
    return best


def diverse_set(D, labels, k, rng):
    """Max-min (farthest point) seçimi, mümkünse her öğe farklı kümeden."""
    n = len(D); best = None
    for start in rng.choice(n, size=min(n, 30), replace=False):
        S = [int(start)]
        while len(S) < k:
            used = {labels[s] for s in S}
            cand = [c for c in range(n) if c not in S and (labels[c] not in used or len(used) >= len(set(labels)))]
            c = max(cand, key=lambda c: D[c, S].min())
            S.append(c)
        v = mpd(D, S)
        if best is None or v > best[0]:
            best = (v, S)
    return best


def analyze_task(D, labels_cat, k_set, rng, kmax=10):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    n = len(D); iu = np.triu_indices(n, 1); dvals = D[iu]
    res = {"n": n, "mean_dist": dvals.mean(), "sd_dist": dvals.std(), "p10_dist": np.percentile(dvals, 10),
           "p90_dist": np.percentile(dvals, 90)}
    sils = {}
    for k in range(2, min(kmax, n - 1) + 1):
        lab = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(D)
        sizes = np.bincount(lab)
        if (sizes >= 2).sum() < 2:
            continue
        sils[k] = (silhouette_score(D, lab, metric="precomputed"), lab)
    # silhouette en yüksek k; tek-eleman kümelere düşmemek için en büyük küme payına da bakılır
    k_best = max(sils, key=lambda k: sils[k][0])
    sil, lab = sils[k_best]
    sizes = np.bincount(lab)
    res.update({"best_k": k_best, "best_silhouette": sil, "largest_cluster_share": sizes.max() / n,
                "n_clusters_ge_set": int((sizes >= k_set).sum())})
    # ward benzeri dengeli bölümleme ile 6 bölgeli alternatif görünüm (raporlama için)
    lab6 = AgglomerativeClustering(n_clusters=min(6, n - 1), metric="precomputed", linkage="complete").fit_predict(D)
    s6 = np.bincount(lab6)
    res.update({"k6_silhouette": silhouette_score(D, lab6, metric="precomputed"), "k6_largest_share": s6.max() / n,
                "k6_clusters_ge_set": int((s6 >= k_set).sum())})
    # homojen setler: k6 bölgelerinin her birinden en sıkı set
    hom = []
    for c in np.unique(lab6):
        mem = list(np.where(lab6 == c)[0])
        if len(mem) >= k_set:
            v, S = tight_set(D, mem, k_set); hom.append((v, S, int(c)))
    hom.sort()
    div_v, div_S = diverse_set(D, lab6, k_set, rng)
    rand = np.array([mpd(D, rng.choice(n, k_set, replace=False)) for _ in range(2000)])
    res.update({"n_homog_sets": len(hom), "homog_mpd_best": hom[0][0] if hom else np.nan,
                "homog_mpd_median": float(np.median([h[0] for h in hom])) if hom else np.nan,
                "diverse_mpd": div_v, "random_mpd_mean": rand.mean(),
                "homog_pct_in_random": float((rand < (hom[0][0] if hom else np.inf)).mean() * 100),
                "diverse_pct_in_random": float((rand < div_v).mean() * 100),
                "gap_div_minus_hom_sd": ((div_v - np.median([h[0] for h in hom])) / dvals.std()) if hom else np.nan})
    if labels_cat is not None:
        cats = pd.Series(labels_cat); vc = cats.value_counts()
        res.update({"n_categories_ge3": int((vc >= 3).sum()), "max_category_share": vc.max() / n,
                    "ARI_k6_vs_taxonomy": adjusted_rand_score(cats, lab6)})
        if cats.nunique() > 1:
            res["taxonomy_silhouette"] = silhouette_score(D, cats.astype("category").cat.codes, metric="precomputed")
        # kategori içi vs kategoriler arası ortalama uzaklık
        cv = np.asarray(cats.values, dtype=object); same = cv[:, None] == cv[None, :]
        res["within_cat_dist"] = D[iu][same[iu]].mean(); res["between_cat_dist"] = D[iu][~same[iu]].mean()
    sets = [{"set_type": "homogeneous", "region_k6": c, "mpd": v, "members": S} for v, S, c in hom]
    sets.append({"set_type": "diverse", "region_k6": "multi", "mpd": div_v, "members": div_S})
    return res, lab6, sets


def plot(E, D, labels, title, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    import umap
    P = PCA(2).fit_transform(E)
    U = umap.UMAP(n_neighbors=min(15, len(E) - 1), min_dist=0.1, metric="cosine", random_state=0).fit_transform(E)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    cats = pd.Series(labels).astype("category")
    for a, X, nm in ((ax[0], P, "PCA"), (ax[1], U, "UMAP")):
        for i, c in enumerate(cats.cat.categories):
            m = (cats == c).values
            a.scatter(X[m, 0], X[m, 1], s=22, label=c, color=plt.cm.tab10(i % 10))
        a.set_title(f"{nm} — yalnızca görsel kontrol"); a.set_xticks([]); a.set_yticks([])
    ax[1].legend(fontsize=7, loc="best")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["e5", "qwen3", "trmteb"])
    ap.add_argument("--set_size", type=int, default=5)
    ap.add_argument("--neardup_pct", type=float, default=99.5, help="Model-özgü yakın-kopya eşiği: görev içi benzerlik dağılımının yüzdeliği")
    ap.add_argument("--no_plots", action="store_true")
    ap.add_argument("--from_cache", action="store_true",
                    help="Vektörleri yeniden üretmeden data/embeddings/*.npz içinden güncel temiz havuza göre süzer (R8 sonrası)")
    a = ap.parse_args()
    if a.from_cache:
        write_run_log(a.models, OUT / "analysis_run_log.json",
                      {"mode": "from_cache", "note": "Vektörler yeniden üretilmedi; embedding_run_log.json'daki çalıştırmanın vektörleri güncel temiz havuza göre süzüldü."})
    else:
        write_run_log(a.models)
    rng = np.random.default_rng(42)
    df = pd.read_csv(CLEANED / "suggestions_cleaned.csv")
    dc = ROOT / "data" / "coding" / "llm_draft_categories.csv"  # taslak kategori kodları (kodlama.py)
    if dc.exists():
        df = df.merge(pd.read_csv(dc)[["suggestion_id", "draft_category"]], on="suggestion_id", how="left")
    tasks = [t["task_id"] for t in load_tasks()["tasks"]]
    Dstore = {}
    for mk in a.models:
        od = OUT / mk; (od / "plots").mkdir(parents=True, exist_ok=True); (EMB / mk).mkdir(parents=True, exist_ok=True)
        rows, nd, allsets = [], [], []
        for tid in tasks:
            g = df[df.task_id == tid].reset_index(drop=True)
            if len(g) < 10:
                continue
            if a.from_cache:
                z = np.load(EMB / mk / f"{tid}.npz", allow_pickle=True)
                pos = {sid: i for i, sid in enumerate(z["ids"])}
                E = z["E"][[pos[sid] for sid in g.suggestion_id]]
            else:
                E = embed(mk, g.text_clean.tolist())
            S = np.clip(E @ E.T, -1, 1); D = 1 - S
            if not a.from_cache:  # önbellek modu tam vektör dosyalarının üzerine yazmaz
                np.savez_compressed(EMB / mk / f"{tid}.npz", E=E, S=S, ids=g.suggestion_id.values)
            Dstore[(mk, tid)] = (g.suggestion_id.values, D)
            cats = g.draft_category.values if "draft_category" in g and g.draft_category.notna().all() else None
            res, lab6, sets = analyze_task(D, cats, a.set_size, rng)
            res = {"model": mk, "model_family": MODELS[mk][1], "task_id": tid, **res}; rows.append(res)
            thr = np.percentile(S[np.triu_indices(len(S), 1)], a.neardup_pct)
            for i, j in zip(*np.where(np.triu(S, 1) >= thr)):
                nd.append({"task_id": tid, "id_a": g.suggestion_id[i], "id_b": g.suggestion_id[j], "cosine": S[i, j],
                           "text_a": g.text_clean[i], "text_b": g.text_clean[j], "threshold": thr})
            for s in sets:
                for m in s["members"]:
                    allsets.append({"task_id": tid, "set_type": s["set_type"], "region_k6": s["region_k6"], "set_mpd": s["mpd"],
                                    "suggestion_id": g.suggestion_id[m], "text": g.text_clean[m],
                                    "draft_category": cats[m] if cats is not None else "", "k6_cluster": int(lab6[m])})
            if not a.no_plots:
                plot(E, D, cats if cats is not None else lab6.astype(str), f"{tid} — {mk} ({MODELS[mk][1]})", od / "plots" / f"{tid}.png")
            print(f"[{mk}] {tid}: n={res['n']} best_k={res['best_k']} sil={res['best_silhouette']:.3f} largest={res['largest_cluster_share']:.2f}")
        pd.DataFrame(rows).to_csv(od / "feasibility.csv", index=False)
        if not a.from_cache:  # R8 aday listesi yalnızca ilk çalıştırmada üretilir (bkz. outputs/r8_aday_ciftler)
            pd.DataFrame(nd).to_csv(od / "near_duplicates_semantic.csv", index=False)
        pd.DataFrame(allsets).to_csv(od / "candidate_sets.csv", index=False)
    # Modeller arası uyum: aynı görevde uzaklık matrislerinin üst üçgenleri (Spearman)
    from scipy.stats import spearmanr
    agree = []
    for m1, m2 in itertools.combinations(a.models, 2):
        for tid in tasks:
            if (m1, tid) in Dstore and (m2, tid) in Dstore:
                D1, D2 = Dstore[(m1, tid)][1], Dstore[(m2, tid)][1]; iu = np.triu_indices(len(D1), 1)
                agree.append({"model_a": m1, "model_b": m2, "task_id": tid, "spearman_rho": spearmanr(D1[iu], D2[iu])[0]})
    if agree:
        pd.DataFrame(agree).to_csv(OUT / "cross_model_agreement.csv", index=False)


if __name__ == "__main__":
    main()
