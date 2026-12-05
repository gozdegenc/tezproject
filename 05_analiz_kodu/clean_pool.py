"""Ham önerileri temizler. Ham dosya değiştirilmez; data/cleaned/suggestions_flagged.csv tüm
önerileri bayraklarıyla, data/cleaned/suggestions_cleaned.csv yalnızca keep==True olanları içerir.

Kurallar (README ile aynı):
 R0 paste_error     : ham cevabı başka bir denemeyle birebir aynı olan denemenin tüm önerileri -> çıkar.
 R1 normalize       : baş/son boşluk, çoklu boşluk, numara/madde işareti, tırnak, baştaki "**Başlık:**" etiketi; Unicode NFC.
 R2 too_short       : < 4 kelime -> çıkar (anlamlı bir çözüm içermiyor sayılır).
 R3 too_long        : > 45 kelime -> çıkar (aşırı uzun açıklama). 30-45 kelime 'long_warn' (tutulur).
 R4 non_turkish     : Türkçe karakter/işlev sözcüğü oranı düşükse -> çıkar.
 R5 meta_or_nonsense: Öneri olmayan satırlar (başlık, 'İşte öneriler', soru, yalnız sembol) -> çıkar.
 R6 exact_dup       : normalize metin (küçük harf, noktalama yok) aynıysa ilk görülen tutulur.
 R7 near_dup_lex    : rapidfuzz token_sort_ratio >= 90 aynı görev içinde -> sonraki çıkar.
 R8 near_dup_sem    : (embed_analyze.py içinde) tam boyutlu cosine, görev içi dağılımın >= %99.5 yüzdeliği
                      -> listelenir, elle onaylananlar manual_flags.csv'ye 'near_dup_sem' olarak yazılır.
 R9 off_task        : görevi yanlış yorumlayan öneriler; otomatik tespit edilmez, manual_flags.csv
                      üzerinden elle işaretlenir (suggestion_id, flag, note).
Her bayrak ayrı sütundadır; 'drop_reason' ilk tetiklenen çıkarma kuralını gösterir.
"""
import csv, os, re, sys, unicodedata
import pandas as pd
from rapidfuzz import fuzz
sys.path.insert(0, os.path.dirname(__file__))
from common import SUGGESTIONS_RAW, CLEANED, RAW

MIN_W, MAX_W, WARN_W, NEAR = 4, 45, 30, 90
TR_FUNC = {"ve", "bir", "için", "ile", "bu", "da", "de", "olan", "olsun", "sağlansın", "edilsin", "yapılsın",
           "kullanılsın", "gibi", "daha", "her", "veya", "ya", "en", "ki", "kadar", "göre"}
META = re.compile(r"^(işte|aşağıda|öneriler|çözüm önerileri|not:|umarım|başlık)", re.I)


def normalize(t):
    t = unicodedata.normalize("NFC", str(t))
    t = re.sub(r"^\s*(?:\d+\\?[\.\)\-:]|[-*•])\s+", "", t)
    t = re.sub(r"^\*\*[^*]+?:\*\*\s*", "", t)  # baştaki "**Başlık:**" etiketi (ChatGPT)
    t = re.sub(r"\*\*(.*?)\*\*", r"\1", t)  # markdown kalın
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > 1 and t[0] in '"“' and t[-1] in '"”':  # yalnızca tüm öneriyi saran dış tırnak
        t = t[1:-1].strip()
    return t


def key(t):
    t = t.lower().replace("i̇", "i")
    return re.sub(r"[^\wçğıöşü ]", "", t).strip()


def is_turkish(t):
    toks = re.findall(r"\w+", t.lower())
    if not toks:
        return False
    tr_chars = bool(re.search(r"[çğıöşü]", t.lower()))
    func = sum(w in TR_FUNC for w in toks) / len(toks)
    return tr_chars or func >= 0.08 or re.search(r"(sın|sin|sun|sün|lar|ler)\b", t.lower()) is not None


def main():
    df = pd.read_csv(SUGGESTIONS_RAW)
    df["text_clean"] = df["text_raw"].map(normalize)
    df["n_words"] = df["text_clean"].str.split().str.len()
    df["too_short"] = df["n_words"] < MIN_W
    df["too_long"] = df["n_words"] > MAX_W
    df["long_warn"] = (df["n_words"] > WARN_W) & ~df["too_long"]
    df["non_turkish"] = ~df["text_clean"].map(is_turkish)
    df["meta_or_nonsense"] = df["text_clean"].map(lambda t: bool(META.match(t)) or t.endswith("?") or not re.search(r"\w{3,}", t))
    df["exact_dup_of"] = ""
    df["near_dup_of"] = ""
    df["near_dup_score"] = 0.0

    # R0: ham cevabı başka bir denemeyle karakter karakter aynı olan denemeler (yapıştırma hatası)
    gens = pd.read_json(RAW / "generations.jsonl", lines=True)
    dup_gen = gens.loc[gens["raw_response_text"].str.strip().duplicated(keep=False), "generation_id"]
    df["paste_error"] = df["generation_id"].isin(dup_gen)

    manual = RAW / "manual_flags.csv"
    df["off_task"] = False
    df["near_dup_sem"] = False  # R8: elle onaylanmış anlamsal kopyalar (bkz. data/cleaned/r8_review.csv)
    if manual.exists():
        mf = pd.read_csv(manual)
        df.loc[df["suggestion_id"].isin(mf.loc[mf["flag"] == "off_task", "suggestion_id"]), "off_task"] = True
        df.loc[df["suggestion_id"].isin(mf.loc[mf["flag"] == "near_dup_sem", "suggestion_id"]), "near_dup_sem"] = True

    for tid, g in df.groupby("task_id", sort=False):
        kept_idx, seen = [], {}
        for i in g.index:
            if df.loc[i, ["paste_error", "too_short", "too_long", "non_turkish", "meta_or_nonsense", "off_task"]].any():
                continue
            k = key(df.loc[i, "text_clean"])
            if k in seen:
                df.loc[i, "exact_dup_of"] = seen[k]; continue
            best, bj = 0, None
            for j in kept_idx:
                s = fuzz.token_sort_ratio(k, key(df.loc[j, "text_clean"]))
                if s > best:
                    best, bj = s, j
            if best >= NEAR:
                df.loc[i, "near_dup_of"] = df.loc[bj, "suggestion_id"]; df.loc[i, "near_dup_score"] = best; continue
            seen[k] = df.loc[i, "suggestion_id"]; kept_idx.append(i)

    order = ["paste_error", "too_short", "too_long", "non_turkish", "meta_or_nonsense", "off_task"]
    def reason(r):
        for c in order:
            if r[c]:
                return c
        if r["exact_dup_of"]:
            return "exact_dup"
        if r["near_dup_of"]:
            return "near_dup_lex"
        if r["near_dup_sem"]:
            return "near_dup_sem"
        return ""
    df["drop_reason"] = df.apply(reason, axis=1)
    df["keep"] = df["drop_reason"] == ""
    CLEANED.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEANED / "suggestions_flagged.csv", index=False)
    df[df["keep"]].drop(columns=["exact_dup_of", "near_dup_of", "near_dup_score"]).to_csv(
        CLEANED / "suggestions_cleaned.csv", index=False)
    summ = df.groupby("task_id").agg(raw=("keep", "size"), kept=("keep", "sum")).join(
        df[~df["keep"]].pivot_table(index="task_id", columns="drop_reason", values="keep", aggfunc="size", fill_value=0))
    summ.to_csv(CLEANED / "cleaning_summary.csv")
    print(summ.fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
