"""İnsan okuması için temizleme raporu: temizleme_raporu.xlsx

Sayfalar:
  1_ozet               görev bazında ham / kalan öneri ve kural başına çıkarılan sayısı
  2_cikarilanlar       çıkarılan her öneri, kuralı ve (varsa) tutulan karşılığı
  3_gorev_disi_tarama  R9 için elle okunan en sıra dışı 12 öneri/görev ve kararlar (data/raw/r9_gorev_disi_tarama.csv)
  4_r8_gruplari        R8 anlamsal kopya grupları ve kararlar (data/cleaned/r8_review.csv)

Kullanım: python 05_analiz_kodu/make_report.py   (clean_pool.py'den sonra)
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import CLEANED, RAW, ROOT

RULE = {"paste_error": "R0 Yanlış yapıştırma", "too_short": "R2 Çok kısa", "too_long": "R3 Aşırı uzun",
        "non_turkish": "R4 Türkçe değil", "meta_or_nonsense": "R5 Meta/anlamsız", "exact_dup": "R6 Birebir kopya",
        "near_dup_lex": "R7 Sözcüksel yakın kopya", "near_dup_sem": "R8 Anlamsal yakın kopya", "off_task": "R9 Görev dışı"}


def main():
    f = pd.read_csv(CLEANED / "suggestions_flagged.csv", keep_default_na=False)
    summ = pd.read_csv(CLEANED / "cleaning_summary.csv").rename(columns={"raw": "ham", "kept": "kalan", **RULE})
    drop = f[f.drop_reason != ""].copy()
    r8 = pd.read_csv(CLEANED / "r8_review.csv")
    rep = dict(zip(r8.suggestion_id, r8.representative))
    drop["kural"] = drop.drop_reason.map(RULE)
    drop["tutulan_karsilik"] = [a or b or rep.get(s, "") for a, b, s in zip(drop.exact_dup_of, drop.near_dup_of, drop.suggestion_id)]
    drop = drop[["task_id", "provider", "suggestion_id", "kural", "tutulan_karsilik", "near_dup_score", "text_clean"]]
    with pd.ExcelWriter(ROOT / "temizleme_raporu.xlsx") as w:
        summ.to_excel(w, sheet_name="1_ozet", index=False)
        drop.to_excel(w, sheet_name="2_cikarilanlar", index=False)
        pd.read_csv(RAW / "r9_gorev_disi_tarama.csv").to_excel(w, sheet_name="3_gorev_disi_tarama", index=False)
        r8.to_excel(w, sheet_name="4_r8_gruplari", index=False)
    print(f"temizleme_raporu.xlsx yazıldı: {len(drop)} çıkarılan öneri.")


if __name__ == "__main__":
    main()
