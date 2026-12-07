"""İnsan ön testi: form üretimi, yapay veriyle sınama ve sonuç analizi.

Komutlar:
  python 05_analiz_kodu/on_test.py form     -> 08_on_test/psytoolkit_anket.txt, 08_on_test/anahtar.csv
  python 05_analiz_kodu/on_test.py simule   -> 08_on_test/simule_veri.csv (analiz kodunu sınamak için yapay veri)
  python 05_analiz_kodu/on_test.py analiz VERI.csv
                                            -> 08_on_test/sonuclar/ (tablolar + rapor.md)

Tasarım:
  - Seçilen 8 set (4 görev × homojen/çeşitli) her katılımcıya gösterilir; set sayfalarının sırası
    katılımcı başına rastgeledir. Katılımcıya setin türü söylenmez. Set içindeki öneri sırası sabit ama
    rastgele belirlenmiştir (tohum 2026).
  - Set düzeyi: algılanan çeşitlilik, üç madde (1 madde ters), 7'li Likert.
  - Öneri düzeyi: ilgililik, kalite (etkililik), uygulanabilirlik, somutluk, anlaşılırlık, duygusal ton; 7'li.
  - İki dikkat kontrol maddesi.

Karar ölçütleri (proje başvurusu):
  - Algılanan çeşitlilik farkı (çeşitli − homojen): Cohen's d >= 0.80.
  - Hedef dışı özellikler: standartlaştırılmış farkın mutlak değeri < 0.30.
    Küçük örneklemde anlamsız fark eşitlik kanıtı sayılmaz; bu yüzden %90 güven aralığının tamamen
    ±0.30 içinde kalıp kalmadığı (TOST eşdeğerlik mantığı) ayrıca raporlanır.
  - Ana etki büyüklüğü d_av (ortalama farkın, iki koşulun standart sapmalarının ortalamasına oranı;
    Lakens, 2013); tekrarlı ölçüm için d_z de raporlanır. Güven aralıkları katılımcılar üzerinden bootstrap.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, OUT, load_tasks

DIR = ROOT / "08_on_test"
SEED = 2026
DIV_ITEMS = [("cesit1", "Bu üç öneri birbirinden farklı çözüm yolları sunuyor.", False),
             ("cesit2", "Bu üç öneri temelde aynı fikrin çeşitlemeleri.", True),          # ters madde
             ("cesit3", "Bu üç öneri problemin farklı yönlerine odaklanıyor.", False)]
AGREE = ["Kesinlikle katılmıyorum", "Katılmıyorum", "Kısmen katılmıyorum", "Kararsızım",
         "Kısmen katılıyorum", "Katılıyorum", "Kesinlikle katılıyorum"]
# (etiket kökü, soru, açıklama, 1 ucu, 7 ucu, 4 = orta nokta etiketi ya da None)
# Tanımlar LLM puanlama promptlarındaki (07_puanlama/promptlar) tanımlarla aynı yapıyı izler; insan ve LLM puanları aynı şeyi ölçer.
DIMS = [
    ("ilgi", "Bu öneri yukarıdaki problemi ne kadar doğrudan hedefliyor?",
     "Önerinin iyi ya da kötü olduğunu değil, yalnızca bu problemle ne kadar ilgili olduğunu düşünün. "
     "Problemin tam kendisine yönelen bir öneri yüksek, konudan uzaklaşan ya da başka bir soruna çözüm getiren bir öneri düşük puan alır.",
     "Problemle ilgisiz", "Doğrudan problemi hedefliyor", None),
    ("kalite", "Bu öneri uygulanırsa problemi azaltmada ne kadar etkili olur?",
     "Önerinin hayata geçirildiğini varsayın. Uygulamanın zor ya da kolay olmasını şimdilik bir kenara bırakın; "
     "yalnızca uygulandığında problemi ne ölçüde çözeceğini düşünün.",
     "Hiç etkili olmaz", "Çok etkili olur", None),
    ("uygula", "Bu öneriyi hayata geçirmek ne kadar kolay?",
     "Gereken para, teknoloji, zaman ve çabayı düşünün. Sıradan bir kişi ya da kurumun bugün kolayca yapabileceği bir öneri yüksek, "
     "pahalı, karmaşık ya da henüz yaygın olmayan bir teknoloji gerektiren bir öneri düşük puan alır.",
     "Gerçekleştirmesi çok zor", "Kolayca uygulanabilir", None),
    ("somut", "Bu öneride ne yapılacağı ne kadar somut ve ayrıntılı anlatılmış?",
     "Okuyan kişinin tam olarak ne yapacağını anlayıp anlamadığını düşünün. \"Daha dikkatli olun\" gibi genel bir öneri düşük, "
     "\"Odadan çıkarken ışıkları kapatın\" gibi adımı açıkça söyleyen bir öneri yüksek puan alır.",
     "Genel ve soyut", "Somut ve ayrıntılı", None),
    ("anlasilir", "Bu öneri ne kadar kolay anlaşılıyor?",
     "Önerinin dilini düşünün: cümle yapısı, kelimeler, uzunluk. Bir kez okuyunca anlaşılıyorsa yüksek, "
     "tekrar okumanız gerekiyorsa ya da anlamı belirsizse düşük puan verin.",
     "Çok zor anlaşılıyor", "Çok kolay anlaşılıyor", None),
    ("ton", "Bu önerinin duygusal tonu nasıl?",
     "Önerinin içeriğini değil, nasıl söylendiğini düşünün. Uyaran, korkutan, suçlayan ya da ceza öneren bir dil olumsuz; "
     "duygu katmadan bilgi veren bir dil nötr; cesaretlendiren, teşvik eden ya da ödüllendiren bir dil olumlu sayılır.",
     "Olumsuz, uyarıcı veya cezalandırıcı", "Olumlu, teşvik edici", "Nötr"),
]
# Seçenekler ekranda numarasız, etiketle gösterildiği için madde seçeneğin adını söyler; beklenen değer sıra numarasıdır.
ATTENTION = {1: ("dikkat1", "Dikkat kontrolü: bu satırda lütfen \"Katılmıyorum\" seçeneğini işaretleyin.", 2),
             5: ("dikkat2", "Dikkat kontrolü: bu satırda lütfen \"Katılıyorum\" seçeneğini işaretleyin.", 6)}


def selected_sets():
    it = pd.read_csv(OUT / "setler" / "setler.csv")
    it = it[it.durum == "secilen"].copy()
    rng = np.random.default_rng(SEED)
    it["rastgele"] = rng.random(len(it))                          # set içi gösterim sırası (sabit tohum)
    it = it.sort_values(["set_id", "rastgele"], kind="stable")
    it = it.set_index(it.set_id.map({s: i for i, s in enumerate(dict.fromkeys(pd.read_csv(OUT / "setler" / "setler.csv").set_id))}),
                      append=True).sort_index(level=1, kind="stable").reset_index(drop=True)
    it["sira"] = it.groupby("set_id").cumcount() + 1
    return it.drop(columns="rastgele")


def make_form():
    """PsyToolkit anket betiği ve etiket anahtarı. Sözdizimi PsyToolkit düzenleyicisinde derlenerek doğrulanmalıdır."""
    DIR.mkdir(parents=True, exist_ok=True)
    it = selected_sets(); tasks = {t["task_id"]: t for t in load_tasks()["tasks"]}
    set_ids = list(dict.fromkeys(it.set_id))
    L, key = [], []
    L += ["scale: katilim"] + [f"- {a}" for a in AGREE] + [""]
    for stem, _, _, lo, hi, mid in DIMS:
        L += [f"scale: {stem}", f"- 1 ({lo})"] + [f"- 4 ({mid})" if i == 4 and mid else f"- {i}" for i in range(2, 7)] + [f"- 7 ({hi})", ""]
    L += ["l: bilgi", "t: info",
          "q: <b>Öneri değerlendirme çalışması</b><br><br>Bu çalışmada günlük hayattan bazı problemler ve bu problemler için "
          "yazılmış çözüm önerileri göreceksiniz. Sizden önerileri ve öneri gruplarını değerlendirmenizi istiyoruz. "
          "Çalışma yaklaşık 20–25 dakika sürer. Katılım gönüllüdür, istediğiniz zaman ayrılabilirsiniz. "
          "Yanıtlarınız anonim olarak kaydedilir ve yalnızca bilimsel amaçla kullanılır.", "",
          "l: onam", "t: radio", "q: Çalışmaya katılmayı kabul ediyor musunuz?", "- Evet, katılmak istiyorum", "- Hayır", "",
          "l: uygunluk", "t: radio", "q: Daha önce bu araştırmanın ana deneyine katıldınız mı?", "- Hayır", "- Evet", "",
          "l: anadil", "t: radio", "q: Ana diliniz Türkçe mi?", "- Evet", "- Hayır", "",
          "l: yas", "t: textline", "q: Yaşınız:", "- {min=18,max=99}", "",
          "l: yonerge", "t: info",
          "q: Şimdi 8 sayfa göreceksiniz. Her sayfada bir problem ve bu problem için yazılmış <b>üç öneri</b> var. "
          "Önce üç öneriyi bir grup olarak, sonra her öneriyi tek tek değerlendirin. Doğru ya da yanlış cevap yoktur; "
          "ilk izleniminiz bizim için yeterli.", "",
          "l: olcutler", "t: info",
          "q: <b>Değerlendirme ölçütleri</b><br><br>Her öneriyi aşağıdaki ölçütlere göre 1–7 arasında puanlayacaksınız. "
          "Her ölçütü diğerlerinden bağımsız düşünün: örneğin bir öneri çok etkili ama uygulaması zor olabilir. "
          "Bu açıklamalar her sorunun altında da yer alıyor.<br><br>"
          + "<br><br>".join(f"<b>{q}</b><br>{a}" for _, q, a, _, _, _ in DIMS), "",
          "random: begin"]
    for k, sid in enumerate(set_ids, 1):
        g = it[it.set_id == sid].sort_values("sira"); t = tasks[g.task_id.iloc[0]]
        oneriler = "<br>".join(f"<b>Öneri {r.sira}:</b> {r.text}" for r in g.itertuples())
        problem = f"<b>Problem:</b> {t['participant_text']}"
        # Problem ve öneriler ayrı bir bilgi maddesinde değil, sorunun kendi metnindedir: PsyToolkit sayfaları
        # nasıl bölerse bölsün katılımcı değerlendirdiği önerileri görür.
        L += ["page: begin", "",
              f"l: s{k}_cesit", "t: scale katilim",
              f"q: {problem}<br><br>{oneriler}<br><br><b>Bu üç öneriyi bir grup olarak düşünün.</b> "
              "Önerilerin iyi olup olmadığını değil, birbirine ne kadar benzediğini ya da birbirinden ne kadar farklı "
              "olduğunu değerlendirin. Her ifadeye ne ölçüde katıldığınızı işaretleyin:"]
        rows = [(lab, txt, rev) for lab, txt, rev in DIV_ITEMS]
        if k in ATTENTION:
            rows.append(ATTENTION[k][:2] + (None,))
        for i, (lab, txt, rev) in enumerate(rows, 1):
            L.append(f"- {txt}")
            key.append({"etiket": f"s{k}_cesit_{i}", "set_id": sid, "task_id": g.task_id.iloc[0], "set_type": g.set_type.iloc[0],
                        "olcum": lab if rev is not None else "dikkat", "suggestion_id": "", "ters": bool(rev),
                        "beklenen": ATTENTION[k][2] if rev is None else ""})
        L.append("")
        for stem, q, aciklama, _, _, _ in DIMS:
            qtext = f"<b>{q}</b><br><i>{aciklama}</i>"
            if stem == "ilgi":
                qtext = f"{problem}<br><br>{qtext}"
            L += [f"l: s{k}_{stem}", f"t: scale {stem}", f"q: {qtext}"]
            for r in g.itertuples():
                L.append(f"- {r.text}")     # her satırda önerinin kendi metni
                key.append({"etiket": f"s{k}_{stem}_{r.sira}", "set_id": sid, "task_id": r.task_id, "set_type": r.set_type,
                            "olcum": stem, "suggestion_id": r.suggestion_id, "ters": False, "beklenen": ""})
            L.append("")
        L += ["page: end", ""]
    L += ["random: end", "",
          "l: yorum", "t: textbox", "o: free", "q: Eklemek istediğiniz bir şey var mı? (isteğe bağlı)", "",
          "l: tesekkur", "t: info", "q: Katılımınız için teşekkür ederiz."]
    (DIR / "psytoolkit_anket.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame(key).to_csv(DIR / "anahtar.csv", index=False, encoding="utf-8-sig")
    it.to_csv(DIR / "setler_gosterim.csv", index=False, encoding="utf-8-sig")
    print(f"{len(set_ids)} set sayfası, {len(key)} yanıt sütunu -> {DIR}")


def simulate(n=25, d_div=1.0, seed=1):
    """Analiz kodunu sınamak için yapay veri: çeşitli setlerde algılanan çeşitlilik d_div kadar yüksek,
    yan özelliklerde fark yok. Biçim: geniş tablo, sütunlar anahtar.csv'deki etiketler."""
    key = pd.read_csv(DIR / "anahtar.csv"); rng = np.random.default_rng(seed)
    rows = []
    for p in range(1, n + 1):
        person = rng.normal(0, 0.7)
        r = {"participant": f"p{p:02d}", "onam": 1, "uygunluk": 1, "anadil": 1, "yas": int(rng.integers(19, 40))}
        for k in key.itertuples():
            if k.olcum == "dikkat":
                r[k.etiket] = int(k.beklenen) if rng.random() > 0.05 else 4
                continue
            base = 4 + person + (d_div * 1.2 / 2 * (1 if k.set_type == "cesitli" else -1) if k.olcum.startswith("cesit") else 0.5)
            if k.ters:
                base = 8 - base
            r[k.etiket] = int(np.clip(np.rint(base + rng.normal(0, 1.2)), 1, 7))
        rows.append(r)
    DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DIR / "simule_veri.csv", index=False)
    print(f"{n} yapay katılımcı -> {DIR / 'simule_veri.csv'}")


def d_av(x, y):
    return (y - x).mean() / ((x.std(ddof=1) + y.std(ddof=1)) / 2)


def d_z(x, y):
    diff = y - x
    return diff.mean() / diff.std(ddof=1)


def boot_ci(x, y, fn, level, B=5000, seed=SEED):
    rng = np.random.default_rng(seed); n = len(x)
    vals = [fn(x[idx], y[idx]) for idx in (rng.integers(0, n, n) for _ in range(B))]
    a = (100 - level) / 2
    return np.nanpercentile(vals, [a, 100 - a])


def analyze(path):
    key = pd.read_csv(DIR / "anahtar.csv"); raw = pd.read_csv(path)
    od = DIR / ("sonuclar_simule" if "simule" in str(path) else "sonuclar"); od.mkdir(parents=True, exist_ok=True)
    missing = [c for c in key.etiket if c not in raw.columns]
    if missing:
        sys.exit(f"Veride anahtardaki {len(missing)} sütun yok (ör. {missing[:3]}). PsyToolkit dışa aktarım sütun adlarını kontrol edin.")
    pid = raw["participant"] if "participant" in raw.columns else pd.Series(range(len(raw)))
    # dışlama: onam, uygunluk (ana deneye katılmamış = 1. seçenek), anadil, dikkat kontrolleri
    att = key[key.olcum == "dikkat"]
    ok_att = np.all([raw[a.etiket] == int(a.beklenen) for a in att.itertuples()], axis=0)
    # PsyToolkit dışa aktarımı: tek seçimlik sorular düz etiket (onam), ölçek satırları etiket_satırno (s1_cesit_1)
    elig = (raw.get("onam", 1) == 1) & (raw.get("uygunluk", 1) == 1) & (raw.get("anadil", 1) == 1)
    complete = raw[key.etiket].notna().all(axis=1)
    keep = ok_att & elig & complete
    excl = pd.DataFrame({"participant": pid, "dikkat_gecti": ok_att, "uygun": elig, "tamamladi": complete, "analize_girdi": keep})
    excl.to_csv(od / "katilimcilar.csv", index=False)
    d = raw[keep].reset_index(drop=True); pid = pid[keep].reset_index(drop=True)
    long = pd.concat([d[key.etiket].reset_index(drop=True), pid.rename("participant")], axis=1).melt(
        "participant", var_name="etiket", value_name="puan")
    long = long.merge(key[key.olcum != "dikkat"], on="etiket")
    long.loc[long.ters, "puan"] = 8 - long.loc[long.ters, "puan"]
    long["boyut"] = np.where(long.olcum.str.startswith("cesit"), "algilanan_cesitlilik", long.olcum)
    pset = long.groupby(["participant", "task_id", "set_type", "boyut"]).puan.mean().reset_index()
    # Cronbach alfa (algılanan çeşitlilik, 3 madde; katılımcı × set gözlemleri)
    cw = long[long.boyut == "algilanan_cesitlilik"].pivot_table(index=["participant", "set_id"], columns="olcum", values="puan")
    k = cw.shape[1]; alpha = k / (k - 1) * (1 - cw.var(ddof=1).sum() / cw.sum(axis=1).var(ddof=1))
    rows = []
    for (tid, boyut), g in pset.groupby(["task_id", "boyut"]):
        w = g.pivot(index="participant", columns="set_type", values="puan").dropna()
        x, y = w["homojen"].values, w["cesitli"].values
        target = boyut == "algilanan_cesitlilik"
        level = 95 if target else 90
        lo, hi = boot_ci(x, y, d_av, level)
        r = {"task_id": tid, "boyut": boyut, "n": len(w), "ort_homojen": x.mean(), "ort_cesitli": y.mean(),
             "fark": (y - x).mean(), "d_av": d_av(x, y), "d_z": d_z(x, y), "ci_duzey": level, "ci_alt": lo, "ci_ust": hi}
        if target:
            r["olcut"] = "d_av >= 0.80"; r["karsilandi"] = r["d_av"] >= 0.80
            r["kesinlik"] = "GA alt sınırı da >= 0.80" if lo >= 0.80 else "GA alt sınırı < 0.80"
        else:
            r["olcut"] = "|d_av| < 0.30"; r["karsilandi"] = abs(r["d_av"]) < 0.30
            r["kesinlik"] = "eşdeğerlik gösterildi (%90 GA ±0.30 içinde)" if (lo > -0.30 and hi < 0.30) else "eşdeğerlik gösterilemedi (GA ±0.30'u aşıyor)"
        rows.append(r)
    res = pd.DataFrame(rows); res.to_csv(od / "sonuclar.csv", index=False)
    write_report(res, excl, alpha, od)
    print(res.round(2).to_string(index=False)); print(f"Cronbach alfa (algılanan çeşitlilik) = {alpha:.2f}")


def write_report(res, excl, alpha, od):
    tasks = {t["task_id"]: t for t in load_tasks()["tasks"]}
    L = ["# Ön test sonuçları", "",
         f"Katılımcı: {len(excl)} | analize giren: {int(excl.analize_girdi.sum())} "
         f"(dikkat kontrolünü geçemeyen: {int((~excl.dikkat_gecti).sum())}, uygun olmayan: {int((~excl.uygun).sum())})", "",
         f"Algılanan çeşitlilik ölçeğinin iç tutarlılığı: Cronbach α = {alpha:.2f}", "",
         "Fark = çeşitli − homojen. d_av: ortalama fark / iki koşulun standart sapmalarının ortalaması; d_z: fark / farkın standart sapması. "
         "Güven aralıkları katılımcılar üzerinden bootstrap (5000). Hedef dışı özelliklerde %90 GA'nın tamamen ±0.30 içinde kalması "
         "eşdeğerlik kanıtı sayılır; yalnızca nokta tahmininin 0.30'un altında olması küçük örneklemde yeterli kanıt değildir.", ""]
    for tid, g in res.groupby("task_id", sort=False):
        L += [f"## {tasks[tid]['short_id']} {tasks[tid]['title']}", "",
              "| Boyut | Homojen | Çeşitli | d_av [GA] | d_z | Ölçüt | Karşılandı | Kesinlik |", "|---|---|---|---|---|---|---|---|"]
        for r in g.sort_values("boyut", key=lambda s: s != "algilanan_cesitlilik").itertuples():
            L.append(f"| {r.boyut} | {r.ort_homojen:.2f} | {r.ort_cesitli:.2f} | {r.d_av:+.2f} [{r.ci_alt:+.2f}, {r.ci_ust:+.2f}] "
                     f"| {r.d_z:+.2f} | {r.olcut} | {'evet' if r.karsilandi else 'hayır'} | {r.kesinlik} |")
        L.append("")
    (od / "rapor.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "form":
        make_form()
    elif cmd == "simule":
        simulate()
    elif cmd == "analiz":
        analyze(sys.argv[2])
