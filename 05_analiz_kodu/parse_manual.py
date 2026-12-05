"""03_cevaplar/ klasöründeki elle doldurulmuş dosyaları okuyup analiz şemasına çevirir.

Çıktılar (ham, dokunulmaz):
  data/raw/generations.jsonl   her deneme = 1 kayıt (model, tarih, prompt, ham cevap)
  data/raw/suggestions_raw.csv ayrıştırılmış öneriler
  data/raw/parse_report.csv    deneme bazında kontrol: boş mu, kaç öneri çıktı, eksik bilgi var mı
Kullanım: python 05_analiz_kodu/parse_manual.py
"""
import csv, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import parse_numbered_list

KIT = Path(__file__).resolve().parents[1]
ANS = KIT / "03_cevaplar"
RAW = KIT / "data" / "raw"
TASKS = {t["short_id"]: t for t in json.load(open(KIT / "01_gorevler" / "tasks_v1.json", encoding="utf-8"))["tasks"]}
FAMILY = {"ChatGPT": "GPT (OpenAI)", "Gemini": "Gemini (Google)", "Claude": "Claude (Anthropic)"}

BLOCK = re.compile(r"===== DENEME (\d+) =====(.*?)(?====== DENEME|\Z)", re.S)


def field(block, name):
    m = re.search(rf"^{name}:[ \t]*(.*)$", block, re.M)
    return m.group(1).strip() if m else ""


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    gens, sugs, report = [], [], []
    for ai_dir in sorted(p for p in ANS.iterdir() if p.is_dir()):
        ai = ai_dir.name
        for fp in sorted(ai_dir.glob("T*.txt")):
            short = fp.stem.split("_")[0]
            task = TASKS[short]
            for m in BLOCK.finditer(fp.read_text(encoding="utf-8")):
                k, block = int(m.group(1)), m.group(2)
                ans = re.search(r"--- CEVAP BAŞLANGIÇ ---(.*?)--- CEVAP BİTİŞ ---", block, re.S)
                text = ans.group(1).strip() if ans else ""
                model, when = field(block, "MODEL ADI"), field(block, "TARİH-SAAT")
                if not text:
                    report.append([ai, short, k, "BOŞ", 0, model, when, ""]); continue
                items, unparsed = parse_numbered_list(text)
                gid = f"{task['task_id']}__{ai}__d{k}"
                warn = []
                if not model: warn.append("model adı yok")
                if not when: warn.append("tarih yok")
                if len(items) != 20: warn.append(f"{len(items)} öneri (20 bekleniyordu)")
                if unparsed: warn.append(f"{len(unparsed)} liste dışı satır")
                gens.append({"generation_id": gid, "task_id": task["task_id"], "provider": ai, "model_family": FAMILY.get(ai, ai),
                             "model": model, "model_version": model, "date_local": when, "call_index": k,
                             "interface": "web sohbet arayüzü (elle, Gözde)", "params": {"temperature": "arayüz varsayılanı (ayarlanamaz)"},
                             "prompt": task["generation_prompt"], "n_requested": 20, "n_parsed": len(items),
                             "unparsed_lines": unparsed, "chat_link": field(block, "SOHBET LİNKİ \\(varsa\\)"),
                             "note": field(block, "NOT"), "raw_response_text": text})
                for i, t in enumerate(items, 1):
                    sugs.append([f"{gid}__{i:02d}", gid, task["task_id"], ai, FAMILY.get(ai, ai), model, model, when, i, t])
                report.append([ai, short, k, "OK" if not warn else "KONTROL", len(items), model, when, "; ".join(warn)])
    with open(RAW / "generations.jsonl", "w", encoding="utf-8") as f:
        for g in gens:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    with open(RAW / "suggestions_raw.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suggestion_id", "generation_id", "task_id", "provider", "model_family", "model", "model_version", "date_local", "rank_in_response", "text_raw"])
        w.writerows(sugs)
    with open(RAW / "parse_report.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["yapay_zeka", "gorev", "deneme", "durum", "oneri_sayisi", "model", "tarih", "uyari"]); w.writerows(report)
    ok = sum(r[3] != "BOŞ" for r in report)
    print(f"{ok} dolu deneme, {len(sugs)} öneri okundu. Ayrıntı: data/raw/parse_report.csv")
    for r in report:
        if r[3] == "KONTROL":
            print("  KONTROL:", r[0], r[1], "deneme", r[2], "->", r[7])


if __name__ == "__main__":
    main()
