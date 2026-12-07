"""Ortak yardımcılar: yollar, görev yükleme, numaralı liste ayrıştırma."""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "01_gorevler"
RAW = ROOT / "data" / "raw"
CLEANED = ROOT / "data" / "cleaned"
EMB = ROOT / "data" / "embeddings"
OUT = ROOT / "outputs"

SUGGESTIONS_RAW = RAW / "suggestions_raw.csv"     # cevaplardan ayrıştırılmış ham öneriler (dokunulmaz)


def load_tasks():
    return json.load(open(CONFIG / "tasks_v1.json", encoding="utf-8"))




_ITEM = re.compile(r"^\s*(?:\d+\\?[\.\)\-:]|[-*•])\s+(.*\S)\s*$")  # "1\." = markdown kaçışlı numara (ChatGPT)


def parse_numbered_list(text):
    """Numaralı/madde işaretli satırları öneri olarak ayırır. Liste dışı satırlar atılmaz,
    'unparsed' olarak döner ki temizleme aşamasında görülebilsin."""
    items, unparsed = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _ITEM.match(line)
        if m:
            items.append(m.group(1).strip())  # tırnaklar burada silinmez; dış tırnak R1'de yalnızca çiftse kaldırılır
        elif items:  # önceki maddenin devamı (çok satırlı madde)
            items[-1] = items[-1] + " " + line.strip()
        else:
            unparsed.append(line.strip())
    return items, unparsed
