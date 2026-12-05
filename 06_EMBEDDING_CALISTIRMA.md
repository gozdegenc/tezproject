# Embedding modelleri: seçim gerekçesi ve çalıştırma

## 0. Model seçimi ve gerekçesi

**İstenen.** Türkçe fikirlerin kavramsal uzaklığı en az iki farklı sentence embedding model ailesiyle ölçülecek. Aynı temel modelin iki checkpoint'i iki bağımsız model sayılmayacak. Seçimde Türkçe veya Türkçe içeren çok dilli benchmark sonuçları dikkate alınacak.

**Seçilen üç model.** Üç model üç ayrı temel aileden geliyor. Mimarileri, ön eğitim verileri ve tokenizer'ları birbirinden farklı. Hiçbiri bir diğerinin checkpoint'i değil.

| Rol | Model | Temel aile | Mimari | Boyut | Parametre | Sürüm (commit) |
|---|---|---|---|---|---|---|
| Birincil | `intfloat/multilingual-e5-large-instruct` | XLM-RoBERTa | Çok dilli encoder, talimatlı | 1024 | 560M | `274baa4` |
| İkinci aile | `Qwen/Qwen3-Embedding-0.6B` | Qwen3 | Büyük dil modeli tabanlı decoder | 1024 | 0.6B | `97b0c61` |
| Türkçe kontrol | `trmteb/turkish-embedding-model-fine-tuned` | BERTurk (`dbmdz/bert-base-turkish-uncased`) | Yalnız Türkçe encoder | 768 | 110M | `9156a7b` |

**Türkçe benchmark: TR-MTEB** (Baysan & Güngör, 2025, Tablo 2). 26 veri kümesi ve 6 görev türü içerir. Bu çalışma için en ilgili sütunlar STS (anlamsal benzerlik) ve Clustering (kümeleme).

| Model | Mean (Task) | STS | Clustering | Pair Class. |
|---|---|---|---|---|
| multilingual-e5-large | 66.82 | 81.18 | 60.42 | 65.01 |
| **multilingual-e5-large-instruct** | 65.92 | **81.23** | **61.78** | 63.74 |
| **turkish-embedding-model-fine-tuned** | 63.42 | 78.44 | 61.49 | 71.03 |
| bert-base-turkish-uncased (temel model, eğitimsiz) | 49.54 | 56.74 | 60.77 | 52.92 |

- E5-large-instruct, TR-MTEB'de ortalamada ikinci, STS'de çok dilli büyük modeller arasında en yüksek. Kümelemede de değerlendirilen modellerin çoğunun önünde. Bu yüzden birincil model seçildi.
- Ortalamada birinci olan `multilingual-e5-large` seçilmedi: E5-large-instruct ile aynı temel modelden (XLM-RoBERTa) türediği için ikinci bir aile sayılamaz. Talimatlı sürüm, girdiye görev talimatı vermeye izin veriyor ("Verilen metindeki problem çözüm fikrini temsil et") ve STS ile kümelemede biraz daha yüksek.
- BERTurk tabanlı model, TR-MTEB'in yazarlarının Türkçe için eğittiği model. 34,2 milyon Türkçe cümle çiftiyle karşıtlık öğrenmesi (contrastive learning) uygulanmış, ardından TR-MTEB eğitim kümeleriyle ince ayar yapılmış. Yalnız Türkçe bir modelin çok dilli modellerle aynı uzaklık yapısını bulup bulmadığını kontrol etmek için kullanıldı. Not: Bu model ince ayarda STSb-TR eğitim kümesini görmüştür, bu nedenle TR-MTEB STS skoru kendi lehine olabilir.
- **Qwen3-Embedding TR-MTEB'de yer almıyor.** Bu model için Türkçeyi de içeren çok dilli MMTEB sonucu kullanıldı. MMTEB'de (Zhang vd., 2025, Tablo 2) Qwen3-Embedding-0.6B'nin Mean (Task) değeri 64.33, multilingual-e5-large-instruct'ınki 63.22; ikisi aynı boyut sınıfında. Qwen3, büyük dil modeli tabanlı olduğu için encoder tabanlı iki modelden mimari olarak en uzak aile. Bu yüzden ikinci bağımsız aile olarak seçildi. Türkçe özelinde benchmark sonucu olmaması bir sınırlılıktır; bu sınırlılık modeller arası uyumla (aşağıda) kısmen dengelenir.

**Veride modeller arası uyum.** Aynı görevdeki tüm öneri çiftlerinin uzaklık sıralamaları modeller arasında Spearman korelasyonuyla karşılaştırıldı (`outputs/cross_model_agreement.csv`, R8 öncesi havuz):
- E5–BERTurk: 0.65–0.80
- E5–Qwen3: 0.65–0.75
- Qwen3–BERTurk: 0.51–0.72

En düşük uyum her model çiftinde T6'da. Uyum yüksek ama tam değil. Bu nedenle uzaklığa dayalı kararlar (görev seçimi, set seçimi) yalnızca birincil modelle değil, üç modelde tutarlılığa bakılarak verilecek.

**Kayıt.** Her çalıştırmada `outputs/embedding_run_log.json` yazılır. Dosyada model kimliği, sabitlenmiş sürüm, girdi öneki, Python ve kütüphane sürümleri ile tarih bulunur. 26.11.2026 çalıştırmasının kaydı sonradan, önbellekteki sürümlerden oluşturulmuştur (dosyadaki `note` alanında belirtilir). Model sürümleri `embed_analyze.py` içinde `REVISIONS` ile sabitlenmiştir.

**Kaynaklar.**
- Baysan, M. S., & Güngör, T. (2025). TR-MTEB: A comprehensive benchmark and embedding model suite for Turkish sentence representations. *Findings of EMNLP 2025*, 8867–8887. https://aclanthology.org/2025.findings-emnlp.471/
- Zhang, Y., vd. (2025). *Qwen3 Embedding: Advancing text embedding and reranking through foundation models* (arXiv:2506.05176). https://arxiv.org/abs/2506.05176
- Wang, L., vd. (2024). *Multilingual E5 text embeddings: A technical report* (arXiv:2402.05672).
- Enevoldsen, K., vd. (2025). *MMTEB: Massive multilingual text embedding benchmark* (arXiv:2502.13595).

Kurulum yaklaşık 10 dakika, analiz bilgisayar hızına göre 15–40 dakika sürer. İlk çalıştırmada modeller Hugging Face'ten indirilir (toplam yaklaşık 3,5 GB), bu yüzden internet bağlantısı gerekir.

## 1. Sanal ortam ve paketler (bir kez)

**Windows (PowerShell), proje klasöründe:**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
Sonuçların birebir aynı çıkması için analizde kullanılan sürümler `requirements-lock.txt` dosyasında sabitlidir (`python -m pip install -r requirements-lock.txt`, Python 3.14).

"Scripts çalıştırılamıyor" hatası alınırsa önce `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` çalıştırılır.

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Veri hattı

Tüm adımların sırası README'nin 10. bölümündedir. Embedding adımı:

```bash
python 05_analiz_kodu/embed_analyze.py              # vektörleri üretir (modeller indirilir)
python 05_analiz_kodu/embed_analyze.py --from_cache # kayıtlı vektörlerle, güncel havuz için analiz
```

`embed_analyze.py` varsayılan olarak üç embedding modelini sırayla çalıştırır. Yalnızca birincil modeli çalıştırmak için `--models e5` kullanılır.

| Anahtar | Model | Temel aile |
|---|---|---|
| `e5` | `intfloat/multilingual-e5-large-instruct` | XLM-RoBERTa (çok dilli) |
| `qwen3` | `Qwen/Qwen3-Embedding-0.6B` | Qwen3 (büyük dil modeli tabanlı) |
| `trmteb` | `trmteb/turkish-embedding-model-fine-tuned` | BERTurk (yalnız Türkçe) |
## 3. Çıktılar

| Yol | İçerik |
|---|---|
| `data/embeddings/<model>/<görev>.npz` | Tam boyutlu, L2-normalize vektörler (`E`), cosine benzerlik matrisi (`S`), öneri kimlikleri (`ids`) |
| `outputs/<model>/feasibility.csv` | Görev başına uzaklık dağılımı, kümeleme ve set fizibilitesi ölçüleri |
| `outputs/<model>/near_duplicates_semantic.csv` | R8 için anlamca yakın kopya adayı çiftler (elle onay) |
| `outputs/<model>/candidate_sets.csv` | Her görev için örnek homojen ve çeşitli 5'li setler |
| `outputs/<model>/plots/*.png` | PCA ve UMAP görselleri (yalnızca görsel kontrol) |
| `outputs/cross_model_agreement.csv` | Modellerin uzaklık sıralamalarındaki uyum (Spearman) |

Bütün uzaklık hesapları tam boyutlu vektörler üzerinde yapılır; PCA ve UMAP koordinatları hiçbir ölçüde kullanılmaz.
