# İdeasyon görevleri: aday görevler, öneri havuzu ve görev seçimi, öneri setleri ve ön test (v3, 07.12.2026)

Bu depo, ana deneyde kullanılacak dört ideasyon görevini seçmek için yapılan hazırlık çalışmasını içerir: 8 aday görev, üç büyük dil modeli ailesinden toplanan aday öneri havuzu, temizleme, kategori kodlaması, embedding tabanlı uzaklık analizleri, manipülasyon fizibilitesi; ardından seçilen dört görev için homojen ve çeşitli öneri setlerinin seçimi ve setleri sınayacak ön test.

**Kısa sonuç.** 8 görevin hepsinde homojen ve çeşitli öneri setleri kurulabiliyor. Görev seçimi bu yüzden alan ve yerel bilgi riski ile kategori yapısına göre yapıldı. Önerilen dört görev: **T1 Gıda, T2 Paket, T4 Bekleme, T8 Gürültü.** T3 Enerji, önerilerin %46'sı tek bir çözüm sınıfında (otomasyon) toplandığı için çıkarıldı; T6 yedek olarak tutuldu. Ayrıntı: [`01_gorevler/gorev_degerlendirmesi.md`](01_gorevler/gorev_degerlendirmesi.md), Bölüm 7.

**Öneri setleri.** Her görev için 3 öneriden oluşan bir homojen ve bir çeşitli set seçildi (her sette üç LLM ailesinden birer öneri). Setler iki embedding modelinde tutarlı; kelime, okunabilirlik, ilgililik, kalite, uygulanabilirlik, somutluk ve tonda dengeli (|SMD| ≤ 0.25). Karşılaştırma tablosu: [`outputs/setler/karsilastirma_tablosu.md`](outputs/setler/karsilastirma_tablosu.md). Setleri sınayacak çevrimiçi ön test formu ve analiz kodu hazır (Bölüm 12).

## İçindekiler
1. [Klasör yapısı](#1-klasör-yapısı)
2. [Dört görev ve ortak yapı](#2-dört-görev-ve-ortak-yapı)
3. [Literatür ve görev değerlendirmesi](#3-literatür-ve-görev-değerlendirmesi)
4. [Alternatif görevler ve kategori taksonomileri](#4-alternatif-görevler-ve-kategori-taksonomileri)
5. [Aday öneri havuzu](#5-aday-öneri-havuzu)
6. [Kayıt ve temizleme](#6-kayıt-ve-temizleme)
7. [Embedding modelleri](#7-embedding-modelleri)
8. [Tam boyutlu uzaklıklar ve görselleştirme](#8-tam-boyutlu-uzaklıklar-ve-görselleştirme)
9. [Manipülasyon fizibilitesi ve görev seçimi](#9-manipülasyon-fizibilitesi-ve-görev-seçimi)
10. [Seçilen görevlerin son kontrolü ve yan özellikler](#10-seçilen-görevlerin-son-kontrolü-ve-yan-özellikler)
11. [Set seçim algoritması ve seçilen setler](#11-set-seçim-algoritması-ve-seçilen-setler)
12. [Ön test](#12-ön-test)
13. [Yeniden üretme](#13-yeniden-üretme)

## 1. Klasör yapısı

| Yol | İçerik |
|---|---|
| `01_gorevler/gorev_metinleri.md` | 8 görevin katılımcı metni ve ortak talimat (v1.0) |
| `01_gorevler/tasks_v1.json` | Görev metinleri, üretim promptları ve taksonomiler (kodun okuduğu dosya) |
| `01_gorevler/taksonomiler.md` | Görev başına kategori taksonomisi (katılımcıya gösterilmez) |
| `01_gorevler/kodlama_kurallari.md` | Kategori sınırları için karar kuralları |
| `01_gorevler/gorev_degerlendirmesi.md` | Literatür, dört ölçüte göre değerlendirme, kodlama ve fizibilite sonuçları, görev önerisi |
| `02_promptlar/` | Modellere verilen promptlar (8 dosya) |
| `03_cevaplar/` | **Ham cevaplar**: 3 model ailesi × 8 görev × 5 deneme, elle kopyalandı (değiştirilmez) |
| `03_cevaplar_arsiv/` | Analize girmeyen, yeniden yapılmış iki deneme (bkz. 5) |
| `05_analiz_kodu/` | Tüm analiz betikleri (bkz. 13) |
| `07_puanlama/` | LLM yan özellik puanlaması: promptlar, üç ailenin cevapları, insan kontrol örneklemi |
| `08_on_test/` | Ön test: PsyToolkit form metni, yanıt sütunu anahtarı, gösterim sırası, yapay veri ve sınama sonuçları |
| `06_EMBEDDING_CALISTIRMA.md` | Embedding model seçiminin gerekçesi ve kurulum/çalıştırma |
| `data/raw/` | Ham kayıtlar: `generations.jsonl`, `suggestions_raw.csv`, `parse_report.csv`, elle verilen kararlar (`manual_flags.csv`, `r9_gorev_disi_tarama.csv`) |
| `data/cleaned/` | Temizleme çıktıları: `suggestions_flagged.csv` (tüm öneriler + bayraklar), `suggestions_cleaned.csv` (analize giren havuz), `cleaning_summary.csv`, `r8_review.csv` |
| `data/coding/` | Kategori kodları (`llm_draft_categories.csv`), insan doğrulama örneklemi (`insan_kodlama_ornegi.xlsx`), uyum raporu |
| `data/embeddings/<model>/<görev>.npz` | Tam boyutlu, L2-normalize vektörler (`E`), cosine benzerlik matrisi (`S`), öneri kimlikleri (`ids`) |
| `data/features/` | Öneri düzeyi yan özellikler (otomatik + LLM puanları) ve insan-LLM uyumu |
| `outputs/` | Analiz çıktıları: fizibilite, modeller arası uyum, görseller, çalıştırma kayıtları; `outputs/setler/` seçilen ve alternatif setler |
| `temizleme_raporu.xlsx` | İnsan okuması için temizleme raporu (`make_report.py` üretir) |
| `requirements.txt`, `requirements-lock.txt` | Paketler; analizde kullanılan sabit sürümler |

**Ham ve temiz veri ayrıdır.** `03_cevaplar/` ve `data/raw/` hiçbir aşamada elle düzeltilmez. Temizleme yalnızca `data/cleaned/` dosyalarını üretir. Çıkarılan her önerinin nedeni `drop_reason` sütununda yazar, yani her karar geri izlenebilir ve geri alınabilir.

## 2. Dört görev ve ortak yapı

Dört görev (T1 gıda israfı, T2 paket teslimatı, T3 enerji tüketimi, T4 bekleme deneyimi) ve dört alternatif görev aynı yapıda yazıldı ([`gorev_metinleri.md`](01_gorevler/gorev_metinleri.md)):
- **Ortak talimat (8 görevde aynı):** "Aşağıdaki problem için mümkün olduğunca çok, birbirinden farklı ve özgün çözüm üretin. Tek bir doğru çözüm yoktur."
- **Görev metni:** 23–32 kelime. Her metin "…sorununu düşünün" ile başlar, "…çözümler üretin" ile biter ve kolay, tek tip çözümü kapatan bir kısıt içerir (ör. "personel sayısını artırmadan").
- **Çözüm alanları metinde sayılmaz.** E-postada her görev için sayılan çözüm alanları katılımcıyı bu alanlara yönlendirmesin diye metinden çıkarıldı; yalnızca taksonomide kullanılır.
- **T3 kapsamı:** Metin yalnızca evi kapsar; e-postadaki "ev, ofis veya ortak kullanılan kapalı alanlar" daraltıldı. Gerekçe: ofis ortamı farklı alan bilgisi gerektirir, ortak alan da T8 ile örtüşür. T3 sonuçta çıkarılmaya önerildi (bkz. 9).

## 3. Literatür ve görev değerlendirmesi

[`gorev_degerlendirmesi.md`](01_gorevler/gorev_degerlendirmesi.md), Bölüm 1–5:
- **Literatür:** Problem tabanlı ıraksak düşünme görevleri (Okuda, Runco & Berger, 1991), kategori temelli fikir üretimi ve esneklik (SIAM, ikili yol modeli), örnek maruziyeti ve çeşitli örnek setleri (Nijstad vd., 2002; Siangliulue vd., 2015), kavramsal uzaklık ve fiksasyon (Chan vd., 2015; Jansson & Smith, 1991), büyük dil modelleri ve homojenleşme (Anderson vd., 2024; Doshi & Hauser, 2024; Meincke vd., 2024).
- **Dört ölçüt:** K1 alan bilgisi, K2 kültürel/yerel bilgi, K3 tek sınıfa çökme riski, K4 kategori zenginliği. 8 görev bu ölçütlerle tek tek değerlendirildi.
- **Ön sonuç:** T1, T4, T6 güçlü; T2, T3 koşullu; T5, T7 zayıf. Bu sonuç, kodlama ve fizibilite analizleriyle güncellendi (bkz. 9).

## 4. Alternatif görevler ve kategori taksonomileri

- **Alternatif görevler:** T5 günlük eşyaların kaybolması, T6 masa başında hareketsizlik, T7 açık alanlara çöp atılması, T8 ortak alanda gürültü.
- **Taksonomiler:** Her görev için 7–8 kategori ([`taksonomiler.md`](01_gorevler/taksonomiler.md)). Kodlama kuralı: belirleyici olan önerinin mekanizmasıdır, kullanılan araç değil.
- **Taksonominin havuz üzerinde sınanması:** Temizlenmiş havuzdaki her öneri taksonomiye kodlandı (`data/coding/llm_draft_categories.csv`).
  - Taslak kodlama bir büyük dil modeliyle (Claude Opus 5.5) yapıldı. Bu model aynı zamanda öneri üreten ailelerden biridir; bu yüzden taslak, insan kodlayıcıyla doğrulandı.
  - Doğrulama: 200 önerilik rastgele örneklem, taslak kodlar gizli. T1–T2'den 40'ar, T3–T8'den 20'şer öneri.
  - **Uyum: toplam κ = 0.72.** İlk iki görevden sonra kategori sınırları için karar kuralları yazıldı ([`kodlama_kurallari.md`](01_gorevler/kodlama_kurallari.md)); κ 0.62'den 0.78'e çıktı. Görev bazında sonuçlar `data/coding/uyum_raporu.csv` dosyasında.
- **Taksonomi bulguları:**
  - Bütün görevler en az 4 kategoriye açılıyor (en az 10 öneri içeren kategori sayısı 4–7).
  - T3'te önerilerin %46'sı tek kategoride (otomasyon); T3 insan kodlamasında da en düşük uyumlu görev (κ = 0.44).
  - T6 taksonomisinde egzersiz kategorisi eksik (önerilerin %16'sı taksonomi dışında); EGZERSIZ kategorisi eklenmeli.
  - Ayrıntı: `gorev_degerlendirmesi.md`, Bölüm 6.

## 5. Aday öneri havuzu

- **Model aileleri (3):** ChatGPT (GPT-6), Claude (Opus 5.5), Gemini (4 Hydrogen). Model adları, üretimi yapan kişinin sohbet ekranındaki model seçicide gördüğü adlardır.
- **Prompt:** Katılımcı metniyle aynı problem tanımı ([`02_promptlar/`](02_promptlar/)). Modele çeşitli veya homojen öneri üretmesi söylenmez; yalnızca 20 öneri, her öneride tek fikir, 1–2 cümle, numaralı liste ve Türkçe istenir.
- **Deneme:** Her görev ve her model için 5 deneme. Her deneme yeni bir sohbette yapıldı, böylece model önceki cevabını görmedi. Toplam: 3 × 8 × 5 × 20 = 2400 ham öneri.
- **Tarih:** 21–22.11.2026; yeniden yapılan bir deneme 24.11.2026.
- **Yeniden yapılan denemeler (arşivde, analize girmez):**
  - Gemini T1: ilk deneme "Otomatik" model ayarıyla yapıldığı için, yani hangi modelin cevap verdiği belirsiz olduğu için, sabit modelle yeniden yapıldı.
  - ChatGPT T4 deneme 5: dosyaya yanlışlıkla başka bir denemenin cevabı yapıştırılmıştı (R0 kuralı yakaladı).
- **Sonuç:** Temizlemeden sonra görev başına **190–230 geçerli öneri** (toplam 1699). Her görevde üç modelin katkısı dengeli (54–87 öneri/model).

## 6. Kayıt ve temizleme

**Kayıt.** `data/raw/generations.jsonl` dosyasında her deneme için bir satır bulunur: `generation_id`, `task_id`, model ailesi, model adı ve sürümü, tarih-saat, arayüz, parametreler, prompt, istenen ve ayrıştırılan öneri sayısı, sohbet paylaşım linki, ham cevap metni. Üretim web sohbet arayüzlerinde yapıldı; temperature gibi örnekleme ayarları arayüzde değiştirilemediği için kayıtta `"arayüz varsayılanı (ayarlanamaz)"` olarak geçer.

**Kimlikler:**
- `task_id`: ör. `T1_gida`
- `generation_id`: ör. `T1_gida__Claude__d3` (Claude'un T1'deki 3. denemesi)
- `suggestion_id`: ör. `T1_gida__Claude__d3__07` (o denemenin 7. önerisi)

**Temizleme kuralları** (`05_analiz_kodu/clean_pool.py`, aynı numaralarla). Bir öneri, takıldığı ilk kuraldan çıkarılır.

| Kural | Neyi yakalar | Ölçüt | Karar |
|---|---|---|---|
| R0 Yanlış yapıştırma | Bir denemenin cevabının başka bir denemeyle birebir aynı olması | Ham cevap metni karakter karakter aynı | Denemenin tamamı çıkar, deneme yeniden yapılır |
| R1 Biçim normalleştirme | Numara, madde işareti, markdown kalın yazı, öneriyi saran tırnak, fazla boşluk, ChatGPT'nin baştaki "**Başlık:**" etiketi | Biçimsel | Öneri çıkmaz; yalnızca `text_clean` düzeltilir, ham metin `text_raw`'da durur |
| R2 Çok kısa | Anlamlı çözüm içermeyen öneri | < 4 kelime | Çıkar |
| R3 Aşırı uzun | Tek fikir yerine açıklama veya birden çok fikir | > 45 kelime çıkar; 30–45 kelime uyarı | Çıkar / uyar |
| R4 Türkçe değil | Başka dilde cevap | Türkçe karakter, ek veya işlev sözcüğü yok | Çıkar |
| R5 Meta / anlamsız | "İşte öneriler:" gibi giriş cümleleri, sorular, anlamsız diziler | Kalıp eşleşmesi | Çıkar |
| R6 Birebir kopya | Aynı görevde aynı öneri | Küçük harf ve noktalama kaldırılınca aynı | İlk görülen kalır |
| R7 Sözcüksel yakın kopya | Birkaç kelimesi değişmiş aynı cümle | `rapidfuzz token_sort_ratio ≥ 90` | İlk görülen kalır |
| R8 Anlamsal yakın kopya | Farklı kelimelerle yazılmış aynı fikir | Aşağıda | Elle onay; her gruptan ilk görülen kalır |
| R9 Görev dışı | Görevi yanlış yorumlayan öneriler | Görevin tipik profiline en uzak 12 öneri/görev elle okundu | Elle karar |

**R8'in ayrıntısı:**
- Her embedding modelinde, görev içindeki cosine benzerlik dağılımının en üst %0,5'lik dilimindeki çiftler aday olarak listelendi. Sabit bir eşik yerine model-özgü eşik kullanıldı, çünkü aynı cosine değeri modeller arasında farklı anlama gelir.
- Yalnızca **üç modelin de** işaretlediği çiftler alındı ve birbirine bağlı çiftler 294 grupta toplandı.
- Her grup okundu. 284 grupta öneriler aynı fikrin farklı yazılışıydı. 10 grupta zincirleme yüzünden karışan farklı fikirler alt gruplara ayrıldı.
- Kararlar: `data/cleaned/r8_review.csv`. Aday listeleri: `outputs/r8_aday_ciftler/`. Kararların taslağı bir büyük dil modeliyle hazırlandı, ardından elle kontrol edildi.

**Eşikler** veri görülmeden önce belirlendi (R3, R7) ya da model-özgü olarak dağılıma göre tanımlandı (R8). Her görevde aynı kurallar uygulandı.

**Sonuç:**

| Görev | Ham | R6 | R7 | R8 | Kalan |
|---|---|---|---|---|---|
| T1 Gıda | 300 | 4 | 22 | 84 | 190 |
| T2 Paket | 300 | 3 | 1 | 69 | 227 |
| T3 Enerji | 300 | 2 | 7 | 85 | 206 |
| T4 Bekleme | 300 | 0 | 2 | 90 | 208 |
| T5 Kayıp eşya | 300 | 2 | 5 | 63 | 230 |
| T6 Hareket | 300 | 11 | 18 | 70 | 201 |
| T7 Çöp | 300 | 0 | 6 | 73 | 221 |
| T8 Gürültü | 300 | 8 | 12 | 64 | 216 |
| **Toplam** | **2400** | **30** | **73** | **598** | **1699** |

- R0: ilk kayıtta bir yapıştırma hatası yakalandı; deneme yeniden yapıldıktan sonra R0 bulgusu kalmadı.
- R2–R5 hiçbir öneriyi yakalamadı: tüm öneriler 6–30 kelime, Türkçe ve gerçek birer öneri.
- R9: 96 öneri elle okundu, görev dışı öneri bulunmadı (`data/raw/r9_gorev_disi_tarama.csv`).
- Kopyaların çoğu, aynı modelin ayrı denemelerde aynı fikri tekrarlamasından geliyor.
- Çıkarılan her öneri, kuralı ve tutulan karşılığı `temizleme_raporu.xlsx` dosyasında listelenir.

## 7. Embedding modelleri

Üç ayrı temel aile kullanıldı. Hiçbiri bir diğerinin checkpoint'i değil. Gerekçe ve kaynaklar: [`06_EMBEDDING_CALISTIRMA.md`](06_EMBEDDING_CALISTIRMA.md), Bölüm 0.

| Rol | Model | Temel aile | TR-MTEB ort. / STS | MMTEB ort. |
|---|---|---|---|---|
| Birincil | `intfloat/multilingual-e5-large-instruct` | XLM-RoBERTa | 65.92 / 81.23 | 63.22 |
| İkinci aile | `Qwen/Qwen3-Embedding-0.6B` | Qwen3 (büyük dil modeli tabanlı) | değerlendirilmemiş | 64.33 |
| Türkçe kontrol | `trmteb/turkish-embedding-model-fine-tuned` | BERTurk | 63.42 / 78.44 | — |

- TR-MTEB, Türkçe embedding benchmark'ıdır (Baysan & Güngör, 2025). MMTEB değerleri Qwen3 Embedding teknik raporundan alındı.
- TR-MTEB'de ortalamada birinci olan `multilingual-e5-large`, E5-large-instruct ile aynı temel modelden (XLM-RoBERTa) geldiği için ayrı bir aile sayılmadı.
- Model sürümleri (commit hash) kodda sabitlidir. Her çalıştırmada `outputs/embedding_run_log.json` kaydı yazılır: model, sürüm, girdi talimatı, kütüphane sürümleri, tarih.
- Modeller arası uyum (öneri çiftlerinin uzaklık sıralamaları, Spearman): 0.51–0.80 (`outputs/cross_model_agreement.csv`). Bu yüzden kararlar tek modele değil, üç modelde tutarlılığa dayandırıldı.

## 8. Tam boyutlu uzaklıklar ve görselleştirme

- Her model ve görev için tam boyutlu (1024 veya 768) L2-normalize vektörler ve cosine benzerlik matrisi `data/embeddings/<model>/<görev>.npz` dosyalarında.
- **Bütün uzaklık hesapları bu tam boyutlu vektörlerle yapıldı:** R8, kategori ayrışması, modeller arası uyum, set kurma ve fizibilite.
- PCA ve UMAP yalnızca `outputs/<model>/plots/` altındaki görseller için kullanıldı. Noktalar taslak kategoriye göre renklendirildi. 2B koordinatlar hiçbir hesaba girmez.

## 9. Manipülasyon fizibilitesi ve görev seçimi

**Yöntem** (`05_analiz_kodu/fizibilite.py`; ayrıntı `gorev_degerlendirmesi.md`, Bölüm 7). Set büyüklüğü 5.
- Üç modelin uzaklık matrisleri standardize edilip ortalaması alındı; setler bu ortak uzaklıkla kuruldu ve her modelde ayrı sınandı.
- **Homojen set:** Rastgele setlerin en sıkı %10'unun içinde kalan set. Aynı fikrin farklı yazılışlarını dışlamak için setteki hiçbir çift, görevin en benzer %3'lük diliminde olamaz.
- **Çeşitli set:** Her üyesi farklı bir taksonomi kategorisinden gelen ve rastgele setlerin en geniş %10'unun içinde kalan set.
- Setler örtüşmesiz kuruldu: bir öneri yalnızca bir sette yer alabilir.

**Sonuç:**

| Görev | Homojen set | Çeşitli set | Üç modelde geçerli | En büyük kategori | κ | Öneri |
|---|---|---|---|---|---|---|
| T1 Gıda | 30 | 14 | %93–100 | %24 | 0.50* | **Al** |
| T2 Paket | 38 | 16 | %81–100 | %29 | 0.64* | **Al** |
| T3 Enerji | 33 | 13 | %85–94 | **%46** | 0.44 | Çıkar |
| T4 Bekleme | 34 | 14 | %86–94 | %25 | 0.76 | **Al** |
| T5 Kayıp eşya | 40 | 20 | %85–92 | %33 | 0.69 | Çıkar |
| T6 Hareket | 35 | 13 | %83–94 | %25 (%16 taksonomi dışı) | 0.73 | Yedek |
| T7 Çöp | 35 | 11 | %89–100 | %28 | 0.88 | Çıkar |
| T8 Gürültü | 33 | 12 | %92–100 | %33 | 0.82 | **Al** |

\* T1 ve T2 karar kuralları yazılmadan önce kodlandı.

- **Hiçbir görev tek bir sıkı kümeye çökmüyor.** Her görevde en az 30 homojen ve 11 çeşitli set kurulabiliyor; homojen ve çeşitli setler arasındaki fark yaklaşık 5 standart sapma. Fizibilite görevleri birbirinden ayırmadığı için seçim öteki ölçütlerle yapıldı.
- **T3 çıkarıldı:** Önerilerin %46'sı tek bir çözüm sınıfında; kategoriler hem embedding uzayında hem insan kodlamasında en zayıf ayrışan görev.
- **T5 çıkarıldı:** Teknoloji ekseni baskın (takip + uyarı = %51).
- **T7 çıkarıldı:** Yerel bilgi riski (belediye, ceza, depozito) ve en az çeşitli set.
- **T8, T3'ün yerine alındı:** Kategoriler en iyi ayrışan görev ve alan/yerel bilgi riski düşük.
- **T6 yedek:** Taksonomiye EGZERSIZ kategorisi eklenirse T2'nin yerine geçebilir.

Bu bölümdeki 5'li setler yalnızca fizibilite içindir (`outputs/fizibilite/setler.csv`). Deneyde kullanılacak 3'lü setler Bölüm 11'de.

## 10. Seçilen görevlerin son kontrolü ve yan özellikler

**Havuz.** Dört görevde 841 öneri (T1 190, T2 227, T4 208, T8 216). Ayrıştırmada tırnakla başlayan 4 önerinin baştaki tırnağı siliniyordu; düzeltildi (`common.py`), başka öneri değişmedi.

**Model ailesi stili.** Cümle biçimi hangi ailenin yazdığını ele veriyor (ChatGPT çoğunlukla "…-ebilir", Claude ve Gemini emir kipi; Gemini daha uzun). Metinler yeniden yazılmadı; bunun yerine **her sette üç aileden birer öneri** var. Böylece stil karışımı iki koşulda aynı.

**Yan özellikler** (`05_analiz_kodu/puanlama.py`, çıktı `data/features/oneri_ozellikleri.csv`):
- Otomatik: kelime sayısı, Ateşman okunabilirlik puanı, görev metnine embedding benzerliği.
- LLM puanları (1–7): ilgililik, kalite (etkililik), uygulanabilirlik, somutluk, duygusal ton. ChatGPT, Claude ve Gemini her öneriyi ayrı ayrı puanladı (promptlar `07_puanlama/promptlar/`, cevaplar `07_puanlama/cevaplar/`); üç ailenin ortalaması kullanıldı.
- Puanlayıcılar arası güvenirlik: ICC(2,3) = 0.74–0.95. Bir ailenin kendi önerilerini kayırdığına dair belirgin bir örüntü yok.
- **İnsan kontrolü:** 40 öneri (görev başına 10) elle puanlandı (`07_puanlama/insan_puanlama_ornegi.xlsx`). İnsan ile LLM ortalaması arasındaki uyum (`data/features/insan_llm_uyumu.csv`):

| Boyut | Spearman ρ | Ort. mutlak fark |
|---|---|---|
| İlgililik | 0.78 | 0.47 |
| Kalite | 0.90 | 0.54 |
| Uygulanabilirlik | 0.86 | 0.58 |
| Somutluk | 0.87 | 0.48 |
| Ton | 0.63 | 0.21 |

Tonda korelasyon daha düşük, çünkü önerilerin çoğu nötr ve puan aralığı dar (mutlak fark en küçük olan boyut). LLM puanları yan özellik dengesi için yeterli bulundu.

## 11. Set seçim algoritması ve seçilen setler

Kod: `05_analiz_kodu/setler.py` (seçim) ve `05_analiz_kodu/set_rapor.py` (rapor). Çıktılar `outputs/setler/`.

**Uzaklık.** Bütün uzaklıklar tam boyutlu vektörlerden cosine uzaklığı. Seçimde üç modelin görev içinde standardize edilmiş uzaklıklarının ortalaması (ortak uzaklık) kullanıldı; her set ayrıca her modelde ayrı ölçüldü.

**Aday setler.** Set büyüklüğü 3; her sette ChatGPT, Claude ve Gemini'den birer öneri. Görevdeki bütün aile-dengeli üçlüler (görev başına 250–430 bin) tarandı.
- **Homojen set:** Üç çiftin hepsi görevin en yakın %15'lik diliminde, ama hiçbir çift en yakın %3'lük dilimde değil. Bu alt sınır aynı fikrin farklı yazılışlarını dışlar (eşik elle kontrol edildi). Üç öneri aynı kategoriden.
- **Çeşitli set:** Üç çiftin hepsi en uzak %20'lik dilimde ve üç öneri üç farklı kategoriden. Ortalama değil **en kısa çift uzaklığı** büyütüldü; böylece "iki yakın öneri + bir aşırı uzak öneri" yapısındaki setler elenir.
- **Model tutarlılığı:** Homojen set hem E5'te hem Qwen3'te bütün üçlülerin en sıkı %10'unda, çeşitli set ikisinde de en geniş %10'unda olmalı. Modellerin anlaşmadığı setler aday olmaktan çıkar.
- Aynı görevin homojen ve çeşitli setinde aynı fikrin yazılışları bulunamaz (katılımcı iki seti de görecek).

**Yan özellik dengesi.** Homojen ve çeşitli set arasında standartlaştırılmış ortalama fark (|SMD|) kelime, okunabilirlik, ilgililik, kalite, uygulanabilirlik, somutluk ve tonda ≤ 0.30 olmalı. Seçilen çiftlerde en büyük |SMD| 0.25. Aile dağılımı tasarım gereği iki sette aynı.

**İki önemli karar:**
1. *Görev metnine benzerlik dengelenmedi, yalnızca raporlandı.* Görev metni uzayın merkezinde, çeşitli setler tanım gereği merkezden uzak; bunu eşitlemek manipülasyonu zayıflatır. İlgililik LLM puanıyla dengelendi.
2. *Tipiklik karıştırıcısı.* Algoritmanın ilk hâli homojen setleri kalabalık (tipik fikir) bölgelerden, çeşitli setleri kenardaki (sıra dışı) önerilerden seçiyordu; merkezilik farkı 1.4–1.8 SD idi. Bu durumda çeşitlilik ile özgünlük birbirine karışır. Merkezilik (bir önerinin havuzdaki diğer önerilere ortalama uzaklığı) seçim ölçütü yapıldı: dengeli çiftler arasından merkezilik farkı en küçük olan seçildi. Seçilen çiftlerde fark 0.00–0.64 SD.

**İkinci model kontrolü.** Seçilen 8 set E5 ve Qwen3'te tutarlı. BERTurk iki çeşitli seti (T1, T4) %77–82'lik dilimde görüyor; uyuşmazlığa yol açan çiftlerde ortak sözcükler var (BERTurk sözcük örtüşmesine daha duyarlı). Ayrıntı `model_uyusmazliklari.csv`.

**En yakın komşu (EYK) yanlılık kontrolü.** Sabitlenme ileride "katılımcının fikrinin setteki en yakın öneriye uzaklığı" ile ölçülürse, çeşitli set uzayın daha geniş bir bölümünü kapsadığı için her fikir ona geometrik olarak daha yakın çıkabilir. Bunu sınamak için setlerde olmayan havuz önerileri referans fikir olarak kullanıldı (`eyk_yanlilik.csv`):
- Referans fikirler çoğunlukla çeşitli sete daha yakın: dz çoğu görev ve modelde +0.3 ile +0.8 arası (T4'te E5 ve Qwen3'te, T1'de BERTurk'te fark yok); referansların %50–79'u çeşitli sete daha yakın.
- Ortalama uzaklıkta sistematik bir fark yok.
- **Öneri:** Ana deneyde ham EYK uzaklığı doğrudan karşılaştırılmamalı; bu geometrik taban farkına göre düzeltilmiş bir ölçü (ör. katılımcı fikrinin EYK uzaklığı eksi havuz fikirlerinin aynı sete ortalama EYK uzaklığı) ya da ortalama uzaklık kullanılmalı.

**Seçilen setler.** Görev başına bir homojen ve bir çeşitli set (toplam 8):

| Görev | Homojen set kategorileri | Çeşitli set kategorileri |
|---|---|---|
| T1 Gıda | PLAN / PLAN / PLAN | TAKIP / PLAN / SAKLA |
| T2 Paket | ZAMAN / ZAMAN / ZAMAN | ZAMAN / KUTU / NOKTA |
| T4 Bekleme | ORTAM / ORTAM / ORTAM | FAALIYET / SUREC / ORTAM |
| T8 Gürültü | BOLGE / BOLGE / BOLGE | AKUSTIK / REZERVASYON / KURAL |

Öneri metinleri, her modeldeki ortalama/en kısa/en uzun çift uzaklığı, yüzdelikler, kategori dağılımı ve yan özellik ortalamaları: [`outputs/setler/karsilastirma_tablosu.md`](outputs/setler/karsilastirma_tablosu.md). Görev başına 3–4 alternatif çift ayrı tutuldu (`setler.csv`, `set_olcumleri.csv`, `denge.csv`; `durum` sütunu `secilen` / `alternatif_k`).

## 12. Ön test

**Form** (`08_on_test/psytoolkit_anket.txt`, PsyToolkit). Metin `on_test.py form` ile koddan üretilir; her yanıt sütununun hangi set, öneri ve ölçüme ait olduğu `08_on_test/anahtar.csv` dosyasında.
- Onam, uygunluk (ana deneye katılmamış olmak, ana dili Türkçe), yaş.
- Ölçütleri tanımlayan bir yönerge sayfası; ardından 8 set sayfası **rastgele sırada**. Set türü katılımcıya söylenmez. Set içindeki öneri sırası sabit bir tohumla karıştırıldı.
- Her sayfada problem metni ve üç öneri.
  - Set düzeyi **algılanan çeşitlilik**: 3 madde (1'i ters), 7'li katılım ölçeği.
  - Öneri düzeyi: ilgililik, kalite, uygulanabilirlik, somutluk, anlaşılırlık, ton (1–7, uçlar etiketli). Her sorunun altında ölçütün kısa tanımı var; tanımlar LLM puanlama promptlarındakiyle aynı.
- İki dikkat kontrol maddesi.
- Form PsyToolkit'te derlendi ve bir deneme yanıtıyla sınandı; dışa aktarılan veri analiz koduyla eksiksiz okundu.

**Analiz** (`python 05_analiz_kodu/on_test.py analiz 08_on_test/data.csv`, çıktı `08_on_test/sonuclar/rapor.md`):
- Dışlama: onam yok, uygun değil, dikkat kontrolü başarısız ya da eksik yanıt.
- Görev başına çeşitli − homojen farkı: d_av (birincil; Lakens, 2013) ve d_z, katılımcılar üzerinden bootstrap güven aralıkları.
- Karar ölçütleri: algılanan çeşitlilikte d_av ≥ 0.80 (%95 GA); her yan özellikte |d_av| < 0.30. Anlamlı olmayan bir fark eşitlik kanıtı sayılmaz: yan özelliklerde %90 GA'nın tamamen ±0.30 içinde kalıp kalmadığı (TOST mantığı) ayrıca raporlanır.
- Algılanan çeşitlilik ölçeği için Cronbach α.
- Kod yapay veriyle sınandı (`on_test.py simule`, sonuç `08_on_test/sonuclar_simule/`).

**Güç notu.** 20–30 katılımcıda %90 GA yaklaşık ±0.35 genişliğinde; yan özelliklerde eşdeğerliğin istatistiksel olarak gösterilmesi büyük olasılıkla mümkün olmayacak. Gerçek fark sıfırken bile 28 karşılaştırmanın birkaçında rastlantıyla |d| > 0.30 çıkabilir (yapay veride 6/28). Karar nokta tahmini ile güven aralığı birlikte yorumlanarak verilmeli; ölçütü karşılamayan bir set için alternatif çift (Bölüm 11) kullanılabilir.

**Durum:** Form ve analiz kodu hazır; veri toplama henüz başlamadı.

## 13. Yeniden üretme

Kurulum: [`06_EMBEDDING_CALISTIRMA.md`](06_EMBEDDING_CALISTIRMA.md) (Python 3.14; sabit sürümler `requirements-lock.txt`).

```bash
python 05_analiz_kodu/parse_manual.py               # 03_cevaplar -> data/raw
python 05_analiz_kodu/clean_pool.py                 # data/raw -> data/cleaned (R0–R9)
python 05_analiz_kodu/make_report.py                # -> temizleme_raporu.xlsx
python 05_analiz_kodu/embed_analyze.py              # vektörleri üretir (modeller indirilir, ~3,5 GB)
python 05_analiz_kodu/embed_analyze.py --from_cache # kayıtlı vektörlerle, güncel havuz için analiz
python 05_analiz_kodu/kodlama.py ozet               # kategori dağılımı ve ayrışma
python 05_analiz_kodu/kodlama.py uyum               # insan-taslak kodlama uyumu (κ)
python 05_analiz_kodu/fizibilite.py                 # homojen/çeşitli set fizibilitesi
python 05_analiz_kodu/puanlama.py hazirla           # LLM puanlama promptları
python 05_analiz_kodu/puanlama.py oku               # LLM cevaplarını okur
python 05_analiz_kodu/puanlama.py otomatik          # kelime, Ateşman, görev benzerliği
python 05_analiz_kodu/puanlama.py birlestir         # -> data/features/oneri_ozellikleri.csv
python 05_analiz_kodu/puanlama.py insan_uyum        # insan-LLM puan uyumu
python 05_analiz_kodu/setler.py                     # set seçimi -> outputs/setler/
python 05_analiz_kodu/set_rapor.py                  # model uyuşmazlığı, EYK kontrolü, karşılaştırma tablosu
python 05_analiz_kodu/on_test.py form               # PsyToolkit form metni + anahtar
python 05_analiz_kodu/on_test.py analiz 08_on_test/data.csv   # ön test analizi
```

- `parse_manual.py` ve `clean_pool.py` aynı girdiden her zaman aynı çıktıyı üretir.
- R8 ve R9 kararları elle verilmiştir ve `data/raw/manual_flags.csv` dosyasından okunur.
- Embedding vektörleri ilk kez 2297 önerilik havuz (R8 öncesi) için üretildi; sonraki analizler bu vektörleri güncel havuza göre süzer (`--from_cache`).
