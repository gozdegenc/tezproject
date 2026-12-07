# Seçilen öneri setleri: karşılaştırma tablosu

Her görev için bir homojen ve bir çeşitli set (3'er öneri, üç LLM ailesinden birer öneri). Uzaklıklar tam boyutlu embedding vektörlerinden hesaplanan cosine uzaklığıdır. Yüzdelik: setin ortalama çift uzaklığının (MPD), görevdeki bütün aile-dengeli üçlülerin MPD dağılımındaki yeri. Alternatif setler `setler.csv` ve `set_olcumleri.csv` dosyalarında.

## T1 Evde gıda israfının azaltılması

**Homojen set**

| Aile | Kategori | Öneri |
|---|---|---|
| ChatGPT | PLAN | Evde hâlihazırda bulunan ürünleri dikkate alarak gereksiz satın almaları önleyen bir alışveriş listesi sistemi geliştirilebilir. |
| Claude | PLAN | Alışverişten önce dolabı, buzdolabını ve kileri kontrol edip yalnızca eksikleri içeren bir liste hazırlayın. |
| Gemini | PLAN | Market alışverişine çıkmadan önce buzdolabının fotoğrafını çekerek evde zaten var olan ürünleri tekrar satın almayı önleyin. |

**Çeşitli set**

| Aile | Kategori | Öneri |
|---|---|---|
| ChatGPT | TAKIP | Evde yaşayan herkesin yiyeceklerin tüketildiğini veya bittiğini işaretleyebildiği ortak bir mobil liste oluşturulabilir. |
| Claude | PLAN | Büyük boy indirimli paketler yerine gerçekten tüketebileceğiniz miktarda ürün satın alın. |
| Gemini | SAKLA | Meyve ve sebzeleri birbirini olgunlaştırıp çürütmemeleri için etilen gazı yayanlar (elma, muz gibi) ve hassas olanlar şeklinde ayrı bölmelerde saklayın. |

| Ölçüm | Homojen | Çeşitli |
|---|---|---|
| Kategori sayısı | 1 | 3 |
| Kategori dağılımı | PLAN / PLAN / PLAN | TAKIP / PLAN / SAKLA |
| E5 ort. çift uzaklığı | 0.075 | 0.145 |
| E5 en kısa çift | 0.065 | 0.140 |
| E5 en uzun çift | 0.081 | 0.149 |
| E5 yüzdelik | 0.3 | 94.0 |
| Qwen3 ort. çift uzaklığı | 0.315 | 0.533 |
| Qwen3 en kısa çift | 0.282 | 0.509 |
| Qwen3 en uzun çift | 0.351 | 0.558 |
| Qwen3 yüzdelik | 1.3 | 91.6 |
| BERTurk ort. çift uzaklığı | 0.299 | 0.623 |
| BERTurk en kısa çift | 0.286 | 0.590 |
| BERTurk en uzun çift | 0.319 | 0.682 |
| BERTurk yüzdelik | 0.1 | 77.4 |
| Kelime (ort.) | 15.00 | 14.67 (\|SMD\| = 0.12) |
| Okunabilirlik (Ateşman) (ort.) | 37.44 | 35.13 (\|SMD\| = 0.15) |
| İlgililik (ort.) | 6.33 | 6.44 (\|SMD\| = 0.25) |
| Kalite (ort.) | 5.56 | 5.56 (\|SMD\| = 0.00) |
| Uygulanabilirlik (ort.) | 6.11 | 5.78 (\|SMD\| = 0.24) |
| Somutluk (ort.) | 5.33 | 5.44 (\|SMD\| = 0.14) |
| Duygusal ton (ort.) | 4.22 | 4.22 (\|SMD\| = 0.00) |
| Görev metnine benzerlik (rapor) (ort.) | -0.09 | -0.27 (\|SMD\| = 0.20) |
| Merkezilik / sıra dışılık (rapor) (ort.) | -0.09 | 0.14 (\|SMD\| = 0.64) |

## T2 Evde olunmadığında paket teslimatı

**Homojen set**

| Aile | Kategori | Öneri |
|---|---|---|
| ChatGPT | ZAMAN | Müşterilerin evde bulunabilecekleri saat aralıklarını seçebilecekleri bir sistem geliştirilebilir. |
| Claude | ZAMAN | Alıcı, sipariş sırasında evde olacağı iki saatlik bir teslimat aralığını seçebilsin. |
| Gemini | ZAMAN | Sipariş sırasında alıcıya 30 dakikalık dar teslimat zaman aralıkları seçme imkânı sunan dinamik bir randevu sistemi kurmak. |

**Çeşitli set**

| Aile | Kategori | Öneri |
|---|---|---|
| ChatGPT | ZAMAN | Kullanıcı, kuryenin konumunu gerçek zamanlı izleyerek teslimat saatini önceden öğrenebilir. |
| Claude | KUTU | Apartman girişlerine veya site içlerine şifreyle açılan akıllı paket dolapları yerleştirilsin. |
| Gemini | NOKTA | Metro istasyonları, benzin istasyonları ve alışveriş merkezleri gibi sık kullanılan güzergahlara soğutmalı ve standart bölmeli ortak kargo otomatları yerleştirmek. |

| Ölçüm | Homojen | Çeşitli |
|---|---|---|
| Kategori sayısı | 1 | 3 |
| Kategori dağılımı | ZAMAN / ZAMAN / ZAMAN | ZAMAN / KUTU / NOKTA |
| E5 ort. çift uzaklığı | 0.073 | 0.126 |
| E5 en kısa çift | 0.065 | 0.116 |
| E5 en uzun çift | 0.078 | 0.140 |
| E5 yüzdelik | 2.2 | 97.3 |
| Qwen3 ort. çift uzaklığı | 0.293 | 0.540 |
| Qwen3 en kısa çift | 0.241 | 0.505 |
| Qwen3 en uzun çift | 0.328 | 0.572 |
| Qwen3 yüzdelik | 1.8 | 98.9 |
| BERTurk ort. çift uzaklığı | 0.380 | 0.659 |
| BERTurk en kısa çift | 0.371 | 0.545 |
| BERTurk en uzun çift | 0.396 | 0.755 |
| BERTurk yüzdelik | 3.7 | 96.7 |
| Kelime (ort.) | 12.33 | 13.33 (\|SMD\| = 0.23) |
| Okunabilirlik (Ateşman) (ort.) | 29.49 | 32.45 (\|SMD\| = 0.19) |
| İlgililik (ort.) | 6.33 | 6.33 (\|SMD\| = 0.00) |
| Kalite (ort.) | 5.44 | 5.44 (\|SMD\| = 0.00) |
| Uygulanabilirlik (ort.) | 4.78 | 4.89 (\|SMD\| = 0.09) |
| Somutluk (ort.) | 4.89 | 4.89 (\|SMD\| = 0.00) |
| Duygusal ton (ort.) | 4.00 | 4.00 (\|SMD\| = 0.00) |
| Görev metnine benzerlik (rapor) (ort.) | -0.71 | -1.43 (\|SMD\| = 0.83) |
| Merkezilik / sıra dışılık (rapor) (ort.) | 0.43 | 0.43 (\|SMD\| = 0.00) |

## T4 Bekleme deneyiminin iyileştirilmesi

**Homojen set**

| Aile | Kategori | Öneri |
|---|---|---|
| ChatGPT | ORTAM | Bekleme alanlarının sıcaklığı ve havalandırması otomatik olarak düzenlenerek ortam konforu artırılabilir. |
| Claude | ORTAM | Bekleme alanına yeterli ve rahat oturma yerleri koyun. |
| Gemini | ORTAM | Bekleme alanına canlı iç mekan bitkileri yerleştirerek ortamın havasını tazeleyin ve psikolojik olarak sakinleştirici bir atmosfer yaratın. |

**Çeşitli set**

| Aile | Kategori | Öneri |
|---|---|---|
| ChatGPT | FAALIYET | Ekranlarda kısa, eğitici ve eğlenceli içerikler yayınlanabilir. |
| Claude | SUREC | Gelen kişiyi işlem türüne göre doğru sıraya yönlendiren bir ön yönlendirme ekranı veya tabelası koyun. |
| Gemini | ORTAM | Bekleme alanında yerel sanatçıların eserlerini sergileyerek mekânı küçük bir sanat galerisine dönüştürün. |

| Ölçüm | Homojen | Çeşitli |
|---|---|---|
| Kategori sayısı | 1 | 3 |
| Kategori dağılımı | ORTAM / ORTAM / ORTAM | FAALIYET / SUREC / ORTAM |
| E5 ort. çift uzaklığı | 0.088 | 0.152 |
| E5 en kısa çift | 0.080 | 0.143 |
| E5 en uzun çift | 0.093 | 0.159 |
| E5 yüzdelik | 1.7 | 95.3 |
| Qwen3 ort. çift uzaklığı | 0.326 | 0.541 |
| Qwen3 en kısa çift | 0.284 | 0.470 |
| Qwen3 en uzun çift | 0.360 | 0.584 |
| Qwen3 yüzdelik | 1.4 | 90.2 |
| BERTurk ort. çift uzaklığı | 0.422 | 0.664 |
| BERTurk en kısa çift | 0.388 | 0.650 |
| BERTurk en uzun çift | 0.458 | 0.679 |
| BERTurk yüzdelik | 2.5 | 82.0 |
| Kelime (ort.) | 12.00 | 11.33 (\|SMD\| = 0.18) |
| Okunabilirlik (Ateşman) (ort.) | 39.47 | 41.74 (\|SMD\| = 0.12) |
| İlgililik (ort.) | 5.56 | 5.56 (\|SMD\| = 0.00) |
| Kalite (ort.) | 4.22 | 4.33 (\|SMD\| = 0.12) |
| Uygulanabilirlik (ort.) | 5.67 | 5.78 (\|SMD\| = 0.15) |
| Somutluk (ort.) | 4.67 | 4.67 (\|SMD\| = 0.00) |
| Duygusal ton (ort.) | 5.00 | 5.11 (\|SMD\| = 0.18) |
| Görev metnine benzerlik (rapor) (ort.) | -0.52 | -1.25 (\|SMD\| = 0.82) |
| Merkezilik / sıra dışılık (rapor) (ort.) | 0.26 | 0.41 (\|SMD\| = 0.38) |

## T8 Ortak kullanım alanlarında gürültünün azaltılması

**Homojen set**

| Aile | Kategori | Öneri |
|---|---|---|
| ChatGPT | BOLGE | Oturma düzeni değiştirilerek karşılıklı konuşan gruplar arasında daha fazla mesafe oluşturulabilir. |
| Claude | BOLGE | Masa düzenini, kişiler birbirine doğrudan bakıp konuşmayacak biçimde sırt sırta veya çapraz kurun. |
| Gemini | BOLGE | Konuşma gruplarının oluşmasını teşvik eden büyük ortak masalar yerine daha fazla tek kişilik çalışma istasyonu düzenleyebilirsiniz. |

**Çeşitli set**

| Aile | Kategori | Öneri |
|---|---|---|
| ChatGPT | AKUSTIK | Ortama yerleştirilen akustik paravanlarla sesin uzak mesafelere yayılması sınırlandırılabilir. |
| Claude | REZERVASYON | Ekip toplantıları ve grup çalışmaları için saatlik olarak ayrılabilen küçük toplantı odaları açın. |
| Gemini | KURAL | Alanı kullanan herkesin uyması gereken temel ses görgü kurallarını içeren kısa bir rehberi masa üstü QR kodlarıyla paylaşın. |

| Ölçüm | Homojen | Çeşitli |
|---|---|---|
| Kategori sayısı | 1 | 3 |
| Kategori dağılımı | BOLGE / BOLGE / BOLGE | AKUSTIK / REZERVASYON / KURAL |
| E5 ort. çift uzaklığı | 0.079 | 0.146 |
| E5 en kısa çift | 0.062 | 0.137 |
| E5 en uzun çift | 0.090 | 0.153 |
| E5 yüzdelik | 1.7 | 96.5 |
| Qwen3 ort. çift uzaklığı | 0.333 | 0.540 |
| Qwen3 en kısa çift | 0.327 | 0.504 |
| Qwen3 en uzun çift | 0.340 | 0.573 |
| Qwen3 yüzdelik | 7.4 | 96.1 |
| BERTurk ort. çift uzaklığı | 0.392 | 0.661 |
| BERTurk en kısa çift | 0.277 | 0.579 |
| BERTurk en uzun çift | 0.480 | 0.719 |
| BERTurk yüzdelik | 3.4 | 94.5 |
| Kelime (ort.) | 13.33 | 13.33 (\|SMD\| = 0.00) |
| Okunabilirlik (Ateşman) (ort.) | 39.48 | 35.60 (\|SMD\| = 0.22) |
| İlgililik (ort.) | 6.33 | 6.33 (\|SMD\| = 0.00) |
| Kalite (ort.) | 4.78 | 4.89 (\|SMD\| = 0.16) |
| Uygulanabilirlik (ort.) | 5.22 | 5.00 (\|SMD\| = 0.21) |
| Somutluk (ort.) | 5.11 | 5.11 (\|SMD\| = 0.00) |
| Duygusal ton (ort.) | 4.00 | 4.11 (\|SMD\| = 0.21) |
| Görev metnine benzerlik (rapor) (ort.) | 0.04 | -0.42 (\|SMD\| = 0.53) |
| Merkezilik / sıra dışılık (rapor) (ort.) | 0.23 | 0.31 (\|SMD\| = 0.20) |

## Model uyuşmazlıkları (seçilen setler)

| Görev | Set | Model | Yüzdelik | Seti farklılaştıran çift (z) |
|---|---|---|---|---|
| T1_gida | cesitli | BERTurk | 77.4 | 0.35: "Evde yaşayan herkesin yiyeceklerin tüketildiğini veya bittiğini işaretleyebildiği ortak bir mobil liste oluşturulabilir." – "Büyük boy indirimli paketler yerine gerçekten tüketebileceğiniz miktarda ürün satın alın." |
| T4_bekleme | cesitli | BERTurk | 82.0 | 0.60: "Ekranlarda kısa, eğitici ve eğlenceli içerikler yayınlanabilir." – "Bekleme alanında yerel sanatçıların eserlerini sergileyerek mekânı küçük bir sanat galerisine dönüştürün." |

## En yakın komşu (EYK) yanlılık kontrolü (seçilen setler)

Setlerin dışında kalan her havuz önerisinin homojen ve çeşitli sete en yakın komşu uzaklığı. Pozitif fark: referans fikirler çeşitli sete daha yakın.

| Görev | Model | EYK homojen | EYK çeşitli | Fark (dz) | Çeşitliye daha yakın | Ort. uzaklık farkı (dz) |
|---|---|---|---|---|---|---|
| T1_gida | E5 | 0.104 | 0.096 | +0.008 (+0.29) | %62 | -0.004 (-0.25) |
| T1_gida | Qwen3 | 0.391 | 0.364 | +0.027 (+0.32) | %64 | +0.004 (+0.06) |
| T1_gida | BERTurk | 0.460 | 0.457 | +0.003 (+0.02) | %50 | -0.060 (-0.70) |
| T2_paket | E5 | 0.098 | 0.087 | +0.010 (+0.36) | %62 | +0.001 (+0.04) |
| T2_paket | Qwen3 | 0.399 | 0.353 | +0.046 (+0.46) | %68 | +0.001 (+0.01) |
| T2_paket | BERTurk | 0.504 | 0.422 | +0.082 (+0.74) | %78 | +0.001 (+0.01) |
| T4_bekleme | E5 | 0.109 | 0.111 | -0.002 (-0.06) | %50 | -0.009 (-0.36) |
| T4_bekleme | Qwen3 | 0.428 | 0.413 | +0.015 (+0.12) | %56 | -0.009 (-0.11) |
| T4_bekleme | BERTurk | 0.571 | 0.496 | +0.076 (+0.43) | %73 | +0.009 (+0.08) |
| T8_gurultu | E5 | 0.112 | 0.098 | +0.014 (+0.64) | %73 | -0.002 (-0.14) |
| T8_gurultu | Qwen3 | 0.420 | 0.359 | +0.061 (+0.67) | %74 | -0.011 (-0.23) |
| T8_gurultu | BERTurk | 0.495 | 0.413 | +0.082 (+0.77) | %79 | +0.004 (+0.06) |
