# Yetişkinlerde Acil Servis Kullanımı: Örüntüler ve Tahmin

Makine Öğrenmesi ve Veri Madenciliği dersleri için hazırlanmış dönem projesi. 13.833 yetişkinin sağlık kayıtlarında iki soruya cevap arıyoruz:

1. **Örüntüler (veri madenciliği):** Yetişkinler hangi hastalık ve sağlık hizmeti kullanım profillerine ayrılıyor?
2. **Tahmin (makine öğrenmesi):** Bir kişinin bu yılki bilgilerinden, ertesi yıl acile gidip gitmeyeceği tahmin edilebilir mi?

## Hazırlayanlar

- Kadir Can Yılmaz ([@zKadir12](https://github.com/zKadir12))
- Ömürhan Meşe ([@omurhan1907](https://github.com/omurhan1907))

## Dosyalar

| Dosya | İçerik |
|---|---|
| `proje.py` | Bütün analiz, model eğitimi ve test kodu |
| `veri_seti.csv` | Veri seti (13.833 satır, 83 sütun) |
| `model.joblib` | Eğitilmiş XGBoost modeli |
| `Sunum.pptx` | Proje sunumu |

## Çalıştırma

Python 3 ile gerekli paketleri kurun:

```
python -m pip install pandas numpy scipy scikit-learn xgboost mlxtend matplotlib joblib
```

**Hızlı test:** Kayıtlı modeli yükler, daha önce görmediği kişilerde dener ve seçtiğiniz kişinin tahminini gösterir.

```
python proje.py test
```

**Bütün analiz:** Kümeleme, birliktelik kuralları, model eğitimi ve test (yaklaşık 1 dakika). Sonunda bir grafik penceresi açılır.

```
python proje.py
```

`model.joblib` farklı paket sürümlerinde açılmazsa `python proje.py` komutu modeli yeniden oluşturur.

## Veri seti

Kaynak, ABD'de yürütülen ve herkese açık olan [Medical Expenditure Panel Survey (MEPS)](https://meps.ahrq.gov) araştırmasıdır. Veriyi biz toplamadık; 2022, 2023 ve 2024'ün kişi, hastalık ve acil servis dosyalarını (toplam 9 ham dosya) birleştirip değişkenleri bu kayıtlardan türettik.

| Yıl | Kişi | Hastalık | Acil servis |
|---|---|---|---|
| 2022 | HC-243 | HC-241 | HC-239E |
| 2023 | HC-251 | HC-249 | HC-248E |
| 2024 | HC-256 | HC-255 | HC-254E |

Her satır bir yetişkindir. Bilgiler ilk yıla, `hedef` sütunu ertesi yıla aittir. Boş hücre "bilgi yok" demektir.

| Sütunlar | Anlamı |
|---|---|
| `hedef` | Ertesi yıl en az bir acil başvurusu (1 = var, 0 = yok) |
| `panel` | 27: 2022 → 2023 (eğitim), 28: 2023 → 2024 (test) |
| `yas`, `kadin`, `egitim_yil`, `gelir_duzeyi`, `sigorta`, `bolge` … | Demografi (gelir: 1 yoksul … 5 yüksek) |
| `genel_saglik`, `ruh_sagligi_algisi` | Kişinin kendi değerlendirmesi (1 çok iyi … 5 kötü) |
| `k6_sikinti` | Psikolojik sıkıntı ölçeği (0-24) |
| `kr_*`, `kronik_sayisi` | Kronik hastalık tanıları ve sayısı |
| `hs_*`, `hastalik_sayisi`, `farkli_sistem` | Vücut sistemlerine göre o yılki hastalık kayıtları |
| `tani_*` | Birliktelik analizinde kullanılan 24 tanı |
| `*_1yil` | İlk yıldaki muayene, yatış, reçete ve acil sayıları |
| `son_acil_ay`, `acil_payi`, `sik_acil`, `acil_aylari` … | Acil kayıtlarından türetilen bilgiler |

## Yöntem

- **Örüntüler:** K-Means, hiyerarşik kümeleme (Ward), DBSCAN ve Apriori
- **Tahmin:** Lojistik regresyon, k-NN, karar ağacı, Random Forest ve XGBoost
- **Eğitim ve test ayrımı:** Model Panel 27 ile eğitildi, farklı kişilerden oluşan ve bir yıl sonrasını kapsayan Panel 28 ile test edildi. Model ayarları ve karar eşiği yalnızca Panel 27 ile seçildi.
- **Ana ölçüt PR-AUC:** Kişilerin yalnızca yaklaşık %15'i ertesi yıl acile gidiyor. Herkese "gitmez" diyen bir model bile %84,6 doğruluk alacağı için doğruluk tek başına yanıltıcı.

## Sonuçlar

**Üç hasta profili**

| Profil | Kişi | Ertesi yıl acile giden |
|---|---|---|
| Az kullanan | 7.090 | %8,1 |
| Kronik takipli | 5.695 | %20,1 |
| Hastaneye yatmış | 1.048 | %37,9 |

**Test sonuçları**

| Model | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| **XGBoost (seçilen)** | 0,353 | 0,733 | 0,385 |
| Random Forest | 0,355 | 0,731 | 0,385 |
| Lojistik regresyon | 0,354 | 0,728 | 0,378 |
| k-NN | 0,342 | 0,715 | 0,379 |
| Karar ağacı | 0,301 | 0,695 | 0,370 |

- XGBoost, eğitim verisindeki çapraz doğrulamada en yüksek PR-AUC ortalamasını verdiği için seçildi. Testte lojistik regresyondan belirgin biçimde iyi değil.
- En riskli %20'lik grup, ertesi yıl acile gidenlerin %44'ünü içeriyor.
- Kümeleme sonucunu modele eklemek tahmini iyileştirmedi.

Model kişileri riske göre sıralayabiliyor, ancak tek bir kişi hakkında kesin tahmin yapamıyor.

## Sınırlılıklar

- Veri ABD'ye ait; sonuçlar Türkiye'ye doğrudan taşınamaz.
- Bilgiler büyük ölçüde kişilerin beyanına dayanmaktadır.
- İkinci yılda araştırmadan ayrılanlar analizde yok.
- Kronik tanı sorularının bir kısmı ertesi yılın başındaki görüşmede sorulmuş olabilir. Bu grup çıkarıldığında test ROC-AUC değeri 0,733 yerine 0,727 oluyor.
- Oranlar örnekleme aittir, ABD nüfusu için tahmin değildir.
- Bulgular ilişki gösterir, neden-sonuç göstermez. Model tıbbi karar için kullanılamaz.
