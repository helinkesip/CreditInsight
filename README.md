# CreditInsight

CreditInsight, kredi açılışında bilinen bilgilerden borçlunun kredi skoru
bandını tahmin eden bir makine öğrenmesi ders projesidir.

## Veri seti

[FHFA National Survey of Mortgage Originations (NSMO) v70](https://www.fhfa.gov/data/nsmo/puf)
veri setini kullanıyoruz. Hedef sınıfları `score_orig_r` sütunundaki
VantageScore 3.0 değerinden türetiyoruz.

| Sınıf | Skor bandı |
|---|---|
| Düşük | 670 altı |
| Orta | 670–739 |
| Yüksek | 740 ve üzeri |

## Çalıştırma

1. NSMO v70 CSV dosyasını FHFA sayfasından indir.
2. `CreditInsight_NSMO (1).ipynb` notebook’unu Google Colab’de aç.
3. CSV’yi ve `NSMO_v70_column_inventory.tsv` envanterini notebook ile aynı klasöre koy. Colab’de çalıştırıyorsan ikisini de `/content` klasörüne yükle; ardından hücreleri sırayla çalıştır.

Ham veri dosyası bu repoda yer almıyor.
