# XGBoost V03 · Ağaç derinliği analizi

Dört yeni derinlikte beşer model 500 tur protokolüyle hazırlandı. Derinlik 6 için V01 modelleri ve V02 validation ölçütleri kullanıldı. Her derinlik için 12 tahmin aralığı incelendi. Derinlik dışında öğrenme ayarları sabit kaldı.

## Sabit tur ve ortak en iyi tur karşılaştırması

| Derinlik | 100 tur Macro F1 | Ortak en iyi tur | En iyi Macro F1 | Log loss farkı | Yaprak sayısı |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.609025 | 500 | 0.623929 | 0.025692 | 5999.8 |
| 3 | 0.625563 | 250 | 0.633949 | 0.031229 | 5936.0 |
| 4 | 0.634558 | 150 | 0.636520 | 0.037651 | 6884.0 |
| 5 | 0.636361 | 125 | 0.636808 | 0.058569 | 10886.0 |
| 6 | 0.637061 | 100 | 0.637061 | 0.081280 | 16229.6 |

En yüksek ortalama Macro F1 **6 derinlik ve 100 turda** 0.637061 ± 0.010351. V01 ve V02 ortalamaları sırasıyla 0.625493 ve 0.637061. V03 adayının Good duyarlılığı 0.487199 ± 0.022117.

Seçilen adayda eğitim eksi validation Macro F1 farkı 0.067079. Validation eksi eğitim log loss farkı 0.081280. Yaprak sayıları, sınıf sonuçları ve farklar ana seçim ölçütünü tamamlar. V01, V02 ve V03 OOF karmaşıklık matrisleri aynı 70.000 kayıt üzerinde karşılaştırılır.

## Yorum sınırı

Adayın derinliği ve turu, skorların hesaplandığı aynı fold'lara göre seçildi. Bu sonuç bağımsız nihai test performansı olarak yorumlanamaz. Dış validation ve holdout bu çalışmada kullanılmadı.
