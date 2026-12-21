# CreditInsight · XGBoost V05 min child weight

C00, doğrulanmış V04-W09 kayıtlarından geldi. Altı yeni senaryoda beşer model 150 tur eğitildi. W09 ağırlığı yalnız fold eğitim etiketlerinden hesaplandı ve ortalaması 1 olarak normalize edildi. Eğitim ve validation performans ölçümleri ile öğrenme eğrilerindeki log loss ağırlıksızdır.

## Başarı, genelleme farkı ve karmaşıklık

| Senaryo | Ağırlık | Eğitim Macro F1 | Validation Macro F1 | F1 farkı | Log loss farkı | Yaprak |
|---|---:|---:|---:|---:|---:|---:|
| C00 | 1 | 0.668961 | 0.650357 | 0.018603 | 0.037758 | 6882.6 |
| C01 | 3 | 0.668801 | 0.649739 | 0.019062 | 0.037652 | 6775.2 |
| C02 | 5 | 0.668614 | 0.650304 | 0.018310 | 0.037272 | 6708.2 |
| C03 | 10 | 0.668480 | 0.650017 | 0.018464 | 0.036484 | 6554.4 |
| C04 | 20 | 0.667701 | 0.649771 | 0.017930 | 0.035246 | 6385.6 |
| C05 | 30 | 0.667294 | 0.649801 | 0.017493 | 0.033909 | 6235.8 |
| C06 | 50 | 0.666040 | 0.649536 | 0.016504 | 0.031843 | 5996.0 |

Eğitim ve validation Macro F1'in C00'a göre 0,001'den fazla düştüğü ve yaprak sayısının azaldığı senaryolar yok. Bu örüntü yetersiz uyum için bir inceleme sinyalidir. Küçük eğitim–validation farkı, validation performansındaki düşüşü telafi etmez. Yaprak sayısı, modelin gerçekleşen karmaşıklığını destekleyici bir ölçüdür.

## Adaylar ve sınıf hataları

- **En yüksek Macro F1 · C00 (min_child_weight=1)**. Macro F1 0.650357 ± 0.011560. C00'a göre eşleştirilmiş fark +0.000000 ± 0.000000. 0 fold iyileşti, 5 eşit kaldı ve 0 düştü. Makro F1 ve log loss farkları 0.018603 ve 0.037758. Ortalama yaprak sayısı 6882.6. Good duyarlılık ve kesinlik farkları +0.000000 ve +0.000000. Poor → Good hatası 1352 (C00 farkı +0), Good → Poor hatası 321 (C00 farkı +0).
- **En düşük genelleme farkı · C06 (min_child_weight=50)**. Macro F1 0.649536 ± 0.010167. C00'a göre eşleştirilmiş fark -0.000821 ± 0.001579. 2 fold iyileşti, 0 eşit kaldı ve 3 düştü. Makro F1 ve log loss farkları 0.016504 ve 0.031843. Ortalama yaprak sayısı 5996.0. Good duyarlılık ve kesinlik farkları -0.001750 ve -0.000478. Poor → Good hatası 1344 (C00 farkı -8), Good → Poor hatası 321 (C00 farkı +0).
- **Performans ve karmaşıklık dengesi · C06 (min_child_weight=50)**. Macro F1 0.649536 ± 0.010167. C00'a göre eşleştirilmiş fark -0.000821 ± 0.001579. 2 fold iyileşti, 0 eşit kaldı ve 3 düştü. Makro F1 ve log loss farkları 0.016504 ve 0.031843. Ortalama yaprak sayısı 5996.0. Good duyarlılık ve kesinlik farkları -0.001750 ve -0.000478. Poor → Good hatası 1344 (C00 farkı -8), Good → Poor hatası 321 (C00 farkı +0).
- **Sınıflar arası denge · C00 (min_child_weight=1)**. Macro F1 0.650357 ± 0.011560. C00'a göre eşleştirilmiş fark +0.000000 ± 0.000000. 0 fold iyileşti, 5 eşit kaldı ve 0 düştü. Makro F1 ve log loss farkları 0.018603 ve 0.037758. Ortalama yaprak sayısı 6882.6. Good duyarlılık ve kesinlik farkları +0.000000 ve +0.000000. Poor → Good hatası 1352 (C00 farkı +0), Good → Poor hatası 321 (C00 farkı +0).

Fold farkları küçük veya yönleri karışık. Kesin üstünlük çıkarılamaz. 0,001 pratik kıyas sınırıdır. Bu karşılaştırma bir istatistiksel eşdeğerlik testi değildir. Nihai karar kullanıcıya aittir.

## Yorum kapsamı

Fold parametreleri ayrık eğitim verisinden öğrenilmiş olsa da ön işleme eşikleri ve yöntemleri önceki çalışmalarda v1 eğitim kümesinin tamamından seçildi. V05 adayları aynı CV fold'ları üzerinde karşılaştırıldı. Sonuçlar bağımsız nihai test performansı değildir.
