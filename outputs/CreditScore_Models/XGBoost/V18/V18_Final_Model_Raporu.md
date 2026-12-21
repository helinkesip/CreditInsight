# V18 · Nihai XGBoost modeli

Tek model mevcut 70K eğitim panelinde fit edildi. Preprocessing aynı panelde öğrenildi. FE01 geçmişte gözlenmiş güvenilir değerlerden üretildi. V13-S04’ün 39 sıralı özelliği, T017’nin parametreleri ve eğitim etiketlerinden hesaplanan W09 sınıf ağırlıkları kullanıldı. XGBoost fit süresi 7.5 saniye.

## V17 · Geliştirme OOF performansı

| Senaryo | Macro F1 | Accuracy |
| --- | ---: | ---: |
| S00 | 0.656600 | 0.669229 |
| S01 | 0.655424 | 0.668671 |
| S02 | 0.657515 | 0.671357 |

Nihai S02 eşikleri **Poor 0.35, Standard 0.25, Good 0.45**. Tek eşik seti, kayıtlı T017 70K OOF olasılıklarında V17-S02 ızgarası ve eşitlik kurallarıyla seçildi. Aynı OOF satırlarında argmax Macro F1 0.656600, seçilen global eşikle 0.657680. İkinci değer eşik seçimi için kullanılan verilere ait uyum skorudur. V17 sonuçları geliştirme performansıdır. Bağımsız validation veya test performansı ölçülmedi.
