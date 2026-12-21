# V13 · Sabit özellik seti karşılaştırması

S04 ve S05 listeleri önceki beş dış fold’un seçimlerinden türetildi ve tüm fold’larda sabit tutuldu. Sonuçlar keşifsel CV karşılaştırmasıdır ve bağımsız genelleme tahmini olarak kullanılmamalı.

- **S03** · 40–42 özellik, fold Macro F1 0.655679 ± 0.008747, OOF Macro F1 0.655701, Accuracy 0.668114, Log Loss 0.732560. Ortalama eğitim 11.2 sn, validation–train log loss farkı 0.030221. Sistematik kohort doğruluğu %0.03.
- **S04** · 39–39 özellik, fold Macro F1 0.655545 ± 0.008716, OOF Macro F1 0.655562, Accuracy 0.668129, Log Loss 0.732295. Ortalama eğitim 10.4 sn, validation–train log loss farkı 0.030239. Sistematik kohort doğruluğu %0.07.
- **S05** · 49–49 özellik, fold Macro F1 0.654722 ± 0.009270, OOF Macro F1 0.654744, Accuracy 0.667200, Log Loss 0.732531. Ortalama eğitim 12.7 sn, validation–train log loss farkı 0.030607. Sistematik kohort doğruluğu %0.09.

S03 süreleri kayıtlı referans eğitiminden alınmıştır. Sistematik kohort yalnız değerlendirmede kullanılmıştır.
