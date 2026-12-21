# V15 · Sınıf ağırlığını koruyan zor müşteri ağırlıkları

V13-S03’ün birleşik OOF Macro F1 değeri 0.655701. V14 zorluk kayıtları, aynı F1–F5 dış fold’ları ve 40–42 özellikli V13-S03 listeleri kullanıldı. Her sınıf için ham ağırlıklar W09 sınıf toplamına yeniden ölçeklendi. Fold ve sınıf bazında en büyük mutlak toplam farkı 3.64e-12.

- **S01 · 1.5x** · OOF Macro F1 0.652887 (V14 0.652559), Accuracy 0.667557, Log Loss 0.738893. Standard tahmin payı %47.02 (eş çarpanlı V14’e göre -0.99 yüzde puan). Sistematik kohortta V13-S03’e göre 178 düzelen, 1 bozulan ay. Gerçek geçiş ayı doğruluğu %42.40.
- **S02 · 2x** · OOF Macro F1 0.642883 (V14 0.640862), Accuracy 0.663114, Log Loss 0.749489. Standard tahmin payı %52.46 (eş çarpanlı V14’e göre -2.56 yüzde puan). Sistematik kohortta V13-S03’e göre 1054 düzelen, 0 bozulan ay. Gerçek geçiş ayı doğruluğu %42.64.
- **S03 · 3x** · OOF Macro F1 0.618776 (V14 0.614600), Accuracy 0.653200, Log Loss 0.774565. Standard tahmin payı %59.37 (eş çarpanlı V14’e göre -3.52 yüzde puan). Sistematik kohortta V13-S03’e göre 2462 düzelen, 0 bozulan ay. Gerçek geçiş ayı doğruluğu %43.46.

V15 içinde en yüksek ortalama fold Macro F1 **S01** senaryosunda. Eşleştirilmiş fold farkları ve sınıf bazlı Precision, Recall ve F1 ile birlikte değerlendirilmelidir. Standard payındaki değişim, tahminlerin sınıflar arasında nasıl dağıldığını gösterir. Kayıtlı 729 müşteri yalnız değerlendirmede kullanıldı. Bu karşılaştırma dış CV performansıdır.
