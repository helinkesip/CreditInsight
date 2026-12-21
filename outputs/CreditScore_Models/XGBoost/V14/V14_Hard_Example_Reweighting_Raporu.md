# V14 · Zor müşteri örnek ağırlıkları

V13-S03 model ayarları, 40–42 özellikli fold listeleri, müşteri ayrımları ve preprocessing korundu. S00 kayıtlı referanstır. Her dış eğitim fold’unda kendi müşteri bazlı iç OOF tahminlerinde sekiz aydan en az altısı yanlış olan müşteriler zor kabul edildi. Fold başına 1322–1395 müşteri bu koşulu karşıladı. W09 ve müşteri çarpanı çarpıldı, dış eğitim örneklerinin ortalama ağırlığı 1’e getirildi.

- **S00 · 1x**. Fold Macro F1 0.655679 ± 0.008747, OOF Macro F1 0.655701, Accuracy 0.668114, Log Loss 0.732560. Sistematik kohortta 0 düzelen ve 0 bozulan ay. Gerçek geçiş ayı doğruluğu %42.11.
- **S01 · 1.5x**. Fold Macro F1 0.652507 ± 0.010216, OOF Macro F1 0.652559, Accuracy 0.668286, Log Loss 0.737535. Sistematik kohortta 272 düzelen ve 0 bozulan ay. Gerçek geçiş ayı doğruluğu %42.37.
- **S02 · 2x**. Fold Macro F1 0.640800 ± 0.008800, OOF Macro F1 0.640862, Accuracy 0.664229, Log Loss 0.747112. Sistematik kohortta 1393 düzelen ve 0 bozulan ay. Gerçek geçiş ayı doğruluğu %42.78.
- **S03 · 3x**. Fold Macro F1 0.614390 ± 0.006187, OOF Macro F1 0.614600, Accuracy 0.656714, Log Loss 0.771044. Sistematik kohortta 2718 düzelen ve 0 bozulan ay. Gerçek geçiş ayı doğruluğu %43.90.

En yüksek ortalama fold Macro F1 **S00** senaryosunda. Eşleştirilmiş fold farkları, sınıf duyarlılığı, validation–train log loss farkı ve zor kohorttaki net değişim birlikte değerlendirilmelidir. Kayıtlı 729 geçmiş hata müşterisi yalnız değerlendirme kohortudur. Dış CV sonuçları bağımsız test performansı olarak yorumlanmamalı.
