# V13 · İç CV ile özellik seçimi

S00 için 87 özellikli V09 modeli ve kayıtlı sonuçlar kullanıldı. S01 dış fold’ların her birinde 17 Occupation sütununu çıkardı. S02/S03, her dış eğitim bölümü içinde beş müşteri fold’uyla öğrenilen ortak kanıta dayanır. V12’nin keşifsel sayıları sırasıyla 52 ve 40 idi. Gerçek özellik sayıları V13’te fold’a göre değişebilir.

- **S00** · 87–87 özellik, fold Macro F1 0.65476 ± 0.00876, OOF Macro F1 0.65478 ve Accuracy 0.66733. Sistematik kohort doğruluğu %0.03, gerçek geçiş ayı doğruluğu %42.17.
- **S01** · 70–70 özellik, fold Macro F1 0.65449 ± 0.00874, OOF Macro F1 0.65453 ve Accuracy 0.66691. Sistematik kohort doğruluğu %0.05, gerçek geçiş ayı doğruluğu %42.12.
- **S02** · 54–55 özellik, fold Macro F1 0.65455 ± 0.00985, OOF Macro F1 0.65457 ve Accuracy 0.66729. Sistematik kohort doğruluğu %0.07, gerçek geçiş ayı doğruluğu %42.00.
- **S03** · 40–42 özellik, fold Macro F1 0.65568 ± 0.00875, OOF Macro F1 0.65570 ve Accuracy 0.66811. Sistematik kohort doğruluğu %0.03, gerçek geçiş ayı doğruluğu %42.11.

En yüksek fold Macro F1 ortalaması **S03** senaryosunda. Eşleştirilmiş fold farkı, sınıf etkileri ve karmaşıklık ayrı değerlendirilmelidir. S00 süreleri önceki çalıştırmadan gelir. Yeni dış eğitim sürelerine iç özellik seçimi dahil değildir; iç fit süreleri seçim denetim tablolarında bulunur.

Geçiş doğruluğu gerçek sınıfı değişen ayda mevcut sınıfın doğru tahmin edilmesini ölçer. Tam yön eşleşmesi önceki ve mevcut sınıfın ikisinin de doğru olmasını gerektirir. 729 müşterinin sistematik hata kohortu önceki V07/V08 sonuçlarından tanımlanmıştır. Dış CV sonuçları bağımsız test performansı olarak yorumlanmamalı.
