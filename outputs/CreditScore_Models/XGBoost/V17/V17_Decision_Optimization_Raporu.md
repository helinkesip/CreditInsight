# V17 · XGBoost karar optimizasyonu

S00, V16-T017 argmax kararıdır. S01 ve S02 parametreleri her dış fold’un eğitim bölümünde müşteri bazlı iç OOF Macro F1 üzerinden öğrenildi. Dış kararlar kayıtlı T017 olasılıklarına uygulandı. OOF dosyalarındaki olasılıklar T017’nin özgün çıktılarıdır. Çarpılmış karar skorları olasılık olarak raporlanmadı.

- **S00** · OOF Macro F1 0.656600 (+0.000000), Accuracy 0.669229, 0 düzelen ve 0 bozulan kayıt. Sistematik kohort doğruluğu %0.24; gerçek geçiş ayı doğruluğu %42.25.
- **S01** · OOF Macro F1 0.655424 (-0.001176), Accuracy 0.668671, 539 düzelen ve 578 bozulan kayıt. Sistematik kohort doğruluğu %0.17; gerçek geçiş ayı doğruluğu %42.14.
- **S02** · OOF Macro F1 0.657515 (+0.000916), Accuracy 0.671357, 397 düzelen ve 248 bozulan kayıt. Sistematik kohort doğruluğu %1.01; gerçek geçiş ayı doğruluğu %42.39.

Birleşik OOF Macro F1 en yüksek senaryoda **S02**. Eşleştirilmiş fold farklarına ve sınıf metriklerine de bakılmalı. 729 müşterinin kohortu yalnız değerlendirmede kullanıldı. Tam geçiş, önceki ve mevcut gerçek sınıfların ikisinin de doğru tahmin edilmesini gerektirir. Önceki model ve özellik seçimleri aynı CV verisine dayandığı için sonuçlar keşifsel CV bulgularıdır.
