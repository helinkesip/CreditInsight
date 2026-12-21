# V19 · Alternatif XGBoost kayıp fonksiyonları

S00 kayıtlı V16-T017’dir. Bütün senaryolarda 39 özellik, T017 ayarları, F1–F5, fold’a ait T017 başlangıç marjları, W09 ve argmax korunur. Log Loss karşılaştırmaları ağırlıksız cross-entropy ile ortak ölçekte raporlanır. S01/S02 focal ağırlığı yalnızca gerçek sınıf olasılığına bağlıdır. S03/S04 beklenen sınıf mesafesi veya deneysel maliyet cezasını cross-entropy’ye 0,5 katsayısıyla ekler. S04 matrisi varsayımsal deney maliyetidir.

- **S00 · Cross-Entropy · V16-T017**. Fold Macro F1 0.656569 ± 0.009298, OOF Macro F1 0.656600, Accuracy 0.669229, Log Loss 0.730942. Uzak hata %2.23, sistematik kohortta 0 düzelen ve 0 bozulan ay. Gerçek geçiş ayı doğruluğu %42.25.
- **S01 · Focal γ=1**. Fold Macro F1 0.654437 ± 0.008822, OOF Macro F1 0.654448, Accuracy 0.667214, Log Loss 0.757604. Uzak hata %2.24, sistematik kohortta 2 düzelen ve 11 bozulan ay. Gerçek geçiş ayı doğruluğu %42.18.
- **S02 · Focal γ=2**. Fold Macro F1 0.654121 ± 0.009176, OOF Macro F1 0.654164, Accuracy 0.666986, Log Loss 0.792952. Uzak hata %2.22, sistematik kohortta 10 düzelen ve 11 bozulan ay. Gerçek geçiş ayı doğruluğu %42.11.
- **S03 · Cross-Entropy + beklenen ordinal mesafe**. Fold Macro F1 0.656753 ± 0.008442, OOF Macro F1 0.656789, Accuracy 0.669871, Log Loss 0.728398. Uzak hata %2.17, sistematik kohortta 9 düzelen ve 7 bozulan ay. Gerçek geçiş ayı doğruluğu %42.28.
- **S04 · Cross-Entropy + beklenen deneysel maliyet**. Fold Macro F1 0.656772 ± 0.008805, OOF Macro F1 0.656815, Accuracy 0.670386, Log Loss 0.727791. Uzak hata %2.09, sistematik kohortta 10 düzelen ve 7 bozulan ay. Gerçek geçiş ayı doğruluğu %42.21.

Uzak hata Poor ↔ Good hatasıdır. Komşu ve uzak hata oranlarının paydası tüm OOF kayıtlarıdır. Tam geçiş önceki ve mevcut sınıfın birlikte doğru tahmin edilmesini gerektirir. Objective kontrol tablosu sayısal gradyan, pozitif Hessian yaklaşımı ve W09 uygulamasını özetler. Aynı CV verisi daha önce model ve özellik seçiminde kullanıldığı için sonuçlar keşifsel CV karşılaştırmasıdır.
