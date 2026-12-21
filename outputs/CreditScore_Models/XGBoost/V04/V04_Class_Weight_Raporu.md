# CreditInsight · XGBoost V04 sınıf ağırlıklandırması

On bir senaryo ortak beş fold üzerinde 55 modelle test edildi. Derinlik 4, 150 tur ve diğer V03 ayarları sabit kaldı. Fold ağırlıkları yalnız eğitim etiketlerinden hesaplandı ve ortalamaları 1 olacak şekilde normalize edildi. Karşılaştırma ve izleme ölçütleri ağırlıksızdır. Her senaryoda 70.000 tekil OOF kaydı doğrulandı.

W00 ortalama validation Macro F1 değeri 0.636520. W00 ile V03'ün D4/150 kayıtlarına ilişkin tolerans kontrolü eşleşti. Sayısal ayrıntılar W00_vs_V03_reference_check.csv dosyasındadır. V04 yorumlarında referans yeniden eğitilen W00'dır.

## Adaylar ve karşılıklı etkiler

### En yüksek Macro F1 · W09

Makro F1 0.650357 ± 0.011560. W00'a göre eşleştirilmiş ortalama fark +0.013837. Fold başına fark aralığı +0.007418 ile +0.022411 arasında. 5 fold iyileşti, 0 eşit kaldı, 0 düştü. Good duyarlılığı, kesinliği ve F1 farkları sırasıyla +0.144423, -0.066383 ve +0.040037. Good duyarlılığı arttı, kesinliği düştü.

Good tahmini sayısı farkı +4691, doğru Good farkı +1816. Standard → Good farkı +2248, Poor → Good farkı +627, Good → Poor farkı +87, Good → Standard farkı -1903. Doğru Standard ve doğru Poor sayılarındaki farklar sırasıyla -4107 ve +2016. Validation log loss farkı +0.018362. Eğitim–validation Macro F1 ve log loss farklarının W00'a göre değişimi sırasıyla -0.015876 ve +0.000107.

### En yüksek Good duyarlılığı · W10

Makro F1 0.637042 ± 0.009713. W00'a göre eşleştirilmiş ortalama fark +0.000522. Fold başına fark aralığı -0.008332 ile +0.012517 arasında. 2 fold iyileşti, 0 eşit kaldı, 3 düştü. Good duyarlılığı, kesinliği ve F1 farkları sırasıyla +0.232777, -0.122160 ve +0.035515. Good duyarlılığı arttı, kesinliği düştü.

Good tahmini sayısı farkı +8781, doğru Good farkı +2927. Standard → Good farkı +4658, Poor → Good farkı +1196, Good → Poor farkı +123, Good → Standard farkı -3050. Doğru Standard ve doğru Poor sayılarındaki farklar sırasıyla -7152 ve +2528. Validation log loss farkı +0.073118. Eğitim–validation Macro F1 ve log loss farklarının W00'a göre değişimi sırasıyla -0.018764 ve +0.000142.

### En yüksek Good F1 · W04

Makro F1 0.644177 ± 0.011740. W00'a göre eşleştirilmiş ortalama fark +0.007656. Fold başına fark aralığı +0.001531 ile +0.014694 arasında. 5 fold iyileşti, 0 eşit kaldı, 0 düştü. Good duyarlılığı, kesinliği ve F1 farkları sırasıyla +0.175677, -0.079166 ve +0.044721. Good duyarlılığı arttı, kesinliği düştü.

Good tahmini sayısı farkı +5816, doğru Good farkı +2209. Standard → Good farkı +2821, Poor → Good farkı +786, Good → Poor farkı -7, Good → Standard farkı -2202. Doğru Standard ve doğru Poor sayılarındaki farklar sırasıyla -2949 ve +94. Validation log loss farkı +0.025367. Eğitim–validation Macro F1 ve log loss farklarının W00'a göre değişimi sırasıyla -0.006831 ve -0.000339.

### Sınıflar arası denge · W04

Makro F1 0.644177 ± 0.011740. W00'a göre eşleştirilmiş ortalama fark +0.007656. Fold başına fark aralığı +0.001531 ile +0.014694 arasında. 5 fold iyileşti, 0 eşit kaldı, 0 düştü. Good duyarlılığı, kesinliği ve F1 farkları sırasıyla +0.175677, -0.079166 ve +0.044721. Good duyarlılığı arttı, kesinliği düştü.

Good tahmini sayısı farkı +5816, doğru Good farkı +2209. Standard → Good farkı +2821, Poor → Good farkı +786, Good → Poor farkı -7, Good → Standard farkı -2202. Doğru Standard ve doğru Poor sayılarındaki farklar sırasıyla -2949 ve +94. Validation log loss farkı +0.025367. Eğitim–validation Macro F1 ve log loss farklarının W00'a göre değişimi sırasıyla -0.006831 ve -0.000339.

### Performans ve genelleme farkı dengesi · W07

Makro F1 0.649360 ± 0.010887. W00'a göre eşleştirilmiş ortalama fark +0.012840. Fold başına fark aralığı +0.004028 ile +0.021597 arasında. 5 fold iyileşti, 0 eşit kaldı, 0 düştü. Good duyarlılığı, kesinliği ve F1 farkları sırasıyla +0.175517, -0.079257 ve +0.044615. Good duyarlılığı arttı, kesinliği düştü.

Good tahmini sayısı farkı +5816, doğru Good farkı +2207. Standard → Good farkı +2828, Poor → Good farkı +781, Good → Poor farkı +60, Good → Standard farkı -2267. Doğru Standard ve doğru Poor sayılarındaki farklar sırasıyla -4410 ve +1724. Validation log loss farkı +0.025507. Eğitim–validation Macro F1 ve log loss farklarının W00'a göre değişimi sırasıyla -0.015885 ve -0.000332.


## Yorum sınırları

Makro F1 farkı 0.001 içinde kalan modeller, performans ve fark dengesi için aynı aday havuzunda değerlendirildi. Bu eşik bir anlamlılık testi değildir. Good tahmin sayısının artışı tek başına iyileşme göstermez. Sınıf duyarlılığı, kesinlik, doğru sınıf sayıları ve hata geçişleri birlikte değerlendirilmelidir.

Ön işleme stratejileri önceki çalışmalarda tüm v1 eğitim verisi üzerinden araştırıldı. Fold bazında dönüşümlerin ayrı fit edilmesi bu önceki seçimi iç içe CV haline getirmez. Adaylar aynı CV fold'ları üzerinde seçildiğinden sonuçlar bağımsız nihai test performansı değildir. Ağırlıklandırma seçimi kullanıcıya bırakılmıştır.
