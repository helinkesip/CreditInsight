# V16 · XGBoost hiperparametre optimizasyonu

V13-S04 39 sabit sütunu, W09 ağırlıkları, FE01 ve F1–F5 müşteri ayrımları korundu. Optuna TPE ile 40 deneme (tohum 42) beş dış fold’un Macro F1 ortalamasına göre sıralandı. Tüm ağaç sayıları eğitim öncesinde belirlendi. Referans kombinasyonunun beş kayıtlı fold sonucu aynı aramaya dahil edildi. Eşit ortalamalarda önceki trial numarası önceliklidir.

- **V13-S04** · fold Macro F1 0.655545 ± 0.008716, OOF Macro F1 0.655562, Accuracy 0.668129, Log Loss 0.732295, validation–train log loss farkı 0.030239. Sistematik kohort Accuracy 0.000686; 0 düzelen ve 0 bozulan ay.
- **T017** · fold Macro F1 0.656569 ± 0.009298, OOF Macro F1 0.656600, Accuracy 0.669229, Log Loss 0.730942, validation–train log loss farkı 0.037016. Sistematik kohort Accuracy 0.002401; 12 düzelen ve 2 bozulan ay.
- **T018** · fold Macro F1 0.656488 ± 0.009264, OOF Macro F1 0.656506, Accuracy 0.669214, Log Loss 0.730730, validation–train log loss farkı 0.037078. Sistematik kohort Accuracy 0.001372; 6 düzelen ve 2 bozulan ay.
- **T015** · fold Macro F1 0.656162 ± 0.008932, OOF Macro F1 0.656187, Accuracy 0.668914, Log Loss 0.730112, validation–train log loss farkı 0.049198. Sistematik kohort Accuracy 0.004973; 26 düzelen ve 1 bozulan ay.

**Seçilen trial 17** · max_depth=4, learning_rate=0.07, n_estimators=125, min_child_weight=20, reg_alpha=0.3, reg_lambda=2, subsample=0.8, colsample_bytree=0.7. Eğitim süreleri ve ağaç/yaprak sayıları karşılaştırma tablosunda, seçilen beş model ve OOF dosyası selected klasöründe bulunur.

Aynı dış fold’lar hem hiperparametre seçimine hem değerlendirmeye hizmet ettiği için sonuçlar keşifsel CV bulgularıdır. 729 müşteri kohortu yalnız değerlendirmede kullanıldı.
