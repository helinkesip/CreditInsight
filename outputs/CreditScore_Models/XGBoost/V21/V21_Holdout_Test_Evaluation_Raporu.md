# V21 · Bağımsız holdout test değerlendirmesi

70.000 train kaydında fit edilmiş V18 modeli, aynı preprocessing, 39 sıralı girdi ve sabit S02 eşikleriyle değerlendirildi. Eşikler Poor 0,35, Standard 0,25 ve Good 0,45. V20 validation ve V21 holdout değerlendirmeleri aynı sabit model ve karar kuralıyla, birbirinden ve eğitimden ayrık müşteriler üzerinde yapıldı. Holdout 15.000 kayıt ve 1.875 müşteri içerir.

**Holdout** · Accuracy **0.671200**, Macro F1 **0.660541**, Weighted F1 **0.671856**, Macro OvR AUC **0.833865** ve Log Loss **0.720808**. Log Loss ve ROC-AUC özgün model olasılıklarından hesaplandı. Komşu hata %30.92, uzak hata %1.96. Oranların paydası tüm holdout kayıtlarıdır.

Train Macro F1 0.673626, V20 validation Macro F1 0.635813. Train skorları in-sample’dır. Train − Validation ve Train − Test Macro F1 farkları sırasıyla +0.037812 ve +0.013085. Accuracy farkları +0.030686 ve +0.014686.
