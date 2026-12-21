# XGBoost V01 · Başlangıç modeli

Beş ortak CV fold'u CPU üzerinde fold başına 500 sabit boosting turuyla eğitildi. Fold validation performans ve öğrenme eğrileri için kullanıldı. Ana ölçüt olan Macro F1 ortalaması 0.6255, örnek standart sapması 0.0100 oldu. 70.000 tekil OOF kaydında Macro F1 0.6256, ROC-AUC Macro OvR 0.8131 ve log loss 0.7418 olarak hesaplandı.

## Çalışma süresi ve çıktılar

Beş modelin toplam eğitim süresi 105.73 saniye, toplam validation tahmin süresi 0.97 saniyedir. Fold ölçümleri, birleştirilmiş tahminler, kazanç tablosu ve görseller ilgili klasörlerdedir. Veriler ortak CV Tree-based matrislerine aittir. Model ve girdi özetleri çalışma metadata'sına kaydedildi.
