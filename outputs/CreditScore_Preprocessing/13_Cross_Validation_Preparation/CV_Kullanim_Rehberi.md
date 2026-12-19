# Ortak çapraz doğrulama kullanım rehberi

## Model ve klasör eşleşmesi

| Model | Dizin |
|---|---|
| Random Forest ve XGBoost | data/processed/cv_ready/v1/tree_based/F1–F5 |
| Logistic Regression ve MLP | data/processed/cv_ready/v1/scaled/F1–F5 |

Dört model de cv_fold_indices.npz ile tanımlanan aynı beş fold'u kullanır. Her F1–F5 klasöründe eğitim ve dışarıda bırakılan validation için ayrı X, y ve groups Parquet dosyaları vardır. X dosyalarının sütun sırası feature_names.csv dosyasındadır. y ve groups dosyalarındaki Source_Row değerleri aynı sırayı denetlemek içindir. Bu alan ve Customer_ID yalnızca hizalama ve gruplamada kullanılır. Hedef kodları Poor=0, Standard=1 ve Good=2'dir.

## Eğitim ve değerlendirme

1. Hazır X dosyalarından çalışırken preprocessing'i yeniden fit etmeyin. Bu dosyalarda doldurma, kodlama ve gerekiyorsa ölçekleme zaten fold eğitiminde öğrenildi.
2. Her fold'da sınıflandırma modelini sıfırdan eğitin. Fold validation dosyaları dış değerlendirme içindir. Bu kayıtları model fit işlemine, dönüşüm fit işlemine, eşik ayarına veya eğitim turu seçimine katmayın.
3. Early stopping için sabit eğitim turu kullanın veya fold'un eğitim müşterilerinden grup bazlı bir iç küme ayırın. İç kümede bağımsız erken durdurma ölçümü için ön işlemeyi sadece iç eğitim müşterileriyle fit edip iç kümeye transform uygulayın. Dış fold validation'ı tek seferlik değerlendirme için saklayın.
4. Aynı değerlendirme ölçütlerini beş fold'da raporlayın. Ortalama ve örnek standart sapmayı birlikte verin. Her fold'un ayrı sonucunu saklayın.
5. data/processed/model_ready/v1/ tam v1 eğitim ve bağımsız validation değerlendirmesi için kullanılmaya devam eder.

## Yeniden kullanım ve paylaşım

Küçük paylaşım dosyaları 13_Cross_Validation_Preparation.ipynb, iki Python modülü, bu rehber, CSV/Markdown/JSON raporları ve cv_fold_indices.npz arşividir. Arşiv doğrudan müşteri kimliği içermez. İndeksler yalnız kaynak SHA-256 değeri doğrulanan train_cleaned.parquet ile kullanılmalıdır.

Google Drive paylaşımı için data/processed/cv_ready/v1/ klasörünün tamamını koruyarak kopyalayın. Parquet dosyaları ile fold'a özel öğrenilmiş Joblib modelleri bu klasördedir. Modüller kök dizindedir. Hazır matrisler için Joblib yüklemek gerekmez. Güvenilen Joblib dosyasını yüklemek için bu kökü Python modül yoluna ekleyin ve pipeline_metadata.json içindeki paket sürümlerini kullanın.
