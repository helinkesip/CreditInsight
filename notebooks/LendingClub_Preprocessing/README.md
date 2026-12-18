# LendingClub V2 · Ön işleme

Bu klasör fonlanmış bireysel kredilerin başlangıç FICO sınıfını hazırlayan yedi notebook içerir. Hedef credit_score_class, 660–669 için 0, 670–739 için 1, 740–850 için 2 değerini alır. Hedef hiçbir model girdisine dahil edilmez.

## Yeniden üretme

1. [Kök kurulumunu](../../README.md) tamamlayın. [CSV dosyasını indirin](https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/resolve/main/accepted_2007_to_2018Q4.csv). Sıkıştırılmış dosya veya klasör yerine açılmış CSV'yi gösterin.
2. Kernel başlamadan önce örneğin `export LC_CSV="$HOME/Downloads/accepted_2007_to_2018Q4.csv"` kullanın. LC_CSV tanımlıysa önceliklidir. Tanımsızsa depo içindeki data/raw ve Downloads gibi konumlar aranır. Depo dışında çalışan kernel için LC_ROOT değişkenine depo kökünü verin.
3. [EDA çıktılarının](../LendingClub_EDA/outputs/) mevcut olduğunu doğrulayın. Eksikler varsa [EDA kılavuzuna](../LendingClub_EDA/README.md) göre yeniden üretin. Depo içinde Git erişimi gerekir. Bazı notebook'lar yerel çıktıların Git dışında kaldığını denetler.
4. Aşağıdaki sırayla her notebook'u ayrı ve temiz bir kernel'de baştan sona çalıştırın. Kaydedilmiş hücre çıktıları yerel veri dosyalarının yerine geçmez. Başarılı tekrar çalıştırmalar ilgili ara dosyaları yeniler.

Beklenen CSV SHA-256 özeti `3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a`. Özet uyuşmazsa veri sürümünü kontrol edin.

## İşlem sırası

Çıktılar depo köküne göre `data/processed/` altında oluşur. Aşağıdaki `*` öneki train, validation ve pilot_test dosyalarını temsil eder.

| Sıra | Amaç ve yöntem | Çıktı | Sınırlama |
|---|---|---|---|
| [01](01_Data_Validation.ipynb) | 50.000 satırlık parçalarla SHA-256, 151 sütun, tarih, FICO, ID tekilliği ve EDA eşleşmesi | Doğrulama tabloları | Kredi tekilliği müşteri tekilliğini göstermez. |
| [02](02_Target_and_Data_Split.ipynb) | 33 sayısal olmayan ID'yi ayırır. İki FICO sınırının sınıfını doğrular. Individual kayıtlarını yıl bazında böler. | `*_raw.parquet` · 152 sütun | Ortak başvurular ve reddedilmiş krediler kapsam dışıdır. |
| [03](03_Feature_Selection.ipynb) | 66 alanı açık listeyle seçer. 85 alanı, kimlikleri ve hedef kaynaklarını girdilerden çıkarır. | `*_selected.parquet` · 67 sütun | Fiyatlama öncesi sürümler kesinleşmedi. Özellikle mths_since_recent_bc_dlq için zamanlama kanıtı sınırlıdır. |
| [04](04_Missing_Values.ipynb) | Doldurmadan önce 16 ikili gösterge oluşturur. 66 Train medyanını tüm dönemlere uygular. | `*_imputed.parquet` · 83 sütun ve `missing_values_params.json` | Medyan yığılması oluşabilir. Sıfır ve eksik aynı anlama gelmeyebilir. |
| [05](05_Outliers_and_Feature_Engineering.ipynb) | IQR ve Z-skoru eşiklerini, nadir olayları ve oranları inceler. Kırpma ve satır eleme uygulanmaz. | Analiz ve kararlar, ek Parquet yok | Uç kullanım oranları ve tutarsız hesap sayılarının nedenleri doğrulanamadı. |
| [06](06_Encoding_and_Scaling.ipynb) | 66 nicel girdiyi Train ortalaması ve popülasyon sapmasıyla standartlaştırır. Kategori kodlaması gerekmez. | `*_scaled.parquet` · 83 sütun ve `standard_scaler_params.json` | Ölçekleme çarpıklığı gidermez. Gösterge ve hedef korunur. |
| [07](07_Final_Data_Preparation.ipynb) | İki sürümdeki sıra, hedef, şema, sonlu değerler ve kayıtlı parametreleri denetler. | Nihai kontroller, akış şeması ve değerlendirme planı | 2018 pilotu daha önce incelendi. Bağımsız nihai test değildir. |

| Bölüm | Kayıt | Kullanım |
|---|---:|---|
| 2016 Train | 425.618 | Parametre öğrenme ve eğitim |
| 2017 Validation | 401.154 | Model karşılaştırması |
| 2018 Pilot Test | 426.257 | Dönemler arası keşifsel değerlendirme |

Random Forest ve XGBoost için imputed, Logistic Regression ve MLP için scaled dosyaları kullanılır. İki sürüm aynı kayıtları içerir. Çapraz doğrulamada selected verilerinden başlayın. Her katın medyan ve ölçek parametrelerini yalnızca o katın eğitim kısmında öğrenin. Aşağıdaki modül sabit 2016 parametrelerini kullanır.

## Yeni gözlem

[Modül](../../src/preprocessing.py) depo kökünden çalıştırılan Python koduna aktarılabilir. Önce 04 ve 06 ile yerel JSON dosyalarını üretin. Aşağıdaki sentetik örnek yalnızca API kullanımını gösterir.

```python
import numpy as np
import pandas as pd
from src.preprocessing import FINAL_ALLOWLIST, prepare_new

frame = pd.DataFrame(0.0, index=[0], columns=FINAL_ALLOWLIST)
frame.loc[0, "revol_util"] = np.nan
imputed, scaled = prepare_new(frame)
assert imputed.shape == scaled.shape == (1, 82)
assert imputed.loc[0, "revol_util_is_missing"] == 1
```

Girdi her gözlem için tam 66 özgün sütunu, eğitimdeki finansal birimleriyle içermelidir. Sütun sırası değişebilir. Bilinmeyen değerleri NaN ile belirtin. Hedef, ID, gösterge, eksik veya yinelenen sütun ve sonsuz değer reddedilir. Fonksiyon satır indeksini korur. Şema denetimi finansal doğruluğu garanti etmez.

`scaled=False` yalnız doldurulmuş girdileri ve `scaled=True` yalnız standartlaştırılmış girdileri döndürür. Varsayılan çağrı her ikisini verir. Özel parametre klasörü için `params_dir` kullanın. Parametreler, ham CSV ve Parquet dosyaları Git dışında tutulur.
