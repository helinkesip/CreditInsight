# CreditInsight

CreditInsight, kredi açılışında bilinen bilgilerden borçlunun kredi skoru
bandını tahmin eden bir makine öğrenmesi ders projesidir.

## Veri seti

[FHFA National Survey of Mortgage Originations (NSMO) v70](https://www.fhfa.gov/data/nsmo/puf)
veri setini kullanıyoruz. Hedef sınıfları `score_orig_r` sütunundaki
VantageScore 3.0 değerinden türetiyoruz.

| Sınıf | Skor bandı |
|---|---|
| Düşük | 670 altı |
| Orta | 670–739 |
| Yüksek | 740 ve üzeri |

## Çalıştırma

1. NSMO v70 CSV dosyasını `data/raw/nsmo_v70_1324_puf.csv` konumuna koy. Dosya zaten mevcutsa yeniden indirmene gerek yok.
2. VS Code'da proje kökünü aç ve mevcut Python ortamını notebook çekirdeği olarak seç.
3. Sırasıyla `notebooks/01_initial_eda.ipynb` ve `notebooks/02_data_exploration.ipynb` dosyalarını aç; her notebook'un hücrelerini baştan sırayla çalıştır.

Notebook'lar hem proje kökünden hem de `notebooks/` çalışma dizininden çalışabilir.
Proje kökü, üst dizinlerde `notebooks/` ve `data/metadata/nsmo_column_inventory.tsv`
aranarak `pathlib.Path` ile bulunur; bilgisayara özel yol veya Git kurulumu gerekmez.
Google Colab kullanılıyorsa aynı proje klasör yapısını koru ve çalışma dizinini
proje köküne veya `notebooks/` klasörüne ayarla.

İlk notebook ham CSV'yi ve `data/metadata/nsmo_column_inventory.tsv` envanterini okur.
İkinci notebook `data/raw/` altında önce `nsmo_v70_1324_puf_csv.zip`, sonra
`nsmo_v70_1324_puf.csv`, ardından `nsmo_v70_1324_puf.csv.zip` dosyasını arar;
ilk bulunan dosyayı okur. Türkçe sözlüğü `data/metadata/nsmo_dictionary.csv`
konumundan okur; tam sözlüğü `data/metadata/nsmo_full_dictionary.csv` ve deney
ayrımlarını `outputs/eda/nsmo_experiment_splits.csv` konumuna yazar.

Notebook'ların mevcut Markdown açıklamaları ve kayıtlı çıktıları korunmuştur;
bunlarda geçen eski dosya konumları yerine bu bölümdeki yolları kullan.
Gerekli veri veya kütüphaneler eksikse hücreleri çalıştırmadan önce ortamı kontrol et.

## Model eğitimi

```bash
python src/models/logistic_regression_train.py
python src/models/ordinal_logistic_regression_train.py
python src/models/two_stage_logistic_regression_train.py
```

İlk iki betik deney adı da alır (ör. `ordinal_spline`). Bütün modeller
`src/models/evaluation.py` içindeki ortak protokolü kullanır: ayarlar ve karar
eşikleri yalnızca Eğitim bölümünde çapraz doğrulamayla seçilir, Doğrulama
yalnızca ölçüm içindir, Test kullanılmaz. Sonuçlar `outputs/models/cv_protocol/`
altına yazılır; deney tabloları `logistic_regression_notebooks/02_logistic_regression_deney_sonuclari.ipynb`
dosyasındadır.

## Klasör yapısı

```text
CreditInsight/
├── .venv/
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
│       ├── nsmo_dictionary.csv
│       ├── nsmo_full_dictionary.csv
│       ├── nsmo_column_inventory.tsv
│       └── nsmo_column_inventory.xlsx
├── notebooks/
│   ├── 01_initial_eda.ipynb
│   └── 02_data_exploration.ipynb
├── outputs/
│   └── eda/
│       └── nsmo_experiment_splits.csv
├── .gitignore
└── README.md
```

Ham ve işlenmiş veri setleri ile sanal ortam Git tarafından takip edilmez.
Veri sözlükleri, sütun envanterleri ve gerekli EDA çıktıları takip edilebilir.
`data/processed/` henüz boştur; Git boş klasörleri saklamadığı için yeni bir
klonda gerektiğinde oluşturulabilir. Bu düzenleme preprocessing veya model geliştirme içermez.
