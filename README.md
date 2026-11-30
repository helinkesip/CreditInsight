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
