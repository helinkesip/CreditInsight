# CreditInsight

Önceki NSMO çalışmaları `archive/nsmo-v1` branch’inde arşivlenmiştir.

## V2 · LendingClub

CreditInsight, fonlanmış bireysel kredilerde kredi başlangıcındaki FICO kategorisini tahmin etmek için veri hazırlar. Gelecekteki ödeme performansı veya temerrüt bu çalışmanın hedefi değildir.

- [Keşifsel veri analizi (EDA)](notebooks/LendingClub_EDA/README.md) altı notebook, veri sözlüğü ve 20 toplu çıktı içerir.
- [Ön işleme kılavuzu](notebooks/LendingClub_Preprocessing/README.md) yedi aşamayı, üretilen dosyaları ve araştırma sınırlarını açıklar.
- [Yeni gözlem hazırlama](src/preprocessing.py) 2016 eğitim parametrelerini yeniden öğrenmeden uygular.

## Kurulum ve veri

Depo kökünde Python sanal ortamını oluşturun. Çalışma Python 3.13 ile kontrol edildi.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

[Ham CSV’yi indirin](https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/resolve/main/accepted_2007_to_2018Q4.csv). [Dosya sayfası](https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/blob/main/accepted_2007_to_2018Q4.csv) üzerinden de erişilebilir. Yaklaşık 1,68 GB boyutundaki açılmış dosya için LC_CSV değerini gerçek konuma göre ayarlayın.

```bash
export LC_CSV="$PWD/data/raw/accepted_2007_to_2018Q4.csv"
```

Dosya başka yerdeyse taşımadan o yolu kullanabilirsiniz. Kernel bu ortam değişkenini görmelidir. VS Code'da Python ve Jupyter uzantılarıyla .venv kernel'ini seçin. Ön işleme klasöründeki 01–07 notebook'larını sırayla açıp her birinde tüm hücreleri çalıştırın. Her notebook için temiz kernel kullanın. Depodaki EDA çıktılarını kullanıyorsanız EDA'yı yeniden çalıştırmanız gerekmez.

2016 eğitim verisi, 2017 model karşılaştırması ve 2018 daha önce incelenmiş pilot test için ayrılmıştır. Model girdileri 66 finansal özellik ve 16 eksiklik göstergesinden oluşur. Ham dosyayı, satır düzeyindeki Parquet dosyalarını ve yerel parametreleri paylaşmayın.
