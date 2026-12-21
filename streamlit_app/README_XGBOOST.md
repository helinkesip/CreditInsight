# CreditInsigt · V18 XGBoost servisi

Servis, V18’in 70.000 kayıtla eğitilmiş modelini ve fit edilmiş preprocessing dosyasını kullanır. V13-S04’ün 39 sıralı özelliği, V16-T017 ayarları, W09 ve S02 eşikleri korunur. Model yüklemek veya tahmin üretmek için notebook, deney çıktı klasörü veya Streamlit gerekmez.

## Kullanım

Depo kökünden bağımlılıkları kurun.

    python -m pip install -r streamlit_app/requirements-xgboost.txt

    from streamlit_app.services.xgboost import load_service

    service = load_service()
    batch_predictions = service.predict_batch(raw_customer_panel)
    customer_predictions = service.predict_customer(
        raw_one_customer, through_month="April", explain=True
    )
    results, explanation = service.explain(raw_one_customer)

Girdi, aynı müşteri için gözlemlenmiş ayları ayrı satırlarda içeren bir pandas DataFrame’dir. Sütun sözleşmesi artifacts/xgboost/config.json içindeki Required_Clean_Input alanındadır. Source_Row eksikse giriş sırasına göre oluşturulur. Customer_ID ve Month, kronoloji ve eşleştirme için gereklidir. Kayıtlı modelin takvim ayları January–August arasındadır. Ham girişte Credit_History_Age, örneğin 10 Years and 3 Months, arşivdeki ham biçimi izler. v1 temizlikten geçmiş panel için input_kind="cleaned" kullanın. Hedef, isim ve SSN, model girdisine alınmaz. Verilmeyen geçmiş gözlemler oluşturulmaz.

Toplu tahminler girdi sırasını korur. Özgün olasılıklar ayrı sütunlarda, S02 sonucu Predicted_Class alanındadır. explain=True, tahmin edilen sınıf için mutlak büyüklüğe göre ilk beş işaretli SHAP katkısını ve Türkçe etiketini döndürür. explain metodu ayrıca üç sınıfın ham marjlarını, baz değerlerini ve katkı dizisini sağlar. Bu katkılar modelin ham skor ölçeğindedir. Kredi skoru sınıfı kredi onayı değildir ve SHAP katkısı finansal veya nedensel etkiyi göstermez.

## Ortak Streamlit ortamı

Ortak uygulama Python 3.12.12 ile çalışır. `streamlit_app/requirements.txt` ortak paket sabitlerini ve XGBoost eklerini birlikte kurar.

Windows’ta Git kaynakları CRLF ile açarsa Logistic Regression ve MLP manifestlerinin LF kaynak hash’leri uyuşmaz. Kurulu `credit_insight` paketini, depo kökünde aşağıdaki gibi `origin/main` arşivinden oluşturun. Python 3.12.12’yi seçtikten sonra PowerShell’de çalıştırın.

```powershell
$root = (Get-Location).Path
python -m venv .venv\shared-3.12.12
$py = Join-Path $root '.venv\shared-3.12.12\Scripts\python.exe'
$snapshot = Join-Path $root '.venv\origin-main-lf'
New-Item -ItemType Directory -Path $snapshot -Force | Out-Null
$archive = Join-Path $snapshot 'credit_insight_src.zip'
git -c core.autocrlf=false archive --format=zip --output=$archive origin/main -- pyproject.toml src
& $py -m zipfile -e $archive $snapshot
Push-Location $snapshot
& $py -m pip install -r (Join-Path $root 'streamlit_app\requirements.txt')
Pop-Location
Set-Location (Join-Path $root 'streamlit_app')
& $py -m streamlit run app.py
```

Uygulamayı başlatırken `PYTHONPATH` üzerinden depodaki `src` klasörünü eklemeyin. Paket, arşivdeki LF kaynaklarından normal kurulumla yüklenir.

## Kayıtlar ve doğrulama

- model.json ve preprocessor.joblib, V18’in byte düzeyinde aynı kopyalarıdır. Joblib yalnızca güvenilir paketle kullanılmalıdır. Özgün pickle sınıfları yalnız XGBoost yükleyicisinde yerel eşlerine bağlanır. Python oturumundaki diğer modül adları değişmez.
- metrics.json içinde V17 geliştirme CV skorları, in-sample train, bağımsız validation ve holdout sonuçları ayrı bölümlerdedir.
- Bu worktree’de SHAP arşivi yoktur. Yerel SHAP kayıtlı modelden dinamik hesaplanır.
- Regresyon testleri, kayıtlı V20/V21 olasılıklarını ve sınıflarını, V22 yerel açıklamalarını, tekil/toplu tahmini ve kronolojik kesimi doğrular. Testlerin referans veri ve çıktı dosyalarına ihtiyacı vardır. Servisin normal çalışması bu dosyalara bağlı değildir.

    python -m unittest discover -s streamlit_app/tests -v
