# CreditInsight • Lending Club EDA

## VS Code

1. ZIP içeriğini mevcut projenin köküne açın. Altı notebook notebooks/LendingClub_EDA dizininde yer alır. Tek başına bu klasörü açmak da mümkün.
2. VS Code’da Python ve Jupyter uzantılarını kullanın. Proje kökünden seçtiğiniz Python ortamında aşağıdaki komutu çalıştırın ve notebook için aynı ortamı seçin.

    python -m pip install -r notebooks/LendingClub_EDA/requirements.txt

3. [Ham CSV](https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/blob/main/accepted_2007_to_2018Q4.csv) bilgisayarın Downloads klasöründe, proje data/raw altında ya da notebook’larla aynı klasörde olabilir. LC_CSV ortam değişkeni de kullanılabilir. Yaklaşık 1,68 GB dosya arşive eklenmedi.
4. Kaydedilmiş çıktıları doğrudan okuyabilirsiniz. Tekrar üretmek için 01’den başlayıp 06’ya kadar Run All kullanın. 01 veri sözlüğünü ve yalnız yerelde kalacak .eda_cache/train.npz dosyasını oluşturur. 03 ile 05 önbelleğe ihtiyaç duyar. 06 yalnız toplu CSV dosyalarını okur.
5. İlk çalıştırma büyük dosyanın tamamını tarar. Bellek sıkıntısında 01 bitince kernel’i yeniden başlatın.

## Ön işleme ekibine teslim

Önce 06_EDA_Summary.ipynb ve outputs/06_on_isleme_kararlari.csv ile başlayın. CSV virgülle ayrılmış UTF-8 biçimindedir. Excel içe aktarmada ayırıcıyı virgül ve sayısal ondalık ayracını nokta seçin. Satır düzeyinde veri paylaşmayın. 01–05 ayrıntı ve gerekçeleri taşır. 2018 daha önce pilotta kullanılmıştır. Bu çalışmada yeni bir model eğitilmedi.

Tüm grafikler notebook içine gömülüdür. Sözlüğün sütun sırası SHA-256 ile doğrulanan CSV sürümüne bağlıdır. 
