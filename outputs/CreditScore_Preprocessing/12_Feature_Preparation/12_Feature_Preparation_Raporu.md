# CreditInsight · Özellik hazırlama

Her sürüm 70.000 eğitim ve 15.000 validation satırında 59 sayısal model girdisi içerir. Hedef kodları Poor=0, Standard=1 ve Good=2 olarak saklandı. Müşteri grupları ve kaynak satır konumları ayrı Parquet dosyalarındadır.

## Özellikler ve seçim

Finansal oranlar, hesap toplamı, benzersiz kredi türü sayısı ve dokuz kredi türü göstergesi oluşturuldu. Tür göstergeleri, No_Loan ve Unknown durumlarını ayıran liste durumu ile birlikte kullanıldı. Not Specified kendi ikili göstergesine sahiptir. Sıfır payda, şüpheli kaynak ve geçersiz girdiler türetilmiş alanlarda eksik bırakıldı. Model matrislerinde bu sayısal boşluklar eğitim medyanıyla tamamlandı.

Altı riskli alanın karar anında erişimi doğrulanamadı. Bu alanlar, ilgili altı eksiklik göstergesi ve Balance_to_Salary baseline dışında tutuldu. On sekiz eksiklik göstergesi ve Balance_to_Salary ayrı denetim verisinde saklandı. Eğitimde 0 sabit veya tamamen eksik aday ve 1 birebir tekrar çıkarıldı. Yüksek korelasyon için otomatik eleme uygulanmadı. Gelir, borç, yatırım ve ödeme sayaçları gibi alanların kesim zamanı varsayımları seçim tablosunda belirtildi.

## Dönüşüm ve güvenlik

İki sürüm kategorik alanlarda güvenli one-hot kodlama kullandı. Ölçekli sürümde 9 sürekli veya oran sütunu eğitim istatistikleriyle standartlaştırıldı. Sayım, yaş, süre ve ikili göstergeler özgün ölçekte kaldı. Dört model matrisinde NaN ve sonsuz değer sayısı sıfırdır.

Validation, eğitimden öğrenilen nesnelerle dönüştürüldü. Eğitim ve validation müşteri kesişimi sıfırdır. Doldurulmuş veri, temizlenmiş eğitim girdisi, doldurucu ve v1 ayrım özetleri doğrulandı. Temiz giriş yolu önceki doldurma çıktılarıyla eşleşti. Ham biçim girişinin eğitim alt örneğindeki müşteri katlamasında yeniden fit edilip doğrulama müşterilerine uygulanabildiği sınandı. Nihai holdout ve ham test dosyalarına erişilmedi.

Sürümlerin klasörlerinde X, y, müşteri grupları, denetim metadata'sı, özellik listesi ve fit edilmiş pipeline bulunur. Pipeline yüklemeden önce aynı klasördeki iki Python modülünün Python yolunda bulunması gerekir.
