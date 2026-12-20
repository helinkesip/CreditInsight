# CreditInsight · Çapraz doğrulama veri altyapısı

Mevcut beş müşteri fold'u 70.000 satır ve 8.750 müşteri için arşivden okundu. Fold üyelikleri ve satır sırası korundu. Her müşteri bir fold'da validation, dört fold'da eğitim tarafında yer alıyor. Eğitim ve validation müşteri kesişimi her fold'da sıfır. Fold validation kümelerinin birleşimi tüm eğitim müşterilerini bir kez kapsıyor.

## Dönüşümler ve özellik şeması

Fold'lara göre Tree-based/Scaled sütun sayıları F1 59/59, F2 59/59, F3 59/59, F4 59/59, F5 59/59. Her fold iki sürümde de 59 sütun üretti. Bütün model girdilerindeki eksik ve sonsuz değer sayısı sıfır. İki sürümün müşteri grupları, kaynak satırları ve kodlanmış hedefleri birebir eşleşti. Kaydedilen Parquet dosyaları tekrar okundu. Fit kapsamı, sınıf oranları ve süreler ilgili CSV tablolarında yer alıyor. Paylaşılan doldurma ve mühendislik süreleri iki sürüm için tekrarlanmış maliyet olarak toplanmamalıdır.

Her fold'un doldurucusu, yardımcı Random Forest modelleri, medyanları, encoder kategorileri ve varsa ölçek istatistikleri o fold'un eğitim müşterilerinden öğrenildi. Validation dönüşümü fit edilmiş nesne durumunu değiştirmedi. Geçmiş kullanan tahminler ilk beş ayda gelecek aylar çıkarıldığında aynı kaldı.

## Metodolojik sınırlama

Ortak uç değer düzeltmesinde yedek medyan ve güvenilir geçmiş kullanıldı. Medyanlar yalnız fold eğitiminde hesaplandı. Düzeltme sayılarına 08_outlier_corrections.csv dosyasından ulaşılır.


Temizlik eşikleri, doldurma yöntemi kararları ve baseline tasarımı önceki çalışmalarda v1 eğitim kümesinin tamamı incelenerek belirlendi. Fold'lardaki parametre fit işlemleri ayrık olsa da bu tasarım, ön işleme stratejisinin tüm seçim sürecini iç içe CV ile yeniden değerlendirmez. Sonuçların yorumu bu dondurulmuş protokol için geçerlidir.

Mevcut v1 ayrımı korundu. Bağımsız validation ve holdout dosyaları kullanılmadı. Bu çalışma sınıflandırma modelleri için veri altyapısı üretir.
