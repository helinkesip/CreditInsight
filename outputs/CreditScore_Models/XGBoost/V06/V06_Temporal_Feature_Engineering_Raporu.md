# XGBoost V06 · Müşteri geçmişi ve temporal özellikler

Yirmi yeni model, sabit V05-C06 parametreleri ve W09 ağırlıklarıyla beş ortak müşteri fold'unda değerlendirildi. İlk ay dahil her senaryonun OOF kapsamı 70.000 kayıttır. FE00'ın 59 sütunu ve kayıtlı V05-C06 fit'leri doğrulandı.

## Adaylar

- En yüksek Macro F1 · FE01. Macro F1 0.654770 ± 0.008686, FE00'a göre eşleştirilmiş fark +0.005234 ± 0.001992, özellik sayısı 87.
- En düşük genelleme farkı · FE01. Macro F1 0.654770 ± 0.008686, FE00'a göre eşleştirilmiş fark +0.005234 ± 0.001992, özellik sayısı 87.
- Özellik verimliliği · FE01. Macro F1 0.654770 ± 0.008686, FE00'a göre eşleştirilmiş fark +0.005234 ± 0.001992, özellik sayısı 87.

## Zaman ve sınıf analizi

Ay ve geçmiş kayıt sayısı tabloları sınıfların duyarlılık ve F1 değerleriyle birlikte saklandı. Geçmiş sayısı bu panelde takvim ayıyla birebir ilişkili olduğu için sonraki aylardaki artış tek başına geçmiş bilgisine atfedilemez. Ay içindeki FE00 farkları aynı örnekler ve fold'lar kullanılarak ölçüldü. Gain ve validation grubuna göre permütasyon sonuçları yorumlama amaçlıdır.

## Temporal güvenlik ve yeniden kullanım

Önceki aylardan güvenilir ve doldurma öncesi değerler alındı. Gelecek ay değiştirme, önek koruma ve müşteri izolasyonu testleri geçti. Gecikme, sorgu ve taksit alanlarının önceki ay kapanış verisinin sonraki tahmin ayında erişilebilir olduğu çalışma varsayımıdır. Kesin erişim zamanı doğrulanmamış aynı ay türevleri varsayılan olarak kapalıdır. Kaynak ham biçim denemesi, temiz eğitim panelinden oluşturulan bir örnekle yapıldı; gerçek ham dosya kullanılmadı. Fold popülasyon parametreleri bütün fold eğitim döneminde öğrenildi. Bu çalışma aylık yeniden fit edilen bir üretim backtest'i değildir.

Önceki temizlik ve ön işleme tercihleri tam v1 eğitim kümesinden araştırıldı. V06 adayları aynı CV üzerinden seçildiği için sonuçlar bağımsız nihai test performansı değildir. V07 için fold indeksleri, 59 sütunlu taban, üç anahtarlı ek özellik grubu ve hedef/ay/grup metadata'sı feature_sets klasöründedir. Nihai özellik kümesi kullanıcı kararına bırakılmıştır.
