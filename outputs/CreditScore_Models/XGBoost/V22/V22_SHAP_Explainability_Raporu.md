# V22 · V18 XGBoost SHAP açıklamaları

V21’de değerlendirilmiş 15.000 holdout kaydının tamamı, kayıtlı V18 modeli ve 39 sıralı özellik ile açıklandı. TreeExplainer, Poor, Standard ve Good sınıflarının **ham model marjlarını** açıkladı. Baz değer ile 39 katkının toplamı ilgili marjı verdi. En büyük mutlak toplamsallık farkı 1.66e-06. Özgün olasılıklar marjların softmax dönüşümüyle ve V21 tahminleriyle karşılaştırıldı. S02 sınıfı ayrı kaydedildi. SHAP katkıları eşik kuralını veya olasılık puanı değişimini doğrudan açıklamaz.

## Global önem

Üç sınıf eşit ağırlıklı ele alındığında en yüksek ortalama mutlak katkıya sahip beş özellik Outstanding_Debt, Delay_from_due_date, FE01_Num_Credit_Inquiries_Min, Num_Credit_Card, Credit_History_Age. Sınıf başına ilk üç özellik aşağıdadır.

- **Poor** · Outstanding_Debt, Num_Credit_Card, Delay_from_due_date
- **Standard** · Outstanding_Debt, Num_of_Delayed_Payment, Num_Bank_Accounts
- **Good** · Outstanding_Debt, Delay_from_due_date, FE01_Num_Credit_Inquiries_Min

Özellik ailesi başına toplam ortalama mutlak katkı FE01 0.4015, Finansal oran 0.0582, Ham / taban 1.0653. Ailelerin özellik sayıları farklıdır. Ham/taban grubu güncel finansal ve kodlanmış girdileri de içerir. Beeswarm ve dependence görselleri için 2500 sabit tohumlu kayıt kullanıldı. Tabloların hesapları 15.000 kaydı kapsar.

## Yerel örnekler ve müşteri geçmişi

Güven, S02’nin seçtiği sınıfın özgün olasılığıdır. Waterfall grafikleri bu sınıfın ham marjını ve ona katkı veren özellikleri gösterir. Müşteri grupları örtüşebilir. Aylık grafiklerde her müşteri için son ayın tahmin sınıfının marjı sekiz ay boyunca karşılaştırıldı.

- 8 ay doğru · 543 müşteri ve 4344 kayıt.
- 8 ay yanlış · 191 müşteri ve 1528 kayıt.
- Değişken etiket · 1126 müşteri ve 9008 kayıt.
- Sabit etiket · 749 müşteri ve 5992 kayıt.

TreeSHAP hesaplama süresi 3.09 saniye. Bu çalıştırmada önbellek kullanımı hayır.

Bu açıklamalar model katkılarıdır. Nedensel yorum, gerçek finansal etki tahmini veya kredi onay kararı olarak kullanılmamalıdır. Holdout sonuçları model ya da eşik seçiminde kullanılmadı.
