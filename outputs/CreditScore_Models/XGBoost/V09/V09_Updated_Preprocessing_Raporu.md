# XGBoost V09 · Uç değer politikası karşılaştırması

V07-S03 ve V09 aynı 70.000 OOF kaydı ve beş müşteri fold'u üzerinde karşılaştırıldı. V09, 87 özellikli FE01 ile aynı XGBoost ayarlarını ve yalnız eğitim etiketlerinden hesaplanan W09 ağırlıklarını kullandı. Beş yeni fit, 150 sabit tur çalıştı. Eski checkpoint veya eski temporal türev kullanılmadı.

## Fold ve OOF sonuçları

- Accuracy fold farkı -0.000100 ± 0.000792.
- Balanced_Accuracy fold farkı +0.000193 ± 0.000495.
- Macro_F1 fold farkı -0.000015 ± 0.000603.
- Weighted_F1 fold farkı -0.000102 ± 0.000799.
- Macro_Precision fold farkı -0.000063 ± 0.000631.
- Macro_Recall fold farkı +0.000193 ± 0.000495.
- ROC_AUC_Macro_OvR fold farkı +0.000106 ± 0.000191.
- Quadratic_Weighted_Kappa fold farkı +0.000037 ± 0.001716.
- Log_Loss fold farkı -0.000209 ± 0.000422.

Birleşik Macro F1 V07-S03 için 0.654792, V09 için 0.654784. V09 fold Macro F1 farkı 3 fold'da pozitif, 2 fold'da negatif. Eğitim eksi validation Macro F1 farkı eski ve yeni modelde 0.014313 ve 0.014726. Validation eksi eğitim log loss farkı 0.031246 ve 0.031228.

Poor → Good ve Good → Poor hata sayılarının toplam farkı +3. Sınıf kesinliği, duyarlılık, F1, ay bazlı metrikler, yaprak sayısı, eğitim süresi ve gain tabloları ayrı saklandı. Eski eğitim süreleri arşiv ölçümüdür.

## Sayaçlar ve temporal güvenlik

Eski taban özetleri 10/10 fold-bölüm kombinasyonunda dosya özetiyle doğrulanabildi. Dört sayaç ve Total_Accounts dağılımları bu satırlarda sınıf bazında karşılaştırıldı. Değeri değişen validation kayıtlarında eski ve yeni doğruluk ayrı ölçüldü. Fold eğitim kümeleri aynı müşterileri farklı fold'larda tekrar içerdiğinden eğitim değişim sayıları bağımsız kayıt toplamı olarak yorumlanmaz.

FE01 aynı V06 hesaplarını kullanır. Gözlemlenmiş uç gecikme ve sorgu değerleri onarımdan sonra kronolojik kaynağa alındı. İlk kaynak boşlukları geçmişe taşınmadı. Önceki ayları kesme ve sonrakileri değiştirme kontrolleri tamamlandı. Karar zamanındaki kaynak erişimi için kullanıcı doğrulaması gerekir. Bu karşılaştırma ortak CV performansıdır ve bağımsız nihai test performansı değildir.
