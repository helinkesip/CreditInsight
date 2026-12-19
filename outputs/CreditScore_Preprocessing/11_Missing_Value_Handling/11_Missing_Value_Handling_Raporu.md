# CreditInsight · Eksik değer doldurma deneyleri

Eğitim Parquet özeti ve v1 ayrım indekslerinin özetleri doğrulandı. 70.000 müşteri-ay kaydında 71.657 eksik hücre ve 3.550 korunmuş şüpheli hücre bulundu. Şüpheli hücreler öğrenme, geçmiş, çapraz hesap ve yapay doğruluk referanslarından çıkarıldı. Katlama eğitiminde ve değerlendirmesinde müşteri kesişimi sıfırdır.

## Deney düzeneği

Beş müşteri katlaması ve üç rastgelelik sabitiyle 1110 ayrı gizleme deneyinde 784027 hücre görünümü sınandı. Her yöntem ilgili deneyin aynı maskesini kullandı. Eğitim medyanı, modu, geçmiş yöntemleri ve uygun alanlarda kural, KNN ve yardımcı regresyon karşılaştırıldı. KNN 768 gözlemle, orman en çok 3.500 gözlemle çalıştı. Süre ölçümleri bu büyüklüklere aittir. XGBoost ortamda kurulu olmadığı için ölçülemedi.

B ve E senaryolarında kişisel geçmiş erişilemez. A'da müşteri başına tek, C'de ardışık iki ya da üç gözlem kullanılması hedeflenen maske sayısını sınırlayabilir. D yalnız iki finansal alanı birlikte gizler. Bu senaryolar yapay gözlemler üzerindeki karşılaştırmadır. Gerçek eksik hücrelerin doğruluğunu doğrudan ölçmez. Ortalama ve standart sapmalar katlama ile tekrar gözlemleri üzerinden verilmiştir.

## Yapısal kredi eksiklikleri

Boş 8.056 listenin 7.718'inde kredi sayısı sıfırdır. Belirsiz kalan 338 gözlemin 289 tanesinde önceki güvenilir adet, 0 tanesinde önceki güvenilir liste bulunur. Kaynağın Not Specified etiketi, tekrarları ve sırası korunur. Dolu listelerle yapılan yapay maskeleme, yapısal olarak boş listeler için başarı tahmini vermez.

## Gelir, maaş ve kredi geçmişi

- Annual_Income için A senaryosunda formül kapsamı %84,42. Bu ortak kayıtlarda formülün MAE değeri 1 883,73, eğitim medyanının değeri 29 755,77. İki alan da gizlendiğinde geçmiş ve medyanla tamamlanan yöntemin MAE değeri 1 271,67, doğrudan medyanın değeri 16 318,99.
- Monthly_Inhand_Salary için A senaryosunda formül kapsamı %99,01. Bu ortak kayıtlarda formülün MAE değeri 156,64, eğitim medyanının değeri 2 443,93. İki alan da gizlendiğinde geçmiş ve medyanla tamamlanan yöntemin MAE değeri 115,12, doğrudan medyanın değeri 1 331,71.

Gelir ve maaş için yıllıklaştırma katsayısı 12'dir. Formülün erişemediği kayıtlarda önceki güvenilir müşteri gözlemleri ve eğitim medyanı değerlendirilmiştir. Sayısal tutarlılık açısından dağılım ve zaman etkileri aşağıda ayrıca verilmiştir.

Kredi geçmişinde takvim ayı kuralının ortalama kapsamı %42,19 ve kapsanan deneylerde ortalama MAE 0,000 aydır. Medyanla tamamlanan kuralın tüm senaryolarda MAE değeri 47,73 ay, eğitim medyanının değeri 82,70 aydır.

## Dağılım ve zaman etkileri

- Annual_Income, Formül + güvenilir geçmiş + medyan. Tahmin eksi gerçek standart sapma -1 105,29, ortalama mutlak aylık değişim farkı 1 146,44, korelasyon farkı 0,00.
- Monthly_Inhand_Salary, Formül + güvenilir geçmiş + medyan. Tahmin eksi gerçek standart sapma -5,34, ortalama mutlak aylık değişim farkı 106,78, korelasyon farkı 0,00.
- Monthly_Balance, Random Forest regresyonu. Tahmin eksi gerçek standart sapma -17,30, ortalama mutlak aylık değişim farkı -6,49, korelasyon farkı 0,05.
- Total_EMI_per_month, Random Forest regresyonu. Tahmin eksi gerçek standart sapma -26,08, ortalama mutlak aylık değişim farkı 28,80, korelasyon farkı 0,12.
- Credit_History_Age, Takvim ayı kuralı + medyan. Tahmin eksi gerçek standart sapma -53,66, ortalama mutlak aylık değişim farkı 0,00, korelasyon farkı 0,05.

Pozitif veya negatif farklar tahminlerin dağılımı genişletip daralttığını ya da zamansal değişkenliği artırıp azalttığını gösterir. Katsayı ve farklar aynı karşılaştırılabilir gözlemler üzerinden hesaplandı. Düşük MAE tek başına finansal ve aylık tutarlılığın korunduğunu göstermez. Tam dağılım özetinde yüzdelikler ve en sık tahminin payı da yer alır.

## Sütunlara göre karar önerileri

| Değişken | Eksik | Geçmiş kapsamı (%) | İstatistiksel aday | MAE / doğruluk | Öneri |
|---|---:|---:|---|---:|---|
| Credit_Mix | 14081 | 84,55 | Geçmiş modu + Eğitim modu | 0,679 | Geçmiş modu |
| Monthly_Inhand_Salary | 10506 | 85,29 | Formül + güvenilir geçmiş + medyan | 157,302 | Gelir–maaş ×12/÷12 |
| Type_of_Loan | 8056 | 0,00 | Geçmiş modu + Eğitim modu | 0,442 | Sıfırla doğrulanmış No_Loan, diğer boşlarda Unknown |
| Credit_History_Age | 6294 | 86,38 | Takvim ayı kuralı + medyan | 47,734 | Takvim ayı kuralı |
| Amount_invested_monthly | 6190 | 86,11 | Random Forest regresyonu | 102,611 | Random Forest regresyonu |
| Payment_Behaviour | 5373 | 87,08 | Eğitim modu | 0,272 | Eğitim modu |
| Num_of_Delayed_Payment | 5352 | 86,58 | Geçmiş medyanı + Eğitim medyanı | 3,407 | Geçmiş medyanı |
| Occupation | 4921 | 87,54 | Geçmiş modu + Eğitim modu | 0,457 | Geçmiş modu |
| Age | 1912 | 86,04 | Son güvenilir değer + Eğitim medyanı | 5,258 | Son güvenilir değer |
| Changed_Credit_Limit | 1499 | 88,59 | Geçmiş medyanı + Eğitim medyanı | 3,415 | Geçmiş medyanı |
| Num_Credit_Inquiries | 1366 | 87,92 | Son güvenilir değer + Eğitim medyanı | 1,934 | Son güvenilir değer |
| Num_Credit_Card | 1309 | 100,00 | Son güvenilir değer + Eğitim medyanı | 0,937 | Son güvenilir değer |
| Interest_Rate | 1234 | 100,00 | Geçmiş medyanı + Eğitim medyanı | 4,142 | Geçmiş medyanı |
| Total_EMI_per_month | 1134 | 100,00 | Random Forest regresyonu | 33,252 | Random Forest regresyonu |
| Monthly_Balance | 860 | 87,44 | Random Forest regresyonu | 36,150 | Random Forest regresyonu |
| Num_Bank_Accounts | 819 | 100,00 | Son güvenilir değer + Eğitim medyanı | 1,222 | Son güvenilir değer |
| Annual_Income | 413 | 100,00 | Formül + güvenilir geçmiş + medyan | 3 510,815 | Gelir–maaş ×12/÷12 |
| Num_of_Loan | 338 | 85,50 | Random Forest regresyonu | 0,575 | Random Forest regresyonu |

Unknown etiketi, bilinmeyen bir değeri açık bir kategoriyle temsil eder. Doğruluk ve Macro F1 bu etiket için tanımsızdır. Altı riskli girdi, yardımcı tahmin modellerinin tasarımında kapsam dışındadır. Yöntem tablosu kullanıcı kararı için hazırlanmıştır. Bu çalışma yalnızca yapay maskeleme tahminleri üretir.
