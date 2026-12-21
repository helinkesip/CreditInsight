# V11 · Sistematik müşteri hataları ve SHAP

V09 Multiclass XGBoost + FE01 (87 özellik) açıklandı. V08’de altı V07 stratejisinin sekiz ay boyunca ortak hataya düştüğü 729 müşterinin (521 sabit, 208 değişken etiketli) kimliği V09 ile eşleştirildi. V10’un kayıtlı sayıları ve sınıf dağılımları doğrulandı. V09 bu kohortta 5.832 aydan ikisini doğru tahmin etti.

## Sınıf içi farklar

Başarılı kontrol grubu aynı sabit gerçek sınıfta, V08 ortak hata kohortu dışında ve V09’da sekiz aydan en az yedisinde doğru tahmin edilen müşterilerden oluşur. Ay değerleri önce müşteri medyanına indirgenir. Sıra-biseriyel etki −1 ile +1 arasındadır. Pozitif değer sistematik grupta daha yüksek müşteri değerlerine işaret eder. FE01’de eksik müşteri özetleri geçerli örneklem sayısından çıkarılır.

Aşağıdaki özet sabit etiketli grubu gösterir. CSV’de değişken etiketli 208 müşteri için aynı sınıfta gözlenen aylara göre ayrı medyanlar yer alır. Bu müşteriler birden fazla gerçek sınıfta katkıda bulunabilir.

- **Poor** · 61 sistematik ve 552 başarılı müşteri. En büyük etkiler FE01_Num_Credit_Inquiries_Min (-0.95), FE01_Num_Credit_Inquiries_Mean (-0.95), FE01_Num_Credit_Inquiries_Median (-0.95).
- **Standard** · 404 sistematik ve 1941 başarılı müşteri. En büyük etkiler Outstanding_Debt (+0.70), Debt_to_Annual_Income (+0.60), Num_of_Loan (+0.55).
- **Good** · 56 sistematik ve 256 başarılı müşteri. En büyük etkiler Total_Accounts (+0.94), Num_of_Delayed_Payment (+0.80), FE01_Num_of_Delayed_Payment_Mean (+0.79).

## Ham karar skoruna SHAP katkıları

Kesin TreeSHAP ile 1740 kayıt, 1510 benzersiz müşteri açıklandı. Diğer 985 kayıt/955 müşteri, Sistematik · değişken 394 kayıt/207 müşteri, Sistematik · sabit 361 kayıt/348 müşteri. Sabit rastgele tohum 42 ile fold × kohort × gerçek sınıf × tahmin grubunda en çok 24 müşteri ve müşteri başına bir ay seçildi. Bir müşteri farklı hata yönlerinde birden fazla kez görünebilir. Sonuçlar bu eşiklerle seçilen örneklemi betimler; hata yönlerinin genel sıklığını göstermez. Her satır yalnızca kayıtlı OOF modeliyle açıklandı ve model olasılıkları saklanan V09 tahminleriyle eşleşti.

Yanlış gruplarda tahmin − gerçek ham skor farkı için ortalama mutlak katkıya göre ilk özellikler şöyledir.

- **Good → Poor** · Outstanding_Debt (+0.926 ortalama katkı, 94 müşteri).
- **Good → Standard** · Delay_from_due_date (+0.036 ortalama katkı, 180 müşteri).
- **Poor → Good** · Outstanding_Debt (+0.511 ortalama katkı, 271 müşteri).
- **Poor → Standard** · Outstanding_Debt (+0.247 ortalama katkı, 171 müşteri).
- **Standard → Good** · Delay_from_due_date (+0.290 ortalama katkı, 351 müşteri).
- **Standard → Poor** · Outstanding_Debt (+0.613 ortalama katkı, 311 müşteri).

Doğru gruplarda gerçek sınıf − ikinci en olası sınıf farkı kullanıldı. Her gerçek sınıf için en büyük ortalama mutlak katkının görüldüğü destekleyici karşılaştırma aşağıdadır.

- **Poor** · Outstanding_Debt (+0.808; ikinci sınıf Standard, 120 müşteri).
- **Standard** · Outstanding_Debt (+0.377; ikinci sınıf Poor, 36 müşteri).
- **Good** · Num_Credit_Card (+0.216; ikinci sınıf Standard, 120 müşteri).

Birden fazla hata yönünde sistematik müşterilerin çoğunda tahmin lehine katkı veren özellikler Total_Accounts (5 yön), Num_Credit_Inquiries (5 yön), FE01_Delay_from_due_date_Mean (5 yön). Bu tekrar kontrolü yalnızca sabit etiketli sistematik ve aynı yöndeki diğer hatalarda en az 10’ar örneklenmiş müşteri bulunan grupları kapsar. Katkılar modelin mevcut kararlarını açıklar. Finansal özellikler, türetilmiş oranlar ve ilişkili FE01 alanları arasında katkı paylaşılabilir; nedensel sonuç çıkarılamaz.

## Sonraki deney

V09 ayarlarını ve aynı müşteri fold’larını sabit tutarak, karar anında erişilebilir önceki ay borç, ödeme gecikmesi ve hesap sayısı değerleriyle bunların aylık farklarının katkısını ölç. Eşleştirilmiş fold Macro F1 ile birlikte sabit etiketli sistematik kohorttaki hata yönlerini ve sınıf bazlı recall’ı izle. Bu kohort önceki modellerin kayıtlı hatalarından tanımlandığı için sonuçları keşifsel CV bulgusu olarak değerlendir.
