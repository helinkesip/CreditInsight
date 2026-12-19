# CreditInsight · Nihai eksik değer doldurma

## Ek deneyler ve seçim

Kredi sayısı ve aylık taksit için beş katlama ve üç sabitle 120 maske doğrulandı. Dört senaryonun maskeleri önceki deney kayıtlarıyla birebir eşleşti. Tam kapsama, daha düşük ortalama MAE ve daha düşük ortalama RMSE birlikte sağlandığında hibrit seçildi.

- Num_of_Loan için mevcut aday ve hibrit MAE 0,575 ve 0,324, RMSE 0,933 ve 0,611 oldu. Hibritte tahmin eksi gerçek standart sapma farkı -0,100. Seçilen yöntem Son güvenilir değer → Random Forest → eğitim medyanı.
- Total_EMI_per_month için mevcut aday ve hibrit MAE 33,252 ve 19,965, RMSE 80,791 ve 63,600 oldu. Hibritte tahmin eksi gerçek standart sapma farkı -13,309. Seçilen yöntem Son güvenilir değer → Random Forest → eğitim medyanı.

Yöntemlerin çalışma süreleri 02_method_comparison.csv dosyasındadır. Önceki yöntemlerin geçmiş alt grupları için kayıtlı MAE, yeni hibrit için ayrıca RMSE ve kapsama 04_history_groups.csv dosyasındadır. Random Forest hata ölçümleri önceki eğitim katlamalarına aittir. Nihai Random Forest medyanlı iç hazırlığı ölçekleme olmadan kullanır.

## Uygulama sonuçları

Eğitimde 71,657 ve validation'da 15,327 eksik hücre vardı. Doldurma sonrasında sırasıyla 0 ve 0 eksik kaldı. Eğitimde 66,193 birincil ve 5,464 alternatif işlem uygulandı. Validation'da bu sayılar 14,144 ve 1,183 oldu. Kullanım oranları sütun bazında 06_missing_before_after.csv dosyasındadır.

Kredi türünde No_Loan yalnız gözlemlenmiş güvenilir sıfırdan gelir. Önceden görülen Not Specified listeleri ve tekrarları kaynak biçiminde durur. Unknown, bilgi bulunmayan satırları temsil eder. On sekiz eksiklik göstergesi doldurma öncesindeki durumu temsil eder.

## Dağılım ve zamansal tutarlılık

Kredi geçmişinde en az bir doldurulan değeri olan bitişik çiftlerden eğitimde 855, validation'da 184 tanesinde süre farkı +1 ay değildir. Güvenilir geçmişi bulunmayan kayıtlarda eğitim medyanı kullanılması sürekliliği kesebilir. Gelecek ayı kullanarak bu geçişlere müdahale edilmedi. Doldurulan diğer alanların dağılımları ve finansal oran özetleri ayrı tablolarda yer alır.

## Veri ayrımı ve denetim

Yöntem seçimi, medyanlar ve model eğitimi 70.000 eğitim satırına dayanır. 15.000 validation satırına öğrenilmiş nesne uygulandı. Şüphe işaretlerinin yeniden kurulması eğitim denetimindeki 3.550 hücreyle tam eşleşti. Gözlemlenmiş değerler, kaynak sırası ve hedef etiketleri birebir doğrulandı. Gelecekteki aylar kesildiğinde aynı kayıtlar aynı tahminleri aldı. Temizlenmiş train ve validation ile ayrım indekslerinin özetleri doğrulandı. Holdout Parquet dosyasına erişilmedi.
