# CreditInsight · Veri temizleme sonuçları

## Kapsam ve bütünlük

v1 müşteri ayrımı korundu. Eğitimde 70.000, doğrulamada 15.000 ve bağımsız değerlendirmede 15.000 satır vardır. Müşteri sayıları sırasıyla 8.750, 1.875 ve 1.875'tir. Kesişim yoktur. Kaynak SHA-256 değeri d2ebcc056a64c48710b1aeb96777155835d372d7ad202529f64666011d214da0 olarak doğrulandı. İndeksler, sıra ve etiketler değişmedi. Üç Parquet dosyası yeniden okundu ve tam eşitlik sağlandı.

## Eğitim sonuçları

78037 biçim işleminin 63706 tanesi süre dönüşümüdür. 36547 hücre eksik yapıldı. 3550 şüpheli hücre 3450 ayrı satırda korundu. İşlemler aynı hücrede örtüşebilir. Satır silinmedi ve eksik değer doldurulmadı.

| Değişken | Biçim | Listeden düzeltme | Yeni eksik | Şüpheli korundu |
|---|---:|---:|---:|---:|
| Age | 3468 | 0 | 1912 | 2 |
| Occupation | 0 | 0 | 4921 | 0 |
| Annual_Income | 4874 | 0 | 413 | 284 |
| Num_Bank_Accounts | 0 | 0 | 819 | 120 |
| Num_Credit_Card | 0 | 0 | 1309 | 234 |
| Interest_Rate | 0 | 0 | 1234 | 208 |
| Num_of_Loan | 3352 | 2722 | 338 | 0 |
| Num_of_Delayed_Payment | 1932 | 0 | 455 | 526 |
| Changed_Credit_Limit | 0 | 0 | 1499 | 0 |
| Num_Credit_Inquiries | 0 | 0 | 0 | 1172 |
| Credit_Mix | 0 | 0 | 14081 | 0 |
| Outstanding_Debt | 705 | 0 | 0 | 0 |
| Credit_History_Age | 63706 | 0 | 0 | 0 |
| Total_EMI_per_month | 0 | 0 | 1134 | 1004 |
| Amount_invested_monthly | 0 | 0 | 3051 | 0 |
| Payment_Behaviour | 0 | 0 | 5373 | 0 |
| Monthly_Balance | 0 | 0 | 8 | 0 |

Özel kodlar tam eşitlikle ayrıldı. Yaşta 0–120 dışı ve hesap, kart, gecikmiş ödeme ve sorgu adetlerinde negatif değerler eksik yapıldı. 14–17 yaş, sıfırlar, negatif limit değişimi ve erken ödeme korundu. Geçersiz sayısal ifade sayısı 0, geçersiz süre sayısı 0 oldu.

Dolu listelerde 59.222 geçerli sayı eşleşti. Tekrarlar ve Not Specified sayıldı. 2.431 negatif ve 291 yüksek sayı listeden düzeltildi. Boş listede 7.718 sıfır korundu, 338 bozuk adet eksik yapıldı. Referanslardan fark ve beklenmeyen uyuşmazlık yoktur.

## Karar kanıtı

Şüphe eşikleri eğitim verisine özgüdür. Son güvenilir yaş ile 0 veya +1 fark kabul edildi. Hesap ve kartta 2 adedi, faizde 5 puanı aşan ardışık değişimler yalnızca şüpheli bölgede eksik yapıldı. Gelir ve taksitte ardışık iki ayda aynı pozitif maaş arandı. Gelirde 5.000 üzerinde artış, önceki gelirin 1,5 katını ve yıllık maaşın iki katını aşma koşulları birlikte uygulandı. Taksitte aynı dolu kredi listesiyle maaşın aşılmaya başlanması arandı. Bunlar ihtiyatlı veri kalitesi kararlarıdır. Meşru değişimler de bu koşulları sağlayabilir.

697 yüksek gelir kaydının 694'ü bölüm 6'nın izole sapma tanımına girer. Medyandan hem 5.000 birimi hem de medyanın %50'sini aşan uzaklık en fazla iki ayda görülmelidir. Bir müşteride üç sapma bulunduğundan bu üç kayıt izole sayılmamıştır.

Bölüm 6 açıklamasındaki “5.000 veya %20” ifadesi kodla uyuşmaz. Kod mutlak farkın 5.000'i aşmasını **ve** büyük gelirin küçük gelire oranının 1,5'i aşmasını arar. Bu ölçütle 1210 geçiş vardır. Temizlikte yalnızca artış yönü ve ek maaş kanıtı kullanıldı. Gelirin 12 aylık maaşa oranı için eğitim medyanı 1,001, yüksek gelir grubunun medyanı 271,896 oldu.

1.800 üzerindeki 2138 taksit 1930 müşteriye aittir. Bir, iki, üç ve dört yüksek ay görülen müşteri sayıları sırasıyla 1730, 194, 4, 2 oldu. 64 müşteride ardışık yüksek aylar vardır. Sekiz ay boyunca yüksek kalan müşteri sayısı 0, medyanı sınırı aşan müşteri sayısı 2 oldu.

Yüksek taksit grubunda maaşı kullanılabilen 1819 gözlem için taksit/maaş medyanı 11,128, maksimumu 204,895 olarak hesaplandı. **204,9 yuvarlanmış maksimumdur.**

## Denetim ve açık kararlar

Yedi zaman kesitinde gelecekteki kayıtların çıkarılması ve hedefin değiştirilmesi kararları etkilemedi. Şüpheli değerler referans alınmadı. Ayrıntılar cleaning_audit.csv ve cleaning_rules.csv içindedir. Source_Row başlık hariç sıfır tabanlıdır. ID ve Customer_ID ile birlikte model dışında tutulur. Name ve SSN çıkarıldı. Credit_Score yalnızca hedeftir.

Sayaçların ölçüm süresi, geçmişi yetersiz uçların yorumu ve leakage_risk_features.csv içindeki altı alanın karar anında erişilebilirliği doğrulanmalıdır. Eksiklik ve şüphe göstergeleri ayrı dosyalardadır. Sonraki aşamada eksik değer doldurma yöntemi yalnızca eğitim verisiyle belirlenmelidir.
