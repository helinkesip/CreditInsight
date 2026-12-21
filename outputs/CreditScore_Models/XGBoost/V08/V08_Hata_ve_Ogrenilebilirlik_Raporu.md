# V08 · XGBoost hata analizi ve sınıf ayrılabilirliği

## Kapsam ve doğrulanan sonuç

V07-S03'ün 70.000 OOF kaydı 8.750 müşteriyi ve ortak beş fold'u kapsıyor. Fold Macro F1 ortalaması **0,654770 ± 0,008686**, birleşik OOF Macro F1 **0,654792**. Birleşik doğruluk %66,74, dengeli doğruluk %67,68 ve log loss 0,73312. Müşteri bazlı koşullu bootstrap %95 Macro F1 aralığı 0,64675–0,66230.

Satır, fold, müşteri ve hedef eşleşmeleri kayıtlı anahtarlarla doğrulandı. 59 ve 87 özellikli matrisler değişmeden kullanıldı. Bootstrap her müşterinin bütün aylarını birlikte örnekler. Aralıklar mevcut tahminlere koşulludur ve yeniden eğitim belirsizliğini kapsamaz.

## Başlıca hata kaynakları

Good → Standard hatası 4 168, Standard → Good hatası 5 737. S03'ün 2 uzak sınıf hatasında maksimum olasılık en az 0,80. OOF güvenilirlik hatası ECE 0,0138. Güven, doğru olma olasılığının kalibre bir karşılığı gibi yorumlanmamalıdır. Satır düzeyi güven, marj, entropi, gerçek sınıf olasılığı ve kaynak eksikliği record_confidence_and_missingness.parquet dosyasındadır. Eşik seçimi veya kalibrasyon yapılmadı.

Taksit/maaş × aylık maaş tablosunda Q4 × Q1 hücresi 6989 kayıt ve 1037 müşteri içeriyor. Good duyarlılığı %28,46, Standard duyarlılığı %29,39. İç sınırlar fold eğitimine aittir. Bütün önceden belirlenmiş etkileşimlerin kayıt sayısı, hata oranı ve üç sınıf duyarlılığı bivariate_segments.csv ve şekil 13'te yer alır. Küçük hücreler grafiklerde maskelenir. En büyük betimleyici dağılım farklarının bazıları aşağıdadır.

- Poor · Outstanding_Debt. KS uzaklığı 0,761, yanlış eksi doğru standartlaştırılmış ortalama farkı -1,627.
- Poor · FE01_Num_Credit_Inquiries_Mean. KS uzaklığı 0,737, yanlış eksi doğru standartlaştırılmış ortalama farkı -2,046.
- Poor · Num_Credit_Inquiries. KS uzaklığı 0,654, yanlış eksi doğru standartlaştırılmış ortalama farkı -0,018.
- Good · Total_Accounts. KS uzaklığı 0,650, yanlış eksi doğru standartlaştırılmış ortalama farkı 1,873.
- Poor · Total_Accounts. KS uzaklığı 0,614, yanlış eksi doğru standartlaştırılmış ortalama farkı -1,539.

## Ortak hata üreten müşteriler ve tamamlayıcılık

Altı V07 yöntemi 20 333 kayıtta birlikte yanıldı. Bu kayıtlar 5 666 müşteriye ait. Bir doğru tahminin yeterli sayıldığı oracle doğruluğu %70,95 ve S03'e göre teorik ek doğru kayıt sayısı 2 947. Oracle gerçek etiketi karşılaştırma için kullanan teorik bir tamamlayıcılık ölçüsüdür. Eğitilebilir ensemble performansı vermez.

- Outstanding_Debt medyanı 0–2 doğru ay grubunda 1 242,22, 7–8 doğru ay grubunda 1 082,16. Tüm ayları ortak hata olanlarda 1 465,73.
- Annual_Income medyanı 0–2 doğru ay grubunda 38 493,13, 7–8 doğru ay grubunda 37 037,32. Tüm ayları ortak hata olanlarda 37 171,29.
- Delay_from_due_date medyanı 0–2 doğru ay grubunda 14,00, 7–8 doğru ay grubunda 19,00. Tüm ayları ortak hata olanlarda 16,00.
- Num_Credit_Inquiries medyanı 0–2 doğru ay grubunda 4,00, 7–8 doğru ay grubunda 6,00. Tüm ayları ortak hata olanlarda 6,00.

Bu farklar keşifsel profillerdir. Ortak hata kayıtları hatalı etiket olarak tanımlanmadı. Hata Jaccard ve tahmin uyuşmazlık tabloları, aynı OOF satırları üzerinde hesaplandı.

## Etiket geçişleri, aylar ve eksiklik

- Sabit grubu 3,683 müşteri ve 29,464 satır içeriyor. Doğruluk %77,14, Macro F1 0,7048.
- Bir geçiş grubu 1,766 müşteri ve 14,128 satır içeriyor. Doğruluk %56,75, Macro F1 0,5638.
- Birden çok geçiş grubu 3,301 müşteri ve 26,408 satır içeriyor. Doğruluk %60,49, Macro F1 0,5926.

Fold eğitimindeki bitişik ay mali değişimlerinin alt yüzde 10 sınırı kullanıldığında, küçük finansal farkla birlikte 1 661 gerçek etiket değişimi görüldü. Bu gözlemler potansiyel sınır belirsizliğine işaret edebilir. Etiket hatası veya nedensellik göstermez. Yalnızca ardışık takvim ayları geçiş matrislerine dahildir.

En düşük aylık Macro F1 Ağustos ayında 0,5982, en yüksek Mart ayında 0,7150. Sınıf payları, etiket geçişleri ve Ocak ayına göre standartlaştırılmış özellik hareketleri ayrı tablolara kaydedildi. Aylar arasındaki farklar geçmiş uzunluğuna tek başına atfedilemez. Modeller arası aylık farklar aynı müşteriler ve satırlar üzerinde hesaplandı.

Kaynak eksikliği 18 sütunda doldurmadan önce ölçüldü. Alt çeyrekte veya altında 23 738 kayıt için doğruluk %66,71, üst çeyrekte veya üstünde 19 110 kayıt için %66,34. Eşit sayımlar iki gruba aynı eşik değeri getirebilir. Temporal eksiklik ve ilk ayın doğal boşluğu ayrı kaydedildi. Farklar eksikliğin bağımsız etkisini ölçmez.

## Benzer profiller ve öğrenilebilirlik

- FE00 temsili 0 aynı özellik imzalı, farklı etiketli grup ve 0 kayıt içeriyor. Bunların 0 grubunda birden çok müşteri var.
- FE01 temsili 0 aynı özellik imzalı, farklı etiketli grup ve 0 kayıt içeriyor. Bunların 0 grubunda birden çok müşteri var.

- FE00, K=5 ve 1250 sorgu. Ortalama aynı etiket payı %52,70, çoğunluk etiket uyumu %57,92, entropi 0,544.
- FE01, K=5 ve 1250 sorgu. Ortalama aynı etiket payı %53,12, çoğunluk etiket uyumu %57,20, entropi 0,556.

Komşuluk sorguları iki özellik kümesinde aynıdır. Komşu havuzu yalnız ilgili fold'un eğitim kayıtlarından oluşur. Yakın profillerde karışık etiketler, seçilen temsil ve ölçekteki sınıf örtüşmesinin betimleyici göstergesidir. Gözlenen Macro F1'in kesin teorik üst sınırını vermez.

## Bulgular, olası açıklamalar ve sonraki deneyler

**Doğrudan bulgular.** Kaydedilmiş tahminler aynı 70.000 kayıt üzerinde karşılaştırıldı. Yönlü hatalar, ortak başarısızlıklar ve sınıf geçişleri sayıldı. Müşteri bootstrap sonuçları ile küçük hücre uyarıları, alt grup kıyaslarının kapsamını sınırlar.

**Olası açıklamalar.** Good–Standard yönündeki hatalar, değişken etikete sahip paneller ve yakın komşu örtüşmesi birlikte görülüyorsa, kullanılan girdiler bazı kayıtları ayırmak için yeterli sinyal taşımıyor olabilir. Mali profil ve eksiklik farkları sınıf karışımıyla ilişkili olabilir. Bu analiz bunları nedensel etki olarak ayırmaz.

**Test edilmesi gereken hipotezler.** Düşük marjlı örnekler ve sınıf ağırlığına duyarlı bölgeler focal loss için hedefli bir karşılaştırma gerekçesi oluşturabilir. Sürekli ortak hatalar, yeni karar öncesi bilgi ya da etiket üretim sürecinin incelenmesini hiperparametre aramasından daha öncelikli hale getirebilir. Özellik seçimi için örtüşme ve etki tabloları aday belirler; bu tablolara dayanarak kalıcı eleme yapılmadı. Etiketler kararlı iken tahminler değişiyorsa yalnız geçmiş tahminleri kullanan smoothing ileride sınanabilir. Geçiş aylarında gerçek değişimi geciktirebileceği için ayrı ölçülmelidir. Oracle farkı ensemble olasılığını araştırmaya değer kılabilir; bu fark gerçek ensemble kazancı değildir.

Tüm alt grup, KS ve uzaklık kıyasları keşifseldir. Yüksek korelasyon ve çoklu karşılaştırma nedeniyle etkiler bağımsız kanıt sayılmamalıdır. Yeni fit, ayar optimizasyonu, kalibrasyon veya etiket değişikliği yapılmadı. Nihai deney kararı kullanıcıya aittir.
