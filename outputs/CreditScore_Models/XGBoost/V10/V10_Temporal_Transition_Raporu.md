# XGBoost V10 · Sistematik hatalar ve aylık sınıf geçişleri

## Sistematik müşteri hatası ve geçişler

V08'in sabit kohortu **729 müşteri ve 5 832 kayıt** içeriyor. V09 bunların **2** tanesini doğru tahmin etti. Bu kohortta doğruluk %0,03, bütün OOF panelinde %66,73. Sabit ve değişken etikete sahip müşterilerin sayıları, sınıf dağılımları ve finansal profil farkları 01–05 numaralı tablolarda yer alıyor.

Gerçek etiketin değiştiği aylarda hata oranı **%57,83**, sabit kaldığı aylarda **%29,06**. İki hata biçimi de görülüyor. Kohorttaki kalıcı hatalar müşteri sınıflandırmasında zorluk olduğunu, geçiş aylarındaki fark ise ek zamansal zorluğu gösteriyor.

10 564 gerçek geçişin 208 tanesi tam zamanında ve doğru yönde eşleşti. 138 tanesi bir ay erken, 116 tanesi bir ay gecikmeli, 10 102 tanesi gözlenen pencerede eşleşmedi. Son gruptaki 1 277 Ağustos olayı için ertesi ay gözlenmedi. Doğrudan Poor–Good geçişleri 0; zamanında doğru yön eşleşmesi 0.

## Finansal sinyal ve öğrenilebilirlik

Küçük finansal hareket oranı gerçek geçişlerde %33,14, sabit aylarda %33,85. Ölçü, fold eğitiminde yalnız önceki aylardan hesaplanan IQR ile ölçeklenmiş mutlak değişimlerin ortalamasıdır. En az 6 bileşen ve 0.10 eşiği kullanıldı. Bazı yönler için mali değişim sıralaması ayrım gösteriyor, ancak bu gözlemsel analiz geçişlerin nedenini ya da tüm geçişlerin finansal girdilerle açıklanabileceğini göstermez.

- Good → Standard · Monthly_Inhand_Salary. AUC 0,488, 1 963 geçiş ve 8 919 aynı başlangıç sınıfında sabit ay.
- Poor → Standard · Delay_from_due_date. AUC 0,512, 3 170 geçiş ve 14 588 aynı başlangıç sınıfında sabit ay.
- Standard → Good · Amount_invested_monthly. AUC 0,556, 2 275 geçiş ve 27 179 aynı başlangıç sınıfında sabit ay.
- Standard → Poor · Amount_invested_monthly. AUC 0,468, 3 156 geçiş ve 27 179 aynı başlangıç sınıfında sabit ay.

Tahmin sınıfı değişmeyen 10 125 gerçek geçişin %46,84 kadarında hem hedef sınıf olasılığı arttı hem önceki sınıf olasılığı düştü. Bu, bazı örneklerde argmax değişmeden kalan bir yön sinyalidir. Tek başına güvenilir tahmin veya öğrenilebilirlik garantisi vermez. FE01 geçmişi özetler. Geçiş sırasını, değişim hızını ve geçmiş gerçek hedefleri taşımaz.

## Bir sonraki kontrollü deney

Aynı müşteri fold'larında önce bir önceki takvim değerini ve doğrulanmış aylık finansal farkları, mevcut FE01 özetlerine karşı tek bir ablation ile sınamak mantıklı. Kaynağın karar anındaki erişimi doğrulanmalı. Ardından ordinal yaklaşım uzak hatalar, geçiş zamanı ve sınıf duyarlılığı üzerinden ayrı ölçülebilir. Mevcut bulgular kesin üstünlük veya nedensellik göstermez. Gerçek etiket geçmişi model girdisi olarak kullanılmadı.
