# XGBoost V02 · Boosting turu analizi

Beş V01 modeli 12 farklı tur sınırında, yalnızca kendi fold validation matrisiyle değerlendirildi. 500 turdaki olasılıklar, sınıf tahminleri ve ölçütler kayıtlı V01 sonuçlarıyla belirtilen tolerans içinde eşleşti. Her tur seçeneği için 70.000 tekil OOF satırı elde edildi.

## Tur seçimleri

- En yüksek ortalama Macro F1, 100 turda 0.637061 ± 0.010351. V01'in 500 turdaki değeri 0.625493. Fark +0.011568.
- En iyi Macro F1 ortalamasına en fazla 0.001 uzaklıktaki adaylar 100, 125, 150 tur. Bunların en kısası 100 tur ve ortalama Macro F1 değeri 0.637061.
- Tüm turlar içinde en düşük ortalama validation log loss 137 turda 0.727167. On iki aday arasındaki kayıp minimumu 125 turda elde edildi.

## Kayıp farkı ve sınıf davranışı

Ortalama validation eksi eğitim kayıp farkı 100 turda 0.081280, 200 turda 0.141403, 500 turda 0.281884. Fold minimumları ve eğitim eğrileri ayrı dosyalarda bulunur. Good duyarlılığı V01'de 0.462620, en yüksek Macro F1 adayında 0.487199. Bu karşılaştırma, tur seçiminde kullanılan aynı CV verisine dayanır.

## Yorum sınırı

Tahminde kullanılan tur sayısı dışında V01 modelleri, CV ayrımları ve özellikler aynıdır. 0.001 eşiği pratik bir seçim kuralıdır. İstatistiksel anlamlılık ya da eşdeğerlik sonucu vermez. Seçili adayın ölçütleri bağımsız nihai performans olarak kullanılamaz.
