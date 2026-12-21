# XGBoost V07 · Sınıflandırma stratejileri

Aynı beş müşteri fold'unda multiclass, ordinal ve soft hierarchical yaklaşımlar değerlendirildi. FE00 59, FE01 87 özellik kullanır. S00 ve S03, doğrulanmış V06 modellerinden geldi. Dört yeni senaryoda iki alt model ve beş fold ile 40 binary fit kullanıldı. Hard hierarchical, aynı alt modellerin sabit 0,5 eşikleriyle yapılan yardımcı analizdir.

## Adaylar ve karmaşıklık

- En yüksek Macro F1 · S03. Macro F1 0.654770 ± 0.008686, QWK 0.598095, uzak hata oranı %2.31. Fold başına 450 ağaç ve 5928 yaprak.
- En yüksek QWK · S04. Macro F1 0.654339 ± 0.010666, QWK 0.600680, uzak hata oranı %2.16. Fold başına 300 ağaç ve 3535 yaprak.
- En düşük uzak hata · S04. Macro F1 0.654339 ± 0.010666, QWK 0.600680, uzak hata oranı %2.16. Fold başına 300 ağaç ve 3535 yaprak.
- Sınıflar arası denge · S04. Macro F1 0.654339 ± 0.010666, QWK 0.600680, uzak hata oranı %2.16. Fold başına 300 ağaç ve 3535 yaprak.

Eşit derinlik ve 150 tur aynı model kapasitesi değildir. Multiclass fold başına 450, iki binary model 300 ağaç içerir. Yapraklar, gerçek eğitim süreleri ve model dosya boyutları ayrıca karşılaştırıldı. Binary log loss ile multiclass log loss aynı ölçüt olarak karşılaştırılmadı.

## Eşleştirilmiş katkılar

- Hierarchical etkileşim. Macro F1 farkı +0.000155 ± 0.002590, QWK farkı +0.001753, uzak hata oranı farkı -0.000571, Standard duyarlılığı farkı -0.000485. Fold sayıları 2 artış, 0 eşitlik ve 3 düşüş.
- Ordinal etkileşim. Macro F1 farkı -0.001376 ± 0.002993, QWK farkı -0.000693, uzak hata oranı farkı -0.000414, Standard duyarlılığı farkı -0.000700. Fold sayıları 1 artış, 0 eşitlik ve 4 düşüş.
- S01-S00. Macro F1 farkı +0.000944 ± 0.001707, QWK farkı +0.003278, uzak hata oranı farkı -0.001014, Standard duyarlılığı farkı +0.000027. Fold sayıları 3 artış, 0 eşitlik ve 2 düşüş.
- S02-S00. Macro F1 farkı -0.001762 ± 0.003823, QWK farkı -0.005163, uzak hata oranı farkı +0.000614, Standard duyarlılığı farkı +0.005005. Fold sayıları 1 artış, 0 eşitlik ve 4 düşüş.
- S03-S00. Macro F1 farkı +0.005234 ± 0.001992, QWK farkı +0.007394, uzak hata oranı farkı -0.000729, Standard duyarlılığı farkı +0.003497. Fold sayıları 5 artış, 0 eşitlik ve 0 düşüş.
- S04-S01. Macro F1 farkı +0.003858 ± 0.002013, QWK farkı +0.006701, uzak hata oranı farkı -0.001143, Standard duyarlılığı farkı +0.002797. Fold sayıları 5 artış, 0 eşitlik ve 0 düşüş.
- S04-S03. Macro F1 farkı -0.000431 ± 0.003766, QWK farkı +0.002585, uzak hata oranı farkı -0.001429, Standard duyarlılığı farkı -0.000673. Fold sayıları 1 artış, 0 eşitlik ve 4 düşüş.
- S05-S02. Macro F1 farkı +0.005389 ± 0.001191, QWK farkı +0.009147, uzak hata oranı farkı -0.001300, Standard duyarlılığı farkı +0.003012. Fold sayıları 5 artış, 0 eşitlik ve 0 düşüş.
- S05-S03. Macro F1 farkı -0.001607 ± 0.004327, QWK farkı -0.003410, uzak hata oranı farkı +0.000043, Standard duyarlılığı farkı +0.004521. Fold sayıları 2 artış, 0 eşitlik ve 3 düşüş.

FE01'in en yüksek ortalama Macro F1 katkısı S05-S02 karşılaştırmasında görüldü. Katkının yönü ve büyüklüğü, fold sapması ve eşleşen farklarla birlikte yorumlanmalıdır. Küçük farklar kesin üstünlük göstermez.

## Genelleme ve hata analizi

Üç sınıflı öğrenme eğrileri 25, 50, 75, 100, 125 ve 150 turlardaki birleşik olasılıklardan hesaplandı. Genelleme tabloları Macro F1, accuracy, balanced accuracy ve log loss farklarını içerir. OOF karmaşıklık tabloları uzak ve komşu sınıf hatalarını sayar. Hard yaklaşımda yanlış H1 yönlendirmesi ve doğru yönlendirmeden sonra gelen H2 hatası ayrı ölçülür. S00 ve S03 referanslarına göre aynı örneklerde düzeltilen veya kötüleşen tahminler yerel Parquet dosyasında saklanır.

## Sınırlar

Ağırlıklar fold eğitimindeki orijinal üç sınıflı etiketlerden hesaplandı. H2 alt kümesinde yeniden normalizasyon yapılmadı. Ağırlıklı eğitim olasılıklarının doğal sınıf dağılımına göre kalibrasyonu doğrulanmadı. Eşik veya kalibrasyon ayarı yapılmadı. V06'da geçmiş ayların karar anında erişilebilirliği için kaynak sistem doğrulaması gerekiyor. Eğitim, bu doğrulamanın kullanıcı tarafından onaylanmasına bağlıdır. Hazır özellikler ve geçmiş ön işleme tercihleri korunmuştur.

Adaylar aynı CV fold'larında seçildi. Sonuçlar bağımsız nihai test performansı değildir. Nihai model seçimi kullanıcıya aittir.
