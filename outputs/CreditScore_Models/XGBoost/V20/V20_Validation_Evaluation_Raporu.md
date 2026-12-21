# V20 · Bağımsız validation değerlendirmesi

V18 modeli ve fit edilmiş pipeline, kayıtlı 39 özellik sırası, FE01 ve Poor 0,35 / Standard 0,25 / Good 0,45 eşikleriyle 15.000 validation kaydında değerlendirildi. 1.875 validation müşterisi ile eğitim müşterileri arasında kesişim sıfırdır.

**Birincil sonuç · nihai eşikler**  
Accuracy **0.655200**, Macro F1 **0.635813**, Weighted F1 **0.656633** ve Log Loss **0.745180**. Komşu hata oranı %31.75, uzak hata oranı %2.73. Oranların paydası 15.000 validation kaydıdır.

**Karşılaştırma · argmax**  
Accuracy 0.653733, Macro F1 0.636510. Nihai eşiklerin argmax’a göre Macro F1 farkı -0.000696. Her iki karar aynı özgün model olasılıklarına dayandığı için Log Loss eşittir.

V17 geliştirme OOF Macro F1 değerleri S00 için 0.656600, S02 için 0.657515. V17 S02 dış fold başına öğrenilmiş eşikler, V18 ise paketle sabitlenmiş global eşikler kullanır. OOF ve validation farklı değerlendirme kayıtlarına dayanır. Validation sonuçları model veya eşik seçiminde kullanılmadı.
