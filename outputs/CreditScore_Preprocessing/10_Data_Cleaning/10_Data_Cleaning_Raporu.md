# CreditInsight · 10 Data Cleaning Karar Analizi Raporu

**Kapsam:** Credit Score Classification (`data/raw/train.csv` — yalnızca v1 eğitim kümesi: **70.000 satır**, **8.750 müşteri**)  
**Hedef Modeller:** Random Forest, Logistic Regression, MLP, XGBoost  
**Durum:** Yalnızca karar öncesi bilimsel analiz yapılmıştır; **hiçbir kalıcı temizlik, silme, doldurma, kırpma, ölçekleme veya kodlama uygulanmamıştır.**

---

## 1. Veri ve Split Doğrulaması
- Kaynak `data/raw/train.csv` SHA-256 doğrulandı: `d2ebcc056a64c48710b1aeb96777155835d372d7ad202529f64666011d214da0`
- Split sürümü `v1` bütünlük testlerinden eksiksiz geçti:
  - **Train:** 70.000 satır / 8.750 müşteri
  - **Validation:** 15.000 satır / 1.875 müşteri (yalnızca yapısal kontrol yapıldı)
  - **Holdout:** 15.000 satır / 1.875 müşteri (yalnızca yapısal kontrol yapıldı)
  - Kümeler arası satır ve müşteri kesişimi: **0**; birleşim kapsaması: **100.000 / 100.000**.
- `data/raw/test.csv` kullanılmadı.

---

## 2. Öne Çıkan İstatistiksel Bulgular

### 2.1 Biçim hataları ve özel hata kodları
- Sayısal olması gerekirken metin tipinde okunan **8 sütunun** tamamında alt çizgi (`_`) kaynaklı biçim sorunları mevcuttur.
- `Age` (3.468), `Annual_Income` (4.874), `Num_of_Loan` (3.352), `Num_of_Delayed_Payment` (1.932) ve `Outstanding_Debt` (705) alanlarında kenar alt çizgisi temizlendiğinde tüm değerler sayıya dönüşmektedir.
- `Changed_Credit_Limit` içindeki **1.499** adet tek `_` değeri eksik değer işaretçisidir.
- `Amount_invested_monthly` içindeki **3.051** adet `__10000__` özel koduna karşılık normal yazılmış `10000` değeri **0** kez görülmüştür (özel kod hariç maksimum: `1.977,33`).
- `Monthly_Balance` içindeki **8** adet `__-333333333333333333333333333__` özel koduna karşılık normal negatif bakiye **0** kez görülmüştür (özel kod hariç aralık: `0,01 – 1.567,21`).
- `Credit_History_Age` içindeki geçerli **63.706** kaydın tamamı `X Years and Y Months` (`0 <= Y <= 11`) biçimine uymakta ve müşteri içi ardışık geçerli **54.956** ay çiftinde **%100,00** oranında tam `+1 ay/ay` artmaktadır.

### 2.2 Sayısal değişkenlerde belirgin kopukluklar (EDA geçici eşikleri ile karşılaştırma)
| Değişken | Yoğun Normal Bölge | İlk Kopukluk | Kopukluk Üstü Kayıt | EDA Geçici Eşiği | EDA Eşiği Üstü Kayıt | Ara Bölgedeki Şüpheli Kayıt | Negatif Kayıt |
|---|---|---|---:|---|---:|---:|---:|
| `Age` | 14 – 56 | 56 → 95 (39) | 1,280 | >120 | 1,273 | +7 | 634 |
| `Num_Bank_Accounts` | 0 – 11 | 11 → 18 (7) | 918 | >50 | 892 | +26 | 21 |
| `Num_Credit_Card` | 0 – 11 | 11 → 15 (4) | 1,543 | >50 | 1,503 | +40 | 0 |
| `Interest_Rate` | 1 – 34 | 34 → 59 (25) | 1,442 | >100 | 1,424 | +18 | 0 |
| `Num_of_Loan` | 0 – 9 | 9 → 18 (9) | 338 | >100 | 309 | +29 | 2,722 |
| `Num_of_Delayed_Payment` | 0 – 28 | 28 → 47 (19) | 526 | >100 | 518 | +8 | 455 |
| `Num_Credit_Inquiries` | 0 – 17 | 17 → 26 (9) | 1,172 | >100 | 1,138 | +34 | 0 |

### 2.3 Finansal tutarlılık ve müşteri bazlı kanıtlar
- **`Annual_Income`:** `179.987,28` ile `251.889,00` arasında tam boşluk vardır. `> 180.000` olan 697 kayıt (672 müşteri) içinde medyanı `> 180.000` olan müşteri sayısı **0**’dır; `Annual_Income / (12 × Monthly_Inhand_Salary)` medyanı `1,001` iken bu kayıtlarda `2× – 4.509×` sıçrama oluşmaktadır.
- **`Total_EMI_per_month`:** `> 1.800` olan 2.138 kayıt 1.930 müşteriye dağılmakta olup yalnızca **2** müşteride medyan 1.800 üzerindedir; `Total_EMI_per_month / Monthly_Inhand_Salary` oranı bu kayıtlarda `204,9×` düzeyine çıkmaktadır.
- **Gerçek geçişler korunmalı:** `Num_Bank_Accounts = 11` (1 müşteri) ve `Num_Credit_Card = 11` (5 müşteri) tamamen düzenli `10 → 11` artışlarıdır; `Delay_from_due_date < 0` (412 kayıt) erken ödeme, `Changed_Credit_Limit < 0` (1.089 kayıt) kredi limiti azalışı olarak finansal açıdan anlamlıdır.
- **`Occupation`:** `_______` işaretçisi (4.921 kayıt) hariç tutulduğunda **0 müşteri** (%0,00) meslek değiştirmektedir.

### 2.4 Kredi sayısı (`Num_of_Loan`) ve kredi türü (`Type_of_Loan`) tutarlılığı
- Dolu kredi listesi ve `Num_of_Loan ∈ [1, 9]` aralığında **59.222 / 59.222 (%100,00)** birebir eşleşme vardır (**0 uyumsuzluk**).
- EDA (`07 §7.5`) aşamasında açık kalan **24 uyumsuz dolu liste** ve **5 pozitif boş liste** kaydının tamamı `10–100` arasındaki sentetik bozuk değerlerden kaynaklanmaktadır.
- Boş `Type_of_Loan` (8.056 satır = 1.007 müşterinin tüm 8 ayı) kayıtlarında geçerli pozitif `1–9` kredi sayısı **0**’dır (`0`: 7.718, `-100`: 291, `> 9`: 47). Buna karşılık `Not Specified` (22.040 satır; yalnız `Not Specified`: 1,128 satır) kredi yokluğu değil, türü belirsiz mevcut kredidir.

---

## 3. Kullanıcı Onayı Gereken Temel Karar Başlıkları

1. **Kopukluk eşikleri mi, daha muhafazakâr eşikler mi benimsenecek?**  
   (`Age > 56`, `Num_Bank_Accounts > 11`, `Num_Credit_Card > 11`, `Interest_Rate > 34`, `Num_of_Loan > 9`, `Num_of_Delayed_Payment > 28`, `Num_Credit_Inquiries > 17` vs EDA sınırları; yeni/görülmemiş müşterilerde olası geçerli yüksek değer riski göz önünde bulundurulmalı.)
2. **İzole müşteri sıçramaları nasıl ele alınacak?**  
   Seçenek A: Yalnızca `NaN`'a çevirip sonraki aşamada eğitim istatistikleriyle doldurmak (sıfır zamansal sızıntı).  
   Seçenek B: Yalnızca karar anından *önceki* geçerli ay kayıtlarıyla (`forward-only`) doğrulamak (ilk aydaki bozuk kayıtlar yine `NaN` kalır; **geriye doldurma kesinlikle uygulanmaz**).
3. **`Num_of_Loan` bozuk kayıtları (`-100` ve `> 9`) `Type_of_Loan` liste uzunluğundan düzeltilsin mi?**  
   Dolu listelerde `1–9` aralığında %100 eşleşme kanıtlanmıştır (2.722 kayıt). Boş listelerdeki 338 bozuk kayıt için `NaN` veya `0` kararı ayrıca verilmelidir.
4. **Özel kodların `NaN` dönüşümü onaylanıyor mu?**  
   - `Amount_invested_monthly`: Yalnızca `__10000__` (3.051 kayıt) → `NaN`
   - `Monthly_Balance`: Yalnızca `__-333333333333333333333333333__` (8 kayıt) → `NaN`
   - `Changed_Credit_Limit`: Yalnızca `_` (1.499 kayıt) → `NaN` (negatifler korunur)
   - `Occupation` (`_______`), `Credit_Mix` (`_`), `Payment_Behaviour` (`!@9#%8`): `NaN` mı yoksa ayrı `"Bilinmeyen"` kategorisi mi?
5. **Belirsiz etiketler (`NM` ve `Not Specified`):**  
   Otomatik `NaN` yapılmadan ayrı kategori olarak korunması önerilmektedir; onay beklenir.
6. **Veri sızıntısı riski taşıyan alanların model kapsamı:**  
   `Credit_Mix`, `Interest_Rate`, `Payment_of_Min_Amount`, `Payment_Behaviour`, `Changed_Credit_Limit` ve ay sonu finansal alanlar için kaynak/zamanlama varsayımı (dahil / hariç duyarlılık deneyi planı) netleştirilmelidir.
7. **Kimlik sütunlarının dışlanması:**  
   `ID`, `Name`, `SSN` dışlama (`Exclude_From_Model`), `Customer_ID` yalnızca gruplama (`Grouping_Only`), `Credit_Score` yalnızca hedef (`Target_Only`) olarak kesinleştirilsin mi?

---

## 4. Üretilen Çıktı Dosyaları (`outputs/CreditScore_Preprocessing/10_Data_Cleaning/`)
- **CSV Tabloları:** `01_split_dogrulama.csv` … `13_temizlik_karar_oneri_tablosu.csv`
- **PNG Grafikler:** `fig01_bicim_ve_ozel_kod_ozeti.png` … `fig07_kredi_turu_ve_kategorik_frekans.png`
- **Özet Rapor:** `10_Data_Cleaning_Raporu.md`
