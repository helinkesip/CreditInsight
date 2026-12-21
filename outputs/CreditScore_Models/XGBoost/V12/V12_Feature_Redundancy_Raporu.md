# V12 · Özellik tekrarı ve model katkısı

V09 multiclass FE01 OOF matrislerinde 87 özellik için 3,741 Spearman çifti incelendi. |r| ≥ 0.90 eşiğini 55 çift karşıladı ve 12 bağlantılı bileşen bulundu. Hesap eşleşen dolu satırlara dayanır. Bir grupta tüm çiftlerin aynı eşiği aşması gerekmez. Korelasyon ortak hareketi gösterir; çıkarma kararı için diğer ölçümler de kullanıldı.

- Aynı FE01 kaynağı · 28 çift. FE01_Total_EMI_per_month_Std ve FE01_Total_EMI_per_month_Range (r=1.000).
- Güncel değer ve FE01 özeti · 16 çift. Delay_from_due_date ve FE01_Delay_from_due_date_Median (r=0.986).
- Türetilmiş özellik ve girdi veya ilgili sayaç · 1 çift. Num_of_Loan ve Unique_Loan_Types (r=0.944).

## Gain, SHAP ve permütasyon

En yüksek ortalama fold Gain payı Delay_from_due_date, Outstanding_Debt, FE01_Num_Credit_Inquiries_Min özelliklerinde. V11 örnekleminde mutlak ham skor kontrast katkısı en yüksek üç özellik Outstanding_Debt, Delay_from_due_date, FE01_Num_Credit_Inquiries_Min. SHAP analizi 1,740 kayıt ve 1,510 müşteriyi kapsar. Kayıtlar hata yönü, kohort ve fold’a göre seçildiği için bu değerler OOF popülasyonuna genellenemez. Sınıf tabloları gerçek etikete göre iki sınıfın SHAP farkının mutlak değerini özetler. Doğru tahminlerde gerçek sınıf ile ikinci aday, hatalarda tahmin ile gerçek sınıf karşılaştırılır. Birleşik tablo fold ortalamasını, örnek standart sapmasını ve Gain/SHAP sıralarının fold değişkenliğini içerir.

Permütasyonda 1,600 müşteri ve 12,800 ay kullanıldı. Aynı fold içinde bir müşterinin sekiz aylık seçili değerleri, takvim ayı hizası korunarak başka müşterinin dizisiyle değiştirildi. Gruptaki sütunlar birlikte taşındı. Fold başına 3 tekrar önce kendi içinde ortalandı. Pozitif değer skor kaybıdır. Diğer sütunlarla finansal ilişkiler bozulabilir. Permütasyon, yeniden eğitimde aynı özelliğin çıkarılmasının performans etkisini ölçmez.

Her sınıfta ortalama recall kaybı en yüksek özellik aşağıdadır.

- Poor · Outstanding_Debt (recall kaybı +0.3634 ± 0.0391).
- Standard · EMI_to_Salary (recall kaybı +0.0093 ± 0.0091).
- Good · Outstanding_Debt (recall kaybı +0.1636 ± 0.0322).

## V13 adayları

- **Muhafazakâr** · 35 çıkarma adayı, 52 özellik. Age_was_missing, Amount_invested_monthly_was_missing, Annual_Income_was_missing, Credit_History_Age_was_missing, Credit_Utilization_Ratio, Loan_List_Status_Unknown, Loan_Type_Not_Specified, Loan_Type_Payday_Loan, Loan_Type_Personal_Loan, Loan_Type_Student_Loan.
- **Daha agresif** · 47 çıkarma adayı, 40 özellik. Age_was_missing, Amount_invested_monthly_was_missing, Annual_Income_was_missing, Credit_History_Age_was_missing, Credit_Utilization_Ratio, Loan_List_Status_No_Loan, Loan_List_Status_Unknown, Loan_Type_Auto_Loan, Loan_Type_Debt_Consolidation_Loan, Loan_Type_Home_Equity_Loan.

Muhafazakâr strateji, Gain ve tüm SHAP sıralarında alt yarıyı ve Macro F1/recall fold ortalaması + bir örnek standart sapmasının karar eşikleri içinde kalmasını arar. Daha agresif strateji alt %65’i kullanır ve hem ortalama hem tek fold kaybını sınırlar. Eşikler Macro F1 için 0.002, her sınıfın recall değeri için 0.005. Sınıfa özgü katkı veya kayıp işareti bulunan özellikler ve korelasyon gruplarının temsilcileri korunur. Bu eşikler keşifsel karar kurallarıdır.

V13’te her dış fold için özellik seçimi yalnızca o fold’un eğitim bölümüyle yapılmalı. Permütasyon temelli seçim için dış eğitim içinde müşteri bazlı iç CV kullanılmalı. V12 OOF aday listelerinin amacı V13 stratejilerini tasarlamaktır. Dış validation yalnızca son model karşılaştırmasında kullanılmalı.
