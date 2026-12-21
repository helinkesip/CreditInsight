"""Random Forest v1 girdi sözleşmesi.

Yeni alanlar isteğe bağlı olarak eklenebilir. Eksik değerler None ile belirtilir.
Customer_ID, Source_Row ve Month üretimi ile ham biçim dönüşümleri servise aittir.
Mevcut RF pipeline'ı Month için yalnızca January–August aralığını destekler.
"""

from dataclasses import dataclass
from math import isfinite

SCHEMA_VERSION = "v1"
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August")


def _check_number(name: str, value: object, *, integer: bool = False,
                  minimum: int | None = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        raise TypeError(f"{name}: geçerli bir sayısal tür bekleniyor.")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{name}: sonlu bir sayı bekleniyor.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name}: değer {minimum} altında olamaz.")


def _check_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: boş olmayan metin bekleniyor.")


@dataclass(frozen=True, kw_only=True)
class CustomerRecord:
    """Bir aylık müşteri kaydı. Kredi geçmişi ay, kullanım oranı yüzde cinsindendir."""

    Age: int
    Num_Bank_Accounts: int
    Num_Credit_Card: int
    Num_of_Loan: int
    Delay_from_due_date: int
    Num_of_Delayed_Payment: int
    Num_Credit_Inquiries: int
    Outstanding_Debt: float
    Credit_Utilization_Ratio: float
    Total_EMI_per_month: float
    Occupation: str | None = None
    Annual_Income: float | None = None
    Monthly_Inhand_Salary: float | None = None
    Type_of_Loan: list[str] | tuple[str, ...] | None = None
    Credit_History_Age: int | None = None
    Amount_invested_monthly: float | None = None
    Interest_Rate: float | None = None
    Credit_Mix: str | None = None
    Changed_Credit_Limit: float | None = None
    Payment_Behaviour: str | None = None
    Monthly_Balance: float | None = None

    def __post_init__(self) -> None:
        for name in ("Age", "Num_Bank_Accounts", "Num_Credit_Card", "Num_of_Loan",
                     "Num_of_Delayed_Payment", "Num_Credit_Inquiries"):
            _check_number(name, getattr(self, name), integer=True)
        if not 1 <= self.Age <= 120:
            raise ValueError("Age: 1 ile 120 arasında olmalıdır.")
        # Erken ödemeler negatif gün farkıyla gösterilebilir.
        _check_number("Delay_from_due_date", self.Delay_from_due_date, integer=True, minimum=None)
        for name in ("Outstanding_Debt", "Credit_Utilization_Ratio", "Total_EMI_per_month"):
            _check_number(name, getattr(self, name))
        if self.Credit_Utilization_Ratio > 100:
            raise ValueError("Credit_Utilization_Ratio: yüzde 100'ü aşamaz.")
        if self.Annual_Income is None and self.Monthly_Inhand_Salary is None:
            raise ValueError("Yıllık gelir veya aylık net maaş gereklidir.")
        for name in ("Annual_Income", "Monthly_Inhand_Salary", "Amount_invested_monthly",
                     "Interest_Rate", "Changed_Credit_Limit", "Monthly_Balance"):
            value = getattr(self, name)
            if value is not None:
                signed = name in ("Changed_Credit_Limit", "Monthly_Balance")
                _check_number(name, value, minimum=None if signed else 0)
        if self.Credit_History_Age is not None:
            _check_number("Credit_History_Age", self.Credit_History_Age, integer=True)
            if self.Credit_History_Age >= (self.Age + 1) * 12:
                raise ValueError("Kredi geçmişi müşteri yaşını aşamaz.")
        for name in ("Occupation", "Credit_Mix", "Payment_Behaviour"):
            value = getattr(self, name)
            if value is not None:
                _check_text(name, value)
        loans = self.Type_of_Loan
        if loans is not None and not isinstance(loans, (list, tuple)):
            raise TypeError("Type_of_Loan: liste veya demet bekleniyor.")
        if len(loans or ()) != self.Num_of_Loan:
            raise ValueError("Her kredi için bir tür belirtilmelidir. Türler tekrarlanabilir.")
        if loans is not None:
            for item in loans:
                _check_text("Type_of_Loan", item)
            object.__setattr__(self, "Type_of_Loan", tuple(loans))


@dataclass(frozen=True, kw_only=True)
class PredictionInput:
    """Aynı müşterinin güncel kaydı ve varsa eskiden yeniye sıralı önceki kayıtları.

    Aylar verilmezse Ocak'tan başlayan ardışık aylar kullanılır.
    Aylar belirtilirse sonuncusu güncel kayıt olmalıdır. Aralarda boşluk olabilir.
    """

    current: CustomerRecord
    history: tuple[CustomerRecord, ...] | list[CustomerRecord] = ()
    months: tuple[str, ...] | list[str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.current, CustomerRecord):
            raise TypeError("Güncel müşteri kaydı gereklidir.")
        if not isinstance(self.history, (list, tuple)) or not all(
            isinstance(record, CustomerRecord) for record in self.history
        ):
            raise TypeError("Geçmiş yalnızca müşteri kayıtlarından oluşmalıdır.")
        object.__setattr__(self, "history", tuple(self.history))
        count = len(self.history) + 1
        months = MONTHS[:count] if self.months is None else self.months
        if not isinstance(months, (tuple, list)) or len(months) != count or count > len(MONTHS):
            raise ValueError("Ocak–Ağustos arasında her kayıt için bir ay gereklidir.")
        if any(month not in MONTHS for month in months):
            raise ValueError("Desteklenen aylar January–August aralığındadır.")
        if tuple(months) != tuple(month for month in MONTHS if month in months):
            raise ValueError("Aylar benzersiz ve kronolojik olmalıdır.")
        object.__setattr__(self, "months", tuple(months))
