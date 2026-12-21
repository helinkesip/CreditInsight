"""Frozen V18 cleaning rules, exported from the fitted pipeline."""
import numpy as np
import pandas as pd


def clean_panel(data, metadata):
    CODES = metadata["codes"]
    LIMIT = metadata["thresholds"]
    JUMP = metadata["jumps"]
    MONTH_NUM = metadata["months"]
    TYPES = frozenset(metadata["loan_types"])
    STRING_NUMERIC_COLS = [
        "Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment",
        "Changed_Credit_Limit", "Outstanding_Debt", "Amount_invested_monthly", "Monthly_Balance",
    ]

    NUM_REGEX = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"

    def reconstruct_loan_list(items: list[str]) -> str:
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + ", and " + items[-1]

    AGE, INC, LOAN, EMI = "Age", "Annual_Income", "Num_of_Loan", "Total_EMI_per_month"

    DUR, SAL = "Credit_History_Age", "Monthly_Inhand_Salary"

    BANK, CARD, RATE = "Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate"

    LATE, INQ = "Num_of_Delayed_Payment", "Num_Credit_Inquiries"

    def record(log, mask, field, action, reason, evidence=None):
        idx = mask.index[mask]
        if len(idx):
            event = pd.DataFrame(dict(Feature=field, Action=action, Reason=reason), index=idx)
            if evidence is not None:
                event = event.join(evidence.loc[idx])
            log.append(event)

    def normalize(x, log):
        for f, code in CODES.items():
            special = x[f].eq(code)
            record(log, special, f, "NaN", "Ham özel hata kodu")
            x[f] = x[f].mask(special)
        for f in STRING_NUMERIC_COLS:
            text = x[f].astype("string")
            token = text.str.strip("_")
            valid = token.str.fullmatch(NUM_REGEX, na=False)
            value = pd.to_numeric(token.where(valid), errors="coerce").astype(float)
            valid &= np.isfinite(value)
            record(log, text.notna() & ~valid, f, "NaN", "Geçersiz sayısal ifade")
            record(log, valid & text.ne(token), f, "Biçim", "Kenardaki alt çizgiler kaldırıldı")
            x[f] = value.where(valid)
        parts = x[DUR].str.extract(r"^(\d+) Years? and (\d+) Months?$").astype(float)
        ok = parts[0].notna() & parts[1].between(0,11)
        record(log, x[DUR].notna() & ~ok, DUR, "NaN", "Geçersiz süre veya 0–11 dışında ay")
        record(log, ok, DUR, "Biçim", "Yıl ve ay toplam aya çevrildi")
        x[DUR] = (12 * parts[0] + parts[1]).where(ok).astype("Int64")

    def reject_invalid(x, log):
        for f in (AGE, BANK, CARD, LATE, INQ):
            bad = x[f].lt(0)
            record(log, bad, f, "NaN", "Negatif yaş veya adet")
            x[f] = x[f].astype(float).mask(bad)
        bad = x[AGE].gt(120)
        record(log, bad, AGE, "NaN", "Yaş 120 üzerinde")
        x[AGE] = x[AGE].mask(bad)

    def loan_check(x, log):
        lists = x.Type_of_Loan
        items = lists.dropna().str.split(r", (?:and )?", regex=True)
        exact = items.map(reconstruct_loan_list).eq(lists.loc[items.index])
        length = items.where(exact & items.map(lambda a: all(t in TYPES for t in a))).str.len().reindex(x.index)
        n = x[LOAN]
        bad = n.lt(0) | n.gt(9)
        fix = bad & length.between(1,9)
        empty = bad & lists.isna()
        agree = n.between(1,9) & n.eq(length)
        zero = n.eq(0) & lists.isna()
        other = ~(fix | empty | agree | zero)
        record(log, fix, LOAN, "Çapraz", "Bozuk adet doğrulanmış liste uzunluğuyla değiştirildi")
        record(log, empty, LOAN, "NaN", "Bozuk adet ve boş liste")
        record(log, other, LOAN, "Şüpheli", "Beklenmeyen sayı veya liste uyuşmazlığı")
        x[LOAN] = n.mask(fix, length).mask(empty)
        return pd.Series({"Tam eşleşme":agree.sum(), "Sıfır ve boş liste":zero.sum(),
                          "Listeden düzeltme":fix.sum(), "Boş liste ve bozuk adet":empty.sum(),
                          "Beklenmeyen":other.sum()})

    def previous(series, group):
        # Yalnızca karşılaştırma serisi. Temizlenen sütuna yazılmaz.
        return series.groupby(group, sort=False).shift().groupby(group, sort=False).ffill()

    def history(x, f, month, excluded):
        group = x.Customer_ID
        value = x[f]
        reliable = value.notna() & value.le(LIMIT[f]) & ~excluded
        last = previous(value.where(reliable), group)
        count = reliable.astype(int).groupby(group, sort=False).cumsum() - reliable.astype(int)
        return pd.DataFrame({"Prior_Count":count, "Previous":last, "Difference":value-last,
                             "Month_Gap":month-previous(month.where(reliable), group)})

    def decide(x, log, f, high, evidence, bad, reason, fallback):
        no_ref = high & evidence.Prior_Count.eq(0)
        reject = high & ~no_ref & bad
        record(log, no_ref, f, "Şüpheli", "Önceki güvenilir gözlem yok", evidence)
        record(log, high & ~no_ref & ~reject, f, "Şüpheli", fallback, evidence)
        record(log, reject, f, "NaN", reason, evidence)
        x[f] = x[f].astype(float).mask(reject)

    def chronological(x, log):
        month = x.Month.map(MONTH_NUM)
        for f in LIMIT:
            high = x[f].gt(LIMIT[f])
            if f == LOAN:
                continue
            ev = history(x, f, month, high)
            if f == AGE:
                bad = ~ev.Difference.isin([0,1])
                reason, keep = "Doğal yaş artışıyla çelişiyor", "Son yaşla uyumlu"
            elif f in JUMP:
                bad = ev.Month_Gap.eq(1) & ev.Difference.abs().gt(JUMP[f])
                reason = f"Ardışık ay farkı {JUMP[f]} üzerinde ve yoğun aralığın dışında"
                keep = "Ardışık ayda doğrulanmış sıçrama yok"
            elif f in (LATE, INQ):
                bad = pd.Series(False, index=x.index)
                reason, keep = "", "Sayaç dönemi ve olağan değişim sınırı belirsiz"
            else:
                bad, reason, keep = financial_check(x, f, ev)
            decide(x, log, f, high, ev, bad, reason, keep)

    def quality_ratio(value, salary, multiplier=1):
        return value.div(multiplier * salary.where(salary.gt(0)))

    def financial_check(x, f, ev):
        group, salary = x.Customer_ID, x[SAL]
        stable = ev.Month_Gap.eq(1) & salary.gt(0) & salary.eq(salary.groupby(group).shift())
        ratio = quality_ratio(x[f], salary, 12 if f == INC else 1)
        ev["Quality_Ratio"] = ratio
        if f == INC:
            jump = ev.Difference.gt(5000) & x[f].gt(1.5 * ev.Previous)
            return (stable & jump & ratio.gt(2),
                    "Sabit maaşta gelir artışı 5.000 üzerinde, gelir öncekinin 1,5 katını ve yıllık maaşın iki katını aşıyor",
                    "Gelir sıçraması ve sabit maaşla çelişki birlikte doğrulanamadı")
        lists = x.Type_of_Loan
        unchanged = lists.notna() & lists.eq(lists.groupby(group).shift())
        return (stable & unchanged & ev.Previous.le(salary) & ratio.gt(1),
                "Sabit maaş ve aynı kredi listesinde taksit ilk kez önceki aya göre maaş sınırını geçti",
                "Maaş aşımı, sabit maaş ve aynı dolu liste birlikte doğrulanamadı")

    def clean_features(data):
        log = []
        x = data.assign(order=data.Month.map(MONTH_NUM)).sort_values(["Customer_ID","order"]).drop(columns="order")
        normalize(x, log)
        reject_invalid(x, log)
        loan_check(x, log)
        # Öncelikli kararlar için de geçmişi raporla. Düzeltilmiş adetler referans olamaz.
        for f in [AGE, LOAN]:
            events = [e for e in log if e.Feature.iloc[0]==f and e.Action.iloc[0]!="Biçim"]
            exclude = x.index.isin(pd.concat(events).index) if events else np.zeros(len(x), bool)
            ev = history(x, f, x.Month.map(MONTH_NUM), exclude)
            for e in events:
                v = pd.to_numeric(data.loc[e.index,f].str.strip("_"), errors="coerce")
                e[ev.columns] = ev.loc[e.index]
                e["Difference"] = v - e.Previous
        chronological(x, log)
        for f in [AGE, BANK, CARD, LOAN, LATE, INQ]:
            x[f] = x[f].astype("Int64")
        audit = pd.concat(log).rename_axis("Source_Row").reset_index() if log else pd.DataFrame()
        return x.loc[data.index], audit
    return clean_features(data)[0]
