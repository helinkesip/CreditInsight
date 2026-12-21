"""Kredi skoru için yalnızca kronolojik ve güvenilir geçmişten özellik üretir."""
import numpy as np
import pandas as pd

SOURCES = ("Delay_from_due_date","Num_of_Delayed_Payment","Num_Credit_Inquiries","Total_EMI_per_month")
GROUPS = {"FE00":(), "FE01":("FE01",), "FE02":("FE02",), "FE03":("FE03",), "FE04":("FE01","FE02","FE03")}

def ratio(a,b):
    return a.div(b.where(b.ne(0))).replace([np.inf,-np.inf],np.nan)

def make_history(panel, month_map, approved_current=()):
    """Sabit takvim ızgarasında kaydırılmış, müşteri içi geçmiş hesaplar."""
    if not set(approved_current)<=set(SOURCES):
        raise ValueError("Güncel ay onayı yalnız temporal adaylar için verilebilir.")
    m = panel.Month.map(month_map)
    if m.isna().any() or panel.Customer_ID.isna().any() or panel.Source_Row.duplicated().any():
        raise ValueError("Kaynak konumu, ay veya müşteri anahtarı geçersiz.")
    if pd.DataFrame({"Customer":panel.Customer_ID,"Month":m}).duplicated().any():
        raise ValueError("Müşteri-ay kaydı tekrarlı.")
    rows = pd.MultiIndex.from_arrays([panel.Customer_ID,m],names=["Customer","Month"])
    months = sorted(month_map.values())
    grid = pd.MultiIndex.from_product([pd.unique(panel.Customer_ID),months],names=rows.names)
    values = panel[list(SOURCES)].set_axis(rows).astype(float).reindex(grid)
    present = pd.Series(True,index=rows).reindex(grid,fill_value=False)
    calendar = pd.Series(grid.get_level_values("Month").to_numpy(),index=grid,dtype=float)
    history_count = present.astype(int).groupby(level=0,sort=False).cumsum()-present
    last_month = calendar.where(present).groupby(level=0,sort=False).shift().groupby(level=0,sort=False).ffill()
    assert (last_month.isna()|last_month.lt(calendar)).all()
    features = {k:{} for k in ("FE01","FE02","FE03")}
    glossary = []
    def add(group,f,suffix,value,minimum,window,formula,uses_current=False):
        name = f"{group}_{f}_{suffix}"
        features[group][name] = value.reindex(rows).to_numpy(dtype=float)
        glossary.append(dict(Feature=name,Group=group,Source=f,Formula=formula,Minimum_History=minimum,
                             Window=window,Uses_Current=uses_current,
                             Missing_Behavior="Geçerli geçmiş sayısı; tarihçe yoksa sıfır." if suffix=="Count" else
                             "Yetersiz güvenilir gözlem, geçersiz payda veya kullanılmayan ay için NaN."))

    for f in SOURCES:
        current = values[f]
        prior = current.groupby(level=0,sort=False).shift()
        gp = prior.groupby(level=0,sort=False)
        def stat(name):
            return getattr(gp.expanding(min_periods=1),name)().droplevel(0).reindex(grid)
        mean = stat("mean")
        lo,hi = stat("min"),stat("max")
        count = prior.notna().astype(int).groupby(level=0,sort=False).cumsum()
        for suffix,series,n,text in [
            ("Mean",mean,1,"Geçmiş ortalaması"),("Median",stat("median"),1,"Geçmiş medyanı"),
            ("Min",lo,1,"Geçmiş en küçük değer"),("Max",hi,1,"Geçmiş en büyük değer"),
            ("Std",stat("std"),2,"Geçmiş örnek standart sapması"),
            ("Range",hi-lo,1,"Geçmiş maksimum eksi minimum"),("Count",count,0,"Güvenilir geçmiş gözlem sayısı")]:
            add("FE01",f,suffix,series,n,"t öncesindeki tüm aylar",text)
        add("FE02",f,"Previous_Month",prior,1,"t-1","Önceki takvim ayının değeri")
        if f in approved_current:
            for suffix,series,text,window in [
                ("Abs_Change",(current-prior).abs(),"Güncel ve önceki takvim ayı farkının mutlak değeri","t ve t-1"),
                ("Relative_Change",ratio(current-prior,prior.abs()),"Fark / önceki mutlak değer","t ve t-1"),
                ("Difference_From_Mean",current-mean,"Güncel değer eksi geçmiş ortalaması","t ve önceki aylar"),
                ("Ratio_To_Mean",ratio(current,mean),"Güncel değer / geçmiş ortalaması","t ve önceki aylar")]:
                add("FE02",f,suffix,series,1,window,text,True)
        for window in (2,3):
            roll = gp.rolling(window,min_periods=window)
            avg = roll.mean().droplevel(0).reindex(grid)
            add("FE03",f,f"Rolling_{window}_Mean",avg,window,f"t-{window} … t-1",
                f"Tam {window} takvim aylık geçmiş ortalaması")
            if window==3:
                sd = roll.std().droplevel(0).reindex(grid)
                add("FE03",f,"Rolling_3_Std",sd,3,"t-3 … t-1","Üç aylık örnek standart sapması")
        # Doğrusal eğim, gözlemlerin gerçek takvim konumlarına dayanır.
        positions = calendar-1
        usable = prior.notna()
        def cumulative(s):
            return s.fillna(0).groupby(level=0,sort=False).cumsum()
        sx,sy = cumulative(positions.where(usable)),cumulative(prior)
        sxx,sxy = cumulative((positions**2).where(usable)),cumulative(prior*positions)
        slope = ratio(count*sxy-sx*sy,count*sxx-sx**2).where(count.ge(3))
        add("FE03",f,"History_Slope",slope,3,"t öncesindeki güvenilir aylar","Gerçek ay konumlarına göre OLS eğimi")
        p2,p3 = gp.shift(1),gp.shift(2)
        has_three = prior.notna() & p2.notna() & p3.notna()
        add("FE03",f,"Increasing_3",(prior.gt(p2)&p2.gt(p3)).astype(float).where(has_three),3,
            "t-3 … t-1","Ardışık üç ayda iki artış")
        add("FE03",f,"Decreasing_3",(prior.lt(p2)&p2.lt(p3)).astype(float).where(has_three),3,
            "t-3 … t-1","Ardışık üç ayda iki azalış")
    source_row = pd.Index(panel.Source_Row,name="Source_Row")
    frames = {k:pd.DataFrame(v,index=source_row) for k,v in features.items()}
    provenance = pd.DataFrame(dict(Month_Number=m.to_numpy(),
                                   History_Count=history_count.reindex(rows).to_numpy(dtype=int),
                                   Latest_Prior_Month=last_month.reindex(rows).to_numpy()),index=source_row)
    if not provenance.loc[provenance.Month_Number.eq(1),"History_Count"].eq(0).all():
        raise AssertionError("İlk ayda geçmiş kayıt bulunamaz.")
    if not (provenance.Latest_Prior_Month.isna()|provenance.Latest_Prior_Month.lt(provenance.Month_Number)).all():
        raise AssertionError("Geçmiş kaynağında gelecek veya güncel ay var.")
    return frames,provenance,pd.DataFrame(glossary)

def check_causality(panel,month_map,approved_current=()):
    """Geleceği kesme, geleceği değiştirme ve müşteri izolasyonu testleri."""
    base,_,_ = make_history(panel,month_map,approved_current)
    order = panel.Month.map(month_map)
    for end in range(1,8):
        prefix = panel.loc[order.le(end)]
        poisoned = panel.copy()
        poisoned.loc[order.gt(end),list(SOURCES)] = 9e7
        for source in (prefix,poisoned):
            derived,_,_ = make_history(source,month_map,approved_current)
            for group in base:
                pd.testing.assert_frame_equal(derived[group].loc[prefix.Source_Row],
                                              base[group].loc[prefix.Source_Row],check_exact=True)
    customer = panel.Customer_ID.iloc[0]
    sub = panel[panel.Customer_ID.eq(customer)]
    for group,frame in make_history(sub,month_map,approved_current)[0].items():
        pd.testing.assert_frame_equal(frame,base[group].loc[sub.Source_Row],check_exact=True)

