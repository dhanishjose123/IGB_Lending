"""Stage 0a fixed-lender market (C:\egt_market_grid\results.csv, 324 runs, seed 789): when does u(r-B_hat) differ from r*u? READ-ONLY.
For each run, the plain score r*u and the margin score u(r-B_hat) = r*u - loss/capital pick a rate among the fixed lenders 3-30%; the return lost against the best rate of the run (0 if no rate earns a profit) is averaged by default share, shock multiplier and share x multiplier. Margin score abstains (return 0) if no rate has a positive score. Written 2026-12-06."""
import pandas as pd, numpy as np
d=pd.read_csv(r"C:\egt_market_grid\results.csv")
rates=[3,6,9,12,15,18,21,24,27,30]
rows=[]
for _,x in d.iterrows():
    cap=x.capital*1e6; rec={}
    for r in rates:
        u=x[f"{r}pct_util_pct"]/100; prof=x[f"{r}pct_profit"]/cap; lam=x[f"{r}pct_default_amount"]/cap
        rec[r]=dict(u=u,ret=prof,plain=r/100*u,margin=r/100*u-lam,lam=lam)
    best=max(rec,key=lambda k:rec[k]["ret"]); bret=max(rec[best]["ret"],0)
    pp=max(rec,key=lambda k:rec[k]["plain"]); pm=max(rec,key=lambda k:rec[k]["margin"])
    ab=rec[pm]["margin"]<=0
    rm=0.0 if ab else rec[pm]["ret"]
    # breakeven at the rate that earns most (util>5%)
    Bb=[rec[r]["lam"]/rec[r]["u"]*100 for r in rates if rec[r]["u"]>0.05]
    rows.append(dict(cap=x.capital,shock=x["shock"],margin=x.margin_pct,share=x.default_share_pct,
        B=rec[best]["lam"]/rec[best]["u"]*100 if rec[best]["u"]>0.05 else np.nan, Bmax=max(Bb) if Bb else np.nan,
        best=bret*100,ru=rec[pp]["ret"]*100,mg=rm*100,ru_hit=int(pp==best and rec[best]["ret"]>0) or int(bret==0 and rec[pp]["ret"]>=-1e-9),
        mg_hit=int((not ab and pm==best and rec[best]["ret"]>0) or (ab and bret==0)),ab=int(ab)))
D=pd.DataFrame(rows); D["ru_lost"]=D.best-D.ru; D["mg_lost"]=D.best-D.mg
def show(g,title):
    t=g.agg(runs=("best","size"),B_best=("B","mean"),ru_lost=("ru_lost","mean"),mg_lost=("mg_lost","mean"),ru_hit=("ru_hit","mean"),mg_hit=("mg_hit","mean"),abst=("ab","mean")).round(2)
    print("\n"+title); print(t.to_string())
b=D[D.margin==2]
show(b.groupby("share"),"margin 2% (baseline), by default share %")
show(b.groupby("shock"),"margin 2%, by shock multiplier")
D["loss_level"]=D.share/100*D["shock"]*100  # share x multiplier, % points
D["band"]=pd.cut(D.loss_level,[-0.01,0,0.5,1.5,3,10],labels=["0 (no shock)","0-0.5","0.5-1.5","1.5-3",">3"])
show(b.assign(band=pd.cut(b.share/100*b["shock"]*100,[-0.01,0,0.5,1.5,3,10],labels=["0","0-0.5","0.5-1.5","1.5-3",">3"])).groupby("band"),"margin 2%, by default share x multiplier (pp)")
show(D.groupby("margin"),"all margins")
print("rows",len(D))

