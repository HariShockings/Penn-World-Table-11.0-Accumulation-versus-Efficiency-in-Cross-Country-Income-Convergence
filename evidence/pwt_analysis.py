# %% [markdown]
# # Penn World Table 11.0 — Why did some economies catch up? (1970–2019)
# Evidence notebook for the Data Visualization PWT report. Runs in Google Colab: upload `Penn World Data Set.xlsx` and set DATA below.

# %%
import pandas as pd, numpy as np, matplotlib.pyplot as plt, matplotlib as mpl
import pycountry_convert as pc
DATA = "Penn World Data Set.xlsx"; OUT = "figures/"; DOUT = "data/"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.titlesize":12,"figure.dpi":110})
df = pd.read_excel(DATA, sheet_name="Data")
df["gdppc"] = df.rgdpe/df["pop"]          # living standard, PPP 2021 US$
df["gdppc_na"] = df.rgdpna/df["pop"]      # for growth rates (national-accounts, constant prices)
print(df.shape, df.year.min(), df.year.max())

# %%
REG = {"AS":"Asia","EU":"Europe","AF":"Africa","NA":"North America","SA":"South America","OC":"Oceania"}
def region(c):
    try: return REG[pc.country_alpha2_to_continent_code(pc.country_alpha3_to_country_alpha2(c))]
    except Exception: return "Other"
df["region"] = df.countrycode.map(region)
df.loc[df.region.isin(["North America","South America"]) & ~df.countrycode.isin(["USA","CAN"]), "region"] = "Latin America & Caribbean"
df.loc[df.countrycode.isin(["USA","CAN","AUS","NZL"]), "region"] = "N. America & Oceania"
df.loc[df.region=="Oceania","region"]="N. America & Oceania"
COL = {"Asia":"#c2410c","Europe":"#2563eb","Africa":"#15803d","Latin America & Caribbean":"#9333ea","N. America & Oceania":"#64748b","Other":"#999"}
Y0, Y1 = 1970, 2019; T = Y1-Y0

# %% Figure 1 — convergence scatter
w = df[df.year.isin([Y0,Y1])].pivot_table(index=["countrycode","country","region"], columns="year", values=["gdppc","gdppc_na","pop"]).dropna()
w.columns=[f"{a}_{b}" for a,b in w.columns]; w=w.reset_index()
w = w[w[f"pop_{Y0}"]>=1]  # >= 1 million people in 1970
w["growth"] = 100*np.log(w[f"gdppc_na_{Y1}"]/w[f"gdppc_na_{Y0}"])/T
w.to_csv(DOUT+"fig1_convergence.csv", index=False)
fig, ax = plt.subplots(figsize=(9,5.6))
for r,g in w.groupby("region"):
    ax.scatter(g[f"gdppc_{Y0}"], g.growth, s=np.sqrt(g[f"pop_{Y1}"])*9, c=COL[r], alpha=.7, edgecolor="white", lw=.6, label=r)
b = np.polyfit(np.log(w[f"gdppc_{Y0}"]), w.growth, 1); xs=np.linspace(np.log(w[f"gdppc_{Y0}"]).min(), np.log(w[f"gdppc_{Y0}"]).max(),50)
ax.plot(np.exp(xs), np.polyval(b,xs), color="#333", ls="--", lw=1, label=f"OLS fit (slope {b[0]:.2f})")
for c in ["KOR","CHN","SGP","BWA","IRL","IND","LKA","USA","VEN","COD","ARG","NGA","FIN","SAU"]:
    r=w[w.countrycode==c]
    if not len(r): continue
    off={"CHN":(12,-4),"NGA":(8,-11),"IND":(10,-3),"SAU":(-20,8)}.get(c,(4,3))
    ax.annotate(r.country.iloc[0].split(" (")[0].replace("Republic of Korea","S. Korea"), (r[f"gdppc_{Y0}"].iloc[0], r.growth.iloc[0]), fontsize=8, xytext=off, textcoords="offset points")
ax.set_xscale("log"); ax.axhline(0,color="#aaa",lw=.8)
ax.set_xlabel(f"Real GDP per capita in {Y0} (PPP, 2021 US$, log scale)"); ax.set_ylabel(f"Avg. annual growth of GDP per capita {Y0}–{Y1} (%)")
ax.set_title("No automatic catch-up: initial income barely predicts later growth")
ax.text(.99,.98,"Bubble size = population in 2019",transform=ax.transAxes,ha="right",va="top",fontsize=8,color="#555")
lg=ax.legend(fontsize=8, frameon=False, loc="lower left")
for hd in lg.legend_handles:
    if hasattr(hd,"set_sizes"): hd.set_sizes([30])
fig.tight_layout(); fig.savefig(OUT+"fig1_convergence.png", dpi=200); plt.show()
print("slope", b, "n", len(w), "corr", np.corrcoef(np.log(w[f"gdppc_{Y0}"]), w.growth)[0,1])

# %% Figure 2 — income relative to the US
SEL = {"KOR":"South Korea","CHN":"China","SGP":"Singapore","IRL":"Ireland","LKA":"Sri Lanka","IND":"India","BRA":"Brazil","ARG":"Argentina","ZAF":"South Africa"}
us = df[df.countrycode=="USA"].set_index("year").gdppc
rel = df[df.countrycode.isin(SEL)].pivot(index="year", columns="countrycode", values="gdppc").div(us, axis=0)*100
rel = rel.loc[1960:]; rel.round(2).to_csv(DOUT+"fig2_relative_to_us.csv")
fig, ax = plt.subplots(1,2, figsize=(10,4.6), sharey=False)
g1 = {"SGP":"#7c2d12","IRL":"#2563eb","KOR":"#c2410c","CHN":"#0d9488"}; g2={"ARG":"#9333ea","BRA":"#a855f7","ZAF":"#15803d","LKA":"#0891b2","IND":"#f59e0b"}
for a,grp,t in [(ax[0],g1,"Catch-up economies"),(ax[1],g2,"Stalled or slow convergers")]:
    for c,col in grp.items():
        s=rel[c].dropna(); a.plot(s.index, s, color=col, lw=2); a.text(s.index[-1]+1, s.iloc[-1]+{"ZAF":1.5,"LKA":-1.5}.get(c,0)+{"IRL":6,"SGP":-6}.get(c,0), SEL[c], color=col, fontsize=8.5, va="center")
    a.axhline(100,color="#888",ls=":",lw=1); a.set_title(t); a.set_xlim(1960,2029); a.set_xlabel("Year")
ax[0].set_ylabel("GDP per capita, % of US level (PPP)"); ax[1].set_ylim(0,70)
fig.suptitle("Relative income: who closed the gap with the United States?", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT+"fig2_relative_to_us.png", dpi=200); plt.show()
print(rel.loc[[1970,1990,2019,2023]].round(1))

# %% Figure 3 — growth accounting
GA = ["CHN","KOR","SGP","IRL","IND","LKA","FIN","USA","BRA","MEX","ZAF","ARG"]
rows=[]
for c in GA:
    d=df[df.countrycode==c].set_index("year")
    a = 1-d.loc[Y0:Y1,"labsh"].mean()
    gy=np.log((d.rgdpna/d.emp)[Y1]/(d.rgdpna/d.emp)[Y0])/T*100
    gk=np.log((d.rnna/d.emp)[Y1]/(d.rnna/d.emp)[Y0])/T*100
    gh=np.log(d.hc[Y1]/d.hc[Y0])/T*100
    rows.append(dict(code=c,country=d.country.iloc[0],alpha=a,output_per_worker=gy,capital_deepening=a*gk,human_capital=(1-a)*gh,tfp=gy-a*gk-(1-a)*gh))
ga=pd.DataFrame(rows).sort_values("output_per_worker",ascending=True); ga.round(3).to_csv(DOUT+"fig3_growth_accounting.csv",index=False)
fig,ax=plt.subplots(figsize=(9,5.4)); lab=[SEL.get(c, n.split(" (")[0].replace("United States","USA")) for c,n in zip(ga.code,ga.country)]
cols={"capital_deepening":"#2563eb","human_capital":"#15803d","tfp":"#f59e0b"}; names={"capital_deepening":"Capital deepening","human_capital":"Human capital","tfp":"TFP (residual)"}
pos=np.zeros(len(ga)); neg=np.zeros(len(ga))
for k in cols:
    v=ga[k].values; left=np.where(v>=0,pos,neg); ax.barh(lab,v,left=left,color=cols[k],label=names[k],height=.65); pos+=np.where(v>=0,v,0); neg+=np.where(v<0,v,0)
ax.scatter(ga.output_per_worker,lab,color="black",zorder=3,s=22,label="Output per worker growth")
ax.axvline(0,color="#555",lw=.8); ax.set_xlabel(f"Contribution to annual growth of output per worker, {Y0}–{Y1} (percentage points)")
ax.set_title("Capital accumulation did most of the work; TFP separates winners from losers"); ax.legend(frameon=False,fontsize=8,loc="lower right")
fig.tight_layout(); fig.savefig(OUT+"fig3_growth_accounting.png",dpi=200); plt.show(); print(ga.round(2))

# %% Figure 4 — investment and schooling vs growth
inv = df[df.year.between(Y0,Y1)].groupby("countrycode").csh_i.mean()
hc = df[df.year.isin([Y0,Y1])].pivot(index="countrycode",columns="year",values="hc").dropna()
w4 = w.set_index("countrycode").join(inv.rename("inv")).join((hc[Y1]-hc[Y0]).rename("dhc")).dropna(subset=["inv"])
w4[["country","region","growth","inv","dhc"]].to_csv(DOUT+"fig4_drivers.csv")
fig,ax=plt.subplots(1,2,figsize=(10,4.4),sharey=True)
for a,x,xl in [(ax[0],"inv","Avg. investment share of GDP, 1970–2019 (%)"),(ax[1],"dhc","Change in human capital index, 1970–2019")]:
    d=w4.dropna(subset=[x]); xv=d[x]*(100 if x=="inv" else 1)
    a.scatter(xv,d.growth,c=d.region.map(COL),alpha=.7,s=28,edgecolor="white",lw=.5)
    bb=np.polyfit(xv,d.growth,1); xx=np.linspace(xv.min(),xv.max(),20); a.plot(xx,np.polyval(bb,xx),"k--",lw=1)
    r=np.corrcoef(xv,d.growth)[0,1]; a.text(.03,.95,f"r = {r:.2f}, n = {len(d)}",transform=a.transAxes,fontsize=9,va="top"); a.set_xlabel(xl); print(x,"r",r,len(d))
ax[0].set_ylabel("Avg. annual GDP per capita growth (%)")
h=[plt.Line2D([],[],marker="o",ls="",color=c,label=r) for r,c in COL.items() if r!="Other"]; ax[1].legend(handles=h,frameon=False,fontsize=7.5,loc="lower right")
fig.suptitle("Investment and schooling help, but each explains only a small share of growth gaps",fontweight="bold")
fig.tight_layout(); fig.savefig(OUT+"fig4_drivers.png",dpi=200); plt.show()

# %% Figure 5 — decade TFP growth heatmap
dec=[(1970,1980),(1980,1990),(1990,2000),(2000,2010),(2010,2019)]
hm=pd.DataFrame({f"{a}s":[100*np.log(df[(df.countrycode==c)&(df.year==b)].rtfpna.iloc[0]/df[(df.countrycode==c)&(df.year==a)].rtfpna.iloc[0])/(b-a) for c in GA] for a,b in dec}, index=GA)
hm.index=[SEL.get(c,{"FIN":"Finland","USA":"USA","MEX":"Mexico"}.get(c,c)) for c in GA]; hm=hm.loc[lab[::-1]]
hm.round(2).to_csv(DOUT+"fig5_tfp_decades.csv")
fig,ax=plt.subplots(figsize=(7.5,5.4)); lim=np.nanmax(abs(hm.values))
im=ax.imshow(hm.values,cmap="RdBu",vmin=-lim,vmax=lim,aspect="auto")
ax.set_xticks(range(len(hm.columns)),hm.columns); ax.set_yticks(range(len(hm)),hm.index)
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        v=hm.values[i,j]; ax.text(j,i,"–" if np.isnan(v) else f"{v:.1f}",ha="center",va="center",fontsize=8.5,color="white" if abs(v)>lim*.6 else "black")
cb=fig.colorbar(im,ax=ax,shrink=.8); cb.set_label("Avg. annual TFP growth (%)")
ax.set_title("Productivity growth comes in waves (PWT TFP index, rtfpna)")
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(OUT+"fig5_tfp_heatmap.png",dpi=200); plt.show(); print(hm.round(2))
