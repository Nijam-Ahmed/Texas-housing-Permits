"""Create the paper's supplementary figures and descriptive tables.

Inputs: data/clean/monthly.csv and output/forecasts.csv. Outputs: seasonality, interval
and cumulative-loss figures and supporting CSV tables. Run after analyze.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output'
monthly=pd.read_csv(ROOT/'data/clean/monthly.csv',index_col=0,parse_dates=True).units
monthly.describe().to_csv(OUT/'summary.csv')
initial=monthly.loc[:'2014']
ratios=100*(initial/initial.groupby(initial.index.year).transform('mean')-1)
season=ratios.groupby(initial.index.month).mean()
season.to_csv(OUT/'calendar_profile.csv')
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
fig,ax=plt.subplots(figsize=(7.4,3))
ax.bar(season.index,season,color=['#507b91' if x>=0 else '#ad654a' for x in season])
ax.axhline(0,color='black',linewidth=.7)
ax.set_xticks(range(1,13),[d.strftime('%b') for d in monthly.index[:12]])
ax.set_ylabel('% from same-year mean')
fig.tight_layout()
fig.savefig(OUT/'calendar_profile.png',dpi=175)
plt.close(fig)
fore=pd.read_csv(OUT/'forecasts.csv').query('exercise=="Rolling"')
errors=fore.pivot(index='month',columns='model',values='error')
cumulative=errors.apply(lambda c:(errors['Seasonal naive']**2-c**2).cumsum())/1e6
cumulative.to_csv(OUT/'cumulative_gain.csv')
fig,ax=plt.subplots(figsize=(7.4,3.1))
for m,c in [('Log SARIMA','#166185'),('Calendar ARIMA','#517530'),('Broken trend','#ab4e20')]:
    ax.plot(pd.to_datetime(cumulative.index),cumulative[m],label=m,color=c,lw=1.7)
ax.axhline(0,c='#555',lw=.6)
ax.set_ylabel('Cumulative gain\n(million squared units)')
ax.legend(frameon=False,fontsize=9)
fig.tight_layout()
fig.savefig(OUT/'cumulative_gain.png',dpi=175)
plt.close(fig)
data=fore[(fore.model=='Calendar ARIMA') & (fore.month>='2025')]
x=np.arange(12)
fig,ax=plt.subplots(figsize=(7.4,3))
ax.fill_between(x,data.lower,data.upper,color='#dbe8d7',label='95% prediction interval')
ax.plot(x,data.forecast,color='#517530',label='Forecast')
ax.plot(x,data.actual,marker='o',ms=3,color='#243441',label='Actual')
ax.set_xticks(x,[d.strftime('%b') for d in monthly.index[:12]])
ax.set_ylabel('Housing units')
ax.legend(frameon=False,fontsize=9,ncol=3)
fig.tight_layout()
fig.savefig(OUT/'calendar_interval.png',dpi=175)
plt.close(fig)
