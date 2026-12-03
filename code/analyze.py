"""Forecast Texas housing permits from the saved Census/FRED CSV.

Input: data/raw/TXBPPRIV.csv. Outputs: clean monthly data, result tables and figures.
Run from any directory with python code/analyze.py. No data download is required.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
MODELS = ["Seasonal naive", "Log SARIMA", "Broken trend", "Calendar ARIMA"]
COLORS = ["#5d6572", "#166185", "#ab4e20", "#517530"]
D = pd.read_csv(ROOT / "data/raw/TXBPPRIV.csv", parse_dates=["observation_date"])
D = D.set_index("observation_date").sort_index().loc["2000":"2025","TXBPPRIV"]
assert D.index.equals(pd.date_range("2000-01-01","2025-12-01",freq="MS"))
assert D.notna().all() and (D > 0).all()
DATES, Y = D.index, D.to_numpy(dtype=float)
LOG = np.log(Y)

def seasonal_adjust(y, dates):
    """Remove calendar effects estimated from within-year deviations in the available sample."""
    series = pd.Series(y, index=dates)
    centered = series - series.groupby(dates.year).transform("mean")
    factors = centered.groupby(dates.month).mean()
    return (series - np.asarray(factors.loc[dates.month])).to_numpy()

def segments(y, trend=True, min_length=30, max_breaks=3):
    """Find the minimum-SSE partition for each break count; select by penalized BIC."""
    n = len(y)
    t = np.arange(n)
    start, end = np.indices((n+1,n+1))
    length = np.maximum(end-start,1)
    cs = np.r_[0,y.cumsum()]
    sy = cs[end]-cs[start]
    cs2 = np.r_[0,(y*y).cumsum()]
    cost = cs2[end]-cs2[start]-sy*sy/length
    if trend:
        cxy = np.r_[0,(t*y).cumsum()]
        centered_xy = cxy[end]-cxy[start]-(end+start-1)*sy/2
        centered_xx = length*(length**2-1)/12
        cost -= centered_xy**2 / np.maximum(centered_xx,1)
    cost[end-start < min_length] = np.inf
    scores, cuts = [], []
    costs = cost[0].copy()
    parents = []
    for k in range(max_breaks+1):
        if k:
            choices = costs[:,None]+cost
            parents.append(choices.argmin(axis=0))
            costs = choices.min(axis=0)
        points = []
        j = n
        for parent in reversed(parents):
            j = int(parent[j])
            points.insert(0,j)
        # Count all regime coefficients and the estimated break locations.
        npar = (k+1)*(2 if trend else 1)+k
        scores.append(n*np.log(costs[n]/n)+npar*np.log(n))
        cuts.append(points)
    best = int(np.argmin(scores))
    return cuts[best], scores

def design(t, breaks):
    """Allow monthly seasonality and separate intercepts/slopes after each estimated break."""
    t = np.asarray(t)
    cols = [np.ones(len(t)),t/12]
    cols += [(t%12==month).astype(float) for month in range(1,12)]
    for b in breaks:
        cols += [(t>=b).astype(float),np.maximum(t-b,0)/12]
    return np.column_stack(cols)

def fit_trend(z):
    """Find break dates using available history and estimate an AR(1) trend regression by GLS."""
    n = len(z)
    cuts, _ = segments(seasonal_adjust(z,DATES[:n]))
    X = design(np.arange(n),cuts)
    def fit(rho):
        """Evaluate the AR(1) profile objective at the proposed persistence."""
        first = np.sqrt(1-rho*rho)
        xw=np.vstack((first*X[0],X[1:]-rho*X[:-1]))
        yw=np.r_[first*z[0],z[1:]-rho*z[:-1]]
        beta=np.linalg.lstsq(xw,yw,rcond=None)[0]
        resid=yw-xw@beta
        var=resid@resid/n
        return n*np.log(var)-np.log(1-rho*rho),beta,var,resid
    opt=optimize.minimize_scalar(lambda rho:fit(rho)[0],bounds=(-.995,.995),method="bounded")
    _,beta,var,innov=fit(opt.x)
    return cuts,opt.x,beta,var,innov

def trend_forecast(z, h, fit):
    """Extrapolate the most recent trend, month effects and last AR error."""
    cuts,rho,beta,var,_=fit
    t=np.arange(len(z),len(z)+h)
    last=z[-1]-(design([len(z)-1],cuts)@beta)[0]
    step=np.arange(1,h+1)
    mu=design(t,cuts)@beta+rho**step*last
    return log_forecast(mu,var*(1-rho**(2*step))/(1-rho*rho))

def log_forecast(mu,var):
    """Return a lognormal mean forecast and central 95 percent prediction limits in units."""
    sd=np.sqrt(var)
    return np.column_stack((np.exp(mu+var/2),np.exp(mu-1.96*sd),np.exp(mu+1.96*sd)))

def covariance(par, n):
    """ARMA autocovariances for the doubly differenced log series with unit shock variance."""
    phi,ma,sma=par
    # Apply the multiplicative MA polynomial to an AR(1) covariance function.
    lags=[0,1,12,13]
    weights=[1,ma,sma,ma*sma]
    k=np.arange(n)
    powers=phi**np.arange(n+14)
    cov=np.zeros(n)
    for i,li in enumerate(lags):
        for j,lj in enumerate(lags):
            cov+=weights[i]*weights[j]*powers[np.abs(k+li-lj)]
    return cov/(1-phi**2)

def fit_sarima(z,start):
    """Exact stationary Gaussian likelihood of differenced data, conditioning on initial levels."""
    w=np.diff(z[12:]-z[:-12])
    def likelihood(par,detail=False):
        """Evaluate the Gaussian likelihood or return factors for prediction."""
        g=covariance(par,len(w))
        chol=linalg.cholesky(linalg.toeplitz(g),lower=True,check_finite=False)
        residual=linalg.solve_triangular(chol,w,lower=True,check_finite=False)
        var=residual@residual/len(w)
        if detail:
            return chol,var,residual/np.sqrt(var)
        return len(w)*np.log(var)+2*np.log(chol.diagonal()).sum()
    bounds=[(-.99999,.99999)]*3
    opt=optimize.minimize(likelihood,start,bounds=bounds,method="L-BFGS-B",options={"maxiter":140,"ftol":1e-12})
    # Near cancelling MA terms can give local optima. Use a second starting point.
    alt=optimize.minimize(likelihood,[.1,-.55,-.85],bounds=bounds,method="L-BFGS-B",options={"maxiter":140,"ftol":1e-12})
    good=[o for o in (opt,alt) if o.success]
    if not good:
        raise RuntimeError(f"SARIMA failed with {len(z)} observations")
    best=min(good,key=lambda o:o.fun)
    return best.x,*likelihood(best.x,True)

def sarima_forecast(z,h,fit):
    """Condition future differenced observations on the past, then undo both differences."""
    par,chol,var,_=fit
    w=np.diff(z[12:]-z[:-12])
    n=len(w)
    g=covariance(par,n+h)
    cross=g[n+np.arange(h)[:,None]-np.arange(n)]
    mu=cross@linalg.cho_solve((chol,True),w,check_finite=False)
    mat=linalg.solve_triangular(chol,cross.T,lower=True,check_finite=False)
    cond=var*(linalg.toeplitz(g[:h])-mat.T@mat)
    # For horizons through 12, ordinary integration accumulates innovations;
    # seasonal lagged levels in the inverse transformation are already observed.
    assert 1<=h<=12
    base=z[-1]+np.cumsum(z[-12:][:h]-z[-13:-1][:h])
    cumulative=np.tril(np.ones((h,h)))
    return log_forecast(base+np.cumsum(mu),np.diag(cumulative@cond@cumulative.T))

def calendar_fit(z,start):
    """Fit log ARIMA(1,1,1) with fixed month effects and no seasonal difference or drift."""
    t=np.arange(len(z))
    monthly=(t[:,None]%12==np.arange(1,12)).astype(float)
    X=np.diff(monthly,axis=0)
    y=np.diff(z)
    def profile(par,detail=False):
        """Profile the month effects and variance for given ARMA coefficients."""
        g=covariance([*par,0],len(y))
        chol=linalg.cholesky(linalg.toeplitz(g),lower=True,check_finite=False)
        xw=linalg.solve_triangular(chol,X,lower=True,check_finite=False)
        yw=linalg.solve_triangular(chol,y,lower=True,check_finite=False)
        beta=np.linalg.lstsq(xw,yw,rcond=None)[0]
        resid=yw-xw@beta
        var=resid@resid/len(y)
        if detail:
            return chol,beta,var,resid/np.sqrt(var)
        return len(y)*np.log(var)+2*np.log(chol.diagonal()).sum()
    fits=[optimize.minimize(profile,v,method='L-BFGS-B',bounds=[(-.99999,.99999)]*2,
          options={'ftol':1e-12}) for v in (start,[-.2,-.45])]
    good=[o for o in fits if o.success]
    if not good:
        raise RuntimeError(f"Calendar model failed with {len(z)} observations")
    par=min(good,key=lambda o:o.fun).x
    return par,*profile(par,True)

def calendar_forecast(z,h,fit):
    """Predict monthly changes, cumulate their joint covariance and restore month effects."""
    par,chol,beta,var,_=fit
    all_months=np.arange(len(z)+h)%12
    effects=np.r_[0,beta][all_months]
    y=np.diff(z-effects[:len(z)])
    n=len(y)
    g=covariance([*par,0],n+h)
    cross=g[n+np.arange(h)[:,None]-np.arange(n)]
    mu=cross@linalg.cho_solve((chol,True),y,check_finite=False)
    mat=linalg.solve_triangular(chol,cross.T,lower=True,check_finite=False)
    cond=var*(linalg.toeplitz(g[:h])-mat.T@mat)
    cum=np.tril(np.ones((h,h)))
    return log_forecast(z[-1]-effects[n]+effects[n+1:]+np.cumsum(mu),np.diag(cum@cond@cum.T))

def naive(y,h):
    """Repeat last year's month. Estimate interval width from historical annual changes."""
    mu=y[-12:][:h]
    sd=np.sqrt(np.mean((y[12:]-y[:-12])**2))
    return np.column_stack((mu,mu-1.96*sd,mu+1.96*sd))

def za(z,k=12):
    """Zivot–Andrews Model C with fixed augmentation and 15 percent endpoint trimming."""
    n=len(z)
    t=np.arange(k+1,n)
    delta=np.diff(z)
    lagged=[delta[t-1-j] for j in range(1,k+1)]
    best=(np.inf,None)
    for b in range(int(np.ceil(.15*n)),int(np.floor(.85*n))+1):
        X=np.column_stack([np.ones(len(t)),t,t>=b,np.maximum(t-b,0),z[t-1],*lagged])
        q,r=np.linalg.qr(X,mode='reduced')
        beta=linalg.solve_triangular(r,q.T@delta[t-1])
        err=delta[t-1]-X@beta
        inv=linalg.solve_triangular(r,np.eye(r.shape[0]))
        se=np.sqrt((err@err)/(len(err)-X.shape[1])*(inv[4]@inv[4]))
        if beta[4]/se<best[0]:
            best=(beta[4]/se,b)
    return best

def lb(innov,df):
    """Ljung–Box tests for remaining correlation in estimated innovations."""
    e=innov-innov.mean()
    n=len(e)
    ac=np.correlate(e,e,'full')[n-1:]/(e@e)
    ans=[]
    for lag in [12,24]:
        Q=n*(n+2)*np.sum(ac[1:lag+1]**2/(n-np.arange(1,lag+1)))
        ans.append(stats.chi2.sf(Q,lag-df))
    return ans

def dm(a,b,lag):
    """Two-sided squared-loss Diebold–Mariano test with Bartlett HAC long-run variance."""
    loss=a*a-b*b
    n=len(loss)
    v=loss-loss.mean()
    lr=v@v/n
    for j in range(1,lag+1):
        lr+=2*(1-j/(lag+1))*np.dot(v[j:],v[:-j])/n
    stat=loss.mean()/np.sqrt(lr/n)
    return loss.mean(),stat,2*stats.norm.sf(abs(stat))

def save(name, rows):
    """Write a tidy table and return it for use in figures or further summaries."""
    table=pd.DataFrame(rows)
    table.to_csv(OUT/(name+'.csv'),index=False)
    return table

def run():
    """Estimate diagnostic models, perform the rolling backtest, and summarize its forecasts."""
    D.rename('units').to_frame().assign(log_permits=LOG).to_csv(ROOT/'data/clean/monthly.csv')
    rows,checks,regimes,tests=[],[],[],[]
    for n in [180,300,312]:
        dates=DATES[:n]
        z=LOG[:n]
        forms=[('Log level',z,0,True),('Monthly difference',np.diff(z),1,False),
               ('Annual difference',z[12:]-z[:-12],12,False),
               ('Both differences',np.diff(z[12:]-z[:-12]),13,False)]
        for name,values,offset,trend in forms:
            adj=seasonal_adjust(values,dates[offset:])
            cuts,bic=segments(adj,trend)
            checks.append(dict(end=str(dates[-1].date()),series=name,breaks=len(cuts),
                dates=' '.join(dates[offset+c].strftime('%Y-%m') for c in cuts),
                **{f'BIC_{k}':v for k,v in enumerate(bic)}))
        cuts,rho,beta,var,innov=fit_trend(z)
        slopes=[beta[1],*beta[14::2]]
        for i,(a,b) in enumerate(zip([0,*cuts],[*cuts,n])):
            regimes.append(dict(end=str(dates[-1].date()),start=dates[a].strftime('%Y-%m'),
                stop=dates[b-1].strftime('%Y-%m'),annual_trend_pct=100*np.expm1(sum(slopes[:i+1])),
                level_shift_pct=0 if i==0 else 100*np.expm1(beta[13+2*(i-1)])))
        for k in [6,12]:
            statistic,b=za(seasonal_adjust(z,dates),k)
            tests.append(dict(end=str(dates[-1].date()),lags=k,statistic=statistic,date=dates[b].strftime('%Y-%m')))
    save('break_selection',checks)
    save('regimes',regimes)
    save('unit_root',tests)
    sensitivity=[]
    for length in [24,30,36]:
        for cap in [3,4]:
            cuts,vals=segments(seasonal_adjust(LOG,DATES),True,length,cap)
            sensitivity.append(dict(min_months=length,max_breaks=cap,selected=len(cuts),
                dates=' '.join(DATES[c].strftime('%Y-%m') for c in cuts)))
    save('break_sensitivity',sensitivity)
    start=[-.2,-.45,-.95]
    calstart=[-.2,-.45]
    diagnostics=[]
    for n in range(180,312):
        z=LOG[:n]
        s=fit_sarima(z,start)
        start=s[0]
        f=fit_trend(z)
        cal=calendar_fit(z,calstart)
        calstart=cal[0]
        if n in [180,300]:
            p12,p24=lb(cal[4],2)
            diagnostics.append(dict(end=DATES[n-1].strftime('%Y-%m'),model=MODELS[3],LB12=p12,
                LB24=p24,AR=cal[0][0],MA=cal[0][1],seasonal_MA=np.nan,innovation_variance=cal[3]))
            for name,innov,df in [(MODELS[1],s[3],3),(MODELS[2],f[4],1)]:
                p12,p24=lb(innov,df)
                diagnostics.append(dict(end=DATES[n-1].strftime('%Y-%m'),model=name,LB12=p12,LB24=p24,
                    AR=s[0][0] if df==3 else f[1],MA=s[0][1] if df==3 else np.nan,
                    seasonal_MA=s[0][2] if df==3 else np.nan,innovation_variance=s[2] if df==3 else f[3]))
        tasks=[('Rolling',1)]
        if n==300:
            tasks.append(('Fixed',12))
        for exercise,h in tasks:
            predictions=[naive(Y[:n],h),sarima_forecast(z,h,s),trend_forecast(z,h,f),calendar_forecast(z,h,cal)]
            for model,forecast in zip(MODELS,predictions):
                for i,(pred,lower,upper) in enumerate(forecast):
                    rows.append(dict(exercise=exercise,origin=DATES[n-1].strftime('%Y-%m'),
                        month=DATES[n+i].strftime('%Y-%m'),model=model,actual=Y[n+i],forecast=pred,
                        lower=lower,upper=upper,error=Y[n+i]-pred,
                        breaks=' '.join(DATES[j].strftime('%Y-%m') for j in f[0]) if model==MODELS[2] else ''))
        if (n-179)%24==0:
            print('Completed through',DATES[n].strftime('%Y-%m'),flush=True)
    fore=save('forecasts',rows)
    save('diagnostics',diagnostics)
    rolling=fore[fore.exercise=='Rolling'].copy()
    subsets={'2015–2025':rolling,'2025 updated':rolling[rolling.month>='2025'],
             '2025 fixed':fore[fore.exercise=='Fixed']}
    subsets.update({str(k):rolling[rolling.month.str.startswith(str(k))] for k in range(2015,2026)})
    metrics=[]
    for period,frame in subsets.items():
        for m in MODELS:
            a=frame[frame.model==m]
            e=a.error.to_numpy()
            metrics.append(dict(period=period,model=m,n=len(a),RMSE=np.sqrt(np.mean(e**2)),
                MAE=np.abs(e).mean(),bias=e.mean(),coverage=np.mean((a.lower<=a.actual)&(a.actual<=a.upper)),
                width=np.mean(a.upper-a.lower)))
    met=save('accuracy',metrics)
    err=rolling.pivot(index='month',columns='model',values='error')
    dmrows=[]
    for a,b in [(0,1),(0,2),(2,1),(0,3),(1,3)]:
        for lag in [4,0,12]:
            diff,st,p=dm(err[MODELS[a]].values,err[MODELS[b]].values,lag)
            dmrows.append(dict(first=MODELS[a],second=MODELS[b],bandwidth=lag,mean_loss_difference=diff,DM=st,p=p))
    save('dm_tests',dmrows)
    gain=err[MODELS[0]]**2-err[MODELS[1]]**2
    focus=err.loc['2025-01':]
    score=save('october_check',[dict(period=key,net_squared_error_gain=g.sum(),
         october_share_pct=100*g.loc['2025-10']/g.sum()) for key,g in
         [('2015–2025',gain),('2025',gain.loc['2025-01':])]])
    print(score.to_string(index=False))
    plots(rolling,fore,met)
    print(met[met.period.isin(list(subsets)[:3])].to_string(index=False))

def plots(rolling,fore,met):
    """Produce the figures used in the paper and dashboard."""
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    def finish(fig,name):
        """Save a compact paper figure and release its plotting resources."""
        fig.tight_layout()
        fig.savefig(OUT/(name+'.png'),dpi=175,bbox_inches='tight')
        plt.close(fig)
    f,ax=plt.subplots(figsize=(7.4,3.65))
    ax.plot(DATES,Y,color='#7894a7',lw=.9,label='Monthly permits')
    cuts,rho,beta,var,_=fit_trend(LOG)
    X=design(np.arange(len(Y)),cuts)
    seasonal_mean=beta[2:13].sum()/12
    X[:,2:13]=0
    for i,(lo,hi) in enumerate(zip([0,*cuts],[*cuts,len(Y)])):
        ax.plot(DATES[lo:hi],np.exp((X@beta)[lo:hi]+seasonal_mean),color=COLORS[2],lw=2.3,
                label='Fitted trend at average season' if i==0 else None)
        if lo: ax.axvline(DATES[lo],color='#555',ls=':',lw=.9)
    ax.set_ylabel('Housing units authorized')
    ax.legend(frameon=False)
    finish(f,'raw_trend')
    f,axs=plt.subplots(2,1,figsize=(7.4,4.1),sharex=True)
    for ax,values,title in [(axs[0],np.diff(LOG),'Monthly log difference'),
                            (axs[1],np.diff(LOG[12:]-LOG[:-12]),'Monthly + annual log difference')]:
        ax.plot(DATES[-len(values):],values,lw=.75,color=COLORS[1])
        ax.axhline(0,color='#666',lw=.6)
        ax.set_ylabel('Log change')
        ax.set_title(title,loc='left',fontsize=10)
    finish(f,'differences')
    f,ax=plt.subplots(figsize=(7.4,3.5))
    for m,c in zip(MODELS,COLORS):
        a=met[met.period.isin([str(y) for y in range(2015,2026)]) & (met.model==m)]
        ax.plot(a.period.astype(int),a.RMSE,color=c,marker='o',ms=4,label=m)
    ax.set_ylabel('RMSE (housing units)')
    ax.legend(frameon=False,fontsize=9)
    finish(f,'annual_errors')
    f,axes=plt.subplots(2,1,figsize=(7.4,5.2),sharex=True)
    for ax,ex in zip(axes,['Rolling','Fixed']):
        frame=fore[(fore.exercise==ex)&(fore.month>='2025')]
        actual=frame[frame.model==MODELS[0]]
        ax.plot(np.arange(12),actual.actual,color='black',lw=2,marker='o',ms=3,label='Actual')
        for m,c in zip(MODELS,COLORS):
            ax.plot(np.arange(12),frame[frame.model==m].forecast,color=c,ls='--',label=m)
        ax.set_title('Monthly updates' if ex=='Rolling' else 'All months forecast from December 2024',loc='left',fontsize=10)
        ax.set_ylabel('Housing units')
    axes[0].legend(frameon=False,ncol=3,fontsize=8)
    axes[1].set_xticks(np.arange(12),[d.strftime('%b') for d in DATES[-12:]])
    finish(f,'forecast_2025')

if __name__=='__main__':
    run()
