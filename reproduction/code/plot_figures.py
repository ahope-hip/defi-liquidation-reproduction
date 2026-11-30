"""Rebuild all five vector figures using package-relative paths and TeX fonts."""
from pathlib import Path
import subprocess
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from model import PARAMETERS

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT.parent/'figures'
OUT.mkdir(exist_ok=True)


def dataset(number):
    path=ROOT/'data'/f'figure{number:02d}.npz'
    if not path.exists():
        raise FileNotFoundError(f'{path.name} is missing; run python code/generate_data.py first.')
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key] for key in data.files}

plt.rcParams.update({
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': 9.2,
    'axes.labelsize': 9.3,
    'axes.titlesize': 9.7,
    'xtick.labelsize': 8.6,
    'ytick.labelsize': 8.6,
    'legend.fontsize': 8.4,
    'axes.linewidth': .6,
    'xtick.major.width': .6,
    'ytick.major.width': .6,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'axes.unicode_minus': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 600,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.axisbelow': True,
    'legend.frameon': False,
    'lines.linewidth': 1.45,
    'figure.facecolor': 'white',
    'axes.labelcolor': '#233440',
    'text.color': '#233440',
    'xtick.color': '#34434e',
    'ytick.color': '#34434e',
    'axes.edgecolor': '#6b7780',
})

NAVY = '#194C70'
BLUE = '#277DA4'
TEAL = '#2A7F78'
RUST = '#B66A3C'
GREY = '#8B959B'
PALE = '#EAF0F3'
P = PARAMETERS['protocol']
X = PARAMETERS['experiment']
ACCOUNT = PARAMETERS['representative_account']
L, BETA, GAMMA, HC = P['liquidation_threshold'], P['liquidation_bonus'], P['low_cap'], P['health_cutoff']
G, K, CC, T, N = X['fixed_fee'], X['proportional_fee'], X['annual_carry_cost'], X['horizon_years'], X['candidate_steps']
D, V, CASH, U = ACCOUNT['debt'], ACCOUNT['collateral'], ACCOUNT['cash'], ACCOUNT['top_up']
UB = (CASH-G)/(1+K)
A = HC/L
ZMIN = (A-1)/(1-L)
EPSMAX = np.log(L*(V+U)/(HC*D))
PFAST = -np.expm1(-ACCOUNT['lambda_times_horizon'])
CMAP = LinearSegmentedColormap.from_list('paper_blue', ['#edf3f5', '#cbdfe8', '#8eb9ca', '#4c8daa', '#194c70'])


def axes_pair(height=3.0, right_colorbar=False):
    fig, axes = plt.subplots(1, 2, figsize=(6.38, height))
    fig.subplots_adjust(left=.085, right=.96 if not right_colorbar else .91,
                        bottom=.21, top=.86, wspace=.40)
    return fig, axes


def title(ax, letter, text):
    ax.set_title(f'({letter})  {text}', loc='left', pad=11)


def grid(ax, which='y'):
    ax.grid(axis=which, color='#DCE3E7', linewidth=.45)


def save(fig, stem):
    for ax in fig.axes:
        for label in ax.get_xticklabels()+ax.get_yticklabels():
            label.set_fontfamily('STIXGeneral')
    fig.savefig(OUT / f'{stem}.pdf', bbox_inches='tight', pad_inches=.035,
                metadata={'Title': stem, 'Author': '', 'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def duration(p):
    p = np.asarray(p, float)
    out = np.full_like(p, T)
    mid = (p > 0) & (p < 1)
    out[mid] = T/N*p[mid]/(-np.expm1(np.log1p(-p[mid])/N))
    out[p >= 1] = T/N
    return out


def cost(p, d=D, v=V, ub=UB, u=U):
    at = duration(p)
    rw = BETA*np.minimum(d, v/(1+BETA))
    rr = BETA*np.minimum(d-ub, v/(1+BETA))
    wait = CC*v*at + p*rw
    repay = CC*v*at + G+K*ub + p*rr
    add = G+K*u+p*BETA*GAMMA*d+CC*((v+u)*at+(v+u-(1+BETA)*GAMMA*d)*(T-at))
    pure = np.minimum(wait, repay)
    pure_ll = CC*v*at + np.minimum(p*np.minimum(v-d, rw), G+K*ub+p*np.minimum(v-d+ub, rr))
    rstar = np.minimum(d-ub, v/(1+BETA))
    coarse = p*BETA*(rstar-GAMMA*d)-(G+K*ub+CC*T*(v+ub))
    return pure, pure_ll, add, coarse


def bisect(fn, lo, hi):
    for _ in range(80):
        mid=(lo+hi)/2
        if fn(mid)>0: hi=mid
        else: lo=mid
    return (lo+hi)/2


def mechanism():
    fig, (ax, bx)=axes_pair(3.12)
    data=dataset(1)
    u,h_add,h_repay=data['u'],data['h_add'],data['h_repay']
    ax.fill_between([2000,2140], HC, 1, color='#DCEDE8', zorder=0)
    ax.fill_between([1810,2000], HC, 1, color='#F3ECE5', zorder=0)
    ax.axvline(2000, color=GREY, ls=(0,(4,3)), lw=.8)
    ax.axhline(HC, color=GREY, ls=(0,(4,3)), lw=.8)
    ax.plot(D-u,h_repay,color=RUST,label='Repayment',zorder=4)
    ax.plot(np.full_like(u,D),h_add,color=NAVY,label='Addition',zorder=4)
    ax.scatter([D],[L*V/D],s=23,c='#233440',zorder=5)
    ax.scatter([D,D-U],[L*(V+U)/D,L*V/(D-U)],s=28,
               facecolors=['white','white'],edgecolors=[NAVY,RUST],linewidths=1.3,zorder=6)
    ax.annotate('Initial account', (D,L*V/D), xytext=(-48,8), textcoords='offset points', fontsize=8.4)
    ax.text(2065,.990,'Low cap',ha='center',va='center',fontsize=8.5,color=TEAL)
    ax.text(1905,.990,'Debt test fails',ha='center',va='center',fontsize=8.0,color=RUST)
    ax.text(1840,.908,'High cap',fontsize=8.5,color=GREY)
    ax.set(xlim=(1810,2140),ylim=(.85,1.005),xlabel='Outstanding debt (USD)',ylabel='Health factor $H$')
    ax.set_xticks([1850,2000,2100]);ax.set_yticks([.86,.90,.95,1.00])
    ax.legend(loc='lower left',bbox_to_anchor=(.005,-.015),ncol=2,handlelength=2.1,columnspacing=1.4)
    title(ax,'a','Account paths and cap eligibility')

    cutoff_add=(HC-L*V/D)*D/L
    cutoff_repay=D-L*V/HC
    bx.axhline(HC,color=GREY,ls=(0,(4,3)),lw=.8)
    bx.axvspan(cutoff_add,UB,color='#DCEDE8',zorder=0)
    bx.axvline(D-2000,color=GREY,ls=(0,(2,3)),lw=.8)
    bx.axvline(cutoff_add,color=NAVY,ls=(0,(2,3)),lw=.8)
    bx.plot(u,h_add,color=NAVY)
    bx.plot(u,h_repay,color=RUST)
    bx.scatter([cutoff_repay,cutoff_add],[HC,HC],s=22,facecolor='white',edgecolor=[RUST,NAVY],zorder=5)
    bx.text(21,.988,r'Repayment debt test: $U\leq100$',fontsize=7.8)
    bx.text(22,.969,r'Addition low cap: $219.61<U\leq254.87$',fontsize=7.4,color=NAVY)
    bx.set(xlim=(0,265),ylim=(.85,1.005),xlabel='Intervention principal $U$ (USD)',ylabel='Health factor $H$')
    bx.set_xticks([0,100,200,250]);bx.set_yticks([.86,.90,.95,1.00])
    grid(bx)
    title(bx,'b','Reachability within the budget')
    save(fig,'fig01_branch_reachability')
    print('Figure 1 thresholds:',cutoff_repay,cutoff_add,UB)


def parameter_region():
    fig,(ax,bx)=axes_pair(3.28)
    fig.subplots_adjust(wspace=.47, bottom=.27)
    data=dataset(2)
    e,d,E,DD,inside,margin=[data[k] for k in ['e','d','E','DD','inside','margin']]
    masked=np.ma.masked_where(~inside,margin)
    im=ax.contourf(E,DD,masked,levels=np.linspace(0,9,37),cmap=CMAP,antialiased=False)
    im.set_edgecolor('face')
    im.set_linewidth(.12)
    contours=ax.contour(E,DD,masked,levels=[2,4,6,8],colors='white',linewidths=.6)
    ax.clabel(contours,fmt='%d',fontsize=7.6,inline=True)
    zz=1+e/100
    ax.plot(e,2000*np.maximum(1,1/zz),color=NAVY,lw=.9)
    ax.plot(e,2000*A/zz,color=NAVY,lw=.9)
    ax.plot([e[0],e[0]],[2000/zz[0],2000*A/zz[0]],color=NAVY,lw=.7,ls='--')
    ax.scatter([4],[2100],s=25,marker='D',edgecolors=RUST,facecolors='white',linewidths=1.1,zorder=7)
    ax.annotate('Example account', (4,2100),xytext=(9,11),textcoords='offset points',fontsize=8.1,color=RUST)
    ax.set(xlim=(-15.4,15),ylim=(1980,2720),xlabel='Initial equity ratio $e$ (%)',ylabel='Initial debt $D$ (USD)')
    ax.set_xticks([-15,-10,-5,0,5,10,15]);ax.set_yticks([2000,2200,2400,2600])
    title(ax,'a','Accounts and uniform value bounds')
    cax=fig.add_axes([.105,.092,.32,.032])
    cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[0,2,4,6,8])
    cb.set_label('Value lower bound (USD)',fontsize=8.3,labelpad=1)
    cb.ax.tick_params(labelsize=7.8,length=2);cb.outline.set_linewidth(.5)

    low=100*(A-zz);high=100*(1-L*zz)
    bx.fill_between(e,low,high,color='#C8DEDF')
    bx.plot(e,low,color=TEAL,lw=1.2,ls=(0,(4,2)))
    bx.plot(e,high,color=NAVY,lw=1.2,ls=(0,(4,2)))
    bx.scatter([4],[100*UB/D],s=25,marker='D',edgecolors=RUST,facecolors='white',linewidths=1.1,zorder=7)
    bx.annotate('$B=260$',(4,100*UB/D),xytext=(9,11),textcoords='offset points',fontsize=8.4,color=RUST)
    bx.set(xlim=(-15.4,15),ylim=(-.5,31),xlabel='Initial equity ratio $e$ (%)',ylabel=r'Affordable principal $\bar\xi$ (%)')
    bx.set_xticks([-15,-10,-5,0,5,10,15]);bx.set_yticks([0,5,10,15,20,25,30])
    grid(bx)
    bx.legend([Line2D([],[],color=NAVY,ls='--'),Line2D([],[],color=TEAL,ls='--')],
              ['$1-Lz$: health restoration bound','$h_c/L-z$: low-cap entry bound'],loc='upper right',fontsize=7.0,handlelength=1.3)
    title(bx,'b','Joint budget restrictions')
    save(fig,'fig02_account_budget_region')


def value_and_equity():
    fig,(ax,bx)=axes_pair(3.95)
    fig.subplots_adjust(bottom=.35,wspace=.43)
    data=dataset(3)
    e,d,uniform,inc,ll=[data[k] for k in ['e','d','uniform','inc','ll']]
    ax.plot(e,inc,color=NAVY,label='Exact repay-only benchmark')
    ax.plot(e,100*uniform/d,color=BLUE,ls=(0,(4,2)),lw=1.15,label='Uniform repay-only bound')
    ax.plot(e,ll,color=RUST,ls=(0,(5,1.8,1.2,1.8)),label='Limited-liability bound')
    ax.axhline(0,color=GREY,lw=.7)
    ax.axvline(0,color='#BCC7CC',lw=.65,ls=':')
    ax.set(xlim=(-15.4,15),ylim=(-.015,.60),xlabel='Initial equity ratio $e$ (%)',ylabel='Value lower bound (% of debt)')
    ax.set_xticks([-15,-10,-5,0,5,10,15]);ax.set_yticks([0,.1,.2,.3,.4,.5])
    ax.legend(loc='upper left',bbox_to_anchor=(0,-.30),fontsize=7.8,handlelength=1.9,labelspacing=.6)
    grid(ax)
    title(ax,'a','Rewards and borrower equity')

    ee,E,B,inside,sep,eq=[data[k] for k in ['ee','E','B','inside','sep','eq']]
    region=np.ma.masked_where(~inside,np.where(eq,0,np.where(sep>0,2,1)))
    cmap=ListedColormap(['#E9D7C4','#E8ECEF','#75AEB8'])
    bx.contourf(E,100*B,region,levels=[-.5,.5,1.5,2.5],cmap=cmap,antialiased=False)
    bx.contour(E,100*B,np.ma.masked_where(~inside,sep),levels=[0],colors=[NAVY],linewidths=.75)
    bx.contour(E,100*B,np.ma.masked_where(~inside,E/100-BETA*GAMMA*(1-B)),levels=[0],colors=[RUST],linewidths=.75)
    ze=1+ee/100
    bx.plot(ee,100*(A-ze),color=GREY,lw=.8,ls='--')
    bx.plot(ee,100*(1-L*ze),color=GREY,lw=.8,ls='--')
    bx.scatter([4],[100*UB/D],s=25,marker='D',edgecolors=RUST,facecolors='white',linewidths=1.1,zorder=7)
    bx.set(xlim=(0,14.9),ylim=(0,17.5),xlabel='Initial equity ratio $e$ (%)',ylabel=r'Affordable principal $\bar\xi$ (%)')
    bx.set_xticks([0,3,6,9,12,15]);bx.set_yticks([0,4,8,12,16])
    title(bx,'b','Limited-liability regions')
    handles=[Patch(fc=cmap(0),label='Equality: waiting is optimal'),Patch(fc=cmap(1),label='Unresolved by the conditions'),Patch(fc=cmap(2),label='Strictly positive addition value')]
    bx.legend(handles=handles,loc='upper left',bbox_to_anchor=(0,-.30),fontsize=7.8,handlelength=1.2,labelspacing=.6)
    save(fig,'fig03_value_equity')


def sensitivity():
    fig,(ax,bx)=axes_pair(3.15,right_colorbar=True)
    fig.subplots_adjust(wspace=.40)
    data=dataset(4)
    p,coarse,exact=[data[k] for k in ['p','coarse','exact']]
    p_exact=bisect(lambda p: float(cost(p)[0]-cost(p)[2]),0,.35)
    p_coarse=bisect(lambda p: float(cost(p)[3]),0,.35)
    ax.axvspan(p_exact,p_coarse,color='#F3E5D3',zorder=0)
    ax.axhline(0,color=GREY,lw=.7)
    ax.axvline(.125,color='#A0A9AE',lw=.7,ls=':')
    ax.plot(p,exact,color=NAVY,label='Exact repay-only benchmark')
    ax.plot(p,coarse,color=RUST,ls=(0,(4,2)),label='Conservative bound')
    ex125=float(cost(.125)[0]-cost(.125)[2]);co125=float(cost(.125)[3])
    ax.scatter([.125,.125],[ex125,co125],s=23,facecolor='white',edgecolor=[NAVY,RUST],zorder=5)
    ax.annotate('1.2602',(.125,ex125),xytext=(-31,9),textcoords='offset points',fontsize=8.1,color=NAVY)
    ax.annotate('$-0.5588$',(.125,co125),xytext=(7,-15),textcoords='offset points',fontsize=8.1,color=RUST)
    ax.scatter([p_exact,p_coarse],[0,0],s=14,color=[NAVY,RUST],zorder=4)
    ax.set(xlim=(0,.35),ylim=(-6,14),xlabel='Opportunity probability $P$',ylabel='Cost-gap lower bound (USD)')
    ax.set_xticks([0,.125,.25,.35]);ax.set_xticklabels(['0','1/8','0.25','0.35'])
    ax.set_yticks([-5,0,5,10]);grid(ax)
    ax.legend(loc='upper left',fontsize=8.1)
    title(ax,'a','Exact versus conservative bounds')

    b,X,F,threshold=[data[k] for k in ['b','X','F','threshold']]
    im=bx.contourf(X,F,threshold,levels=np.linspace(0,.6,31),cmap=CMAP,antialiased=False)
    im.set_edgecolor('face')
    im.set_linewidth(.12)
    cs=bx.contour(X,F,threshold,levels=[.1,.2,.3,.4,.5],colors=[NAVY],linewidths=.55)
    reference_b=.12
    reference_r=min(1-reference_b,V/D/(1+BETA))
    positions=[(12.,D*(level*BETA*(reference_r-GAMMA)-K*reference_b-CC*T*(V/D+reference_b))) for level in [.1,.2,.3,.4,.5]]
    bx.clabel(cs,fmt='%.1f',fontsize=7.4,inline=True,manual=positions)
    bx.scatter([100*UB/D],[G],s=25,marker='D',edgecolor=RUST,facecolor='white',lw=1.1,zorder=5)
    bx.annotate(f'$P_*={p_coarse:.4f}$',(100*UB/D,G),xytext=(8,9),textcoords='offset points',fontsize=8.2,color=RUST)
    bx.set(xlim=(100*b[0],100*b[-1]),ylim=(0,20),xlabel=r'Affordable principal $\bar\xi$ (%)',ylabel=r'Fixed fee $g_\circ$ (USD)')
    bx.set_xticks([10.5,11.5,12.5,13.5]);bx.set_yticks([0,5,10,15,20])
    title(bx,'b','Joint fee and budget threshold')
    cax=fig.add_axes([.932,.25,.015,.55]);cb=fig.colorbar(im,cax=cax,ticks=[0,.1,.2,.3,.4,.5,.6])
    cb.set_label('Required probability $P_*$',fontsize=8.3,labelpad=3)
    cb.ax.tick_params(labelsize=7.8,length=2);cb.outline.set_linewidth(.5)
    save(fig,'fig04_probability_fee')
    print('Figure 4 zero crossings:',p_exact,p_coarse)


def sigma_bound(eps,eta=.04):
    log=np.log(2/eta)
    return (np.sqrt(2*(log+eps))-np.sqrt(2*log))/np.sqrt(T)


def band_cost(sigma,eps):
    sigma=np.asarray(sigma,float)
    safe=np.maximum(sigma,1e-12)
    a=eps-safe**2*T/2
    delta=np.where(a>0,np.minimum(1,2*np.exp(-a*a/(2*safe**2*T))),1)
    re=np.minimum(D-UB,V*np.exp(-eps)/(1+BETA))
    low=(1-delta)*PFAST*BETA*re
    high=G+K*U+CC*(V+U)*T+BETA*D*(GAMMA*PFAST+(1-GAMMA*PFAST)*delta)
    return low,high,delta


def volatility():
    fig,(ax,bx)=axes_pair(3.16)
    data=dataset(5)
    eps,sb=[data[k] for k in ['eps','sigma_bound']]
    ax.axvspan(EPSMAX*100,1.52,color='#EDF0F2',zorder=0)
    ax.fill_between(100*eps,0,100*sb,color='#C4DDDF')
    ax.plot(100*eps,100*sb,color=NAVY)
    ax.axvline(EPSMAX*100,color=GREY,lw=.8,ls='--')
    ax.scatter([.25],[1.2],s=25,facecolor='white',edgecolor=RUST,lw=1.1,zorder=5)
    ax.annotate('Selected band',( .25,1.2),xytext=(10,-2),textcoords='offset points',fontsize=8.2,color=RUST)
    ax.scatter([100*EPSMAX],[100*sb[-1]],s=25,facecolor='white',edgecolor=NAVY,lw=1.1,zorder=5)
    ax.annotate('6.06%',(100*EPSMAX,100*sb[-1]),xytext=(-35,8),textcoords='offset points',fontsize=8.3,color=NAVY)
    ax.text(.44,2.1,'Positive uniform margin',color=TEAL,fontsize=8.5)
    ax.text(1.39,4,'Low cap\nnot\nretained',ha='center',va='center',fontsize=6.8,color=GREY)
    ax.set(xlim=(0,1.52),ylim=(0,8),xlabel=r'Log-price bandwidth $\varepsilon$ (%)',ylabel=r'Annual volatility $\sigma$ (%)')
    ax.set_xticks([0,.25,.75,1.256]);ax.set_xticklabels(['0','0.25','0.75','1.256'])
    ax.set_yticks([0,2,4,6,8]);grid(ax)
    title(ax,'a','Bandwidth and volatility')

    sig,low,high=[data[k] for k in ['sigma','lower','upper']]
    bx.fill_between(sig*100,high,low,where=low>high,color='#DFECEA',interpolate=True)
    bx.plot(sig*100,low,color=NAVY,label='Repay-only lower bound $L_R$')
    bx.plot(sig*100,high,color=RUST,label='Addition upper bound $U_A$')
    bx.axvline(1.2,color='#A0A9AE',lw=.7,ls=':')
    lv,hv,dv=band_cost(.012,.0025)
    bx.scatter([1.2,1.2],[lv,hv],s=21,facecolor='white',edgecolor=[NAVY,RUST],zorder=5)
    bx.annotate(f'{float(lv):.2f}',(1.2,lv),xytext=(8,7),textcoords='offset points',fontsize=8.2,color=NAVY)
    bx.annotate(f'{float(hv):.2f}',(1.2,hv),xytext=(8,-12),textcoords='offset points',fontsize=8.2,color=RUST)
    bx.set(xlim=(0,2),ylim=(45,99),xlabel=r'Annual volatility $\sigma$ (%)',ylabel='Expected cost bounds (USD)')
    bx.set_xticks([0,.6,1.2,1.8]);bx.set_yticks([50,60,70,80,90]);grid(bx)
    bx.legend(loc='lower left',bbox_to_anchor=(.015,.025),fontsize=7.8,handlelength=1.7)
    title(bx,'b','Cost bounds at fixed bandwidth')
    save(fig,'fig05_volatility_band')
    print('Figure 5:',EPSMAX,sigma_bound(EPSMAX),lv,hv,dv)


def verify_uniform_probability():
    cbar=G/2000+K*(1-L*ZMIN)+CC*T*(1+(1-L)*A)
    threshold=cbar/(BETA*(L*ZMIN-GAMMA))
    assert cbar<.002844
    assert .277*BETA*(L*ZMIN-GAMMA)-cbar>0
    print('Uniform bound:',cbar,'probability threshold:',threshold,
          'margin at P=.277:',.277*BETA*(L*ZMIN-GAMMA)-cbar)


if __name__=='__main__':
    verify_uniform_probability()
    mechanism()
    parameter_region()
    value_and_equity()
    sensitivity()
    volatility()
    print('Five vector PDF figures exported.')
