"""Plot raw density and probability above a threshold from the Actions artifact."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sys import argv
path=Path(argv[1])
f=np.load(path/'density.npz')
labels=f['labels'].tolist()
e=f['eigenvalues']
x=f['evaluation_grid']
ink='#142c42'
plt.rcParams.update({'font.size':10.5,'text.color':ink,'axes.labelcolor':ink,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#99a9b8'})
fig,ax=plt.subplots(2,1,figsize=(10.7,8.3),sharex=True,gridspec_kw={'height_ratios':[1.35,1]})
fig.subplots_adjust(left=.103,right=.97,bottom=.134,top=.788,hspace=.27)
fig.text(.075,.934,'The starting exponent changes the fitted density',fontsize=19,weight='bold')
fig.text(.075,.887,'I-JEPA ViT-H/14    /    Block 31, MLP down    /    1,280 × 5,120    /    CDF-only Silverstein fit',fontsize=11)
bins=10**np.arange(-2.5,2.21,.1)
ax[0].stairs(np.histogram(e,bins)[0]/len(e)/.1,bins,color='#596777',lw=1.2,label='Observed',fill=True,alpha=.26)
ax[1].step(e,1-np.arange(1,len(e)+1)/len(e),where='post',color='#596777',lw=1.7)
for name,color,ls in [('1.5','#c74914','-'),('Slope-MP','#087964','-'),('MLE','#374ba6','--')]:
 i=labels.index('cdf_'+name)
 ax[0].plot(x,np.log(10)*x*f['density'][i],color=color,ls=ls,lw=1.65,label=name+' start')
 ax[1].plot(x,1-f['cdf'][i],color=color,ls=ls,lw=1.75)
ax[0].legend(loc='lower left',bbox_to_anchor=(-.01,1.137),ncol=4,frameon=False,fontsize=10.5)
ax[0].set_title('Fitted spectral density per log decade',weight='bold',loc='left',size=12)
ax[1].set_title('Fraction of eigenvalues above λ',weight='bold',loc='left',size=12)
ax[0].set_ylabel('λ ln(10) ρ(λ)')
ax[1].set_ylabel('Survival probability')
ax[1].set_xlabel('Eigenvalue λ of WWᵀ')
for a in ax:
 a.set_xscale('log');a.set_xlim(.002,9000)
 a.axvspan(e[-1],10000,color='#eeeeee',zorder=-3)
 a.axvline(e[-1],color='#777777',lw=1,ls=':')
 a.grid(axis='y',alpha=.19)
ax[0].set_ylim(bottom=0)
ax[1].set_yscale('log');ax[1].set_ylim(.0006,1.35)
ax[1].set_yticks([.001,.01,.1,1],['0.1%','1%','10%','100%'])
ax[1].text(e[-1]*1.3,.42,'Above observed\nmaximum (73.06)',size=10)
ax[1].annotate('≈4% beyond the data',xy=(e[-1],.0404),xytext=(.54,.004),
               arrowprops=dict(arrowstyle='->',color=ink),fontsize=10)
fig.text(.103,.04,'The empirical histogram uses 0.1-decade bins. Narrow tail peaks reflect the 40-point approximation to the Pareto component.',fontsize=9.6)
fig.savefig(path/'raw.png',dpi=180)
