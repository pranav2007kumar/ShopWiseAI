"""Plot measured local diagnostics; never label them Amazon benchmark accuracy."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/extended-validation'

def main():
    report=json.loads((OUT/'stability_results.json').read_text())
    examples=report['examples']
    labels=[f"{i+1}. {r['aspect']}" for i,r in enumerate(examples)]
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    axes[0].barh(labels,[r['stability']['mean_top5_jaccard'] for r in examples],color='#316aae')
    axes[0].set_xlim(0,1);axes[0].set_xlabel('Mean top-five Jaccard overlap');axes[0].set_title('Which words does LIME highlight?')
    for i,r in enumerate(examples):
        values=[run['lime']['local_r_squared'] for run in r['runs']]
        axes[1].scatter(values,[i]*len(values),color='#157c70',s=28,alpha=.75)
    axes[1].set_yticks(range(len(labels)),labels);axes[1].set_xlim(0,1)
    axes[1].set_xlabel('Local surrogate R²');axes[1].set_title('How closely does LIME approximate the model?')
    for axis in axes:
        axis.invert_yaxis();axis.spines[['top','right']].set_visible(False);axis.grid(axis='x',alpha=.2);axis.set_axisbelow(True)
    fig.suptitle('ShopWiseAI: five-seed explanation comparison',fontweight='bold',fontsize=15)
    fig.text(.5,.025,'Eight ABSA examples · five LIME seeds each · 512 samples per seed · explanation consistency and fit, not accuracy',ha='center',fontsize=9,color='#52677f')
    fig.tight_layout(rect=[0,.07,1,.92]);fig.savefig(OUT/'LIME-stability.png',dpi=170,facecolor='white');plt.close(fig)
    probes=json.loads((OUT/'mixed_aspect_diagnostics.json').read_text())['examples']
    rows=[r for r in probes if r['aspect']=='case'][:3]
    fig,ax=plt.subplots(figsize=(10,5))
    x=range(3)
    for k,(label,color) in enumerate(zip(['negative','neutral','positive'],['#bd5263','#8596ac','#158774'])):
        ax.bar([i+(k-1)*.24 for i in x],[r['probabilities'][label] for r in rows],width=.24,label=label.title(),color=color)
    ax.set_xticks(list(x),['Praise for case alone','Praise + charger complaint','Complaint + case praise'])
    ax.set_ylim(0,1);ax.set_ylabel('Model class probability for case');ax.legend(frameon=False,ncol=3)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.set_title('A charger complaint changes the prediction for the praised case',fontweight='bold',pad=20)
    fig.text(.5,.025,'Authored sentence probes; expected case sentiment is positive in all three. Probabilities are not calibrated confidence.',ha='center',fontsize=9,color='#52677f')
    fig.tight_layout(rect=[0,.07,1,1]);fig.savefig(OUT/'Mixed-aspect-diagnostic.png',dpi=170,facecolor='white');plt.close(fig)
    print('Saved two diagnostic figures from actual experiment results.')

if __name__=='__main__':main()
