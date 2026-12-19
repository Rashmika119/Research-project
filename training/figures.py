"""Build PNG and vector PDF figures exclusively from the requested run."""
import statistics as stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from training.experiment_io import write_json
from training.reports import write_csv

COLORS = {'E0':'#1864ab','E2':'#d75c13'}
METRICS = ['MRR','Hits@1','Hits@3','Hits@10']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.titlelocation':'left',
                     'axes.labelcolor':'#304357','text.color':'#19324c','pdf.fonttype':42})


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ('png','pdf'):
        fig.savefig(folder/f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def architecture(ax, model):
    ax.axis('off')
    ax.set(xlim=(0,10),ylim=(0,12))
    color = COLORS[model]
    def box(x,y,s):
        ax.text(x,y,s,ha='center',va='center',fontsize=10,
                bbox=dict(boxstyle='round,pad=.45',fc='#f8fafc',ec=color,lw=1.3))
    def arrow(x,y,u,v):
        ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',color='#4b647b',lw=1.4))
    ax.text(.25,11.5,model+'   /   '+('Structural baseline' if model=='E0' else 'Residual refinement'),
            weight='bold',fontsize=15,color=color)
    box(3,10.4,'Entity embeddings')
    arrow(3,10,3,9.55)
    box(3,9,'L1 + ReLU + dropout\nRGAT L2  ->  H')
    if model=='E2':
        box(7.6,10.4,'Descriptions')
        arrow(7.6,10,7.6,9.6)
        box(7.6,9,'Frozen RoBERTa\nCached masked mean')
        arrow(7.6,8.45,7.6,8)
        box(7.6,7.45,'Projection 768 to 32\nEntity TE / Relation TR')
        arrow(3,8.4,3,7.85)
        box(3,7.45,'U = H + TE')
        arrow(6,7.45,4.25,7.45)
        arrow(3,7.05,3,6.35)
        box(3,5.8,'Reuse L1 and L2\nV = G(U)')
        arrow(3,5.2,3,4.65)
        ax.plot([1.8,.55,.55],[7.45,7.45,4.25],color=color)
        arrow(.55,4.25,1.95,4.25)
        box(3,4.25,'E = U + V')
        arrow(7.6,6.85,7.6,4.7)
        box(7.6,4.25,'Relations R + TR')
    else:
        arrow(3,8.4,3,4.7)
        box(3,4.25,'E = H')
        box(7.6,4.25,'Relations R')
    arrow(3,3.85,4.6,2.9)
    arrow(7.6,3.85,5.8,2.9)
    box(5.2,2.5,'ComplEx scores')
    arrow(5.2,2.1,5.2,1.5)
    box(5.2,1.1,'Mean logistic loss')


def architectures(folder):
    for model in COLORS:
        fig,ax=plt.subplots(figsize=(6,8))
        architecture(ax,model)
        save(fig,folder,'architecture_'+model)
    fig,axes=plt.subplots(1,2,figsize=(12,8))
    for ax,m in zip(axes,COLORS):
        architecture(ax,m)
    save(fig,folder,'architecture_comparison')


def curve(ax, history, metric, label, color):
    rows=[(h['epoch'], h.get(metric,h.get('validation',{}).get(metric))) for h in history]
    rows=[(x,y) for x,y in rows if y is not None]
    if rows:
        x,y=zip(*rows)
        ax.plot(x,y,label=label,color=color,lw=1.6)
    ax.set_xlabel('Epoch')
    ax.grid(axis='y',alpha=.2)


def individual(path,name,r):
    for title,metrics in [('training_loss',['loss']),('validation',METRICS),
                          ('gpu_memory',['allocated GiB','reserved GiB'])]:
        fig,ax=plt.subplots(figsize=(8,4))
        history=[dict(h, **{'allocated GiB':(h['peak_gpu_memory_bytes'] or 0)/2**30,
                            'reserved GiB':(h['peak_gpu_reserved_bytes'] or 0)/2**30}) for h in r['history']]
        for k,c in zip(metrics,[COLORS[name],'#00857c','#8752b8','#966813']):
            curve(ax,history,k,k,c)
        ax.set_title(name+'   /   '+title.replace('_',' ').title())
        ax.legend()
        save(fig,path/'figures',title)


def measured(r,split):
    a=r['architecture_diagnostics']
    return {**{k:r[split][k] for k in METRICS},'Loss':r['history'][-1]['loss'],
            'Best epoch':r['best_epoch'],'Hours':r['duration_seconds']/3600,
            'Seconds per epoch':stats.mean(h['epoch_seconds'] for h in r['history']),
            'Allocated GiB':(r['peak_gpu_memory_bytes'] or 0)/2**30,
            'Reserved GiB':(r['peak_gpu_reserved_bytes'] or 0)/2**30,
            **{k:a[k+'_parameters'] for k in ('trainable','frozen','total')}}


def comparison(root,runs,seeds):
    folder=root/'figures'
    architectures(folder)
    def finish(name,draw):
        fig,ax=plt.subplots(figsize=(8,4.5))
        draw(ax)
        save(fig,folder,name)

    def lines(ax,k):
        for m,c in COLORS.items():
            for seed in seeds:
                curve(ax,runs[m,seed]['history'],k,f'{m} / {seed}',c)
        ax.set_title('Training loss' if k=='loss' else 'Validation '+k)
        ax.legend()
    for key,file in zip(['loss']+METRICS,['training_loss','validation_mrr','hits_at_1','hits_at_3','hits_at_10']):
        finish(file,lambda ax:lines(ax,key))

    convergence=[]
    for (m,seed),r in runs.items():
        for t in (.10,.15,.18,.20):
            first=next((h['epoch'] for h in r['history'] if h.get('validation',{}).get('MRR',-1)>=t),None)
            convergence.append(dict(model=m,seed=seed,threshold=t,epoch=first))
    write_csv(root/'convergence.csv',convergence)
    def thresholds(ax):
        ax.axis('off')
        ax.set_title('First validation epoch reaching MRR threshold')
        rows=[[m,seed]+[row['epoch'] or 'Unreached' for row in convergence
                        if (row['model'],row['seed'])==(m,seed)] for m,seed in runs]
        ax.table(cellText=rows,colLabels=['Model','Seed','0.10','0.15','0.18','0.20'],
                 loc='center',cellLoc='center').scale(1,1.6)
    finish('convergence',thresholds)
    md=['# E0 and E2 comparison',f'Paired seeds {seeds}. Checkpoints selected by validation MRR.',
        'Changes use E0 as denominator. Missing percentages indicate a zero denominator.',
        'Runtime includes setup inside the training worker and evaluation. Memory is peak PyTorch GPU memory.']
    for split in ['validation']+(['test'] if all(r['test'] is not None for r in runs.values()) else []):
        prefix='' if split=='validation' else 'test_'
        values={pair:measured(r,split) for pair,r in runs.items()}
        rows=[]
        paired=[]
        for k in next(iter(values.values())):
            a,b=[[values[m,s][k] for s in seeds] for m in COLORS]
            x,y=stats.mean(a),stats.mean(b)
            delta=[v-u for u,v in zip(a,b)]
            sd=lambda z:stats.stdev(z) if len(z)>1 else None
            rows.append(dict(metric=k,E0=x,E2=y,E0_sd=sd(a),E2_sd=sd(b),difference=y-x,
                             paired_sd=sd(delta),change_pct=100*(y-x)/x if x else None))
            paired.extend(dict(metric=k,seed=s,E0=u,E2=v,difference=v-u) for s,u,v in zip(seeds,a,b))
        summary={r['metric']:r for r in rows}
        write_json(root/(prefix+'metrics_comparison.json'),rows)
        write_csv(root/(prefix+'metrics_comparison.csv'),rows)
        write_csv(root/(prefix+'paired.csv'),paired)
        write_csv(root/(prefix+'relative_improvement.csv'),rows[:4])
        if not prefix:
            write_csv(root/'computational_cost.csv',rows[6:])
        md.extend(['','## '+split.title(),'','|Metric|E0|E2|E2 minus E0|Change|','|---|---:|---:|---:|---:|'])
        for row in rows:
            pct='n/a' if row['change_pct'] is None else f"{row['change_pct']:+.2f}%"
            md.append('|{metric}|{E0:.6g}|{E2:.6g}|{difference:+.6g}|'.format(**row)+pct+'|')

        def bars(ax,keys,title):
            for m,offset in zip(COLORS,(-.2,.2)):
                ax.bar([i+offset for i in range(len(keys))],[summary[k][m] for k in keys],.38,
                       color=COLORS[m],label=m,yerr=[summary[k][m+'_sd'] or 0 for k in keys])
            ax.set_xticks(range(len(keys)),keys)
            ax.set_title(title)
            ax.legend()
        def changes(ax):
            for k in METRICS:
                v=summary[k]['change_pct']
                if v is not None:
                    ax.bar(k,v,color=COLORS['E2'] if v>=0 else COLORS['E0'])
            ax.axhline(0,color='#253c54',lw=.8)
            ax.set_title(split.title()+' change from E0 (%)')
        finish(prefix+'final_metrics',lambda ax:bars(ax,METRICS,split.title()+' at selected checkpoints'))
        finish(prefix+'relative_improvement',changes)
        if not prefix:
            charts=[('runtime',['Hours'],'Wall time (hours)'),
                    ('gpu_memory',['Allocated GiB','Reserved GiB'],'Peak GPU memory'),
                    ('parameter_counts',['trainable','frozen','total'],'Parameter counts')]
            for file,keys,title in charts:
                finish(file,lambda ax:bars(ax,keys,title))
            fig,axes=plt.subplots(4,2,figsize=(14,16),layout='constrained')
            for ax,k in zip(axes.flat,['loss','MRR','Hits@10']):
                lines(ax,k)
            bars(axes.flat[3],METRICS,'Validation scores')
            for ax,(_,keys,title) in zip(axes.flat[4:7],charts):
                bars(ax,keys,title)
            changes(axes.flat[7])
            save(fig,folder,'dashboard')
    (root/'research_report.md').write_text('\n'.join(md)+'\n',encoding='utf8')
