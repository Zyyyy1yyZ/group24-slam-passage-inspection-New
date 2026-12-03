import sys, math, numpy as np, csv, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
sys.path.insert(0,'.'); import coverage_collision as CC
tracks, states, worlds = np.load('out/_tracks.npy', allow_pickle=True)
rows={r['id']:r for r in csv.DictReader(open('out/coverage_collision_per_run.csv'))}
pick=[('F02','A'),('F12','B'),('F27','C')]
fig,axs=plt.subplots(1,3,figsize=(16,6.2),gridspec_kw=dict(width_ratios=[1,1,1.25]))
for ax,(tid,sc) in zip(axs,pick):
    W=worlds[sc]; st=states[tid]; x0,y0,res=W['x0'],W['y0'],W['res']
    img=np.ones(st.shape+(3,))
    img[st==-1]=(0.80,0.80,0.80); img[st==1]=(0.25,0.25,0.25)
    miss=W['ref']&(st!=0); img[miss]=(0.90,0.20,0.20)
    img[W['occ']]=img[W['occ']]*0.5+np.array([0.15,0.35,0.75])*0.5
    ext=(x0,x0+st.shape[1]*res,y0,y0+st.shape[0]*res)
    ax.imshow(img,origin='lower',extent=ext,interpolation='nearest')
    tr=np.array(tracks[tid]); ax.plot(tr[:,1],tr[:,2],color='#1f6f43',lw=0.8,alpha=0.8)
    k=int(np.argmin(tr[:,3])); t,x,y,d=tr[k]
    ax.plot(x,y,'o',ms=10,mfc='none',mec='#d9480f',mew=2)
    r=rows[tid]
    ax.set_title(f"Scene {sc} ({tid}, {r['strategy']}): coverage {float(r['ref_free'])*100:.2f} %\nmin footprint clearance {d*100:.1f} cm, contacts {r['contact_events']}",fontsize=10)
    jj,ii=np.nonzero(W['floor']|W['occ']&(W['sdf']>-0.5))
    fl=np.nonzero(W['floor']); ax.set_xlim(x0+fl[1].min()*res-0.4,x0+fl[1].max()*res+0.4); ax.set_ylim(y0+fl[0].min()*res-0.4,y0+fl[0].max()*res+0.4)
    ax.set_xlabel('world x [m]'); ax.set_ylabel('world y [m]'); ax.set_aspect('equal')
from matplotlib.lines import Line2D
h=[Rectangle((0,0),1,1,fc='white',ec='k',lw=0.5),Rectangle((0,0),1,1,fc=(0.25,0.25,0.25)),Rectangle((0,0),1,1,fc=(0.8,0.8,0.8)),
   Rectangle((0,0),1,1,fc=(0.2,0.3,0.48)),Rectangle((0,0),1,1,fc=(0.9,0.2,0.2)),Line2D([],[],color='#1f6f43'),Line2D([],[],marker='o',ls='',mfc='none',mec='#d9480f',mew=2,ms=9)]
fig.legend(h,['SLAM free','SLAM occupied','SLAM unknown','true obstacle (world file)','reference floor NOT mapped free','ground-truth path (test interval)','smallest clearance'],loc='lower center',ncol=7,fontsize=8.5,frameon=False)
plt.tight_layout(rect=(0,0.06,1,1)); plt.savefig('out/coverage_collision_examples.png',dpi=150)
