#!/usr/bin/env python3
"""Replay real Gazebo scans through Member 3's passage pipeline (map stage + LiDAR reassessment).

    python3 extract_bag.py BAG_DIR out.pkl
    M3=/path/to/Group24_Member3_Passage_Assessment \
    python3 run_replay.py out.pkl MAP_OUT_DIR OFFSET_X OFFSET_Y GROUND_TRUTH.csv [all]

OFFSET = map - world (Scene B: 2.0 0.0, Scene C: 4.0 3.0 for the 23 Nov runs).
'all' also tests candidates the pipeline dropped (seen only once).
For every scan 0.4-2.5 m from a passage (env DMIN/DMAX), the Markov pose + LiDAR offset and the
localisation status of that moment are passed to reassess_from_scan(); decisions are counted per door
against the ground truth.  Used on 26 Nov to find the v5.1 false-SAFE bug in width_from_scan_points().
"""
import sys, pickle, math, numpy as np, os
from PIL import Image
M3=os.environ.get('M3', os.path.expanduser('~/Group24_Member3_Passage_Assessment'))
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path[:0]=[os.path.dirname(os.path.dirname(HERE)),M3]
from passage_pipeline import assess_detected_passages
from markov_loc.grid_map import GridMap
from reinspection import reassess_from_scan
from viewpoint_selection import passage_boundaries
pk,folder,offx,offy=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4])
_L=open(sys.argv[5]).read().splitlines(); _h=_L[0].split(',')
gt=[dict(zip(_h,l.strip().split(','))) for l in _L[1:]]
for g_ in gt: g_['id']=g_.get('door_id',g_.get('passage_id'))
DMIN,DMAX=float(os.environ.get("DMIN",0.4)),float(os.environ.get("DMAX",2.5))
d=pickle.load(open(pk,'rb'))
W,H,res,ox,oy,data=d['map']; a=data.reshape(H,W)
img=np.full((H,W),205,np.uint8); img[a==0]=254; img[a>=65]=0
os.makedirs(folder,exist_ok=True); Image.fromarray(img[::-1]).save(folder+'/map.pgm')
open(folder+'/map.yaml','w').write(f"image: map.pgm\nresolution: {res}\norigin: [{ox}, {oy}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
grid=GridMap.from_occupancy_values(data,W,H,res,(ox,oy))
ps=assess_detected_passages(folder,'RELIABLE')
if len(sys.argv)>6:   # also test candidates the pipeline dropped (count==1)
    import passage_pipeline as pp
    from doorway_detector import load_map, detect_wall_openings, merge_candidates
    from passage_interface import assess_passage
    g_,r_,o_=load_map(folder)
    for k,cnd in enumerate(merge_candidates(detect_wall_openings(g_,r_,min_wall_length=6))):
        if cnd['count']<2:
            a_=assess_passage(f'X{k}',cnd['width_m'],r_,'RELIABLE',0.51)
            ps.append(dict(passage_type='wall_opening',orientation=cnd['orientation'],row=cnd['row'],col=cnd['col'],count=cnd['count'],**a_))
# match passages to ground truth
def gtmatch(p):
    jb=passage_boundaries(p,grid); c=(jb[0]+jb[1])/2; wx,wy=c[0]-offx,c[1]-offy
    best=min(gt,key=lambda g:math.hypot(float(g['world_x_m'])-wx, float(g['world_y_m'])-wy))
    return best,c
print('MAP STAGE')
rows=[]
for p in ps:
    g,c=gtmatch(p); true=float(g['clear_width_m']); cls=g['expected_class']
    print(f"  {p['doorway_id']} -> {g['id']} true {true:.2f} {cls:6s} map raw {p['measured_width_m']:.3f} est {p['estimated_width_m']:.3f} {p['decision']}")
    rows.append((p,g['id'],true,cls,c))
# LiDAR stage
poses=d['poses']; st=d['status']; pt=np.array([x[0] for x in poses]); stt=np.array([x[0] for x in st])
print('LIDAR STAGE (every scan within 0.4-2.5 m of a passage, using Markov pose + LiDAR offset -0.064)')
for p,name,true,cls,c in rows:
    cnt={}; widths=[]
    for (tw,ts,amin,ainc,rmin,rmax,rng) in d['scans']:
        i=np.searchsorted(pt,tw)-1
        if i<0 or tw-pt[i]>1.5: continue
        _,x,y,th,sxy=poses[i]
        dist=math.hypot(c[0]-x,c[1]-y)
        if not (DMIN<dist<DMAX): continue
        j=np.searchsorted(stt,tw)-1; s=st[j][1] if j>=0 else {}
        lp=(x-0.064*math.cos(th),y-0.064*math.sin(th),th)
        r=reassess_from_scan(p,grid,np.nan_to_num(rng,posinf=np.inf),amin,ainc,lp,s.get('status','RELIABLE'),
                             pose_sigma_xy=s.get('sigma_xy',sxy),slam_consistent=s.get('slam_consistent',True) is not False)
        dec=r['decision']; cnt[dec]=cnt.get(dec,0)+1
        if 'estimated_width_m' in r: widths.append(r['estimated_width_m'])
        pass
    wrong=cnt.get('CONFIRMED_SAFE',0) if cls=='unsafe' else cnt.get('CONFIRMED_UNSAFE',0)
    print(f"  {name} true {true:.2f} ({cls}): scans {sum(cnt.values())} {cnt}  wrong={wrong}  widths {np.round(np.percentile(widths,[0,50,100]),3) if widths else '-'}")
