#!/usr/bin/env python3
"""v5.3 check: re-run width_from_scan_points on Member 1's saved live frames (26 Nov 2026).

    python3 check_live_frames.py EVIDENCE_DIR PACKAGE_DIR [SIGMA_MODEL]

EVIDENCE_DIR: the 'evidence' folder of Group24_B_C_阶段成果_20261126 (view_*.json files with raw ranges
and Member 1's chosen jamb points).  Prints per frame: error vs the design width, sigma, allowance,
end-face check, decision, and whether the 2-sigma interval covers the design width.
"""
import json,sys,glob,math,numpy as np
sys.path.insert(0,sys.argv[2])
from markov_loc.measurement import width_from_scan_points, decide, DecisionPolicy, fuse, width_from_map
sm=float(sys.argv[3]) if len(sys.argv)>3 else None
T={'B1':.46,'B2':.56,'C1':.46,'C2':1.20,'C3':.90,'C4':.70,'C5':.56}
out=[]
for f in sorted(glob.glob(sys.argv[1]+'/**/view_*.json',recursive=True)):
    d=json.load(open(f)); door=d['doorway_id']
    for s in d['samples']:
        rng=np.asarray(s['ranges'],float); ang=s['angle_min']+np.arange(len(rng))*s['angle_increment']
        ok=np.isfinite(rng)&(rng>0.12)&(rng<3.5); pts=np.c_[rng*np.cos(ang),rng*np.sin(ang)][ok]
        a,b=np.array(s['jambs_laser'])
        kw={} if sm is None else {'sigma_model':sm}
        e=width_from_scan_points(a,b,sigma_range=.01,beam_step=abs(s['angle_increment']),scan_points=pts,**kw)
        dec,_=decide(e,DecisionPolicy(.51),loc_status='RELIABLE')
        t=T[door]; lo,hi=e.interval()
        out.append((door,round(math.hypot(*a),2),e.width-t,e.sigma,e.overestimate_max,e.end_face_seen,dec,lo<=t<=hi))
for o in out: print('%s r=%.2f err %+5.1fmm s %.1f ov %4.1f seen %s %s cover=%s'%(o[0],o[1],o[2]*1e3,o[3]*1e3,o[4]*1e3,o[5],o[6],o[7]))
wrong=sum((o[6]=='CONFIRMED_SAFE' and T[o[0]]<.51) or (o[6]=='CONFIRMED_UNSAFE' and T[o[0]]>=.51) for o in out)
import collections
print('n',len(out),'coverage %.2f'%np.mean([o[7] for o in out]),'wrong',wrong,collections.Counter(o[6] for o in out))
