import sys, json, math, numpy as np, pickle
from pathlib import Path
from rosbags.highlevel import AnyReader
def yaw(q): return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
bag=sys.argv[1]; out=sys.argv[2]
scans=[];poses=[];status=[];last_map=None
with AnyReader([Path(bag)]) as r:
    for c,t,raw in r.messages():
        m=r.deserialize(raw,c.msgtype)
        if c.topic=='/scan': scans.append((t*1e-9,m.header.stamp.sec+1e-9*m.header.stamp.nanosec,m.angle_min,m.angle_increment,m.range_min,m.range_max,np.asarray(m.ranges,float)))
        elif c.topic=='/markov_loc/pose':
            p=m.pose.pose; cv=np.asarray(m.pose.covariance)
            poses.append((t*1e-9,p.position.x,p.position.y,yaw(p.orientation),math.sqrt(max((cv[0]+cv[7])/2,0))))
        elif c.topic=='/markov_loc/status': status.append((t*1e-9,json.loads(m.data)))
        elif c.topic=='/map': last_map=(m.info.width,m.info.height,m.info.resolution,m.info.origin.position.x,m.info.origin.position.y,np.asarray(m.data,np.int16))
pickle.dump(dict(scans=scans,poses=poses,status=status,map=last_map),open(out,'wb'))
print(len(scans),len(poses),len(status),last_map[:5])
