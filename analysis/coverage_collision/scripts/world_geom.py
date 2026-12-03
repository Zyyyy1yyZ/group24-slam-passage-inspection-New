"""Static obstacle boxes (2-D footprints) from the team's SDF/xacro worlds."""
import math, re, xml.etree.ElementTree as ET
import numpy as np

def _pose(el):
    p = el.find('pose') if el is not None else None
    if p is None or not (p.text or '').strip():
        return (0.0, 0.0, 0.0)
    v = [float(t) for t in p.text.split()]
    return (v[0], v[1], v[5] if len(v) >= 6 else 0.0)

def _compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])

def load_boxes(path):
    txt = open(path).read()
    txt = re.sub(r'<xacro:[^>]*?/>', '', txt)
    txt = re.sub(r'</?xacro:[^>]*>', '', txt)
    txt = re.sub(r'xmlns:xacro="[^"]*"', '', txt)
    root = ET.fromstring(txt)
    boxes, other = [], []
    for model in root.iter('model'):
        name = model.get('name')
        if name == 'ground_plane':
            continue
        mp = _pose(model)
        for link in model.findall('link'):
            lp = _compose(mp, _pose(link))
            for col in link.findall('collision'):
                cp = _compose(lp, _pose(col))
                g = col.find('geometry')
                box = g.find('box') if g is not None else None
                if box is not None:
                    sx, sy, sz = [float(t) for t in box.find('size').text.split()]
                    boxes.append(dict(model=name, x=cp[0], y=cp[1], yaw=cp[2], sx=sx, sy=sy))
                elif g is not None:
                    cyl = g.find('cylinder')
                    if cyl is not None:
                        boxes.append(dict(model=name, x=cp[0], y=cp[1], yaw=0.0, r=float(cyl.find('radius').text)))
                    else:
                        other.append((name, [c.tag for c in g]))
    return boxes, other

def rasterize(boxes, res=0.025, margin=0.5):
    """Occupancy raster in the world frame: True = inside an obstacle."""
    xs, ys = [], []
    for b in boxes:
        r = b.get('r') or 0.5 * math.hypot(b['sx'], b['sy'])
        xs += [b['x'] - r, b['x'] + r]; ys += [b['y'] - r, b['y'] + r]
    x0, x1, y0, y1 = min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin
    nx, ny = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * res, y0 + (np.arange(ny) + 0.5) * res)
    occ = np.zeros((ny, nx), bool)
    for b in boxes:
        if 'r' in b:
            occ |= np.hypot(X - b['x'], Y - b['y']) <= b['r']; continue
        c, s = math.cos(b['yaw']), math.sin(b['yaw'])
        u = (X - b['x']) * c + (Y - b['y']) * s
        v = -(X - b['x']) * s + (Y - b['y']) * c
        occ |= (np.abs(u) <= b['sx'] / 2) & (np.abs(v) <= b['sy'] / 2)
    return occ, (x0, y0), res
