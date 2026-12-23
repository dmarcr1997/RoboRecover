import numpy as np
from .maze import xy


def detect(rgb,points,w):
    r,g,b = rgb.astype(float).transpose(2,0,1)
    seen = []
    for kind,mask in [('target',(r>2*g)&(r>2*b)&(r>65)),
                      ('movable',(b>2*g)&(b>2*r)&(b>65))]:
        cloud = points[mask,:2]
        for cell in np.ndindex(5,5):
            if (np.abs(cloud-xy(cell,w)).max(axis=1)<w['width']/2+.001).sum()>=4:
                seen.append((kind,cell))
    return tuple(seen)
