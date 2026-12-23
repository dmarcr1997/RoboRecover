import numpy as np
from .maze import xy


def locations(w):
    """Grid cells are tuples. Named zones are reportable but not pickable."""
    points = {cell: xy(cell,w) for cell in np.ndindex(5,5)}
    points['delivery'] = w['delivery']
    points.update({f'removal {i}': p for i,p in enumerate(w['removal'])})
    return points


def detect(rgb,points,w):
    r,g,b = rgb.astype(float).transpose(2,0,1)
    seen = []
    positions = locations(w)
    for kind,mask in [('target',(r>2*g)&(r>2*b)&(r>65)),
                      ('movable',(b>2*g)&(b>2*r)&(b>65))]:
        cloud = points[mask,:2]
        for cell,position in positions.items():
            if (np.abs(cloud-position).max(axis=1)<w['width']/2+.001).sum()>=4:
                seen.append((kind,cell))
    return tuple(seen)
