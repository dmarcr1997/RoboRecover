import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORLD = json.loads((ROOT/'scenes/world.json').read_text())
LAYOUTS = json.loads((ROOT/'scenes/layouts.json').read_text())


def xy(cell, w):
    return np.array(w['origin']) + np.array(cell)*w['spacing']


def generate(seed, split):
    # Sample from validated, disjoint catalogs.
    names = sorted(k for k,v in LAYOUTS.items() if v['split'] == split)
    return str(np.random.default_rng(seed).choice(names))


def objects(layout):
    yield 'target', layout['target']
    for kind in ('movable','fixed'):
        for cell in layout[kind]:
            yield kind, cell


def ik(x,y,z):
    # Vertical tool, centre 95 mm beyond roll joint. Solve planar elbow triangle.
    yaw = np.arctan2(y,x-.0388353)
    r = np.hypot(y,x-.0388353)-.0303992
    h = z+.095+.0611-.1166
    u,v = np.hypot(.11257,.028), np.hypot(.1349,.0052)
    c = (r*r+h*h-u*u-v*v)/(2*u*v)
    if abs(c)>1:
        raise ValueError('outside reach')
    bend = np.arccos(c)
    angle = np.arctan2(h,r)-np.arctan2(u*np.sin(bend),v+u*c)
    shoulder = np.arctan2(.11257,.028)-angle-bend
    elbow = np.arctan2(.0052,.1349)-angle-shoulder
    return np.array([-yaw, shoulder, elbow, np.pi/2-shoulder-elbow,.04868-yaw])


def validate(layout,w,limits):
    cells = [tuple(c) for _,c in objects(layout)]
    if (len(layout['movable'])>2 or len(set(cells))!=len(cells)
            or any(len(c)!=2 or any(type(i)!=int or not 0<=i<5 for i in c) for c in cells)):
        raise ValueError('invalid occupancy')
    grid = [xy(c,w) for c in np.ndindex(5,5)]
    zones = [w['delivery'],*w['removal']]
    if (len(zones)!=3 or not .015<=w['width']<=.017 or
            not all(.023<=h<=.044 for h in w['height'].values()) or w['lift']<.054):
        raise ValueError('outside calibrated block or lift range')
    points = np.array(grid+zones)
    poses = list(w['views'])
    for i,p in enumerate(points):
        if any(np.linalg.norm(p-q)<.031 for q in points[:i]):
            raise ValueError('insufficient clearance')
        poses.extend([*p,z] for z in (.0115,w['lift']))
    for pose in poses:
        q = ik(*pose)
        if not np.all((limits[:,0]<=q)&(q<=limits[:,1])):
            raise ValueError(f'joint limit at {pose} {q}')


