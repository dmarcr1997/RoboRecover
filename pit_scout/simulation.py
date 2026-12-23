import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from .maze import ROOT, WORLD, LAYOUTS, objects, xy, validate, ik

COLORS = dict(target='1 .025 .025 1',movable='.025 .13 1 1',fixed='.3 .32 .34 1')


def vec(values):
    return ' '.join(map(str,values))


def build(name,w=WORLD):
    root = ET.parse(ROOT/'assets/so101_new_calib_camera.xml').getroot()
    root.find('compiler').set('meshdir',(ROOT/'assets/assets').as_posix())
    world = root.find('worldbody')
    # Replace mesh collision with small rubber finger boxes.
    for geom in world.iter('geom'):
        geom.attrib.update(contype='0',conaffinity='0')
    grip = world.find(".//body[@name='gripper']")
    jaw = grip.find("body[@name='moving_jaw_so101_v1']")
    for body,pos,size,label in [(grip,'-.0099 0 -.095','.002 .007 .008','left'),
                                (jaw,'-.0103 -.0716 .0188','.002 .008 .007','right')]:
        ET.SubElement(body,'geom',name=label,type='box',pos=pos,size=size,
                      friction='2 .01 .001',solref='.005 1',rgba='.1 .1 .1 1',
                      contype='2',conaffinity='1',mass='.001')
    cam = w['camera']
    module = grip.find(".//body[@name='wrist_camera']")
    # The front lens rim is at +26.3 mm along the module's local Z.
    ET.SubElement(module,'camera',name='eye',pos=vec(cam['lens']),
                  fovy=str(cam['fovy']),xyaxes='1 0 0 0 -1 0')
    ET.SubElement(world,'light',pos='0 0 1',dir='0 0 -1',castshadow='false')
    ET.SubElement(world,'geom',type='plane',size='.45 .4 .01',rgba='.55 .58 .6 1')
    for c in np.ndindex(5,5):
        half = w['spacing']*.48
        ET.SubElement(world,'site',type='box',pos=vec([*xy(c,w),0]),
                      size=vec([half,half,.0002]),rgba='.35 .42 .46 1')
    for i,pt in enumerate([w['delivery'],*w['removal']]):
        ET.SubElement(world,'site',type='box',pos=vec([*pt,0]),size='.018 .018 .0003',
                      rgba='.2 .8 .4 .7' if not i else '.9 .6 .1 .7')
    layout = LAYOUTS[name]
    for i,(kind,cell) in enumerate(objects(layout)):
        h = w['height'][kind]/2
        body = ET.SubElement(world,'body',name=f'b{i}',pos=vec([*xy(cell,w),h]))
        if kind!='fixed':
            ET.SubElement(body,'freejoint')
        ET.SubElement(body,'geom',name=f'box{i}',type='box',size=vec([w['width']/2]*2+[h]),
                      mass='.012',rgba=COLORS[kind],solref='.005 1')
    ET.SubElement(ET.SubElement(root,'visual'),'quality',offsamples='0')
    model = mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    validate(layout,w,model.jnt_range[:5])
    data = mj.MjData(model)
    validate_sightline(model,data,layout,w)
    data.qpos[:5] = ik(*w['views'][0])
    data.qpos[5] = .075
    data.ctrl[:] = data.qpos[:6]
    mj.mj_forward(model,data)
    return model,data


def validate_sightline(model,data,layout,w):
    """Offline check using the assembled lens frame, ignoring removable blocks."""
    target = np.r_[xy(layout['target'],w),w['height']['target']]
    for pose in w['views']:
        data.qpos[:5] = ik(*pose)
        mj.mj_forward(model,data)
        eye = data.cam_xpos[0]
        ray = target-eye
        x,y,z = ray @ data.cam_xmat[0].reshape(3,3)
        if max(abs(x),abs(y)) >= -z*np.tan(np.radians(w['camera']['fovy']/2)):
            continue
        line = eye + np.linspace(0,1,201)[:,None]*ray
        if not any(np.any((np.abs(line[:,:2]-xy(c,w)).max(axis=1)<w['width']/2)
                          & (line[:,2]<w['height']['fixed'])) for c in layout['fixed']):
            return
    raise ValueError('target outside view or screened by fixed blocks')
