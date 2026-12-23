import mujoco as mj
import numpy as np


def capture(renderer,data,fovy):
    renderer.update_scene(data,camera='eye')
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    depth = renderer.render()
    renderer.disable_depth_rendering()
    n = len(rgb)
    y,x = np.indices(depth.shape)
    f = n/2/np.tan(np.radians(fovy/2))
    rays = np.stack([(x+.5-n/2)/f,(n/2-y-.5)/f,-np.ones_like(x)],axis=-1)
    # Calibrated camera extrinsics from robot forward kinematics only.
    points = data.cam_xpos[0]+(rays*depth[...,None])@data.cam_xmat[0].reshape(3,3).T
    return rgb,depth,points
