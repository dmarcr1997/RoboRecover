import mujoco as mj
import numpy as np
from .maze import ik,xy


class Arm:
    def __init__(self,m,d,w,sync=None):
        self.m,self.d,self.w,self.sync = m,d,w,sync
        self.pose = np.array(w['views'][0])
        self.opening = .075

    def move(self,pose,opening=None):
        dest = np.array(pose)
        end = self.opening if opening is None else opening
        steps = int(max(.25,np.linalg.norm(dest-self.pose)/.09)/self.m.opt.timestep)
        for i in range(1,steps+81):
            t = min(i/steps,1.)
            s = t*t*(3-2*t)
            self.d.ctrl[:5] = ik(*(self.pose+s*(dest-self.pose)))
            self.d.ctrl[5] = self.opening+s*(end-self.opening)
            self.d.qfrc_applied[:6] = self.d.qfrc_bias[:6]
            mj.mj_step(self.m,self.d)
            if self.sync and i%10==0:
                self.sync()
        self.pose,self.opening = dest,end

    def viewpoint(self,index):
        self.move(self.w['views'][index])

    def approach(self,kind,cell):
        p = xy(cell,self.w)
        self.move([*p,self.w['lift']])
        self.move([*p,self.w['height'][kind]/2])

    def grasp(self):
        self.move(self.pose,-.007)

    def lift(self):
        self.move([*self.pose[:2],self.w['lift']])

    def relocate(self,kind,cell,destination):
        self.approach(kind,cell)
        self.grasp()
        self.lift()
        self.move([*destination,self.w['lift']])
        self.move([*destination,self.w['height'][kind]/2+.001])
        self.move(self.pose,.075)
        self.lift()

    def retrieve(self,cell):
        self.relocate('target',cell,self.w['delivery'])
