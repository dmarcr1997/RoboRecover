import argparse
from datetime import datetime
from pathlib import Path
import time
from pit_scout.environment import Session

DEMO = ['view 0','move 2 1','view 0','retrieve 2 0','stop']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layout',default='screen')
    parser.add_argument('--scripted',action='store_true')
    parser.add_argument('--headless',action='store_true')
    args = parser.parse_args()
    path = Path('results')/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    s = Session(args.layout,path)
    viewer = None
    print(path,'| view 0/1/2, move X Y, retrieve X Y, wait, stop')
    try:
        if not args.headless:
            import glfw
            import mujoco as mj
            if not glfw.init():
                raise RuntimeError(f'GLFW initialization failed: {glfw.get_error()}')
            # MuJoCo's offscreen renderer leaves GLFW's global VISIBLE hint off.
            glfw.default_window_hints()
            glfw.window_hint(glfw.VISIBLE, glfw.TRUE)
            viewer = glfw.create_window(800,800,'SO-101 wrist camera',None,None)
            if not viewer:
                raise RuntimeError('Could not open wrist display')
            glfw.make_context_current(viewer)
            context = mj.MjrContext(s.m,mj.mjtFontScale.mjFONTSCALE_100)
            scene = mj.MjvScene(s.m,maxgeom=1000)
            options = mj.MjvOption()
            camera = mj.MjvCamera()
            camera.type = mj.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = s.m.camera('eye').id

            def sync():
                glfw.make_context_current(viewer)
                glfw.poll_events()
                width,height = glfw.get_framebuffer_size(viewer)
                side = min(width,height)
                rect = mj.MjrRect((width-side)//2,(height-side)//2,side,side)
                mj.mjv_updateScene(s.m,s.d,options,None,camera,mj.mjtCatBit.mjCAT_ALL,scene)
                mj.mjr_rectangle(mj.MjrRect(0,0,width,height),0,0,0,1)
                mj.mjr_render(rect,scene,context)
                glfw.swap_buffers(viewer)
                time.sleep(.016)
            s.arm.sync = sync
            sync()
            glfw.show_window(viewer)
            glfw.focus_window(viewer)
            if not glfw.get_window_attrib(viewer,glfw.VISIBLE):
                raise RuntimeError('Wrist camera window is hidden')
        def manual():
            if not viewer:
                yield from iter(lambda: input('> '),'')
                return
            # Keep Windows processing display events while waiting for input.
            from queue import Queue
            from threading import Thread
            queue = Queue()

            def read_command():
                try:
                    queue.put(input('> '))
                except EOFError:
                    queue.put('stop')

            while not s.stopped:
                Thread(target=read_command,daemon=True).start()
                while queue.empty():
                    if glfw.window_should_close(viewer):
                        return
                    sync()
                yield queue.get()

        commands = iter(DEMO) if args.scripted else manual()
        for cmd in commands:
            try:
                s.execute(cmd)
            except ValueError as e:
                if args.scripted:
                    raise
                print(e)
                continue
            print(cmd,s.seen,flush=True)
            if viewer:
                sync()
                if args.scripted and cmd.startswith('view'):
                    time.sleep(1.5)
            if s.stopped:
                break
        s.finish('ended without delivery')
        print(s.stats)
        if viewer and args.scripted:
            print('Demo complete. Close the wrist camera window to exit.',flush=True)
            while not glfw.window_should_close(viewer):
                sync()
                glfw.wait_events_timeout(.1)
    finally:
        if viewer:
            glfw.make_context_current(viewer)
            context.free()
            glfw.destroy_window(viewer)
        s.close()


if __name__=='__main__':
    main()
