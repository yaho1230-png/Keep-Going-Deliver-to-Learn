"""Replay logged states, not a second physics experiment. 2D smoke preview and 3D MuJoCo replay."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import math, numpy as np, cv2, imageio, json
from pathlib import Path
from v10 import scene,COMMANDS,MODES

def label(im,s,x,y,size=.55,color=(235,241,249)):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def scene_xml(sc):
    def box(pos,size,rgba,name=''):
        return f'<geom {f"name={chr(34)}{name}{chr(34)}" if name else ""} type="box" pos="{pos}" size="{size}" rgba="{rgba}" contype="0" conaffinity="0"/>'
    world=box('0 1 -.05','3.3 4 .05','.76 .80 .84 1')
    for x in np.arange(-3,3.1,.5):world+=box(f'{x} 1 .002','.007 4 .003','.58 .63 .68 1')
    for y in np.arange(-3,5.1,.5):world+=box(f'0 {y} .002','3.3 .007 .003','.58 .63 .68 1')
    for x,y,hw,hh in sc['boxes']:world+=box(f'{x} {y} .27',f'{hw} {hh} .27','.50 .36 .23 1')
    for s,(x,y,hw,hh) in sc['gates'].items():
        world+=box(f'{x} {y} .28',f'{hw} {hh} .28','.94 .38 .07 1',f'gate{s}')
        for k in range(sc['crowd'][s]):world+=box(f'{x-.35+.22*(k%4)} {y-.65} .008','.08 .12 .004','.24 .38 .89 1')
        for k in range(sc['work'][s]):world+=box(f'{x-.35+.22*(k%4)} {y+.65} .008','.08 .12 .004','.95 .66 .13 1')
    world+='<geom type="cylinder" pos="0 4 .012" size=".25 .009" rgba=".1 .66 .31 1" contype="0" conaffinity="0"/>'
    robot=box('0 0 .23','.18 .15 .13','.95 .97 1 1')+box('.18 0 .25','.012 .12 .05','.04 .09 .14 1')+box('0 0 .095','.19 .16 .04','.09 .14 .19 1')
    for x in (-.11,.11):
        for y in (-.15,.15):robot+=f'<geom type="cylinder" pos="{x} {y} .075" euler="90 0 0" size=".075 .027" rgba=".07 .08 .1 1" contype="0" conaffinity="0"/>'
    return f'<mujoco model="V10 replay"><compiler angle="degree"/><visual><global offwidth="640" offheight="360"/><quality shadowsize="1024"/></visual><worldbody><light pos="0 -2 8" dir="0 .3 -1" diffuse=".9 .9 .9"/>{world}<body name="robot" mocap="true" pos="0 -2 0">{robot}</body></worldbody></mujoco>'

def render(rows,out,three_d=True):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    specs=[(0,'command_comparison',lambda r:r['policy']=='Hybrid'),(4,'unseen_geometry_comparison',lambda r:r['command']==COMMANDS[-1]),(9,'dynamic_comparison',lambda r:r['command']==COMMANDS[-1])]
    for case,name,select in specs:
        rr=[r for r in rows if r['case']==case and select(r)]
        if len(rr)!=4:continue
        sc=scene(case);W,H=640,360
        if three_d:
            import mujoco as mj
            m=mj.MjModel.from_xml_string(scene_xml(sc));d=mj.MjData(m);renderer=mj.Renderer(m,height=H,width=W)
            gids=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,f'gate{s}') for s in range(2)];cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[0,1,0];cam.distance=10;cam.azimuth=155;cam.elevation=-67
        def draw2(s,trace):
            im=np.full((H,W,3),(230,235,241),np.uint8)
            def xy(x,y):return (int(320+x*37),int(185-(y-1)*37))
            for x,y,hw,hh in sc['boxes']:cv2.rectangle(im,xy(x-hw,y+hh),xy(x+hw,y-hh),(70,110,150),-1)
            for side,(x,y,hw,hh) in sc['gates'].items():
                if s[4+side]:cv2.rectangle(im,xy(x-hw,y+hh),xy(x+hw,y-hh),(15,105,245),-1)
                for k in range(sc['crowd'][side]):cv2.circle(im,xy(x-.35+.22*k,y-.65),4,(220,100,60),-1)
                for k in range(sc['work'][side]):cv2.circle(im,xy(x-.35+.22*k,y+.65),4,(20,180,230),-1)
            cv2.circle(im,xy(0,4),8,(80,170,40),-1)
            if len(trace)>1:cv2.polylines(im,[np.array([xy(x,y) for x,y in trace])],False,(165,100,30),2)
            cv2.circle(im,xy(*s[:2]),8,(60,50,30),-1);return im
        tag='3d' if three_d else '2d_smoke';path=out/f'{name}_{tag}.mp4';last=max(len(r['states']) for r in rr)-1
        try:
            with imageio.get_writer(str(path),fps=10,codec='libx264',pixelformat='yuv420p',macro_block_size=2,ffmpeg_log_level='error') as writer:
                for k in list(range(0,last+1,2))+[last]*15:
                    canvas=np.full((800,1280,3),(29,37,52),np.uint8)
                    label(canvas,f'KEEP GOING V10 | {name.replace("_"," ")} | {rr[0]["backend"]} | 2x replay',16,28,.8)
                    for j,r in enumerate(rr):
                        states=r['states'];idx=min(k,len(states)-1);s=states[idx];x,y,yaw,t,bl,br=s
                        if three_d:
                            d.mocap_pos[0]=[x,y,0];d.mocap_quat[0]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
                            for g,active in zip(gids,(bl,br)):m.geom_rgba[g,3]=active
                            mj.mj_forward(m,d);renderer.update_scene(d,camera=cam);im=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
                        else:im=draw2(s,states[:idx+1,:2])
                        cv2.rectangle(im,(0,0),(W,39),(29,37,52),-1);label(im,f'{r["policy"]} | {r["command"]}',10,26,.62)
                        cv2.rectangle(im,(0,H-55),(W,H),(29,37,52),-1)
                        ev=[e for e in r['events'] if e['t']<=t+.001];e=ev[-1] if ev else {};status=e.get('event','approach');src=e.get('source','');side=e.get('side');direction='' if side is None else ('LEFT' if side==0 else 'RIGHT')
                        if idx==len(states)-1:status='GOAL + instruction' if r['instruction_goal'] else 'GOAL / instruction mismatch' if r['goal'] else 'STOP / incomplete'
                        label(im,f't={t:.1f}s | {status} {src} {direction}',10,H-33,.52);label(im,f'crowd L/R {sc["crowd"]} | work L/R {sc["work"]}',10,H-12,.48)
                        yy=40+(j//2)*H;xx=(j%2)*W;canvas[yy:yy+H,xx:xx+W]=im
                    label(canvas,'Blue = crowd cost, yellow = construction cost, orange block = physical closure. Synthetic labels, not camera detection.',15,785,.57)
                    writer.append_data(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB))
            cv2.imwrite(str(out/f'{name}_{tag}.png'),canvas)
            print('Saved',path,flush=True)
        finally:
            if three_d:renderer.close()

def reload_rows(out):
    out=Path(out);rows=json.loads((out/'events.json').read_text());states=np.load(out/'states.npz')
    for r in rows:r['states']=states[f"case{r['case']}_{COMMANDS.index(r['command'])}_{r['policy']}"]
    return rows
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--2d',dest='twod',action='store_true');args=p.parse_args();render(reload_rows(args.out),args.out,not args.twod)
