#!/usr/bin/env python3
"""Render the recorded Episode 30 (no simulator, GPU or model required).
Run from the VoLoAgent repository root. All scene imagery comes from saved observations.
The early section is sampled keyframe playback, not a continuous recording.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

P = argparse.ArgumentParser(description=__doc__)
P.add_argument('--episode', type=Path, default=Path('results/day30/hybrid_smoke/episode_30'))
P.add_argument('--out', type=Path, default=Path('results/demo_video/agentic_vla_demo.mp4'))
args = P.parse_args()
root, output = args.episode, args.out
output.parent.mkdir(parents=True, exist_ok=True)

# Episode-specific milestone values, checked against the recorded controller logs.
with (root/'trajectory.json').open() as f: log = json.load(f)
with (root/'hybrid_controller.json').open() as f: hybrid = json.load(f)
with (root/'oracle_controller.json').open() as f: controller = json.load(f)
with (root/'perturbation.json').open() as f: perturb = json.load(f)
with np.load(root/'recovery_segment.npz', allow_pickle=False) as d:
    steps = d['steps'].copy(); main = d['image'].copy(); wrist = d['wrist_image'].copy()
    pre = d['pre_predicates'].copy(); post = d['post_predicates'].copy()
assert int(perturb['step']) == 138 and perturb['valid']
assert list(perturb['before']) == [True, False] and list(perturb['after']) == [False, False]
switch = next(s for s in controller['switches'] if s['to'] == 'recovery')
assert int(switch['step']) == 232
assert np.array_equal(steps, np.arange(232, 437))
assert len(main) == len(wrist) == len(pre) == len(post) == len(steps)
assert pre[0].tolist() == [False, True] and post[-1].tolist() == [True, True]
assert post[-5:].all() and pre[:,1].all() and post[:,1].all()
assert log['summary']['task_success']

# Check the earlier supplied episode-30 timeline against the source log. Abort
# rather than silently annotating the wrong episode if either event is absent.
def walk(x):
    if isinstance(x, dict):
        yield x
        for v in x.values(): yield from walk(v)
    elif isinstance(x, list):
        for v in x: yield from walk(v)

def values(x):
    if isinstance(x, dict):
        for v in x.values(): yield from values(v)
    elif isinstance(x, list):
        for v in x: yield from values(v)
    else: yield x

diagnoses = hybrid['diagnosis_events']
print('Diagnosis events:', json.dumps(diagnoses, ensure_ascii=False))
print('Policy switch:', switch)
print('Perturbation:', perturb)
assert diagnoses, 'Missing diagnosis log'
# The request/result can be stored in either the hybrid or planner log.
logged = list(values([hybrid, controller]))
for event_step in (155, 212):
    if not any(str(v) == str(event_step) for v in logged):
        raise RuntimeError(f'Milestone {event_step} not found in controller logs; inspect printed events before rendering.')

# Use only logged image pairs. Do not synthesize missing intervening frames.
def png_pair(step, tag='regular'):
    ims = [cv2.imread(str(root/f'{step:04d}_{tag}_{cam}.png')) for cam in ('main','wrist')]
    if any(im is None for im in ims):
        raise FileNotFoundError(f'Missing image pair at {step} ({tag})')
    return ims

# Prefer actual logged anchor when identifiable; otherwise use a clearly
# labelled historical illustration, not a claimed exact VLM input.
anchor_step = None
for rec in walk(diagnoses):
    for key in ('anchor_step','anchor_obs_step','anchor_observation_step'):
        v = rec.get(key)
        if isinstance(v, int) and 0 <= v < 138 and (root/f'{v:04d}_regular_main.png').is_file():
            anchor_step = v
            break
    if anchor_step is not None: break
anchor_verified = anchor_step is not None
if anchor_step is None: anchor_step = 135
anchor = png_pair(anchor_step)
request = png_pair(155)

# Frame metadata, when available, is the only source for early GT overlays.
# Do not assume that a trajectory record's post-action state matches a PNG.
frame_gt = {}
for rec in walk(log['frames']):
    t, v = rec.get('step'), rec.get('predicates')
    if isinstance(t, int) and isinstance(v, list) and len(v) == 2 and all(isinstance(z, bool) for z in v):
        if t != 138:
            frame_gt[t] = v
print('Recorded early GT frame metadata:', sum(t < 232 for t in frame_gt))
for t in range(0,232,5): png_pair(t)
for tag in ('before_perturbation','after_perturbation'): png_pair(138,tag)
final_pair = png_pair(437,'final')

W,H,FPS = 1920,1080,20
BG=(22,18,15); PANEL=(39,33,28); PANEL2=(50,43,35)
WHITE=(242,242,240); MUTED=(171,171,164); ACCENT=(223,205,77)
GREEN=(133,225,136); RED=(104,112,249); AMBER=(89,195,251)
FONT=cv2.FONT_HERSHEY_SIMPLEX

def canvas(): return np.full((H,W,3),BG,np.uint8)
def rect(f,x,y,w,h,c): cv2.rectangle(f,(x,y),(x+w,y+h),c,-1)
def txt(f,s,x,y,scale=0.85,color=WHITE,thick=1,maxw=None):
    s=str(s)
    if maxw:
        while cv2.getTextSize(s,FONT,scale,thick)[0][0]>maxw and scale>0.35: scale-=0.035
    cv2.putText(f,s,(x,y),FONT,scale,color,thick,cv2.LINE_AA)
def lines(f,ls,x,y,scale=0.78,color=WHITE,dy=38,maxw=None):
    for i,s in enumerate(ls): txt(f,s,x,y+i*dy,scale,color,1,maxw)
def pic(f,im,x,y,w,h):
    a,b=im.shape[:2]; r=min(w/b,h/a); nw,nh=round(b*r),round(a*r)
    im=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_CUBIC if r>1 else cv2.INTER_AREA)
    f[y+(h-nh)//2:y+(h-nh)//2+nh,x+(w-nw)//2:x+(w-nw)//2+nw]=im

def head(f,section,sub):
    txt(f,'AGENTIC VLA',55,65,1.35,WHITE,2)
    txt(f,section,55,115,0.9,ACCENT,2)
    txt(f,sub,1865-cv2.getTextSize(sub,FONT,0.65,1)[0][0],68,0.65,MUTED)
    rect(f,55,142,1810,2,PANEL2)
def foot(f,msg):
    rect(f,55,1000,1810,2,PANEL2)
    txt(f,msg,55,1045,0.72,MUTED,1,1810)
def pill(f,s,x,y,color):
    w=cv2.getTextSize(s,FONT,0.76,2)[0][0]+32
    rect(f,x,y-32,w,49,PANEL2); txt(f,s,x+16,y,0.76,color,2)
def goal(f,name,val,y):
    txt(f,name,1300,y,0.76,MUTED,1,530)
    if val is None: label,col='NOT SHOWN',MUTED
    else: label,col=('SATISFIED',GREEN) if val else ('UNSATISFIED',RED)
    txt(f,label,1300,y+37,0.91,col,2)
def playback(pair,frame_step,section,status,notes,gt=None,recovery=False,final=False,caption=None):
    f=canvas(); head(f,section,'LIBERO-10 / recorded episode 30')
    txt(f,'MAIN CAMERA',55,196,0.78,MUTED,1); txt(f,'WRIST CAMERA',820,196,0.78,MUTED,1)
    pic(f,pair[0],55,220,715,715); pic(f,pair[1],820,220,405,405)
    txt(f,'TASK',820,680,0.78,ACCENT,2)
    lines(f,['Put the cream cheese box','and the butter in the basket.'],820,725,0.76,WHITE,40,405)
    txt(f,f'Observation step: {frame_step:03d}',820,835,0.78,WHITE,2,405)
    txt(f,'Dense recorded frames' if recovery else 'Sampled recorded keyframes',820,875,0.65,MUTED,1,405)
    rect(f,1260,180,605,755,PANEL)
    txt(f,'EXECUTION STATE',1300,235,0.78,ACCENT,2)
    txt(f,'Recovery VLA / pi0.5' if recovery else 'Base VLA / pi0.5',1300,285,0.92,GREEN,2,530)
    pill(f,status,1300,350,GREEN if final else AMBER if not recovery else ACCENT)
    txt(f,'SIMULATOR GOAL STATES',1300,425,0.70,MUTED,1)
    gt=gt if gt is not None else frame_gt.get(frame_step,(None,None))
    goal(f,'Cream cheese in basket',gt[0],470); goal(f,'Butter in basket',gt[1],565)
    txt(f,'CONTROLLER / EVENT LOG',1300,665,0.72,ACCENT,2)
    lines(f,notes,1300,710,0.76,WHITE,40,530)
    rect(f,55,955,1810,12,PANEL2); rect(f,55,955,int(1810*min(frame_step,437)/437),12,ACCENT)
    foot(f,caption or ('Recorded images; simulator predicates are not VLM predictions.' if recovery else 'Keyframe replay (one image pair per 5 steps); missing frames are not interpolated.'))
    return f

# Stream RGB-independent BGR frames to ffmpeg. CPU encoding; no GPU required.
tmp=output.with_name(output.stem+'.partial.mp4')
cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}', '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE); count=0

def emit(f,n):
    global count
    b=f.tobytes()
    for _ in range(n): proc.stdin.write(b)
    count+=n

def hold(f,sec): emit(f,round(sec*FPS))
def intro():
    f=canvas(); head(f,'01 / Project overview','Simulation prototype')
    txt(f,'Asynchronous monitoring',80,355,2.0,WHITE,3)
    txt(f,'State memory & recovery',80,470,2.0,WHITE,3)
    lines(f,['Qwen2.5-VL  /  pi0.5  /  VoLoAgent  /  LIBERO','A recorded closed-loop recovery case, with separate module evaluation.'],85,610,1.03,MUTED,58,1745)
    rect(f,85,800,1750,92,PANEL); txt(f,'Execute   >   Detect   >   Remember   >   Replan   >   Recover   >   Verify',115,858,1.0,ACCENT,2,1690)
    foot(f,'Simulation only. No real-robot deployment claimed.'); return f

def arch():
    f=canvas(); head(f,'02 / Fast-slow architecture','Hybrid controller')
    def box(x,y,w,h,title,body):
        rect(f,x,y,w,h,PANEL); txt(f,title,x+28,y+55,0.96,ACCENT,2,w-56); lines(f,body,x+28,y+106,0.82,WHITE,42,w-56)
    box(70,220,510,230,'FAST / pi0.5',['Action chunks','Robot control continues','Base / Recovery policies'])
    box(700,220,510,230,'SLOW / Qwen2.5-VL',['Historical + current images','Failure diagnosis','Asynchronous requests'])
    box(1330,220,520,230,'STATE MEMORY',['Fast observation buffer','Slow goal/event memory','Pending recovery'])
    box(700,600,510,235,'RECOVERY PLANNER',['Stage-aware preconditions','Reject stale diagnoses','Flush old action chunk'])
    for a,b in [((580,335),(695,335)),((1210,335),(1325,335)),((1590,450),(1590,535)),((1590,535),(955,535)),((955,535),(955,595)),((700,720),(325,720)),((325,720),(325,455))]:
        cv2.arrowedLine(f,a,b,ACCENT,3,cv2.LINE_AA,tipLength=0.10)
    foot(f,'Hybrid evaluation uses simulator-assisted staging / terminal verification; VLM drives failure diagnosis.'); return f

def comparison():
    f=canvas(); head(f,'05 / Temporal evidence','Request submitted at step 155')
    txt(f,f'Historical observation: step {anchor_step}',65,210,0.95,ACCENT,2)
    txt(f,'Current observation: step 155',1010,210,0.95,ACCENT,2)
    for x,pair in [(65,anchor),(1010,request)]:
        pic(f,pair[0],x,245,520,520); pic(f,pair[1],x+545,245,300,300)
        txt(f,'Main camera',x,800,0.72,MUTED); txt(f,'Wrist camera',x+545,585,0.72,MUTED)
    lines(f,['A previously completed relation is compared with the current scene.','The model request runs asynchronously; the VLA continues executing.'],65,875,0.91,WHITE,43,1780)
    foot(f,'Logged anchor step shown.' if anchor_verified else 'Historical comparison is illustrative; exact VLM anchor frame was not confirmed from the available event fields.')
    return f

def metrics():
    f=canvas(); head(f,'09 / Evaluation summary','Module results and independent rollouts')
    cards=[(65,215,'6,613','Multitask SFT samples','Demonstration + perturbation'),(980,215,'1,579','Recovery training frames','7 successful teacher segments'),(65,435,'30%  >  70%','Fixed dev snapshot recovery','Base 3/10 vs recovery 7/10'),(980,435,'10%  >  50%','Same-budget event detection','54 queries; simulator-assisted anchors'),(65,655,'33.3%  /  33.3%','Independent perturbed task success','Base vs hybrid; 15 trials each'),(980,655,'5/5  |  0 switches','Clean hybrid evaluation','Five normal rollouts')]
    for x,y,num,title,detail in cards:
        rect(f,x,y,865,195,PANEL); txt(f,num,x+24,y+65,1.50,ACCENT,3,810); txt(f,title,x+24,y+116,0.92,WHITE,2,810); txt(f,detail,x+24,y+159,0.75,MUTED,1,810)
    txt(f,'Module gains did not translate into an end-to-end success-rate gain.',65,925,0.87,AMBER,2,1790)
    foot(f,'Small evaluation sets; no claim of statistical significance or cross-task generalization.'); return f

try:
    hold(intro(),5); hold(arch(),9)
    # Each observed keyframe is held, not interpolated. Two video frames per
    # environment step in nominal playback; deliberate pauses for explanation.
    for t in range(0,138,5):
        emit(playback(png_pair(t),t,'03 / Initial task execution','BASE EXECUTION',['Original two-object task.','No recovery dispatch yet.']),10 if t<135 else 6)
    hold(playback(png_pair(138,'before_perturbation'),138,'04 / Controlled perturbation','BEFORE INTERVENTION',['Cream cheese was placed.','Butter is still pending.'],[True,False],caption='Recorded before-intervention image and simulator predicate.'),3)
    hold(playback(png_pair(138,'after_perturbation'),138,'04 / Controlled perturbation','AFTER INTERVENTION',['Cream cheese moved out.','Controlled simulator event.','Not a natural failure.'],[False,False],caption='Recorded after-intervention image; displacement injected by the experiment.'),4)
    for t in (140,145,150):
        emit(playback(png_pair(t),t,'04 / Controlled perturbation','BASE EXECUTION',['VLA continues the task.','No diagnosis accepted yet.']),10)
    hold(comparison(),7)
    for t in range(155,212,5):
        emit(playback(png_pair(t),t,'06 / Asynchronous monitoring','VLM REQUEST IN FLIGHT',['Request step: 155','Base VLA still executes.','No recovery switch yet.']),10 if t<210 else 4)
    # At result step 212 there is no frame. Use the nearest causal recorded
    # image (210) and explicitly distinguish observation vs event step.
    hold(playback(png_pair(210),210,'06 / Asynchronous monitoring','REGRESSION DETECTED',['Result accepted: step 212','57 environment steps later.','Pending recovery recorded.'],caption='Controller event at step 212; latest saved image shown is step 210.'),5)
    for t in range(215,232,5):
        emit(playback(png_pair(t),t,'07 / Stage-aware recovery','PENDING RECOVERY',['Previously completed goal lost.','Wait for butter placement.','Base VLA remains active.']),10 if t<230 else 4)
    p0=[cv2.cvtColor(main[0],cv2.COLOR_RGB2BGR),cv2.cvtColor(wrist[0],cv2.COLOR_RGB2BGR)]
    hold(playback(p0,232,'07 / Stage-aware recovery','POLICY SWITCH',['Butter placement confirmed.','Switch: Base > Recovery',f"Discarded actions: {switch.get('discarded_actions','see log')}"],pre[0],True),5)
    for i,t in enumerate(steps):
        pair=[cv2.cvtColor(main[i],cv2.COLOR_RGB2BGR),cv2.cvtColor(wrist[i],cv2.COLOR_RGB2BGR)]
        emit(playback(pair,int(t),'08 / Recovery and verification','RECOVERY ACTIVE',['Recovery LoRA executes.','Butter preserved throughout.','Terminal verification follows.'],pre[i],True),2)
    final=playback(final_pair,437,'08 / Recovery and verification','RECOVERY VERIFIED',['Both relations satisfied.','Stable for 5 steps.','Recorded task success.'],post[-1],True,True,caption='Actual saved final image at step 437; terminal predicates verified by the simulator.')
    hold(final,5)
    cv2.imwrite(str(output.parent/'demo_preview.png'),final)
    hold(metrics(),12)
    proc.stdin.close()
    if proc.wait()!=0: raise RuntimeError('ffmpeg encoding failed')
    tmp.replace(output)
except BaseException:
    if proc.stdin and not proc.stdin.closed: proc.stdin.close()
    proc.wait()
    if tmp.exists(): tmp.unlink()
    raise
print('PASS: Full recorded demo rendered')
print('Output:',output,'Frames:',count,'Duration:',round(count/FPS,2),'seconds')
