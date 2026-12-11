#!/usr/bin/env python3
"""Add persistent displays to the existing fake MoveIt RViz config; no new RViz instance."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import yaml

BASE='/cascade/perception/'

def topic(path,reliability):
    return {'Value':path,'Depth':1,'History Policy':'Keep Last','Reliability Policy':reliability,'Durability Policy':'Volatile'}


def displays():
    def make(cls,name,path,reliability,**kwargs):
        return dict({'Class':'rviz_default_plugins/'+cls,'Name':name,'Enabled':True,'Value':True,'Topic':topic(path,reliability)},**kwargs)
    def cloud(name,path,color):
        return make('PointCloud2',name,path,'Best Effort',**{'Alpha':1.0,'Color':color,'Color Transformer':'FlatColor','Position Transformer':'XYZ','Style':'Points','Size (Pixels)':2,'Size (m)':0.003,'Decay Time':0.25,'Selectable':False,'Use Fixed Frame':True})
    return [make('MarkerArray','CASCADE Hands',BASE+'hands/markers','Reliable'),
            make('Image','CASCADE Depth',BASE+'obstacles/debug_image','Best Effort',**{'Normalize Range':True,'Median window':5}),
            cloud('CASCADE Foreground',BASE+'obstacles/foreground_cloud','255; 45; 45'),
            cloud('CASCADE Unclassified',BASE+'obstacles/unclassified_cloud','255; 180; 0')]


def update(config):
    manager=config['Visualization Manager']; items=manager['Displays']
    if not isinstance(items,list): raise ValueError('Invalid RViz display list')
    new=displays(); names={x['Name'] for x in new}; paths={x['Topic']['Value'] for x in new}
    def keep(x):
        if not isinstance(x,dict): return True
        tp=x.get('Topic',x.get('Image Topic',x.get('Marker Topic','')))
        if isinstance(tp,dict): tp=tp.get('Value','')
        return x.get('Name') not in names and tp not in paths
    manager['Displays']=[x for x in items if keep(x)]+new
    manager.setdefault('Global Options',{})['Fixed Frame']='panda_link0'
    return config


def write_config(path,config):
    backup=path.with_name(path.name+'.before_cascade_step3')
    if not backup.exists(): shutil.copy2(path,backup)
    fd,tmp=tempfile.mkstemp(prefix='.cascade_rviz_',dir=path.parent,text=True)
    try:
        with os.fdopen(fd,'w') as f: yaml.safe_dump(config,f,sort_keys=False,allow_unicode=True)
        os.chmod(tmp,path.stat().st_mode & 0o777)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    print(f'Updated {path}\nBackup: {backup}')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--workspace',type=Path,default=Path.home()/'cascade_ws'); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test:
        old={'Visualization Manager':{'Displays':[{'Class':'moveit_rviz_plugin/MotionPlanning','Name':'MotionPlanning'},{'Class':'rviz_default_plugins/Image','Name':'Image','Topic':{'Value':BASE+'obstacles/debug_image'}}],'Global Options':{'Fixed Frame':'world'}},'Window Geometry':{'Width':800}}
        new=update(copy.deepcopy(old)); assert len(new['Visualization Manager']['Displays'])==5
        assert update(copy.deepcopy(new))==new and new['Window Geometry']==old['Window Geometry']
        assert yaml.safe_load(yaml.safe_dump(new))==new
        print('PASS: preserves MoveIt, removes duplicate topic, idempotent, YAML round-trip'); return
    # The running fake launch uses the installed share/rviz/moveit.rviz (observed in logs).
    share=Path(subprocess.check_output(['ros2','pkg','prefix','--share','franka_moveit_config'],text=True).strip())
    installed=share/'rviz'/'moveit.rviz'
    candidates=list((a.workspace/'src').glob('**/franka_moveit_config/rviz/moveit.rviz'))
    if len(candidates)!=1: raise SystemExit(f'Expected exactly one source moveit.rviz, found {candidates}')
    if not installed.is_file(): raise SystemExit(f'Installed RViz config not found: {installed}')
    paths=list(dict.fromkeys([candidates[0].resolve(),installed.resolve()]))
    configs=[update(yaml.safe_load(path.read_text())) for path in paths]
    for path,config in zip(paths,configs): write_config(path,config)
    print('Restart existing fake perception launch to load saved displays. No rebuild required.')

if __name__=='__main__': main()
