#!/usr/bin/env python3
"""Analyze recorded runs. Missing truth stays missing; future targets are time aligned."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def read(root,name):
    path=root/(name+'.csv')
    if not path.exists(): return []
    with path.open() as stream: return list(csv.DictReader(stream))


def column(rows,key):
    return np.array([float(r[key]) if r.get(key) not in (None,'') else np.nan for r in rows])


def truth_at(truth,t,max_gap=.2):
    """Interpolate only bracketed observations; never extrapolate future ground truth."""
    times=column(truth,'time'); i=np.searchsorted(times,t)
    if i<len(times) and abs(times[i]-t)<1e-6: return float(truth[i]['x']),float(truth[i]['y'])
    if i==0 or i==len(times) or times[i]-times[i-1]>max_gap: return None
    f=(t-times[i-1])/(times[i]-times[i-1])
    return tuple(float(truth[i-1][k])*(1-f)+float(truth[i][k])*f for k in ('x','y'))


def analyze(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    robot=read(root,'robot'); plans=read(root,'planning'); tracking=read(root,'tracking'); truth=read(root,'truth'); predictions=read(root,'predictions'); paths=read(root,'path')
    meta=json.loads((root/'metadata.json').read_text()); summary=json.loads((root/'summary.json').read_text())
    out=root/'plots'; out.mkdir(exist_ok=True)
    def save(name):
        plt.grid(True); plt.legend(); plt.tight_layout(); plt.savefig(out/(name+'.png')); plt.close()
    if robot:
        plt.figure(); plt.plot(column(robot,'x'),column(robot,'y'),label='robot actual',zorder=10,linewidth=1.8)
        for pid in sorted(set(r['plan_id'] for r in paths),key=int):
            rows=[r for r in paths if r['plan_id']==pid]
            plt.plot(column(rows,'x'),column(rows,'y'),alpha=.3,linewidth=.8,label='plan '+pid if int(pid)<=2 else None)
        mapping=json.loads((root/'map.json').read_text()); obstacle=mapping['obstacle']
        if obstacle:
            from matplotlib.patches import Rectangle
            x,y,sx,sy=obstacle; plt.gca().add_patch(Rectangle((x-sx/2,y-sy/2),sx,sy,color='gray',label='known obstacle'))
        if truth: plt.plot(column(truth,'x'),column(truth,'y'),label='object truth')
        plt.axis('equal'); plt.xlabel('x (m)'); plt.ylabel('y (m)'); save('map_trajectories')
        for key in ['distance_to_goal','path_error','dynamic_distance','truth_distance']:
            if np.isfinite(column(robot,key)).any():
                plt.figure(); plt.plot(column(robot,'elapsed'),column(robot,key),label=key); plt.xlabel('time (s)'); plt.ylabel('m'); save(key)
        plt.figure(); plt.plot(column(robot,'elapsed'),np.hypot(column(robot,'vx'),column(robot,'vy')),label='actual speed'); plt.plot(column(robot,'elapsed'),np.hypot(column(robot,'cmd_vx'),column(robot,'cmd_vy')),label='command speed'); plt.ylabel('m/s'); plt.xlabel('time (s)'); save('robot_speed')
    if robot and paths and meta['number']==3:
        fig,axes=plt.subplots(2,1,sharex=True)
        epoch=float(robot[0]['time'])
        for axis,key in zip(axes,('x','y')):
            for pid in sorted(set(r['plan_id'] for r in paths),key=int):
                rows=[r for r in paths if r['plan_id']==pid]
                axis.plot(column(rows,'target_time')-epoch,column(rows,key),alpha=.2,color='orange',label='timed plans' if int(pid)==1 else None)
            axis.plot(column(robot,'time')-epoch,column(robot,key),label='actual robot',color='blue',zorder=10)
            axis.set_ylabel(key+' (m)'); axis.grid(True); axis.legend()
        axes[-1].set_xlabel('time from first robot sample (s)')
        fig.tight_layout(); fig.savefig(out/'timed_robot_path.png'); plt.close(fig)
    if plans:
        plt.figure(); plt.plot(column(plans,'time'),column(plans,'seconds'),'o-',label='planning seconds'); save('planning_time')
        plt.figure(); plt.step(column(plans,'time'),column(plans,'plan_id')-1,label='replans'); save('replans')
    metrics=dict(summary,experiment=meta['number'],mode=meta['mode'],no_prediction=meta['no_prediction'],run=str(root),scenario=dict(start=meta['start'],goal=meta['goal'],obstacle=meta['obstacle'] if meta['number']==1 else None,seed=meta['seed'],object_speed=meta['object_speed']))
    metrics['mean_planning_seconds']=float(np.mean(column(plans,'seconds'))) if plans else None
    metrics['planned_length']=float(plans[0]['length']) if plans else None
    errors=column(robot,'path_error')
    metrics['following_rmse']=float(np.sqrt(np.nanmean(errors**2))) if np.isfinite(errors).any() else None
    if tracking:
        for k in ('x','y'):
            plt.figure(); plt.plot(column(tracking,'time'),column(tracking,'measured_'+k),'.',label='synthetic measurement' if meta['synthetic_measurements'] else 'measurement'); plt.plot(column(tracking,'time'),column(tracking,'estimated_'+k),label='Kalman estimate')
            if truth: plt.plot(column(truth,'time'),column(truth,k),label='truth')
            plt.ylabel(k+' (m)'); save('object_'+k)
        plt.figure(); plt.plot(column(tracking,'measured_x'),column(tracking,'measured_y'),'.',label='measurements'); plt.plot(column(tracking,'estimated_x'),column(tracking,'estimated_y'),label='Kalman')
        if truth: plt.plot(column(truth,'x'),column(truth,'y'),label='truth')
        plt.axis('equal'); save('kalman_trajectory')
        plt.figure(); plt.plot(column(tracking,'time'),column(tracking,'vx'),label='vx'); plt.plot(column(tracking,'time'),column(tracking,'vy'),label='vy'); plt.ylabel('m/s'); save('object_velocity')
        plt.figure(); plt.plot(column(tracking,'time'),column(tracking,'seconds'),label='filter update seconds'); save('filter_time')
        plt.figure(); plt.plot(column(tracking,'time'),column(tracking,'frequency'),label='measurement Hz'); save('measurement_rate')
        paired=[]; measured=[]; filtering=[]
        for row in tracking:
            gt=truth_at(truth,float(row['time']))
            if gt is not None:
                ex,ey=float(row['estimated_x'])-gt[0],float(row['estimated_y'])-gt[1]
                mx,my=float(row['measured_x'])-gt[0],float(row['measured_y'])-gt[1]
                paired.append([ex,ey]); measured.append([mx,my])
                filtering.append(dict(time=float(row['time']),error_x=ex,error_y=ey,measurement_error_x=mx,measurement_error_y=my))
        if filtering:
            with (root/'filtering_errors.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(filtering[0])); writer.writeheader(); writer.writerows(filtering)
            plt.figure(); plt.plot([r['time'] for r in filtering],[math_hypot(r['error_x'],r['error_y']) for r in filtering],label='filter error'); plt.ylabel('m'); save('filter_error')
        metrics['measurement_rmse_xy']=np.sqrt(np.mean(np.array(measured)**2,axis=0)).tolist() if measured else None
        metrics['filter_rmse_xy']=np.sqrt(np.mean(np.array(paired)**2,axis=0)).tolist() if paired else None
    future=[]
    for row in predictions:
        gt=truth_at(truth,float(row['target_time']))
        if gt is not None:
            ex,ey=float(row['x'])-gt[0],float(row['y'])-gt[1]
            future.append(dict(time=float(row['time']),target_time=float(row['target_time']),horizon=float(row['horizon']),error_x=ex,error_y=ey,error=math_hypot(ex,ey)))
    metrics['prediction_rmse_by_horizon']={}
    if future:
        with (root/'prediction_errors.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(future[0])); w.writeheader(); w.writerows(future)
        for h in sorted(set(r['horizon'] for r in future)):
            rows=[r for r in future if r['horizon']==h]
            metrics['prediction_rmse_by_horizon'][str(h)]=dict(rmse=float(np.sqrt(np.mean([r['error']**2 for r in rows]))),count=len(rows))
        plt.figure(); plt.plot([float(h) for h in metrics['prediction_rmse_by_horizon']],[v['rmse'] for v in metrics['prediction_rmse_by_horizon'].values()],'o-',label='future-time RMSE'); plt.xlabel('horizon (s)'); plt.ylabel('m'); save('prediction_rmse')
        plt.figure()
        for h in sorted(set(r['horizon'] for r in future)):
            rows=[r for r in future if r['horizon']==h]; plt.plot([r['time'] for r in rows],[r['error'] for r in rows],label=str(h)+' s')
        save('prediction_error')
        plt.figure(); plt.plot(column(truth,'x'),column(truth,'y'),label='future truth')
        rows=[r for r in predictions if float(r['horizon'])==1.]
        plt.plot(column(rows,'x'),column(rows,'y'),label='1 s predictions'); plt.axis('equal'); save('predicted_trajectory')
    if metrics.get('filter_rmse_xy') is not None:
        plt.figure(); plt.bar(['x','y'],metrics['filter_rmse_xy'],label='filter RMSE (m)'); save('filter_rmse')
    (root/'analysis.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    return metrics


def math_hypot(x,y): return float(np.hypot(x,y))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('runs',nargs='+',type=Path); p.add_argument('--output',type=Path,default=Path('experiment_comparison')); a=p.parse_args()
    metrics=[analyze(root) for root in a.runs]; a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'comparison.json').write_text(json.dumps(dict(runs=metrics,note='Different scientific tasks: descriptive metrics only. For controlled prediction comparison use experiment 3 with identical parameters and --no-prediction baseline. Missing truth is not zero error.'),indent=2,allow_nan=False))
    import matplotlib.pyplot as plt
    for key in ['actual_length','time_to_goal','following_rmse','mean_planning_seconds','replans','min_dynamic_distance']:
        rows=[(i,m[key]) for i,m in enumerate(metrics) if m.get(key) is not None]
        if rows:
            plt.figure(); plt.bar([str(i+1) for i,v in rows],[v for i,v in rows]); plt.xlabel('run index (see comparison.json)'); plt.ylabel(key); plt.tight_layout(); plt.savefig(a.output/(key+'.png')); plt.close()
    print(a.output)

if __name__=='__main__': main()
