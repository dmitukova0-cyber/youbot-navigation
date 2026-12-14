#!/usr/bin/env python3
"""Офлайн-графики и сравнение повторных испытаний. ROS не требуется."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def read(root, name):
    path=root/(name+'.csv')
    if not path.exists(): return []
    with path.open() as f:
        out=[]
        for row in csv.DictReader(f):
            for k,v in row.items():
                try: row[k]=float(v) if v else None
                except ValueError: pass
            out.append(row)
        return out


def mean(values):
    values=[v for v in values if isinstance(v,(int,float)) and math.isfinite(v)]
    return statistics.mean(values) if values else None


def analyze(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    meta=json.loads((root/'metadata.json').read_text()); summary=json.loads((root/'summary.json').read_text())
    data=read(root,'data'); paths=read(root,'path'); obs=read(root,'obstacles'); scans=read(root,'scan_obstacles'); plans=read(root,'planning'); predictions=read(root,'predictions')
    skipped=[]
    def plot(name,title,xlabel,ylabel,series,equal=False):
        fig,ax=plt.subplots()
        populated=False
        for label,x,y,style in series:
            pairs=[(xx,yy) for xx,yy in zip(x,y) if isinstance(xx,(int,float)) and isinstance(yy,(int,float)) and math.isfinite(xx) and math.isfinite(yy)]
            if pairs:
                xs,ys=zip(*pairs); ax.plot(xs,ys,style,label=label); populated=True
        ax.set(title=title,xlabel=xlabel,ylabel=ylabel); ax.grid(True)
        if equal: ax.set_aspect('equal',adjustable='datalim')
        if populated: ax.legend()
        else: ax.text(.5,.5,'No available measurements',ha='center',transform=ax.transAxes); skipped.append(name)
        fig.tight_layout(); fig.savefig(root/name,dpi=160); plt.close(fig)
    def col(rows,k): return [r.get(k) for r in rows]
    route_series=[]
    for pid in sorted(set(col(paths,'plan_id'))):
        rows=[r for r in paths if r['plan_id']==pid]
        route_series.append(('Plan '+str(int(pid)),col(rows,'x'),col(rows,'y'),'--'))
    if (root/'map.json').exists():
        m=json.loads((root/'map.json').read_text()); q=m['origin']['q']
        yaw=math.atan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2))
        occupied=[]
        for index,value in enumerate(m['data']):
            if value<0 or value>=50:
                xx=(index % m['width']+.5)*m['resolution']; yy=(index//m['width']+.5)*m['resolution']
                occupied.append(dict(x=m['origin']['x']+math.cos(yaw)*xx-math.sin(yaw)*yy,y=m['origin']['y']+math.sin(yaw)*xx+math.cos(yaw)*yy))
        route_series.insert(0,('Map occupied/unknown',col(occupied,'x'),col(occupied,'y'),'.'))
    trajectory=[('Robot',col(data,'x'),col(data,'y'),'-'),('LiDAR returns',col(scans,'x'),col(scans,'y'),'.')]+route_series
    kalman=meta['algorithm']=='astar_kalman'
    plot('trajectory_kalman.png' if kalman else 'trajectory.png','Trajectory ('+meta.get('frame','unknown frame')+')','X [m]','Y [m]',trajectory,True)
    plot('trajectory_comparison.png','Planned and measured trajectory','X [m]','Y [m]',trajectory[:1]+route_series,True)
    for filename,title,key,unit in [('distance_to_goal.png','Distance to goal','distance_to_goal','Distance [m]'),('lidar_distance.png','Nearest valid LiDAR return','lidar_distance','Range [m]'),('path_error.png','Distance to planned polyline','path_error','Error [m]'),('distance_to_obstacle.png','Tracked object centre distance','dynamic_distance','Distance [m]')]:
        plot(filename,title,'Elapsed time [s]',unit,[(title,col(data,'elapsed'),col(data,key),'-')])
    # Линейные и угловые величины разнесены по панелям с собственными единицами.
    fig,axes=plt.subplots(3,1,sharex=True,figsize=(8,8))
    for ax,key,unit in zip(axes,['vx','vy','wz'],['vx [m/s]','vy [m/s]','wz [rad/s]']):
        for prefix,label in [('', 'Odometry'),('cmd_','Command')]:
            ax.plot(col(data,'elapsed'),col(data,prefix+key),label=label)
        ax.set_ylabel(unit); ax.grid(True); ax.legend()
    axes[0].set_title('Measured and commanded robot velocity'); axes[-1].set_xlabel('Elapsed time [s]'); fig.tight_layout()
    fig.savefig(root/('robot_velocity.png' if kalman else 'velocity.png'),dpi=160); plt.close(fig)
    plot('planning_time.png','A* computation time','Plan number','Time [s]',[('Planning',col(plans,'plan_id'),col(plans,'seconds'),'o-')])
    matched=[]
    if kalman:
        plot('obstacle_tracking.png','ROI object: measured and filtered positions','X [m]','Y [m]',[('Measurement',col(obs,'measured_x'),col(obs,'measured_y'),'.'),('Kalman',col(obs,'estimated_x'),col(obs,'estimated_y'),'-')],True)
        plot('obstacle_velocity.png','Estimated obstacle velocity','ROS time [s]','Velocity [m/s]',[('vx',col(obs,'time'),col(obs,'vx'),'-'),('vy',col(obs,'time'),col(obs,'vy'),'-')])
        # Сопоставляем только более поздние измерения того же ограниченного трека.
        # Допуск не заменяет достоверный ID: ограничения трекера остаются в отчёте.
        import bisect
        times=col(obs,'time')
        for p in predictions:
            if p['target_time']<=p['time']: continue
            idx=bisect.bisect_left(times,p['target_time'])
            candidates=[obs[i] for i in (idx-1,idx) if 0<=i<len(obs) and obs[i]['time']>p['time'] and obs[i]['track_id']==p['track_id']]
            if not candidates: continue
            m=min(candidates,key=lambda r:abs(r['time']-p['target_time']))
            if abs(m['time']-p['target_time'])>.05: continue
            matched.append(dict(issue_time=p['time'],target_time=p['target_time'],measurement_time=m['time'],horizon=p['target_time']-p['time'],predicted_x=p['x'],predicted_y=p['y'],measured_x=m['measured_x'],measured_y=m['measured_y'],error=math.hypot(p['x']-m['measured_x'],p['y']-m['measured_y'])))
        if matched:
            with (root/'prediction_matches.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(matched[0])); writer.writeheader(); writer.writerows(matched)
        plot('prediction_error.png','Prediction error (time match tolerance 0.05 s)','Horizon [s]','Position error [m]',[('Matched later measurement',col(matched,'horizon'),col(matched,'error'),'.')])
        plot('obstacle_prediction.png','Predicted and later measured coordinates','Target ROS time [s]','Coordinate [m]',[('Predicted X',col(matched,'target_time'),col(matched,'predicted_x'),'.'),('Later measured X',col(matched,'measurement_time'),col(matched,'measured_x'),'.'),('Predicted Y',col(matched,'target_time'),col(matched,'predicted_y'),'.'),('Later measured Y',col(matched,'measurement_time'),col(matched,'measured_y'),'.')])
    speeds=[math.hypot(r['vx'],r['vy']) for r in data if r.get('vx') is not None and r.get('vy') is not None]
    metrics=dict(time_to_goal=summary['duration'] if summary['success'] else None,actual_length=summary['actual_length'],planned_length=next((r['length'] for r in plans if r.get('length',0)>0),None),mean_speed=mean(speeds),mean_planning_time=mean(col(plans,'seconds')),replans=summary['replans'],min_obstacle_distance=summary['min_obstacle_distance'],mean_path_error=mean(col(data,'path_error')),emergency_stops=summary['emergency_stops'],success=int(summary['success']))
    (root/'analysis.json').write_text(json.dumps(dict(metrics=metrics,unavailable_plots=skipped,prediction_matches=len(matched)),indent=2))
    return meta,metrics


def demo(base):
    """Явно синтетические данные только для проверки анализа, не результаты испытаний."""
    import datetime
    for algorithm in ('astar','astar_kalman'):
        root=base/('DEMO_SYNTHETIC_'+algorithm); root.mkdir(parents=True,exist_ok=True)
        (root/'metadata.json').write_text(json.dumps(dict(algorithm=algorithm,scenario='synthetic_only',synthetic=True,execute=False,frame='DEMO')))
        (root/'summary.json').write_text(json.dumps(dict(duration=10.,success=True,actual_length=1.,replans=0,emergency_stops=0,min_obstacle_distance=1.)))
        def write(name,rows):
            with (root/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        write('data',[dict(time=i*.1,elapsed=i*.1,x=i*.01,y=0.,yaw=0.,vx=.1,vy=0.,wz=0.,cmd_vx=.1,cmd_vy=0.,cmd_wz=0.,distance_to_goal=1-i*.01,lidar_distance=1.,dynamic_distance=1.,path_error=0.,plan_id=1,status='SYNTHETIC') for i in range(101)])
        write('path',[dict(plan_id=1,time=0.,target_time=i*.1,x=i*.01,y=0.) for i in range(101)])
        write('planning',[dict(time=0.,plan_id=1,seconds=.01,length=1.)])
        write('obstacles',[dict(time=i*.1,track_id='demo',measured_x=2+i*.01,measured_y=1.,estimated_x=2+i*.01,estimated_y=1.,vx=.1,vy=0.) for i in range(101)])
        write('predictions',[dict(time=i*.1,target_time=i*.1+.5,track_id='demo',x=2+i*.01+.05,y=1.) for i in range(90)])
    return sorted(base.glob('DEMO_SYNTHETIC_*'))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('runs',nargs='*',type=Path); p.add_argument('--output',type=Path,default=Path('comparison')); p.add_argument('--demo',type=Path)
    a=p.parse_args(); roots=demo(a.demo) if a.demo else a.runs
    if not roots: p.error('provide result directories or --demo OUTPUT')
    rows=[]
    for root in roots:
        meta,metrics=analyze(root)
        # Не объединять dry-run, демонстрационные и физические испытания.
        group=(meta.get('scenario','unknown'),meta['algorithm'],bool(meta.get('synthetic')),bool(meta.get('execute')))
        rows.append((group,root,metrics))
    a.output.mkdir(parents=True,exist_ok=True)
    aggregates=[]
    for group in sorted(set(r[0] for r in rows)):
        runs=[r[2] for r in rows if r[0]==group]
        for key in runs[0]:
            vals=[r[key] for r in runs if r[key] is not None]
            aggregates.append(dict(scenario=group[0],algorithm=group[1],synthetic=group[2],execute=group[3],metric=key,n=len(vals),mean=mean(vals),std=statistics.stdev(vals) if len(vals)>1 else None,runs=len(runs),successful_runs=sum(r['success'] for r in runs)))
    with (a.output/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregates[0])); w.writeheader(); w.writerows(aggregates)
    import matplotlib.pyplot as plt
    for metric in rows[0][2]:
        fig,ax=plt.subplots(figsize=(10,5)); selected=[r for r in aggregates if r['metric']==metric and r['mean'] is not None]
        ax.bar(range(len(selected)),[r['mean'] for r in selected],yerr=[r['std'] or 0 for r in selected])
        ax.set_xticks(range(len(selected))); ax.set_xticklabels([r['scenario']+'\n'+r['algorithm']+'\nn='+str(r['n']) for r in selected],fontsize=8)
        unit={'time_to_goal':'s','actual_length':'m','planned_length':'m','mean_speed':'m/s','mean_planning_time':'s','min_obstacle_distance':'m','mean_path_error':'m'}.get(metric,'count / fraction')
        ax.set(title=metric,ylabel=unit); ax.grid(True,axis='y'); fig.tight_layout(); fig.savefig(a.output/(metric+'.png')); plt.close(fig)
    (a.output/'report.txt').write_text('Compare only matching scenarios and execution modes. Static vs dynamic scenarios do not establish superiority. Repeat physical runs with the same map, goal, speed, ROI and obstacle protocol. One run is insufficient; std is missing for n < 2. Time to goal includes successful runs only. Odometry is not independent ground truth. ROI tracker has no reliable identity across occlusions; prediction errors are conditional on a single continuous object. Blank values mean unavailable. Synthetic and dry-run groups are separate.\n')
    print(a.output)
if __name__=='__main__': main()
