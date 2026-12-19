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


def truth_at(truth,t,max_gap=.2, *, times=None):
    """Interpolate only bracketed observations; never extrapolate future ground truth."""
    if times is None: times=column(truth,'time')
    i=np.searchsorted(times,t)
    if i<len(times) and abs(times[i]-t)<1e-6: return float(truth[i]['x']),float(truth[i]['y'])
    if i==0 or i==len(times) or times[i]-times[i-1]>max_gap: return None
    f=(t-times[i-1])/(times[i]-times[i-1])
    return tuple(float(truth[i-1][k])*(1-f)+float(truth[i][k])*f for k in ('x','y'))


def prediction_errors(predictions, truth):
    '''Сопоставляет прогноз только с истиной в момент target_time.'''
    future = []
    times = column(truth, 'time')
    for row in predictions:
        gt = truth_at(truth, float(row['target_time']), times=times)
        if gt is not None:
            ex, ey = float(row['x'])-gt[0], float(row['y'])-gt[1]
            future.append(dict(time=float(row['time']), target_time=float(row['target_time']),
                               horizon=float(row['horizon']), error_x=ex, error_y=ey,
                               error=math_hypot(ex, ey)))
    return future


def prediction_metrics(predictions, errors):
    '''Считает евклидовы RMSE и MAE. Пустые горизонты сохраняются как null.'''
    horizons = sorted({float(row['horizon']) for row in predictions})
    groups = {h: [] for h in horizons}
    for row in errors:
        groups[row['horizon']].append(row['error'])
    return {
        str(h): dict(count=len(values), rmse=float(np.sqrt(np.mean(np.square(values)))) if values else None,
                     mae=float(np.mean(values)) if values else None)
        for h, values in groups.items()
    }


def save_plot(figure,folder,name):
    figure.tight_layout()
    figure.savefig(folder/(name+'.png'),dpi=300)
    figure.savefig(folder/(name+'.svg'))



def analyze(root, destination=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    robot=read(root,'robot'); plans=read(root,'planning'); tracking=read(root,'tracking'); truth=read(root,'truth'); predictions=read(root,'predictions'); paths=read(root,'path')
    meta=json.loads((root/'metadata.json').read_text()); summary=json.loads((root/'summary.json').read_text())
    destination = destination or root
    destination.mkdir(parents=True, exist_ok=True)
    out=destination/'plots'; out.mkdir(exist_ok=True)
    timing=read(root,'prediction_timing')
    def save(name):
        plt.grid(True)
        if plt.gca().get_legend_handles_labels()[0]:
            plt.legend()
        save_plot(plt.gcf(),out,name)
        plt.close()

    expanded = read(root,'astar_expanded')
    if expanded:
        fig,axis = plt.subplots()
        points = axis.scatter(column(expanded,'x'),column(expanded,'y'),
                              c=column(expanded,'order'),cmap='viridis',marker='s')
        axis.plot(column(paths,'x'),column(paths,'y'),color='tab:red',label='A*')
        axis.set(xlabel='x, м',ylabel='y, м',aspect='equal')
        fig.colorbar(points,ax=axis,label='Порядок раскрытия')
        save('astar_search')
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
        save_plot(fig,out,'timed_robot_path'); plt.close(fig)
    if plans:
        plt.figure(); plt.plot(column(plans,'time'),column(plans,'seconds'),'o-',label='planning seconds'); save('planning_time')
        plt.figure(); plt.step(column(plans,'time'),column(plans,'plan_id')-1,label='replans'); save('replans')
    metrics=dict(summary,experiment=meta['number'],mode=meta['mode'],no_prediction=meta['no_prediction'],run=str(root),scenario=dict(start=meta['start'],goal=meta['goal'],obstacle=meta['obstacle'] if meta['number'] in (1,4) or meta.get('motion_scenario') in ('near_wall', 'occlusion') else None,seed=meta['seed'],object_speed=meta['object_speed']))
    metrics['prediction_method'] = meta.get(
        'effective_prediction_method', 'stationary' if meta['no_prediction'] else 'kalman')
    metrics['scenario']['motion'] = meta.get('motion_scenario', 'original')
    metrics['scenario']['measurement_source'] = meta.get('measurement_source')
    metrics['mean_prediction_seconds'] = float(np.mean(column(timing,'seconds'))) if timing else None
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
        truth_times = column(truth, 'time')
        for row in tracking:
            gt=truth_at(truth,float(row['time']),times=truth_times)
            if gt is not None:
                ex,ey=float(row['estimated_x'])-gt[0],float(row['estimated_y'])-gt[1]
                mx,my=float(row['measured_x'])-gt[0],float(row['measured_y'])-gt[1]
                paired.append([ex,ey]); measured.append([mx,my])
                filtering.append(dict(time=float(row['time']),error_x=ex,error_y=ey,measurement_error_x=mx,measurement_error_y=my))
        if filtering:
            with (destination/'filtering_errors.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(filtering[0])); writer.writeheader(); writer.writerows(filtering)
            plt.figure(); plt.plot([r['time'] for r in filtering],[math_hypot(r['error_x'],r['error_y']) for r in filtering],label='filter error'); plt.ylabel('m'); save('filter_error')
        metrics['measurement_rmse_xy']=np.sqrt(np.mean(np.array(measured)**2,axis=0)).tolist() if measured else None
        metrics['filter_rmse_xy']=np.sqrt(np.mean(np.array(paired)**2,axis=0)).tolist() if paired else None
    future=prediction_errors(predictions, truth)
    by_horizon=prediction_metrics(predictions, future)
    metrics['prediction_rmse_by_horizon']=by_horizon
    metrics['prediction_match_count']=len(future)
    metrics['final_prediction_error']=by_horizon[max(by_horizon,key=float)] if by_horizon else None
    if future:
        with (destination/'prediction_errors.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(future[0])); w.writeheader(); w.writerows(future)
        plt.figure()
        for key in ('rmse','mae'):
            points=[(float(h),v[key]) for h,v in by_horizon.items() if v[key] is not None]
            plt.plot(*zip(*points),'o-',label=key.upper())
        plt.xlabel('horizon (s)'); plt.ylabel('m'); save('prediction_rmse')
        plt.figure()
        for h in sorted(set(r['horizon'] for r in future)):
            rows=[r for r in future if r['horizon']==h]; plt.plot([r['time'] for r in rows],[r['error'] for r in rows],label=str(h)+' s')
        save('prediction_error')
        plt.figure(); plt.plot(column(truth,'x'),column(truth,'y'),label='future truth')
        rows=[r for r in predictions if float(r['horizon'])==1.]
        plt.plot(column(rows,'x'),column(rows,'y'),label='1 s predictions'); plt.axis('equal'); save('predicted_trajectory')
    if metrics.get('filter_rmse_xy') is not None:
        plt.figure(); plt.bar(['x','y'],metrics['filter_rmse_xy'],label='filter RMSE (m)'); save('filter_rmse')
    (destination/'analysis.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    return metrics


def math_hypot(x,y): return float(np.hypot(x,y))


def replay(root, destination):
    """Воспроизводит одну запись принятых измерений через оба режима Tracking."""
    import shutil
    import time
    from types import SimpleNamespace
    from experiment_common import Tracking

    metadata = json.loads((root/'metadata.json').read_text())
    rows = read(root, 'tracking')
    if not rows:
        raise ValueError(f'no tracking measurements in {root}')
    destination.mkdir(parents=True, exist_ok=True)
    runs = []
    for method in ('kalman', 'potential'):
        output = destination/method
        output.mkdir()
        config = dict(metadata, prediction_method=method, effective_prediction_method=method,
                      no_prediction=False, execute=False, replay_source=str(root))
        with (output/'metadata.json').open('w') as stream:
            json.dump(config, stream, indent=2)
        (output/'summary.json').write_text(json.dumps(dict(execute=False, success=None, status='replay')))
        for name in ('truth.csv', 'map.json'):
            if (root/name).is_file():
                shutil.copyfile(root/name, output/name)
        from contextlib import ExitStack
        with ExitStack() as stack:
            writers = {}
            def write_row(name, **values):
                # Сохраняет тот же набор полей, что и при записи из ROS.
                if name not in writers:
                    file = stack.enter_context((output/(name+'.csv')).open('w', newline=''))
                    writers[name] = csv.DictWriter(file, fieldnames=list(values))
                    writers[name].writeheader()
                writers[name].writerow(values)

            rt = SimpleNamespace(a=SimpleNamespace(**config), state={}, tracking_updates=0,
                                 log=SimpleNamespace(row=write_row),
                                 rospy=SimpleNamespace(loginfo=lambda *args: None),
                                 publish_path=lambda *args: None)
            tracker = Tracking(rt)
            for row in rows:
                stamp = float(row['time'])
                if row.get('filter_reset') == 'True' and tracker.stamp is not None:
                    # Повторяет сброс по реальному интервалу получения из записи.
                    tracker = Tracking(rt)
                header = SimpleNamespace(stamp=SimpleNamespace(to_sec=lambda:stamp), frame_id=rt.a.frame)
                point = SimpleNamespace(x=float(row['measured_x']), y=float(row['measured_y']))
                rt.state['measurement'] = SimpleNamespace(header=header, point=point), time.monotonic()
                tracker.update(stamp)
        runs.append(output)
    return runs


def comparison_plots(runs, metrics, output):
    """Строит общие графики по фактическим рядам каждого запуска."""
    import matplotlib.pyplot as plt
    labels = [f"{i+1} {m['prediction_method']}" for i, m in enumerate(metrics)]
    fields = ['actual_length','time_to_goal','following_rmse','mean_planning_seconds',
              'mean_prediction_seconds','replans','min_dynamic_distance','min_truth_distance',
              'waiting_time']
    for key in fields:
        rows=[(label,m[key]) for label,m in zip(labels,metrics) if m.get(key) is not None]
        if rows:
            plt.figure(); plt.bar(*zip(*rows)); plt.ylabel(key); plt.tight_layout()
            save_plot(plt.gcf(),output,key); plt.close()
    fig, axes = plt.subplots(2, 1, sharex=True)
    xy, ax_xy = plt.subplots()
    error, ax_error = plt.subplots()
    robot, ax_robot = plt.subplots()
    for root, m, label in zip(runs, metrics, labels):
        truth = read(root, 'truth')
        selected = [r for r in read(root, 'predictions') if float(r['horizon']) == 1.]
        if truth:
            epoch = float(truth[0]['time'])
            ax_xy.plot(column(truth,'x'), column(truth,'y'), '--', label=label+' truth')
            for axis,key in zip(axes,('x','y')):
                axis.plot(column(truth,'time')-epoch,column(truth,key),'--',label=label+' truth')
                axis.set_ylabel(key+' (m)')
        else:
            epoch = float(selected[0]['target_time']) if selected else 0.
        if selected:
            ax_xy.plot(column(selected,'x'), column(selected,'y'), label=label+' 1 s')
            for axis,key in zip(axes,('x','y')):
                axis.plot(column(selected,'target_time')-epoch,column(selected,key),label=label+' 1 s')
        points = [(float(h),r['rmse']) for h,r in m['prediction_rmse_by_horizon'].items() if r['rmse'] is not None]
        if points:
            ax_error.plot(*zip(*points),'o-',label=label)
        positions = read(root, 'robot')
        if positions:
            ax_robot.plot(column(positions,'x'),column(positions,'y'),label=label)
    axes[-1].set_xlabel('target time relative to first sample (s)')
    ax_error.set(xlabel='horizon (s)', ylabel='RMSE (m)')
    for axis in (ax_xy, ax_robot):
        axis.set(xlabel='x (m)', ylabel='y (m)', aspect='equal')
    for figure,name in [(fig,'object_coordinates'), (xy,'object_trajectories'),
                        (error,'prediction_rmse'), (robot,'robot_trajectories')]:
        if any(axis.lines for axis in figure.axes):
            for axis in figure.axes:
                axis.grid()
                axis.legend()
            save_plot(figure,output,name)
        plt.close(figure)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='*',type=Path)
    p.add_argument('--replay',type=Path,help='accepted measurements from one run')
    p.add_argument('--output',type=Path,default=Path('experiment_comparison_potential'))
    a=p.parse_args()
    if bool(a.runs) == bool(a.replay):
        p.error('provide run directories or --replay')
    a.output.mkdir(parents=True,exist_ok=True)
    runs=replay(a.replay,a.output/'replay') if a.replay else a.runs
    metrics=[analyze(root,a.output/f'run_{i+1}') for i,root in enumerate(runs)]
    success={}
    for m in metrics:
        if m.get('execute') and m.get('success') is not None:
            outcomes=success.setdefault(m['prediction_method'],[])
            outcomes.append(m['success'])
    rates={method: dict(count=len(values), rate=sum(values)/len(values)) for method,values in success.items()}
    (a.output/'comparison.json').write_text(json.dumps(dict(runs=metrics,success_rate=rates),indent=2,allow_nan=False))
    comparison_plots(runs,metrics,a.output)
    print(a.output)

if __name__=='__main__': main()
