#!/usr/bin/env python3
"""Analyze executed rolling-navigation trials and write 300-dpi PNG plus SVG figures."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from analyze_scene_matrix import HORIZONS, Truth, analyze, matches, read_csv


def save(fig,folder,name):
    fig.tight_layout()
    fig.savefig(folder/f'{name}.png',dpi=300)
    fig.savefig(folder/f'{name}.svg')
    plt.close(fig)


def pairs(rows,x,y):
    return [float(r[x]) for r in rows],[float(r[y]) for r in rows]


def wall_marks(axes,events,epoch):
    for axis in axes:
        for event in events:
            axis.axvline(float(event['time'])-epoch,color='tab:purple',alpha=.14,lw=.8)
        axis.grid(alpha=.21)
        axis.set_xlabel('Время от начала движения, с')


def legend(axis):
    if axis.get_legend_handles_labels()[0]:
        axis.legend(loc='best',fontsize=8)


def trajectory_plots(path,folder,metadata,epoch,robot,events):
    paths = defaultdict(list)
    for row in read_csv(path/'path.csv'):
        paths[row['plan_id']].append(row)
    active = [event['plan_id'] for event in events]
    fig,ax = plt.subplots(figsize=(8,6))
    for x,y,sx,sy in metadata['static_boxes']:
        ax.add_patch(Rectangle((x-sx/2,y-sy/2),sx,sy,color='#aeb8c2',alpha=.7))
    if paths.get('1'):
        ax.plot(*pairs(paths['1'],'x','y'),'--',color='tab:blue',label='Начальный маршрут')
    for index,key in enumerate(active):
        if paths.get(key):
            ax.plot(*pairs(paths[key],'x','y'),color='tab:orange',alpha=.30,
                    label='Принятые маршруты' if index==0 else None)
    ax.plot(*pairs(robot,'x','y'),color='black',lw=1.6,label='Фактический путь')
    for key,label in (('start','Старт'),('goal','Цель')):
        ax.scatter(*metadata[key],label=label,zorder=3)
    ax.set(xlabel='x, м',ylabel='y, м',aspect='equal',title=metadata['scene'])
    legend(ax)
    save(fig,folder,'01_routes')

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(projection='3d')
    for index,key in enumerate(active):
        if paths.get(key):
            times = [float(p['target_time'])-epoch for p in paths[key]]
            ax.plot(*pairs(paths[key],'x','y'),times,color='tab:orange',alpha=.30,
                    label='Принятый план' if index==0 else None)
    ax.plot(*pairs(robot,'x','y'),[float(r['time'])-epoch for r in robot],
            label='Фактическая траектория',color='black')
    ax.set(xlabel='x, м',ylabel='y, м',zlabel='t, с')
    legend(ax)
    save(fig,folder,'02_space_time')


def obstacle_plot(path,folder,truth,mapping):
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    predicted = defaultdict(list)
    for row in read_csv(path/'predictions.csv'):
        name = mapping.get((float(row['time']),row['track_id']))
        if name is not None and float(row['horizon']) in (1.,3.):
            predicted[name,float(row['horizon'])].append(row)
    for i,(name,(stamps,points)) in enumerate(truth.samples.items()):
        color = plt.get_cmap('tab10')(i%10)
        for ax,horizon in zip(axes,(1.,3.)):
            if stamps:
                ax.plot(*zip(*(points[t] for t in stamps)),color=color,label=f'{name} Gazebo')
            estimate = predicted[name,horizon]
            if estimate:
                ax.scatter(*pairs(estimate,'x','y'),color=color,marker='.',alpha=.22,s=15,
                           label=f'{name} прогноз')
            ax.set(xlabel='x, м',ylabel='y, м',title=f'Горизонт {horizon:g} с',aspect='equal')
            legend(ax)
    save(fig,folder,'03_obstacle_forecasts')


def telemetry_plots(path,folder,metadata,epoch,robot,events):
    fig,axes = plt.subplots(2,1,figsize=(9,6),sharex=True)
    truth_rows = defaultdict(list)
    for item in read_csv(path/'truth_objects.csv'):
        truth_rows[item['object_id']].append(item)
    for name,rows in truth_rows.items():
        ts,values = pairs(rows,'time','robot_distance')
        axes[0].plot([t-epoch for t in ts],values,label=name)
    static = read_csv(path/'static_clearance.csv')
    if static:
        ts,values = pairs(static,'time','meters')
        axes[1].plot([t-epoch for t in ts],values,color='tab:green')
    boundary = metadata['robot_radius']+metadata['max_error']
    for ax,threshold in zip(axes,(boundary+metadata['object_radius'],boundary)):
        ax.axhline(threshold,color='tab:red',ls='--',label='Защитная дистанция')
        legend(ax)
    axes[0].set_ylabel('До объектов, м')
    axes[1].set_ylabel('До статики, м')
    wall_marks(axes,events,epoch)
    save(fig,folder,'04_clearances')

    fig,axes = plt.subplots(2,1,figsize=(9,6),sharex=True)
    ts = [float(r['time'])-epoch for r in robot]
    axes[0].plot(ts,[math.hypot(float(r['vx']),float(r['vy'])) for r in robot],label='Фактическая')
    axes[0].plot(ts,[math.hypot(float(r['cmd_vx']),float(r['cmd_vy'])) for r in robot],label='Заданная')
    axes[1].plot(ts,[float(r['path_error']) if r['path_error'] else math.nan for r in robot])
    for stop in read_csv(path/'stops.csv'):
        for ax in axes:
            ax.axvspan(float(stop['start'])-epoch,float(stop['end'])-epoch,color='tab:grey',alpha=.14)
    axes[0].set_ylabel('Скорость, м/с')
    axes[1].set_ylabel('Ошибка следования, м')
    legend(axes[0])
    wall_marks(axes,events,epoch)
    save(fig,folder,'05_speed_tracking_stops')

    fig,axes = plt.subplots(2,1,figsize=(9,6),sharex=True)
    plans = [row for row in read_csv(path/'replanning.csv') if row['event'] in ('computed','failed')]
    for axis,key,title in zip(axes,('seconds','expanded'),('Расчёт, с','Раскрытые состояния')):
        axis.scatter([float(r['time'])-epoch for r in plans],
                     [float(r[key]) if r[key] else math.nan for r in plans],s=12)
        axis.set_ylabel(title)
    wall_marks(axes,events,epoch)
    save(fig,folder,'06_replanning')


def tracking_accuracy(path,truth,mapping):
    errors = defaultdict(lambda:dict(position=[],velocity=[]))
    for row in read_csv(path/'tracking.csv'):
        t = float(row['time'])
        name = mapping.get((t,row['track_id']))
        if name is None:
            continue
        actual = truth.at(name,t)
        if actual is not None:
            estimated = float(row['estimated_x']),float(row['estimated_y'])
            errors[name]['position'].append(math.dist(estimated,actual))
        before,after = truth.at(name,t-.15),truth.at(name,t+.15)
        if before is not None and after is not None:
            velocity = tuple((b-a)/.30 for a,b in zip(before,after))
            errors[name]['velocity'].append(math.dist(velocity,(float(row['vx']),float(row['vy']))))
    return {name:{key:dict(count=len(values),rmse=math.sqrt(statistics.mean(v*v for v in values))
                           if values else None)
                  for key,values in by_type.items()} for name,by_type in errors.items()}


def error_plot(metrics,folder):
    fig,axes = plt.subplots(1,3,figsize=(11,4),sharex=True)
    for name,data in metrics.items():
        values = data['horizons']
        for ax,key in zip(axes,('mae','rmse','max')):
            valid = [(h,values[str(h)].get(key)) for h in HORIZONS if values[str(h)]['count']]
            if valid:
                ax.plot(*zip(*valid),'.-',label=name)
            ax.set(xlabel='Горизонт, с',ylabel=f'{key.upper()}, м')
            ax.grid(alpha=.22)
            legend(ax)
    save(fig,folder,'07_forecast_errors')


def report(path,folder):
    meta = json.loads((path/'metadata.json').read_text())
    row = analyze(dict(scene=meta['scene'],method=meta['effective_prediction_method'],
                       seed=meta['seed'],summary='summary.json'),path)
    epoch_file = path/'execution_epoch.json'
    robot = read_csv(path/'robot.csv')
    epoch = (json.loads(epoch_file.read_text())['motion'] if epoch_file.exists()
             else float(robot[0]['time']) if robot else 0.)
    events = [entry for entry in read_csv(path/'replanning.csv') if entry['event']=='accepted']
    truth = Truth(path)
    mapping,_ = matches(path,truth)
    row['tracking_accuracy'] = tracking_accuracy(path,truth,mapping)
    row['route_deviation_max'] = max((float(e['path_deviation']) for e in events if e['path_deviation']),default=None)
    row['largest_actual_deviation_from_initial'] = None
    if robot:
        from youbot_training.real_experiment import path_error
        initial = [(float(r['target_time']),float(r['x']),float(r['y'])) for r in read_csv(path/'path.csv')
                   if r['plan_id']=='1']
        if len(initial)>1:
            row['largest_actual_deviation_from_initial'] = max(path_error(float(r['x']),float(r['y']),initial)
                                                               for r in robot)
    for key in ('execution_epoch','object_motion_trigger'):
        item = path/f'{key}.json'
        row[key] = json.loads(item.read_text()) if item.exists() else None
    row['first_measurement_time'] = min((float(item['time']) for item in read_csv(path/'tracking.csv')),default=None)
    folder.mkdir()
    trajectory_plots(path,folder,meta,epoch,robot,events)
    obstacle_plot(path,folder,truth,mapping)
    telemetry_plots(path,folder,meta,epoch,robot,events)
    error_plot(row['predictions'],folder)
    (folder/'metrics.json').write_text(json.dumps(row,indent=2,ensure_ascii=False,allow_nan=False))
    return row


def compare(rows,out):
    fields = ('scene','method','seed','status','success','safe_success','time_to_goal','initial_length',
              'actual_length','replans','replan_requests','replan_failed','replan_rejected',
              'planning_p50','planning_p95','planning_max','expanded_total','prediction_mean',
              'stop_count','stop_seconds','waiting_time','min_static_clearance','min_truth_distance_by_object',
              'static_clearance_violations','dynamic_clearance_violations','gazebo_contact_samples',
              'tracking_updates','detected_tracks','lost_tracks','route_deviation_max',
              'largest_actual_deviation_from_initial','summary')
    with (out/'comparison.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    fig,axes = plt.subplots(2,2,figsize=(11,max(6,len(rows)*.3)),sharey=True)
    labels = [f"{r['scene']} / {r['method']} / {r['seed']}" for r in rows]
    for axis,key,title in zip(axes.flat,('time_to_goal','actual_length','planning_p95','replans'),
                             ('Время до цели, с','Фактический путь, м','P95 планирования, с','Принятые планы')):
        for index,row in enumerate(rows):
            value = row.get(key)
            if value is not None:
                axis.barh(index,value,color='tab:blue' if row['method']=='kalman' else 'tab:orange')
        axis.set_yticks(range(len(labels)))
        axis.set_yticklabels(labels,fontsize=8)
        axis.set_title(title)
        axis.grid(axis='x',alpha=.24)
    save(fig,out,'08_method_comparison')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    rows = [report(path.resolve(),args.output/path.name) for path in args.runs]
    compare(rows,args.output)


if __name__ == '__main__':
    main()
