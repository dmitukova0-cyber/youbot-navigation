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
from matplotlib.patches import Circle, Polygon, Rectangle
from mpl_toolkits import mplot3d  # Registers the 3D projection on ROS Noetic.

from analyze_scene_matrix import HORIZONS, Truth, analyze, matches, read_csv, write_prediction_table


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


def trajectory_plots(path,folder,metadata,epoch,robot,events,plan_ids=None):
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


    snapshots = {(r['plan_id'],r['phase']):r for r in read_csv(path/'plan_snapshots.csv')}
    forecasts = defaultdict(list)
    for row in read_csv(path/'plan_forecasts.csv'):
        forecasts[row['plan_id'],row['phase'],row['track_id']].append(row)
    truth = Truth(path)
    previous = '1'
    for event in events:
        plan_id = event['plan_id']
        record = snapshots.get((plan_id,'acceptance'))
        old = record['previous_plan_id'] if record else previous
        previous = plan_id
        if plan_ids is not None and plan_id not in plan_ids:
            continue
        stamp = float(event['time'])
        nearest = min(robot,key=lambda row:abs(float(row['time'])-stamp),default=None)
        robot_xy = ((float(record['robot_x']),float(record['robot_y'])) if record else
                    (float(nearest['x']),float(nearest['y'])) if nearest else None)
        for timed in (False,True):
            fig = plt.figure(figsize=(9,6))
            ax = fig.add_subplot(projection='3d' if timed else None)
            if not timed:
                for x,y,sx,sy in metadata['static_boxes']:
                    ax.add_patch(Rectangle((x-sx/2,y-sy/2),sx,sy,color='#aeb8c2',alpha=.7))

            def draw(rows,color,style,label,shift=0.):
                if rows:
                    axes = pairs(rows,'x','y')
                    if timed:
                        axes += ([float(row['target_time'])-epoch+shift for row in rows],)
                    ax.plot(*axes,color=color,ls=style,label=label)

            initial_shift = epoch-float(paths[old][0]['target_time']) if old=='1' and paths.get(old) else 0.
            draw(paths.get(old),'tab:purple','--',f'Предыдущий {old}',initial_shift)
            draw(paths.get(plan_id),'tab:red','-',f'Новый {plan_id}')
            if robot_xy:
                ax.scatter(*robot_xy,*([stamp-epoch] if timed else []),color='black',label='Робот')
            for (key,phase,track),rows in forecasts.items():
                if key != plan_id:
                    continue
                rows = sorted(rows,key=lambda row:float(row['target_time']))
                color = plt.get_cmap('tab10')((int(track)-1)%10)
                stage = 'расчёт' if phase=='search' else 'принятие'
                draw(rows,color,':' if phase=='search' else '-.',f'#{track} {stage}')
                sample = min(rows,key=lambda r:abs(float(r['target_time'])-stamp))
                if not timed:
                    center = float(sample['x']),float(sample['y'])
                    ax.scatter(*center,color=color,marker='x')
                    radius = sum(metadata.get(k,0.) for k in ('robot_radius','object_radius','max_error'))
                    radius += float(sample['margin'])
                    ax.add_patch(Circle(center,radius,fill=False,color=color,lw=.7,alpha=.4))
            actual = [point for name in truth.samples if (point := truth.at(name,stamp)) is not None]
            if actual:
                ax.scatter(*zip(*actual),*([[stamp-epoch]*len(actual)] if timed else []),
                           color='grey',marker='P',label='Объекты Gazebo')
            ax.set(xlabel='x, м',ylabel='y, м',title=f"План {plan_id} · запрос {event['request_id']}")
            if timed:
                ax.set_zlabel('t, с')
            else:
                ax.set_aspect('equal')
            legend(ax)
            save(fig,folder,f"plan_{plan_id}_{'xyt' if timed else 'xy'}")


def force_plots(path,folder,boxes=(),polygons=()):
    rows = read_csv(path/'potential_forces.csv')
    tracks = defaultdict(list)
    for row in rows:
        tracks[row['track_id']].append(row)
    for track,records in tracks.items():
        # Plot the first integration step of every forecast on the measurement clock.
        first = {}
        for row in records:
            first.setdefault(float(row['forecast_time']),row)
        series = sorted(first.items())
        epoch = series[0][0]
        times = [stamp-epoch for stamp,_ in series]

        def vectors(row):
            return {'Восстановление скорости':json.loads(row['recovery']),
                    'Сумма до ограничения':json.loads(row['total_before']),
                    'Итог':json.loads(row['total_after']),
                    **{f"Стена {item['source']}":item['acceleration']
                       for item in json.loads(row['repulsion'])}}

        components = [vectors(row) for _,row in series]
        names = list(dict.fromkeys(name for sample in components for name in sample))
        fig,axes = plt.subplots(2,1,figsize=(10,6),sharex=True)
        for i,axis in enumerate(axes):
            for name in names:
                axis.plot(times,[sample.get(name,(0.,0.))[i] for sample in components],label=name)
            axis.set_ylabel(f"a{'xy'[i]}, м/с²")
            axis.grid(alpha=.22)
        axes[-1].set_xlabel('Время от первого прогноза, с')
        legend(axes[0])
        save(fig,folder,f'forces_{track}_time')

        fig,ax = plt.subplots(figsize=(8,6))
        for x,y,sx,sy in boxes:
            ax.add_patch(Rectangle((x-sx/2,y-sy/2),sx,sy,color='#aeb8c2',alpha=.7))
        for polygon in polygons:
            ax.add_patch(Polygon(polygon,color='#aeb8c2',alpha=.7))
        ax.plot(*pairs([row for _,row in series],'x','y'),color='grey',alpha=.35,label='Оценки положения')
        # Include the strongest interaction even when the evenly spaced samples miss it.
        strongest = max(range(len(series)),key=lambda i:sum(
            math.hypot(*v) for name,v in components[i].items() if name.startswith('Стена ')))
        indices = sorted(set(range(0,len(series),max(1,len(series)//24))) | {strongest})
        positions = [series[i][1] for i in indices]
        for j,name in enumerate(names):
            if name == 'Сумма до ограничения':
                continue
            accelerations = [components[i].get(name,(0.,0.)) for i in indices]
            if any(math.hypot(*value)>0. for value in accelerations):
                ax.quiver(*pairs(positions,'x','y'),*zip(*accelerations),angles='xy',scale_units='xy',
                          scale=1.,color=plt.get_cmap('tab10')(j%10),label=name)
        ax.set(xlabel='x, м',ylabel='y, м',aspect='equal',title='Ускорения объектов, масштаб 1 м на 1 м/с²')
        legend(ax)
        save(fig,folder,f'forces_{track}_map')

        forecast_time = series[strongest][0]
        forecast = sorted((row for row in records if float(row['forecast_time'])==forecast_time),
                          key=lambda row:float(row['target_time']))
        offsets = [float(row['target_time'])-forecast_time for row in forecast]
        values = [vectors(row) for row in forecast]
        fig,axes = plt.subplots(2,1,figsize=(10,6),sharex=True)
        for i,axis in enumerate(axes):
            for name in dict.fromkeys(name for sample in values for name in sample):
                axis.plot(offsets,[sample.get(name,(0.,0.))[i] for sample in values],label=name)
            axis.set_ylabel(f"a{'xy'[i]}, м/с²")
            axis.grid(alpha=.22)
        axes[-1].set_xlabel('Горизонт прогноза, с')
        legend(axes[0])
        save(fig,folder,f'forces_{track}_forecast')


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


def report(path,folder,plan_ids=None):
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
    folder.mkdir(exist_ok=True)
    trajectory_plots(path,folder,meta,epoch,robot,events,plan_ids)
    force_plots(path,folder,meta.get('static_boxes',()))
    if row['reaction_by_track']:
        with (folder/'reaction.csv').open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=row['reaction_by_track'][0])
            writer.writeheader()
            writer.writerows(row['reaction_by_track'])
    obstacle_plot(path,folder,truth,mapping)
    telemetry_plots(path,folder,meta,epoch,robot,events)
    error_plot(row['predictions'],folder)
    (folder/'metrics.json').write_text(json.dumps(row,indent=2,ensure_ascii=False,allow_nan=False))
    return row


def compare(rows,out):
    fields = ('scene','method','seed','status','success','safe_success','time_to_goal','initial_length',
              'actual_length','replans','replan_requests','replan_calculated','replan_accepted','replan_failed','replan_rejected',
              'reaction_request_seconds','reaction_accepted_seconds',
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
    parser.add_argument('--plan-id',type=int,action='append',help='Only detail plots for these accepted IDs')
    parser.add_argument('--force-only',action='store_true',help='Only analyze potential_forces.csv')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.force_only:
        for path in args.runs:
            if not (path/'potential_forces.csv').is_file():
                parser.error(f'missing potential_forces.csv in {path}')
            folder = args.output/path.name
            folder.mkdir(exist_ok=True)
            meta = path/'metadata.json'
            metadata = json.loads(meta.read_text()) if meta.exists() else {}
            force_plots(path,folder,metadata.get('static_boxes',()),metadata.get('map_polygons',()))
        return
    plan_ids = None if args.plan_id is None else set(map(str,args.plan_id))
    rows = [report(path.resolve(),args.output/path.name,plan_ids) for path in args.runs]
    compare(rows,args.output)
    write_prediction_table(rows,args.output/'object_forecasts.csv')


if __name__ == '__main__':
    main()
