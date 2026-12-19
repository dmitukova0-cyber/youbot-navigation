#!/usr/bin/env python3
"""Aggregate executed Gazebo trials and score forecasts against measured simulator truth."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

from youbot_training.tracks import associate

HORIZONS = (.5,1.,2.,3.,5.,8.)


def read_csv(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    i = (len(values)-1)*fraction
    left = math.floor(i)
    right = math.ceil(i)
    return values[left]+(values[right]-values[left])*(i-left)


class Truth:
    """Интерполирует только отрезки между реально сохранёнными состояниями Gazebo."""

    def __init__(self, path):
        data = defaultdict(dict)
        for row in read_csv(path/'truth_objects.csv') or read_csv(path/'truth.csv'):
            data[row.get('object_id','experiment_person')][float(row['time'])] = float(row['x']),float(row['y'])
        self.samples = {name:(sorted(points),points) for name,points in data.items()}

    def at(self, name, stamp):
        times,points = self.samples[name]
        i = bisect_left(times,stamp)
        if i < len(times) and abs(times[i]-stamp) < 1e-8:
            return points[times[i]]
        if i == 0 or i == len(times) or times[i]-times[i-1] > .2:
            return None
        a,b = times[i-1:i+1]
        f = (stamp-a)/(b-a)
        return tuple(x+f*(y-x) for x,y in zip(points[a],points[b]))


def matches(path, truth):
    """Связывает анонимные треки с моделями только после эксперимента."""
    observations = defaultdict(list)
    for row in read_csv(path/'tracking.csv'):
        observations[float(row['time'])].append(row)
    result,last = {},{}
    switches = 0
    for stamp,rows in sorted(observations.items()):
        targets = [(name,truth.at(name,stamp)) for name in sorted(truth.samples)]
        targets = [(name,pos) for name,pos in targets if pos is not None]
        costs = []
        for row in rows:
            x,y = float(row['measured_x']),float(row['measured_y'])
            track = row.get('track_id','1')
            distances = [math.hypot(x-pos[0],y-pos[1]) for _,pos in targets]
            costs.append([distance+(0.04 if track in last and last[track] != name else 0.)
                          if distance <= .55 else math.inf
                          for (name,_),distance in zip(targets,distances)])
        for i,j in associate(costs):
            track = rows[i].get('track_id','1')
            name = targets[j][0]
            switches += int(track in last and last[track] != name)
            last[track] = result[(stamp,track)] = name
    return result,switches


def prediction_metrics(path):
    """Считает RMSE по горизонтам, ADE и FDE по каждому объекту."""
    truth = Truth(path)
    mapping,switches = matches(path,truth)
    errors = defaultdict(lambda: defaultdict(list))
    for row in read_csv(path/'predictions.csv'):
        horizon = float(row['horizon'])
        if horizon not in HORIZONS:
            continue
        model = mapping.get((float(row['time']),row.get('track_id','1')))
        if model is None:
            continue
        actual = truth.at(model,float(row['target_time']))
        if actual is not None:
            errors[model][horizon].append(math.hypot(float(row['x'])-actual[0],float(row['y'])-actual[1]))
    report = {}
    for model in truth.samples:
        series = errors[model]
        common = [value for h in HORIZONS[:4] for value in series[h]]
        report[model] = {
            'ade_3s': statistics.mean(common) if common else None,
            'fde_3s': statistics.mean(series[3.]) if series[3.] else None,
            'horizons': {str(h): {'count':len(series[h]),
                                 'mae':statistics.mean(series[h]) if series[h] else None,
                                 'rmse':math.sqrt(statistics.mean(e*e for e in series[h])) if series[h] else None,
                                 'max':max(series[h],default=None)}
                         for h in HORIZONS},
        }
    return report,switches



def audit_coverage(path, metadata):
    """Проверяет пробелы телеметрии с учётом верхней границы скорости сближения."""
    robot = read_csv(path/'robot.csv')
    audit = read_csv(path/'robot_gazebo.csv')
    if not robot or not audit:
        return None,None
    first,last = float(robot[0]['time']),float(robot[-1]['time'])
    stamps = [first]+[float(row['time']) for row in audit if first < float(row['time']) < last]+[last]
    longest = max(b-a for a,b in zip(stamps,stamps[1:]))
    tolerance = metadata['timeout']
    robot_speed = metadata['max_speed']
    static_limit = metadata['robot_radius']+metadata['max_error']
    dynamic_limit = static_limit+metadata['object_radius']
    speeds = {'experiment_person':metadata['object_speed']}
    for model in metadata.get('motion_models',[]):
        if 'max_speed' in model:
            speeds[model['name']] = model['max_speed']
            continue
        points = model['waypoints']
        speeds[model['name']] = max(math.hypot(b[1]-a[1],b[2]-a[2])/(b[0]-a[0])
                                    for a,b in zip(points,points[1:]))
    truth = defaultdict(dict)
    for row in read_csv(path/'truth_objects.csv'):
        truth[float(row['time'])][row['object_id']] = float(row['robot_distance'])
    static = {float(row['time']):float(row['meters']) for row in read_csv(path/'static_clearance.csv')}
    uncertain = 0
    for a,b in zip(stamps,stamps[1:]):
        if b-a <= tolerance:
            continue
        tests = [(truth.get(a,{}).get(name),truth.get(b,{}).get(name),robot_speed+speed,dynamic_limit)
                 for name,speed in speeds.items() if name!='experiment_person' or len(speeds)==1]
        if metadata.get('static_obstacle_count',0):
            tests.append((static.get(a),static.get(b),robot_speed,static_limit))
        if any(da is None or db is None or min(da,db,(da+db-speed*(b-a))/2)<limit
               for da,db,speed,limit in tests):
            uncertain += 1
    return longest,uncertain


def replanning_metrics(path,plans):
    events = read_csv(path/'replanning.csv')
    candidates = [p for p in plans if int(p['plan_id'])>1 and p['success']=='True']
    counts = {event:len({row['request_id'] for row in events if row['event']==event})
              for event in ('requested','accepted','rejected','failed')}
    measured = {}
    for row in sorted(read_csv(path/'tracking.csv'),key=lambda row:float(row['time'])):
        if row.get('track_id'):
            measured.setdefault(str(row['track_id']),float(row['time']))
    reactions = {key:dict(track_id=key,first_detection_time=stamp,request_time=None,
                          request_id=None,request_seconds=None,accepted_time=None,
                          accepted_request_id=None,accepted_seconds=None)
                 for key,stamp in measured.items()}
    for row in sorted(events,key=lambda row:float(row['time'])):
        event = row['event']
        if (event not in ('requested','accepted') or
                row['trigger'] not in ('new_obstacle','predicted_conflict','unsafe_hold')):
            continue
        tracks = {str(key) for field in ('track_ids','changed_track_ids')
                  for key in json.loads(row.get(field) or '[]')}
        timestamp = float(row['time'])
        label = 'request' if event=='requested' else 'accepted'
        for key in tracks & reactions.keys():
            data = reactions[key]
            if timestamp >= data['first_detection_time'] and data[f'{label}_time'] is None:
                data[f'{label}_time'] = timestamp
                data[f'{label}_id' if label=='request' else 'accepted_request_id'] = row['request_id']
                data[f'{label}_seconds'] = timestamp-data['first_detection_time']
    return dict(replan_calculated=len(candidates),replan_requests=counts['requested'],
                replan_accepted=counts['accepted'],replan_rejected=counts['rejected'],
                replan_failed=counts['failed'],reaction_by_track=list(reactions.values()),
                **{f'reaction_{label}_seconds':min((d[f'{label}_seconds'] for d in reactions.values()
                                                    if d[f'{label}_seconds'] is not None),default=None)
                   for label in ('request','accepted')})



def analyze(case, root):
    """Объединяет факт запуска, телеметрию безопасности и качество прогноза."""
    result = dict(case)
    if case['summary'] is None:
        return result
    summary_path = root/case['summary']
    result['summary'] = str(summary_path)
    path = summary_path.parent
    summary = json.loads(summary_path.read_text())
    metadata = json.loads((path/'metadata.json').read_text())
    result.update(summary)
    result['parameters'] = metadata
    result['audit_drive_max_gap'],result['audit_uncertain_gaps'] = audit_coverage(path,metadata)
    audited = (summary.get('audit_samples',0) > 0 and summary.get('contact_sensor_frames',0) > 0
               and result['audit_uncertain_gaps'] == 0
               and len(summary.get('min_truth_distance_by_object',{}))
               == metadata.get('dynamic_obstacle_count',1))
    result['safe_success'] = (bool(summary['success'] and summary['gazebo_contact_samples']==0
                                   and summary['static_clearance_violations']==0
                                   and not any(summary['dynamic_clearance_violations'].values()))
                              if audited else None)
    plans = read_csv(path/'planning.csv')
    timings = [float(p['seconds']) for p in plans]
    result.update(replanning_metrics(path,plans))
    result['planning_attempts'] = len(plans)
    result['successful_plans'] = sum(p['success']=='True' for p in plans)
    result['planning_reasons'] = {reason:sum(p.get('reason')==reason for p in plans)
                                  for reason in sorted({p.get('reason','') for p in plans})}
    result['expanded_total'] = sum(int(p['expanded']) for p in plans if p.get('expanded'))
    result['planning_p50'] = percentile(timings,.5)
    result['planning_p95'] = percentile(timings,.95)
    result['planning_mean'] = statistics.mean(timings) if timings else None
    result['planning_max'] = max(timings,default=None)
    prediction = read_csv(path/'prediction_timing.csv')
    result['prediction_mean'] = statistics.mean(float(p['seconds']) for p in prediction) if prediction else None
    result['predictions'],result['identity_switches'] = prediction_metrics(path)
    return result


def plots(runs, out):
    """Строит сравнение планирования, навигации и прогнозов для фактических прогонов."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    usable = [r for r in runs if r.get('execute') and r.get('status') in
              ('goal_reached','timeout_or_interrupted')]
    groups = sorted({(r['scene'],r['method']) for r in usable})
    if not groups:
        return
    fig,axes = plt.subplots(3,1,figsize=(11,max(8,len(groups)*.62)),sharey=True)
    for i,(scene,method) in enumerate(groups):
        trials = [r for r in usable if (r['scene'],r['method'])==(scene,method)]
        for axis,key in zip(axes,('time_to_goal','planning_p95','actual_length')):
            data = [r[key] for r in trials if r.get(key) is not None]
            if data:
                axis.barh(i,statistics.mean(data),color={'kalman':'tab:blue','potential':'tab:orange',
                                                         'no_prediction':'tab:gray'}[method])
            axis.set_yticks(range(len(groups)))
            axis.set_yticklabels([f'{s} / {m}' for s,m in groups],fontsize=8)
    for axis,label in zip(axes,('Mean completion time (s)','Mean run p95 planning time (s)','Mean traveled distance (m)')):
        axis.set_xlabel(label)
        axis.grid(axis='x',alpha=.3)
    fig.tight_layout()
    fig.savefig(out/'navigation.png',dpi=300)
    fig.savefig(out/'navigation.svg')
    plt.close(fig)
    for scene in sorted({r['scene'] for r in usable}):
        fig,axis = plt.subplots(figsize=(7,4))
        for method in ('no_prediction','kalman','potential'):
            selected = [r for r in usable if r['scene']==scene and r['method']==method]
            points=[]
            for h in HORIZONS:
                values=[item['horizons'][str(h)] for r in selected for item in r['predictions'].values()]
                weighted=sum(v['count']*v['rmse']**2 for v in values if v['count'])
                count=sum(v['count'] for v in values)
                if count:
                    points.append((h,math.sqrt(weighted/count)))
            if points:
                axis.plot(*zip(*points),'o-',label=method)
        if axis.lines:
            axis.set(xlabel='Forecast horizon (s)',ylabel='Pooled RMSE (m)',title=scene)
            axis.legend()
            axis.grid(alpha=.3)
            fig.tight_layout()
            fig.savefig(out/f'{scene}_rmse.png',dpi=300)
            fig.savefig(out/f'{scene}_rmse.svg')
        plt.close(fig)


def write_prediction_table(results, output):
    """Places each object and forecast horizon on a separate row."""
    columns = ('scene','method','seed','attempt','summary','object_id','horizon_seconds',
               'samples','mae_m','rmse_m','ade_3s_m','fde_3s_m')
    with output.open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for run in results:
            trial = [run['scene'],run['method'],run['seed'],run.get('attempt',1),run['summary']]
            for name,metrics in run.get('predictions',{}).items():
                for h,entry in metrics['horizons'].items():
                    writer.writerow(trial+[name,h,entry['count'],entry['mae'],entry['rmse'],
                                           metrics['ade_3s'],metrics['fde_3s']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    results = []
    for root in args.roots:
        with (root/'runs.jsonl').open() as manifest:
            results.extend(analyze(json.loads(line),root.resolve()) for line in manifest)
    (args.output/'comparison.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    fields = ['scene','method','seed','attempt','status','error','infrastructure_error','execute','success','safe_success','time_to_goal','actual_length','replans','waiting_time',
              'replan_requests','replan_calculated','replan_accepted','replan_rejected','replan_failed',
              'reaction_request_seconds','reaction_accepted_seconds',
              'planning_attempts','successful_plans','planning_p50','planning_mean','planning_p95','planning_max',
              'expanded_total','prediction_mean','min_static_clearance','min_truth_distance',
              'min_truth_distance_by_object','static_clearance_violations','dynamic_clearance_violations',
              'gazebo_contact_samples','contact_sensor_frames','audit_drive_max_gap','audit_uncertain_gaps','identity_switches','summary']
    with (args.output/'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    write_prediction_table(results,args.output/'object_forecasts.csv')
    plots(results,args.output)
    print(args.output)


if __name__ == '__main__':
    main()
