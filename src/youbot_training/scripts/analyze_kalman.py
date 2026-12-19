#!/usr/bin/env python3

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
output = root / 'kalman_plots'
output.mkdir(exist_ok=True)

tracking = pd.read_csv(root / 'tracking.csv')
predictions = pd.read_csv(root / 'predictions.csv')
truth = pd.read_csv(root / 'truth.csv')

truth = truth.sort_values('time').drop_duplicates('time')
tracking = tracking.sort_values('time')

# Сопоставление данных по времени
tracking = tracking[
    tracking['time'].between(
        truth['time'].min(),
        truth['time'].max()
    )
].copy()

t = tracking['time'].to_numpy()

tx = np.interp(t, truth['time'], truth['x'])
ty = np.interp(t, truth['time'], truth['y'])

mx = tracking['measured_x'].to_numpy()
my = tracking['measured_y'].to_numpy()

ex = tracking['estimated_x'].to_numpy()
ey = tracking['estimated_y'].to_numpy()

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 12


def save(name):
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / name, dpi=300)
    plt.savefig(output / Path(name).with_suffix('.svg'))
    plt.close()


# 1. Траектория объекта
plt.figure(figsize=(9, 7))

plt.scatter(mx, my, s=5, alpha=0.35,
            label='Измеренные координаты')

plt.plot(tx, ty, linewidth=2,
         label='Истинная траектория')

plt.plot(ex, ey, linewidth=1.5,
         label='Оценка фильтра Калмана')

plt.xlabel('X, м')
plt.ylabel('Y, м')
plt.axis('equal')

save('01_trajectory.png')


# 2. Координаты X и Y
for axis, actual, measured, estimated in [
    ('X', tx, mx, ex),
    ('Y', ty, my, ey)
]:
    plt.figure(figsize=(12, 5))

    plt.plot(t, measured, alpha=0.4,
             label='Измерение')

    plt.plot(t, actual, linewidth=2,
             label='Истинное значение')

    plt.plot(t, estimated,
             label='Фильтр Калмана')

    plt.xlabel('Время, с')
    plt.ylabel(f'{axis}, м')

    save(f'02_coordinate_{axis}.png')


# 3. Оценка скорости объекта
plt.figure(figsize=(12, 5))

plt.plot(t, tracking['vx'], label='Vx')
plt.plot(t, tracking['vy'], label='Vy')

plt.xlabel('Время, с')
plt.ylabel('Скорость, м/с')

save('03_velocity.png')


# 4. Ошибки определения положения
error_measured = np.hypot(mx - tx, my - ty)
error_estimated = np.hypot(ex - tx, ey - ty)

plt.figure(figsize=(12, 5))

plt.plot(t, error_measured, alpha=0.5,
         label='Ошибка измерения')

plt.plot(t, error_estimated,
         label='Ошибка после фильтрации')

plt.xlabel('Время, с')
plt.ylabel('Ошибка положения, м')

save('04_position_error.png')


# 5. Среднеквадратические ошибки
rmse_measured = np.sqrt(np.mean(error_measured**2))
rmse_estimated = np.sqrt(np.mean(error_estimated**2))

plt.figure(figsize=(7, 5))

plt.bar(
    ['До фильтрации', 'После фильтрации'],
    [rmse_measured, rmse_estimated]
)

plt.ylabel('RMSE, м')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(output / '05_rmse.png', dpi=300)
plt.savefig(output / '05_rmse.svg')
plt.close()


# 6. Ошибка прогнозирования
predictions = predictions[
    predictions['target_time'].between(
        truth['time'].min(),
        truth['time'].max()
    )
].copy()

px = np.interp(
    predictions['target_time'],
    truth['time'],
    truth['x']
)

py = np.interp(
    predictions['target_time'],
    truth['time'],
    truth['y']
)

predictions['error_squared'] = (
    (predictions['x'] - px)**2 +
    (predictions['y'] - py)**2
)

prediction_rmse = np.sqrt(
    predictions.groupby('horizon')['error_squared'].mean()
)

plt.figure(figsize=(8, 5))

plt.plot(
    prediction_rmse.index,
    prediction_rmse.values,
    marker='o',
    label='Ошибка прогнозирования'
)

plt.xlabel('Горизонт прогнозирования, с')
plt.ylabel('RMSE, м')

save('06_prediction_rmse.png')


# 7. Сравнение прогноза и истинного положения
for axis in ['x', 'y']:
    plt.figure(figsize=(12, 5))

    plt.plot(
        truth['time'],
        truth[axis],
        linewidth=2,
        label='Истинное положение'
    )

    for horizon, group in predictions.groupby('horizon'):
        if horizon <= 0:
            continue

        group = group.sort_values('target_time')

        plt.plot(
            group['target_time'],
            group[axis],
            alpha=0.7,
            label=f'Прогноз на {horizon:g} с'
        )

    plt.xlabel('Время, с')
    plt.ylabel(f'{axis.upper()}, м')

    save(f'07_prediction_{axis}.png')


# 8. Время вычислений
plt.figure(figsize=(12, 5))

plt.plot(
    t,
    tracking['seconds'] * 1000,
    label='Время вычислений'
)

plt.xlabel('Время эксперимента, с')
plt.ylabel('Время вычислений, мс')

save('08_computation_time.png')


# Вывод численных результатов
print(f'RMSE до фильтрации: {rmse_measured:.6f} м')
print(f'RMSE после фильтрации: {rmse_estimated:.6f} м')

if rmse_measured > 0:
    improvement = (
        1 - rmse_estimated / rmse_measured
    ) * 100

    print(f'Снижение ошибки: {improvement:.2f} %')

print('\nRMSE прогнозирования:')
print(prediction_rmse)

print('\nСреднее время вычислений, мс:')
print(tracking['seconds'].mean() * 1000)

print('\nСредняя частота обновления, Гц:')
print(tracking['frequency'].mean())

print(f'\nГрафики сохранены в: {output}')
# Covariances are in the units of the corresponding state components.
if (root/'kalman_diagnostics.csv').exists():
    diagnostics = pd.read_csv(root/'kalman_diagnostics.csv',keep_default_na=False).sort_values('time')
    state_names = ('x','y','vx','vy')

    def entries(key, index):
        return [float(np.asarray(value)[index]) if value is not None else np.nan
                for value in map(json.loads,diagnostics[key])]

    for key, title, labels, indices in (
        ('p_prior','P до коррекции',state_names,[(i,i) for i in range(4)]),
        ('p_posterior','P после коррекции',state_names,[(i,i) for i in range(4)]),
        ('gain','Коэффициенты Калмана K',[f'{name} ← {axis}' for name in state_names for axis in ('x','y')],
         [(i,j) for i in range(4) for j in range(2)]),
        ('innovation','Невязка, м',('x','y'),[(0,),(1,)]),
    ):
        plt.figure(figsize=(10,4))
        for label,index in zip(labels,indices):
            plt.plot(diagnostics['time'],entries(key,index),label=label)
        plt.xlabel('Время Gazebo, с')
        plt.ylabel(title)
        save(f'diagnostics_{key}.png')

if len(truth)>=2 and {'vx','vy'} <= set(tracking):
    for axis in ('x','y'):
        plt.figure(figsize=(10,4))
        plt.plot(truth['time'],np.gradient(truth[axis],truth['time']),label='Gazebo')
        plt.plot(t,tracking['v'+axis],label='Калман')
        plt.xlabel('Время Gazebo, с')
        plt.ylabel(f'v{axis}, м/с')
        save(f'velocity_{axis}.png')
