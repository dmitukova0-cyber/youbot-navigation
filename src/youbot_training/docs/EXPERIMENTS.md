# Три эксперимента KUKA youBot

## Повторно используемые компоненты

Анализ проекта: `src/youbot_training/planning.py` содержит `Grid`, `astar`, `space_time_astar`, `Trajectory`, `segment_safe`; `prediction.py` — `KalmanCV`. Математика этих модулей не изменена. Старые сценарии `real_astar_test.py`, `real_astar_kalman_test.py`, `real_experiment.py`, `test_forward.py` и архивы сохранены.

Существующий `youbot_gazebo/launch/youbot.launch` задаёт старт x=0.2 жёстко. Новый `experiment_gazebo.launch` переиспользует `spawn_youbot.launch`, исходную `youbot_base.urdf.xacro`, настройки контроллеров и robot_state_publisher, но позволяет задавать старт и использует пустой мир. Пол известной площадки 7×6 м создаёт `experiment_scene.py`. Карта заранее известна, это **не обнаружение препятствий датчиком**. Радиус инфляции карты = robot-radius + max-error.

`gazebo_object_tracker.py` используется без изменений как источник ground truth. Он допускает систему `youbot/odom`, совпадающую с world XY для имеющегося planar_move. Для другого драйвера требуется настоящий координатный адаптер. Сценарий создаёт красный геометрический объект 0.4×0.4×1.2 м как упрощённую модель человека, а не модель поведения человека.

Три файла экспериментов имеют собственные циклы. `experiment_common.py` содержит только общие ROS-адаптеры, логирование, ограничение скорости и вспомогательные операции. `experiment_watchdog.py` запускается отдельным процессом; он не зависит от вычислений планировщика.

## Подготовка и запуск Gazebo

Все команды из `~/catkin_ws`. ROS master должен быть локальным, не master физического робота.

```bash
source /opt/ros/noetic/setup.bash
catkin_make
source devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311
unset ROS_IP ROS_HOSTNAME
```

По умолчанию движение отключено, в том числе в launch. `execute:=true` разрешает движение **в симуляции**. Запускайте один сценарий за раз, завершайте его Ctrl+C перед следующим.

### 1. A*: статическое препятствие

```bash
roslaunch youbot_training experiment_1_astar.launch execute:=true rviz:=true
```

`experiment_1_astar.py` строит маршрут один раз существующим `astar`, затем последовательно проходит точки. Синяя коробка (2,0), размер 0.8×1.6 м, перекрывает прямую между A=(0.2,0) и B=(4.2,0). Следование — голономное, с преобразованием мировой скорости в систему базы; разворот робота не требуется.

```bash
roslaunch youbot_training experiment_1_astar.launch execute:=true start_x:=0.2 start_y:=0 goal_x:=4.2 goal_y:=0 obstacle_x:=2 obstacle_y:=0 obstacle_sx:=0.8 obstacle_sy:=1.6 speed:=0.2
```

### 2. Калман: робот идёт прямо, объект рядом

```bash
roslaunch youbot_training experiment_2_kalman.launch execute:=true rviz:=true seed:=42 noise_std:=0.05
```

`experiment_2_kalman.py` следует фиксированному отрезку A–B; `Tracking` обновляет исходный `KalmanCV`, но не меняет этот отрезок и команды движения. Объект движется вдоль x при y=1.5 м. Измерения создаёт отдельный явно синтетический адаптер с гауссовым шумом, стандартным отклонением `noise_std` и фиксированным `seed`. Истина не подаётся напрямую в фильтр. Горизонты записываемых прогнозов: 0, 0.5, 1, 2, 3 с. При изменении A/B оператор должен сохранить пустую полосу движения и боковое разделение: объект по-прежнему идёт вдоль x, y=1.5.

### 3. Пространственно-временной A* + Калман

```bash
roslaunch youbot_training experiment_3_astar_kalman.launch execute:=true rviz:=true
```

`experiment_3_astar_kalman.py` формирует `Trajectory` из оценки координат/скорости `KalmanCV` и передаёт её в существующий `space_time_astar`. План содержит абсолютные времена. Перед исполнением проверяется временная ошибка следования и безопасность ближайшего сегмента относительно свежего прогноза. Во время расчёта, отсутствия плана, устаревания данных или опасной близости запрашивается остановка. Красный объект пересекает маршрут при x=2, начиная с y=-2, со скоростью 0.12 м/с. После y=2.3 он останавливается; CV-прогноз может ошибаться на остановке.

Контрольный запуск в **той же** динамической сцене:

```bash
roslaunch youbot_training experiment_3_astar_kalman.launch execute:=true no_prediction:=true seed:=42
```

Это baseline с неподвижной текущей оценкой препятствия на всём горизонте, тем же пространственно-временным планировщиком и механизмом остановки. Он не является отдельным классическим статическим A*. Для сравнения сохраняйте одинаковыми геометрию, seed, скорости и параметры времени. Из-за асинхронности Gazebo seed не гарантирует побитовую повторяемость. Повторяйте испытания и сравнивайте распределения, не один запуск.

Общие launch-параметры: `gui`, `rviz`, `execute`, `start_x/y`, `goal_x/y`, `speed`, `duration` (предельное **реальное** время процесса), `output`, `seed`, `noise_std`, `object_speed`, `object_x/y`, `obstacle_x/y/sx/sy`. Изменение границ площадки, радиусов, горизонта и шага доступно через CLI Python (`--help`), при этом параметры сцены должны совпадать с параметрами эксперимента.

## ROS topics

| Назначение | Gazebo | Реальный робот |
|---|---|---|
| Одометрия (`nav_msgs/Odometry`) | `/youbot/odom` | `/youbot_base/mecanum_drive_controller/odom` |
| Команды (`geometry_msgs/Twist`) | `/youbot/cmd_vel` | `/youbot_base/mecanum_drive_controller/cmd_vel` |
| Измерение объекта (`PointStamped`) | `/experiment/measurement`, синтетическое | внешний датчик, `--tracking-topic` |
| Истина (`PointStamped`) | `/experiment/truth` | отсутствует без независимой эталонной системы |
| Известная карта (`OccupancyGrid`) | `/map` | карта из CLI, не данные датчика |
| План/траектория/прогноз (`nav_msgs/Path`) | `/experiment/planned`, `/experiment/actual`, `/experiment/prediction` | те же |
| Запрос watchdog (`TwistStamped`) | `/experiment/velocity_request` | тот же |
| Разрешение внешней безопасности (`std_msgs/Bool`) | не требуется | `/experiment/safety_clear`, свежий heartbeat |

`PointStamped` должен иметь ненулевое возрастающее время, конечные координаты и тот же fixed frame, что одометрия. Автоматического TF-переименования нет. `--frame` и `--base-frame` должны точно соответствовать header.frame_id и child_frame_id реальной одометрии; значения real по умолчанию `odom`, `base_link` нужно сверить с роботом. Кватернион одометрии проверяется, поддерживается плоское движение.

## Реальный робот: сначала только без движения

```bash
source /opt/ros/noetic/setup.bash
source devel/setup.bash
export ROS_MASTER_URI=http://192.168.0.12:11311
export ROS_IP=192.168.0.71
python3 src/youbot_training/scripts/experiment_1_astar.py --goal 4.2 0 --max-speed 0.08
python3 src/youbot_training/scripts/experiment_2_kalman.py --goal 4.2 0 --max-speed 0.08 --without-person
python3 src/youbot_training/scripts/experiment_3_astar_kalman.py --goal 4.2 0 --max-speed 0.08 --tracking-topic /person/position
```

Эти команды **не создают издателя команд**, watchdog также не запускается. Для первого эксперимента известная коробка и границы должны соответствовать реальной проверенной площадке. Позиция старта проверяется относительно одометрии, допустимое начальное расхождение 0.3 м. Отсутствие датчика человека не мешает отдельно проверить прямолинейное движение `--without-person`; для качества Калмана нужны записи реальных измерений или внешний датчик.

Только после отдельного разрешения оператора и фактической проверки всех условий пример команды движения в пустой проверенной зоне:

```bash
python3 src/youbot_training/scripts/experiment_1_astar.py --goal 4.2 0 --max-speed 0.08 --execute --zone-confirmed --estop-confirmed --driver-timeout-confirmed
python3 src/youbot_training/scripts/experiment_2_kalman.py --goal 4.2 0 --max-speed 0.08 --without-person --execute --zone-confirmed --estop-confirmed --driver-timeout-confirmed
```

Для второго эксперимента с человеком уберите `--without-person`, добавьте `--sensor-confirmed --tracking-topic /person/position`. Для третьего:

```bash
python3 src/youbot_training/scripts/experiment_3_astar_kalman.py --goal 4.2 0 --max-speed 0.08 --tracking-topic /person/position --execute --zone-confirmed --estop-confirmed --driver-timeout-confirmed --sensor-confirmed
```

Флаги только подтверждают проверенные условия, не создают датчик или аварийную остановку. Во всех real execute режимах независимая система должна регулярно публиковать `Bool(true)` на `/experiment/safety_clear` только когда движение разрешено. При потере heartbeat, `false`, устаревании одометрии/запроса более 0.5 с watchdog выдаёт нули. Не заменяйте систему безопасности ручной постоянной публикацией `true`. При испытании с человеком внешний контур обязан независимо обнаруживать опасную близость и отзывать разрешение. При отсутствии этого оборудования испытание с человеком **не разрешено**.

Watchdog ограничивает модуль скорости, запрещает движение за границами зоны с запасом радиуса, проверяет системы координат и конкурирующих издателей команд через ROS master. Конфликт издателей блокирует его до перезапуска. Угловая скорость всегда нулевая. При завершении эксперимента выдаётся остановка. Потеря компьютера/сети требует независимо проверенного timeout драйвера и аппаратного аварийного останова; Python watchdog этого не заменяет. По умолчанию порог real скорости 0.08 м/с, более высокая скорость отвергается.

## Результаты и графики

Каждый запуск создаёт отдельный каталог `experiment_results/experiment_N_YYYYmmdd_HHMMSS_microseconds` (launch: `~/catkin_ws/experiment_results`).

- `metadata.json`, `map.json`, `summary.json`: параметры, известная карта, результат, длина фактического пути, успешность, время достижения, перепланирования, ожидание, минимальная оценённая дистанция.
- `robot.csv`: время ROS и от старта, XY, yaw, фактические скорости из одометрии в системе базы, команды в системе базы, расстояние до цели, ошибка до ближайшего сегмента текущего плана, расстояние до объекта, номер плана.
- `planning.csv`, `path.csv`: длительность расчёта по perf_counter, длина каждого плана, успешность, использование прогноза, временные точки пути.
- `tracking.csv`, `predictions.csv`, `truth.csv`: измерения, оценки, компоненты скорости, время обновления и частота измерений, прогнозы с target_time и отдельно Gazebo истина. Эти файлы появляются только при наличии соответствующих данных.

```bash
python3 src/youbot_training/scripts/analyze_experiments.py experiment_results/experiment_1_… experiment_results/experiment_2_… experiment_results/experiment_3_… --output experiment_comparison
```

Нужны numpy и matplotlib (`python3-numpy`, `python3-matplotlib`). Графики PNG сохраняются в `plots/` каждого запуска, показатели в `analysis.json`, ошибки будущих прогнозов в `prediction_errors.csv`. Сопоставление по target_time использует только интерполяцию между имеющимися точками истины с разрывом не более 0.2 с. Последние прогнозы без наблюдаемого будущего исключаются, для каждого горизонта сохраняется число сопоставлений. Без истины RMSE не вычисляется. RMSE фильтра сохраняется отдельно по X/Y; RMSE прогноза — евклидова ошибка по горизонту.

Общий каталог сравнения содержит JSON с параметрами каждого запуска и отдельные графики длины пути, времени достижения, ошибки следования, времени планирования, перепланирований и минимальной дистанции. Три научные задачи различаются: сравнение описательное, вывод о превосходстве метода по этим трём разным сценам не обоснован.

Минимальная дистанция в summary/robot — между центром робота и текущей **оценкой** объекта, не гарантированный физический зазор. Скорость одометрии и команда не являются независимым эталоном. CV-прогноз не гарантирует безопасность при внезапной смене движения человека. Число расширений ограничено; отсутствие плана означает остановку. Время ожидания — сумма интервалов с нулевой командой после первого записанного такта (в dry-run это не физическое ожидание). Планы в CSV относятся к центрам клеток; допуск достижения цели 0.08 м.

## Проверки

```bash
PYTHONPATH=src/youbot_training/src python3 -m unittest discover -s src/youbot_training/tests -p test_experiments.py
```

Отчёт фактически выполненных проверок хранится рядом в `EXPERIMENTS_VALIDATION.md`. Физические испытания не проводились.

## Метод потенциальных сил

Модель, команды для экспериментов 2–4 и воспроизведение измерений описаны в [POTENTIAL_PREDICTION.md](POTENTIAL_PREDICTION.md).

## Многообъектный эксперимент 4

См. [конфигурации сцен, запуск и измерения](MULTIOBJECT_EXPERIMENTS.md).
