# Испытания на реальном youBot

Локальный отчёт проверок: [REAL_TESTS_VALIDATION.md](REAL_TESTS_VALIDATION.md).

Робот в процессе разработки не подключался и не двигался. Ниже команды для оператора, а не подтверждение готовности аппаратуры. Сначала dry-run. Все команды SSH выполняет оператор после проверки настроек.

## Что переиспользуется

| Модуль | Применение |
|---|---|
| `src/youbot_training/planning.py: Grid, astar` | Тот же A*, который вызывает `astar_planner.py`; unknown и занятые клетки непроходимы, препятствия расширяются |
| `planning.py: space_time_astar, Trajectory, segment_safe` | Тот же пространственно-временной поиск, что в `space_time_astar.py`; реальные прогнозы передаются аргументом `trajectories` |
| `src/youbot_training/prediction.py: KalmanCV` | Тот же фильтр, что в `kalman_predictor.py`: состояние препятствия `[x,y,vx,vy]`, не локализация робота |
| `scripts/lidar_object_tracker.py` | Запускается отдельно: один объект известного размера внутри ROI, `/tracked_object/position` |
| `follow_waypoints.py` | Адаптировано преобразование ошибки из фиксированной системы в систему робота и пропорциональное голономное управление |
| `timed_path_follower.py` | Адаптированы интерполяция маршрута по времени, feed-forward + обратная связь и `segment_safe` |
| `lidar_points.py` | Сохранён принцип отбора конечных дальностей в диапазоне датчика |

Математика исходных модулей не изменена. Новые entrypoints вызывают общий `real_experiment.py`. Отдельный `real_velocity_watchdog.py` ограничивает команды и прекращает их при устаревании запросов/датчиков. `analyze_real_tests.py` работает офлайн без ROS.

Исходные launch-файлы запускают Gazebo, создают демонстрационные объекты и иногда включают движение по умолчанию; для этих испытаний **не использовать**. В старом `test_forward.py` аппаратный topic `/youbot_base/mecanum_drive_controller/cmd_vel`; в остальных контроллерах используется `/youbot/cmd_vel`. Это разные интерфейсы. Новые тесты требуют явные topics. `test_forward.py` и архив `audit_before_prediction` не изменены.

## Обязательные условия и ограничения

Нужна существующая OccupancyGrid-карта в **той же фиксированной системе**, что `Odometry.header.frame_id`. Скан по TF на время измерения переводится в эту систему. Автоматической локализации по карте здесь нет. Если карта в `map`, а одометрия в `odom`, сначала нужна проверенная система локализации/адаптер, публикующий согласованную позу; простое переименование frame недопустимо. Нельзя ставить фиктивную тождественную TF между `map` и `odom`. Без карты запуск только ожидает данные до timeout; картографирование неизвестной комнаты не реализовано.

Карта должна быть предварительно проверенной и задавать ограниченную известную область; unknown запрещён. Текущие LiDAR-точки добавляются в карту на каждом планировании. Между планированиями действует общая остановка при близком отражении. Карта, траектория и длина пути используют метры; ROS stamps — секунды ROS wall time. Лимит длительности и watchdog используют monotonic time. `/use_sim_time=true` запрещён.

`--base-frame` должен совпадать с `Odometry.child_frame_id` и системой, в которой драйвер понимает скорости. Скорости берутся из `Odometry.twist`, команды отдельно. Поля cmd_* фиксируют запросы экспериментального адаптера; watchdog может подавить их при нарушении условий. Для независимого аудита аппаратного выхода дополнительно записывать реальный cmd_vel через rosbag. Если драйвер не заполняет twist, эти поля нельзя считать измеренными скоростями: проверить источник до испытания. Качество этих скоростей зависит от драйвера: это не независимая внешняя метрология.

По умолчанию: скорость ≤0.08 м/с, угловая ≤0.15 рад/с (адаптер удерживает текущий yaw и выдаёт нулевую угловую), radius=0.4 м, max tracking error=0.12 м, stop range=0.55 м, freshness=0.35 с, длительность=120 с. Эти значения — начальные параметры, а не измеренные характеристики youBot. Сверить габариты с установленной нагрузкой, тормозной путь, положение датчика и максимальную задержку. Stop-distance — дальность **от LiDAR**, не зазор от корпуса. Планировщик расширяет препятствия на robot-radius + max-error.

Перед `--execute` требуется `--sensor-coverage-confirmed`: оператор проверил, что LiDAR видит всю зону возможного движения и торможения корпуса. Один передний сканер может не видеть боковое/заднее препятствие при голономном движении. Если полного покрытия нет, данный режим физического испытания не разрешать; нужна подходящая конфигурация датчиков/ограниченный испытательный стенд. Пустой или полностью inf-скан не разрешает движение.

Трекер НЕ является общим детектором движущихся объектов: выбирает крупнейший кластер известного размера в ROI и корректирует его видимый центр. Не классифицирует объект как динамический и не даёт устойчивых ID. Для эксперимента №2 необходим один непрерывно наблюдаемый контролируемый объект известного размера, без смены объекта/перекрытий в ROI. Пропажа измерений останавливает тест; скорости — оценки Калмана, а не независимые измерения. Многобъектная задача здесь не поддержана; число отслеживаемых объектов при валидных данных равно одному. Оценки центра и ошибок условны при выполнении этих ограничений.

Прогноз Калмана формируется на horizon+lead+запас, передаётся в `space_time_astar`, затем проверяется для ближайшего участка `segment_safe`. Отсутствие безопасного пути означает остановку и повторный поиск, не движение прямо к цели. Временной маршрут требует соблюдения расписания; при ошибке >max-error испытание завершается. Период перепланирования для временного маршрута равен lead+replan-period, чтобы оставалось время исполнения после ожидания начала. Если планирование дольше срока актуальности входов, ненулевая команда не выдаётся.

Отдельный watchdog переживает зависание/убийство экспериментального процесса и потерю потока запросов. Он должен работать **на роботе**. Он не защищает от остановки собственного процесса, отказа ROS/драйвера или питания. До движения проверить штатный timeout драйвера, который останавливает базу при прекращении `cmd_vel`. Не выдумывать имя этого параметра: оно зависит от установленного драйвера. Запуск watchdog требует `--driver-timeout-confirmed`. Только watchdog должен публиковать в аппаратный topic; отключить конкурирующие контроллеры/teleop. Аппаратная аварийная остановка и оператор необходимы на стенде.

## Зависимости и перенос

На роботе: Ubuntu 20.04, Python 3.8, ROS Noetic, `rospy`, `geometry_msgs`, `sensor_msgs`, `nav_msgs`, `tf`, `tf2_ros`, `tf2_geometry_msgs`, NumPy. Gazebo и Matplotlib для новых onboard-скриптов не нужны. Полный catkin-пакет содержит старые Gazebo-зависимости, поэтому ниже используется изолированная копия без сборки всего workspace. На компьютере для анализа: Python 3, NumPy и Matplotlib.

Установка только вручную, если проверка импортов сообщает об отсутствии пакетов:

```bash
# На роботе, при необходимости и после проверки apt-источников ROS Noetic:
sudo apt-get install python3-numpy ros-noetic-rospy ros-noetic-geometry-msgs ros-noetic-nav-msgs ros-noetic-sensor-msgs ros-noetic-tf ros-noetic-tf2-ros ros-noetic-tf2-geometry-msgs
# На компьютере для анализа:
sudo apt-get install python3-matplotlib python3-numpy
```

С компьютера передать исходный пакет в отдельную директорию без перезаписи рабочего пакета робота:

```bash
ssh youbot3@192.168.0.13 'mkdir -p ~/real_navigation_tests'
rsync -av --exclude=__pycache__ ~/catkin_ws/src/youbot_training/ youbot3@192.168.0.13:~/real_navigation_tests/youbot_training/
ssh -t youbot3@192.168.0.13
```

Дальнейшие команды выполнять в открытой оболочке робота:

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
export PYTHONPATH="$HOME/real_navigation_tests/youbot_training/src${PYTHONPATH:+:$PYTHONPATH}"
export REAL_SCRIPTS="$HOME/real_navigation_tests/youbot_training/scripts"
python3 -c 'import rospy, tf, tf2_ros, tf2_geometry_msgs, numpy; from youbot_training.planning import astar, space_time_astar; from youbot_training.prediction import KalmanCV; from youbot_training.real_experiment import run; print("imports OK")'
rosparam get /use_sim_time  # Отсутствие параметра означает стандартное false.
rosnode list
rostopic list -v
rosservice call /rosout/get_loggers '{}'
```

Если ROS master недоступен, проверить штатный запуск драйвера по документации установленной системы. Здесь нет подтверждённого имени аппаратного launch-файла; не запускать симуляционные launch-файлы вместо драйвера.

Задать подтверждённые значения. `read` специально не подставляет предположения о реальной конфигурации:

```bash
read -r -p 'LaserScan topic: ' SCAN_TOPIC
read -r -p 'Odometry topic: ' ODOM_TOPIC
read -r -p 'OccupancyGrid topic: ' MAP_TOPIC
read -r -p 'Аппаратный Twist cmd_vel topic: ' CMD_TOPIC
read -r -p 'Odometry child_frame_id / система команд базы: ' BASE_FRAME
read -r -p 'Фиксированная система карты и odometry header: ' FIXED_FRAME
read -r -p 'Координата цели X, м: ' GOAL_X
read -r -p 'Координата цели Y, м: ' GOAL_Y
read -r -p 'ID протокола сценария, одинаковый для сравнимых запусков: ' SCENARIO
rostopic type "$SCAN_TOPIC"  # sensor_msgs/LaserScan
rostopic type "$ODOM_TOPIC"  # nav_msgs/Odometry
rostopic type "$MAP_TOPIC"   # nav_msgs/OccupancyGrid
rostopic type "$CMD_TOPIC"   # geometry_msgs/Twist
rostopic echo -n 1 "$ODOM_TOPIC"
rostopic echo -n 1 "$SCAN_TOPIC/header"
rostopic echo -n 1 "$MAP_TOPIC/info"
rostopic echo -n 1 "$MAP_TOPIC/header"
rostopic hz "$SCAN_TOPIC"
# Ctrl+C после проверки частоты; затем:
rostopic hz "$ODOM_TOPIC"
# Ctrl+C; проверить TF, указав реальный scan frame:
read -r -p 'LaserScan header.frame_id: ' SCAN_FRAME
rosrun tf tf_echo "$FIXED_FRAME" "$SCAN_FRAME"
# Ctrl+C
rostopic info "$CMD_TOPIC"  # Проверить подписчика-драйвер и отсутствие конкурирующих издателей.
```

Определить общие аргументы в этой же bash-оболочке:

```bash
COMMON=(--goal "$GOAL_X" "$GOAL_Y" --base-frame "$BASE_FRAME" --scan-topic "$SCAN_TOPIC" --odom-topic "$ODOM_TOPIC" --map-topic "$MAP_TOPIC" --scenario "$SCENARIO" --output "$HOME/test_results" --max-speed 0.08 --max-angular 0.15 --robot-radius 0.4 --stop-distance 0.55 --sensor-timeout 0.35 --duration 120)
python3 "$REAL_SCRIPTS/real_astar_test.py" "${COMMON[@]}" --dry-run
```

Dry-run не создаёт издатель команд, даже нулевых. Он слушает реальные данные, планирует и регистрирует наблюдаемую траекторию; сам робот не должен перемещаться от других программ. Достижение цели в dry-run не считается физическим испытанием. Нет карты/датчика — предупреждения, пустые CSV и timeout в summary.

## Калман: настройка одного реального объекта

ROI и размер задать по измерениям стенда. Значения из Gazebo не переносить автоматически:

```bash
read -r -p 'ROI xmin (м): ' ROI_XMIN
read -r -p 'ROI xmax (м): ' ROI_XMAX
read -r -p 'ROI ymin (м): ' ROI_YMIN
read -r -p 'ROI ymax (м): ' ROI_YMAX
read -r -p 'Размер объекта (м): ' OBJECT_SIZE
python3 "$REAL_SCRIPTS/lidar_object_tracker.py" _fixed_frame:="$FIXED_FRAME" "_roi:=[$ROI_XMIN,$ROI_XMAX,$ROI_YMIN,$ROI_YMAX]" _object_size:="$OBJECT_SIZE" /youbot/scan_front:="$SCAN_TOPIC"
```

Трекер не отправляет команды базе. В другой SSH-оболочке повторить `source`, `PYTHONPATH`, переменные и COMMON (переменные между терминалами не переносятся). Проверить:

```bash
rostopic echo -n 1 /tracked_object/position
rostopic hz /tracked_object/position
# Ctrl+C
python3 "$REAL_SCRIPTS/real_astar_kalman_test.py" "${COMMON[@]}" --dry-run --horizon 20 --lead 1 --step 0.2
```

Если расстояние/скорость требуют более 20 секунд, увеличить horizon (но это увеличивает поиск). Размер объекта/combined radius проверить: `--object-radius` задаёт радиус описывающего круга с запасом, не размер стороны. До физических испытаний проверить правдоподобность положений, скоростей и прогнозов по сохранённым данным, в том числе на неподвижном роботе.

## Физический запуск — только оператором после проверки стенда

В отдельной onboard SSH-оболочке (тот же source и переменные) запустить watchdog. Флаги подтверждают уже выполненные проверки, не заменяют их:

```bash
python3 "$REAL_SCRIPTS/real_velocity_watchdog.py" --execute --driver-timeout-confirmed --base-frame "$BASE_FRAME" --cmd-topic "$CMD_TOPIC" --scan-topic "$SCAN_TOPIC" --odom-topic "$ODOM_TOPIC" --timeout 0.35 --max-speed 0.08 --max-angular 0.15 --stop-distance 0.55
```

Watchdog после запуска публикует нулевые команды до валидного запроса. Не запускать его для dry-run. Для сохранения независимости процессов можно использовать отдельную сессию `tmux` на роботе, если он установлен. Если SSH завершает watchdog, штатный timeout драйвера обязан остановить базу.

В основной оболочке выбрать **одну** команду:

```bash
# Эксперимент 1 — A*:
python3 "$REAL_SCRIPTS/real_astar_test.py" "${COMMON[@]}" --execute --sensor-coverage-confirmed
# Эксперимент 2 — A* + Калман, при работающем трекере:
python3 "$REAL_SCRIPTS/real_astar_kalman_test.py" "${COMMON[@]}" --execute --sensor-coverage-confirmed --horizon 20 --lead 1 --step 0.2
```

Ctrl+C в эксперименте прекращает запросы и записывает summary. При опасности использовать аппаратную остановку; watchdog должен остановить выход при отсутствии запросов не позже timeout + одного цикла (25 мс), с дополнительной задержкой ROS/драйвера/торможения. Потеря датчиков после их получения завершает тест. Для возобновления требуется новый запуск. По окончании остановить watchdog Ctrl+C и трекер Ctrl+C. Не оставлять другие источники команд активными.

Исходная команда `ssh ... python3 - < файл` для этих тестов недостаточна: импортируется пакет и необходим независимый watchdog. Использовать перенос и запуск по пути выше. При использовании `rosrun` локально после `catkin_make` новые entrypoints также устанавливаются, но для onboard-проверки сборка всего пакета не требуется.

## Файлы результатов и анализ на компьютере

```text
test_results/{astar,astar_kalman}_YYYYMMDD_HHMMSS_microseconds/
  metadata.json      параметры, topics, scenario, frame, resolution, execute, synthetic, state
  summary.json       результат, длительность, длина, числа планирований/изменений/остановок
  data.csv           time, elapsed, x/y/yaw, vx/vy/wz odometry, cmd_vx/vy/wz, расстояния, ошибка, plan_id, status
  path.csv           plan_id, time создания, target_time (только временной путь), x/y
  events.csv         время и причина завершения/аварийной остановки
  planning.csv       время/длина каждого поиска, prediction_used, длительность прогноза, success
  obstacles.csv      измеренный центр и Kalman x/y/vx/vy одного ROI-объекта (пуст в A*)
  scan_obstacles.csv time скана, x/y всех наблюдавшихся отражений в фиксированной системе
  lidar.csv          time, frame, геометрия скана, диапазон, полный ranges в JSON-строке
  map.json           исходная карта, origin и данные занятости
  predictions.csv    только Калман: issue time, target_time, track_id, x/y
```

Пустое поле CSV означает отсутствие данных, не ноль. В dry-run команды пустые. Нечисловые дальности LiDAR сохраняются строками `inf`, `nan`, `-inf`; это исходные специальные значения датчика. Время измерения не подменяется временем получения. Оси фактических скоростей — `Odometry.child_frame_id`. Полная карта сохраняется при первом получении; дополнительные отражения сохраняются отдельно. После ошибки ожидания map.json может отсутствовать. CSV сбрасываются на диск после строк; summary при SIGKILL/потере питания не гарантируется. Незавершённый каталог анализировать только после проверки целостности.

На компьютере:

```bash
mkdir -p ~/catkin_ws/test_results
rsync -av youbot3@192.168.0.13:~/test_results/ ~/catkin_ws/test_results/
cd ~/catkin_ws
# Автоматически сохранить PNG для всех выбранных запусков и сравнительную таблицу:
python3 src/youbot_training/scripts/analyze_real_tests.py test_results/astar_* --output test_results/comparison
# Проверить анализ на отдельном синтетическом наборе:
python3 src/youbot_training/scripts/analyze_real_tests.py --demo /tmp/youbot_demo_results --output /tmp/youbot_demo_comparison
```

В glob `astar_*` входят оба алгоритма. Для ручного выбора передать конкретные каталоги аргументами. Не включать `comparison` как входной каталог. Результаты анализа: PNG внутри каждого запуска, `analysis.json`, при наличии совпадений `prediction_matches.csv`; в output — `comparison.csv`, сравнительные PNG и `report.txt`. Графики строятся в headless backend Agg. Не требуются GUI/ROS на компьютере анализа.

Для отсутствующих показателей PNG содержит `No available measurements`, а `analysis.json` перечисляет такие графики. График obstacle_prediction показывает X и Y прогноза и последующего измерения во времени; полная двумерная ошибка приведена в prediction_error и CSV совпадений. Прогноз на t+dt сопоставляется с более поздним измерением в пределах ±0.05 с, без экстраполяции отсутствующих измерений. Сопоставление условно достоверно только при одном непрерывном объекте ROI.

`planned_length` — длина первого непустого плана; остальные длины в planning.csv. `actual_length` — сумма приращений одометрии. Время достижения цели включает ожидание данных и планирование; для неуспешных запусков оно отсутствует. Средняя скорость — среднее нормы доступных odometry.twist. Минимальная дистанция — минимальная конечная дальность LiDAR, не зазор от корпуса. Число обновлений Калмана и изменений маршрута в summary. Разные метрики скорости и временные расходы нельзя смешивать.

Для корректного сравнения повторить **оба** алгоритма на одном протоколе динамического препятствия (A* без Калмана также допускается в этом сценарии, с реактивной остановкой по LiDAR), одной карте, цели, начальной позе, скорости и настройках. Задать одинаковый `--scenario`; записывать параметры протокола, порядок/повторение и условия освещения/окклюзии в журнале оператора. Чередовать алгоритмы и сделать несколько повторов. Сводка группирует по scenario, algorithm, synthetic и execute; mean/std/n вычисляются по доступным значениям, std отсутствует при n<2; успешные запуски считаются отдельно. Одинаковый scenario сам по себе не проверяет идентичность условий — параметры сверять по metadata. Сравнение статического и динамического сценариев не доказывает преимущества алгоритма. Одного запуска недостаточно. Демонстрационные данные и dry-run не объединяются с физическими результатами.

## Локальные проверки без робота

```bash
cd ~/catkin_ws
export PYTHONPATH="$PWD/src/youbot_training/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -m unittest discover -s src/youbot_training/tests -p test_real_experiment.py -v
python3 -m py_compile src/youbot_training/src/youbot_training/real_experiment.py src/youbot_training/scripts/real_astar_test.py src/youbot_training/scripts/real_astar_kalman_test.py src/youbot_training/scripts/real_velocity_watchdog.py src/youbot_training/scripts/analyze_real_tests.py
```
