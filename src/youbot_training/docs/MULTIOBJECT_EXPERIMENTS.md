# Многообъектные эксперименты KUKA youBot в Gazebo

Эксперимент 4 запускает восемь сцен. Исходная конфигурация выбирается через `scene:=original`. Остальные сцены читают `config/scenes.json`. Каждый физический прямоугольник задаётся как `[x, y, ширина, высота]` в метрах. Ключ `objects` содержит независимые модели с именем, маршрутом `[секунды, x, y]` и необязательной задержкой. Параметр `seed` передаётся Gazebo и задаёт воспроизводимое фазовое смещение до 0,15 с для новых маршрутов. Движение объектов строится по заданным точкам, линейным отрезкам и квадратичным переходам около поворотов. Совпадающие точки дают запланированную стоянку.

| Сцена | Статика | Объекты и характер движения |
| --- | ---: | --- |
| `original` | 1 | Штатное поперечное пересечение |
| `near_wall` | 1 | Приближение к стене, поворот и движение вдоль неё |
| `corridor` | 6 | Встречное движение, перекрытие узкой части и разъезд после ухода в широкий карман |
| `multi_static` | 4 | Один поперечный объект между разнесёнными блоками |
| `two_dynamic` | 1 | Два независимых пересечения с разной фазой |
| `multi_dynamic` | 1 | Встречный объект, пересечение и изменение направления |
| `complex` | 6 | Две стены, четыре блока, три объекта и альтернативные обходы |
| `occlusion` | 1 | Экран кратковременно закрывает пересекающий объект |

Одни и те же физические границы используются в Gazebo, для карты и для фильтрации статических отражений. Карта планировщика расширяет занятые клетки на защитный радиус робота. Предиктор получает границы физических блоков и радиус объекта отдельно. Эксперимент 4 использует круговой LiDAR 10 Гц с дальностью 5,6 м. Исходная геометрия и маршрут объекта сохраняются. Для сравнения с прежним передним сканом доступен параметр `lidar_layout:=front`. Для обоих вариантов применяются те же правила хранения потерянного трека. Передний датчик может удерживать робота в ожидании после выхода объекта из поля зрения. Все режимы внутри одной сцены используют одинаковые параметры датчика и защитные расстояния.

## Навигация

ROS-узел `lidar_multi_tracker` преобразует лучи к `youbot/odom` на времени скана. Он удаляет отражения от известных неподвижных поверхностей, выделяет кластеры и оценивает центр каждого по видимым граням. `TrackSet` выполняет глобальное сопоставление венгерским методом с воротами расстояния и ковариации. Каждый ID имеет собственный `KalmanCV`, историю скоростей, ковариацию и время измерения. Сопоставление применяет только измерения LiDAR.

После краткого пропуска сохраняется прогноз с увеличенным запасом. После длительной потери сохраняется защитная область с дополнительным радиусом 0,6 м. Она снимается после трёх новых сканов, в которых лучи подтверждают свободное пространство по всей области с учётом запаса. После такого подтверждения завершённый ID исключается из сопоставления. При повторном обнаружении окклюдированного объекта активный ID сохраняется, если измерение проходит ворота. Контроллер отменяет движение при просроченных данных на стенном или ROS-времени. watchdog ограничивает скорость и проверяет одометрию независимо от планировщика.

Space-Time A* получает все активные траектории и индивидуальный запас каждой. Нижняя оценка стоимости вычисляется обратным поиском по неподвижной карте с теми же дискретными затратами перемещения. Поиск проверяет столкновения на непрерывных сегментах. В эксперименте 4 маршрут отбрасывается после дедлайна и проверяется ещё раз по свежим траекториям при активации. Эксперименты 1, 2, 3 и 3.1 остаются доступны через прежние launch-файлы. Обычный A* используется в эксперименте 1.

Калман экстраполирует `p(t)=p₀+v₀t`. Потенциальная модель добавляет к восстановлению предпочтительной скорости отталкивание от физических поверхностей. Математические параметры приведены в [POTENTIAL_PREDICTION.md](POTENTIAL_PREDICTION.md). Режим `no_prediction:=true` использует текущую позицию каждого активного объекта.

## Сборка и запуск

```bash
cd ~/catkin_ws
source /opt/ros/noetic/setup.bash
catkin_make --pkg youbot_training
source devel/setup.bash

roslaunch youbot_training experiment_4_astar_kalman_lidar.launch scene:=original prediction_method:=potential execute:=true gui:=true rviz:=true
roslaunch youbot_training experiment_4_astar_kalman_lidar.launch scene:=near_wall prediction_method:=potential execute:=true gui:=true rviz:=true
roslaunch youbot_training experiment_4_astar_kalman_lidar.launch scene:=corridor prediction_method:=potential execute:=true gui:=true rviz:=true
roslaunch youbot_training experiment_4_astar_kalman_lidar.launch scene:=multi_static prediction_method:=potential execute:=true gui:=true rviz:=true
roslaunch youbot_training experiment_4_astar_kalman_lidar.launch scene:=two_dynamic prediction_method:=potential execute:=true gui:=true rviz:=true
roslaunch youbot_training experiment_4_astar_kalman_lidar.launch scene:=multi_dynamic prediction_method:=potential execute:=true gui:=true rviz:=true
roslaunch youbot_training experiment_4_astar_kalman_lidar.launch scene:=complex prediction_method:=potential execute:=true gui:=true rviz:=true
roslaunch youbot_training experiment_4_astar_kalman_lidar.launch scene:=occlusion prediction_method:=potential execute:=true gui:=true rviz:=true
```

Запускайте команды по одной. Для второго метода укажите `prediction_method:=kalman`, для стационарного режима задайте `no_prediction:=true`. Для своей сцены можно указать `scene_file:=/absolute/path/scenes.json`, `start_x`, `start_y`, `goal_x` и `goal_y`. При изменении `map_bounds` согласуйте область `lidar_bounds` в формате YAML. В RViz слои Kalman forecasts и Potential-force forecasts отображают оба прогноза независимо от режима управления. Для кругового датчика включите слой Surround LiDAR в панели Displays. Для переднего датчика используется слой Front LiDAR.

## Пакетный запуск и анализ

```bash
python3 src/youbot_training/tests/run_scene_matrix.py \
  --duration 120 --output experiment_results_goal/matrix_42

python3 src/youbot_training/tests/run_scene_matrix.py \
  --scenes original near_wall multi_dynamic complex \
  --methods kalman potential --seeds 101 202 303 \
  --duration 120 --output experiment_results_goal/repeats

python3 src/youbot_training/scripts/analyze_scene_matrix.py \
  experiment_results_goal/matrix_42 experiment_results_goal/repeats \
  --output experiment_results_goal/comparison
```

Каждый ходовой запуск создаёт каталог с launch-командой, журналом Gazebo, метаданными, ROS-измерениями, прогнозами, планами и итогом. Аудит по фактическому положению моделей сохраняет дистанции, нарушения защитных расстояний и контакты Gazebo. Анонимные ID связываются с именами моделей только офлайн. RMSE рассчитывается отдельно по объектам и горизонтам. ADE и FDE используют общий набор горизонтов до 3 с. Время вычислений анализируется по медиане, среднему, p95 и максимуму. Исходные данные каждого запуска сохраняются отдельно, включая аварийные завершения.

```bash
python3 -m unittest discover -s src/youbot_training/tests -p test_multitrack.py
YOUBOT_ROS_TEST_PORT=11341 YOUBOT_GAZEBO_TEST_PORT=11351 YOUBOT_VALIDATION_DIR="$(mktemp -d)" \
  python3 src/youbot_training/tests/test_gazebo_integration.py potential lidar
```
