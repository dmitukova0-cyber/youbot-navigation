
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path.home() / "catkin_ws/experiment_results"
folder = max(root.glob("experiment_1_*"), key=lambda p: p.stat().st_mtime)

def read_xy(filename):
    with open(folder / filename) as f:
        reader = csv.DictReader(f)
        print(filename, "Столбцы:", reader.fieldnames)
        rows = list(reader)

    def column(key):
        names = reader.fieldnames
        for name in names:
            if name.strip().lower() == key:
                return name
        for name in names:
            if name.strip().lower().endswith("_" + key):
                return name
        raise ValueError(f"Не найден столбец {key} в {filename}")

    return (
        [float(r[column("x")]) for r in rows],
        [float(r[column("y")]) for r in rows]
    )

rx, ry = read_xy("robot.csv")
px, py = read_xy("path.csv")

plt.figure(figsize=(9, 7))
plt.plot(px, py, "--", label="Маршрут A*", linewidth=2)
plt.plot(rx, ry, label="Фактическая траектория", linewidth=2)
plt.scatter(rx[0], ry[0], label="Старт", s=90)
plt.scatter(rx[-1], ry[-1], marker="x", label="Финиш", s=90)

plt.xlabel("X, м")
plt.ylabel("Y, м")
plt.title("Эксперимент №1 — движение по A*")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()

output = folder / "trajectory_xy.png"
plt.savefig(output, dpi=200)
plt.show()

print("График сохранён:", output)
