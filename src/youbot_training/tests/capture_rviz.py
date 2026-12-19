#!/usr/bin/env python3
"""Capture an RViz configuration from a live ROS master."""
import argparse
from pathlib import Path

from python_qt_binding.QtWidgets import QApplication
from python_qt_binding.QtCore import QTimer
from rviz import bindings as rviz


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=root/'config/planning.rviz')
    parser.add_argument('--output',type=Path,default=root/'validation/rviz.png')
    parser.add_argument('--seconds',type=int,default=9)
    args = parser.parse_args()
    app = QApplication([])
    frame = rviz.VisualizationFrame()
    frame.initialize()
    config = rviz.Config()
    rviz.YamlConfigReader().readFile(config,str(args.config))
    frame.load(config)
    frame.resize(1200,800)
    frame.show()

    def capture():
        # Захватываем нативное окно целиком, включая область OpenGL.
        pixmap = frame.windowHandle().screen().grabWindow(int(frame.winId()))
        ok = pixmap.save(str(args.output))
        print('RViz screenshot saved:',ok,flush=True)
        app.exit(0 if ok else 1)

    QTimer.singleShot(1000*args.seconds,capture)
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
