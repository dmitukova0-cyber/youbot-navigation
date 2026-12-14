#!/usr/bin/env python3
import sys
from pathlib import Path
from python_qt_binding.QtWidgets import QApplication
from python_qt_binding.QtCore import QTimer
from rviz import bindings as rviz
app=QApplication(sys.argv)
frame=rviz.VisualizationFrame()
frame.initialize()
config=rviz.Config()
root=Path(__file__).resolve().parents[1]
rviz.YamlConfigReader().readFile(config,str(root/'config/planning.rviz'))
frame.load(config)
frame.resize(1200,800)
frame.show()
def capture():
 ok=frame.grab().save(str(root/'validation/rviz.png'))
 print('RViz screenshot saved:',ok,flush=True)
 app.quit()
QTimer.singleShot(9000,capture)
app.exec_()
