from ros_harness import Harness
import time,os,subprocess,json,xmlrpc.client
from pathlib import Path
h=Harness('rviz_demo')
root=Path(__file__).resolve().parents[1]
try:
 h.start(['roslaunch','youbot_training','space_time_planning.launch','gui:=false','rviz:=false','execute:=false'])
 time.sleep(12)
 capture=h.start(['python3',str(root/'tests/capture_rviz.py')])
 capture.wait(timeout=30)
 assert capture.returncode==0
 assert (root/'validation/rviz.png').exists()
 graph=xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI']).getSystemState('audit')
 (root/'validation/ros_graph.json').write_text(json.dumps(graph,indent=2))
 graph_app=h.start(['rosrun','rqt_graph','rqt_graph'])
 time.sleep(3)
 print('RViz rendered; rqt_graph running:',graph_app.poll() is None,flush=True)
finally: h.close()
