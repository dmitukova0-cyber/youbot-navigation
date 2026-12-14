import os, subprocess, signal, time, xmlrpc.client
from pathlib import Path
class Harness:
 def __init__(self,name,port=11321):
  import socket
  def free_port():
   with socket.socket() as s:
    s.bind(("127.0.0.1",0)); return s.getsockname()[1]
  port=free_port()
  os.environ['ROS_MASTER_URI']='http://localhost:'+str(port)
  os.environ['GAZEBO_MASTER_URI']='http://localhost:'+str(free_port())
  self.processes=[]
  out=Path(__file__).resolve().parents[1]/'validation'; out.mkdir(exist_ok=True)
  self.log=open(str(out/(name+'.log')),'w')
  self.start(['roscore','-p',str(port)])
  deadline=time.monotonic()+20
  while True:
   try: xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI']).getUri('test'); break
   except OSError:
    if time.monotonic()>deadline: self.close(); raise RuntimeError('master timeout')
    time.sleep(.1)
 def start(self,args):
  p=subprocess.Popen(args,stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
  self.processes.append(p); return p
 def close(self):
  for p in reversed(self.processes):
   if p.poll() is None:
    os.killpg(p.pid,signal.SIGINT)
    try: p.wait(timeout=25)
    except subprocess.TimeoutExpired:
     os.killpg(p.pid,signal.SIGTERM); p.wait(timeout=10)
  self.log.close()
