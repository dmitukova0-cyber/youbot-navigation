import unittest
import numpy as np
from youbot_training.prediction import KalmanCV
class TestKalman(unittest.TestCase):
 def test_velocity(self):
  f=KalmanCV()
  for k in range(200): state=f.update([.5*k*.05,-.2*k*.05],.05)
  np.testing.assert_allclose(state,[4.975,-1.99,.5,-.2],atol=1e-3)
  self.assertGreaterEqual(np.linalg.eigvalsh(f.P).min(),-1e-12)
 def test_reject_invalid(self):
  f=KalmanCV(); f.update([0,0])
  for dt in [0,-1,float('nan')]:
   with self.assertRaises(ValueError): f.update([1,1],dt)
 def test_noise(self):
  rng=np.random.RandomState(42); f=KalmanCV(.1,.0025)
  linear=None; prev=None; le=[]; ke=[]
  for k in range(400):
   truth=np.array([.5*k*.05,-.2*k*.05]); z=truth+rng.normal(0,.05,2)
   x=f.update(z,.05)
   if prev is not None:
    v=(z-prev)/.05; linear=v if linear is None else .3*v+.7*linear
    if k>50:
     future=truth+np.array([.5,-.2])
     le.append(np.sum((z+linear-future)**2)); ke.append(np.sum((x[:2]+x[2:]-future)**2))
   prev=z
  print('1s position RMSE linear / kalman',np.sqrt(np.mean(le)),np.sqrt(np.mean(ke)))
  self.assertLess(np.mean(ke),np.mean(le))
if __name__=='__main__': unittest.main()
