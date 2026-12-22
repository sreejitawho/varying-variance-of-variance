import numpy as np
list = np.array([1,2,43,23,4,1,35,65,43,7,58,89,43,63,16,5,7,8])
rng = np.random.default_rng()
random = rng.choice(list, size = 5)

print(random)

