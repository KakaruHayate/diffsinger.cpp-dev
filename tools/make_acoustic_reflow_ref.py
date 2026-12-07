import numpy as np, torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_lynxnet2_case import RefLynxNet2, load_sd
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT
CASE = sys.argv[1]
raw = open(os.path.join(CASE, 'in.bin'), 'rb').read()
T = int(np.frombuffer(raw[4:8], dtype=np.int32)[0])
cond = np.fromfile(os.path.join(CASE, 'ref_condition.bin'), dtype=np.float32).reshape(T, 384).T  # [384,T]
aux = np.fromfile(os.path.join(CASE, 'ref_aux.bin'), dtype=np.float32).reshape(T, 128).T     # [128,T]
rng = np.random.default_rng(123)
noise = rng.standard_normal((128, T)).astype(np.float32)
np.ascontiguousarray(noise.T).tofile(os.path.join(CASE, 'noise.bin'))
sd = load_sd('acoustic')
net = RefLynxNet2(sd, 'diffusion.velocity_fn', 128, 1, 1024, 6, 31, 384, 'softsign').eval()
spec_min, spec_max = -12.0, 0.0
k = (spec_max - spec_min) / 2.0
b = (spec_max + spec_min) / 2.0
depth, steps, tsf = 0.6, 20, 1000.0
t_start = max(1.0 - depth, 0.4)
x = t_start * (torch.from_numpy(aux) - b) / k + (1.0 - t_start) * torch.from_numpy(noise)
dt = (1.0 - t_start) / steps
with torch.no_grad():
    for s in range(steps):
        t = torch.tensor([(s * dt + t_start) * tsf], dtype=torch.float32)
        v = net(x[None, None, :, :], torch.from_numpy(cond)[None], t)[0, :, 0, :]
        x = x + v * dt
mel = x * k + b
np.ascontiguousarray(mel.T).tofile(os.path.join(CASE, 'ref_mel.bin'))
print('[acoustic ref] ref_mel', tuple(mel.shape), 'range', float(mel.min()), float(mel.max()))


