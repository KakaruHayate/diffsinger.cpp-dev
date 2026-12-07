import numpy as np, torch, torch.nn.functional as F, os, sys
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT
from ds_paths import checkpoints_dir

CASE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "testdata", "pitch_s1")
raw = open(os.path.join(CASE, 'in.bin'), 'rb').read()
off = 0
def i32():
    global off; v = np.frombuffer(raw[off:off+4], dtype=np.int32)[0]; off += 4; return int(v)
def f32():
    global off; v = np.frombuffer(raw[off:off+4], dtype=np.float32)[0]; off += 4; return float(v)
Tph, T, N = i32(), i32(), i32()
for _ in range(Tph): i32()
for _ in range(Tph): i32()
phd = [i32() for _ in range(Tph)]
nmidi = [f32() for _ in range(N)]
for _ in range(N): i32()
ndur = [i32() for _ in range(N)]
pitch = np.array([f32() for _ in range(T)], np.float32)
expr = np.array([f32() for _ in range(T)], np.float32)
retake = np.array([i32() for _ in range(T)], np.int32)
off += T * 384 * 4
noise = np.frombuffer(raw[off:off + T * 64 * 4], dtype=np.float32).reshape(T, 64).T.copy()

cond = np.fromfile(os.path.join(CASE, 'ref_pitch_cond.bin'), dtype=np.float32).reshape(T, 384).T
base = np.fromfile(os.path.join(CASE, 'ref_base_pitch.bin'), dtype=np.float32)
ref = np.fromfile(os.path.join(CASE, 'ref_pitch_pred.bin'), dtype=np.float32)

sd = {k[len('model.'):]: v.float() for k, v in
      torch.load(os.path.join(checkpoints_dir("1115_variance"), "model_ckpt_steps_44000.ckpt"),
                 map_location='cpu', weights_only=False)['state_dict'].items()}
P = 'pitch_predictor.velocity_fn.'


def velocity(x, cond, step):
    # x: [R,T] tensor; cond: [H,T]; returns [R,T]
    C, R = 512, x.shape[0]
    xx = x.t()[None]                                     # [1,T,R]
    h = F.linear(xx, sd[P + 'input_projection.weight'], sd[P + 'input_projection.bias'])
    cp = F.conv1d(cond[None], sd[P + 'conditioner_projection.weight'],
                  sd[P + 'conditioner_projection.bias'])
    h = h + cp.transpose(1, 2)
    half = C // 2
    emb = np.log(10000) / (half - 1)
    e = step * torch.exp(torch.arange(half, dtype=torch.float32) * -emb)
    e = torch.cat((e.sin(), e.cos()), dim=-1)[None]
    s = F.linear(e, sd[P + 'diffusion_embedding.1.weight'], sd[P + 'diffusion_embedding.1.bias'])
    s = F.linear(F.gelu(s), sd[P + 'diffusion_embedding.3.weight'], sd[P + 'diffusion_embedding.3.bias'])
    h = h + s[:, None, :]
    for l in range(6):
        p = f'{P}residual_layers.{l}.net'
        y = F.layer_norm(h, (C,), sd[p + '.0.weight'], sd[p + '.0.bias'], 1e-5)
        y = F.conv1d(y.transpose(1, 2), sd[p + '.2.weight'], sd[p + '.2.bias'], padding=15,
                     groups=C).transpose(1, 2)
        y = F.linear(y, sd[p + '.4.weight'], sd[p + '.4.bias'])
        out, gate = torch.split(y, y.shape[-1] // 2, dim=-1)
        y = out * F.softsign(gate)
        y = F.linear(y, sd[p + '.6.weight'], sd[p + '.6.bias'])
        out, gate = torch.split(y, y.shape[-1] // 2, dim=-1)
        y = out * F.softsign(gate)
        y = F.linear(y, sd[p + '.8.weight'], sd[p + '.8.bias'])
        h = h + y
    h = F.layer_norm(h, (C,), sd[P + 'norm.weight'], sd[P + 'norm.bias'], 1e-5)
    h = F.linear(h, sd[P + 'output_projection.weight'], sd[P + 'output_projection.bias'])
    return h[0].t()                                      # [R,T]


steps = 1
dt = 1.0 / steps
x = torch.from_numpy(noise).clone()
with torch.no_grad():
    for i in range(steps):
        t = i * dt
        v = velocity(x, torch.from_numpy(cond), torch.tensor([t * 1000.0]))
        print('step', i, 'v mean', float(v.mean()), 'range', float(v.min()), float(v.max()))
        x = x + v * dt
y = (x * 8.0).mean(dim=0)
y = torch.where(torch.from_numpy(retake) > 0, y, torch.from_numpy(pitch - base))
y = y.clamp(-12.0, 12.0) + torch.from_numpy(base)
pred = y.numpy()
print('torch ref vs ONNX: max', np.abs(pred - ref).max(), 'mean', np.abs(pred - ref).mean())
print('ONNX head', ref[:5], 'torch head', pred[:5])
