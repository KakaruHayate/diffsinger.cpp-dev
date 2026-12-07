import numpy as np, torch, torch.nn.functional as F, os, sys
from ds_paths import checkpoints_dir

# Torch reference for the pitch stage INCLUDING retake inpainting (deployment source semantics).
# ONNX artifacts do not contain the inpaint branch, so this reference is used for keep frames.
CASE = sys.argv[1]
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
R = 64
noise = np.frombuffer(raw[off:off + T * R * 4], dtype=np.float32).reshape(T, R).T.copy()

cond = np.fromfile(os.path.join(CASE, 'ref_pitch_cond.bin'), dtype=np.float32).reshape(T, 384).T
base = np.fromfile(os.path.join(CASE, 'ref_base_pitch.bin'), dtype=np.float32)

sd = {k[len('model.'):]: v.float() for k, v in
      torch.load(os.path.join(checkpoints_dir("1115_variance"), "model_ckpt_steps_44000.ckpt"),
                 map_location='cpu', weights_only=False)['state_dict'].items()}
P = 'pitch_predictor.velocity_fn.'


def velocity(x, cond, step):
    C = 512
    h = F.linear(x.t()[None], sd[P + 'input_projection.weight'], sd[P + 'input_projection.bias'])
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
        o, g = torch.split(y, y.shape[-1] // 2, dim=-1); y = o * F.softsign(g)
        y = F.linear(y, sd[p + '.6.weight'], sd[p + '.6.bias'])
        o, g = torch.split(y, y.shape[-1] // 2, dim=-1); y = o * F.softsign(g)
        y = F.linear(y, sd[p + '.8.weight'], sd[p + '.8.bias'])
        h = h + y
    h = F.layer_norm(h, (C,), sd[P + 'norm.weight'], sd[P + 'norm.bias'], 1e-5)
    h = F.linear(h, sd[P + 'output_projection.weight'], sd[P + 'output_projection.bias'])
    return h[0].t()


steps = 20
dt = 1.0 / steps
ref_delta = pitch - base
ref_norm = ref_delta / 8.0
mask = retake.astype(np.float32)[None, :]           # 1 = regenerate, [1,T]
x = torch.from_numpy(noise).clone()                 # [R,T]
noise_t = torch.from_numpy(noise)
with torch.no_grad():
    for i in range(steps):
        t = i * dt
        v = velocity(x, torch.from_numpy(cond), torch.tensor([t * 1000.0]))
        x = x + v * dt
        t_next = min(t + dt, 1.0)
        path = torch.from_numpy(ref_norm)[None, :] * t_next + noise_t * (1.0 - t_next)
        x = x * mask + path * (1.0 - mask)
y = (x * 8.0).mean(dim=0)
y = torch.where(torch.from_numpy(retake) > 0, y, torch.from_numpy(ref_delta))
y = y.clamp(-12.0, 12.0) + torch.from_numpy(base)
np.ascontiguousarray(y.numpy()).tofile(os.path.join(CASE, 'ref_pitch_pred_inpaint.bin'))
print('[pitch inpaint ref]', CASE, 'range', float(y.min()), float(y.max()))
