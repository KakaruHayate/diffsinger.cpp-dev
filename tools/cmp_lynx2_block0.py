import numpy as np, torch, torch.nn.functional as F, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_lynxnet2_case import RefLynxNet2, load_sd  # noqa: E402
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT

CASE = os.path.join(REPO_ROOT, "testdata", "lynx2_acoustic")
PREFIX, KIND, IN_DIMS, CHANNELS = 'diffusion.velocity_fn', 'acoustic', 128, 1024
raw = open(os.path.join(CASE, 'in.bin'), 'rb').read()
T = np.frombuffer(raw[:4], dtype=np.int32)[0]
step = float(np.frombuffer(raw[4:8], dtype=np.float32)[0])
IN = IN_DIMS
spec = np.frombuffer(raw[8:8 + IN * T * 4], dtype=np.float32).reshape(T, IN).T.copy()
cond = np.frombuffer(raw[8 + IN * T * 4:8 + IN * T * 4 + 384 * T * 4], dtype=np.float32).reshape(T, 384).T.copy()
sd = load_sd(KIND)
m = RefLynxNet2(sd, PREFIX, IN_DIMS, 1, CHANNELS, 1, 31, 384, 'softsign').eval()
ST = os.path.join(CASE, 'stages')

def cmp(name, ref):  # ref [C,T]
    got = np.fromfile(os.path.join(ST, name + '.f32'), dtype=np.float32).reshape(T, ref.shape[0]).T
    d = np.abs(got - ref)
    print(f'{name:8s} max={d.max():.4e} corr={np.corrcoef(got.ravel(), ref.ravel())[0,1]:.6f}')

with torch.no_grad():
    x = m.lin('input_projection', torch.from_numpy(spec.T)[None])
    cp = F.conv1d(torch.from_numpy(cond)[None], sd[PREFIX + '.conditioner_projection.weight'],
                  sd[PREFIX + '.conditioner_projection.bias']).transpose(1, 2)
    x = x + cp
    half = CHANNELS // 2
    emb = np.log(10000) / (half - 1)
    e = step * torch.exp(torch.arange(half, dtype=torch.float32) * -emb)
    e = torch.cat((e.sin(), e.cos()), dim=-1)[None]
    s = F.linear(e, sd[PREFIX + '.diffusion_embedding.1.weight'], sd[PREFIX + '.diffusion_embedding.1.bias'])
    s = F.linear(F.gelu(s), sd[PREFIX + '.diffusion_embedding.3.weight'], sd[PREFIX + '.diffusion_embedding.3.bias'])
    x = x + s[:, None, :]
    p = f'{PREFIX}.residual_layers.0.net'
    n = m.ln('residual_layers.0.net.0', x)
    y = F.conv1d(n.transpose(1, 2), sd[p + '.2.weight'], sd[p + '.2.bias'], padding=15, groups=CHANNELS).transpose(1, 2)
    cmp('b0_dw', y[0].transpose(0, 1).numpy())
    y = m.lin('residual_layers.0.net.4', y)
    cmp('b0_y4', y[0].transpose(0, 1).numpy())
    out, gate = torch.split(y, y.shape[-1] // 2, dim=-1)
    y = out * F.softsign(gate)
    cmp('b0_glu1', y[0].transpose(0, 1).numpy())
    y = m.lin('residual_layers.0.net.6', y)
    cmp('b0_y6', y[0].transpose(0, 1).numpy())
    out, gate = torch.split(y, y.shape[-1] // 2, dim=-1)
    y = out * F.softsign(gate)
    cmp('b0_glu2', y[0].transpose(0, 1).numpy())
    y = m.lin('residual_layers.0.net.8', y)
    cmp('b0_y8', y[0].transpose(0, 1).numpy())
