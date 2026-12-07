import numpy as np, torch, torch.nn.functional as F, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_lynxnet2_case import RefLynxNet2, load_sd  # noqa: E402
from ds_paths import artifacts_dir, checkpoints_dir, weights_root, REPO_ROOT

CASE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "testdata", "lynx2_acoustic")
PREFIX = sys.argv[2] if len(sys.argv) > 2 else 'diffusion.velocity_fn'
KIND = sys.argv[3] if len(sys.argv) > 3 else 'acoustic'
IN_DIMS = int(sys.argv[4]) if len(sys.argv) > 4 else 128
CHANNELS = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
LAYERS = int(sys.argv[6]) if len(sys.argv) > 6 else 6

raw = open(os.path.join(CASE, 'in.bin'), 'rb').read()
T = np.frombuffer(raw[:4], dtype=np.int32)[0]
step = float(np.frombuffer(raw[4:8], dtype=np.float32)[0])
off = 8
IN = IN_DIMS
spec = np.frombuffer(raw[off:off + IN * T * 4], dtype=np.float32).reshape(T, IN).T.copy()
off += IN * T * 4
cond = np.frombuffer(raw[off:off + 384 * T * 4], dtype=np.float32).reshape(T, 384).T.copy()

sd = load_sd(KIND)
m = RefLynxNet2(sd, PREFIX, IN_DIMS, 1, CHANNELS, LAYERS, 31, 384, 'softsign').eval()
STAGES = os.path.join(CASE, 'stages')

def cmp(name, ref):
    p = os.path.join(STAGES, name + '.f32')
    if not os.path.exists(p):
        print(name, 'missing'); return
    got = np.fromfile(p, dtype=np.float32).reshape(T, CHANNELS).T
    d = np.abs(got - ref)
    print(f'{name:10s} max={d.max():.4e} corr={np.corrcoef(got.ravel(), ref.ravel())[0,1]:.6f}')

with torch.no_grad():
    x = m.lin('input_projection', torch.from_numpy(spec.T)[None])
    cp = F.conv1d(torch.from_numpy(cond)[None], sd[PREFIX + '.conditioner_projection.weight'],
                  sd[PREFIX + '.conditioner_projection.bias']).transpose(1, 2)
    x = x + cp
    C = CHANNELS
    half = C // 2
    emb = np.log(10000) / (half - 1)
    e = step * torch.exp(torch.arange(half, dtype=torch.float32) * -emb)
    e = torch.cat((e.sin(), e.cos()), dim=-1)[None]
    s = F.linear(e, sd[PREFIX + '.diffusion_embedding.1.weight'], sd[PREFIX + '.diffusion_embedding.1.bias'])
    s = F.linear(F.gelu(s), sd[PREFIX + '.diffusion_embedding.3.weight'], sd[PREFIX + '.diffusion_embedding.3.bias'])
    x = x + s[:, None, :]
    for l in range(LAYERS):
        p = f'{PREFIX}.residual_layers.{l}.net'
        y = m.ln(f'residual_layers.{l}.net.0', x)
        y = y.transpose(1, 2)
        y = F.conv1d(y, sd[p + '.2.weight'], sd[p + '.2.bias'], padding=15, groups=C)
        y = y.transpose(1, 2)
        y = m.lin(f'residual_layers.{l}.net.4', y)
        out, gate = torch.split(y, y.shape[-1] // 2, dim=-1)
        y = out * F.softsign(gate)
        y = m.lin(f'residual_layers.{l}.net.6', y)
        out, gate = torch.split(y, y.shape[-1] // 2, dim=-1)
        y = out * F.softsign(gate)
        y = m.lin(f'residual_layers.{l}.net.8', y)
        x = x + y
        cmp(f'block{l}', x[0].transpose(0, 1).numpy())
