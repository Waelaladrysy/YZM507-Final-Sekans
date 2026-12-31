import json, time, sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from PIL import Image

ROOT = Path(sys.argv[1])
UNET = Path(sys.argv[2])
cfg = json.loads((UNET / 'config.json').read_text())
lo, hi, P, BS = cfg['lo'], cfg['hi'], cfg['patch'], cfg['batch']
torch.set_num_threads(4)

def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([block(a, b) for a, b in [(1, 16), (16, 32), (32, 64), (64, 128)]])
        self.pool = nn.MaxPool2d(2)
        self.bridge = block(128, 256)
        sizes = [128, 64, 32, 16]
        self.up = nn.ModuleList([nn.ConvTranspose2d(2 * b, b, 2, 2) for b in sizes])
        self.decoder = nn.ModuleList([block(2 * b, b) for b in sizes])
        self.out = nn.Conv2d(16, 1, 1)
    def forward(self, x):
        skips = []
        for enc in self.encoder:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.bridge(x)
        for up, dec, skip in zip(self.up, self.decoder, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.out(x)

model = UNet()
model.load_state_dict(torch.load(UNET / 'best_model.pth', map_location='cpu', weights_only=True))
model.eval()

@torch.inference_mode()
def predict(x):
    H, W = x.shape
    t = ((torch.from_numpy(np.pad(x, ((0, (-H) % P), (0, (-W) % P)), mode='edge')).float() - lo) / (hi - lo)).clamp(0, 1)[None]
    patches = t.unfold(1, P, P).unfold(2, P, P).reshape(-1, 1, P, P)
    pred = [(model(patches[j:j + BS]).sigmoid() >= 0.5).numpy() for j in range(0, len(patches), BS)]
    n = (W + P - 1) // P
    return np.concatenate(pred).reshape(-1, n, P, P).transpose(0, 2, 1, 3).reshape(-1, n * P)[:H, :W]

rows, same = [], []
for s in ('01', '02'):
    for f in range(22, 38):
        x = np.array(Image.open(ROOT / s / f't{f:03}.tif'))
        t0 = time.perf_counter()
        m = predict(x)
        rows.append((time.perf_counter() - t0) * 1e3)
        ref = np.array(Image.open(UNET / 'binary' / s / f't{f:03}.png')) > 0
        same.append((m == ref).mean())
print(json.dumps(dict(ms_kare=float(np.mean(rows[1:])), n=len(rows) - 1, piksel_uyum_min=float(min(same)),
                      cihaz='CPU', torch=torch.__version__, threads=torch.get_num_threads())))
