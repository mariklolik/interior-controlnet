import json
import sys
import time

import numpy as np
import torch

from . import data
from .model import Editor, image_tensor
from .train import Trainer

base = data.WORK / 'smoke'
base.mkdir(exist_ok=True, parents=True)
torch.manual_seed(17)
editor = Editor(True)
trainer = Trainer(editor)
x = np.zeros((512, 512, 3), dtype=np.uint8)
x[64:448, 96:384] = [66, 160, 183]
x[192:256, 200:256] = [255, 255, 255]
start = time.perf_counter()
z = editor.encode([x])
target = editor.encode([255 - x])
text = editor.text(['Furnish this room'])
noise = torch.randn_like(z)
t = torch.tensor([550], device='cuda')
if '--reload' in sys.argv:
    state = trainer.load(base / 'model.pt', 'smoke')
    assert state == (1, 1)
    with torch.no_grad():
        pred = editor.predict(noise, t, text, z)
    ref = torch.load(base / 'prediction.pt', weights_only=True)
    torch.testing.assert_close(pred, ref, rtol=0, atol=1e-5)
    print(json.dumps(dict(reload_max_abs=(pred-ref).abs().max().item())), flush=True)
    sys.exit(0)

assert not editor.controls
assert all(k.startswith('conv_in.') or 'lora_' in k for k in editor.parameters())
before = {k: v.detach().clone() for k,v in editor.parameters().items()}
stats = trainer.step(z, target, text)
changed = [k for k,v in editor.parameters().items() if not torch.equal(before[k], v)]
assert 'conv_in.weight' in changed and any('lora_' in k for k in changed)
assert not editor.controls
print(json.dumps(dict(stats=stats, changed=len(changed), params=sum(p.numel() for p in before.values()))), flush=True)
trainer.save(base / 'model.pt', 'smoke', 1, 1)
editor.unet.eval()
with torch.no_grad():
    pred = editor.predict(noise, t, text, z)
    torch.save(pred, base / 'prediction.pt')
    editor.load_controls(['depth', 'canny'])
    depth = editor.depth(x)
    assert np.array_equal(editor.depth(x), depth)
    controls = {k: (0.7, image_tensor([v[..., None].repeat(3, -1)]))
                for k,v in {'depth':depth, 'canny':data.canny(x)}.items()}
    zero = {k:(0., m) for k,(_, m) in controls.items()}
    a, b, c, d, d0 = [editor.sample(z, text, noise, cond, steps=2) for cond in (
        {}, {'depth':controls['depth']}, {'canny':controls['canny']}, controls, zero)]
    torch.testing.assert_close(d0, a, rtol=0, atol=1e-5)
    deltas = [(u-v).abs().mean().item() for u,v in [(a,b),(a,c),(b,d),(c,d)]]
    assert min(deltas) > 1e-5
    assert editor.decode(torch.cat((a,b,c,d))).shape == (4,512,512,3)
    print(json.dumps(dict(deltas=deltas, zero_max_abs=(d0-a).abs().max().item(), seconds=time.perf_counter()-start,
                          peak_mib=torch.cuda.max_memory_allocated()//2**20)), flush=True)
