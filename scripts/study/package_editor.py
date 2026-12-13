import json
from pathlib import Path

import yaml


def separate(params):
    conv={k:v for k,v in params.items() if k.startswith('conv_in.')}
    lora={k:v for k,v in params.items() if '.lora_' in k}
    if set(conv)!={'conv_in.weight','conv_in.bias'} or not lora or len(params)!=len(conv)+len(lora):
        raise ValueError('unexpected weights')
    return conv,lora


def package(folder):
    import torch
    from safetensors.torch import save_file,load_file
    cfg=yaml.safe_load((folder/'_system/final_config.yaml').read_text())
    out=folder/'editor'
    out.mkdir(exist_ok=True)
    state=torch.load(cfg['checkpoint'],map_location='cpu',weights_only=True)
    conv,lora=separate(state['params'])
    for name,p in [('conv_in',conv),('lora',lora)]:
        path=out/f'{name}.safetensors'
        save_file(p,path)
        saved=load_file(path)
        assert all(torch.equal(saved[k],v) for k,v in p.items())
    (out/'config.json').write_text(json.dumps(dict(**cfg,epoch=state['epoch'],step=state['step'],channels=8,
        rank=16,alpha=16,targets=['to_q','to_k','to_v','to_out.0'],latent_scale=.18215),indent=2))


def example():
    import torch
    from safetensors.torch import load_file
    from PIL import Image
    from scripts.editor import data
    from scripts.editor.generate import maps_for,MODES
    from scripts.editor.model import Editor
    folder=Path('runs/main/editor')
    cfg=json.loads((folder/'config.json').read_text())
    model=Editor(True)
    model.restore(load_file(folder/'lora.safetensors')|load_file(folder/'conv_in.safetensors'))
    model.load_controls(MODES['D'])
    rows=data.inputs(data.ROOT/'_system/validation.jsonl')[:8]
    with torch.inference_mode():
        images=[data.rgb(data.resolve(row['x'])) for row in rows]
        text=model.text([row['instruction'] for row in rows])
        z=model.encode(images)
        controls=maps_for(model,MODES['D'],images,rows,False)
        noise=torch.randn((1,*z.shape[1:]),generator=torch.Generator(device='cuda').manual_seed(17),device='cuda').expand_as(z)
        out=model.sample(z,text,noise,{k:(cfg[k],v) for k,v in controls.items()},steps=cfg['steps'])
        image=Image.fromarray(model.decode(out)[0])
    image.save(data.ROOT/'_system/reload.png')
    return image


if __name__=='__main__':
    package(Path('runs/main'))
    example()
