from package_editor import separate
import pytest


def test_separate():
    params={'conv_in.weight':1,'conv_in.bias':2,'attn.to_v.lora_A.default.weight':3}
    conv,lora=separate(params)
    assert len(conv)==2 and len(lora)==1 and conv|lora==params
    with pytest.raises(ValueError):
        separate(params|{'unexpected':0})
