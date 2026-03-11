import torch
import sys
from ubuntu_workspace.webrtc.dinet_model import DINetV1

checkpoint_path = "ubuntu_workspace/core/landmark2face_wy/checkpoints/anylang/dinet_v1_20240131.pth"
checkpoint = torch.load(checkpoint_path, map_location='cpu')
state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))

new_state_dict = {}
for k, v in state_dict.items():
    name = k.replace('module.', '') if k.startswith('module.') else k
    new_state_dict[name] = v

model = DINetV1(3, 3, 256)
try:
    missing, unexpected = model.load_state_dict(new_state_dict, strict=True)
    print("Strict load successful!")
except Exception as e:
    print("Strict load failed:")
    res = model.load_state_dict(new_state_dict, strict=False)
    print(f"Missing keys: len {len(res.missing_keys)}")
    print(f"Unexpected keys: len {len(res.unexpected_keys)}")

