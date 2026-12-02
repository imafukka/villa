"""Run once per order, with the respective build/python directory on PYTHONPATH."""
import argparse
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("images_tif", help="images.tif from sample_00340")
parser.add_argument("order", choices=["native-first", "torch-first"])
args = parser.parse_args()
with Image.open(args.images_tif) as stack:
    stack.seek(308)
    ct = np.array(stack)

def native():
    from vc.volume import fiber3d_value_transform
    data = ct.astype(np.float32)[None, :, :]
    result = fiber3d_value_transform(data, np.ones_like(data, dtype=bool), "minmax", 1., 0., 1.)
    np.testing.assert_allclose(result, (data-data.min())/(data.max()-data.min()), atol=2e-6)

def tensor():
    import torch
    torch.set_num_threads(2)
    assert torch.from_numpy(ct.copy()).sum().item() == int(ct.sum())

for fn in (native, tensor) if args.order == "native-first" else (tensor, native):
    fn()
print(f"{args.order} passed; CT sum = {int(ct.sum())}")
