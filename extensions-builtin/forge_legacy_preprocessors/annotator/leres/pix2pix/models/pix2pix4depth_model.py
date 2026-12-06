import gc
import os

import torch

from modules import devices
from . import networks


class Pix2Pix4DepthModel:
    """Inference-only Pix2Pix U-Net merge network for LeReS++."""

    def __init__(self, opt=None):
        self.save_dir = ""
        self.device = devices.get_device_for("controlnet")
        self.netG = networks.define_G(2, 1, 64, "unet_1024", "none", False)
        self.real_A = None
        self.fake_B = None

    def load_networks(self, epoch):
        load_path = os.path.join(self.save_dir, f"{epoch}_net_G.pth")
        state_dict = torch.load(load_path, map_location="cpu", weights_only=False)
        if hasattr(state_dict, "_metadata"):
            del state_dict._metadata
        if state_dict and all(k.startswith("module.") for k in state_dict):
            state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
        self.netG.load_state_dict(state_dict)
        self.netG.to(self.device)

    def eval(self):
        self.netG.eval()

    def unload_network(self, name="G"):
        if name == "G":
            self.netG = None
            gc.collect()
            devices.torch_gc()
            return None
        return None

    def set_input(self, outer, inner):
        inner = torch.from_numpy(inner).unsqueeze(0).unsqueeze(0)
        outer = torch.from_numpy(outer).unsqueeze(0).unsqueeze(0)

        inner = (inner - torch.min(inner)) / (torch.max(inner) - torch.min(inner))
        outer = (outer - torch.min(outer)) / (torch.max(outer) - torch.min(outer))

        inner = inner * 2 - 1
        outer = outer * 2 - 1

        target_device = next(self.netG.parameters()).device
        self.real_A = torch.cat((outer, inner), 1).to(target_device)

    def forward(self):
        self.fake_B = self.netG(self.real_A)

    def test(self):
        with torch.no_grad():
            self.forward()

    def get_current_visuals(self):
        return {"fake_B": self.fake_B}
