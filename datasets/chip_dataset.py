# datasets/chip_dataset.py  –  v3
"""
ChipDataset v3
==============
Loads per-chip numpy files produced by data_generator.py v3.

Changes from v2
---------------
* Supports zone_onehot.npy as optional extra input channels (6 channels, one per zone)
* Supports ambient_temp as an additional global channel
* Configurable input channel selection via `use_zone` and `use_ambient` flags
* Reports in_channels property for downstream model initialisation

__getitem__ returns:
  (input_tensor, temp_tensor, temp_min, temp_max)

  input_tensor : [C, H, W]   C = 2 (base) + 6 (zone) + 1 (ambient) = up to 9
  temp_tensor  : [H, W]      normalised temperature 0–1
  temp_min     : float
  temp_max     : float
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset

ZONE_LIST = ["core","accelerator","cache","io_ring","memory","interconnect"]


class ChipDataset(Dataset):
    def __init__(
        self,
        root_dir   : str,
        use_kmap   : bool = True,
        use_zone   : bool = True,     # NEW: include zone one-hot channels
        use_ambient: bool = True,     # NEW: include ambient-temp broadcast channel
    ):
        self.root_dir    = root_dir
        self.use_kmap    = use_kmap
        self.use_zone    = use_zone
        self.use_ambient = use_ambient

        self.chips = sorted(
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        )
        if not self.chips:
            raise RuntimeError(
                f"No chip folders found in '{root_dir}'. "
                "Run data_generator.py first."
            )

        # Probe first chip to determine available channels
        c0 = os.path.join(root_dir, self.chips[0])
        self._has_kmap  = os.path.exists(os.path.join(c0, "k_map.npy"))
        self._has_zone  = os.path.exists(os.path.join(c0, "zone_onehot.npy"))

        if not self._has_kmap:  self.use_kmap = False
        if not self._has_zone:  self.use_zone = False

    @property
    def in_channels(self) -> int:
        c = 1                           # power always present
        if self.use_kmap:    c += 1
        if self.use_zone:    c += 6     # 6 zone one-hot channels
        if self.use_ambient: c += 1
        return c

    def __len__(self):
        return len(self.chips)

    def __getitem__(self, idx):
        chip_path = os.path.join(self.root_dir, self.chips[idx])

        power = np.load(os.path.join(chip_path, "power.npy")).astype(np.float32)
        temp  = np.load(os.path.join(chip_path, "temperature.npy")).astype(np.float32)
        H, W  = power.shape

        # --- normalisation stats ---
        meta_path = os.path.join(chip_path, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            temp_min    = float(meta["temp_min"])
            temp_max    = float(meta["temp_max"])
            ambient_val = float(meta.get("ambient_temp", temp_min))
        else:
            temp_min = float(temp.min()); temp_max = float(temp.max())
            ambient_val = temp_min

        power_norm = (power - power.min()) / (power.max() - power.min() + 1e-8)
        temp_norm  = (temp  - temp_min)    / (temp_max  - temp_min  + 1e-8)

        channels = [power_norm[np.newaxis]]   # [1, H, W]

        # k_map channel
        if self.use_kmap:
            k = np.load(os.path.join(chip_path, "k_map.npy")).astype(np.float32)
            k_norm = (k - k.min()) / (k.max() - k.min() + 1e-8)
            channels.append(k_norm[np.newaxis])

        # Zone one-hot channels [6, H, W]
        if self.use_zone and self._has_zone:
            zone_oh = np.load(os.path.join(chip_path, "zone_onehot.npy"))  # [H, W, 6]
            zone_oh = zone_oh.astype(np.float32).transpose(2, 0, 1)        # [6, H, W]
            channels.append(zone_oh)
        elif self.use_zone and not self._has_zone:
            # Graceful fallback: zero channels (v2 data compatibility)
            channels.append(np.zeros((6, H, W), dtype=np.float32))

        # Ambient temperature broadcast channel (normalised 0–1 over 20–80°C range)
        if self.use_ambient:
            amb_norm = np.full((1, H, W), (ambient_val - 20.0) / 60.0, dtype=np.float32)
            channels.append(amb_norm)

        input_tensor = torch.tensor(np.concatenate(channels, axis=0), dtype=torch.float32)
        temp_tensor  = torch.tensor(temp_norm, dtype=torch.float32)

        return input_tensor, temp_tensor, temp_min, temp_max
