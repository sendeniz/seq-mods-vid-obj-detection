import os
import re
import sys

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class VersionedOutputMixin(nnUNetTrainer):
    """
    Appends _v1, _v2, ... to the output folder so reruns of the same trainer
    class don't collide. Without --c: always start a new version. With --c:
    resume the latest existing version (or the plain pre-versioning folder,
    if that's what's there).
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 unpack_dataset: bool = True, device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)

        resume_requested = '--c' in sys.argv
        plain_base = self.output_folder_base
        parent_dir = os.path.dirname(plain_base)
        leaf_prefix = os.path.basename(plain_base)

        existing_versions = []
        if os.path.isdir(parent_dir):
            for name in os.listdir(parent_dir):
                m = re.fullmatch(re.escape(leaf_prefix) + r'_v(\d+)', name)
                if m:
                    existing_versions.append(int(m.group(1)))

        plain_fold_dir = os.path.join(plain_base, f'fold_{fold}')
        plain_has_checkpoint = any(
            os.path.isfile(os.path.join(plain_fold_dir, fname))
            for fname in ('checkpoint_final.pth', 'checkpoint_latest.pth', 'checkpoint_best.pth')
        )

        if resume_requested and not existing_versions and plain_has_checkpoint:
            self._run_version = 0  # pre-versioning run, resume in place
            return

        if resume_requested and existing_versions:
            version = max(existing_versions)
        else:
            version = (max(existing_versions) + 1) if existing_versions else 1

        self._run_version = version
        self.output_folder_base = f'{plain_base}_v{version}'
        self.output_folder = os.path.join(self.output_folder_base, f'fold_{self.fold}')
