import os

import torch

from nnunetv2.training.nnUNetTrainer.versioned_output_mixin import VersionedOutputMixin


class WandbLoggingMixin(VersionedOutputMixin):
    """
    Logs train/val loss, dice, lr, epoch time to wandb. Hooks on_train_start/
    on_epoch_end/on_train_end, always calling super() first. Run id = run
    name, resume='allow', so a preempted/continued job reattaches to the same
    wandb run.

    __init__ must keep nnUNetTrainer's exact param names (not *args/**kwargs)
    -- it builds self.my_init_kwargs via inspect.signature(self.__init__).
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 unpack_dataset: bool = True, device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self._wandb_run = None

    def on_train_start(self):
        super().on_train_start()
        if self.local_rank == 0:
            import wandb
            version_tag = f"_v{self._run_version}" if self._run_version else ""
            run_name = f"{self.__class__.__name__}{version_tag}__fold{self.fold}"
            self._wandb_run = wandb.init(
                project=os.environ.get('WANDB_PROJECT', 'flare22'),
                name=run_name,
                id=run_name,
                resume='allow',
                dir=self.output_folder,
                config={
                    'trainer': self.__class__.__name__,
                    'fold': self.fold,
                    'configuration': self.configuration_name,
                    'dataset': self.plans_manager.dataset_name,
                    'patch_size': self.configuration_manager.patch_size,
                    'batch_size': self.batch_size,
                    'num_epochs': self.num_epochs,
                    'initial_lr': self.initial_lr,
                },
            )

    def on_epoch_end(self):
        super().on_epoch_end()
        if self.local_rank == 0 and self._wandb_run is not None:
            log = self.logger.my_fantastic_logging
            epoch = self.current_epoch - 1
            self._wandb_run.log({
                'train_loss': log['train_losses'][-1],
                'val_loss': log['val_losses'][-1],
                'mean_fg_dice': log['mean_fg_dice'][-1],
                'ema_fg_dice': log['ema_fg_dice'][-1],
                'lr': log['lrs'][-1],
                'epoch_time_s': log['epoch_end_timestamps'][-1] - log['epoch_start_timestamps'][-1],
            }, step=epoch)

    def on_train_end(self):
        super().on_train_end()
        if self.local_rank == 0 and self._wandb_run is not None:
            self._wandb_run.finish()
