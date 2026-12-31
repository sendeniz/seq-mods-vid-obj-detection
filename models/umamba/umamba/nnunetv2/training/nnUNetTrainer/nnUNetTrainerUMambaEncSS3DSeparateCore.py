from nnunetv2.training.nnUNetTrainer.wandb_mixin import WandbLoggingMixin
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from torch import nn
from nnunetv2.nets.UMambaEncSS3D_3d import get_umamba_enc_ss3d_3d_from_plans


class nnUNetTrainerUMambaEncSS3DSeparateCore(WandbLoggingMixin):
    """
    Same as nnUNetTrainerUMambaEncSS3D, but each of the 6 scan directions gets
    its own SSM core instead of one shared Mamba module -- matches how VMamba's
    SS2D (arXiv 2401.10166, also used in Mamba-YOLO) and SegMamba/BiSegMamba
    actually do multi-direction scanning. Costs more params (see profiling).
    """
    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   dataset_json,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:

        if len(configuration_manager.patch_size) == 3:
            model = get_umamba_enc_ss3d_3d_from_plans(plans_manager, dataset_json, configuration_manager,
                                          num_input_channels, deep_supervision=enable_deep_supervision,
                                          ss3d_scan='efficient', ss3d_core='separate')
        else:
            raise NotImplementedError("nnUNetTrainerUMambaEncSS3DSeparateCore only supports 3D")

        print("UMambaEncSS3D (separate core): {}".format(model))

        return model
