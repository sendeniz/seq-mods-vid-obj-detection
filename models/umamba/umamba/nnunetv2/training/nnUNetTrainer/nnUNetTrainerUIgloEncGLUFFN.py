from nnunetv2.training.nnUNetTrainer.wandb_mixin import WandbLoggingMixin
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from torch import nn
from nnunetv2.nets.UIgloEnc_3d import get_uiglo_enc_3d_from_plans


class nnUNetTrainerUIgloEncGLUFFN(WandbLoggingMixin):
    """
    Same as nnUNetTrainerUIgloEnc, but with the glu_ffn channel-mix FFN turned
    on at every IGLOLayer3D stage, matching the 2D best config's recipe.
    """
    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   dataset_json,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:

        if len(configuration_manager.patch_size) == 3:
            model = get_uiglo_enc_3d_from_plans(plans_manager, dataset_json, configuration_manager,
                                          num_input_channels, deep_supervision=enable_deep_supervision,
                                          glu_ffn=True)
        else:
            raise NotImplementedError("nnUNetTrainerUIgloEncGLUFFN only supports 3D")

        print("UIgloEnc (glu_ffn=True): {}".format(model))

        return model
