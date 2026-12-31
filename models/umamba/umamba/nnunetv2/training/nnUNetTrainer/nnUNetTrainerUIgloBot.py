from nnunetv2.training.nnUNetTrainer.wandb_mixin import WandbLoggingMixin
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from torch import nn
from nnunetv2.nets.UIgloBot_3d import get_uiglo_bot_3d_from_plans


class nnUNetTrainerUIgloBot(WandbLoggingMixin):
    @staticmethod
    def build_network_architecture(plans_manager: PlansManager,
                                   dataset_json,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels,
                                   enable_deep_supervision: bool = True) -> nn.Module:

        if len(configuration_manager.patch_size) == 3:
            model = get_uiglo_bot_3d_from_plans(plans_manager, dataset_json, configuration_manager,
                                          num_input_channels, deep_supervision=enable_deep_supervision)
        else:
            raise NotImplementedError("nnUNetTrainerUIgloBot only supports 3D")

        print("UIgloBot: {}".format(model))

        return model
