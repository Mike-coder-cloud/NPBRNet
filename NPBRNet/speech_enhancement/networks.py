import torch
import torch.nn as nn
import torch.nn.functional as F

class network_wrapper(nn.Module):
    def __init__(self, args):
        super(network_wrapper, self).__init__()
        self.args = args
        if args.network == 'NPBRNet':
            from models.npbrnet import NPBRNet
            self.se_network = NPBRNet(args)
        elif args.network == 'FRCRNLite_SE_16K':
            from models.frcrnlite.frcrn import FRCRN_SE_16K
            self.se_network = FRCRN_SE_16K(args).model
        elif args.network == 'LCRNET_SE_16K':
            from models.lcrnet.frcrn import FRCRN_SE_16K
            self.se_network = FRCRN_SE_16K(args).model
        elif args.network == 'MossFormer2_SE_48K':
            from models.mossformer2.mossformer2_se_wrapper import MossFormer2_SE_48K
            self.se_network = MossFormer2_SE_48K(args).model
        elif args.network == 'MossFormerGAN_SE_16K':
            from models.mossformer_gan.generator import MossFormerGAN_SE_16K
            self.se_network = MossFormerGAN_SE_16K(args).model
            self.discriminator = MossFormerGAN_SE_16K(args).discriminator
        else:
            print("No network found!")
            return

    def forward(self, mixture, visual=None):
        est_source = self.se_network(mixture)
        return est_source


def add_npbrnet_arguments(parser):
    """Register the model settings shared by training, inference and timing."""
    parser.add_argument('--use-noise-adaptive-band', type=int, default=1)
    parser.add_argument('--erb-bands', type=int, default=24)
    parser.add_argument('--use-perceptual-compression', type=int, default=1)
    parser.add_argument('--use-aasfe', type=int, default=None)
    parser.add_argument('--aasfe-hidden-channels', type=int, default=8)
    parser.add_argument('--aasfe-max-log-gain', type=float, default=0.35)
    parser.add_argument('--auditory-cutoff-hz', type=float, default=1500.0)
    parser.add_argument('--high-erb-bands', type=int, default=32)
    parser.add_argument('--use-depthwise-separable', type=int, default=1)
    parser.add_argument('--realtime-sparse-stages', type=int, default=1)
    parser.add_argument('--auditory-inference-top-k', type=int, default=2)
    parser.add_argument('--use-cstm', type=int, default=1)
    parser.add_argument('--use-ftfg', type=int, default=1)
    parser.add_argument('--encoder-only-npbr', type=int, default=1)
