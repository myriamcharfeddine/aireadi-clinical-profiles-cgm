"""Pre-registered 1D convolutional autoencoder for 96-slot CGM days, plus masked MSE and encode helper."""
import torch
from torch import nn

from autoencoder import config as C

ENCODED_LENGTH = C.SLOTS_PER_DAY // (C.STRIDE ** len(C.CONV_CHANNELS))  # 96 / 8 = 12


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        c1, c2, c3 = C.CONV_CHANNELS
        conv = dict(kernel_size=C.KERNEL_SIZE, stride=C.STRIDE, padding=C.PADDING)
        deconv = dict(conv, output_padding=C.OUTPUT_PADDING)
        self.encoder_conv = nn.Sequential(
            nn.Conv1d(C.IN_CHANNELS, c1, **conv), nn.ReLU(),
            nn.Conv1d(c1, c2, **conv), nn.ReLU(),
            nn.Conv1d(c2, c3, **conv), nn.ReLU(),
            nn.Flatten(),
        )
        self.encoder_fc = nn.Linear(c3 * ENCODED_LENGTH, C.LATENT_DIM)
        self.decoder_fc = nn.Linear(C.LATENT_DIM, c3 * ENCODED_LENGTH)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose1d(c3, c2, **deconv), nn.ReLU(),
            nn.ConvTranspose1d(c2, c1, **deconv), nn.ReLU(),
            nn.ConvTranspose1d(c1, C.OUT_CHANNELS, **deconv),
        )

    def encode_input(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, 2, 96) -> latent (N, LATENT_DIM)."""
        return self.encoder_fc(self.encoder_conv(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """latent (N, LATENT_DIM) -> reconstruction (N, 96) in normalized units."""
        h = self.decoder_fc(z).view(-1, C.CONV_CHANNELS[-1], ENCODED_LENGTH)
        return self.decoder_conv(h).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode_input(x))


def stack_inputs(x_norm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(N, 96) normalized glucose with 0 at missing slots, (N, 96) mask -> (N, 2, 96)."""
    return torch.stack([x_norm, mask], dim=1)


@torch.no_grad()
def encode(model: ConvAutoencoder, x_norm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Frozen-encoder helper for later reuse: returns the 32-d latent for each day.

    x_norm must already be normalized with the checkpoint's norm stats and set to 0 where mask is 0.
    """
    model.eval()
    return model.encode_input(stack_inputs(x_norm, mask))


def masked_sq_error_sum(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of squared errors over observed slots, and the number of observed slots."""
    return (mask * (pred - target) ** 2).sum(), mask.sum()


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    sse, n = masked_sq_error_sum(pred, target, mask)
    return sse / n


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
