import torch
from torch import nn


class ConvIFBlock(nn.Module):
    def __init__(self, in_channels, out_channels, steps, polynomial=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.steps = steps
        self.polynomial = polynomial
        self.alpha = nn.Parameter(torch.full((out_channels,), 0.25))
        self.beta = nn.Parameter(torch.zeros(out_channels))
        if polynomial:
            nn.init.constant_(self.bn.weight, 0.3)

    def forward(self, x):
        current = self.bn(self.conv(x))
        voltage = torch.zeros_like(current)
        activity = torch.zeros_like(current)
        alpha = self.alpha.view(1, -1, 1, 1)
        beta = self.beta.view(1, -1, 1, 1)
        for _ in range(self.steps):
            voltage = voltage + current
            if self.polynomial:
                shifted = voltage + alpha
                spike = shifted.square() + beta
            else:
                distance = voltage - 1.0
                hard = (distance >= 0).to(distance.dtype)
                smooth = torch.sigmoid(4.0 * distance)
                spike = hard + (smooth - smooth.detach())
            voltage = voltage - spike
            activity = activity + spike
        return activity / self.steps

    @torch.no_grad()
    def fused_conv_params(self, input_scale=1.0):
        scale = self.bn.weight / torch.sqrt(self.bn.running_var + self.bn.eps)
        weight = self.conv.weight * scale.view(-1, 1, 1, 1) * input_scale
        bias = (self.conv.bias - self.bn.running_mean) * scale + self.bn.bias
        return weight.detach(), bias.detach()


class SpikingClassifier(nn.Module):
    def __init__(self, image_shape, channels, steps, polynomial=False):
        super().__init__()
        if isinstance(channels, int):
            channels = [channels]
        inputs, height, width = image_shape
        self.image_shape = tuple(image_shape)
        self.channels = list(channels)
        self.steps = steps
        self.polynomial = polynomial

        blocks = []
        in_ch = inputs
        for out_ch in self.channels:
            blocks.append(ConvIFBlock(in_ch, out_ch, steps, polynomial=polynomial))
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)

        downsample = 2 ** len(self.channels)
        if height % downsample != 0 or width % downsample != 0:
            raise ValueError(f"Image size {(height, width)} not divisible by {downsample}")
        self.out_height = height // downsample
        self.out_width = width // downsample
        self.readout = nn.Linear(self.channels[-1] * self.out_height * self.out_width, 10)

    def forward(self, images):
        x = images
        for block in self.blocks:
            x = block(x)
        return self.readout(x.flatten(1))

    @torch.no_grad()
    def verify_fused_export(self, sample_batch):
        self.eval()
        expected = self(sample_batch)
        x = sample_batch
        for idx, block in enumerate(self.blocks):
            w, b = block.fused_conv_params(input_scale=1.0 if idx == 0 else 1.0 / self.steps)
            current = nn.functional.conv2d(x, w, b, stride=2, padding=1)
            voltage = torch.zeros_like(current)
            activity = torch.zeros_like(current)
            alpha = block.alpha.view(1, -1, 1, 1)
            beta = block.beta.view(1, -1, 1, 1)
            for _ in range(self.steps):
                voltage = voltage + current
                spike = (voltage + alpha).square() + beta
                voltage = voltage - spike
                activity = activity + spike
            x = activity
        fc_w = self.readout.weight / self.steps
        actual = nn.functional.linear(x.flatten(1), fc_w, self.readout.bias)
        max_diff = (expected - actual).abs().max().item()
        if max_diff > 1e-4:
            raise RuntimeError(f"Fused export mismatch: max_diff={max_diff}")
        return max_diff
