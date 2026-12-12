import torch
from torch import nn
from torch.nn import functional as F


class SpikingClassifier(nn.Module):
    def __init__(self, image_shape, channels, steps, leak, radius):
        super().__init__()
        inputs, height, width = image_shape
        self.conv = nn.Conv2d(inputs, channels, 3, stride=2, padding=1)
        self.readout = nn.Linear(channels * (height // 4) * (width // 4), 10)
        self.steps = steps
        self.leak = leak
        self.radius = radius
        self.polynomial = False

    def forward(self, images, *, measure_overflow=True):
        current = self.conv(images)
        voltage = torch.zeros_like(current)
        activity = torch.zeros_like(current)
        overflow = torch.zeros((), device=images.device) if measure_overflow else None
        for _ in range(self.steps):
            voltage = self.leak * voltage + current
            distance = voltage - 1
            if self.polynomial:
                scaled = distance / self.radius
                spike = 0.5 + scaled * (0.75 - 0.25 * scaled.square())
                if measure_overflow:
                    overflow = overflow + (scaled.abs() - 1).relu().square().mean()
            else:
                hard = (distance >= 0).to(distance.dtype)
                smooth = torch.sigmoid(4 * distance)
                spike = hard + (smooth - smooth.detach())
            voltage = voltage - spike
            activity = activity + spike
        features = F.avg_pool2d(activity / self.steps, 2)
        return self.readout(features.flatten(1)), overflow / self.steps if measure_overflow else None

    def coefficients(self):
        inverse = 1 / self.radius
        cubic = inverse ** 3 / 4
        return [0.5 - 0.75 * inverse + cubic, 0.75 * inverse - 3 * cubic, 3 * cubic, -cubic]

    @torch.no_grad()
    def constrain_current(self):
        minimum_voltage = 1 - self.radius
        maximum_voltage = 1 + self.radius
        minimum_current = (1 - self.leak) * minimum_voltage + 0.02
        maximum_current = (1 - self.leak) * maximum_voltage + self.leak - 0.02
        weights = self.conv.weight.flatten(1)
        span = weights.abs().sum(dim=1).clamp_min(1e-8)
        ratio = ((maximum_current - minimum_current) / span).clamp_max(1)
        weights.mul_(ratio[:, None])
        lower = minimum_current - weights.clamp_max(0).sum(dim=1)
        upper = maximum_current - weights.clamp_min(0).sum(dim=1)
        self.conv.bias.copy_(torch.maximum(lower, torch.minimum(upper, self.conv.bias)))
