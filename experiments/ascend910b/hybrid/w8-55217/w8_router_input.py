"""TP1 W8 cold expert input quantization calibrated against 910B4-1's routed op."""
import torch


def router_input_quant(x):
    if x.dtype != torch.bfloat16 or x.device.type != 'cpu' or x.ndim != 2:
        raise ValueError('expected CPU BF16 token rows')
    fp = x.float()
    peak = fp.abs().amax(dim=1, keepdim=True)
    scale = peak / 127.
    normalized = fp / torch.where(scale == 0, 1., scale)
    q = normalized.round().clamp(-128, 127).to(torch.int8)
    # The complete signed BF16 mantissa/exponent sweep (table SHA 7ee24d63)
    # differs from standard division at half-peak for these seven mantissas.
    # Other exponents outside the calibrated normal range use standard division.
    bits = peak.to(torch.bfloat16).view(torch.int16).int()
    exponent = bits >> 7
    mantissa = bits & 127
    domain = (exponent >= 10) & (exponent <= 244)
    up = ((mantissa == 20) | (mantissa == 21) | (mantissa == 50)) & domain
    down = ((mantissa == 82) | (mantissa == 83) | (mantissa == 111) | (mantissa == 112)) & domain
    half_peak = fp.abs() == peak * 0.5
    corrected = torch.where(up, 64, 63).to(torch.int8) * fp.sign().to(torch.int8)
    return torch.where(half_peak & (up | down), corrected, q), scale.flatten()
