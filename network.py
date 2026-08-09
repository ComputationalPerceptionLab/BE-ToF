"""BE-ToF forward imaging model, reconstruction network, and noise schedules."""

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import random
from restormer import Restormer

number = 1000
d = 1000
C = 3.0 * pow(10, 11)
T = 0.1
f = C / (2 * d)
tau = 1.0 / f
dt = tau / number
demod_N = 4

incident_photon_rate = 20000
incident_ambient_photon_rate = 2000
g = (
    T
    / tau
    * dt
    * (incident_photon_rate * number + incident_ambient_photon_rate * 500.0)
)


x = (np.arange(60 * d)) / (60 * d - 1)
x = x * 3.0 * 60

a = 0.008789
b = -2.795212
c = 268.93279

attenuation = (a * x * x + b * x + c) / c
center = round(-b / 2 / a / 3.0 * d)
attenuation[center:] = attenuation[center]
select_attenuation = None


mod = np.zeros(number)
mod[0:83] = 12

hanning = np.zeros(number)


def _raised_cosine_window(N=100):
    window = np.array([0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1)) for n in range(N)])
    return window


N = 300
hanning[0:N] = _raised_cosine_window(N)
hanning[N:] = hanning[N - 1]
hanning_FFT = np.fft.rfft(hanning, 1000)

modfft = np.fft.rfft(mod)
modfft = modfft * hanning_FFT
mod = np.fft.irfft(modfft)[0:number] / 53.0


mod = torch.from_numpy(mod)

mod0 = (mod - mod.min()) / (mod.max() - mod.min())
mod = (number / (mod0.sum() + 1e-7)) * mod0


def configure_depth_range(depth_offset):
    """Configure the depth interval used by BE-ToF."""
    global select_attenuation

    selected = attenuation[depth_offset : depth_offset + d]
    if len(selected) != d:
        raise ValueError(f"Invalid depth offset: {depth_offset}")
    select_attenuation = torch.from_numpy(selected).float().cuda()


def _cross_correlation(ModFs, DemodFs):
    mod = torch.zeros(2 * number, 1).cuda()
    demod = torch.zeros(2 * number, 1).cuda()
    H, W = mod.shape
    mod[:number, 0] = ModFs
    demod[:number, 0] = DemodFs
    mod1fft = torch.fft.fft2(mod)
    demod1fft = torch.fft.fft2(demod)
    shi_mod, xu_mod = mod1fft.real, mod1fft.imag
    shi_demod, xu_demod = demod1fft.real, demod1fft.imag
    testaa = shi_mod * shi_demod + xu_mod * xu_demod
    testbb = shi_mod * xu_demod - xu_mod * shi_demod
    iff_complex = torch.complex(testaa, testbb)
    CorrFs = torch.fft.irfft2(iff_complex, s=(H, W), norm="backward").reshape(
        2 * number
    )
    CorrFs_atten = CorrFs[:number] * (select_attenuation.cuda())
    return CorrFs_atten


class ForwardModel(nn.Module):
    def __init__(self):
        super().__init__()

        if select_attenuation is None:
            raise RuntimeError(
                "Call configure_depth_range() before constructing BEToF."
            )

        self.demod0 = nn.Parameter(torch.empty(number, 1))
        torch.nn.init.xavier_normal_(self.demod0)
        self.demod1 = nn.Parameter(torch.empty(number, 1))
        torch.nn.init.xavier_normal_(self.demod1)
        self.demod2 = nn.Parameter(torch.empty(number, 1))
        torch.nn.init.xavier_normal_(self.demod2)
        self.demod3 = nn.Parameter(torch.empty(number, 1))
        torch.nn.init.xavier_normal_(self.demod3)

    def forward(self, depth, albedo, ambient):
        if depth.ndim != 4 or depth.shape[1] != 1:
            raise ValueError("depth must have shape [batch, 1, height, width]")
        if albedo.shape != depth.shape or ambient.shape != depth.shape:
            raise ValueError("depth, albedo, and ambient must have identical shapes")

        current_batch_size, _, height, width = depth.shape
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError("input height and width must both be divisible by 8")

        intensity = torch.zeros(current_batch_size, demod_N, height, width).cuda()
        C = torch.zeros(number, demod_N).cuda()
        L_C = torch.zeros(demod_N, number).cuda()

        D0_original = self.demod0.reshape(number)
        D0 = (D0_original - D0_original.min()) / (D0_original.max() - D0_original.min())
        D1_original = self.demod1.reshape(number)
        D1 = (D1_original - D1_original.min()) / (D1_original.max() - D1_original.min())
        D2_original = self.demod2.reshape(number)
        D2 = (D2_original - D2_original.min()) / (D2_original.max() - D2_original.min())
        D3_original = self.demod3.reshape(number)
        D3 = (D3_original - D3_original.min()) / (D3_original.max() - D3_original.min())

        Mod = mod * incident_photon_rate

        C0 = _cross_correlation(Mod, D0)
        C1 = _cross_correlation(Mod, D1)
        C2 = _cross_correlation(Mod, D2)
        C3 = _cross_correlation(Mod, D3)

        ambient_value = (incident_ambient_photon_rate * 500.0) * ambient.reshape(
            current_batch_size, 1, height, width
        )
        albedo = albedo.reshape(current_batch_size, 1, height, width)
        depth_indices = depth.reshape(current_batch_size * width * height).long()

        intensity[:, [0], :, :] = (
            albedo * C0[depth_indices].reshape(current_batch_size, 1, height, width)
            + ambient_value
        )
        intensity[:, [1], :, :] = (
            albedo * C1[depth_indices].reshape(current_batch_size, 1, height, width)
            + ambient_value
        )
        intensity[:, [2], :, :] = (
            albedo * C2[depth_indices].reshape(current_batch_size, 1, height, width)
            + ambient_value
        )
        intensity[:, [3], :, :] = (
            albedo * C3[depth_indices].reshape(current_batch_size, 1, height, width)
            + ambient_value
        )

        C[:, 0] = C0
        C[:, 1] = C1
        C[:, 2] = C2
        C[:, 3] = C3

        L_C[0, :] = T / tau * dt * (C0 + incident_ambient_photon_rate * 500.0)
        L_C[1, :] = T / tau * dt * (C1 + incident_ambient_photon_rate * 500.0)
        L_C[2, :] = T / tau * dt * (C2 + incident_ambient_photon_rate * 500.0)
        L_C[3, :] = T / tau * dt * (C3 + incident_ambient_photon_rate * 500.0)

        return T / tau * dt * intensity, L_C, Mod, D0, D1, D2, D3, C0, C1, C2, C3


def _apply_shot_noise(input):
    noise_std = torch.sqrt(input + 400)
    intensity = torch.distributions.Normal(input, noise_std).rsample().cuda()
    return intensity


class ResidualBlock(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):
        super().__init__()
        self.left1 = nn.Sequential(
            nn.BatchNorm2d(inchannel),
            nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride),
            nn.PReLU(),
        )
        self.left2 = nn.BatchNorm2d(outchannel)
        self.left3 = nn.Sequential(
            nn.Conv2d(outchannel, outchannel, kernel_size=1, stride=1),
            nn.PReLU(),
        )
        self.left4 = nn.BatchNorm2d(outchannel)
        self.shortcut = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride),
            )
        self.relu = nn.PReLU()

    def forward(self, x):
        out = self.left1(x)
        out = self.left2(out)
        out = self.left3(out)
        out = self.left4(out)
        out = out + self.shortcut(x)
        out = self.relu(out)

        return out


class SpatialResidualBlock(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):
        super().__init__()
        self.left1 = nn.Sequential(
            nn.BatchNorm2d(inchannel),
            nn.Conv2d(inchannel, outchannel, 3, 1, 1),
            nn.PReLU(),
        )
        self.left2 = nn.BatchNorm2d(outchannel)
        self.left3 = nn.Sequential(
            nn.Conv2d(outchannel, outchannel, 5, 1, 2),
            nn.PReLU(),
        )
        self.left4 = nn.BatchNorm2d(outchannel)
        self.shortcut = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inchannel, outchannel, 3, 1, 1),
            )
        self.relu = nn.PReLU()

    def forward(self, x):
        out = self.left1(x)
        out = self.left2(out)
        out = self.left3(out)
        out = self.left4(out)
        out = out + self.shortcut(x)
        out = self.relu(out)

        return out


block_channel = [32, 64, 128, 256]


class RefinementBlock(nn.Module):
    def __init__(self, num_features, kernel_size):
        super().__init__()
        padding = (kernel_size - 1) // 2

        self.conv1 = nn.Conv2d(
            1,
            num_features // 2,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )

        self.bn1 = nn.BatchNorm2d(num_features // 2)
        self.prelu1 = nn.PReLU()
        self.conv2 = nn.Conv2d(
            num_features // 2,
            num_features // 2,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )

        self.bn2 = nn.BatchNorm2d(num_features // 2)
        self.conv3 = nn.Conv2d(
            num_features // 2,
            1,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=True,
        )

    def forward(self, x):
        x_res = self.conv1(x)
        x_res = self.bn1(x_res)
        x_res = self.prelu1(x_res)
        x_res = self.conv2(x_res)
        x_res = self.bn2(x_res)
        x_res = self.prelu1(x_res)
        x_res = self.conv3(x_res)

        x2 = x + x_res
        return x2


class ResidualPyramidDecoder(nn.Module):

    def __init__(self, rpd_num_features=block_channel[3]):
        super().__init__()
        self.scale1 = nn.Sequential(
            nn.BatchNorm2d(rpd_num_features),
            nn.PReLU(),
            nn.Conv2d(rpd_num_features, rpd_num_features, 3, 1, 1),
            nn.BatchNorm2d(rpd_num_features),
            nn.PReLU(),
            nn.Conv2d(rpd_num_features, 1, 1),
        )
        self.rrm1 = RefinementBlock(rpd_num_features, 3)

        rpd_num_features = rpd_num_features // 2
        self.scale2 = nn.Sequential(
            nn.BatchNorm2d(rpd_num_features),
            nn.PReLU(),
            nn.Conv2d(rpd_num_features, rpd_num_features, 3, 1, 1),
            nn.BatchNorm2d(rpd_num_features),
            nn.PReLU(),
            nn.Conv2d(rpd_num_features, 1, 1),
        )
        self.rrm2 = RefinementBlock(rpd_num_features, 3)

        rpd_num_features = rpd_num_features // 2
        self.scale3 = nn.Sequential(
            nn.BatchNorm2d(rpd_num_features),
            nn.PReLU(),
            nn.Conv2d(rpd_num_features, rpd_num_features, 3, 1, 1),
            nn.BatchNorm2d(rpd_num_features),
            nn.PReLU(),
            nn.Conv2d(rpd_num_features, 1, 1),
        )
        self.rrm3 = RefinementBlock(rpd_num_features, 3)

        rpd_num_features = rpd_num_features // 2
        self.scale4 = nn.Sequential(
            nn.BatchNorm2d(rpd_num_features),
            nn.PReLU(),
            nn.Conv2d(rpd_num_features, rpd_num_features, 3, 1, 1),
            nn.BatchNorm2d(rpd_num_features),
            nn.PReLU(),
            nn.Conv2d(rpd_num_features, 1, 1),
        )
        self.rrm4 = RefinementBlock(rpd_num_features, 3)

    def forward(self, fused_feature):
        res0 = self.scale1(fused_feature[0])
        scale1_depth = self.rrm1(res0)
        scale1_depth_up = F.interpolate(
            scale1_depth,
            size=fused_feature[1].shape[-2:],
            mode="bilinear",
            align_corners=True,
        )

        res1 = self.scale2(fused_feature[1])
        scale2_depth = self.rrm2(res1 + scale1_depth_up)
        scale2_depth_up = F.interpolate(
            scale2_depth,
            size=fused_feature[2].shape[-2:],
            mode="bilinear",
            align_corners=True,
        )

        res2 = self.scale3(fused_feature[2])
        scale3_depth = self.rrm3(res2 + scale2_depth_up)
        scale3_depth_up = F.interpolate(
            scale3_depth,
            size=fused_feature[3].shape[-2:],
            mode="bilinear",
            align_corners=True,
        )

        res3 = self.scale4(fused_feature[3])
        scale4_depth = self.rrm4(res3 + scale3_depth_up)

        return scale4_depth


class FusionResidualBlock(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):
        super().__init__()
        self.left1 = nn.Sequential(
            nn.BatchNorm2d(inchannel),
            nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride),
            nn.PReLU(),
        )
        self.left2 = nn.BatchNorm2d(outchannel)
        self.left3 = nn.Sequential(
            nn.Conv2d(outchannel, outchannel, kernel_size=1, stride=1),
            nn.PReLU(),
        )
        self.left4 = nn.BatchNorm2d(outchannel)
        self.relu = nn.PReLU()

    def forward(self, x):
        out = self.left1(x)
        out = self.left2(out)
        out = self.left3(out)
        out = self.left4(out)
        out = self.relu(out)

        return out


class DepthDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv3 = FusionResidualBlock(128, 64)
        self.conv4 = ResidualBlock(64, 32)
        self.conv5 = ResidualBlock(32, 16)
        self.conv6 = nn.Sequential(
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x):
        c3 = self.conv3(x)
        c4 = self.conv4(c3)
        c5 = self.conv5(c4)
        c6 = self.conv6(c5)
        return c6


class BEToF(nn.Module):
    def __init__(self, model_path=None):
        super().__init__()

        self.layer0 = ForwardModel()
        self.Encoder1x1 = nn.Sequential(
            SpatialResidualBlock(4, 16),
            SpatialResidualBlock(16, 64),
            SpatialResidualBlock(64, 128),
        )
        self.restormer = Restormer()
        self.Decoder1x1 = DepthDecoder()
        self.Decoder3x3 = ResidualPyramidDecoder()

        if model_path:
            self.load(model_path)

    def forward(self, depth, albedo, ambient):
        c0, L, Mod, D0, D1, D2, D3, C0, C1, C2, C3 = self.layer0(depth, albedo, ambient)
        c0 = _apply_shot_noise(c0)
        c0[c0 < 0] = 0
        c = c0 / g

        m = self.Encoder1x1(c)
        o1 = self.Decoder1x1(m)

        feature = self.restormer(c)

        o2 = self.Decoder3x3(feature)

        o3 = o2 + o1

        return o3, L, Mod, D0, D1, D2, D3, C0, C1, C2, C3

    def load(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        parameters = checkpoint.get("state_dict", checkpoint)

        self.load_state_dict(parameters)


SIGNAL_PHOTON_RATES = {
    "high": 20000,
    "medium": 14000,
    "low": 10000,
}
NOISE_LEVELS = tuple(SIGNAL_PHOTON_RATES)
AMBIENT_PHOTON_RATE = 6000
CURRICULUM_STAGE_EPOCHS = 10


def _apply_noise_level(noise_level):
    """Set the photon rates for a named noise level."""
    global incident_photon_rate, incident_ambient_photon_rate

    try:
        incident_photon_rate = SIGNAL_PHOTON_RATES[noise_level]
    except KeyError as error:
        supported = ", ".join(NOISE_LEVELS)
        raise ValueError(
            f"Unsupported noise level '{noise_level}'; choose from {supported}."
        ) from error
    incident_ambient_photon_rate = AMBIENT_PHOTON_RATE


def configure_training_noise(epoch, iteration, total_iterations):
    global g
    if 0 <= epoch < CURRICULUM_STAGE_EPOCHS:
        _apply_noise_level("high")
    elif epoch < 2 * CURRICULUM_STAGE_EPOCHS:
        if iteration == 0:
            _apply_noise_level("high")
        elif iteration == total_iterations // 2:
            _apply_noise_level("medium")
    elif epoch < 4 * CURRICULUM_STAGE_EPOCHS:
        if iteration == 0:
            _apply_noise_level("high")
        elif iteration == total_iterations // 3:
            _apply_noise_level("medium")
        elif iteration == 2 * total_iterations // 3:
            _apply_noise_level("low")
    else:
        _apply_noise_level(NOISE_LEVELS[random.randint(0, len(NOISE_LEVELS) - 1)])

    g = (
        T
        / tau
        * dt
        * (incident_photon_rate * number + incident_ambient_photon_rate * 500.0)
    )


def configure_evaluation_noise(noise_level):
    global g
    _apply_noise_level(noise_level)

    g = (
        T
        / tau
        * dt
        * (incident_photon_rate * number + incident_ambient_photon_rate * 500.0)
    )
 
