import torch
import torch.nn as nn

class E_TMA(nn.Module):
    def __init__(self, input_channels=3, output_channels=64, target_size=(72, 72)):
        super(E_TMA, self).__init__()

        self.conv_proj = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True)
        )

        self.pool_short = nn.MaxPool2d(kernel_size=2, stride=2)
        self.pool_medium = nn.MaxPool2d(kernel_size=3, stride=3)
        self.pool_long = nn.MaxPool2d(kernel_size=4, stride=4)

        self.coarse_fine_fusion = nn.Sequential(
            nn.Conv2d(output_channels * 3, output_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True)
        )
        
        self.target_size = target_size

    def forward(self, evt_15ms, evt_30ms, evt_50ms):

        e1 = self.conv_proj(evt_15ms)
        e2 = self.conv_proj(evt_30ms)
        e3 = self.conv_proj(evt_50ms)

        e1_prime = self.pool_short(e1)
        e2_prime = self.pool_medium(e2)
        e3_prime = self.pool_long(e3)

        e1_prime = nn.functional.interpolate(e1_prime, size=self.target_size, mode='bilinear', align_corners=True)
        e2_prime = nn.functional.interpolate(e2_prime, size=self.target_size, mode='bilinear', align_corners=True)
        e3_prime = nn.functional.interpolate(e3_prime, size=self.target_size, mode='bilinear', align_corners=True)

        concatenated = torch.cat((e1_prime, e2_prime, e3_prime), dim=1)

        fused_feature = self.coarse_fine_fusion(concatenated)
        
        return fused_feature