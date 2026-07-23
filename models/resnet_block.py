import torch
import torch.nn as nn

class ResnetBasic(nn.Module):

    def __init__(self, in_channels : int, out_channels : int, kernel : int = 3, stride : int = 2):
        super().__init__()
        
        padding = kernel // 2
        
        self.conv1 =  nn.Conv1d(in_channels, out_channels, kernel_size=kernel, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.gelu = nn.GELU()
        self.conv2 =  nn.Conv1d(out_channels, out_channels, kernel_size=kernel, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.downsample = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm1d(out_channels)
        ) if stride > 1 else None
        

    
    def forward(self, x : torch.Tensor):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.gelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(identity)
        out += identity
        return self.gelu(out)


class ResnetBottleneck(nn.Module):

    def __init__(self, in_channels : int, out_channels : int, stride : int = 2):
        super().__init__()
        
        hidden_channels = in_channels // 2

        self.conv1 =  nn.Conv1d(in_channels, hidden_channels, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.gelu = nn.GELU()
        self.conv2 =  nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=3//2, bias=False)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.conv3 =  nn.Conv1d(hidden_channels, out_channels, kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels)
        
        self.downsample = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm1d(out_channels)
        ) if stride > 1 else None

        self.pool = nn.AvgPool1d(2, stride=None)

    
    def forward(self, x : torch.Tensor):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.gelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.gelu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(identity)
        out += identity
        out = self.gelu(out)
        return self.pool(out)
        


if __name__ == "__main__":
    x = torch.randn(2, 1, 2816)
    blocks = nn.Sequential(ResnetBasic(1, 64, 5, 2), ResnetBasic(64, 128, 5, 2))
    out = blocks(x)
    print(out.shape)

    # x = torch.randn(2, 1, 2816)
    
    # block0 = ResnetBasic(1, 64)
    # out0 = block0(x)
    # print(out0.shape)

    # block1 = ResnetBottleneck(64, 128)
    # out1 = block1(out0)
    # print(out1.shape)

    # block2 = ResnetBottleneck(128, 256)
    # out2 = block2(out1)
    # print(out2.shape)

    # block3 = ResnetBottleneck(256, 512)
    # out3 = block3(out2)
    # print(out3.shape)

    # block4 = ResnetBottleneck(512, 768)
    # out4 = block4(out3)
    # print(out4.shape)