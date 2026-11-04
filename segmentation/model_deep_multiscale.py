import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPP(nn.Module):
    def __init__(self, in_channel, depth):
        super(ASPP, self).__init__()
        self.atrous_block3 = nn.Conv2d(in_channel, depth, 3, 1, padding=3, dilation=3)
        self.atrous_block6 = nn.Conv2d(in_channel, depth, 3, 1, padding=6, dilation=6)
        self.atrous_block12 = nn.Conv2d(in_channel, depth, 3, 1, padding=12, dilation=12)
        self.atrous_block18 = nn.Conv2d(in_channel, depth, 3, 1, padding=18, dilation=18)

        self.conv_3x3_output = nn.Conv2d(depth * 4 + in_channel, depth, 3, 1, 1)

    def forward(self, x):
        atrous_block3 = self.atrous_block3(x)

        atrous_block6 = self.atrous_block6(x)

        atrous_block12 = self.atrous_block12(x)

        atrous_block18 = self.atrous_block18(x)

        net = self.conv_3x3_output(torch.cat([x, atrous_block3, atrous_block6,
                                              atrous_block12, atrous_block18], dim=1))
        return net

def convbatchrelu(in_channels, out_channels, sz):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, sz, padding=sz // 2),
        nn.BatchNorm2d(out_channels, eps=1e-5),
        nn.ReLU(inplace=True),
    )


def batchconv(in_channels, out_channels, sz):
    return nn.Sequential(
        nn.BatchNorm2d(in_channels, eps=1e-5),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels, out_channels, sz, padding=sz // 2),
    )


def batchconv0(in_channels, out_channels, sz):
    return nn.Sequential(
        nn.BatchNorm2d(in_channels, eps=1e-5),
        nn.Conv2d(in_channels, out_channels, sz, padding=sz // 2),
    )


class resdown(nn.Module):
    def __init__(self, in_channels, out_channels, sz):
        super().__init__()
        self.conv = nn.Sequential()
        self.proj = batchconv0(in_channels, out_channels, 1)
        for t in range(4):
            if t == 0:
                self.conv.add_module('conv_%d' % t, batchconv(in_channels, out_channels, sz))
            else:
                self.conv.add_module('conv_%d' % t, batchconv(out_channels, out_channels, sz))

    def forward(self, x):
        x = self.proj(x) + self.conv[1](self.conv[0](x))
        x = x + self.conv[3](self.conv[2](x))
        return x


class convdown(nn.Module):
    def __init__(self, in_channels, out_channels, sz):
        super().__init__()
        self.conv = nn.Sequential()
        for t in range(2):
            if t == 0:
                self.conv.add_module('conv_%d' % t, batchconv(in_channels, out_channels, sz))
            else:
                self.conv.add_module('conv_%d' % t, batchconv(out_channels, out_channels, sz))

    def forward(self, x):
        x = self.conv[0](x)
        x = self.conv[1](x)
        return x


class downsample(nn.Module):
    def __init__(self, nbase, sz):
        super().__init__()
        self.down = nn.Sequential()
        self.maxpool = nn.MaxPool2d(2, 2)
        # self.down.add_module('res_down_00', resdown(nbase[0], nbase[0 + 1], sz))
        # for n in range(1,len(nbase) - 1):
        #     self.down.add_module('res_down_%d' % n, resdown(nbase[n], nbase[n + 1], sz))

        for n in range(len(nbase) - 1):
            self.down.add_module('res_down_%d' % n, resdown(nbase[n], nbase[n + 1], sz))

    def forward(self, x):
        xd = []
        for n in range(len(self.down)):
            if n > 0:
                y = self.maxpool(xd[n - 1])
            else:
                y = x
            xd.append(self.down[n](y))
        return xd


class batchconvstyle(nn.Module):
    def __init__(self, in_channels, out_channels, style_channels, sz):
        super().__init__()

        self.conv = batchconv(in_channels, out_channels, sz)
        self.full = nn.Linear(style_channels, out_channels)

    def forward(self, style, x, y=None):
        if y is not None:
            x = x + y
        feat = self.full(style)
        y = x + feat.unsqueeze(-1).unsqueeze(-1)
        y = self.conv(y)
        return y


class resup(nn.Module):
    def __init__(self, in_channels, out_channels, style_channels, sz):
        super().__init__()
        self.conv = nn.Sequential()
        self.conv.add_module('conv_0', batchconv(in_channels, out_channels, sz))
        self.conv.add_module('conv_1', batchconvstyle(out_channels, out_channels, style_channels, sz))
        self.conv.add_module('conv_2', batchconvstyle(out_channels, out_channels, style_channels, sz))
        self.conv.add_module('conv_3', batchconvstyle(out_channels, out_channels, style_channels, sz))
        self.proj = batchconv0(in_channels, out_channels, 1)

    def forward(self, x, y, style):
        x = self.proj(x) + self.conv[1](style, self.conv[0](x), y=y)
        x = x + self.conv[3](style, self.conv[2](style, x))
        return x


class convup(nn.Module):
    def __init__(self, in_channels, out_channels, style_channels, sz, concatenation=False):
        super().__init__()
        self.conv = nn.Sequential()
        self.conv.add_module('conv_0', batchconv(in_channels, out_channels, sz))
        self.conv.add_module('conv_1', batchconvstyle(out_channels, out_channels, style_channels, sz))

    def forward(self, x, y, style):
        x = self.conv[1](style, self.conv[0](x), y=y)
        return x


class make_style(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()

    def forward(self, x0):
        shape = [int(e) for e in x0.shape[1:]]
        style = F.avg_pool2d(x0, kernel_size=(shape[-2], shape[-1]))
        style = self.flatten(style)
        style = style / torch.sum(style ** 2, axis=1, keepdim=True) ** .5

        return style


class upsample(nn.Module):
    def __init__(self, nbase, sz):
        super().__init__()
        self.upsampling = nn.Upsample(scale_factor=2, mode='nearest')
        self.up = nn.Sequential()
        for n in range(1, len(nbase)):
            self.up.add_module('res_up_%d' % (n - 1),
                               resup(nbase[n], nbase[n - 1], nbase[-1], sz))

    def forward(self, style, xd):
        x = self.up[-1](xd[-1], xd[-1], style)
        output = []
        for n in range(len(self.up) - 2, -1, -1):
            x = self.upsampling(x)
            x = self.up[n](x, xd[n], style)
            output.append(x)
        return output


class CPnet_deep_multiscale(nn.Module):
    def __init__(self, nbase=[1, 32, 64, 128, 256], nout=3, sz=3):
        super(CPnet_deep_multiscale, self).__init__()
        self.nbase = nbase
        self.nout = nout
        self.sz = sz
        self.downsample = downsample(nbase, sz)
        nbaseup = nbase[1:]
        nbaseup.append(nbaseup[-1])
        self.upsample = upsample(nbaseup, sz)
        self.make_style = make_style()

        self.aspp=ASPP(nbase[-1],nbase[-1])

        self.deep_upsample3 = nn.Conv2d(128, nout, 3, 1, 1)
        self.deep_upsample2 = nn.Conv2d(64, nout, 3, 1, 1)
        self.output = batchconv(nbaseup[0], nout, 1)

        self.fuse_out = nn.Conv2d(9, nout, 1)

    def forward(self, data):
        h, w = data.shape[2], data.shape[3]
        T0 = self.downsample(data)

        T0[-1]=self.aspp(T0[-1])
        style = self.make_style(T0[-1])
        output_list = self.upsample(style, T0)

        output3 = F.upsample_bilinear(self.deep_upsample3(output_list[0]), (h, w))
        output2 = F.upsample_bilinear(self.deep_upsample2(output_list[1]), (h, w))
        output1 = output_list[-1]
        output1 = self.output(output1)
        output_all=torch.concat([output2,output3,output1],1)
        output_final=self.fuse_out(output_all)
        return [output3,output2,output1,output_final]


if __name__ == "__main__":

    input = torch.ones([1, 1, 400, 400]).cuda()
    model = CPnet_deep_multiscale(nbase=[1, 32, 64, 128, 256]).cuda()
    model.load_state_dict(torch.load("./checkpoint/cell_pose_deep_checkpoint_final.pth"),strict=False)
    # model=torch.load("./checkpoint/cell_pose_deep_checkpoint_final.pt")
    # torch.save(model.state_dict(),"./checkpoint/cell_pose_deep_checkpoint_final.pth")
    out2 = model(input)
    print(out2[0].shape)
    print(out2[1].shape)
    print(out2[2].shape)
    print(out2[3].shape)
