import torch
import torch.nn as nn
import torchvision.models as models


class ResNet18UNet(nn.Module):

    def __init__(self):

        super().__init__()


        # ====================================================
        # PRETRAINED RESNET18
        # ====================================================

        resnet = models.resnet18(
            weights=None
        )


        # ====================================================
        # RGB INPUT → GRAYSCALE INPUT
        # ====================================================

        self.first_conv = nn.Conv2d(

            in_channels=1,

            out_channels=64,

            kernel_size=7,

            stride=2,

            padding=3,

            bias=False
        )


        # Convert pretrained RGB filters into
        # grayscale filters.

        pretrained_weights = \
            resnet.conv1.weight.data


        grayscale_weights = \
            pretrained_weights.mean(
                dim=1,
                keepdim=True
            )


        self.first_conv.weight.data.copy_(
            grayscale_weights
        )


        # ====================================================
        # ENCODER
        # ====================================================

        self.enc1 = nn.Sequential(

            self.first_conv,

            resnet.bn1,

            resnet.relu
        )


        self.enc2 = nn.Sequential(

            resnet.maxpool,

            resnet.layer1
        )


        self.enc3 = resnet.layer2

        self.enc4 = resnet.layer3

        self.enc5 = resnet.layer4


        # ====================================================
        # DECODER
        # ====================================================

        self.up4 = nn.ConvTranspose2d(

            512,
            256,

            kernel_size=2,

            stride=2
        )


        self.dec4 = self.double_conv(
            512,
            256
        )


        self.up3 = nn.ConvTranspose2d(

            256,
            128,

            kernel_size=2,

            stride=2
        )


        self.dec3 = self.double_conv(
            256,
            128
        )


        self.up2 = nn.ConvTranspose2d(

            128,
            64,

            kernel_size=2,

            stride=2
        )


        self.dec2 = self.double_conv(
            128,
            64
        )


        self.up1 = nn.ConvTranspose2d(

            64,
            32,

            kernel_size=2,

            stride=2
        )


        self.dec1 = self.double_conv(
            96,
            32
        )


        # ====================================================
        # FINAL UPSAMPLING
        # ====================================================

        self.final_up = nn.ConvTranspose2d(

            32,
            16,

            kernel_size=2,

            stride=2
        )


        # ====================================================
        # A + B OUTPUT
        # ====================================================

        self.output = nn.Conv2d(

            16,
            2,

            kernel_size=1
        )


    # ========================================================
    # DOUBLE CONV
    # ========================================================

    def double_conv(
        self,
        in_channels,
        out_channels
    ):

        return nn.Sequential(

            nn.Conv2d(

                in_channels,

                out_channels,

                kernel_size=3,

                padding=1
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(

                out_channels,

                out_channels,

                kernel_size=3,

                padding=1
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(
                inplace=True
            )
        )


    # ========================================================
    # FORWARD
    # ========================================================

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(e1)

        e3 = self.enc3(e2)

        e4 = self.enc4(e3)

        e5 = self.enc5(e4)


        # ----------------------------------------------------
        # Decoder
        # ----------------------------------------------------

        d4 = self.up4(e5)

        d4 = torch.cat(
            [d4, e4],
            dim=1
        )

        d4 = self.dec4(d4)


        d3 = self.up3(d4)

        d3 = torch.cat(
            [d3, e3],
            dim=1
        )

        d3 = self.dec3(d3)


        d2 = self.up2(d3)

        d2 = torch.cat(
            [d2, e2],
            dim=1
        )

        d2 = self.dec2(d2)


        d1 = self.up1(d2)

        d1 = torch.cat(
            [d1, e1],
            dim=1
        )

        d1 = self.dec1(d1)


        # ----------------------------------------------------
        # Return to full resolution
        # ----------------------------------------------------

        output = self.final_up(d1)

        output = self.output(output)


        return output
