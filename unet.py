import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# This is basically here so you don't have to re-run the trained model every time you want to use it
# A lot of this is ripped off the internet since this is a pretty solved problem.
# You shouldn't need to mess with it at all

def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.block = conv_block(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], 1))


class UNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4, self.up3 = Up(512, 256, 256), Up(256, 128, 128)
        self.up2, self.up1 = Up(128, 64, 64), Up(64, 64, 64)
        self.refine = conv_block(64 + 3, 32)      # full-res refinement, helps tiny lesions
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x0 = self.stem(x)
        x1 = self.l1(self.pool(x0)); x2 = self.l2(x1); x3 = self.l3(x2); x4 = self.l4(x3)
        d = self.up1(self.up2(self.up3(self.up4(x4, x3), x2), x1), x0)
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.refine(torch.cat([d, x], 1)))


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = UNet(pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


@torch.no_grad()
def predict_image(model, ck, image_path, device="cpu"):
    import data # as in data.py from here
    x = data.to_tensor(data.load_image(image_path, ck["mode"])).unsqueeze(0).to(device)
    prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    h, w = cv2.imread(str(image_path)).shape[:2]
    return cv2.resize(prob, (w, h))
