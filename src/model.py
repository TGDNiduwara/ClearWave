import torch
import torch.nn as nn

class AudioUNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 1. ENCODER (The "Contracting Path")
        # shrinks the image to find features
        self.enc1 = self.conv_block(1, 16)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = self.conv_block(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = self.conv_block(32, 64)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = self.conv_block(64, 128)
        self.pool4 = nn.MaxPool2d(2)

        # 2. BOTTLENECK (The Deepest Layer)
        self.bottleneck = self.conv_block(128, 256)

        # 3. DECODER (The "Expansive Path")
        # expands back to original size
        self.up4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec4 = self.conv_block(256, 128) 
        
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(128, 64)
        
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(64, 32)
        
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(32, 16)

        # 4. FINAL OUTPUT
        # We output a "Mask" (0 to 1), so we use Sigmoid
        self.final_conv = nn.Conv2d(16, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # --- Encode ---
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        
        e4 = self.enc4(p3)
        p4 = self.pool4(e4)
        
        # --- Bottleneck ---
        b = self.bottleneck(p4)
        
        # --- Decode ---
        # We use interpolate to handle odd shapes (e.g. 513 pixels)
        
        d4 = self.up4(b)
        # Resize d4 to match e4 shape if needed
        if d4.shape != e4.shape:
            d4 = torch.nn.functional.interpolate(d4, size=e4.shape[2:])
        d4 = torch.cat((d4, e4), dim=1) # Skip Connection
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        if d3.shape != e3.shape:
            d3 = torch.nn.functional.interpolate(d3, size=e3.shape[2:])
        d3 = torch.cat((d3, e3), dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        if d2.shape != e2.shape:
            d2 = torch.nn.functional.interpolate(d2, size=e2.shape[2:])
        d2 = torch.cat((d2, e2), dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        if d1.shape != e1.shape:
            d1 = torch.nn.functional.interpolate(d1, size=e1.shape[2:])
        d1 = torch.cat((d1, e1), dim=1)
        d1 = self.dec1(d1)

        # --- Output ---
        mask = self.final_conv(d1)
        mask = self.sigmoid(mask)
        
        return mask

if __name__ == "__main__":
    # Test with the odd shape we saw in your dataset (513 height)
    model = AudioUNet()
    # Batch=1, Channel=1, Freq=513, Time=128
    dummy_input = torch.randn(1, 1, 513, 128) 
    output = model(dummy_input)
    print(f"✅ Model works! Input: {dummy_input.shape} -> Output: {output.shape}")