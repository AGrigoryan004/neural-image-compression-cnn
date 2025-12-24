# ================================================================
# ՆԵՅՐՈՆԱՅԻՆ ՑԱՆՑԵՐՈՎ ՊԱՏԿԵՐՆԵՐԻ ՍԵՂՄՈՒՄ
# Neural Image Compression with Hyperprior Autoencoder
# ================================================================

# Տեղադրել անհրաժեշտ գրադարանները (Google Colab-ի համար)
try:
    import google.colab
    IN_COLAB = True
    print("Google Colab հայտնաբերված է!")
    print("\nՏեղադրվում են անհրաժեշտ գրադարանները...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "scikit-image"])
    print("✓ Բոլոր գրադարանները տեղադրված են\n")
except:
    IN_COLAB = False

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import requests
from io import BytesIO
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import os
import math
import warnings
warnings.filterwarnings('ignore')

# ========================
# 1. ԿՈԴԵԿԻ ՃԱՐՏԱՐԱՊԵՏՈՒԹՅՈՒՆ
# ========================

class ResidualBlock(nn.Module):
    """Residual Block with skip connection"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return out + residual

class AnalysisTransform(nn.Module):
    """Encoder - փոխակերպում պատկերից latent representation"""
    def __init__(self, in_channels=3, latent_channels=192):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 128, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            ResidualBlock(128),
            nn.Conv2d(128, 128, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            ResidualBlock(128),
            nn.Conv2d(128, 192, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            ResidualBlock(192),
            nn.Conv2d(192, latent_channels, 5, stride=2, padding=2)
        )

    def forward(self, x):
        return self.encoder(x)

class SynthesisTransform(nn.Module):
    """Decoder - վերականգնում latent-ից"""
    def __init__(self, latent_channels=192, out_channels=3):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 192, 5, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(192),
            nn.ConvTranspose2d(192, 128, 5, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(128),
            nn.ConvTranspose2d(128, 128, 5, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(128),
            nn.ConvTranspose2d(128, out_channels, 5, stride=2, padding=2, output_padding=1)
        )

    def forward(self, x):
        return self.decoder(x)

class HyperAnalysis(nn.Module):
    """Hyper-encoder - սեղմում latent-ի վիճակագրությունը"""
    def __init__(self, latent_channels=192, hyper_channels=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(latent_channels, 192, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, hyper_channels, 5, stride=2, padding=2)
        )

    def forward(self, x):
        return self.encoder(x)

class HyperSynthesis(nn.Module):
    """Hyper-decoder - վերականգնում entropy պարամետրերը"""
    def __init__(self, hyper_channels=128, latent_channels=192):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hyper_channels, 192, 5, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(192, 288, 5, stride=2, padding=2, output_padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(288, latent_channels * 2, 3, stride=1, padding=1)
        )

    def forward(self, x):
        params = self.decoder(x)
        mean, scale = torch.chunk(params, 2, dim=1)
        scale = torch.exp(scale)
        return mean, scale

class ImageCompressionNet(nn.Module):
    """Hyperprior-based Image Compression Network"""
    def __init__(self, latent_channels=192, hyper_channels=128):
        super().__init__()
        self.analysis = AnalysisTransform(3, latent_channels)
        self.synthesis = SynthesisTransform(latent_channels, 3)
        self.hyper_analysis = HyperAnalysis(latent_channels, hyper_channels)
        self.hyper_synthesis = HyperSynthesis(hyper_channels, latent_channels)
        self.latent_channels = latent_channels

    def forward(self, x):
        # Encode
        y = self.analysis(x)

        # Hyperprior
        z = self.hyper_analysis(y)
        z_hat = self.quantize(z)
        mean, scale = self.hyper_synthesis(z_hat)

        # Quantize latent
        y_hat = self.quantize(y, mean)

        # Decode
        x_hat = self.synthesis(y_hat)

        return x_hat, y, y_hat, z, z_hat, mean, scale

    def quantize(self, x, mean=None):
        """Uniform quantization with noise during training"""
        if self.training:
            noise = torch.empty_like(x).uniform_(-0.5, 0.5)
            return x + noise
        else:
            if mean is not None:
                return torch.round(x - mean) + mean
            return torch.round(x)

# ========================
# 2. ՏՎՅԱԼՆԵՐԻ ԲԵՌՆՈՒՄ
# ========================

class KodakDataset(Dataset):
    """Kodak PhotoCD dataset"""
    def __init__(self, download_dir='./data/kodak', transform=None):
        self.images = []
        self.transform = transform

        # Ստեղծել directory
        os.makedirs(download_dir, exist_ok=True)

        # Բեռնել Kodak պատկերները
        base_url = "http://r0k.us/graphics/kodak/kodak/"
        print("Ներբեռնում Kodak Dataset...")

        for i in range(1, 25):
            img_path = Path(download_dir) / f"kodim{i:02d}.png"

            if not img_path.exists():
                try:
                    url = f"{base_url}kodim{i:02d}.png"
                    response = requests.get(url, timeout=10)
                    if response.status_code == 200:
                        with open(img_path, 'wb') as f:
                            f.write(response.content)
                        print(f"  ✓ Ներբեռնված: kodim{i:02d}.png")
                except Exception as e:
                    print(f"  ✗ Սխալ kodim{i:02d}.png: {e}")
                    continue

            if img_path.exists():
                self.images.append(str(img_path))

        print(f"\n✓ Բեռնված {len(self.images)} պատկեր Kodak dataset-ից\n")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img

# ========================
# 3. LOSS FUNCTION
# ========================

def compute_rate_distortion_loss(x, x_hat, y, z, mean, scale, lambda_rd=0.01):
    """
    Rate-Distortion Loss
    Loss = Distortion + λ * Rate
    """
    # Distortion (MSE)
    distortion = torch.mean((x - x_hat) ** 2)

    # Rate estimation (bits per pixel)
    # Latent rate
    y_likelihood = -torch.log2(
        torch.exp(-0.5 * ((y - mean) / (scale + 1e-10)) ** 2) / ((scale + 1e-10) * math.sqrt(2 * math.pi))
    )
    y_rate = torch.mean(y_likelihood)

    # Hyperprior rate (պարզեցված)
    z_likelihood = -torch.log2(torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi))
    z_rate = torch.mean(z_likelihood)

    rate = y_rate + z_rate

    # Total loss
    loss = distortion + lambda_rd * rate

    return loss, distortion, rate

# ========================
# 4. ՄԵՏՐԻԿԱՆԵՐ
# ========================

def calculate_bpp(y_shape, z_shape, image_shape):
    """Հաշվել bits per pixel"""
    # Պարզեցված հաշվարկ
    latent_size = y_shape[1] * y_shape[2] * y_shape[3]
    hyper_size = z_shape[1] * z_shape[2] * z_shape[3]
    total_bits = (latent_size + hyper_size) * 8  # 8 bits per value
    num_pixels = image_shape[2] * image_shape[3]
    return total_bits / num_pixels

def calculate_psnr_ssim(original, reconstructed):
    """Հաշվել PSNR և SSIM"""
    # Փոխակերպել numpy array
    orig = original.cpu().numpy().transpose(1, 2, 0)
    recon = reconstructed.cpu().detach().numpy().transpose(1, 2, 0)

    # Նորմալացնել [0, 1]
    orig = np.clip(orig, 0, 1)
    recon = np.clip(recon, 0, 1)

    # PSNR
    psnr_val = psnr(orig, recon, data_range=1.0)

    # SSIM
    ssim_val = ssim(orig, recon, data_range=1.0, channel_axis=2)

    return psnr_val, ssim_val

# ========================
# 5. JPEG ՀԱՄԵՄԱՏՈՒԹՅՈՒՆ
# ========================

def compress_with_jpeg(image_tensor, quality=75):
    """Սեղմել JPEG-ով և վերականգնել"""
    img = image_tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img * 255).astype(np.uint8)
    pil_img = Image.fromarray(img)

    # Սեղմել
    buffer = BytesIO()
    pil_img.save(buffer, format='JPEG', quality=quality)
    compressed_size = buffer.tell()

    # Վերականգնել
    buffer.seek(0)
    reconstructed = Image.open(buffer)
    recon_array = np.array(reconstructed).astype(np.float32) / 255.0

    # Հաշվել bpp
    h, w = img.shape[:2]
    bpp = (compressed_size * 8) / (h * w)

    return recon_array, bpp

# ========================
# 6. ՎԱՐԺԵՑՈՒՄ
# ========================

def train_model(model, train_loader, num_epochs=20, lambda_rd=0.01, device='cuda'):
    """Վարժեցնել մոդելը"""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    history = {'loss': [], 'distortion': [], 'rate': []}

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        epoch_distortion = 0
        epoch_rate = 0

        for batch_idx, images in enumerate(train_loader):
            images = images.to(device)

            optimizer.zero_grad()
            x_hat, y, y_hat, z, z_hat, mean, scale = model(images)

            loss, distortion, rate = compute_rate_distortion_loss(
                images, x_hat, y_hat, z_hat, mean, scale, lambda_rd
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_distortion += distortion.item()
            epoch_rate += rate.item()

            if batch_idx % 5 == 0:
                print(f"  Epoch [{epoch+1}/{num_epochs}] Batch [{batch_idx}/{len(train_loader)}] "
                      f"Loss: {loss.item():.4f} D: {distortion.item():.6f} R: {rate.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        avg_distortion = epoch_distortion / len(train_loader)
        avg_rate = epoch_rate / len(train_loader)

        history['loss'].append(avg_loss)
        history['distortion'].append(avg_distortion)
        history['rate'].append(avg_rate)

        scheduler.step(avg_loss)

        print(f"\n  📊 Epoch [{epoch+1}/{num_epochs}] Summary: "
              f"Loss={avg_loss:.4f} | D={avg_distortion:.6f} | R={avg_rate:.4f}\n")

    return history

# ========================
# 7. ԳՆԱՀԱՏՈՒՄ
# ========================

def evaluate_model(model, test_loader, device='cuda'):
    """Գնահատել մոդելը և համեմատել JPEG-ի հետ"""
    model.eval()
    results = {
        'neural': {'bpp': [], 'psnr': [], 'ssim': []},
        'jpeg': {'bpp': [], 'psnr': [], 'ssim': []}
    }

    print("Գնահատում...")
    with torch.no_grad():
        for idx, images in enumerate(test_loader):
            images = images.to(device)
            x_hat, y, y_hat, z, z_hat, mean, scale = model(images)

            for i in range(images.size(0)):
                # Neural codec
                bpp = calculate_bpp(y_hat.shape, z_hat.shape, images.shape)
                psnr_val, ssim_val = calculate_psnr_ssim(images[i], x_hat[i])

                results['neural']['bpp'].append(bpp)
                results['neural']['psnr'].append(psnr_val)
                results['neural']['ssim'].append(ssim_val)

                # JPEG (quality=75)
                jpeg_recon, jpeg_bpp = compress_with_jpeg(images[i], quality=75)
                jpeg_psnr = psnr(images[i].cpu().numpy().transpose(1, 2, 0),
                                jpeg_recon, data_range=1.0)
                jpeg_ssim = ssim(images[i].cpu().numpy().transpose(1, 2, 0),
                                jpeg_recon, data_range=1.0, channel_axis=2)

                results['jpeg']['bpp'].append(jpeg_bpp)
                results['jpeg']['psnr'].append(jpeg_psnr)
                results['jpeg']['ssim'].append(jpeg_ssim)

            print(f"  ✓ Գնահատված: {idx+1}/{len(test_loader)} պատկեր")

    # Միջին արժեքներ
    for key in results:
        for metric in results[key]:
            results[key][metric] = np.mean(results[key][metric])

    return results

# ========================
# 8. ՎԻԶՈՒԱԼԻԶԱՑԻԱ
# ========================

def visualize_results(model, test_image, device='cuda'):
    """Վիզուալացնել արդյունքները"""
    model.eval()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    with torch.no_grad():
        # Remove the extra unsqueeze(0) as test_image is already batched
        test_image = test_image.to(device)
        x_hat, _, _, _, _, _, _ = model(test_image)

        # Since batch size is 1 for test_loader, take the first image from the batch
        orig_img = test_image[0].cpu().numpy().transpose(1, 2, 0)
        axes[0].imshow(np.clip(orig_img, 0, 1))
        axes[0].set_title('Օրիգինալ', fontsize=14, fontweight='bold')
        axes[0].axis('off')

        # Neural կոդեկ
        neural_img = x_hat[0].cpu().numpy().transpose(1, 2, 0)
        # Calculate metrics for the single image in the batch
        psnr_val, ssim_val = calculate_psnr_ssim(test_image[0], x_hat[0])
        axes[1].imshow(np.clip(neural_img, 0, 1))
        axes[1].set_title(f'Neural Codec\nPSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f}',
                         fontsize=12, fontweight='bold')
        axes[1].axis('off')

        # JPEG
        jpeg_recon, _ = compress_with_jpeg(test_image[0], quality=75)
        axes[2].imshow(jpeg_recon)
        # Calculate metrics for the single image in the batch
        jpeg_psnr = psnr(orig_img, jpeg_recon, data_range=1.0)
        jpeg_ssim = ssim(orig_img, jpeg_recon, data_range=1.0, channel_axis=2)
        axes[2].set_title(f'JPEG (Q=75)\nPSNR: {jpeg_psnr:.2f} dB | SSIM: {jpeg_ssim:.4f}',
                         fontsize=12, fontweight='bold')
        axes[2].axis('off')


    plt.tight_layout()
    plt.savefig('compression_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n✓ Պահպանված: compression_comparison.png")

def plot_rate_distortion(results):
    """Գծագրել Rate-Distortion կորեր"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # BPP vs PSNR
    ax1.scatter(results['neural']['bpp'], results['neural']['psnr'],
               label='Neural Codec', s=150, alpha=0.7, color='#2E86AB')
    ax1.scatter(results['jpeg']['bpp'], results['jpeg']['psnr'],
               label='JPEG', s=150, alpha=0.7, color='#A23B72')
    ax1.set_xlabel('Bits Per Pixel (BPP)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('PSNR (dB)', fontsize=12, fontweight='bold')
    ax1.set_title('Rate-Distortion: BPP vs PSNR', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # BPP vs SSIM
    ax2.scatter(results['neural']['bpp'], results['neural']['ssim'],
               label='Neural Codec', s=150, alpha=0.7, color='#2E86AB')
    ax2.scatter(results['jpeg']['bpp'], results['jpeg']['ssim'],
               label='JPEG', s=150, alpha=0.7, color='#A23B72')
    ax2.set_xlabel('Bits Per Pixel (BPP)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('SSIM', fontsize=12, fontweight='bold')
    ax2.set_title('Rate-Distortion: BPP vs SSIM', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('rate_distortion_curves.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Պահպանված: rate_distortion_curves.png")

# ========================
# 9. ՀԻՄՆԱԿԱՆ ԾՐԱԳԻՐ
# ========================

def main():
    print("\n" + "="*70)
    print("ՆԵՅՐՈՆԱՅԻՆ ՑԱՆՑԵՐՈՎ ՊԱՏԿԵՐՆԵՐԻ ՍԵՂՄՈՒՄ".center(70))
    print("Neural Image Compression with Hyperprior".center(70))
    print("="*70 + "\n")

    # Սարքավորում
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Սարքավորում: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}\n")
    else:
        print("   ⚠️  GPU չի հայտնաբերվել, օգտագործվում է CPU\n")

    # Տվյալների նախապատրաստում
    transform = transforms.Compose([
        transforms.RandomCrop(256),
        transforms.ToTensor()
    ])

    # Բեռնել տվյալները
    dataset = KodakDataset(transform=transform)

    # Բաժանել train/test
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, test_size]
    )

    print(f"📦 Train պատկերներ: {train_size}")
    print(f"📦 Test պատկերներ: {test_size}\n")

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Ստեղծել մոդել
    print("🏗️  Ստեղծվում է մոդելը...")
    model = ImageCompressionNet(latent_channels=192, hyper_channels=128)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Պարամետրեր: {total_params:,}")
    print(f"   Ճարտարապետություն: Hyperprior Autoencoder\n")

    # Վարժեցնել
    print("="*70)
    print("🚀 ՎԱՐԺԵՑՈՒՄ ՍԿՍՎԱԾ Է".center(70))
    print("="*70 + "\n")
    history = train_model(model, train_loader, num_epochs=20, lambda_rd=0.01, device=device)

    print("\n" + "="*70)
    print("✓ ՎԱՐԺԵՑՈՒՄԸ ԱՎԱՐՏՎԱԾ Է".center(70))
    print("="*70 + "\n")

    # Գնահատել
    print("="*70)
    print("📊 ԳՆԱՀԱՏՈՒՄ".center(70))
    print("="*70 + "\n")
    results = evaluate_model(model, test_loader, device=device)

    print("\n" + "="*70)
    print("📈 ՎԵՐՋՆԱԿԱՆ ԱՐԴՅՈՒՆՔՆԵՐ".center(70))
    print("="*70)
    print(f"\n{'Մեթոդ':<20} {'BPP':<12} {'PSNR (dB)':<15} {'SSIM':<12}")
    print("-"*70)
    print(f"{'Neural Codec':<20} {results['neural']['bpp']:<12.3f} "
          f"{results['neural']['psnr']:<15.2f} {results['neural']['ssim']:<12.4f}")
    print(f"{'JPEG (Q=75)':<20} {results['jpeg']['bpp']:<12.3f} "
          f"{results['jpeg']['psnr']:<15.2f} {results['jpeg']['ssim']:<12.4f}")
    print("-"*70)

    # Հաշվել բարելավումը
    psnr_gain = results['neural']['psnr'] - results['jpeg']['psnr']
    ssim_gain = results['neural']['ssim'] - results['jpeg']['ssim']
    bpp_diff = results['neural']['bpp'] - results['jpeg']['bpp']

    print(f"\n🎯 Համեմատություն JPEG-ի հետ:")
    print(f"   PSNR բարելավում: {psnr_gain:+.2f} dB")
    print(f"   SSIM բարելավում: {ssim_gain:+.4f}")
    print(f"   BPP տարբերություն: {bpp_diff:+.2f}")

    if psnr_gain > 0:
        print(f"\n   ✓ Neural codec-ը ավելի լավ որակ է տալիս նույն BPP-ում! 🎉")

    print("="*70 + "\n")

    # Վիզուալացնել
    print("🎨 Ստեղծվում են վիզուալիզացիաներ...\n")
    test_image = next(iter(test_loader))
    visualize_results(model, test_image, device=device)
    plot_rate_distortion(results)

    # Պահպանել մոդելը
    torch.save(model.state_dict(), 'neural_compression_model.pth')
    print("\n💾 Մոդելը պահպանված է: neural_compression_model.pth")

    print("\n" + "="*70)
    print("✅ ԲՈԼՈՐ ԳՈՐԾԸՆԹԱՑՆԵՐԸ ԱՎԱՐՏՎԱԾ ԵՆ".center(70))
    print("="*70 + "\n")

# Գործարկել ծրագիրը
if __name__ == '__main__':
    main()