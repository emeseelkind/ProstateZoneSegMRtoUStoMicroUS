"""Port of FreqDINO (Zhang, Xu, Li et al., arXiv:2512.11335,
"FreqDINO: Frequency-Guided Adaptation for Generalized Boundary-Aware
Ultrasound Image Segmentation") onto THIS project's own DINOv3 backbone
loading path, not the paper's own reference implementation's (timm/HF-hub
based) loading path.

Ported directly from the paper's own public code
(github.com/MingLang-FD/FreqDINO, model.py, MIT license, cloned and read
2026-11-23) -- class bodies for MultiScaleFrequencyExtraction (MSFE),
FrequencyBoundaryAlignment (FBAA), BoundaryPrototypeGenerator (FGBP),
FrequencySpatialCrossAttention and the UpBlock/decoder machinery are
copied near-verbatim (module structure, forward logic, hyperparameters:
Haar wavelet J=1, 2 scales, 512-d frequency features, 64-d boundary
prototype, 8-head cross-attention, fusion weights 0.3/0.2/alpha=beta=0.5)
-- NOT reimplemented from the paper's prose, since the real code was
available and is the authoritative source.

Two deliberate deviations from the reference implementation, both
required to fit this project's existing pipeline, both flagged here and
again in train_zone_segmentation_freqdino.py's own docstring:

1. NO per-block Adapter/prompt-learning wrapper on the backbone. The
   reference code's "frozen backbone" is not actually fully frozen -- it
   wraps every ViT block in a small trainable `Adapter` (prompt_learn
   MLP, reduction=16) and trains those alongside the frequency modules.
   This project's own `build_model()` (train_zone_segmentation_head.py)
   freezes the backbone completely with no such adapters, and the
   explicit instruction for this port was to keep that backbone
   loading/freezing path unchanged -- so this version tests FreqDINO's
   frequency/boundary modules on a FULLY frozen backbone, not the
   reference's lightly-adapted one. This is very likely a real
   handicap relative to the paper's own numbers, not a neutral choice.
2. Mask head outputs 5 classes (background+PZ+TZ+urethra+AFMS), not the
   reference's 1 (binary US segmentation). Mask loss stays this
   project's own cross_entropy + soft_dice_loss (unchanged from
   train_zone_segmentation_head.py), not the reference's BinaryMaskLoss
   (dice + focal on a sigmoid output) -- binary-only, doesn't apply to a
   multi-class problem. The boundary head stays binary (boundary vs.
   not, BCEWithLogits) exactly as the reference does, since that part's
   formulation doesn't depend on class count -- boundary GT is generated
   here from this project's multi-class propagated labels via a
   morphological any-neighbor-differs rule (train_zone_segmentation_freqdino.py's
   `make_boundary_target`), not from the reference's own binary mask
   annotations (different data format, same idea).

Feature extraction: the reference code takes timm's `forward_features`
(after stripping a computed number of "special" tokens) as its single-
scale 32x32 feature map (512px input, patch16). This project's own
DinoVisionTransformer exposes patch tokens directly and unambiguously as
`forward_features(x)['x_norm_patchtokens']` (verified directly: shape
[B, 196, 1024] for a 224px input, 196 = 14x14, no special-token-count
guessing needed) -- used here instead of porting the reference's
token-counting logic, since this project's own interface makes it
unnecessary, not because of any architectural difference.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(self.up(x))


class MultiScaleFrequencyExtraction(nn.Module):
    """MSFE: Haar wavelet decomposition at 2 scales (original + 2x
    downsampled), separating low-frequency (structural) from
    high-frequency (boundary) content, per-scale 1x1-conv encoded to a
    shared 512-d frequency feature space."""

    def __init__(self, in_dim=1024, out_dim=512, wavelet="haar"):
        super().__init__()
        self.dwt = DWTForward(J=1, mode="zero", wave=wavelet)
        self.high_encoder = nn.Conv2d(in_dim * 3, out_dim, 1)
        self.low_encoder = nn.Conv2d(in_dim, out_dim, 1)

    def extract_freq_single_scale(self, feat):
        B, C, H, W = feat.shape
        with torch.amp.autocast("cuda", enabled=False):
            feat_fp32 = feat.float()
            yL, yH = self.dwt(feat_fp32)
            H_dir = yH[0][:, :, 0, :, :]
            V_dir = yH[0][:, :, 1, :, :]
            D_dir = yH[0][:, :, 2, :, :]
            freq_high = torch.cat([H_dir, V_dir, D_dir], dim=1)
        freq_high_up = F.interpolate(freq_high, size=(H, W), mode="bilinear", align_corners=True)
        freq_low_up = F.interpolate(yL, size=(H, W), mode="bilinear", align_corners=True)
        return self.high_encoder(freq_high_up), self.low_encoder(freq_low_up)

    def forward(self, feat):
        high_fine, low_global = self.extract_freq_single_scale(feat)
        feat_down = F.avg_pool2d(feat, kernel_size=2)
        high_coarse, _ = self.extract_freq_single_scale(feat_down)
        high_coarse_up = F.interpolate(high_coarse, size=feat.shape[-2:], mode="bilinear", align_corners=True)
        return {"high_fine": high_fine, "high_coarse": high_coarse_up, "low_global": low_global}


class FrequencyBoundaryAlignment(nn.Module):
    """FBAA: generates boundary attention from high-freq features and
    structure attention from low-freq features, fuses them (learnable
    alpha/beta, init 0.5/0.5) into a single attention map that
    multiplicatively enhances the spatial backbone features (fusion
    weight 0.3)."""

    def __init__(self, freq_dim=512):
        super().__init__()
        self.boundary_attn_gen = nn.Sequential(
            nn.Conv2d(freq_dim, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1), nn.Sigmoid(),
        )
        self.structure_attn_gen = nn.Sequential(
            nn.Conv2d(freq_dim, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1), nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))

    def forward(self, freq_dict, spatial_feat):
        attn_boundary = self.boundary_attn_gen(freq_dict["high_fine"])
        attn_structure = self.structure_attn_gen(freq_dict["low_global"])
        combined_attn = self.alpha * attn_boundary + self.beta * attn_structure
        return spatial_feat + 0.3 * spatial_feat * combined_attn


class BoundaryPrototypeGenerator(nn.Module):
    """FGBP: distills the two high-frequency scales into a compact 64-d
    boundary prototype map."""

    def __init__(self, freq_dim=512, proto_dim=64):
        super().__init__()
        self.boundary_extractor = nn.Sequential(
            nn.Conv2d(freq_dim * 2, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.proto_generator = nn.Sequential(
            nn.Conv2d(128, proto_dim, 1), nn.BatchNorm2d(proto_dim), nn.ReLU(inplace=True),
        )

    def forward(self, freq_dict):
        high_concat = torch.cat([freq_dict["high_fine"], freq_dict["high_coarse"]], dim=1)
        return self.proto_generator(self.boundary_extractor(high_concat))


class FrequencySpatialCrossAttention(nn.Module):
    """8-head cross-attention: query from spatial backbone features, key
    and value from the boundary prototype map; output added back with a
    small learnable fusion weight (init 0.2)."""

    def __init__(self, spatial_dim=1024, proto_dim=64, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = spatial_dim // num_heads
        self.query_proj = nn.Conv2d(spatial_dim, spatial_dim, 1)
        self.key_proj = nn.Conv2d(proto_dim, spatial_dim, 1)
        self.value_proj = nn.Conv2d(proto_dim, spatial_dim, 1)
        self.out_proj = nn.Conv2d(spatial_dim, spatial_dim, 1)
        self.fusion_weight = nn.Parameter(torch.tensor(0.2))

    def forward(self, spatial_feat, boundary_proto):
        B, C, H, W = spatial_feat.shape
        Q = self.query_proj(spatial_feat).view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        K = self.key_proj(boundary_proto).view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        V = self.value_proj(boundary_proto).view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        attn = F.softmax(torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5), dim=-1)
        out = torch.matmul(attn, V).transpose(2, 3).contiguous().view(B, C, H, W)
        return spatial_feat + self.fusion_weight * self.out_proj(out)


class FreqDINOSegmentationDecoder(nn.Module):
    """Ported from the reference's BoundaryGuidedDecoder, generalized
    from 1-channel binary mask to n_classes. Boundary head stays
    1-channel (boundary vs. not, class-agnostic) -- its own formulation
    doesn't depend on how many foreground classes there are."""

    def __init__(self, in_dim=1024, n_classes=5):
        super().__init__()
        self.up1 = UpBlock(in_dim, 256)
        self.up2 = UpBlock(256, 128)
        self.up3 = UpBlock(128, 64)
        self.up4 = UpBlock(64, 32)
        self.boundary_head = nn.Conv2d(32, 1, 1)
        self.boundary_enhance = nn.Conv2d(1, 32, 3, padding=1)
        self.mask_head = nn.Conv2d(64, n_classes, 1)  # 32 shared + 32 boundary_feat

    def forward(self, x):
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        shared = self.up4(x)
        boundary_logits = self.boundary_head(shared)
        boundary_feat = self.boundary_enhance(torch.sigmoid(boundary_logits))
        mask_logits = self.mask_head(torch.cat([shared, boundary_feat], dim=1))
        return mask_logits, boundary_logits


class FreqDINOModel(nn.Module):
    """Wraps an ALREADY-loaded, already-frozen DINOv3 backbone (pass in
    the same object train_zone_segmentation_head.py's build_model()
    constructs -- this class does not load or freeze it itself) with the
    full FreqDINO module stack: MSFE -> FBAA -> FGBP+CrossAttn -> dual-head decoder."""

    def __init__(self, backbone, img_size=224, feat_dim=1024, n_classes=5, wavelet="haar"):
        super().__init__()
        self.backbone = backbone
        self.img_size = img_size
        self.grid_size = img_size // 16
        self.msfe = MultiScaleFrequencyExtraction(feat_dim, 512, wavelet)
        self.fbaa = FrequencyBoundaryAlignment(freq_dim=512)
        self.fgbp = BoundaryPrototypeGenerator(freq_dim=512, proto_dim=64)
        self.cross_attn = FrequencySpatialCrossAttention(spatial_dim=feat_dim, proto_dim=64, num_heads=8)
        self.decoder = FreqDINOSegmentationDecoder(in_dim=feat_dim, n_classes=n_classes)

    def _feat_map(self, x):
        tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]  # [B, grid*grid, C]
        B, N, C = tokens.shape
        return tokens.permute(0, 2, 1).reshape(B, C, self.grid_size, self.grid_size)

    def forward(self, x):
        feat_map = self._feat_map(x)
        freq_dict = self.msfe(feat_map)
        enhanced = self.fbaa(freq_dict, feat_map)
        boundary_proto = self.fgbp(freq_dict)
        refined = self.cross_attn(enhanced, boundary_proto)
        mask_logits, boundary_logits = self.decoder(refined)
        return mask_logits, boundary_logits

    @torch.no_grad()
    def predict(self, x, rescale_to=None):
        """Matches the interface train_zone_segmentation_head.py's model
        (DINOv3 segmentation_decoder) exposes, for drop-in use in the
        existing Stage 3 inference/visualization scripts -- mask logits
        only, boundary head ignored here."""
        mask_logits, _ = self.forward(x)
        if rescale_to is not None:
            mask_logits = F.interpolate(mask_logits, size=rescale_to, mode="bilinear", align_corners=False)
        return mask_logits
