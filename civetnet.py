import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["Photograph", "Diploma", "Family Card", "National Identity Card", "Statement Letter",
           "Regulation Document", "Unrecognized"]
IMAGE_SIZE = 384
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

EFFNETV2S = "tf_efficientnetv2_s.in21k_ft_in1k"
VIT_S16_224 = "vit_small_patch16_224.augreg_in21k_ft_in1k"
VIT_S16_384 = "vit_small_patch16_384.augreg_in21k_ft_in1k"
CVT13 = "microsoft/cvt-13-384-22k"

CONFIGS = {
    "Civet-S4-2": ("civet", 1, 4, 2), "Civet-S4-4": ("civet", 1, 4, 4), "Civet-S4-8": ("civet", 1, 4, 8),
    "Civet-S8-2": ("civet", 2, 8, 2), "Civet-S8-4": ("civet", 2, 8, 4), "Civet-S8-8": ("civet", 2, 8, 8),
    "Civet-S16-2": ("civet", 3, 16, 2), "Civet-S16-4": ("civet", 3, 16, 4), "Civet-S16-8": ("civet", 3, 16, 8),
    "Civet-Full-4": ("civet", None, 32, 4),
    "EfficientNetV2-S": ("efficientnetv2", None, 32, 0),
    "ViT-S/16": ("vit", None, 16, 12),
    "CvT-13": ("cvt", None, 16, 13),
}


def normalization(config):
    return IMAGENET if CONFIGS[config][0] == "cvt" else HALF


class TransformerBlock(nn.Module):

    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class CivetHead(nn.Module):

    def __init__(self, num_classes, n_tokens, feat_channels, embed_dim=384, num_heads=6, num_blocks=4,
                 mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.projection = nn.Linear(feat_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    @torch.no_grad()
    def init_from_vit(self, name=VIT_S16_224):
        import timm
        vit = timm.create_model(name, pretrained=True)
        assert vit.embed_dim == self.cls_token.shape[-1]
        for dst, src in zip(self.blocks, vit.blocks[:len(self.blocks)]):
            dst.norm1.load_state_dict(src.norm1.state_dict())
            dst.norm2.load_state_dict(src.norm2.state_dict())
            dst.attn.in_proj_weight.copy_(src.attn.qkv.weight)
            dst.attn.in_proj_bias.copy_(src.attn.qkv.bias)
            dst.attn.out_proj.weight.copy_(src.attn.proj.weight)
            dst.attn.out_proj.bias.copy_(src.attn.proj.bias)
            dst.mlp[0].load_state_dict(src.mlp.fc1.state_dict())
            dst.mlp[3].load_state_dict(src.mlp.fc2.state_dict())
        self.norm.load_state_dict(vit.norm.state_dict())
        self.cls_token.copy_(vit.cls_token + vit.pos_embed[:, :1])
        grid_src = int((vit.pos_embed.shape[1] - 1) ** 0.5)
        grid = int((self.pos_embed.shape[1] - 1) ** 0.5)
        pos = vit.pos_embed[:, 1:].reshape(1, grid_src, grid_src, -1).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(grid, grid), mode="bicubic", align_corners=False)
        self.pos_embed[:, 1:].copy_(pos.permute(0, 2, 3, 1).reshape(1, grid * grid, -1))
        self.pos_embed[:, :1].zero_()
        return self

    def forward(self, tokens):
        x = self.projection(tokens)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        x = self.dropout(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x)[:, 0])


class CivetTruncated(nn.Module):

    def __init__(self, out_index, stride, depth, num_classes=len(CLASSES), res=IMAGE_SIZE, grid=12, pretrained=False):
        super().__init__()
        import timm
        m = timm.create_model(EFFNETV2S, pretrained=pretrained, drop_path_rate=0.2)
        info = m.feature_info[out_index]
        n_stages = int(info["module"].split(".")[1]) + 1
        self.bb = nn.Sequential(m.conv_stem, m.bn1, *m.blocks[:n_stages])
        k = res // grid // stride
        assert k >= 1 and k * grid * stride == res, (res, grid, stride)
        self.pool = nn.AvgPool2d(k) if k > 1 else nn.Identity()
        self.head = CivetHead(num_classes, n_tokens=grid * grid, feat_channels=info["num_chs"], num_blocks=depth)
        if pretrained:
            self.head.init_from_vit()

    def forward(self, x):
        return self.head(self.pool(self.bb(x)).flatten(2).transpose(1, 2))


class CivetFull(nn.Module):

    def __init__(self, depth=4, num_classes=len(CLASSES), pretrained=False):
        super().__init__()
        import timm
        self.bb = timm.create_model(EFFNETV2S, pretrained=pretrained, num_classes=0, global_pool="", drop_path_rate=0.2)
        self.head = CivetHead(num_classes, n_tokens=144, feat_channels=1280, num_blocks=depth)
        if pretrained:
            self.head.init_from_vit()

    def forward(self, x):
        return self.head(self.bb.forward_features(x).flatten(2).transpose(1, 2))


class CvT(nn.Module):

    def __init__(self, num_classes=len(CLASSES), pretrained=False):
        super().__init__()
        from transformers import CvtConfig, CvtForImageClassification
        if pretrained:
            self.m = CvtForImageClassification.from_pretrained(CVT13, num_labels=num_classes,
                                                               ignore_mismatched_sizes=True)
        else:
            cfg = CvtConfig.from_pretrained(CVT13)
            cfg.num_labels = num_classes
            self.m = CvtForImageClassification(cfg)

    def forward(self, x):
        return self.m(pixel_values=x).logits


def build_model(config, num_classes=len(CLASSES), pretrained=False):
    import timm
    family, out_index, stride, depth = CONFIGS[config]
    if family == "civet":
        m = CivetFull(depth, num_classes, pretrained) if out_index is None else \
            CivetTruncated(out_index, stride, depth, num_classes, pretrained=pretrained)
        return m, m.head
    if family == "efficientnetv2":
        m = timm.create_model(EFFNETV2S, pretrained=pretrained, num_classes=num_classes, drop_path_rate=0.2)
        return m, m.get_classifier()
    if family == "vit":
        m = timm.create_model(VIT_S16_384, pretrained=pretrained, num_classes=num_classes)
        head = m.get_classifier()
    else:
        m = CvT(num_classes, pretrained)
        head = m.m.classifier
    if pretrained:
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    return m, head


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model, _ = build_model(ck["config"], len(ck["classes"]))
    model.load_state_dict(ck["state_dict"], strict=True)
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return model.to(device).eval(), meta
