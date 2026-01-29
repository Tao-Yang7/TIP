import torch
import numpy as np
import torch.nn as nn
from torch.nn import functional as F
import math
import re
from collections import OrderedDict
import torch.distributions as dist


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: int = 16, dropout: float = 0.0,
                 dual_lora: bool = False):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)

        in_dim = base_linear.in_features
        out_dim = base_linear.out_features
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.dual_lora = dual_lora

        if self.dual_lora:
            self.A_clean = nn.Parameter(torch.zeros(rank, in_dim))
            self.B_clean = nn.Parameter(torch.zeros(out_dim, rank))
            nn.init.kaiming_uniform_(self.A_clean, a=math.sqrt(5))
            nn.init.zeros_(self.B_clean)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if hasattr(self, 'base') and hasattr(self.base, name):
                return getattr(self.base, name)
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    def forward(self, x: torch.Tensor, use_clean_lora: bool = False, not_use_lora: bool = False) -> torch.Tensor:
        y = self.base(x)

        if hasattr(self, '_use_clean_lora') and self._use_clean_lora is not None:
            use_clean_lora = self._use_clean_lora
        if hasattr(self, '_not_use_lora') and self._not_use_lora is not None:
            not_use_lora = self._not_use_lora

        if self.dual_lora:
            if use_clean_lora:
                lora_x = F.linear(self.dropout(x), self.A_clean)
                lora_out = F.linear(lora_x, self.B_clean)
            elif not_use_lora:
                lora_out = torch.zeros_like(y)
            else:
                lora_x = F.linear(self.dropout(x), self.A_clean)
                lora_out = F.linear(lora_x, self.B_clean)
        else:
            return y

        return y + self.scaling * lora_out


def inject_lora_to_visual(visual: nn.Module, target_keywords=None, rank: int = 4, alpha: int = 16,
                          dropout: float = 0.0, verbose: bool = True, dual_lora: bool = False,
                          last_n_layers: int = None):
    if target_keywords is None:
        target_keywords = ['attn.out_proj']

    replaced = []
    total_layers = None
    if last_n_layers is not None and hasattr(visual, 'transformer'):
        total_layers = len(visual.transformer.resblocks)

    for name, module in list(visual.named_modules()):
        if isinstance(module, nn.Linear) and any(k in name for k in target_keywords):
            skip_layer = False
            if last_n_layers is not None and total_layers is not None:
                parts = name.split(".")
                for i, part in enumerate(parts):
                    if part == "resblocks" and i + 1 < len(parts):
                        layer_idx = int(parts[i + 1])
                        if layer_idx < (total_layers - last_n_layers):
                            skip_layer = True

            if not skip_layer:
                parent_path = name.rsplit(".", 1)[0] if "." in name else ""
                child_name = name.split(".")[-1]
                parent = visual
                if parent_path:
                    for part in parent_path.split("."):
                        parent = getattr(parent, part)
                setattr(parent, child_name,
                        LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout, dual_lora=dual_lora))
                replaced.append(name)
    return replaced


def freeze_backbone_except_lora(visual: nn.Module):
    for name, param in visual.named_parameters():
        requires = any(x in name for x in [".A_clean", ".B_clean", ".A", ".B"])
        param.requires_grad_(requires)


class ytVisualWithLocal(nn.Module):
    def __init__(self, visual_encoder):
        super().__init__()
        self.visual = visual_encoder

    def forward(self, x):
        visual = self.visual
        x = visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        x = torch.cat(
            [visual.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], device=x.device), x], dim=1)
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)
        x = visual.transformer(x)
        x = visual.ln_post(x)

        cls_embeds = x[:, 0, :]
        patch_embeds = x[:, 1:, :]

        if visual.proj is not None:
            cls_embeds = cls_embeds @ visual.proj
            patch_embeds = patch_embeds @ visual.proj
        return cls_embeds, patch_embeds


class NegaPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        dtype = next(clip_model.parameters()).dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        n_ctx = cfg['N_CTX']
        n_nega_ctx = cfg['NEGA_CTX']

        ctx_init = cfg.get('CTX_INIT', "").replace("\"{}\"", "").replace(".", "").replace("_", " ")
        words = re.findall(r'\b\w+\b', ctx_init)
        n_ctx = len(words)

        import clip
        prompt = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = clip_model.token_embedding(prompt).type(dtype)

        ctx_vectors = embedding[0, 1: 1 + n_ctx, :].unsqueeze(0).repeat(1 + n_nega_ctx, 1, 1)

        self.ctx_positive = nn.Parameter(ctx_vectors[0:1, :, :])
        self.ctx_negative = nn.Parameter(ctx_vectors[1:, :, :])

        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [ctx_init + " " + name for name in classnames]
        tokenized = torch.cat([clip.tokenize(p) for p in prompts]).cuda()

        with torch.no_grad():
            embed = clip_model.token_embedding(tokenized).type(dtype)

        self.register_buffer("token_prefix", embed.unsqueeze(1)[:, :, :1, :])
        self.register_buffer("token_suffix", embed.unsqueeze(1)[:, :, 1 + n_ctx:, :])
        self.n_cls = len(classnames)
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized

    def forward(self, modify_to_ori=None):
        ctx_p = self.ctx_positive.unsqueeze(0).expand(self.n_cls, -1, -1, -1)
        ctx_n = self.ctx_negative.unsqueeze(0).expand(self.n_cls, -1, -1, -1)
        ctx = torch.cat([ctx_p, ctx_n], dim=1)

        prefix = self.token_prefix
        suffix = self.token_suffix
        return torch.cat([prefix, ctx, suffix], dim=2)


class NegaTextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = next(clip_model.parameters()).dtype

    def forward(self, prompts, tokenized_prompts):
        if len(prompts.shape) == 4:
            prompts = prompts.flatten(0, 1)
        x = prompts + self.positional_embedding.type(self.dtype)
        x = self.transformer(x)
        x = self.ln_final(x).type(self.dtype)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.flatten().argmax(
            dim=-1) if tokenized_prompts.ndim > 2 else tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class NegaPromptCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = NegaPromptLearner(cfg, classnames, clip_model)
        self.image_encoder = clip_model.visual
        self.text_encoder = NegaTextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = next(clip_model.parameters()).dtype

        if cfg.get('delora', False):
            inject_lora_to_visual(self.image_encoder,
                                  target_keywords=['attn.qkv', 'mlp.c_fc', 'mlp.c_proj', 'attn.out_proj'],
                                  rank=cfg.get('rank', 2), alpha=8, dual_lora=True,
                                  last_n_layers=cfg.get('partial', 1))
            freeze_backbone_except_lora(self.image_encoder)

    def forward(self, image):
        prompts = self.prompt_learner()
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = F.normalize(text_features, dim=-1)

        image_features = self.image_encoder(image.type(self.dtype))
        image_features = F.normalize(image_features, dim=-1)

        return self.logit_scale.exp() * image_features @ text_features.t()

    def get_lora_logits(self, data):
        for m in self.image_encoder.modules():
            if isinstance(m, LoRALinear):
                m._use_clean_lora = True

        logits = self.forward(data)

        for m in self.image_encoder.modules():
            if isinstance(m, LoRALinear):
                m._use_clean_lora = None
        return logits