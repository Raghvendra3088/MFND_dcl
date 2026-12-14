"""
unified_cfca_sahn.py
====================
Unified Architecture combining:
  - M0-M5 (CFCA-I): Gated Cross-Attention, Importance Heads, Dual-Max L_FG, Inconsistency Head L_inc
  - SAHN-DCL: Overlap-Masked + Ambiguity-Filtered Bounded Contrastive Losses
  - E1-E4 + V2 Fixes: Multi-Scale Global+Local Pooling, Hybrid Multi-Backbone Fusion
    (Chinese-CLIP ViT-H/14 + Swin-Base + ViT-Base + End-to-End Fine-Tuned Chinese-RoBERTa),
    patch_mask_k=3 (6% masking), LayerNorm classifier, learnable tau clamped in [0.05, 0.50].
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class Importance(nn.Module):
    """a_i = softmax_i( w^T tanh(W h_i + b) ), padded tokens -> 0 weight."""
    def __init__(self, d, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, x, mask):
        s = self.net(x).squeeze(-1).masked_fill(~mask, -1e4)
        return F.softmax(s, dim=-1)


class MHGatedCrossAttn(nn.Module):
    """x attends y with importance prior and per-token gated residual."""
    def __init__(self, d=128, heads=4, drop=0.15):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.gate = nn.Linear(2 * d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, y, y_mask, y_prior=None):
        B, Lx, d = x.shape
        Ly = y.size(1)
        xn = self.n1(x)
        q = self.q(xn).view(B, Lx, self.h, self.dh).transpose(1, 2)
        k = self.k(y).view(B, Ly, self.h, self.dh).transpose(1, 2)
        v = self.v(y).view(B, Ly, self.h, self.dh).transpose(1, 2)
        logit = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if y_prior is not None:
            logit = logit + torch.log(y_prior.clamp_min(1e-6))[:, None, None, :]
        logit = logit.masked_fill(~y_mask[:, None, None, :], -1e4)
        A = logit.softmax(-1)
        C = self.o((A @ v).transpose(1, 2).reshape(B, Lx, d))
        g = torch.sigmoid(self.gate(torch.cat([xn, C], -1)))
        out = self.n2(x + self.drop(g * C + (1 - g) * xn))
        return out, g, A.mean(1)


def align_matrix(t, a, tmask, v, b, mode="max"):
    """Dual-Max symmetric fine-grained token-to-patch alignment matrix S."""
    t, v = F.normalize(t, dim=-1), F.normalize(v, dim=-1)
    if mode == "sum":
        return (a.unsqueeze(-1) * t).sum(1) @ (b.unsqueeze(-1) * v).sum(1).T
    S = torch.einsum("ild,jmd->ijlm", t, v)
    t2v = (S.max(-1).values * a.unsqueeze(1)).sum(-1)
    S_m = S.masked_fill(~tmask[:, None, :, None], -1e4)
    v2t = (S_m.max(-2).values * b.unsqueeze(0)).sum(-1)
    return 0.5 * (t2v + v2t)


class LearnableTau(nn.Module):
    """Learnable temperature strictly bounded in [0.05, 0.50] (Change 5)."""
    def __init__(self, tau=0.15, tmin=0.05, tmax=0.50):
        super().__init__()
        self.tmin, self.tmax = tmin, tmax
        x = min(max((tau - tmin) / (tmax - tmin), 0.01), 0.99)
        self.theta = nn.Parameter(torch.tensor(math.log(x / (1 - x))))

    def forward(self):
        return self.tmin + (self.tmax - self.tmin) * torch.sigmoid(self.theta)


class FGLoss(nn.Module):
    def __init__(self, tau=0.15, tmin=0.05, tmax=0.50):
        super().__init__()
        self.tau = LearnableTau(tau, tmin=tmin, tmax=tmax)

    def forward(self, S, group_ids=None):
        logits = torch.clamp(S / self.tau(), min=-50.0, max=50.0)
        if group_ids is not None:
            g_col = group_ids.view(-1, 1)
            identity = torch.eye(S.size(0), dtype=torch.bool, device=S.device)
            same_group_off = torch.eq(g_col, g_col.T) & (~identity)
            logits = logits.masked_fill(same_group_off, -1e4)
        y = torch.arange(S.size(0), device=S.device)
        return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA adapter wrapping a frozen nn.Linear."""
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0, drop: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / float(r)
        self.lora_a = nn.Parameter(torch.randn(base.in_features, r) * (1.0 / math.sqrt(base.in_features)))
        self.lora_b = nn.Parameter(torch.zeros(r, base.out_features))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_a @ self.lora_b) * self.scale


def apply_roberta_lora(roberta_model, r: int = 4, alpha: float = 8.0):
    for p in roberta_model.parameters():
        p.requires_grad = False
    for layer in roberta_model.encoder.layer:
        layer.attention.self.query = LoRALinear(layer.attention.self.query, r=r, alpha=alpha)
        layer.attention.self.value = LoRALinear(layer.attention.self.value, r=r, alpha=alpha)
    if hasattr(roberta_model, "gradient_checkpointing_enable"):
        roberta_model.enable_input_require_grads()
        roberta_model.gradient_checkpointing_enable()


class InconsistencyHead(nn.Module):
    """Self-supervised cross-modal inconsistency head from CFCA-I (M5)."""
    def __init__(self, d=128, p=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, p),
        )
        self.score = nn.Linear(p, 1)

    def forward(self, t, v):
        f = self.mlp(torch.cat([(t - v).abs(), t * v], -1))
        return f, self.score(f).squeeze(-1)


class UnifiedCFCASAHN(nn.Module):
    """
    Unified Model combining:
      1. End-to-End Fine-Tuned Chinese-RoBERTa (full post L=192)
      2. Full-length Chinese-CLIP ViT-H/14 text tokens (L=160) & multi-image patches (49)
      3. Multi-image Swin-Base spatial patches (49) & ViT-Base CLS
      4. Dual CFCA-I Gated Cross-Attention Streams + Claim/Region Importance + Dual-Max L_FG
      5. Cross-Modal Inconsistency Head L_inc
      6. Multi-Scale Global CLS + Local Attended Summary Pooling + LayerNorm Classifier (Fix 1 & 2)
    """
    def __init__(
        self,
        roberta_path="hfl/chinese-roberta-wwm-ext",
        d_clip=1024,
        d_swin=1024,
        d_vit=768,
        d_rob=768,
        d=128,
        heads=4,
        drop=0.3,
        extra_dim=0,
        word_mask_p=0.10,
        patch_mask_k=3,        # Fix 1: k=3 out of 49 (6% masking)
        freeze_roberta_layers=10,
        stream_drop=0.15,
        branch_weights=(0.40, 0.40, 0.20),
        use_roberta_stream=True,
        use_inc=True,
        use_fg=True,
        use_ocr=False,
        ocr_deep=False,
        use_aux_vis=True,
        gate_aux_vis=False,
        lora_r=0,
        decoupled_rob=False,
        uncertainty_gate=False,
    ):
        super().__init__()
        self.d = d
        self.extra_dim = extra_dim
        self.word_mask_p = word_mask_p
        self.patch_mask_k = patch_mask_k
        self.stream_drop = stream_drop
        self.branch_weights = branch_weights
        self.use_roberta_stream = use_roberta_stream
        self.use_inc = use_inc
        self.use_fg = use_fg
        self.use_ocr = use_ocr
        self.ocr_deep = ocr_deep and use_ocr
        self.use_aux_vis = use_aux_vis
        self.gate_aux_vis = gate_aux_vis and use_aux_vis
        self.lora_r = lora_r
        self.decoupled_rob = decoupled_rob and use_roberta_stream
        self.uncertainty_gate = uncertainty_gate and use_roberta_stream

        # Live Chinese-RoBERTa encoder
        if use_roberta_stream:
            self.roberta = AutoModel.from_pretrained(roberta_path, local_files_only=os.path.isdir(roberta_path))
            if lora_r > 0:
                apply_roberta_lora(self.roberta, r=lora_r, alpha=lora_r * 2.0)
            elif freeze_roberta_layers > 0:
                for p in self.roberta.embeddings.parameters():
                    p.requires_grad = False
                for layer in self.roberta.encoder.layer[:freeze_roberta_layers]:
                    for p in layer.parameters():
                        p.requires_grad = False

        # Stream 1: Chinese-CLIP Semantic Token <-> Patch CFCA-I
        self.proj_t_clip = nn.Sequential(
            nn.LayerNorm(d_clip), nn.Linear(d_clip, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, d)
        )
        self.proj_i_clip = nn.Sequential(
            nn.LayerNorm(d_clip), nn.Linear(d_clip, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, d)
        )
        self.imp_t_c = Importance(d)
        self.imp_i_c = Importance(d)
        self.ca_t2i_c = MHGatedCrossAttn(d, heads, drop=0.15)
        self.ca_i2t_c = MHGatedCrossAttn(d, heads, drop=0.15)

        # Stream 2: Live RoBERTa Tokens <-> Swin Spatial Patches CFCA-I
        if use_roberta_stream:
            self.proj_t_rob = nn.Sequential(
                nn.LayerNorm(d_rob), nn.Linear(d_rob, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, d)
            )
            self.proj_i_swin = nn.Sequential(
                nn.LayerNorm(d_swin), nn.Linear(d_swin, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, d)
            )
            self.imp_t_r = Importance(d)
            self.imp_i_s = Importance(d)
            self.ca_t2i_r = MHGatedCrossAttn(d, heads, drop=0.15)
            self.ca_i2t_r = MHGatedCrossAttn(d, heads, drop=0.15)

        # Multi-Scale Global CLS Projections (Fix 2: LayerNorm)
        self.proj_clip_tc = nn.Sequential(nn.LayerNorm(d_clip), nn.Linear(d_clip, d), nn.GELU(), nn.Dropout(drop))
        self.proj_clip_ic = nn.Sequential(nn.LayerNorm(d_clip), nn.Linear(d_clip, d), nn.GELU(), nn.Dropout(drop))
        if self.use_aux_vis:
            self.proj_swin_ic = nn.Sequential(nn.LayerNorm(d_swin), nn.Linear(d_swin, d), nn.GELU(), nn.Dropout(drop))
            self.proj_vit_ic = nn.Sequential(nn.LayerNorm(d_vit), nn.Linear(d_vit, d), nn.GELU(), nn.Dropout(drop))
            if self.gate_aux_vis:
                self.aux_swin_gate = nn.Parameter(torch.tensor(-1.73))  # sigmoid ~ 0.15
                self.aux_vit_gate = nn.Parameter(torch.tensor(-1.73))
        if use_roberta_stream:
            self.proj_rob_gc = nn.Sequential(
                nn.LayerNorm(2 * d_rob), nn.Linear(2 * d_rob, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, d)
            )

        # Inconsistency Head (from M5)
        if use_inc:
            self.inc_head = InconsistencyHead(d, p=32)

        # Contrastive projection heads (decoupled_rob keeps joint backbone purely CLIP[/AuxVis])
        joint_has_rob = use_roberta_stream and (not self.decoupled_rob)
        text_dim = 4 * d if joint_has_rob else 2 * d
        base_img_chunks = 4 if self.use_aux_vis else 2
        img_dim = (base_img_chunks + (1 if joint_has_rob else 0)) * d
        self.text_modal_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, 2 * d))
        self.img_modal_proj = nn.Sequential(nn.LayerNorm(img_dim), nn.Linear(img_dim, 2 * d))
        self.sample_proj = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        if use_ocr:
            self.proj_ocr_c = nn.Sequential(nn.LayerNorm(d_clip), nn.Linear(d_clip, d), nn.GELU(), nn.Dropout(drop))
            if self.ocr_deep:
                self.inc_ocr_head = InconsistencyHead(d, p=32)
                self.ocr_to_ztext = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU())
                self.ocr_z_scale = nn.Parameter(torch.tensor(0.25))

        # Final Classifier (Fix 2: LayerNorm only, zero BatchNorm1d) + Deep-Supervised Stream Heads
        diag_dim = (2 if joint_has_rob else 1) if use_fg else 0
        inc_dim = 32 if use_inc else 0
        ocr_dim = (d + 3 + (32 if self.ocr_deep else 0)) if use_ocr else 0

        clip_branch_dim = (2 + base_img_chunks) * d + inc_dim + (1 if use_fg else 0) + ocr_dim
        self.clf_clip = nn.Sequential(
            nn.Linear(clip_branch_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(256, 2),
        )
        if use_roberta_stream:
            rob_branch_dim = 3 * d + (1 if use_fg else 0)
            self.clf_rob = nn.Sequential(
                nn.Linear(rob_branch_dim, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(192, 2),
            )

        meta_hidden = 64 if extra_dim > 0 else 0
        if extra_dim > 0:
            self.meta_proj = nn.Sequential(
                nn.Linear(extra_dim, meta_hidden),
                nn.LayerNorm(meta_hidden),
                nn.GELU(),
            )
            self.clf_meta = nn.Linear(meta_hidden, 2)

        clf_in_dim = text_dim + img_dim + inc_dim + diag_dim + ocr_dim + meta_hidden
        self.clf = nn.Sequential(
            nn.Linear(clf_in_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(192, 2),
        )

    def _apply_patch_mask(self, it_c, it_s):
        B, M, _ = it_c.shape
        it_c = it_c.clone()
        it_s = it_s.clone()
        for b in range(B):
            perm = torch.randperm(M, device=it_c.device)[:self.patch_mask_k]
            it_c[b, perm] = 0.0
            it_s[b, perm] = 0.0
        return it_c, it_s

    def _pair_clip(self, tt_c, tm_c, it_c):
        Ht_c = self.proj_t_clip(tt_c)
        Hi_c = self.proj_i_clip(it_c)
        im = torch.ones(Hi_c.shape[:2], dtype=torch.bool, device=Hi_c.device)
        a_c = self.imp_t_c(Ht_c, tm_c)
        b_c = self.imp_i_c(Hi_c, im)
        Tt_c, _, _ = self.ca_t2i_c(Ht_c, Hi_c, im, b_c)
        Ii_c, _, _ = self.ca_i2t_c(Hi_c, Ht_c, tm_c, a_c)
        T_c = (a_c.unsqueeze(-1) * Tt_c).sum(1)
        I_c = (b_c.unsqueeze(-1) * Ii_c).sum(1)
        return Ht_c, Hi_c, a_c, b_c, T_c, I_c

    def forward(
        self,
        tt_c, tm_c, it_c,
        it_swin,
        clip_t_cls, clip_i_cls,
        swin_i_cls, vit_i_cls,
        rob_input_ids=None, rob_attn_mask=None,
        meta=None,
        ocr_cls=None, ocr_tok=None, ocr_mask=None, has_ocr=None,
    ):
        B = tt_c.size(0)

        # Training multimodal regularization (Change 4 + Fix 1: k=3)
        if self.training:
            if self.word_mask_p > 0:
                drop_mask_c = (torch.rand(tt_c.shape[:2], device=tt_c.device) >= self.word_mask_p).unsqueeze(-1)
                tt_c = tt_c * drop_mask_c
            if self.patch_mask_k > 0:
                it_c, it_swin = self._apply_patch_mask(it_c, it_swin)

        # Stream 1: CLIP semantic CFCA-I
        Ht_c, Hi_c, a_c, b_c, T_c, I_c = self._pair_clip(tt_c, tm_c, it_c)
        S_c = align_matrix(Ht_c, a_c, tm_c, Hi_c, b_c, mode="max")

        c_tc = self.proj_clip_tc(clip_t_cls)
        c_ic = self.proj_clip_ic(clip_i_cls)
        text_parts = [c_tc, T_c]
        img_parts = [c_ic, I_c]
        if self.use_aux_vis:
            s_ic = self.proj_swin_ic(swin_i_cls)
            v_ic = self.proj_vit_ic(vit_i_cls)
            if self.gate_aux_vis:
                s_ic = torch.sigmoid(self.aux_swin_gate) * s_ic
                v_ic = torch.sigmoid(self.aux_vit_gate) * v_ic
            img_parts.extend([s_ic, v_ic])
        S_r = None

        # Stream 2: End-to-End Fine-Tuned RoBERTa <-> Swin Spatial CFCA-I
        if self.use_roberta_stream and rob_input_ids is not None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=tt_c.is_cuda):
                rob_out = self.roberta(input_ids=rob_input_ids, attention_mask=rob_attn_mask)
                rob_seq = rob_out.last_hidden_state.float()
            rob_mask_bool = rob_attn_mask.bool()
            rob_cls = rob_seq[:, 0, :]
            rob_mean = (rob_seq * rob_mask_bool.unsqueeze(-1).float()).sum(1) / rob_mask_bool.sum(1, keepdim=True).clamp_min(1.0)

            if self.training and self.word_mask_p > 0:
                wmask_r = (torch.rand(rob_seq.shape[:2], device=rob_seq.device) >= self.word_mask_p)
                wmask_r[:, 0] = True  # preserve CLS
                rob_seq_m = rob_seq * wmask_r.unsqueeze(-1)
            else:
                rob_seq_m = rob_seq

            Ht_r = self.proj_t_rob(rob_seq_m)
            Hi_s = self.proj_i_swin(it_swin)
            im = torch.ones(Hi_s.shape[:2], dtype=torch.bool, device=Hi_s.device)
            a_r = self.imp_t_r(Ht_r, rob_mask_bool)
            b_s = self.imp_i_s(Hi_s, im)
            Tt_r, _, _ = self.ca_t2i_r(Ht_r, Hi_s, im, b_s)
            Ii_s, _, _ = self.ca_i2t_r(Hi_s, Ht_r, rob_mask_bool, a_r)
            T_r = (a_r.unsqueeze(-1) * Tt_r).sum(1)
            I_s = (b_s.unsqueeze(-1) * Ii_s).sum(1)
            S_r = align_matrix(Ht_r, a_r, rob_mask_bool, Hi_s, b_s, mode="max")

            r_gc = self.proj_rob_gc(torch.cat([rob_cls, rob_mean], dim=-1))
            if not self.decoupled_rob:
                text_parts.extend([r_gc, T_r])
                img_parts.append(I_s)

        text_cat = torch.cat(text_parts, dim=-1)
        img_cat = torch.cat(img_parts, dim=-1)

        ocr_parts = []
        S_ocr = None
        ocr_emb = None
        h_flag = None
        if self.use_ocr and ocr_cls is not None:
            h_flag = has_ocr.unsqueeze(-1).float() if has_ocr is not None else tt_c.new_ones(B, 1)
            ocr_emb = self.proj_ocr_c(ocr_cls) * h_flag
            cos_t_ocr = (F.normalize(clip_t_cls, dim=-1) * F.normalize(ocr_cls, dim=-1).nan_to_num(0.0)).sum(-1, keepdim=True) * h_flag
            Ho_c = self.proj_t_clip(ocr_tok)
            b_o = self.imp_t_c(Ho_c, ocr_mask)
            S_ocr = align_matrix(Ht_c, a_c, tm_c, Ho_c, b_o, mode="max")
            s_diag_ocr = S_ocr.diag().unsqueeze(1) * h_flag
            ocr_parts = [ocr_emb, s_diag_ocr, cos_t_ocr, h_flag]
            if self.ocr_deep:
                T_claim = (a_c.unsqueeze(-1) * Ht_c).sum(1)
                f_inc_ocr = self.inc_ocr_head(T_claim, ocr_emb)[0] * h_flag
                ocr_parts.append(f_inc_ocr)

        z_text = self.text_modal_proj(text_cat)
        if self.ocr_deep and ocr_emb is not None:
            z_text = z_text + self.ocr_z_scale * self.ocr_to_ztext(ocr_emb) * h_flag
        z_image = self.img_modal_proj(img_cat)
        z_sample = self.sample_proj(torch.cat([z_text, z_image], dim=-1))

        f_inc = self.inc_head(T_c, I_c)[0] if self.use_inc else None

        # Auxiliary Branch 1: Semantic-Visual CLIP[+AuxVis] head
        clip_branch_parts = [c_tc, T_c, c_ic, I_c]
        if self.use_aux_vis:
            clip_branch_parts.extend([s_ic, v_ic])
        if f_inc is not None:
            clip_branch_parts.append(f_inc)
        if self.use_fg:
            clip_branch_parts.append(S_c.diag().unsqueeze(1))
        if ocr_parts:
            clip_branch_parts.extend(ocr_parts)
        logits_clip = self.clf_clip(torch.cat(clip_branch_parts, dim=-1))

        # Auxiliary Branch 2: Deep RoBERTa-Swin head
        logits_rob = None
        if self.use_roberta_stream and rob_input_ids is not None:
            rob_branch_parts = [r_gc, T_r, I_s]
            if self.use_fg:
                rob_branch_parts.append(S_r.diag().unsqueeze(1))
            logits_rob = self.clf_rob(torch.cat(rob_branch_parts, dim=-1))

        # Cross-stream modality dropout for joint classifier (mutually exclusive drops)
        if self.training and self.stream_drop > 0 and logits_rob is not None and (not self.decoupled_rob):
            u = torch.rand(B, 1, device=tt_c.device)
            keep_clip = (u >= self.stream_drop).float()
            keep_rob = ((u < self.stream_drop) | (u >= 2.0 * self.stream_drop)).float()
            joint_text = torch.cat([c_tc * keep_clip, T_c * keep_clip, r_gc * keep_rob, T_r * keep_rob], dim=-1)
            j_img_list = [c_ic * keep_clip, I_c * keep_clip]
            if self.use_aux_vis:
                j_img_list.extend([s_ic * keep_clip, v_ic * keep_clip])
            j_img_list.append(I_s * keep_rob)
            joint_img = torch.cat(j_img_list, dim=-1)
        else:
            joint_text = text_cat
            joint_img = img_cat

        clf_parts = [joint_text, joint_img]
        if f_inc is not None:
            clf_parts.append(f_inc)
        if self.use_fg:
            clf_parts.append(S_c.diag().unsqueeze(1))
            if (S_r is not None) and (not self.decoupled_rob):
                clf_parts.append(S_r.diag().unsqueeze(1))
        if ocr_parts:
            clf_parts.extend(ocr_parts)
        logits_meta = None
        if self.extra_dim > 0:
            if meta is None:
                meta = tt_c.new_zeros(B, self.extra_dim)
            m_emb = self.meta_proj(meta)
            clf_parts.append(m_emb)
            logits_meta = self.clf_meta(m_emb)

        logits_joint = self.clf(torch.cat(clf_parts, dim=-1))
        p_joint = F.softmax(logits_joint, dim=-1)
        p_clip = F.softmax(logits_clip, dim=-1)
        if logits_rob is not None:
            p_rob = F.softmax(logits_rob, dim=-1)
            if self.uncertainty_gate:
                ln2 = math.log(2.0)
                u_clip = -(p_clip.clamp_min(1e-7) * p_clip.clamp_min(1e-7).log()).sum(-1, keepdim=True) / ln2
                u_rob = -(p_rob.clamp_min(1e-7) * p_rob.clamp_min(1e-7).log()).sum(-1, keepdim=True) / ln2
                wr = torch.clamp(0.10 + 0.25 * (u_clip - 0.5 * u_rob), min=0.05, max=0.32)
                w_rem = 1.0 - wr
                probs_mm = (0.60 * w_rem) * p_joint + (0.40 * w_rem) * p_clip + wr * p_rob
            else:
                wj, wc, wr = self.branch_weights
                probs_mm = wj * p_joint + wc * p_clip + wr * p_rob
            if self.extra_dim == 1 and meta is not None:
                # For text-only posts (~has_img in PHEME), shift weight from dummy-image CLIP branch to RoBERTa + Joint
                has_img_mask = (meta[:, 0:1] > 0.5).float()
                probs_text_only = 0.50 * p_joint + 0.10 * p_clip + 0.40 * p_rob
                probs_mm = has_img_mask * probs_mm + (1.0 - has_img_mask) * probs_text_only
        else:
            probs_mm = 0.60 * p_joint + 0.40 * p_clip
        logits = torch.log(probs_mm.clamp_min(1e-7))
        if logits_meta is not None:
            logits = logits + 0.65 * logits_meta

        return {
            "logits": logits,
            "logits_joint": logits_joint,
            "logits_clip": logits_clip,
            "logits_rob": logits_rob,
            "logits_meta": logits_meta,
            "z_sample": z_sample,
            "z_text": z_text,
            "z_image": z_image,
            "S_c": S_c,
            "S_r": S_r,
            "S_ocr": S_ocr,
            "a_c": a_c,
            "b_c": b_c,
        }

    def inc_loss(self, tt_c, tm_c, it_c, labels, real_label=0):
        """Self-supervised real-pair mismatch discrimination loss (only across distinct images)."""
        if not self.use_inc:
            return tt_c.new_zeros(())
        real = (labels == real_label).nonzero().squeeze(-1)
        if real.numel() < 2:
            return tt_c.new_zeros(())
        shift = int(torch.randint(1, real.numel(), (1,)))
        neg = real.roll(shift)
        # Filter out pairs whose images are identical (e.g., two missing fallback black images)
        diff_mask = (it_c[real] - it_c[neg]).abs().mean(dim=(1, 2)) > 1e-3
        if diff_mask.sum() < 1:
            return tt_c.new_zeros(())
        real_f = real[diff_mask]
        neg_f = neg[diff_mask]

        _, _, _, _, T_pos, I_pos = self._pair_clip(tt_c[real_f], tm_c[real_f], it_c[real_f])
        _, _, _, _, T_neg, I_neg = self._pair_clip(tt_c[real_f], tm_c[real_f], it_c[neg_f])
        s = torch.cat([self.inc_head(T_pos, I_pos)[1], self.inc_head(T_neg, I_neg)[1]])
        y = torch.cat([torch.zeros(real_f.numel(), device=s.device), torch.ones(real_f.numel(), device=s.device)])
        return F.binary_cross_entropy_with_logits(s, y)

    def inc_ocr_loss(self, tt_c, tm_c, ocr_cls, has_ocr, labels, real_label=0):
        """Self-supervised Post-vs-OCR contradiction loss across distinct OCR texts."""
        if not self.ocr_deep or ocr_cls is None or has_ocr is None:
            return tt_c.new_zeros(())
        real_ocr = ((labels == real_label) & (has_ocr > 0.5)).nonzero().squeeze(-1)
        if real_ocr.numel() < 2:
            return tt_c.new_zeros(())
        shift = int(torch.randint(1, real_ocr.numel(), (1,)))
        neg_ocr = real_ocr.roll(shift)
        diff_mask = (ocr_cls[real_ocr] - ocr_cls[neg_ocr]).abs().mean(dim=-1) > 1e-3
        if diff_mask.sum() < 1:
            return tt_c.new_zeros(())
        rp, rn = real_ocr[diff_mask], neg_ocr[diff_mask]
        Ht = self.proj_t_clip(tt_c[rp])
        a = self.imp_t_c(Ht, tm_c[rp])
        T_claim = (a.unsqueeze(-1) * Ht).sum(1)
        O_pos = self.proj_ocr_c(ocr_cls[rp])
        O_neg = self.proj_ocr_c(ocr_cls[rn])
        s = torch.cat([self.inc_ocr_head(T_claim, O_pos)[1], self.inc_ocr_head(T_claim, O_neg)[1]])
        y = torch.cat([torch.zeros(rp.numel(), device=s.device), torch.ones(rp.numel(), device=s.device)])
        return F.binary_cross_entropy_with_logits(s, y)
