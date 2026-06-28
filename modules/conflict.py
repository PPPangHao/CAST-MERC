import torch
import torch.nn as nn
import torch.nn.functional as F


def entropy(p, eps=1e-8):
    return -(p * torch.log(p + eps)).sum(dim=-1, keepdim=True)


def margin(p):
    top2 = torch.topk(p, k=2, dim=-1).values
    return (top2[..., 0] - top2[..., 1]).unsqueeze(-1)


def js_divergence(p, q, eps=1e-8):
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p + eps) - torch.log(m + eps))).sum(dim=-1, keepdim=True)
    kl_qm = (q * (torch.log(q + eps) - torch.log(m + eps))).sum(dim=-1, keepdim=True)
    return 0.5 * (kl_pm + kl_qm)


class ConflictEvidenceEncoder(nn.Module):
    """Builds conflict evidence from unimodal probabilities and features."""

    def __init__(
        self,
        d_common,
        d_out,
        quality_dim=3,
        use_context=True,
        use_modality_mask=True,
        dropout=0.3,
    ):
        super().__init__()
        prob_dim = 12
        pair_feature_dim = 6
        context_dim = 6 if use_context else 0
        mask_dim = 3 if use_modality_mask else 0
        input_dim = prob_dim + pair_feature_dim + context_dim + quality_dim + mask_dim

        self.d_common = d_common
        self.quality_dim = quality_dim
        self.use_context = use_context
        self.use_modality_mask = use_modality_mask
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, d_out),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_out, d_out),
            nn.ReLU(),
        )

    def _pair_features(self, x, y):
        cosine_distance = 1 - F.cosine_similarity(x, y, dim=-1, eps=1e-8).unsqueeze(-1)
        l2_distance = torch.norm(x - y, dim=-1, keepdim=True)
        return cosine_distance, l2_distance

    def forward(
        self,
        g_t,
        g_a,
        g_v,
        z_t,
        z_a,
        z_v,
        g_ctx=None,
        quality=None,
        modality_mask=None,
    ):
        p_t = torch.softmax(z_t, dim=-1)
        p_a = torch.softmax(z_a, dim=-1)
        p_v = torch.softmax(z_v, dim=-1)

        prob_feats = torch.cat(
            [
                js_divergence(p_t, p_a),
                js_divergence(p_t, p_v),
                js_divergence(p_a, p_v),
                entropy(p_t),
                entropy(p_a),
                entropy(p_v),
                p_t.max(dim=-1, keepdim=True).values,
                p_a.max(dim=-1, keepdim=True).values,
                p_v.max(dim=-1, keepdim=True).values,
                margin(p_t),
                margin(p_a),
                margin(p_v),
            ],
            dim=-1,
        )

        t_a_cos, t_a_l2 = self._pair_features(g_t, g_a)
        t_v_cos, t_v_l2 = self._pair_features(g_t, g_v)
        a_v_cos, a_v_l2 = self._pair_features(g_a, g_v)
        feat_feats = torch.cat([t_a_cos, t_v_cos, a_v_cos, t_a_l2, t_v_l2, a_v_l2], dim=-1)

        inputs = [prob_feats, feat_feats]

        if self.use_context:
            if g_ctx is None:
                ctx_feats = torch.zeros(*g_t.shape[:-1], 6, device=g_t.device, dtype=g_t.dtype)
            else:
                t_c_cos, t_c_l2 = self._pair_features(g_t, g_ctx)
                a_c_cos, a_c_l2 = self._pair_features(g_a, g_ctx)
                v_c_cos, v_c_l2 = self._pair_features(g_v, g_ctx)
                ctx_feats = torch.cat([t_c_cos, a_c_cos, v_c_cos, t_c_l2, a_c_l2, v_c_l2], dim=-1)
            inputs.append(ctx_feats)

        if self.quality_dim:
            if quality is None:
                quality = torch.zeros(*g_t.shape[:-1], self.quality_dim, device=g_t.device, dtype=g_t.dtype)
            inputs.append(quality)

        if self.use_modality_mask:
            if modality_mask is None:
                modality_mask = torch.ones(*g_t.shape[:-1], 3, device=g_t.device, dtype=g_t.dtype)
            inputs.append(modality_mask.float())

        evidence_raw = torch.cat(inputs, dim=-1)
        return self.mlp(evidence_raw)

