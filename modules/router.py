import torch
import torch.nn as nn


class ConflictAwareRouter(nn.Module):
    """Reliability-aware fusion router for text/audio/visual features."""

    def __init__(self, d_common, d_evidence, hidden=128, eta=0.5):
        super().__init__()
        self.eta = eta

        self.rel_t = self._score_mlp(d_common + d_evidence, hidden)
        self.rel_a = self._score_mlp(d_common + d_evidence, hidden)
        self.rel_v = self._score_mlp(d_common + d_evidence, hidden)

        self.gate_t = self._score_mlp(d_common + d_evidence, hidden)
        self.gate_a = self._score_mlp(d_common + d_evidence, hidden)
        self.gate_v = self._score_mlp(d_common + d_evidence, hidden)

    def _score_mlp(self, input_dim, hidden):
        return nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, g_t, g_a, g_v, evidence, source_logits, modality_mask=None):
        t_in = torch.cat([g_t, evidence], dim=-1)
        a_in = torch.cat([g_a, evidence], dim=-1)
        v_in = torch.cat([g_v, evidence], dim=-1)

        r_t = torch.sigmoid(self.rel_t(t_in))
        r_a = torch.sigmoid(self.rel_a(a_in))
        r_v = torch.sigmoid(self.rel_v(v_in))

        source_prob = torch.softmax(source_logits, dim=-1)
        s_t = source_prob[..., 1:2]
        s_a = source_prob[..., 2:3]
        s_v = source_prob[..., 3:4]

        u_t = self.gate_t(t_in) + torch.log(r_t + 1e-8) - self.eta * s_t
        u_a = self.gate_a(a_in) + torch.log(r_a + 1e-8) - self.eta * s_a
        u_v = self.gate_v(v_in) + torch.log(r_v + 1e-8) - self.eta * s_v
        utilities = torch.cat([u_t, u_a, u_v], dim=-1)

        if modality_mask is not None:
            utilities = utilities.masked_fill(modality_mask.float() <= 0, -1e4)

        alpha = torch.softmax(utilities, dim=-1)
        h = alpha[..., 0:1] * g_t + alpha[..., 1:2] * g_a + alpha[..., 2:3] * g_v
        reliability = torch.cat([r_t, r_a, r_v], dim=-1)
        return h, alpha, reliability

