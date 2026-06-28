from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.conflict import ConflictEvidenceEncoder
from modules.router import ConflictAwareRouter


@dataclass
class CASTMERCConfig:
    d_text: int
    d_audio: int
    d_visual: int
    n_speakers: int
    n_classes: int = 7
    d_common: int = 256
    d_evidence: int = 128
    dropout: float = 0.3
    router_eta: float = 0.5
    use_router: bool = True
    use_ccts: bool = True
    use_source_head: bool = True
    use_risk_head: bool = True

    def to_dict(self):
        return asdict(self)


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim, d_common, dropout=0.3):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(input_dim, d_common),
            nn.LayerNorm(d_common),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.rnn = nn.GRU(
            input_size=d_common,
            hidden_size=d_common // 2,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(d_common),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask):
        h = self.input(x)
        h, _ = self.rnn(h)
        h = self.output(h)
        return h * mask.unsqueeze(-1).float()


class CASTMERC(nn.Module):
    """Conflict-aware selective and trustworthy MERC model.

    This implementation consumes M3Net-style pre-extracted features or the
    raw-text fallback produced by cast_data.py. It intentionally leaves the
    original M3Net train.py untouched so baseline reproduction remains possible.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.d_common

        self.speaker_embedding = nn.Embedding(config.n_speakers, d)
        self.text_encoder = ModalityEncoder(config.d_text, d, config.dropout)
        self.audio_encoder = ModalityEncoder(config.d_audio, d, config.dropout)
        self.visual_encoder = ModalityEncoder(config.d_visual, d, config.dropout)

        self.context_gru = nn.GRU(
            input_size=d,
            hidden_size=d // 2,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.context_norm = nn.LayerNorm(d)

        self.cls_t = nn.Linear(d, config.n_classes)
        self.cls_a = nn.Linear(d, config.n_classes)
        self.cls_v = nn.Linear(d, config.n_classes)

        self.conflict_encoder = ConflictEvidenceEncoder(
            d_common=d,
            d_out=config.d_evidence,
            quality_dim=3,
            use_context=True,
            use_modality_mask=True,
            dropout=config.dropout,
        )
        self.source_head = nn.Sequential(
            nn.Linear(config.d_evidence, config.d_evidence),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_evidence, 6),
        )
        self.conflict_head = nn.Sequential(
            nn.Linear(config.d_evidence, config.d_evidence // 2),
            nn.ReLU(),
            nn.Linear(config.d_evidence // 2, 1),
        )
        self.router = ConflictAwareRouter(
            d_common=d,
            d_evidence=config.d_evidence,
            hidden=max(64, d // 2),
            eta=config.router_eta,
        )
        self.fusion = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )
        self.emotion_head = nn.Linear(d, config.n_classes)
        self.risk_head = nn.Sequential(
            nn.Linear(d + 3 + 3 + 1 + config.d_evidence, d),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(d, 1),
        )
        self.temperature_head = nn.Sequential(
            nn.Linear(config.d_evidence + 1, max(32, config.d_evidence // 2)),
            nn.ReLU(),
            nn.Linear(max(32, config.d_evidence // 2), 1),
        )

    def _context_encode(self, g_t, g_a, g_v, speaker, mask, modality_mask):
        modality_sum = modality_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        base = (g_t * modality_mask[..., 0:1] + g_a * modality_mask[..., 1:2] + g_v * modality_mask[..., 2:3]) / modality_sum
        base = base + self.speaker_embedding(speaker.clamp(min=0, max=self.config.n_speakers - 1))
        ctx, _ = self.context_gru(base)
        ctx = self.context_norm(ctx)
        return ctx * mask.unsqueeze(-1).float()

    def _average_router(self, g_t, g_a, g_v, modality_mask):
        denom = modality_mask.sum(dim=-1, keepdim=True)
        fallback = torch.full_like(modality_mask, 1.0 / 3.0)
        alpha = torch.where(denom > 0, modality_mask / denom.clamp_min(1.0), fallback)
        h = alpha[..., 0:1] * g_t + alpha[..., 1:2] * g_a + alpha[..., 2:3] * g_v
        reliability = modality_mask.float()
        return h, alpha, reliability

    def forward(self, batch, mode="clean"):
        del mode
        mask = batch["utt_mask"]
        modality_mask = batch.get("modality_mask")
        if modality_mask is None:
            modality_mask = torch.ones(*batch["x_t"].shape[:2], 3, device=batch["x_t"].device)

        speaker = batch["speaker"].clamp(min=0, max=self.config.n_speakers - 1)
        spk = self.speaker_embedding(speaker)

        g_t = self.text_encoder(batch["x_t"], mask) + spk
        g_a = self.audio_encoder(batch["x_a"], mask) + spk
        g_v = self.visual_encoder(batch["x_v"], mask) + spk

        g_t = g_t * modality_mask[..., 0:1]
        g_a = g_a * modality_mask[..., 1:2]
        g_v = g_v * modality_mask[..., 2:3]

        g_ctx = self._context_encode(g_t, g_a, g_v, speaker, mask, modality_mask)

        z_t = self.cls_t(g_t)
        z_a = self.cls_a(g_a)
        z_v = self.cls_v(g_v)

        evidence = self.conflict_encoder(
            g_t,
            g_a,
            g_v,
            z_t,
            z_a,
            z_v,
            g_ctx=g_ctx,
            quality=batch.get("quality"),
            modality_mask=modality_mask,
        )
        if self.config.use_source_head:
            source_logits = self.source_head(evidence)
        else:
            source_logits = torch.zeros(*evidence.shape[:2], 6, device=evidence.device, dtype=evidence.dtype)
        conflict_logit = self.conflict_head(evidence).squeeze(-1)

        if self.config.use_router:
            h_fused, alpha, reliability = self.router(g_t, g_a, g_v, evidence, source_logits, modality_mask)
        else:
            h_fused, alpha, reliability = self._average_router(g_t, g_a, g_v, modality_mask)

        h = self.fusion(torch.cat([h_fused, g_ctx], dim=-1))
        logits = self.emotion_head(h)
        conflict_score = torch.sigmoid(conflict_logit).unsqueeze(-1)
        if self.config.use_ccts:
            temperature = 1.0 + F.softplus(self.temperature_head(torch.cat([evidence, conflict_score], dim=-1))).squeeze(-1)
        else:
            temperature = torch.ones_like(conflict_logit)
        logits_cal = logits / temperature.unsqueeze(-1).clamp_min(1e-4)
        prob_cal = torch.softmax(logits_cal, dim=-1)

        if self.config.use_risk_head:
            risk_input = torch.cat([h, alpha, reliability, conflict_score, evidence], dim=-1)
            risk_logit = self.risk_head(risk_input).squeeze(-1)
            risk = torch.sigmoid(risk_logit)
        else:
            risk = 1.0 - prob_cal.max(dim=-1).values
            risk_logit = torch.logit(risk.clamp(1e-4, 1.0 - 1e-4))

        return {
            "logits": logits,
            "logits_cal": logits_cal,
            "prob": torch.softmax(logits, dim=-1),
            "prob_cal": prob_cal,
            "unimodal_logits": {"t": z_t, "a": z_a, "v": z_v},
            "alpha": alpha,
            "reliability": reliability,
            "conflict_logit": conflict_logit,
            "conflict_score": conflict_score.squeeze(-1),
            "source_logits": source_logits,
            "risk_logit": risk_logit,
            "risk": risk,
            "temperature": temperature,
            "evidence": evidence,
        }


def build_cast_model_from_dataset(dataset, args):
    config = CASTMERCConfig(
        d_text=dataset.d_text,
        d_audio=dataset.d_audio,
        d_visual=dataset.d_visual,
        n_speakers=dataset.n_speakers,
        n_classes=args.n_classes,
        d_common=args.d_common,
        d_evidence=args.d_evidence,
        dropout=args.dropout,
        router_eta=args.router_eta,
        use_router=not args.no_router,
        use_ccts=not args.no_ccts,
        use_source_head=not args.no_source_head,
        use_risk_head=not args.no_risk_head,
    )
    return CASTMERC(config)
