"""Models.

PPA-Net (Phenotype-Prompted Attention network): each ROI's connectivity profile is a token;
phenotype (age, sex) is encoded into a few *prompt tokens* that every ROI token can attend to,
plus a learned gate for late fusion, plus an optional site-adversarial head (gradient reversal)
to discourage site-specific shortcuts. This is the honest, real-data version of the blueprint's
"clinical-prompt guided attention": the prompts come from measured subject data, not LLM text.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class PPANet(nn.Module):
    def __init__(self, n_roi, n_pheno, n_sites, d=64, heads=4, layers=2, n_prompts=4,
                 dropout=0.3, use_pheno=True, use_prompts=True, use_grl=True):
        super().__init__()
        self.use_pheno, self.use_prompts = use_pheno, use_prompts and use_pheno
        self.n_prompts, self.d = n_prompts, d
        self.roi_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_roi, d))
        self.roi_pos = nn.Parameter(torch.randn(1, n_roi, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        if use_pheno:
            self.pheno_enc = nn.Sequential(nn.Linear(n_pheno, d), nn.GELU(), nn.Linear(d, d))
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        if self.use_prompts:
            self.prompt_gen = nn.Linear(d, n_prompts * d)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))
        self.site_head = (nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_sites))
                          if (use_grl and n_sites > 1) else None)

    def forward(self, A, pheno=None, grl_lambda=0.0):
        B = A.size(0)
        tokens = [self.cls.expand(B, -1, -1)]
        pe = None
        if self.use_pheno:
            pe = self.pheno_enc(pheno)
            if self.use_prompts:
                tokens.append(self.prompt_gen(pe).view(B, self.n_prompts, self.d))
        tokens.append(self.roi_proj(A) + self.roi_pos)
        h = self.encoder(torch.cat(tokens, 1))
        z = self.norm(h[:, 0])
        if pe is not None:
            g = self.gate(torch.cat([z, pe], -1))
            z = g * z + (1 - g) * pe
        logit = self.head(z).squeeze(-1)
        site_logit = self.site_head(GradReverse.apply(z, grl_lambda)) if self.site_head is not None else None
        return logit, site_logit


class StudentMLP(nn.Module):
    """Compact student: top-k edges + phenotype -> risk logit."""
    def __init__(self, n_in, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1))

    def forward(self, x, pheno=None, grl_lambda=0.0):
        if pheno is not None:
            x = torch.cat([x, pheno], -1)
        return self.net(x).squeeze(-1), None


class GazeNet(nn.Module):
    """1D-CNN over gaze windows; demographics modulate features via FiLM (optional)."""
    def __init__(self, in_ch, n_demo, d=64, dropout=0.3, use_film=True):
        super().__init__()
        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.GELU())
        self.conv = nn.Sequential(block(in_ch, 32, 7), nn.MaxPool1d(2), block(32, 64, 5),
                                  nn.MaxPool1d(2), block(64, d, 3))
        self.use_film = use_film and n_demo > 0
        if self.use_film:
            self.film = nn.Linear(n_demo, 4 * d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, 1))

    def forward(self, x, demo=None, grl_lambda=0.0):
        h = self.conv(x)
        z = torch.cat([h.mean(-1), h.amax(-1)], -1)
        if self.use_film:
            gamma, beta = self.film(demo).chunk(2, -1)
            z = z * (1 + gamma) + beta
        return self.head(z).squeeze(-1), None


def kd_loss(student_logit, teacher_prob, T=2.0):
    """Binary distillation: BCE between tempered student and tempered teacher, scaled by T^2."""
    t_logit = torch.logit(teacher_prob.clamp(1e-4, 1 - 1e-4))
    soft_t = torch.sigmoid(t_logit / T)
    return F.binary_cross_entropy_with_logits(student_logit / T, soft_t) * (T * T)
