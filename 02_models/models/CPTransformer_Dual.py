"""
CPTransformer + DualFusion (unified hybrid of EmbedAdd + LateFusion)
  Path 1 EmbedAdd (in-cycle): h = intra_embed(V,I,T) + dropout(phys_embed(Phys))  [B, L, d_model]
  Path 2 LateFusion (head): p = MLP(mean_pool(Phys))                            [B, phys_hidden]
  out = projection(cat(flatten(transformer_out), p))
Unified fusion: the same dual-injection structure as CPMLP_Dual / CPGRU_Dual / CPLSTM_Dual.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PositionalEmbedding

class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate):
        super(MLPBlock, self).__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x):
        out = self.in_linear(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.out_linear(out)
        out = self.ln(self.dropout(out) + x)
        return out


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.d_ff = configs.d_ff
        self.d_model = configs.d_model
        self.charge_discharge_length = configs.charge_discharge_length
        self.early_cycle_threshold = configs.early_cycle_threshold
        self.drop_rate = configs.dropout
        self.e_layers = configs.e_layers
        self.phys_indices = getattr(configs, 'phys_indices', None)
        full_phys_dim = 5
        self.phys_dim = len(self.phys_indices) if self.phys_indices else full_phys_dim
        phys_hidden = getattr(configs, 'phys_hidden', 16)
        # Fusion path switch (ablation study): both=dual-path (default, as in the 8.23 version) / embed=EmbedAdd only / late=LateFusion only / concat=raw head concatenation
        self.fusion_path = getattr(configs, 'fusion_path', 'both')

        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length*3, self.d_model)

        # Path 1: EmbedAdd physical embedding (in-cycle, with dropout regularization)
        self.phys_embed = nn.Linear(self.phys_dim, self.d_model)
        self.phys_embed_dropout = nn.Dropout(self.drop_rate)

        self.intra_MLP = nn.ModuleList([MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate) for _ in range(configs.e_layers)])

        self.pe = PositionalEmbedding(self.d_model)
        self.inter_TransformerEncoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(True, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.d_layers)
            ]
        )
        self.dropout = nn.Dropout(configs.dropout)
        self.inter_flatten = nn.Flatten(start_dim=1)

        # Path 2: LateFusion head physical stream
        self.phys_mlp = nn.Sequential(
            nn.Linear(self.phys_dim, 32), nn.GELU(), nn.Dropout(self.drop_rate),
            nn.Linear(32, phys_hidden)
        )
        if self.fusion_path == 'embed':
            head_in = configs.d_model * self.early_cycle_threshold
        elif self.fusion_path == 'concat':
            head_in = configs.d_model * self.early_cycle_threshold + self.phys_dim
        else:
            head_in = configs.d_model * self.early_cycle_threshold + phys_hidden
        self.projection = nn.Linear(head_in, configs.output_num)

    def forward(self, cycle_curve_data, curve_attn_mask, phys_features=None, return_embedding=False):
        cycle_curve_data = self.intra_flatten(cycle_curve_data)  # [B, L, fixed_len*num_var]
        cycle_curve_data = self.intra_embed(cycle_curve_data)

        # Slice physical features by indices (shared by Path 1 / Path 2)
        if phys_features is not None and self.phys_indices is not None:
            phys_features = phys_features[:, :, self.phys_indices]

        # Path 1: EmbedAdd (per-cycle)
        if phys_features is not None and self.fusion_path not in ('late', 'concat'):
            cycle_curve_data = cycle_curve_data + self.phys_embed_dropout(self.phys_embed(phys_features))

        for i in range(self.e_layers):
            cycle_curve_data = self.intra_MLP[i](cycle_curve_data)  # [B, L, d_model]

        cycle_curve_data = self.pe(cycle_curve_data) + cycle_curve_data
        curve_attn_mask = curve_attn_mask.unsqueeze(1)
        curve_attn_mask = torch.repeat_interleave(curve_attn_mask, curve_attn_mask.shape[-1], dim=1)
        curve_attn_mask = curve_attn_mask.unsqueeze(1)
        curve_attn_mask = curve_attn_mask == 0
        output, attns = self.inter_TransformerEncoder(cycle_curve_data, attn_mask=curve_attn_mask)

        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)  # (B, L * d_model)

        # Path 2: LateFusion (head)
        if phys_features is not None and self.fusion_path in ('both', 'late', 'concat'):
            if self.fusion_path == 'concat':
                p_vec = phys_features.mean(dim=1)  # raw physical features concatenated directly (no projection)
            else:
                p_vec = self.phys_mlp(phys_features.mean(dim=1))  # [B, phys_hidden]
            output = torch.cat([output, p_vec], dim=-1)

        preds = self.projection(output)
        if return_embedding:
            return preds, output
        return preds
