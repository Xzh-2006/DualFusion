"""
CPLSTM + DualFusion (unified hybrid of EmbedAdd + LateFusion)
  Path 1 EmbedAdd (in-cycle): h = intra_embed(V,I,T) + phys_embed(Phys)   [B, L, d_model]
  Path 2 LateFusion (head): p = MLP(mean_pool(Phys))                    [B, phys_hidden]
  out = FC(cat(h_last, p))
Unified fusion: the same dual-injection structure as CPMLP_Dual / CPGRU_Dual.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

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
        self.charge_discharge_length = configs.charge_discharge_length
        self.early_cycle_threshold = configs.early_cycle_threshold
        self.drop_rate = configs.dropout
        self.d_model = configs.d_model
        self.d_ff = configs.d_ff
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

        self.inter_cycle_LSTM = nn.LSTM(configs.d_model, configs.d_ff, configs.lstm_layers, batch_first=True, dropout=self.drop_rate, bidirectional=False)

        # Path 2: LateFusion head physical stream
        self.phys_mlp = nn.Sequential(
            nn.Linear(self.phys_dim, 32), nn.GELU(), nn.Dropout(self.drop_rate),
            nn.Linear(32, phys_hidden)
        )
        if self.fusion_path == 'embed':
            head_in = configs.d_ff
        elif self.fusion_path == 'concat':
            head_in = configs.d_ff + self.phys_dim
        else:
            head_in = configs.d_ff + phys_hidden
        self.projection = nn.Linear(head_in, configs.output_num)

    def classification(self, x_enc, curve_attn_mask, phys_features=None, return_embedding=False):
        x_enc = self.intra_flatten(x_enc)
        x_enc = self.intra_embed(x_enc)

        # Slice physical features by indices (shared by Path 1 / Path 2)
        if phys_features is not None and self.phys_indices is not None:
            phys_features = phys_features[:, :, self.phys_indices]

        # Path 1: EmbedAdd (per-cycle)
        if phys_features is not None and self.fusion_path not in ('late', 'concat'):
            x_enc = x_enc + self.phys_embed_dropout(self.phys_embed(phys_features))

        for i in range(self.e_layers):
            x_enc = self.intra_MLP[i](x_enc)

        # GRU
        lengths = torch.sum(curve_attn_mask, dim=1).cpu()
        x_enc = pack_padded_sequence(x_enc, lengths=lengths, batch_first=True, enforce_sorted=False)
        x_enc, (_, _) = self.inter_cycle_LSTM(x_enc)
        x_enc, lens_unpacked = pad_packed_sequence(x_enc, True)
        idx = (torch.as_tensor(lengths, device=x_enc.device, dtype=torch.long) - 1).view(-1, 1).expand(len(lengths), x_enc.size(2))
        idx = idx.unsqueeze(1)
        x_enc = x_enc.gather(1, idx).squeeze(1)  # [B, d_ff]

        # Path 2: LateFusion (head)
        if phys_features is not None and self.fusion_path in ('both', 'late', 'concat'):
            if self.fusion_path == 'concat':
                p_vec = phys_features.mean(dim=1)  # raw physical features concatenated directly (no projection)
            else:
                p_vec = self.phys_mlp(phys_features.mean(dim=1))  # [B, phys_hidden]
            x_enc = torch.cat([x_enc, p_vec], dim=-1)

        output = self.projection(x_enc)
        if return_embedding:
            return output, x_enc
        return output

    def forward(self, cycle_curve_data, curve_attn_mask, phys_features=None, return_embedding=False):
        if return_embedding:
            dec_out, embedding = self.classification(cycle_curve_data, curve_attn_mask, phys_features=phys_features, return_embedding=return_embedding)
            return dec_out, embedding
        else:
            dec_out = self.classification(cycle_curve_data, curve_attn_mask, phys_features=phys_features, return_embedding=return_embedding)
            return dec_out
