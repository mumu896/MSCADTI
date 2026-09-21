import torch
from einops import einops
from torch import nn
from dgllife.model.gnn import GCN
import torch.nn.functional as F
import math
from utils import to_3d, to_4d
from  dominant import DominantModule
class EfficientAdditiveAttnetion(nn.Module):
    def __init__(self, in_dims=128, token_dim=128, num_heads=2):
        super().__init__()

        self.to_query = nn.Linear(in_dims, token_dim * num_heads)
        self.to_key = nn.Linear(in_dims, token_dim * num_heads)
        self.w_g = nn.Parameter(torch.randn(token_dim * num_heads, 1))
        self.scale_factor = token_dim ** -0.5
        self.Proj = nn.Linear(token_dim * num_heads, token_dim * num_heads)
        self.final = nn.Linear(token_dim * num_heads, token_dim)
    def forward(self, x):
        query = self.to_query(x)
        key = self.to_key(x)
        query = torch.nn.functional.normalize(query, dim=-1)  # BxNxD
        key = torch.nn.functional.normalize(key, dim=-1)  # BxNxD
        query_weight = query @ self.w_g  # BxNx1 (BxNxD @ Dx1)
        A = query_weight * self.scale_factor  # BxNx1
        A = torch.nn.functional.normalize(A, dim=1)  # BxNx1
        G = torch.sum(A * query, dim=1)  # BxD
        G = einops.repeat(
            G, "b d -> b repeat d", repeat=key.shape[1]
        )  # BxNxD
        out = self.Proj(G * key) + query  # BxNxD
        out = self.final(out)  # BxNxD
        return out

class GAU(nn.Module):
    def __init__(
            self,
            dim,
            query_key_dim=128,
            expansion_factor=2.,
            add_residual=True,
            dropout=0.1,
    ):
        super().__init__()
        hidden_dim = int(expansion_factor * dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.to_hidden = nn.Sequential(
            nn.Linear(dim, hidden_dim * 2),
            nn.SiLU()
        )
        self.to_qk = nn.Sequential(
            nn.Linear(dim, query_key_dim),
            nn.SiLU()
        )
        self.gamma = nn.Parameter(torch.ones(2, query_key_dim))
        self.beta = nn.Parameter(torch.zeros(2, query_key_dim))
        nn.init.normal_(self.gamma, std=0.02)
        self.to_out = nn.Sequential(
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

        self.add_residual = add_residual

    def forward(self, x):
        seq_len = x.shape[-2]
        normed_x = self.norm(x)  # (bs,seq_len,dim)
        v, gate = self.to_hidden(normed_x).chunk(2, dim=-1)  # (bs,seq_len,seq_len)
        Z = self.to_qk(normed_x)  # (bs,seq_len,query_key_dim)
        QK = torch.einsum('... d, h d -> ... h d', Z, self.gamma) + self.beta
        q, k = QK.unbind(dim=-2)
        sim = torch.einsum('b i d, b j d -> b i j', q, k) / seq_len
        A = F.relu(sim) ** 2
        A = self.dropout(A)
        V = torch.einsum('b i j, b j d -> b i d', A, v)
        V = V * gate
        out = self.to_out(V)
        if self.add_residual:
            out = out + x
        return out

class Redumixdti(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.drug_extractor = MoleculeGCN(configs)
        self.prot_extractor = ProteinCNN(configs)
        self.protein_gau = GAU(
            dim=128,
            query_key_dim=128,
            expansion_factor=2.0,
            add_residual=True,
            dropout=0.1
        )
        self.drug_eaa = EfficientAdditiveAttnetion(
            in_dims=128,
            token_dim=128,
            num_heads=2
        )

        self.fusion = MBCA(configs)


        self.gl_dp = DominantModule(128, 128, 128, 256, 8,gate_threshold=0.3)   # 药物主导
        self.gl_pd = DominantModule(128, 128, 128, 256, 8,gate_threshold=0.3)   # 蛋白质主导

        self.mlp_classifier = DropoutMLP(configs)

    def forward(self, d_graph, p_feat, mode='train'):
        v_d = self.drug_extractor(d_graph)          # [B, L_d, 128]
        v_p = self.prot_extractor(p_feat)           # [B, L_p, 128]

        v_d_eaa = self.drug_eaa(v_d)
        v_p_gau = self.protein_gau(v_p)

        v_d = v_d + v_d_eaa+self.gl_dp(v_d, v_p) #+ to_3d(self.ema_d(to_4d(v_d, v_d.size(1), 1)))
        v_p = v_p + v_p_gau+self.gl_pd(v_p, v_d) #+ to_3d(self.ema_p(to_4d(v_p, v_p.size(1), 1)))

        f, attn = self.fusion(v_d, v_p)

        score = self.mlp_classifier(f)

        if mode == "train":
            return v_d, v_p, f, score
        elif mode == "eval":
            return v_d, v_p, attn, score

class MoleculeGCN(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.in_feat = configs.Drug.Node_In_Feat
        self.dim_embedding = configs.Drug.Node_In_Embedding
        self.hidden_feats = configs.Drug.Hidden_Layers
        self.padding = configs.Drug.Padding
        self.activation = configs.Drug.GCN_Activation

        self.init_linear = nn.Linear(self.in_feat, self.dim_embedding, bias=False)
        if self.padding:
            with torch.no_grad():
                self.init_linear.weight[-1].fill_(0)
        self.gcn = GCN(in_feats=self.dim_embedding, hidden_feats=self.hidden_feats, activation=self.activation)
        self.output_feats = self.hidden_feats[-1]

    def forward(self, batch_d_graph):
        node_feats = batch_d_graph.ndata['h']
        node_feats = self.init_linear(node_feats)
        node_feats = self.gcn(batch_d_graph, node_feats)
        batch_size = batch_d_graph.batch_size
        node_feats = node_feats.view(batch_size, -1, self.output_feats)
        return node_feats


class ProteinCNN(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.embedding_dim = configs.Protein.Embedding_Dim
        self.num_filters = configs.Protein.Num_Filters
        self.kernel_size = configs.Protein.Kernel_Size
        self.padding = configs.Protein.Padding

        if self.padding:
            self.embedding = nn.Embedding(26, self.embedding_dim, padding_idx=0)
        else:
            self.embedding = nn.Embedding(26, self.embedding_dim)
        in_out_ch = [self.embedding_dim] + self.num_filters
        kernels = self.kernel_size
        self.conv1 = nn.Conv1d(in_channels=in_out_ch[0], out_channels=in_out_ch[1], kernel_size=kernels[0])
        self.bn1 = nn.BatchNorm1d(in_out_ch[1])
        self.conv2 = nn.Conv1d(in_channels=in_out_ch[1], out_channels=in_out_ch[2], kernel_size=kernels[1])
        self.bn2 = nn.BatchNorm1d(in_out_ch[2])
        self.conv3 = nn.Conv1d(in_channels=in_out_ch[2], out_channels=in_out_ch[3], kernel_size=kernels[2])
        self.bn3 = nn.BatchNorm1d(in_out_ch[3])

    def forward(self, p_feat):
        p_feat = self.embedding(p_feat.long())  # [batch, length, emb_dim]
        p_feat = p_feat.transpose(2, 1)  # [batch, emb_dim, length]
        p_feat = F.relu(self.bn1(self.conv1(p_feat)))
        p_feat = F.relu(self.bn2(self.conv2(p_feat)))
        p_feat = F.relu(self.bn3(self.conv3(p_feat)))
        p_feat = p_feat.transpose(2, 1)
        return p_feat

class MBCA(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.positional_drug = PositionalEncoding(configs.MBCA.Hidden_Size, max_len=configs.Drug.Max_Nodes)
        self.positional_prot = PositionalEncoding(configs.MBCA.Hidden_Size, max_len=configs.Protein.After_CNN_Length)
        self.attn_map = AttenMapNHeads(configs)

        self.attention_fc_dp = nn.Linear(configs.MBCA.Num_Heads, configs.MBCA.Hidden_Size)
        self.attention_fc_pd = nn.Linear(configs.MBCA.Num_Heads, configs.MBCA.Hidden_Size)

    def forward(self, drug, protein):
        drug = self.positional_drug(drug)
        protein = self.positional_prot(protein)

        attn_map = self.attn_map(drug, protein)
        att_dp = F.softmax(attn_map, dim=-1)  # [bs, nheads, d_len, p_len]
        att_pd = F.softmax(attn_map, dim=-2)  # [bs, nheads, d_len, p_len]
        attn_matrix = 0.5 * att_dp + 0.5 * att_pd  # [bs, nheads, d_len, p_len]

        drug_attn = self.attention_fc_dp(torch.mean(attn_matrix, -1).transpose(-1, -2))  # [bs, d_len, nheads]
        protein_attn = self.attention_fc_pd(torch.mean(attn_matrix, -2).transpose(-1, -2))  # [bs, p_len, nheads]

        drug_attn = F.sigmoid(drug_attn)
        protein_attn = F.sigmoid(protein_attn)

        drug = drug + drug * drug_attn
        protein = protein + protein * protein_attn

        drug, _ = torch.max(drug, 1)
        protein, _ = torch.max(protein, 1)

        pair = torch.cat([drug, protein], dim=1)
        return pair, (drug_attn, protein_attn)


class DropoutMLP(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.dropout3 = nn.Dropout(0.1)
        self.fc1 = nn.Linear(configs.MLP.In_Dim * 2, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 256)
        self.out = nn.Linear(256, configs.MLP.Binary)

    def forward(self, pair):
        pair = self.dropout1(pair)
        fully1 = F.leaky_relu(self.fc1(pair))
        fully1 = self.dropout2(fully1)
        fully2 = F.leaky_relu(self.fc2(fully1))
        fully2 = self.dropout3(fully2)
        fully3 = F.leaky_relu(self.fc3(fully2))
        pred = self.out(fully3)
        return pred


class AttenMapNHeads(nn.Module):
    def __init__(self, configs):
        super().__init__()

        self.hid_dim = configs.MBCA.Hidden_Size
        self.n_heads = configs.MBCA.Num_Heads

        assert self.hid_dim % self.n_heads == 0

        self.f_q = nn.Linear(self.hid_dim, self.hid_dim)
        self.f_k = nn.Linear(self.hid_dim, self.hid_dim)
        self.d_k = self.hid_dim // self.n_heads

    def forward(self, d, p):
        batch_size = d.shape[0]

        Q = self.f_q(d)
        K = self.f_k(p)

        Q = Q.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        attn_weights = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        return attn_weights


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]



