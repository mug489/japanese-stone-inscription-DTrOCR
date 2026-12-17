"""Model definitions extracted from the original Qwen/GPT-2 comparison script.
Standalone imports and fixed v7-v10 image geometry are supplied here.
Training, tokenization and checkpoint handling remain in the original experiments.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, GPT2Model, AutoModelForCausalLM

V7_H, V7_W, V7_PATCH = 64, 256, (8, 8)
PATCH = V7_PATCH
N_PATCH = (V7_H // PATCH[0]) * (V7_W // PATCH[1])
MAX_TEXT_TOKENS = 16

class Conv1D(nn.Module):
    def __init__(self, nx, nf):
        super().__init__(); self.weight = nn.Parameter(torch.randn(nx, nf) * 0.02); self.bias = nn.Parameter(torch.zeros(nf))
    def forward(self, x): return x @ self.weight + self.bias
ACT = {'gelu_new': lambda x: F.gelu(x, approximate='tanh'), 'gelu_fast': lambda x: F.gelu(x, approximate='tanh'),
       'gelu_pytorch_tanh': lambda x: F.gelu(x, approximate='tanh'), 'gelu': F.gelu, 'relu': F.relu}
class Attn(nn.Module):
    def __init__(self, d, h, p):
        super().__init__(); self.h, self.p = h, p; self.c_attn = Conv1D(d, 3 * d); self.c_proj = Conv1D(d, d)
    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.c_attn(x).split(D, dim=2)
        q, k, v = [t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        return self.c_proj(y.transpose(1, 2).reshape(B, T, D))
class MLP(nn.Module):
    def __init__(self, d, inner, act):
        super().__init__(); self.c_fc = Conv1D(d, inner); self.c_proj = Conv1D(inner, d); self.act = act
    def forward(self, x): return self.c_proj(self.act(self.c_fc(x)))
class Block(nn.Module):
    def __init__(self, d, h, inner, act, eps, p=0.1):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d, eps=eps); self.attn = Attn(d, h, p)
        self.ln_2 = nn.LayerNorm(d, eps=eps); self.mlp = MLP(d, inner, act); self.drop = nn.Dropout(p)
    def forward(self, x, mask):
        x = x + self.drop(self.attn(self.ln_1(x), mask))
        return x + self.drop(self.mlp(self.ln_2(x)))
class DTrOCR(nn.Module):
    def __init__(self, mid):
        super().__init__()
        hf = AutoConfig.from_pretrained(mid)
        assert hf.model_type == 'gpt2', f'{mid} does not use the GPT-2 architecture'
        sd = GPT2Model.from_pretrained(mid).state_dict()
        V, d = sd['wte.weight'].shape
        act = ACT.get(getattr(hf, 'activation_function', 'gelu_new'), ACT['gelu_new'])
        eps = getattr(hf, 'layer_norm_epsilon', 1e-5)
        self.patch = nn.Conv2d(3, d, kernel_size=PATCH, stride=PATCH)
        self.n_patch = N_PATCH
        self.wte = nn.Embedding(V, d); self.wpe = nn.Embedding(N_PATCH + MAX_TEXT_TOKENS, d)
        self.drop = nn.Dropout(0.1)
        self.h = nn.ModuleList([Block(d, hf.n_head, hf.n_inner or 4 * d, act, eps) for _ in range(hf.n_layer)])
        self.ln_f = nn.LayerNorm(d, eps=eps); self.head = nn.Linear(d, V, bias=False)
        self.wte.weight.data.copy_(sd['wte.weight'])
        self.head.weight.data.copy_(sd['wte.weight'])
        for i, blk in enumerate(self.h):
            pre = f'h.{i}.'
            blk.load_state_dict({k[len(pre):]: v for k, v in sd.items()
                                 if k.startswith(pre) and k[len(pre):] not in ('attn.bias', 'attn.masked_bias')}, strict=True)
    def forward(self, pixels, input_ids, input_mask):
        B = pixels.shape[0]
        x = torch.cat([self.patch(pixels).flatten(2).transpose(1, 2), self.wte(input_ids)], 1)
        T = x.shape[1]
        x = self.drop(x + self.wpe(torch.arange(T, device=x.device)))
        key_ok = torch.cat([torch.ones(B, self.n_patch, dtype=torch.bool, device=x.device), input_mask.bool()], 1)
        mask = (torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None] & key_ok[:, None, :])[:, None]
        for blk in self.h: x = blk(x, mask)
        return self.head(self.ln_f(x[:, self.n_patch:]))

def loss_and_acc(logits, labels, lmask):
    n_p = logits.shape[1] - labels.shape[1]
    lg = logits[:, n_p:-1, :].float(); tg = labels[:, 1:]; m = lmask[:, 1:].float()
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction='none').view_as(m)
    acc = ((lg.argmax(-1) == tg).float() * m).sum() / m.sum()
    return (ce * m).sum() / m.sum(), acc

class QwenOCR(nn.Module):
    def __init__(self, mid):
        super().__init__()
        lm = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32, attn_implementation='sdpa')
        self.body, self.head = lm.model, lm.lm_head
        self.body.config.use_cache = False
        d = lm.config.hidden_size; self.n_patch = N_PATCH
        self.patch = nn.Conv2d(3, d, kernel_size=V7_PATCH, stride=V7_PATCH)
        self.wpe = nn.Embedding(N_PATCH, d)
        s = float(self.body.embed_tokens.weight.std())
        nn.init.normal_(self.patch.weight, std=s / math.sqrt(3 * V7_PATCH[0] * V7_PATCH[1])); nn.init.zeros_(self.patch.bias)
        nn.init.normal_(self.wpe.weight, std=s)
        self.body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        print(f'Qwen layers {lm.config.num_hidden_layers} / width {d} / vocabulary {lm.config.vocab_size} / weights {sum(p.numel() for p in self.parameters()) / 1e6:.0f}M')
    def forward(self, pixels, input_ids, input_mask):
        B = pixels.shape[0]
        p = self.patch(pixels).flatten(2).transpose(1, 2) + self.wpe.weight[None]
        x = torch.cat([p, self.body.embed_tokens(input_ids)], 1)
        am = torch.cat([torch.ones(B, self.n_patch, dtype=torch.long, device=x.device), input_mask.long()], 1)
        h = self.body(inputs_embeds=x, attention_mask=am, use_cache=False).last_hidden_state
        return self.head(h[:, self.n_patch:])
