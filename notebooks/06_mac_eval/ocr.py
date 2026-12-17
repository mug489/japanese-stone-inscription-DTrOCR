import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from contextlib import nullcontext
from transformers import AutoTokenizer, AutoConfig
V8_H,V8_W,V8_PATCH=64,256,(8,8)
MAX_TEXT_TOKENS,GEN_STEPS=16,12
class Conv1D(nn.Module):
    def __init__(self, nx, nf):
        super().__init__(); self.weight = nn.Parameter(torch.zeros(nx, nf)); self.bias = nn.Parameter(torch.zeros(nf))
    def forward(self, x): return x @ self.weight + self.bias
class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h = h; self.c_attn = Conv1D(d, 3 * d); self.c_proj = Conv1D(d, d)
    def heads(self, t): B, T, D = t.shape; return t.view(B, T, self.h, D // self.h).transpose(1, 2)
    def forward(self, x, mask):
        B, T, D = x.shape; q, k, v = [self.heads(t) for t in self.c_attn(x).split(D, dim=2)]
        return self.c_proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, T, D))
class MLP(nn.Module):
    def __init__(self, d, inner):
        super().__init__(); self.c_fc = Conv1D(d, inner); self.c_proj = Conv1D(inner, d)
    def forward(self, x): return self.c_proj(F.gelu(self.c_fc(x), approximate='tanh'))
class Block(nn.Module):
    def __init__(self, d, h, inner, eps):
        super().__init__(); self.ln_1 = nn.LayerNorm(d, eps=eps); self.attn = Attn(d, h); self.ln_2 = nn.LayerNorm(d, eps=eps); self.mlp = MLP(d, inner)
    def forward(self, x, mask):
        x = x + self.attn(self.ln_1(x), mask); return x + self.mlp(self.ln_2(x))
class DTrOCR(nn.Module):          # Use the v8 architecture without training dropout
    def __init__(self, V, n_pos):
        super().__init__(); d = hf.n_embd
        self.patch = nn.Conv2d(3, d, kernel_size=V8_PATCH, stride=V8_PATCH)
        self.n_patch = (V8_H // V8_PATCH[0]) * (V8_W // V8_PATCH[1])
        self.wte = nn.Embedding(V, d); self.wpe = nn.Embedding(n_pos, d)
        self.h = nn.ModuleList([Block(d, hf.n_head, hf.n_inner or 4 * d, hf.layer_norm_epsilon) for _ in range(hf.n_layer)])
        self.ln_f = nn.LayerNorm(d, eps=hf.layer_norm_epsilon); self.head = nn.Linear(d, V, bias=False)
    def forward(self, pixels, ids, imask):          # Reference forward pass for verification
        B = pixels.shape[0]
        x = torch.cat([self.patch(pixels).flatten(2).transpose(1, 2), self.wte(ids)], 1); T = x.shape[1]
        x = x + self.wpe(torch.arange(T, device=x.device))
        ok = torch.cat([torch.ones(B, self.n_patch, dtype=torch.bool, device=x.device), imask.bool()], 1)
        mask = (torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None] & ok[:, None, :])[:, None]
        for blk in self.h: x = blk(x, mask)
        return self.head(self.ln_f(x[:, self.n_patch:]))


def load(path, device, tokenizer='rinna/japanese-gpt2-small'):
    global tok,hf,model,dev,BOS,EOS,PAD
    dev=device
    tok=AutoTokenizer.from_pretrained(tokenizer)
    if tok.bos_token_id is None: tok.bos_token=tok.cls_token or tok.eos_token
    if tok.eos_token_id is None: tok.eos_token=tok.sep_token or tok.bos_token
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    hf=AutoConfig.from_pretrained(tokenizer)
    ck=torch.load(path,map_location='cpu',weights_only=False) # trusted local checkpoint only
    if ck.get('gen_ver') != 4 or list(ck.get('patch',[])) != [8,8]: raise ValueError('GPT-2 v10 (gen_ver=4, patch=[8,8]) required')
    sd={k:v.float() for k,v in ck['state_dict'].items()}
    model=DTrOCR(sd['wte.weight'].shape[0],sd['wpe.weight'].shape[0]); model.load_state_dict(sd,strict=True)
    del ck,sd
    model=model.to(dev).eval()
    BOS,EOS,PAD=tok.bos_token_id,tok.eos_token_id,tok.pad_token_id

def decode(ids):
    out = []
    for i in ids:
        if i == EOS: break
        out.append(i)
    return tok.decode(out, skip_special_tokens=True).replace(' ', '').replace('▁', '').strip()
def to_pixels(u8):
    x = torch.from_numpy(np.ascontiguousarray(u8)).to(dev).float().div_(255.).sub_(0.5).div_(0.5)
    return x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
AMP = nullcontext

@torch.no_grad()
def generate_slow(imgs, bs=64, steps=GEN_STEPS):
    """Reference decoder that recomputes the full sequence at every step."""
    preds, confs = [], []; L = MAX_TEXT_TOKENS; steps = min(steps, L - 1)
    for s in range(0, len(imgs), bs):
        x = to_pixels(imgs[s:s + bs]); B = len(x)
        ids = torch.full((B, L), PAD, dtype=torch.long, device=dev); ids[:, 0] = BOS
        msk = torch.zeros((B, L), dtype=torch.long, device=dev); msk[:, 0] = 1
        done = torch.zeros(B, dtype=torch.bool, device=dev); lp_sum = torch.zeros(B, device=dev); n = torch.zeros(B, device=dev)
        for t in range(steps):
            with AMP(): logits = model(x, ids, msk)
            v, nxt = torch.log_softmax(logits[:, t].float(), -1).max(-1)
            lp_sum += torch.where(done, torch.zeros_like(v), v); n += (~done).float()
            nxt = torch.where(done, torch.full_like(nxt, EOS), nxt); ids[:, t + 1] = nxt; msk[:, t + 1] = 1; done |= nxt == EOS
            if bool(done.all()): break
        preds += [decode(r) for r in ids[:, 1:].tolist()]; confs += (lp_sum / n.clamp(min=1)).tolist()
    return preds, np.array(confs)

@torch.no_grad()
def generate_fast(imgs, bs=64, steps=GEN_STEPS):
    """Cache image embeddings and append one character at a time."""
    steps = min(steps, MAX_TEXT_TOKENS - 1); preds, confs = [], []
    for s in range(0, len(imgs), bs):
        x = to_pixels(imgs[s:s + bs]); B = len(x)
        with AMP():
            h = model.patch(x).flatten(2).transpose(1, 2); P = h.shape[1]; D = h.shape[2]
            h = h + model.wpe.weight[:P]
            kv = []
            for blk in model.h:
                q, k, v = [blk.attn.heads(t) for t in blk.attn.c_attn(blk.ln_1(h)).split(D, dim=2)]
                h = h + blk.attn.c_proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, P, D))
                h = h + blk.mlp(blk.ln_2(h)); kv.append([k, v])
            tokn = torch.full((B,), BOS, dtype=torch.long, device=dev)
            done = torch.zeros(B, dtype=torch.bool, device=dev); lp_sum = torch.zeros(B, device=dev); n = torch.zeros(B, device=dev)
            out = []
            for t in range(steps):
                e = (model.wte(tokn) + model.wpe.weight[P + t])[:, None]
                for li, blk in enumerate(model.h):
                    q, k, v = [blk.attn.heads(t_) for t_ in blk.attn.c_attn(blk.ln_1(e)).split(D, dim=2)]
                    kv[li][0] = torch.cat([kv[li][0], k], 2); kv[li][1] = torch.cat([kv[li][1], v], 2)
                    e = e + blk.attn.c_proj(F.scaled_dot_product_attention(q, kv[li][0], kv[li][1]).transpose(1, 2).reshape(B, 1, D))
                    e = e + blk.mlp(blk.ln_2(e))
                v_, nxt = torch.log_softmax(model.head(model.ln_f(e[:, 0])).float(), -1).max(-1)
                lp_sum += torch.where(done, torch.zeros_like(v_), v_); n += (~done).float()
                nxt = torch.where(done, torch.full_like(nxt, EOS), nxt); out.append(nxt); done |= nxt == EOS; tokn = nxt
                if bool(done.all()): break
        preds += [decode(r) for r in torch.stack(out, 1).tolist()]; confs += (lp_sum / n.clamp(min=1)).tolist()
    return preds, np.array(confs)
