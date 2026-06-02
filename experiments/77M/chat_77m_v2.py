#!/usr/bin/env python3
"""Chat with SFT v2 model (proper special tokens)"""
import os, sys, torch, torch.nn as nn, torch.nn.functional as F, math
from transformers import GPT2Tokenizer

class ModelConfig:
    vocab_size=50257; n_positions=1024; n_embd=512; n_layer=8; n_head=8; n_inner=2048; layer_norm_epsilon=1e-5

class AttentionBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.n_head=c.n_head;self.n_embd=c.n_embd;self.head_dim=c.n_embd//c.n_head
        self.c_attn=nn.Linear(c.n_embd,3*c.n_embd);self.c_proj=nn.Linear(c.n_embd,c.n_embd)
        self.ln_1=nn.LayerNorm(c.n_embd,eps=c.layer_norm_epsilon)
        self.attn_dropout=nn.Dropout(0.1);self.resid_dropout=nn.Dropout(0.1)
        self.register_buffer("mask",torch.tril(torch.ones(c.n_positions,c.n_positions)).view(1,1,c.n_positions,c.n_positions))
    def forward(self,x):
        B,T,C=x.size();h=self.ln_1(x)
        qkv=self.c_attn(h);q,k,v=qkv.split(self.n_embd,dim=2)
        q=q.view(B,T,self.n_head,self.head_dim).transpose(1,2);k=k.view(B,T,self.n_head,self.head_dim).transpose(1,2);v=v.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        att=(q@k.transpose(-2,-1))*(1/math.sqrt(k.size(-1)))
        att=att.masked_fill(self.mask[:,:,:T,:T]==0,float('-inf'))
        att=F.softmax(att,dim=-1);att=self.attn_dropout(att)
        y=att@v;y=y.transpose(1,2).contiguous().view(B,T,C)
        return x+self.resid_dropout(self.c_proj(y))

class MLPBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.ln_2=nn.LayerNorm(c.n_embd,eps=c.layer_norm_epsilon)
        self.c_fc=nn.Linear(c.n_embd,c.n_inner);self.c_proj=nn.Linear(c.n_inner,c.n_embd)
        self.act=nn.GELU(approximate='tanh');self.dropout=nn.Dropout(0.1)
    def forward(self,x): return x+self.dropout(self.c_proj(self.act(self.c_fc(self.ln_2(x)))))

class TransformerBlock(nn.Module):
    def __init__(self,c): super().__init__();self.attn=AttentionBlock(c);self.mlp=MLPBlock(c)
    def forward(self,x): return self.mlp(self.attn(x))

class GPTModel(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c
        self.wte=nn.Embedding(c.vocab_size,c.n_embd);self.wpe=nn.Embedding(c.n_positions,c.n_embd)
        self.drop=nn.Dropout(0.1)
        self.blocks=nn.ModuleList([TransformerBlock(c) for _ in range(c.n_layer)])
        self.ln_f=nn.LayerNorm(c.n_embd,eps=c.layer_norm_epsilon)
        self.lm_head=nn.Linear(c.n_embd,c.vocab_size,bias=False)
    def forward(self,x):
        B,T=x.size()
        h=self.drop(self.wte(x)+self.wpe(torch.arange(T,device=x.device)))
        for b in self.blocks: h=b(h)
        return self.lm_head(self.ln_f(h))
    def generate(self,idx,max_new=200,temp=0.7,top_k=50,eos_id=None):
        for _ in range(max_new):
            logits=self.forward(idx[:,-self.c.n_positions:])
            logit=logits[:,-1,:]/temp
            if top_k>0:
                v,_=torch.topk(logit,min(top_k,logit.size(-1)))
                logit[logit<v[:,[-1]]]=float('-inf')
            tok=torch.multinomial(F.softmax(logit,dim=-1),1)
            idx=torch.cat([idx,tok],1)
            if eos_id is not None and tok.item()==eos_id: break
        return idx

# Load
device="cuda" if torch.cuda.is_available() else "cpu"
BASE="/home/edward/Desktop/ternary_liquid_LLM_research/50M_parameter_LLM_training"

mode="sft"
if len(sys.argv)>1 and sys.argv[1]=="--original":
    mode="original"
    sys.argv=[sys.argv[0]]+sys.argv[2:]

if mode=="original":
    CKPT=BASE+"/original/final_model_bf16.pt"
    print("Loading ORIGINAL model")
else:
    CKPT=BASE+"/sft/sft_final.pt"
    if not os.path.exists(CKPT):
        print("No SFT checkpoint found!")
        CKPT=BASE+"/original/final_model_bf16.pt"
        mode="original"
    print("Loading SFT model")

# Full tokenizer with special tokens
tokenizer=GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.add_special_tokens({"additional_special_tokens":["<|user_start|>","<|user_end|>","<|assistant_start|>","<|assistant_end|>"]})
BOS=tokenizer.bos_token_id or tokenizer.eos_token_id
tokenizer.pad_token=tokenizer.eos_token
NEW_VOCAB=len(tokenizer)
OFFSET=NEW_VOCAB-50257

config=ModelConfig()
config.vocab_size=NEW_VOCAB
model=GPTModel(config).to(device)

ckpt=torch.load(CKPT,map_location=device,weights_only=True)
sd=ckpt['model'] if 'model' in ckpt else (ckpt['model_state_dict']if'model_state_dict'in ckpt else ckpt)
sd={k.replace('_orig_mod.',''):v for k,v in sd.items()}

# Handle potentially resized embeddings
if sd.get('wte.weight',torch.zeros(1)).size(0)==50257:
    with torch.no_grad():
        model.wte.weight.data[:50257]=sd['wte.weight']
    sd.pop('wte.weight',None)
    sd.pop('lm_head.weight',None)
    model.load_state_dict(sd,strict=False)
    print("Loaded with resized embeddings")
else:
    model.load_state_dict(sd,strict=False)
    print(f"Loaded! {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

ENCODED_USER_S=tokenizer.encode("<|user_start|>",add_special_tokens=False)
ENCODED_USER_E=tokenizer.encode("<|user_end|>",add_special_tokens=False)
ENCODED_ASST_S=tokenizer.encode("<|assistant_start|>",add_special_tokens=False)
ENCODED_ASST_E=tokenizer.encode("<|assistant_end|>",add_special_tokens=False)

def tokenize_for_chat(text):
    return tokenizer.encode(text,add_special_tokens=False)

def format_chat(history):
    """Format conversation history with special tokens."""
    tokens=[BOS]
    for msg in history:
        role,content=msg["role"],msg["content"]
        if role=="user":
            tokens.extend(ENCODED_USER_S)
            tokens.extend(tokenize_for_chat(content))
            tokens.extend(ENCODED_USER_E)
        elif role=="assistant":
            tokens.extend(ENCODED_ASST_S)
            tokens.extend(tokenize_for_chat(content))
            tokens.extend(ENCODED_ASST_E)
    return tokens

if len(sys.argv)>1:
    prompt=" ".join(sys.argv[1:])
    tokens=[BOS]+ENCODED_USER_S+tokenize_for_chat(prompt)+ENCODED_USER_E+ENCODED_ASST_S
    inp=torch.tensor(tokens,dtype=torch.long,device=device).unsqueeze(0)
    out=model.generate(inp,max_new=128,temp=0.7,top_k=50,
                       eos_id=tokenizer.encode("<|assistant_end|>",add_special_tokens=False)[0])
    resp=tokenizer.decode(out[0][len(inp[0]):],skip_special_tokens=True)
    print(resp)
else:
    print("Interactive. Type 'quit' to exit.\n")
    history=[]
    while True:
        prompt=input("\nUser: ")
        if prompt.lower() in ("quit","exit"): break
        history.append({"role":"user","content":prompt})
        tokens=format_chat(history)
        inp=torch.tensor(tokens[-1500:],dtype=torch.long,device=device).unsqueeze(0)
        out=model.generate(inp,max_new=128,temp=0.7,top_k=50,
                          eos_id=tokenizer.encode("<|assistant_end|>",add_special_tokens=False)[0])
        resp=tokenizer.decode(out[0][len(inp[0]):],skip_special_tokens=True)
        print(f"\nAssistant: {resp}")
        history.append({"role":"assistant","content":resp})
