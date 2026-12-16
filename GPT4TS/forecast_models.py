"""Forecasting architectures for the shared Flu/ILI horizon-blending protocol.

GPT4TS follows the official long-term forecasting structure (patch projection,
GPT2 with trainable layer norms/position embeddings, one linear forecast head).
CoVTransformer is the complete-input univariate/multi-output adaptation of
transformer_encoder2 from ruianke/CoVTransformer, BSD-3-Clause; see NOTICE.txt.
"""
from __future__ import annotations

import copy
import math
import torch
from torch import nn

GPT_SOURCE = "https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All/blob/9f3875dbba9f52ee534ac0902572502746f3b29d/Long-term_Forecasting/models/GPT4TS.py"
COV_SOURCE = "https://github.com/ruianke/CoVTransformer/blob/e0d989f2beaf2c344fe6df137e60e0736f14e1c1/src/network.py"


def normalize(x):
    mean = x.mean(dim=1, keepdim=True).detach()
    scale = torch.sqrt(x.var(dim=1, unbiased=False, keepdim=True) + 1e-5).detach()
    return (x-mean)/scale, mean, scale


class ForecastModel(nn.Module):
    """Checkpoint every trainable parameter, including GPT2 LN and wpe."""
    def adapter_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def adapter_state(self):
        names = {n for n,p in self.named_parameters() if p.requires_grad}
        return {n:v.detach().cpu().clone() for n,v in self.state_dict().items() if n in names}

    def load_adapter(self, state):
        expected = {n for n,p in self.named_parameters() if p.requires_grad}
        if set(state) != expected:
            raise ValueError("Checkpoint does not include exactly this model's trainable parameters")
        own = self.state_dict()
        with torch.no_grad():
            for name,value in state.items():
                own[name].copy_(value.to(device=own[name].device, dtype=own[name].dtype))


class GPT4TSForecast(ForecastModel):
    def __init__(self, backbone, length=52, horizon=13, patch=16, stride=2):
        super().__init__()
        self.backbone = backbone
        self.patch, self.stride = patch, stride
        self.horizon = horizon
        count = (length+stride-patch)//stride+1
        dim = backbone.config.n_embd
        self.in_layer = nn.Linear(patch,dim)
        self.out_layer = nn.Linear(count*dim,horizon)
        for name,param in self.backbone.named_parameters():
            param.requires_grad = ("ln" in name or "wpe" in name)

    def forward(self,x,calendar=None):
        z,mean,scale = normalize(x)
        patches = nn.functional.pad(z.transpose(1,2),(0,self.stride),mode="replicate")
        patches = patches.unfold(-1,self.patch,self.stride).squeeze(1)
        hidden = self.backbone(inputs_embeds=self.in_layer(patches),use_cache=False,
                               output_attentions=False,output_hidden_states=False).last_hidden_state
        forecast = self.out_layer(hidden.flatten(1)).unsqueeze(-1)
        return forecast*scale+mean


class LSTMForecast(ForecastModel):
    def __init__(self, horizon=13, hidden=64, layers=2, dropout=.1):
        super().__init__()
        self.lstm = nn.LSTM(1,hidden,num_layers=layers,batch_first=True,
                            dropout=dropout if layers>1 else 0.)
        self.out_layer = nn.Linear(hidden,horizon)

    def forward(self,x,calendar=None):
        z,mean,scale = normalize(x)
        hidden,_ = self.lstm(z)
        forecast = self.out_layer(hidden[:,-1]).unsqueeze(-1)
        return forecast*scale+mean


def cov_position(length,dim):
    """2-D sin/cos on the upstream (time,1) grid; output order x then y."""
    if dim%4:
        raise ValueError("CoVTransformer embedding dimension must be divisible by four")
    quarter = dim//4
    frequency = torch.pow(10000.,-torch.arange(quarter,dtype=torch.float64)/quarter)
    horizontal = torch.zeros(length,1,dtype=torch.float64)*frequency[None,:]
    vertical = torch.arange(length,dtype=torch.float64)[:,None]*frequency[None,:]
    return torch.cat([horizontal.sin(),horizontal.cos(),vertical.sin(),vertical.cos()],dim=-1).float()[None]


class CoVAttention(nn.Module):
    def __init__(self,dim,heads=2):
        super().__init__()
        if dim%heads:
            raise ValueError("Embedding dimension must be divisible by attention heads")
        self.heads,self.head_dim = heads,dim//heads
        self.qkv = nn.Linear(dim,dim*3,bias=True)
        self.proj = nn.Linear(dim,dim)

    def forward(self,x):
        batch,length,dim = x.shape
        q,k,v = self.qkv(x).reshape(batch,length,3,self.heads,self.head_dim).permute(2,0,3,1,4).unbind(0)
        attention = ((q*self.head_dim**-.5)@k.transpose(-2,-1)).softmax(dim=-1)
        return self.proj((attention@v).transpose(1,2).reshape(batch,length,dim))


class CoVBlock(nn.Module):
    """ViT pre-norm residual block corresponding to upstream timm Block."""
    def __init__(self,dim,heads=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CoVAttention(dim,heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim,4*dim),nn.GELU(),nn.Linear(4*dim,dim))

    def forward(self,x):
        x = x+self.attn(self.norm1(x))
        return x+self.mlp(self.norm2(x))


class CoVTransformerForecast(ForecastModel):
    """Upstream encoder2 with complete inputs, 1 feature/token, 13 linear outputs.

    Retains projection, fixed 2D sin/cos encoding, pre/post LayerNorm, two-head
    ViT blocks and flattened linear readout. No missing-value sentinel needed
    for these complete CSVs. Per-window normalization and MSE are common to
    the Flu/ILI protocol; the upstream log-frequency loss/features are not used.
    """
    def __init__(self,length=52,horizon=13,dim=8,depth=1):
        super().__init__()
        self.patch_embd = nn.Linear(1,dim)
        self.register_buffer("pos_embed",cov_position(length,dim),persistent=True)
        self.norm1 = nn.LayerNorm(dim)
        self.block = nn.Sequential(*[CoVBlock(dim,2) for _ in range(depth)])
        self.norm2 = nn.LayerNorm(dim)
        self.out_layer = nn.Linear(length*dim,horizon)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module,nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module,nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(self,x,calendar=None):
        z,mean,scale = normalize(x)
        hidden = self.norm1(self.patch_embd(z)+self.pos_embed)
        hidden = self.norm2(self.block(hidden))
        return self.out_layer(hidden.flatten(1)).unsqueeze(-1)*scale+mean


class ModelFactory:
    """Pristine pretrained template prevents any cross-arm/fold GPT leakage."""
    def __init__(self,args):
        self.template = None
        self.architecture = args.model
        if args.model=="gpt4ts":
            from transformers import GPT2Config,GPT2Model
            if args.smoke:
                config = GPT2Config(n_embd=32,n_layer=1,n_head=4,vocab_size=64,
                    n_positions=128,bos_token_id=0,eos_token_id=1,
                    resid_pdrop=.1,embd_pdrop=.1,attn_pdrop=.1)
                self.template = GPT2Model(config)
            else:
                self.template = GPT2Model.from_pretrained(args.backbone,attn_implementation="eager")
                self.template.h = self.template.h[:args.layers]
                self.template.config.n_layer = len(self.template.h)
            self.template = self.template.cpu()

    def make(self,args):
        if args.model=="gpt4ts":
            # Every call starts from identical pretrained LN/wpe, even after
            # previous training mutated those parameters in another model.
            return GPT4TSForecast(copy.deepcopy(self.template),args.length,args.horizon,args.patch,args.stride)
        if args.model=="lstm":
            hidden,layers = (8,1) if args.smoke else (args.lstm_hidden,args.lstm_layers)
            return LSTMForecast(args.horizon,hidden,layers,args.lstm_dropout)
        if args.model=="covtransformer":
            return CoVTransformerForecast(args.length,args.horizon,args.cov_dim,args.cov_depth)
        raise ValueError(args.model)

    def specification(self,args):
        if args.model=="gpt4ts":
            return dict(name="GPT4TS",source=GPT_SOURCE,backbone_config=self.template.config.to_dict(),
                trainable_backbone="LayerNorm parameters and positional embeddings only",
                head="one linear readout from all patches; no extra FC512",
                dropout="pretrained GPT2 dropout active in training",window_normalization=True)
        if args.model=="lstm":
            return dict(name="LSTM",implementation="PyTorch unidirectional LSTM, last-state linear 13-step readout",
                hidden=8 if args.smoke else args.lstm_hidden,layers=1 if args.smoke else args.lstm_layers,
                dropout=args.lstm_dropout,window_normalization=True,pretrained=False)
        return dict(name="CoVTransformer adapted for univariate Flu/ILI",source=COV_SOURCE,
            upstream_class="transformer_encoder2",dim=args.cov_dim,depth=args.cov_depth,heads=2,
            time_tokens=args.length,features_per_token=1,outputs=args.horizon,
            positional_encoding="fixed 2D sin/cos time x 1",normalization="per-window + upstream pre/post LayerNorm",
            adaptations=["weekly single-target complete inputs","13-step linear readout",
                         "common MSE protocol instead of log-frequency weighted loss",
                         "missing-value sentinel rearrangement omitted for complete series"],
            pretrained=False)
