"""Frozen Llama/Gemma patch forecasters and Time-LLM for matched Flu/ILI arms.

Time-LLM architecture adapted from KimMeen/Time-LLM, Apache-2.0,
commit b13e881f86cd0475ce1b72c17110430663334955. See NOTICE and LICENSE.
No target labels are used by the prompt; frozen pretrained weights are shared,
while every fit initializes all trainable parameters afresh.
"""
from __future__ import annotations

import hashlib
import os
import torch
from torch import nn

TIME_SOURCE = "https://github.com/KimMeen/Time-LLM/blob/b13e881f86cd0475ce1b72c17110430663334955/models/TimeLLM.py"
DEFAULT_BACKBONES = {"llama2":"meta-llama/Llama-2-7b-hf",
    "llama3":"meta-llama/Meta-Llama-3-8B", "gemma2":"google/gemma-2-2b",
    "timellm":"openai-community/gpt2"}


def normalize(x):
    mean = x.mean(1,keepdim=True).detach()
    scale = torch.sqrt(x.var(1,unbiased=False,keepdim=True)+1e-5).detach()
    return (x-mean)/scale,mean,scale


class ForecastModel(nn.Module):
    def adapter_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def adapter_state(self):
        # Do not materialize a CPU copy of the multi-billion-parameter backbone.
        return {n:p.detach().cpu().clone() for n,p in self.named_parameters() if p.requires_grad}

    def load_adapter(self,state):
        own = {n:p for n,p in self.named_parameters() if p.requires_grad}
        if set(own)!=set(state):
            raise ValueError("Adapter checkpoint keys do not match this architecture")
        with torch.no_grad():
            for name,value in state.items():
                own[name].copy_(value.to(device=own[name].device,dtype=own[name].dtype))

    def train(self,mode=True):
        super().train(mode)
        self.backbone.eval()
        return self


class FrozenPatchForecast(ForecastModel):
    """Original influenza-style projection -> frozen decoder -> FC512 -> H."""
    def __init__(self,backbone,length=52,horizon=13,patch=16,stride=2,fc_dim=512):
        super().__init__()
        self.backbone = backbone
        self.patch,self.stride = patch,stride
        dim = backbone.config.hidden_size
        count = (length+stride-patch)//stride+1
        self.in_layer = nn.Linear(patch,dim)
        self.fc = nn.Linear(count*dim,fc_dim)
        self.out_layer = nn.Linear(fc_dim,horizon)
        self.activation = nn.LeakyReLU(.01)

    def forward(self,x,calendar=None):
        z,mean,scale = normalize(x)
        patches = nn.functional.pad(z.transpose(1,2),(0,self.stride),mode="replicate")
        patches = patches.unfold(-1,self.patch,self.stride).squeeze(1)
        hidden = self.backbone(inputs_embeds=self.in_layer(patches),use_cache=False,
            output_hidden_states=False,output_attentions=False).last_hidden_state
        pred = self.out_layer(self.activation(self.fc(hidden.flatten(1)))).unsqueeze(-1)
        return pred*scale+mean


class ReprogrammingLayer(nn.Module):
    """Multi-head cross attention from time patches to learned text prototypes."""
    def __init__(self,d_model,n_heads,d_keys,d_llm,attention_dropout=.1):
        super().__init__()
        self.n_heads = n_heads
        self.query_projection = nn.Linear(d_model,d_keys*n_heads)
        self.key_projection = nn.Linear(d_llm,d_keys*n_heads)
        self.value_projection = nn.Linear(d_llm,d_keys*n_heads)
        self.out_projection = nn.Linear(d_keys*n_heads,d_llm)
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self,target_embedding,source_embedding,value_embedding):
        batch,length,_ = target_embedding.shape
        size,heads = len(source_embedding),self.n_heads
        q = self.query_projection(target_embedding).view(batch,length,heads,-1)
        k = self.key_projection(source_embedding).view(size,heads,-1)
        v = self.value_projection(value_embedding).view(size,heads,-1)
        scores = torch.einsum("blhe,she->bhls",q,k)*q.shape[-1]**-.5
        attention = self.dropout(scores.softmax(-1))
        return self.out_projection(torch.einsum("bhls,she->blhe",attention,v).reshape(batch,length,-1))


class TimePatchEmbedding(nn.Module):
    """Circular Conv1d patch-token embedding used in official Time-LLM."""
    def __init__(self,dim,patch,stride,dropout):
        super().__init__()
        self.patch,self.stride = patch,stride
        self.token_conv = nn.Conv1d(patch,dim,3,padding=1,padding_mode="circular",bias=False)
        nn.init.kaiming_normal_(self.token_conv.weight,mode="fan_in",nonlinearity="leaky_relu")
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        z = nn.functional.pad(x.transpose(1,2),(0,self.stride),mode="replicate")
        patches = z.unfold(-1,self.patch,self.stride).squeeze(1)
        return self.dropout(self.token_conv(patches.transpose(1,2)).transpose(1,2))


class TinyTokenizer:
    """Offline smoke only; never used for the real pretrained experiment."""
    def __call__(self,texts,return_tensors="pt",padding=True,truncation=True,max_length=256):
        sequences = [[2+int.from_bytes(hashlib.sha256(w.encode()).digest()[:2],"big")%61
                      for w in text.split()][:max_length] for text in texts]
        size = max(map(len,sequences))
        ids = torch.zeros(len(texts),size,dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i,seq in enumerate(sequences):
            ids[i,-len(seq):] = torch.tensor(seq)
            mask[i,-len(seq):] = 1
        return {"input_ids":ids,"attention_mask":mask}


class TimeLLMForecast(ForecastModel):
    """Time-LLM adapted to one weekly target and the shared 52 -> 13 protocol.

    Uses all pretrained vocabulary embeddings -> 1000 trainable prototypes,
    convolutional patch tokens, reprogramming attention, input-only statistical
    prompts, a frozen decoder and the first d_ff hidden features + flatten head.
    Padding masks/position_ids are explicit (an implementation fix). Backbone
    dropout is disabled consistently. Float32 avoids BF16-only T4 code paths.
    """
    def __init__(self,backbone,tokenizer,length=52,horizon=13,patch=16,stride=2,
                 dim=32,d_ff=128,heads=8,source_tokens=1000,dropout=.1,prompt_limit=256):
        super().__init__()
        self.backbone,self.tokenizer = backbone,tokenizer
        self.length,self.horizon,self.d_ff = length,horizon,d_ff
        self.count = (length+stride-patch)//stride+1
        self.prompt_limit = min(prompt_limit, getattr(backbone.config,"max_position_embeddings",2048)-self.count)
        if self.prompt_limit<32 or d_ff>backbone.config.hidden_size:
            raise ValueError("Incompatible prompt or hidden-feature dimensions")
        self.patch_embedding = TimePatchEmbedding(dim,patch,stride,dropout)
        embeddings = backbone.get_input_embeddings().weight
        self.mapping_layer = nn.Linear(embeddings.shape[0],source_tokens)
        self.reprogramming_layer = ReprogrammingLayer(dim,heads,d_ff,embeddings.shape[1],.1)
        self.output_projection = nn.Linear(self.count*d_ff,horizon)
        self.head_dropout = nn.Dropout(dropout)
        self.description = ("Weekly univariate influenza surveillance data. "
            "The input represents either original observations or first and 52-observation seasonal differences. ")

    def prompts(self,z):
        values = z.detach().cpu()[...,0]
        fft = torch.fft.rfft(values,dim=-1)
        lags = torch.fft.irfft(fft*fft.conj(),n=self.length,dim=-1).topk(5,dim=-1).indices.tolist()
        texts = []
        for row,lag in zip(values,lags):
            texts.append(f"<|start_prompt|>Dataset description: {self.description}"
                f"Task description: forecast the next {self.horizon} steps given the previous {self.length} steps information; "
                f"Input statistics: min value {row.min().item()}, max value {row.max().item()}, "
                f"median value {row.median().item()}, the trend of input is "
                f"{'upward' if row.diff().sum()>0 else 'downward'}, top 5 lags are : {lag}<|<end_prompt>|>")
        return texts

    def forward(self,x,calendar=None):
        z,mean,scale = normalize(x)
        tokens = self.tokenizer(self.prompts(z),return_tensors="pt",padding=True,
                               truncation=True,max_length=self.prompt_limit)
        ids,mask = tokens["input_ids"].to(x.device),tokens["attention_mask"].to(x.device)
        text = self.backbone.get_input_embeddings()(ids)
        source = self.mapping_layer(self.backbone.get_input_embeddings().weight.T).T
        patches = self.patch_embedding(z)
        patches = self.reprogramming_layer(patches,source,source)
        embedding = torch.cat([text,patches],dim=1)
        mask = torch.cat([mask,torch.ones(x.shape[0],self.count,device=x.device,dtype=mask.dtype)],dim=1)
        position_ids = (mask.cumsum(-1)-1).clamp_min(0)
        hidden = self.backbone(inputs_embeds=embedding,attention_mask=mask,position_ids=position_ids,
            use_cache=False,output_attentions=False,output_hidden_states=False).last_hidden_state
        # Official feature order is [B, variable, d_ff, patch] before flatten.
        features = hidden[:,-self.count:,:self.d_ff].transpose(1,2).flatten(1)
        pred = self.head_dropout(self.output_projection(features)).unsqueeze(-1)
        return pred*scale+mean


class ModelFactory:
    def __init__(self,args):
        from transformers import AutoConfig,AutoModel,AutoTokenizer,LlamaConfig,LlamaModel,Gemma2Config,Gemma2Model,GPT2Config,GPT2Model
        self.architecture = args.model
        self.model_id = args.backbone or DEFAULT_BACKBONES[args.model]
        self.tokenizer = None
        self.loading_audit = {}
        if args.smoke:
            if args.model=="gemma2":
                config = Gemma2Config(hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,head_dim=8,vocab_size=64,
                    max_position_embeddings=512,sliding_window=128)
                self.backbone = Gemma2Model(config)
            elif args.model=="timellm":
                config = GPT2Config(n_embd=32,n_layer=1,n_head=4,vocab_size=64,n_positions=512,
                    resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.,bos_token_id=0,eos_token_id=1)
                self.backbone = GPT2Model(config)
                self.tokenizer = TinyTokenizer()
            else:
                config = LlamaConfig(hidden_size=32,intermediate_size=64,num_hidden_layers=1,
                    num_attention_heads=4,num_key_value_heads=2,vocab_size=64,max_position_embeddings=512)
                self.backbone = LlamaModel(config)
            self.original_layers = config.num_hidden_layers
            self.resolved_revision = "SMOKE_RANDOM_NOT_PRETRAINED"
        else:
            token = os.environ.get("HF_TOKEN") or None
            options = dict(token=token,trust_remote_code=False)
            if args.revision:
                options["revision"] = args.revision
            try:
                config = AutoConfig.from_pretrained(self.model_id,**options)
                expected = {"llama2":"llama","llama3":"llama","gemma2":"gemma2"}
                if args.model in expected and config.model_type!=expected[args.model]:
                    raise ValueError(f"Wrong backbone model_type: {config.model_type}")
                self.original_layers = config.num_hidden_layers
                if not 1<=args.layers<=self.original_layers:
                    raise ValueError("Requested layer count is outside the pretrained model")
                self.resolved_revision = getattr(config,"_commit_hash",None) or args.revision or "local_files"
                # Resolve once to an immutable Hub commit before loading weights/tokenizer.
                if self.resolved_revision!="local_files":
                    options["revision"] = self.resolved_revision
                # Truncate CONFIG BEFORE loading. Do not instantiate all 7B/8B weights
                # and do not create the unused causal-LM vocabulary output head.
                config.num_hidden_layers = args.layers
                config.use_cache = False
                self.backbone,info = AutoModel.from_pretrained(self.model_id,config=config,dtype=torch.float32,
                    attn_implementation="eager",use_safetensors=True,output_loading_info=True,**options)
                # Extra deeper layers / LM head are expected; every retained weight must load.
                if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
                    raise RuntimeError("Incomplete pretrained backbone: "+str({k:info.get(k) for k in
                        ["missing_keys","mismatched_keys","error_msgs"]}))
                self.loading_audit = {"missing_keys":sorted(info.get("missing_keys",[])),
                    "mismatched_keys":list(info.get("mismatched_keys",[])),
                    "unexpected_key_count":len(info.get("unexpected_keys",[]))}
                if args.model=="timellm":
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_id,**options)
                    if self.tokenizer.eos_token_id is None:
                        raise ValueError("Time-LLM requires an existing EOS token for padding")
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                    self.tokenizer.padding_side = "left"
            except OSError as exc:
                raise RuntimeError("Không tải được pretrained model. Bật Internet; với Llama/Gemma, "
                    "chấp nhận giấy phép trên Hugging Face và cấp Kaggle Secret HF_TOKEN có quyền đọc model. "
                    "Không có fallback sang model khác.") from exc
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.backbone = self.backbone.float().eval().to(args.device)

    def make(self,args):
        if args.model=="timellm":
            return TimeLLMForecast(self.backbone,self.tokenizer,args.length,args.horizon,args.patch,args.stride,
                dim=8 if args.smoke else args.time_dim,d_ff=8 if args.smoke else args.time_d_ff,
                heads=2 if args.smoke else args.time_heads,source_tokens=16 if args.smoke else args.source_tokens,
                dropout=args.time_dropout,prompt_limit=args.prompt_limit)
        return FrozenPatchForecast(self.backbone,args.length,args.horizon,args.patch,args.stride,
                                   16 if args.smoke else args.fc_dim)

    def specification(self,args):
        return dict(name=args.model,backbone_id=self.model_id,resolved_revision=self.resolved_revision,
            original_layers=self.original_layers,used_layers=self.backbone.config.num_hidden_layers,
            backbone_config=self.backbone.config.to_dict(),loading_audit=self.loading_audit,
            backbone_parameters=sum(p.numel() for p in self.backbone.parameters()),
            backbone_trainable=False,backbone_dtype="float32",backbone_dropout=False,
            window_normalization=True,pretrained=not args.smoke,
            architecture=("Time-LLM: Conv patch embedding, full-vocabulary prototype mapping, reprogramming "
                "attention, input-statistics prompt prefix, frozen LLM, first d_ff features flatten head")
                if args.model=="timellm" else "Linear patches -> frozen decoder -> FC512 LeakyReLU -> 13 forecasts",
            source=TIME_SOURCE if args.model=="timellm" else "Local models/Llama2.py, Llama3.py, Gemma2.py architecture",
            adaptations=["shared weekly Flu/ILI protocol, 52->13, three rolling train-only OOF folds",
                "first six pretrained blocks by default, no calendar or retrieval",
                "Time-LLM default GPT-2; input-only domain description; left-pad mask and position IDs",
                "frozen backbone float32/eval to support T4; all trainable adapters reset each fit"])
