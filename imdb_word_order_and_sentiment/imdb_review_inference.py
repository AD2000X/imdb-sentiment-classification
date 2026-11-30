
import html, re
from collections import Counter
from pathlib import Path
import json, joblib, numpy as np, torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

def words(raw):
    text = re.sub(r"<[^>]*>", " ", html.unescape(raw)).lower()
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text)

def clean(raw,limit):
    return " ".join(words(raw)[:limit]) or "emptyreview"

def fit_features(texts, rep, cap, limit):
    # texts are already cleaned. Do not learn features from validation or test.
    if rep=="seq":
        counts=Counter(w for s in texts for w in s.split())
        vocab={w:i+2 for i,w in enumerate(sorted(counts,key=lambda w:(-counts[w],w))[:cap-2])}
        return dict(rep=rep,limit=limit,vocab=vocab,size=len(vocab)+2)
    args=dict(max_features=cap,lowercase=False,tokenizer=str.split,token_pattern=None,
              ngram_range=(1,1) if rep=="uni" else (1,2),dtype=np.float32)
    v=TfidfVectorizer(**args) if rep=="idf" else CountVectorizer(binary=True,**args)
    v.fit(texts)
    return dict(rep=rep,limit=limit,vec=v,size=len(v.vocabulary_))

def encode(texts, feat):
    if feat["rep"]!="seq": return feat["vec"].transform(texts).tocsr()
    vocab=feat["vocab"]
    return [torch.tensor([vocab.get(w,1) for w in s.split()],dtype=torch.long) for s in texts]

def batch_x(features, ids, seq):
    if seq: return pad_sequence([features[i] for i in ids],batch_first=True,padding_value=0)
    return torch.from_numpy(features[ids].toarray()).float()

class Classifier(nn.Module):
    def __init__(self,cfg,size,limit):
        super().__init__()
        self.cfg=cfg
        family=cfg["family"]
        if family=="bow":
            self.proj=nn.Linear(size,32)
            out=32
        elif family=="lstm":
            self.embedding=nn.Embedding(size,100,padding_idx=0)
            self.embedding.weight.requires_grad_(cfg["embedding"]=="learned")
            self.recurrent=nn.LSTM(100,32,batch_first=True,bidirectional=True)
            out=64
        else:
            width=cfg["width"]
            self.embedding=nn.Embedding(size,width,padding_idx=0)
            # Allocate the same table in both arms to keep common initial weights matched.
            self.position=nn.Embedding(limit,width)
            self.position.weight.requires_grad_(cfg["pos"])
            self.encoder=nn.TransformerEncoderLayer(width,cfg["heads"],dim_feedforward=128,
                                                    dropout=0.1,activation="relu",batch_first=True)
            out=width
        self.head=nn.Sequential(nn.Dropout(0.3),nn.Linear(out,1))
    def forward(self,x):
        f=self.cfg["family"]
        if f=="bow": h=torch.relu(self.proj(x))
        elif f=="lstm":
            lengths=(x!=0).sum(1).cpu()
            packed=pack_padded_sequence(self.embedding(x), lengths,batch_first=True,enforce_sorted=False)
            _,(last,_)=self.recurrent(packed)
            h=torch.cat((last[-2],last[-1]),dim=1)
        else:
            mask=x.eq(0)
            z=self.embedding(x)
            if self.cfg["pos"]: z=z+self.position(torch.arange(x.shape[1],device=x.device))[None,:,:]
            z=self.encoder(z,src_key_padding_mask=mask)
            h=z.masked_fill(mask[:,:,None],torch.finfo(z.dtype).min).amax(1)
        return self.head(h).squeeze(-1)

def load_bundle(folder,device="cpu"):
    # Load only trusted files from this run. joblib uses pickle.
    folder=Path(folder)
    cfg=json.loads((folder/"model_spec.json").read_text(encoding="utf8"))
    feat=joblib.load(folder/"features.joblib")
    model=Classifier(cfg,feat["size"],feat["limit"])
    model.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True))
    return model.to(device).eval(),feat

@torch.inference_mode()
def predict_raw(model,feat,reviews,batch=64):
    device=next(model.parameters()).device
    scores=[]
    for i in range(0,len(reviews),batch):
        texts=[clean(s,feat["limit"]) for s in reviews[i:i+batch]]
        data=encode(texts,feat)
        x=batch_x(data,list(range(len(texts))),feat["rep"]=="seq")
        scores.extend(torch.sigmoid(model(x.to(device))).cpu().tolist())
    return np.asarray(scores,dtype=np.float64)
