"""Bounded-context M4. Full parallel training and a genuinely stateful inference API."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .data import np, check

class Features:
    """Use only current and previous 29 frames. Reset per stream."""
    def __init__(self):
        self.tail=None
    def push(self,x):
        check(x.ndim==3 and x.shape[1:]==(137,4) and len(x)>0,'raw shape')
        buf=x if self.tail is None else np.concatenate([self.tail,x])
        self.tail=buf[-30:].copy()
        valid=buf[:,:,3]>0
        shoulder=buf[:,43:45,:3]
        center=shoulder.mean(1)
        w=np.linalg.norm(shoulder[:,0,:2]-shoulder[:,1,:2],axis=1)
        ok=valid[:,43]&valid[:,44]&(w>1e-4)
        stats=np.column_stack((center,w,ok))*ok[:,None]
        prefix=np.pad(np.cumsum(stats,axis=0,dtype=np.float64),((1,0),(0,0)))
        sums=prefix[1:]-prefix[np.maximum(np.arange(len(buf))-29,0)]
        avg=(sums[:,:4]/np.maximum(1,sums[:,4:])).astype(np.float32)
        avg[sums[:,4]==0]=[.5,.5,0,1]
        xyz=buf[:,:,:3].copy()
        xyz[:,:,:2]-=avg[:,None,:2]
        xyz[:,:,:2]/=avg[:,None,3:4]
        for lo,hi in [(0,21),(21,42),(55,137)]:
            xyz[:,lo:hi,2]-=np.where(valid[:,lo],buf[:,lo,2],0)[:,None]
        xyz[:,42:55,2]-=np.where(ok,center[:,2],avg[:,2])[:,None]
        xyz[~valid]=0
        y=np.zeros((*buf.shape[:2],7),np.float32)
        y[:,:,:3]=xyz
        y[:,:,3]=np.clip(buf[:,:,3],0,1)
        y[1:,:,4:]=np.diff(xyz,axis=0)*(valid[1:]&valid[:-1])[:,:,None]
        return y[-len(x):].copy()

def ff(drop):
    return nn.Sequential(nn.LayerNorm(256),nn.Linear(256,512),nn.SiLU(),nn.Dropout(drop),
                         nn.Linear(512,256),nn.Dropout(drop))

class Block(nn.Module):
    def __init__(self,drop):
        super().__init__()
        self.pre,self.post=ff(drop),ff(drop)
        self.norm=nn.LayerNorm(256)
        self.qkv=nn.Linear(256,768)
        self.project=nn.Linear(256,256)
        self.gate=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,512),nn.GLU())
        self.conv=nn.Conv1d(256,256,15,groups=256)
        self.mix=nn.Linear(256,256)
        self.end=nn.LayerNorm(256)
        self.drop=nn.Dropout(drop)
    def forward(self,x,allow,cache,left):
        b,n,_=x.shape
        x=x+.5*self.pre(x)
        q,k,v=self.qkv(self.norm(x)).view(b,n,3,4,64).permute(2,0,3,1,4).unbind()
        if cache is not None:
            k=torch.cat((cache[0],k),2)
            v=torch.cat((cache[1],v),2)
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=allow)
        x=x+self.drop(self.project(a.transpose(1,2).reshape(b,n,256)))
        z=self.gate(x).transpose(1,2)
        z=F.pad(z,(14,0)) if cache is None else torch.cat((cache[2],z),2)
        x=x+self.drop(self.mix(F.silu(self.conv(z).transpose(1,2))))
        state=None if allow is not None else (k[:,:,-left:].clone(),v[:,:,-left:].clone(),z[:,:,-14:].clone())
        return self.end(x+.5*self.post(x)),state

class M4(nn.Module):
    def __init__(self,classes,drop=.2):
        super().__init__()
        self.left=120
        self.parts=nn.ModuleList(nn.Sequential(nn.Linear(d*7,h),nn.LayerNorm(h),nn.GELU(),nn.Dropout(drop),
                                                nn.Linear(h,o)) for d,h,o in [(21,256,128),(21,256,128),(13,128,64),(82,128,64)])
        self.fuse=nn.Linear(384,256)
        self.tcn=nn.ModuleList(nn.Conv1d(256,128,k) for k in [3,5,7])
        self.out=nn.Sequential(nn.Linear(384,256),nn.Dropout(drop))
        self.blocks=nn.ModuleList(Block(drop) for _ in range(4))
        self.head=nn.Linear(256,classes)
        self.register_buffer('omega',torch.exp(torch.arange(0,256,2)*(-math.log(10000.)/256)))
    def encode(self,x,mask,state=None):
        pos,tail,old=(0,None,[None]*4) if state is None else state
        parts=x.split([21,21,13,82],dim=2)
        z=self.fuse(torch.cat([layer(t.flatten(2)) for layer,t in zip(self.parts,parts)],-1))
        buf=z.transpose(1,2)
        buf=F.pad(buf,(6,0)) if tail is None else torch.cat((tail,buf),2)
        tcn=torch.cat([F.gelu(layer(buf[:,:,7-layer.kernel_size[0]:])) for layer in self.tcn],1)
        phase=torch.arange(pos,pos+x.size(1),device=x.device)[:,None]*self.omega
        z=z+self.out(tcn.transpose(1,2))+torch.stack((phase.sin(),phase.cos()),-1).flatten(1).to(z.dtype)
        new=[]
        for layer,prev in zip(self.blocks,old):
            z,cache=layer(z,mask,prev,self.left)
            new.append(cache)
        return self.head(z), (pos+x.size(1),buf[:,:,-6:].clone(),new) if mask is None else None
    def forward(self,x,lengths,chunk=15):
        # All layers share the same chunk boundaries, no cumulative right leakage.
        t=torch.arange(x.size(1),device=x.device)
        start=t[:,None]//chunk*chunk
        allow=((t>=start-self.left)&(t<start+chunk))[None,None,:,:]
        allow=allow & (t[None,:]<lengths[:,None])[:,None,None,:]
        return self.encode(x,allow)[0]
    @torch.no_grad()
    def step(self,x,state=None):
        check(not self.training and x.size(0)==1 and 0<x.size(1)<=18,'use eval with one complete chunk or final tail')
        return self.encode(x,None,state)

def emit(path,last,output):
    for i in path:
        if i and last!=i:output.append(i)
        last=i
    return last

class Stream:
    """Push an arbitrary number of frames. Call finish at an externally signalled endpoint."""
    def __init__(self,net,chunk=15):
        check(chunk in (12,15,18),'chunk')
        self.model=net
        self.chunk=chunk
        self.state=None
        self.f=Features()
        self.pending=np.empty((0,137,4),np.float32)
        self.tokens=[]
        self.last=0
        self.closed=False
    def push(self,raw,final=False):
        check(not self.closed,'stream closed')
        start=len(self.tokens)
        x=np.concatenate((self.pending,raw))
        end=len(x) if final else len(x)//self.chunk*self.chunk
        for i in range(0,end,self.chunk):
            y=self.f.push(x[i:min(i+self.chunk,end)])
            a=torch.from_numpy(y)[None].to(self.model.omega.device)
            logits,self.state=self.model.step(a,self.state)
            check(torch.isfinite(logits).all().item(),'nonfinite stream')
            self.last=emit(logits[0].argmax(-1).tolist(),self.last,self.tokens)
        self.pending=x[end:].copy()
        self.closed=final
        return self.tokens[start:]
    def finish(self):
        return self.push(np.empty((0,137,4),np.float32),True)
