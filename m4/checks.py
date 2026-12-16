import torch
from torch.nn import functional as F
from .model import Features, M4, Stream, emit
from .data import np, check, guard, ram

@torch.no_grad()
def parity(net,x):
    net.eval()
    device=net.omega.device
    f=Features().push(x)
    a=torch.from_numpy(f)[None].to(device)
    n=len(x)
    L=torch.tensor([n],device=device)
    for chunk in (12,15,18):
        fe=Features()
        feats=[fe.push(x[i:i+chunk]) for i in range(0,n,chunk)]
        np.testing.assert_allclose(np.concatenate(feats),f,atol=2e-5,rtol=2e-5)
        whole=net(a,L,chunk)
        state=None
        ys=[]
        for segment in feats:
            out,state=net.step(torch.from_numpy(segment)[None].to(device),state)
            check(state[2][0][0].size(2)<=120,'unbounded attention')
            ys.append(out)
        torch.testing.assert_close(torch.cat(ys,1),whole,atol=3e-4,rtol=2e-4)
        new=a.clone()
        new[:,chunk:]=torch.randn_like(new[:,chunk:])
        torch.testing.assert_close(whole[:,:chunk],net(new,L,chunk)[:,:chunk],atol=2e-5,rtol=2e-5)
        h=[]
        emit(whole[0].argmax(-1).tolist(),0,h)
        stream=Stream(net,chunk)
        for i in range(0,n,7):stream.push(x[i:i+7])
        stream.finish()
        check(stream.tokens==h,'CTC chunk mismatch')
        padded=torch.cat((a,torch.randn_like(a[:,:7])),1)
        torch.testing.assert_close(net(padded,L,chunk)[:,:n],whole,atol=3e-4,rtol=2e-4)
    y=[]
    prev=emit([0,7,7],0,y)
    emit([7,0,7],prev,y)
    check(y==[7,7],'repeat')
    print('STREAM_PARITY_PASS',n,'frames, chunks 12/15/18, cached logits, padding, CTC and future isolation')

def smoke(classes,device):
    guard()
    torch.manual_seed(42)
    net=M4(classes).to(device)
    x=np.random.default_rng(42).normal(size=(157,137,4)).astype('f')
    x[:,:,3]=1
    x[:4,43:45,3]=0
    x[18:31,:42,3]=0
    parity(net,x)
    guard()
    net.train()
    y=net(torch.from_numpy(Features().push(x[:46]))[None].to(device),torch.tensor([46],device=device))
    loss=torch.nn.functional.ctc_loss(y.float().log_softmax(-1).transpose(0,1),torch.tensor([1,1,2],device=device),
        torch.tensor([46]),torch.tensor([3]),zero_infinity=False)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    check(torch.isfinite(loss) and norm>0 and all(p.grad is not None for p in net.parameters()),'backward')
    if device=='cuda':
        # Probe the training precision on a disposable model only.
        optimizer=torch.optim.AdamW(net.parameters(),lr=.0003)
        scaler=torch.amp.GradScaler('cuda',init_scale=128.)
        old=net.head.weight.detach().clone()
        for _ in range(6):
            optimizer.zero_grad(set_to_none=True)
            length=torch.tensor([157,113],device=device)
            features=torch.from_numpy(Features().push(x))[None].repeat(2,1,1,1).to(device)
            features[1,113:]=0
            with torch.autocast('cuda',dtype=torch.float16):
                mixed=net(features,length,15)
            loss=F.ctc_loss(mixed.float().log_softmax(-1).transpose(0,1),torch.tensor([1,1,2,2,3],device=device),
                length.cpu(),torch.tensor([3,2]),zero_infinity=False)
            check(torch.isfinite(loss).item(),'AMP CTC')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            scaler.step(optimizer)
            scaler.update()
            if not torch.equal(old,net.head.weight):break
        check(not torch.equal(old,net.head.weight) and torch.isfinite(net.head.weight).all().item(),'AMP update')
        print('M4_DISPOSABLE_AMP_STEP_PASS')
    print('M4_SMOKE_PASS',sum(p.numel() for p in net.parameters()),'params',device,'CTC finite, gradients finite',ram(),'MiB available')
    guard()

if __name__=='__main__':
    torch.set_num_threads(2)
    smoke(10924,'cpu')
