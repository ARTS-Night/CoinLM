"""Independent GGUF readback and NumPy Llama forward pass (not llama.cpp)."""
import struct, math, random, hashlib
from pathlib import Path
import numpy as np

def load(path):
    with path.open('rb') as f:
        def get(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def string(): return f.read(get('Q')).decode('utf-8')
        def value(t):
            if t==8: return string()
            if t==9:
                typ,n=get('I'),get('Q'); return [value(typ) for _ in range(n)]
            return get({4:'I',5:'i',6:'f',7:'?'}[t])
        assert f.read(4)==b'GGUF' and get('I')==3
        nt,nk=get('Q'),get('Q'); kv={}
        for _ in range(nk):
            k=string(); kv[k]=value(get('I'))
        infos=[]
        for _ in range(nt):
            name=string(); dims=[get('Q') for _ in range(get('I'))]; dtype=get('I'); assert dtype in (0,1)
            infos.append((name,dims,dtype,get('Q')))
        align=kv['general.alignment']; start=(f.tell()+align-1)//align*align; ts={}
        for name,dims,dtype,off in infos:
            assert off%align==0; f.seek(start+off); n=math.prod(dims)
            ts[name]=np.frombuffer(f.read(n*(2 if dtype else 4)),dtype='<f2' if dtype else '<f4').reshape(dims[::-1]).astype(np.float64)
    return kv,ts

def forward(ids,t):
    def rms(x,w): return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5)*w
    def soft(x):
        e=np.exp(x-np.max(x,axis=-1,keepdims=True)); return e/e.sum(axis=-1,keepdims=True)
    x=t['token_embd.weight'][ids]; a=rms(x,t['blk.0.attn_norm.weight'])
    q,k,v=[a@t['blk.0.attn_'+n+'.weight'].T for n in ('q','k','v')]
    pos=np.arange(len(ids)); c,s=np.cos(pos),np.sin(pos)
    def rope(y): return np.stack((y[:,0]*c-y[:,1]*s,y[:,0]*s+y[:,1]*c),axis=-1)
    score=rope(q)@rope(k).T/np.sqrt(2); score[np.triu_indices(len(ids),1)]=-np.inf
    x=x+soft(score)@v@t['blk.0.attn_output.weight'].T
    a=rms(x,t['blk.0.ffn_norm.weight']); g=a@t['blk.0.ffn_gate.weight'].T; u=a@t['blk.0.ffn_up.weight'].T
    x=x+((g/(1+np.exp(-g)))*u)@t['blk.0.ffn_down.weight'].T
    return rms(x,t['output_norm.weight'])[-1]@t.get('output.weight',t['token_embd.weight']).T

def main():
    import sys
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('Neuron-1-F32.gguf'); kv,t=load(path)
    assert kv['llama.block_count']==1 and kv['llama.feed_forward_length']==1 and len(t) in (11,12)
    assert sum(a.size for a in t.values()) in (554,1080)
    assert kv['tokenizer.ggml.eos_token_id']==2
    rng=random.Random(20261203); prompts=[[1,5],[1,3,4,5],[1,4,3,5]]
    for p in ['hello','本当にAIですか？','YES','NO','🙂','', '안녕하세요']:
        prompts.append([1]+[7+b for b in p.encode()]+[5])
    for _ in range(40): prompts.append([1]+[rng.randrange(263) for _ in range(rng.randrange(1,40))]+[5])
    min_gap=float('inf'); counts={3:0,4:0}; sampler=np.random.default_rng(20261203)
    for ids in prompts:
        logits=forward(ids,t); assert logits[3]==logits[4]; gap=logits[3]-max(np.delete(logits,[3,4])); min_gap=min(min_gap,gap); assert gap>100
        for answer in (3,4):
            nxt=forward(ids+[answer],t); gap=nxt[2]-max(np.delete(nxt,2)); min_gap=min(min_gap,gap); assert gap>100
        probs=np.exp(logits-logits.max()); probs/=probs.sum()
        for answer in sampler.choice(len(probs),size=200,p=probs):
            assert answer in (3,4); counts[answer]+=1
            nxt=forward(ids+[int(answer)],t); p=np.exp(nxt-nxt.max()); p/=p.sum(); assert sampler.choice(len(p),p=p)==2
    print(f'GGUF v3 readback: PASS; {len(t)} tensors; {sum(a.size for a in t.values())} parameters')
    print(f'Forward pass: {len(prompts)} token sequences; both answer branches EOS; min logit margin {min_gap:.3f}')
    print(f'Sampling: YES={counts[3]}, NO={counts[4]}, EOS={sum(counts.values())}, unexpected=0')
    print('SHA-256:',hashlib.sha256(path.read_bytes()).hexdigest())
    print('llama.cpp compatibility: NOT TESTED; tokenizer runtime: NOT TESTED')

if __name__=='__main__': main()
