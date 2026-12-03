"""Generate a real GGUF v3 model. No third-party dependencies."""
import struct as s
from pathlib import Path

U32,I32,F32,BOOL,STR,ARR=4,5,6,7,8,9

def pack(fmt,*v): return s.pack('<'+fmt,*v)
def string(x):
    b=x.encode('utf-8'); return pack('Q',len(b))+b

def val(t,x):
    if t==STR: return string(x)
    if t==ARR:
        subtype,items=x
        return pack('IQ',subtype,len(items))+b''.join(val(subtype,i) for i in items)
    return pack({U32:'I',I32:'i',F32:'f',BOOL:'?'}[t],x)

def pad(n): return (-n)%32

def generate(path):
    tokens=['<unk>','<s>','</s>','YES','NO','<answer>','▁']+[f'<0x{i:02X}>' for i in range(256)]
    vocab=len(tokens)
    template="{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<answer>' }}{% endif %}"
    kv=[('general.architecture',STR,'llama'),('general.name',STR,'Neuron-1'),('general.type',STR,'model'),('general.file_type',U32,0),('general.alignment',U32,32),('llama.context_length',U32,2048),('llama.embedding_length',U32,2),('llama.block_count',U32,1),('llama.feed_forward_length',U32,1),('llama.attention.head_count',U32,1),('llama.attention.head_count_kv',U32,1),('llama.rope.dimension_count',U32,2),('llama.rope.freq_base',F32,10000.),('llama.attention.layer_norm_rms_epsilon',F32,1e-5),('tokenizer.ggml.model',STR,'llama'),('tokenizer.ggml.tokens',ARR,(STR,tokens)),('tokenizer.ggml.scores',ARR,(F32,[0,0,0,10,10,0,0]+[-10]*256)),('tokenizer.ggml.token_type',ARR,(I32,[2,3,3,1,1,3,1]+[6]*256)),('tokenizer.ggml.bos_token_id',U32,1),('tokenizer.ggml.eos_token_id',U32,2),('tokenizer.ggml.unknown_token_id',U32,0),('tokenizer.ggml.add_bos_token',BOOL,True),('tokenizer.ggml.add_eos_token',BOOL,False),('tokenizer.ggml.add_space_prefix',BOOL,False),('tokenizer.chat_template',STR,template)]
    tensors=[]
    def add(name,dims,data):
        assert len(data)==__import__('math').prod(dims)
        tensors.append((name,dims,pack('f'*len(data),*data)))
    add('token_embd.weight',(2,vocab),[x for i in range(vocab) for x in ((-1.,0.) if i in (3,4) else (1.,0.))])
    add('output.weight',(2,vocab),[x for i in range(vocab) for x in ((80.,0.) if i in (3,4) else (-80.,0.) if i==2 else (0.,0.))])
    add('output_norm.weight',(2,),[1,1])
    add('blk.0.attn_norm.weight',(2,),[1,1])
    for name in ('q','k','v','output'):
        add('blk.0.attn_'+name+'.weight',(2,2),[.1,0,0,.1])
    add('blk.0.ffn_norm.weight',(2,),[1,1])
    add('blk.0.ffn_gate.weight',(2,1),[.1,0])
    add('blk.0.ffn_up.weight',(2,1),[.1,0])
    add('blk.0.ffn_down.weight',(1,2),[.05,0])
    h=b'GGUF'+pack('IQQ',3,len(tensors),len(kv))
    for k,t,v in kv: h+=string(k)+pack('I',t)+val(t,v)
    offset=0; data=b''
    for name,dims,blob in tensors:
        h+=string(name)+pack('I',len(dims))+pack('Q'*len(dims),*dims)+pack('IQ',0,offset)
        data+=blob+b'\0'*pad(len(blob)); offset=len(data)
    path.write_bytes(h+b'\0'*pad(len(h))+data)
    print(f'{path}: {path.stat().st_size} bytes, {sum(len(b)//4 for _,_,b in tensors)} FP32 parameters, {len(tensors)} tensors')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('output',nargs='?',type=Path,default=Path(__file__).with_name('Neuron-1-F32.gguf')); generate(p.parse_args().output)
