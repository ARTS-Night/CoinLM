"""Run against an already started official llama-server. No dependencies."""
import argparse, json, urllib.request, collections, time

def main():
    p=argparse.ArgumentParser(); p.add_argument('--url',default='http://127.0.0.1:8080'); p.add_argument('--runs',type=int,default=100); a=p.parse_args()
    def post(endpoint,data):
        req=urllib.request.Request(a.url.rstrip('/')+endpoint,json.dumps(data).encode(),{'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=30) as res: return json.load(res)
    counts=collections.Counter()
    settings={'temperature':1.0,'top_k':0,'top_p':1.0,'min_p':0.0,'repeat_penalty':1.0,'stream':False}
    elapsed=[]
    for i in range(a.runs):
        prompt=['Are you intelligent?','日本語ですか？','YES','NO',''][i%5]
        ids=[1]+[7+b for b in prompt.encode()]+[5]
        start=time.perf_counter()
        r=post('/completion',{'prompt':ids,'n_predict':16,**settings,'seed':i})
        elapsed.append(time.perf_counter()-start)
        assert r.get('content') in ('YES','NO'),r
        assert r.get('stop_type')=='eos' or r.get('stopped_eos') is True,r
        counts[r['content']]+=1
    print('Raw-token generation and EOS PASS:',dict(counts))
    if a.runs>=30: assert len(counts)==2,counts
    if elapsed:
        import statistics
        print('End-to-end HTTP latency median (ms):',statistics.median(elapsed)*1000)
    for i,prompt in enumerate(['Hello','日本語ですか？','YES','NO']):
        r=post('/v1/chat/completions',{'messages':[{'role':'user','content':prompt}],'max_tokens':16,**settings,'seed':i})
        c=r['choices'][0]; assert c['message']['content'] in ('YES','NO') and c['finish_reason']=='stop',r
    print('Chat completions PASS (4 prompts)')

if __name__=='__main__': main()
