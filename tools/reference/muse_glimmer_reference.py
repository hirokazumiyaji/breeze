import math

VOCAB=32; HIDDEN=16; INTER=24; LAYERS=4; HEADS=4; KV=2; HEAD_DIM=4
Q_DIM=HEADS*HEAD_DIM; KV_DIM=KV*HEAD_DIM
THETAS=[10000.0,10000.0,10000.0,0.0]
LAYER_TYPES=['sliding','sliding','sliding','full']
SLIDING=3; RMS_EPS=1e-5; POST_EPS=1e-8; QK_SCALE=3.87; OUT_MULT=0.19611613513818404; SOFTCAP=20.0

def wval(i):
    return ((((i * 2654435761 + 12345) % 1000003) / 1000003.0) - 0.5) * 0.2

def vec(n, offset):
    return [wval(offset+i) for i in range(n)]

def make_weights():
    off=0
    w={}
    w['embed']=vec(VOCAB*HIDDEN, off); off+=len(w['embed'])
    w['lm_head']=vec(VOCAB*HIDDEN, off); off+=len(w['lm_head'])
    w['final_norm']=vec(HIDDEN, off); off+=len(w['final_norm'])
    w['layers']=[]
    for l in range(LAYERS):
        d={}
        for name,n in [
            ('input_layernorm',HIDDEN),('post_attention_layernorm',HIDDEN),
            ('pre_feedforward_layernorm',HIDDEN),('post_feedforward_layernorm',HIDDEN),
            ('q_proj',Q_DIM*HIDDEN),('k_proj',KV_DIM*HIDDEN),('v_proj',KV_DIM*HIDDEN),
            ('o_proj',HIDDEN*Q_DIM),('attention_gate',Q_DIM*HIDDEN),
            ('mlp_gate',INTER*HIDDEN),('mlp_up',INTER*HIDDEN),('mlp_down',HIDDEN*INTER)]:
            d[name]=vec(n, off); off+=n
        w['layers'].append(d)
    return w

def rms_norm_no_scale(x, eps):
    inv=1.0/math.sqrt(sum(v*v for v in x)/len(x)+eps)
    return [v*inv for v in x]

def rms_norm_scale(x, weight, eps, centered):
    inv=1.0/math.sqrt(sum(v*v for v in x)/len(x)+eps)
    if centered:
        return [v*inv*(1.0+w) for v,w in zip(x,weight)]
    return [v*inv*w for v,w in zip(x,weight)]

def matvec(weight, x, out_dim):
    n=len(x)
    return [sum(weight[i*n+j]*x[j] for j in range(n)) for i in range(out_dim)]

def rope(x, heads, pos, theta):
    if theta <= 0.0: return
    half=HEAD_DIM//2
    inv=[1.0/(theta**((2*i)/HEAD_DIM)) for i in range(half)]
    for h in range(heads):
        base=h*HEAD_DIM
        for i in range(half):
            a=pos*inv[i]; c=math.cos(a); s=math.sin(a)
            first=x[base+i]; second=x[base+i+half]
            x[base+i]=first*c-second*s
            x[base+i+half]=second*c+first*s

def forward(w, ids, cache, pos):
    # process each token; returns logits for last token and new caches/pos
    for token in ids:
        h=rms_norm_no_scale(w['embed'][token*HIDDEN:(token+1)*HIDDEN], RMS_EPS)
        for l in range(LAYERS):
            layer=w['layers'][l]
            n=rms_norm_scale(h, layer['input_layernorm'], RMS_EPS, True)
            q=matvec(layer['q_proj'], n, Q_DIM)
            k=matvec(layer['k_proj'], n, KV_DIM)
            v=matvec(layer['v_proj'], n, KV_DIM)
            for hd in range(HEADS):
                x=rms_norm_no_scale(q[hd*HEAD_DIM:(hd+1)*HEAD_DIM], RMS_EPS)
                q[hd*HEAD_DIM:(hd+1)*HEAD_DIM]=[a*QK_SCALE for a in x]
            for hd in range(KV):
                x=rms_norm_no_scale(k[hd*HEAD_DIM:(hd+1)*HEAD_DIM], RMS_EPS)
                k[hd*HEAD_DIM:(hd+1)*HEAD_DIM]=x
            rope(q, HEADS, pos, THETAS[l]); rope(k, KV, pos, THETAS[l])
            cache[l]['k'].extend(k); cache[l]['v'].extend(v)
            att=[0.0]*Q_DIM
            group=HEADS//KV
            first=max(0, pos-SLIDING+1) if LAYER_TYPES[l]=='sliding' else 0
            for hd in range(HEADS):
                kvh=hd//group
                scores=[]
                for t in range(first, pos+1):
                    ko=t*KV_DIM+kvh*HEAD_DIM
                    dot=sum(q[hd*HEAD_DIM+d]*cache[l]['k'][ko+d] for d in range(HEAD_DIM))
                    scores.append(dot/math.sqrt(HEAD_DIM))
                m=max(scores); ex=[math.exp(s-m) for s in scores]; tot=sum(ex)
                weights=[e/tot for e in ex]
                for oi,t in enumerate(range(first,pos+1)):
                    vo=t*KV_DIM+kvh*HEAD_DIM
                    for d in range(HEAD_DIM):
                        att[hd*HEAD_DIM+d]+=weights[oi]*cache[l]['v'][vo+d]
            gate=matvec(layer['attention_gate'], n, Q_DIM)
            att=[a*(1.0/(1.0+math.exp(-g))) for a,g in zip(att,gate)]
            proj=matvec(layer['o_proj'], att, HIDDEN)
            post=rms_norm_scale(proj, layer['post_attention_layernorm'], POST_EPS, True)
            h=[a+b for a,b in zip(h,post)]
            pre=rms_norm_scale(h, layer['pre_feedforward_layernorm'], RMS_EPS, True)
            gate=matvec(layer['mlp_gate'], pre, INTER)
            up=matvec(layer['mlp_up'], pre, INTER)
            act=[g*(1.0/(1.0+math.exp(-g)))*u for g,u in zip(gate,up)]
            down=matvec(layer['mlp_down'], act, HIDDEN)
            post=rms_norm_scale(down, layer['post_feedforward_layernorm'], POST_EPS, True)
            h=[a+b for a,b in zip(h,post)]
        pos+=1
    normed=rms_norm_scale(h, w['final_norm'], RMS_EPS, False)
    logits=matvec(w['lm_head'], normed, VOCAB)
    logits=[SOFTCAP*math.tanh(x*OUT_MULT/SOFTCAP) for x in logits]
    return logits, cache, pos

w=make_weights()
cache=[{'k':[],'v':[]} for _ in range(LAYERS)]
logits1,cache,pos=forward(w,[1,2,3],cache,0)
print('logits1', [round(x,7) for x in logits1[:8]])
logits2,cache,pos=forward(w,[4],cache,pos)
print('logits2', [round(x,7) for x in logits2[:8]])
logits3,cache,pos=forward(w,[5,6],cache,pos)
print('logits3', [round(x,7) for x in logits3[:8]])
# sliding window difference check: same prompt with large window vs 3 not needed
