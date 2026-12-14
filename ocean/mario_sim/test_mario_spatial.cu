// ./build.sh --test-spatial && build/test_mario_spatial
// CPU only (from repo root):
// clang -O3 -std=c11 -c ocean/mario_sim/policy.c -o /tmp/mario-policy.o
// c++ -O2 -std=c++17 -x c++ ocean/mario_sim/test_mario_spatial.cu -x none /tmp/mario-policy.o -o /tmp/spatial && /tmp/spatial
#ifdef __CUDACC__
#include "../../src/pufferl.cu"
#endif
#include "encoder_cpu.h"
#include "policy.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

static constexpr int BATCH=8,HIDDEN=32;
static_assert(FPT_OBS==1461&&FPT_SPATIAL==1024);
static void cnn_golden(){
    FptCpuEncoder e={};
    std::vector<float> w(fpt_encoder_weight_count(32));
    for(int i=0;i<(int)w.size();i++)w[i]=((i*73+17)%113-56)/1024.f;
    float o[FPT_OBS]={};
    for(int i=0;i<64;i++)o[i]=(i%13-6)/16.f;
    for(int i=0;i<221;i++)o[64+i]=(i*11)%200;
    for(int k=0;k<49;k+=5){
        float* ent=o+285+24*k;ent[0]=k+1;ent[1]=k/64.f;ent[23]=1;
    }
    fpt_cpu_encoder_bind(&e,w.data(),32);
    fpt_cpu_encode(&e,o);
    unsigned long long hash=1469598103934665603ull;
    for(float v:e.out){unsigned u;memcpy(&u,&v,4);hash=(hash^u)*1099511628211ull;}
    // Captured with the original seven-layer CPU encoder.
    assert(w.size()==45168&&hash==4106135544846752428ull);
}

static void checkpoint(bool spatial,const float* obs){
    int n=spatial?fpt_spatial_weight_count(HIDDEN,1):fpt_policy_weight_count(HIDDEN,1);
    std::vector<float> w(n);
    // One live encoder output, identity readout, and zero GRU projections.
    int end=n-65*HIDDEN-3*HIDDEN*HIDDEN;
    w[end-HIDDEN]=1;
    w[end]=1;
    w[end+64*HIDDEN]=2;
    char path[]="/tmp/mario-checkpoint-XXXXXX";
    int fd=mkstemp(path);assert(fd>=0);
    FILE* f=fdopen(fd,"wb");assert(f);
    assert(fwrite(w.data(),sizeof(float),n,f)==(size_t)n);
    assert(fclose(f)==0);
    void* p=fpt_policy_load(path,HIDDEN,1);
    assert(p&&fpt_policy_spatial(p)==spatial);
    const float* out=fpt_policy_logits(p,obs);
    assert(out[0]==.625f&&out[64]==1.25f);
    fpt_policy_free(p);
    assert(truncate(path,(n-1)*sizeof(float))==0);
    assert(!fpt_policy_load(path,HIDDEN,1));
    unlink(path);
}

static void fixture(float* o,int b){
    o[0]=(b-4)*.25f;
    o[FPT_P_GRID_DX]=b==1?0:-.5f;
    o[FPT_P_ANCHOR_Y]=b==1?-.125f:.625f;
    int tiles[]={0x52,0x10,0x26,0xc2,0x24,0x86,0x67,0,0x61,0xc1,0xc5};
    for(int c=0;c<11;c++)o[64+10*17+c]=tiles[c];
    o[64+9*17+8]=0x61;
    o[64+11*17+7]=0x61;
    for(int r=0;r<13;r++){o[64+r*17+15]=-1;o[64+r*17+16]=-2;}
    int types[]={7,0x25,0x1c,68,66,65,67};
    for(int k=0;k<(b==0?0:b==1?3:49);k++){
        float* e=o+285+24*k;
        e[0]=types[k%7];e[1]=(k/2+1)/64.f;e[2]=0;
        e[3]=.25f;e[4]=.5f;e[5]=k/64.f;e[6]=-.5f;e[7]=1;
        e[19]=.125f;e[20]=-.25f;e[21]=.5f;e[23]=k!=2;
    }
}

#ifdef __CUDACC__
static void device_test(const std::vector<float>& obs,const std::vector<float>& features,
        const std::vector<float>& weights,const std::vector<float>& output,
        const std::vector<float>& upstream,const std::vector<float>& gradient){
    Encoder enc={};enc.in_dim=FPT_OBS;enc.out_dim=HIDDEN;
    Ini ini={};
    puf_ini_load_file(&ini,"config/default.ini");
    puf_ini_load_file(&ini,"config/mario_sim.ini");
    fpt_configure(&ini,"eval",nullptr);
    assert(!fpt_spatial);
    create_custom_encoder(&enc);
    assert(enc.forward==fpt_encoder_forward&&enc.backward==fpt_encoder_backward);
    puf_ini_put(&ini,"policy.mario_encoder","spatial_mlp");
    fpt_configure(&ini,"eval",nullptr);
    puf_ini_free(&ini);
    assert(fpt_spatial);
    create_custom_encoder(&enc);
    assert(enc.forward==fpt_spatial_forward);
    int devices=0;
    cudaError_t status=cudaGetDeviceCount(&devices);
    if(status!=cudaSuccess||!devices){
        printf("CUDA execution skipped (%s, %d devices)\n",cudaGetErrorString(status),devices);
        return;
    }
    cublas_init_stream(0);
    Allocator params={},acts={},grads={};
    FptEncoderActivations a={};
    void* w=enc.create_weights(&enc);
    enc.reg_params(w,&params);
    enc.reg_train(w,&a,&acts,&grads,BATCH);
    Prec in={.shape={BATCH,FPT_OBS}},g={.shape={BATCH,HIDDEN}};
    alloc_register(&acts,&in);alloc_register(&acts,&g);
    alloc_create(&params);alloc_create(&grads);alloc_create(&acts);
    assert(params.total_elems==weights.size()&&grads.total_elems==weights.size());
    auto upload=[](void* dst,const std::vector<float>& src){
        std::vector<precision_t> v(src.begin(),src.end());
        assert(cudaMemcpy(dst,v.data(),v.size()*sizeof(precision_t),cudaMemcpyHostToDevice)==cudaSuccess);
    };
    auto check=[](const void* src,const std::vector<float>& expected){
        std::vector<precision_t> v(expected.size());
        assert(cudaMemcpy(v.data(),src,v.size()*sizeof(precision_t),cudaMemcpyDeviceToHost)==cudaSuccess);
        for(size_t i=0;i<v.size();i++){
            float ref=to_float(from_float(expected[i]));
            if(to_float(v[i])!=ref){
                fprintf(stderr,"Mismatch at %zu: %g vs %g\n",i,to_float(v[i]),ref);
                abort();
            }
        }
    };
    upload(params.mem,weights);upload(in.data,obs);upload(g.data,upstream);
    Prec out=enc.forward(w,&a,in,0);
    check(a.joined.data,features);check(out.data,output);
    enc.backward(w,&a,g,0);
    check(grads.mem,gradient);
    for(auto* alloc:{&params,&acts,&grads}){cudaFree(alloc->mem);free(alloc->regs);}
    free(w);
    puts("CUDA feature, linear/ReLU, dw and db checks passed");
}
#endif

int main(){
    cnn_golden();
    constexpr int D=FPT_SPATIAL,H=HIDDEN;
    std::vector<float> obs(BATCH*FPT_OBS),features(BATCH*D),weights(H*(D+1)),
        output(BATCH*H),upstream(BATCH*H),grad(weights.size());
    for(int h=0;h<H;h++){
        weights[h*D]=.5f;
        weights[h*D+FPT_S_PATCH+72]=.125f;
        weights[h*D+FPT_S_ENTITIES+7]=.25f;
        weights[H*D+h]=(h%3-1)*.75f+.0625f;
    }
    FptCpuEncoder e={};
    assert(fpt_cpu_spatial_bind(&e,weights.data(),H)==(int)weights.size());
    for(int b=0;b<BATCH;b++){
        float* o=obs.data()+b*FPT_OBS;
        fixture(o,b);
        float* x=features.data()+b*D;
        fpt_cpu_spatial(x,o);
        assert(memcmp(x,o,64*sizeof(float))==0);
        assert(x[FPT_S_GRID+2*15]==-1&&x[FPT_S_GRID+2*16]==-2);
        assert(x[FPT_S_PROFILE+8*5+2]==1);
        if(b!=1){
            assert(x[FPT_S_PATCH+72]==1&&x[FPT_S_PROFILE+8*8+3]==1/16.f);
            assert(x[FPT_S_PROFILE+8*8+1]==0);
        } else assert(x[FPT_S_PATCH]==-2);
        if(!b)for(int j=FPT_S_ENTITIES;j<D;j++)assert(x[j]==0);
        if(b>=2)for(int r=0;r<12;r++){
            const float* row=x+FPT_S_ENTITIES+r*19;
            int k=r+(r>=2);
            assert(row[2]==k/64.f&&row[7]==1&&row[8]==0&&row[12+k%7]==1);
        }
        const float* y=fpt_cpu_encode(&e,o);
        for(int h=0;h<H;h++){
            int i=b*H+h;
            output[i]=y[h];
            upstream[i]=((i%5)-2)*.25f;
            float g=y[h]>0?upstream[i]:0;
            grad[H*D+h]+=g;
            for(int j=0;j<D;j++)grad[h*D+j]+=g*x[j];
        }
    }
    // Central differences away from the ReLU kink, including inactive rows.
    auto loss=[&](){
        double sum=0;
        for(int b=0;b<BATCH;b++){
            const float* y=fpt_cpu_encode(&e,obs.data()+b*FPT_OBS);
            for(int h=0;h<H;h++)sum+=y[h]*upstream[b*H+h];
        }
        return sum;
    };
    for(int h=0;h<3;h++)for(int j:{0,654,728,803,1023,1024}){
        int i=j==D?H*D+h:h*D+j;
        float old=weights[i],eps=1/256.f;
        weights[i]=old+eps;double plus=loss();
        weights[i]=old-eps;double minus=loss();
        weights[i]=old;
        assert(fabs((plus-minus)/(2*eps)-grad[i])<1e-5);
    }
    // A distant vertical offset loses to a later slot even with smaller dx.
    float mixed[FPT_OBS]={},ranked[D];
    fixture(mixed,3);
    mixed[FPT_ENTITY_OFFSET+FPT_E_DY]=1;
    mixed[FPT_ENTITY_OFFSET+48*24+FPT_E_DX]=0;
    fpt_cpu_spatial(ranked,mixed);
    assert(ranked[FPT_S_ENTITIES+2]==48/64.f&&ranked[FPT_S_ENTITIES+19+2]==1/64.f);
    checkpoint(false,obs.data());checkpoint(true,obs.data());
    puts("CPU features, gradients, checkpoint round trips and CNN golden passed");
#ifdef __CUDACC__
    device_test(obs,features,weights,output,upstream,grad);
#endif
}
