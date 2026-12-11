// train.rnd input features for Mario (src/rnd.cu): flat semantic expansion matching the policy encoder.
// Player: 64 player features. Terrain: 221 cells x 12 semantic channels. Entities: 49 slots x (23 geom + 72 one-hot).
enum {
    FPT_RND_ENTITY=FPT_ENTITY_FEATURES-1+FPT_ENTITY_TYPES,
    FPT_RND_TERRAIN=FPT_GRID_CELLS*FPT_TERRAIN_CHANNELS,
    FPT_RND_INPUTS=FPT_PLAYER_FEATURES+FPT_RND_TERRAIN+FPT_ENTITY_COUNT*FPT_RND_ENTITY
};
__global__ void fpt_rnd_features_kernel(float* x,const precision_t* obs,int n) {
    long i=blockIdx.x*(long)blockDim.x+threadIdx.x;
    if(i>=(long)n*FPT_RND_INPUTS)return;
    int b=(int)(i/FPT_RND_INPUTS),d=(int)(i%FPT_RND_INPUTS);
    const precision_t* o=obs+(long)b*FPT_OBS;float v;
    if(d<FPT_PLAYER_FEATURES)v=to_float(o[d]);
    else if((d-=FPT_PLAYER_FEATURES)<FPT_RND_TERRAIN) {
        int cell=d/FPT_TERRAIN_CHANNELS,ch=d%FPT_TERRAIN_CHANNELS;
        v=fpt_terrain_feature((int)to_float(o[FPT_TERRAIN_OFFSET+cell]),ch,cell,to_float(o[FPT_P_GRID_DX]),
            to_float(o[FPT_P_ANCHOR_Y]),to_float(o[FPT_P_SCROLL_FRACTION]));
    } else {
        d-=FPT_RND_TERRAIN;int k=d/FPT_RND_ENTITY,f=d%FPT_RND_ENTITY;
        const precision_t* e=o+FPT_ENTITY_OFFSET+k*FPT_ENTITY_FEATURES;int type=(int)to_float(e[FPT_E_TYPE]);
        if(type<=0||type>=FPT_ENTITY_TYPES)v=0;
        else v=f<FPT_ENTITY_FEATURES-1?to_float(e[1+f]):(float)(f-(FPT_ENTITY_FEATURES-1)==type);
    }
    x[i]=v;
}
static int fpt_rnd_input_size(int obs_size) {
    assert(obs_size==FPT_OBS&&"train.rnd: unexpected observation size");
    return FPT_RND_INPUTS;
}
static void fpt_rnd_features(float* x,const precision_t* obs,int n,cudaStream_t stream) {
    long total=(long)n*FPT_RND_INPUTS;
    fpt_rnd_features_kernel<<<(unsigned)((total+255)/256),256,0,stream>>>(x,obs,n);
}
