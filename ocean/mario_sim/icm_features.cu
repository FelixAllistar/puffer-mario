// train.icm input features for Mario (src/icm.cu): the observation expanded the way the policy's encoder expands it,
// flat. Player: the 64 player features as given. Terrain: each of the 221 grid cells' 12 channels
// (fpt_terrain_feature, the policy's conv input). Entities: each of the 49 slots' 23 numeric features and a one-hot of
// its type (72 values); an absent slot (type <= 0 or >= 72) is all zero, as in the policy's entity encoder.
enum {
    FPT_ICM_ENTITY=FPT_ENTITY_FEATURES-1+FPT_ENTITY_TYPES,
    FPT_ICM_TERRAIN=FPT_GRID_CELLS*FPT_TERRAIN_CHANNELS,
    FPT_ICM_INPUTS=FPT_PLAYER_FEATURES+FPT_ICM_TERRAIN+FPT_ENTITY_COUNT*FPT_ICM_ENTITY
};
__global__ void fpt_icm_features_kernel(float* x,const precision_t* obs,int n) {
    long i=blockIdx.x*(long)blockDim.x+threadIdx.x;
    if(i>=(long)n*FPT_ICM_INPUTS)return;
    int b=(int)(i/FPT_ICM_INPUTS),d=(int)(i%FPT_ICM_INPUTS);
    const precision_t* o=obs+(long)b*FPT_OBS;float v;
    if(d<FPT_PLAYER_FEATURES)v=to_float(o[d]);
    else if((d-=FPT_PLAYER_FEATURES)<FPT_ICM_TERRAIN) {
        int cell=d/FPT_TERRAIN_CHANNELS,ch=d%FPT_TERRAIN_CHANNELS;
        v=fpt_terrain_feature((int)to_float(o[FPT_TERRAIN_OFFSET+cell]),ch,cell,to_float(o[FPT_P_GRID_DX]),
            to_float(o[FPT_P_ANCHOR_Y]),to_float(o[FPT_P_SCROLL_FRACTION]));
    } else {
        d-=FPT_ICM_TERRAIN;int k=d/FPT_ICM_ENTITY,f=d%FPT_ICM_ENTITY;
        const precision_t* e=o+FPT_ENTITY_OFFSET+k*FPT_ENTITY_FEATURES;int type=(int)to_float(e[FPT_E_TYPE]);
        if(type<=0||type>=FPT_ENTITY_TYPES)v=0;
        else v=f<FPT_ENTITY_FEATURES-1?to_float(e[1+f]):(float)(f-(FPT_ENTITY_FEATURES-1)==type);
    }
    x[i]=v;
}
static int fpt_icm_input_size(int obs_size) {
    assert(obs_size==FPT_OBS&&"train.icm: unexpected observation size");
    return FPT_ICM_INPUTS;
}
static void fpt_icm_features(float* x,const precision_t* obs,int n,cudaStream_t stream) {
    long total=(long)n*FPT_ICM_INPUTS;
    fpt_icm_features_kernel<<<(unsigned)((total+255)/256),256,0,stream>>>(x,obs,n);
}
