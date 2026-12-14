// Frozen policy, independent recurrent states, matched naturally reached resets.
#include <map>
#include <array>
#include "reference_sources.h"
#include "curriculum.h"
#include "rom_check.h"
#include "policy.h"
#include "observation.h"
#include "table.h"
#include "game.h"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <iomanip>

static int choose(const float* logits,uint32_t* rng,int deterministic) {
    int best=0;for(int a=0;a<64;a++){fpt_rom_require(std::isfinite(logits[a]),"nonfinite policy output");if(logits[a]>logits[best])best=a;}
    if(deterministic)return best;
    float probabilities[64],sum=0;for(int a=0;a<64;a++){probabilities[a]=expf(logits[a]-logits[best]);sum+=probabilities[a];}
    double draw=((double)smb_random(rng)+0.5)/4294967296.0*sum;
    for(int a=0;a<64;a++){draw-=probabilities[a];if(draw<=0)return a;}return 63;
}
#include <set>
struct DiagStat {std::set<float> v;bool many=false;float lo=1e30f,hi=-1e30f;unsigned long n=0;
    void add(float x){n++;if(x<lo)lo=x;if(x>hi)hi=x;if(!many){v.insert(x);if(v.size()>40){many=true;v.clear();}}}
    void write(std::ostream& o) const {
        if(many)o<<"{\"range\":["<<lo<<","<<hi<<"]}";
        else{o<<"[";bool first=true;for(float x:v){o<<(first?"":",")<<x;first=false;}o<<"]";}
    }
};
static void diag_copy_ranges(unsigned char* dst,const unsigned char* src,const char* spec) {
    const char* p=spec;
    while(*p) {
        char* end=nullptr;long a=std::strtol(p,&end,0),b=a;fpt_rom_require(end!=p,"bad byte list");p=end;
        if(*p=='-'){p++;b=std::strtol(p,&end,0);fpt_rom_require(end!=p,"bad byte list");p=end;}
        fpt_rom_require(a>=0&&b>=a&&b<2048,"byte list out of range");
        for(long i=a;i<=b;i++)dst[i]=src[i];
        if(*p==',')p++;else fpt_rom_require(!*p,"bad byte list");
    }
}
// SIM2ROM_GENERATE (diag11_patch.py): a start made by the game's own code, on the real NES core.
static void gen_rng_step(unsigned char* r) {   // the game's own step, once per frame
    int c=((r[0]>>1)^(r[1]>>1))&1;
    for(int i=0;i<7;i++){int n=r[i]&1;r[i]=(unsigned char)((r[i]>>1)|(c<<7));c=n;}
}
static unsigned long long gen_rng_key(const unsigned char* r){unsigned long long k=0;for(int i=0;i<7;i++)k=k<<8|r[i];return k;}
static bool gen_control(const unsigned char* m){return m[0x770]==1&&m[0x772]==3&&m[0xe]==8&&(m[0x7f8]|m[0x7f9]|m[0x7fa]);}
static bool gen_ignored(int j) {
    return (j>=0x100&&j<0x363)||(j>=0xf0&&j<0x100)||j==0x6d4||j==0x6fc||j==0x6fd||j==0x74a||j==0x74b||(j>=0x7b0&&j<0x7cb);
}
// The move from the saved start state; returns the frames played, -1 if the first controlled frame never came.
static int gen_move(Nes_Emu& emu,const Nes_State& root,int lives_screen,int phase,const unsigned char* rng7,int flag1up,int form) {
    emu.load_state(root);unsigned char* m=emu.low_mem();int lives=m[0x75a];
    m[0x0e]=6;
    retro_check(emu.emulate_skip_frame_fast(0,0));
    m=emu.low_mem();
    if(m[0x772]!=0||m[0x770]!=1)return -1;
    m[0x75a]=(unsigned char)lives;memcpy(m+0x7a7,rng7,7);m[0x77f]=(unsigned char)phase;m[0x769]=lives_screen?0:1;
    if(flag1up>=0)m[0x75d]=(unsigned char)flag1up;
    if(form>0){m[0x754]=0;m[0x756]=(unsigned char)form;}
    for(int n=2;n<=1200;n++){retro_check(emu.emulate_skip_frame_fast(0,0));if(gen_control(emu.low_mem()))return n;}
    return -1;
}
int main(int argc,char** argv) {
    try {
        if(argc<4||argc>11)throw std::runtime_error("usage: sim2rom MODEL CONFIG OUTPUT [EPISODES=64] [SEED=137] [DETERMINISTIC=0] [BANK_DIRECTORY|new-game|all-stages|level:W-L] [REFERENCE_FRAMES=0] [OBJECTIVE=fpg|clear|game] [FIRST_EPISODE=0]");
        int episodes=argc>4?std::stoi(argv[4]):64;uint32_t seed=argc>5?(uint32_t)std::stoul(argv[5]):137;
        int deterministic=argc>6?std::stoi(argv[6]):0;std::filesystem::path root=argc>7?argv[7]:"build/mario_sim/fpg/pipe",out=argv[3];
        int reference_frames=argc>8?std::stoi(argv[8]):0;
        const bool reset_memory=std::getenv("SIM2ROM_RESET_MEMORY")!=nullptr;unsigned long memory_resets=0;
        const char* arrive_env=std::getenv("SIM2ROM_ARRIVE_POWER");const int arrive_power=arrive_env?std::atoi(arrive_env):-1;unsigned long arrive_pokes=0;
        const bool save_actions=std::getenv("SIM2ROM_SAVE_ACTIONS")!=nullptr;
        const bool realign=std::getenv("SIM2ROM_REALIGN")!=nullptr;unsigned long realigns=0;
        const bool save_arrivals=std::getenv("SIM2ROM_SAVE_ARRIVALS")!=nullptr;
        const bool reset_at_arrival=std::getenv("SIM2ROM_RESET_AT_ARRIVAL")!=nullptr;unsigned long arrival_resets=0;
        const bool arrive_fc=std::getenv("SIM2ROM_ARRIVE_FC")!=nullptr;unsigned long fc_pokes=0;unsigned char fresh_fc[32]={};
        const bool obs_stats=std::getenv("SIM2ROM_OBS_STATS")!=nullptr;
        std::vector<DiagStat> pstat(32*64),estat((size_t)FPT_ENTITY_TYPES*FPT_ENTITY_FEATURES);std::vector<unsigned long> pn(32,0),en(FPT_ENTITY_TYPES,0);
        const char* op_env=std::getenv("SIM2ROM_OBS_PARITY");const int obs_parity=!op_env?-1:!strcmp(op_env,"practice")?2:std::atoi(op_env);
        const int obs_hide_eval=std::getenv("SIM2ROM_OBS_HIDE")?std::atoi(std::getenv("SIM2ROM_OBS_HIDE")):0;
        const int obs_more_eval=std::getenv("SIM2ROM_OBS_MORE")?std::atoi(std::getenv("SIM2ROM_OBS_MORE")):0;
        const int obs_strict_eval=std::getenv("SIM2ROM_OBS_STRICT")?std::atoi(std::getenv("SIM2ROM_OBS_STRICT")):0;
        if(obs_strict_eval&&obs_more_eval)throw std::runtime_error("SIM2ROM_OBS_STRICT hides inputs that SIM2ROM_OBS_MORE shows; set one");
        for(const char* k:{"SIM2ROM_OBS_HIDE","SIM2ROM_OBS_VELOCITY","SIM2ROM_OBS_STRICT"}){const char* v=std::getenv(k);if(!v||(std::string(v)!="0"&&std::string(v)!="1"))throw std::runtime_error(std::string(k)+" must be set to 0 or 1: SIM2ROM_OBS_HIDE, SIM2ROM_OBS_VELOCITY and SIM2ROM_OBS_STRICT must each match the trained run's game.obs_hide, game.obs_velocity and game.obs_strict, so the policy sees what it saw in training");}
        const int obs_velocity_eval=std::getenv("SIM2ROM_OBS_VELOCITY")?std::atoi(std::getenv("SIM2ROM_OBS_VELOCITY")):0;
        int first_episode=argc>10?std::stoi(argv[10]):0;
        const bool gen_eval=std::getenv("SIM2ROM_GENERATE")!=nullptr;std::vector<std::array<unsigned char,7>> gen_cycle;int gen_screen=1,gen_phase=0,gen_stage=-1;unsigned long gen_starts=0;
        std::string selector=root.string();int selected_stage=-1;
        if(selector.rfind("level:",0)==0) {
            fpt_rom_require(selector.size()==9&&selector[6]>='1'&&selector[6]<='8'
                &&selector[7]=='-'&&selector[8]>='1'&&selector[8]<='4',"level selector must be level:1-1 through level:8-4");
            selected_stage=(selector[6]-'1')*4+selector[8]-'1';
        }
        bool all_stages=root=="all-stages",new_game=root=="new-game"||all_stages||selected_stage>=0;
        bool clear=argc>9&&!strcmp(argv[9],"clear"),game=argc>9&&!strcmp(argv[9],"game");
        fpt_rom_require(argc<=9||clear||game||!strcmp(argv[9],"fpg"),"objective must be fpg, clear or game");
        fpt_rom_require(!all_stages||clear||game,"all-stages needs a clear or game objective");
        fpt_rom_require(selected_stage<0||clear||game,"level selection needs a clear or game objective");
        fpt_rom_require(!new_game||reference_frames==0,"new-game has no reference depth");
        fpt_rom_require(episodes>0&&episodes<=100000&&seed&&(deterministic==0||deterministic==1),"invalid transfer parameters");
        fpt_rom_require(first_episode>=0&&first_episode<=100000-episodes,"invalid first episode");
        Ini ini={};puf_ini_load_file(&ini,argv[2]);int hidden=(int)puf_ini_get(&ini,"policy","hidden_size"),layers=(int)puf_ini_get(&ini,"policy","num_layers");
        const char* reward_section="env";for(int i=0;i<ini.num_sections;i++)if(!strcmp(ini.sections[i].name,"fpg"))reward_section="fpg";
        if(game||clear)for(int i=0;i<ini.num_sections;i++)if(!strcmp(ini.sections[i].name,"game"))reward_section="game";
        Dict* gsec=!strcmp(reward_section,"game")?puf_ini_section(&ini,"game",0):nullptr;
        int horizon=(clear&&gsec&&dict_find(gsec,"practice_max_frames"))
            ?(int)puf_ini_get(&ini,"game","practice_max_frames")
            :(int)puf_ini_get(&ini,reward_section,"max_frames");
        fpt_rom_require(horizon>0&&horizon<=1000000,"invalid episode limit");
        void* native_policy=fpt_policy_load(argv[1],hidden,layers);void* rom_policy=fpt_policy_load(argv[1],hidden,layers);
        if(fpt_policy_spatial(native_policy)&&!obs_strict_eval)
            throw std::runtime_error("spatial_mlp checkpoint requires SIM2ROM_OBS_STRICT=1");
        fpt_rom_require(native_policy&&rom_policy,"checkpoint is incompatible with semantic FPG observations and 64 actions; old RAM policies require the archived binary");
        std::unique_ptr<SmbBank> bank;
        if(!new_game){bank=std::make_unique<SmbBank>((root/"bank.bin").c_str());fpt_require_natural_bank(*bank);}
        fpt_rom_require(reference_frames==0||(reference_frames>=3&&reference_frames<=425),"invalid fixed reference depth");
        std::vector<uint32_t> eligible;
        if(reference_frames) {
            FpgTimeTable table(puf_ini_get_str(&ini,reward_section,"time_table"),*bank,
                puf_ini_get_str(&ini,"env","engine_cpu_archive"),puf_ini_get_str(&ini,"env","engine_module"));
            for(unsigned i=0;i<bank->entries.size();i++)if((int)table.entries[i].best_frames==reference_frames)eligible.push_back(i);
        }else if(selected_stage>=0)eligible.push_back(selected_stage);
        else if(new_game)for(int stage=0;stage<(all_stages?32:1);stage++)eligible.push_back(stage);
        else for(unsigned i=0;i<bank->entries.size();i++)eligible.push_back(i);
        fpt_rom_require(!eligible.empty(),"no reset matches the requested reference depth");
        RetroRom& rom=retro_rom();retro_load_rom_locked(rom,RETRO_SMB1_ROM_PATH);
        if(bank)fpt_rom_require(!memcmp(rom.cart.prg(),bank->worlds.data(),SMB_PRG),"bank does not contain the original ROM world");
        if(new_game)for(unsigned stage:eligible)retro_prepare_start_locked(rom,stage/4+1,stage%4+1);
        const uint8_t* world=rom.cart.prg();
        Nes_Emu emulator;retro_check(emulator.set_cart(&rom.cart,&rom.seed));emulator.set_rom_blocks(false);emulator.set_idle_skip(true);
        const char* video_prefix=std::getenv("SIM2ROM_VIDEO_OUT");
        const int extra_frames=std::getenv("SIM2ROM_EXTRA_FRAMES")?std::atoi(std::getenv("SIM2ROM_EXTRA_FRAMES")):0;
        const int stop_on_win=std::getenv("SIM2ROM_STOP_ON_WIN")?std::atoi(std::getenv("SIM2ROM_STOP_ON_WIN")):0;
        const int want_end_world=std::getenv("SIM2ROM_WANT_END_WORLD")?std::atoi(std::getenv("SIM2ROM_WANT_END_WORLD")):0;
        std::vector<unsigned char> pix_buf;
        std::vector<unsigned char> rgb_frame(256*240*3);
        short pcm_buf[8192];
        if(video_prefix) {
            retro_check(emulator.set_sample_rate(44100));
            pix_buf.assign((size_t)Nes_Emu::buffer_width*(emulator.buffer_height()+16), 0);
            emulator.set_pixels(pix_buf.data(), Nes_Emu::buffer_width);
            fprintf(stderr,"[sim2rom_video] audio_rate=44100 chan=%d buf_w=%d buf_h=%d\n",
                    emulator.channel_count(), (int)Nes_Emu::buffer_width, emulator.buffer_height());
        }
        if(arrive_fc||obs_parity==2)for(int stage=0;stage<32;stage++) {   // each level's fresh-start frame counter
            retro_prepare_start_locked(rom,stage/4+1,stage%4+1);emulator.load_state(rom.starts[stage]->state);fresh_fc[stage]=emulator.low_mem()[9];
        }
        std::filesystem::create_directories(out);std::ofstream cases(out/"episodes.jsonl");
        std::ofstream traces(out/"trajectories.csv");
        traces<<"episode,frame,x,y,vx,vy,world,level,area,routine,action,power,lives\n";
        std::ofstream arrivals(out/"arrivals.csv");arrivals<<"episode,frame,world,level,lives,power,grid_phase,frame_counter,interval,kind\n";
        unsigned wins_native=0,wins_rom=0,normal=0,deaths=0,timeouts=0,mismatches=0,episodes_run=0,completed=0;
        unsigned flag_contacts=0,fpg_contacts=0,cleared_levels=0;int furthest_x=0;
        uint64_t total_frames=0,successful_frames=0;
        uint64_t total_progress=0,total_checkpoints=0,total_life_losses=0;
        unsigned clear_episodes=0,total_level_exits=0,total_flag_contacts=0;double progress_fraction=0;
        SmbTaskConfig task={seed,0,horizon,SMB_TASK_FPG,0,1};uint32_t pick=smb_seed(seed,0);
        SmbGameConfig game_config;game_config.max_frames=horizon;
        // game.frame_skip (any objective): the policy decides every frame_skip frames and its buttons are held between.
        for(int i=0;i<ini.num_sections;i++)if(!strcmp(ini.sections[i].name,"game")) {
            auto* v=dict_find(&ini.sections[i],"frame_skip");
            if(v){fpt_rom_require(v->value>=1&&v->value<=8&&std::floor(v->value)==v->value,"frame_skip must be 1..8");game_config.frame_skip=(int)v->value;}
        }
        if(game) {
            Dict* d=puf_ini_section(&ini,"game",0);
            auto number=[&](const char* key,float fallback){auto* v=dict_find(d,key);return v?(float)v->value:fallback;};
            game_config.clear_reward=number("clear_reward",1);game_config.time_bonus=number("time_bonus",.1f);
            game_config.time_target=(int)number("time_target_frames",1800);game_config.death_penalty=number("death_penalty",0);
            game_config.checkpoint_distance=(int)number("checkpoint_distance",128);
            game_config.checkpoint_reward=number("checkpoint_reward",.025f);
            game_config.reward_on_exit=(int)number("reward_on_exit",1);
            if(const char* gp=std::getenv("SIM2ROM_GLITCH_PAY")) game_config.glitch_pay=(float)std::atof(gp);
            fpt_rom_require(game_config.checkpoint_distance>=1&&game_config.checkpoint_distance<=3400
                &&std::isfinite(game_config.checkpoint_reward)&&game_config.checkpoint_reward>=0,"invalid checkpoint reward settings");
        }
        if(!all_stages)for(int i=0;i<first_episode;i++)smb_random(&pick);
        for(int index=first_episode;index<first_episode+episodes;index++) {
            unsigned scene=eligible[all_stages?(unsigned)index%eligible.size():smb_random(&pick)%eligible.size()];Nes_State snapshot;
            if(new_game)emulator.load_state(rom.starts[scene]->state);
            else {
                fpt_load_snapshot(&snapshot,(root/"states"/(std::to_string(scene)+".state")).string());
                emulator.load_state(snapshot);
            }
            if(const char* ss=std::getenv("SIM2ROM_START_STATE")) {   // diagnosis: the episode starts from a saved arrival state
                fpt_rom_require(new_game,"SIM2ROM_START_STATE needs a level: or new-game start");
                std::vector<unsigned char> fresh(emulator.low_mem(),emulator.low_mem()+2048);
                Nes_State arrival;fpt_load_snapshot(&arrival,ss);emulator.load_state(arrival);
                std::vector<unsigned char> arrived(emulator.low_mem(),emulator.low_mem()+2048);
                const char* fb=std::getenv("SIM2ROM_FRESH_BYTES");const char* ab=std::getenv("SIM2ROM_ARRIVAL_BYTES");
                if(ab){emulator.load_state(rom.starts[scene]->state);diag_copy_ranges(emulator.low_mem(),arrived.data(),ab);}
                else if(fb)diag_copy_ranges(emulator.low_mem(),fresh.data(),fb);
                if(const char* pk=std::getenv("SIM2ROM_START_POKE")) {
                    const char* p=pk;
                    while(*p) {
                        char* end=nullptr;long a=std::strtol(p,&end,0);fpt_rom_require(end!=p&&*end=='='&&a>=0&&a<2048,"bad poke list");p=end+1;
                        long v=std::strtol(p,&end,0);fpt_rom_require(end!=p&&v>=0&&v<256,"bad poke list");p=end;
                        emulator.low_mem()[a]=(unsigned char)v;
                        if(*p==',')p++;else fpt_rom_require(!*p,"bad poke list");
                    }
                }
            }
            if(gen_eval) {   // the attempt starts from a state made by the game's own code
                fpt_rom_require(selected_stage>=0&&!std::getenv("SIM2ROM_START_STATE")&&scene<32,"SIM2ROM_GENERATE needs a level: start and no SIM2ROM_START_STATE");
                const Nes_State& groot=rom.starts[scene]->state;
                if(gen_stage!=(int)scene) {   // once per level: the random cycle, and the load that gives the manufactured start back
                    std::vector<unsigned char> fresh(emulator.low_mem(),emulator.low_mem()+2048);
                    gen_cycle.clear();unsigned char r[7],first[7];memcpy(r,fresh.data()+0x7a7,7);memcpy(first,r,7);
                    do{std::array<unsigned char,7> a;memcpy(a.data(),r,7);gen_cycle.push_back(a);gen_rng_step(r);}while(memcmp(r,first,7)&&gen_cycle.size()<200000);
                    fpt_rom_require(gen_cycle.size()<200000,"SIM2ROM_GENERATE: the random-number register does not cycle");
                    std::map<unsigned long long,int> where;for(size_t i=0;i<gen_cycle.size();i++)where[gen_rng_key(gen_cycle[i].data())]=(int)i;
                    int L=(int)gen_cycle.size();bool found=false;
                    for(int screen=1;screen>=0&&!found;screen--)for(int phase=0;phase<21&&!found;phase++) {
                        if(gen_move(emulator,groot,screen,phase,gen_cycle[0].data(),fresh[0x75d],0)<0)continue;
                        const unsigned char* m=emulator.low_mem();if(m[9]!=fresh[9]||m[0x77f]!=fresh[0x77f])continue;
                        auto ws=where.find(gen_rng_key(m+0x7a7));if(ws==where.end())continue;
                        int i=((0-ws->second)%L+L)%L;   // the manufactured start's own point is index 0
                        if(gen_move(emulator,groot,screen,phase,gen_cycle[i].data(),fresh[0x75d],0)<0)continue;
                        m=emulator.low_mem();bool same=true;for(int j=0;j<2048&&same;j++)if(!gen_ignored(j)&&m[j]!=fresh[j])same=false;
                        if(same){gen_screen=screen;gen_phase=phase;found=true;}
                    }
                    fpt_rom_require(found,"SIM2ROM_GENERATE: the game's own load does not give back this level's manufactured start");
                    gen_stage=(int)scene;
                }
                uint32_t gr=smb_seed(seed^0x47454e31u,(uint32_t)index+1);int screen=1,phase;
                if(!gen_screen&&((smb_random(&gr)>>16)&1)){screen=0;phase=gen_phase;}else phase=(int)(smb_random(&gr)%21);
                const auto& gp=gen_cycle[smb_random(&gr)%gen_cycle.size()];int flag=(int)((smb_random(&gr)>>16)&1);
                int form=std::getenv("SIM2ROM_START_POWER")?std::atoi(std::getenv("SIM2ROM_START_POWER")):0;
                fpt_rom_require(gen_move(emulator,groot,screen,phase,gp.data(),flag,form)>0,"SIM2ROM_GENERATE: the game's own load failed");
                gen_starts++;
            }
            if(save_arrivals&&index==first_episode){std::ofstream rf(out/"start.ram",std::ios::binary);rf.write((const char*)emulator.low_mem(),2048);}
            if(const char* sp=std::getenv("SIM2ROM_START_POWER")){int pw=std::atoi(sp);unsigned char* mm=emulator.low_mem();mm[0x756]=(unsigned char)pw;mm[0x754]=pw?0:1;}
            SmbLogic real=smb_import_logic(emulator),native=real;
            if(bank)smb_scene_reset(&native,&bank->entries[scene].scene);
            fpt_rom_require(fpt_rom_difference(native,real)<0,"ROM/native initial snapshots disagree");
            SmbEpisode a={},b={};a.start_world=b.start_world=real.ram[0x75f];a.start_level=b.start_level=real.ram[0x75c];
            SmbGameProgress ga={},gb={};ga.stage=real.ram[0x75f]*4+real.ram[0x75c];ga.mode=real.ram[0x770];ga.routine=real.ram[0xe];ga.lives=real.ram[0x75a];smb_game_track_progress(&real,&ga,&game_config);gb=ga;
            fpt_policy_reset(native_policy);fpt_policy_reset(rom_policy);
            FptObservationHistory nh={},rh={};
            int mem_stage=real.ram[0x75f]*4+real.ram[0x75c],mem_lives=real.ram[0x75a];bool mem_pending=false;
            int arr_stage=mem_stage;bool arr_pending=false;std::vector<int> poke_frames;
            int arv_stage=mem_stage,arv_lives=mem_lives,arv_pending=0,grid_origin=0;
            uint32_t ar=smb_seed(seed,index+1),br=ar;std::string failure;int bad_field=-1;
            int start_x=fpt_x(real.ram,0),max_x=start_x;
            bool touched_flag=false,touched_fpg=false,level_clear=false;
            std::vector<uint8_t> actions;
            auto after=[&](const SmbLogic& s,SmbEpisode* ep) {
                if(game)return smb_game_after_frame(&s,ep,ep==&a?&ga:&gb,&game_config);
                if(!clear)return smb_task_after_frame(&s,ep,&task);
                // A flag touch is not yet a completed level. Continue through
                // the ROM's finish sequence until its stage/world advances.
                ep->frames++;const auto* m=s.ram;
                if(m[0x75f]!=a.start_world||m[0x75c]!=a.start_level||m[0x770]==2)ep->status=SMB_EPISODE_SUCCESS;
                else if(m[0xe]==11||m[0x770]==3)ep->status=SMB_EPISODE_DEAD;
                else if(ep->frames>=horizon)ep->status=SMB_EPISODE_TIMEOUT;
                return ep->status==SMB_EPISODE_SUCCESS?1.0f:0.0f;
            };
            int na=0,ra=0;
            std::ofstream vid_f, aud_f;
            int vid_frames_written=0; long aud_samples_written=0;
            if(video_prefix) {
                vid_f.open(std::string(video_prefix)+".rgb", std::ios::binary | std::ios::trunc);
                aud_f.open(std::string(video_prefix)+".pcm", std::ios::binary | std::ios::trunc);
            }
            auto dump_frame = [&]() {
                if(!video_prefix) return;
                const auto& fr=emulator.frame();
                for(int y=0;y<240;y++) {
                    const unsigned char* row=fr.pixels+y*fr.pitch;
                    unsigned char* dst=rgb_frame.data()+y*256*3;
                    for(int x=0;x<256;x++) {
                        int col=fr.palette[row[x]]&(Nes_Emu::color_table_size-1);
                        const auto& c=Nes_Emu::nes_colors[col];
                        dst[3*x+0]=c.red; dst[3*x+1]=c.green; dst[3*x+2]=c.blue;
                    }
                }
                vid_f.write((const char*)rgb_frame.data(), (std::streamsize)rgb_frame.size());
                long ns=emulator.read_samples(pcm_buf, 8192);
                if(ns>0) {
                    aud_f.write((const char*)pcm_buf, ns*(std::streamsize)sizeof(short));
                    aud_samples_written+=ns;
                }
                vid_frames_written++;
            };
            for(int t=0;t<horizon;t++) {
                // Decision frames only (every frame_skip-th frame from the first): observe, advance the policy, choose.
                {   // an entry into normal play after a stage change (1) or a lost life (2)
                    int st=real.ram[0x75f]*4+real.ram[0x75c],lv=real.ram[0x75a];
                    if(st!=arv_stage)arv_pending=1;else if(lv<arv_lives&&lv!=255&&!arv_pending)arv_pending=2;
                    arv_stage=st;arv_lives=lv;
                    if(arv_pending&&real.ram[0x770]==1&&real.ram[0x772]==3&&real.ram[0xe]==8&&(real.ram[0x7f8]|real.ram[0x7f9]|real.ram[0x7fa])) {
                        arrivals<<index<<','<<t<<','<<st/4+1<<','<<st%4+1<<','<<lv<<','<<(int)real.ram[0x756]<<','<<((t-grid_origin)%game_config.frame_skip)
                            <<','<<(int)real.ram[9]<<','<<(int)real.ram[0x77f]<<','<<(arv_pending==1?"level":"life")<<'\n';
                        if(save_arrivals) {
                            Nes_State st;emulator.save_state(&st);
                            std::string base=(out/("arrive_"+std::to_string(index)+"_"+std::to_string(t))).string();
                            fpt_save_snapshot(st,base+".state");
                            std::ofstream rf(base+".ram",std::ios::binary);rf.write((const char*)emulator.low_mem(),2048);
                        }
                        if(arrive_fc&&st<32) {
                            emulator.low_mem()[9]=fresh_fc[st];native.ram[9]=fresh_fc[st];real=smb_import_logic(emulator);fc_pokes++;
                        }
                        if(reset_at_arrival){fpt_policy_reset(native_policy);fpt_policy_reset(rom_policy);nh={};rh={};arrival_resets++;}
                        if(realign){grid_origin=t;realigns++;}
                        arv_pending=0;
                    }
                }
                if((t-grid_origin)%game_config.frame_skip==0) {
                    if(arrive_power>=0) {   // diagnosis: the player's state is set at each level arrival
                        int st=real.ram[0x75f]*4+real.ram[0x75c];
                        if(st!=arr_stage)arr_pending=true;
                        arr_stage=st;
                        if(arr_pending&&real.ram[0xe]==8&&real.ram[0x770]==1) {
                            unsigned char* mm=emulator.low_mem();mm[0x756]=(unsigned char)arrive_power;mm[0x754]=arrive_power?0:1;
                            native.ram[0x756]=(uint8_t)arrive_power;native.ram[0x754]=arrive_power?0:1;
                            real=smb_import_logic(emulator);arr_pending=false;arrive_pokes++;poke_frames.push_back(t);
                        }
                    }
                    if(reset_memory) {   // each level and each life starts with an empty memory, as every practice episode does
                        int st=real.ram[0x75f]*4+real.ram[0x75c],lv=real.ram[0x75a];
                        if(st!=mem_stage||(lv<mem_lives&&lv!=255))mem_pending=true;
                        mem_stage=st;mem_lives=lv;
                        if(mem_pending&&real.ram[0xe]==8&&real.ram[0x770]==1){fpt_policy_reset(native_policy);fpt_policy_reset(rom_policy);nh={};rh={};mem_pending=false;memory_resets++;}
                    }
                    nh.span=rh.span=obs_velocity_eval?game_config.frame_skip:0;
                    float no[FPT_OBS],ro[FPT_OBS];fpt_observe(&native,world,&nh,no);fpt_observe(&real,world,&rh,ro);
                    if(obs_parity>=0) {   // diagnosis: what the policy is shown in the frame counter's lowest bit
                        int st8=real.ram[0x75f]*4+real.ram[0x75c];float v=obs_parity==2?(float)(st8<32?fresh_fc[st8]&1:0):(float)obs_parity;
                        no[44]=ro[44]=v;
                    }
                    if(obs_stats&&real.ram[0x770]==1&&real.ram[0xe]==8) {
                        int st9=real.ram[0x75f]*4+real.ram[0x75c];
                        if(st9<32) {
                            pn[st9]++;for(int f=0;f<64;f++)pstat[(size_t)st9*64+f].add(ro[f]);
                            for(int k=0;k<FPT_ENTITY_COUNT;k++) {
                                const float* in=ro+FPT_ENTITY_OFFSET+k*FPT_ENTITY_FEATURES;int ty=(int)in[0];
                                if(ty>0&&ty<FPT_ENTITY_TYPES){en[ty]++;for(int f=1;f<FPT_ENTITY_FEATURES;f++)estat[(size_t)ty*FPT_ENTITY_FEATURES+f].add(in[f]);}
                            }
                        }
                    }
                    if(obs_hide_eval){no[44]=ro[44]=0;no[45]=ro[45]=0;}
                    if(obs_strict_eval){fpt_observe_strict(no);fpt_observe_strict(ro);}
                    if(obs_more_eval){no[34]=native.ram[0x750]*(1.0f/256);no[35]=native.ram[0x6d6]*(1.0f/8);no[44]=(native.ram[0x7f8]*100+native.ram[0x7f9]*10+native.ram[0x7fa])*(1.0f/400);no[45]=native.ram[0x41c]*(1.0f/256);ro[34]=real.ram[0x750]*(1.0f/256);ro[35]=real.ram[0x6d6]*(1.0f/8);ro[44]=(real.ram[0x7f8]*100+real.ram[0x7f9]*10+real.ram[0x7fa])*(1.0f/400);ro[45]=real.ram[0x41c]*(1.0f/256);}
                    if(memcmp(no,ro,sizeof(no))){failure="observation";break;}
                    const float* nl=fpt_policy_logits(native_policy,no);const float* rl=fpt_policy_logits(rom_policy,ro);
                    if(memcmp(nl,rl,65*sizeof(float))){failure="policy_logits";break;}
                    na=choose(nl,&ar,deterministic);ra=choose(rl,&br,deterministic);
                    if(na!=ra){failure="policy_action";break;}
                }
                if(!(t%16))traces<<index<<','<<t<<','<<fpt_x(real.ram,0)<<','<<fpt_y(real.ram,0)<<','
                    <<fpt_signed(real.ram[0x57])<<','<<fpt_signed(real.ram[0x9f])<<','<<(int)real.ram[0x75f]+1<<','
                    <<(int)real.ram[0x75c]+1<<','<<(int)real.ram[0x74e]<<','<<(int)real.ram[0xe]<<','<<ra<<','<<(int)real.ram[0x756]<<','<<(int)real.ram[0x75a]<<'\n';
                SmbLogic native_before=native,rom_before=real;
                actions.push_back((uint8_t)smb_action_buttons(ra));
                fpt_rom_require(!smb_native_frame(&native,world,smb_action_buttons(na)),"native simulation fault");
                if(video_prefix) { retro_check(emulator.emulate_frame(smb_action_buttons(ra),0)); dump_frame(); }
                else { retro_check(emulator.emulate_skip_frame_fast(smb_action_buttons(ra),0)); }
                real=smb_import_logic(emulator);total_frames++;
                bad_field=fpt_rom_difference(native,real);if(bad_field>=0){
                    failure="native_state";
                    // One-frame fixtures and a compact action sequence, never a
                    // full RAM dump of every episode. Both imports distinguish
                    // accumulated hidden-state drift from a one-frame defect.
                    std::ofstream clips(out/"failure.clips.bin",std::ios::binary);
                    SmbTraceHeader h={SMB_TRACE_MAGIC,SMB_TRACE_VERSION,sizeof(SmbScene),sizeof(SmbTraceCase),sizeof(SmbTraceFrame),2,2,1,0x6e01246e5d215cb3ull};
                    clips.write((const char*)&h,sizeof(h));clips.write((const char*)world,SMB_PRG);
                    for(const auto* before:{&native_before,&rom_before}) {
                        SmbTraceCase c={};c.scene.initial=*before;c.frames=1;c.stage=ga.stage;c.source_frame=t;c.seed=seed;
                        auto f=fpt_rom_record(real,smb_action_buttons(ra));
                        clips.write((const char*)&c,sizeof(c));clips.write((const char*)&f,sizeof(f));
                    }
                    clips.close();fpt_rom_require(bool(clips),"cannot write mismatch fixture");
                    std::ofstream input(out/"failure.actions",std::ios::binary);
                    input.write((const char*)actions.data(),actions.size());input.close();
                    fpt_rom_require(bool(input),"cannot write mismatch actions");
                    std::ofstream detail(out/"failure.json");
                    detail<<"{\"episode\":"<<index<<",\"frame\":"<<t<<",\"field\":"<<bad_field;
                    auto registers=[&](const char* name,const SmbLogic& s) {
                        detail<<",\""<<name<<"\":{\"pc\":"<<s.pc<<",\"a\":"<<(int)s.a<<",\"x\":"<<(int)s.x
                            <<",\"y\":"<<(int)s.y<<",\"p\":"<<(int)(s.p&207)<<",\"sp\":"<<(int)s.sp
                            <<",\"timestamp\":"<<s.timing.timestamp<<",\"video_frame\":"<<s.timing.video_frame<<"}";
                    };
                    registers("native_before",native_before);registers("rom_before",rom_before);
                    registers("native",native);registers("rom",real);detail<<"}\n";
                    detail.close();fpt_rom_require(bool(detail),"cannot write mismatch diagnostics");
                    break;
                }
                const auto* m=real.ram;
                touched_flag|=m[0xe]==4||m[0xe]==5;
                touched_fpg|=m[0xe]==5&&m[0x70f]>=162&&m[0xd4]==48;
                level_clear|=(m[0x75f]<8&&(m[0x75f]!=a.start_world||m[0x75c]!=a.start_level))||m[0x770]==2;   // a world that does not exist is no clear
                if(m[0x75f]==a.start_world&&m[0x75c]==a.start_level&&m[0x74e]==1)max_x=std::max(max_x,fpt_x(m,0));
                float nr=after(native,&a),rr=after(real,&b);
                if(nr!=rr||a.status!=b.status){failure="outcome";break;}
                if(a.status) {
                    if(video_prefix && extra_frames>0 && b.status==SMB_EPISODE_SUCCESS) {
                        for(int ef=0; ef<extra_frames; ef++) {
                            int t_ext=t+1+ef;
                            if((t_ext-grid_origin)%game_config.frame_skip==0) {
                                rh.span=obs_velocity_eval?game_config.frame_skip:0;
                                float ro[FPT_OBS]; fpt_observe(&real,world,&rh,ro);
                                if(obs_hide_eval){ro[44]=0;ro[45]=0;}
                                if(obs_strict_eval){fpt_observe_strict(ro);}
                                const float* rl=fpt_policy_logits(rom_policy,ro);
                                ra=choose(rl,&br,deterministic);
                            }
                            retro_check(emulator.emulate_frame(smb_action_buttons(ra),0));
                            dump_frame();
                            real=smb_import_logic(emulator);
                        }
                    }
                    break;
                }
            }
            if(save_actions) {
                std::ofstream af(out/("actions_"+std::to_string(index)+".bin"),std::ios::binary);af.write((const char*)actions.data(),(std::streamsize)actions.size());
                std::ofstream pf(out/("pokes_"+std::to_string(index)+".txt"));for(int f:poke_frames)pf<<f<<'\n';
            }
            episodes_run++;completed+=failure.empty()&&a.status!=SMB_EPISODE_ACTIVE&&b.status!=SMB_EPISODE_ACTIVE;
            mismatches+=!failure.empty();wins_native+=a.status==SMB_EPISODE_SUCCESS;wins_rom+=b.status==SMB_EPISODE_SUCCESS;
            normal+=b.status==SMB_EPISODE_NORMAL_FLAG;deaths+=b.status==SMB_EPISODE_DEAD;timeouts+=b.status==SMB_EPISODE_TIMEOUT;
            if(b.status==SMB_EPISODE_SUCCESS)successful_frames+=b.frames;
            flag_contacts+=touched_flag;fpg_contacts+=touched_fpg;cleared_levels+=game?gb.clears:level_clear;furthest_x=std::max(furthest_x,max_x);
            if(game) {
                total_progress+=gb.progress_pixels;total_checkpoints+=gb.checkpoints;
                total_life_losses+=gb.deaths;clear_episodes+=gb.clears>0;
                total_level_exits+=gb.level_exits;total_flag_contacts+=gb.flag_contacts;
                progress_fraction+=std::min(1.0,(double)gb.progress_pixels/3400.0);
            }
            cases<<"{\"episode\":"<<index<<",\"scene\":"<<scene<<",\"frames\":"<<b.frames<<",\"native_status\":"<<a.status
                <<",\"start_world\":"<<a.start_world+1<<",\"start_level\":"<<a.start_level+1
                <<",\"rom_status\":"<<b.status<<",\"failure\":\""<<failure<<"\",\"field\":"<<bad_field
                <<",\"start_x\":"<<start_x<<",\"max_overworld_x\":"<<max_x<<",\"final_x\":"<<fpt_x(real.ram,0)
                <<",\"touched_flag\":"<<(touched_flag?"true":"false")<<",\"fpg\":"<<(touched_fpg?"true":"false")
                <<",\"level_clear\":"<<(level_clear?"true":"false")
                <<",\"progress_pixels\":"<<gb.progress_pixels<<",\"checkpoints\":"<<gb.checkpoints
                <<",\"life_losses\":"<<gb.deaths<<",\"clears\":"<<gb.clears
                <<",\"level_exits\":"<<gb.level_exits<<",\"flag_contacts\":"<<gb.flag_contacts
                <<",\"end_world\":"<<(int)real.ram[0x75f]+1<<",\"end_level\":"<<(int)real.ram[0x75c]+1
                <<",\"vid_frames\":"<<vid_frames_written<<",\"aud_samples\":"<<aud_samples_written
                <<",\"episode_return\":"<<b.episode_return<<"}\n";
            if(!failure.empty())break;
            bool got_win=(b.status==SMB_EPISODE_SUCCESS)&&(!want_end_world||((int)real.ram[0x75f]+1==want_end_world));
            if(video_prefix && stop_on_win && got_win) {
                fprintf(stderr,"[sim2rom_video] CAPTURED WIN ep=%d frames=%d (+%d extra = %d vid_frames, %ld aud_samples) end=%d-%d\n",
                        index, b.frames, extra_frames, vid_frames_written, aud_samples_written, (int)real.ram[0x75f]+1, (int)real.ram[0x75c]+1);
                break;
            }
        }
        cases.close();fpt_rom_require(bool(cases),"cannot write transfer episodes");
        traces.close();fpt_rom_require(bool(traces),"cannot write transfer trajectories");
        bool complete=completed==(unsigned)episodes,passed=!mismatches&&complete;
        std::ofstream report(out/"summary.json");
        report<<std::setprecision(12);
        report<<"{\"schema\":3,\"scope\":\""<<(all_stages?"natural_all_32_stages":selected_stage>=0?"natural_single_stage":new_game?"natural_1_1_new_game":"natural_1_1_starts")
            <<"\",\"objective\":\""<<(game?"full_game":clear?"level_transition":"fpg")<<"\",\"reference_frames\":"<<reference_frames
            <<",\"starting_stage\":"<<(selected_stage>=0?selected_stage:new_game&&!all_stages?0:-1)
            <<",\"eligible_starts\":"<<eligible.size()<<",\"episodes_requested\":"<<episodes
            <<",\"first_episode\":"<<first_episode
            <<",\"episodes_run\":"<<episodes_run<<",\"episodes_completed\":"<<completed<<",\"seed\":"<<seed
            <<",\"max_frames\":"<<horizon<<",\"checkpoint_fnv64\":\""<<fpg_time_file_hash(argv[1])
            <<"\",\"config_fnv64\":\""<<fpg_time_file_hash(argv[2])<<"\",\"bank_payload_fnv64\":\""<<(bank?bank->header.payload_hash:0)<<"\""
            <<",\"deterministic\":"<<deterministic<<",\"policy_inference\":\"shared FP32 CPU implementation with independent recurrent states\""
            <<",\"frames\":"<<total_frames<<",\"native_successes\":"<<wins_native<<",\"rom_successes\":"<<wins_rom
            <<",\"normal_flags\":"<<normal<<",\"deaths\":"<<deaths<<",\"timeouts\":"<<timeouts
            <<",\"flag_contacts\":"<<flag_contacts<<",\"fpg_contacts\":"<<fpg_contacts<<",\"level_clears\":"<<cleared_levels
            <<",\"furthest_overworld_x\":"<<furthest_x
            <<",\"game_clear_episodes\":"<<clear_episodes<<",\"game_life_losses\":"<<total_life_losses
            <<",\"game_level_exits\":"<<total_level_exits<<",\"game_flag_contacts\":"<<total_flag_contacts
            <<",\"reward_on_exit\":"<<game_config.reward_on_exit
            <<",\"game_progress_pixels\":"<<total_progress<<",\"game_checkpoints\":"<<total_checkpoints
            <<",\"mean_progress_pixels\":"<<(episodes_run?(double)total_progress/episodes_run:0)
            <<",\"mean_progress_fraction\":"<<(episodes_run?progress_fraction/episodes_run:0)
            <<",\"mean_success_frames\":"<<(wins_rom?(double)successful_frames/wins_rom:0)<<",\"mismatches\":"<<mismatches
            <<",\"ram_writes_after_reset\":0,\"all_episodes_run_to_terminal\":"<<(complete?"true":"false")
            <<",\"passed\":"<<(passed?"true":"false")<<"}\n";
        report.close();fpt_rom_require(bool(report),"cannot write transfer summary");
        if(arrive_fc)fprintf(stderr,"[sim2rom_diag] SIM2ROM_ARRIVE_FC: the frame counter was set at %lu entries (fresh values 1-1 %d, 1-2 %d, 1-3 %d, 4-3 %d)\n",fc_pokes,fresh_fc[0],fresh_fc[1],fresh_fc[2],fresh_fc[14]);
        if(obs_stats) {
            std::ofstream js(out/"obs_stats.json");js<<std::setprecision(9)<<"{\"player\":{";bool fs=true;
            for(int st=0;st<32;st++)if(pn[st]) {
                js<<(fs?"":",")<<"\""<<st/4+1<<"-"<<st%4+1<<"\":{\"n\":"<<pn[st]<<",\"f\":[";fs=false;
                for(int f=0;f<64;f++){if(f)js<<",";pstat[(size_t)st*64+f].write(js);}
                js<<"]}";
            }
            js<<"},\"entity\":{";fs=true;
            for(int ty=1;ty<FPT_ENTITY_TYPES;ty++)if(en[ty]) {
                js<<(fs?"":",")<<"\""<<ty<<"\":{\"n\":"<<en[ty]<<",\"f\":[";fs=false;
                for(int f=0;f<FPT_ENTITY_FEATURES;f++){if(f)js<<",";estat[(size_t)ty*FPT_ENTITY_FEATURES+f].write(js);}
                js<<"]}";
            }
            js<<"}}\n";
        }
        if(reset_at_arrival)fprintf(stderr,"[sim2rom_diag] SIM2ROM_RESET_AT_ARRIVAL: memory cleared at %lu entries\n",arrival_resets);
        if(realign)fprintf(stderr,"[sim2rom_diag] SIM2ROM_REALIGN: the decision grid restarted at %lu entries\n",realigns);
        if(arrive_power>=0)fprintf(stderr,"[sim2rom_diag] SIM2ROM_ARRIVE_POWER=%d: set at %lu level arrivals\n",arrive_power,arrive_pokes);
        if(reset_memory)fprintf(stderr,"[sim2rom] SIM2ROM_RESET_MEMORY: memory cleared %lu times\n",memory_resets);
        printf("episodes=%d frames=%llu sim_successes=%u rom_successes=%u normal_flags=%u deaths=%u timeouts=%u mismatches=%u\n",
            episodes,(unsigned long long)total_frames,wins_native,wins_rom,normal,deaths,timeouts,mismatches);
        fpt_policy_free(native_policy);fpt_policy_free(rom_policy);puf_ini_free(&ini);return passed?0:1;
    }catch(const std::exception& e){fprintf(stderr,"sim2rom: %s\n",e.what());return 1;}
}
