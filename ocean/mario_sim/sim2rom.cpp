// Frozen policy, independent recurrent states, matched naturally reached resets.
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
int main(int argc,char** argv) {
    try {
        if(argc<4||argc>11)throw std::runtime_error("usage: sim2rom MODEL CONFIG OUTPUT [EPISODES=64] [SEED=137] [DETERMINISTIC=0] [BANK_DIRECTORY|new-game|all-stages|level:W-L] [REFERENCE_FRAMES=0] [OBJECTIVE=fpg|clear|game] [FIRST_EPISODE=0]");
        int episodes=argc>4?std::stoi(argv[4]):64;uint32_t seed=argc>5?(uint32_t)std::stoul(argv[5]):137;
        int deterministic=argc>6?std::stoi(argv[6]):0;std::filesystem::path root=argc>7?argv[7]:"build/mario_sim/fpg/pipe",out=argv[3];
        int reference_frames=argc>8?std::stoi(argv[8]):0;
        const bool reset_memory=std::getenv("SIM2ROM_RESET_MEMORY")!=nullptr;unsigned long memory_resets=0;
        const int obs_hide_eval=std::getenv("SIM2ROM_OBS_HIDE")?std::atoi(std::getenv("SIM2ROM_OBS_HIDE")):0;
        const int obs_more_eval=std::getenv("SIM2ROM_OBS_MORE")?std::atoi(std::getenv("SIM2ROM_OBS_MORE")):0;
        const int obs_strict_eval=std::getenv("SIM2ROM_OBS_STRICT")?std::atoi(std::getenv("SIM2ROM_OBS_STRICT")):0;
        if(obs_strict_eval&&obs_more_eval)throw std::runtime_error("SIM2ROM_OBS_STRICT hides inputs that SIM2ROM_OBS_MORE shows; set one");
        for(const char* k:{"SIM2ROM_OBS_HIDE","SIM2ROM_OBS_VELOCITY","SIM2ROM_OBS_STRICT"}){const char* v=std::getenv(k);if(!v||(std::string(v)!="0"&&std::string(v)!="1"))throw std::runtime_error(std::string(k)+" must be set to 0 or 1: SIM2ROM_OBS_HIDE, SIM2ROM_OBS_VELOCITY and SIM2ROM_OBS_STRICT must each match the trained run's game.obs_hide, game.obs_velocity and game.obs_strict, so the policy sees what it saw in training");}
        const int obs_velocity_eval=std::getenv("SIM2ROM_OBS_VELOCITY")?std::atoi(std::getenv("SIM2ROM_OBS_VELOCITY")):0;
        int first_episode=argc>10?std::stoi(argv[10]):0;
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
        std::filesystem::create_directories(out);std::ofstream cases(out/"episodes.jsonl");
        std::ofstream traces(out/"trajectories.csv");
        traces<<"episode,frame,x,y,vx,vy,world,level,area,routine,action\n";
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
            SmbLogic real=smb_import_logic(emulator),native=real;
            if(bank)smb_scene_reset(&native,&bank->entries[scene].scene);
            fpt_rom_require(fpt_rom_difference(native,real)<0,"ROM/native initial snapshots disagree");
            SmbEpisode a={},b={};a.start_world=b.start_world=real.ram[0x75f];a.start_level=b.start_level=real.ram[0x75c];
            SmbGameProgress ga={},gb={};ga.stage=real.ram[0x75f]*4+real.ram[0x75c];ga.mode=real.ram[0x770];ga.routine=real.ram[0xe];ga.lives=real.ram[0x75a];smb_game_track_progress(&real,&ga,&game_config);gb=ga;
            fpt_policy_reset(native_policy);fpt_policy_reset(rom_policy);
            FptObservationHistory nh={},rh={};
            int mem_stage=real.ram[0x75f]*4+real.ram[0x75c],mem_lives=real.ram[0x75a];bool mem_pending=false;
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
            for(int t=0;t<horizon;t++) {
                // Decision frames only (every frame_skip-th frame from the first): observe, advance the policy, choose.
                if(t%game_config.frame_skip==0) {
                    if(reset_memory) {   // each level and each life starts with an empty memory, as every practice episode does
                        int st=real.ram[0x75f]*4+real.ram[0x75c],lv=real.ram[0x75a];
                        if(st!=mem_stage||(lv<mem_lives&&lv!=255))mem_pending=true;
                        mem_stage=st;mem_lives=lv;
                        if(mem_pending&&real.ram[0xe]==8&&real.ram[0x770]==1){fpt_policy_reset(native_policy);fpt_policy_reset(rom_policy);nh={};rh={};mem_pending=false;memory_resets++;}
                    }
                    nh.span=rh.span=obs_velocity_eval?game_config.frame_skip:0;
                    float no[FPT_OBS],ro[FPT_OBS];fpt_observe(&native,world,&nh,no);fpt_observe(&real,world,&rh,ro);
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
                    <<(int)real.ram[0x75c]+1<<','<<(int)real.ram[0x74e]<<','<<(int)real.ram[0xe]<<','<<ra<<'\n';
                SmbLogic native_before=native,rom_before=real;
                actions.push_back((uint8_t)smb_action_buttons(ra));
                fpt_rom_require(!smb_native_frame(&native,world,smb_action_buttons(na)),"native simulation fault");
                retro_check(emulator.emulate_skip_frame_fast(smb_action_buttons(ra),0));real=smb_import_logic(emulator);total_frames++;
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
                if(a.status)break;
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
                <<",\"episode_return\":"<<b.episode_return<<"}\n";
            if(!failure.empty())break;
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
        if(reset_memory)fprintf(stderr,"[sim2rom] SIM2ROM_RESET_MEMORY: memory cleared %lu times\n",memory_resets);
        printf("episodes=%d frames=%llu sim_successes=%u rom_successes=%u normal_flags=%u deaths=%u timeouts=%u mismatches=%u\n",
            episodes,(unsigned long long)total_frames,wins_native,wins_rom,normal,deaths,timeouts,mismatches);
        fpt_policy_free(native_policy);fpt_policy_free(rom_policy);puf_ini_free(&ini);return passed?0:1;
    }catch(const std::exception& e){fprintf(stderr,"sim2rom: %s\n",e.what());return 1;}
}
