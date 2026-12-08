// Start-state pool and frame skip on the CPU path (headless), reports/mario_sim/pool_20261119/SPEC.md part E:
// groups (section groups with dense entries plus 32 level starts), level-start resets, one attempt per episode,
// value-error scoring through fpt_cpu_step_values, the PLR refresh, metrics, frame skip, and the configuration
// rules; block 8 checks the archive (ARCHIVE_SPEC.md), block 9 the adaptive cells (ADAPTIVE_SPEC.md), block 10 the
// critic split rule and pool_archive_max_cells (CRITIC_SPLIT_SPEC.md), block 11 slot reuse (REUSE_SPEC.md). The shared arithmetic (teacher_gae_abs_sum, teacher_plr_priorities) is checked by
// ocean/retro/tests/test_teacher.cpp; this test checks how mario_sim feeds and uses it.
#define SMB_HEADLESS
#include "mario_sim.h"
#include "test_common.h"
#include <iterator>
#include <limits>
#include <set>
#include <tuple>

static const char* pool_bank_v4="build/mario_sim/practice_v4/bank.bin";
static const char* pool_bank_v3="build/mario_sim/practice_v3/bank.bin";
enum {POOL_ACTORS=4};
static Ini pool_ini(const char* mode,int pool,int frame_skip,const char* bank) {
    Ini ini={};puf_ini_load_file(&ini,"config/mario_sim.ini");
    dict_set(puf_ini_section(&ini,"vec",0),"total_agents",POOL_ACTORS);
    dict_set_str(puf_ini_section(&ini,"env",0),"mode",mode);
    auto* game=puf_ini_section(&ini,"game",0);
    dict_set_str(game,"practice_bank",bank);dict_set(game,"practice_teacher",1);
    dict_set(game,"pool",pool);dict_set(game,"frame_skip",frame_skip);
    // The scripted checks below are written for the plain |A| score and stage-change clears; test 4b turns the
    // relative score on, and the flag-clear switch is checked in test 7.
    dict_set(game,"pool_relative",0);dict_set(game,"pool_flag_clear",0);
    dict_set(game,"max_frames",100000);dict_set(game,"practice_max_frames",6000);
    return ini;
}
struct PoolEnvs {
    Env env[POOL_ACTORS]={};float obs[POOL_ACTORS][FPT_OBS],actions[POOL_ACTORS]={},rewards[POOL_ACTORS]={},terminals[POOL_ACTORS]={};
    float values[POOL_ACTORS]={};
    void open(Ini* ini) {
        fpt_configure(ini,"train",nullptr);
        for(int i=0;i<POOL_ACTORS;i++) {
            env[i].rng=i;env[i].agents[0].observations=obs[i];env[i].agents[0].actions=&actions[i];
            env[i].agents[0].rewards=&rewards[i];env[i].agents[0].terminals=&terminals[i];
            puf_init(&env[i],puf_ini_section(ini,"env",0));puf_reset(&env[i]);
        }
    }
    // One rollout step as vec_rollout does it: values for this step's observations, the steps, then the cadence.
    void step(float value) {
        for(auto& v:values)v=value;
        fpt_cpu_step_values(env,POOL_ACTORS,values,rewards);
        for(auto& e:env)puf_step(&e);
        fpt_cpu_post_step(env,POOL_ACTORS);
    }
    void close(){for(auto& e:env)puf_close(&e);}
};
// Pool mode's group key: (stage<<16 | area data pointer)<<16 | max(0, signed x) / width, for every entry.
static uint64_t pool_entry_key(const SmbBankEntry& e,int width) {
    const auto* m=e.scene.initial.ram;
    uint32_t area=((m[0x75f]*4u+m[0x75c])<<16)|(m[0xe7]+256u*m[0xe8]);
    return ((uint64_t)area<<16)|(uint64_t)(std::max(0,smb_game_x(m))/width);
}
static void pool_after(Env& e) {
    smb_after_frame(&e,e.state,&fpt_host->task,&fpt_host->time,&fpt_host->curriculum,fpt_host->table.data(),
        &fpt_host->game,&fpt_host->practice,&fpt_host->teacher.device);
}
// All sampling mass on group `target` (the device reads t.cdf in place; a refresh rebuilds it).
static void pool_force(size_t target) {
    auto& t=fpt_host->teacher;for(size_t g=0;g<t.cdf.size();g++)t.cdf[g]=g<target?0.0f:1.0f;
}
static void pool_clear_scoring(Env& e){e.pool_has_value=e.pool_have_prev=e.pool_n=0;}
static bool pool_same(const SmbLogic& a,const SmbLogic& b) {
    return !memcmp(a.ram,b.ram,SMB_RAM)&&a.pc==b.pc&&a.a==b.a&&a.x==b.x&&a.y==b.y&&a.p==b.p&&a.sp==b.sp&&!memcmp(a.joy,b.joy,2)
        &&!memcmp(a.joy_shift,b.joy_shift,2)&&a.strobe==b.strobe&&a.instructions==b.instructions&&a.fault==b.fault
        &&!memcmp(&a.timing,&b.timing,sizeof(SmbClock));
}
static void pool_reset_host(){fpt_host.reset();fpt_references=0;fpt_cpu_envs.clear();}
static bool bitwise_same(float a,float b){return !memcmp(&a,&b,sizeof(a));}

int main() {
    try {
        const char* bank_path=std::filesystem::exists(pool_bank_v4)?pool_bank_v4:pool_bank_v3;
        Ini ini=pool_ini("game",1,1,bank_path);PoolEnvs envs;envs.open(&ini);
        auto& h=*fpt_host;auto& t=h.teacher;const size_t G=t.groups.size(),S=t.regular;const int width=t.group_width;
        uint32_t* selected=t.counters.data();uint32_t* attempts=selected+G;uint32_t* wins=selected+2*G;(void)selected;

        // 1. Every actor practises; groups = section groups + 32 level starts; every practice entry (dense included)
        //    in exactly one section group; each start group holds one copy of its stage's game root.
        fpt_check(t.enabled&&t.pool==1&&t.device.pool==1&&t.device.pool_start==(int)S&&t.pool_start_first==S&&G==S+32,"pool groups not configured");
        fpt_check(h.practice.fraction==1&&smb_fpg_fraction==0,"pool did not force practice_fraction = 1");
        for(const auto& e:envs.env)fpt_check(e.is_practice&&!e.is_fpg,"an actor is not a practice actor");
        fpt_check(t.pool_gamma==puf_ini_get(&ini,"train","gamma")&&t.pool_lambda==puf_ini_get(&ini,"train","gae_lambda"),"pool gamma/lambda not read from [train]");
        fpt_check(t.pool_rank_power==1&&fabs(t.pool_staleness-0.3)<1e-12,"pool sampling parameters not read");
        SmbBank bank(bank_path);std::set<uint64_t> keys;size_t dense=0;
        for(const auto& e:bank.entries){keys.insert(pool_entry_key(e,width));dense+=(e.flags&SMB_BANK_DENSE)!=0;}
        fpt_check(S==keys.size()&&t.offsets.size()==G+1&&t.offsets[S]-t.offsets[0]==bank.entries.size(),"section groups differ from the bank's keys");
        std::multiset<uint32_t> bank_ids,group_ids;for(const auto& e:bank.entries)bank_ids.insert(e.source_id);
        for(size_t g=0;g<S;g++) {
            const auto& x=t.groups[g];
            fpt_check(t.offsets[g]<t.offsets[g+1]&&(g==0||t.groups[g-1].key<x.key)&&x.eligible==1&&x.reserved==0
                &&x.area==(uint32_t)(x.key>>16)&&x.section==(int)(x.key&0xffff)&&x.level==(int)(x.area>>16),"section group identity wrong");
            for(uint32_t k=t.offsets[g];k<t.offsets[g+1];k++) {
                const auto& e=h.runtime_bank[k];
                fpt_check(pool_entry_key(e,width)==x.key&&(int)e.stage==x.level,"entry in the wrong section group");group_ids.insert(e.source_id);
            }
        }
        fpt_check(group_ids==bank_ids,"practice entries (dense included) not each in exactly one section group");
        for(int s=0;s<32;s++) {
            size_t g=S+s;const auto& x=t.groups[g];
            fpt_check(x.key==((3ull<<62)|(uint64_t)s)&&x.area==((uint32_t)s<<16)&&x.level==s&&x.section==0&&x.eligible==1&&x.reserved==2
                &&t.offsets[g+1]-t.offsets[g]==1,"start group identity wrong");
            const auto& e=h.runtime_bank[t.offsets[g]];const auto& root=h.runtime_bank[h.game.roots[s]];
            fpt_check((int)e.stage==s&&e.stage==root.stage&&e.source_frame==root.source_frame&&e.flags==root.flags,"start group entry is not its stage's root");
            fpt_same_state(e.scene.initial,root.scene.initial);
        }
        for(uint8_t d:t.dense)fpt_check(!d,"pool mode built dense groups");
        fpt_check(t.cdf.size()==G&&t.cdf.back()==1.0f,"initial CDF does not end at 1");
        for(const auto& x:t.groups)fpt_check(fabs(x.prob-1.0/G)<1e-12,"first pool distribution is not uniform");
        printf("groups: %zu = %zu sections (%zu entries, %zu dense) + 32 starts; every actor practises\n",G,S,bank.entries.size(),dense);

        // 2. A start-group episode begins exactly as smb_game_reset begins that stage with the same rng.
        auto& p=envs.env[0];std::vector<float> real_cdf=t.cdf;
        for(int s:{0,5,15,31}) {
            pool_force(S+s);uint32_t rng=p.episode.rng;puf_reset(&p);
            fpt_check(p.teacher_group==(int)(S+s)&&p.episode.scene==t.offsets[S+s]&&p.teacher_pending==1&&p.practice.stage==s,"forced start group not chosen");
            SmbEpisode e={};e.rng=rng;smb_random(&e.rng);smb_random(&e.rng);   // smb_teacher_choose's two draws
            SmbGameConfig c=h.game;c.fixed_stage=s;SmbLogic reference;SmbGameProgress q={};
            fpt_check(!smb_game_reset(&reference,&e,&q,&c,h.runtime_bank.data()),"reference reset fault");
            fpt_same_state(*p.state,reference);
            fpt_check(e.rng==p.episode.rng&&e.world==p.episode.world&&e.frames==p.episode.frames&&e.status==p.episode.status
                &&e.start_world==p.episode.start_world&&e.start_level==p.episode.start_level&&e.episode_return==p.episode.episode_return,"start episode differs from smb_game_reset");
            fpt_check(!memcmp(&q,&p.game,sizeof(q)),"start progress differs from smb_game_reset");
        }
        // A section group still loads its state without the generator.
        pool_force(0);puf_reset(&p);
        fpt_check(p.teacher_group==0&&!memcmp(p.state->ram,h.runtime_bank[p.episode.scene].scene.initial.ram,SMB_RAM),"section group reset changed");
        t.cdf=real_cdf;
        printf("resets: start groups match smb_game_reset (state, episode, progress, rng)\n");

        // 3. Attempts: one per finished episode, a win only for a level exit.
        {
            pool_force(0);puf_reset(&p);int g=p.teacher_group;uint32_t a=attempts[g],w=wins[g];
            pool_after(p);fpt_check(attempts[g]==a&&p.teacher_pending&&p.episode.status==SMB_EPISODE_ACTIVE,"an undecided frame recorded an attempt");
            p.episode.status=SMB_EPISODE_SUCCESS;pool_after(p);
            fpt_check(attempts[g]==a+1&&wins[g]==w+1&&!p.teacher_pending,"a level exit did not record one win");
            Log saved=p.log;pool_after(p);p.log=saved;fpt_check(attempts[g]==a+1&&wins[g]==w+1,"an attempt was recorded twice");
            puf_reset(&p);g=p.teacher_group;a=attempts[g];w=wins[g];p.state->ram[0xe]=11;pool_after(p);
            fpt_check(p.episode.status==SMB_EPISODE_DEAD&&attempts[g]==a+1&&wins[g]==w,"a death did not record one loss");
            puf_reset(&p);g=p.teacher_group;a=attempts[g];w=wins[g];p.teacher_frames=1000000;p.teacher_x0=-100000;pool_after(p);
            fpt_check(attempts[g]==a&&wins[g]==w&&p.teacher_pending,"the distance or attempt-frame rule ran in pool mode");
            t.cdf=real_cdf;puf_reset(&p);
        }
        // Random play with a constant value: the counters agree with the episode log; refreshes run on cadence.
        for(auto& e:envs.env){puf_reset(&e);pool_clear_scoring(e);}
        h.practice.max_frames=400;uint32_t lcg=12345;uint64_t refreshes=t.refreshes;
        for(int step=0;step<4000;step++) {
            for(auto& a:envs.actions){lcg=lcg*1664525u+1013904223u;a=(float)((lcg>>8)%64);}
            envs.step(0.5f);
        }
        fpt_check(t.refreshes>refreshes,"no refresh during random play");
        Log total={};uint64_t all_attempts=0,all_wins=0;
        for(const auto& e:envs.env){total.n+=e.log.n;total.practice_episodes+=e.log.practice_episodes;total.practice_successes+=e.log.practice_successes;}
        for(size_t g=0;g<G;g++){all_attempts+=attempts[g];all_wins+=wins[g];fpt_check(wins[g]<=attempts[g],"more wins than attempts");}
        fpt_check(all_attempts==(uint64_t)total.practice_episodes&&all_wins==(uint64_t)total.practice_successes&&all_attempts>10,"attempts differ from finished episodes");
        {
            Dict metrics={};puf_log(&total,&metrics);
            fpt_check(fabs(dict_get(&metrics,"practice_perf")-(double)all_wins/(double)all_attempts)<1e-6,"practice_perf differs from wins / attempts");
            dict_clear(&metrics);
        }
        printf("attempts: %llu episodes, %llu wins (scripted exit) = practice log\n",(unsigned long long)all_attempts,(unsigned long long)all_wins);

        // 4. Scoring: a scripted 5-frame episode from 1-1's start with constant value v = 0.5 and NOOP actions.
        //    TD errors r_t + gamma v - v for t < 4 and r_4 - v; the group gains llround(sum |GAE| * 2^20) and 5 steps.
        {
            const int K=5;const float v=0.5f;pool_force(S+0);
            for(auto& e:envs.env)pool_clear_scoring(e);
            puf_reset(&p);pool_clear_scoring(p);h.practice.max_frames=K;
            int g=p.teacher_group;fpt_check(g==(int)S,"scripted episode not in 1-1's start group");
            uint64_t sum0=t.pool_sum[g],steps0=t.pool_steps[g];int i=0;float r[K];
            for(int k=0;k<K;k++) {
                envs.actions[i]=0;envs.values[i]=v;fpt_cpu_step_values(&p,1,&envs.values[i],&envs.rewards[i]);
                fpt_check(p.pool_has_value&&p.pool_value==v,"fpt_cpu_step_values did not deliver the value");
                puf_step(&p);r[k]=envs.rewards[i];
                fpt_check(envs.terminals[i]==(k==K-1?1.0f:0.0f),"scripted episode did not end at frame 5");
            }
            float d[K];for(int k=0;k<K-1;k++)d[k]=r[k]+(float)t.pool_gamma*v-v;d[K-1]=r[K-1]-v;
            double s=teacher_gae_abs_sum(d,K,t.pool_gamma*t.pool_lambda);
            fpt_check(t.pool_sum[g]-sum0==(uint64_t)llround(s*1048576.0)&&t.pool_steps[g]-steps0==(uint64_t)K,"scripted episode scored wrongly");
            fpt_check(p.pool_n==0&&!p.pool_have_prev&&!p.pool_has_value,"scoring state not cleared at the episode end");
            printf("scoring: rewards %g %g %g %g %g, sum |A| = %.9f over %d steps\n",r[0],r[1],r[2],r[3],r[4],s,K);
            // 4b. Relative score: the same scripted episode adds sum |A_t| / (|v_t| + eps) with v_t = the value
            //     delivered at step t and eps = one checkpoint reward.
            fpt_check(t.pool_relative==0&&fabs(t.pool_eps-h.game.checkpoint_reward)<1e-9&&t.pool_eps>0,"pool score switches not read");
            t.pool_relative=1;pool_force(S+0);puf_reset(&p);pool_clear_scoring(p);
            fpt_check(p.teacher_group==g,"relative episode not in 1-1's start group");
            uint64_t sum1=t.pool_sum[g],steps1=t.pool_steps[g];float r2[K],vs[K];
            for(int k=0;k<K;k++) {
                vs[k]=0.25f+0.125f*k;envs.actions[i]=0;envs.values[i]=vs[k];fpt_cpu_step_values(&p,1,&envs.values[i],&envs.rewards[i]);
                puf_step(&p);r2[k]=envs.rewards[i];
            }
            float d2[K];for(int k=0;k<K-1;k++)d2[k]=r2[k]+(float)t.pool_gamma*vs[k+1]-vs[k];d2[K-1]=r2[K-1]-vs[K-1];
            double s2=teacher_gae_rel_sum(d2,vs,K,t.pool_gamma*t.pool_lambda,t.pool_eps);
            fpt_check(t.pool_sum[g]-sum1==(uint64_t)llround(s2*1048576.0)&&t.pool_steps[g]-steps1==(uint64_t)K,"relative episode scored wrongly");
            printf("relative scoring: sum |A|/(|v|+%g) = %.9f over %d steps\n",t.pool_eps,s2,K);
            t.pool_relative=0;
            // Without a delivered value the block is dropped.
            p.pool_n=3;p.pool_have_prev=1;puf_step(&p);fpt_check(p.pool_n==0&&!p.pool_have_prev,"a step without a value kept the block");
            // The hook maps values by physical row: env i reads values[agents[0].rewards - rewards].
            float rows[POOL_ACTORS]={0.25f,-1.5f,3.0f,7.0f};fpt_cpu_step_values(envs.env,POOL_ACTORS,rows,envs.rewards);
            for(int k=0;k<POOL_ACTORS;k++)fpt_check(envs.env[k].pool_has_value&&envs.env[k].pool_value==rows[k],"value row mapping wrong");
            for(auto& e:envs.env)pool_clear_scoring(e);
            t.cdf=real_cdf;h.practice.max_frames=400;
        }

        // 5. Refresh: groups with new steps get mean |A| per step and are seen; prob is teacher_plr_priorities of the
        //    stored scores; the CDF ends at 1.
        {
            std::vector<uint64_t> sum0=t.pool_sum,steps0=t.pool_steps,psum=t.pool_prev_sum,psteps=t.pool_prev_steps;
            std::vector<double> want=t.pool_score;std::vector<uint8_t> want_seen=t.pool_seen;size_t fresh=0;
            for(size_t g=0;g<G;g++)if(steps0[g]>psteps[g]){want[g]=((double)(sum0[g]-psum[g])/1048576.0)/(double)(steps0[g]-psteps[g]);want_seen[g]=1;fresh++;}
            fpt_check(fresh>=1,"no group has new steps");
            t.agent_steps+=1000;fpt_teacher_refresh_now();
            fpt_check(t.pool_score==want&&t.pool_seen==want_seen&&t.pool_prev_sum==sum0&&t.pool_prev_steps==steps0,"refresh scores wrong");
            std::vector<TeacherGroup> expect=t.groups;
            teacher_plr_priorities(expect,t.pool_score,t.pool_seen,t.agent_steps,t.pool_rank_power,t.pool_staleness);
            std::vector<float> expect_cdf;teacher_cdf(expect,&expect_cdf);double total_prob=0;
            for(size_t g=0;g<G;g++){fpt_check(expect[g].prob==t.groups[g].prob,"prob differs from teacher_plr_priorities");total_prob+=t.groups[g].prob;}
            fpt_check(t.cdf==expect_cdf&&t.cdf.back()==1.0f&&fabs(total_prob-1)<1e-9,"pool CDF wrong");
            // A refresh without new steps keeps every score.
            std::vector<double> kept=t.pool_score;fpt_teacher_refresh_now();fpt_check(t.pool_score==kept,"a refresh without steps changed scores");
            size_t seen=0;double mean=0;for(size_t g=0;g<G;g++)if(t.pool_seen[g]){seen++;mean+=t.pool_score[g];}mean/=seen;
            Dict metrics={};Log log={};log.n=1;puf_log(&log,&metrics);
            double clear=0;
            for(int s=0;s<32;s++) {
                char key[64];snprintf(key,sizeof(key),"start_%d_%d_clear",s/4+1,s%4+1);fpt_check(dict_find(&metrics,key),"start clear metric missing");
                double f,sl;teacher_rates(t.groups[S+s],t.params,&f,&sl);fpt_check(dict_get(&metrics,key)==sl,"start clear metric wrong");clear+=sl;
            }
            fpt_check(dict_get(&metrics,"pool_groups")==(double)G&&fabs(dict_get(&metrics,"pool_seen")-(double)seen/G)<1e-12
                &&fabs(dict_get(&metrics,"pool_score_mean")-mean)<1e-12&&fabs(dict_get(&metrics,"start_clear_mean")-clear/32)<1e-12
                &&dict_get(&metrics,"sweep_score")==dict_get(&metrics,"start_clear_mean")&&!dict_find(&metrics,"teacher_dense_groups"),"pool metrics wrong");
            dict_clear(&metrics);
            printf("refresh: %zu groups scored (%zu fresh), mean score %.6f, prob = teacher_plr_priorities\n",seen,fresh,mean);
        }
        envs.close();puf_ini_free(&ini);

        // 6. frame_skip = 3: one puf_step is up to 3 frames of the held action, and its reward is the sum of the
        //    per-frame rewards of a frame_skip = 1 twin from the same state.
        {
            Ini skip=pool_ini("game",1,3,bank_path);PoolEnvs e3;e3.open(&skip);
            fpt_check(fpt_host->game.frame_skip==3,"frame_skip not read");fpt_host->practice.max_frames=300;
            auto* world=fpt_host->bank->worlds.data();uint32_t lcg2=777;int ends=0,full=0;
            for(int step=0;step<600;step++) {
                Env& q=e3.env[step%POOL_ACTORS];int i=step%POOL_ACTORS;
                lcg2=lcg2*1664525u+1013904223u;int action=(int)((lcg2>>8)%64);e3.actions[i]=(float)action;
                Env twin=q;SmbLogic twin_state=*q.state;twin.state=&twin_state;int before=q.episode.frames;
                float want=0;int frames=0;
                for(int k=0;k<3&&twin.episode.status==SMB_EPISODE_ACTIVE;k++) {
                    fpt_check(!smb_native_frame(&twin_state,world,smb_action_buttons(action)),"twin simulation fault");
                    float rr=smb_after_frame(&twin,&twin_state,&fpt_host->task,&fpt_host->time,&fpt_host->curriculum,fpt_host->table.data(),
                        &fpt_host->game,&fpt_host->practice,&fpt_host->teacher.device);
                    want=k?want+rr:rr;frames++;
                }
                uint64_t calls=fpt_host->teacher.cpu_calls;e3.values[i]=0;fpt_cpu_step_values(&q,1,&e3.values[i],&e3.rewards[i]);puf_step(&q);
                fpt_check(fpt_host->teacher.cpu_calls==calls+1,"cpu_calls is not one per puf_step");
                fpt_check(e3.rewards[i]==want,"frame-skip reward differs from the summed per-frame rewards");
                if(twin.episode.status==SMB_EPISODE_ACTIVE) {
                    fpt_check(frames==3&&e3.terminals[i]==0&&q.episode.frames==before+3,"a step did not advance 3 frames");
                    fpt_same_state(*q.state,twin_state);full++;
                } else {fpt_check(e3.terminals[i]==1&&twin.episode.frames==before+frames&&frames<=3,"an ended step differs from the twin");ends++;}
            }
            fpt_check(full>0&&ends>0,"frame-skip test saw no full step or no episode end");
            printf("frame_skip=3: %d full steps, %d episode ends match a frame_skip=1 twin\n",full,ends);
            e3.close();puf_ini_free(&skip);
        }

        // 7. Defaults and rules: pool = 0 builds the teacher as before; pool needs game mode and the teacher; evaluation
        //    turns it off; frame_skip outside 1..8 is rejected.
        {
            Ini off=pool_ini("game",0,1,pool_bank_v3);dict_set(puf_ini_section(&off,"game",0),"practice_fraction",.5);
            PoolEnvs e0;e0.open(&off);auto& t0=fpt_host->teacher;
            fpt_check(!t0.pool&&!t0.device.pool&&t0.device.pool_start==-1&&t0.pool_sum.empty()&&fpt_host->practice.fraction==0.5f&&fpt_host->game.frame_skip==1,
                "pool = 0 changed the teacher setup");
            fpt_check(!t0.archive&&t0.stride==t0.groups.size()&&t0.counters.size()==4*t0.groups.size()+SMB_TEACHER_EVENTS&&t0.cells.empty()
                &&!e0.env[0].archive_state,"pool_archive = 0 changed the teacher setup");
            int practice=0;for(const auto& e:e0.env)practice+=e.is_practice;fpt_check(practice==2,"pool = 0 changed the actor split");
            bool t0_flag_off=t0.device.pool_flag==0;
            int before=e0.env[0].episode.frames;e0.actions[0]=0;puf_step(&e0.env[0]);
            fpt_check(e0.terminals[0]||e0.env[0].episode.frames==before+1,"frame_skip = 1 did not step one frame");
            e0.close();puf_ini_free(&off);
            auto rejected=[](Ini ini,const char* why) {
                bool threw=false;try{PoolEnvs e;e.open(&ini);e.close();}catch(const std::exception&){threw=true;}
                pool_reset_host();puf_ini_free(&ini);fpt_check(threw,why);
            };
            rejected(pool_ini("mixed",1,1,pool_bank_v3),"pool accepted with FPG actors");
            {Ini x=pool_ini("game",1,1,pool_bank_v3);dict_set(puf_ini_section(&x,"game",0),"practice_teacher",0);rejected(x,"pool accepted without the teacher");}
            rejected(pool_ini("game",0,9,pool_bank_v3),"frame_skip 9 accepted");
            rejected(pool_ini("game",0,0,pool_bank_v3),"frame_skip 0 accepted");
            {Ini x=pool_ini("game",1,1,pool_bank_v3);dict_set(puf_ini_section(&x,"game",0),"pool_staleness",1.5);rejected(x,"pool_staleness 1.5 accepted");}
            {Ini x=pool_ini("game",0,1,pool_bank_v3);dict_set(puf_ini_section(&x,"game",0),"pool_archive",1);rejected(x,"pool_archive accepted without pool");}
            {Ini x=pool_ini("game",1,1,pool_bank_v3);auto* g=puf_ini_section(&x,"game",0);dict_set(g,"pool_archive",1);dict_set(g,"pool_archive_period",0);rejected(x,"pool_archive_period 0 accepted");}
            {Ini x=pool_ini("game",1,1,pool_bank_v3);dict_set(puf_ini_section(&x,"game",0),"pool_archive_adaptive",1);rejected(x,"pool_archive_adaptive accepted without pool_archive");}
            {Ini x=pool_ini("game",1,1,pool_bank_v3);auto* g=puf_ini_section(&x,"game",0);dict_set(g,"pool_archive",1);dict_set(g,"pool_archive_adaptive",1);
             dict_set(g,"practice_group_width",100);rejected(x,"pool_archive_adaptive accepted a width that does not halve to max_level");}
            // Defaults: relative score and flagpole clears are on unless the config turns them off.
            {
                Ini on=pool_ini("game",1,1,pool_bank_v3);auto* game=puf_ini_section(&on,"game",0);
                dict_set(game,"pool_relative",1);dict_set(game,"pool_flag_clear",1);
                PoolEnvs e1;e1.open(&on);
                fpt_check(fpt_host->teacher.pool_relative==1&&fpt_host->teacher.pool_flag_clear==1&&fpt_host->teacher.device.pool_flag==1,"pool score switches not applied");
                e1.close();puf_ini_free(&on);
            }
            fpt_check(t0_flag_off,"pool_flag set with the pool off");
            Ini eval=pool_ini("game",1,1,pool_bank_v3);fpt_configure(&eval,"eval",nullptr);fpt_setup(puf_ini_section(&eval,"env",0));
            fpt_check(!fpt_host->teacher.pool&&fpt_host->practice.fraction==0,"evaluation used the pool");
            pool_reset_host();puf_ini_free(&eval);
            Ini eval_archive=pool_ini("game",1,1,pool_bank_v3);dict_set(puf_ini_section(&eval_archive,"game",0),"pool_archive",1);
            fpt_configure(&eval_archive,"eval",nullptr);fpt_setup(puf_ini_section(&eval_archive,"env",0));
            fpt_check(!fpt_host->teacher.pool&&!fpt_host->teacher.archive&&fpt_host->practice.fraction==0,"evaluation used the archive");
            pool_reset_host();puf_ini_free(&eval_archive);
        }

        // 8. Archive (game.pool_archive = 1, ARCHIVE_SPEC.md): no practice-bank starts, only the 32 level starts; play
        //    archives its own states into cell groups keyed by their position; a committed snapshot is at least
        //    pool_archive_survive decisions before its episode's end (or its episode ends in a clear); a cell reset
        //    reproduces the snapshot; a ring keeps at most 8 states; the .archive sidecar round-trips.
        {
            Ini ai=pool_ini("game",1,1,bank_path);dict_set(puf_ini_section(&ai,"game",0),"pool_archive",1);
            PoolEnvs ea;ea.open(&ai);auto& ha=*fpt_host;auto& ta=ha.teacher;const int aw=ta.group_width,survive=ta.archive_survive;
            fpt_check(ta.archive==1&&ta.pool==1&&ta.groups.size()==32&&ta.regular==0&&ta.pool_start_first==0&&ta.device.pool_start==0
                &&ta.device.groups==32&&ta.stride==SMB_ARCHIVE_GROUPS&&ta.counters.size()==4*SMB_ARCHIVE_GROUPS+SMB_TEACHER_EVENTS
                &&ta.pool_sum.size()==SMB_ARCHIVE_GROUPS&&ta.pool_score.size()==32&&ta.archive_period==8&&survive==30&&ta.cells.empty()&&!ta.archive_adaptive,"archive setup wrong");
            fpt_check(ta.offsets.size()==33&&ta.offsets[32]-ta.offsets[0]==32&&ha.runtime_bank.size()==ta.offsets[32],"archive pool holds practice-bank entries");
            int eligible=0;
            for(int s=0;s<32;s++) {
                const auto& x=ta.groups[s];eligible+=x.eligible;
                fpt_check(x.key==((3ull<<62)|(uint64_t)s)&&x.level==s&&x.reserved==2&&ta.offsets[s+1]-ta.offsets[s]==1,"archive start group wrong");
                fpt_same_state(ha.runtime_bank[ta.offsets[s]].scene.initial,ha.runtime_bank[ha.game.roots[s]].scene.initial);
            }
            fpt_check(eligible==32,"archive setup does not have exactly 32 eligible groups");
            for(const auto& e:ea.env)fpt_check(e.is_practice&&e.archive_state,"archive candidate buffer missing");
            const float* cdf0=ta.cdf.data();const uint32_t* counters0=ta.counters.data();const uint32_t* offsets0=ta.offsets.data();

            // Play (mostly right + B, some random buttons), one env at a time, tracking each env's candidate.
            struct Track{int decisions=0,cand=-1;SmbLogic state{};std::vector<int> commits;};
            Track track[POOL_ACTORS];ha.practice.max_frames=400;uint32_t lcg3=99;int committed=0,discarded=0,clear_commits=0;
            for(auto& e:ea.env){puf_reset(&e);pool_clear_scoring(e);}
            for(int round=0;round<3000;round++) {
                for(int i=0;i<POOL_ACTORS;i++) {
                    Env& q=ea.env[i];Track& k=track[i];
                    lcg3=lcg3*1664525u+1013904223u;int a=(lcg3>>8)%4?((lcg3>>12)&1?35:34):(int)((lcg3>>16)%64);ea.actions[i]=(float)a;
                    uint64_t commits=ta.archive_commits;int had=q.archive_pending;float wins=q.log.practice_successes;
                    ea.values[i]=0;fpt_cpu_step_values(&q,1,&ea.values[i],&ea.rewards[i]);puf_step(&q);k.decisions++;
                    bool done=ea.terminals[i]!=0,won=q.log.practice_successes>wins;
                    if(ta.archive_commits>commits) {
                        fpt_check(ta.archive_commits==commits+1&&had&&k.cand>=0,"a commit without a pending candidate");
                        uint64_t key=fpt_archive_key(k.state.ram,aw);auto it=ta.cell_index.find(key);
                        fpt_check(it!=ta.cell_index.end(),"committed snapshot has no cell");
                        const auto& cell=*ta.cells[it->second];bool found=false;
                        for(uint32_t s=0;s<cell.filled;s++)found|=pool_same(cell.state[s],k.state);
                        fpt_check(found&&cell.stage==k.state.ram[0x75f]*4u+k.state.ram[0x75c],"committed snapshot not in its cell");
                        if(done){fpt_check(won,"a commit at an episode end that is not a clear");clear_commits++;}
                        else{fpt_check(k.decisions-k.cand==survive,"a commit before pool_archive_survive decisions");k.commits.push_back(k.cand);}
                        committed++;k.cand=-1;
                    } else if(had&&(done||!q.archive_pending||q.archive_age==0)){discarded++;k.cand=-1;}
                    if(!done&&q.archive_pending&&q.archive_age==0) {   // a new candidate: this decision's state in normal play
                        fpt_check(pool_same(*q.archive_state,*q.state)&&q.state->ram[0xe]==8&&q.archive_episode==q.episode.episodes,"candidate is not the current state");
                        k.cand=k.decisions;k.state=*q.archive_state;
                    }
                    if(done) {
                        for(int c:k.commits)fpt_check(k.decisions-c>=survive,"a committed snapshot ended its episode within pool_archive_survive decisions");
                        k.decisions=0;k.cand=-1;k.commits.clear();
                    }
                }
                fpt_cpu_post_step(ea.env,POOL_ACTORS);
            }
            uint64_t cell_selected=0;for(size_t g=32;g<ta.groups.size();g++)cell_selected+=ta.counters[g];
            fpt_check(committed>0&&discarded>0&&!ta.cells.empty()&&ta.groups.size()>32&&cell_selected>0,"play archived nothing, discarded nothing or never reset from a cell");

            // Groups: one per cell after a refresh, keys from the snapshots' own positions, no pointer moved.
            size_t before=ta.groups.size();ta.agent_steps+=1000;fpt_teacher_refresh_now();
            size_t GA=ta.groups.size(),states=0;
            fpt_check(GA==32+ta.cells.size()&&ta.device.groups==(int)GA&&ta.cdf.size()==GA&&ta.cdf.back()==1.0f&&ta.pool_score.size()==GA
                &&ta.pool_seen.size()==GA&&ta.offsets.size()==GA+1&&ta.cell_index.size()==ta.cells.size(),"archive groups not grown");
            fpt_check(ta.cdf.data()==cdf0&&ta.device.cdf==cdf0&&ta.counters.data()==counters0&&ta.device.selected==counters0
                &&ta.offsets.data()==offsets0&&ta.device.offsets==offsets0,"archive growth moved a pointer");
            for(size_t i=0;i<ta.cells.size();i++) {
                const auto& c=*ta.cells[i];const auto& x=ta.groups[32+i];states+=c.filled;
                fpt_check(x.key==c.key&&x.area==(uint32_t)(c.key>>16)&&x.section==(int)(c.key&0xffff)&&x.level==(int)c.stage&&x.eligible==1
                    &&x.reserved==0&&ta.cell_index.at(c.key)==i&&c.filled>=1&&c.filled<=SMB_ARCHIVE_RING&&ta.offsets[33+i]==ta.offsets[32+i],"cell group identity wrong");
                for(uint32_t s=0;s<c.filled;s++)fpt_check(fpt_archive_key(c.state[s].ram,aw)==c.key&&c.state[s].ram[0xe]==8,"a cell holds a state of another position");
            }
            for(size_t g=before;g<GA;g++)fpt_check(!ta.pool_seen[g]&&ta.groups[g].prob>0,"a new cell group is not unseen and sampleable");
            {
                std::vector<TeacherGroup> expect=ta.groups;
                teacher_plr_priorities(expect,ta.pool_score,ta.pool_seen,ta.agent_steps,ta.pool_rank_power,ta.pool_staleness);
                for(size_t g=0;g<GA;g++)fpt_check(expect[g].prob==ta.groups[g].prob,"archive prob differs from teacher_plr_priorities");
                Dict metrics={};Log log={};log.n=1;puf_log(&log,&metrics);double per=0;
                for(int s=0;s<32;s++) {
                    char key[64];snprintf(key,sizeof(key),"archive_%d_%d_cells",s/4+1,s%4+1);fpt_check(dict_find(&metrics,key),"archive stage metric missing");
                    per+=dict_get(&metrics,key);
                }
                fpt_check(dict_get(&metrics,"pool_archive_cells")==(double)ta.cells.size()&&dict_get(&metrics,"pool_archive_states")==(double)states
                    &&per==(double)ta.cells.size()&&dict_find(&metrics,"start_1_1_clear")&&dict_find(&metrics,"start_clear_mean"),"archive metrics wrong");
                dict_clear(&metrics);
            }
            printf("archive: %d commits (%d at clears), %d discarded, %zu cells, %zu states\n",committed,clear_commits,discarded,ta.cells.size(),states);

            // A reset from a cell group loads one of its ring slots exactly (the rng's second draw picks the slot).
            {
                size_t i=0;for(size_t k=0;k<ta.cells.size();k++)if(ta.cells[k]->filled>ta.cells[i]->filled)i=k;
                const auto& c=*ta.cells[i];auto& pa=ea.env[0];std::vector<float> real(ta.cdf.begin(),ta.cdf.end());
                for(int rep=0;rep<4;rep++) {
                    pool_force(32+i);uint32_t r=pa.episode.rng;smb_random(&r);uint32_t slot=smb_random(&r)%c.filled;
                    puf_reset(&pa);pool_clear_scoring(pa);
                    SmbLogic want=c.state[slot];want.instructions=0;want.fault=0;fpt_same_state(*pa.state,want);
                    fpt_check(pa.teacher_group==(int)(32+i)&&pa.teacher_pending==1&&pa.practice.stage==(int)c.stage&&pa.game.stage==(int)c.stage
                        &&pa.episode.rng==r&&pa.episode.frames==0&&pa.episode.status==SMB_EPISODE_ACTIVE&&pa.episode.world==0,"cell reset differs from its snapshot");
                }
                // The archive reset path still starts a level-start group exactly as smb_game_reset starts that stage.
                for(int s:{0,31}) {
                    pool_force(s);SmbEpisode e={};e.rng=pa.episode.rng;smb_random(&e.rng);smb_random(&e.rng);puf_reset(&pa);pool_clear_scoring(pa);
                    SmbGameConfig gc=ha.game;gc.fixed_stage=s;SmbLogic reference;SmbGameProgress q={};
                    fpt_check(!smb_game_reset(&reference,&e,&q,&gc,ha.runtime_bank.data()),"reference reset fault");
                    fpt_same_state(*pa.state,reference);
                    fpt_check(pa.teacher_group==s&&e.rng==pa.episode.rng&&!memcmp(&q,&pa.game,sizeof(q)),"archive start group differs from smb_game_reset");
                }
                std::copy(real.begin(),real.end(),ta.cdf.begin());
            }
            // Ring: 20 more commits to one cell keep 8 states; a new position makes one new cell; at the cap it is dropped.
            {
                auto& pa=ea.env[1];const auto& c=*ta.cells[0];uint64_t commits=ta.archive_commits;size_t cells=ta.cells.size();
                for(int k=0;k<20;k++){*pa.archive_state=c.state[0];fpt_archive_commit(ta,&pa);}
                fpt_check(c.filled==SMB_ARCHIVE_RING&&ta.cells.size()==cells&&ta.archive_commits==commits+20,"ring overwrite wrong");
                auto fresh=[&](SmbLogic s){for(int page=0;page<128;page++){s.ram[0x6d]=(uint8_t)page;if(!ta.cell_index.count(fpt_archive_key(s.ram,aw)))return s;}
                    throw std::runtime_error("no free cell key");};
                SmbLogic moved=fresh(c.state[0]);*pa.archive_state=moved;fpt_archive_commit(ta,&pa);
                fpt_check(ta.cells.size()==cells+1&&ta.cells.back()->key==fpt_archive_key(moved.ram,aw)&&ta.cells.back()->filled==1,"new cell not created");
                ta.archive_capacity=ta.cells.size();uint64_t dropped=ta.archive_dropped;*pa.archive_state=fresh(moved);fpt_archive_commit(ta,&pa);
                fpt_check(ta.cells.size()==cells+1&&ta.archive_dropped==dropped+1,"the cap did not drop a new cell");
                ta.archive_capacity=SMB_ARCHIVE_GROUPS-32;fpt_teacher_refresh_now();
                fpt_check(ta.groups.size()==32+ta.cells.size()&&ta.groups.back().key==ta.cells.back()->key,"new cell group missing");
            }
            // Sidecar: save, reopen, load (cells and their groups' statistics come back); a damaged file is rejected.
            {
                const char* path="build/mario_sim/fpg/pool_archive_test.bin";{std::ofstream out(path);out<<"archive weights";}
                for(const char* suffix:{".teacher",".archive"})std::filesystem::remove(std::string(path)+suffix);
                fpt_cpu_save(path,&ai);
                std::vector<SmbArchiveCell> saved;for(const auto& c:ta.cells)saved.push_back(*c);std::vector<TeacherGroup> groups=ta.groups;
                ea.close();PoolEnvs eb;eb.open(&ai);auto& tb=fpt_host->teacher;
                fpt_check(tb.cells.empty()&&tb.groups.size()==32,"a fresh archive host is not empty");
                fpt_cpu_load(path,&ai);
                fpt_check(tb.cells.size()==saved.size()&&tb.groups.size()==32+saved.size()&&tb.device.groups==(int)tb.groups.size(),"archive not restored");
                for(size_t i=0;i<saved.size();i++) {
                    const auto& a=saved[i];const auto& b=*tb.cells[i];
                    fpt_check(a.key==b.key&&a.stage==b.stage&&a.filled==b.filled&&tb.groups[32+i].key==a.key&&tb.cell_index.at(a.key)==i,"restored cell differs");
                    for(uint32_t s=0;s<a.filled;s++)fpt_same_state(a.state[s],b.state[s]);
                }
                for(size_t g=0;g<groups.size();g++)
                    fpt_check(tb.groups[g].key==groups[g].key&&tb.groups[g].attempts==groups[g].attempts&&tb.groups[g].wins==groups[g].wins,"restored statistics differ");
                std::string file=std::string(path)+".archive";std::vector<char> bytes;
                {std::ifstream in(file,std::ios::binary);bytes.assign(std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>());}
                auto rejects=[&](std::vector<char> b,const char* why) {
                    {std::ofstream out(file,std::ios::binary);out.write(b.data(),(std::streamsize)b.size());}
                    bool threw=false;try{smb_read_archive(path,SMB_ARCHIVE_GROUPS);}catch(const std::exception&){threw=true;}fpt_check(threw,why);
                };
                {auto b=bytes;b[0]^=1;rejects(b,"archive with a wrong magic accepted");}
                {auto b=bytes;b.pop_back();rejects(b,"truncated archive accepted");}
                {auto b=bytes;b.push_back(0);rejects(b,"archive with extra bytes accepted");}
                {auto b=bytes;b[sizeof(SmbArchiveSavedHeader)+40]^=1;rejects(b,"archive with a changed state accepted");}
                {std::ofstream out(file,std::ios::binary);out.write(bytes.data(),(std::streamsize)bytes.size());}
                fpt_check(smb_read_archive(path,SMB_ARCHIVE_GROUPS).size()==saved.size(),"intact archive rejected");
                printf("archive sidecar: %zu cells round-trip; wrong magic, size and contents are rejected\n",saved.size());
                eb.close();
                for(const char* suffix:{"",".teacher",".archive"})std::filesystem::remove(std::string(path)+suffix);
            }
            puf_ini_free(&ai);
        }
        // 9. Adaptive cells (game.pool_archive_adaptive = 1, ADAPTIVE_SPEC.md). First real play (commits through the
        //    walk, resets from cells, every state inside its cell's box), then hand-placed 1-1 states: a state maps to the
        //    deepest containing cell; mixed outcomes split a cell into the right children; a full ring keeps a far state;
        //    agreeing children merge back; retired cells are never sampled; the cap stops splitting; the sidecar round-trips.
        {
            Ini di=pool_ini("game",1,1,bank_path);auto* dg=puf_ini_section(&di,"game",0);
            dict_set(dg,"pool_archive",1);dict_set(dg,"pool_archive_adaptive",1);dict_set(dg,"practice_group_width",256);
            // Every cell: its key is its box, aligned; a retired cell is empty; every state lies in the box and maps back to
            // the cell; its group (if made yet) has the key, area, x0 as section, the stage, and is eligible exactly when
            // the cell is active with a state (an ineligible group has probability 0).
            auto invariants=[](SmbTeacherHost& t) {
                for(size_t i=0;i<t.cells.size();i++) {
                    const auto& c=*t.cells[i];int w=256>>c.level,h=256>>c.level;
                    fpt_check(t.cell_index.at(c.key)==i&&c.key==smb_archive_box_key((uint32_t)(c.key>>32),c.level,c.x0,c.y0,256)
                        &&c.x0%w==0&&c.y0%h==0&&c.level>=0&&c.level<=t.archive_max_level&&(c.status==SMB_CELL_ACTIVE||!c.filled),"adaptive cell identity wrong");
                    for(uint32_t k=0;k<c.filled;k++) {
                        int x,y;fpt_archive_xy(c.state[k].ram,&x,&y);uint64_t key;int level;
                        fpt_check(x>=c.x0&&x<c.x0+w&&y>=c.y0&&y<c.y0+h&&fpt_archive_locate(t,c.state[k].ram,&key,&level)==(int64_t)i,"a state outside its cell");
                    }
                    if(32+i>=t.groups.size())continue;
                    const auto& g=t.groups[32+i];
                    fpt_check(g.key==c.key&&g.area==(uint32_t)(c.key>>32)&&g.section==c.x0&&g.level==(int)c.stage
                        &&(g.eligible!=0)==(c.status==SMB_CELL_ACTIVE&&c.filled>0)&&(g.eligible||g.prob==0),"adaptive cell group wrong");
                }
            };
            {
                PoolEnvs ep;ep.open(&di);auto& tp=fpt_host->teacher;fpt_host->practice.max_frames=400;uint32_t lcg4=7;
                fpt_check(tp.archive_adaptive==1&&tp.archive_max_level==3&&tp.archive_split_attempts==200&&tp.groups.size()==32&&tp.cells.empty(),"adaptive setup wrong");
                for(int round=0;round<3000;round++) {
                    for(int i=0;i<POOL_ACTORS;i++){lcg4=lcg4*1664525u+1013904223u;ep.actions[i]=(float)((lcg4>>8)%4?((lcg4>>12)&1?35:34):(int)((lcg4>>16)%64));}
                    ep.step(0);
                }
                tp.agent_steps+=1000;fpt_teacher_refresh_now();invariants(tp);
                uint64_t cell_selected=0;for(size_t g=32;g<tp.groups.size();g++)cell_selected+=tp.counters[g];
                fpt_check(!tp.cells.empty()&&tp.archive_commits>0&&tp.groups.size()==32+tp.cells.size()&&cell_selected>0,"adaptive play archived nothing or never reset from a cell");
                for(const auto& c:tp.cells)fpt_check(c->level==0&&c->y0==0,"play made a cell below level 0 without a split");
                printf("adaptive play: %zu level-0 cells, %llu commits\n",tp.cells.size(),(unsigned long long)tp.archive_commits);
                ep.close();
            }
            PoolEnvs ed;ed.open(&di);auto& hd=*fpt_host;auto& td=hd.teacher;Env& pd=ed.env[0];const size_t S2=td.stride;
            const SmbLogic root=hd.runtime_bank[hd.game.roots[0]].scene.initial;const uint32_t area=fpt_archive_area(root.ram);
            auto at=[&](int x,int y){SmbLogic s=root;s.ram[0x6d]=(uint8_t)(x>>8);s.ram[0x86]=(uint8_t)x;s.ram[0xb5]=1;s.ram[0xce]=(uint8_t)y;return s;};
            auto put=[&](const SmbLogic& s){*pd.archive_state=s;fpt_archive_commit(td,&pd);};
            auto box=[&](int level,int x,int y){return smb_archive_box_key(area,level,x,y,256);};
            auto cell=[&](uint64_t key)->SmbArchiveCell&{return *td.cells[td.cell_index.at(key)];};
            auto group=[&](uint64_t key)->TeacherGroup&{return td.groups[32+td.cell_index.at(key)];};
            auto holds=[&](const SmbArchiveCell& c,const SmbLogic& s){for(uint32_t k=0;k<c.filled;k++)if(pool_same(c.state[k],s))return true;return false;};
            auto fast=[&](uint64_t key){double f,s;teacher_rates(group(key),td.params,&f,&s);return f;};
            // Scripted outcomes: n attempts with w wins on a cell group's live counters (folded at the next refresh; the
            // split / merge decision uses the statistics of the previous fold, so it comes one refresh later).
            auto outcomes=[&](uint64_t key,uint32_t n,uint32_t w){size_t g=32+td.cell_index.at(key);td.counters[S2+g]+=n;td.counters[2*S2+g]+=w;};
            auto refresh=[&]{td.agent_steps+=1000;fpt_teacher_refresh_now();invariants(td);};
            // A: six states in three of the four level-1 quadrants of the level-0 box (0, 0); B: one far state and 13 near
            // states in the level-0 box at x0 = 256; C: a level-0 box at x0 = 512.
            const std::vector<std::pair<int,int>> spots={{10,10},{100,100},{200,20},{140,60},{30,200},{60,140}};
            for(auto [x,y]:spots)put(at(x,y));
            const uint64_t A=box(0,0,0);
            fpt_check(td.cells.size()==1&&cell(A).level==0&&cell(A).x0==0&&cell(A).y0==0&&cell(A).filled==6&&cell(A).status==SMB_CELL_ACTIVE,"level-0 cell wrong");
            put(at(600,40));const uint64_t C=box(0,600,40);fpt_check(td.cells.size()==2&&cell(C).x0==512&&cell(C).y0==0,"second level-0 cell wrong");
            const SmbLogic far=at(500,30);put(far);for(int k=0;k<13;k++)put(at(300+k,100+k/7));
            const uint64_t B=box(0,256,0);
            fpt_check(cell(B).filled==SMB_ARCHIVE_RING&&holds(cell(B),far)&&holds(cell(B),at(312,101)),"a full ring lost its far state (nearest replacement)");
            refresh();
            fpt_check(td.groups.size()==35&&group(A).section==0&&group(B).section==256&&group(A).area==area&&!td.pool_seen[32]&&group(A).prob>0,"adaptive groups not made");
            {
                std::vector<TeacherGroup> expect=td.groups;
                teacher_plr_priorities(expect,td.pool_score,td.pool_seen,td.agent_steps,td.pool_rank_power,td.pool_staleness,true);
                for(size_t g=0;g<td.groups.size();g++)fpt_check(expect[g].prob==td.groups[g].prob,"adaptive prob is not teacher_plr_priorities with the unseen median");
            }
            // Split: 200 attempts, 100 wins.
            outcomes(A,200,100);refresh();
            fpt_check(group(A).attempts==200&&fabs(fast(A)-0.5)<1e-3&&cell(A).status==SMB_CELL_ACTIVE,"scripted outcomes not folded");
            refresh();
            const uint64_t q00=box(1,0,0),q10=box(1,128,0),q01=box(1,0,128),q11=box(1,128,128);
            fpt_check(cell(A).status==SMB_CELL_SPLIT&&cell(A).filled==0&&!group(A).eligible&&group(A).prob==0&&td.archive_splits==1,"mixed cell not split");
            fpt_check(!td.cell_index.count(q11)&&td.cells.size()==6&&td.groups.size()==38,"a child without a state was made");
            struct Child{uint64_t key;int x0,y0,a,b;};const Child children[3]={{q00,0,0,0,1},{q10,128,0,2,3},{q01,0,128,4,5}};
            for(const auto& k:children) {
                const auto& c=cell(k.key);const auto& g=group(k.key);
                fpt_check(c.level==1&&c.x0==k.x0&&c.y0==k.y0&&c.status==SMB_CELL_ACTIVE&&c.filled==2&&c.stage==0
                    &&holds(c,at(spots[k.a].first,spots[k.a].second))&&holds(c,at(spots[k.b].first,spots[k.b].second)),"a state landed in the wrong child");
                fpt_check(g.attempts==0&&g.eligible&&g.prob>0&&!td.pool_seen[32+td.cell_index.at(k.key)],"a child does not start unseen with zero statistics");
            }
            // The deepest existing cell: inside A's box a state now goes to its child; a missing child is made at level 1.
            {
                uint64_t key;int level;fpt_check(fpt_archive_locate(td,at(20,30).ram,&key,&level)==(int64_t)td.cell_index.at(q00)&&level==1,"locate did not find the deepest cell");
                fpt_check(fpt_archive_locate(td,at(200,200).ram,&key,&level)==-1&&key==q11&&level==1,"locate did not stop at the missing child");
                put(at(20,30));put(at(200,200));
                fpt_check(cell(q00).filled==3&&holds(cell(q00),at(20,30))&&cell(A).filled==0&&cell(q11).level==1&&cell(q11).filled==1&&td.cells.size()==7,"a state went past its deepest cell");
                refresh();
            }
            // Retired cells are never sampled: 2,000 resets, and the top of the CDF.
            auto sampled_ok=[&] {
                for(int k=0;k<2000;k++) {
                    puf_reset(&pd);pool_clear_scoring(pd);int g=pd.teacher_group;
                    fpt_check(g<32||(td.cells[g-32]->status==SMB_CELL_ACTIVE&&td.cells[g-32]->filled>0),"a retired or empty cell was sampled");
                }
                int top=teacher_sample(td.cdf.data(),(int)td.cdf.size(),0.99999994f);
                fpt_check(td.groups[top].eligible&&td.groups[top].prob>0,"the top of the CDF is an ineligible group");
            };
            sampled_ok();
            // Merge: children disagreeing (one at 0 wins) do not merge; once all four agree (>= .98) they do.
            outcomes(q00,200,0);outcomes(q10,200,200);outcomes(q01,200,200);outcomes(q11,200,200);refresh();refresh();
            fpt_check(cell(A).status==SMB_CELL_SPLIT&&td.archive_merges==0&&td.archive_splits==1,"disagreeing or decided children changed");
            outcomes(q00,200,200);refresh();fpt_check(fast(q00)>=0.98,"scripted wins not folded");
            std::vector<SmbLogic> before;for(uint64_t k:{q00,q10,q01,q11})for(uint32_t s=0;s<cell(k).filled;s++)before.push_back(cell(k).state[s]);
            refresh();
            fpt_check(cell(A).status==SMB_CELL_ACTIVE&&cell(A).filled==SMB_ARCHIVE_RING&&before.size()==SMB_ARCHIVE_RING&&td.archive_merges==1,"agreeing children not merged");
            for(const auto& s:before)fpt_check(holds(cell(A),s),"a child's state missing from the merged parent");
            fpt_check(group(A).attempts==0&&!td.pool_seen[32+td.cell_index.at(A)]&&group(A).eligible&&group(A).prob>0,"merged parent statistics not fresh");
            for(uint64_t k:{q00,q10,q01,q11})fpt_check(cell(k).status==SMB_CELL_MERGED&&!cell(k).filled&&!group(k).eligible&&group(k).prob==0,"a merged child is still eligible");
            fpt_check(td.cell_index.at(q11)==td.cells.size()-1,"test setup: the last group should be a retired child");
            sampled_ok();
            // The merged parent splits again into its children's own slots, with fresh statistics.
            size_t cells=td.cells.size();outcomes(A,200,100);refresh();refresh();
            fpt_check(cell(A).status==SMB_CELL_SPLIT&&td.archive_splits==2&&td.cells.size()==cells,"merged parent did not split again");
            for(uint64_t k:{q00,q10,q01,q11})fpt_check(cell(k).status==SMB_CELL_ACTIVE&&cell(k).filled>0&&group(k).attempts==0,"a child slot not reused fresh");
            // The cap: B's two children do not fit in one free slot, so B does not split; a new level-0 cell is dropped.
            outcomes(B,200,100);refresh();td.archive_capacity=td.cells.size()+1;refresh();
            fpt_check(cell(B).status==SMB_CELL_ACTIVE&&td.archive_splits==2,"the cap did not stop a split");
            td.archive_capacity=td.cells.size();uint64_t dropped=td.archive_dropped;put(at(1000,50));
            fpt_check(td.archive_dropped==dropped+1&&!td.cell_index.count(box(0,1000,50)),"the cap did not drop a new cell");
            td.archive_capacity=SMB_ARCHIVE_GROUPS-32;refresh();
            fpt_check(cell(B).status==SMB_CELL_SPLIT&&td.archive_splits==3&&cell(box(1,384,0)).filled==1&&holds(cell(box(1,384,0)),far)
                &&cell(box(1,256,0)).filled==SMB_ARCHIVE_RING-1,"B did not split once the cap allowed it");
            {
                Dict metrics={};Log log={};log.n=1;puf_log(&log,&metrics);size_t live=0,retired=0,levels[2]={};
                for(const auto& c:td.cells){bool on=c->status==SMB_CELL_ACTIVE&&c->filled;live+=on;retired+=c->status!=SMB_CELL_ACTIVE;if(on)levels[c->level]++;}
                fpt_check(dict_get(&metrics,"pool_archive_cells")==(double)live&&dict_get(&metrics,"pool_archive_retired")==(double)retired
                    &&dict_get(&metrics,"pool_archive_splits")==3&&dict_get(&metrics,"pool_archive_merges")==1&&dict_get(&metrics,"archive_level_0")==(double)levels[0]
                    &&dict_get(&metrics,"archive_level_1")==(double)levels[1]&&dict_get(&metrics,"archive_level_3")==0&&dict_get(&metrics,"archive_1_1_cells")==(double)live,"adaptive metrics wrong");
                dict_clear(&metrics);
            }
            printf("adaptive: %zu cells, 3 splits, 1 merge; nearest replacement, the cap and sampling checked\n",td.cells.size());
            // Sidecar (version 2): boxes, status and states come back; version 1, the plain reader and another width are rejected.
            {
                const char* path="build/mario_sim/fpg/pool_adaptive_test.bin";{std::ofstream out(path);out<<"adaptive weights";}
                for(const char* suffix:{".teacher",".archive"})std::filesystem::remove(std::string(path)+suffix);
                fpt_cpu_save(path,&di);
                std::vector<SmbArchiveCell> saved;for(const auto& c:td.cells)saved.push_back(*c);std::vector<TeacherGroup> groups=td.groups;
                ed.close();PoolEnvs ee;ee.open(&di);auto& te=fpt_host->teacher;fpt_check(te.cells.empty(),"a fresh adaptive host is not empty");
                fpt_cpu_load(path,&di);invariants(te);
                fpt_check(te.cells.size()==saved.size()&&te.groups.size()==groups.size(),"adaptive archive not restored");
                for(size_t i=0;i<saved.size();i++) {
                    const auto& a=saved[i];const auto& b=*te.cells[i];
                    fpt_check(a.key==b.key&&a.stage==b.stage&&a.filled==b.filled&&a.x0==b.x0&&a.y0==b.y0&&a.level==b.level&&a.status==b.status,"restored adaptive cell differs");
                    for(uint32_t s=0;s<a.filled;s++)fpt_same_state(a.state[s],b.state[s]);
                }
                for(size_t g=0;g<groups.size();g++)fpt_check(te.groups[g].key==groups[g].key&&te.groups[g].eligible==groups[g].eligible
                    &&te.groups[g].attempts==groups[g].attempts,"restored adaptive groups differ");
                std::string file=std::string(path)+".archive";std::vector<char> bytes;
                {std::ifstream in(file,std::ios::binary);bytes.assign(std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>());}
                uint32_t version;memcpy(&version,bytes.data()+4,4);fpt_check(version==2,"adaptive archive is not version 2");
                auto rejects=[&](std::vector<char> b,int width,const char* why) {
                    {std::ofstream out(file,std::ios::binary);out.write(b.data(),(std::streamsize)b.size());}
                    bool threw=false;try{smb_read_archive(path,SMB_ARCHIVE_GROUPS,width,3);}catch(const std::exception&){threw=true;}fpt_check(threw,why);
                };
                {auto b=bytes;uint32_t one=1;memcpy(b.data()+4,&one,4);rejects(b,256,"a version 1 archive accepted in adaptive mode");}
                rejects(bytes,0,"a version 2 archive accepted without adaptive cells");
                rejects(bytes,128,"an adaptive archive accepted with another group width");
                {auto b=bytes;b.pop_back();rejects(b,256,"truncated adaptive archive accepted");}
                {std::ofstream out(file,std::ios::binary);out.write(bytes.data(),(std::streamsize)bytes.size());}
                fpt_check(smb_read_archive(path,SMB_ARCHIVE_GROUPS,256,3).size()==saved.size(),"intact adaptive archive rejected");
                printf("adaptive sidecar: %zu cells with boxes and status round-trip; version 1, plain reader and another width rejected\n",saved.size());
                ee.close();
                for(const char* suffix:{"",".teacher",".archive"})std::filesystem::remove(std::string(path)+suffix);
            }
            puf_ini_free(&di);
        }
        // 10. Critic split rule (game.pool_archive_split_rule = 1, CRITIC_SPLIT_SPEC.md) and the configurable cell cap
        //     (game.pool_archive_max_cells). Hand-placed 1-1 states with values: quadrant means that differ split a cell,
        //     close or missing ones do not; children whose means agree merge back; values reach slots through the
        //     capture and the reset refresh as fpt_cpu_step_values delivers them; the sidecar is version 3.
        {
            // Defaults and rules.
            {
                Ini x=pool_ini("game",1,1,bank_path);auto* g=puf_ini_section(&x,"game",0);dict_set(g,"pool_archive",1);dict_set(g,"pool_archive_adaptive",1);
                PoolEnvs e;e.open(&x);auto& t=fpt_host->teacher;
                fpt_check(t.archive_split_rule==0&&t.archive_max_cells==16384&&t.stride==16384&&t.archive_capacity==16384-32,"critic split defaults wrong");
                e.close();puf_ini_free(&x);
                auto rejected=[](Ini ini,const char* why) {
                    bool threw=false;try{PoolEnvs e;e.open(&ini);e.close();}catch(const std::exception&){threw=true;}
                    pool_reset_host();puf_ini_free(&ini);fpt_check(threw,why);
                };
                {Ini y=pool_ini("game",1,1,bank_path);auto* h=puf_ini_section(&y,"game",0);dict_set(h,"pool_archive",1);dict_set(h,"pool_archive_split_rule",1);
                 rejected(y,"pool_archive_split_rule accepted without adaptive cells");}
                {Ini y=pool_ini("game",1,1,bank_path);auto* h=puf_ini_section(&y,"game",0);dict_set(h,"pool_archive",1);dict_set(h,"pool_archive_max_cells",63);
                 rejected(y,"pool_archive_max_cells 63 accepted");}
                {Ini y=pool_ini("game",1,1,bank_path);auto* h=puf_ini_section(&y,"game",0);dict_set(h,"pool_archive",1);dict_set(h,"pool_archive_adaptive",1);
                 dict_set(h,"pool_archive_split_rule",1);dict_set(h,"pool_archive_value_min",9);rejected(y,"pool_archive_value_min 9 accepted");}
            }
            // 7. pool_archive_max_cells = 64: counters sized from it, and new cells stop at 64 - 32 = 32.
            {
                Ini x=pool_ini("game",1,1,bank_path);auto* g=puf_ini_section(&x,"game",0);dict_set(g,"pool_archive",1);dict_set(g,"pool_archive_max_cells",64);
                PoolEnvs e;e.open(&x);auto& h=*fpt_host;auto& t=h.teacher;Env& p=e.env[0];
                fpt_check(t.archive_max_cells==64&&t.stride==64&&t.archive_capacity==32&&t.counters.size()==4*64+SMB_TEACHER_EVENTS&&t.previous.size()==t.counters.size()
                    &&t.pool_sum.size()==64&&t.pool_steps.size()==64&&t.pool_prev_sum.size()==64&&t.pool_prev_steps.size()==64
                    &&t.cdf.capacity()>=64&&t.offsets.capacity()>=65&&t.groups.capacity()>=64&&t.cells.capacity()>=64,"max_cells = 64 sizes wrong");
                const SmbLogic root=h.runtime_bank[h.game.roots[0]].scene.initial;const uint32_t* counters0=t.counters.data();const float* cdf0=t.cdf.data();
                uint64_t dropped=t.archive_dropped;
                for(int k=0;k<40;k++){SmbLogic s=root;int x0=256*k+10;s.ram[0x6d]=(uint8_t)(x0>>8);s.ram[0x86]=(uint8_t)x0;*p.archive_state=s;p.archive_value=0;fpt_archive_commit(t,&p);}
                fpt_check(t.cells.size()==32&&t.archive_dropped==dropped+8,"max_cells = 64 did not stop new cells at 32");
                t.agent_steps+=1000;fpt_teacher_refresh_now();
                fpt_check(t.groups.size()==64&&t.device.groups==64&&t.counters.data()==counters0&&t.cdf.data()==cdf0&&t.device.cdf==cdf0,"max_cells = 64 groups wrong or a pointer moved");
                Dict metrics={};Log log={};log.n=1;puf_log(&log,&metrics);
                fpt_check(dict_get(&metrics,"pool_archive_cells")==32&&dict_get(&metrics,"pool_archive_dropped")==(double)(dropped+8),"max_cells = 64 metrics wrong");dict_clear(&metrics);
                e.close();puf_ini_free(&x);
                printf("max_cells=64: 32 cells, 8 dropped, counters sized 4x64\n");
            }
            Ini ci=pool_ini("game",1,1,bank_path);auto* cg=puf_ini_section(&ci,"game",0);
            dict_set(cg,"pool_archive",1);dict_set(cg,"pool_archive_adaptive",1);dict_set(cg,"pool_archive_split_rule",1);dict_set(cg,"practice_group_width",256);
            dict_set(cg,"pool_archive_value_gap",0.3);dict_set(cg,"pool_jitter",0);dict_set(cg,"pool_slow",0);dict_set(cg,"pool_archive_period",2);dict_set(cg,"pool_archive_survive",5);
            PoolEnvs ec;ec.open(&ci);auto& hc=*fpt_host;auto& tc=hc.teacher;Env& pc=ec.env[0];
            fpt_check(tc.archive_split_rule==1&&tc.archive_value_gap==0.3&&tc.archive_value_min==2,"critic split options not read");
            // Hand-placed states use 8-4's root (its area), so the real 1-1 play of test 4 never commits into their cells.
            const SmbLogic root=hc.runtime_bank[hc.game.roots[31]].scene.initial;const uint32_t area=fpt_archive_area(root.ram);
            auto at=[&](int x,int y){SmbLogic s=root;s.ram[0x6d]=(uint8_t)(x>>8);s.ram[0x86]=(uint8_t)x;s.ram[0xb5]=1;s.ram[0xce]=(uint8_t)y;return s;};
            auto put=[&](const SmbLogic& s,float v){*pc.archive_state=s;pc.archive_value=v;fpt_archive_commit(tc,&pc);};
            auto box=[&](int level,int x,int y){return smb_archive_box_key(area,level,x,y,256);};
            auto cell=[&](uint64_t key)->SmbArchiveCell&{return *tc.cells[tc.cell_index.at(key)];};
            auto slot_of=[&](const SmbArchiveCell& c,const SmbLogic& s){for(uint32_t k=0;k<c.filled;k++)if(pool_same(c.state[k],s))return (int)k;return -1;};
            auto refresh=[&]{tc.agent_steps+=1000;fpt_teacher_refresh_now();};
            const float nan=std::numeric_limits<float>::quiet_NaN();
            // 1. Two quadrants of box (0, 0) at 0.1, 0.1 and 0.9, 0.9 split (no attempts needed); values and generations
            //    land in the right children.
            const uint64_t A=box(0,0,0),a00=box(1,0,0),a10=box(1,128,0);
            put(at(10,10),.1f);put(at(20,20),.1f);put(at(200,20),.9f);put(at(210,30),.9f);
            fpt_check(cell(A).filled==4&&cell(A).value[0]==.1f&&cell(A).value[2]==.9f&&cell(A).gen[0]==1&&cell(A).gen[3]==1&&std::isnan(cell(A).value[4]),"commit did not store the value");
            // 2. No split: 0.5, 0.5 / 0.6, 0.6 (gap 0.1); one quadrant only; NaN values.
            const uint64_t B=box(0,512,0),C=box(0,768,0),D=box(0,1024,0);
            put(at(520,10),.5f);put(at(530,20),.5f);put(at(700,20),.6f);put(at(710,30),.6f);
            put(at(780,10),.1f);put(at(790,20),.1f);put(at(800,30),.9f);put(at(810,40),.9f);
            put(at(1030,10),nan);put(at(1040,20),nan);put(at(1200,20),nan);put(at(1210,30),nan);
            // A quadrant with one valued state does not count: box (0, 1280) has 0.1, 0.1 and a lone 0.9.
            const uint64_t E=box(0,1280,0);put(at(1290,10),.1f);put(at(1300,20),.1f);put(at(1480,20),.9f);put(at(1490,30),nan);
            refresh();
            fpt_check(cell(A).status==SMB_CELL_SPLIT&&cell(A).filled==0&&tc.archive_splits==1,"a cell with quadrant means 0.1 / 0.9 did not split");
            for(uint64_t k:{B,C,D,E})fpt_check(cell(k).status==SMB_CELL_ACTIVE&&cell(k).filled==4,"a cell split on a small gap, one quadrant, NaN values or a lone valued state");
            fpt_check(cell(a00).filled==2&&cell(a10).filled==2&&!tc.cell_index.count(box(1,0,128))&&!tc.cell_index.count(box(1,128,128)),"split children wrong");
            for(int k=0;k<2;k++)fpt_check(cell(a00).value[k]==.1f&&cell(a10).value[k]==.9f&&cell(a00).gen[k]==1&&cell(a10).gen[k]==1,"values or generations did not move to the right children");
            fpt_check(slot_of(cell(a00),at(10,10))>=0&&slot_of(cell(a10),at(210,30))>=0,"states did not move to the right children");
            {
                Dict metrics={};Log log={};log.n=1;puf_log(&log,&metrics);
                fpt_check(fabs(dict_get(&metrics,"pool_archive_split_gap")-0.8)<1e-6&&dict_get(&metrics,"pool_archive_splits")==1&&dict_find(&metrics,"pool_archive_valued")
                    &&dict_get(&metrics,"pool_archive_value_refreshes")==0,"critic split metrics wrong");
                dict_clear(&metrics);puf_log(&log,&metrics);fpt_check(dict_get(&metrics,"pool_archive_split_gap")==0,"split gap not restarted after a log");dict_clear(&metrics);
            }
            // 3. Children with means 0.50 and 0.70 do not merge (gap 0.2 >= 0.15); 0.50 and 0.55 merge back.
            for(int k=0;k<2;k++){cell(a00).value[k]=.5f;cell(a10).value[k]=.7f;}
            refresh();fpt_check(cell(A).status==SMB_CELL_SPLIT&&tc.archive_merges==0,"children 0.5 / 0.7 merged");
            for(int k=0;k<2;k++)cell(a10).value[k]=.55f;
            refresh();
            fpt_check(cell(A).status==SMB_CELL_ACTIVE&&cell(A).filled==4&&tc.archive_merges==1&&cell(a00).status==SMB_CELL_MERGED&&cell(a10).status==SMB_CELL_MERGED
                &&!cell(a00).filled&&!cell(a10).filled&&tc.archive_splits==1,"children 0.50 / 0.55 did not merge (or the parent split again)");
            {
                const std::vector<std::tuple<int,int,float>> merged_values={{10,10,.5f},{20,20,.5f},{200,20,.55f},{210,30,.55f}};
                for(const auto& [x,y,v]:merged_values) {
                    int k=slot_of(cell(A),at(x,y));fpt_check(k>=0&&cell(A).value[k]==v&&cell(A).gen[k]==2,"merged values did not move to the parent");
                }
            }
            // 4. Capture: real 1-1 play (every reset forced to the 1-1 start, no refresh); a snapshot waits, the next hook's
            //    value is its value, and its commit stores it. Without the hook a snapshot commits NaN.
            {
                uint32_t lcg=5;int checked=0,unvalued=0;float next=0.25f;std::vector<float> real(tc.cdf.begin(),tc.cdf.end());
                fpt_host->practice.max_frames=400;pool_force(0);puf_reset(&pc);pool_clear_scoring(pc);
                for(int round=0;round<20000&&(checked<3||unvalued<3);round++) {
                    bool hook=checked<3;
                    lcg=lcg*1664525u+1013904223u;ec.actions[0]=(float)((lcg>>8)%4?((lcg>>12)&1?35:34):(int)((lcg>>16)%64));
                    if(hook) {
                        int waited=pc.archive_value_wait;next+=0.0001f;ec.values[0]=next;fpt_cpu_step_values(&pc,1,&ec.values[0],&ec.rewards[0]);
                        fpt_check(!pc.archive_value_wait&&(!waited||pc.archive_value==next),"the hook did not deliver the snapshot's value");
                    } else pool_clear_scoring(pc);
                    uint64_t commits=tc.archive_commits;SmbLogic cand=*pc.archive_state;float value=pc.archive_value;
                    puf_step(&pc);
                    if(!ec.terminals[0]&&pc.archive_pending&&pc.archive_age==0)
                        fpt_check(pc.archive_value_wait==1&&std::isnan(pc.archive_value)&&pool_same(*pc.archive_state,*pc.state),"a snapshot did not wait for its value");
                    if(tc.archive_commits>commits) {
                        uint64_t key;int level;int64_t i=fpt_archive_locate(tc,cand.ram,&key,&level);fpt_check(i>=0,"committed snapshot has no cell");
                        const auto& c=*tc.cells[i];int k=slot_of(c,cand);fpt_check(k>=0&&c.stage==0,"committed snapshot not in its cell");
                        if(std::isnan(value)){fpt_check(!hook&&std::isnan(c.value[k]),"a snapshot without a delivered value did not commit NaN");unvalued++;}
                        else{fpt_check(c.value[k]==value,"commit did not store the delivered value");checked++;}
                    }
                }
                fpt_check(checked>=3&&unvalued>=3,"capture test saw too few commits");
                std::copy(real.begin(),real.end(),tc.cdf.begin());
                printf("critic capture: %d valued and %d unvalued commits checked\n",checked,unvalued);
            }
            // 5. Reset refresh: a reset from slot k, then the hook, writes slot k; an overwritten slot or a split cell gets
            //    nothing; a jittered start gets nothing.
            {
                refresh();pool_clear_scoring(pc);pc.archive_pending=0;
                const size_t ib=tc.cell_index.at(B);std::vector<float> real(tc.cdf.begin(),tc.cdf.end());
                auto reset_b=[&]{
                    pool_force(32+ib);uint32_t r=pc.episode.rng;smb_random(&r);uint32_t slot=smb_random(&r)%cell(B).filled;
                    puf_reset(&pc);pool_clear_scoring(pc);
                    fpt_check(pc.teacher_group==(int)(32+ib)&&pc.archive_ref_wait==1&&pc.archive_ref_cell==ib&&pc.archive_ref_slot==slot&&pc.archive_ref_gen==cell(B).gen[slot],
                        "a cell reset did not record its slot");
                    return slot;
                };
                auto hook=[&](float v){ec.values[0]=v;fpt_cpu_step_values(&pc,1,&ec.values[0],&ec.rewards[0]);fpt_check(!pc.archive_ref_wait,"refresh flag not cleared");};
                uint64_t refreshes=tc.archive_value_refreshes;
                uint32_t k=reset_b();hook(.77f);
                fpt_check(cell(B).value[k]==.77f&&tc.archive_value_refreshes==refreshes+1,"reset refresh did not write its slot");
                for(uint32_t j=0;j<cell(B).filled;j++)if(j!=k)fpt_check(cell(B).value[j]==.5f||cell(B).value[j]==.6f,"reset refresh wrote another slot");
                // Overwritten between the reset and the hook: the slot's new value stays.
                k=reset_b();while(cell(B).filled<SMB_ARCHIVE_RING)put(at(560+cell(B).filled,90),.2f);
                SmbLogic same=cell(B).state[k];put(same,.33f);fpt_check(cell(B).gen[k]!=pc.archive_ref_gen&&cell(B).value[k]==.33f,"test setup: slot not overwritten");
                hook(.99f);fpt_check(cell(B).value[k]==.33f&&tc.archive_value_refreshes==refreshes+1,"a refresh landed on an overwritten slot");
                // The cell split between the reset and the hook: nothing is written.
                k=reset_b();for(uint32_t j=0;j<cell(B).filled;j++){int x,y;fpt_archive_xy(cell(B).state[j].ram,&x,&y);cell(B).value[j]=x<640?0.f:1.f;}
                std::vector<float> before;for(uint32_t j=0;j<cell(B).filled;j++)before.push_back(cell(B).value[j]);
                refresh();fpt_check(cell(B).status==SMB_CELL_SPLIT,"test setup: B did not split");
                std::vector<float> children;for(uint64_t q:{box(1,512,0),box(1,640,0)})if(tc.cell_index.count(q))for(uint32_t j=0;j<cell(q).filled;j++)children.push_back(cell(q).value[j]);
                hook(.5f);
                std::vector<float> after;for(uint64_t q:{box(1,512,0),box(1,640,0)})if(tc.cell_index.count(q))for(uint32_t j=0;j<cell(q).filled;j++)after.push_back(cell(q).value[j]);
                fpt_check(children==after&&children.size()==before.size()&&tc.archive_value_refreshes==refreshes+1,"a refresh landed after its cell split");
                // Jitter (on a real 1-1 cell from test 4, whose states play): a start that played random frames refreshes
                // nothing; one that did not (or was undone) does. Values stay near the captured ones so nothing splits.
                size_t ic=tc.cells.size();
                for(size_t i=0;i<tc.cells.size()&&32+i<tc.groups.size();i++)if(tc.cells[i]->stage==0&&tc.cells[i]->status==SMB_CELL_ACTIVE&&tc.cells[i]->filled>0){ic=i;break;}
                fpt_check(ic<tc.cells.size(),"test setup: no grouped 1-1 cell");
                SmbArchiveCell& real_cell=*tc.cells[ic];hc.pool_jitter=60;int jittered=0,plain=0;
                for(int rep=0;rep<400&&(jittered<3||plain<3);rep++) {
                    pool_force(32+ic);uint32_t r=pc.episode.rng;smb_random(&r);uint32_t slot=smb_random(&r)%real_cell.filled;
                    puf_reset(&pc);pool_clear_scoring(pc);
                    SmbLogic want=real_cell.state[slot];want.instructions=0;want.fault=0;
                    float old=real_cell.value[slot];uint64_t n=tc.archive_value_refreshes;float v=.25f+.0001f*rep;
                    if(pool_same(*pc.state,want)){fpt_check(pc.archive_ref_wait==1,"an unjittered start did not ask for a refresh");hook(v);
                        fpt_check(real_cell.value[slot]==v&&tc.archive_value_refreshes==n+1,"an unjittered start was not refreshed");plain++;}
                    else{fpt_check(pc.archive_ref_wait==0,"a jittered start asked for a refresh");hook(v);
                        fpt_check(bitwise_same(real_cell.value[slot],old)&&tc.archive_value_refreshes==n,"a jittered start was refreshed");jittered++;}
                }
                fpt_check(jittered>=3&&plain>=3,"jitter test saw too few jittered or plain starts");
                hc.pool_jitter=0;
                // A level-start group never refreshes anything.
                pool_force(0);puf_reset(&pc);pool_clear_scoring(pc);fpt_check(pc.archive_ref_wait==0,"a level start asked for a refresh");
                std::copy(real.begin(),real.end(),tc.cdf.begin());refresh();
                printf("critic refresh: slot refresh, overwrite, split and %d jittered / %d plain starts checked\n",jittered,plain);
            }
            // 8. Sidecar: version 3 round-trips values (NaN included) and generations; a version 2 file loads with NaN values
            //    and generation 0; versions 1 and 4 are rejected.
            {
                const char* path="build/mario_sim/fpg/pool_critic_test.bin";{std::ofstream out(path);out<<"critic weights";}
                for(const char* suffix:{".teacher",".archive"})std::filesystem::remove(std::string(path)+suffix);
                fpt_cpu_save(path,&ci);
                std::vector<SmbArchiveCell> saved;for(const auto& c:tc.cells)saved.push_back(*c);
                ec.close();PoolEnvs ef;ef.open(&ci);auto& tf=fpt_host->teacher;fpt_check(tf.cells.empty(),"a fresh critic host is not empty");
                fpt_cpu_load(path,&ci);
                fpt_check(tf.cells.size()==saved.size(),"critic archive not restored");
                for(size_t i=0;i<saved.size();i++) {
                    const auto& a=saved[i];const auto& b=*tf.cells[i];
                    fpt_check(a.key==b.key&&a.filled==b.filled&&a.status==b.status&&a.level==b.level&&!memcmp(a.value,b.value,sizeof(a.value))&&!memcmp(a.gen,b.gen,sizeof(a.gen)),
                        "restored values or generations differ");
                    for(uint32_t s=0;s<a.filled;s++)fpt_same_state(a.state[s],b.state[s]);
                }
                std::string file=std::string(path)+".archive";std::vector<char> bytes;
                {std::ifstream in(file,std::ios::binary);bytes.assign(std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>());}
                uint32_t version;memcpy(&version,bytes.data()+4,4);fpt_check(version==3,"critic archive is not version 3");
                // The same cells as version 2: drop each cell's 64 value / generation bytes and rehash the payload.
                std::vector<char> v2;{
                    SmbArchiveSavedHeader hd;memcpy(&hd,bytes.data(),sizeof(hd));std::vector<uint8_t> payload;size_t at=sizeof(hd);
                    for(uint32_t i=0;i<hd.cells;i++) {
                        uint32_t filled;memcpy(&filled,bytes.data()+at+12,4);
                        payload.insert(payload.end(),bytes.begin()+at,bytes.begin()+at+32);at+=96;
                        payload.insert(payload.end(),bytes.begin()+at,bytes.begin()+at+filled*sizeof(SmbLogic));at+=filled*sizeof(SmbLogic);
                    }
                    fpt_check(at==bytes.size(),"test setup: version 3 layout");
                    hd.version=2;hd.payload_hash=smb_bank_hash(1469598103934665603ull,payload.data(),payload.size());
                    v2.resize(sizeof(hd)+payload.size());memcpy(v2.data(),&hd,sizeof(hd));memcpy(v2.data()+sizeof(hd),payload.data(),payload.size());
                }
                auto write=[&](const std::vector<char>& b){std::ofstream out(file,std::ios::binary);out.write(b.data(),(std::streamsize)b.size());};
                write(v2);auto old=smb_read_archive(path,tf.archive_capacity,256,3);
                fpt_check(old.size()==saved.size(),"a version 2 archive was rejected");
                for(size_t i=0;i<old.size();i++){
                    fpt_check(old[i]->key==saved[i].key&&old[i]->filled==saved[i].filled,"version 2 cells differ");
                    for(int k=0;k<SMB_ARCHIVE_RING;k++)fpt_check(std::isnan(old[i]->value[k])&&old[i]->gen[k]==0,"a version 2 archive loaded values");
                }
                auto rejects=[&](std::vector<char> b,const char* why){write(b);bool threw=false;try{smb_read_archive(path,tf.archive_capacity,256,3);}catch(const std::exception&){threw=true;}fpt_check(threw,why);};
                for(uint32_t wrong:{1u,4u}){auto b=bytes;memcpy(b.data()+4,&wrong,4);rejects(b,"an archive with a wrong version accepted");}
                {auto b=bytes;b.pop_back();rejects(b,"truncated version 3 archive accepted");}
                write(bytes);fpt_check(smb_read_archive(path,tf.archive_capacity,256,3).size()==saved.size(),"intact version 3 archive rejected");
                printf("critic sidecar: %zu cells with values and generations round-trip; version 2 loads unvalued; versions 1 and 4 rejected\n",saved.size());
                ef.close();
                for(const char* suffix:{"",".teacher",".archive"})std::filesystem::remove(std::string(path)+suffix);
            }
            puf_ini_free(&ci);
        }
        // 11. Slot reuse (game.pool_archive_reuse = 1, REUSE_SPEC.md). Critic-rule hosts with hand-placed 8-4 states, so
        //     values split and merge cells at the next refresh: merged children's slots are the free list and the next new
        //     cell takes one; its group gets the new key and fresh statistics at the next refresh (probability 0 before);
        //     a parent re-split after a child's slot was reused makes a fresh child, from free slots even at the cap; at
        //     max_cells = 64 cells keep coming while merges free slots; a pending value refresh to a reused slot is
        //     ignored; the sidecars round-trip.
        {
            auto reuse_ini=[&](int reuse,int max_cells) {
                Ini x=pool_ini("game",1,1,bank_path);auto* g=puf_ini_section(&x,"game",0);
                dict_set(g,"pool_archive",1);dict_set(g,"pool_archive_adaptive",1);dict_set(g,"pool_archive_split_rule",1);dict_set(g,"practice_group_width",256);
                dict_set(g,"pool_archive_value_gap",0.3);dict_set(g,"pool_jitter",0);dict_set(g,"pool_slow",0);
                dict_set(g,"pool_archive_reuse",reuse);dict_set(g,"pool_archive_max_cells",max_cells);return x;
            };
            // Every slot: cell_index maps its key to it; the free list is exactly the merged cells, once each; a retired cell
            // is empty; a grouped slot not waiting for its rekey has its cell's key, area, x0 as section and stage.
            auto check_slots=[](SmbTeacherHost& t) {
                std::set<uint32_t> free(t.archive_free.begin(),t.archive_free.end());
                fpt_check(free.size()==t.archive_free.size()&&t.cell_index.size()==t.cells.size(),"a slot is free twice, or cell_index and cells differ");
                for(size_t i=0;i<t.cells.size();i++) {
                    const auto& c=*t.cells[i];
                    fpt_check(t.cell_index.at(c.key)==i&&(c.status==SMB_CELL_MERGED&&t.archive_reuse)==(free.count((uint32_t)i)>0)&&(c.status==SMB_CELL_ACTIVE||!c.filled),
                        "slot identity or free list wrong");
                    bool pending=i<t.archive_rekey_flag.size()&&t.archive_rekey_flag[i];
                    if(32+i>=t.groups.size()||pending)continue;
                    const auto& g=t.groups[32+i];
                    fpt_check(g.key==c.key&&g.area==(uint32_t)(c.key>>32)&&g.section==c.x0&&g.level==(int)c.stage&&t.area[32+i]==g.area&&t.section[32+i]==g.section,
                        "a slot's group does not match its cell");
                }
            };
            // Rules and the default.
            {
                Ini x=pool_ini("game",1,1,bank_path);auto* g=puf_ini_section(&x,"game",0);dict_set(g,"pool_archive",1);dict_set(g,"pool_archive_adaptive",1);
                PoolEnvs e;e.open(&x);auto& t=fpt_host->teacher;fpt_check(t.archive_reuse==0&&t.archive_free.empty(),"slot reuse is not off by default");
                Dict metrics={};Log log={};log.n=1;puf_log(&log,&metrics);
                fpt_check(!dict_find(&metrics,"pool_archive_free")&&!dict_find(&metrics,"pool_archive_reused"),"reuse metrics logged with reuse off");dict_clear(&metrics);
                e.close();puf_ini_free(&x);
                bool threw=false;
                {Ini y=pool_ini("game",1,1,bank_path);auto* h=puf_ini_section(&y,"game",0);dict_set(h,"pool_archive",1);dict_set(h,"pool_archive_reuse",1);
                 try{PoolEnvs f;f.open(&y);f.close();}catch(const std::exception&){threw=true;}pool_reset_host();puf_ini_free(&y);}
                fpt_check(threw,"pool_archive_reuse accepted without adaptive cells");
            }
            Ini ri=reuse_ini(1,16384);PoolEnvs er;er.open(&ri);auto& hr=*fpt_host;auto& tr=hr.teacher;Env& pr=er.env[0];const size_t S3=tr.stride;
            fpt_check(tr.archive_reuse==1&&tr.archive_free.empty()&&tr.archive_reused==0&&tr.archive_split_rule==1,"slot reuse options not read");
            const SmbLogic root=hr.runtime_bank[hr.game.roots[31]].scene.initial;const uint32_t area=fpt_archive_area(root.ram);
            auto at=[&](int x,int y){SmbLogic s=root;s.ram[0x6d]=(uint8_t)(x>>8);s.ram[0x86]=(uint8_t)x;s.ram[0xb5]=1;s.ram[0xce]=(uint8_t)y;return s;};
            auto put=[&](const SmbLogic& s,float v){*pr.archive_state=s;pr.archive_value=v;fpt_archive_commit(tr,&pr);};
            auto box=[&](int level,int x,int y){return smb_archive_box_key(area,level,x,y,256);};
            auto idx=[&](uint64_t key){return (size_t)tr.cell_index.at(key);};
            auto cell=[&](uint64_t key)->SmbArchiveCell&{return *tr.cells[idx(key)];};
            auto holds=[&](const SmbArchiveCell& c,const SmbLogic& s){for(uint32_t k=0;k<c.filled;k++)if(pool_same(c.state[k],s))return true;return false;};
            auto refresh=[&]{tr.agent_steps+=1000;fpt_teacher_refresh_now();check_slots(tr);};
            auto outcomes=[&](size_t slot,uint32_t n,uint32_t w){size_t g=32+slot;tr.counters[S3+g]+=n;tr.counters[2*S3+g]+=w;};
            // Four states of the level-0 box at x0: two in its upper-left quadrant with value `left`, two in its upper-right.
            auto two=[&](int x0,float left,float right){put(at(x0+10,10),left);put(at(x0+20,20),left);put(at(x0+200,20),right);put(at(x0+210,30),right);};
            auto slots=[](std::initializer_list<size_t> l){std::vector<uint32_t> v;for(size_t i:l)v.push_back((uint32_t)i);return v;};
            // 1. A and P split, their children merge back: the four child slots are the free list (in merge order); the next
            //    new cell takes the last one, cell_index maps its key there and drops the old one, and no slot is added.
            const uint64_t A=box(0,0,0),a00=box(1,0,0),a10=box(1,128,0),P=box(0,1024,0),p00=box(1,1024,0),p10=box(1,1152,0);
            two(0,.1f,.9f);two(1024,.1f,.9f);refresh();
            fpt_check(cell(A).status==SMB_CELL_SPLIT&&cell(P).status==SMB_CELL_SPLIT&&tr.cells.size()==6&&tr.archive_free.empty(),"test setup: A and P did not split");
            const size_t ia00=idx(a00),ia10=idx(a10),ip00=idx(p00),ip10=idx(p10);
            // The old cells' groups get statistics (attempts, a value-error score) that the reused slots must not keep.
            outcomes(ia00,10,4);outcomes(ia10,10,4);outcomes(ip10,10,6);tr.pool_sum[32+ip10]+=5*1048576ull;tr.pool_steps[32+ip10]+=10;
            for(int k=0;k<2;k++){cell(a10).value[k]=.1f;cell(p10).value[k]=.1f;}
            refresh();
            fpt_check(cell(A).status==SMB_CELL_ACTIVE&&cell(P).status==SMB_CELL_ACTIVE&&tr.archive_merges==2&&tr.cells.size()==6,"test setup: children did not merge");
            fpt_check(tr.archive_free==slots({ia00,ia10,ip00,ip10}),"merged children's slots are not the free list");
            fpt_check(tr.groups[32+ip10].attempts==10&&tr.pool_seen[32+ip10]&&tr.groups[32+ia00].attempts==10&&tr.groups[32+ia10].attempts==10,"test setup: old groups have no statistics");
            {
                Dict metrics={};Log log={};log.n=1;puf_log(&log,&metrics);
                fpt_check(dict_get(&metrics,"pool_archive_free")==4&&dict_get(&metrics,"pool_archive_reused")==0&&dict_get(&metrics,"pool_archive_dropped")==0,"reuse metrics wrong");dict_clear(&metrics);
            }
            // 5 (set up): an env holds a value refresh of p10's slot 0 from before the merge.
            uint32_t old_gen[SMB_ARCHIVE_RING];memcpy(old_gen,tr.cells[ip10]->gen,sizeof(old_gen));
            pr.archive_ref_cell=(uint32_t)ip10;pr.archive_ref_slot=0;pr.archive_ref_gen=old_gen[0];pr.archive_ref_wait=1;
            const uint64_t N=box(0,512,0);put(at(600,40),.5f);
            const SmbArchiveCell& n=*tr.cells[ip10];
            fpt_check(tr.cells.size()==6&&idx(N)==ip10&&!tr.cell_index.count(p10)&&tr.archive_reused==1&&tr.archive_free==slots({ia00,ia10,ip00}),
                "the new cell did not take the last freed slot");
            fpt_check(n.key==N&&n.status==SMB_CELL_ACTIVE&&n.level==0&&n.x0==512&&n.y0==0&&n.stage==31&&n.filled==1&&n.value[0]==.5f&&holds(n,at(600,40))
                &&n.gen[0]==old_gen[0]+2&&tr.archive_rekey==slots({ip10}),"the reused slot was not made a new cell");
            for(int k=1;k<SMB_ARCHIVE_RING;k++)fpt_check(std::isnan(n.value[k])&&n.gen[k]==old_gen[k]+1,"a reused slot's values or generations were not reset");
            // 5. The pending value refresh is ignored (the reused slot's generations moved on).
            {
                uint64_t r=tr.archive_value_refreshes;float v=.77f;fpt_cpu_step_values(&pr,1,&v,&er.rewards[0]);pool_clear_scoring(pr);
                fpt_check(!pr.archive_ref_wait&&n.value[0]==.5f&&tr.archive_value_refreshes==r,"a pending value refresh landed on a reused slot");
            }
            // 2. Before the refresh the slot's group still has the old key and probability 0 (a flat CDF step, never sampled),
            //    and in-flight steps of the old cell arrive on its counters; after it the group is the new cell's, fresh, and
            //    none of those steps were credited.
            const size_t gn=32+ip10;
            fpt_check(tr.groups[gn].key==p10&&!tr.groups[gn].eligible&&tr.groups[gn].prob==0&&tr.cdf[gn]==tr.cdf[gn-1],"a reused slot is sampleable before its rekey");
            tr.counters[gn]+=2;outcomes(ip10,3,1);tr.counters[3*S3+gn]+=7;tr.pool_sum[gn]+=3*1048576ull;tr.pool_steps[gn]+=4;
            {
                Env& q=er.env[1];
                for(int k=0;k<2000;k++){puf_reset(&q);pool_clear_scoring(q);fpt_check(q.teacher_group!=(int)gn,"a reused slot was sampled before its rekey");}
            }
            refresh();
            {
                const auto& g=tr.groups[gn];
                fpt_check(g.key==N&&g.area==(uint32_t)(N>>32)&&g.section==512&&g.level==31&&tr.area[gn]==g.area&&tr.section[gn]==512&&g.eligible&&g.prob>0&&tr.archive_rekey.empty(),
                    "the reused slot's group was not rekeyed");
                fpt_check(g.attempts==0&&g.wins==0&&g.fast==0&&g.slow==0&&g.deaths==0&&g.death_stamp==0&&g.last_selected==0&&!tr.pool_seen[gn]&&tr.pool_score[gn]==0,
                    "the reused slot's group is not fresh (or the old cell's last steps were credited)");
            }
            outcomes(ip10,20,5);refresh();fpt_check(tr.groups[gn].attempts==20,"the reused slot's group does not count its own outcomes");
            // 3. P re-split after p10's slot was reused, at the cap (no slot may be appended): P's own merged child p00 is made
            //    active again and is not a free slot for the missing p10, so with p00 as the only free slot P cannot split;
            //    with a00 and a10 free as well it splits, p10 taking a10's slot with a fresh group.
            for(uint32_t k=0;k<cell(P).filled;k++){int x,y;fpt_archive_xy(cell(P).state[k].ram,&x,&y);if(x>=1152)cell(P).value[k]=.9f;}
            {
                const std::vector<uint32_t> keep=tr.archive_free;const uint64_t splits=tr.archive_splits;
                tr.archive_free=slots({ip00});tr.archive_capacity=tr.cells.size();tr.agent_steps+=1000;fpt_teacher_refresh_now();
                fpt_check(cell(P).status==SMB_CELL_ACTIVE&&tr.archive_splits==splits&&tr.archive_free==slots({ip00}),"a split counted its own merged child as a free slot");
                tr.archive_free=keep;refresh();
                fpt_check(cell(P).status==SMB_CELL_SPLIT&&tr.archive_splits==splits+1&&tr.cells.size()==6,"P did not split again into free slots at the cap");
            }
            tr.archive_capacity=tr.archive_max_cells-32;
            fpt_check(idx(p00)==ip00&&idx(p10)==ia10&&!tr.cell_index.count(a10)&&tr.archive_free==slots({ia00})&&tr.archive_reused==2,"the re-split did not reuse its own child and a free slot");
            {
                const auto& c0=cell(p00);const auto& c1=cell(p10);
                fpt_check(c0.status==SMB_CELL_ACTIVE&&c0.filled==2&&holds(c0,at(1034,10))&&holds(c0,at(1044,20))&&c1.status==SMB_CELL_ACTIVE&&c1.level==1&&c1.x0==1152&&c1.y0==0
                    &&c1.filled==2&&holds(c1,at(1224,20))&&holds(c1,at(1234,30)),"the re-split's states landed in the wrong children");
                for(int k=0;k<2;k++)fpt_check(c0.value[k]==.1f&&c1.value[k]==.9f,"the re-split's values landed in the wrong children");
                const auto& g=tr.groups[32+ia10];
                fpt_check(g.key==p10&&g.section==1152&&g.attempts==0&&g.eligible&&g.prob>0&&!tr.pool_seen[32+ia10],"the re-split's reused child group is not fresh");
            }
            printf("slot reuse: merge frees 4 slots, a new cell and a re-split's child take them (2 reused), rekeyed fresh groups, a stale value refresh ignored\n");
            // 6. Sidecars. P merges again (free: a00, p00, then p10's slot 3), and a new cell M takes slot 3 after the
            //    refresh, so it is saved while its rekey is pending; the .teacher file then holds slot 3 as M with fresh
            //    statistics. Reloaded: the same cells, statuses, keys, values and generations; the free list (as a set);
            //    every group's key and statistics.
            {
                outcomes(ia10,8,2);for(int k=0;k<2;k++)cell(p10).value[k]=.1f;refresh();
                fpt_check(cell(P).status==SMB_CELL_ACTIVE&&tr.archive_free==slots({ia00,ip00,ia10})&&tr.groups[32+ia10].attempts==8,"test setup: P did not merge again");
                const uint64_t M=box(0,1536,0);put(at(1600,40),.4f);
                fpt_check(idx(M)==ia10&&tr.archive_rekey==slots({ia10})&&tr.groups[32+ia10].key==p10,"test setup: M did not take slot 3");
                const char* path="build/mario_sim/fpg/pool_reuse_test.bin";{std::ofstream out(path);out<<"reuse weights";}
                for(const char* suffix:{".teacher",".archive"})std::filesystem::remove(std::string(path)+suffix);
                fpt_cpu_save(path,&ri);
                std::vector<SmbArchiveCell> saved;for(const auto& c:tr.cells)saved.push_back(*c);
                std::set<uint32_t> free_saved(tr.archive_free.begin(),tr.archive_free.end());
                std::vector<TeacherGroup> expect=tr.groups;{auto& x=expect[32+ia10];x.key=M;x.attempts=x.wins=0;x.fast=x.slow=0;}
                {
                    auto teacher=smb_read_teacher(path,hr.practice_bank_hash,tr.archive_max_cells);
                    fpt_check(teacher.size()==tr.groups.size()&&teacher[32+ia10].key==M&&teacher[32+ia10].attempts==0&&teacher[32+ia00].key==a00&&teacher[32+ia00].attempts==10,
                        "the teacher sidecar did not save the pending slot as its new cell with fresh statistics");
                }
                er.close();PoolEnvs es;es.open(&ri);auto& ts=fpt_host->teacher;fpt_check(ts.cells.empty()&&ts.archive_free.empty(),"a fresh reuse host is not empty");
                fpt_cpu_load(path,&ri);check_slots(ts);
                fpt_check(ts.cells.size()==saved.size()&&ts.groups.size()==expect.size()&&ts.archive_rekey.empty(),"reuse archive not restored");
                for(size_t i=0;i<saved.size();i++) {
                    const auto& a=saved[i];const auto& b=*ts.cells[i];
                    fpt_check(a.key==b.key&&a.stage==b.stage&&a.filled==b.filled&&a.x0==b.x0&&a.y0==b.y0&&a.level==b.level&&a.status==b.status&&ts.cell_index.at(a.key)==i
                        &&!memcmp(a.value,b.value,sizeof(a.value))&&!memcmp(a.gen,b.gen,sizeof(a.gen)),"a restored reuse cell differs");
                    for(uint32_t s=0;s<a.filled;s++)fpt_same_state(a.state[s],b.state[s]);
                }
                fpt_check(std::set<uint32_t>(ts.archive_free.begin(),ts.archive_free.end())==free_saved&&free_saved==std::set<uint32_t>{(uint32_t)ia00,(uint32_t)ip00},"the free list was not rebuilt");
                for(size_t g=0;g<expect.size();g++)
                    fpt_check(ts.groups[g].key==expect[g].key&&ts.groups[g].attempts==expect[g].attempts&&ts.groups[g].wins==expect[g].wins,"restored statistics went to the wrong group");
                {
                    std::string file=std::string(path)+".archive";std::ifstream in(file,std::ios::binary);uint32_t head[2]={};in.read((char*)head,8);
                    fpt_check(head[1]==3,"the reuse archive is not version 3");
                }
                printf("reuse sidecar: %zu cells, statuses, keys and %zu free slots round-trip; the pending slot saved as its new cell\n",saved.size(),free_saved.size());
                es.close();
                for(const char* suffix:{"",".teacher",".archive"})std::filesystem::remove(std::string(path)+suffix);
            }
            puf_ini_free(&ri);
            // 4. pool_archive_max_cells = 64 (32 cells): box after box gets four states that split it (0.1 / 0.9), and the two
            //    children are merged back (0.1). With reuse every cell after the first box takes a freed slot, so boxes keep
            //    being made past 32 cells and a cell is dropped only when live cells + split parents fill the cap; without
            //    reuse the cap stops them at 32 slots as before.
            size_t made[2]={};
            for(int reuse=1;reuse>=0;reuse--) {
                Ini mi=reuse_ini(reuse,64);PoolEnvs em;em.open(&mi);auto& hm=*fpt_host;auto& tm=hm.teacher;Env& pm=em.env[0];
                const SmbLogic r=hm.runtime_bank[hm.game.roots[31]].scene.initial;
                auto at2=[&](int x,int y){SmbLogic s=r;s.ram[0x6d]=(uint8_t)(x>>8);s.ram[0x86]=(uint8_t)x;s.ram[0xb5]=1;s.ram[0xce]=(uint8_t)y;return s;};
                auto box2=[&](int level,int x){return smb_archive_box_key(area,level,x,0,256);};
                auto refresh2=[&]{tm.agent_steps+=1000;fpt_teacher_refresh_now();check_slots(tm);};
                size_t after_cap=0,live_at_drop=0;
                for(int b=0;b<40;b++) {
                    const int x0=256*b;const bool full=tm.cells.size()>=tm.archive_capacity;
                    const std::tuple<int,int,float> states[4]={{10,10,.1f},{20,20,.1f},{200,20,.9f},{210,30,.9f}};
                    for(const auto& [dx,y,v]:states) {
                        uint64_t dropped=tm.archive_dropped;*pm.archive_state=at2(x0+dx,y);pm.archive_value=v;fpt_archive_commit(tm,&pm);
                        if(tm.archive_dropped>dropped) {
                            size_t live=0;for(const auto& c:tm.cells)live+=c->status!=SMB_CELL_MERGED;
                            fpt_check(!reuse||live>=tm.archive_capacity,"a new cell was dropped while a slot was free or under the cap");if(!live_at_drop)live_at_drop=live;
                        }
                    }
                    if(full&&tm.cell_index.count(box2(0,x0)))after_cap++;
                    refresh2();
                    if(tm.cell_index.count(box2(0,x0))&&tm.cells[tm.cell_index.at(box2(0,x0))]->status==SMB_CELL_SPLIT) {
                        for(int q=0;q<2;q++){auto& c=*tm.cells[tm.cell_index.at(box2(1,x0+128*q))];for(uint32_t k=0;k<c.filled;k++)c.value[k]=.1f;}
                        refresh2();
                    }
                }
                made[reuse]=tm.cells.size()+tm.archive_reused;
                fpt_check(tm.cells.size()==32&&tm.archive_dropped>0,"max_cells = 64 did not end with 32 slots and drops");
                if(reuse)fpt_check(live_at_drop==32&&after_cap>=1&&tm.archive_reused>0&&made[1]>32,"with reuse the cap is not 32 live cells and split parents");
                else fpt_check(live_at_drop<32&&after_cap==0&&tm.archive_reused==0&&tm.archive_free.empty()&&made[0]==32,"without reuse cells were made past the cap");
                if(!reuse)printf("reuse cap: without reuse the first drop came at %zu live cells (merged slots dead)\n",live_at_drop);
                em.close();puf_ini_free(&mi);
            }
            printf("reuse cap: max_cells=64 makes %zu cells with reuse, %zu without\n",made[1],made[0]);
        }
        puts("PASS pool groups, level-start resets, attempts, value scoring, PLR refresh, metrics, frame skip, defaults and rules, archive, adaptive cells, critic split, max_cells, slot reuse");
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"pool test: %s\n",e.what());return 1;}
}
