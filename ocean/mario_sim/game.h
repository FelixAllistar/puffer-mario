#pragma once
#include "task.h"

// Fixed actor pools make fraction a share of simulation frames, independent of
// the very different lengths of full-game and FPG episodes.
struct SmbGameConfig {
    float fpg_fraction=1,clear_reward=1,time_bonus=.1f,death_penalty=0;
    int max_frames=108000,fixed_stage=-1,terminate_on_clear=0,time_target=1800;
    int reward_on_exit=1;
    int checkpoint_distance=128;
    float checkpoint_reward=.025f;
    uint32_t roots[32]={};
    // progress_cap: largest reward x (game.progress_cap). exit_reward: paid by smb_after_frame for a forward
    // pipe/room exit onto new ground (game.exit_reward; teacher on only).
    int progress_cap=3400;
    float exit_reward=0;
    // frame_skip: game frames per policy decision (game.frame_skip, 1..8; CPU simulator and sim2rom only).
    int frame_skip=1;
    // warp_pay (game.warp_pay, 0 = off): the share of a perfect clear (clear_reward + time_bonus) a warp is paid for
    // every level it skips; 1 = the whole of it.
    float warp_pay=0;
    // glitch_pay (game.glitch_pay, 0 = off): paid on reaching a world that does not exist (stage >= 32, the minus
    // world), which then ends the episode as a success; off, such a jump ends it as lost with no pay.
    float glitch_pay=0;
    // hit_penalty (game.hit_penalty, 0 = off): taken off the reward on the frame a big or fire Mario is hit.
    float hit_penalty=0;
};
struct SmbProgressFrontier {uint32_t key;int x;};
struct SmbGameProgress {
    uint32_t rewarded_levels;
    int stage,mode,lives,level_start,clears,deaths,routine;
    int progress_pixels,checkpoints,frontier_count,last_x,tracking;
    uint32_t exited_levels;
    int flag_contacts,level_exits;
    uint32_t last_key;
    SmbProgressFrontier frontiers[256];
    // raw_x: uncapped x of the last tracked frame. maze_loops: same-area drops of at least SMB_LOOP_DROP px
    // between two consecutive tracked frames (the 4-4/7-4/8-4 castle loop-back), as retro's RETRO_LOOP_DROP.
    int raw_x,maze_loops;
    // arrival: set on every tracked frame. 0 for a continuous step or an arrival behind the area's frontier,
    // the new pixels past the old frontier for a non-continuous arrival, -1 for the first arrival in an area.
    int arrival;
    // forward_exits: exit rewards paid this episode (smb_after_frame, teacher on).
    int forward_exits;
    // hits: frames on which the game entered its injury routine (a big or fire Mario was hit). power_drops: frames
    // on which the power state fell to small with no life lost, the same event counted a second way. power: the
    // power state of the last frame.
    int hits,power_drops,power;
};
enum {SMB_LOOP_DROP=900};
// Signed player x: a loop-back with Player_PageLoc below 4 wraps the page byte, so pages 0x80..0xFF are negative.
SMB_HD int smb_game_x(const uint8_t* m) {int x=m[0x6d]*256+m[0x86];return x>=0x8000?x-65536:x;}
// Live gameplay in a loaded area of a real stage, with Mario on screen: the frames progress is tracked on.
SMB_HD bool smb_game_tracked(const uint8_t* m) {
    int stage=m[0x75f]*4+m[0x75c],data=m[0xe7]+256*m[0xe8];
    return !(stage>=32||data<0x8000||m[0x770]!=1||m[0x772]!=3||m[0xe]!=8||m[0xb5]>1);
}
// Keep each loaded area's furthest position for the whole natural-life episode.
// The ROM's area data pointer identifies geometry; destination $0750 can change
// before Mario actually enters a pipe and must not identify the current area.
SMB_HD int smb_game_track_progress(const SmbLogic* s,SmbGameProgress* p,const SmbGameConfig* c) {
    const auto* m=s->ram;
    int stage=m[0x75f]*4+m[0x75c],data=m[0xe7]+256*m[0xe8];
    if(!smb_game_tracked(m)) {
        p->tracking=0;return 0;
    }
    uint32_t key=((uint32_t)stage<<16)|(uint32_t)data;
    int raw=smb_game_x(m);   // signed, uncapped
    if(p->tracking&&p->last_key==key&&p->raw_x-raw>=SMB_LOOP_DROP)p->maze_loops++;
    p->raw_x=raw;
    // Reward x: the signed position clamped to 0..progress_cap (a wrapped page reads as 0, as in retro).
    int x=raw<0?0:raw>c->progress_cap?c->progress_cap:raw;
    // First arrival (including respawn/pipe exit) establishes a baseline, never
    // rewards teleport distance. Large same-area jumps also establish a baseline.
    bool continuous=p->tracking&&p->last_key==key&&x-p->last_x<=16;
    p->tracking=1;p->last_key=key;p->last_x=x;p->arrival=0;
    for(int i=0;i<p->frontier_count;i++)if(p->frontiers[i].key==key) {
        int novel=x>p->frontiers[i].x?x-p->frontiers[i].x:0;
        if(x>p->frontiers[i].x)p->frontiers[i].x=x;
        if(!continuous){p->arrival=novel;return 0;}
        p->progress_pixels+=novel;
        int total=p->progress_pixels/c->checkpoint_distance,earned=total-p->checkpoints;
        p->checkpoints=total;return earned;
    }
    // If capacity is exhausted, suppress untracked-area rewards instead of
    // evicting old frontiers and allowing repeat collection.
    if(p->frontier_count<256){p->frontiers[p->frontier_count++]={key,x};p->arrival=-1;}
    return 0;
}
SMB_HD int smb_fpg_actor(int actor,int count,const SmbGameConfig* c) {
    int fpg=(int)(count*c->fpg_fraction+.5f);
    return actor>=count-fpg;
}
SMB_HD int smb_game_reset(SmbLogic* s,SmbEpisode* e,SmbGameProgress* p,
        const SmbGameConfig* c,const SmbBankEntry* bank) {
    int stage=c->fixed_stage<0?(int)(smb_random(&e->rng)%32):c->fixed_stage;
    e->scene=c->roots[stage];e->world=0;
    int fault=smb_generate(s,&bank[e->scene].scene,&e->rng,0);
    e->frames=0;e->status=SMB_EPISODE_ACTIVE;e->episode_return=0;e->episodes++;
    e->start_world=s->ram[0x75f];e->start_level=s->ram[0x75c];
    *p={};p->stage=stage;p->mode=s->ram[0x770];p->lives=s->ram[0x75a];p->routine=s->ram[0xe];
    smb_game_track_progress(s,p,c);
    return fault;
}
SMB_HD float smb_game_after_frame(const SmbLogic* s,SmbEpisode* e,
        SmbGameProgress* p,const SmbGameConfig* c) {
    const auto* m=s->ram;e->frames++;
    int stage=m[0x75f]*4+m[0x75c];
    bool victory=p->mode!=2&&m[0x770]==2;
    bool flag=(m[0xe]==4||m[0xe]==5)&&(p->routine!=4&&p->routine!=5);
    // A jump to a world that does not exist (a wrong warp such as 1-2's minus world: stage >= 32) is not a clear:
    // no exit, no reward, and the episode ends as lost on this frame.
    bool glitch=stage>p->stage&&stage>=32;
    bool wrong_mw_exit=(c->glitch_pay>0&&p->stage==1&&stage>p->stage&&!glitch&&!victory);
    bool wrong_any_exit=wrong_mw_exit||(c->warp_pay>0&&stage>p->stage&&!glitch&&!victory&&((p->stage==1&&stage!=12)||(p->stage==13&&stage!=28)));
    bool exited=victory||(stage>p->stage&&!glitch&&!wrong_any_exit);
    if(flag)p->flag_contacts++;
    if(exited&&p->stage>=0&&p->stage<32&&!(p->exited_levels&(1u<<p->stage))) {
        p->exited_levels|=1u<<p->stage;p->level_exits++;
    }
    bool clear=exited||(!c->reward_on_exit&&flag);
    float cp=(c->warp_pay>0&&p->stage==13&&c->checkpoint_reward>0.005f)?0.005f:c->checkpoint_reward;
    float reward=cp*smb_game_track_progress(s,p,c);
    if(clear&&p->stage>=0&&p->stage<32&&!(p->rewarded_levels&(1u<<p->stage))) {
        p->rewarded_levels|=1u<<p->stage;p->clears++;
        int elapsed=e->frames-p->level_start;
        float speed=elapsed>c->time_target?(float)c->time_target/elapsed:1;
        reward+=c->clear_reward+c->time_bonus*speed;
        if(c->warp_pay&&stage>p->stage+1)for(int k=p->stage+1;k<stage&&k<32;k++)if(!(p->rewarded_levels&(1u<<k))) {
            p->rewarded_levels|=1u<<k;p->clears++;reward+=c->warp_pay*(c->clear_reward+c->time_bonus);   // a skipped level: that share of a perfect clear
        }
        if(c->terminate_on_clear)e->status=SMB_EPISODE_SUCCESS;
    }
    bool lost_life=p->lives!=255&&(m[0x75a]==255||m[0x75a]<p->lives);
    if(lost_life) {
        p->deaths++;reward-=c->death_penalty;
    }
    if(m[0xe]==10&&p->routine!=10){p->hits++;reward-=c->hit_penalty;}
    if(!lost_life&&p->power>0&&m[0x756]==0)p->power_drops++;
    // Castle victory mode occurs in every world. Only 8-4 is a game win.
    if(victory&&p->stage==31)e->status=SMB_EPISODE_SUCCESS;
    if(!e->status&&glitch&&c->glitch_pay>0){reward+=c->glitch_pay;e->status=SMB_EPISODE_SUCCESS;}
    if(!e->status&&(glitch||wrong_any_exit))e->status=SMB_EPISODE_DEAD;
    if(!e->status&&(m[0x75a]==255||m[0x770]==3))e->status=SMB_EPISODE_DEAD;
    if(!e->status&&e->frames>=c->max_frames)e->status=SMB_EPISODE_TIMEOUT;
    if(stage!=p->stage)p->level_start=e->frames;
    p->stage=stage;p->mode=m[0x770];p->lives=m[0x75a];p->routine=m[0xe];p->power=m[0x756];
    e->episode_return+=reward;return reward;
}
