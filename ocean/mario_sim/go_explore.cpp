// Go-Explore Phase 1 on the recompiled game (Ecoffet et al. 2019, "Go-Explore: a New Approach for Hard-Exploration
// Problems", arXiv 1901.10995: Section 2.1 and Appendices A.5, A.6). No policy and no network: random exploration from
// restored states only.
//
// Each of the 32 levels is its own problem with its own archive, started from the level's root state (the trainer's
// level start, game.reset_bank). One iteration of a level:
//   1. choose `batch` cells from the archive, with replacement, with probability proportional to CellScore (A.5);
//   2. restore each chosen cell's saved state (Section 2.1.3);
//   3. explore from it with random actions for up to 100 decisions, repeating the previous action with probability 0.95
//      at each decision (Section 2.1.4); the episode's end stops it, and the decision that ended it gives no cell;
//   4. update the archive (Section 2.1.5): an unseen cell is added with its state, trajectory, score and length; a known
//      cell takes a better trajectory (higher score, or the same score in fewer decisions), which resets its "times
//      chosen" and "times chosen since new" (not "times seen").
// Cells use domain knowledge as in the paper (Section 2.1.1): Mario's x and y in 16 x 16 px squares, the area (stage
// and the ROM's area data pointer, the "room") and his power-up state (small, big, fire: the paper's held keys). All of
// it is on screen. Selection (A.5, A.6): CellScore = sum of missing-neighbour subscores (w_n for each horizontal
// neighbour square not in the archive) + sum over the count attributes a of w_a (1 / (v + 0.001))^0.5 + 0.00001, plus 1.
// Defaults are the paper's Pitfall values with domain knowledge (Table 2, the side-scrolling game): batch 1,000, times
// chosen 1, times chosen since new 0.5, times seen 0, horizontal neighbours 1, vertical neighbours 0.
//
// Episodes are the trainer's practice episodes, so Phase 2 sees the same game: game.frame_skip frames per decision, the
// trainer's reward (smb_game_after_frame), a clear at the flagpole touch or castle victory (game.pool_flag_clear), a
// death (a lost life or the death routine) and game.practice_max_frames. There is no exit reward: it uses the TAS
// movie's route tables, so Phase 2 must run with game.exit_reward = 0.
// A clear ends the episode, so it is not a cell: the best clearing trajectory (highest score, then fewest decisions) is
// kept beside the archive, and a level stops `after_clear` iterations after its first clear (or at `iterations`).
//
// Usage: go_explore CONFIG.ini OUT.jsonl [key=value ...]
//   keys: levels=0-31 (or a list such as 3,11,27) iterations=2000 after_clear=100 batch=1000 explore=100 repeat=0.95
//         cell=16 w_chosen=1 w_since_new=0.5 w_seen=0 w_horizontal=1 w_vertical=0 seed=1 threads=0 (= all)
// Output: one JSON line per level with the trajectory as hex action indices (0..63, one per decision).
#include "bank_io.h"
#include "game.h"
#include "logic_cpu.h"
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static std::map<std::string,std::string> read_section(const char* path,const char* section) {
    std::ifstream in(path);if(!in)throw std::runtime_error(std::string("cannot read ")+path);
    std::map<std::string,std::string> out;std::string line,current;
    while(std::getline(in,line)) {
        size_t c=line.find_first_of("#;");if(c!=std::string::npos)line=line.substr(0,c);
        auto trim=[](std::string s){size_t a=s.find_first_not_of(" \t\r"),b=s.find_last_not_of(" \t\r");return a==std::string::npos?std::string():s.substr(a,b-a+1);};
        line=trim(line);if(line.empty())continue;
        if(line[0]=='['){current=trim(line.substr(1,line.find(']')-1));continue;}
        size_t e=line.find('=');if(e==std::string::npos||current!=section)continue;
        out[trim(line.substr(0,e))]=trim(line.substr(e+1));
    }
    return out;
}
struct Options {
    std::map<std::string,std::string> kv;
    double num(const char* k,double def) const {auto it=kv.find(k);return it==kv.end()?def:std::stod(it->second);}
    std::string str(const char* k,const char* def) const {auto it=kv.find(k);return it==kv.end()?def:it->second;}
};
static double game_num(const std::map<std::string,std::string>& g,const char* k) {
    auto it=g.find(k);if(it==g.end())throw std::runtime_error(std::string("config [game] has no ")+k);return std::stod(it->second);
}

// One saved cell: the state to restore (game state, reward tracking and episode counters) and its trajectory.
struct Cell {
    SmbLogic state;SmbGameProgress progress;SmbEpisode episode;
    double score=0;uint32_t length=0;std::vector<uint8_t> actions;
    uint64_t chosen=0,since_new=0,seen=0;
};
struct Archive {
    std::vector<std::unique_ptr<Cell>> cells;std::unordered_map<uint64_t,uint32_t> index;std::vector<uint64_t> keys;
    bool cleared=false;double clear_score=0;std::vector<uint8_t> clear_actions;uint64_t clear_game_frames=0;
    int64_t first_clear_iteration=-1;uint64_t first_clear_frames=0,frames=0;int iterations=0;
};
// The cell of a tracked state: area (stage << 16 | area data pointer), x and y squares, power-up state.
static uint64_t cell_key(const uint8_t* m,int size) {
    int x=std::max(0,smb_game_x(m)),y=std::min(255,std::max(0,((int)m[0xb5]-1)*256+m[0xce]));
    uint32_t area=((m[0x75f]*4u+m[0x75c])<<16)|(m[0xe7]+256u*m[0xe8]);
    return ((uint64_t)area<<32)|((uint64_t)(x/size)<<12)|((uint64_t)(y/size)<<4)|(uint64_t)(m[0x756]&3);
}
static uint64_t neighbour(uint64_t key,int dx,int dy) {
    int64_t cx=(int64_t)((key>>12)&0xfffff)+dx,cy=(int64_t)((key>>4)&0xff)+dy;
    if(cx<0||cy<0||cy>255)return ~0ull;
    return (key&~(0xfffffull<<12)&~(0xffull<<4))|((uint64_t)cx<<12)|((uint64_t)cy<<4);
}
static inline double uniform(uint32_t* rng){return (smb_random(rng)>>8)*(1.0/16777216.0);}

int main(int argc,char** argv) {
    try {
        if(argc<3)throw std::runtime_error("usage: go_explore CONFIG.ini OUT.jsonl [key=value ...]");
        Options o;for(int i=3;i<argc;i++){std::string a=argv[i];size_t e=a.find('=');if(e==std::string::npos)throw std::runtime_error("option "+a+" is not key=value");o.kv[a.substr(0,e)]=a.substr(e+1);}
        auto g=read_section(argv[1],"game");
        SmbGameConfig cfg;   // the trainer's practice episode (smb_after_frame's `encounter`, pool mode, pool_flag_clear = 1)
        cfg.clear_reward=(float)game_num(g,"clear_reward");cfg.time_bonus=(float)game_num(g,"time_bonus");
        cfg.time_target=(int)game_num(g,"time_target_frames");cfg.death_penalty=(float)game_num(g,"death_penalty");
        cfg.progress_cap=(int)game_num(g,"progress_cap");cfg.checkpoint_distance=(int)game_num(g,"checkpoint_distance");
        cfg.checkpoint_reward=(float)game_num(g,"checkpoint_reward");cfg.frame_skip=(int)game_num(g,"frame_skip");
        cfg.max_frames=(int)game_num(g,"practice_max_frames");cfg.terminate_on_clear=1;cfg.reward_on_exit=0;cfg.exit_reward=0;
        if((int)game_num(g,"pool_flag_clear")!=1)throw std::runtime_error("go_explore assumes game.pool_flag_clear = 1 (the clear at the flagpole touch)");
        std::string bank_path=g.count("reset_bank")?g["reset_bank"]:"build/mario_sim/runtime/generated/bank.bin";
        SmbBank bank(bank_path.c_str());const uint8_t* world=bank.worlds.data();
        const SmbBankEntry* roots[32]={};
        for(const auto& e:bank.entries)if((e.flags&SMB_BANK_STAGE_START)&&!(e.flags&SMB_BANK_CONSTRUCTED)&&!roots[e.stage])roots[e.stage]=&e;
        for(int s=0;s<32;s++)if(!roots[s])throw std::runtime_error("reset bank lacks a natural start for every stage");

        const int iterations=(int)o.num("iterations",2000),after_clear=(int)o.num("after_clear",100),batch=(int)o.num("batch",1000);
        const int explore=(int)o.num("explore",100),size=(int)o.num("cell",16),threads=(int)o.num("threads",0);
        const double repeat=o.num("repeat",.95),w_chosen=o.num("w_chosen",1),w_since=o.num("w_since_new",.5),w_seen=o.num("w_seen",0);
        const double w_h=o.num("w_horizontal",1),w_v=o.num("w_vertical",0);const uint32_t seed=(uint32_t)o.num("seed",1);
        if(threads>0)omp_set_num_threads(threads);
        std::vector<int> levels;{
            std::string spec=o.str("levels","0-31");std::stringstream ss(spec);std::string part;
            while(std::getline(ss,part,',')){size_t d=part.find('-');int a=std::stoi(part.substr(0,d)),b=d==std::string::npos?a:std::stoi(part.substr(d+1));for(int s=a;s<=b;s++)levels.push_back(s);}
            for(int s:levels)if(s<0||s>31)throw std::runtime_error("levels must be in 0..31");
        }
        fprintf(stderr,"go_explore: %zu levels, batch %d, explore %d decisions (repeat %.2f), %dx%d px cells; weights chosen %g since_new %g seen %g, missing neighbour horizontal %g vertical %g; %d threads\n",
            levels.size(),batch,explore,repeat,size,size,w_chosen,w_since,w_seen,w_h,w_v,omp_get_max_threads());
        fprintf(stderr,"go_explore: episodes: frame_skip %d, practice_max_frames %d, clear at the flag, no exit reward, no loop terminal\n",cfg.frame_skip,cfg.max_frames);
        std::ofstream out(argv[2]);if(!out)throw std::runtime_error("cannot write output");
        auto t0=std::chrono::steady_clock::now();

        for(int stage:levels) {
            Archive A;
            {   // The root cell: the level start, exactly as the trainer's level-start reset loads it.
                auto c=std::make_unique<Cell>();SmbEpisode e{};e.rng=1;
                if(smb_scene_reset(&c->state,&roots[stage]->scene))throw std::runtime_error("root reset fault");
                e.frames=0;e.status=SMB_EPISODE_ACTIVE;
                c->progress={};c->progress.stage=stage;c->progress.mode=c->state.ram[0x770];c->progress.lives=c->state.ram[0x75a];c->progress.routine=c->state.ram[0xe];
                smb_game_track_progress(&c->state,&c->progress,&cfg);c->episode=e;
                uint64_t k=cell_key(c->state.ram,size);A.index[k]=0;A.keys.push_back(k);A.cells.push_back(std::move(c));
            }
            uint32_t pick_rng=smb_seed(seed,0x1000+stage);
            for(int it=0;it<iterations;it++) {
                if(A.cleared&&it-A.first_clear_iteration>=after_clear)break;
                // 1. CellScore (A.5) and batch selection with replacement.
                size_t n=A.cells.size();std::vector<double> cdf(n);double total=0;
                for(size_t i=0;i<n;i++) {
                    const Cell& c=*A.cells[i];uint64_t k=A.keys[i];double s=0;
                    if(w_h>0)for(int d:{-1,1}){uint64_t nb=neighbour(k,d,0);if(nb!=~0ull&&!A.index.count(nb))s+=w_h;}
                    if(w_v>0)for(int d:{-1,1}){uint64_t nb=neighbour(k,0,d);if(nb!=~0ull&&!A.index.count(nb))s+=w_v;}
                    s+=w_chosen*std::sqrt(1/((double)c.chosen+.001))+1e-5;
                    s+=w_since*std::sqrt(1/((double)c.since_new+.001))+1e-5;
                    s+=w_seen*std::sqrt(1/((double)c.seen+.001))+1e-5;
                    total+=s+1;cdf[i]=total;
                }
                std::vector<uint32_t> chosen(batch);
                for(int j=0;j<batch;j++){double u=uniform(&pick_rng)*total;chosen[j]=(uint32_t)(std::upper_bound(cdf.begin(),cdf.end(),u)-cdf.begin());if(chosen[j]>=n)chosen[j]=(uint32_t)n-1;}
                // 2-3. Explore from each chosen cell in parallel against this snapshot of the archive.
                struct Candidate {uint64_t key;int prefix;double score;SmbLogic state;SmbGameProgress progress;SmbEpisode episode;};
                struct Slot {std::vector<uint8_t> source,moves;std::vector<uint64_t> visits;std::vector<Candidate> found;
                             bool clear=false;double clear_score=0;int clear_prefix=0;uint64_t clear_frames=0,frames=0;int fault=0;};
                std::vector<Slot> slots(batch);
                #pragma omp parallel for schedule(dynamic,4)
                for(int j=0;j<batch;j++) {
                    const Cell& src=*A.cells[chosen[j]];Slot& sl=slots[j];sl.source=src.actions;   // the trajectory explored from
                    SmbLogic s=src.state;SmbGameProgress p=src.progress;SmbEpisode e=src.episode;double score=src.score;
                    uint32_t rng=smb_seed(seed^(uint32_t)(stage*0x9e3779b9u),(uint32_t)(it*batch+j));
                    int a=src.length?src.actions.back():(int)(smb_random(&rng)%64);
                    std::unordered_map<uint64_t,size_t> best;   // key -> index in sl.found
                    for(int step=0;step<explore;step++) {
                        if(uniform(&rng)>=repeat)a=(int)(smb_random(&rng)%64);
                        float reward=0;
                        for(int f=0;f<cfg.frame_skip&&e.status==SMB_EPISODE_ACTIVE;f++) {
                            if(smb_native_frame(&s,world,smb_action_buttons(a))){sl.fault=1;break;}
                            reward+=smb_game_after_frame(&s,&e,&p,&cfg);sl.frames++;
                            if(!e.status&&(s.ram[0xe]==11||p.deaths))e.status=SMB_EPISODE_DEAD;   // the practice death rule
                        }
                        if(sl.fault)break;
                        score+=reward;sl.moves.push_back((uint8_t)a);
                        if(e.status==SMB_EPISODE_SUCCESS){sl.clear=true;sl.clear_score=score;sl.clear_prefix=step+1;sl.clear_frames=(uint64_t)e.frames;break;}
                        if(e.status!=SMB_EPISODE_ACTIVE)break;   // death or the frame cap: no destination cell
                        if(!smb_game_tracked(s.ram))continue;    // transitions (pipes, area loads): no cell
                        uint64_t k=cell_key(s.ram,size);sl.visits.push_back(k);
                        uint32_t length=src.length+step+1;auto it2=A.index.find(k);
                        bool better=it2==A.index.end();
                        if(!better){const Cell& c=*A.cells[it2->second];better=score>c.score+1e-9||(std::fabs(score-c.score)<=1e-9&&length<c.length);}
                        if(!better)continue;
                        auto b=best.find(k);
                        if(b!=best.end()) {   // the same exploration came back: keep its better visit
                            Candidate& c=sl.found[b->second];
                            if(score>c.score+1e-9){c.prefix=step+1;c.score=score;c.state=s;c.progress=p;c.episode=e;}
                            continue;
                        }
                        best[k]=sl.found.size();sl.found.push_back(Candidate{k,step+1,score,s,p,e});
                    }
                }
                // 4. Merge in slot order (deterministic): visits, new or better cells, the chosen cells' counters.
                for(int j=0;j<batch;j++) {
                    Slot& sl=slots[j];if(sl.fault)throw std::runtime_error("simulation fault while exploring");
                    A.frames+=sl.frames;
                    const std::vector<uint8_t>& src_actions=sl.source;   // as explored (an earlier slot may have replaced the cell since)
                    bool progress=false;
                    for(uint64_t k:sl.visits){auto it2=A.index.find(k);if(it2!=A.index.end())A.cells[it2->second]->seen++;}
                    for(Candidate& c:sl.found) {
                        uint32_t length=(uint32_t)src_actions.size()+c.prefix;auto it2=A.index.find(c.key);
                        Cell* cell;
                        if(it2==A.index.end()) {
                            A.index[c.key]=(uint32_t)A.cells.size();A.keys.push_back(c.key);A.cells.push_back(std::make_unique<Cell>());
                            cell=A.cells.back().get();cell->seen=1;
                        } else {
                            cell=A.cells[it2->second].get();
                            if(!(c.score>cell->score+1e-9||(std::fabs(c.score-cell->score)<=1e-9&&length<cell->length)))continue;
                            cell->chosen=0;cell->since_new=0;   // Section 2.1.5: a better trajectory resets these two
                        }
                        cell->state=c.state;cell->progress=c.progress;cell->episode=c.episode;cell->score=c.score;cell->length=length;
                        cell->actions=src_actions;cell->actions.insert(cell->actions.end(),sl.moves.begin(),sl.moves.begin()+c.prefix);
                        progress=true;
                    }
                    if(sl.clear) {
                        uint32_t length=(uint32_t)src_actions.size()+sl.clear_prefix;
                        if(!A.cleared||sl.clear_score>A.clear_score+1e-9||(std::fabs(sl.clear_score-A.clear_score)<=1e-9&&length<A.clear_actions.size())) {
                            if(!A.cleared){A.first_clear_iteration=it;A.first_clear_frames=A.frames;}
                            A.cleared=true;A.clear_score=sl.clear_score;A.clear_game_frames=sl.clear_frames;
                            A.clear_actions=src_actions;A.clear_actions.insert(A.clear_actions.end(),sl.moves.begin(),sl.moves.begin()+sl.clear_prefix);
                            progress=true;
                        }
                    }
                    Cell& src=*A.cells[chosen[j]];src.chosen++;src.since_new=progress?0:src.since_new+1;
                }
                A.iterations=it+1;
                if(it%50==0||(A.cleared&&A.first_clear_iteration==it)) {
                    double best=0;for(auto& c:A.cells)best=std::max(best,c->score);
                    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
                    fprintf(stderr,"[%d-%d] it %d cells %zu best %.3f cleared %d (it %lld) frames %.3gM  %.0fs\n",stage/4+1,stage%4+1,it,A.cells.size(),best,
                        (int)A.cleared,(long long)A.first_clear_iteration,A.frames/1e6,sec);
                }
            }
            // Output: the best clearing trajectory, else the highest-scoring cell's (unsolved).
            const std::vector<uint8_t>* act=&A.clear_actions;double score=A.clear_score;uint64_t game_frames=A.clear_game_frames;
            if(!A.cleared){size_t b=0;for(size_t i=1;i<A.cells.size();i++)if(A.cells[i]->score>A.cells[b]->score)b=i;act=&A.cells[b]->actions;score=A.cells[b]->score;game_frames=(uint64_t)A.cells[b]->episode.frames;}
            if(A.cleared) {   // replay check: the trajectory clears from the level start on exactly its last decision
                SmbLogic st;SmbGameProgress p{};SmbEpisode e{};e.status=SMB_EPISODE_ACTIVE;
                if(smb_scene_reset(&st,&roots[stage]->scene))throw std::runtime_error("root reset fault");
                p.stage=stage;p.mode=st.ram[0x770];p.lives=st.ram[0x75a];p.routine=st.ram[0xe];smb_game_track_progress(&st,&p,&cfg);
                size_t d=0;for(;d<act->size()&&e.status==SMB_EPISODE_ACTIVE;d++)
                    for(int f=0;f<cfg.frame_skip&&e.status==SMB_EPISODE_ACTIVE;f++) {
                        if(smb_native_frame(&st,world,smb_action_buttons((*act)[d])))throw std::runtime_error("replay fault");
                        smb_game_after_frame(&st,&e,&p,&cfg);if(!e.status&&(st.ram[0xe]==11||p.deaths))e.status=SMB_EPISODE_DEAD;
                    }
                if(e.status!=SMB_EPISODE_SUCCESS||d!=act->size())throw std::runtime_error("replay of the clearing trajectory does not clear on its last decision");
            }
            static const char* hex="0123456789abcdef";std::string h;for(uint8_t a:*act){h+=hex[a>>4];h+=hex[a&15];}
            out<<"{\"stage\":"<<stage<<",\"level\":\""<<stage/4+1<<"-"<<stage%4+1<<"\",\"cleared\":"<<(A.cleared?"true":"false")
               <<",\"first_clear_iteration\":"<<A.first_clear_iteration<<",\"first_clear_game_frames_searched\":"<<A.first_clear_frames
               <<",\"iterations\":"<<A.iterations<<",\"game_frames_searched\":"<<A.frames<<",\"cells\":"<<A.cells.size()
               <<",\"score\":"<<score<<",\"decisions\":"<<act->size()<<",\"episode_frames\":"<<game_frames
               <<",\"frame_skip\":"<<cfg.frame_skip<<",\"actions\":\""<<h<<"\"}\n";
            out.flush();
            fprintf(stderr,"[%d-%d] done: cleared %d, %zu cells, %d iterations, %.3gM frames searched (first clear after %.3gM), trajectory %zu decisions\n",
                stage/4+1,stage%4+1,(int)A.cleared,A.cells.size(),A.iterations,A.frames/1e6,A.first_clear_frames/1e6,act->size());
        }
        return 0;
    } catch(const std::exception& e) {fprintf(stderr,"go_explore: %s\n",e.what());return 1;}
}
