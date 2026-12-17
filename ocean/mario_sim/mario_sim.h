#pragma once
typedef float obs_t;
#include "pufferenv.h"
#include "table.h"
#include "pipe_start.h"
#include "curriculum.h"
#include "curriculum_state.h"
#include "logic_cpu.h"
#include "view.h"
#include "observation.h"
#include "game.h"
#include "practice.h"
#include "practice_state.h"
#include <memory>
#include <cmath>
#include <array>
#include <map>
#include <fstream>
#include <mutex>
#include <shared_mutex>

#define OBS_SIZE FPT_OBS
#define NUM_ATNS 1
#define ACT_SIZES {64}
#define PUF_ALL_ACTIONS_LEGAL
#define PUF_STEP_WRITES_REWARD_TERMINAL
struct Log {
    float perf,score,episode_return,episode_length,n;
    float successes,deaths,timeouts,normal_flags,generated,world_variant;
    float time_score,success_frames,target_frames,table_hit;
    float curriculum_level,curriculum_frames,curriculum_start_frames;
    float frontier_episodes,frontier_successes,curriculum_promotions;
    float fpg_episodes,game_episodes,game_clears,game_wins,game_deaths,game_timeouts;
    float game_progress_pixels,game_checkpoints,game_checkpoint_reward;
    float game_win_frames;
    float fpg_mastery,curriculum_demotions,game_flag_contacts,game_level_exits;
    float band_episodes[FPT_CURRICULUM_LEVELS],band_successes[FPT_CURRICULUM_LEVELS];
    float practice_episodes,practice_successes,practice_deaths,practice_timeouts,practice_promotions,practice_demotions;
    float practice_stage_episodes[32],practice_stage_successes[32];
    float game_maze_loops;
    float game_hits,game_power_drops;
    float game_exit_reward;
    // 2026-11-25 (Felix): one-life attempts (pool/practice episodes end at the first death; with pool_continue they play
    // on past clears, so big/fire Mario carries into the next level). Levels cleared per life and lives that win 8-4.
    float life_clears,life_full_clears;
};
enum {SMB_POOL_BLOCK=128};   // pool mode: TD errors per |GAE| block
struct Env {
    Log log;Agent agents[1];int tag,boundary_reached,num_agents;uint32_t rng;
    SmbEpisode episode;SmbLogic* state;float target;int table_hit;
    FptCurriculumProgress curriculum;
    int is_fpg;SmbGameProgress game;
    int pool_buffer,pool_charge,pool_high,pool_deadline;
    uint32_t practice_calls;
    int is_practice;SmbPracticeProgress practice;
    FptObservationHistory observation_history;
    // Curriculum teacher attempt record of a practice actor (POD; kept outside SmbPracticeProgress,
    // whose size the .practice sidecar checks).
    int teacher_group,teacher_pending,teacher_frames,teacher_x0;uint32_t teacher_area;
    // game.deaths at the last tracked frame (0 at every game and practice reset): an area regained after an
    // untracked gap is a route transition only if no life was lost in between.
    int teacher_track_deaths;
    // On-route loop-backs since tracking was last regained, and 1 + the landing x of a passed one (0 = none).
    int teacher_route_loops,teacher_loop_land;
    // Pool mode (CPU path): this decision's value prediction (PUF_CPU_STEP_VALUES), the previous decision awaiting its
    // TD error, and the TD errors of the current block (scored as sum |GAE| into the episode's group).
    float pool_value,pool_prev_value,pool_prev_reward;int pool_has_value,pool_have_prev,pool_n;
    // pool_regret: the running practice episode's value at its start, its discounted return so far, the discount, and
    // the episode it belongs to (mc_on = 0: none open).
    float mc_v0;double mc_ret,mc_disc;int mc_on;long long mc_episode;float pool_delta[SMB_POOL_BLOCK];
    float pool_v[SMB_POOL_BLOCK];   // the value prediction at each TD error's step (relative scoring)
    // Pool archive (CPU path): the pending candidate snapshot (host memory, practice actors), the decision clock, the
    // candidate's age in decisions, and the episode counter and progress pixels when it was taken.
    SmbLogic* archive_state;int archive_pending,archive_clock,archive_age,archive_progress;uint32_t archive_episode;
    // born0: frames of play from the level's real start to this episode's first decision (the start state's born plus
    // the random burst's frames; 0 from a level start). archive_born: the pending candidate's born.
    uint32_t born0,archive_born;
    // The candidate's value: the trainer's value of the observation the snapshotting step produced, delivered by the next
    // fpt_cpu_step_values call (archive_value_wait = 1 until then; NaN if it never arrives). A cell reset under
    // pool_archive_split_rule = 1 asks that call to refresh the value of the slot it loaded (archive_ref_*), if that slot
    // still holds the same write (generation) and its cell is still active.
    float archive_value;int archive_value_wait,archive_ref_wait;uint32_t archive_ref_cell,archive_ref_slot,archive_ref_gen;
    // Local outcome (v2, adaptive cells): a practice episode from a cell is judged at its first settled state (normal
    // play, on the ground, on screen) outside the cell's box [loc_x0, loc_x1) x [loc_y0, loc_y1) in area loc_area: a win;
    // dying or a timeout first is a loss; a level clear first is a win.
    int loc_on,loc_x0,loc_x1,loc_y0,loc_y1,loc_q;uint32_t loc_area;   // loc_q: the start's quadrant of the box
    int arrive_start;   // game.pool_arrive: this level-start run loads a stored arrival state, not the fresh root
    int arrive_stage;   // last stage whose arrival was already recorded in this continuing/normal episode
    int gen_half;       // game.pool_generate_halfway: this run began from a generated halfway restart (practice only, no statistics)
    int score_run;      // score_patch.py: a level-start run as small Mario without the burst; its outcome counts in the sweep's score
    int pool_cont;   // this practice episode plays on past a clear (drawn at its start from pool_continue_share)
    // pool_cover: thr_cell = the group of the cell the run is in now (-1 = none yet); thr_own = the group of the cell
    // it started from, until it has left it (-1 = a level start, or already left).
    int thr_cell,thr_own;
    int explore_start;   // this start was a Go-Explore draw (pool_count_share): it bursts under pool_explore = 2
    // game.backward: this episode starts from demonstration bw_demo at decision bw_start; bw_steps decisions so far,
    // bw_return their reward (for the early termination against the demonstration).
    int bw_on,bw_demo,bw_start,bw_steps;float bw_return;
    // Per-env counters flushed in fpt_cpu_post_step to avoid per-step shared atomic cache-line bouncing.
    uint32_t step_calls,obs_calls,obs_motion;
};
// Live practice occupancy, charged to the restore stage until reset.
struct SmbSlots {
    int active=0,by_stage[32]={};
};

// Conditional draws keep Mario's start/cell and PLR probabilities within a stage.
struct SmbStageDraw {
    std::vector<int> groups;
    std::vector<double> cdf;
    void clear(){groups.clear();cdf.clear();}
    void add(int g,double weight) {
        if(weight<=0)return;
        groups.push_back(g);
        cdf.push_back(weight+(cdf.empty()?0:cdf.back()));
    }
    int sample(float u) const {
        auto it=std::upper_bound(cdf.begin(),cdf.end(),u*cdf.back());
        return groups[it-cdf.begin()];
    }
};

struct SmbTeacherHost {
    std::mutex slot_lock;
    std::vector<SmbSlots> slots;
    SmbStageDraw draws[32],explore[32];
    double share=1,target=1,line_w[32]={},mass[32]={};
    int max_steps=0;
    uint64_t normal_games=0,practice_steps=0;
    int enabled=0,refresh_steps=256,group_width=256,success_distance=512,attempt_frames=2400;
    TeacherParams params;
    std::vector<TeacherGroup> groups;std::vector<float> cdf;
    std::vector<uint32_t> offsets,area;std::vector<int32_t> section;
    // Counter layout: selected[G] attempts[G] wins[G] death_weights[G] events[SMB_TEACHER_EVENTS]. `counters` is the live
    // CPU-path storage; `previous` is the host mirror at the last refresh (deltas are taken against it).
    std::vector<uint32_t> counters,previous;
    // v3 quadrant outcomes (SmbTeacherDevice::quad) and their refresh mirror; qn / qw = per group and quadrant local
    // attempts and wins since the cell was fresh, halved when a quadrant reaches ARCHIVE_QHALF.
    std::vector<uint32_t> quad,quad_prev;std::vector<double> qn,qw;
    // Route table from the practice bank's SMB_BANK_ROUTE entries (smb_route_pairs).
    std::vector<uint32_t> pair_from,pair_to;
    // Loop table from the SMB_BANK_ROUTE_LOOP entries: area key and x.
    std::vector<uint32_t> loop_key;std::vector<int32_t> loop_x;
    // Route order of groups: next[g] = the on-route group after g in its stage (-1 = the level exit follows, or g is
    // off-route); on_route[g] = g holds an SMB_BANK_ROUTE entry. gate[g] = teacher_gate at the last refresh.
    std::vector<int32_t> next;std::vector<uint8_t> on_route;std::vector<double> gate;
    // Dense route states (practice_dense_share > 0): one group per SMB_BANK_DENSE entry, appended after the regular
    // groups (`regular` of them). dense[g] marks them, dense_frame[g] is the movie frame, dense_next[g] the next dense
    // group of the same chain (-1 at the end of its stage or at a frame gap above dense_gap). lookahead / patience shape their gate (smb_route_gate).
    size_t regular=0;double dense_share=0,patience=0;int lookahead=1;
    std::vector<uint8_t> dense;std::vector<uint32_t> dense_frame;std::vector<int32_t> dense_next;
    // Review round 1: a dense chain ends where the movie frames jump by more than dense_gap (0 = no limit); a maximal
    // run of linked dense groups is a segment (dense_segment[g], 0-based in group order, -1 for regular groups). Each
    // segment gets an equal share of the dense budget and its own ranking with rank power dense_rank_power.
    int dense_gap=0,segments=0;double dense_rank_power=1;std::vector<int32_t> dense_segment;
    uint64_t agent_steps=0,since_refresh=0,refreshes=0,death_events=0,cpu_calls=0,loop_events=0,wrong_exit_events=0,route_loops_passed=0,warp_events=0,glitch_events=0;
    uint64_t warp_to[32]={};   // warpto_patch.py: warps by the level they land in (logged only)
    uint64_t forward_exits=0;
    // Pool mode (game.pool = 1): every start in one pool scored by the policy's value errors (Prioritized Level
    // Replay). Groups [pool_start_first, +32) are the level starts. pool_sum (|A| sums in 2^-20 units) and pool_steps
    // are the live atomic counters; pool_prev_* their values at the last refresh; pool_score the mean |A| per step of
    // the latest window with steps, pool_seen 1 once a group has one.
    int pool=0;double pool_rank_power=1,pool_staleness=.3,pool_gamma=.99,pool_lambda=.95;
    // pool_relative: score |A| / (|V| + pool_eps) per step instead of |A| (pool_eps = one checkpoint reward).
    // pool_flag_clear: pool episodes clear at the flagpole touch or castle victory, not at the stage change.
    int pool_relative=1,pool_flag_clear=1;double pool_eps=.025;
    // pool_learnability (v4, 2026-11-22): score = p(1 - p) of the group's recent outcomes (local outcome for cells, level
    // exit for level starts) instead of the value error; counts halved at 1024 like the quadrants, scored after 30.
    // Value-error PLR under-sampled spots it always fails and knows it (3-4 x~1650, 2-4 x~2140 at 8B) and over-sampled
    // solved levels with unpredictable returns (6-1: 8.8% of sampling at 24/24).
    int pool_learn=0;std::vector<double> learn_n,learn_w;
    // pool_mix (2026-11-29, 0 = off; needs pool_learnability = 0): sampling = (1 - pool_mix) x the value-error rank
    // distribution + pool_mix x the p(1 - p) rank distribution (each with the staleness share). The value error finds
    // routes (fresh_allv3 learned all three mazes) and p(1 - p) polishes half-won spots (phase 2 took 7-4 from 0 to 32/32);
    // the two runs needed both, one after the other. mix_score / mix_seen hold the p(1 - p) scores (pool_score keeps the
    // value error); with pool_blocks = 2 or 3 the block shares come from the outcomes as with pool_learnability.
    double pool_mix=0;std::vector<double> mix_score,mix_prob;std::vector<uint8_t> mix_seen;
    // pool_count_share (2026-11-29, 0 = off; needs pool_explore = 2): Go-Explore's selection as a separate budget
    // (Ecoffet et al. 2021, Methods: weight 1 / sqrt(C_seen + 1)). With this probability a reset draws a saved cell from
    // its stage, weights 1 / sqrt(seen + 1) over the eligible cells, seen = states committed to the cell (policy play and
    // bursts; 0 for a new or reused slot), and that start explores (the pool_explore = 2 burst); otherwise it draws from
    // the PLR distribution and does not burst. Before, a new cell started at zero staleness and the median score, below an
    // average cell, so the states a burst found were rarely returned to.
    double pool_count_share=0;std::vector<uint32_t> cell_seen,moved_from,moved_prev;uint64_t explore_draws=0;
    // pool_continue (v4): pool episodes play on past a clear into the next level (big / fire Mario arrivals, the real
    // game's state at every castle); they end at the first death, the final 8-4 victory or game.max_frames. A level
    // start's outcome is its first clear (win) or a death before it. At 9B the policy cleared 94% of fresh level
    // starts but won 0 of 2,465 games from 1-1 (235 of 543 deaths in 1-4's lava as big Mario).
    int pool_continue=0;
    // pool_continue_share (2026-11-28): the share of pool episodes that continue; the rest end at their first clear
    // like pool_continue = 0. Continuing episodes run to the first death (game.max_frames), so with share 1 the long
    // run reset 8x less often per step than alladapt and the 4-4 / 8-4 cells past the maze got ~200 practice starts in 3B.
    double pool_continue_share=1;
    // pool_blocks (v4): the two-step pick above (smb_pool_blocks); 2 (v5, needs pool_learnability) scores each block from
    // all its recent outcomes. pool_fresh_share = the starts' share at the last refresh.
    int pool_blocks=0;double pool_fresh_share=0;
    // pool_blocks = 4 (lines, 2026-11-30): smb_pool_lines. pool_line_floor: uniform share over the lines;
    // pool_line_start_min: the least share of a line's budget that goes to its level start.
    double pool_line_floor=.1,pool_line_start_min=.05;
    // pool_fade (2026-11-30, 0 = off): inside a line a cell's probability times 4 p (1 - p), p = (learn_w + pool_fade) /
    // (learn_n + 2 pool_fade) of the cell's own recent starts: a cell that keeps losing (or winning) fades, a mixed one stays.
    double pool_fade=0;
    // pool_cover (2026-11-30, 0 = off; needs pool_blocks = 4): a cell is covered, and gets probability 0, while runs
    // from earlier starts get through it alive. thr = live through counters (attempts at thr[g], wins at
    // thr[stride + g]); thr_prev their values at the last refresh; tn / tw the recent sums (halved at 1024).
    // pool_cover = 2 (wither): no cell is taken out; inside a line a cell's probability is (tn - tw + 1) / (tn + 2).
    int pool_cover=0,pool_cover_min=30;double pool_cover_rate=.98;
    std::vector<uint32_t> thr,thr_prev;std::vector<double> tn,tw;std::vector<uint8_t> covered;
    // pool_blocks_from (2026-11-29, 0 = from the start): the two-step pick starts once agent_steps reaches it; before,
    // sampling is the plain rank distribution (as pool_blocks = 0). Phase 2 in one run: value-error ranks, then the split.
    double pool_blocks_from=0;bool pool_blocks_started=false;
    size_t pool_start_first=0;std::vector<uint64_t> pool_sum,pool_steps,pool_prev_sum,pool_prev_steps;
    // pool_regret (2026-11-30, 0 = off): score = max(0, best discounted return seen from the group - mean value at its
    // starts since the last refresh) (MaxMC, Jiang et al. 2021). mc_max = that best return as the bits of a float >= 0
    // (so an integer max is a float max); mc_sum / mc_n = the start values (2^-20 units) and their count.
    int pool_regret=0;std::vector<uint64_t> mc_sum,mc_n,mc_prev_sum,mc_prev_n;std::vector<uint32_t> mc_max;
    std::vector<double> pool_score;std::vector<uint8_t> pool_seen;
    // Pool archive (game.pool_archive = 1): no practice-bank starts; groups [0, 32) are the level starts and group 32 + i
    // is cells[i], a cell of states from the policy's own episodes (fpt_archive_*). Commits create cells (at most
    // archive_capacity; later new cells are dropped) and the CPU refresh appends their groups under the write lock.
    // cells (each allocated once, never moved) and cell_index (key -> cell) are guarded by archive_lock. stride: the
    // counter block stride (archive_max_cells in archive mode so the counters never move; otherwise the group count).
    // archive_max_cells = game.pool_archive_max_cells (groups in all, the 32 starts included; default SMB_ARCHIVE_GROUPS).
    uint32_t pool_start_stages=0;   // game.pool_start_stages: bit s = stage s's level start is sampled; 0 = every one. Saved states are not affected.
    uint32_t pool_stages=0;   // game.pool_stages: bit s = stage s (world-1)*4+(level-1) eligible; 0 = off (pool_stage decides)
    // pool_archive_ground (2026-11-29, 0 = off): candidate snapshots are taken only while the player stands on the
    // ground ($1D = 0), so mid-air and falling states never enter the archive.
    int archive_ground=0;
    // pool_archive_young (2026-11-30, 0 = off): a new state that would replace the stored state nearest to it is
    // dropped when it is older than that state (more frames of play from the level's real start; Go-Explore's
    // shorter-trajectory rule per slot). archive_older = the states dropped that way.
    int archive_young=0;uint64_t archive_older=0;
    // pool_arrive (2026-11-30, 0 = off): the share of clears after which the simulator plays on into the next level
    // (no input, no agent steps) and stores the state in which normal play begins there as a saved state of that
    // level with age 0. archive_arrivals = stored that way; archive_arrival_misses = the next level was not reached.
    double pool_arrive=0;uint64_t archive_arrivals=0,archive_arrival_misses=0;
    // obs_hide (2026-12-01): player inputs 44 (frame counter bit) and 45 (interval timer) are shown as 0.
    // obs_velocity: entity velocities over the frames between two observations (game.frame_skip).
    int obs_more=0;   // game.obs_more: pipe destination, warp-zone flag, timer, flag sub-pixel in inputs 34, 35, 44, 45
    // obs_strict (2026-12-05, strict_patch.py): only what the screen shows (fpt_observe_strict in observation.h).
    int obs_hide=0,obs_velocity=0,obs_strict=0;uint64_t obs_calls=0,obs_motion=0;
    // Second version: each stage's 8 latest arrival states, drawn as that stage's level start (the fresh start and
    // each stored arrival equally likely). arrival_starts = practice runs that began from one.
#define SMB_ARRIVE_RING 64
    std::vector<SmbLogic> arrivals;uint32_t arrival_filled[32]={},arrival_next[32]={};uint64_t arrival_starts=0;
    // pool_generate (2026-12-01, 0 = off): level starts made by the game's own code (gen_patch.py). Every
    // level-start draw takes a generated state; with this probability it makes a new one first. gen_roots = the
    // bank's level starts; gen_cycle = the game's random-number cycle; gen_lives_screen / gen_phase = the load
    // that gives each bank start back (found at start-up); generated = a ring of SMB_GEN_RING per stage.
#define SMB_GEN_RING 32
#define SMB_GEN_GUARD 1200
    double pool_generate=0;std::vector<SmbLogic> generated,gen_roots;uint32_t gen_filled[32]={},gen_next[32]={};
    int gen_lives_screen[32]={},gen_phase[32]={};std::vector<std::array<uint8_t,7>> gen_cycle;
    uint64_t gen_made=0,gen_failed=0,gen_starts=0;
    // pool_generate_forms (gen2_patch.py, 0 = off): the share of newly made states with a big or fire Mario
    // (half each); gen_big / gen_fire = made that way.
    double pool_generate_forms=0;uint64_t gen_big=0,gen_fire=0;
    // pool_generate_halfway (gen3_patch.py, 0 = off): the share of level-start draws, in levels that have a halfway
    // page, that begin from a generated halfway restart. gen_has_half: found at start-up. generated_half: a ring
    // of SMB_GEN_RING per stage.
    double pool_generate_halfway=0;int gen_has_half[32]={};std::vector<SmbLogic> generated_half;uint32_t genh_filled[32]={},genh_next[32]={};
    // pool_pinned (pin_patch.py): saved states kept outside the cells' rings; pinned_starts counts runs started from one.
    std::vector<SmbLogic> pinned;uint64_t pinned_starts=0;
    // The sweep's score (score_patch.py): per level the clears and runs of level-start runs as small Mario without
    // the burst, over about the last SMB_SCORE_WINDOW of them (each run takes 1 / SMB_SCORE_WINDOW off the old
    // counts). Under score_lock. Logged as game_logp, game_deathless, game_win3, game_level_min.
#define SMB_SCORE_WINDOW 256
    double score_n[32]={},score_w[32]={};std::mutex score_lock;uint64_t score_runs=0;
    uint64_t gen_half_made=0,gen_half_starts=0;
    int archive=0,archive_period=8,archive_survive=30,pool_stage=-1,archive_height=0,archive_progress=1;size_t stride=0,archive_max_cells=SMB_ARCHIVE_GROUPS,archive_capacity=SMB_ARCHIVE_GROUPS-32;
    uint64_t archive_commits=0,archive_dropped=0;
    // Adaptive cells (game.pool_archive_adaptive = 1, ADAPTIVE_SPEC.md): boxes split where the clear rate is mixed and
    // merge back where the children agree (fpt_archive_adapt, in the refresh); unseen groups rank at the median score.
    int archive_adaptive=0,archive_max_level=3,archive_min_level=0,archive_keep_value=0,archive_split_attempts=200,archive_stuck_attempts=0;uint64_t archive_splits=0,archive_merges=0,archive_stuck_splits=0;
    // Critic split rule (game.pool_archive_split_rule = 1, CRITIC_SPLIT_SPEC.md): split where the stored states' values
    // differ by quadrant (>= archive_value_gap between quadrant means with >= archive_value_min valued states each),
    // merge where the children's means agree within value_gap / 2. Values come from captures and reset refreshes.
    // value_refreshes (since start) and split_gap_sum / split_gap_n (since the last log) are guarded by archive_lock.
    int archive_split_rule=0,archive_value_min=2;double archive_value_gap=.1;
    uint64_t archive_value_refreshes=0,archive_split_gap_n=0;double archive_split_gap_sum=0;
    // Slot reuse (game.pool_archive_reuse = 1, REUSE_SPEC.md): archive_free is a LIFO of the slots of merged (retired)
    // cells; fpt_archive_new takes one before it appends. A taken slot's group still has the old cell's key until the
    // next refresh rekeys it (archive_rekey lists those slots, archive_rekey_flag marks them by slot). archive_reused
    // counts the slots taken since start. All guarded by archive_lock.
    int archive_reuse=0;uint64_t archive_reused=0;std::vector<uint32_t> archive_free,archive_rekey;std::vector<uint8_t> archive_rekey_flag;
    std::vector<std::unique_ptr<SmbArchiveCell>> cells;std::map<uint64_t,uint32_t> cell_index;std::mutex archive_lock;
    std::mutex lock;            // groups, cdf and step counts (CUDA host callbacks, logging, checkpoints)
    std::shared_mutex cpu_cdf;   // CPU path: practice resets read the CDF while a refresh rewrites it
    SmbTeacherDevice device{};
};
struct FpgTimeHost {
    std::unique_ptr<SmbBank> bank;
    SmbTaskConfig task;FpgTimeConfig time;
    FptCurriculumConfig curriculum;
    std::vector<uint32_t> eligible;
    std::vector<FpgTimeEntry> table;
    std::string module;
    SmbGameConfig game;std::vector<SmbBankEntry> runtime_bank;
    SmbPracticeConfig practice;uint64_t practice_bank_hash=0;
    SmbTeacherHost teacher;
    int pool_jitter=0;   // game.pool_jitter
    // game.pool_explore (2026-11-28, 0 = off): the jitter as Go-Explore's explore step. Its states go to the archive,
    // pipes and area changes are kept, and only a death undoes it (see puf_reset). explore_commits counts its states.
    int pool_explore=0;uint64_t explore_commits=0,explore_moved=0;
    // pool_jitter_align = 1: a burst's length is rounded down to whole decisions (game.frame_skip frames each).
    // pool_explore_hold = N: a strong burst (pool_explore) draws new buttons with probability 1 / N per decision.
    int pool_jitter_align=0,pool_explore_hold=20;
    // game.backward (2026-11-29, 0 = off): Go-Explore Phase 2 (Ecoffet et al. 2019, Section 2.2 and A.7), the Backward
    // Algorithm of Salimans and Chen (2018) with one demonstration per level from Phase 1 (go_explore, no policy).
    // Every practice reset picks a demonstration uniformly (A.7.1) and starts from one of its states: uniformly in the
    // window [max_start - window + 1, max_start], or with probability sample_later uniformly in [max_start, end).
    // max_start begins at the last decision (A.7.2: starting frame 0). A start succeeds when the episode clears the
    // level (the demonstration's return). Every period steps per env (A.7.2: 200 x demonstrations), each demonstration's
    // max_start becomes the first decision where the cumulative success rate of its starts, divided by window, reaches
    // `success` (A.7.2: 0.1), else max_start + forward (the original's 100); the counts then restart. A rollout ends
    // when its reward falls below the demonstration's from `early` decisions before (the original's 50) by more than
    // `deficit` (A.7.3's allowed score deficit; here one checkpoint reward, since a start's checkpoint grid begins at
    // the start while the demonstration's began at the level start).
    struct BackwardDemo {int stage,len;std::vector<SmbLogic> states;std::vector<float> ret;std::vector<uint32_t> n,w;int max_start;};
    struct Backward {
        int enabled=0,window=32,forward=100,early=50;double success=.1,sample_later=.2;float deficit=.025f;
        uint64_t period=0,last_update=0,updates=0,early_ends=0;std::vector<BackwardDemo> demos;
    } backward;
};
static std::unique_ptr<FpgTimeHost> fpt_host;
static int fpt_references;
static bool fpt_evaluating, fpt_spatial, fpt_mixer;
static int fpt_eval_level=-1;
static uint64_t fpt_eval_bank_hash;
static Dict smb_fpg_options={},smb_game_options={};
static bool smb_configured;
static float smb_fpg_fraction=1;
static int smb_actor_count=1,smb_buffers=1;
static double smb_pool_gamma=.99,smb_pool_lambda=.95;   // train.gamma / train.gae_lambda for pool scoring
static Dict* smb_section(Ini* ini,const char* name) {
    for(int i=0;i<ini->num_sections;i++)if(!strcmp(ini->sections[i].name,name))return &ini->sections[i];
    return nullptr;
}
static Dict* smb_curriculum_options(Ini* ini) {
    Dict* d=smb_section(ini,"fpg");
    return d?d:puf_ini_section(ini,"env",0);
}
static float fpt_number(Dict* d,const char* key,float fallback,float low,float high,bool integer=false) {
    DictItem* item=dict_find(d,key);double n=item?item->value:fallback;
    if(!isfinite(n)||n<low||n>high||(integer&&floor(n)!=n))
        throw std::runtime_error(std::string("invalid FPG timing option: ")+key);
    return (float)n;
}
static int fpt_integer(Dict* d,const char* key,int fallback,int low,int high) {
    DictItem* item=dict_find(d,key);double n=item?item->value:fallback;
    if(!isfinite(n)||floor(n)!=n||n<low||n>high)
        throw std::runtime_error(std::string("invalid FPG timing option: ")+key);
    return (int)n;
}
static double fpt_real(Dict* d,const char* key,double fallback,double low,double high) {
    DictItem* item=dict_find(d,key);double n=item?item->value:fallback;
    if(!isfinite(n)||n<low||n>high)throw std::runtime_error(std::string("invalid FPG timing option: ")+key);
    return n;
}
static const char* fpt_path(Dict* d,const char* key,const char* fallback) {
    DictItem* item=dict_find(d,key);return item&&item->str?item->str:fallback;
}
static void fpt_configure(Ini* ini,const char* mode,const char* checkpoint) {
    fpt_evaluating=!strcmp(mode,"eval");fpt_eval_level=-1;fpt_eval_bank_hash=0;
    const char* encoder=fpt_path(puf_ini_section(ini,"policy",0),"mario_encoder","cnn");
    fpt_mixer=!strcmp(encoder,"spatial_mixer");
    fpt_spatial=fpt_mixer||!strcmp(encoder,"spatial_mlp");
    if(!fpt_spatial&&strcmp(encoder,"cnn"))throw std::runtime_error("policy.mario_encoder must be cnn, spatial_mlp or spatial_mixer");
    Dict* env_options=puf_ini_section(ini,"env",0);
    const char* kind=fpt_path(env_options,"mode","game");
    if(strcmp(kind,"game")&&strcmp(kind,"fpg")&&strcmp(kind,"mixed"))throw std::runtime_error("env.mode must be game, fpg or mixed");
    if(smb_configured){dict_clear(&smb_fpg_options);dict_clear(&smb_game_options);}
    dict_copy(&smb_fpg_options,env_options);
    Dict* section=smb_section(ini,"fpg");
    if(section)for(int i=0;i<section->size;i++) {
        auto* v=&section->items[i];if(v->str)puf_ini_set(&smb_fpg_options,v->key,v->str);else dict_set(&smb_fpg_options,v->key,v->value);
    }
    Dict* game=smb_section(ini,"game");if(game)dict_copy(&smb_game_options,game);else smb_game_options={};
    smb_fpg_fraction=!strcmp(kind,"fpg")?1:!strcmp(kind,"game")?0:fpt_number(&smb_fpg_options,"fraction",.25f,0,1);
    Dict* vec=smb_section(ini,"vec");smb_actor_count=vec?fpt_integer(vec,"total_agents",1,1,10000000):1;
    smb_buffers=vec?fpt_integer(vec,"num_buffers",1,1,10000000):1;
    Dict* base=smb_section(ini,"base");
    if(fpt_evaluating&&base&&dict_find(base,"eval_agents")&&dict_get(base,"eval_agents")>0)
        smb_actor_count=fpt_integer(base,"eval_agents",1,1,10000000);
    Dict* train=smb_section(ini,"train");
    smb_pool_gamma=train&&dict_find(train,"gamma")?dict_get(train,"gamma"):.99;
    smb_pool_lambda=train&&dict_find(train,"gae_lambda")?dict_get(train,"gae_lambda"):.95;
    smb_configured=true;
    Dict* options=&smb_fpg_options;
    if(!fpt_evaluating||!smb_fpg_fraction||!fpt_integer(options,"curriculum",0,0,1))return;
    if(checkpoint&&fpt_integer(options,"curriculum_resume",1,0,1)) {
        auto saved=fpt_read_progress(checkpoint);
        if(!saved.progress.empty()){fpt_eval_level=fpt_median_level(saved.progress);fpt_eval_bank_hash=saved.header.bank_hash;}
    }
    int frames=fpt_integer(options,"curriculum_eval_frames",0,0,425);
    if(frames) {
        fpt_eval_level=-1;for(int i=0;i<FPT_CURRICULUM_LEVELS;i++)if(fpt_curriculum_depths[i]==frames)fpt_eval_level=i;
        if(fpt_eval_level<0)throw std::runtime_error("curriculum_eval_frames must be a curriculum depth");
    }
}
// These hooks expand after the shared trainer's checkpoint resolver definition.
// Curriculum logic and its persistence remain entirely in this environment.
#define PUF_CONFIGURE(ini,mode) do { \
    char fpt_checkpoint_buffer[4096]; \
    const char* fpt_checkpoint=puf_checkpoint_path_key(ini,"load_model_path",fpt_checkpoint_buffer,sizeof(fpt_checkpoint_buffer)); \
    fpt_configure(ini,mode,fpt_checkpoint); \
} while(0)
static void fpt_setup_fpg(Dict* options) {
    if(fpt_host)return;auto setup=std::make_unique<FpgTimeHost>();
    auto& curriculum=setup->curriculum;curriculum.enabled=fpt_integer(options,"curriculum",0,0,1);
    curriculum.adaptive=fpt_integer(options,"curriculum_adaptive",1,0,1);
    curriculum.window=fpt_integer(options,"curriculum_window",16,1,4096);
    curriculum.confirmations=fpt_integer(options,"curriculum_confirmations",2,1,128);
    curriculum.threshold=fpt_number(options,"curriculum_threshold",0.8f,0.01f,1);
    curriculum.replay_fraction=fpt_number(options,"curriculum_replay",0.2f,0,0.9f);
    curriculum.retention=fpt_integer(options,"curriculum_retention",1,0,1);
    curriculum.demotion_confirmations=fpt_integer(options,"curriculum_demotion_confirmations",2,1,128);
    curriculum.demotion_threshold=fpt_number(options,"curriculum_demotion_threshold",.25f,0,1);
    if(curriculum.demotion_threshold>=curriculum.threshold)throw std::runtime_error("curriculum demotion threshold must be below promotion threshold");
    int start=fpt_integer(options,"curriculum_start_frames",3,3,425);curriculum.initial_level=-1;
    for(int i=0;i<FPT_CURRICULUM_LEVELS;i++)if(fpt_curriculum_depths[i]==start)curriculum.initial_level=i;
    if(curriculum.initial_level<0)throw std::runtime_error("curriculum_start_frames must be a curriculum depth (3,4,5,6,8,12,16,24,32,48,64,96,128,192,256,320,425)");
    if(fpt_evaluating){curriculum.adaptive=0;curriculum.replay_fraction=0;if(fpt_eval_level>=0)curriculum.initial_level=fpt_eval_level;}
    setup->bank=std::make_unique<SmbBank>(fpt_path(options,"reset_bank",curriculum.enabled?
        "build/mario_sim/fpg/curriculum/bank.bin":"build/mario_sim/fpg/pipe/bank.bin"));
    if(curriculum.enabled)fpt_require_natural_bank(*setup->bank);else fpt_require_pipe_bank(*setup->bank);
    if(curriculum.enabled&&fpt_eval_bank_hash&&fpt_eval_bank_hash!=setup->bank->header.payload_hash)
        throw std::runtime_error("evaluation curriculum checkpoint bank mismatch; use curriculum_resume=0 to choose a new evaluation bank");
    auto& c=setup->task;c.seed=(uint32_t)fpt_integer(options,"seed",73,1,2147483647);
    c.knobs=(uint32_t)fpt_integer(options,"generation_knobs",0,0,0);
    c.max_frames=fpt_integer(options,"max_frames",1800,1,1000000);c.task=SMB_TASK_FPG;
    c.fixed_stage=fpt_integer(options,"fixed_stage",0,0,0);
    c.world_count=fpt_integer(options,"world_variants",(int)setup->bank->header.worlds,1,(int)setup->bank->header.worlds);
    setup->eligible=setup->bank->select(c);
    auto& t=setup->time;
    t.bonus=fpt_number(options,"time_bonus",0.5f,0,10);
    t.scale=fpt_number(options,"time_target_scale",1,0.01f,100);
    t.slack=fpt_number(options,"time_slack_frames",8,0,10000);
    t.power=fpt_number(options,"time_power",1,0.05f,8);
    t.run_speed=fpt_number(options,"time_fallback_speed",2.5f,0.01f,100);
    t.setup_frames=fpt_number(options,"time_fallback_setup",24,0,10000);
    t.goal_x=FPT_PIPE_POLE_X;
    setup->module=fpt_path(options,"engine_module","build/mario_sim/runtime/cuda_replay.cubin");
    const char* path=fpt_path(options,"time_table",curriculum.enabled?
        "build/mario_sim/fpg/curriculum_targets.bin":"build/mario_sim/fpg/pipe_targets.bin");
    setup->table.resize(setup->bank->entries.size());
    if(strcmp(path,"None")&&strcmp(path,"none")) {
        FpgTimeTable table(path,*setup->bank,
            fpt_path(options,"engine_cpu_archive","build/mario_sim/runtime/logic_cpu.a"),setup->module.c_str());
        setup->table=std::move(table.entries);
    }
    if(curriculum.enabled)setup->eligible=fpt_curriculum_indices(*setup->bank,setup->table,&curriculum);
    size_t covered=0;for(unsigned i:setup->eligible)covered+=setup->table[i].best_frames!=0;
    fprintf(stderr,"[mario_sim/FPG] %s_templates=%zu worlds=%d knobs=%u timeout=%d cached=%zu fallback=%zu bonus=%.3g (estimated times)\n",
        curriculum.enabled?"curriculum":"pipe_exit",setup->eligible.size(),c.world_count,c.knobs,c.max_frames,covered,setup->eligible.size()-covered,t.bonus);
    if(curriculum.enabled)fprintf(stderr,"[mario_sim/FPG] curriculum start=%d reference_frames adaptive=%d window=%d confirmations=%d threshold=%.3g replay=%.3g\n",
        fpt_curriculum_depths[curriculum.initial_level],curriculum.adaptive,curriculum.window,curriculum.confirmations,curriculum.threshold,curriculum.replay_fraction);
    fpt_host=std::move(setup);
}
// Gate value of group g. Candidates: a regular on-route group's next (none at the end of its stage); a dense
// group's next `lookahead` dense groups of its chain. best = the candidate with lp_min_attempts outcomes and the
// largest pl = (wins+1)/(attempts+2), earliest on ties. base = teacher_gate(g, nullptr) without candidates, 0 when
// no candidate has enough outcomes, else teacher_gate(g, best); off-route regular groups get 0. The fade
// patience / (patience + attempts) applies while g has never won (patience 0 = off). With lookahead 1 and patience 0
// a regular group's value is exactly teacher_gate(g, next).
static double smb_route_gate(const SmbTeacherHost& t,size_t g) {
    const auto& x=t.groups[g];int candidates[16];int count=0;
    if(!t.dense.empty()&&t.dense[g]) {
        for(int k=t.dense_next[g];k>=0&&count<t.lookahead&&count<16;k=t.dense_next[k])candidates[count++]=k;
    } else if(t.on_route[g]) {
        if(t.next[g]>=0)candidates[count++]=t.next[g];
    } else return 0;
    double base;
    if(!count)base=teacher_gate(x,nullptr,t.params);
    else {
        auto pl=[](const TeacherGroup& y){return ((double)y.wins+1)/((double)y.attempts+2);};
        int best=-1;
        for(int i=0;i<count;i++) {
            const auto& c=t.groups[candidates[i]];
            if(c.attempts<(uint64_t)t.params.lp_min_attempts)continue;
            if(best<0||pl(c)>pl(t.groups[best]))best=candidates[i];
        }
        base=best<0?0:teacher_gate(x,&t.groups[best],t.params);
    }
    double fade=t.patience==0||x.wins>0?1:t.patience/(t.patience+(double)x.attempts);
    return base*fade;
}
// Gate values of every group at the current statistics.
static void smb_teacher_gates(SmbTeacherHost& t) {
    t.gate.assign(t.groups.size(),0.0);
    for(size_t g=0;g<t.groups.size();g++)t.gate[g]=smb_route_gate(t,g);
}
// Segments: a dense group starts a new one unless the dense group before it links to it (dense_next).
static void smb_dense_segments(SmbTeacherHost& t) {
    size_t n=t.groups.size();t.dense_segment.assign(n,-1);t.segments=0;
    for(size_t g=0;g<n&&g<t.dense.size();g++) {
        if(!t.dense[g])continue;
        bool linked=g>0&&t.dense[g-1]&&t.dense_next[g-1]==(int32_t)g;
        if(!linked)t.segments++;
        t.dense_segment[g]=t.segments-1;
    }
}
// Sampling probabilities. Without dense groups: the single teacher_priorities call. With them and dense_share s:
// P_reg over the regular groups (dense ineligible); per segment k of K, P_k over that segment's groups alone with
// fixed weights (deaths 0, lp .2, stale .1, gate .7, floor .05) and rank power dense_rank_power, P_dense = P_k / K;
// prob = (1 - s) P_reg + s P_dense.
static void smb_teacher_probabilities(SmbTeacherHost& t,uint64_t now) {
    size_t n=t.groups.size(),dense=0;for(size_t g=0;g<t.dense.size();g++)dense+=t.dense[g];
    if(!dense||t.dense_share<=0){teacher_priorities(t.groups,now,t.params,&t.gate);return;}
    if(t.dense_segment.size()!=n||t.segments<=0)throw std::runtime_error("practice teacher: dense segments not built");
    for(size_t g=0;g<n;g++)t.groups[g].eligible=!t.dense[g];
    teacher_priorities(t.groups,now,t.params,&t.gate);
    std::vector<double> regular(n),dense_prob(n,0);for(size_t g=0;g<n;g++)regular[g]=t.groups[g].prob;
    TeacherParams q=t.params;q.weight_deaths=0;q.weight_lp=0.2;q.weight_stale=0.1;q.weight_gate=0.7;q.floor=0.05;
    q.rank_power=t.dense_rank_power;
    for(int k=0;k<t.segments;k++) {
        for(size_t g=0;g<n;g++)t.groups[g].eligible=t.dense_segment[g]==k;
        teacher_priorities(t.groups,now,q,&t.gate);
        for(size_t g=0;g<n;g++)if(t.dense_segment[g]==k)dense_prob[g]=t.groups[g].prob/(double)t.segments;
    }
    for(size_t g=0;g<n;g++){t.groups[g].eligible=1;t.groups[g].prob=(1-t.dense_share)*regular[g]+t.dense_share*dense_prob[g];}
}
// Route order of groups: each group's smallest SMB_BANK_ROUTE source_frame; within a stage, sorted by it, the next
// on-route group follows. Groups without route entries are off-route (gate 0, nobody's next).
static void smb_route_order(const std::vector<TeacherGroup>& groups,const std::vector<uint32_t>& offsets,
        const std::vector<SmbBankEntry>& bank,std::vector<int32_t>* next,std::vector<uint8_t>* on_route) {
    size_t n=groups.size();next->assign(n,-1);on_route->assign(n,0);
    std::vector<std::pair<uint32_t,size_t>> first[32];
    for(size_t g=0;g<n;g++) {
        uint32_t best=UINT32_MAX;
        for(uint32_t k=offsets[g];k<offsets[g+1];k++)if(bank[k].flags&SMB_BANK_ROUTE)best=std::min(best,bank[k].source_frame);
        if(best==UINT32_MAX)continue;
        int level=groups[g].level;if(level<0||level>=32)throw std::runtime_error("practice teacher group outside the 32 stages");
        (*on_route)[g]=1;first[level].push_back({best,g});
    }
    for(auto& list:first) {
        std::sort(list.begin(),list.end());
        for(size_t i=0;i+1<list.size();i++)(*next)[list[i].second]=(int32_t)list[i+1].second;
    }
}
// Sampling probabilities at a refresh: pool mode ranks the stored value-error scores (teacher_plr_priorities);
// otherwise the gate values and the bandit mixture.
// Two-step pick (v4, pool_blocks; the same rule as chess_teacher.h cplr_blocks): the fresh starts (the 32 level starts)
// and the saved states (archive cells) are two blocks. Block share = its mean seen score over the sum of both means; a
// block with no seen member takes the other's mean; inside a block the rank priorities stay as they are. With ranks over
// all ~16,000 groups the 32 starts got one cell's share each (~0% of resets once the archive filled).
static double smb_pool_blocks(SmbTeacherHost& t) {
    size_t n=t.groups.size(),f0=t.pool_start_first,f1=f0+32;double sf=0,sc=0,mf=0,mc=0;int nf=0,nc=0,ef=0,ec=0;
    for(size_t g=0;g<n;g++){if(!t.groups[g].eligible)continue;bool fr=g>=f0&&g<f1;
        if(fr){ef=1;mf+=t.groups[g].prob;}else{ec=1;mc+=t.groups[g].prob;}
        if(!t.pool_seen[g])continue;if(fr){sf+=t.pool_score[g];nf++;}else{sc+=t.pool_score[g];nc++;}}
    if(!ef||!ec||mf<=0||mc<=0){t.pool_fresh_share=ef&&!ec?1.0:0.0;return t.pool_fresh_share;}
    double af=nf?sf/nf:-1,ac=nc?sc/nc:-1;
    if(t.pool_blocks==2&&(t.pool_learn||t.pool_mix>0)) {
        // v5 (2026-11-22): a block's score = its outcome-weighted p(1-p) from ALL its recent outcomes, not only groups
        // past 30. Per group the unbiased estimate of p(1-p) from n outcomes with w wins is w(n-w)/(n(n-1)); weighted
        // by n this sums to w(n-w)/(n-1) over sum n. With continuing episodes most cells had < 30 outcomes, so the
        // saved block was unscored and the share sat at exactly 0.5 for the whole of learnv4b.
        double qf=0,qc=0,wf=0,wc=0;
        for(size_t g=0;g<n;g++){if(!t.groups[g].eligible)continue;double m=t.learn_n[g],w=t.learn_w[g];if(m<2)continue;
            double e=w*(m-w)/(m-1);if(e<0)e=0;bool fr=g>=f0&&g<f1;if(fr){qf+=e;wf+=m;}else{qc+=e;wc+=m;}}
        af=wf>0?qf/wf:-1;ac=wc>0?qc/wc:-1;
    }
    if(t.pool_blocks==3) {
        // v6 (2026-11-23): a block's score = p(1-p) of its COMBINED win rate p = sum(wins) / sum(outcomes) over its
        // groups' recent outcomes (kept for pool_blocks = 3 under any scoring; 2026-11-29: with value-error scores the
        // split comes from these outcomes and the ranks inside each block stay value-error). v5 averaged each group's
        // own p(1-p), which is near 0 for saved cells that almost always win or almost always lose even when the block
        // as a whole is half-won; learnv5b slid 22 -> 10/32 full games under it.
        double nf2=0,wf2=0,nc2=0,wc2=0;
        for(size_t g=0;g<n;g++){if(!t.groups[g].eligible)continue;double m=t.learn_n[g],w=t.learn_w[g];if(m<1)continue;
            bool fr=g>=f0&&g<f1;if(fr){nf2+=m;wf2+=w;}else{nc2+=m;wc2+=w;}}
        af=nf2>0?(wf2/nf2)*(1-wf2/nf2):-1;ac=nc2>0?(wc2/nc2)*(1-wc2/nc2):-1;
    }
    if(af<0)af=ac;if(ac<0)ac=af;if(af<0)af=ac=1;
    double pf=af+ac>0?af/(af+ac):.5;
    for(size_t g=0;g<n;g++){if(!t.groups[g].eligible)continue;bool fr=g>=f0&&g<f1;t.groups[g].prob*=fr?pf/mf:(1-pf)/mc;}
    t.pool_fresh_share=pf;return pf;
}
// Within each stage split between starts and cells by recent learnability,
// then apply the existing PLR/staleness mix over that stage's cells.
static double smb_pool_lines(SmbTeacherHost& t,uint64_t now) {
    size_t n=t.groups.size(),f0=t.pool_start_first,f1=f0+32;if(n<f1)return t.pool_fresh_share;
    std::vector<int32_t> keep(n);for(size_t g=0;g<n;g++)keep[g]=t.groups[g].eligible;
    std::vector<double> out(n,0.0);
    size_t faded_cells=0,covered_cells=0,live_cells=0,unpassed_cells=0;
    double fresh=0,unpassed_mass=0;
    for(int L=0;L<32;L++) {
        if(!keep[f0+L])continue;
        double W=t.line_w[L];
        size_t cells=0;double cn=0,cw=0;
        for(size_t g=0;g<n;g++){bool in=keep[g]&&!(g>=f0&&g<f1)&&t.groups[g].level==L;
            if(in&&t.pool_cover==1&&g<t.covered.size()&&t.covered[g]){in=false;covered_cells++;}
            t.groups[g].eligible=in?1:0;if(in){cells++;live_cells++;cn+=t.learn_n[g];cw+=t.learn_w[g];}}
        double share=1;
        if(cells) {
            teacher_plr_priorities(t.groups,t.pool_score,t.pool_seen,now,t.pool_rank_power,t.pool_staleness,t.archive_adaptive!=0);
            if(t.pool_cover==2) {   // wither: need = the share of runs from elsewhere that failed in the cell (smoothed)
                double ns=0;
                for(size_t g=0;g<n;g++)if(t.groups[g].eligible){double a=g<t.tn.size()?t.tn[g]:0,b=g<t.tw.size()?t.tw[g]:0;t.groups[g].prob=(a-b+1)/(a+2);ns+=t.groups[g].prob;}
                for(size_t g=0;g<n;g++)if(t.groups[g].eligible)t.groups[g].prob/=ns;
            }
            if(t.pool_fade>0) {   // fade: the cell's own record decides how much of its probability it keeps
                double fs=0;
                for(size_t g=0;g<n;g++)if(t.groups[g].eligible){double p=(t.learn_w[g]+t.pool_fade)/(t.learn_n[g]+2*t.pool_fade),f=4*p*(1-p);
                    t.groups[g].prob*=f;fs+=t.groups[g].prob;if(f<.1)faded_cells++;}
                if(fs>0)for(size_t g=0;g<n;g++)if(t.groups[g].eligible)t.groups[g].prob/=fs;
            }
            double m=t.learn_n[f0+L],w=t.learn_w[f0+L],qs=m>=1?(w/m)*(1-w/m):-1,qc=cn>=1?(cw/cn)*(1-cw/cn):-1;
            if(qs<0)qs=qc;if(qc<0)qc=qs;if(qs<0)qs=qc=1;
            share=qs+qc>0?qs/(qs+qc):.5;if(share<t.pool_line_start_min)share=t.pool_line_start_min;
            for(size_t g=0;g<n;g++)if(t.groups[g].eligible){out[g]=W*(1-share)*t.groups[g].prob;
                if(t.pool_cover==2&&(g>=t.tn.size()||t.tn[g]<1)){unpassed_cells++;unpassed_mass+=out[g];}}
        }
        out[f0+L]=W*share;fresh+=W*share;
    }
    for(size_t g=0;g<n;g++){t.groups[g].eligible=keep[g];t.groups[g].prob=out[g];}
    t.pool_fresh_share=fresh;
    if(t.refreshes%64==0) {   // the five heaviest lines, for the log
        int order[32];for(int L=0;L<32;L++)order[L]=L;
        std::sort(order,order+32,[&](int a,int b){return t.line_w[a]>t.line_w[b];});
        fprintf(stderr,"[mario_sim/pool] lines at refresh %llu:",(unsigned long long)t.refreshes);
        for(int k=0;k<5;k++)fprintf(stderr," %d-%d %.3f",order[k]/4+1,order[k]%4+1,t.line_w[order[k]]);
        if(t.pool_cover==1)fprintf(stderr," | cells sampled %zu, covered %zu",live_cells,covered_cells);
        if(t.pool_cover==2)fprintf(stderr," | cells %zu, never passed %zu with %.3f of all practice",live_cells,unpassed_cells,unpassed_mass);
        if(t.pool_fade>0)fprintf(stderr," | cells %zu, faded below 0.1: %zu",live_cells,faded_cells);
        if(t.archive_young)fprintf(stderr," | older states not stored %llu of %llu",(unsigned long long)t.archive_older,(unsigned long long)t.archive_commits);
        if(t.pool_arrive>0)fprintf(stderr," | obs: clocks hidden %d, enemy motion known in %llu of %llu observations",t.obs_hide,(unsigned long long)__atomic_load_n(&t.obs_motion,__ATOMIC_RELAXED),(unsigned long long)__atomic_load_n(&t.obs_calls,__ATOMIC_RELAXED));
        fprintf(stderr," | arrivals stored %llu, missed %llu, runs started from one %llu",(unsigned long long)__atomic_load_n(&t.archive_arrivals,__ATOMIC_RELAXED),(unsigned long long)__atomic_load_n(&t.archive_arrival_misses,__ATOMIC_RELAXED),(unsigned long long)__atomic_load_n(&t.arrival_starts,__ATOMIC_RELAXED));
        if(t.pool_generate>0)fprintf(stderr," | generated starts: %llu made, %llu failed, %llu runs started from one",(unsigned long long)__atomic_load_n(&t.gen_made,__ATOMIC_RELAXED),(unsigned long long)__atomic_load_n(&t.gen_failed,__ATOMIC_RELAXED),(unsigned long long)__atomic_load_n(&t.gen_starts,__ATOMIC_RELAXED));
        if(t.pool_generate_forms>0)fprintf(stderr," (big %llu, fire %llu)",(unsigned long long)__atomic_load_n(&t.gen_big,__ATOMIC_RELAXED),(unsigned long long)__atomic_load_n(&t.gen_fire,__ATOMIC_RELAXED));
        if(t.pool_generate_halfway>0)fprintf(stderr," | halfway restarts: %llu made, %llu runs started from one",(unsigned long long)__atomic_load_n(&t.gen_half_made,__ATOMIC_RELAXED),(unsigned long long)__atomic_load_n(&t.gen_half_starts,__ATOMIC_RELAXED));
        if(!t.pinned.empty())fprintf(stderr," | pinned starts %llu",(unsigned long long)__atomic_load_n(&t.pinned_starts,__ATOMIC_RELAXED));
        {int any=0;for(int wd=0;wd<32;wd++){unsigned long long c=__atomic_load_n(&t.warp_to[wd],__ATOMIC_RELAXED);if(c){fprintf(stderr,"%s%d-%d %llu",any?", ":" | warps by destination: ",wd/4+1,wd%4+1,c);any=1;}}}
        fprintf(stderr," | wrong warps %llu | warps %llu\n",(unsigned long long)__atomic_load_n(&t.glitch_events,__ATOMIC_RELAXED),(unsigned long long)t.warp_events);
    }
    return fresh;
}
// Refresh holds cpu_cdf exclusively. Only normal games contribute failure mass.
static void smb_stage_weights(SmbTeacherHost& t) {
    bool useful[32]={};
    if(fpt_host->backward.enabled) {
        for(const auto& demo:fpt_host->backward.demos)useful[demo.stage]=true;
    } else {
        for(const auto& x:t.groups)if(x.eligible&&(unsigned)x.level<32)useful[x.level]=true;
    }
    std::lock_guard<std::mutex> lock(t.slot_lock);
    int eligible=0;
    double mass=0;
    for(int st=0;st<32;st++)if(useful[st]){
        eligible++;
        mass+=t.mass[st];
    }
    t.target=t.share<0?std::min(1.0,mass)/3.0:t.share;
    for(int st=0;st<32;st++) {
        t.line_w[st]=0;
        if(!useful[st])continue;
        double w=mass>0?t.mass[st]/mass:1.0/eligible;
        t.line_w[st]=t.pool_line_floor/eligible+(1-t.pool_line_floor)*w;
    }
}

static void smb_stage_draws(SmbTeacherHost& t) {
    for(auto& draw:t.draws)draw.clear();
    if(fpt_host->backward.enabled) {
        auto& demos=fpt_host->backward.demos;
        for(int i=0;i<(int)demos.size();i++)t.draws[demos[i].stage].add(i,1);
        return;
    }
    for(int g=0;g<(int)t.groups.size();g++) {
        const auto& x=t.groups[g];
        if(x.eligible&&(unsigned)x.level<32)t.draws[x.level].add(g,x.prob);
    }
    // A block with zero PLR weight may still be the only restore for its stage.
    for(int g=0;g<(int)t.groups.size();g++) {
        const auto& x=t.groups[g];
        if(x.eligible&&(unsigned)x.level<32&&t.draws[x.level].groups.empty())
            t.draws[x.level].add(g,1);
    }
}

// Divide the global integer budget across buffers, including its remainder.
static int smb_capacity(const SmbTeacherHost& t,int buffer) {
    int k=(int)floor(smb_actor_count*t.target);
    return k/smb_buffers+(buffer<k%smb_buffers);
}

// Hold slot_lock across release and replacement, including forced resets.
static void smb_pool_release(SmbTeacherHost& t,Env* env) {
    if(!env->is_practice)return;
    auto& slots=t.slots[env->pool_buffer];
    assert(slots.active>0&&slots.by_stage[env->pool_charge]>0);
    slots.active--;
    slots.by_stage[env->pool_charge]--;
    env->is_practice=0;
}

static void smb_reserve(SmbTeacherHost& t,Env* env) {
    std::lock_guard<std::mutex> lock(t.slot_lock);
    smb_pool_release(t,env);
    int k=smb_capacity(t,env->pool_buffer);
    auto& slots=t.slots[env->pool_buffer];
    if(slots.active>=k)return; // falling auto targets drain at episode boundaries
    int stage=-1;
    double best=0;
    for(int st=0;st<32;st++) {
        double shortage=k*t.line_w[st]-slots.by_stage[st];
        if(shortage>best){stage=st;best=shortage;}
    }
    if(stage<0)return;
    slots.active++;
    slots.by_stage[stage]++;
    env->pool_charge=stage;
    env->is_practice=1;
}

static void smb_teacher_distribution(SmbTeacherHost& t,uint64_t now) {
    if(t.pool){
        smb_stage_weights(t);
        teacher_plr_priorities(t.groups,t.pool_score,t.pool_seen,now,t.pool_rank_power,t.pool_staleness,t.archive_adaptive!=0);
        if(t.pool_mix>0) {   // pool_mix: blend in the p(1 - p) rank distribution
            size_t n=t.groups.size();t.mix_prob.resize(n);for(size_t g=0;g<n;g++)t.mix_prob[g]=t.groups[g].prob;
            teacher_plr_priorities(t.groups,t.mix_score,t.mix_seen,now,t.pool_rank_power,t.pool_staleness,t.archive_adaptive!=0);
            for(size_t g=0;g<n;g++)t.groups[g].prob=(1-t.pool_mix)*t.mix_prob[g]+t.pool_mix*t.groups[g].prob;
        }
        if(t.pool_blocks&&(double)t.agent_steps>=t.pool_blocks_from){if(t.pool_blocks==4)smb_pool_lines(t,now);else smb_pool_blocks(t);
            if(t.pool_blocks_from>0&&!t.pool_blocks_started){t.pool_blocks_started=true;
                fprintf(stderr,"[mario_sim/pool] two-step pick on at refresh %llu steps %llu fresh_share %.4f\n",(unsigned long long)t.refreshes,(unsigned long long)t.agent_steps,t.pool_fresh_share);}
            if(t.refreshes%64==0)fprintf(stderr,"[mario_sim/pool] refresh %llu steps %llu fresh_share %.4f\n",(unsigned long long)t.refreshes,(unsigned long long)t.agent_steps,t.pool_fresh_share);}}
    if(t.pool)smb_stage_draws(t);
    else{smb_teacher_gates(t);smb_teacher_probabilities(t,now);}
}
// Fold the counter deltas since the previous refresh into the groups and rebuild the sampling CDF.
// Counter blocks are t.stride apart (the group count unless archive mode reserved more).
static void smb_teacher_fold(SmbTeacherHost& t,const uint32_t* now_counters,uint64_t now) {
    size_t n=t.groups.size(),s=t.stride?t.stride:n;const uint32_t* prev=t.previous.data();
    for(size_t g=0;g<n;g++) {
        uint32_t selected=now_counters[g]-prev[g],attempts=now_counters[s+g]-prev[s+g];
        uint32_t wins=now_counters[2*s+g]-prev[2*s+g],weights=now_counters[3*s+g]-prev[3*s+g];
        auto& group=t.groups[g];
        if(attempts)teacher_record(group,attempts,wins,t.params);
        if(weights)teacher_add_mass(group,weights,now,t.params);
        if(selected)group.last_selected=now;
    }
    t.death_events+=now_counters[4*s]-prev[4*s];
    t.loop_events+=now_counters[4*s+1]-prev[4*s+1];t.wrong_exit_events+=now_counters[4*s+2]-prev[4*s+2];
    t.route_loops_passed+=now_counters[4*s+3]-prev[4*s+3];t.forward_exits+=now_counters[4*s+4]-prev[4*s+4];
    if(now_counters[4*s+5]!=prev[4*s+5]) {   // warps: frames on which an actor's stage number jumped by more than one
        if(!t.warp_events)fprintf(stderr,"[mario_sim/practice] first warp-zone clear (the stage number jumped by more than one) by agent step %.0f\n",(double)t.agent_steps);
        t.warp_events+=now_counters[4*s+5]-prev[4*s+5];
    }
    std::copy(now_counters,now_counters+4*s+SMB_TEACHER_EVENTS,t.previous.begin());
    smb_teacher_distribution(t,now);teacher_cdf(t.groups,&t.cdf);t.refreshes++;
}
// Restore saved group statistics by key (the step counter restarts, so stamps return to zero).
static size_t smb_teacher_restore(SmbTeacherHost& t,const std::vector<TeacherGroup>& saved) {
    std::map<uint64_t,const TeacherGroup*> by_key;for(const auto& g:saved)by_key[g.key]=&g;size_t matched=0;
    for(auto& g:t.groups) {
        auto it=by_key.find(g.key);if(it==by_key.end())continue;
        const auto& s=*it->second;g.fast=s.fast;g.slow=s.slow;g.attempts=s.attempts;g.wins=s.wins;g.deaths=s.deaths;
        g.death_stamp=g.last_selected=0;matched++;
    }
    return matched;
}
// Route table: entries flagged SMB_BANK_ROUTE sorted by (stage, source_frame); within a stage, two consecutive
// entries with different area keys a != b add the pair (a, b) once. area = stage<<16 | area data pointer.
static void smb_route_pairs(const std::vector<SmbBankEntry>& entries,std::vector<uint32_t>* from,std::vector<uint32_t>* to) {
    std::vector<const SmbBankEntry*> route;
    for(const auto& e:entries)if(e.flags&SMB_BANK_ROUTE)route.push_back(&e);
    std::stable_sort(route.begin(),route.end(),[](const SmbBankEntry* a,const SmbBankEntry* b) {
        return a->stage!=b->stage?a->stage<b->stage:a->source_frame<b->source_frame;});
    from->clear();to->clear();
    auto area=[](const SmbBankEntry* e){const auto* m=e->scene.initial.ram;
        return ((m[0x75f]*4u+m[0x75c])<<16)|(m[0xe7]+256u*m[0xe8]);};
    for(size_t i=1;i<route.size();i++) {
        if(route[i]->stage!=route[i-1]->stage)continue;
        uint32_t a=area(route[i-1]),b=area(route[i]);if(a==b)continue;
        bool seen=false;for(size_t k=0;k<from->size();k++)seen|=(*from)[k]==a&&(*to)[k]==b;
        if(!seen){from->push_back(a);to->push_back(b);}
    }
}
static void smb_setup_teacher(FpgTimeHost& h,Dict* d,const SmbBank* practice) {
    auto& t=h.teacher;
    t.group_width=fpt_integer(d,"practice_group_width",256,32,2048);
    t.success_distance=fpt_integer(d,"practice_success_distance",512,1,65536);
    t.attempt_frames=fpt_integer(d,"practice_attempt_frames",2400,1,108000);
    t.refresh_steps=fpt_integer(d,"practice_refresh_steps",256,1,100000000);
    auto& p=t.params;
    p.upstream_groups=fpt_integer(d,"practice_upstream_groups",6,0,1024);
    p.death_half_life=fpt_real(d,"practice_death_half_life",20e6,1,1e18);
    p.lp_fast=fpt_real(d,"practice_lp_fast",.05,0,1);p.lp_slow=fpt_real(d,"practice_lp_slow",.005,0,1);
    p.lp_min_attempts=fpt_integer(d,"practice_lp_min_attempts",5,1,1000000);
    p.weight_deaths=fpt_real(d,"practice_weight_deaths",.5,0,1000);
    p.weight_lp=fpt_real(d,"practice_weight_lp",.35,0,1000);
    p.weight_stale=fpt_real(d,"practice_weight_stale",.15,0,1000);
    p.rank_power=fpt_real(d,"practice_rank_power",1,0,16);
    p.floor=fpt_real(d,"practice_floor",.1,0,1);
    p.weight_gate=fpt_real(d,"practice_weight_gate",0,0,10);
    teacher_validate(p);
    t.dense_share=fpt_real(d,"practice_dense_share",0,0,0.9);
    t.lookahead=fpt_integer(d,"practice_gate_lookahead",1,1,16);
    t.patience=fpt_real(d,"practice_gate_patience",0,0,1e9);
    t.dense_gap=fpt_integer(d,"practice_dense_gap",0,0,100000);
    t.dense_rank_power=fpt_real(d,"practice_dense_rank_power",1,0.05,16);
    // Pool mode (t.pool, set by fpt_setup): dense entries join section groups, practice_dense_share is ignored, and
    // the 32 level-start groups follow the section groups.
    if(t.pool) {
        t.pool_rank_power=fpt_real(d,"pool_rank_power",1,0.05,16);t.pool_staleness=fpt_real(d,"pool_staleness",.3,0,1);
        t.share=fpt_real(d,"pool_share",1,-1e30,1);
        t.max_steps=fpt_integer(d,"pool_max_steps",0,0,1000000);
        t.slots.resize(smb_buffers);
        t.pool_relative=fpt_integer(d,"pool_relative",1,0,1);t.pool_regret=fpt_integer(d,"pool_regret",0,0,2);t.pool_learn=fpt_integer(d,"pool_learnability",0,0,1);t.pool_flag_clear=fpt_integer(d,"pool_flag_clear",1,0,1);t.pool_continue=fpt_integer(d,"pool_continue",0,0,1);t.pool_continue_share=fpt_real(d,"pool_continue_share",1,0,1);t.pool_blocks=fpt_integer(d,"pool_blocks",0,0,4);t.pool_line_floor=fpt_real(d,"pool_line_floor",.1,0,1);t.pool_fade=fpt_real(d,"pool_fade",0,0,1e6);t.pool_line_start_min=fpt_real(d,"pool_line_start_min",.05,0,1);t.pool_cover=fpt_integer(d,"pool_cover",0,0,2);t.pool_cover_min=fpt_integer(d,"pool_cover_min",30,1,1000000);t.pool_cover_rate=fpt_real(d,"pool_cover_rate",.98,0,1);t.pool_blocks_from=fpt_real(d,"pool_blocks_from",0,0,1e15);t.pool_mix=fpt_real(d,"pool_mix",0,0,1);
        t.pool_eps=std::max((double)h.game.checkpoint_reward,1e-3);
        t.pool_gamma=smb_pool_gamma;t.pool_lambda=smb_pool_lambda;t.dense_share=0;
    }
    if(t.archive){t.archive_period=fpt_integer(d,"pool_archive_period",8,1,1000000);t.archive_ground=fpt_integer(d,"pool_archive_ground",0,0,1);t.archive_young=fpt_integer(d,"pool_archive_young",0,0,2);t.obs_hide=fpt_integer(d,"obs_hide",0,0,1);t.obs_velocity=fpt_integer(d,"obs_velocity",0,0,1);t.obs_more=fpt_integer(d,"obs_more",0,0,1);t.obs_strict=fpt_integer(d,"obs_strict",0,0,1);if(t.obs_strict&&t.obs_more)throw std::runtime_error("game.obs_strict = 1 hides inputs that game.obs_more = 1 shows; set one");if(t.obs_strict)fprintf(stderr,"[mario_sim] obs_strict = 1: tiles drawn alike are shown alike (0x44, 0x5f, 0x60 as 0x00; 0x47 as 0x52); player inputs 2 3 4 27 28 29 30 31 38 39 42 43 44 45 46 63 and each entity's frame timer, interval timer and collision bit are shown as 0\n");if(t.obs_more&&!t.obs_hide)throw std::runtime_error("game.obs_more needs game.obs_hide = 1 (it reuses the two clock inputs)");if(t.obs_more)fprintf(stderr,"[mario_sim] obs_more = 1: pipe destination, warp-zone flag, timer and flag sub-pixel are shown in player inputs 34, 35, 44, 45\n");if(t.obs_hide)fprintf(stderr,"[mario_sim] obs_hide = 1: the frame counter bit and the interval timer (player inputs 44, 45) are shown as 0\n");if(t.obs_velocity)fprintf(stderr,"[mario_sim] obs_velocity = 1: entity velocities are taken over the frames between two observations\n");t.pool_arrive=fpt_real(d,"pool_arrive",0,0,1);t.pool_generate=fpt_real(d,"pool_generate",0,0,1);t.pool_generate_forms=fpt_real(d,"pool_generate_forms",0,0,1);t.pool_generate_halfway=fpt_real(d,"pool_generate_halfway",0,0,1);if(t.pool_arrive>0)t.arrivals.resize((size_t)32*SMB_ARRIVE_RING);if(t.pool_arrive>0)fprintf(stderr,"[mario_sim/pool] pool_arrive = %g: after that share of clears the simulator plays on into the next level and stores the state normal play begins in as a saved state of that level (age 0)\n",t.pool_arrive);if(t.archive_young==2)fprintf(stderr,"[mario_sim/pool] pool_archive_young = 2: inside each quarter of a cell's box the stored state reached in fewer frames is kept; a quarter with no state takes a slot from the fullest quarter\n");if(t.archive_young==1)fprintf(stderr,"[mario_sim/pool] pool_archive_young = 1: a full cell keeps a stored state reached in fewer frames from the level start than the new one\n");if(t.archive_ground)fprintf(stderr,"[mario_sim/pool] pool_archive_ground = 1: states are saved only while the player stands on the ground\n");t.archive_survive=fpt_integer(d,"pool_archive_survive",30,1,1000000);
        t.archive_height=fpt_integer(d,"pool_archive_height",0,0,240);t.archive_progress=fpt_integer(d,"pool_archive_progress",1,0,1);
        t.archive_max_cells=(size_t)fpt_integer(d,"pool_archive_max_cells",SMB_ARCHIVE_GROUPS,64,1048576);t.archive_capacity=t.archive_max_cells-32;}
    if(t.archive_adaptive) {
        t.archive_max_level=fpt_integer(d,"pool_archive_max_level",3,0,8);t.archive_min_level=fpt_integer(d,"pool_archive_min_level",0,0,t.archive_max_level);t.archive_keep_value=fpt_integer(d,"pool_archive_keep_value",0,0,1);if(t.archive_keep_value)fprintf(stderr,"[mario_sim/pool] pool_archive_keep_value = 1: a full cell replaces its lowest-valued state, only for a newcomer valued higher (states without a value go first, the nearest of them)\n");if(t.archive_min_level)fprintf(stderr,"[mario_sim/pool] pool_archive_min_level = %d: every cell is made at level %d, %d x %d px%s\n",t.archive_min_level,t.archive_min_level,t.group_width>>t.archive_min_level,(int)SMB_ARCHIVE_HEIGHT>>t.archive_min_level,t.archive_min_level==t.archive_max_level?"; cells never split":"");t.archive_split_attempts=fpt_integer(d,"pool_archive_split_attempts",200,1,1000000000);t.archive_stuck_attempts=fpt_integer(d,"pool_archive_stuck_attempts",0,0,1000000000);
        if(t.group_width%(1<<t.archive_max_level))throw std::runtime_error("game.pool_archive_adaptive: practice_group_width must be a multiple of 2^pool_archive_max_level");
    }
    if(t.archive_split_rule){t.archive_value_gap=fpt_real(d,"pool_archive_value_gap",.1,0,10);t.archive_value_min=fpt_integer(d,"pool_archive_value_min",2,1,8);}
    // Group = one section of one loaded area: area = stage<<16 | area data pointer (the frontier key of
    // smb_game_track_progress), section = x / group_width. Entries are copied group-major.
    // SMB_BANK_DENSE entries are skipped unless practice_dense_share > 0; then each is its own group, appended after
    // the regular groups in (stage, source_frame) order with key 1<<63 | stage<<32 | source_frame and reserved = 1.
    // Pool mode: section = max(0, signed x) / group_width for every entry (dense ones included).
    auto entry_section=[&](const uint8_t* m){return (t.pool?std::max(0,smb_game_x(m)):fpt_x(m,0))/t.group_width;};
    std::map<uint64_t,std::vector<const SmbBankEntry*>> by_key;std::vector<const SmbBankEntry*> dense_entries;
    if(practice&&!t.archive)for(const auto& e:practice->entries) {
        if((e.flags&SMB_BANK_DENSE)&&!t.pool){if(t.dense_share>0)dense_entries.push_back(&e);continue;}
        const auto* m=e.scene.initial.ram;
        uint32_t stage=m[0x75f]*4u+m[0x75c],data=m[0xe7]+256u*m[0xe8];
        int section=entry_section(m);
        uint32_t area=(stage<<16)|data;
        by_key[((uint64_t)area<<16)|(uint64_t)section].push_back(&e);
    }
    if((by_key.empty()&&!t.archive)||by_key.size()+dense_entries.size()+(t.pool?32:0)>4096)
        throw std::runtime_error("practice teacher needs 1..4096 groups (regular plus dense; lower practice_dense_share to 0 or use fewer dense states)");
    for(const auto& [key,list]:by_key) {
        const auto* m=list[0]->scene.initial.ram;
        TeacherGroup g;g.key=key;g.area=(uint32_t)(key>>16);g.level=m[0x75f]*4+m[0x75c];
        g.section=entry_section(m);g.eligible=1;
        t.offsets.push_back((uint32_t)h.runtime_bank.size());t.area.push_back(g.area);t.section.push_back(g.section);
        for(const auto* e:list)h.runtime_bank.push_back(*e);
        t.groups.push_back(g);
    }
    t.regular=t.groups.size();
    std::stable_sort(dense_entries.begin(),dense_entries.end(),[](const SmbBankEntry* a,const SmbBankEntry* b) {
        return a->stage!=b->stage?a->stage<b->stage:a->source_frame<b->source_frame;});
    for(const auto* e:dense_entries) {
        const auto* m=e->scene.initial.ram;uint32_t stage=m[0x75f]*4u+m[0x75c];
        TeacherGroup g;g.key=(1ull<<63)|((uint64_t)stage<<32)|(uint64_t)e->source_frame;
        g.area=(stage<<16)|(uint32_t)(m[0xe7]+256*m[0xe8]);g.level=(int32_t)stage;
        g.section=std::max(0,smb_game_x(m))/t.group_width;g.eligible=1;g.reserved=1;
        t.offsets.push_back((uint32_t)h.runtime_bank.size());t.area.push_back(g.area);t.section.push_back(g.section);
        h.runtime_bank.push_back(*e);t.groups.push_back(g);
    }
    // Pool mode: one level-start group per stage, holding a copy of that stage's game root (reset as smb_game_reset).
    if(t.pool) {
        t.pool_start_first=t.groups.size();
        for(int stage=0;stage<32;stage++) {
            TeacherGroup g;g.key=(3ull<<62)|(uint64_t)stage;g.area=(uint32_t)stage<<16;g.level=stage;g.section=0;g.eligible=1;g.reserved=2;
            t.offsets.push_back((uint32_t)h.runtime_bank.size());t.area.push_back(g.area);t.section.push_back(0);
            SmbBankEntry root=h.runtime_bank[h.game.roots[stage]];h.runtime_bank.push_back(root);t.groups.push_back(g);
        }
    }
    // Pool mode, game.pool_stage >= 0: only that stage's groups are sampled (fast single-level tests).
    if(t.pool){int only=fpt_integer(d,"pool_stage",-1,-1,31);t.pool_stage=only;if(only>=0)for(auto& g:t.groups)g.eligible=g.level==only;
        double mask=fpt_real(d,"pool_stages",0,0,4294967295.0);t.pool_stages=(uint32_t)mask;
        if((double)t.pool_stages!=mask)throw std::runtime_error("game.pool_stages must be a whole number (a bitmask of stages)");
        if(t.pool_stages&&only>=0)throw std::runtime_error("game.pool_stages and game.pool_stage cannot both be set");
        if(t.pool_stages)for(auto& g:t.groups)g.eligible=g.level>=0&&g.level<32&&((t.pool_stages>>g.level)&1u);
        double smask=fpt_real(d,"pool_start_stages",0,0,4294967295.0);t.pool_start_stages=(uint32_t)smask;
        if((double)t.pool_start_stages!=smask)throw std::runtime_error("game.pool_start_stages must be a whole number (a bitmask of stages)");
        if(t.pool_start_stages) {
            for(auto& g:t.groups)if(g.reserved==2)g.eligible=g.eligible&&g.level>=0&&g.level<32&&((t.pool_start_stages>>g.level)&1u);
            fprintf(stderr,"[mario_sim/pool] pool_start_stages = %u: only these stages' level starts are sampled; the saved states of every stage stay eligible\n",t.pool_start_stages);
        }}
    t.offsets.push_back((uint32_t)h.runtime_bank.size());
    size_t n=t.groups.size();
    t.dense.assign(n,0);t.dense_frame.assign(n,0);t.dense_next.assign(n,-1);
    for(size_t g=t.regular;g<n&&!t.pool;g++) {
        t.dense[g]=1;t.dense_frame[g]=h.runtime_bank[t.offsets[g]].source_frame;
        // The chain links consecutive dense groups of a stage, but not across a frame gap above practice_dense_gap.
        if(g>t.regular&&t.groups[g-1].level==t.groups[g].level&&(t.dense_gap==0||t.dense_frame[g]-t.dense_frame[g-1]<=(uint32_t)t.dense_gap))
            t.dense_next[g-1]=(int32_t)g;
    }
    smb_dense_segments(t);
    // Archive mode: everything the reset path and the counter adds touch is sized or reserved for archive_max_cells
    // (game.pool_archive_max_cells) here, so the groups the refresh appends never move a pointer.
    size_t cap=t.archive?t.archive_max_cells:n;t.stride=cap;
    if(t.archive){t.cell_seen.assign(t.archive_capacity,0);t.moved_from.assign(t.archive_max_cells,0);t.moved_prev.assign(t.archive_max_cells,0);}
    if(t.archive){t.cdf.reserve(cap);t.offsets.reserve(cap+1);t.area.reserve(cap);t.section.reserve(cap);t.groups.reserve(cap);t.cells.reserve(cap);}
    t.counters.assign(4*cap+SMB_TEACHER_EVENTS,0);t.previous=t.counters;
    if(t.archive){t.quad.assign(8*cap,0);t.quad_prev=t.quad;t.qn.assign(4*cap,0);t.qw.assign(4*cap,0);}
    if(t.archive){t.thr.assign(2*cap,0);t.thr_prev=t.thr;t.tn.assign(cap,0);t.tw.assign(cap,0);t.covered.assign(cap,0);}
    if(t.pool) {
        t.pool_sum.assign(cap,0);t.pool_steps.assign(cap,0);t.pool_prev_sum.assign(cap,0);t.pool_prev_steps.assign(cap,0);
        t.mc_sum.assign(cap,0);t.mc_n.assign(cap,0);t.mc_prev_sum.assign(cap,0);t.mc_prev_n.assign(cap,0);t.mc_max.assign(cap,0);
        t.pool_score.assign(n,0.0);t.pool_seen.assign(n,0);t.learn_n.assign(n,0.0);t.learn_w.assign(n,0.0);t.mix_score.assign(n,0.0);t.mix_seen.assign(n,0);
    }
    if(practice) {
        smb_route_pairs(practice->entries,&t.pair_from,&t.pair_to);
        if(t.pair_from.size()>256)throw std::runtime_error("practice route table needs at most 256 area pairs");
        t.loop_key.clear();t.loop_x.clear();
        for(const auto& e:practice->entries)if((e.flags&SMB_BANK_ROUTE)&&(e.flags&SMB_BANK_ROUTE_LOOP)) {
            const auto* m=e.scene.initial.ram;
            t.loop_key.push_back(((m[0x75f]*4u+m[0x75c])<<16)|(m[0xe7]+256u*m[0xe8]));t.loop_x.push_back(fpt_x(m,0));
        }
        if(t.loop_key.size()>16)throw std::runtime_error("practice route table needs at most 16 on-route loop-backs");
    } else {
        // Built-in SMB1 sub-area transition pairs (1-2, 2-2, 4-2, 7-2, 8-4) and 8-4 maze loop-back x.
        t.pair_from={(1u<<16)|0xac37u,(5u<<16)|0xae47u,(13u<<16)|0xacdau,(25u<<16)|0xae47u,(31u<<16)|0xa3fcu,(31u<<16)|0xaec2u};
        t.pair_to={(1u<<16)|0xa690u,(5u<<16)|0xa690u,(13u<<16)|0xa690u,(25u<<16)|0xa690u,(31u<<16)|0xaec2u,(31u<<16)|0xa3fcu};
        t.loop_key={(31u<<16)|0xa3fcu};t.loop_x={1217};
    }
    // Regular chain over the regular groups only (dense groups are on their own chain, dense_next).
    {
        std::vector<TeacherGroup> regular(t.groups.begin(),t.groups.begin()+t.regular);
        std::vector<uint32_t> offsets(t.offsets.begin(),t.offsets.begin()+t.regular+1);
        smb_route_order(regular,offsets,h.runtime_bank,&t.next,&t.on_route);t.next.resize(n,-1);t.on_route.resize(n,0);
    }
    // First refresh before the first reset: no signal yet, so the uniform floor ties everything (pool: nothing seen).
    smb_teacher_distribution(t,0);teacher_cdf(t.groups,&t.cdf);
    auto& v=t.device;v.enabled=1;v.groups=(int)n;v.group_width=t.group_width;v.success_distance=t.success_distance;
    v.pool=t.pool;v.pool_start=t.pool?(int)t.pool_start_first:-1;v.pool_flag=t.pool&&t.pool_flag_clear;v.pool_continue=t.pool&&t.pool_continue;v.pool_continue_share=(float)t.pool_continue_share;v.pool_slow=t.pool?(float)fpt_real(d,"pool_slow",0,0,1):0;
    v.attempt_frames=t.attempt_frames;v.upstream=p.upstream_groups;
    v.cdf=t.cdf.data();v.offsets=t.offsets.data();v.area=t.area.data();v.section=t.section.data();
    uint32_t* c=t.counters.data();v.selected=c;v.attempts=c+cap;v.wins=c+2*cap;v.death_weights=c+3*cap;v.events=c+4*cap;
    v.quad=t.archive?t.quad.data():nullptr;v.quad_stride=(int)cap;
    v.pairs=(int)t.pair_from.size();v.pair_from=t.pair_from.data();v.pair_to=t.pair_to.data();
    v.loops=(int)t.loop_key.size();v.loop_key=t.loop_key.data();v.loop_x=t.loop_x.data();
    t.enabled=1;
    fprintf(stderr,"[mario_sim/practice] teacher groups=%zu group_width=%d success_distance=%d attempt_frames=%d upstream=%d refresh_steps=%d\n",
        n,t.group_width,t.success_distance,t.attempt_frames,p.upstream_groups,t.refresh_steps);
    fprintf(stderr,"[mario_sim/practice] route pairs=%zu:",t.pair_from.size());
    for(size_t i=0;i<t.pair_from.size();i++)fprintf(stderr," %d-%d:%04x->%04x",(int)(t.pair_from[i]>>16)/4+1,(int)(t.pair_from[i]>>16)%4+1,
        t.pair_from[i]&0xffff,t.pair_to[i]&0xffff);
    fprintf(stderr,"; on-route loops=%zu:",t.loop_key.size());
    for(size_t i=0;i<t.loop_key.size();i++)fprintf(stderr," %d-%d:%04x x>=%d",(int)(t.loop_key[i]>>16)/4+1,(int)(t.loop_key[i]>>16)%4+1,
        t.loop_key[i]&0xffff,t.loop_x[i]);
    fprintf(stderr,"\n");
    size_t on_route=0;for(uint8_t r:t.on_route)on_route+=r;
    fprintf(stderr,"[mario_sim/practice] route order: %zu of %zu groups on-route; weight_gate=%.3g exit_reward=%.3g progress_cap=%d\n",
        on_route,t.regular,p.weight_gate,h.game.exit_reward,h.game.progress_cap);
    if(t.pool)fprintf(stderr,"[mario_sim/pool] groups=%zu (sections=%zu starts=32) states=%zu rank_power=%g staleness=%g gamma=%g lambda=%g relative=%d eps=%g flag_clear=%d\n",
        n,t.regular,(size_t)(t.offsets[n]-t.offsets[0]),t.pool_rank_power,t.pool_staleness,t.pool_gamma,t.pool_lambda,t.pool_relative,t.pool_eps,t.pool_flag_clear);
    if(t.pool&&t.pool_regret)fprintf(stderr,"[mario_sim/pool] score = regret: the best discounted return seen from a group minus the critic's value at its start (MaxMC); the |A| score is not used\n");
    if(t.pool&&t.pool_regret==2)fprintf(stderr,"[mario_sim/pool] pool_regret = 2: the regret as a share of the best return, (best - value) / (best + %.4g), value held between 0 and best\n",t.pool_eps);
    if(t.pool&&t.pool_continue)fprintf(stderr,"[mario_sim/pool] v4 continuing episodes: %.3g of pool episodes play on past a clear (end at the first death, 8-4 victory or game.max_frames=%d), the rest end at it; a level start's outcome is its first clear\n",t.pool_continue_share,h.game.max_frames);
    if(t.pool_blocks_from>0&&!(t.pool&&t.pool_blocks))throw std::runtime_error("mario_sim: pool_blocks_from needs pool = 1 and pool_blocks > 0");
    if(t.pool_cover&&!(t.pool&&t.archive&&t.archive_adaptive&&t.pool_blocks==4))throw std::runtime_error("mario_sim: pool_cover needs pool = 1, pool_archive = 1, pool_archive_adaptive = 1 and pool_blocks = 4");
    if(t.pool_fade>0&&t.pool_blocks!=4)throw std::runtime_error("mario_sim: pool_fade needs pool_blocks = 4");
    if(t.pool_start_stages&&t.pool_blocks==4)throw std::runtime_error("mario_sim: pool_start_stages needs pool_blocks = 3 (a line of the lines pick needs its level start)");
    if(t.pool_fade>0)fprintf(stderr,"[mario_sim/pool] fade: inside a line a cell keeps 4 p (1 - p) of its probability, p = (recent wins + %g) / (recent starts + %g) of its own starts\n",t.pool_fade,2*t.pool_fade);
    if(t.pool_cover==1)fprintf(stderr,"[mario_sim/pool] cover: a cell retires from sampling while runs from earlier starts get through it (>= %d through runs, >= %.2f of them alive)\n",t.pool_cover_min,t.pool_cover_rate);
    if(t.pool_cover==2)fprintf(stderr,"[mario_sim/pool] wither: inside a line a cell is sampled by (through losses + 1) / (through runs + 2), the share of runs from elsewhere that failed in it; nothing is retired, the rank is not used among cells\n");
    if(t.pool&&t.pool_blocks&&t.pool_blocks_from>0)fprintf(stderr,"[mario_sim/pool] two-step pick from agent step %.0f (before: plain ranks, no split)\n",t.pool_blocks_from);
    if(t.pool&&t.pool_blocks==2&&!t.pool_learn&&!(t.pool_mix>0))throw std::runtime_error("mario_sim: pool_blocks = 2 scores blocks by per-group outcomes and needs pool_learnability = 1 or pool_mix > 0");
    if(t.pool_mix>0&&(!t.pool||t.pool_learn))throw std::runtime_error("mario_sim: pool_mix needs pool = 1 and pool_learnability = 0");
    if(t.pool&&t.pool_count_share>0)fprintf(stderr,"[mario_sim/pool] Go-Explore draws: %.2f of resets pick a saved cell ~ 1/sqrt(seen + 1) and explore from it; the rest use the PLR distribution\n",t.pool_count_share);
    if(t.pool&&t.pool_mix>0)fprintf(stderr,"[mario_sim/pool] mix: sampling = %.2f x value-error ranks + %.2f x p(1-p) ranks\n",1-t.pool_mix,t.pool_mix);
    if(t.pool&&t.pool_blocks)fprintf(stderr,"[mario_sim/pool] v4 two-step pick: level starts vs saved states by their %s, ranks inside each block\n",t.pool_blocks==4?"p(1-p) within each stage, slots by normal-game failure mass":t.pool_blocks==3?"p(1-p) of the combined win rate (v6)":t.pool_blocks==2?"pooled outcome p(1-p) (v5)":"mean scores");
    if(t.pool&&t.pool_learn)fprintf(stderr,"[mario_sim/pool] v4 learnability scoring: score = p(1 - p) of each group's recent outcomes (halved at 1024, scored after 30 outcomes); the value-error score is unused\n");
    if(t.archive)fprintf(stderr,"[mario_sim/pool] archive v2: no practice-bank starts; period=%d ring=%d max_cells=%zu; no survival filter "
        "(pool_archive_survive / pool_archive_progress unused); fresh cells stamped as just picked; adaptive cells split / merge on "
        "the local outcome (first settled state outside the cell box); v3: split / merge by a quadrant z-test (|z| >= 3 / < 1, "
        ">= 30 attempts; pool_archive_split_attempts unused under rule 0)\n",t.archive_period,(int)SMB_ARCHIVE_RING,t.archive_capacity);
    if(t.archive_adaptive)fprintf(stderr,"[mario_sim/pool] adaptive cells: %dx%d px at level 0, max_level=%d (%dx%d px), split_attempts=%d, unseen at the median score; pool_archive_height ignored\n",
        t.group_width,(int)SMB_ARCHIVE_HEIGHT,t.archive_max_level,t.group_width>>t.archive_max_level,(int)SMB_ARCHIVE_HEIGHT>>t.archive_max_level,t.archive_split_attempts);
    if(t.archive_adaptive&&t.archive_stuck_attempts)fprintf(stderr,"[mario_sim/pool] stuck-pressure split: when level start fail > 0.95 (>= 16 starts), split active cells with >= %d attempts spanning >= 2 quadrants and pause merges for that level\n",t.archive_stuck_attempts);
    if(t.archive_split_rule)fprintf(stderr,"[mario_sim/pool] critic split rule: split at a quadrant value gap >= %g (>= %d valued states per quadrant), merge below %g; split_attempts ignored\n",
        t.archive_value_gap,t.archive_value_min,t.archive_value_gap/2);
    if(t.archive_reuse)fprintf(stderr,"[mario_sim/pool] slot reuse: new cells take the slots of merged cells first; the cap counts live cells and split parents\n");
    if(n>t.regular&&!t.pool) {
        std::map<int,int> per_stage;for(size_t g=t.regular;g<n;g++)per_stage[t.groups[g].level]++;
        fprintf(stderr,"[mario_sim/practice] dense groups=%zu share=%.3g lookahead=%d patience=%.6g gap=%d rank_power=%.3g:",
            n-t.regular,t.dense_share,t.lookahead,t.patience,t.dense_gap,t.dense_rank_power);
        for(const auto& [stage,count]:per_stage)fprintf(stderr," %d-%d=%d",stage/4+1,stage%4+1,count);
        fprintf(stderr,"\n[mario_sim/practice] dense segments=%d (stage first..last frame, groups):",t.segments);
        for(size_t g=t.regular;g<n;) {
            size_t e=g;while(e+1<n&&t.dense_segment[e+1]==t.dense_segment[g])e++;
            fprintf(stderr," %d-%d %u..%u (%zu)",t.groups[g].level/4+1,t.groups[g].level%4+1,t.dense_frame[g],t.dense_frame[e],e-g+1);
            g=e+1;
        }
        fprintf(stderr,"\n");
    }
}
// game.pool_generate (gen_patch.py): level starts made by the game's own code.
// The game's random-number step, once per frame: bit = d1(byte 0) ^ d1(byte 1), rotated right through the 7 bytes.
static void fpt_gen_rng_step(uint8_t* r) {
    int c=((r[0]>>1)^(r[1]>>1))&1;
    for(int i=0;i<7;i++){int n=r[i]&1;r[i]=(uint8_t)((r[i]>>1)|(c<<7));c=n;}
}
static uint64_t fpt_gen_rng_key(const uint8_t* r){uint64_t k=0;for(int i=0;i<7;i++)k=k<<8|r[i];return k;}
// The first controlled frame (the test of game.pool_arrive and of the evaluation tools).
static bool fpt_gen_control(const uint8_t* m){return m[0x770]==1&&m[0x772]==3&&m[0xe]==8&&m[0xb5]==1&&(m[0x7f8]|m[0x7f9]|m[0x7fa]);}
// Bytes that do not take part in play: the stack page, the sprite table, the picture buffers, the palette cycle, the
// buttons as read, the sound engine.
static bool fpt_gen_ignored(int j) {
    return (j>=0x100&&j<0x363)||(j>=0xf0&&j<0x100)||j==0x6d4||j==0x6fc||j==0x6fd||j==0x74a||j==0x74b||(j>=0x7b0&&j<0x7cb);
}
// The move. The game's lose-a-life routine runs for one frame at the level's start; the life it took is given back;
// the random-number register, the 21-frame timer, the lives-screen flag and (flag1up >= 0) the hidden 1-up flag are
// set; the game's own code then loads the level and runs with no buttons to the first controlled frame.
// Returns the frames played, -1 on a fault or if that frame never came.
template<class World> static int fpt_generate_start(SmbLogic* s,const SmbLogic* root,World world,int lives_screen,int phase,const uint8_t* rng7,int flag1up,int form=0,int halfway=0) {
    *s=*root;uint8_t* m=s->ram;int lives=m[0x75a];
    m[0x0e]=6;
    if(halfway)m[0x71a]=0x0f;   // the routine compares the screen's page with the level's halfway page: a late page asks for that restart
    if(smb_native_frame(s,world,0))return -1;
    if(m[0x772]!=0||m[0x770]!=1)return -1;
    m[0x75a]=(uint8_t)lives;memcpy(m+0x7a7,rng7,7);m[0x77f]=(uint8_t)phase;m[0x769]=lives_screen?0:1;
    if(flag1up>=0)m[0x75d]=(uint8_t)flag1up;
    if(form>0){m[0x754]=0;m[0x756]=(uint8_t)form;}   // big (1) or fire (2): the two bytes a real game carries; the load builds the rest
    for(int n=2;n<=SMB_GEN_GUARD;n++){if(smb_native_frame(s,world,0))return -1;if(fpt_gen_control(m))return n;}
    return -1;
}
// Start-up: the bank's level starts, the game's random-number cycle and, for every level, the load that gives its
// bank start back byte for byte. The trainer does not start without all 32.
static void fpt_generate_setup(FpgTimeHost& h) {
    auto& t=h.teacher;
    if(!t.pool||!t.archive)throw std::runtime_error("game.pool_generate needs game.pool = 1 and game.pool_archive = 1");
    if(t.pool_generate_forms>0)fprintf(stderr,"[mario_sim/pool] pool_generate_forms = %g: that share of the generated level starts has a big or a fire Mario (half each), set after the lose-a-life routine's frame so that the game's own load builds him\n",t.pool_generate_forms);
    const uint8_t* world=h.bank->worlds.data();
    t.gen_roots.resize(32);t.generated.resize((size_t)32*SMB_GEN_RING);
    for(int st=0;st<32;st++)if(smb_scene_reset(&t.gen_roots[st],&h.runtime_bank[h.game.roots[st]].scene))throw std::runtime_error("game.pool_generate: a level start cannot be loaded");
    {
        uint8_t r[7],first[7];memcpy(r,t.gen_roots[0].ram+0x7a7,7);memcpy(first,r,7);
        do{std::array<uint8_t,7> a;memcpy(a.data(),r,7);t.gen_cycle.push_back(a);fpt_gen_rng_step(r);}while(memcmp(r,first,7)&&t.gen_cycle.size()<200000);
        if(t.gen_cycle.size()>=200000)throw std::runtime_error("game.pool_generate: the random-number register does not come back to the level start's value");
    }
    std::map<uint64_t,int> where;for(size_t i=0;i<t.gen_cycle.size();i++)where[fpt_gen_rng_key(t.gen_cycle[i].data())]=(int)i;
    int L=(int)t.gen_cycle.size(),with_screen=0;std::string without;
    auto made=std::make_unique<SmbLogic>();
    for(int st=0;st<32;st++) {
        const SmbLogic& root=t.gen_roots[st];bool found=false;SmbLogic& s=*made;
        auto wr=where.find(fpt_gen_rng_key(root.ram+0x7a7));
        if(wr==where.end())throw std::runtime_error("game.pool_generate: a level start's random numbers are not on the game's cycle");
        for(int screen=1;screen>=0&&!found;screen--)for(int phase=0;phase<21&&!found;phase++) {
            if(fpt_generate_start(&s,&root,world,screen,phase,t.gen_cycle[0].data(),root.ram[0x75d])<0)continue;
            if(s.ram[9]!=root.ram[9]||s.ram[0x77f]!=root.ram[0x77f])continue;
            auto ws=where.find(fpt_gen_rng_key(s.ram+0x7a7));if(ws==where.end())continue;
            int i=((wr->second-ws->second)%L+L)%L;
            if(fpt_generate_start(&s,&root,world,screen,phase,t.gen_cycle[i].data(),root.ram[0x75d])<0)continue;
            bool same=true;for(int j=0;j<2048&&same;j++)if(!fpt_gen_ignored(j)&&s.ram[j]!=root.ram[j])same=false;
            if(same){t.gen_lives_screen[st]=screen;t.gen_phase[st]=phase;found=true;with_screen+=screen;
                if(!screen)without+=(without.empty()?"":" ")+std::to_string(st/4+1)+"-"+std::to_string(st%4+1);}
        }
        if(!found)throw std::runtime_error("game.pool_generate: the game's own load does not give back the bank's start of level "+std::to_string(st/4+1)+"-"+std::to_string(st%4+1));
    }
    if(t.pool_generate_halfway>0) {   // which levels have a halfway page: where Mario stands after the halfway move
        t.generated_half.resize((size_t)32*SMB_GEN_RING);int count=0;std::string none;
        for(int st=0;st<32;st++) {
            const SmbLogic& root=t.gen_roots[st];SmbLogic& s=*made;
            if(fpt_generate_start(&s,&root,world,1,0,t.gen_cycle[0].data(),root.ram[0x75d],0,1)<0)throw std::runtime_error("game.pool_generate_halfway: the halfway move failed in level "+std::to_string(st/4+1)+"-"+std::to_string(st%4+1));
            int x0=root.ram[0x6d]*256+root.ram[0x86],x1=s.ram[0x6d]*256+s.ram[0x86];
            t.gen_has_half[st]=x1>=x0+256;count+=t.gen_has_half[st];
            if(!t.gen_has_half[st])none+=(none.empty()?"":" ")+std::to_string(st/4+1)+"-"+std::to_string(st%4+1);
        }
        fprintf(stderr,"[mario_sim/pool] pool_generate_halfway = %g: in the %d levels that have a halfway page that share of the level-start draws begins from a generated restart there "
            "(the same move with the screen's page set first; small Mario, any timer phase, any point of the random cycle); practice only, not counted in the level-start group's statistics; no halfway page: %s\n",
            t.pool_generate_halfway,count,none.empty()?"none":none.c_str());
    }
    fprintf(stderr,"[mario_sim/pool] pool_generate = %g: level starts are made by the game's own code (its lose-a-life routine at the level's start, then its own load to the first controlled frame) "
        "with a random point of its %d-state random-number cycle, one of the 21 phases of its 21-frame timer and the hidden 1-up flag on or off; each of the 32 bank starts was given back byte for byte; "
        "%d levels start with the lives screen, %d without (%s; these are made both ways); ring %d per level, a new state with probability %g per level-start draw\n",
        t.pool_generate,L,with_screen,32-with_screen,without.empty()?"none":without.c_str(),(int)SMB_GEN_RING,t.pool_generate);
}
// A level-start draw: one of the stage's generated states, a new one with probability pool_generate (and always while
// the stage has none). false = the game's load failed (the caller stops the run; there is no fallback).
static bool fpt_generate_take(FpgTimeHost& h,int st,uint32_t* rng,SmbLogic* out) {
    auto& t=h.teacher;
    {
        std::lock_guard<std::mutex> guard(t.archive_lock);uint32_t f=t.gen_filled[st];
        if(f&&(float)(smb_random(rng)>>8)*(1.0f/16777216.0f)>=(float)t.pool_generate){*out=t.generated[(size_t)st*SMB_GEN_RING+smb_random(rng)%f];return true;}
    }
    int screen=1,phase;
    if(!t.gen_lives_screen[st]&&((smb_random(rng)>>16)&1)){screen=0;phase=t.gen_phase[st];}
    else phase=(int)(smb_random(rng)%21);
    const auto& r=t.gen_cycle[smb_random(rng)%t.gen_cycle.size()];
    int flag=(int)((smb_random(rng)>>16)&1);
    int form=0;if(t.pool_generate_forms>0&&(float)(smb_random(rng)>>8)*(1.0f/16777216.0f)<(float)t.pool_generate_forms)form=1+(int)((smb_random(rng)>>16)&1);
    if(fpt_generate_start(out,&t.gen_roots[st],h.bank->worlds.data(),screen,phase,r.data(),flag,form)<0){__atomic_fetch_add(&t.gen_failed,(uint64_t)1,__ATOMIC_RELAXED);return false;}
    if(form==1)__atomic_fetch_add(&t.gen_big,(uint64_t)1,__ATOMIC_RELAXED);
    if(form==2)__atomic_fetch_add(&t.gen_fire,(uint64_t)1,__ATOMIC_RELAXED);
    {
        std::lock_guard<std::mutex> guard(t.archive_lock);
        t.generated[(size_t)st*SMB_GEN_RING+(t.gen_next[st]++%SMB_GEN_RING)]=*out;if(t.gen_filled[st]<SMB_GEN_RING)t.gen_filled[st]++;
    }
    __atomic_fetch_add(&t.gen_made,(uint64_t)1,__ATOMIC_RELAXED);return true;
}
// A generated halfway restart for the stage (gen3_patch.py): one of the stage's ring, a new one with probability
// pool_generate (and always while the ring is empty). false = the game's load failed.
static bool fpt_generate_take_half(FpgTimeHost& h,int st,uint32_t* rng,SmbLogic* out) {
    auto& t=h.teacher;
    {
        std::lock_guard<std::mutex> guard(t.archive_lock);uint32_t f=t.genh_filled[st];
        if(f&&(float)(smb_random(rng)>>8)*(1.0f/16777216.0f)>=(float)t.pool_generate){*out=t.generated_half[(size_t)st*SMB_GEN_RING+smb_random(rng)%f];return true;}
    }
    int phase=(int)(smb_random(rng)%21);
    const auto& r=t.gen_cycle[smb_random(rng)%t.gen_cycle.size()];
    int flag=(int)((smb_random(rng)>>16)&1);
    if(fpt_generate_start(out,&t.gen_roots[st],h.bank->worlds.data(),1,phase,r.data(),flag,0,1)<0){__atomic_fetch_add(&t.gen_failed,(uint64_t)1,__ATOMIC_RELAXED);return false;}
    {
        std::lock_guard<std::mutex> guard(t.archive_lock);
        t.generated_half[(size_t)st*SMB_GEN_RING+(t.genh_next[st]++%SMB_GEN_RING)]=*out;if(t.genh_filled[st]<SMB_GEN_RING)t.genh_filled[st]++;
    }
    __atomic_fetch_add(&t.gen_half_made,(uint64_t)1,__ATOMIC_RELAXED);return true;
}
static void fpt_setup(Dict* options) {
    if(fpt_host)return;
    Dict* fpg=smb_configured?&smb_fpg_options:options;
    if(smb_fpg_fraction>0)fpt_setup_fpg(fpg);
    else {
        fpt_host=std::make_unique<FpgTimeHost>();
        fpt_host->task.seed=fpt_integer(options,"seed",73,1,2147483647);
        fpt_host->module=fpt_path(options,"engine_module","build/mario_sim/runtime/cuda_replay.cubin");
    }
    auto& h=*fpt_host;h.game.fpg_fraction=smb_fpg_fraction;
    h.teacher.pool=fpt_evaluating?0:fpt_integer(&smb_game_options,"pool",0,0,1);
    // Keep strict observations available with the school switched off.
    if(fpt_spatial||(!fpt_evaluating&&!h.teacher.pool&&fpt_integer(&smb_game_options,"obs_strict",0,0,1))){
        if(!fpt_integer(&smb_game_options,"obs_strict",0,0,1)||fpt_integer(&smb_game_options,"obs_more",0,0,1))
            throw std::runtime_error("spatial encoders require game.obs_strict = 1 and obs_more = 0");
        h.teacher.obs_strict=1;
        h.teacher.obs_velocity=fpt_integer(&smb_game_options,"obs_velocity",0,0,1);
        h.teacher.obs_hide=fpt_integer(&smb_game_options,"obs_hide",0,0,1);
    }
    h.game.frame_skip=fpt_integer(&smb_game_options,"frame_skip",1,1,8);
    h.pool_jitter=!h.teacher.pool?0:fpt_integer(&smb_game_options,"pool_jitter",0,0,600);
    h.pool_explore=!h.teacher.pool?0:fpt_integer(&smb_game_options,"pool_explore",0,0,2);
    h.pool_jitter_align=fpt_integer(&smb_game_options,"pool_jitter_align",0,0,1);h.pool_explore_hold=fpt_integer(&smb_game_options,"pool_explore_hold",20,1,1000);
    if(h.teacher.pool&&(smb_fpg_fraction>0||!fpt_integer(&smb_game_options,"practice_teacher",0,0,1)))
        throw std::runtime_error("game.pool = 1 needs env.mode = game and practice_teacher = 1");
    // Pool archive (training only): start states from the policy's own play instead of the practice bank's.
    h.teacher.archive=!h.teacher.pool?0:fpt_integer(&smb_game_options,"pool_archive",0,0,1);
    h.teacher.archive_adaptive=!h.teacher.pool?0:fpt_integer(&smb_game_options,"pool_archive_adaptive",0,0,1);
    if(h.teacher.archive_adaptive&&!h.teacher.archive)throw std::runtime_error("game.pool_archive_adaptive = 1 needs game.pool_archive = 1");
    h.teacher.archive_split_rule=!h.teacher.pool?0:fpt_integer(&smb_game_options,"pool_archive_split_rule",0,0,1);
    if(h.teacher.archive_split_rule&&!h.teacher.archive_adaptive)throw std::runtime_error("game.pool_archive_split_rule = 1 needs game.pool_archive_adaptive = 1");
    h.teacher.archive_reuse=!h.teacher.pool?0:fpt_integer(&smb_game_options,"pool_archive_reuse",0,0,1);
    if(h.teacher.archive_reuse&&!h.teacher.archive_adaptive)throw std::runtime_error("game.pool_archive_reuse = 1 needs game.pool_archive_adaptive = 1");
    {const char* pp=fpt_path(&smb_game_options,"pool_pinned","none");
    if(strcmp(pp,"none")&&h.teacher.pool) {
        if(!h.teacher.archive_adaptive)throw std::runtime_error("game.pool_pinned needs game.pool_archive_adaptive = 1");
        std::ifstream in(pp,std::ios::binary);uint32_t hd[3]={};
        if(!in.read((char*)hd,12)||hd[0]!=0x314e4950u||hd[2]!=sizeof(SmbLogic)||hd[1]<1||hd[1]>64)throw std::runtime_error("game.pool_pinned: missing or bad file");
        h.teacher.pinned.resize(hd[1]);
        if(!in.read((char*)h.teacher.pinned.data(),(size_t)hd[1]*sizeof(SmbLogic))||in.peek()!=EOF)throw std::runtime_error("game.pool_pinned: bad file size");
        fprintf(stderr,"[mario_sim/pool] pool_pinned: %u saved states from %s, kept outside the cells' rings; a draw of a cell picks each one lying in its box as one more slot\n",hd[1],pp);
    }}
    if(h.pool_explore&&!(h.teacher.pool&&h.teacher.archive&&h.pool_jitter>0))throw std::runtime_error("game.pool_explore = 1 needs game.pool = 1, game.pool_archive = 1 and game.pool_jitter > 0");
    if(h.pool_explore==2&&!h.teacher.archive_adaptive)throw std::runtime_error("game.pool_explore = 2 needs game.pool_archive_adaptive = 1");
    if(h.teacher.pool_arrive>0&&!h.teacher.pool)throw std::runtime_error("game.pool_arrive needs game.pool = 1");
    if(h.teacher.archive_young&&(h.pool_explore||!h.teacher.archive_adaptive))throw std::runtime_error("game.pool_archive_young = 1 needs game.pool_archive_adaptive = 1 and game.pool_explore = 0 (burst saves do not carry a frame count)");
    if(h.teacher.archive_keep_value&&(h.teacher.archive_young||!h.teacher.archive_adaptive))throw std::runtime_error("game.pool_archive_keep_value = 1 needs game.pool_archive_adaptive = 1 and game.pool_archive_young = 0");
    h.teacher.pool_count_share=!h.teacher.pool?0:fpt_real(&smb_game_options,"pool_count_share",0,0,1);
    if((h.pool_explore==2)!=(h.teacher.pool_count_share>0))throw std::runtime_error("game.pool_explore = 2 and game.pool_count_share > 0 go together (the count draws are the starts that explore)");
    if(h.pool_explore==2)fprintf(stderr,"[mario_sim/pool] explore 2: Go-Explore draws burst exactly %d frames (PLR draws and level starts never); a burst that leaves its cell credits the cell it ended in\n",h.pool_jitter);
    if(h.pool_jitter_align||h.pool_explore_hold!=20)fprintf(stderr,"[mario_sim/pool] bursts: lengths %s to whole decisions of %d frames; a strong burst redraws its buttons with probability 1/%d per decision\n",h.pool_jitter_align?"rounded":"not rounded",h.game.frame_skip,h.pool_explore_hold);
    if(h.pool_explore)fprintf(stderr,"[mario_sim/pool] explore: jitter states (up to %d frames) go to the archive every pool_archive_period decisions; pipes and area changes kept; undone only on a death or a stage change\n",h.pool_jitter);
    if(smb_fpg_fraction<1) {
        Dict* d=&smb_game_options;
        SmbBank bank(fpt_path(d,"reset_bank","build/mario_sim/runtime/generated/bank.bin"));
        if(h.bank&&memcmp(h.bank->worlds.data(),bank.worlds.data(),SMB_PRG))throw std::runtime_error("game and FPG banks must share original ROM data");
        if(!h.bank)h.bank=std::make_unique<SmbBank>(std::move(bank));
        const auto& roots=bank.entries.empty()?h.bank->entries:bank.entries;
        h.runtime_bank=h.bank->entries;
        bool found[32]={};
        for(const auto& entry:roots)if((entry.flags&SMB_BANK_STAGE_START)&&!(entry.flags&SMB_BANK_CONSTRUCTED)&&!found[entry.stage]) {
            h.game.roots[entry.stage]=(uint32_t)h.runtime_bank.size();h.runtime_bank.push_back(entry);found[entry.stage]=true;
        }
        for(int stage=0;stage<32;stage++)if(!found[stage])throw std::runtime_error("game bank must cover all 32 natural stage starts");
        h.game.max_frames=fpt_integer(d,"max_frames",108000,1,1000000);
        h.game.fixed_stage=fpt_integer(d,"fixed_stage",h.teacher.pool?0:-1,-1,31);
        h.game.terminate_on_clear=fpt_integer(d,"terminate_on_clear",0,0,1);
        h.game.reward_on_exit=fpt_integer(d,"reward_on_exit",1,0,1);
        h.game.clear_reward=fpt_number(d,"clear_reward",1,0,10);
        h.game.time_bonus=fpt_number(d,"time_bonus",.1f,0,10);
        h.game.time_target=fpt_integer(d,"time_target_frames",1800,1,1000000);
        h.game.death_penalty=fpt_number(d,"death_penalty",0,0,10);
        h.game.hit_penalty=fpt_number(d,"hit_penalty",0,0,10);
        h.game.progress_cap=fpt_integer(d,"progress_cap",3400,256,16384);
        h.game.checkpoint_distance=fpt_integer(d,"checkpoint_distance",128,1,h.game.progress_cap);
        h.game.exit_reward=fpt_number(d,"exit_reward",0,0,10);h.game.warp_pay=fpt_number(d,"warp_pay",0,0,1);h.game.glitch_pay=fpt_number(d,"glitch_pay",0,0,100);
        h.game.checkpoint_reward=fpt_number(d,"checkpoint_reward",.025f,0,10);
        h.practice.fraction=fpt_evaluating?0:h.teacher.pool?1:fpt_number(d,"practice_fraction",0,0,1);
        if(h.practice.fraction+smb_fpg_fraction>1)throw std::runtime_error("game practice and FPG frame shares exceed one");
        h.practice.max_frames=fpt_integer(d,"practice_max_frames",6000,1,108000);
        h.practice.replay=fpt_number(d,"practice_replay",.2f,0,.9f);
        // The loop-back rule (practice_loop_terminal, practice_loop_penalty) no longer exists: a maze loop-back or a
        // wrong exit does not end a practice episode. A training run that still asks for it is refused instead of
        // silently running without it; evaluation never had practice episodes, so old evaluation configs still load.
        if(!fpt_evaluating&&(fpt_number(d,"practice_loop_terminal",0,-1e9f,1e9f)!=0||fpt_number(d,"practice_loop_penalty",0,-1e9f,1e9f)!=0))
            throw std::runtime_error("game.practice_loop_terminal and game.practice_loop_penalty were removed: a loop-back or wrong exit no longer ends a practice episode (delete the setting or set it to 0)");
        if(h.practice.fraction>0) {
            std::string ppath=fpt_path(d,"practice_bank","none");
            bool teacher=fpt_integer(d,"practice_teacher",0,0,1);
            if(ppath.empty()||ppath=="none") {
                if(!teacher||!h.teacher.archive)
                    throw std::runtime_error("game.practice_bank = none requires practice_teacher = 1 and pool_archive = 1");
                h.practice_bank_hash=0;
                for(int stage=0;stage<32;stage++)h.practice.stages[h.practice.stage_count++]=stage;
                size_t first=h.runtime_bank.size();smb_setup_teacher(h,d,nullptr);
                size_t copied=h.runtime_bank.size()-first;
                if(copied!=32||h.practice.stage_count!=32)throw std::runtime_error("incomplete archive roots");
                fprintf(stderr,"[mario_sim/practice] stages=%d roots=%zu (archive, built-in route table)\n",
                    h.practice.stage_count,copied);
            } else {
                SmbBank practice(ppath.c_str());
                if(practice.header.worlds!=1||memcmp(practice.worlds.data(),h.bank->worlds.data(),SMB_PRG))
                    throw std::runtime_error("practice bank must contain the original ROM world");
                h.practice_bank_hash=practice.header.payload_hash;
                for(const auto& e:practice.entries) {
                    const auto* m=e.scene.initial.ram;
                    if(!(e.flags&SMB_BANK_PRACTICE)||(e.flags&SMB_BANK_CONSTRUCTED)||e.scene.mask
                        ||e.stage!=m[0x75f]*4u+m[0x75c]||m[0xe]!=8
                        ||((e.flags>>SMB_PRACTICE_BAND_SHIFT)&255)>=SMB_PRACTICE_BANDS)
                        throw std::runtime_error("invalid natural encounter reset");
                }
                // Dense entries (SMB_BANK_DENSE) are used only by the teacher with practice_dense_share > 0.
                size_t copied=0,dense_entries=0;
                for(const auto& e:practice.entries)dense_entries+=(e.flags&SMB_BANK_DENSE)!=0;
                size_t expected=practice.entries.size()-dense_entries;
                if(teacher) {
                    for(int stage=0;stage<32;stage++) {
                        for(const auto& e:practice.entries)if((int)e.stage==stage){h.practice.stages[h.practice.stage_count++]=stage;break;}
                    }
                    size_t first=h.runtime_bank.size();smb_setup_teacher(h,d,&practice);copied=h.runtime_bank.size()-first;
                    if(h.teacher.archive)expected=32;   // archive: one root per stage only
                    else if(h.teacher.pool)expected+=dense_entries+32;   // pool: every entry plus one root per stage
                    else if(h.teacher.dense_share>0)expected+=dense_entries;
                } else for(int stage=0;stage<32;stage++) {
                    bool present=false;
                    for(const auto& e:practice.entries)if((int)e.stage==stage&&!(e.flags&SMB_BANK_DENSE))present=true;
                    if(!present)continue;
                    h.practice.stages[h.practice.stage_count++]=stage;
                    for(int band=0;band<SMB_PRACTICE_BANDS;band++) {
                        h.practice.offsets[stage][band]=(uint32_t)h.runtime_bank.size();
                        for(const auto& e:practice.entries)if((int)e.stage==stage&&!(e.flags&SMB_BANK_DENSE)
                            &&(int)((e.flags>>SMB_PRACTICE_BAND_SHIFT)&255)==band){h.runtime_bank.push_back(e);copied++;}
                        if(h.runtime_bank.size()==h.practice.offsets[stage][band])
                            throw std::runtime_error("practice stage has an empty approach band");
                    }
                    h.practice.offsets[stage][SMB_PRACTICE_BANDS]=(uint32_t)h.runtime_bank.size();
                }
                if(copied!=expected||!h.practice.stage_count)throw std::runtime_error("empty or incomplete practice bank");
                if(!h.teacher.pool)fprintf(stderr,"[mario_sim/practice] frame_share=%.3f stages=%d states=%zu max_frames=%d\n",
                    h.practice.fraction,h.practice.stage_count,copied,h.practice.max_frames);
            }
        }
    } else h.runtime_bank=h.bank->entries;
    if(h.table.empty())h.table.resize(h.runtime_bank.size());
    if(h.eligible.empty())h.eligible.push_back(0);
    {   // game.backward: Go-Explore Phase 2 from Phase 1's demonstrations (training only).
        Dict* d=&smb_game_options;auto& B=h.backward;B.enabled=fpt_evaluating?0:fpt_integer(d,"backward",0,0,1);
        if(B.enabled) {
            B.window=fpt_integer(d,"backward_window",32,1,100000);B.forward=fpt_integer(d,"backward_forward",100,0,100000);
            B.early=fpt_integer(d,"backward_early",50,1,100000);B.success=fpt_real(d,"backward_success",.1,0,1);
            B.sample_later=fpt_real(d,"backward_sample_later",.2,0,1);B.deficit=fpt_number(d,"backward_deficit",.025f,0,10);
            auto& t=h.teacher;
            if(!t.pool||t.archive||!t.pool_flag_clear||t.pool_continue||h.pool_jitter>0||h.game.exit_reward!=0||t.pool_mix>0||t.pool_count_share>0)
                throw std::runtime_error("game.backward needs pool = 1, pool_archive = 0, pool_flag_clear = 1, pool_continue = 0, pool_jitter = 0, exit_reward = 0, pool_mix = 0, pool_count_share = 0 (the Phase 1 episodes)");
            std::string path=fpt_path(d,"backward_demos","");std::ifstream in(path);if(path.empty()||!in)throw std::runtime_error("game.backward_demos: cannot read "+path);
            SmbGameConfig cfg=h.game;cfg.max_frames=h.practice.max_frames;cfg.terminate_on_clear=1;cfg.reward_on_exit=0;
            const uint8_t* world=h.bank->worlds.data();std::string line;int skipped=0;
            auto field=[&](const std::string& l,const char* k)->std::string{
                std::string key=std::string("\"")+k+"\":";size_t p=l.find(key);if(p==std::string::npos)throw std::runtime_error(std::string("demonstration line lacks ")+k);
                p+=key.size();if(l[p]=='"'){size_t q=l.find('"',p+1);return l.substr(p+1,q-p-1);}
                size_t q=l.find_first_of(",}",p);return l.substr(p,q-p);};
            while(std::getline(in,line)) {
                if(line.empty())continue;
                if(field(line,"cleared")!="true"){skipped++;continue;}
                if(std::stoi(field(line,"frame_skip"))!=h.game.frame_skip)throw std::runtime_error("demonstration frame_skip differs from game.frame_skip");
                FpgTimeHost::BackwardDemo D;D.stage=std::stoi(field(line,"stage"));std::string hex=field(line,"actions");
                if(D.stage<0||D.stage>31||hex.size()%2)throw std::runtime_error("bad demonstration line");
                SmbLogic st;SmbGameProgress p{};SmbEpisode e{};e.status=SMB_EPISODE_ACTIVE;
                if(smb_scene_reset(&st,&h.runtime_bank[h.game.roots[D.stage]].scene))throw std::runtime_error("demonstration root fault");
                p.stage=D.stage;p.mode=st.ram[0x770];p.lives=st.ram[0x75a];p.routine=st.ram[0xe];smb_game_track_progress(&st,&p,&cfg);
                D.ret.push_back(0);
                for(size_t i=0;i<hex.size();i+=2) {
                    if(e.status!=SMB_EPISODE_ACTIVE)throw std::runtime_error("demonstration ends before its last action");
                    int a=std::stoi(hex.substr(i,2),nullptr,16);if(a<0||a>63)throw std::runtime_error("bad demonstration action");
                    D.states.push_back(st);float r=0;
                    for(int f=0;f<h.game.frame_skip&&e.status==SMB_EPISODE_ACTIVE;f++) {
                        if(smb_native_frame(&st,world,smb_action_buttons(a)))throw std::runtime_error("demonstration replay fault");
                        r+=smb_game_after_frame(&st,&e,&p,&cfg);if(!e.status&&(st.ram[0xe]==11||p.deaths))e.status=SMB_EPISODE_DEAD;
                    }
                    D.ret.push_back(D.ret.back()+r);
                }
                if(e.status!=SMB_EPISODE_SUCCESS)throw std::runtime_error("demonstration does not clear its level when replayed in the trainer");
                D.len=(int)D.states.size();D.n.assign(D.len,0);D.w.assign(D.len,0);D.max_start=D.len-1;B.demos.push_back(std::move(D));
            }
            if(B.demos.empty())throw std::runtime_error("game.backward_demos has no clearing demonstration");
            B.period=(uint64_t)fpt_integer(d,"backward_period",0,0,100000000);if(!B.period)B.period=200*B.demos.size();
            fprintf(stderr,"[mario_sim/backward] Go-Explore Phase 2: %zu demonstrations (%d levels unsolved by Phase 1, never trained), window %d, sample later %.2f, success %.2f, period %llu steps per env, early %d decisions (deficit %.3f)\n",
                B.demos.size(),skipped,B.window,B.sample_later,B.success,(unsigned long long)B.period,B.early,B.deficit);
        }
    }
    if(h.teacher.pool_generate>0)fpt_generate_setup(h);
    if(h.teacher.pool) {
        if(h.backward.enabled){smb_stage_weights(h.teacher);smb_stage_draws(h.teacher);}
        fprintf(stderr,"[mario_sim] school: share=%g actors=%d buffers=%d max_steps=%d\n",
            h.teacher.share,smb_actor_count,smb_buffers,h.teacher.max_steps);
        return;
    }
    fprintf(stderr,"[mario_sim] game=%.1f%% practice=%.1f%% FPG=%.1f%%; original stages=%s; game limit=%d\n",
        100*(1-smb_fpg_fraction-h.practice.fraction),100*h.practice.fraction,100*smb_fpg_fraction,
        h.game.fixed_stage<0?"all 32":"fixed",h.game.max_frames);
}
// Teacher practice start of group g from bank[env->episode.scene]: same scene/episode/progress initialisation as
// smb_practice_reset, then the attempt record.
SMB_HD int smb_teacher_practice_start(Env* env,SmbLogic* state,const SmbTeacherDevice* t,const SmbGameConfig* game,const SmbBankEntry* bank,int g) {
    int stage=(int)bank[env->episode.scene].stage;
    env->practice.stage=stage;env->practice.sampled=0;
    // Pool mode: a level-start group (the 32 groups from pool_start on) loads its root as smb_game_reset does.
    int start=t->pool&&t->pool_start>=0&&g>=t->pool_start&&g<t->pool_start+32;
    int fault=smb_practice_load(state,&env->episode,&env->game,stage,game,bank,start&&!env->arrive_start);
    // Pool mode: a share of practice starts begin at a standstill (the route states all carry the reference run's
    // speed, so no start exists from which slowing down has already happened).
    if(t->pool&&!start&&t->pool_slow>0&&(float)(smb_random(&env->episode.rng)>>8)*(1.0f/16777216.0f)<t->pool_slow) {
        state->ram[0x57]=0;state->ram[0x700]=0;state->ram[0x705]=0;
    }
    const auto* m=state->ram;
    env->teacher_group=g;env->teacher_pending=1;env->teacher_frames=0;env->teacher_x0=fpt_x(m,0);
    // No draw at share 1 (or with pool_continue off), so those runs keep their random streams.
    env->pool_cont=t->pool&&t->pool_continue&&(t->pool_continue_share>=1
        ||(float)(smb_random(&env->episode.rng)>>8)*(1.0f/16777216.0f)<t->pool_continue_share);
    env->teacher_area=((uint32_t)(m[0x75f]*4+m[0x75c])<<16)|(uint32_t)(m[0xe7]+256*m[0xe8]);
    return fault;
}
SMB_HD int smb_teacher_practice_reset(Env* env,SmbLogic* state,const SmbTeacherDevice* t,const SmbGameConfig* game,const SmbBankEntry* bank) {
#ifndef __CUDA_ARCH__
    if(t->pool) {
        auto& e=env->episode;
        int g=fpt_host->teacher.draws[env->pool_charge].sample((smb_random(&e.rng)>>8)*(1.f/16777216));
        e.scene=t->offsets[g]+smb_random(&e.rng)%(t->offsets[g+1]-t->offsets[g]);
        smb_teacher_add(&t->selected[g],1);
        return smb_teacher_practice_start(env,state,t,game,bank,g);
    }
#endif
    return smb_teacher_practice_start(env,state,t,game,bank,smb_teacher_choose(&env->episode,t));
}
SMB_HD int fpt_reset_state(Env* env,SmbLogic* state,const SmbTaskConfig* task,const FpgTimeConfig* time,
        const SmbBankEntry* bank,const uint32_t* eligible,int eligible_count,const FpgTimeEntry* table,
        const FptCurriculumConfig* curriculum=nullptr,const SmbGameConfig* game=nullptr,const SmbPracticeConfig* practice=nullptr,
        const SmbTeacherDevice* teacher=nullptr) {
    if(!game)env->is_fpg=1;
    if(game&&!env->is_fpg) {
        env->observation_history={};env->target=0;env->table_hit=0;env->teacher_track_deaths=0;
        env->teacher_route_loops=0;env->teacher_loop_land=0;
        if(env->is_practice&&teacher&&teacher->enabled)return smb_teacher_practice_reset(env,state,teacher,game,bank);
        if(env->is_practice)return smb_practice_reset(state,&env->episode,&env->game,&env->practice,practice,game,bank);
        return smb_game_reset(state,&env->episode,&env->game,game,bank);
    }
    if(curriculum&&curriculum->enabled) {
        int level=fpt_curriculum_choose(&env->curriculum,curriculum,&env->episode.rng);
        eligible+=curriculum->offsets[level];eligible_count=curriculum->offsets[level+1]-curriculum->offsets[level];
    }
    int fault=smb_task_reset(state,&env->episode,task,bank,eligible,eligible_count);
    env->observation_history={};
    env->table_hit=table&&table[env->episode.scene].best_frames!=0;
    env->target=fpg_time_target(state,env->episode.scene,table,time);return fault;
}
SMB_HD void fpt_log_episode(Env* env,const SmbTaskConfig* task,const FpgTimeConfig* time,
        const FptCurriculumConfig* curriculum=nullptr,const FpgTimeEntry* table=nullptr) {
    auto* l=&env->log;l->fpg_episodes++;const auto* e=&env->episode;float won=e->status==SMB_EPISODE_SUCCESS;
    l->perf+=won;l->score+=won;l->episode_return+=e->episode_return;l->episode_length+=e->frames;l->n++;
    l->successes+=won;l->deaths+=e->status==SMB_EPISODE_DEAD;l->timeouts+=e->status==SMB_EPISODE_TIMEOUT;
    l->normal_flags+=e->status==SMB_EPISODE_NORMAL_FLAG;l->generated+=task->knobs!=0||e->world!=0;l->world_variant+=e->world;
    if(won){l->time_score+=fpg_time_score(e->frames,env->target,time);l->success_frames+=e->frames;}
    l->target_frames+=env->target;l->table_hit+=env->table_hit;
    if(curriculum&&curriculum->enabled) {
        auto* p=&env->curriculum;int frontier=p->sampled_level==p->level;
        l->curriculum_level+=p->level;l->curriculum_frames+=curriculum->depths[p->level];
        l->curriculum_start_frames+=table?table[e->scene].best_frames:0;
        l->frontier_episodes+=frontier;l->frontier_successes+=frontier&&won;
        int sampled=p->sampled_level;
        l->band_episodes[sampled]++;l->band_successes[sampled]+=won;
        l->fpg_mastery+=won*(curriculum->depths[sampled]-curriculum->depths[0])/
            (float)(curriculum->depths[FPT_CURRICULUM_LEVELS-1]-curriculum->depths[0]);
        int changed=fpt_curriculum_result(p,curriculum,(int)won);
        l->curriculum_promotions+=changed>0;l->curriculum_demotions+=changed<0;
    }
}
SMB_HD float smb_after_frame(Env* env,SmbLogic* state,const SmbTaskConfig* task,
        const FpgTimeConfig* time,const FptCurriculumConfig* curriculum,const FpgTimeEntry* table,const SmbGameConfig* game,
        const SmbPracticeConfig* practice=nullptr,const SmbTeacherDevice* teacher=nullptr) {
    SmbGameConfig encounter;
    if(env->is_practice) {
        encounter=*game;encounter.max_frames=practice->max_frames;encounter.terminate_on_clear=1;
        if(teacher&&teacher->pool) {
            encounter.terminate_on_clear=!env->pool_cont;
            encounter.max_frames=env->pool_deadline?min(game->max_frames,env->pool_deadline):game->max_frames;
        }
        // Pool mode (pool_flag): clear at the flagpole touch or castle victory. The stage change comes an unobservable
        // score countdown later, which no value prediction can time.
        encounter.reward_on_exit=!(teacher&&teacher->pool&&teacher->pool_flag);game=&encounter;
    }
    bool teach=teacher&&teacher->enabled;
    // Last tracked gameplay area and uncapped position before this frame; they persist through the death animation.
    int deaths_before=env->game.deaths,was_tracking=env->game.tracking,x0=env->game.raw_x,loops_before=env->game.maze_loops,stage_before=env->game.stage;
    uint32_t k0=env->game.last_key;
    float reward=env->is_fpg?fpg_time_after_frame(state,&env->episode,task,env->target,time):
        smb_game_after_frame(state,&env->episode,&env->game,game);
    // Route events (teacher on, game and practice actors). loop: the ROM's maze loop-back in this area.
    // An area regained after an untracked gap in the same stage without a lost life is a transition: forward
    // along a route pair, or backward (a same-area jump back of 256+ px, or entering a route area off the pairs).
    // The first loop-back the reference route itself takes (8-4's first pipe) is passed: neutral, counted in
    // events[3]. Failures right after a passed loop are credited 1,024 px further (credit_x), at the real place.
    int loop=0,forward=0,backward=0,passed=0,credit_x=x0,exit_fwd=0;
    if(teach&&!env->is_fpg) {
        if(stage_before>=0&&env->game.stage>stage_before+1&&env->game.stage<32){smb_teacher_add(&teacher->events[5],1);
#ifndef __CUDA_ARCH__
__atomic_fetch_add(&fpt_host->teacher.warp_to[env->game.stage],(uint64_t)1,__ATOMIC_RELAXED);
#endif
}   // a warp to a real level (logged only)
        uint32_t k1=env->game.last_key;int x1=env->game.raw_x;
        loop=env->game.maze_loops>loops_before;
        if(!was_tracking&&env->game.tracking){env->teacher_route_loops=0;env->teacher_loop_land=0;}
        if(loop&&smb_route_loop(teacher,k0,x0)) {
            if(env->teacher_route_loops==0){passed=1;loop=0;env->teacher_loop_land=x1+1;}   // +1 so 0 means "none"
            env->teacher_route_loops++;
        }
        credit_x=(env->teacher_loop_land&&!passed&&x0<env->teacher_loop_land-1+256)?x0+1024:x0;
        int regained=!was_tracking&&env->game.tracking&&k0!=0&&(k0>>16)==(k1>>16)&&env->game.deaths==env->teacher_track_deaths;
        forward=regained&&k1!=k0&&smb_route_pair(teacher,k0,k1);
        // Exit reward: a forward pipe/room exit (route pair, or a same-area jump of 256+ px) landing on new ground
        // (a first arrival in the area, or 256+ px past its frontier). Paid once per pipe per episode, through the
        // same return path as the checkpoint reward.
        int new_ground=env->game.arrival<0||env->game.arrival>=256;
        exit_fwd=regained&&new_ground&&(forward||(k1==k0&&x1-x0>=256));
        if(exit_fwd) {
            reward+=game->exit_reward;env->episode.episode_return+=game->exit_reward;env->game.forward_exits++;
            smb_teacher_add(&teacher->events[4],1);
        }
        backward=regained&&((k1==k0&&x0-x1>=256)
            ||(k1!=k0&&smb_route_known(teacher,k1)&&smb_route_known(teacher,k0)&&!smb_route_pair(teacher,k0,k1)));
        if(env->game.tracking)env->teacher_track_deaths=env->game.deaths;
        if(passed)smb_teacher_add(&teacher->events[3],1);
    }
    if(env->is_practice&&!env->episode.status&&(state->ram[0xe]==11||env->game.deaths))env->episode.status=SMB_EPISODE_DEAD;
    if(teach&&env->is_practice&&env->teacher_pending&&teacher->pool&&env->loc_on) {
        // Pool mode, adaptive cell start (v2): the local outcome (Env::loc_on).
        const auto* m=state->ram;int status=env->episode.status,win=-1;
        if(status==SMB_EPISODE_SUCCESS)win=1;
        else if(status!=SMB_EPISODE_ACTIVE)win=0;
        else if(m[0xe]==8&&m[0x1d]==0&&m[0xb5]==1) {
            int x=smb_game_x(m);x=x<0?0:x;int y=fpt_y(m,0);y=y<0?0:y>SMB_ARCHIVE_HEIGHT-1?SMB_ARCHIVE_HEIGHT-1:y;
            uint32_t area=((uint32_t)(m[0x75f]*4+m[0x75c])<<16)|(uint32_t)(m[0xe7]+256*m[0xe8]);
            if(area!=env->loc_area||x<env->loc_x0||x>=env->loc_x1||y<env->loc_y0||y>=env->loc_y1)win=1;
        }
        if(win>=0) {
            int g=env->teacher_group;
            smb_teacher_add(&teacher->attempts[g],1);smb_teacher_add(&teacher->wins[g],(uint32_t)win);env->teacher_pending=0;env->loc_on=0;
            if(teacher->quad){smb_teacher_add(&teacher->quad[4*g+env->loc_q],1);if(win)smb_teacher_add(&teacher->quad[4*teacher->quad_stride+4*g+env->loc_q],1);}
        }
    } else if(teach&&env->is_practice&&env->teacher_pending&&teacher->pool) {
        // Pool mode: one outcome per episode, on the frame it ends; a win is a level exit (SMB_EPISODE_SUCCESS).
        int status=env->episode.status;
        int cleared=env->pool_cont?env->game.clears>0:status==SMB_EPISODE_SUCCESS;   // v4: the first clear
        if(cleared||status!=SMB_EPISODE_ACTIVE) {
            int g=env->teacher_group;
            smb_teacher_add(&teacher->attempts[g],1);smb_teacher_add(&teacher->wins[g],(uint32_t)cleared);env->teacher_pending=0;
        }
    } else if(teach&&env->is_practice&&env->teacher_pending) {
        // Attempt outcome: an exit, success_distance px of progress in the starting area, a forward route
        // transition, or a forward pipe/room exit onto new ground (exit_fwd, so a same-area pipe such as 8-4's
        // counts whatever success_distance is) is a win; death, timeout, the frame cap, a loop-back or a wrong
        // exit is a loss.
        const auto* m=state->ram;int status=env->episode.status;env->teacher_frames++;
        uint32_t area=((uint32_t)(m[0x75f]*4+m[0x75c])<<16)|(uint32_t)(m[0xe7]+256*m[0xe8]);
        int win=status==SMB_EPISODE_SUCCESS||env->game.level_exits>0
            ||(m[0xe]==8&&area==env->teacher_area&&smb_game_x(m)>=env->teacher_x0+teacher->success_distance)||forward||exit_fwd;
        int loss=status==SMB_EPISODE_DEAD||status==SMB_EPISODE_TIMEOUT||env->teacher_frames>=teacher->attempt_frames||loop||backward;
        if(win||loss) {
            int g=env->teacher_group;
            smb_teacher_add(&teacher->attempts[g],1);smb_teacher_add(&teacher->wins[g],(uint32_t)win);env->teacher_pending=0;
        }
    } else if(teach&&!teacher->pool&&!env->is_practice&&!env->is_fpg&&((env->game.deaths>deaths_before&&k0)||loop||backward)) {
        // Natural-play failure (life loss, loop-back or wrong exit; credited once per frame): the groups at and
        // upstream of the last tracked position (credit_x) get integer kernel weights U+1-d.
        int section=(credit_x>0?credit_x:0)/teacher->group_width;
        for(int k=0;k<teacher->groups;k++) {
            int d=section-teacher->section[k];
            if(teacher->area[k]==k0&&d>=0&&d<=teacher->upstream)
                smb_teacher_add(&teacher->death_weights[k],(uint32_t)(teacher->upstream+1-d));
        }
        smb_teacher_add(&teacher->events[0],1);
        if(loop)smb_teacher_add(&teacher->events[1],1);
        if(backward)smb_teacher_add(&teacher->events[2],1);
    }
    if(env->episode.status!=SMB_EPISODE_ACTIVE) {
        if(env->is_fpg)fpt_log_episode(env,task,time,curriculum,table);
        else if(env->is_practice) {
            auto* l=&env->log;auto* e=&env->episode;int won=e->status==SMB_EPISODE_SUCCESS;
            l->n++;l->practice_episodes++;l->practice_successes+=won;l->practice_deaths+=e->status==SMB_EPISODE_DEAD;
            l->life_clears+=env->game.clears;l->life_full_clears+=e->status==SMB_EPISODE_SUCCESS&&env->game.stage==31;
            l->practice_timeouts+=e->status==SMB_EPISODE_TIMEOUT;
            l->game_hits+=env->game.hits;l->game_power_drops+=env->game.power_drops;
            l->practice_stage_episodes[env->practice.stage]++;l->practice_stage_successes[env->practice.stage]+=won;
            int changed=teach?0:smb_practice_result(&env->practice,won);l->practice_promotions+=changed>0;l->practice_demotions+=changed<0;
            l->perf+=won;l->score+=won;l->episode_return+=e->episode_return;l->episode_length+=e->frames;
        } else {
            auto* l=&env->log;const auto* e=&env->episode;
            l->n++;l->game_episodes++;l->game_clears+=env->game.clears;l->game_deaths+=env->game.deaths;
            l->game_wins+=e->status==SMB_EPISODE_SUCCESS&&!game->terminate_on_clear;
            if(e->status==SMB_EPISODE_SUCCESS&&!game->terminate_on_clear)l->game_win_frames+=e->frames;
            l->game_timeouts+=e->status==SMB_EPISODE_TIMEOUT;
            l->game_progress_pixels+=env->game.progress_pixels;l->game_checkpoints+=env->game.checkpoints;
            l->game_checkpoint_reward+=env->game.checkpoints*game->checkpoint_reward;
            l->game_flag_contacts+=env->game.flag_contacts;l->game_level_exits+=env->game.level_exits;
            l->game_maze_loops+=env->game.maze_loops;l->game_hits+=env->game.hits;l->game_power_drops+=env->game.power_drops;l->game_exit_reward+=env->game.forward_exits*game->exit_reward;
            l->perf+=env->game.clears>0;l->score+=env->game.clears;l->episode_return+=e->episode_return;l->episode_length+=e->frames;
        }
    }
    return reward;
}
// Teacher state from the host singleton (as of the last refresh).
static void fpt_teacher_log(Dict* out) {
    if(!fpt_host||!fpt_host->teacher.enabled)return;
    auto& t=fpt_host->teacher;std::lock_guard<std::mutex> guard(t.lock);
    uint64_t attempts=0,wins=0;double progress=0,share[32]={};int eligible=0;size_t top=0;
    for(size_t g=0;g<t.groups.size();g++) {
        const auto& x=t.groups[g];attempts+=x.attempts;wins+=x.wins;
        if(x.eligible){progress+=teacher_progress(x,t.params);eligible++;}
        if(x.level>=0&&x.level<32)share[x.level]+=x.prob;
        if(x.prob>t.groups[top].prob)top=g;
    }
    {   // score_patch.py: the sweep's score from the per-level one-life clear rates
        double sn[32],sw[32];{std::lock_guard<std::mutex> sg(t.score_lock);memcpy(sn,t.score_n,sizeof(sn));memcpy(sw,t.score_w,sizeof(sw));}
        double logp=0,dist[3]={1,0,0},low=1;
        for(int st=0;st<32;st++) {
            double a=(sw[st]+1)/(sn[st]+2),nd[3]={0,0,0};logp+=log(a);if(a<low)low=a;
            for(int d=0;d<3;d++){if(dist[d]<=0)continue;nd[d]+=dist[d]*a;double q=dist[d]*(1-a);for(int k=1;k<3-d;k++)nd[d+k]+=q*pow(1-a,k-1)*a;}
            dist[0]=nd[0];dist[1]=nd[1];dist[2]=nd[2];
        }
        dict_set(out,"game_logp",logp);dict_set(out,"game_deathless",exp(logp));dict_set(out,"game_win3",dist[0]+dist[1]+dist[2]);dict_set(out,"game_level_min",low);
    }
    dict_set(out,"teacher_groups",(double)t.groups.size());dict_set(out,"teacher_entropy",teacher_entropy(t.groups));
    dict_set(out,"teacher_attempts",(double)attempts);dict_set(out,"teacher_attempt_win_rate",attempts?(double)wins/attempts:0);
    dict_set(out,"teacher_death_events",(double)t.death_events);dict_set(out,"teacher_mean_progress",eligible?progress/eligible:0);
    dict_set(out,"teacher_top_stage",t.groups[top].level);dict_set(out,"teacher_top_section",t.groups[top].section);
    dict_set(out,"teacher_top_prob",t.groups[top].prob);
    dict_set(out,"teacher_loop_events",(double)t.loop_events);dict_set(out,"teacher_wrong_exit_events",(double)t.wrong_exit_events);
    dict_set(out,"teacher_warp_events",(double)t.warp_events);
    dict_set(out,"teacher_route_pairs",(double)t.pair_from.size());
    dict_set(out,"teacher_route_loops_passed",(double)t.route_loops_passed);
    dict_set(out,"teacher_forward_exits",(double)t.forward_exits);
    size_t top_gate=0;double gate_share=0;
    for(size_t g=0;g<t.gate.size();g++){if(t.gate[g]>t.gate[top_gate])top_gate=g;if(t.gate[g]>=0.25)gate_share+=t.groups[g].prob;}
    dict_set(out,"teacher_top_gate_stage",t.gate.empty()?0:t.groups[top_gate].level);
    dict_set(out,"teacher_top_gate_section",t.gate.empty()?0:t.groups[top_gate].section);
    dict_set(out,"teacher_top_gate_value",t.gate.empty()?0:t.gate[top_gate]);
    dict_set(out,"teacher_gate_share",gate_share);
    // Dense route states: count, probability mass, attempts, win rate, the most probable one (stage, frames after its
    // stage's first dense frame, gate) and per dense stage the share with pl = (wins+1)/(attempts+2) >= 0.5.
    if(t.groups.size()>t.regular&&!t.pool) {
        double dense_prob=0;uint64_t dense_attempts=0,dense_wins=0;size_t top_dense=t.regular;
        std::map<int,uint32_t> first_frame;std::map<int,std::pair<int,int>> solved;
        for(size_t g=t.regular;g<t.groups.size();g++) {
            const auto& x=t.groups[g];dense_prob+=x.prob;dense_attempts+=x.attempts;dense_wins+=x.wins;
            if(x.prob>t.groups[top_dense].prob)top_dense=g;
            if(!first_frame.count(x.level))first_frame[x.level]=t.dense_frame[g];
            auto& s=solved[x.level];s.second++;s.first+=((double)x.wins+1)/((double)x.attempts+2)>=0.5;
        }
        int top_level=t.groups[top_dense].level;
        dict_set(out,"teacher_dense_groups",(double)(t.groups.size()-t.regular));dict_set(out,"teacher_dense_prob",dense_prob);
        dict_set(out,"teacher_dense_attempts",(double)dense_attempts);
        dict_set(out,"teacher_dense_win_rate",dense_attempts?(double)dense_wins/dense_attempts:0);
        dict_set(out,"teacher_dense_top_stage",top_level);
        dict_set(out,"teacher_dense_top_frame",(double)(t.dense_frame[top_dense]-first_frame[top_level]));
        dict_set(out,"teacher_dense_top_gate",t.gate.size()>top_dense?t.gate[top_dense]:0);
        for(const auto& [stage,s]:solved) {
            char key[64];snprintf(key,sizeof(key),"teacher_dense_%d_%d_solved",stage/4+1,stage%4+1);
            dict_set(out,key,s.second?(double)s.first/s.second:0);
        }
    }
    for(int i=0;i<fpt_host->practice.stage_count;i++) {
        int stage=fpt_host->practice.stages[i];char key[64];
        snprintf(key,sizeof(key),"teacher_%d_%d_share",stage/4+1,stage%4+1);dict_set(out,key,share[stage]);
    }
    // Pool mode: value-error scores, and per stage the level-start group's slow bias-corrected clear rate (single-life
    // clears from each level start, the simulator's version of the real-game score), which is also the sweep score.
    if(t.pool) {
        std::lock_guard<std::mutex> lock(t.slot_lock);
        int active=0,by_stage[32]={};
        for(const auto& slots:t.slots) {
            active+=slots.active;
            for(int st=0;st<32;st++)by_stage[st]+=slots.by_stage[st];
        }
        dict_set(out,"school_active",active);
        dict_set(out,"school_capacity",floor(smb_actor_count*t.target));
        dict_set(out,"school_target_share",t.target);
        dict_set(out,"school_step_share",t.agent_steps?(double)t.practice_steps/t.agent_steps:0);
        for(int st=0;st<32;st++) {
            char key[64];
            snprintf(key,sizeof(key),"school_%d_%d_active",st/4+1,st%4+1);
            dict_set(out,key,by_stage[st]);
        }
        size_t seen=0;double score=0,clear=0;
        for(size_t g=0;g<t.groups.size();g++)if(t.pool_seen[g]){seen++;score+=t.pool_score[g];}
        dict_set(out,"pool_groups",(double)t.groups.size());dict_set(out,"pool_seen",(double)seen/(double)t.groups.size());
        dict_set(out,"pool_score_mean",seen?score/(double)seen:0);
        if(t.pool_blocks)dict_set(out,"pool_fresh_share",t.pool_fresh_share);
        for(int stage=0;stage<32;stage++) {
            double fast,slow;teacher_rates(t.groups[t.pool_start_first+stage],t.params,&fast,&slow);clear+=slow;
            char key[64];snprintf(key,sizeof(key),"start_%d_%d_clear",stage/4+1,stage%4+1);dict_set(out,key,slow);
        }
        dict_set(out,"start_clear_mean",clear/32);dict_set(out,"sweep_score",clear/32);
    }
    // Pool archive: cells (each holds at least one state), states, cells per stage, new cells dropped at the cap.
    // Adaptive cells: cells and per-stage counts are the eligible cells (active, with a state); retired = split or merged.
    if(t.archive) {
        std::lock_guard<std::mutex> guard(t.archive_lock);size_t states=0,live=0,retired=0;double cells[32]={},levels[9]={};
        for(const auto& c:t.cells) {
            states+=c->filled;bool on=!t.archive_adaptive||(c->status==SMB_CELL_ACTIVE&&c->filled>0);
            cells[c->stage]+=on;live+=on;retired+=c->status!=SMB_CELL_ACTIVE;if(on&&c->level>=0&&c->level<=8)levels[c->level]++;
        }
        dict_set(out,"pool_archive_cells",(double)live);dict_set(out,"pool_archive_states",(double)states);
        dict_set(out,"pool_archive_dropped",(double)t.archive_dropped);
        if(fpt_host->backward.enabled) {
            const auto& B=fpt_host->backward;int at0=0;double frac=0;for(const auto& D:B.demos){at0+=D.max_start==0;frac+=(double)D.max_start/D.len;}
            dict_set(out,"backward_at_level_start",(double)at0);dict_set(out,"backward_start_fraction",frac/std::max<size_t>(1,B.demos.size()));
            dict_set(out,"backward_updates",(double)B.updates);dict_set(out,"backward_early_ends",(double)__atomic_load_n(&B.early_ends,__ATOMIC_RELAXED));
        }
        if(fpt_host->pool_explore)dict_set(out,"pool_explore_commits",(double)__atomic_load_n(&fpt_host->explore_commits,__ATOMIC_RELAXED));
        if(fpt_host->pool_explore==2){dict_set(out,"pool_explore_moved",(double)__atomic_load_n(&fpt_host->explore_moved,__ATOMIC_RELAXED));
            dict_set(out,"pool_explore_draws",(double)__atomic_load_n(&fpt_host->teacher.explore_draws,__ATOMIC_RELAXED));}
        if(t.archive_adaptive) {
            dict_set(out,"pool_archive_retired",(double)retired);dict_set(out,"pool_archive_splits",(double)t.archive_splits);
            dict_set(out,"pool_archive_merges",(double)t.archive_merges);
            for(int l=0;l<=t.archive_max_level;l++){char key[64];snprintf(key,sizeof(key),"archive_level_%d",l);dict_set(out,key,levels[l]);}
        }
        // Critic split rule: share of the states in active cells with a finite value, value refreshes since start, and
        // the mean quadrant gap of the splits since the last log (0 if none; the sum restarts here).
        if(t.archive_split_rule) {
            size_t active=0,valued=0;
            for(const auto& c:t.cells)if(c->status==SMB_CELL_ACTIVE)for(uint32_t k=0;k<c->filled;k++){active++;valued+=std::isfinite(c->value[k]);}
            dict_set(out,"pool_archive_valued",active?(double)valued/(double)active:0);
            dict_set(out,"pool_archive_value_refreshes",(double)t.archive_value_refreshes);
            dict_set(out,"pool_archive_split_gap",t.archive_split_gap_n?t.archive_split_gap_sum/(double)t.archive_split_gap_n:0);
            t.archive_split_gap_sum=0;t.archive_split_gap_n=0;
        }
        // Slot reuse: free (merged) slots now, and slots reused since start.
        if(t.archive_reuse) {
            dict_set(out,"pool_archive_free",(double)t.archive_free.size());dict_set(out,"pool_archive_reused",(double)t.archive_reused);
        }
        for(int stage=0;stage<32;stage++) {
            char key[64];snprintf(key,sizeof(key),"archive_%d_%d_cells",stage/4+1,stage%4+1);dict_set(out,key,cells[stage]);
        }
    }
}
void puf_log(Log* l,Dict* out) {
    dict_set(out,"perf",l->perf);dict_set(out,"score",l->score);
    // The shared headless evaluator expects a draw rate. Mario timeouts and
    // deaths are failures, so this single-player task has no draw outcome.
    dict_set(out,"draw_rate",0);
    dict_set(out,"episode_return",l->episode_return);dict_set(out,"episode_length",l->episode_length);
    dict_set(out,"life_clears",l->practice_episodes?l->life_clears/l->practice_episodes:0);
    dict_set(out,"life_full_clear",l->practice_episodes?l->life_full_clears/l->practice_episodes:0);
    dict_set(out,"fpg_perf",l->fpg_episodes?l->successes/l->fpg_episodes:0);
    dict_set(out,"game_clears",l->game_episodes?l->game_clears/l->game_episodes:0);
    dict_set(out,"game_wins",l->game_episodes?l->game_wins/l->game_episodes:0);
    dict_set(out,"game_deaths",l->game_episodes?l->game_deaths/l->game_episodes:0);
    dict_set(out,"game_timeouts",l->game_episodes?l->game_timeouts/l->game_episodes:0);
    dict_set(out,"game_flag_contacts",l->game_episodes?l->game_flag_contacts/l->game_episodes:0);
    dict_set(out,"game_level_exits",l->game_episodes?l->game_level_exits/l->game_episodes:0);
    dict_set(out,"game_maze_loops",l->game_episodes?l->game_maze_loops/l->game_episodes:0);
    dict_set(out,"game_hits",l->game_episodes+l->practice_episodes?l->game_hits/(l->game_episodes+l->practice_episodes):0);
    dict_set(out,"game_power_drops",l->game_episodes+l->practice_episodes?l->game_power_drops/(l->game_episodes+l->practice_episodes):0);
    dict_set(out,"game_exit_reward",l->game_episodes?l->game_exit_reward/l->game_episodes:0);
    float game_pixels=l->game_episodes?l->game_progress_pixels/l->game_episodes:0;
    float curriculum_frames=l->fpg_episodes?l->curriculum_frames/l->fpg_episodes:0;
    dict_set(out,"game_progress_pixels",game_pixels);
    float win_rate=l->game_episodes?l->game_wins/l->game_episodes:0;
    float win_frames=l->game_wins?l->game_win_frames/l->game_wins:36000.0f;
    float speed_bonus=win_rate*fmaxf(0.0f,1.0f-win_frames/36000.0f);
    dict_set(out,"game_win_frames",l->game_wins?win_frames:0);
    if(l->game_episodes>0)dict_set(out,"speedrun_score",game_pixels/25000.0f+win_rate+0.5f*speed_bonus);
    // Cheap training-progress objective. FPG credit requires current success
    // at the sampled difficulty; historical frontier alone earns no credit.
    // Keep game progress uncapped so clearing more areas can still improve it.
    float fpg_progress=fmaxf(0.0f,(curriculum_frames-fpt_curriculum_depths[0])/
        (fpt_curriculum_depths[FPT_CURRICULUM_LEVELS-1]-fpt_curriculum_depths[0]));
    float mastery=l->fpg_episodes?l->fpg_mastery/l->fpg_episodes:0;
    dict_set(out,"fpg_mastery",mastery);
    dict_set(out,"sweep_score",0.75f*game_pixels/3400.0f+0.25f*mastery);
    dict_set(out,"legacy_sweep_score",0.75f*game_pixels/3400.0f+0.25f*fpg_progress);
    dict_set(out,"game_checkpoints",l->game_episodes?l->game_checkpoints/l->game_episodes:0);
    dict_set(out,"game_checkpoint_reward",l->game_episodes?l->game_checkpoint_reward/l->game_episodes:0);
#define FPT_LOG(field) dict_set(out,#field,l->fpg_episodes?l->field/l->fpg_episodes:0)
    FPT_LOG(successes);FPT_LOG(deaths);FPT_LOG(timeouts);FPT_LOG(normal_flags);FPT_LOG(generated);FPT_LOG(world_variant);
    FPT_LOG(target_frames);FPT_LOG(table_hit);
    FPT_LOG(curriculum_level);FPT_LOG(curriculum_frames);FPT_LOG(curriculum_start_frames);FPT_LOG(curriculum_promotions);
    FPT_LOG(curriculum_demotions);
#undef FPT_LOG
    dict_set(out,"success_frames",l->successes?l->success_frames/l->successes:0);
    dict_set(out,"success_time_score",l->successes?l->time_score/l->successes:0);
    dict_set(out,"frontier_perf",l->frontier_episodes?l->frontier_successes/l->frontier_episodes:0);
    dict_set(out,"frontier_fraction",l->fpg_episodes?l->frontier_episodes/l->fpg_episodes:0);
    dict_set(out,"practice_perf",l->practice_episodes?l->practice_successes/l->practice_episodes:0);
    dict_set(out,"practice_deaths",l->practice_episodes?l->practice_deaths/l->practice_episodes:0);
    dict_set(out,"practice_timeouts",l->practice_episodes?l->practice_timeouts/l->practice_episodes:0);
    dict_set(out,"practice_promotions",l->practice_episodes?l->practice_promotions/l->practice_episodes:0);
    dict_set(out,"practice_demotions",l->practice_episodes?l->practice_demotions/l->practice_episodes:0);
    for(int stage=0;stage<32;stage++) {
        char key[64];snprintf(key,sizeof(key),"practice_%d_%d_perf",stage/4+1,stage%4+1);
        dict_set(out,key,l->practice_stage_episodes[stage]?l->practice_stage_successes[stage]/l->practice_stage_episodes[stage]:0);
    }
    for(int i=0;i<FPT_CURRICULUM_LEVELS;i++) {
        char key[64];snprintf(key,sizeof(key),"fpg_band_%d_perf",fpt_curriculum_depths[i]);
        dict_set(out,key,l->band_episodes[i]?l->band_successes[i]/l->band_episodes[i]:0);
        snprintf(key,sizeof(key),"fpg_band_%d_fraction",fpt_curriculum_depths[i]);
        dict_set(out,key,l->fpg_episodes?l->band_episodes[i]/l->fpg_episodes:0);
    }
    fpt_teacher_log(out);
}
#ifndef PUFFER_GPU_ENV
static std::vector<Env*> fpt_cpu_envs;
// Pool archive key of a state: the section group key, (stage<<16 | area data pointer)<<16 | max(0, signed x) / width.
// With pool_archive_height = H > 0 the cell also has a height band: section + 1024 * (1 + y / H), so a rarely
// reached height in the same stretch (a lower corridor, the top of a block) is its own start group.
static uint64_t fpt_archive_key(const uint8_t* m,int width,int height=0) {
    uint32_t area=((m[0x75f]*4u+m[0x75c])<<16)|(m[0xe7]+256u*m[0xe8]);
    uint64_t section=(uint64_t)std::min(1023,std::max(0,smb_game_x(m))/width);
    if(height>0)section+=1024ull*(uint64_t)(1+std::min(62,std::max(0,fpt_y(m,0))/height));
    return ((uint64_t)area<<16)|section;
}
// Adaptive cells (callers hold archive_lock). Position of a state: (max(0, signed x), on-screen y clamped to 0..255).
static void fpt_archive_xy(const uint8_t* m,int* x,int* y){*x=std::max(0,smb_game_x(m));*y=std::min(SMB_ARCHIVE_HEIGHT-1,std::max(0,fpt_y(m,0)));}
static uint32_t fpt_archive_area(const uint8_t* m){return ((m[0x75f]*4u+m[0x75c])<<16)|(m[0xe7]+256u*m[0xe8]);}
// The cell of a state: from its level-0 box down through split cells to the first cell that is not split (its index),
// or -1 at a missing box (*key and *level are then that box's).
static int64_t fpt_archive_locate(const SmbTeacherHost& t,const uint8_t* m,uint64_t* key,int* level) {
    int x,y;fpt_archive_xy(m,&x,&y);uint32_t area=fpt_archive_area(m);
    for(int l=t.archive_min_level;;l++) {
        *key=smb_archive_box_key(area,l,x,y,t.group_width);*level=l;auto it=t.cell_index.find(*key);
        if(it==t.cell_index.end())return -1;
        if(t.cells[it->second]->status!=SMB_CELL_SPLIT||l>=t.archive_max_level)return (int64_t)it->second;
    }
}
// Slot reuse: room for one more cell (a free slot, or an append under archive_capacity).
static inline bool fpt_archive_room(const SmbTeacherHost& t){return (t.archive_reuse&&!t.archive_free.empty())||t.cells.size()<t.archive_capacity;}
// A new adaptive cell: the level-`level` box holding (x, y). Slot reuse: the last freed slot if there is one (its old
// key leaves cell_index, every slot generation is bumped so no pending value refresh matches, and its group is
// rekeyed at the next refresh); otherwise a new slot is appended (the callers check the capacity for that case).
static SmbArchiveCell* fpt_archive_new(SmbTeacherHost& t,uint64_t key,uint32_t stage,int level,int x,int y) {
    SmbArchiveCell* c;
    if(t.archive_reuse&&!t.archive_free.empty()) {
        uint32_t i=t.archive_free.back();t.archive_free.pop_back();c=t.cells[i].get();
        auto old=t.cell_index.find(c->key);if(old!=t.cell_index.end()&&old->second==i)t.cell_index.erase(old);
        t.cell_index[key]=i;
        for(int k=0;k<SMB_ARCHIVE_RING;k++){c->value[k]=std::numeric_limits<float>::quiet_NaN();c->gen[k]++;}
        if(t.archive_rekey_flag.size()<t.cells.size())t.archive_rekey_flag.resize(t.cells.size(),0);
        if(!t.archive_rekey_flag[i]){t.archive_rekey_flag[i]=1;t.archive_rekey.push_back(i);}
        t.archive_reused++;
    } else {
        t.cell_index[key]=(uint32_t)t.cells.size();t.cells.push_back(std::make_unique<SmbArchiveCell>());
        c=t.cells.back().get();smb_archive_cell_clear_values(c);
    }
    int w=t.group_width>>level,h=SMB_ARCHIVE_HEIGHT>>level;
    c->key=key;c->stage=stage;c->filled=0;c->level=level;c->x0=x/w*w;c->y0=y/h*h;c->status=SMB_CELL_ACTIVE;
    {uint32_t i=t.cell_index[key];if(i<t.cell_seen.size())__atomic_store_n(&t.cell_seen[i],0u,__ATOMIC_RELAXED);}
    return c;
}
// Write a state and its value into slot k (bumps the slot's generation).
static inline void fpt_archive_slot(SmbArchiveCell* c,uint32_t k,const SmbLogic& s,float value,uint32_t born=0){c->state[k]=s;c->value[k]=value;c->gen[k]++;c->born[k]=born;}
// Frames of play from the level's real start to the env's current state (saturating).
static inline uint32_t fpt_born_now(const Env* env){uint64_t b=(uint64_t)env->born0+(uint64_t)std::max(0,(int)env->episode.frames);return b>0x3fffffffull?0x3fffffffu:(uint32_t)b;}
// Diverse ring: a full ring replaces the stored state nearest to the new one in (x, y) (squared distance, first on ties).
// The state's value moves with it.
// young (pool_archive_young): the nearest stored state stays when it was reached in fewer frames than the new one;
// returns false when the new state was not stored.
// young = 2 (width = the level-0 box width): the same inside the newcomer's quarter of the cell's box; a quarter
// that holds no state takes over the oldest slot of the quarter that holds the most.
static bool fpt_archive_put(SmbArchiveCell* c,const SmbLogic& s,float value,uint32_t born=0,int young=0,int width=0,int keep=0) {
    if(c->filled<SMB_ARCHIVE_RING){fpt_archive_slot(c,c->filled++,s,value,born);return true;}
    if(keep) {   // pool_archive_keep_value: unvalued states go first (nearest of them), else the lowest value, if the newcomer's is higher
        int x,y;fpt_archive_xy(s.ram,&x,&y);uint32_t victim=SMB_ARCHIVE_RING;int64_t nearest=std::numeric_limits<int64_t>::max();
        for(uint32_t k=0;k<c->filled;k++)if(!std::isfinite(c->value[k])) {
            int a,b;fpt_archive_xy(c->state[k].ram,&a,&b);int64_t d=(int64_t)(a-x)*(a-x)+(int64_t)(b-y)*(b-y);
            if(d<nearest){nearest=d;victim=k;}
        }
        if(victim==SMB_ARCHIVE_RING) {
            if(!std::isfinite(value))return false;
            victim=0;for(uint32_t k=1;k<c->filled;k++)if(c->value[k]<c->value[victim])victim=k;
            if(!(value>c->value[victim]))return false;
        }
        fpt_archive_slot(c,victim,s,value,born);return true;
    }
    int x,y;fpt_archive_xy(s.ram,&x,&y);uint32_t best=0;int64_t nearest=std::numeric_limits<int64_t>::max();
    for(uint32_t k=0;k<c->filled;k++) {
        int a,b;fpt_archive_xy(c->state[k].ram,&a,&b);int64_t d=(int64_t)(a-x)*(a-x)+(int64_t)(b-y)*(b-y);
        if(d<nearest){nearest=d;best=k;}
    }
    if(young==2&&width>0&&c->level>=0) {
        const int bw=width>>c->level,bh=SMB_ARCHIVE_HEIGHT>>c->level;
        auto quarter=[&](int px,int py){return ((px-c->x0)*2>=bw?1:0)|((py-c->y0)*2>=bh?2:0);};
        const int q=quarter(x,y);int count[4]={0,0,0,0},qs[SMB_ARCHIVE_RING];uint32_t mine=SMB_ARCHIVE_RING;int64_t near_q=std::numeric_limits<int64_t>::max();
        for(uint32_t k=0;k<c->filled;k++) {
            int a,b;fpt_archive_xy(c->state[k].ram,&a,&b);qs[k]=quarter(a,b);count[qs[k]]++;
            if(qs[k]==q){int64_t d=(int64_t)(a-x)*(a-x)+(int64_t)(b-y)*(b-y);if(d<near_q){near_q=d;mine=k;}}
        }
        if(mine<SMB_ARCHIVE_RING){if(born>c->born[mine])return false;fpt_archive_slot(c,mine,s,value,born);return true;}
        int full=0;for(int j=1;j<4;j++)if(count[j]>count[full])full=j;
        uint32_t victim=SMB_ARCHIVE_RING;
        for(uint32_t k=0;k<c->filled;k++)if(qs[k]==full&&(victim==SMB_ARCHIVE_RING||c->born[k]>c->born[victim]))victim=k;
        fpt_archive_slot(c,victim,s,value,born);return true;
    }
    if(young&&born>c->born[best])return false;
    fpt_archive_slot(c,best,s,value,born);return true;
}
// Commit the env's candidate to its cell's ring (a new cell up to archive_capacity; a full ring overwrites a random slot).
// Adaptive: the cell from fpt_archive_locate (a missing box is created, at level 0 or as the child of a split cell).
// pool_cover: the run has just committed a state in the cell of group g (archive_lock held). Leaving the cell it was
// in for another one is a through win for the cell it left; its own start cell does not count until it has left it.
static inline void fpt_through(SmbTeacherHost& t,Env* env,int g) {
    if(g==env->thr_own)return;
    env->thr_own=-1;
    if(env->thr_cell>=0&&env->thr_cell!=g){__atomic_fetch_add(&t.thr[env->thr_cell],1u,__ATOMIC_RELAXED);__atomic_fetch_add(&t.thr[t.stride+env->thr_cell],1u,__ATOMIC_RELAXED);}
    env->thr_cell=g;
}
static void fpt_archive_commit(SmbTeacherHost& t,Env* env) {
    const uint8_t* m=env->archive_state->ram;uint32_t stage=m[0x75f]*4u+m[0x75c];if(stage>=32)return;
    if(t.archive_adaptive) {
        std::lock_guard<std::mutex> guard(t.archive_lock);uint64_t key;int level;int64_t i=fpt_archive_locate(t,m,&key,&level);SmbArchiveCell* cell;
        if(i>=0)cell=t.cells[i].get();
        else if(!fpt_archive_room(t)){t.archive_dropped++;return;}
        else{int x,y;fpt_archive_xy(m,&x,&y);cell=fpt_archive_new(t,key,stage,level,x,y);i=t.cell_index[key];}
        if(cell->status!=SMB_CELL_ACTIVE){t.archive_dropped++;return;}   // not reachable (a split cell at max_level)
        if(!fpt_archive_put(cell,*env->archive_state,env->archive_value,env->archive_born,t.archive_young,t.group_width,t.archive_keep_value))t.archive_older++;
        t.archive_commits++;
        if(t.pool_cover)fpt_through(t,env,(int)(t.pool_start_first+32+(size_t)i));
        if((size_t)i<t.cell_seen.size())__atomic_fetch_add(&t.cell_seen[i],1u,__ATOMIC_RELAXED);return;
    }
    uint64_t key=fpt_archive_key(m,t.group_width,t.archive_height);
    std::lock_guard<std::mutex> guard(t.archive_lock);auto it=t.cell_index.find(key);SmbArchiveCell* cell;
    if(it!=t.cell_index.end())cell=t.cells[it->second].get();
    else {
        if(t.cells.size()>=t.archive_capacity){t.archive_dropped++;return;}
        t.cell_index[key]=(uint32_t)t.cells.size();t.cells.push_back(std::make_unique<SmbArchiveCell>());
        cell=t.cells.back().get();cell->key=key;cell->stage=stage;cell->filled=0;smb_archive_cell_clear_values(cell);
    }
    fpt_archive_slot(cell,cell->filled<SMB_ARCHIVE_RING?cell->filled++:smb_random(&env->episode.rng)%SMB_ARCHIVE_RING,*env->archive_state,env->archive_value);
    t.archive_commits++;
}
// Archive capture (practice actors, after a decision's frames, before the reset). Every pool_archive_period decisions an
// active env in normal play ($0E = 8, on screen) without a pending candidate snapshots its state. v2 (2026-11-21): no
// survival filter. The candidate is committed one decision later (its value has arrived) or at its episode's end,
// whatever happens; keeping only candidates the episode survived from removed exactly the states before a failure
// (5-3: natural arrivals at x 1470-1730 died twice as often as practice from saved states there).
// pool_archive_survive and pool_archive_progress are unused.
static void fpt_archive_step(Env* env,int done) {
    auto& t=fpt_host->teacher;
    if(env->archive_pending&&env->archive_episode!=env->episode.episodes)env->archive_pending=0;   // reset from outside puf_step
    if(env->archive_pending) {
        if(done||++env->archive_age>=1){fpt_archive_commit(t,env);env->archive_pending=0;}
    }
    if(done&&t.pool_cover&&env->thr_cell>=0) {
        __atomic_fetch_add(&t.thr[env->thr_cell],1u,__ATOMIC_RELAXED);
        if(env->episode.status==SMB_EPISODE_SUCCESS)__atomic_fetch_add(&t.thr[t.stride+env->thr_cell],1u,__ATOMIC_RELAXED);
        env->thr_cell=-1;
    }
    if(++env->archive_clock<t.archive_period)return;
    env->archive_clock=0;
    if(done||env->archive_pending||env->state->ram[0xe]!=8||env->state->ram[0xb5]!=1||(t.archive_ground&&env->state->ram[0x1d]!=0))return;
    *env->archive_state=*env->state;env->archive_pending=1;env->archive_age=0;env->archive_born=fpt_born_now(env);
    env->archive_episode=env->episode.episodes;env->archive_progress=env->game.progress_pixels;
    // Its value is the one the trainer computes for the observation this step leaves (not done, so puf_step observes
    // this very state next); fpt_cpu_step_values delivers it before the next puf_step.
    env->archive_value=std::numeric_limits<float>::quiet_NaN();env->archive_value_wait=1;
}
// Archive mode reset of a practice actor (fpt_reset_state's practice prefix, then the teacher start). The group is drawn
// as smb_teacher_choose draws it; a level-start group then draws its entry the same way, a cell group one of its filled
// ring slots, copied under the archive lock and loaded as a practice entry (scene.initial = the snapshot, mask 0).
// Critic split rule: a cell start records (cell, slot, generation) so the next fpt_cpu_step_values call refreshes that
// slot's value, unless pool_slow changed the loaded state (then the observation is not the stored state). A level-start
// group, and puf_reset's jitter, cancel the refresh.
static int fpt_archive_reset(Env* env) {
    auto& h=*fpt_host;const SmbTeacherDevice* d=&h.teacher.device;SmbEpisode* e=&env->episode;
    env->observation_history={};env->target=0;env->table_hit=0;env->teacher_track_deaths=0;
    env->teacher_route_loops=0;env->teacher_loop_land=0;env->archive_ref_wait=0;env->loc_on=0;env->thr_cell=-1;env->thr_own=-1;
    float u=(float)(smb_random(&e->rng)>>8)*(1.0f/16777216.0f);int g;env->explore_start=0;env->born0=0;
    if(h.teacher.pool_count_share>0&&!h.teacher.explore[env->pool_charge].groups.empty()&&(float)(smb_random(&e->rng)>>8)*(1.0f/16777216.0f)<h.teacher.pool_count_share) {
        g=h.teacher.explore[env->pool_charge].sample(u);env->explore_start=1;
        __atomic_fetch_add(&h.teacher.explore_draws,1,__ATOMIC_RELAXED);
    } else g=h.teacher.draws[env->pool_charge].sample(u);
    smb_teacher_add(&d->selected[g],1);
    if(g<d->pool_start+32) {
        if(h.teacher.pool_arrive>0&&g>d->pool_start) {   // Craftax-style real arrivals first, synthetic fallback while ring warms up
            int st=g-d->pool_start;SmbBankEntry arrived{};int have=0;
            {
                std::lock_guard<std::mutex> guard(h.teacher.archive_lock);uint32_t f=h.teacher.arrival_filled[st];
                int take_real=(f>=8)||(f>0&&(smb_random(&e->rng)&1));
                if(take_real) {
                    arrived.flags=SMB_BANK_PRACTICE;arrived.scene.mask=0;arrived.stage=(uint32_t)st;
                    arrived.scene.initial=h.teacher.arrivals[(size_t)st*SMB_ARRIVE_RING+smb_random(&e->rng)%f];have=1;
                }
            }
            if(have) {
                e->scene=0;env->arrive_start=1;int fault=smb_teacher_practice_start(env,env->state,d,&h.game,&arrived,g);env->arrive_start=0;
                __atomic_fetch_add(&h.teacher.arrival_starts,(uint64_t)1,__ATOMIC_RELAXED);return fault;
            }
        }
        if(h.teacher.pool_generate>0&&g>=d->pool_start) {   // synthetic fallback (and stage 0 = 1-1) made by the game's own code
            int st=g-d->pool_start;auto made=std::make_unique<SmbBankEntry>();made->flags=SMB_BANK_PRACTICE;made->scene.mask=0;made->stage=(uint32_t)st;
            int half=h.teacher.pool_generate_halfway>0&&h.teacher.gen_has_half[st]&&(float)(smb_random(&e->rng)>>8)*(1.0f/16777216.0f)<(float)h.teacher.pool_generate_halfway;
            if(!(half?fpt_generate_take_half(h,st,&e->rng,&made->scene.initial):fpt_generate_take(h,st,&e->rng,&made->scene.initial)))throw std::runtime_error("game.pool_generate: the game's own load failed");
            e->scene=0;env->arrive_start=1;int fault=smb_teacher_practice_start(env,env->state,d,&h.game,made.get(),g);env->arrive_start=0;
            if(half){env->gen_half=1;env->teacher_pending=0;__atomic_fetch_add(&h.teacher.gen_half_starts,(uint64_t)1,__ATOMIC_RELAXED);}   // practice only: no attempt, win or score for the group
            else __atomic_fetch_add(&h.teacher.gen_starts,(uint64_t)1,__ATOMIC_RELAXED);
            return fault;
        }
        e->scene=d->offsets[g]+smb_random(&e->rng)%(d->offsets[g+1]-d->offsets[g]);
        return smb_teacher_practice_start(env,env->state,d,&h.game,h.runtime_bank.data(),g);
    }
    SmbBankEntry entry{};entry.flags=SMB_BANK_PRACTICE;entry.scene.mask=0;
    uint32_t cell_index=(uint32_t)(g-d->pool_start-32),slot,gen;int pin=-1;
    {
        std::lock_guard<std::mutex> guard(h.teacher.archive_lock);const auto& cell=*h.teacher.cells[cell_index];
        uint32_t npin=0,pins[64];
        for(uint32_t q=0;q<h.teacher.pinned.size();q++){uint64_t k;int lv;if(fpt_archive_locate(h.teacher,h.teacher.pinned[q].ram,&k,&lv)==(int64_t)cell_index)pins[npin++]=q;}
        slot=smb_random(&e->rng)%(cell.filled+npin);
        if(slot>=cell.filled){pin=(int)pins[slot-cell.filled];slot=0;entry.stage=cell.stage;entry.scene.initial=h.teacher.pinned[pin];gen=0;env->born0=0;__atomic_fetch_add(&h.teacher.pinned_starts,(uint64_t)1,__ATOMIC_RELAXED);}
        else{entry.stage=cell.stage;entry.scene.initial=cell.state[slot];gen=cell.gen[slot];env->born0=cell.born[slot];}
        if(h.teacher.archive_adaptive&&cell.level>=0) {
            env->loc_area=(uint32_t)(cell.key>>32);env->loc_x0=cell.x0;env->loc_x1=cell.x0+(h.teacher.group_width>>cell.level);env->thr_own=g;
            env->loc_y0=cell.y0;env->loc_y1=cell.y0+(SMB_ARCHIVE_HEIGHT>>cell.level);
        }
    }
    e->scene=0;int fault=smb_teacher_practice_start(env,env->state,d,&h.game,&entry,g);
    env->loc_on=h.teacher.archive_adaptive;
    if(h.teacher.archive_split_rule&&pin<0) {
        const uint8_t* a=env->state->ram;const uint8_t* b=entry.scene.initial.ram;
        if(a[0x57]==b[0x57]&&a[0x700]==b[0x700]&&a[0x705]==b[0x705]&&a[0x6d]==b[0x6d]&&a[0x86]==b[0x86]&&a[0xb5]==b[0xb5]&&a[0xce]==b[0xce]) {   // speed and position: a jittered start differs
            env->archive_ref_cell=cell_index;env->archive_ref_slot=slot;env->archive_ref_gen=gen;env->archive_ref_wait=1;
        }
    }
    return fault;
}
// game.backward: a practice start from a Phase 1 demonstration (see FpgTimeHost::Backward).
static int fpt_backward_reset(Env* env) {
    auto& h=*fpt_host;auto& B=h.backward;const SmbTeacherDevice* d=&h.teacher.device;SmbEpisode* e=&env->episode;
    env->observation_history={};env->target=0;env->table_hit=0;env->teacher_track_deaths=0;
    env->teacher_route_loops=0;env->teacher_loop_land=0;env->archive_ref_wait=0;env->loc_on=0;env->thr_cell=-1;env->thr_own=-1;env->explore_start=0;
    int k=h.teacher.draws[env->pool_charge].sample((smb_random(&e->rng)>>8)*(1.f/16777216));auto& D=B.demos[k];
    int top=__atomic_load_n(&D.max_start,__ATOMIC_RELAXED),start;
    if((float)(smb_random(&e->rng)>>8)*(1.0f/16777216.0f)<B.sample_later)start=top+(int)(smb_random(&e->rng)%(uint32_t)(D.len-top));
    else{int lo=std::max(0,top-B.window+1);start=lo+(int)(smb_random(&e->rng)%(uint32_t)(top-lo+1));}
    SmbBankEntry entry{};entry.flags=SMB_BANK_PRACTICE;entry.scene.mask=0;entry.stage=(uint32_t)D.stage;entry.scene.initial=D.states[start];
    e->scene=0;int g=(int)h.teacher.pool_start_first+D.stage;smb_teacher_add(&d->selected[g],1);
    int fault=smb_teacher_practice_start(env,env->state,d,&h.game,&entry,g);
    env->bw_on=1;env->bw_demo=k;env->bw_start=start;env->bw_steps=0;env->bw_return=0;
    return fault;
}
void puf_init(Env* env,Dict* options) {
    fpt_setup(options);fpt_references++;env->num_agents=1;
    env->is_fpg=smb_fpg_actor(env->rng%(unsigned)smb_actor_count,smb_actor_count,&fpt_host->game);
    env->is_practice=!fpt_host->teacher.pool&&smb_practice_actor(
        env->rng%(unsigned)smb_actor_count,smb_actor_count,&fpt_host->game,&fpt_host->practice);
    env->episode.rng=smb_seed(fpt_host->task.seed,env->rng);env->state=new SmbLogic{};
    auto& t=fpt_host->teacher;
    if(t.pool) {
        env->pool_buffer=(int)(fpt_cpu_envs.size()*smb_buffers/smb_actor_count);
        env->pool_deadline=t.max_steps*fpt_host->game.frame_skip;
        if(t.archive)env->archive_state=new SmbLogic{};
    }
    env->step_calls=0;env->obs_calls=0;env->obs_motion=0;
    fpt_cpu_envs.push_back(env);
}
void puf_reset(Env* env) {
    auto& t=fpt_host->teacher;std::shared_lock<std::shared_mutex> guard;
    env->gen_half=0;env->score_run=0;
    if(t.enabled&&(t.pool||env->is_practice))guard=std::shared_lock<std::shared_mutex>(t.cpu_cdf);
    if(t.pool) {
        smb_reserve(t,env);
        env->pool_cont=env->pool_have_prev=env->pool_n=env->mc_on=0;
        env->archive_pending=env->archive_value_wait=env->archive_ref_wait=0;
    }
    if((fpt_host->backward.enabled&&env->is_practice)?fpt_backward_reset(env):(t.archive&&env->is_practice)?fpt_archive_reset(env):fpt_reset_state(env,env->state,&fpt_host->task,&fpt_host->time,fpt_host->runtime_bank.data(),
        fpt_host->eligible.data(),(int)fpt_host->eligible.size(),fpt_host->table.data(),&fpt_host->curriculum,&fpt_host->game,&fpt_host->practice,&t.device))throw std::runtime_error("FPG timing reset fault");
    if(t.pool)env->pool_high=env->game.stage;
    env->arrive_stage=(int)env->state->ram[0x75f]*4+(int)env->state->ram[0x75c];
    // Pool mode, game.pool_jitter = N > 0: half of the practice starts first play up to N frames of random buttons
    // (each held 4 frames), so starts exist off the reference route's exact line. Undone if Mario leaves normal play.
    // pool_explore = 2 (Go-Explore): the starts drawn by the count weight (pool_count_share) burst for exactly pool_jitter
    // frames; PLR draws and level starts never do.
    // score_patch.py: a level-start run as small Mario (not a halfway restart) counts in the sweep's score, unless the burst below takes it.
    if(t.pool&&t.archive&&env->is_practice&&!fpt_host->backward.enabled&&!env->gen_half&&t.device.pool_start>=0&&env->teacher_group>=t.device.pool_start&&env->teacher_group<t.device.pool_start+32&&env->state->ram[0x756]==0)env->score_run=1;
    const bool go2=fpt_host->pool_explore==2;
    if(t.pool&&env->is_practice&&fpt_host->pool_jitter>0&&(go2?env->loc_on!=0&&env->explore_start:(smb_random(&env->episode.rng)&1)!=0)) {
        env->score_run=0;
        SmbLogic backup=*env->state;int frames=go2?fpt_host->pool_jitter:(int)(smb_random(&env->episode.rng)%(unsigned)fpt_host->pool_jitter),lives=backup.ram[0x75a],a=0;bool ok=true;
        const int skip=fpt_host->game.frame_skip;if(fpt_host->pool_jitter_align)frames-=frames%skip;   // whole decisions only
        const uint8_t* w=fpt_host->bank->worlds.data()+(size_t)env->episode.world*SMB_PRG;
        if(!fpt_host->pool_explore) {
            for(int f=0;f<frames&&ok;f++) {
                if(f%skip==0)a=(int)(smb_random(&env->episode.rng)%64);
                ok=!smb_native_frame(env->state,w,smb_action_buttons(a))&&env->state->ram[0xe]==8&&env->state->ram[0x75a]==lives&&env->state->ram[0xb5]<=1;
            }
        } else {
            // pool_explore: random buttons for `frames` frames (Go-Explore style: kept with probability 0.95 per decision); a pipe or area change is kept, and a burst that
            // ends mid-transition runs on with no input until normal play (at most 600 frames). Undone on a lost life, the
            // death routine, falling off screen or a stage change. Every archive_period decisions in normal play the state is
            // offered to the archive like a policy state (no critic value: only split_rule = 1 uses one).
            const uint8_t* m=env->state->ram;int stage0=m[0x75f]*4+m[0x75c],period=skip*std::max(1,fpt_host->teacher.archive_period),settle=0;
            for(int f=0;ok;f++) {
                bool random=f<frames,normal=m[0xe]==8&&m[0xb5]==1;
                if(!random&&normal)break;
                if(!random&&++settle>600){ok=false;break;}
                // Go-Explore's action repeat: a new random action at a decision with probability 1/20, else the previous one
                // (a held jump or run instead of 64-way noise every 4 frames).
                if(random&&f%skip==0&&(f==0||smb_random(&env->episode.rng)%(unsigned)fpt_host->pool_explore_hold==0))a=(int)(smb_random(&env->episode.rng)%64);
                ok=!smb_native_frame(env->state,w,random?smb_action_buttons(a):0)&&m[0x75a]==lives&&m[0xe]!=11&&m[0xb5]<=1
                    &&m[0x75f]*4+m[0x75c]==stage0&&m[0x770]==1;
                if(ok&&random&&f%period==period-1&&m[0xe]==8&&m[0xb5]==1&&(!fpt_host->teacher.archive_ground||m[0x1d]==0)&&env->archive_state&&!env->archive_pending) {
                    *env->archive_state=*env->state;env->archive_value=std::numeric_limits<float>::quiet_NaN();env->archive_born=fpt_born_now(env);
                    fpt_archive_commit(fpt_host->teacher,env);__atomic_fetch_add(&fpt_host->explore_commits,1,__ATOMIC_RELAXED);
                }
            }
            if(ok&&frames>0) {   // re-anchor the episode's tracking at the new spot (a pipe must not read as a backward exit)
                SmbGameProgress* p=&env->game;int stage=p->stage;*p={};p->stage=stage;p->mode=m[0x770];p->lives=m[0x75a];p->routine=m[0xe];
                smb_game_track_progress(env->state,p,&fpt_host->game);
                env->teacher_x0=fpt_x(m,0);env->teacher_area=((uint32_t)(m[0x75f]*4+m[0x75c])<<16)|(uint32_t)(m[0xe7]+256*m[0xe8]);
            }
        }
        if(!ok)*env->state=backup;
        else if(frames>0){env->archive_ref_wait=0;env->born0+=(uint32_t)frames;}   // jittered: the observation is no longer the stored state
    }
    if(env->loc_on) {   // v2: a start jittered out of its cell's box is not that cell's attempt (no outcome recorded)
        const uint8_t* m=env->state->ram;int x=std::max(0,smb_game_x(m)),y=std::min(SMB_ARCHIVE_HEIGHT-1,std::max(0,fpt_y(m,0)));
        bool out=fpt_archive_area(m)!=env->loc_area||x<env->loc_x0||x>=env->loc_x1||y<env->loc_y0||y>=env->loc_y1;
        if(out&&go2) {   // pool_explore = 2: the attempt belongs to the cell the burst ended in (its outcome and value error)
            std::lock_guard<std::mutex> lock(t.archive_lock);uint64_t key;int level;int64_t i=fpt_archive_locate(t,m,&key,&level);
            size_t gi=i>=0?t.pool_start_first+32+(size_t)i:0;
            if(i>=0&&gi<t.groups.size()&&t.groups[gi].key==t.cells[i]->key&&t.groups[gi].eligible&&t.cells[i]->status==SMB_CELL_ACTIVE&&t.cells[i]->level>=0) {
                const auto& c=*t.cells[i];if((size_t)env->teacher_group<t.moved_from.size())__atomic_fetch_add(&t.moved_from[env->teacher_group],1u,__ATOMIC_RELAXED);
                env->teacher_group=(int)gi;env->loc_area=(uint32_t)(c.key>>32);
                env->loc_x0=c.x0;env->loc_x1=c.x0+(t.group_width>>c.level);env->loc_y0=c.y0;env->loc_y1=c.y0+(SMB_ARCHIVE_HEIGHT>>c.level);out=false;
                __atomic_fetch_add(&fpt_host->explore_moved,1,__ATOMIC_RELAXED);
            }
        }
        if(out){env->loc_on=0;env->teacher_pending=0;}
        else env->loc_q=((x-env->loc_x0)*2>=env->loc_x1-env->loc_x0)|(((y-env->loc_y0)*2>=env->loc_y1-env->loc_y0)<<1);
    }
    if(env->agents[0].observations) {
        float* ob=env->agents[0].observations;auto& tt=fpt_host->teacher;
        env->observation_history.span=tt.obs_velocity?fpt_host->game.frame_skip:0;
        int known=fpt_observe_fast(env->state,fpt_host->bank->worlds.data()+(size_t)env->episode.world*SMB_PRG,
            &env->observation_history,ob,tt.obs_strict);
        if(tt.obs_hide){ob[44]=0;ob[45]=0;}
        if(tt.obs_more){const uint8_t* mm=env->state->ram;ob[34]=mm[0x750]*(1.0f/256);ob[35]=mm[0x6d6]*(1.0f/8);ob[44]=(mm[0x7f8]*100+mm[0x7f9]*10+mm[0x7fa])*(1.0f/400);ob[45]=mm[0x41c]*(1.0f/256);}
        if(tt.obs_velocity){env->obs_calls++;if(known)env->obs_motion++;}
    }
}
// Pool scoring (CPU path): a block of TD errors adds its sum |GAE| (2^-20 units) and its length to the episode's
// group; the refresh turns the deltas into mean |A| per step.
static void fpt_pool_flush(SmbTeacherHost& t,Env* env) {
    if(env->pool_n<=0)return;
    int g=env->teacher_group;double gl=t.pool_gamma*t.pool_lambda;
    double s=t.pool_relative?teacher_gae_rel_sum(env->pool_delta,env->pool_v,env->pool_n,gl,t.pool_eps):teacher_gae_abs_sum(env->pool_delta,env->pool_n,gl);
    __atomic_fetch_add(&t.pool_sum[g],(uint64_t)llround(s*1048576.0),__ATOMIC_RELAXED);
    __atomic_fetch_add(&t.pool_steps[g],(uint64_t)env->pool_n,__ATOMIC_RELAXED);env->pool_n=0;
}
static void fpt_pool_push(SmbTeacherHost& t,Env* env,float d,float v) {
    env->pool_v[env->pool_n]=v;env->pool_delta[env->pool_n++]=d;if(env->pool_n==SMB_POOL_BLOCK)fpt_pool_flush(t,env);
}
// One decision's accounting, before the reset: the value just delivered completes the previous decision's TD error;
// a finished episode adds reward - v and flushes. Without a delivered value (no hook) the block is dropped.
static void fpt_pool_account(Env* env,float reward,int done) {
    auto& t=fpt_host->teacher;
    if(!env->pool_has_value){env->pool_have_prev=0;env->pool_n=0;env->mc_on=0;return;}
    float v=env->pool_value;env->pool_has_value=0;
    if(t.pool_regret) {   // the practice episode's discounted return from its start, and the value there
        if(!env->mc_on||env->mc_episode!=(long long)env->episode.episodes){env->mc_on=1;env->mc_episode=(long long)env->episode.episodes;env->mc_v0=v;env->mc_ret=0;env->mc_disc=1;}
        env->mc_ret+=env->mc_disc*reward;env->mc_disc*=t.pool_gamma;
        if(done) {
            int g=env->teacher_group;float best=(float)(env->mc_ret>0?env->mc_ret:0);uint32_t bits;memcpy(&bits,&best,4);
            uint32_t old=__atomic_load_n(&t.mc_max[g],__ATOMIC_RELAXED);
            while(bits>old&&!__atomic_compare_exchange_n(&t.mc_max[g],&old,bits,true,__ATOMIC_RELAXED,__ATOMIC_RELAXED)){}
            __atomic_fetch_add(&t.mc_sum[g],(uint64_t)llround((double)env->mc_v0*1048576.0),__ATOMIC_RELAXED);
            __atomic_fetch_add(&t.mc_n[g],(uint64_t)1,__ATOMIC_RELAXED);env->mc_on=0;
        }
    }
    if(env->pool_have_prev)fpt_pool_push(t,env,env->pool_prev_reward+(float)t.pool_gamma*v-env->pool_prev_value,env->pool_prev_value);
    if(done){fpt_pool_push(t,env,reward-v,v);fpt_pool_flush(t,env);env->pool_have_prev=0;}
    else{env->pool_prev_value=v;env->pool_prev_reward=reward;env->pool_have_prev=1;}
}
// game.pool_arrive: called when a practice episode has just ended with a clear, before its reset. The episode's own
// state is played on with no input until normal play ($0E = 8, on screen, game mode) has begun in another stage,
// and that state is committed to the archive as a saved state of that stage with age 0; the ground rule and the
// capture period do not apply to it (at the top of a swimming level the player is never on the ground). The loop
// guard is not a setting: the longest way between two levels (a castle's rescue scene, then a pipe entry) is
// about 1,500 frames. 8-4 has no next level.
#define SMB_ARRIVE_GUARD 4000
template<class World> static void fpt_archive_arrive(Env* env,World world) {
    auto& t=fpt_host->teacher;uint8_t* m=env->state->ram;int s0=(int)(env->teacher_area>>16);
    if(s0>=31)return;
    if(t.pool_arrive<1&&(float)(smb_random(&env->episode.rng)>>8)*(1.0f/16777216.0f)>=(float)t.pool_arrive)return;
    for(int k=0;k<SMB_ARRIVE_GUARD;k++) {
        if(smb_native_frame(env->state,world,0))break;
        int s=m[0x75f]*4+m[0x75c];
        if(s>=32||(m[0x770]!=1&&m[0x770]!=2))break;   // a world that does not exist, the title screen, game over
        if(s!=s0&&m[0x770]==1&&m[0x772]==3&&m[0xe]==8&&m[0xb5]==1&&(m[0x7f8]|m[0x7f9]|m[0x7fa])) {   // the first controlled frame
            {
                std::lock_guard<std::mutex> guard(t.archive_lock);
                t.arrivals[(size_t)s*SMB_ARRIVE_RING+(t.arrival_next[s]++%SMB_ARRIVE_RING)]=*env->state;
                if(t.arrival_filled[s]<SMB_ARRIVE_RING)t.arrival_filled[s]++;
            }
            __atomic_fetch_add(&t.archive_arrivals,(uint64_t)1,__ATOMIC_RELAXED);return;
        }
    }
    __atomic_fetch_add(&t.archive_arrival_misses,(uint64_t)1,__ATOMIC_RELAXED);
}
void puf_step(Env* env) {
    float raw=env->agents[0].actions[0];int action=(int)raw;
    if(!(raw>=0&&raw<64)||raw!=(float)action)throw std::runtime_error("invalid FPG timing action");
    auto* world=fpt_host->bank->worlds.data()+(size_t)env->episode.world*SMB_PRG;
    // game.frame_skip: the action is held for up to frame_skip frames (fewer when the episode ends); rewards add up.
    const auto buttons=smb_action_buttons(action);
    float reward=0;int done=0;
    for(int k=0;k<fpt_host->game.frame_skip&&!done;k++) {
        if(smb_native_frame(env->state,world,buttons))throw std::runtime_error("FPG timing simulation fault");
        float r=smb_after_frame(env,env->state,&fpt_host->task,&fpt_host->time,&fpt_host->curriculum,fpt_host->table.data(),&fpt_host->game,&fpt_host->practice,&fpt_host->teacher.device);
        reward=k?reward+r:r;done=env->episode.status!=SMB_EPISODE_ACTIVE;
        if(!done&&fpt_host->teacher.pool_arrive>0&&fpt_host->teacher.archive&&(env->pool_cont||!env->is_practice)) {
            const uint8_t* mm=env->state->ram;int cur_st=(int)mm[0x75f]*4+(int)mm[0x75c];
            if(cur_st!=env->arrive_stage&&cur_st>0&&cur_st<32&&fpt_gen_control(mm)) {
                env->arrive_stage=cur_st;auto& tt=fpt_host->teacher;
                if(tt.pool_arrive>=1||(float)(smb_random(&env->episode.rng)>>8)*(1.0f/16777216.0f)<(float)tt.pool_arrive) {
                    std::lock_guard<std::mutex> guard(tt.archive_lock);
                    tt.arrivals[(size_t)cur_st*SMB_ARRIVE_RING+(tt.arrival_next[cur_st]++%SMB_ARRIVE_RING)]=*env->state;
                    if(tt.arrival_filled[cur_st]<SMB_ARRIVE_RING)tt.arrival_filled[cur_st]++;
                    __atomic_fetch_add(&tt.archive_arrivals,(uint64_t)1,__ATOMIC_RELAXED);
                }
            }
        }
    }
    if(env->bw_on&&env->is_practice) {   // game.backward: early termination against the demonstration, then the outcome
        auto& B=fpt_host->backward;auto& D=B.demos[env->bw_demo];env->bw_return+=reward;env->bw_steps++;
        if(!done&&env->bw_steps>B.early) {
            int i=std::min(D.len,env->bw_start+env->bw_steps-B.early);
            if(env->bw_return<D.ret[i]-D.ret[env->bw_start]-B.deficit){env->episode.status=SMB_EPISODE_TIMEOUT;done=1;__atomic_fetch_add(&B.early_ends,1,__ATOMIC_RELAXED);}
        }
        if(done) {
            __atomic_fetch_add(&D.n[env->bw_start],1u,__ATOMIC_RELAXED);
            if(env->episode.status==SMB_EPISODE_SUCCESS)__atomic_fetch_add(&D.w[env->bw_start],1u,__ATOMIC_RELAXED);
            env->bw_on=0;
        }
    }
    if(fpt_host->teacher.enabled)env->step_calls++;
    if(fpt_host->teacher.pool) {
        if(env->is_practice)env->practice_calls++;
        else {
            if((unsigned)env->game.stage<32)env->pool_high=std::max(env->pool_high,env->game.stage);
            if(done) {
                auto& t=fpt_host->teacher;
                std::lock_guard<std::mutex> lock(t.slot_lock);
                double a=t.normal_games++ ? .002 : 1.;
                bool won=env->episode.status==SMB_EPISODE_SUCCESS;
                for(int st=0;st<32;st++)t.mass[st]+=a*((!won&&env->pool_high==st)-t.mass[st]);
            }
        }
    }
    if(done&&env->game.stage>=32)__atomic_fetch_add(&fpt_host->teacher.glitch_events,(uint64_t)1,__ATOMIC_RELAXED);   // a wrong warp (logged only)
    if(done&&env->score_run) {   // score_patch.py: one more one-life outcome of this level from its start
        auto& tt=fpt_host->teacher;int st=env->practice.stage,won=env->episode.status==SMB_EPISODE_SUCCESS;
        if(st>=0&&st<32){std::lock_guard<std::mutex> sg(tt.score_lock);const double keep=1.0-1.0/SMB_SCORE_WINDOW;
            tt.score_n[st]=tt.score_n[st]*keep+1;tt.score_w[st]=tt.score_w[st]*keep+won;tt.score_runs++;}
    }
    if(fpt_host->teacher.pool&&env->is_practice&&!env->gen_half)fpt_pool_account(env,reward,done);
    if(fpt_host->teacher.archive&&env->is_practice)fpt_archive_step(env,done);
    if(done&&!env->pool_cont&&fpt_host->teacher.pool_arrive>0&&fpt_host->teacher.archive&&env->is_practice&&env->episode.status==SMB_EPISODE_SUCCESS)fpt_archive_arrive(env,world);
    if(done){env->boundary_reached=1;puf_reset(env);}
    else {
        float* ob=env->agents[0].observations;auto& tt=fpt_host->teacher;
        env->observation_history.span=tt.obs_velocity?fpt_host->game.frame_skip:0;
        int known=fpt_observe_fast(env->state,world,&env->observation_history,ob,tt.obs_strict);
        if(tt.obs_hide){ob[44]=0;ob[45]=0;}
        if(tt.obs_more){const uint8_t* mm=env->state->ram;ob[34]=mm[0x750]*(1.0f/256);ob[35]=mm[0x6d6]*(1.0f/8);ob[44]=(mm[0x7f8]*100+mm[0x7f9]*10+mm[0x7fa])*(1.0f/400);ob[45]=mm[0x41c]*(1.0f/256);}
        if(tt.obs_velocity){env->obs_calls++;if(known)env->obs_motion++;}
    }
    env->agents[0].rewards[0]=reward;env->agents[0].terminals[0]=(float)done;
}
void puf_render(Env* env) {
#ifndef SMB_HEADLESS
    smb_render_state(env->state,fpt_host->bank->worlds.data());
#endif
}
void puf_close(Env* env) {
    if(env->state&&fpt_host->teacher.pool) {
        auto& t=fpt_host->teacher;
        std::lock_guard<std::mutex> lock(t.slot_lock);
        smb_pool_release(t,env);
    }
    delete env->archive_state;env->archive_state=nullptr;
    if(env->state){delete env->state;env->state=nullptr;fpt_cpu_envs.erase(std::remove(fpt_cpu_envs.begin(),fpt_cpu_envs.end(),env),fpt_cpu_envs.end());if(!--fpt_references)fpt_host.reset();}
}
// CPU refresh (caller holds teacher.lock): snapshot the atomic counters (wins before attempts before
// selections, so no delta can show more wins than attempts), then fold them while no reset reads the CDF.
// Adaptive cells, at a refresh (archive_lock held, inside the write lock), on the statistics of the previous fold.
// "Clear rate" = the bias-corrected fast EMA of the cell group's outcomes; "attempts" count since the cell was (re)made.
// Merge: a split cell whose existing children with states are all active, each with >= split_attempts attempts and
// all >= .98 or all <= .02, takes their states back (nearest replacement) with fresh statistics; they are retired.
// Split: an active cell below max_level with >= split_attempts attempts and a rate strictly inside (.02, .98) gives
// its states to the children they fall in (children without a state are made only when one arrives). A child left
// from an earlier merge is made active again in its own slot with fresh statistics. Skipped when its new children
// would pass archive_capacity. Fresh statistics: zero counts and EMAs, never selected, unseen.
// Critic rule (archive_split_rule = 1): no attempts and no clear rate. Split: an active cell below max_level whose
// valued states give at least two quadrants (child boxes) with >= value_min valued states each, and whose quadrant
// means differ by >= value_gap. Merge: a split cell whose existing children are not split, with at least two active
// children having >= value_min valued states each, whose means differ by < value_gap / 2. Values move with their
// states. A cell merged in a pass does not split in the same pass (under rule 0 its fresh statistics already stop it).
// Fresh statistics for cell i's group (if it has one yet): zero counts and EMAs, never selected, unseen.
static void fpt_archive_fresh(SmbTeacherHost& t,size_t i) {
    const size_t g=t.pool_start_first+32+i;if(g>=t.groups.size())return;auto& x=t.groups[g];
    x.fast=x.slow=0;x.attempts=x.wins=0;x.deaths=0;x.death_stamp=0;t.pool_score[g]=0;t.pool_seen[g]=0;if(g<t.mc_max.size())__atomic_store_n(&t.mc_max[g],0u,__ATOMIC_RELAXED);if(g<t.learn_n.size())t.learn_n[g]=t.learn_w[g]=0;if(g<t.mix_score.size()){t.mix_score[g]=0;t.mix_seen[g]=0;}
    x.last_selected=t.agent_steps;   // v2: fresh cells compete by score (unseen = median), not by the staleness share
    if(!t.qn.empty())for(int q=0;q<4;q++)t.qn[4*g+q]=t.qw[4*g+q]=0;
    if(g<t.tn.size()){t.tn[g]=t.tw[g]=0;t.covered[g]=0;}
}
// Slot reuse (refresh, write lock and archive_lock held): every slot taken since the last rekey gets its group set
// to the new cell as the append path sets a new group (key, area, section = x0, level = stage) with fresh statistics,
// and the counter mirrors the refresh diffs against (`previous` for selected / attempts / wins / death weights,
// pool_prev_sum / pool_prev_steps) are set to the live counters, so nothing the old cell's episodes added before now
// is credited to the new cell. A slot without a group yet is left to the append path.
static void fpt_archive_rekey(SmbTeacherHost& t) {
    const size_t first=t.pool_start_first+32,s=t.stride;
    for(uint32_t i:t.archive_rekey) {
        t.archive_rekey_flag[i]=0;const size_t g=first+i;if(g>=t.groups.size())continue;
        const auto& cell=*t.cells[i];auto& x=t.groups[g];
        x.key=cell.key;x.area=(uint32_t)(cell.key>>32);x.level=(int32_t)cell.stage;x.section=cell.x0;
        t.area[g]=x.area;t.section[g]=x.section;fpt_archive_fresh(t,i);
        for(size_t b=0;b<4;b++)t.previous[b*s+g]=__atomic_load_n(&t.counters[b*s+g],__ATOMIC_SEQ_CST);
        for(size_t q=0;q<4;q++)for(size_t b=0;b<2;b++)t.quad_prev[4*s*b+4*g+q]=__atomic_load_n(&t.quad[4*s*b+4*g+q],__ATOMIC_SEQ_CST);
        if(!t.thr.empty())for(size_t b=0;b<2;b++)t.thr_prev[b*s+g]=__atomic_load_n(&t.thr[b*s+g],__ATOMIC_SEQ_CST);
        t.pool_prev_sum[g]=__atomic_load_n(&t.pool_sum[g],__ATOMIC_SEQ_CST);t.pool_prev_steps[g]=__atomic_load_n(&t.pool_steps[g],__ATOMIC_SEQ_CST);
        if(g<t.mc_n.size()){t.mc_prev_sum[g]=__atomic_load_n(&t.mc_sum[g],__ATOMIC_SEQ_CST);t.mc_prev_n[g]=__atomic_load_n(&t.mc_n[g],__ATOMIC_SEQ_CST);}
    }
    t.archive_rekey.clear();
}
static void fpt_archive_adapt(SmbTeacherHost& t) {
    const size_t first=t.pool_start_first+32,grouped=t.groups.size()-first,count=t.cells.size();
    auto fresh=[&](size_t i){fpt_archive_fresh(t,i);};
    // Slot reuse: a slot taken in this pass (by a split's child) still has the old cell's group statistics.
    auto pending=[&](size_t i){return t.archive_reuse&&i<t.archive_rekey_flag.size()&&t.archive_rekey_flag[i];};
    auto child=[&](const SmbArchiveCell& p,int q) {   // quadrant q: bit 0 = right half, bit 1 = lower half
        int w=t.group_width>>(p.level+1),h=SMB_ARCHIVE_HEIGHT>>(p.level+1);auto it=t.cell_index.find(
            smb_archive_box_key((uint32_t)(p.key>>32),p.level+1,p.x0+(q&1)*w,p.y0+(q>>1)*h,t.group_width));
        return it==t.cell_index.end()?(int64_t)-1:(int64_t)it->second;
    };
    // Critic rule: the mean of a cell's (or a slot subset's) finite values, if at least value_min of them.
    const bool critic=t.archive_split_rule!=0;const double gap=t.archive_value_gap;
    auto mean_value=[&](const SmbArchiveCell& c,double* mean) {
        int n=0;double s=0;for(uint32_t k=0;k<c.filled;k++)if(std::isfinite(c.value[k])){s+=c.value[k];n++;}
        if(n<t.archive_value_min)return false;*mean=s/n;return true;
    };
    // v3 outcome rule (archive_split_rule = 0): a binary search on where local outcomes differ. Split when two quadrants
    // of a cell's box with >= 30 local attempts each differ at |z| >= 3 (two-proportion z-test); merge when every pair of
    // a split cell's active children (>= 30 attempts each, at least two) agrees at |z| < 1. Replaces the (.02, .98) band,
    // under which nearly every cell split to the finest level (weak4: 98%) and almost none merged.
    auto ztest=[](double n1,double w1,double n2,double w2){double p=(w1+w2)/(n1+n2),v=p*(1-p)*(1/n1+1/n2);return v>0?std::fabs(w1/n1-w2/n2)/std::sqrt(v):0.0;};
    auto local=[&](size_t i,double* n,double* w){*n=*w=0;if(i>=grouped)return;for(int q=0;q<4;q++){*n+=t.qn[4*(first+i)+q];*w+=t.qw[4*(first+i)+q];}};
    auto stage_stuck=[&](uint32_t L){
        if(!t.archive_stuck_attempts||L>=32||t.pool_start_first+L>=t.learn_n.size())return false;
        double m=t.learn_n[t.pool_start_first+L],w=t.learn_w[t.pool_start_first+L];
        return m>=16&&(1.0-w/m)>0.95;
    };
    std::vector<uint8_t> merged(count,0);   // a cell merged in this pass does not split in the same pass
    for(size_t i=0;i<count;i++) {
        SmbArchiveCell& p=*t.cells[i];if(p.status!=SMB_CELL_SPLIT)continue;
        if(!critic&&stage_stuck(p.stage))continue;
        int64_t kids[4];int live=0;bool ok=true;double lo=0,hi=0;
        for(int q=0;q<4&&ok;q++) {
            kids[q]=child(p,q);if(kids[q]<0)continue;const auto& c=*t.cells[kids[q]];
            if(c.status==SMB_CELL_SPLIT)ok=false;
            else if(critic){double m;if(c.status==SMB_CELL_ACTIVE&&mean_value(c,&m)){lo=live?std::min(lo,m):m;hi=live?std::max(hi,m):m;live++;}}
            else if(c.status==SMB_CELL_ACTIVE&&c.filled){double cn,cw;local((size_t)kids[q],&cn,&cw);if(cn<30)ok=false;else live++;}
        }
        if(critic){if(!ok||live<2||!(hi-lo<gap/2))continue;}
        else {
            if(!ok||live<2)continue;
            for(int a=0;a<4&&ok;a++)for(int b=a+1;b<4&&ok;b++) {
                if(kids[a]<0||kids[b]<0)continue;const auto &A=*t.cells[kids[a]],&B=*t.cells[kids[b]];
                if(A.status!=SMB_CELL_ACTIVE||!A.filled||B.status!=SMB_CELL_ACTIVE||!B.filled)continue;
                double na,wa,nb,wb;local((size_t)kids[a],&na,&wa);local((size_t)kids[b],&nb,&wb);if(ztest(na,wa,nb,wb)>=1)ok=false;
            }
            if(!ok)continue;
        }
        for(int q=0;q<4;q++)if(kids[q]>=0) {
            auto& c=*t.cells[kids[q]];for(uint32_t k=0;k<c.filled;k++)fpt_archive_put(&p,c.state[k],c.value[k],c.born[k],t.archive_young,t.group_width,t.archive_keep_value);
            if(t.archive_reuse&&c.status!=SMB_CELL_MERGED)t.archive_free.push_back((uint32_t)kids[q]);   // slot reuse: retired = free
            c.filled=0;c.status=SMB_CELL_MERGED;
        }
        p.status=SMB_CELL_ACTIVE;fresh(i);t.archive_merges++;merged[i]=1;
    }
    for(size_t i=0;i<count;i++) {
        SmbArchiveCell& p=*t.cells[i];double fast,split_gap=0;
        if(p.status!=SMB_CELL_ACTIVE||!p.filled||p.level>=t.archive_max_level||merged[i]||pending(i))continue;
        bool stuck_split=false;
        if(!critic) {
            if(i>=grouped)continue;const double* qn=&t.qn[4*(first+i)];const double* qw=&t.qw[4*(first+i)];bool differ=false;
            for(int a=0;a<4&&!differ;a++)for(int b=a+1;b<4&&!differ;b++)differ=qn[a]>=30&&qn[b]>=30&&ztest(qn[a],qw[a],qn[b],qw[b])>=3;
            if(!differ) {
                double tot_n=qn[0]+qn[1]+qn[2]+qn[3];
                if(stage_stuck(p.stage)&&tot_n>=t.archive_stuck_attempts&&p.filled>=2)stuck_split=true;
                else continue;
            }
            (void)fast;
        }
        uint64_t keys[SMB_ARCHIVE_RING];int xs[SMB_ARCHIVE_RING],ys[SMB_ARCHIVE_RING];std::set<uint64_t> missing;
        for(uint32_t k=0;k<p.filled;k++) {
            fpt_archive_xy(p.state[k].ram,&xs[k],&ys[k]);keys[k]=smb_archive_box_key((uint32_t)(p.key>>32),p.level+1,xs[k],ys[k],t.group_width);
            if(!t.cell_index.count(keys[k]))missing.insert(keys[k]);
        }
        if(stuck_split) {
            bool multi_q=false;
            for(uint32_t k=1;k<p.filled;k++)if(keys[k]!=keys[0]){multi_q=true;break;}
            if(!multi_q)continue;
        }
        if(critic) {
            // Quadrant means of the valued states (the quadrant = the child box key); a quadrant counts with >= value_min.
            uint64_t qk[SMB_ARCHIVE_RING];int qn[SMB_ARCHIVE_RING]={};double qs[SMB_ARCHIVE_RING]={};int nq=0;
            for(uint32_t k=0;k<p.filled;k++) {
                if(!std::isfinite(p.value[k]))continue;
                int q=0;while(q<nq&&qk[q]!=keys[k])q++;
                if(q==nq)qk[nq++]=keys[k];
                qn[q]++;qs[q]+=p.value[k];
            }
            int counted=0;double lo=0,hi=0;
            for(int q=0;q<nq;q++)if(qn[q]>=t.archive_value_min) {
                double m=qs[q]/qn[q];lo=counted?std::min(lo,m):m;hi=counted?std::max(hi,m):m;counted++;
            }
            if(counted<2||!(hi-lo>=gap))continue;
            split_gap=hi-lo;
        }
        // Slot reuse: missing children take free slots first, except the free slots of this cell's own (merged) children,
        // which are made active again below; only the rest are appended and count against archive_capacity.
        size_t free=0;
        if(t.archive_reuse){free=t.archive_free.size();for(int q=0;q<4;q++){int64_t c=child(p,q);if(c>=0&&t.cells[c]->status==SMB_CELL_MERGED&&free)free--;}}
        if(t.cells.size()+(missing.size()>free?missing.size()-free:0)>t.archive_capacity)continue;
        for(int q=0;q<4;q++){int64_t c=child(p,q);if(c>=0){
            if(t.archive_reuse&&t.cells[c]->status==SMB_CELL_MERGED){auto f=std::find(t.archive_free.begin(),t.archive_free.end(),(uint32_t)c);if(f!=t.archive_free.end())t.archive_free.erase(f);}
            t.cells[c]->status=SMB_CELL_ACTIVE;t.cells[c]->filled=0;fresh((size_t)c);}}
        for(uint32_t k=0;k<p.filled;k++) {
            auto it=t.cell_index.find(keys[k]);
            SmbArchiveCell* c=it!=t.cell_index.end()?t.cells[it->second].get():fpt_archive_new(t,keys[k],p.stage,p.level+1,xs[k],ys[k]);
            fpt_archive_put(c,p.state[k],p.value[k],p.born[k],t.archive_young,t.group_width,t.archive_keep_value);
        }
        p.filled=0;p.status=SMB_CELL_SPLIT;t.archive_splits++;if(stuck_split)t.archive_stuck_splits++;
        if(critic){t.archive_split_gap_sum+=split_gap;t.archive_split_gap_n++;}
    }
}
// Archive mode (inside the refresh's write lock): one group per cell created since the last refresh, unseen and
// eligible (unless pool_stage excludes its stage), with an empty runtime_bank range; the vectors were reserved at setup.
// Adaptive: splits and merges first; a cell group's area is key >> 32 and its section x0; every cell group is eligible
// only while its cell is active with a state.
static void fpt_archive_grow(SmbTeacherHost& t) {
    std::lock_guard<std::mutex> guard(t.archive_lock);size_t first=t.pool_start_first+32;
    // Slot reuse: slots taken by commits since the last refresh are rekeyed before the splits and merges read their
    // groups' statistics, and slots taken by this pass's splits right after it.
    if(t.archive_reuse)fpt_archive_rekey(t);
    if(t.archive_adaptive)fpt_archive_adapt(t);
    if(t.archive_reuse)fpt_archive_rekey(t);
    for(size_t i=t.groups.size()-first;i<t.cells.size();i++) {
        const auto& cell=*t.cells[i];TeacherGroup g;g.key=cell.key;g.area=(uint32_t)(cell.key>>16);g.level=(int32_t)cell.stage;
        g.section=(int32_t)(cell.key&0xffff);g.eligible=t.pool_stages?(g.level>=0&&g.level<32&&((t.pool_stages>>g.level)&1u)):(t.pool_stage<0||g.level==t.pool_stage);
        if(t.archive_adaptive){g.area=(uint32_t)(cell.key>>32);g.section=cell.x0;}
        g.last_selected=t.agent_steps;   // v2: see fpt_archive_fresh
        t.groups.push_back(g);t.area.push_back(g.area);t.section.push_back(g.section);t.offsets.push_back(t.offsets.back());
        t.pool_score.push_back(0);t.pool_seen.push_back(0);t.learn_n.push_back(0);t.learn_w.push_back(0);t.mix_score.push_back(0);t.mix_seen.push_back(0);
    }
    if(t.archive_adaptive)for(size_t i=0;i<t.cells.size();i++) {
        auto& g=t.groups[first+i];g.eligible=(t.pool_stages?(g.level>=0&&g.level<32&&((t.pool_stages>>g.level)&1u)):(t.pool_stage<0||g.level==t.pool_stage))&&t.cells[i]->status==SMB_CELL_ACTIVE&&t.cells[i]->filled>0;
    }
    size_t n=t.groups.size();t.dense.resize(n,0);t.dense_frame.resize(n,0);t.dense_next.resize(n,-1);t.dense_segment.resize(n,-1);
    t.next.resize(n,-1);t.on_route.resize(n,0);
    auto& v=t.device;v.groups=(int)n;v.offsets=t.offsets.data();v.area=t.area.data();v.section=t.section.data();
}
// game.backward: move each demonstration's start (Salimans and Chen's rule; see FpgTimeHost::Backward).
static void fpt_backward_update(uint64_t agent_steps) {
    auto& B=fpt_host->backward;if(!B.enabled||agent_steps-B.last_update<B.period*std::max<size_t>(1,fpt_cpu_envs.size()))return;
    B.last_update=agent_steps;B.updates++;
    for(auto& D:B.demos) {
        double run=0;int found=-1;
        for(int i=0;i<D.len;i++) {
            uint32_t n=__atomic_exchange_n(&D.n[i],0u,__ATOMIC_RELAXED),w=__atomic_exchange_n(&D.w[i],0u,__ATOMIC_RELAXED);
            if(n)run+=(double)w/n;
            if(found<0&&run/B.window>=B.success)found=i;
        }
        int top=found>=0?found:std::min(D.max_start+B.forward,D.len-1);
        __atomic_store_n(&D.max_start,top,__ATOMIC_RELAXED);
    }
    if(B.updates%16==1) {
        int at0=0;double frac=0;for(auto& D:B.demos){at0+=D.max_start==0;frac+=(double)D.max_start/D.len;}
        fprintf(stderr,"[mario_sim/backward] update %llu steps %llu: %d of %zu demonstrations start at the level start; mean start %.3f of the way in\n",
            (unsigned long long)B.updates,(unsigned long long)agent_steps,at0,B.demos.size(),frac/B.demos.size());
    }
}
static void fpt_teacher_cpu_refresh(SmbTeacherHost& t) {
    fpt_backward_update(t.agent_steps);
    // Archive mode: new cells become groups first, under the write lock (resets read the group count and the CDF).
    std::unique_lock<std::shared_mutex> write(t.cpu_cdf,std::defer_lock);if(t.archive){write.lock();fpt_archive_grow(t);}
    size_t n=t.groups.size(),s=t.stride?t.stride:n;std::vector<uint32_t> now(4*s+SMB_TEACHER_EVENTS);const uint32_t* c=t.counters.data();
    for(size_t k=0;k<n;k++)now[2*s+k]=__atomic_load_n(c+2*s+k,__ATOMIC_SEQ_CST);
    for(size_t k=0;k<n;k++)now[s+k]=__atomic_load_n(c+s+k,__ATOMIC_SEQ_CST);
    for(size_t k=0;k<n;k++)now[k]=__atomic_load_n(c+k,__ATOMIC_SEQ_CST);
    for(size_t k=0;k<n;k++)now[3*s+k]=__atomic_load_n(c+3*s+k,__ATOMIC_SEQ_CST);
    for(size_t k=4*s;k<4*s+SMB_TEACHER_EVENTS;k++)now[k]=__atomic_load_n(c+k,__ATOMIC_SEQ_CST);
    if(!t.quad.empty())for(size_t k=0;k<4*n;k++) {   // v3 quadrant outcomes since the last refresh, halved past ARCHIVE_QHALF
        uint32_t a=__atomic_load_n(&t.quad[k],__ATOMIC_SEQ_CST),w=__atomic_load_n(&t.quad[4*s+k],__ATOMIC_SEQ_CST);
        t.qn[k]+=a-t.quad_prev[k];t.qw[k]+=w-t.quad_prev[4*s+k];t.quad_prev[k]=a;t.quad_prev[4*s+k]=w;
        if(t.qn[k]>=1024){t.qn[k]*=.5;t.qw[k]*=.5;}
    }
    if(t.pool_cover&&!t.thr.empty())for(size_t g=0;g<n;g++) {   // through outcomes since the last refresh
        uint32_t a=__atomic_load_n(&t.thr[g],__ATOMIC_SEQ_CST),w=__atomic_load_n(&t.thr[s+g],__ATOMIC_SEQ_CST);
        t.tn[g]+=a-t.thr_prev[g];t.tw[g]+=w-t.thr_prev[s+g];t.thr_prev[g]=a;t.thr_prev[s+g]=w;
        if(t.tn[g]>=1024){t.tn[g]*=.5;t.tw[g]*=.5;}
        t.covered[g]=t.tn[g]>=t.pool_cover_min&&t.tw[g]>=t.pool_cover_rate*t.tn[g];
    }
    // Pool mode: each group's score is the mean |A| per step since the last refresh; a group without new steps keeps it.
    if(t.pool)for(size_t g=0;g<n;g++) {
        uint64_t steps=__atomic_load_n(&t.pool_steps[g],__ATOMIC_SEQ_CST),sum=__atomic_load_n(&t.pool_sum[g],__ATOMIC_SEQ_CST);
        if(t.pool_learn||t.pool_mix>0||t.pool_blocks>=3) {   // v4: learnability of the recent outcomes; fewer than 30 = unseen (ranks at the median)
            t.learn_n[g]+=(double)(now[s+g]-t.previous[s+g]);t.learn_w[g]+=(double)(now[2*s+g]-t.previous[2*s+g]);
            if(t.learn_n[g]>=1024){t.learn_n[g]*=.5;t.learn_w[g]*=.5;}
            double p=t.learn_n[g]>=30?t.learn_w[g]/t.learn_n[g]:0;bool ok=t.learn_n[g]>=30;
            if(t.pool_learn){if(ok)t.pool_score[g]=p*(1-p);t.pool_seen[g]=ok;}
            else if(t.pool_mix>0){if(ok)t.mix_score[g]=p*(1-p);t.mix_seen[g]=ok;}
        }
        if(!t.pool_learn&&t.pool_regret) {   // regret: the best return seen from the group minus the mean value at its recent starts
            uint64_t mn=__atomic_load_n(&t.mc_n[g],__ATOMIC_SEQ_CST),ms=__atomic_load_n(&t.mc_sum[g],__ATOMIC_SEQ_CST);
            if(mn>t.mc_prev_n[g]) {
                double v0=((double)(int64_t)(ms-t.mc_prev_sum[g])/1048576.0)/(double)(mn-t.mc_prev_n[g]);
                uint32_t bits=__atomic_load_n(&t.mc_max[g],__ATOMIC_RELAXED);float best;memcpy(&best,&bits,4);
                if(t.pool_regret==2){double v=std::min((double)best,std::max(0.0,v0));t.pool_score[g]=((double)best-v)/((double)best+t.pool_eps);}
                else t.pool_score[g]=std::max(0.0,(double)best-v0);
                t.pool_seen[g]=1;
            }
            t.mc_prev_n[g]=mn;t.mc_prev_sum[g]=ms;
        } else
        if(!t.pool_learn&&steps>t.pool_prev_steps[g]){t.pool_score[g]=((double)(sum-t.pool_prev_sum[g])/1048576.0)/(double)(steps-t.pool_prev_steps[g]);t.pool_seen[g]=1;}
        // Go-Explore draws: a cell picked since the last refresh whose starts all moved to other cells (the burst left its
        // box) got no steps; its old score would stand and keep it drawn, so it ranks as unseen (the median) until re-scored.
        else if(!t.pool_learn&&t.pool_count_share>0&&g<t.moved_from.size()) {
            uint32_t mv=__atomic_load_n(&t.moved_from[g],__ATOMIC_RELAXED);if(mv!=t.moved_prev[g])t.pool_seen[g]=0;
        }
        if(g<t.moved_prev.size())t.moved_prev[g]=__atomic_load_n(&t.moved_from[g],__ATOMIC_RELAXED);
        // For inspection only: the score rides in the sidecar's unused failure-mass field (never read back in pool mode).
        if(t.pool_seen[g])t.groups[g].deaths=t.pool_score[g];
        t.pool_prev_steps[g]=steps;t.pool_prev_sum[g]=sum;
    }
    if(!write.owns_lock())write.lock();
    smb_teacher_fold(t,now.data(),t.agent_steps);if(t.archive)t.device.cdf=t.cdf.data();
    // Adaptive: teacher_cdf sets the last entry to 1, so a retired (empty) cell group at the end could be drawn by float
    // rounding; every entry from the last group with probability > 0 on is 1, so only that group can take the rest.
    if(t.archive_adaptive){size_t k=t.groups.size();while(k>0&&!(t.groups[k-1].prob>0))k--;if(k)std::fill(t.cdf.begin()+(k-1),t.cdf.end(),1.0f);}
    if(t.pool_count_share>0) {   // Go-Explore draws: 1 / sqrt(seen + 1) over the eligible cells; empty until one exists
        for(auto& draw:t.explore)draw.clear();
        size_t first=t.pool_start_first+32;
        for(size_t g=first;g<n;g++)if(t.groups[g].eligible&&g-first<t.cell_seen.size())
            t.explore[t.groups[g].level].add(g,1/std::sqrt(
                (double)__atomic_load_n(&t.cell_seen[g-first],__ATOMIC_RELAXED)+1));
    }
}
// Forced refresh (tests, resume).
static void fpt_teacher_refresh_now() {
    if(!fpt_host||!fpt_host->teacher.enabled)return;
    std::lock_guard<std::mutex> guard(fpt_host->teacher.lock);fpt_teacher_cpu_refresh(fpt_host->teacher);
}
// Cadence: every practice_refresh_steps puf_step calls per CPU env, checked after each stepped buffer.
static void fpt_cpu_post_step(Env* envs,int count) {
    if(!fpt_host||!fpt_host->teacher.enabled)return;
    auto& t=fpt_host->teacher;uint64_t calls=__atomic_exchange_n(&t.cpu_calls,(uint64_t)0,__ATOMIC_RELAXED);
    uint64_t practice=0;
    uint64_t oc=0,om=0;
    for(int i=0;i<count;i++) {
        calls+=envs[i].step_calls;envs[i].step_calls=0;
        practice+=envs[i].practice_calls;envs[i].practice_calls=0;
        oc+=envs[i].obs_calls;envs[i].obs_calls=0;
        om+=envs[i].obs_motion;envs[i].obs_motion=0;
    }
    if(oc)__atomic_fetch_add(&t.obs_calls,oc,__ATOMIC_RELAXED);
    if(om)__atomic_fetch_add(&t.obs_motion,om,__ATOMIC_RELAXED);
    std::lock_guard<std::mutex> guard(t.lock);t.agent_steps+=calls;t.since_refresh+=calls;t.practice_steps+=practice;
    if(t.since_refresh>=(uint64_t)t.refresh_steps*std::max<size_t>(1,fpt_cpu_envs.size())){t.since_refresh=0;fpt_teacher_cpu_refresh(t);}
}
// Pool archive sidecar: the cells are copied under the archive lock and written without it.
static void fpt_archive_save(const char* checkpoint) {
    auto& t=fpt_host->teacher;std::vector<uint8_t> payload;uint32_t cells;
    uint32_t version=t.archive_adaptive?(t.archive_split_rule?3:2):1;
    {std::lock_guard<std::mutex> guard(t.archive_lock);cells=(uint32_t)t.cells.size();payload=smb_archive_payload(t.cells,version);}
    smb_write_archive(checkpoint,cells,payload,version);
}
// Restore the archive before the teacher statistics, so the cells' groups exist when those are matched by key. A
// saved cell whose key exists replaces its contents; a new one is appended (dropped at the cap); then a refresh.
// Adaptive: version 2 with the cells' boxes and status (the refresh sets every cell group's eligibility from them).
static void fpt_archive_load(const char* checkpoint) {
    auto& t=fpt_host->teacher;
    auto loaded=smb_read_archive(checkpoint,t.archive_capacity,t.archive_adaptive?t.group_width:0,t.archive_max_level);if(loaded.empty())return;
    size_t cells=loaded.size(),states=0;
    {
        std::lock_guard<std::mutex> guard(t.archive_lock);
        for(auto& c:loaded) {
            for(int k=0;k<SMB_ARCHIVE_RING;k++)c->born[k]=0x3fffffffu;   // not saved: older than any new arrival
            states+=c->filled;auto it=t.cell_index.find(c->key);
            if(it!=t.cell_index.end()) {
                // Replacing a live cell's slots: every generation moves past both the old and the loaded one, so a pending
                // value refresh of the old contents cannot land on the loaded states.
                SmbArchiveCell& old=*t.cells[it->second];uint32_t gens[SMB_ARCHIVE_RING];
                for(int k=0;k<SMB_ARCHIVE_RING;k++)gens[k]=std::max(old.gen[k],c->gen[k])+1;
                old=*c;memcpy(old.gen,gens,sizeof(gens));continue;
            }
            if(t.cells.size()>=t.archive_capacity){t.archive_dropped++;continue;}
            t.cell_index[c->key]=(uint32_t)t.cells.size();t.cells.push_back(std::move(c));
        }
        // Slot reuse: the free list is every merged cell (saved with its status), oldest slot at the bottom.
        if(t.archive_reuse){t.archive_free.clear();for(size_t i=0;i<t.cells.size();i++)if(t.cells[i]->status==SMB_CELL_MERGED)t.archive_free.push_back((uint32_t)i);}
    }
    {std::lock_guard<std::mutex> guard(t.lock);fpt_teacher_cpu_refresh(t);}
    fprintf(stderr,"[mario_sim/pool] restored archive: %zu cells, %zu states\n",cells,states);
}
static void fpt_cpu_save(const char* checkpoint,Ini*) {
    if(!fpt_host)return;
    std::vector<FptCurriculumProgress> progress;for(auto* env:fpt_cpu_envs)if(env->is_fpg)progress.push_back(env->curriculum);
    fpt_write_progress(checkpoint,fpt_host->bank->header.payload_hash,fpt_host->curriculum,progress);
    if(fpt_host->teacher.enabled&&fpt_host->teacher.archive_reuse) {
        // Slot reuse: groups and cells are copied under both locks (one instant), and a slot taken since the last
        // refresh is saved as its new cell's group with fresh statistics (what the next refresh would make it), so the
        // old cell's statistics are never matched to the new key on a restore.
        auto& t=fpt_host->teacher;std::vector<TeacherGroup> groups;std::vector<uint8_t> payload;uint32_t cells;
        uint32_t version=t.archive_split_rule?3:2;
        {
            std::lock_guard<std::mutex> guard(t.lock);std::lock_guard<std::mutex> cells_guard(t.archive_lock);groups=t.groups;
            const size_t first=t.pool_start_first+32;
            for(uint32_t i:t.archive_rekey)if(first+i<groups.size()) {
                const auto& cell=*t.cells[i];auto& x=groups[first+i];
                x.key=cell.key;x.area=(uint32_t)(cell.key>>32);x.level=(int32_t)cell.stage;x.section=cell.x0;
                x.fast=x.slow=0;x.attempts=x.wins=0;x.deaths=0;x.death_stamp=x.last_selected=0;
            }
            cells=(uint32_t)t.cells.size();payload=smb_archive_payload(t.cells,version);
        }
        smb_write_teacher(checkpoint,fpt_host->practice_bank_hash,groups);smb_write_archive(checkpoint,cells,payload,version);
        return;
    }
    if(fpt_host->teacher.enabled) {
        std::vector<TeacherGroup> groups;{std::lock_guard<std::mutex> guard(fpt_host->teacher.lock);groups=fpt_host->teacher.groups;}
        smb_write_teacher(checkpoint,fpt_host->practice_bank_hash,groups);
        if(fpt_host->teacher.archive)fpt_archive_save(checkpoint);
        return;
    }
    std::vector<SmbPracticeProgress> practice;for(auto* env:fpt_cpu_envs)if(env->is_practice)practice.push_back(env->practice);
    smb_write_practice(checkpoint,fpt_host->practice_bank_hash,practice);
}
static void fpt_cpu_load(const char* checkpoint,Ini* ini) {
    if(!fpt_host)return;
    if(fpt_host->curriculum.enabled&&fpt_integer(smb_curriculum_options(ini),"curriculum_resume",1,0,1)) {
    auto saved=fpt_read_progress(checkpoint);fpt_check_resume(saved,fpt_host->bank->header.payload_hash);
    if(!saved.progress.empty()) {
    size_t actor=0;for(auto* env:fpt_cpu_envs)if(env->is_fpg){env->curriculum=fpt_restore_progress(saved,actor++,fpt_host->curriculum);puf_reset(env);}
    }}
    if(fpt_host->teacher.enabled&&fpt_integer(&smb_game_options,"practice_resume",1,0,1)) {
        if(fpt_host->teacher.archive)fpt_archive_load(checkpoint);
        auto saved=smb_read_teacher(checkpoint,fpt_host->practice_bank_hash,fpt_host->teacher.archive_max_cells);
        if(!saved.empty()) {
            std::lock_guard<std::mutex> guard(fpt_host->teacher.lock);size_t matched=smb_teacher_restore(fpt_host->teacher,saved);
            fpt_teacher_cpu_refresh(fpt_host->teacher);
            fprintf(stderr,"[mario_sim/practice] restored teacher statistics for %zu of %zu groups\n",matched,fpt_host->teacher.groups.size());
        }
    } else if(fpt_host->practice.fraction>0&&fpt_integer(&smb_game_options,"practice_resume",1,0,1)) {
        auto saved=smb_read_practice(checkpoint,fpt_host->practice_bank_hash);
        if(!saved.empty()){size_t actor=0;for(auto* env:fpt_cpu_envs)if(env->is_practice){env->practice=saved[actor++%saved.size()];puf_reset(env);}}
    }
}
#define PUF_CHECKPOINT_HOOK(checkpoint,ini) fpt_cpu_save(checkpoint,ini)
#define PUF_LOAD_HOOK(checkpoint,ini) fpt_cpu_load(checkpoint,ini)
#define PUF_CPU_POST_STEP(envs,count) fpt_cpu_post_step(envs,count)
// Pool mode: the trainer's value prediction for each env's observation of this step (src/pufferl.cu, before puf_step).
// Archive: a pending candidate snapshot takes this value (it is the value of the snapshot's own observation). Critic
// split rule: an env that reset from a cell slot refreshes that slot's value, under one archive lock for the whole call,
// if the cell is still active and the slot's generation is unchanged (no state written there since the reset).
static void fpt_cpu_step_values(Env* envs,int count,const float* values,const float* rewards) {
    if(!fpt_host||!fpt_host->teacher.pool)return;
    auto& t=fpt_host->teacher;bool refresh=false;
    for(int i=0;i<count;i++) {
        Env* e=&envs[i];float v=values[e->agents[0].rewards-rewards];e->pool_value=v;e->pool_has_value=1;
        if(e->archive_value_wait){e->archive_value=v;e->archive_value_wait=0;}
        refresh|=e->archive_ref_wait!=0;
    }
    if(!refresh||!t.archive_split_rule)return;
    std::lock_guard<std::mutex> guard(t.archive_lock);
    for(int i=0;i<count;i++) {
        Env* e=&envs[i];if(!e->archive_ref_wait)continue;e->archive_ref_wait=0;
        if(e->archive_ref_cell>=t.cells.size())continue;
        SmbArchiveCell& c=*t.cells[e->archive_ref_cell];uint32_t k=e->archive_ref_slot;
        if(c.status!=SMB_CELL_ACTIVE||k>=c.filled||c.gen[k]!=e->archive_ref_gen)continue;
        c.value[k]=values[e->agents[0].rewards-rewards];t.archive_value_refreshes++;
    }
}
#define PUF_CPU_STEP_VALUES(envs,count,values,rewards) fpt_cpu_step_values(envs,count,values,rewards)
#endif

#include "training_config.h"
