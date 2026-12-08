#pragma once
#include "practice.h"
#include "table.h"
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <vector>

struct SmbPracticeSavedHeader {
    uint32_t magic,version,count,progress_size;
    uint64_t bank_hash,checkpoint_hash,payload_hash;
};
static void smb_write_practice(const char* checkpoint,uint64_t bank_hash,const std::vector<SmbPracticeProgress>& progress) {
    if(progress.empty())return;
    SmbPracticeSavedHeader h={0x50524331,1,(uint32_t)progress.size(),sizeof(SmbPracticeProgress),bank_hash,
        fpg_time_file_hash(checkpoint),smb_bank_hash(1469598103934665603ull,progress.data(),progress.size()*sizeof(progress[0]))};
    std::string path=std::string(checkpoint)+".practice";
    std::ofstream out(path+".tmp",std::ios::binary);out.write((const char*)&h,sizeof(h));
    out.write((const char*)progress.data(),progress.size()*sizeof(progress[0]));out.close();
    if(!out)throw std::runtime_error("cannot save practice curriculum");std::filesystem::rename(path+".tmp",path);
}
static std::vector<SmbPracticeProgress> smb_read_practice(const char* checkpoint,uint64_t bank_hash) {
    std::string path=std::string(checkpoint)+".practice";if(!std::filesystem::exists(path))return {};
    std::ifstream in(path,std::ios::binary);SmbPracticeSavedHeader h={};
    if(!in.read((char*)&h,sizeof(h))||h.magic!=0x50524331||h.version!=1||!h.count||h.count>1000000
        ||h.progress_size!=sizeof(SmbPracticeProgress)||h.bank_hash!=bank_hash||h.checkpoint_hash!=fpg_time_file_hash(checkpoint))
        throw std::runtime_error("invalid or mismatched practice checkpoint");
    std::vector<SmbPracticeProgress> progress(h.count);
    if(!in.read((char*)progress.data(),progress.size()*sizeof(progress[0]))||in.peek()!=EOF
        ||h.payload_hash!=smb_bank_hash(1469598103934665603ull,progress.data(),progress.size()*sizeof(progress[0])))
        throw std::runtime_error("corrupt practice checkpoint");
    for(const auto& p:progress) {
        if(p.stage<0||p.stage>=32||p.sampled<0||p.sampled>=SMB_PRACTICE_BANDS)
            throw std::runtime_error("invalid practice stage");
        for(int s=0;s<32;s++)if(p.level[s]>=SMB_PRACTICE_BANDS||p.attempts[s]>=8||p.wins[s]>p.attempts[s]||p.bad_windows[s]>=2)
            throw std::runtime_error("invalid practice mastery counters");
    }
    return progress;
}
// Curriculum teacher sidecar (practice_teacher = 1), written instead of `.practice`: header plus the raw
// group array. Like `.practice`, loading requires the same practice bank and checkpoint; groups match by key.
struct SmbTeacherSavedHeader {
    uint32_t magic,version,count,group_size;
    uint64_t bank_hash,checkpoint_hash,payload_hash;
};
static void smb_write_teacher(const char* checkpoint,uint64_t bank_hash,const std::vector<TeacherGroup>& groups) {
    if(groups.empty())return;
    SmbTeacherSavedHeader h={0x54434831,1,(uint32_t)groups.size(),sizeof(TeacherGroup),bank_hash,
        fpg_time_file_hash(checkpoint),smb_bank_hash(1469598103934665603ull,groups.data(),groups.size()*sizeof(groups[0]))};
    std::string path=std::string(checkpoint)+".teacher";
    std::ofstream out(path+".tmp",std::ios::binary);out.write((const char*)&h,sizeof(h));
    out.write((const char*)groups.data(),groups.size()*sizeof(groups[0]));out.close();
    if(!out)throw std::runtime_error("cannot save practice teacher");std::filesystem::rename(path+".tmp",path);
}
enum {SMB_ARCHIVE_RING=8,SMB_ARCHIVE_GROUPS=16384,SMB_ARCHIVE_HEIGHT=256};
// max_groups: the teacher's group cap (game.pool_archive_max_cells in archive mode; SMB_ARCHIVE_GROUPS by default).
static std::vector<TeacherGroup> smb_read_teacher(const char* checkpoint,uint64_t bank_hash,size_t max_groups=SMB_ARCHIVE_GROUPS) {
    std::string path=std::string(checkpoint)+".teacher";if(!std::filesystem::exists(path))return {};
    std::ifstream in(path,std::ios::binary);SmbTeacherSavedHeader h={};
    if(!in.read((char*)&h,sizeof(h))||h.magic!=0x54434831||h.version!=1||!h.count||h.count>max_groups
        ||h.group_size!=sizeof(TeacherGroup)||h.bank_hash!=bank_hash||h.checkpoint_hash!=fpg_time_file_hash(checkpoint))
        throw std::runtime_error("invalid or mismatched practice teacher checkpoint");
    std::vector<TeacherGroup> groups(h.count);
    if(!in.read((char*)groups.data(),groups.size()*sizeof(groups[0]))||in.peek()!=EOF
        ||h.payload_hash!=smb_bank_hash(1469598103934665603ull,groups.data(),groups.size()*sizeof(groups[0])))
        throw std::runtime_error("corrupt practice teacher checkpoint");
    for(const auto& g:groups)
        if(!std::isfinite(g.fast)||!std::isfinite(g.slow)||!std::isfinite(g.deaths)||g.deaths<0||g.wins>g.attempts)
            throw std::runtime_error("invalid practice teacher statistics");
    return groups;
}
// Pool archive (game.pool_archive = 1): start states from the policy's own episodes. A cell has a section group's key
// ((stage<<16 | area data pointer)<<16 | max(0, x) / group_width) and a ring of up to SMB_ARCHIVE_RING snapshots (the
// first `filled` slots; a full ring overwrites a random slot). At most game.pool_archive_max_cells teacher groups in all
// (default SMB_ARCHIVE_GROUPS).
// Adaptive cells (pool_archive_adaptive = 1): a cell is the box x0 <= x < x0 + (W0 >> level), y0 <= y < y0 +
// (SMB_ARCHIVE_HEIGHT >> level) of one area (W0 = practice_group_width), keyed by smb_archive_box_key; status says
// whether it takes states (active), was split into its four children (split) or was merged back into its parent.
// value[k]: the critic's value of slot k's state (NaN = none yet; used by pool_archive_split_rule = 1); gen[k]: a write
// counter of slot k, bumped whenever a state is written into it (a pending value refresh checks it is unchanged).
enum {SMB_CELL_ACTIVE=0,SMB_CELL_SPLIT=1,SMB_CELL_MERGED=2};
struct SmbArchiveCell {uint64_t key;uint32_t stage,filled;SmbLogic state[SMB_ARCHIVE_RING];int32_t x0,y0,level,status;
    float value[SMB_ARCHIVE_RING];uint32_t gen[SMB_ARCHIVE_RING];
    // born[k] (2026-11-30): frames of play from the level's real start to slot k's state, summed over the chain of
    // practice starts that led to it. Kept in memory only (not in the archive file).
    uint32_t born[SMB_ARCHIVE_RING];};
// A new (empty) cell: no values, generations 0.
static inline void smb_archive_cell_clear_values(SmbArchiveCell* c) {
    for(int k=0;k<SMB_ARCHIVE_RING;k++){c->value[k]=std::numeric_limits<float>::quiet_NaN();c->gen[k]=0;c->born[k]=0;}
}
// Adaptive key of the level-`level` box holding (x, y) (or with origin (x, y)): area<<32 | level<<28 | x index<<12 | y index.
static inline uint64_t smb_archive_box_key(uint32_t area,int level,int x,int y,int width) {
    return ((uint64_t)area<<32)|((uint64_t)level<<28)|((uint64_t)(x/(width>>level))<<12)|(uint64_t)(y/(SMB_ARCHIVE_HEIGHT>>level));
}
// Sidecar `CKPT.archive`: header, then per cell its key (8 bytes), stage and filled count (4 each) and the filled
// states. Loading requires the same checkpoint; a wrong magic, version, ring, state size, file size or hash is rejected.
// Version 2 (adaptive cells only) adds x0, y0, level and status (4 bytes each) after the filled count; each mode reads
// only its own version. Version 3 (adaptive, pool_archive_split_rule = 1) is version 2 plus value[8] and gen[8] (32
// bytes each) after the status; the adaptive reader accepts 2 (values NaN, generations 0) and 3.
struct SmbArchiveSavedHeader {
    uint32_t magic,version,cells,ring,state_size,reserved;
    uint64_t checkpoint_hash,payload_hash;
};
static inline size_t smb_archive_head(uint32_t version){return version==3?96:version==2?32:16;}
static std::vector<uint8_t> smb_archive_payload(const std::vector<std::unique_ptr<SmbArchiveCell>>& cells,uint32_t version=1) {
    size_t head=smb_archive_head(version),bytes=0,at=0;for(const auto& c:cells)bytes+=head+c->filled*sizeof(SmbLogic);
    std::vector<uint8_t> p(bytes);
    for(const auto& c:cells) {
        memcpy(&p[at],&c->key,8);memcpy(&p[at+8],&c->stage,4);memcpy(&p[at+12],&c->filled,4);
        if(version>=2){memcpy(&p[at+16],&c->x0,4);memcpy(&p[at+20],&c->y0,4);memcpy(&p[at+24],&c->level,4);memcpy(&p[at+28],&c->status,4);}
        if(version==3){memcpy(&p[at+32],c->value,32);memcpy(&p[at+64],c->gen,32);}
        at+=head;memcpy(&p[at],c->state,c->filled*sizeof(SmbLogic));at+=c->filled*sizeof(SmbLogic);
    }
    return p;
}
static void smb_write_archive(const char* checkpoint,uint32_t cells,const std::vector<uint8_t>& payload,uint32_t version=1) {
    SmbArchiveSavedHeader h={0x41524331,version,cells,SMB_ARCHIVE_RING,sizeof(SmbLogic),0,fpg_time_file_hash(checkpoint),
        smb_bank_hash(1469598103934665603ull,payload.data(),payload.size())};
    std::string path=std::string(checkpoint)+".archive";
    std::ofstream out(path+".tmp",std::ios::binary);out.write((const char*)&h,sizeof(h));
    out.write((const char*)payload.data(),payload.size());out.close();
    if(!out)throw std::runtime_error("cannot save pool archive");std::filesystem::rename(path+".tmp",path);
}
// width > 0: adaptive cells (version 2 or 3) with W0 = width and levels up to max_level; boxes must be aligned and match
// their keys. Version 3 carries values (NaN or finite) and generations; versions 1 and 2 load with NaN values, gens 0.
static std::vector<std::unique_ptr<SmbArchiveCell>> smb_read_archive(const char* checkpoint,size_t max_cells,int width=0,int max_level=0) {
    std::string path=std::string(checkpoint)+".archive";if(!std::filesystem::exists(path))return {};
    std::ifstream in(path,std::ios::binary);SmbArchiveSavedHeader h={};uint64_t size=std::filesystem::file_size(path);
    bool header=(bool)in.read((char*)&h,sizeof(h));
    uint32_t version=width>0?(header&&h.version==3?3:2):1;size_t head=smb_archive_head(version);
    if(!header||h.magic!=0x41524331||h.version!=version||h.ring!=SMB_ARCHIVE_RING||h.state_size!=sizeof(SmbLogic)
        ||h.cells>max_cells||h.checkpoint_hash!=fpg_time_file_hash(checkpoint))
        throw std::runtime_error("invalid or mismatched pool archive checkpoint");
    std::vector<uint8_t> p(size-sizeof(h));
    if(!in.read((char*)p.data(),p.size())||in.peek()!=EOF||h.payload_hash!=smb_bank_hash(1469598103934665603ull,p.data(),p.size()))
        throw std::runtime_error("corrupt pool archive checkpoint");
    std::vector<std::unique_ptr<SmbArchiveCell>> cells;std::set<uint64_t> keys;size_t at=0;
    for(uint32_t i=0;i<h.cells;i++) {
        auto c=std::make_unique<SmbArchiveCell>();smb_archive_cell_clear_values(c.get());
        if(p.size()-at<head)throw std::runtime_error("corrupt pool archive checkpoint");
        memcpy(&c->key,&p[at],8);memcpy(&c->stage,&p[at+8],4);memcpy(&c->filled,&p[at+12],4);
        if(version>=2){memcpy(&c->x0,&p[at+16],4);memcpy(&c->y0,&p[at+20],4);memcpy(&c->level,&p[at+24],4);memcpy(&c->status,&p[at+28],4);}
        if(version==3) {
            memcpy(c->value,&p[at+32],32);memcpy(c->gen,&p[at+64],32);
            for(int k=0;k<SMB_ARCHIVE_RING;k++)if(std::isinf(c->value[k]))throw std::runtime_error("corrupt pool archive checkpoint");
        }
        at+=head;
        bool box=version==1?c->filled>0&&(c->key>>32)==c->stage
            :c->level>=0&&c->level<=max_level&&c->status>=SMB_CELL_ACTIVE&&c->status<=SMB_CELL_MERGED&&(c->status==SMB_CELL_ACTIVE||!c->filled)
                &&c->x0>=0&&c->y0>=0&&c->y0<SMB_ARCHIVE_HEIGHT&&c->x0%(width>>c->level)==0&&c->y0%(SMB_ARCHIVE_HEIGHT>>c->level)==0
                &&(c->key>>48)==c->stage&&c->key==smb_archive_box_key((uint32_t)(c->key>>32),c->level,c->x0,c->y0,width);
        if(!box||c->filled>SMB_ARCHIVE_RING||c->stage>=32||!keys.insert(c->key).second
            ||p.size()-at<c->filled*sizeof(SmbLogic))
            throw std::runtime_error("corrupt pool archive checkpoint");
        memcpy(c->state,&p[at],c->filled*sizeof(SmbLogic));at+=c->filled*sizeof(SmbLogic);cells.push_back(std::move(c));
    }
    if(at!=p.size())throw std::runtime_error("corrupt pool archive checkpoint");
    return cells;
}
