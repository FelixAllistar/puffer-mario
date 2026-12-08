// Ghost capture for the video: many one-life attempts of one frozen policy at one level, run side by side on the
// real NES core with every frame rendered.
// Usage: ghost_capture MODEL CONFIG W-L ATTEMPTS OUT_DIR [SEED=137] [TAIL=90] [MAX_FRAMES=6000]
// Attempt i uses the same start, sampling seed and end rule as attempt i of the level panel in the real-game eval
// (sim2rom LEVEL clear objective at that seed), so a capture shows exactly the attempts the score counted.
// Out: OUT_DIR/attempt_NNN.bin.gz per attempt, a stream of frames, each a 16-byte header
//   int32 frame, int32 screen_left (world px), int32 mario_x (world px), int16 mario_y, uint8 status, uint8 alive
// followed by 256x240 NES colour indices (0-63). status: 0 playing, 1 cleared, 2 died, 3 timed out. After an attempt
// ends it keeps rendering TAIL frames with no input (death hop, flag slide) and then stops. OUT_DIR/attempts.json
// has one line per attempt.
#include "reference_sources.h"
#include "curriculum.h"
#include "rom_check.h"
#include "policy.h"
#include "observation.h"
#include "table.h"
#include "game.h"
#include <cmath>
#include <zlib.h>

static int choose(const float* logits,uint32_t* rng) {
    int best=0;
    for(int a=0;a<64;a++) {
        fpt_rom_require(std::isfinite(logits[a]),"nonfinite policy output");
        if(logits[a]>logits[best])best=a;
    }
    float p[64],sum=0;
    for(int a=0;a<64;a++){p[a]=expf(logits[a]-logits[best]);sum+=p[a];}
    double draw=((double)smb_random(rng)+0.5)/4294967296.0*sum;
    for(int a=0;a<64;a++){draw-=p[a];if(draw<=0)return a;}
    return 63;
}

struct Attempt {
    Nes_Emu emu;
    std::vector<unsigned char> pixels;
    void* policy;
    FptObservationHistory history;
    uint32_t rng;
    int action=0,status=0,end_frame=-1,frames=0;
    gzFile out;
};

int main(int argc,char** argv) {
    try {
        if(argc<6)throw std::runtime_error("usage: ghost_capture MODEL CONFIG W-L ATTEMPTS OUT_DIR [SEED=137] [TAIL=90] [MAX_FRAMES=6000]");
        std::string level=argv[3];
        fpt_rom_require(level.size()==3&&level[0]>='1'&&level[0]<='8'&&level[1]=='-'&&level[2]>='1'&&level[2]<='4',"level must be 1-1 .. 8-4");
        int w=level[0]-'0',l=level[2]-'0',stage=(w-1)*4+l-1,n=std::stoi(argv[4]);
        std::filesystem::path out=argv[5];
        uint32_t seed=argc>6?(uint32_t)std::stoul(argv[6]):137;
        int tail=argc>7?std::stoi(argv[7]):90,horizon=argc>8?std::stoi(argv[8]):6000;
        fpt_rom_require(n>=1&&n<=256&&seed&&tail>=0&&horizon>0,"invalid arguments");
        Ini ini={};puf_ini_load_file(&ini,argv[2]);
        int hidden=(int)puf_ini_get(&ini,"policy","hidden_size"),layers=(int)puf_ini_get(&ini,"policy","num_layers");
        int frame_skip=4;
        for(int i=0;i<ini.num_sections;i++)if(!strcmp(ini.sections[i].name,"game")) {
            auto* v=dict_find(&ini.sections[i],"frame_skip");if(v)frame_skip=(int)v->value;
        }
        RetroRom& rom=retro_rom();retro_load_rom_locked(rom,RETRO_SMB1_ROM_PATH);
        retro_prepare_start_locked(rom,w,l);
        const uint8_t* world=rom.cart.prg();
        std::filesystem::create_directories(out);
        // sim2rom's level panel: one eligible scene, so the scene pick is fixed; attempt i samples with smb_seed(seed,i+1).
        std::vector<Attempt> at(n);
        for(int i=0;i<n;i++) {
            Attempt& a=at[i];
            retro_check(a.emu.set_cart(&rom.cart,&rom.seed));a.emu.set_rom_blocks(false);a.emu.set_idle_skip(true);
            a.pixels.assign(Nes_Emu::buffer_width*256,0);
            a.emu.set_pixels(a.pixels.data()+8*Nes_Emu::buffer_width,Nes_Emu::buffer_width);
            a.emu.load_state(rom.starts[stage]->state);
            a.policy=fpt_policy_load(argv[1],hidden,layers);
            fpt_rom_require(a.policy,"checkpoint does not match the config's policy size");
            fpt_policy_reset(a.policy);a.history={};a.rng=smb_seed(seed,i+1);
            char name[64];snprintf(name,sizeof(name),"attempt_%03d.bin.gz",i);
            a.out=gzopen((out/name).c_str(),"wb1");fpt_rom_require(a.out,"cannot write capture");
        }
        std::vector<unsigned char> image(256*240);
        int live=n;
        for(int t=0;live>0;t++) {
            live=0;
            for(int i=0;i<n;i++) {
                Attempt& a=at[i];
                if(a.end_frame>=0&&t>a.end_frame+tail)continue;
                live++;
                bool playing=a.status==0;
                if(playing&&t%frame_skip==0) {
                    SmbLogic real=smb_import_logic(a.emu);float o[FPT_OBS];
                    fpt_observe(&real,world,&a.history,o);
                    a.action=choose(fpt_policy_logits(a.policy,o),&a.rng);
                }
                retro_check(a.emu.emulate_frame(playing?smb_action_buttons(a.action):0,0));
                const unsigned char* m=a.emu.low_mem();
                if(playing) {
                    a.frames++;
                    // sim2rom's clear objective: success once the stage advances, death at the death routine or game over.
                    if(m[0x75f]!=w-1||m[0x75c]!=l-1||m[0x770]==2)a.status=1;
                    else if(m[0xe]==11||m[0x770]==3)a.status=2;
                    else if(a.frames>=horizon)a.status=3;
                    if(a.status)a.end_frame=t;
                }
                const auto& fr=a.emu.frame();
                for(int y=0;y<240;y++)for(int x=0;x<256;x++)
                    image[y*256+x]=(unsigned char)(fr.palette[fr.pixels[y*fr.pitch+x]]&63);
                int32_t header[3]={t,m[0x71a]*256+m[0x71c],fpt_x(m,0)};
                int16_t y=(int16_t)(m[0xb5]*256+m[0xce]);uint8_t tail_bytes[2]={(uint8_t)a.status,(uint8_t)playing};
                gzwrite(a.out,header,sizeof(header));gzwrite(a.out,&y,2);gzwrite(a.out,tail_bytes,2);
                gzwrite(a.out,image.data(),image.size());
            }
        }
        // The emulator's own RGB table for NES colours 0-63, for the compositor.
        std::ofstream palette(out/"palette.json");palette<<"[";
        for(int c=0;c<64;c++){const auto& k=Nes_Emu::nes_colors[c];palette<<(c?",":"")<<"["<<(int)k.red<<","<<(int)k.green<<","<<(int)k.blue<<"]";}
        palette<<"]\n";
        std::ofstream summary(out/"attempts.json");
        int clears=0;
        for(int i=0;i<n;i++) {
            gzclose(at[i].out);clears+=at[i].status==1;
            summary<<"{\"attempt\":"<<i<<",\"status\":"<<at[i].status<<",\"frames\":"<<at[i].frames<<"}\n";
        }
        printf("ghost_capture %s: %d attempts, %d clears\n",level.c_str(),n,clears);
        return 0;
    } catch(const std::exception& e) {fprintf(stderr,"ghost_capture: %s\n",e.what());return 1;}
}
