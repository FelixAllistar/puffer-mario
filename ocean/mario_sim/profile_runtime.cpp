// Deterministic CPU-only workload. Write each frame for bytewise comparison.
#include "bank_io.h"
#include "logic_cpu.h"
#include <cstdio>

int main(int argc,char** argv) {
    if(argc!=2)return 1;
    SmbBank bank(argv[1]);
    unsigned frames=0;
    for(const auto& e:bank.entries){
        if(!(e.flags&SMB_BANK_STAGE_START))continue;
        for(int run=0;run<3;run++){
            SmbLogic s={};
            if(smb_scene_reset(&s,&e.scene))return 2;
            for(int t=0;t<360;t++){
                int action=34|((t+run*17)%53<23);
                if(smb_native_frame(&s,bank.worlds.data(),smb_action_buttons(action)))return 3;
                if(fwrite(&s,sizeof(s),1,stdout)!=1)return 4;
                frames++;
                if(s.ram[0xe]==11||s.ram[0x770]!=1)break;
            }
        }
    }
    fprintf(stderr,"Replayed %u frames\n",frames);
    return !frames||fflush(stdout);
}
