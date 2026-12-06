#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr int V = 256;
constexpr int CTX = 8;
constexpr int EMB = 24;
constexpr int H = 128;
constexpr uint32_t MAGIC = 0x4E535231;

struct Model {
    std::vector<float> emb, w1, b1, w2, b2;
    Model() : emb(V*EMB), w1(H*CTX*EMB), b1(H,0), w2(V*H), b2(V,0) {
        std::mt19937 rng(42);
        std::normal_distribution<float> d(0.0f, 0.04f);
        for (auto* p : {&emb,&w1,&w2}) for (auto& x:*p) x=d(rng);
    }
    bool save(const std::string& path) const {
        std::ofstream f(path,std::ios::binary); if(!f) return false;
        f.write(reinterpret_cast<const char*>(&MAGIC),sizeof(MAGIC));
        for (const auto* p : {&emb,&w1,&b1,&w2,&b2}) {
            uint64_t n=p->size(); f.write(reinterpret_cast<const char*>(&n),sizeof(n));
            f.write(reinterpret_cast<const char*>(p->data()),static_cast<std::streamsize>(n*sizeof(float)));
        } return bool(f);
    }
    bool load(const std::string& path) {
        std::ifstream f(path,std::ios::binary); if(!f) return false;
        uint32_t m=0; f.read(reinterpret_cast<char*>(&m),sizeof(m)); if(m!=MAGIC) return false;
        for (auto* p : {&emb,&w1,&b1,&w2,&b2}) {
            uint64_t n=0; f.read(reinterpret_cast<char*>(&n),sizeof(n)); if(n!=p->size()) return false;
            f.read(reinterpret_cast<char*>(p->data()),static_cast<std::streamsize>(n*sizeof(float)));
            if(!f) return false;
        } return true;
    }
    float step(const std::vector<uint8_t>& data, size_t pos, float lr) {
        int ids[CTX]; for(int i=0;i<CTX;i++) ids[i]=(pos>=static_cast<size_t>(CTX-i))?data[pos-(CTX-i)]:0;
        std::vector<float> x(CTX*EMB), a(H), h(H), probs(V);
        for(int c=0;c<CTX;c++) for(int e=0;e<EMB;e++) x[c*EMB+e]=emb[ids[c]*EMB+e];
        for(int j=0;j<H;j++){ float s=b1[j]; const float* wr=&w1[j*CTX*EMB]; for(int k=0;k<CTX*EMB;k++) s+=wr[k]*x[k]; a[j]=s; h[j]=std::tanh(s); }
        float mx=-1e30f;
        for(int v=0;v<V;v++){float s=b2[v]; const float* wr=&w2[v*H]; for(int j=0;j<H;j++)s+=wr[j]*h[j]; probs[v]=s; mx=std::max(mx,s);}
        float sum=0; for(float& z:probs){z=std::exp(z-mx);sum+=z;} for(float& z:probs)z/=sum;
        int target=data[pos]; float loss=-std::log(std::max(probs[target],1e-12f));
        std::vector<float> dh(H,0), dx(CTX*EMB,0);
        for(int v=0;v<V;v++){
            float g=probs[v]-(v==target?1.0f:0.0f);
            for(int j=0;j<H;j++) dh[j]+=w2[v*H+j]*g;
            for(int j=0;j<H;j++) w2[v*H+j]-=lr*g*h[j];
            b2[v]-=lr*g;
        }
        for(int j=0;j<H;j++){
            float da=dh[j]*(1.0f-h[j]*h[j]);
            for(int k=0;k<CTX*EMB;k++){dx[k]+=w1[j*CTX*EMB+k]*da;w1[j*CTX*EMB+k]-=lr*da*x[k];}
            b1[j]-=lr*da;
        }
        for(int c=0;c<CTX;c++) for(int e=0;e<EMB;e++) emb[ids[c]*EMB+e]-=lr*dx[c*EMB+e];
        return loss;
    }
    std::string generate(const std::string& prompt,int count) {
        std::string out=prompt; std::mt19937 rng(7);
        for(int n=0;n<count;n++){
            int ids[CTX]={}; size_t len=out.size();
            for(int i=0;i<CTX;i++) if(len>=static_cast<size_t>(CTX-i)) ids[i]=static_cast<unsigned char>(out[len-(CTX-i)]);
            float h[H], logits[V], mx=-1e30f;
            for(int j=0;j<H;j++){float s=b1[j];for(int c=0;c<CTX;c++)for(int e=0;e<EMB;e++)s+=w1[j*CTX*EMB+c*EMB+e]*emb[ids[c]*EMB+e];h[j]=std::tanh(s);}
            for(int v=0;v<V;v++){float s=b2[v];for(int j=0;j<H;j++)s+=w2[v*H+j]*h[j];logits[v]=s;mx=std::max(mx,s);}
            float sum=0;for(float& z:logits){z=std::exp(z-mx);sum+=z;}std::uniform_real_distribution<float> u(0,sum);float r=u(rng);int pick=V-1;
            for(int v=0;v<V;v++){r-=logits[v];if(r<=0){pick=v;break;}}
            out.push_back(static_cast<char>(pick));
        } return out;
    }
};
std::vector<uint8_t> readBytes(const std::string& path) {
    std::ifstream f(path,std::ios::binary); if(!f) return {};
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f),{});
}
}
int main(int argc,char** argv) {
    if(argc<2){std::cerr<<"Usage: n_series train <text-file> [epochs] [lr] | generate <checkpoint> <prompt> [bytes]\n";return 2;}
    std::string cmd=argv[1]; Model model;
    if(cmd=="train"){
        if(argc<3){std::cerr<<"Missing corpus path\n";return 2;}
        auto data=readBytes(argv[2]); if(data.size()<CTX+2){std::cerr<<"Corpus too small or unreadable\n";return 1;}
        int epochs=argc>3?std::max(1,std::stoi(argv[3])):20; float lr=argc>4?std::stof(argv[4]):0.03f;
        { std::ifstream ck("n_series.chk",std::ios::binary); if(ck){ ck.close(); if(!model.load("n_series.chk")){std::cerr<<"Existing checkpoint is incompatible or damaged; refusing to overwrite it.\\n";return 1;} std::cout<<"Resuming from existing n_series.chk\\n"; } else std::cout<<"Starting a new model\\n"; }\n        for(int ep=1;ep<=epochs;ep++){double loss=0;size_t n=0;for(size_t p=CTX;p<data.size();p++){loss+=model.step(data,p,lr);n++;}
            std::cout<<"epoch "<<ep<<"/"<<epochs<<" loss "<<std::fixed<<std::setprecision(4)<<loss/n<<"\n";}
        if(!model.save("n_series.chk")){std::cerr<<"Could not save checkpoint\n";return 1;}
        std::cout<<"saved n_series.chk\n";
    } else if(cmd=="generate"){
        if(argc<4){std::cerr<<"Missing checkpoint or prompt\n";return 2;}
        if(!model.load(argv[2])){std::cerr<<"Could not load checkpoint\n";return 1;}
        int count=argc>4?std::max(0,std::stoi(argv[4])):200;
        std::cout<<model.generate(argv[3],count)<<"\n";
    } else {std::cerr<<"Unknown command\n";return 2;}
    return 0;
}
