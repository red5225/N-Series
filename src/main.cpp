#include "ns_attention.hpp"
#include "ns_tensor.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
namespace {
bool near(float a, float b) { return std::fabs(a-b) < 1.0e-4f; }
int self_test() {
    ns::Tensor a(2,3), b(3,2);
    const float av[] = {1,2,3,4,5,6}, bv[] = {7,8,9,10,11,12};
    for (int i=0;i<6;++i) a.values()[i]=av[i], b.values()[i]=bv[i];
    auto p=ns::matmul(a,b);
    if (!near(p(0,0),58) || !near(p(1,1),154)) return 1;
    ns::Tensor logits(2,3);
    logits(0,0)=1; logits(0,1)=2; logits(0,2)=3;
    logits(1,0)=-2; logits(1,1)=0; logits(1,2)=2;
    auto probs=ns::softmax_rows(logits);
    for (std::size_t r=0;r<probs.rows();++r) {
        float sum=0; for (std::size_t c=0;c<probs.cols();++c) sum+=probs(r,c);
        if (!near(sum,1.0f)) return 1;
    }
    ns::Tensor q(3,4), k(3,4), v(3,4);
    for (std::size_t r=0;r<3;++r) for (std::size_t c=0;c<4;++c) {
        q(r,c)=0.1f*static_cast<float>(r+c+1);
        k(r,c)=0.2f*static_cast<float>(r+c+1);
        v(r,c)=static_cast<float>((r+1)*10+c);
    }
    auto attended=ns::causal_attention(q,k,v,2);
    for (std::size_t c=0;c<4;++c) if (!near(attended(0,c),v(0,c))) return 1;
    std::cout << "PASS: matmul, softmax, causal attention\n";
    return 0;
}
int inspect(const std::string &path) {
    std::ifstream f(path,std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << path << "\n"; return 1; }
    std::string data((std::istreambuf_iterator<char>(f)),{});
    std::cout << "bytes: " << data.size() << "\nbyte-level tokens: " << data.size() << "\n";
    return 0;
}
}
int main(int argc,char **argv) {
    if (argc<2) { std::cerr << "Usage: nseries self-test | inspect <text-file>\n"; return 2; }
    std::string cmd=argv[1];
    if (cmd=="self-test") return self_test();
    if (cmd=="inspect" && argc==3) return inspect(argv[2]);
    std::cerr << "Unknown command or missing argument\n"; return 2;
}
