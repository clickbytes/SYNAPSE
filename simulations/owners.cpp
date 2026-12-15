#include "blocks.hpp"
#include <fstream>
#include <iostream>
#include <vector>

// Four separate attention snapshots consume each decoded block before eviction.
int main(int argc, char **argv) {
  if(argc!=4) return 2;
  constexpr int B=4, M=2560, N=4096, P=8;
  std::vector<unsigned char> packed_weights(M*N/256*144);
  std::vector<float> x(B*N);
  auto load=[](const char* path,auto& values) {
    std::ifstream file(path,std::ios::binary);
    if(!file.read(reinterpret_cast<char*>(values.data()),values.size()*sizeof(values[0]))
       || file.peek()!=EOF) throw std::runtime_error("input size");
  };
  load(argv[1],packed_weights);
  load(argv[2],x);
  std::ofstream output(argv[3],std::ios::binary);
  for(bool columns : {false,true}) {
    std::vector<float> y(B*M);
    int reads=0, partials=0, products=0;
    for(int owner=0;owner<P;++owner) {
      const int first=columns?0:owner*M/P;
      const int begin=columns?owner*2:0;
      const int stop=columns?begin+2:16;
      for(int tile=first;tile<first+(columns?M:M/P);tile+=64) {
        for(int row=tile;row<tile+64;++row) {
          float sums[B]={};
          for(int k=begin;k<stop;++k) {
            float decoded[256];
            packed::q4(packed_weights.data()+144*(row*16+k),decoded);
            reads+=144;
            for(int b=0;b<B;++b) {
              for(int i=0;i<256;++i)
                sums[b]+=decoded[i]*x[b*N+256*k+i];
              products+=256;
            }
          }
          for(int b=0;b<B;++b) {
            if(columns) {
              y[b*M+row]+=sums[b];
              partials+=sizeof(float);
            } else y[b*M+row]=sums[b];
          }
        }
      }
    }
    output.write(reinterpret_cast<const char*>(y.data()),4*y.size());
    std::cout<<reads<<' '<<partials<<' '<<products<<'\n';
  }
  output.close();
  return output?0:3;
}
