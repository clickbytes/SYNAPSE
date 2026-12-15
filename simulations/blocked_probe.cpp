// CPU functional control for grouped online attention. No timings.
#include "online.hpp"
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using V=std::vector<float>;
using Pos=online::Position;
using H=std::array<online::Head,32>;
struct Counts { uint64_t fetch=0, incidences=0; };
void require(bool ok,const char* why){if(!ok) throw std::runtime_error(why);}
float sample(uint32_t &seed){
  seed=seed*1664525u+1013904223u;
  return float(int((seed>>20)&4095u)-2048)/2048.f;
}
std::vector<V> grouped(const std::vector<V> &q,const std::vector<Pos>&hist,int group,Counts&counts){
  require(q.size()==hist.size() && group>0,"group shape");
  for(auto &x:q) require(x.size()==4096,"query shape");
  std::vector<V> out(q.size(),V(4096));
  for(int first=0;first<int(q.size());first+=group){
    int stop=std::min(first+group,int(q.size()));
    std::vector<H> states(stop-first);
    std::array<Pos,4> stage;
    for(int k=0;k<stop;k+=4){
      int count=std::min(4,stop-k);
      for(int i=0;i<count;i++){stage[i]=hist[k+i];counts.fetch++;}
      for(int i=0;i<count;i++){
        for(int p=std::max(first,k+i);p<stop;p++){
          require(k+i<=p,"causal mask");
          counts.incidences++;
          for(int h=0;h<32;h++){
            int off=h/4*128;
            states[p-first][h].add(q[p].data()+128*h,stage[i].keys+off,stage[i].values+off);
          }
        }
      }
    }
    for(int p=first;p<stop;p++)
      for(int h=0;h<32;h++)
        for(int j=0;j<128;j++)
          out[p][128*h+j]=float(states[p-first][h].sum[j]/states[p-first][h].den);
  }
  return out;
}
std::vector<double> materialized(const V&q,const std::vector<Pos>&hist,int p){
  std::vector<double> out(4096);
  for(int h=0;h<32;h++){
    int off=h/4*128;
    std::vector<double> scores(p+1);
    double peak=-std::numeric_limits<double>::infinity(),den=0;
    for(int k=0;k<=p;k++){
      double s=0;
      for(int j=0;j<128;j++) s+=double(q[128*h+j])*hist[k].keys[off+j];
      scores[k]=s/std::sqrt(128.);
      peak=std::max(peak,scores[k]);
    }
    for(int k=0;k<=p;k++){scores[k]=std::exp(scores[k]-peak);den+=scores[k];}
    for(int j=0;j<128;j++){
      double sum=0;
      for(int k=0;k<=p;k++) sum+=scores[k]*double(hist[k].values[off+j]);
      out[128*h+j]=sum/den;
    }
  }
  return out;
}
bool same(float a,float b){return std::bit_cast<uint32_t>(a)==std::bit_cast<uint32_t>(b);}
int main(){
 try{
  uint64_t words=0,mismatches=0,misses=0,prefix_words=0,prefix_mismatches=0,fetches=0,cases=0;
  double peak=0;
  for(int n:{1,4,7,17,29}){
    uint32_t seed=123456789u+unsigned(n);
    std::vector<V> q(n,V(4096));std::vector<Pos> kv(n);
    for(int i=0;i<n;i++){
      for(auto &x:q[i])x=sample(seed);
      for(auto &x:kv[i].keys)x=sample(seed);
      for(auto &x:kv[i].values)x=sample(seed);
    }
    std::vector<V> baseline;
    std::vector<std::vector<double>> oracle;
    for(int p=0;p<n;p++){
      baseline.push_back(online::reduce(q[p],p,[&](int k,Pos&dst){dst=kv.at(k);}));
      oracle.push_back(materialized(q[p],kv,p));
    }
    auto changed=kv;
    int pivot=(n-1)/2;
    for(int k=pivot+1;k<n;k++){
      for(auto &x:changed[k].keys)x=17.f+x;
      for(auto &x:changed[k].values)x=-23.f+x;
    }
    for(int g:{1,2,4,8}){
      Counts c,other;
      auto result=grouped(q,kv,g,c);
      auto poison=grouped(q,changed,g,other);
      uint64_t expected=0;
      for(int first=0;first<n;first+=g)expected+=std::min(first+g,n);
      require(c.fetch==expected && other.fetch==expected,"fetch count");
      require(c.incidences==uint64_t(n)*(n+1)/2 && other.incidences==c.incidences,"incidence count");
      fetches+=c.fetch;cases++;
      for(int p=0;p<n;p++)
        for(int j=0;j<4096;j++){
          float x=result[p][j];
          double o=oracle[p][j];
          require(std::isfinite(x) && std::isfinite(o),"finite output");
          double e=std::abs(double(x)-o);
          peak=std::max(peak,e);words++;
          mismatches+=!same(x,baseline[p][j]);
          misses+=e>2e-5+2e-5*std::abs(o);
          if(p<=pivot){prefix_words++;prefix_mismatches+=!same(x,poison[p][j]);}
        }
    }
  }
  std::cout.precision(17);
  std::cout<<"{\"cases\":"<<cases<<",\"words\":"<<words
    <<",\"bit_mismatches\":"<<mismatches<<",\"tolerance_misses\":"<<misses
    <<",\"peak\":"<<peak<<",\"prefix_words\":"<<prefix_words
    <<",\"prefix_mismatches\":"<<prefix_mismatches<<",\"fetches\":"<<fetches<<"}\n";
  return mismatches||misses||prefix_mismatches?1:0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
}
