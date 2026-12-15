#include "blocks.hpp"
#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>

using byte = unsigned char;
static uint32_t state = 0x21347a91u;
uint32_t next() { return state = 1664525u*state + 1013904223u; }
void half(byte* p, uint16_t bits) { p[0]=bits&255; p[1]=bits>>8; }
static constexpr uint16_t scales[]={0,0x8000,1,0x8001,0x03ff,0x8401,0x3c00,0x3800,0xb555,0x4000,0x3555,0x7bff};
float coefficient(const byte* d, int i, bool six) {
    if (six) {
        const int halfblock=i>>7, segment=(i&127)>>5;
        int scale=d[192+(i>>4)];
        if (scale&128) scale-=256;
        const int low=(d[(i&63)+64*halfblock]>>(4*(segment>>1)))&15;
        const int high=(d[128+32*halfblock+(i&31)]>>(2*segment))&3;
        return packed::half_value(d+208)*scale*((high<<4)+low-32);
    }
    const int group=i>>5, j=group&3;
    const byte* s=d+4;
    int factor=s[j]&63, offset=s[4+j]&63;
    if (group&4) {
        factor=((s[j]&192)>>2)|(s[8+j]&15);
        offset=((s[4+j]&192)>>2)|(s[8+j]>>4);
    }
    const int q=(d[16+32*(group>>1)+(i&31)]>>(4*(group&1)))&15;
    return packed::half_value(d)*factor*q - packed::half_value(d+2)*offset;
}
double bypass(const std::vector<byte>& row, const std::vector<float>& x, int blocks, bool six) {
    double sum=0;
    const int stride=six?210:144;
    for(int b=0;b<blocks;b++) {
        const byte* p=row.data()+b*stride;
        for(int i=0;i<256;i++)
            sum+=double(coefficient(p,i,six))*x[b*256+i];
    }
    return sum;
}
int main() {
    uint64_t words=0,rows_tested=0,coefficient_misses=0,sum_misses=0,output_misses=0,nonfinite=0,largest=0;
    uint64_t digest=14695981039346656037ull;
    int cases=0;
    for (bool six: {false,true}) for(int rows: {1,3,17}) for(int blocks: {1,3,5,17}) for(int rep=0;rep<4;rep++) {
        cases++;
        int stride=six?210:144;
        std::vector<float> x(blocks*256);
        for(auto& q:x) q=float(int(next()&2047)-1024)/256.0f;
        for(int r=0;r<rows;r++){
            std::vector<byte> material(blocks*stride);
            for(auto& b:material) b=byte(next()>>24);
            std::vector<float> decoded(blocks*256);
            largest=std::max(largest,uint64_t(decoded.size())*4);
            for(int j=0;j<blocks;j++){
                byte* p=material.data()+j*stride;
                uint16_t a=scales[(rep+r+j)%12],b=scales[(rep+3*r+5*j+1)%12];
                if(six){ half(p+208,a); packed::q6(p,decoded.data()+j*256); }
                else{ half(p,a);half(p+2,b);packed::q4(p,decoded.data()+j*256); }
                for(int i=0;i<256;i++){
                    float a=coefficient(p,i,six),b=decoded[j*256+i];
                    nonfinite+=!std::isfinite(a)||!std::isfinite(b);
                    coefficient_misses+=std::bit_cast<uint32_t>(a)!=std::bit_cast<uint32_t>(b);
                    words++;
                }
            }
            double ref=0;
            for(size_t i=0;i<x.size();i++) ref+=double(decoded[i])*x[i];
            double out=bypass(material,x,blocks,six);
            sum_misses+=std::bit_cast<uint64_t>(out)!=std::bit_cast<uint64_t>(ref);
            auto u=std::bit_cast<uint32_t>(float(out));
            output_misses+=u!=std::bit_cast<uint32_t>(float(ref));
            nonfinite+=!std::isfinite(out)||!std::isfinite(ref)||!std::isfinite(float(out));
            rows_tested++;
            for(int i=0;i<4;i++){ digest^=(u>>(8*i))&255;digest*=1099511628211ull; }
        }
    }
    std::cout << "{\"cases\":"<<cases<<",\"coefficients\":"<<words<<",\"rows\":"<<rows_tested
              <<",\"coefficient_mismatches\":"<<coefficient_misses<<",\"sum_mismatches\":"<<sum_misses<<",\"output_mismatches\":"<<output_misses
              <<",\"nonfinite\":"<<nonfinite<<",\"expanded_rw_bytes\":"<<8*words
              <<",\"largest_expanded_row_bytes\":"<<largest<<",\"fnv1a64\":\""<<std::hex<<digest<<"\"}\n";
    return (coefficient_misses||sum_misses||output_misses||nonfinite)?1:0;
}
