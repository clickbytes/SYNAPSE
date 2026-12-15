// Cycle replay of the C-0115 FIFO protocol, including serialized tile DMA.
// Times denote start edges, except the returned elapsed cycle count.
#include <bit>
#include <iostream>
#include <stdexcept>
#include <algorithm>
using namespace std;

static void require(bool ok) {
  if (!ok) throw runtime_error("invalid service or ownership");
}

int main() {
  int tiles, width, bytes, r, path, bus, stalled, joint;
  while (cin >> tiles >> width >> bytes >> r >> path >> bus >> stalled >> joint) {
    require(tiles>0 && tiles<=10000 && width>0 && width<=9728 && width%256==0 &&
            (bytes==144 || bytes==210) && (path==64 || path==128) &&
            (r==4 || r==8) && (bus==0 || bus==32 || bus==64 || bus==128));
    const int size=width/8, count=size*tiles, parts=512/path, length=2*r;
    const int dma=bus ? 12+(width/16*bytes+bus-1)/bus : 0;
    int sent=0, captured=0, issued=0, retired=0, loaded=0, committed=0;
    int started=0, available=0, dma_end=0, commit=-1, early=0;
    bool offer=false, beat=false;
    unsigned pipe=0;
    for (int t=0;;++t) {
      require(t<20*count+100);
      if (t==commit) {
        ++committed;
        commit=-1;
        if (committed==tiles) {
          require(retired==count && sent==count && issued==count && captured==count &&
                  loaded==count/r*parts && !pipe && !beat && available==tiles);
          cout << t+1 << ' ' << early << '\n';
          break;
        }
      }
      if (!bus) available=tiles;
      else {
        if (started>available && t==dma_end) ++available;
        if (started==available && started<tiles && started<committed+2) {
          ++started;
          dma_end=t+dma;
        }
        require(available<=started && started<=committed+2);
      }
      const int limit=joint ? count : (committed+1)*size;
      const bool sink=t%9<2 || t%9>4;
      const bool finish=sink && (pipe&2048u);
      // A blocked accumulator freezes the suffix through the last occupied
      // reduction stage. Upstream stages can still fill empty entries.
      const unsigned move=sink || !(pipe&2048u) ? 4095u :
          (1u<<bit_width((~pipe)&255u))-1;
      const bool take=beat && (move&1u) && (!stalled || t%11==0 || t%11>3)
                      && loaded/parts>issued/r;
      const bool load=loaded<limit/r*parts && loaded/parts<issued/r+2;
      offer=offer || (sent<limit && sent/size<available &&
                      (!stalled || (t%7!=2 && t%7!=3)));
      const bool push=offer && sent/length<captured/length+2;
      const bool pop=(!beat || take) && captured/length<sent/length;
      if (push) {
        require(sent/size<available && (!bus || sent/size<committed+2));
        early+=sent/size>committed;
        offer=false;
      }
      sent+=push;
      captured+=pop;
      loaded+=load;
      beat=pop || (beat && !take);
      pipe=(pipe&~move)|(((pipe<<1)|unsigned(take))&move);
      issued+=take;
      retired+=finish;
      require(issued-retired==popcount(pipe) && captured==issued+beat);
      if (finish && retired%size==0) {
        require(commit==-1 && retired/size==committed+1);
        commit=t+1+int(bus!=0);
      }
    }
  }
}
