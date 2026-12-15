// Cycle replay of the C-0115 FIFO protocol, including serialized tile DMA.
// Times denote start edges, except the returned elapsed cycle count.
#include <bit>
#include <sstream>
#include <string>
#include <iostream>
#include <stdexcept>
#include <algorithm>
using namespace std;

static void require(bool ok) {
  if (!ok) throw runtime_error("invalid service or ownership");
}

int main() {
  int tiles, width, bytes, r, path, bus, stalled, joint;
  string line;
  while (getline(cin,line)) {
    istringstream input(line);
    if (!(input >> tiles >> width >> bytes >> r >> path >> bus >> stalled >> joint))
      throw runtime_error("invalid case");
    int release=0, src=0, issue=0, out=0, compact=0, extra=0, mode=0;
    if (input >> release) {
      require(bool(input >> src >> issue >> out));
      input >> ws;
      if (!input.eof()) require(bool(input >> compact) && compact==1 && r==8 && path==64);
      input >> ws;
      if (!input.eof()) require(bool(input >> extra) && extra>=0 && extra<=8);
      input >> ws;
      if (!input.eof()) require(bool(input >> mode) && (mode==1 || mode==2) && extra==0);
      require((release==0 || release==1) && src>=0 && src<7 &&
              issue>=0 && issue<11 && out>=0 && out<9);
    }
    require(tiles>0 && tiles<=10000 && width>0 && width<=9728 && width%256==0 &&
            (bytes==144 || bytes==210) && (path==64 || path==128) &&
            (r==4 || r==8) && (bus==0 || bus==32 || bus==64 || bus==128));
    const int size=width/8, count=size*tiles, parts=512/path, length=2*r;
    const int dma=bus ? 12+(width/16*bytes+bus-1)/bus : 0;
    int sent=0, captured=0, issued=0, retired=0, loaded=0, committed=0;
    int started=0, available=0, dma_end=0, commit=-1, early=0;
    const bool turnover=mode==1, ingress=mode==2;
    bool held=false;
    const int depth=r+extra;
    int drain=0, blocked=0, masked=0, activation=0, weight=0, denied=0;
    bool offer=false, beat=false;
    unsigned pipe=0;
    for (int t=0;;++t) {
      require(t<20*count+100);
      if (t==commit) {
        ++committed;
        commit=-1;
        if (committed==tiles) {
          require(retired==count && !held && sent==count && issued==count && captured==count &&
                  loaded==count/r*parts && !pipe && !beat && available==tiles);
          ++drain;
          require(drain+blocked+masked+activation+weight+issued==t+1);
          cout << t+1 << ' ' << early;
#ifdef P1_ACCOUNT
          cout << ' ' << drain << ' ' << blocked << ' ' << masked << ' '
               << activation << ' ' << weight << ' ' << issued << ' ' << denied;
#endif
          cout << '\n';
          break;
        }
      }
      if (!bus) available=tiles;
      else {
        if (started>available && t==dma_end) {
          ++available;
#ifdef P1_TRACE_BOUNDARIES
          cerr << "arrival " << t << '\n';
#endif
        }
        // sent counts transfers already accepted before this edge.
        const int freed = release ? sent/size : committed;
        require(freed>=committed && freed<=available);
        if (started==available && started<tiles && started<freed+2) {
          ++started;
          dma_end=t+dma;
        }
        require(available<=started && started<=freed+2);
      }
      const int limit=joint ? count : (committed+1)*size;
      const bool sink=(t+out)%9<2 || (t+out)%9>4;
      const bool finish=sink && (pipe&2048u);
      // A blocked accumulator freezes the suffix through the last occupied
      // reduction stage. Upstream stages can still fill empty entries.
      const unsigned move=sink || !(pipe&2048u) ? 4095u :
          (1u<<bit_width((~pipe)&255u))-1;
      const bool take=beat && (move&1u) && (!stalled || (t+issue)%11==0 || (t+issue)%11>3)
                      && loaded/parts>issued/r;
      if (issued==count) ++drain;
      else if (!(move&1u)) ++blocked;
      else if (stalled && (t+issue)%11>=1 && (t+issue)%11<=3) ++masked;
      else if (loaded/parts<=issued/r) ++activation;
      else if (!beat) ++weight;
      else require(take);
      if (take) require(issued/size<committed+2);
      const bool load=loaded<limit/r*parts && loaded/parts<issued/r+2;
      offer=offer || (sent<limit && sent/size<available &&
                      (!stalled || ((t+src)%7!=2 && (t+src)%7!=3)));
      const int group=captured/length*r;
      const int released=group+max(0,captured%length-r);
      // Accepted transfers include the optional ingress slot. Only drained
      // transfers have reached the packed storage controller.
      const int stored=sent-int(held);
      const bool pop=(!beat || take) && (compact ? stored/2>group+captured%r :
                                         captured/length<stored/length);
      const bool reuse=turnover && pop && captured%length>=r && stored==2*(released+depth);
      const bool accept=compact ? stored/2<released+depth || reuse :
                                 stored/length<captured/length+2;
      const bool write=(ingress ? held : offer) && accept;
      const bool push=offer && ((ingress && !held) || accept);
      denied+=offer && !push;
      if (compact) {
        const int read=group+captured%r;
        require(stored/2>=released && (stored+1)/2<=released+depth);
        if (write && pop) require((stored/2%depth==read%depth)==reuse);
      }
      held=ingress && (push || (held && !write));
      require(stored+write==sent+push-int(held));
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
#ifdef P1_TRACE_BOUNDARIES
        cerr << "retire " << t << '\n';
#endif
        commit=t+1+int(bus!=0);
      }
    }
  }
}
