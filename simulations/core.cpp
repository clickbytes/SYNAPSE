#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace std;
// ISA 1: four byte instructions; fixed 4x4 tiles.
using Tile = array<float, 16>;
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <string_view>
// Standalone block conformance path, independent of ISA 1 timing.
float half_value(const unsigned char *p) {
  int bits = p[0] + 256 * p[1], e = (bits >> 10) & 31, m = bits & 1023;
  if (e == 31)
    throw domain_error("nonfinite scale");
  return ldexp(float((bits & 32768 ? -1 : 1) * (e ? 1024 + m : m)),
               e ? e - 25 : -24);
}
int decode_blocks() {
  unsigned char data[144];
  cout << setprecision(9);
  while (cin.peek() != EOF) {
    if (!cin.read((char *)data, 144))
      return 1;
    auto s = data + 4;
    float d = half_value(data), base = half_value(data + 2);
    for (int group = 0; group < 8; group++) {
      int j = group % 4;
      int scale = group < 4 ? s[j] & 63 : ((s[j] >> 6) * 16 + (s[8 + j] & 15));
      int offset =
          group < 4 ? s[j + 4] & 63 : ((s[j + 4] >> 6) * 16 + (s[8 + j] >> 4));
      for (int k = 0; k < 32; k++) {
        int packed = data[16 + 32 * (group / 2) + k];
        int q = group % 2 ? packed >> 4 : packed & 15;
        cout << d * scale * q - base * offset << " ";
      }
    }
    cout << "\n";
  }
  return 0;
}
int main(int argc, char **argv) try {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
#endif
  if (argc > 1)
    return argc == 2 && string_view(argv[1]) == "--q4k" ? decode_blocks() : 1;
  array<Tile, 256> r{}, mem{};
  array<bool, 256> valid{}, present{};
  int count;
  if (!(cin >> count) || count < 0 || count > 256)
    return 1;
  for (int m = 0; m < count; m++) {
    present[m] = true;
    for (auto &x : mem[m])
      if (!(cin >> x) || !isfinite(x))
        return 1;
  }
  cin.get();
  if (cin.get() != 1)
    return 1;
  cout << setprecision(9);
  unsigned char inst[4];
  while (cin.read((char *)inst, 4)) {
    auto [op, d, a, b] = inst;
    if (op == 0)
      return d || a || b || cin.peek() != EOF;
    if (op > 13 || ((op < 3 || op > 6) && b) ||
        (op == 1 ? !present[a] : !valid[a]) ||
        ((op >= 3 && op <= 6) && !valid[b]))
      return 1;
    auto A = r[a], B = r[b];
    Tile y{};
    for (int i = 0; i < 4; i++) {
      float sum = 0, m = -INFINITY;
      for (int j = 0; j < 4; j++) {
        float x = A[4 * i + j];
        sum += x * x;
        if (j <= i)
          m = max(m, x);
      }
      float den = 0;
      if (op == 8)
        for (int j = 0; j <= i; j++)
          den += exp(A[4 * i + j] - m);
      for (int j = 0; j < 4; j++) {
        int p = i * 4 + j;
        float x = A[p];
        switch (op) {
        case 1:
          y[p] = mem[a][p];
          break;
        case 2:
        case 11:
        case 12:
          y[p] = x;
          break;
        case 3:
          y[p] = x + B[p];
          break;
        case 4:
          y[p] = x * B[p];
          break;
        case 5:
        case 6:
          for (int k = 0; k < 4; k++)
            y[p] += A[4 * i + k] * B[op == 5 ? 4 * k + j : 4 * j + k];
          if (op == 6)
            y[p] *= .5f;
          break;
        case 7:
          y[p] = x / sqrt(sum / 4 + 1e-5f);
          break;
        case 8:
          y[p] = j <= i ? exp(x - m) / den : 0;
          break;
        case 9:
          y[p] = x / (1 + exp(-x));
          break;
        case 10: {
          float t = i * (j < 2 ? 1.f : .01f);
          y[p] = x * cos(t) + (j % 2 ? 1 : -1) * A[p ^ 1] * sin(t);
          break;
        }
        case 13:
          if (x < 0 || x > 15 || x != floor(x))
            return 1;
          y[p] = (x - 8) * .125f;
          break;
        }
        if (!isfinite(y[p]))
          return 1;
      }
    }
    if (op == 2) {
      mem[d] = y;
      present[d] = true;
    } else {
      r[d] = y;
      valid[d] = true;
    }
    for (auto x : y)
      cout << x << " ";
    cout << "\n";
  }
  return 1;
} catch (...) {
  return 1;
}
