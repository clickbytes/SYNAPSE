#pragma once
#include <cmath>
#include <stdexcept>
namespace packed {
using namespace std;
float half_value(const unsigned char *p) {
  int bits = p[0] + 256 * p[1], e = (bits >> 10) & 31, m = bits & 1023;
  if (e == 31)
    throw domain_error("nonfinite scale");
  return ldexp(float((bits & 32768 ? -1 : 1) * (e ? 1024 + m : m)),
               e ? e - 25 : -24);
}
inline void q4(const unsigned char *data, float *y) {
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
      *y++ = d * scale * q - base * offset;
    }
  }
}
} // namespace packed
namespace packed {
inline void q6(const unsigned char *data, float *y) {
  float d = half_value(data + 208);
  for (int i = 0; i < 256; i++) {
    int half = i / 128, lane = i % 32, group = i / 32 % 4;
    int lo = (data[64 * half + i % 64] >> (4 * (group / 2))) & 15;
    int hi = (data[128 + 32 * half + lane] >> (2 * group)) & 3;
    int scale = data[192 + i / 16];
    if (scale >= 128)
      scale -= 256;
    y[i] = d * scale * (lo + 16 * hi - 32);
  }
}
} // namespace packed
