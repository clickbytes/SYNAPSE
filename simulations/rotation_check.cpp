#define P1_KERNEL_TEST
#define P1_TREE
#include "packed.cpp"
#include <random>

// Compare independent file traversal, including offset, row and block strides.
int main(int argc, char **argv) {
  check(argc == 2);
  mt19937 rng(31);
  for (int bytes : {144, 210}) {
    Tensor t{13, 16, 768, bytes};
    vector<unsigned char> data(13 + t.rows * 3 * bytes);
    for (auto &v : data)
      v = rng();
    for (size_t j = 13; j < data.size(); j += bytes) {
      auto scale = j + (bytes == 144 ? 0 : 208);
      data[scale + 1] = 48;
      if (bytes == 144)
        data[scale + 3] = 42;
    }
    ofstream output(argv[1], ios::binary);
    output.write((char *)data.data(), data.size());
    output.close();
    check(bool(output));
    ifstream input(argv[1], ios::binary);
    V x(t.width);
    for (auto &a : x)
      a = (int(rng() % 1000) - 500) / 37.f;
    rotation = 0;
    V expected = project(input, t, x, -1);
    for (int r : {4, 8, 4}) {
      rotation = r;
      audit_rows = false;
      activation_bytes = weight_bytes = 0;
      V actual = project(input, t, x, -1);
      for (int i = 0; i < t.rows; ++i)
        check(bit_cast<uint32_t>(actual[i]) == bit_cast<uint32_t>(expected[i]));
      check(activation_bytes == 4 * t.rows * t.width / r);
      check(weight_bytes == t.rows * 3 * bytes);
    }
  }
}
