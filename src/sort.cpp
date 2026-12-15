#include "records.h"
int main(int argc, char **argv) {
  if (argc != 3) {
    cerr << "Usage: sort INPUT OUTPUT\n";
    return 1;
  }
  ifstream in(argv[1], ios::binary | ios::ate);
  const auto size = in.tellg();
  if (size < 0 || size % sizeof(Event) != 0) {
    cerr << "Cannot read complete event records from " << argv[1] << '\n';
    return 1;
  }
  const auto bytes = static_cast<size_t>(size);
  vector<Event> rows(bytes / sizeof(Event));
  in.seekg(0);
  if (!in.read((char *)rows.data(), bytes))
    return 1;
  auto key = [](const Event &e) { return uint32_t(e.item) >> 24; };
  vector<size_t> begin(257);
  for (auto &e : rows)
    ++begin[key(e) + 1];
  for (int i = 1; i <= 256; ++i)
    begin[i] += begin[i - 1];
  auto pos = begin;
  for (int i = 0; i < 256; ++i)
    while (pos[i] < begin[i + 1]) {
      auto &e = rows[pos[i]];
      int j = key(e);
      if (i == j)
        ++pos[i];
      else
        swap(e, rows[pos[j]++]);
    }
  parallel(256, [&](int i) {
    sort(rows.begin() + begin[i], rows.begin() + begin[i + 1],
         [](auto &a, auto &b) {
           return tie(a.item, a.t, a.type, a.user, a.category, a.region,
                      a.loc) <
                  tie(b.item, b.t, b.type, b.user, b.category, b.region, b.loc);
         });
  });
  ofstream out(argv[2], ios::binary);
  out.write(reinterpret_cast<const char *>(rows.data()), bytes);
  out.close();
  return !out;
}
