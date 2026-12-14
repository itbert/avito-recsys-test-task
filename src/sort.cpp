#include "records.h"

int main(int, char **argv) {
  ifstream input(argv[1], ios::binary | ios::ate);
  const size_t bytes = input.tellg();
  vector<Event> rows(bytes / sizeof(Event));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char *>(rows.data()), bytes)) {
    return 1;
  }
  // Старший байт делит объявления на независимые диапазоны.
  constexpr int bucket_count = 256;
  auto bucket_for = [](const Event &event) { return uint32_t(event.item) >> 24; };
  vector<size_t> boundaries(bucket_count + 1);
  for (const auto &event : rows) {
    ++boundaries[bucket_for(event) + 1];
  }
  for (int i = 1; i <= bucket_count; ++i) {
    boundaries[i] += boundaries[i - 1];
  }

  auto next = boundaries;
  for (int i = 0; i < bucket_count; ++i) {
    while (next[i] < boundaries[i + 1]) {
      auto &event = rows[next[i]];
      const auto target = bucket_for(event);
      if (target == static_cast<unsigned>(i)) {
        ++next[i];
      } else {
        swap(event, rows[next[target]++]);
      }
    }
  }
  auto sort_key = [](const Event &event) {
    return tie(event.item, event.t, event.type, event.user, event.category,
               event.region, event.loc);
  };
  parallel(bucket_count, [&](int i) {
    sort(rows.begin() + boundaries[i], rows.begin() + boundaries[i + 1],
         [&](const Event &a, const Event &b) { return sort_key(a) < sort_key(b); });
  });
  ofstream output(argv[2], ios::binary);
  return !output.write(reinterpret_cast<const char *>(rows.data()), bytes);
}
