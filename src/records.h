#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using Time = int64_t;
constexpr Time hour = 3600000000LL, day = 24 * hour;
struct Event {
  int category, region, user, item, loc, type;
  Time t;
};
static_assert(sizeof(Event) == 32);
template <class Fn> void parallel(int n, Fn fn) {
  atomic<int> next{0};
  vector<thread> workers;
  for (int i = 0; i < 5; ++i)
    workers.emplace_back([&] {
      for (int j; (j = next++) < n;)
        fn(j);
    });
  for (auto &w : workers)
    w.join();
}
