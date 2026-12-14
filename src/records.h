#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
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
constexpr Time hour = 3'600'000'000LL;
constexpr Time day = 24 * hour;
struct Event {
  int category, region, user, item, loc, type;
  Time t;
};
static_assert(sizeof(Event) == 32);
template <class Fn> void parallel(int task_count, Fn run_task) {
  constexpr int worker_count = 5;
  atomic<int> next{0};
  vector<thread> workers;
  workers.reserve(worker_count);
  for (int i = 0; i < worker_count; ++i) {
    workers.emplace_back([&] {
      for (int task = next++; task < task_count; task = next++) {
        run_task(task);
      }
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }
}
