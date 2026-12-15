#include "records.h"
#include <functional>
#include <mutex>

using Clock = chrono::steady_clock;
struct Action {
  Time t;
  int user, item, type;
};
struct Item {
  int id, loc;
  float views = 0, favs = 0, msg = 0, users = 0, recent = 0, v24 = 0, m24 = 0,
        f24 = 0, v6 = 0, m6 = 0, first = 0, last = 999, hot = 0;
  float v1 = 0, v3 = 0, f6 = 0, m72 = 0, v72 = 0, lastmsg = 999, lastfav = 999,
        visitors24 = 0;
  float delayed = 0, instant = 0, repeat = 0, previous = 999;
  vector<int> postings;
};
struct Group {
  vector<Item> items;
  vector<Action> past, future, requests;
};
struct Signal {
  float views = 0, favs = 0, last = 999, first = 0, kind = 0, position = 0;
  float co = 0, near = 0, forward = 0, intent = 0, multi = 0, similar = 0,
        weighted = 0;
  float score = 0, poprank = 0, localrank = 0;
  float dwell = 0, total = 0, favAge = 999, views24 = 0;
  float support = 0, edges = 0, recent = 0, transitions = 0, favEdges = 0,
        close = 0, common = 0, deep = 0;
  int visitor = -1, lastSeed = -1;
};
struct Candidate {
  int id, label;
  float x[84];
};
struct Info {
  int request, user, anchor, category, region, size, activity, age, truth,
      viewed, faved, n, micros, cold, excluded;
};
struct Result {
  Info info;
  vector<Candidate> candidates;
};
Time cutoff;
string mode;
int pool;
bool train, serve;
int bucket = 0;
unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  x *= 0x846ca68b;
  return x ^ (x >> 16);
}

// Все события объявления относим к его микрокатегории и региону на момент среза.
void ingest(map<pair<int, int>, Group> &groups, const vector<Event> &rows) {
  const Event *meta = nullptr;
  for (auto &e : rows) {
    if (e.type == 0) {
      if (serve)
        meta = &e;
    } else if (!serve && e.type <= 3 && e.t < cutoff)
      meta = &e;
  }
  if (!meta || meta->region == 0)
    return;
  auto &g = groups[{meta->category, meta->region}];
  int idx = g.items.size();
  g.items.push_back({meta->item, meta->loc});
  for (auto &e : rows) {
    Action a{e.t, e.user, idx, e.type};
    if (e.type > 3) {
      if (serve)
        g.requests.push_back(a);
    } else if (e.type && e.t < cutoff)
      g.past.push_back(a);
    else if (!serve && e.type == 3 && e.t < cutoff + day)
      g.future.push_back(a);
  }
}
auto load(string file) {
  map<pair<int, int>, Group> groups;
  ifstream in(file, ios::binary);
  if (!in)
    throw runtime_error("missing sorted data");
  vector<Event> buf(1 << 17), rows;
  while (in) {
    in.read((char *)buf.data(), buf.size() * sizeof(Event));
    for (size_t i = 0; i < in.gcount() / sizeof(Event); ++i) {
      auto &e = buf[i];
      if (!rows.empty() && rows.back().item != e.item) {
        ingest(groups, rows);
        rows.clear();
      }
      rows.push_back(e);
    }
  }
  if (!rows.empty())
    ingest(groups, rows);
  return groups;
}
float hours(Time delta) { return double(delta) / hour; }
void build(Group &g) {
  auto &h = g.past;
  sort(h.begin(), h.end(), [](auto &a, auto &b) {
    return tie(a.user, a.t, a.item, a.type) < tie(b.user, b.t, b.item, b.type);
  });
  for (int j = 0; j < (int)h.size(); ++j) {
    auto &a = h[j];
    auto &i = g.items[a.item];
    float age = hours(cutoff - a.t);
    {
      bool seen = !i.postings.empty() && h[i.postings.back()].user == a.user;
      float prev = seen ? hours(cutoff - h[i.postings.back()].t) : 999;
      if (age <= 24 && prev > 24)
        i.visitors24++;
      if (a.type == 1) {
        i.v1 += age <= 1;
        i.v3 += age <= 3;
        i.v72 += age <= 72;
        i.repeat += seen;
      } else if (a.type == 2) {
        i.lastfav = min(i.lastfav, age);
        i.f6 += age <= 6;
      } else {
        i.lastmsg = min(i.lastmsg, age);
        i.m72 += age <= 72;
        i.delayed += seen && prev - age > .5f;
        i.instant += seen && prev - age <= .5f;
      }
      if (age < i.last)
        i.previous = i.last;
      else
        i.previous = min(i.previous, age);
    }
    if (i.postings.empty() || h[i.postings.back()].user != a.user) {
      i.postings.push_back(j);
      i.users++;
    } else
      i.postings.back() = j;
    i.views += a.type == 1;
    i.favs += a.type == 2;
    i.msg += a.type == 3;
    i.first = max(i.first, age);
    i.last = min(i.last, age);
    i.recent += expf(-age / 48) * (a.type == 3 ? 7 : a.type == 2 ? 3 : 1);
    if (age <= 24) {
      i.v24 += a.type == 1;
      i.m24 += a.type == 3;
      i.f24 += a.type == 2;
    }
    if (age <= 6) {
      i.v6 += a.type == 1;
      i.m6 += a.type == 3;
    }
  }
  for (auto &i : g.items)
    i.hot = i.recent * (i.msg + 2) / (i.views + 25);
}
void graph(const Group &g, int seed, int user, float weight,
           unordered_map<int, Signal> &signals) {
  auto &h = g.past;
  auto &posts = g.items[seed].postings;
  int stride = max(1, int(posts.size() + 499) / 500);
  for (int k = 0; k < (int)posts.size(); k += stride) {
    int p = posts[k];
    auto &a = h[p];
    if (a.user == user)
      continue;
    // Чем больше общих объявлений в истории, тем выше вес посетителя.
    int overlap = 0, events = 0;
    {
      for (int j = max(0, p - 25); j <= min((int)h.size() - 1, p + 25); j++) {
        auto &b = h[j];
        if (b.user != a.user || abs(b.t - a.t) > 2 * day)
          continue;
        ++events;
        auto it = signals.find(b.item);
        if (it != signals.end() && it->second.kind)
          ++overlap;
      }
    }
    float neighbor = weight * (1 + log1pf(overlap)) / sqrtf(events + 2);
    for (int j = max(0, p - 25); j <= min((int)h.size() - 1, p + 25); j++) {
      auto &b = h[j];
      if (b.user != a.user || b.item == seed || abs(b.t - a.t) > 2 * day)
        continue;
      auto &s = signals[b.item];
      float proximity = 1 / (1 + hours(abs(b.t - a.t)) * 4);
      if (s.visitor != p) {
        {
          if (s.lastSeed != seed) {
            s.support++;
            s.lastSeed = seed;
          }
          s.edges += neighbor;
          s.recent += neighbor * expf(-hours(cutoff - b.t) / 36);
          s.common = max(s.common, float(overlap));
        }
        s.visitor = p;
        s.multi += weight;
        if (weight == 1) {
          s.co++;
          s.weighted += expf(-hours(cutoff - a.t) / 120);
        }
      }
      {
        s.transitions += neighbor * (b.type == 3) * (1 + (b.t > a.t));
        s.favEdges += neighbor * (b.type == 2);
        s.close += neighbor / (1 + abs(j - p));
        s.deep += neighbor * (a.type > 1);
      }
      if (weight == 1) {
        s.near += proximity;
        s.forward += (b.t > a.t && b.type == 3);
        s.intent += b.type > 1;
      }
    }
  }
}
// Повторяем поиск по нескольким соседям с недавними событиями.
void expand_neighbors(const Group &g, const Item &anchor, int user,
                      const unordered_set<int> &banned,
                      unordered_map<int, float> &local_recent,
                      unordered_map<int, Signal> &signals) {
  vector<pair<float, int>> pivots;
  for (const auto &[index, signal] : signals) {
    const auto &item = g.items[index];
    if (signal.kind || item.users < 3 || item.last > 24 || banned.count(index))
      continue;

    float activity = (1 + log1pf(item.visitors24)) * expf(-item.last / 16);
    float affinity =
        1 + (item.loc == anchor.loc) + log1pf(local_recent[item.loc]);
    float link = signal.edges + 3 * signal.recent + 2 * signal.close +
                 signal.transitions + signal.favEdges;
    float confidence =
        link * affinity * activity * sqrtf(signal.support) / (12 + item.users);
    pivots.emplace_back(-confidence, index);
  }
  int count = min(4, int(pivots.size()));
  partial_sort(pivots.begin(), pivots.begin() + count, pivots.end());
  for (int position = 0; position < count; ++position) {
    float weight = .2f / (1 + .3f * position);
    graph(g, pivots[position].second, user, weight, signals);
  }
}

vector<Result> solve(Group &g, int cat, int region,
                     const function<void(const vector<Result> &)> &emit) {
  vector<Result> results;
  if (serve && g.requests.empty())
    return results;
  build(g);
  auto &h = g.past;
  auto &items = g.items;
  unordered_map<int, vector<int>> labels;
  for (auto &a : g.future)
    labels[a.user].push_back(a.item);
  unordered_map<int, vector<int>> local;
  vector<int> popular;
  for (int i = 0; i < (int)items.size(); i++)
    popular.push_back(i);
  sort(popular.begin(), popular.end(), [&](int a, int b) {
    return items[a].hot == items[b].hot ? items[a].id < items[b].id
                                        : items[a].hot > items[b].hot;
  });
  for (int i : popular)
    local[items[i].loc].push_back(i);
  if (!serve) {
    for (int j = 0; j < (int)h.size();) {
      int start = j, user = h[j].user;
      while (j < (int)h.size() && h[j].user == user)
        j++;
      // Для оценки выбираем покупателей по хешу, независимо от целей.
      if (train ? !labels.count(user) : int(mix(user) % 10) != bucket)
        continue;
      for (int k = j - 1; k >= start && h[k].t >= cutoff - 6 * hour; k--)
        if (h[k].type == 1) {
          g.requests.push_back(h[k]);
          break;
        }
    }
  }
  for (auto q : g.requests) {
    auto t0 = Clock::now();
    auto begin = lower_bound(h.begin(), h.end(), q.user,
                             [](auto &a, int u) { return a.user < u; });
    auto end = begin;
    unordered_map<int, Signal> signals;
    unordered_map<int, int> affinity;
    unordered_set<int> banned{q.item};
    vector<int> seeds{q.item};
    float recentActions = 0, recentMessages = 0, lastContact = 999, allFav = 0;
    unordered_map<int, float> localRecent;
    while (end != h.end() && end->user == q.user) {
      auto &a = *end++;
      auto &s = signals[a.item];
      s.views += a.type == 1;
      s.favs += a.type == 2;
      s.first = max(s.first, hours(cutoff - a.t));
      s.last = hours(cutoff - a.t);
      s.kind = a.type;
      {
        if (a.type == 2) {
          s.favAge = s.last;
          allFav++;
        }
        if (a.type == 3)
          lastContact = s.last;
        if (s.last <= 24) {
          recentActions++;
          recentMessages += a.type == 3;
          localRecent[items[a.item].loc]++;
          s.views24 += a.type == 1;
        }
        if (a.type == 1 && end != h.end() && end->user == q.user) {
          float seconds = (end->t - a.t) / 1e6;
          if (seconds <= 900) {
            s.dwell = max(s.dwell, seconds);
            s.total += seconds;
          }
        }
      }
      affinity[items[a.item].loc]++;
      if (a.type == 3)
        banned.insert(a.item);
    }
    for (auto it = end; it != begin;) {
      --it;
      auto &s = signals[it->item];
      if (!s.position)
        s.position = end - it;
      if (seeds.size() < 8 &&
          find(seeds.begin(), seeds.end(), it->item) == seeds.end())
        seeds.push_back(it->item);
    }
    auto &anchor = items[q.item];
    {
      for (int i = 0; i < (int)seeds.size(); i++)
        graph(g, seeds[i], q.user, 1.f / (1 + i), signals);
    }
    if ((mode == "twohop" || mode == "twohoptrain") && anchor.msg > 0)
      expand_neighbors(g, anchor, q.user, banned, localRecent, signals);
    int rank = 0;
    for (int i : popular)
      if (!banned.count(i)) {
        signals[i].poprank = ++rank;
        if (rank == pool)
          break;
      }
    rank = 0;
    for (int i : local[anchor.loc])
      if (!banned.count(i)) {
        signals[i].localrank = ++rank;
        if (rank == pool)
          break;
      }
    vector<int> candidates;
    for (auto &[i, s] : signals) {
      if (banned.count(i))
        continue;
      auto &item = items[i];
      s.similar = (s.multi + .4f * s.near + 2 * s.forward + .45f * s.intent) /
                  sqrtf(6 + item.users);
      float personal =
          s.kind ? (8 + 4 * s.favs + log1pf(s.views)) / (1 + .08f * s.last) : 0;
      float pop = s.poprank ? 1 / (5 + s.poprank) : 0;
      float loc = s.localrank ? 1 / (5 + s.localrank) : 0;
      {
        float demand = log1pf(item.v24 + 3 * item.f24 + 6 * item.m24);
        float active = (.15f + demand) * expf(-item.last / 48);
        float geo =
            1 + log1pf(localRecent[item.loc]) + (item.loc == anchor.loc);
        float matching = (s.edges + 2 * s.recent + 2 * s.transitions +
                          s.favEdges + 2 * s.close) /
                         sqrtf(4 + item.users);
        s.score = personal * 5 + active * geo * (matching + .35f * s.similar) +
                  2 * pop + 3 * loc;
      }
      candidates.push_back(i);
    }
    auto better = [&](int a, int b) {
      float x = signals.at(a).score, y = signals.at(b).score;
      return x == y ? items[a].id < items[b].id : x > y;
    };
    int n = min(pool, (int)candidates.size());
    partial_sort(candidates.begin(), candidates.begin() + n, candidates.end(),
                 better);
    candidates.resize(n);
    if (n != min(pool, int(items.size() - banned.size())))
      throw runtime_error("backfill");
    Result result;
    auto &info = result.info;
    info = {q.type - 4,
            q.user,
            anchor.id,
            cat,
            region,
            int(items.size()),
            int(end - begin),
            int((cutoff - q.t) / 1000000),
            0,
            0,
            0,
            n,
            0,
            int(anchor.users <= 1),
            int(banned.size())};
    for (int k = 0; k < n; k++) {
      int i = candidates[k];
      auto &b = items[i];
      auto &s = signals.at(i);
      if (banned.count(i))
        throw runtime_error("eligibility");
      float same = b.loc == anchor.loc;
      result.candidates.push_back(
          {b.id,
           0,
           {b.views,
            b.favs,
            b.msg,
            b.users,
            b.recent,
            b.v24,
            b.m24,
            b.f24,
            b.v6,
            b.m6,
            b.first,
            b.last,
            b.hot,
            (b.msg + 1) / (b.views + 20),
            (b.favs + 1) / (b.views + 20),
            b.v24 / (b.views + 2),
            same,
            float(affinity[b.loc]),
            float(end - begin),
            float(items.size()),
            anchor.users,
            anchor.msg,
            hours(cutoff - q.t),
            float(banned.size()),
            s.views,
            s.favs,
            s.last,
            s.first,
            s.kind,
            s.position,
            abs(s.last - hours(cutoff - q.t)),
            s.co,
            s.near,
            s.forward,
            s.intent,
            s.multi,
            s.similar,
            s.weighted,
            s.co / sqrtf((1 + anchor.users) * (1 + b.users)),
            s.co / (b.users + 5),
            s.poprank,
            s.localrank,
            s.score,
            float(k + 1),
            float((s.poprank > 0) + (s.localrank > 0) + (s.multi > 0) +
                  (s.kind > 0)),
            b.m24 / (b.v24 + 5),
            b.recent / (1 + b.views),
            b.users / (1 + b.views),
            b.v1,
            b.v3,
            b.f6,
            b.m72,
            b.v72,
            b.lastmsg,
            b.lastfav,
            b.visitors24,
            b.delayed,
            b.instant,
            b.repeat,
            b.previous,
            (b.m72 + 1) / (b.v72 + 10),
            b.v6 / (b.v24 + 1),
            b.v24 / (b.first + 1),
            s.dwell,
            s.total,
            s.favAge,
            s.views24,
            recentActions,
            recentMessages,
            lastContact,
            allFav,
            localRecent[b.loc],
            localRecent[b.loc] / (1 + recentActions),
            s.support,
            s.edges,
            s.recent,
            s.transitions,
            s.favEdges,
            s.close,
            s.common,
            s.deep,
            s.edges / sqrtf(b.users + 1),
            s.recent / sqrtf(b.visitors24 + 1),
            s.last - lastContact}});
    }
    info.micros =
        chrono::duration_cast<chrono::microseconds>(Clock::now() - t0).count();
    // После отбора добавляем цели, в том числе оставшиеся за пределами пула.
    unordered_set<int> truth;
    if (!serve)
      for (int i : labels[q.user])
        if (!banned.count(i) && truth.insert(i).second) {
          info.truth++;
          if (signals.count(i)) {
            info.viewed += signals[i].views > 0;
            info.faved += signals[i].favs > 0;
          }
        }
    int hits = 0;
    for (int k = 0; k < n; k++)
      hits += (result.candidates[k].label = truth.count(candidates[k]));
    if (!train || hits)
      results.push_back(std::move(result));
    if (serve && results.size() >= 512) {
      emit(results);
      results.clear();
    }
  }
  return results;
}
int main(int argc, char **argv) {
  if (argc != 6 && argc != 7) {
    cerr << "Usage: engine INPUT OUTPUT_PREFIX DAY MODE POOL [BUCKET]\n";
    return 1;
  }
  cutoff = day * stoi(argv[3]);
  mode = argv[4];
  pool = stoi(argv[5]);
  bucket = argc > 6 ? stoi(argv[6]) : 0;
  serve = cutoff == 0;
  train = mode == "intenttrain" || mode == "twohoptrain";
  auto start = Clock::now();
  auto groups = load(argv[1]);
  cerr << "load " << chrono::duration<double>(Clock::now() - start).count()
       << endl;
  vector<decltype(groups.begin())> order;
  for (auto it = groups.begin(); it != groups.end(); ++it)
    order.push_back(it);
  sort(order.begin(), order.end(), [](auto a, auto b) {
    return a->second.past.size() == b->second.past.size()
               ? a->first < b->first
               : a->second.past.size() > b->second.past.size();
  });
  ofstream queries(string(argv[2]) + ".q", ios::binary),
      pairs(string(argv[2]) + ".x", ios::binary);
  mutex output_lock;
  auto write_batch = [&](const vector<Result> &batch) {
    lock_guard<mutex> lock(output_lock);
    for (auto &r : batch) {
      queries.write((const char *)&r.info, sizeof(Info));
      pairs.write((const char *)r.candidates.data(),
                  sizeof(Candidate) * r.candidates.size());
    }
  };
  vector<vector<Result>> output(order.size());
  parallel(order.size(), [&](int j) {
    auto &[key, g] = *order[j];
    auto batch = solve(g, key.first, key.second, write_batch);
    g = Group{};
    // Для обучения сохраняем порядок групп. Для CSV порядок вернём по индексу запроса.
    if (serve)
      write_batch(batch);
    else
      output[j] = std::move(batch);
  });
  if (!serve)
    for (auto &batch : output)
      write_batch(batch);
  cerr << "built " << chrono::duration<double>(Clock::now() - start).count()
       << endl;
  queries.close();
  pairs.close();
  return !queries || !pairs;
}
