// A team of threads for the loops of one call. It lives as long as the object, so nothing is left running between calls or after a fork.
#pragma once
#include <algorithm>
#include <atomic>
#include <system_error>
#include <thread>
#include <vector>

class Team {
  std::vector<std::thread> crew;
  std::atomic<unsigned> round{0};  // goes up when there is work, and once more at the end
  std::atomic<int> busy{0}, next{0};
  void (*job)(void*, int, int) = nullptr; // job(what, item, worker)
  void* what = nullptr;
  int items = 0;
  bool over = false;

  static void pause() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
  }
  // loops of a sampler follow each other within microseconds: look a while before going to sleep
  template <class T> static void await_change(std::atomic<T>& a, T old, bool spin) {
    for (int i = 0; spin && i < 4000; i++) {
      if (a.load(std::memory_order_acquire) != old) return;
      pause();
    }
    a.wait(old, std::memory_order_acquire);
  }
  void work(int me) {
    for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < items;) job(what, i, me);
  }

public:
  const bool spin;
  explicit Team(int n) : spin(n <= (int)std::max(1u, std::thread::hardware_concurrency())) {
    crew.reserve(std::max(n - 1, 0));
    try {
      for (int k = 1; k < n; k++)
        crew.emplace_back([this, k] {
          for (unsigned seen = 0;;) {
            while (round.load(std::memory_order_acquire) == seen) await_change(round, seen, spin);
            seen++;
            if (over) return;
            work(k);
            if (busy.fetch_sub(1, std::memory_order_acq_rel) == 1) busy.notify_one();
          }
        });
    } catch (const std::system_error&) { // no more threads to be had: go on with those there are
    }
  }
  Team(const Team&) = delete;
  ~Team() {
    over = true;
    round.fetch_add(1, std::memory_order_release);
    round.notify_all();
    for (std::thread& t : crew) t.join();
  }
  int size() const { return 1 + (int)crew.size(); }
  // f(item, worker) for items 0 to n - 1, each once
  template <class Fn> void each(int n, Fn&& f) {
    if (crew.empty() || n < 2) {
      for (int i = 0; i < n; i++) f(i, 0);
      return;
    }
    job = [](void* g, int i, int me) { (*(std::remove_reference_t<Fn>*)g)(i, me); };
    what = (void*)&f;
    items = n;
    next.store(0, std::memory_order_relaxed);
    busy.store((int)crew.size(), std::memory_order_relaxed);
    round.fetch_add(1, std::memory_order_release);
    round.notify_all();
    work(0);
    for (int b; (b = busy.load(std::memory_order_acquire)) > 0;) await_change(busy, b, spin);
  }
};
