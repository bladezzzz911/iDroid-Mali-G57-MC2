// SPDX-License-Identifier: GPL-3.0-or-later
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <future>
#include <pthread.h>
#include <signal.h>
#include <thread>
#include <unistd.h>

#include "../../gpu/host/display_fence_wait.hpp"

using namespace std::chrono_literals;

static std::atomic<int> g_sigusr1_count{0};

static void on_sigusr1(int) {
  g_sigusr1_count.fetch_add(1, std::memory_order_relaxed);
}

static void test_poll() {
  // Invalid / negative descriptors must fail immediately without sleeping.
  const auto t0 = std::chrono::steady_clock::now();
  assert(wait_display_fence(-1, 50ms) == -1);
  assert(std::chrono::steady_clock::now() - t0 < 40ms);

  int fds[2];
  assert(pipe(fds) == 0);
  // Zero and negative timeouts must not block indefinitely.
  assert(wait_display_fence(fds[0], 0ms) == 0);
  assert(wait_display_fence(fds[0], -5ms) == 0);
  assert(wait_display_fence(fds[0], 5ms) == 0);
  assert(write(fds[1], "x", 1) == 1);
  assert(wait_display_fence(fds[0], 5ms) == 1);
  close(fds[0]);
  assert(wait_display_fence(fds[0], 5ms) == -1);
  close(fds[1]);
}

static void test_eintr_bounded_timeout() {
  struct sigaction sa = {};
  sa.sa_handler = on_sigusr1;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;  // intentionally no SA_RESTART
  struct sigaction old_sa = {};
  assert(sigaction(SIGUSR1, &sa, &old_sa) == 0);

  int fds[2];
  assert(pipe(fds) == 0);

  // 1) Repeated EINTR must not restart the timeout deadline.
  g_sigusr1_count.store(0, std::memory_order_relaxed);
  std::atomic<bool> stop{false};
  const pthread_t waiter = pthread_self();
  std::thread kicker([&] {
    while (!stop.load(std::memory_order_relaxed)) {
      pthread_kill(waiter, SIGUSR1);
      std::this_thread::sleep_for(2ms);
    }
  });
  const auto start = std::chrono::steady_clock::now();
  const int r = wait_display_fence(fds[0], 30ms);
  const auto elapsed = std::chrono::steady_clock::now() - start;
  stop.store(true, std::memory_order_relaxed);
  kicker.join();
  assert(r == 0);
  assert(elapsed < 200ms);
  assert(g_sigusr1_count.load(std::memory_order_relaxed) > 0);

  // 2) EINTR followed by signalling before deadline must still return 1.
  g_sigusr1_count.store(0, std::memory_order_relaxed);
  std::thread signaler([&] {
    std::this_thread::sleep_for(5ms);
    pthread_kill(waiter, SIGUSR1);
    std::this_thread::sleep_for(5ms);
    assert(write(fds[1], "x", 1) == 1);
  });
  assert(wait_display_fence(fds[0], 200ms) == 1);
  signaler.join();

  close(fds[0]);
  close(fds[1]);
  assert(sigaction(SIGUSR1, &old_sa, nullptr) == 0);
}

static void test_current() {
  std::mutex lock;
  DisplayFenceWaits waits;
  int reader = 0;
  std::unique_lock<std::mutex> hold(lock);
  auto result = waits.wait(hold, &reader, [] { return 1; });
  assert(hold.owns_lock() && result.current && result.status == 1);
  result = waits.wait(hold, &reader, [] { return 0; });
  assert(hold.owns_lock() && result.current && result.status == 0);
  waits.wait_idle(hold, &reader);
}

static void test_surface_toggle_invalidates() {
  std::mutex lock;
  DisplayFenceWaits waits;
  int reader = 0;
  std::promise<void> entered, resume;
  auto resume_f = resume.get_future();
  std::thread frame([&] {
    std::unique_lock<std::mutex> hold(lock);
    const auto result = waits.wait(hold, &reader, [&] {
      entered.set_value();
      resume_f.wait();
      return 1;
    });
    assert(hold.owns_lock() && !result.current && result.status == 1);
  });
  entered.get_future().wait();
  {
    std::lock_guard<std::mutex> hold(lock);
    // Simulate showing_: true -> false -> true while the fence wait is in flight.
    waits.invalidate();
    waits.invalidate();
  }
  resume.set_value();
  frame.join();
}

static void test_retire_and_reconnect() {
  std::mutex lock;
  DisplayFenceWaits waits;
  int reader = 0, other_reader = 0;
  std::promise<void> entered, signal, retiring;
  auto release = signal.get_future();
  bool returned = false, deleted = false;
  std::thread frame([&] {
    std::unique_lock<std::mutex> hold(lock);
    const auto result = waits.wait(hold, &reader, [&] {
      entered.set_value();
      release.wait();
      return 1;
    });
    assert(hold.owns_lock() && !result.current && result.status == 1);
    assert(!deleted);
    returned = true;  // represents returning the acquired image under the display lock
  });
  entered.get_future().wait();
  {
    // Release acknowledgements and connection changes must make progress even while
    // the fence is blocked. A try_lock fails immediately on the old locking design.
    std::unique_lock<std::mutex> hold(lock, std::try_to_lock);
    assert(hold.owns_lock());
    waits.invalidate();
    waits.wait_idle(hold, &other_reader);
  }
  std::thread retire([&] {
    std::unique_lock<std::mutex> hold(lock);
    retiring.set_value();
    waits.wait_idle(hold, &reader);
    assert(returned);
    deleted = true;
  });
  retiring.get_future().wait();
  {
    std::unique_lock<std::mutex> hold(lock);
    assert(!deleted && !returned);
  }
  signal.set_value();
  frame.join();
  retire.join();
  assert(returned && deleted);
}

static void test_multiple_concurrent_waits_retire() {
  std::mutex lock;
  DisplayFenceWaits waits;
  int reader = 0;
  std::promise<void> entered1, entered2, signal1, signal2, retiring;
  auto release1 = signal1.get_future();
  auto release2 = signal2.get_future();
  int returned = 0;
  bool deleted = false;

  auto run_waiter = [&](std::promise<void>& entered, std::future<void>& release) {
    std::unique_lock<std::mutex> hold(lock);
    const auto result = waits.wait(hold, &reader, [&] {
      entered.set_value();
      release.wait();
      return 1;
    });
    assert(hold.owns_lock() && !result.current && result.status == 1);
    assert(!deleted);
    ++returned;
  };

  std::thread w1(run_waiter, std::ref(entered1), std::ref(release1));
  std::thread w2(run_waiter, std::ref(entered2), std::ref(release2));
  entered1.get_future().wait();
  entered2.get_future().wait();

  std::thread retire([&] {
    std::unique_lock<std::mutex> hold(lock);
    waits.invalidate();
    retiring.set_value();
    waits.wait_idle(hold, &reader);
    assert(returned == 2);
    deleted = true;
  });
  retiring.get_future().wait();

  signal1.set_value();
  w1.join();
  {
    std::lock_guard<std::mutex> hold(lock);
    assert(returned == 1 && !deleted);
  }
  signal2.set_value();
  w2.join();
  retire.join();
  assert(returned == 2 && deleted);
}

int main() {
  test_poll();
  test_eintr_bounded_timeout();
  test_current();
  test_surface_toggle_invalidates();
  for (int i = 0; i < 100; ++i) test_retire_and_reconnect();
  for (int i = 0; i < 50; ++i) test_multiple_concurrent_waits_retire();
  puts("displayfencewaittest: passed");
}
