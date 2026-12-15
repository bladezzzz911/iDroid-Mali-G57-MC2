// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <vector>

// 1: signalled, 0: timed out, -1: error. EINTR must not restart the timeout.
inline int wait_display_fence(int fd, std::chrono::milliseconds timeout = std::chrono::milliseconds(200)) {
  if (fd < 0) return -1;
  auto clamp_ms = [](int64_t raw) -> int {
    if (raw <= 0) return 0;
    return raw > INT_MAX ? INT_MAX : static_cast<int>(raw);
  };
  const auto now = std::chrono::steady_clock::now();
  const auto clamped_timeout = timeout.count() <= 0 ? std::chrono::milliseconds(0) : timeout;
  const auto deadline = now + clamped_timeout;
  int ms = clamp_ms(clamped_timeout.count());
  for (;;) {
    pollfd p = {fd, POLLIN, 0};
    const int n = poll(&p, 1, ms);
    if (n > 0) return (p.revents & POLLIN) && !(p.revents & (POLLERR | POLLNVAL)) ? 1 : -1;
    if (n == 0 || errno != EINTR) return n;
    const auto left = deadline - std::chrono::steady_clock::now();
    if (left <= std::chrono::steady_clock::duration::zero()) return 0;
    ms = clamp_ms(std::chrono::ceil<std::chrono::milliseconds>(left).count());
  }
}

// All state is guarded by the caller's display mutex. A reader can be deleted only
// after it is no longer reachable by callbacks and its unlocked waits have returned.
class DisplayFenceWaits {
 public:
  struct Result { int status; bool current; };

  template <typename Wait>
  Result wait(std::unique_lock<std::mutex>& hold, const void* reader, Wait wait_fence) {
    const uint64_t generation = generation_;
    pending_.push_back(reader);
    hold.unlock();
    const int status = wait_fence();
    hold.lock();
    if (auto it = std::find(pending_.begin(), pending_.end(), reader); it != pending_.end()) {
      pending_.erase(it);
    }
    if (idle_waiters_ > 0 && std::find(pending_.begin(), pending_.end(), reader) == pending_.end()) {
      idle_.notify_all();
    }
    // The caller still holds the mutex, so it can return the acquired image before
    // a retiring reader is deleted, or publish it to the still-current connection.
    return {status, generation == generation_};
  }

  void invalidate() { ++generation_; }

  void wait_idle(std::unique_lock<std::mutex>& hold, const void* reader) {
    ++idle_waiters_;
    idle_.wait(hold, [&] {
      return std::find(pending_.begin(), pending_.end(), reader) == pending_.end();
    });
    --idle_waiters_;
  }

 private:
  uint64_t generation_ = 0;
  size_t idle_waiters_ = 0;
  std::vector<const void*> pending_;
  std::condition_variable idle_;
};
