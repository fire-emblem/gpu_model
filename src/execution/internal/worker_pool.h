#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace gpu_model {

/// Default multi-threaded functional worker count: 90% of the hardware
/// threads, at least one.
uint32_t DefaultFunctionalParallelWorkerCount();

/// Process-wide, lazily sized worker pool shared by execution engines.
///
/// Engines submit one task per worker per launch; the pool grows on demand and
/// outlives individual launches. ISA-agnostic: tasks are opaque closures.
class GlobalFunctionalWorkerPool {
 public:
  static GlobalFunctionalWorkerPool& Instance();

  /// Grows the pool to at least `desired` workers. Never shrinks.
  void EnsureWorkerCount(uint32_t desired);

  /// Queues a task and returns a future for its completion.
  std::future<void> Submit(std::function<void()> task);

  GlobalFunctionalWorkerPool(const GlobalFunctionalWorkerPool&) = delete;
  GlobalFunctionalWorkerPool& operator=(const GlobalFunctionalWorkerPool&) =
      delete;

 private:
  explicit GlobalFunctionalWorkerPool(uint32_t initial_workers);
  ~GlobalFunctionalWorkerPool();

  void WorkerLoop();

  std::mutex mutex_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::vector<std::thread> workers_;
  std::queue<std::packaged_task<void()>> tasks_;
};

}  // namespace gpu_model
