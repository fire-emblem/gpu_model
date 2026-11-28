#include "execution/internal/worker_pool.h"

#include <algorithm>
#include <utility>

namespace gpu_model {

uint32_t DefaultFunctionalParallelWorkerCount() {
  const uint32_t cpu_count = std::max(1u, std::thread::hardware_concurrency());
  return std::max(1u, (cpu_count * 9u) / 10u);
}

GlobalFunctionalWorkerPool& GlobalFunctionalWorkerPool::Instance() {
  static GlobalFunctionalWorkerPool pool(DefaultFunctionalParallelWorkerCount());
  return pool;
}

void GlobalFunctionalWorkerPool::EnsureWorkerCount(uint32_t desired) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (desired <= workers_.size()) {
    return;
  }
  for (size_t i = workers_.size(); i < desired; ++i) {
    workers_.emplace_back([this] { WorkerLoop(); });
  }
}

std::future<void> GlobalFunctionalWorkerPool::Submit(
    std::function<void()> task) {
  std::packaged_task<void()> packaged(std::move(task));
  auto future = packaged.get_future();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    tasks_.push(std::move(packaged));
  }
  cv_.notify_one();
  return future;
}

GlobalFunctionalWorkerPool::~GlobalFunctionalWorkerPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto& worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

GlobalFunctionalWorkerPool::GlobalFunctionalWorkerPool(
    uint32_t initial_workers) {
  workers_.reserve(initial_workers);
  for (uint32_t i = 0; i < initial_workers; ++i) {
    workers_.emplace_back([this] { WorkerLoop(); });
  }
}

void GlobalFunctionalWorkerPool::WorkerLoop() {
  while (true) {
    std::packaged_task<void()> task;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] { return stop_ || !tasks_.empty(); });
      if (stop_ && tasks_.empty()) {
        return;
      }
      task = std::move(tasks_.front());
      tasks_.pop();
    }
    task();
  }
}

}  // namespace gpu_model
