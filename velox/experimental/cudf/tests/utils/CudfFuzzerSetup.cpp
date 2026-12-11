/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/tests/utils/CudfFuzzerSetup.h"

#include "velox/exec/Task.h"

#include <folly/Synchronized.h>
#include <glog/logging.h>

#include <map>

namespace facebook::velox::cudf_velox::test {

// Counts, for each operator type, the tasks that finished successfully with
// that operator. Tasks may finish on any thread.
class CudfFuzzerSetup::OperatorCounter : public exec::TaskListener {
 public:
  void onTaskCompletion(
      const std::string& /*taskUuid*/,
      const std::string& /*taskId*/,
      exec::TaskState state,
      std::exception_ptr /*error*/,
      exec::TaskStats stats) override {
    if (state != exec::TaskState::kFinished) {
      return;
    }
    const auto statsByType = stats.operatorStats();
    numTasksByOperator_.withWLock([&](auto& numTasksByOperator) {
      for (const auto& [operatorType, _] : statsByType) {
        ++numTasksByOperator[operatorType];
      }
    });
  }

  void logCounts() const {
    LOG(INFO) << "Number of tasks that ran each operator:";
    numTasksByOperator_.withRLock([](const auto& numTasksByOperator) {
      for (const auto& [operatorType, numTasks] : numTasksByOperator) {
        LOG(INFO) << "  " << operatorType << ": " << numTasks;
      }
    });
  }

 private:
  folly::Synchronized<std::map<std::string, size_t>> numTasksByOperator_;
};

CudfFuzzerSetup::CudfFuzzerSetup(std::optional<int32_t> gpuBatchSizeRows) {
  auto& config = CudfConfig::getInstance();
  config.allowCpuFallback = true;
  if (gpuBatchSizeRows.has_value()) {
    savedGpuBatchSizeRows_ = config.gpuBatchSizeRows;
    config.gpuBatchSizeRows = *gpuBatchSizeRows;
  }
  registerCudf();
  operatorCounter_ = std::make_shared<OperatorCounter>();
  VELOX_CHECK(exec::registerTaskListener(operatorCounter_));
}

CudfFuzzerSetup::~CudfFuzzerSetup() {
  if (!exec::unregisterTaskListener(operatorCounter_)) {
    LOG(ERROR) << "Failed to unregister cuDF fuzzer operator counter.";
  }
  operatorCounter_->logCounts();
  operatorCounter_.reset();
  unregisterCudf();
  if (savedGpuBatchSizeRows_.has_value()) {
    CudfConfig::getInstance().gpuBatchSizeRows = *savedGpuBatchSizeRows_;
  }
}

} // namespace facebook::velox::cudf_velox::test
