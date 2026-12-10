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
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/connectors/hive/CudfHiveTimestamp.h"
#include "velox/experimental/cudf/exec/GpuResources.h"
#include "velox/experimental/cudf/expression/TimestampValidation.h"

#include "velox/common/base/Exceptions.h"
#include "velox/functions/lib/string/StringImpl.h"

#include <cudf/datetime.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_set>
#include <utility>

namespace facebook::velox::cudf_velox::connector::hive {

namespace {

cudf::datetime::rounding_frequency floorFrequencyForPrecision(
    uint8_t precision) {
  switch (precision) {
    case 3:
      return cudf::datetime::rounding_frequency::MILLISECOND;
    case 6:
      return cudf::datetime::rounding_frequency::MICROSECOND;
    default:
      VELOX_FAIL("Unsupported reader timestamp precision: {}", precision);
  }
}

std::unique_ptr<cudf::column> normalizeTimestampLeaf(
    cudf::column_view view,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  const auto sourceDigits =
      TimestampValidator(view.type().id()).precisionDigits();
  const auto targetDigits =
      TimestampValidator(targetType.id()).precisionDigits();
  const bool needCast = view.type() != targetType;
  const bool needFloor = precision < targetDigits && precision < sourceDigits;
  if (!needCast && !needFloor) {
    return nullptr;
  }
  std::unique_ptr<cudf::column> result;
  if (needCast) {
    result = cudf::cast(
        view, targetType, stream, withTempMr(needFloor ? get_temp_mr() : mr));
  }
  if (needFloor) {
    result = cudf::datetime::floor_datetimes(
        result ? result->view() : view,
        floorFrequencyForPrecision(precision),
        stream,
        withTempMr(mr));
  }
  return result;
}

} // namespace

int64_t rowGroupOffset(const cudf::io::parquet::RowGroup& rowGroup) {
  if (rowGroup.file_offset.has_value()) {
    return rowGroup.file_offset.value();
  }
  if (rowGroup.columns.front().file_offset != 0) {
    return rowGroup.columns.front().file_offset;
  }
  const auto& column = rowGroup.columns.front().meta_data;
  return column.dictionary_page_offset != 0
      ? std::min(column.dictionary_page_offset, column.data_page_offset)
      : column.data_page_offset;
}

cudf::type_id constantTimestampType() {
  return CudfConfig::getInstance().timestampUnit;
}

void checkParquetTimestampStats(
    const cudf::io::parquet::FileMetaData& meta,
    const std::string& filePath,
    uint64_t splitStart,
    uint64_t splitSize,
    const std::vector<std::string>& readColumnNames,
    bool caseInsensitiveColumnNames,
    cudf::type_id targetUnit) {
  const TimestampValidator targetValidator(targetUnit);
  const auto targetDigits = targetValidator.precisionDigits();
  // Only MILLIS (3) or MICROS (6) can be scaled up to a finer unit.
  if (targetDigits <= 3 || meta.schema.empty()) {
    return;
  }

  std::unordered_set<std::string> readSet;
  readSet.reserve(readColumnNames.size());
  for (const auto& name : readColumnNames) {
    readSet.insert(
        caseInsensitiveColumnNames
            ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
            : name);
  }

  struct CheckedColumn {
    size_t leafIndex;
    std::string path;
    int64_t scale;
  };
  std::vector<CheckedColumn> checkedColumns;

  using ParquetType = cudf::io::parquet::Type;
  using ConvertedType = cudf::io::parquet::ConvertedType;

  size_t leafIndex = 0;
  auto collectLeaves = [&](auto&& self,
                           int32_t schemaIdx,
                           const std::string& path,
                           bool isRead) -> void {
    const auto& elem = meta.schema[schemaIdx];
    if (elem.children_idx.empty()) {
      if (isRead && elem.type == ParquetType::INT64) {
        std::optional<cudf::type_id> fileUnit;
        if (elem.logical_type.has_value()) {
          const auto& logical = *elem.logical_type;
          if (logical.is_timestamp_millis()) {
            fileUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
          } else if (logical.is_timestamp_micros()) {
            fileUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
          } else if (logical.is_timestamp_nanos()) {
            fileUnit = cudf::type_id::TIMESTAMP_NANOSECONDS;
          }
        } else if (elem.converted_type == ConvertedType::TIMESTAMP_MILLIS) {
          fileUnit = cudf::type_id::TIMESTAMP_MILLISECONDS;
        } else if (elem.converted_type == ConvertedType::TIMESTAMP_MICROS) {
          fileUnit = cudf::type_id::TIMESTAMP_MICROSECONDS;
        }
        if (fileUnit.has_value()) {
          const auto fileDigits =
              TimestampValidator(*fileUnit).precisionDigits();
          if (fileDigits < targetDigits) {
            int64_t scale = 1;
            for (uint8_t d = fileDigits; d < targetDigits; d += 3) {
              scale *= 1'000;
            }
            checkedColumns.push_back({leafIndex, path, scale});
          }
        }
      }
      ++leafIndex;
      return;
    }
    for (const auto childIdx : elem.children_idx) {
      VELOX_CHECK_LT(
          childIdx,
          meta.schema.size(),
          "Parquet schema child index out of range");
      const auto& childName = meta.schema[childIdx].name;
      self(
          self,
          childIdx,
          path.empty() ? childName : fmt::format("{}.{}", path, childName),
          isRead);
    }
  };

  const auto& root = meta.schema.front();
  for (const auto childIdx : root.children_idx) {
    VELOX_CHECK_LT(
        childIdx,
        meta.schema.size(),
        "Parquet schema child index out of range");
    const auto& name = meta.schema[childIdx].name;
    const auto lookupName = caseInsensitiveColumnNames
        ? ::facebook::velox::functions::stringImpl::utf8StrToLowerCopy(name)
        : name;
    collectLeaves(collectLeaves, childIdx, name, readSet.contains(lookupName));
  }

  if (checkedColumns.empty()) {
    return;
  }

  constexpr __int128_t kMin = std::numeric_limits<int64_t>::min();
  constexpr __int128_t kMax = std::numeric_limits<int64_t>::max();
  for (const auto& rowGroup : meta.row_groups) {
    if (rowGroup.columns.empty()) {
      continue;
    }
    const auto offset = rowGroupOffset(rowGroup);
    if (std::cmp_less(offset, splitStart) || offset - splitStart >= splitSize) {
      continue;
    }
    for (const auto& checked : checkedColumns) {
      if (checked.leafIndex >= rowGroup.columns.size()) {
        continue;
      }
      const auto& stats =
          rowGroup.columns[checked.leafIndex].meta_data.statistics;
      const auto& minBytes = stats.min_value ? stats.min_value : stats.min;
      const auto& maxBytes = stats.max_value ? stats.max_value : stats.max;
      for (const auto* bound : {&minBytes, &maxBytes}) {
        if (!bound->has_value() || (*bound)->size() != sizeof(int64_t)) {
          continue;
        }
        int64_t val = 0;
        std::memcpy(&val, (*bound)->data(), sizeof(int64_t));
        const __int128_t scaled = static_cast<__int128_t>(val) * checked.scale;
        if (scaled < kMin || scaled > kMax) {
          VELOX_USER_FAIL(
              "Parquet file '{}' column '{}' has INT64 timestamp statistics "
              "value {} outside the range of cudf.timestamp_unit={}",
              filePath,
              checked.path,
              val,
              targetValidator.name());
        }
      }
    }
  }
}

std::unique_ptr<cudf::column> normalizeTimestampColumn(
    std::unique_ptr<cudf::column> column,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (cudf::is_timestamp(column->type()) &&
      column->type().id() != cudf::type_id::TIMESTAMP_DAYS) {
    if (auto normalized = normalizeTimestampLeaf(
            column->view(), targetType, precision, stream, mr)) {
      return normalized;
    }
  } else if (column->num_children() > 0) {
    auto const type = column->type();
    auto const size = column->size();
    auto const nullCount = column->null_count();
    auto contents = column->release();
    for (auto& child : contents.children) {
      child = normalizeTimestampColumn(
          std::move(child), targetType, precision, stream, mr);
    }
    return std::make_unique<cudf::column>(
        type,
        size,
        std::move(*contents.data),
        std::move(*contents.null_mask),
        nullCount,
        std::move(contents.children));
  }
  return column;
}

std::unique_ptr<cudf::column> normalizeTimestampColumnView(
    cudf::column_view column,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  if (cudf::is_timestamp(column.type()) &&
      column.type().id() != cudf::type_id::TIMESTAMP_DAYS) {
    return normalizeTimestampLeaf(column, targetType, precision, stream, mr);
  }
  if (column.num_children() > 0) {
    if (column.offset() != 0) {
      auto copy =
          std::make_unique<cudf::column>(column, stream, withTempMr(mr));
      return normalizeTimestampColumn(
          std::move(copy), targetType, precision, stream, mr);
    }
    bool anyChanged = false;
    std::vector<std::unique_ptr<cudf::column>> children;
    children.reserve(column.num_children());
    for (cudf::size_type i = 0; i < column.num_children(); ++i) {
      auto normalized = normalizeTimestampColumnView(
          column.child(i), targetType, precision, stream, mr);
      if (normalized) {
        anyChanged = true;
      }
      children.push_back(std::move(normalized));
    }
    if (!anyChanged) {
      return nullptr;
    }
    for (cudf::size_type i = 0; i < column.num_children(); ++i) {
      if (!children[i]) {
        children[i] = std::make_unique<cudf::column>(
            column.child(i), stream, withTempMr(mr));
      }
    }
    return std::make_unique<cudf::column>(
        column.type(),
        column.size(),
        rmm::device_buffer{0, stream, mr},
        cudf::copy_bitmask(column, stream, withTempMr(mr)),
        column.null_count(),
        std::move(children));
  }
  return nullptr;
}

} // namespace facebook::velox::cudf_velox::connector::hive
