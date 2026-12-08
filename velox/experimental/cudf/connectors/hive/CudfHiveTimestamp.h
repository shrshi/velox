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

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {

/// Returns the cuDF TIMESTAMP unit configured by CudfConfig::timestampUnit.
cudf::type_id constantTimestampType();

/// Returns the byte offset of 'rowGroup' within its Parquet file.
int64_t rowGroupOffset(const cudf::io::parquet::RowGroup& rowGroup);

/// Checks INT64 TIMESTAMP footer min/max statistics for row groups in the split
/// before converting to a finer 'targetUnit'. Fails with a user error if any
/// scaled bound overflows int64. INT96 columns and column chunks without
/// min/max statistics are not checked.
void checkParquetTimestampStats(
    const cudf::io::parquet::FileMetaData& meta,
    const std::string& filePath,
    uint64_t splitStart,
    uint64_t splitSize,
    const std::vector<std::string>& readColumnNames,
    bool caseInsensitiveColumnNames,
    cudf::type_id targetUnit);

/// Recursively converts each TIMESTAMP leaf (excluding TIMESTAMP_DAYS / DATE)
/// to 'targetType' and floors it to 'precision' (3 = ms, 6 = us, 9 = ns) when
/// 'precision' is coarser than both the leaf's source unit and 'targetType'.
std::unique_ptr<cudf::column> normalizeTimestampColumn(
    std::unique_ptr<cudf::column> column,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

/// Non-owning counterpart to normalizeTimestampColumn. Returns nullptr if no
/// TIMESTAMP leaf requires casting or flooring.
std::unique_ptr<cudf::column> normalizeTimestampColumnView(
    cudf::column_view column,
    cudf::data_type targetType,
    uint8_t precision,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

} // namespace facebook::velox::cudf_velox::connector::hive
