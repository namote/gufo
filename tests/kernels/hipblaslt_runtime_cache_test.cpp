#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/hip/detail/hipblaslt_plan_database.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/kernels/rocm/gemm/hipblaslt.hpp"

namespace {

std::uint16_t FloatToBf16Bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<std::uint16_t>(bits >> 16);
}

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void Verify(const std::vector<float>& values, float expected) {
  for (const float value : values) {
    Expect(std::isfinite(value) && std::abs(value - expected) < 1e-2F,
           "persisted GEMM numerical output");
  }
}

}  // namespace

int main() {
  constexpr std::size_t batch_size = 32;
  constexpr std::size_t m = 256;
  constexpr std::size_t k = 64;
  constexpr std::size_t second_m = 64;
  const auto test_id =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto directory = std::filesystem::temp_directory_path() /
                         ("gufo-hipblaslt-runtime-" + std::to_string(test_id));
  std::filesystem::create_directories(directory);
  const auto database_path = directory / "plans.bin";
  const auto changed_path = directory / "changed.bin";

  std::vector<std::uint16_t> host_a(m * k, FloatToBf16Bits(1.5F));
  std::vector<std::uint16_t> host_x(batch_size * k, FloatToBf16Bits(2.0F));
  std::vector<float> host_y(batch_size * m, 0.0F);
  void* device_a = nullptr;
  void* device_x = nullptr;
  float* device_y = nullptr;
  HIP_CHECK(hipMalloc(&device_a, host_a.size() * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&device_x, host_x.size() * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&device_y, host_y.size() * sizeof(float)));
  HIP_CHECK(hipMemcpy(device_a, host_a.data(),
                      host_a.size() * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(device_x, host_x.data(),
                      host_x.size() * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice));

  gufo::hip::HipblasLtDispatchInfo original_info;
  gufo::hip::HipblasLtGemm original({
      .plan_database_path = {},
      .tuning_workspace_bytes = 0,
      .ignore_environment = true,
  });
  Expect(original.PrepareBf16(batch_size, m, k), "prepare hipBLASLt plan");
  original.RunBf16(device_a, device_x, device_y, batch_size, m, k, nullptr,
                   &original_info);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(host_y.data(), device_y, host_y.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  Verify(host_y, 3.0F * static_cast<float>(k));

  gufo::hip::HipblasLtDispatchInfo original_second_info;
  Expect(original.PrepareBf16(batch_size, second_m, k),
         "prepare hipBLASLt plan");
  original.RunBf16(device_a, device_x, device_y, batch_size, second_m, k,
                   nullptr, &original_second_info);
  Expect(original_second_info.algorithm_id != original_info.algorithm_id,
         "exercise a second hipBLASLt algorithm ID");
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(host_y.data(), device_y,
                      batch_size * second_m * sizeof(float),
                      hipMemcpyDeviceToHost));
  Verify(std::vector<float>(host_y.begin(),
                            host_y.begin() + (batch_size * second_m)),
         3.0F * static_cast<float>(k));

  std::string error;
  Expect(original.SavePlans(database_path.string(), &error),
         "save resolved plan: " + error);

  gufo::hip::HipblasLtDispatchInfo persisted_info;
  gufo::hip::HipblasLtGemm persisted({
      .plan_database_path = database_path.string(),
      .tuning_workspace_bytes = 0,
      .ignore_environment = true,
  });
  Expect(persisted.PrepareBf16(batch_size, m, k), "prepare hipBLASLt plan");
  persisted.RunBf16(device_a, device_x, device_y, batch_size, m, k, nullptr,
                    &persisted_info);
  Expect(persisted_info.plan_source == "persistent", "select persisted plan");
  Expect(persisted_info.persistent_cache_status == "hit",
         "report persistent cache hit");
  Expect(persisted_info.algorithm_id == original_info.algorithm_id,
         "preserve algorithm ID");
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(host_y.data(), device_y, host_y.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  Verify(host_y, 3.0F * static_cast<float>(k));

  gufo::hip::HipblasLtDispatchInfo persisted_second_info;
  Expect(persisted.PrepareBf16(batch_size, second_m, k),
         "prepare hipBLASLt plan");
  persisted.RunBf16(device_a, device_x, device_y, batch_size, second_m, k,
                    nullptr, &persisted_second_info);
  Expect(persisted_second_info.plan_source == "persistent",
         "select second persisted plan");
  Expect(persisted_second_info.persistent_cache_status == "hit",
         "report second persistent cache hit");
  Expect(
      persisted_second_info.algorithm_id == original_second_info.algorithm_id,
      "preserve second algorithm ID");
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(host_y.data(), device_y,
                      batch_size * second_m * sizeof(float),
                      hipMemcpyDeviceToHost));
  Verify(std::vector<float>(host_y.begin(),
                            host_y.begin() + (batch_size * second_m)),
         3.0F * static_cast<float>(k));

  auto changed_database =
      gufo::hip::detail::InspectHipblasLtPlanDatabase(database_path);
  Expect(changed_database.status ==
                 gufo::hip::detail::HipblasLtPlanDatabaseLoadStatus::kLoaded &&
             changed_database.database.records.size() == 2,
         "inspect saved runtime database");
  const auto changed_record = std::ranges::find_if(
      changed_database.database.records, [](const auto& record) {
        return record.batch_size == batch_size && record.m == m &&
               record.k == k;
      });
  Expect(changed_record != changed_database.database.records.end(),
         "find primary persisted plan");
  ++changed_record->algorithm_id;
  Expect(gufo::hip::detail::SaveHipblasLtPlanDatabase(
             changed_path, changed_database.database, &error),
         "save changed algorithm identity: " + error);

  gufo::hip::HipblasLtDispatchInfo changed_info;
  gufo::hip::HipblasLtGemm changed({
      .plan_database_path = changed_path.string(),
      .tuning_workspace_bytes = 0,
      .ignore_environment = true,
  });
  Expect(changed.PrepareBf16(batch_size, m, k), "prepare hipBLASLt plan");
  changed.RunBf16(device_a, device_x, device_y, batch_size, m, k, nullptr,
                  &changed_info);
  Expect(changed_info.plan_source == "heuristic",
         "use heuristic after identity change");
  Expect(changed_info.persistent_cache_status == "algorithm_changed",
         "detect changed algorithm identity");
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(host_y.data(), device_y, host_y.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  Verify(host_y, 3.0F * static_cast<float>(k));

  // Test the dyadic row bands, the ragged capacity endpoint and the native
  // contraction. Extra output rows remain poisoned on both backends.
  constexpr auto capacity = batch_size - 1;
  for (auto outputs : {m, second_m}) {
    original.PrepareBf16Range(capacity, outputs, k);
    for (auto rows : {std::size_t{1}, std::size_t{17}, capacity}) {
      HIP_CHECK(hipMemset(device_y, 0xff, host_y.size() * sizeof(float)));
      original.RunPreparedBf16(device_a, device_x, device_y, rows, outputs, k,
                               nullptr);
      HIP_CHECK(hipMemcpy(host_y.data(), device_y,
                          host_y.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < host_y.size(); ++i)
        Expect(i < rows * outputs ? std::abs(host_y[i] - 3.F * k) < 1e-2F
                                  : std::isnan(host_y[i]),
               "prepared BF16 projection row range");
    }
  }
  try {
    original.RunPreparedBf16(device_a, device_x, device_y, batch_size, m, k,
                             nullptr);
    Expect(false, "unprepared row count was executed");
  } catch (const std::out_of_range&) {
  }
  const auto* bf = original.PrepareExact(HIP_R_16BF, batch_size, m, k);
  const auto* half = original.PrepareExact(HIP_R_16F, batch_size, m, k);
  Expect(bf && half && bf != half &&
             bf == original.PrepareExact(HIP_R_16BF, batch_size, m, k),
         "stable exact plans by dtype");
  original.RunExact(*bf, device_a, device_x, device_y, nullptr);
  HIP_CHECK(hipMemcpy(host_y.data(), device_y, host_y.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  Verify(host_y, 3.F * k);
  std::ranges::fill(host_a, 0x3e00);  // F16 1.5
  std::ranges::fill(host_x, 0x4000);  // F16 2.0
  HIP_CHECK(hipMemcpy(device_a, host_a.data(),
                      host_a.size() * sizeof(host_a[0]),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(device_x, host_x.data(),
                      host_x.size() * sizeof(host_x[0]),
                      hipMemcpyHostToDevice));
  original.RunExact(*half, device_a, device_x, device_y, nullptr);
  HIP_CHECK(hipMemcpy(host_y.data(), device_y, host_y.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  Verify(host_y, 3.F * k);
  HIP_CHECK(hipFree(device_y));
  HIP_CHECK(hipFree(device_x));
  HIP_CHECK(hipFree(device_a));
  std::filesystem::remove_all(directory);
  std::cout << "PASS: hipBLASLt persisted runtime plan\n";
  return 0;
}
