#include "image_processor.h"

#include <cuda_runtime.h>
#include <npp.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

namespace gpu_processor {

// Simple C++ PGM (P5 binary) loader
bool ReadPGM(const std::string& filepath, std::vector<uint8_t>& data, int& width, int& height) {
  std::ifstream file(filepath, std::ios::binary);
  if (!file.is_open()) return false;

  std::string magic;
  file >> magic;
  if (magic != "P5") return false;

  file >> width >> height;
  int max_val;
  file >> max_val;
  file.ignore(256, '\n');

  data.resize(width * height);
  file.read(reinterpret_cast<char*>(data.data()), data.size());
  return file.good();
}

// Simple C++ PGM (P5 binary) writer
bool WritePGM(const std::string& filepath, const std::vector<uint8_t>& data, int width, int height) {
  std::ofstream file(filepath, std::ios::binary);
  if (!file.is_open()) return false;

  file << "P5\n" << width << " " << height << "\n255\n";
  file.write(reinterpret_cast<const char*>(data.data()), data.size());
  return file.good();
}

bool ProcessBatchImages(const std::string& input_dir,
                        const std::string& output_dir,
                        ProcessStats* stats) {
  if (!stats) return false;

  stats->total_images_processed = 0;
  stats->total_gpu_time_ms = 0.0;

  if (!fs::exists(output_dir)) {
    fs::create_directories(output_dir);
  }

  for (const auto& entry : fs::directory_iterator(input_dir)) {
    if (entry.path().extension() == ".pgm") {
      std::string input_path = entry.path().string();
      std::string output_path = output_dir + "/" + entry.path().filename().string();

      int width = 0, height = 0;
      std::vector<uint8_t> h_src;
      if (!ReadPGM(input_path, h_src, width, height)) continue;

      size_t image_size = width * height * sizeof(Npp8u);
      std::vector<uint8_t> h_dst(width * height);

      // 1. Allocate GPU Memory
      Npp8u* d_src = nullptr;
      Npp8u* d_dst = nullptr;
      cudaMalloc(reinterpret_cast<void**>(&d_src), image_size);
      cudaMalloc(reinterpret_cast<void**>(&d_dst), image_size);

      // 2. Host to Device Transfer
      cudaMemcpy(d_src, h_src.data(), image_size, cudaMemcpyHostToDevice);

      NppiSize oSizeROI = {width, height};
      NppiMaskSize eMaskSize = NPP_MASK_SIZE_5_5;

      // 3. Timed GPU NPP Kernel Execution
      auto start = std::chrono::high_resolution_clock::now();
      nppiFilterGauss_8u_C1R(d_src, width, d_dst, width, oSizeROI, eMaskSize);
      cudaDeviceSynchronize();
      auto end = std::chrono::high_resolution_clock::now();

      std::chrono::duration<double, std::milli> duration = end - start;

      // 4. Device to Host Transfer
      cudaMemcpy(h_dst.data(), d_dst, image_size, cudaMemcpyDeviceToHost);

      // 5. Save Output
      WritePGM(output_path, h_dst, width, height);

      // 6. Free GPU allocations
      cudaFree(d_src);
      cudaFree(d_dst);

      stats->total_images_processed++;
      stats->total_gpu_time_ms += duration.count();
    }
  }

  if (stats->total_images_processed > 0) {
    stats->average_time_per_image_ms = stats->total_gpu_time_ms / stats->total_images_processed;
  }

  return true;
}

}  // namespace gpu_processor
