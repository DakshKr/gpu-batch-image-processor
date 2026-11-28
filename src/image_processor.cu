#include "image_processor.h"

#include <cuda_runtime.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

// Custom 2D Box Blur CUDA Kernel
__global__ void BoxBlurKernel(const uint8_t* input, uint8_t* output, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= width || y >= height) return;

  // Preserve image border pixels
  if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
    output[y * width + x] = input[y * width + x];
    return;
  }

  // Compute 3x3 pixel neighborhood average
  int sum = 0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      sum += input[(y + dy) * width + (x + dx)];
    }
  }

  output[y * width + x] = static_cast<uint8_t>(sum / 9);
}

namespace gpu_processor {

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

      size_t image_size = width * height * sizeof(uint8_t);
      std::vector<uint8_t> h_dst(width * height);

      // 1. Allocate GPU Memory
      uint8_t* d_src = nullptr;
      uint8_t* d_dst = nullptr;
      cudaMalloc(reinterpret_cast<void**>(&d_src), image_size);
      cudaMalloc(reinterpret_cast<void**>(&d_dst), image_size);

      // 2. Host to Device Transfer
      cudaMemcpy(d_src, h_src.data(), image_size, cudaMemcpyHostToDevice);

      // 3. Grid & Block Configuration
      dim3 blockSize(16, 16);
      dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                    (height + blockSize.y - 1) / blockSize.y);

      // 4. Timed Kernel Execution
      auto start = std::chrono::high_resolution_clock::now();

      BoxBlurKernel<<<gridSize, blockSize>>>(d_src, d_dst, width, height);
      cudaDeviceSynchronize();

      auto end = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double, std::milli> duration = end - start;

      // 5. Device to Host Transfer
      cudaMemcpy(h_dst.data(), d_dst, image_size, cudaMemcpyDeviceToHost);

      // 6. Write Output Image
      WritePGM(output_path, h_dst, width, height);

      // Cleanup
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