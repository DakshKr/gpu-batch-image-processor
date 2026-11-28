#include "image_processor.h"

#include <cuda_runtime.h>
#include <npp.h>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

namespace gpu_processor {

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
    if (entry.path().extension() == ".jpg" || entry.path().extension() == ".png") {
      std::string input_path = entry.path().string();
      std::string output_path = output_dir + "/" + entry.path().filename().string();

      // Read input image using OpenCV
      cv::Mat input_img = cv::imread(input_path, cv::IMREAD_GRAYSCALE);
      if (input_img.empty()) continue;

      int width = input_img.cols;
      int height = input_img.rows;
      size_t image_size = width * height * sizeof(Npp8u);

      // Allocate GPU memory
      Npp8u* d_src = nullptr;
      Npp8u* d_dst = nullptr;
      cudaMalloc(reinterpret_cast<void**>(&d_src), image_size);
      cudaMalloc(reinterpret_cast<void**>(&d_dst), image_size);

      // Host to Device transfer
      cudaMemcpy(d_src, input_img.data, image_size, cudaMemcpyHostToDevice);

      NppiSize oSizeROI = {width, height};
      NppiMaskSize eMaskSize = NPP_MASK_SIZE_5_5;

      // Record GPU execution time
      auto start = std::chrono::high_resolution_clock::now();

      // Perform NPP Gaussian Filter on GPU
      nppiFilterGauss_8u_C1R(d_src, width, d_dst, width, oSizeROI, eMaskSize);
      cudaDeviceSynchronize();

      auto end = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double, std::milli> duration = end - start;

      // Device to Host transfer
      cv::Mat output_img(height, width, CV_8UC1);
      cudaMemcpy(output_img.data, d_dst, image_size, cudaMemcpyDeviceToHost);

      // Save output image
      cv::imwrite(output_path, output_img);

      // Cleanup GPU memory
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
