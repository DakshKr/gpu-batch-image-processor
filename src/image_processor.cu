#include "image_processor.h"

#include <cuda_runtime.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

// 3x3 Box blur filter kernel
__global__ void box_blur_kernel(const uint8_t* in_data, uint8_t* out_data, int img_w, int img_h) {
    // Calculate global 2D thread coordinates
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Check bounds so threads outside image dimension don't access invalid memory
    if (col >= img_w || row >= img_h) {
        return;
    }

    // Flattened 1D index
    int idx = row * img_w + col;

    // Handle image borders: keep border pixels unchanged to avoid out-of-bounds indexing
    if (row == 0 || row == img_h - 1 || col == 0 || col == img_w - 1) {
        out_data[idx] = in_data[idx];
        return;
    }

    // Accumulate the 3x3 pixel neighborhood
    int sum = 0;
    for (int r = -1; r <= 1; ++r) {
        for (int c = -1; c <= 1; ++c) {
            int neighbor_idx = (row + r) * img_w + (col + c);
            sum += in_data[neighbor_idx];
        }
    }

    // Write back box blur average
    out_data[idx] = static_cast<uint8_t>(sum / 9);
}

namespace dk_cuda {

// Helper function to read binary PGM (P5 format)
// Assumes standard header structure: P5, width, height, maxval followed by binary bytes
bool read_pgm(const std::string& filepath, std::vector<uint8_t>& data, int& img_w, int& img_h) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Warning: Could not open " << filepath << "\n";
        return false;
    }

    std::string magic;
    file >> magic;
    if (magic != "P5") {
        std::cerr << "Warning: File " << filepath << " is not a valid P5 binary PGM.\n";
        return false;
    }

    int max_val = 0;
    file >> img_w >> img_h >> max_val;
    // Skip newline after max_val before reading raw binary bytes
    file.ignore(256, '\n');

    data.resize(img_w * img_h);
    file.read(reinterpret_cast<char*>(data.data()), data.size());
    return file.good();
}

// Helper function to save binary PGM image
bool write_pgm(const std::string& filepath, const std::vector<uint8_t>& data, int img_w, int img_h) {
    std::ofstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Warning: Could not write to " << filepath << "\n";
        return false;
    }

    file << "P5\n" << img_w << " " << img_h << "\n255\n";
    file.write(reinterpret_cast<const char*>(data.data()), data.size());
    return file.good();
}

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__ \
                      << " - " << cudaGetErrorString(err) << " (" << err << ")\n"; \
            return false; \
        } \
    } while (0)

bool process_batch_images(const std::string& input_dir,
                          const std::string& output_dir,
                          ExecutionMetrics* metrics) {
    if (!metrics) return false;

    metrics->total_images_processed = 0;
    metrics->total_gpu_time_ms = 0.0;

    int device_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&device_count);
    if (dev_err != cudaSuccess || device_count == 0) {
        std::cerr << "[-] Error: No CUDA-capable device detected (" 
                  << cudaGetErrorString(dev_err) << "). Aborting batch processing.\n";
        return false;
    }

    // Create output directory if it doesn't already exist
    if (!fs::exists(output_dir)) {
        fs::create_directories(output_dir);
    }

    for (const auto& entry : fs::directory_iterator(input_dir)) {
        if (entry.path().extension() == ".pgm") {
            std::string input_path = entry.path().string();
            std::string output_path = output_dir + "/" + entry.path().filename().string();

            int img_w = 0, img_h = 0;
            std::vector<uint8_t> h_in;
            if (!read_pgm(input_path, h_in, img_w, img_h)) {
                continue;
            }

            size_t bytes = img_w * img_h * sizeof(uint8_t);
            std::vector<uint8_t> h_out(img_w * img_h);

            // Allocate device memory for input and output
            uint8_t* in_data = nullptr;
            uint8_t* out_data = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&in_data), bytes));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&out_data), bytes));

            // Copy input image buffer from host to device
            CUDA_CHECK(cudaMemcpy(in_data, h_in.data(), bytes, cudaMemcpyHostToDevice));

            // Grid and block sizing: 16x16 threads per block = 256 threads (multiple of warp size 32)
            dim3 block_dim(16, 16);
            // Ceiling division to make sure we cover the entire image
            dim3 grid_dim((img_w + block_dim.x - 1) / block_dim.x,
                          (img_h + block_dim.y - 1) / block_dim.y);

            // Measure GPU execution time
            auto start_time = std::chrono::high_resolution_clock::now();

            box_blur_kernel<<<grid_dim, block_dim>>>(in_data, out_data, img_w, img_h);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize()); // Synchronize before taking end timestamp

            auto end_time = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double, std::milli> duration = end_time - start_time;

            // Copy filtered image back from GPU to host memory
            CUDA_CHECK(cudaMemcpy(h_out.data(), out_data, bytes, cudaMemcpyDeviceToHost));

            // Save the output PGM file
            write_pgm(output_path, h_out, img_w, img_h);

            // Free device memory to avoid leaking VRAM over the batch iterations
            cudaFree(in_data);
            cudaFree(out_data);

            metrics->total_images_processed++;
            metrics->total_gpu_time_ms += duration.count();

            std::cout << "  [+] Processed " << entry.path().filename().string()
                      << " (" << img_w << "x" << img_h << ") in "
                      << duration.count() << " ms\n";
        }
    }

    if (metrics->total_images_processed > 0) {
        metrics->average_time_per_image_ms = metrics->total_gpu_time_ms / metrics->total_images_processed;
    }

    return true;
}

} // namespace dk_cuda