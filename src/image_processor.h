#ifndef IMAGE_PROCESSOR_H
#define IMAGE_PROCESSOR_H

#include <string>
#include <cstddef>
#include <cstdint>

namespace dk_cuda {

// Holds benchmark numbers for processing images across the batch
struct ExecutionMetrics {
    size_t total_images_processed = 0;
    double total_gpu_time_ms = 0.0;
    double average_time_per_image_ms = 0.0;
};

// Iterates through input_dir, filters all .pgm images with a 3x3 box blur on GPU,
// and saves the results into output_dir.
bool process_batch_images(const std::string& input_dir,
                          const std::string& output_dir,
                          ExecutionMetrics* metrics);

} // namespace dk_cuda

#endif // IMAGE_PROCESSOR_H
