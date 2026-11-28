#ifndef SRC_IMAGE_PROCESSOR_H_
#define SRC_IMAGE_PROCESSOR_H_

#include <string>

namespace gpu_processor {

struct ProcessStats {
  size_t total_images_processed;
  double total_gpu_time_ms;
  double average_time_per_image_ms;
};

bool ProcessBatchImages(const std::string& input_dir,
                        const std::string& output_dir,
                        ProcessStats* stats);

}  // namespace gpu_processor

#endif  // SRC_IMAGE_PROCESSOR_H_
