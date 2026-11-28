#include <getopt.h>
#include <iostream>
#include "image_processor.h"

void PrintUsage(const char* prog_name) {
  std::cout << "Usage: " << prog_name << " -i <input_dir> -o <output_dir>\n";
  std::cout << "Options:\n";
  std::cout << "  -i, --input   Path to input image directory\n";
  std::cout << "  -o, --output  Path to output image directory\n";
  std::cout << "  -h, --help    Show this help message\n";
}

int main(int argc, char* argv[]) {
  std::string input_dir = "";
  std::string output_dir = "";

  static struct option long_options[] = {
      {"input", required_argument, 0, 'i'},
      {"output", required_argument, 0, 'o'},
      {"help", no_argument, 0, 'h'},
      {0, 0, 0, 0}};

  int opt;
  int option_index = 0;
  while ((opt = getopt_long(argc, argv, "i:o:h", long_options, &option_index)) != -1) {
    switch (opt) {
      case 'i':
        input_dir = optarg;
        break;
      case 'o':
        output_dir = optarg;
        break;
      case 'h':
      default:
        PrintUsage(argv[0]);
        return 0;
    }
  }

  if (input_dir.empty() || output_dir.empty()) {
    std::cerr << "Error: Both input and output directories must be specified.\n";
    PrintUsage(argv[0]);
    return 1;
  }

  gpu_processor::ProcessStats stats;
  std::cout << "Starting batch GPU processing...\n";
  if (gpu_processor::ProcessBatchImages(input_dir, output_dir, &stats)) {
    std::cout << "\n--- Processing Summary ---\n";
    std::cout << "Total Images Processed: " << stats.total_images_processed << "\n";
    std::cout << "Total GPU Execution Time: " << stats.total_gpu_time_ms << " ms\n";
    std::cout << "Avg Time per Image: " << stats.average_time_per_image_ms << " ms\n";
  } else {
    std::cerr << "Failed to process batch images.\n";
    return 1;
  }

  return 0;
}
