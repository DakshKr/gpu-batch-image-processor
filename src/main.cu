#include <getopt.h>
#include <iostream>
#include "image_processor.h"

// Display help / usage message
void print_usage(const char* prog_name) {
    std::cout << "Usage: " << prog_name << " -i <input_dir> -o <output_dir>\n";
    std::cout << "CUDA Image Processing Project: 3x3 Box Blur Filter\n\n";
    std::cout << "Options:\n";
    std::cout << "  -i, --input   Path to directory containing input .pgm images\n";
    std::cout << "  -o, --output  Path to directory for filtered output images\n";
    std::cout << "  -h, --help    Show this help message\n";
}

int main(int argc, char* argv[]) {
    std::string input_dir = "";
    std::string output_dir = "";

    // CLI option definitions
    static struct option long_options[] = {
        {"input",  required_argument, 0, 'i'},
        {"output", required_argument, 0, 'o'},
        {"help",   no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };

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
                print_usage(argv[0]);
                return 0;
        }
    }

    // Verify required directory flags were provided
    if (input_dir.empty() || output_dir.empty()) {
        std::cerr << "Error: Please specify both input and output directories.\n\n";
        print_usage(argv[0]);
        return 1;
    }

    std::cout << "========================================\n";
    std::cout << " GPU Batch Image Processor (CUDA 3x3 Blur)\n";
    std::cout << "========================================\n";
    std::cout << "Input directory  : " << input_dir << "\n";
    std::cout << "Output directory : " << output_dir << "\n\n";
    std::cout << "[*] Starting batch processing...\n";

    dk_cuda::ExecutionMetrics metrics;
    if (dk_cuda::process_batch_images(input_dir, output_dir, &metrics)) {
        std::cout << "\n========================================\n";
        std::cout << "          Performance Summary           \n";
        std::cout << "========================================\n";
        std::cout << "Total images processed : " << metrics.total_images_processed << "\n";
        std::cout << "Total GPU kernel time  : " << metrics.total_gpu_time_ms << " ms\n";
        std::cout << "Average time per image : " << metrics.average_time_per_image_ms << " ms\n";
        std::cout << "========================================\n";
        std::cout << "[+] All images successfully processed and saved to " << output_dir << "\n";
    } else {
        std::cerr << "[-] Error occurred during batch image processing.\n";
        return 1;
    }

    return 0;
}
