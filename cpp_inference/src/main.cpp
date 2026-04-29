#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <iomanip>
#include <chrono>
#include <cmath>
#include <algorithm>

#include "inference_engine.h"
#include "calibration.h"

struct PerformanceStats {
    double mean_latency;
    double std_latency;
    double min_latency;
    double max_latency;
    double median_latency;
    double p90_latency;
    double p95_latency;
    double p99_latency;
    double mean_fps;
    int num_samples;
};

PerformanceStats compute_stats(const std::vector<double>& latencies) {
    PerformanceStats stats;
    stats.num_samples = latencies.size();
    
    if (latencies.empty()) {
        return stats;
    }
    
    std::vector<double> sorted_latencies = latencies;
    std::sort(sorted_latencies.begin(), sorted_latencies.end());
    
    stats.mean_latency = 0.0;
    for (const auto& lat : latencies) {
        stats.mean_latency += lat;
    }
    stats.mean_latency /= latencies.size();
    
    stats.std_latency = 0.0;
    for (const auto& lat : latencies) {
        double diff = lat - stats.mean_latency;
        stats.std_latency += diff * diff;
    }
    stats.std_latency = std::sqrt(stats.std_latency / latencies.size());
    
    stats.min_latency = sorted_latencies.front();
    stats.max_latency = sorted_latencies.back();
    
    int mid = sorted_latencies.size() / 2;
    if (sorted_latencies.size() % 2 == 0) {
        stats.median_latency = (sorted_latencies[mid - 1] + sorted_latencies[mid]) / 2.0;
    } else {
        stats.median_latency = sorted_latencies[mid];
    }
    
    auto percentile = [&](double p) {
        int idx = static_cast<int>(std::ceil(p * sorted_latencies.size())) - 1;
        idx = std::max(0, std::min(idx, static_cast<int>(sorted_latencies.size()) - 1));
        return sorted_latencies[idx];
    };
    
    stats.p90_latency = percentile(0.90);
    stats.p95_latency = percentile(0.95);
    stats.p99_latency = percentile(0.99);
    
    stats.mean_fps = 1000.0 / stats.mean_latency;
    
    return stats;
}

void print_stats(const PerformanceStats& stats, const std::string& title) {
    std::cout << "\n" << std::string(60, '=') << "\n";
    std::cout << title << "\n";
    std::cout << std::string(60, '=') << "\n";
    std::cout << "\nLatency Statistics (ms):\n";
    std::cout << "  Mean:     " << std::fixed << std::setprecision(2) << stats.mean_latency << " ms\n";
    std::cout << "  Std:      " << std::fixed << std::setprecision(2) << stats.std_latency << " ms\n";
    std::cout << "  Min:      " << std::fixed << std::setprecision(2) << stats.min_latency << " ms\n";
    std::cout << "  Max:      " << std::fixed << std::setprecision(2) << stats.max_latency << " ms\n";
    std::cout << "  Median:   " << std::fixed << std::setprecision(2) << stats.median_latency << " ms\n";
    std::cout << "  P90:      " << std::fixed << std::setprecision(2) << stats.p90_latency << " ms\n";
    std::cout << "  P95:      " << std::fixed << std::setprecision(2) << stats.p95_latency << " ms\n";
    std::cout << "  P99:      " << std::fixed << std::setprecision(2) << stats.p99_latency << " ms\n";
    std::cout << "\nFPS Statistics:\n";
    std::cout << "  Mean FPS: " << std::fixed << std::setprecision(2) << stats.mean_fps << "\n";
    std::cout << "\nNumber of samples: " << stats.num_samples << "\n";
}

void save_stats(const PerformanceStats& stats, const std::string& title, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file for writing: " << filename << "\n";
        return;
    }
    
    file << std::string(60, '=') << "\n";
    file << title << "\n";
    file << std::string(60, '=') << "\n";
    file << "\nLatency Statistics (ms):\n";
    file << "  Mean:     " << std::fixed << std::setprecision(2) << stats.mean_latency << " ms\n";
    file << "  Std:      " << std::fixed << std::setprecision(2) << stats.std_latency << " ms\n";
    file << "  Min:      " << std::fixed << std::setprecision(2) << stats.min_latency << " ms\n";
    file << "  Max:      " << std::fixed << std::setprecision(2) << stats.max_latency << " ms\n";
    file << "  Median:   " << std::fixed << std::setprecision(2) << stats.median_latency << " ms\n";
    file << "  P90:      " << std::fixed << std::setprecision(2) << stats.p90_latency << " ms\n";
    file << "  P95:      " << std::fixed << std::setprecision(2) << stats.p95_latency << " ms\n";
    file << "  P99:      " << std::fixed << std::setprecision(2) << stats.p99_latency << " ms\n";
    file << "\nFPS Statistics:\n";
    file << "  Mean FPS: " << std::fixed << std::setprecision(2) << stats.mean_fps << "\n";
    file << "\nNumber of samples: " << stats.num_samples << "\n";
    
    file.close();
    std::cout << "Results saved to: " << filename << "\n";
}

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cout << "Usage: " << argv[0] << " <model_path> <point_cloud_path> <image_path> <calib_path>\n";
        std::cout << "  <model_path>: Path to the TorchScript model file (.pt)\n";
        std::cout << "  <point_cloud_path>: Path to the point cloud bin file\n";
        std::cout << "  <image_path>: Path to the image file\n";
        std::cout << "  <calib_path>: Path to the calibration file\n";
        std::cout << "\nOptional arguments:\n";
        std::cout << "  --warmup <N>: Number of warmup iterations (default: 10)\n";
        std::cout << "  --test <N>: Number of test iterations (default: 100)\n";
        std::cout << "  --output <filename>: Output file for results\n";
        std::cout << "  --cpu: Use CPU instead of CUDA\n";
        return 1;
    }
    
    std::string model_path = argv[1];
    std::string pc_path = argv[2];
    std::string img_path = argv[3];
    std::string calib_path = argv[4];
    
    int warmup_iterations = 10;
    int test_iterations = 100;
    std::string output_file = "cpp_performance_results.txt";
    bool use_cuda = true;
    
    for (int i = 5; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--warmup" && i + 1 < argc) {
            warmup_iterations = std::stoi(argv[++i]);
        } else if (arg == "--test" && i + 1 < argc) {
            test_iterations = std::stoi(argv[++i]);
        } else if (arg == "--output" && i + 1 < argc) {
            output_file = argv[++i];
        } else if (arg == "--cpu") {
            use_cuda = false;
        }
    }
    
    std::cout << std::string(60, '=') << "\n";
    std::cout << "C++ LibTorch Inference Performance Test\n";
    std::cout << std::string(60, '=') << "\n";
    std::cout << "Model path: " << model_path << "\n";
    std::cout << "Point cloud: " << pc_path << "\n";
    std::cout << "Image: " << img_path << "\n";
    std::cout << "Calibration: " << calib_path << "\n";
    std::cout << "Warmup iterations: " << warmup_iterations << "\n";
    std::cout << "Test iterations: " << test_iterations << "\n";
    std::cout << "Device: " << (use_cuda ? "CUDA" : "CPU") << "\n";
    
    try {
        pcdet::PointCloudRange pc_range = {0.0f, -40.0f, -3.0f, 70.4f, 40.0f, 1.0f};
        pcdet::VoxelSize voxel_size = {0.05f, 0.05f, 0.1f};
        
        std::cout << "\nInitializing inference engine...\n";
        pcdet::InferenceEngine engine(model_path, pc_range, voxel_size, use_cuda);
        
        std::cout << "Loading point cloud...\n";
        std::vector<float> points = engine.load_point_cloud(pc_path);
        std::cout << "  Loaded " << points.size() / 4 << " points\n";
        
        std::cout << "Loading image...\n";
        cv::Mat image = engine.load_image(img_path);
        std::cout << "  Image size: " << image.cols << "x" << image.rows << "\n";
        
        std::cout << "Loading calibration...\n";
        pcdet::Calibration calib(calib_path);
        
        std::cout << "\nRunning inference benchmark...\n";
        
        std::vector<double> latencies;
        
        auto voxels = engine.voxelize(points);
        auto img_tensor = engine.preprocess_image(image);
        
        std::cout << "\nWarming up for " << warmup_iterations << " iterations...\n";
        for (int i = 0; i < warmup_iterations; ++i) {
            try {
                if (use_cuda) {
                    torch::cuda::synchronize();
                }
                
                auto start = std::chrono::high_resolution_clock::now();
                
                std::vector<torch::jit::IValue> inputs;
                inputs.push_back(voxels);
                inputs.push_back(img_tensor);
                
                auto module = torch::jit::load(model_path, use_cuda ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU));
                module.eval();
                module.forward(inputs);
                
                if (use_cuda) {
                    torch::cuda::synchronize();
                }
                
                auto end = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double, std::milli> latency = end - start;
            } catch (const std::exception& e) {
            }
        }
        
        std::cout << "Running " << test_iterations << " test iterations...\n";
        for (int i = 0; i < test_iterations; ++i) {
            if (use_cuda) {
                torch::cuda::synchronize();
            }
            
            auto start = std::chrono::high_resolution_clock::now();
            
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(voxels);
            inputs.push_back(img_tensor);
            
            auto module = torch::jit::load(model_path, use_cuda ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU));
            module.eval();
            module.forward(inputs);
            
            if (use_cuda) {
                torch::cuda::synchronize();
            }
            
            auto end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double, std::milli> latency = end - start;
            latencies.push_back(latency.count());
            
            if ((i + 1) % 10 == 0) {
                std::cout << "  Progress: " << (i + 1) << "/" << test_iterations << "\n";
            }
        }
        
        PerformanceStats stats = compute_stats(latencies);
        print_stats(stats, "C++ Inference Performance Results");
        save_stats(stats, "C++ Inference Performance Results", output_file);
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    
    return 0;
}
