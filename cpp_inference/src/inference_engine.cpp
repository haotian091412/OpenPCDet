#include "inference_engine.h"
#include <fstream>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <cmath>

namespace pcdet {

InferenceEngine::InferenceEngine(const std::string& model_path, 
                                   const PointCloudRange& pc_range,
                                   const VoxelSize& voxel_size,
                                   bool use_cuda)
    : pc_range_(pc_range), voxel_size_(voxel_size), use_cuda_(use_cuda) {
    
    device_ = use_cuda_ ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    
    module_ = std::make_shared<torch::jit::script::Module>();
    try {
        *module_ = torch::jit::load(model_path, device_);
        module_->eval();
        std::cout << "Model loaded successfully from: " << model_path << std::endl;
    } catch (const c10::Error& e) {
        throw std::runtime_error("Failed to load model: " + std::string(e.what()));
    }
    
    compute_grid_size();
}

void InferenceEngine::compute_grid_size() {
    grid_size_.resize(3);
    grid_size_[0] = static_cast<int>((pc_range_.x_max - pc_range_.x_min) / voxel_size_.x);
    grid_size_[1] = static_cast<int>((pc_range_.y_max - pc_range_.y_min) / voxel_size_.y);
    grid_size_[2] = static_cast<int>((pc_range_.z_max - pc_range_.z_min) / voxel_size_.z);
}

std::vector<float> InferenceEngine::load_point_cloud(const std::string& bin_path) const {
    std::ifstream file(bin_path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open point cloud file: " + bin_path);
    }
    
    file.seekg(0, std::ios::end);
    size_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    size_t num_points = file_size / sizeof(float) / 4;
    std::vector<float> points(num_points * 4);
    file.read(reinterpret_cast<char*>(points.data()), file_size);
    
    return points;
}

cv::Mat InferenceEngine::load_image(const std::string& img_path) const {
    cv::Mat image = cv::imread(img_path, cv::IMREAD_COLOR);
    if (image.empty()) {
        throw std::runtime_error("Cannot open image file: " + img_path);
    }
    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
    return image;
}

torch::Tensor InferenceEngine::voxelize(const std::vector<float>& points,
                                           const std::vector<int>& max_points_per_voxel,
                                           const std::vector<int>& max_voxels) const {
    int num_points = points.size() / 4;
    
    std::vector<std::tuple<int, int, int>> voxel_coords;
    std::vector<std::vector<int>> voxel_point_indices;
    std::unordered_map<std::string, int> voxel_map;
    
    for (int i = 0; i < num_points; ++i) {
        float x = points[i * 4 + 0];
        float y = points[i * 4 + 1];
        float z = points[i * 4 + 2];
        
        if (x < pc_range_.x_min || x >= pc_range_.x_max ||
            y < pc_range_.y_min || y >= pc_range_.y_max ||
            z < pc_range_.z_min || z >= pc_range_.z_max) {
            continue;
        }
        
        int vx = static_cast<int>((x - pc_range_.x_min) / voxel_size_.x);
        int vy = static_cast<int>((y - pc_range_.y_min) / voxel_size_.y);
        int vz = static_cast<int>((z - pc_range_.z_min) / voxel_size_.z);
        
        std::string key = std::to_string(vx) + "_" + std::to_string(vy) + "_" + std::to_string(vz);
        
        if (voxel_map.find(key) == voxel_map.end()) {
            voxel_map[key] = voxel_coords.size();
            voxel_coords.emplace_back(vz, vy, vx);
            voxel_point_indices.emplace_back();
        }
        
        int voxel_idx = voxel_map[key];
        if (voxel_point_indices[voxel_idx].size() < max_points_per_voxel[0]) {
            voxel_point_indices[voxel_idx].push_back(i);
        }
    }
    
    int num_voxels = std::min(static_cast<int>(voxel_coords.size()), max_voxels[0]);
    int max_pts = max_points_per_voxel[0];
    
    auto voxels = torch::empty({num_voxels, max_pts, 4}, torch::dtype(torch::kFloat32));
    auto voxel_num_points = torch::empty({num_voxels}, torch::dtype(torch::kInt32));
    auto coords = torch::empty({num_voxels, 4}, torch::dtype(torch::kInt32));
    
    auto voxels_acc = voxels.accessor<float, 3>();
    auto voxel_num_points_acc = voxel_num_points.accessor<int, 1>();
    auto coords_acc = coords.accessor<int, 2>();
    
    for (int i = 0; i < num_voxels; ++i) {
        const auto& pts_indices = voxel_point_indices[i];
        int num_pts = pts_indices.size();
        
        voxel_num_points_acc[i] = num_pts;
        
        for (int j = 0; j < num_pts; ++j) {
            int pt_idx = pts_indices[j];
            voxels_acc[i][j][0] = points[pt_idx * 4 + 0];
            voxels_acc[i][j][1] = points[pt_idx * 4 + 1];
            voxels_acc[i][j][2] = points[pt_idx * 4 + 2];
            voxels_acc[i][j][3] = points[pt_idx * 4 + 3];
        }
        
        for (int j = num_pts; j < max_pts; ++j) {
            for (int k = 0; k < 4; ++k) {
                voxels_acc[i][j][k] = 0.0f;
            }
        }
        
        coords_acc[i][0] = 0;
        coords_acc[i][1] = std::get<0>(voxel_coords[i]);
        coords_acc[i][2] = std::get<1>(voxel_coords[i]);
        coords_acc[i][3] = std::get<2>(voxel_coords[i]);
    }
    
    return voxels.to(device_);
}

torch::Tensor InferenceEngine::preprocess_image(const cv::Mat& image, 
                                                   const cv::Size& target_size) const {
    cv::Mat resized_image;
    cv::resize(image, resized_image, target_size);
    
    resized_image.convertTo(resized_image, CV_32FC3, 1.0 / 255.0);
    
    auto tensor = torch::empty({1, 3, target_size.height, target_size.width}, 
                                 torch::dtype(torch::kFloat32));
    auto tensor_acc = tensor.accessor<float, 4>();
    
    for (int h = 0; h < target_size.height; ++h) {
        for (int w = 0; w < target_size.width; ++w) {
            const cv::Vec3f& pixel = resized_image.at<cv::Vec3f>(h, w);
            tensor_acc[0][0][h][w] = pixel[0];
            tensor_acc[0][1][h][w] = pixel[1];
            tensor_acc[0][2][h][w] = pixel[2];
        }
    }
    
    return tensor.to(device_);
}

InferenceResult InferenceEngine::infer(const std::vector<float>& points,
                                         const cv::Mat& image,
                                         const Calibration& calib,
                                         int warmup_iterations,
                                         int test_iterations) {
    auto voxels = voxelize(points);
    auto img_tensor = preprocess_image(image);
    
    for (int i = 0; i < warmup_iterations; ++i) {
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(voxels);
        inputs.push_back(img_tensor);
        try {
            module_->forward(inputs);
        } catch (...) {
        }
    }
    
    std::vector<double> latencies;
    
    for (int i = 0; i < test_iterations; ++i) {
        if (use_cuda_) {
            torch::cuda::synchronize();
        }
        
        auto start = std::chrono::high_resolution_clock::now();
        
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(voxels);
        inputs.push_back(img_tensor);
        
        auto output = module_->forward(inputs).toTuple();
        
        if (use_cuda_) {
            torch::cuda::synchronize();
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> latency = end - start;
        latencies.push_back(latency.count());
    }
    
    double mean_latency = 0.0;
    for (const auto& lat : latencies) {
        mean_latency += lat;
    }
    mean_latency /= latencies.size();
    
    double fps = 1000.0 / mean_latency;
    
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(voxels);
    inputs.push_back(img_tensor);
    auto output = module_->forward(inputs).toTuple();
    
    InferenceResult result;
    result.latency_ms = mean_latency;
    result.fps = fps;
    
    return result;
}

InferenceResult InferenceEngine::infer_lidar_only(const std::vector<float>& points,
                                                    int warmup_iterations,
                                                    int test_iterations) {
    auto voxels = voxelize(points);
    
    for (int i = 0; i < warmup_iterations; ++i) {
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(voxels);
        try {
            module_->forward(inputs);
        } catch (...) {
        }
    }
    
    std::vector<double> latencies;
    
    for (int i = 0; i < test_iterations; ++i) {
        if (use_cuda_) {
            torch::cuda::synchronize();
        }
        
        auto start = std::chrono::high_resolution_clock::now();
        
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(voxels);
        
        auto output = module_->forward(inputs).toTuple();
        
        if (use_cuda_) {
            torch::cuda::synchronize();
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> latency = end - start;
        latencies.push_back(latency.count());
    }
    
    double mean_latency = 0.0;
    for (const auto& lat : latencies) {
        mean_latency += lat;
    }
    mean_latency /= latencies.size();
    
    double fps = 1000.0 / mean_latency;
    
    InferenceResult result;
    result.latency_ms = mean_latency;
    result.fps = fps;
    
    return result;
}

std::vector<BBox3D> InferenceEngine::post_process(const torch::Tensor& pred_boxes,
                                                    const torch::Tensor& pred_scores,
                                                    const torch::Tensor& pred_labels,
                                                    float score_threshold,
                                                    float nms_threshold) const {
    std::vector<BBox3D> boxes;
    
    auto boxes_cpu = pred_boxes.to(torch::kCPU);
    auto scores_cpu = pred_scores.to(torch::kCPU);
    auto labels_cpu = pred_labels.to(torch::kCPU);
    
    auto boxes_acc = boxes_cpu.accessor<float, 2>();
    auto scores_acc = scores_cpu.accessor<float, 1>();
    auto labels_acc = labels_cpu.accessor<long, 1>();
    
    int num_boxes = boxes_acc.size(0);
    
    for (int i = 0; i < num_boxes; ++i) {
        if (scores_acc[i] >= score_threshold) {
            BBox3D box;
            box.x = boxes_acc[i][0];
            box.y = boxes_acc[i][1];
            box.z = boxes_acc[i][2];
            box.dx = boxes_acc[i][3];
            box.dy = boxes_acc[i][4];
            box.dz = boxes_acc[i][5];
            box.heading = boxes_acc[i][6];
            box.score = scores_acc[i];
            box.label = static_cast<int>(labels_acc[i]);
            boxes.push_back(box);
        }
    }
    
    return boxes;
}

}
