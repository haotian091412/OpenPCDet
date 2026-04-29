#ifndef INFERENCE_ENGINE_H
#define INFERENCE_ENGINE_H

#include <torch/script.h>
#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <memory>
#include <array>

#include "calibration.h"

namespace pcdet {

struct PointCloudRange {
    float x_min, y_min, z_min;
    float x_max, y_max, z_max;
};

struct VoxelSize {
    float x, y, z;
};

struct BBox3D {
    float x, y, z;
    float dx, dy, dz;
    float heading;
    float score;
    int label;
};

struct InferenceResult {
    std::vector<BBox3D> boxes;
    double latency_ms;
    double fps;
};

class InferenceEngine {
public:
    InferenceEngine(const std::string& model_path, 
                    const PointCloudRange& pc_range,
                    const VoxelSize& voxel_size,
                    bool use_cuda = true);
    
    ~InferenceEngine() = default;
    
    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;
    
    std::vector<float> load_point_cloud(const std::string& bin_path) const;
    cv::Mat load_image(const std::string& img_path) const;
    
    torch::Tensor voxelize(const std::vector<float>& points,
                             const std::vector<int>& max_points_per_voxel = {5},
                             const std::vector<int>& max_voxels = {40000}) const;
    
    torch::Tensor preprocess_image(const cv::Mat& image, 
                                     const cv::Size& target_size = cv::Size(1242, 375)) const;
    
    InferenceResult infer(const std::vector<float>& points,
                           const cv::Mat& image,
                           int warmup_iterations = 10,
                           int test_iterations = 100);
    
    InferenceResult infer_lidar_only(const std::vector<float>& points,
                                      int warmup_iterations = 10,
                                      int test_iterations = 100);
    
    std::vector<BBox3D> post_process(const torch::Tensor& pred_boxes,
                                       const torch::Tensor& pred_scores,
                                       const torch::Tensor& pred_labels,
                                       float score_threshold = 0.3f,
                                       float nms_threshold = 0.1f) const;
    
    void set_score_threshold(float threshold) { score_threshold_ = threshold; }
    void set_nms_threshold(float threshold) { nms_threshold_ = threshold; }
    
    float get_score_threshold() const { return score_threshold_; }
    float get_nms_threshold() const { return nms_threshold_; }

private:
    std::shared_ptr<torch::jit::script::Module> module_;
    PointCloudRange pc_range_;
    VoxelSize voxel_size_;
    bool use_cuda_;
    torch::Device device_;
    
    float score_threshold_ = 0.3f;
    float nms_threshold_ = 0.1f;
    
    std::vector<int> grid_size_;
    
    void compute_grid_size();
};

}

#endif
