#include "calibration.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <cmath>

namespace pcdet {

Matrix4f Matrix4f::inverse() const {
    Matrix4f result;
    const float* m = data;
    
    float det = m[0] * (m[5] * m[10] * m[15] + m[6] * m[11] * m[13] + m[7] * m[9] * m[14]
                     - m[5] * m[11] * m[14] - m[6] * m[9] * m[15] - m[7] * m[10] * m[13])
              - m[1] * (m[4] * m[10] * m[15] + m[6] * m[11] * m[12] + m[7] * m[8] * m[14]
                     - m[4] * m[11] * m[14] - m[6] * m[8] * m[15] - m[7] * m[10] * m[12])
              + m[2] * (m[4] * m[9] * m[15] + m[5] * m[11] * m[12] + m[7] * m[8] * m[13]
                     - m[4] * m[11] * m[13] - m[5] * m[8] * m[15] - m[7] * m[9] * m[12])
              - m[3] * (m[4] * m[9] * m[14] + m[5] * m[10] * m[12] + m[6] * m[8] * m[13]
                     - m[4] * m[10] * m[13] - m[5] * m[8] * m[14] - m[6] * m[9] * m[12]);
    
    if (std::abs(det) < 1e-10f) {
        return result;
    }
    
    float inv_det = 1.0f / det;
    
    result.data[0] = inv_det * (m[5] * (m[10] * m[15] - m[11] * m[14]) 
                               + m[6] * (m[11] * m[13] - m[9] * m[15]) 
                               + m[7] * (m[9] * m[14] - m[10] * m[13]));
    result.data[1] = inv_det * (m[1] * (m[11] * m[14] - m[10] * m[15]) 
                               + m[2] * (m[9] * m[15] - m[11] * m[13]) 
                               + m[3] * (m[10] * m[13] - m[9] * m[14]));
    result.data[2] = inv_det * (m[1] * (m[6] * m[15] - m[7] * m[14]) 
                               + m[2] * (m[7] * m[13] - m[5] * m[15]) 
                               + m[3] * (m[5] * m[14] - m[6] * m[13]));
    result.data[3] = inv_det * (m[1] * (m[7] * m[10] - m[6] * m[11]) 
                               + m[2] * (m[5] * m[11] - m[7] * m[9]) 
                               + m[3] * (m[6] * m[9] - m[5] * m[10]));
    
    result.data[4] = inv_det * (m[4] * (m[11] * m[14] - m[10] * m[15]) 
                               + m[6] * (m[8] * m[15] - m[11] * m[12]) 
                               + m[7] * (m[10] * m[12] - m[8] * m[14]));
    result.data[5] = inv_det * (m[0] * (m[10] * m[15] - m[11] * m[14]) 
                               + m[2] * (m[11] * m[12] - m[8] * m[15]) 
                               + m[3] * (m[8] * m[14] - m[10] * m[12]));
    result.data[6] = inv_det * (m[0] * (m[7] * m[14] - m[6] * m[15]) 
                               + m[2] * (m[4] * m[15] - m[7] * m[12]) 
                               + m[3] * (m[6] * m[12] - m[4] * m[14]));
    result.data[7] = inv_det * (m[0] * (m[6] * m[11] - m[7] * m[10]) 
                               + m[2] * (m[7] * m[8] - m[4] * m[11]) 
                               + m[3] * (m[4] * m[10] - m[6] * m[8]));
    
    result.data[8] = inv_det * (m[4] * (m[9] * m[15] - m[11] * m[13]) 
                               + m[5] * (m[11] * m[12] - m[8] * m[15]) 
                               + m[7] * (m[8] * m[13] - m[9] * m[12]));
    result.data[9] = inv_det * (m[0] * (m[11] * m[13] - m[9] * m[15]) 
                               + m[1] * (m[8] * m[15] - m[11] * m[12]) 
                               + m[3] * (m[9] * m[12] - m[8] * m[13]));
    result.data[10] = inv_det * (m[0] * (m[5] * m[15] - m[7] * m[13]) 
                                + m[1] * (m[7] * m[12] - m[4] * m[15]) 
                                + m[3] * (m[4] * m[13] - m[5] * m[12]));
    result.data[11] = inv_det * (m[0] * (m[7] * m[9] - m[5] * m[11]) 
                                + m[1] * (m[4] * m[11] - m[7] * m[8]) 
                                + m[3] * (m[5] * m[8] - m[4] * m[9]));
    
    result.data[12] = inv_det * (m[4] * (m[10] * m[13] - m[9] * m[14]) 
                                + m[5] * (m[8] * m[14] - m[10] * m[12]) 
                                + m[6] * (m[9] * m[12] - m[8] * m[13]));
    result.data[13] = inv_det * (m[0] * (m[9] * m[14] - m[10] * m[13]) 
                                + m[1] * (m[10] * m[12] - m[8] * m[14]) 
                                + m[2] * (m[8] * m[13] - m[9] * m[12]));
    result.data[14] = inv_det * (m[0] * (m[6] * m[13] - m[5] * m[14]) 
                                + m[1] * (m[4] * m[14] - m[6] * m[12]) 
                                + m[2] * (m[5] * m[12] - m[4] * m[13]));
    result.data[15] = inv_det * (m[0] * (m[5] * m[10] - m[6] * m[9]) 
                                + m[1] * (m[6] * m[8] - m[4] * m[10]) 
                                + m[2] * (m[4] * m[9] - m[5] * m[8]));
    
    return result;
}

Calibration::Calibration(const std::string& calib_file) {
    init_from_file(calib_file);
    compute_transforms();
}

Calibration::Calibration(const Matrix3x4f& P2, const Matrix3f& R0, 
                         const Matrix3x4f& Tr_velo2cam)
    : P2_(P2), R0_(R0), V2C_(Tr_velo2cam) {
    compute_transforms();
}

void Calibration::init_from_file(const std::string& calib_file) {
    std::ifstream file(calib_file);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open calibration file: " + calib_file);
    }

    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string key;
        iss >> key;
        
        if (key == "P2:") {
            for (int i = 0; i < 12; ++i) {
                iss >> P2_(i / 4, i % 4);
            }
        } else if (key == "R0_rect:") {
            for (int i = 0; i < 9; ++i) {
                iss >> R0_(i / 3, i % 3);
            }
        } else if (key == "Tr_velo_to_cam:") {
            for (int i = 0; i < 12; ++i) {
                iss >> V2C_(i / 4, i % 4);
            }
        }
    }
}

void Calibration::compute_transforms() {
    Matrix4f V2C_ext;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) {
            V2C_ext(i, j) = V2C_(i, j);
        }
    }
    V2C_ext(3, 3) = 1.0f;
    
    Matrix4f R0_ext;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            R0_ext(i, j) = R0_(i, j);
        }
    }
    R0_ext(3, 3) = 1.0f;
    
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            transform_lidar_to_rect_(i, j) = 0.0f;
            for (int k = 0; k < 4; ++k) {
                transform_lidar_to_rect_(i, j) += R0_ext(i, k) * V2C_ext(k, j);
            }
        }
    }
    
    transform_rect_to_lidar_ = transform_lidar_to_rect_.inverse();
}

std::vector<Vector3f> Calibration::lidar_to_rect(const std::vector<Vector3f>& pts_lidar) const {
    std::vector<Vector3f> result;
    result.reserve(pts_lidar.size());
    
    for (const auto& pt : pts_lidar) {
        float x = transform_lidar_to_rect_(0, 0) * pt.x 
                + transform_lidar_to_rect_(0, 1) * pt.y 
                + transform_lidar_to_rect_(0, 2) * pt.z 
                + transform_lidar_to_rect_(0, 3);
        float y = transform_lidar_to_rect_(1, 0) * pt.x 
                + transform_lidar_to_rect_(1, 1) * pt.y 
                + transform_lidar_to_rect_(1, 2) * pt.z 
                + transform_lidar_to_rect_(1, 3);
        float z = transform_lidar_to_rect_(2, 0) * pt.x 
                + transform_lidar_to_rect_(2, 1) * pt.y 
                + transform_lidar_to_rect_(2, 2) * pt.z 
                + transform_lidar_to_rect_(2, 3);
        result.emplace_back(x, y, z);
    }
    
    return result;
}

std::vector<Vector3f> Calibration::rect_to_lidar(const std::vector<Vector3f>& pts_rect) const {
    std::vector<Vector3f> result;
    result.reserve(pts_rect.size());
    
    for (const auto& pt : pts_rect) {
        float x = transform_rect_to_lidar_(0, 0) * pt.x 
                + transform_rect_to_lidar_(0, 1) * pt.y 
                + transform_rect_to_lidar_(0, 2) * pt.z 
                + transform_rect_to_lidar_(0, 3);
        float y = transform_rect_to_lidar_(1, 0) * pt.x 
                + transform_rect_to_lidar_(1, 1) * pt.y 
                + transform_rect_to_lidar_(1, 2) * pt.z 
                + transform_rect_to_lidar_(1, 3);
        float z = transform_rect_to_lidar_(2, 0) * pt.x 
                + transform_rect_to_lidar_(2, 1) * pt.y 
                + transform_rect_to_lidar_(2, 2) * pt.z 
                + transform_rect_to_lidar_(2, 3);
        result.emplace_back(x, y, z);
    }
    
    return result;
}

std::pair<std::vector<std::array<float, 2>>, std::vector<float>> 
Calibration::rect_to_img(const std::vector<Vector3f>& pts_rect) const {
    std::vector<std::array<float, 2>> pts_img;
    std::vector<float> pts_depth;
    pts_img.reserve(pts_rect.size());
    pts_depth.reserve(pts_rect.size());
    
    for (const auto& pt : pts_rect) {
        float x = P2_(0, 0) * pt.x + P2_(0, 1) * pt.y + P2_(0, 2) * pt.z + P2_(0, 3);
        float y = P2_(1, 0) * pt.x + P2_(1, 1) * pt.y + P2_(1, 2) * pt.z + P2_(1, 3);
        float z = P2_(2, 0) * pt.x + P2_(2, 1) * pt.y + P2_(2, 2) * pt.z + P2_(2, 3);
        
        if (std::abs(z) > 1e-6f) {
            float inv_z = 1.0f / z;
            pts_img.push_back({x * inv_z, y * inv_z});
            pts_depth.push_back(z);
        } else {
            pts_img.push_back({0.0f, 0.0f});
            pts_depth.push_back(0.0f);
        }
    }
    
    return {pts_img, pts_depth};
}

std::pair<std::vector<std::array<float, 2>>, std::vector<float>> 
Calibration::lidar_to_img(const std::vector<Vector3f>& pts_lidar) const {
    auto pts_rect = lidar_to_rect(pts_lidar);
    return rect_to_img(pts_rect);
}

}
