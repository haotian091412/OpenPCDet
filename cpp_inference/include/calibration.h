#ifndef CALIBRATION_H
#define CALIBRATION_H

#include <string>
#include <vector>
#include <array>

namespace pcdet {

struct Matrix3f {
    float data[9];
    
    Matrix3f() {
        for (int i = 0; i < 9; ++i) data[i] = 0.0f;
    }
    
    float& operator()(int row, int col) { return data[row * 3 + col]; }
    const float& operator()(int row, int col) const { return data[row * 3 + col]; }
};

struct Matrix3x4f {
    float data[12];
    
    Matrix3x4f() {
        for (int i = 0; i < 12; ++i) data[i] = 0.0f;
    }
    
    float& operator()(int row, int col) { return data[row * 4 + col]; }
    const float& operator()(int row, int col) const { return data[row * 4 + col]; }
};

struct Matrix4f {
    float data[16];
    
    Matrix4f() {
        for (int i = 0; i < 16; ++i) data[i] = 0.0f;
    }
    
    float& operator()(int row, int col) { return data[row * 4 + col]; }
    const float& operator()(int row, int col) const { return data[row * 4 + col]; }
    
    Matrix4f inverse() const;
};

struct Vector3f {
    float x, y, z;
    
    Vector3f() : x(0.0f), y(0.0f), z(0.0f) {}
    Vector3f(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
};

class Calibration {
public:
    Calibration(const std::string& calib_file);
    Calibration(const Matrix3x4f& P2, const Matrix3f& R0, 
                const Matrix3x4f& Tr_velo2cam);
    
    std::vector<Vector3f> lidar_to_rect(const std::vector<Vector3f>& pts_lidar) const;
    std::vector<Vector3f> rect_to_lidar(const std::vector<Vector3f>& pts_rect) const;
    
    std::pair<std::vector<std::array<float, 2>>, std::vector<float>> rect_to_img(
        const std::vector<Vector3f>& pts_rect) const;
    std::pair<std::vector<std::array<float, 2>>, std::vector<float>> lidar_to_img(
        const std::vector<Vector3f>& pts_lidar) const;
    
    const Matrix3x4f& get_P2() const { return P2_; }
    const Matrix3f& get_R0() const { return R0_; }
    const Matrix3x4f& get_V2C() const { return V2C_; }
    
    float fu() const { return P2_(0, 0); }
    float fv() const { return P2_(1, 1); }
    float cu() const { return P2_(0, 2); }
    float cv() const { return P2_(1, 2); }

private:
    Matrix3x4f P2_;
    Matrix3f R0_;
    Matrix3x4f V2C_;
    Matrix4f transform_lidar_to_rect_;
    Matrix4f transform_rect_to_lidar_;
    
    void init_from_file(const std::string& calib_file);
    void compute_transforms();
};

}

#endif
