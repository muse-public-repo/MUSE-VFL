#pragma once
#include <Eigen/Dense>
#include "include.hpp"
#include "he-mm.hpp"
#include "utils.hpp"

#include <emp-tool/emp-tool.h>
#include <chrono>
using namespace std::chrono;
using Eigen::RowVectorXd;

typedef vector<vector<double>> Matrix2D;
typedef vector<Matrix2D> Tensor3D;
typedef vector<double> Vector1D;

double rand_uniform() {
    return ((double) rand() / RAND_MAX - 0.5) * 2e-2;   
}

Matrix2D conv2d(const Matrix2D &input, const Matrix2D &kernel) {
    int H = input.size(), W = input[0].size();
    int KH = kernel.size(), KW = kernel[0].size();
    Matrix2D output(H - KH + 1, vector<double>(W - KW + 1, 0.0));
    for (int i = 0; i < H - KH + 1; ++i) {
        for (int j = 0; j < W - KW + 1; ++j) {
            double sum = 0.0;
            for (int ki = 0; ki < KH; ++ki)
                for (int kj = 0; kj < KW; ++kj)
                    sum += input[i + ki][j + kj] * kernel[ki][kj];
            output[i][j] = sum;
        }
    }
    return output;
}

Matrix2D relu(const Matrix2D &input) {
    Matrix2D out = input;
    for (auto &row : out)
        for (auto &val : row)
            val = max(0.0, val);
    return out;
}

Matrix2D relu_deriv(const Matrix2D &input) {
    Matrix2D out = input;
    for (auto &row : out)
        for (auto &val : row)
            val = val > 0 ? 1.0 : 0.0;
    return out;
}

Vector1D flatten(const Matrix2D &input) {
    Vector1D out;
    for (auto &row : input)
        for (auto val : row)
            out.push_back(val);
    return out;
}

Matrix2D rotate180(const Matrix2D &kernel) {
    int H = kernel.size(), W = kernel[0].size();
    Matrix2D out(H, vector<double>(W));
    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j)
            out[i][j] = kernel[H - 1 - i][W - 1 - j];
    return out;
}

Matrix2D conv_grad_kernel(const Matrix2D &input, const Matrix2D &d_out) {
    int KH = 3, KW = 3;
    Matrix2D grad(KH, vector<double>(KW, 0.0));
    int OH = d_out.size(), OW = d_out[0].size();

    for (int i = 0; i < KH; ++i)
        for (int j = 0; j < KW; ++j)
            for (int m = 0; m < OH; ++m)
                for (int n = 0; n < OW; ++n)
                    grad[i][j] += input[i + m][j + n] * d_out[m][n];

    return grad;
}

Matrix2D conv_full(const Matrix2D &d_out, const Matrix2D &kernel) {
    int H = d_out.size(), W = d_out[0].size();
    int KH = kernel.size(), KW = kernel[0].size();
    int OH = H + KH - 1, OW = W + KW - 1;
    Matrix2D output(OH, vector<double>(OW, 0.0));

    Matrix2D kernel_flipped = rotate180(kernel);

    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j)
            for (int ki = 0; ki < KH; ++ki)
                for (int kj = 0; kj < KW; ++kj)
                    output[i + ki][j + kj] += d_out[i][j] * kernel_flipped[ki][kj];

    return output;
}

struct LocalCNN {
    vector<Matrix2D> kernels1; // [64][3][3]
    vector<Matrix2D> kernels2; // [64][3][3]
    Tensor3D conv1_out, conv2_out;
    Tensor3D conv1_preact, conv2_preact;
    Matrix2D input_cache;  
    Vector1D fc_weights;
    Vector1D fc_bias;
    Vector1D fc_output;
    Vector1D flat_input;
    Vector1D fc_preact;

    int input_H, input_W, output_size;
    int flattened_size;
    int conv_channels = 64;

    LocalCNN(int h, int w, int fc_out = 256) : input_H(h), input_W(w), output_size(fc_out) {
        for (int i = 0; i < conv_channels; ++i) {
            Matrix2D k1(3, vector<double>(3));
            Matrix2D k2(3, vector<double>(3));
            for (auto &row : k1) for (auto &v : row) v = rand_uniform();
            for (auto &row : k2) for (auto &v : row) v = rand_uniform();
            kernels1.push_back(k1);
            kernels2.push_back(k2);
        }
        flattened_size = conv_channels * (h - 4) * (w - 4); 
        fc_weights.resize(fc_out * flattened_size);
        fc_bias.resize(fc_out);
        for (auto &w : fc_weights) w = rand_uniform();
        for (auto &b : fc_bias) b = 0.0;
    }

    Vector1D forward(const Matrix2D &input) {
        input_cache = input;
        conv1_preact.clear();
        conv1_out.clear();
        for (int i = 0; i < conv_channels; ++i) {
            Matrix2D pre = conv2d(input, kernels1[i]);
            conv1_preact.push_back(pre);
            conv1_out.push_back(relu(pre));
        }
        conv2_preact.clear();
        conv2_out.clear();
        for (int i = 0; i < conv_channels; ++i) {
            Matrix2D pre = conv2d(conv1_out[i], kernels2[i]);
            conv2_preact.push_back(pre);
            conv2_out.push_back(relu(pre));
        }
        flat_input.clear();
        for (const auto &mat : conv2_out) {
            for (const auto &row : mat)
                for (auto val : row)
                    flat_input.push_back(val);
        }
        fc_preact.resize(output_size);
        fc_output.resize(output_size);
        for (int i = 0; i < output_size; ++i) {
            fc_preact[i] = fc_bias[i];
            for (int j = 0; j < flat_input.size(); ++j)
                fc_preact[i] += fc_weights[i * flattened_size + j] * flat_input[j];
            fc_output[i] = fc_preact[i];
        }
        return fc_output;
    }
    Vector1D backward(const Vector1D &grad_out, double lr = 1e-3) {
        Vector1D grad_fc_in(flattened_size, 0.0);
        for (int i = 0; i < output_size; ++i) {
            double grad = grad_out[i];  
            for (int j = 0; j < flattened_size; ++j) {
                grad_fc_in[j] += grad * fc_weights[i * flat_input.size() + j]; 
                fc_weights[i * flattened_size + j] -= lr * grad * flat_input[j]; 
            }
            fc_bias[i] -= lr * grad;
        }
        int C = conv_channels;
        int H = conv2_out[0].size(), W = conv2_out[0][0].size();
        Tensor3D grad_conv2(C, Matrix2D(H, vector<double>(W)));

        for (int c = 0; c < C; ++c)
            for (int i = 0; i < H; ++i)
                for (int j = 0; j < W; ++j)
                    grad_conv2[c][i][j] = grad_fc_in[c * H * W + i * W + j];

        for (int c = 0; c < C; ++c)
            for (int i = 0; i < H; ++i)
                for (int j = 0; j < W; ++j)
                    grad_conv2[c][i][j] *= (conv2_preact[c][i][j] > 0 ? 1.0 : 0.0);
        for (int c = 0; c < C; ++c) {
            Matrix2D gk = conv_grad_kernel(conv1_out[c], grad_conv2[c]);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    kernels2[c][i][j] -= lr * gk[i][j];
        }
        Tensor3D grad_conv1(C);
        for (int c = 0; c < C; ++c) {
            grad_conv1[c] = conv_full(grad_conv2[c], kernels2[c]);
            for (int i = 0; i < grad_conv1[c].size(); ++i)
                for (int j = 0; j < grad_conv1[c][0].size(); ++j)
                    grad_conv1[c][i][j] *= (conv1_preact[c][i][j] > 0 ? 1.0 : 0.0);
        }
        for (int c = 0; c < C; ++c) {
            Matrix2D gk = conv_grad_kernel(input_cache, grad_conv1[c]); 
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    kernels1[c][i][j] -= lr * gk[i][j];
        }
        return Vector1D();
    } 
//     void local_cnn_backward_emp(const vector<Float>& grad_L_fc_out_ct, int caller_party, int data_owner_party) {

//         vector<Float> flat_input_ct(flat_input.size());
//         if（caller_party==data_owner_party){
//             for (size_t i = 0; i < flat_input.size(); ++i) {
//                 flat_input_ct[i] = Float(flat_input[i], data_owner_party);
//             }
//         }else{
//             flat_input_ct[i] = Float(data_owner_party);
//         }

//         // Backward through FC layer
//         vector<Float> grad_conv2_flat_ct(flattened_size, Float(32, 0.0));
//         for (int i = 0; i < output_size; ++i) {
//             Float grad_fc_out = grad_L_fc_out_ct[i];
//             for (int j = 0; j < flattened_size; ++j) {
//                 grad_conv2_flat_ct[j] += grad_fc_out * Float(fc_weights[i * flattened_size + j], PUBLIC);
//                 fc_weights[i * flattened_size + j] -= grad_fc_out.reveal<double>(data_owner_party) * flat_input[j] * lr;
//             }
//             fc_bias[i] -= grad_fc_out.reveal<double>(data_owner_party) * lr;
//         }


//         int C = conv_channels;
//         int H = conv2_out[0].size(), W = conv2_out[0][0].size();
//         Tensor3D grad_conv2_ct(C, Matrix2D(H, vector<Float>(W)));

//         for (int c = 0; c < C; ++c)
//             for (int i = 0; i < H; ++i)
//                 for (int j = 0; j < W; ++j)
//                     grad_conv2_ct[c][i][j] = grad_conv2_flat_ct[c * H * W + i * W + j];


//         for (int c = 0; c < C; ++c)
//             for (int i = 0; i < H; ++i)
//                 for (int j = 0; j < W; ++j)
//                     grad_conv2_ct[c][i][j] = (conv2_preact[c][i][j] > 0) ? grad_conv2_ct[c][i][j] : Float(32, 0.0);


//         for (int c = 0; c < C; ++c) {
//             Matrix2D kernel_grad = conv_grad_kernel(conv1_out[c], grad_conv2_ct[c]);
//             for (int i = 0; i < 3; ++i)
//                 for (int j = 0; j < 3; ++j)
//                     kernels2[c][i][j] -= kernel_grad[i][j].reveal<double>(data_owner_party) * lr;
//         }

//         Tensor3D grad_conv1_ct(C);
//         for (int c = 0; c < C; ++c) {
//             grad_conv1_ct[c] = conv_full(grad_conv2_ct[c], kernels2[c]);
//             for (size_t i = 0; i < grad_conv1_ct[c].size(); ++i)
//                 for (size_t j = 0; j < grad_conv1_ct[c][0].size(); ++j)
//                     grad_conv1_ct[c][i][j] = (conv1_preact[c][i][j] > 0) ? grad_conv1_ct[c][i][j] : Float(32, 0.0);
//         }

//         for (int c = 0; c < C; ++c) {
//             Matrix2D kernel_grad = conv_grad_kernel(input_cache, grad_conv1_ct[c]);
//             for (int i = 0; i < 3; ++i)
//                 for (int j = 0; j < 3; ++j)
//                     kernels1[c][i][j] -= kernel_grad[i][j].reveal<double>(data_owner_party) * lr;
//         }
//     }  
};

class GlobalCNN_EMP{
public:
    std::vector<Float> classifier_weight;
    Float classifier_bias;
    int dim; 
    int dim_alice;
    int dim_bob;

    GlobalCNN_EMP(int input_dim_alice, int input_dim_bob)
        : dim_alice(input_dim_alice), dim_bob(input_dim_bob), dim(input_dim_alice + input_dim_bob) {
        for (int i = 0; i < dim; ++i)
            classifier_weight.push_back(Float(0.01f, PUBLIC));
        classifier_bias = Float(0.0f, PUBLIC);
    }

    Float forward_emp(const std::vector<Float>& out_alice,
                      const std::vector<Float>& out_bob) {
        std::vector<Float> combined;
        combined.reserve(dim);
        combined.insert(combined.end(), out_alice.begin(), out_alice.end());
        combined.insert(combined.end(), out_bob.begin(), out_bob.end());

        Float out(0.0f, PUBLIC);
        for (int i = 0; i < dim; ++i) {
            out = out + combined[i] * classifier_weight[i];
        }
        out = out + classifier_bias;
        return out;
    }
    std::pair<std::vector<Float>, std::vector<Float>> backward_emp(
        const Float& grad_loss,
        const std::vector<Float>& out_alice,
        const std::vector<Float>& out_bob
        ){
        double lr = 0.001;
        size_t dim_alice = out_alice.size();
        size_t dim_bob = out_bob.size();
        std::vector<Float> grad_alice(dim_alice);
        std::vector<Float> grad_bob(dim_bob);
        for (size_t i = 0; i < dim_alice; ++i) {
            grad_alice[i] = grad_loss * classifier_weight[i];
            if (lr > 0.0) {
                classifier_weight[i] = classifier_weight[i] - grad_loss * out_alice[i] * lr;
            }
        }
        for (size_t i = 0; i < dim_bob; ++i) {
            size_t j = i + dim_alice;
            grad_bob[i] = grad_loss * classifier_weight[j];
            if (lr > 0.0) {
                classifier_weight[j] = classifier_weight[j] - grad_loss * out_bob[i] * lr;
            }
        }
        classifier_bias = classifier_bias - grad_loss * lr;

        return {grad_alice, grad_bob};
    }

};




