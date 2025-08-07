#include <vector>
#include <cmath>
#include <cstdlib>
#include <cassert>
#include "data_load.cpp"
#include <iostream>
#include <chrono>

using namespace std;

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

double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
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
};

struct GlobalLogisticRegression {
    Vector1D weights; // shape: 512
    double bias;
    double output;

    GlobalLogisticRegression() {
        weights.resize(512);
        for (auto &w : weights) w = rand_uniform();
        bias = 0.0;
    }

    double forward(const Vector1D &left, const Vector1D &right) {
        assert(left.size() == 256 && right.size() == 256);
        output = bias;
        for (int i = 0; i < 256; ++i)
            output += weights[i] * left[i] + weights[i + 256] * right[i];
        output = sigmoid(output);
        return output;
    }

    std::pair<Vector1D, Vector1D> backward(const Vector1D &featA, const Vector1D &featB, double label, double lr = 1e-3) {
        double grad = output - label;  // ∂L/∂ŷ where ŷ = sigmoid(linear)
        Vector1D gradA(256, 0.0);
        Vector1D gradB(256, 0.0);
        for (int i = 0; i < 256; ++i) {
            gradA[i] = grad * weights[i];        // ∂L/∂featA[i]
            gradB[i] = grad * weights[i + 256];  // ∂L/∂featB[i]

            // update weights
            weights[i]        -= lr * grad * featA[i];
            weights[i + 256]  -= lr * grad * featB[i];
        }
        bias -= lr * grad;
        return {gradA, gradB};
    }

};

int main() {
    auto x_left = read_csv_matrix("x_left_train.csv");
    auto x_right = read_csv_matrix("x_right_train.csv");
    auto y = read_csv_labels("y_train.csv");

    auto x_left_test = read_csv_matrix("x_left_test.csv");
    auto x_right_test = read_csv_matrix("x_right_test.csv");
    auto y_test = read_csv_labels("y_test.csv");

    assert(x_left.size() == x_right.size() && y.size() == x_left.size());
    assert(x_left_test.size() == x_right_test.size() && y_test.size() == x_left_test.size());

    LocalCNN localA(28, 14), localB(28, 14);
    GlobalLogisticRegression global;

    double total_loss = 0.0;
    int correct = 0;
    int total = 0;
    for (int epoch = 0; epoch < 100; ++epoch) {
        std::cout << "Epoch " << epoch << std::endl;
        double total_loss = 0.0;
        int correct = 0;
        int total = 0;
        for (size_t i = 0; i < x_left.size(); ++i) {
            auto left_img = reshape_28x14(x_left[i]);
            auto right_img = reshape_28x14(x_right[i]);
            double label = y[i];
            Vector1D featA = localA.forward(left_img);
            Vector1D featB = localB.forward(right_img);
            double pred = global.forward(featA, featB);
            double loss = -(label * log(pred + 1e-8) + (1 - label) * log(1 - pred + 1e-8));
            total_loss += loss;
            int predicted_label = pred >= 0.5 ? 1 : 0;
            if (predicted_label == static_cast<int>(label))
                ++correct;
            ++total;
            auto [gradA, gradB] = global.backward(featA, featB, label);
            auto start = std::chrono::high_resolution_clock::now();
            localA.backward(gradA);
            localB.backward(gradB);
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            std::cout << "time cost: " << duration.count() << " ms" << std::endl;

            if ((i + 1) % 5000 == 0) {
                double avg_loss = total_loss / total;
                double accuracy = static_cast<double>(correct) / total;
                std::cout << "  Sample " << (i + 1)
                        << " | Avg Loss = " << avg_loss
                        << " | Accuracy = " << accuracy * 100.0 << "%" << std::endl;

                total_loss = 0.0;
                correct = 0;
                total = 0;
            }
        }
        int test_correct = 0;
        for (size_t i = 0; i < x_left_test.size(); ++i) {
            auto left_img = reshape_28x14(x_left_test[i]);
            auto right_img = reshape_28x14(x_right_test[i]);
            double label = y_test[i];
            Vector1D featA = localA.forward(left_img);
            Vector1D featB = localB.forward(right_img);
            double pred = global.forward(featA, featB);
            int predicted_label = pred >= 0.5 ? 1 : 0;
            if (predicted_label == static_cast<int>(label))
                ++test_correct;
        }
        double test_accuracy = static_cast<double>(test_correct) / x_left_test.size();
        std::cout << "  >> Test Accuracy = " << test_accuracy * 100.0 << "%" << std::endl;
    }
}

