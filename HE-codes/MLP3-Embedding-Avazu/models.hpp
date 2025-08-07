#ifndef MODELS_H
#define MODELS_H
#pragma once
#include <emp-tool/emp-tool.h>
#include <Eigen/Dense>
#include <cmath>
#include <algorithm>
#include <random>  
#include <vector>
#include <iostream>
#include <stdint.h>
#include <sys/time.h>
#include "include.hpp"
#include "he-mm.hpp"
#include "he_xn.hpp"
#include "src/Linear.hpp"
#include "utils.hpp"
#include <chrono>
using polynomial = std::vector<int64_t>;
using namespace std;

using Eigen::MatrixXd;
using Eigen::VectorXd;
using namespace std::chrono;

using namespace Eigen;
using namespace emp;  
class ReLU {
    public:
        MatrixXd forward(const MatrixXd& input) {
            return input.cwiseMax(0.0);
        }
        MatrixXd backward(const MatrixXd& grad_output) {
            MatrixXd grad_input = grad_output;
            grad_input = (grad_input.array() > 0).cast<double>();
            return grad_input;
        }
};


MatrixXd sigmoid(const MatrixXd& x) {
    return 1.0 / (1.0 + (-x.array()).exp());
}

inline double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

class LocalModel_MLP4 {
public:
    Linear l1, l2, l3, l4;
    ReLU r1, r2, r3;

    LocalModel_MLP4(int input_dim, int output_dim)
        : l1(input_dim, 100),
          l2(100, 50),
          l3(50, 20),
          l4(20, output_dim) {}

    MatrixXd forward(const MatrixXd& input) {
        MatrixXd out1 = l1.forward(input);
        MatrixXd out2 = r1.forward(out1);
        MatrixXd out3 = l2.forward(out2);
        MatrixXd out4 = r2.forward(out3);
        MatrixXd out5 = l3.forward(out4);
        MatrixXd out6 = r3.forward(out5);
        return l4.forward(out6);
    }

    MatrixXd backward(const MatrixXd& grad_output, double lr) {
        MatrixXd grad = l4.backward(grad_output, lr);
        grad = r3.backward(grad);
        grad = l3.backward(grad, lr);
        grad = r2.backward(grad);
        grad = l2.backward(grad, lr);
        grad = r1.backward(grad);
        grad = l1.backward(grad, lr);
        return grad;
    }
};





//====compute loss=====
double compute_logistic_loss(const MatrixXd& logits, const MatrixXd& labels) {
    double loss = 0.0;
    for (int i = 0; i < logits.rows(); ++i) {
        double x = logits(i, 0);
        double y = labels(i, 0);
        loss += std::max(x, 0.0) - x * y + std::log(1 + std::exp(-std::abs(x)));
    }
    return loss / logits.rows();
}


Float max_float(const Float& a, const Float& b) {
    Bit cond = b.less_than(a);  // a > b 等价于 b < a
    return If(cond, a, b);
}

Float abs_float(const Float& x) {
    Bit is_neg = x.less_than(Float(0.0, PUBLIC));
    return If(is_neg, Float(0.0, PUBLIC) - x, x);
}

Float compute_logistic_loss_emp(const std::vector<Float>& logits,
                                 const std::vector<Float>& labels) {
    size_t N = logits.size();
    Float total_loss(0.0, PUBLIC);

    for (size_t i = 0; i < N; ++i) {
        const Float& x = logits[i];
        const Float& y = labels[i];

        Float max_part = max_float(x, Float(0.0, PUBLIC));
        Float xy_part = x * y;
        Float abs_x = abs_float(x);
        Float exp_neg_abs = (Float(0.0, PUBLIC) - abs_x).exp();  // e^{-|x|}
        Float log_part = (Float(1.0, PUBLIC) + exp_neg_abs).ln();  // ln(1 + e^{-|x|})

        total_loss = total_loss + (max_part - xy_part + log_part);
    }

    return total_loss / Float((float)N, PUBLIC);
}


//====compute grandient=====
MatrixXd compute_logistic_gradient(const MatrixXd& logits, const MatrixXd& labels) {
    MatrixXd grad(logits.rows(), 1);
    for (int i = 0; i < logits.rows(); ++i) {
        double x = logits(i, 0);
        double y = labels(i, 0);
        grad(i, 0) = 1.0 / (1.0 + std::exp(-x)) - y;
    }
    return grad;

}

// 替代 compute_logistic_gradient（EMP 版本）
std::vector<Float> compute_logistic_gradient_emp(
    const std::vector<Float>& logits,
    const std::vector<Float>& labels) {
    size_t N = logits.size();
    std::vector<Float> grad(N);
    for (size_t i = 0; i < N; ++i) {
        const Float& x = logits[i];
        const Float& y = labels[i];
        Float neg_x = Float(32, -1.0) * x;
        Float exp_neg_x = neg_x.exp();
        Float denom = Float(32, 1.0) + exp_neg_x;
        Float sigmoid_x = Float(32, 1.0) / denom;
        grad[i] = sigmoid_x - y;
    }
    return grad;
}

struct Metrics {
    double acc = 0.0;
    double tpr = 0.0;
    double fpr = 0.0;
};

Metrics evaluate_metrics(const MatrixXd& logits, const MatrixXd& labels) {
    int TP = 0, TN = 0, FP = 0, FN = 0;
    for (int i = 0; i < logits.rows(); ++i) {
        double prob = 1.0 / (1.0 + std::exp(-logits(i, 0)));  // sigmoid
        int pred = prob >= 0.5 ? 1 : 0;
        int label = static_cast<int>(labels(i, 0));

        if (pred == 1 && label == 1) TP++;
        else if (pred == 1 && label == 0) FP++;
        else if (pred == 0 && label == 0) TN++;
        else if (pred == 0 && label == 1) FN++;
    }

    Metrics m;
    int total = TP + TN + FP + FN;
    m.acc = static_cast<double>(TP + TN) / total;
    m.tpr = TP + FN > 0 ? static_cast<double>(TP) / (TP + FN) : 0.0;
    m.fpr = FP + TN > 0 ? static_cast<double>(FP) / (FP + TN) : 0.0;
    return m;
}

class GlobalModel_MLP3 {
    public:
        // 前向传播：out_alice 和 out_bob 逐元素点乘后求和（输出 logit）
        MatrixXd forward(const MatrixXd& out_alice, const MatrixXd& out_bob) {
            MatrixXd logits(out_alice.rows(), 1);
            for (int i = 0; i < out_alice.rows(); ++i) {
                logits(i, 0) = (out_alice.row(i).array() * out_bob.row(i).array()).sum();
            }
            return logits;
        }

        // 反向传播：计算损失对 logits 的梯度，再反向传播到 alice 和 bob
        std::pair<MatrixXd, MatrixXd> backward(const MatrixXd& grad_logits,
                                               const MatrixXd& out_alice,
                                               const MatrixXd& out_bob) {
            MatrixXd grad_alice = grad_logits.replicate(1, out_bob.cols()).array() * out_bob.array();
            MatrixXd grad_bob   = grad_logits.replicate(1, out_alice.cols()).array() * out_alice.array();
            return {grad_alice, grad_bob};
        }
};

class GlobalModel_MLP3_EMP {
    public:
        // 前向传播：out_alice 和 out_bob 逐元素点乘后求和（输出 logit）
        Float forward_emp(const std::vector<Float>& out_alice,
                          const std::vector<Float>& out_bob) {
            int dim = out_alice.size();
            Float logit(0.0f, PUBLIC);
            for (int j = 0; j < dim; ++j) {
                logit = logit + out_alice[j] * out_bob[j];
            }
            return logit;
        }
    
        // 反向传播：计算 logits 的梯度再传播回 alice 和 bob
        std::pair<std::vector<Float>, std::vector<Float>> backward_emp(
            const Float& grad_logit,
            const std::vector<Float>& out_alice,
            const std::vector<Float>& out_bob) {
    
            int dim = out_alice.size();
            std::vector<Float> grad_alice(dim);
            std::vector<Float> grad_bob(dim);
    
            for (int j = 0; j < dim; ++j) {
                grad_alice[j] = grad_logit * out_bob[j];
                grad_bob[j]   = grad_logit * out_alice[j];
            }
            return {grad_alice, grad_bob};
        }
    };

class GlobalModel_MLP3_MLP {
    public:
        Linear classifier_head;
        GlobalModel_MLP3_MLP(int dim, int output_dim = 1)
            : classifier_head(dim, output_dim) {}
    
        // 前向传播：先做逐元素点乘，再送入分类 MLP
        MatrixXd forward(const MatrixXd& out_alice, const MatrixXd& out_bob) {
            MatrixXd mult = out_alice.array() * out_bob.array();  // (batch, dim)
            return classifier_head.forward(mult);                 // (batch, 1)
        }
    
        // 反向传播：链式法则反推回 alice 和 bob
        std::pair<MatrixXd, MatrixXd> backward(const MatrixXd& grad_logits,
                                               const MatrixXd& out_alice,
                                               const MatrixXd& out_bob,
                                               double lr) {
            MatrixXd mult = out_alice.array() * out_bob.array();  // (batch, dim)
    
            // classifier_head 反向传播，返回对 mult 的梯度
            MatrixXd grad_mult = classifier_head.backward(grad_logits, lr);  // (batch, dim)
    
            // grad_mult ⊙ out_bob = dL/da, grad_mult ⊙ out_alice = dL/db
            MatrixXd grad_alice = grad_mult.array() * out_bob.array();
            MatrixXd grad_bob   = grad_mult.array() * out_alice.array();
    
            return {grad_alice, grad_bob};
        }
};

class GlobalModel_MLP3_MLP_EMP {
    public:
        std::vector<Float> classifier_weight;
        Float classifier_bias;
        int dim;
    
        GlobalModel_MLP3_MLP_EMP(int dim_)
            : dim(dim_) {
            for (int i = 0; i < dim; ++i)
                classifier_weight.push_back(Float(0.01f, PUBLIC));
            classifier_bias = Float(0.0f, PUBLIC);
        }
    
        // 前向传播：先做逐元素点乘，再送入 MLP 层（线性）
        Float forward_emp(const std::vector<Float>& out_alice,
                          const std::vector<Float>& out_bob) {
            std::vector<Float> mult(dim);
            for (int i = 0; i < dim; ++i)
                mult[i] = out_alice[i] * out_bob[i];
    
            Float out(0.0f, PUBLIC);
            for (int i = 0; i < dim; ++i)
                out = out + mult[i] * classifier_weight[i];
    
            out = out + classifier_bias;
            return out;
        }
    
        // 反向传播：对 classifier 权重更新 + 返回 grad_alice / grad_bob
        std::pair<std::vector<Float>, std::vector<Float>> backward_emp(
            const Float& grad_loss,
            const std::vector<Float>& out_alice,
            const std::vector<Float>& out_bob,
            double lr) {
    
            std::vector<Float> mult(dim);
            for (int i = 0; i < dim; ++i)
                mult[i] = out_alice[i] * out_bob[i];
    
            // classifier_head 权重更新
            for (int i = 0; i < dim; ++i)
                classifier_weight[i] = classifier_weight[i] - mult[i] * grad_loss * Float((float)lr, PUBLIC);
            classifier_bias = classifier_bias - grad_loss * Float((float)lr, PUBLIC);
    
            // grad_alice = grad_mult ⊙ out_bob
            // grad_mult = grad_loss * classifier_weight
            std::vector<Float> grad_alice(dim), grad_bob(dim);
            for (int i = 0; i < dim; ++i) {
                Float grad_mult = grad_loss * classifier_weight[i];
                grad_alice[i] = grad_mult * out_bob[i];
                grad_bob[i]   = grad_mult * out_alice[i];
            }
            return {grad_alice, grad_bob};
        }
};
    
class GlobalModel_MLP4 {
        public:
            Linear classifier_head;
            GlobalModel_MLP4(int input_dim, int output_dim)
                : classifier_head(input_dim, output_dim) {
                }
        
            // 前向传播：拼接 out_alice 和 out_bob 后通过 classifier head
            MatrixXd forward(const MatrixXd& out_alice, const MatrixXd& out_bob) {
                MatrixXd combined(out_alice.rows(), out_alice.cols() + out_bob.cols());
                combined << out_alice, out_bob;
                return classifier_head.forward(combined);
            }
            // 反向传播：返回合并特征的梯度，需由调用者拆分给 alice/bob
            MatrixXd backward(const MatrixXd& grad_loss, double lr) {
                return classifier_head.backward(grad_loss, lr);
            }
};

class GlobalModel_MLP4_EMP {
    public:
        std::vector<Float> classifier_weight;
        Float classifier_bias;
        int dim;
    
        GlobalModel_MLP4_EMP(int input_dim)
            : dim(input_dim) {
            // 初始化权重和偏置（可由 ALICE/BOB 提供）
            for (int i = 0; i < input_dim; ++i)
                classifier_weight.push_back(Float(0.01f, PUBLIC));
            classifier_bias = Float(0.0f, PUBLIC);
        }
    
        // 前向传播：拼接 out_alice 和 out_bob 后做一次线性变换（emp 安全计算）
        Float forward_emp(const std::vector<Float>& out_alice,
                          const std::vector<Float>& out_bob) {
            std::vector<Float> combined;
            combined.reserve(out_alice.size() + out_bob.size());
            combined.insert(combined.end(), out_alice.begin(), out_alice.end());
            combined.insert(combined.end(), out_bob.begin(), out_bob.end());
    
            Float out(0.0f, PUBLIC);
            for (size_t i = 0; i < combined.size(); ++i) {
                out = out + combined[i] * classifier_weight[i];
            }
            out = out + classifier_bias;
            return out;
        }
    
        // 后向传播：返回对 combined 的梯度（用于拆分给 Alice/Bob）
        std::vector<Float> backward_emp(const Float& grad_loss, double lr = 0.0) {
            std::vector<Float> grad_combined(dim);
            for (int i = 0; i < dim; ++i) {
                grad_combined[i] = grad_loss * classifier_weight[i];
                if (lr > 0.0) {
                    classifier_weight[i] = classifier_weight[i] - grad_loss * lr;
                }
            }
            if (lr > 0.0) {
                classifier_bias = classifier_bias - grad_loss * lr;
            }
            return grad_combined;
        }
    };

#endif // MODELS_H
