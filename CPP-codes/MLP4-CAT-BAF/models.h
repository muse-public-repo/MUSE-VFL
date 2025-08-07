#ifndef MODELS_H
#define MODELS_H

#include <Eigen/Dense>
#include <cmath>
#include <algorithm>
#include <random>  


using Eigen::MatrixXd;
using Eigen::VectorXd;

class Linear {
public:
    MatrixXd weights;
    VectorXd bias;
    MatrixXd input_cache;

    Linear(int input_dim, int output_dim) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / input_dim));
        weights = MatrixXd::NullaryExpr(output_dim, input_dim,
            [&]() { return dist(gen); });
        bias = VectorXd::Zero(output_dim);
    }

    MatrixXd forward(const MatrixXd& input) {
        input_cache = input;
        return (input * weights.transpose()).rowwise() + bias.transpose();
    }

    MatrixXd backward(const MatrixXd& grad_output, double lr) {
        MatrixXd grad_input = grad_output * weights;
        MatrixXd grad_weights = grad_output.transpose() * input_cache;
        VectorXd grad_bias = grad_output.colwise().sum();
        weights -= lr * grad_weights;
        bias -= lr * grad_bias;
        return grad_input;
    }
};

class ReLU {
public:
    MatrixXd mask;

    MatrixXd forward(const MatrixXd& input) {
        mask = (input.array() > 0).cast<double>();
        return input.array() * mask.array();
    }

    MatrixXd backward(const MatrixXd& grad_output) {
        return grad_output.array() * mask.array();
    }
};

class LocalModel_MLP4 {
public:
    Linear l1, l2, l3;
    ReLU r1, r2;

    LocalModel_MLP4(int input_dim, int output_dim)
        : l1(input_dim, 100),
          l2(100, 50),
          l3(50, output_dim) {}

    MatrixXd forward(const MatrixXd& input) {
        MatrixXd out1 = l1.forward(input);
        MatrixXd out2 = r1.forward(out1);
        MatrixXd out3 = l2.forward(out2);
        MatrixXd out4 = r2.forward(out3);
        MatrixXd out5 = l3.forward(out4);
        return out5;
    }

    MatrixXd backward(const MatrixXd& grad_output, double lr) {
        MatrixXd grad = l3.backward(grad_output, lr);
        grad = r2.backward(grad);
        grad = l2.backward(grad, lr);
        grad = r1.backward(grad);
        grad = l1.backward(grad, lr);
        return grad;
    }
};

class LocalModel_MLP3 {
public:
    Linear l1, l2, l3;
    ReLU r1, r2;

    LocalModel_MLP3(int input_dim, int output_dim)
        : l1(input_dim, 128),
          l2(128, 256),
          l3(256, output_dim) {}

    MatrixXd forward(const MatrixXd& input) {
        MatrixXd out1 = l1.forward(input);
        MatrixXd out2 = r1.forward(out1);
        MatrixXd out3 = l2.forward(out2);
        MatrixXd out4 = r2.forward(out3);
        return l3.forward(out4);
    }

    MatrixXd backward(const MatrixXd& grad_output, double lr) {
        MatrixXd grad = l3.backward(grad_output, lr);
        grad = r2.backward(grad);
        grad = l2.backward(grad, lr);
        grad = r1.backward(grad);
        grad = l1.backward(grad, lr);
        return grad;
    }
};

MatrixXd sigmoid(const MatrixXd& x) {
    return 1.0 / (1.0 + (-x.array()).exp());
}

inline double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

class GlobalModel_MLP4 {
    public:
        Linear l1,classifier_head;
        ReLU r1;
        
        GlobalModel_MLP4(int input_dim, int output_dim)
            : 
            l1(input_dim,10),
            classifier_head(10, output_dim) {}
    

        MatrixXd forward(const MatrixXd& out_alice, const MatrixXd& out_bob) {
            MatrixXd combined(out_alice.rows(), out_alice.cols() + out_bob.cols());
            combined << out_alice, out_bob;
            MatrixXd out1=l1.forward(combined);
            MatrixXd out2=r1.forward(out1);
            return classifier_head.forward(out2);
        }

        MatrixXd backward(const MatrixXd& grad_loss, double lr) {
            MatrixXd grad = classifier_head.backward(grad_loss, lr);
            grad = r1.backward(grad);
            grad = l1.backward(grad, lr);
            return grad;
        }
    };
double compute_logistic_loss(const MatrixXd& logits, const MatrixXd& labels) {
    double loss = 0.0;
    for (int i = 0; i < logits.rows(); ++i) {
        double x = logits(i, 0);
        double y = labels(i, 0);
        loss += std::max(x, 0.0) - x * y + std::log(1 + std::exp(-std::abs(x)));
    }
    return loss / logits.rows();
}

MatrixXd compute_logistic_gradient(const MatrixXd& logits, const MatrixXd& labels) {
    MatrixXd grad(logits.rows(), 1);
    for (int i = 0; i < logits.rows(); ++i) {
        double x = logits(i, 0);
        double y = labels(i, 0);
        grad(i, 0) = 1.0 / (1.0 + std::exp(-x)) - y;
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
        MatrixXd forward(const MatrixXd& out_alice, const MatrixXd& out_bob) {
            MatrixXd logits(out_alice.rows(), 1);
            for (int i = 0; i < out_alice.rows(); ++i) {
                logits(i, 0) = (out_alice.row(i).array() * out_bob.row(i).array()).sum();
            }
            return logits;
        }

        std::pair<MatrixXd, MatrixXd> backward(const MatrixXd& grad_logits,
                                               const MatrixXd& out_alice,
                                               const MatrixXd& out_bob) {
            MatrixXd grad_alice = grad_logits.replicate(1, out_bob.cols()).array() * out_bob.array();
            MatrixXd grad_bob   = grad_logits.replicate(1, out_alice.cols()).array() * out_alice.array();
            return {grad_alice, grad_bob};
        }
};

class GlobalModel_MLP3_MLP {
    public:
        Linear classifier_head;
        GlobalModel_MLP3_MLP(int dim, int output_dim = 1)
            : classifier_head(dim, output_dim) {}
    
        MatrixXd forward(const MatrixXd& out_alice, const MatrixXd& out_bob) {
            MatrixXd mult = out_alice.array() * out_bob.array();  // (batch, dim)
            return classifier_head.forward(mult);                 // (batch, 1)
        }
    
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
    

#endif // MODELS_H
