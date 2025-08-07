#pragma once
#include <Eigen/Dense>
#include <vector>
#include "emp-sh2pc/emp-sh2pc.h"
using namespace emp;
using Eigen::MatrixXd;
using Eigen::VectorXd;
void save_matrix(const std::string& filename, const MatrixXd& mat) {
  std::ofstream file(filename);
  if (!file) {
      std::cerr << "[ERROR] Cannot open file: " << filename << std::endl;
      return;
  }
  file << mat << std::endl;
  file.close();
}

void save_vector(const std::string& filename, const VectorXd& vec) {
  std::ofstream file(filename);
  if (!file) {
      std::cerr << "[ERROR] Cannot open file: " << filename << std::endl;
      return;
  }
  file << vec.transpose() << std::endl;
  file.close();
}

Eigen::MatrixXd vector_to_matrix(const std::vector<float>& vec, int rows, int cols) {
  assert(vec.size() == rows * cols && "Shape mismatch during vector -> matrix conversion");
  Eigen::MatrixXd mat(rows, cols);
  for (int i = 0; i < rows; ++i)
      for (int j = 0; j < cols; ++j)
          mat(i, j) = static_cast<double>(vec[i * cols + j]);
  return mat;
}

std::vector<std::vector<polynomial>> he_vector_to_matrix_row(const std::vector<polynomial>& ciphertext) {
  std::vector<std::vector<polynomial>> mat(1);
  mat[0] = ciphertext;
  return mat;
}

MatrixXd sigmoid(const MatrixXd& x) {
  return 1.0 / (1.0 + (-x.array()).exp());
}

inline double sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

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
  Bit cond = b.less_than(a);  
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

Float compute_logistic_gradient_emp_one(const Float& logit, const Float& label) {
    Float neg_x = Float(32, -1.0) * logit;
    Float exp_neg_x = neg_x.exp();
    Float denom = Float(32, 1.0) + exp_neg_x;
    Float sigmoid_x = Float(32, 1.0) / denom;
    return sigmoid_x - label;
}


inline void send_ciphertext(NetIO* io, const std::vector<std::vector<int>>& ct) {
    int R = (int)ct.size();            
    int N = (int)ct[0].size();        
    io->send_data((char*)&R, sizeof(R));
    io->send_data((char*)&N, sizeof(N));
    std::vector<int> flat;
    flat.reserve(R * N);
    for (const auto& poly : ct)
        flat.insert(flat.end(), poly.begin(), poly.end());
    io->send_data((char*)flat.data(), flat.size() * sizeof(int));
}
inline std::vector<std::vector<int>> receive_ciphertext(NetIO* io) {
    int R, N;
    io->recv_data((char*)&R, sizeof(R));
    io->recv_data((char*)&N, sizeof(N));
    std::vector<int> flat(R * N);
    io->recv_data((char*)flat.data(), flat.size() * sizeof(int));
    std::vector<std::vector<int>> ct(R, std::vector<int>(N));
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < N; ++i)
            ct[r][i] = flat[r * N + i];
    return ct;
}
inline void get_local_mpc_grand(
    const std::vector<Float>& Grad_alice,
    const std::vector<Float>& Grad_bob,
    std::vector<float>& grad_alice,
    std::vector<float>& grad_bob)
{
    size_t len = Grad_alice.size();
    grad_alice.resize(len);
    grad_bob.resize(len);

    for (size_t i = 0; i < len; ++i) {
        grad_alice[i] = Grad_alice[i].reveal<double>(PUBLIC) / 2.0;
        grad_bob[i]   = Grad_bob[i].reveal<double>(PUBLIC) / 2.0;
    }
}