#pragma once
#include <Eigen/Dense>
#include "include.hpp"
#include "he-mm.hpp"
#include "utils.hpp"
#include <emp-tool/emp-tool.h>
#include <chrono>
using namespace std::chrono;
using Eigen::RowVectorXd;
class ReLU {
    public:
        MatrixXd x;
        MatrixXd forward(const MatrixXd& input) {
            x = input;
            return input.cwiseMax(0.0);
        }
        RowVectorXd compute_positive_average(const MatrixXd& z) {
            RowVectorXd z_plain(z.cols());
            for (int j = 0; j < z.cols(); ++j) {
                double sum = 0.0;
                int count = 0;
                for (int i = 0; i < z.rows(); ++i) {
                    if (z(i, j) > 0) {  
                        sum += z(i, j);
                        ++count;
                    }
                }
                z_plain(j) = count > 0 ? sum / count : 0.0;
            }
            return z_plain;
        }

        MatrixXd backward_01(const MatrixXd& grad_output) {

            MatrixXd mask = (x.array() > 0).cast<double>();
            return mask;  
        }

           
        MatrixXd backward(const MatrixXd& grad_output) {
            if (grad_output.cols() != x.cols()) {
                throw std::runtime_error("Size mismatch: grad_output and x must have the same number of columns.");
            }

            
            RowVectorXd z_plain = compute_positive_average(x);

            MatrixXd grad_input = grad_output;


            for (int j = 0; j < grad_input.cols(); ++j) {
                if (z_plain(j) <= 0.0) {
                    grad_input.col(j).setZero();  
                }
            }
            return grad_input;
        }
        void backward_relu_emp(
            const vector<Float>& grad_output_ct,          
            const vector<double>& x_plain,                
            vector<Float>& grad_input_ct                 
        ) {
            int D = grad_output_ct.size();
            grad_input_ct.resize(D);

            for (int i = 0; i < D; ++i) {
                Bit mask = x_plain[i] > 0.0;
                grad_input_ct[i] = If(mask, grad_output_ct[i], Float(0.0, PUBLIC));
            }
        }


};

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
            RowVectorXd input_sum = input_cache.colwise().sum();
            MatrixXd grad_weights = grad_output.transpose() * input_sum;
            VectorXd grad_bias = grad_output.transpose();
            RowVectorXd sample_input = input_cache.row(0); 
            MatrixXd grad_w_sample0 = grad_output.transpose() * sample_input;
            weights -= lr * grad_weights;
            bias    -= lr * grad_bias;
            
            MatrixXd grad_input = grad_output * weights;  
            return grad_input;
        }


        std::vector<MatrixXd> compute_V_w(const MatrixXd& input) {
           
        
            int B = input.rows();
            int I = input.cols();
        
            std::vector<MatrixXd> dV_dW(B);
        
            for (int i = 0; i < B; ++i) {
                RowVectorXd xi = input.row(i);  
                dV_dW[i] = xi;  
            }
        
            return dV_dW;
        }
        MatrixXd compute_V_b(int batch_size, int output_dim) {
            return MatrixXd::Ones(batch_size, output_dim);
        }
};

class LocalModel_MLP4 {
    public:
        Linear l1, l2, l3;
        ReLU r1, r2;
        MatrixXd x0, x1, x2, x3;
        MatrixXd z1, z2, z3;
    
        LocalModel_MLP4(int input_dim, int output_dim)
            : l1(input_dim, 100),
              l2(100, 50),
              l3(50, output_dim) {
                x0 = VectorXd::Zero(input_dim);     
                z1 = VectorXd::Zero(100);           
                x1 = VectorXd::Zero(100);           
                z2 = VectorXd::Zero(50);           
                x2 = VectorXd::Zero(50);           
                z3 = VectorXd::Zero(output_dim);    
                x3 = VectorXd::Zero(output_dim);    
              }
    
        MatrixXd forward(const MatrixXd& input) {
            x0=input;
            z1 = l1.forward(x0);   
            x1 = r1.forward(z1);      
            z2 = l2.forward(x1);      
            x2 = r2.forward(z2);     
            z3 = l3.forward(x2);      
            x3 = z3;                  
            return x3;
        }

        MatrixXd backward(const MatrixXd& grad_output, double lr) {
 
            MatrixXd grad = l3.backward(grad_output, lr);
            grad = r2.backward(grad);  
            grad = l2.backward(grad, lr);
            
            grad = r1.backward(grad);
            grad = l1.backward(grad, lr);
            return grad;
        }

        RowVectorXd compute_positive_average(const MatrixXd& z) {
            RowVectorXd z_plain(z.cols());
            for (int j = 0; j < z.cols(); ++j) {
                double sum = 0.0;
                int count = 0;
                for (int i = 0; i < z.rows(); ++i) {
                    if (z(i, j) > 0) {  
                        sum += z(i, j);
                        ++count;
                    }
                }
                z_plain(j) = count > 0 ? sum / count : 0.0;
            }
            return z_plain;
        }
        void apply_relu_derivative_on_ciphertext(
            vector<vector<int>>& grad_ct,     
            const RowVectorXd& z_plain,       
            const HEParams& params           
        ) {
            if (grad_ct.size() != z_plain.size()) {
                throw std::runtime_error("Size mismatch in apply_relu_derivative_on_ciphertext.");
            }
            for (size_t i = 0; i < grad_ct.size(); ++i) {
                if (z_plain(i) <= 0.0) {
                    std::fill(grad_ct[i].begin(), grad_ct[i].end(), 0);
                }
            }
        }

        void update_weights_bias(Linear& linear, 
                         const std::vector<std::vector<std::vector<int>>>& grad_L_W_ct, 
                         const std::vector<std::vector<int>>& grad_L_b_ct, 
                         double lr, 
                         const HEParams& params) 
        {
            int rows = linear.weights.rows();  // output dimension
            int cols = linear.weights.cols();  // input dimension

            for (int i = 0; i < rows; ++i) {
                for (int j = 0; j < cols; ++j) {
                    const std::vector<int>& ct = grad_L_W_ct[i][j];
                    double grad = decrypt_float(ct, params) / params.scale;
                    linear.weights(i, j) -= lr * grad;
                }
            }

            for (int i = 0; i < linear.bias.size(); ++i) {
                const std::vector<int>& ct = grad_L_b_ct[i];
                double grad = decrypt_float(ct, params) / params.scale;
                linear.bias(i) -= lr * grad;
            }
        }

        void backward_he_linear(
            const vector<vector<int>>& grad_L_over_V3_ct,  
            const RowVectorXd& x3_input,                  
            const MatrixXd& W3,                         
            const HEParams& params,
            vector<vector<vector<int>>>& grad_L_W3_ct,    
            vector<vector<int>>& grad_L_b3_ct,              
            vector<vector<int>>& grad_L_over_V2_ct      
        ) {
            int O3 = grad_L_over_V3_ct.size();       
            int I3 = x3_input.cols();                
        
            grad_L_W3_ct.resize(O3, vector<vector<int>>(I3));   
            grad_L_b3_ct.resize(O3);                            
            //计算L/W3，B3
            for (int o = 0; o < O3; ++o) {
                const auto& ct_dL_dVo = grad_L_over_V3_ct[o];  
                float dL_dVo_plain = decrypt_float(ct_dL_dVo, params);  
                for (int i = 0; i < I3; ++i) {
                    float xi = x3_input(0, i);  
                    int encoded = encode_float(xi, params.scale);
                    grad_L_W3_ct[o][i] = LWE32_Plain_Multi_ct(params.q, params.n, ct_dL_dVo, encoded);
                } 
                grad_L_b3_ct[o] = ct_dL_dVo;
            }
            grad_L_over_V2_ct.resize(I3);  
            for (int i = 0; i < I3; ++i) {
                vector<int> sum_ct(params.n , 0);  
                for (int o = 0; o < O3; ++o) {
                    int encoded = encode_float(W3(o, i), params.scale);  
                    const auto& ct_dL_dVo = grad_L_over_V3_ct[o];        
                    auto prod = LWE32_Plain_Multi_ct(params.q, params.n, ct_dL_dVo, encoded);
                    if(o==0){
                        sum_ct = prod;  
                    }else{
                        sum_ct=ciphertext_addition(sum_ct, prod, params);  
                    }
                }
                
                grad_L_over_V2_ct[i] = sum_ct;  

            }
        }
        vector<vector<std::vector<int>>> backward_he(const vector<vector<int>>& grad_L_over_V3_ct, const HEParams& params, double lr) {

            vector<vector<vector<int>>> grad_L_W3_ct,grad_L_W2_ct,grad_L_W1_ct;
            vector<vector<int>> grad_L_b3_ct,grad_L_b2_ct,grad_L_b1_ct;
            vector<vector<int>> grad_L_over_V2_ct,grad_L_over_V1_ct,grad_L_over_V0_ct;
            backward_he_linear(grad_L_over_V3_ct, x2.row(0),l3.weights, params, grad_L_W3_ct, grad_L_b3_ct,grad_L_over_V2_ct);
            update_weights_bias(l3,grad_L_W3_ct,grad_L_b3_ct,lr,params);

            RowVectorXd z2_plain=compute_positive_average(z2);
            apply_relu_derivative_on_ciphertext(grad_L_over_V2_ct, z2_plain, params); 

            auto grad_L_over_V2 =decrypt_float_vector_multiply(grad_L_over_V2_ct,params);
            grad_L_over_V2_ct=encrypt_float_vector(grad_L_over_V2,params);
            backward_he_linear(grad_L_over_V2_ct, x1.row(0),l2.weights, params, grad_L_W2_ct, grad_L_b2_ct,grad_L_over_V1_ct);
            update_weights_bias(l2,grad_L_W2_ct,grad_L_b2_ct,lr,params);
            RowVectorXd z1_plain=compute_positive_average(z1);
            apply_relu_derivative_on_ciphertext(grad_L_over_V1_ct, z1_plain, params); 

            auto grad_L_over_V1 =decrypt_float_vector_multiply(grad_L_over_V1_ct,params);
            grad_L_over_V1_ct=encrypt_float_vector(grad_L_over_V1,params);
            backward_he_linear(grad_L_over_V1_ct, x0.row(0),l1.weights, params, grad_L_W1_ct, grad_L_b1_ct,grad_L_over_V0_ct);
            update_weights_bias(l1,grad_L_W1_ct,grad_L_b1_ct,lr,params);

            return grad_L_W3_ct;
        }
};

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

class GlobalModel_MLP4_EMP {
public:
    std::vector<Float> classifier_weight;
    Float classifier_bias;
    int dim; 
    int dim_alice;
    int dim_bob;

    GlobalModel_MLP4_EMP(int input_dim_alice, int input_dim_bob)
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


        