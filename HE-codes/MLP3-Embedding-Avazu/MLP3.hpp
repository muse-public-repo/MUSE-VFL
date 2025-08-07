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
            RowVectorXd sample_input = input_cache.row(0);  // (1, I)
            MatrixXd grad_w_sample0 = grad_output.transpose() * sample_input;
            weights -= lr * grad_weights;
            bias    -= lr * grad_bias;
            MatrixXd grad_input = grad_output * weights;  // (1, O) × (O, I) = (1, I) 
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

        void backward_linear_emp(
        const vector<Float>& grad_L_over_V_ct,
        const vector<vector<Float>>& x_input_ct,
        vector<Float>& grad_L_over_input_ct,
        int caller_party,
        int data_owner_party
    ) {
        int B = 32; 
        int input_dim = weights.cols();    
        int output_dim = weights.rows();    
        // cout <<"caller: "<<caller_party <<" owner: "<<data_owner_party<< " B: "<<B << " input: "<< input_dim << " output: "<<output_dim <<"x_input_ct size:"<<x_input_ct.size()<<endl;
        // cout<< "Linear emp backward step 0 " <<endl;

        
        vector<Float> input_sum_ct(input_dim, Float(0.0, data_owner_party));
        if (caller_party == data_owner_party) {
            for (int j = 0; j < input_dim; ++j)
            input_sum_ct[j] = Float(0.0, data_owner_party);
        } else {
            for (int j = 0; j < input_dim; ++j)
            input_sum_ct[j] = Float(data_owner_party);
        }
        // cout<<"Linear emp backward step1 " << endl;
        if (caller_party == data_owner_party) {
            for (int i = 0; i < B; ++i){
                
                for (int j = 0; j < input_dim; ++j){
                    input_sum_ct[j] = input_sum_ct[j] + x_input_ct[i][j];
                }
            }
        }else{
            for (int i = 0; i < B; ++i){
                
                for (int j = 0; j < input_dim; ++j){
                    input_sum_ct[j] = input_sum_ct[j] + x_input_ct[i][j];
                }
            }

        }
               
        // cout<<"Linear emp backward step2 " << endl;

        for (int o = 0; o < output_dim; ++o) {
            for (int i = 0; i < input_dim; ++i) {
                if(input_dim==12){
                    cout<<"entry update w" << endl;
                }
                double grad_w = (grad_L_over_V_ct[o] * input_sum_ct[i]).reveal<double>(data_owner_party);
                if(input_dim==12){
                    cout<<"out of update w" << endl;
                }
                weights(o, i) -= grad_w;
                if(input_dim==12){
                    cout<<"update ("<<o<<","<<i<<")" << endl;
                }
                
            }
            // Step 3: Compute grad_L_b[o] and update biases
            for (int o = 0; o < output_dim; ++o) {
                double grad_b = grad_L_over_V_ct[o].reveal<double>(data_owner_party);
                bias[o] -= grad_b;
            } 
        }
        // cout<<"Linear emp backward step3 " << endl;
        // Step 4: Compute grad_L_over_input_ct = grad_L_over_V_ct × weights
        grad_L_over_input_ct.resize(input_dim);
        if (caller_party == data_owner_party) {
            for (int i = 0; i < input_dim; ++i)
                grad_L_over_input_ct[i] = Float(0.0,data_owner_party);  
        } else {
            for (int i = 0; i < input_dim; ++i)
                grad_L_over_input_ct[i] = Float(data_owner_party);       
        }

        for (int i = 0; i < input_dim; ++i) {
            for (int o = 0; o < output_dim; ++o) {
                Float weight_io;

                if (caller_party == data_owner_party) {
                    weight_io = Float(weights(o, i),data_owner_party);  
                } else {
                    weight_io = Float(data_owner_party);                
                }
                grad_L_over_input_ct[i] = grad_L_over_input_ct[i] + grad_L_over_V_ct[o] * weight_io;
            }
        }
        // cout<<"Linear emp backward step4 " << endl;
    }


};
class Embedding {
public:
    int vocab_size;
    int embed_dim;
    vector<vector<float>> weights; 
    vector<vector<float>> grad;

    Embedding(int vocab_size, int embed_dim) : vocab_size(vocab_size), embed_dim(embed_dim) {
        weights.resize(vocab_size, vector<float>(embed_dim));
        grad.resize(vocab_size, vector<float>(embed_dim, 0.0f));
        for (auto &vec : weights)
            for (auto &val : vec)
                val = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }

    vector<vector<float>> forward(const vector<vector<int>> &x) {
        vector<vector<float>> out;
        for (const auto &row : x) {
            vector<float> vec;
            for (int idx : row) {
                int hash_idx = idx % vocab_size;
                vec.insert(vec.end(), weights[hash_idx].begin(), weights[hash_idx].end());
            }
            out.push_back(vec);
        }
        return out;
    }


    void backward(const vector<vector<int>> &x, const vector<vector<float>> &grad_output) {
        for (size_t i = 0; i < x.size(); ++i) {
            for (size_t j = 0; j < x[i].size(); ++j) {
                int idx = x[i][j] % vocab_size;
                for (int k = 0; k < embed_dim; ++k) {
                    grad[idx][k] += grad_output[i][j * embed_dim + k];
                }
            }
        }
    }

    void apply_gradients(float lr) {
    for (int i = 0; i < vocab_size; ++i)
        for (int j = 0; j < embed_dim; ++j) {
            weights[i][j] -= lr * grad[i][j];
            grad[i][j] = 0.0f;
        }
    }

};

class LocalModel_MLP3 {
    public:
        Embedding l1;
        Linear l2, l3;
        ReLU r1, r2;
        MatrixXd x0, x1, x2, x3;
        MatrixXd z1, z2, z3;
    
        LocalModel_MLP3(int input_dim, int output_dim)
            : l1(1000000, 128),
              l2(input_dim*128, 256),
              l3(256, output_dim) {
                x0 = VectorXd::Zero(input_dim);     
                z1 = VectorXd::Zero(input_dim*128);           
                x1 = VectorXd::Zero(input_dim*128);           
                z2 = VectorXd::Zero(256);           
                x2 = VectorXd::Zero(256);           
                z3 = VectorXd::Zero(output_dim);    
                x3 = VectorXd::Zero(output_dim);    
              }
    
        MatrixXd forward(const MatrixXd& input) {
            x0=input;
            std::vector<std::vector<int>> vect_x0(x0.rows(), std::vector<int>(x0.cols()));
            for (int i = 0; i < x0.rows(); ++i)
                for (int j = 0; j < x0.cols(); ++j)
                    vect_x0[i][j] = static_cast<int>(x0(i, j));

            std::vector<std::vector<float>> vect_z1 = l1.forward(vect_x0);
            Eigen::MatrixXd temp(vect_z1.size(), vect_z1[0].size());
            for (size_t i = 0; i < vect_z1.size(); ++i)
                for (size_t j = 0; j < vect_z1[0].size(); ++j)
                    temp(i, j) = vect_z1[i][j];
            z1 = temp;   
            x1 = z1;      

            // Layer 2
            z2 = l2.forward(x1);      
            x2 = r2.forward(z2);     

            // Layer 3
            z3 = l3.forward(x2);      
            x3 = z3;                 
            return x3;
        }

        MatrixXd backward(const MatrixXd& grad_output, double lr) {
            // cout<<"\nPlaintext Layer 3"<<endl;
            MatrixXd grad = l3.backward(grad_output, lr);

            // cout<<"\nPlaintext Layer 2"<<endl;
            grad = r2.backward(grad);  
            grad = l2.backward(grad, lr);
            
            // // cout<<"\nPlaintext Layer 1"<<endl;
            // grad = r1.backward(grad);
            // grad = l1.backward(grad, lr);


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
            return grad_L_W3_ct;
        }
};

class GlobalModel_MLP3_EMP {
    public:

        Float forward_emp(const std::vector<Float>& out_alice,
                          const std::vector<Float>& out_bob) {
            int dim = out_alice.size();
            Float logit(0.0f, PUBLIC);
            for (int j = 0; j < dim; ++j) {
                logit = logit + out_alice[j] * out_bob[j];
            }
            return logit;
        }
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

        