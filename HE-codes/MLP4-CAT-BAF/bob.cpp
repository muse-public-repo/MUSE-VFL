#include <openssl/bn.h>
#include <openssl/bio.h>
#include <openssl/err.h>
#include "emp-tool/emp-tool.h"
#include "emp-sh2pc/emp-sh2pc.h"
#include "emp-ot/emp-ot.h"  
#include <iostream>
#include "src/MLP3.hpp"
#include "batch_data_loader.h"
#include <chrono>

using namespace emp;
using namespace std;
using namespace std::chrono;

int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <party: 2 for BOB>" << endl;
        return 1;
    }
    int party = atoi(argv[1]);
    NetIO * io = new NetIO(nullptr, 12345);
    setup_semi_honest(io, party);

    double learning_rate = 0.001;
    int epoches=20;
    int batch_size=32;

    HEParams params = init_default_he_params();
    DataLoader loader_bob("train.csv", 24, 46, 47, true, batch_size);
    cout<<"[Bob]: " <<"load data done!" <<endl;

    LocalModel_MLP3 model_alice(24, 20);  
    LocalModel_MLP3 model_bob(23, 20);
    GlobalModel_MLP4_EMP global_model(40);  

    for (int epoch = 0; epoch < epoches; ++epoch) {
        loader_bob.reset();
        int current_batch = 0;
        while (loader_bob.has_next()) { 
            auto start = high_resolution_clock::now();
            auto [x_bob, _] = loader_bob.next_batch();
            if (x_bob.rows() == 0 || x_bob.cols() == 0) {
                std::cerr << "[WARNING] Empty batch! Skipping..." << std::endl;
                continue;
            }            
            MatrixXd out_bob = model_bob.forward(x_bob);

            int dim = out_bob.cols(); 

            vector<Float> Global_out_list(batch_size);
            vector<Float> Y_batch(batch_size);  
            vector<Float> avg_out_alice(dim, Float(0.0f, PUBLIC));
            vector<Float> avg_out_bob(dim, Float(0.0f, PUBLIC));

            for (int i = 0; i < batch_size; ++i) { 
                std::vector<Float> Out_alice(dim), Out_bob(dim);
                for (int j = 0; j < dim; ++j) {
                    Out_alice[j] = Float(0.0f, ALICE);  
                    Out_bob[j]   = Float(static_cast<float>(out_bob(i, j)), BOB); 
                    avg_out_alice[j] = avg_out_alice[j] + Out_alice[j];
                    avg_out_bob[j]   = avg_out_bob[j] + Out_bob[j]; 
                }
                Float Global_out = global_model.forward_emp(Out_alice, Out_bob);
                Global_out_list[i]=Global_out;
                Y_batch[i]=Float(0.0f, ALICE); 
                
            }


            cout<<"[Bob]: " <<"get the global model output" <<endl;
            std::vector<Float> Global_grad = compute_logistic_gradient_emp(Global_out_list, Y_batch); //batch 处理 梯度计算
            cout<<"[Bob]: " <<"get the global model gradient" <<endl;


            Float grad_sum(0.0f, PUBLIC);
            for (int i = 0; i < Global_grad.size(); ++i) {
                grad_sum = grad_sum + Global_grad[i];
            }
            Float grad_avg = grad_sum / Float(static_cast<float>(Global_grad.size()), PUBLIC);


            Float inv_bs = Float((float)batch_size, PUBLIC);
            for (int j = 0; j < dim; ++j) {
                avg_out_alice[j] = avg_out_alice[j] / inv_bs;
                avg_out_bob[j]   = avg_out_bob[j] / inv_bs;
            }

            auto [Grad_alice, Grad_bob] =global_model.backward_emp(grad_avg, avg_out_alice,avg_out_bob);
            auto end = high_resolution_clock::now();
            cout<< "[Bob] Each batch forward time cost:"  << duration_cast<milliseconds>(end - start).count() << " ms" << endl;

             std::vector<float> grad_alice(Grad_alice.size());
             std::vector<float> grad_bob(Grad_bob.size());
             get_local_mpc_grand(Grad_alice, Grad_bob, grad_alice, grad_bob);

            auto ct_alice_b = encrypt_float_vector(grad_alice, params);
            auto ct_bob_b = encrypt_float_vector(grad_bob, params);
            send_ciphertext(io, ct_alice_b);
            
            auto ct_bob_a = receive_ciphertext(io);
            auto grad_bob_ct=ciphertext_vector_addition(ct_bob_a,ct_bob_b,params);
            model_bob.backward_he(grad_bob_ct,params,learning_rate);
            auto end1 = high_resolution_clock::now();
            cout<< "[Bob] Each batch total time cost:"  << duration_cast<milliseconds>(end1 - start).count() << " ms" << endl;
            current_batch += 1;
            cout<<"[Bob]: batch" << current_batch <<endl;
        }
    }
    return 0;
}
